// SPDX-License-Identifier: LGPL-2.1-or-later
//! Reference-data tests on trajectory files shipped with GROMACS (`tests/refdata/fileio`,
//! unchanged copies). Tolerance class T0: decoding and re-encoding every frame must
//! reproduce the file byte for byte, and the decoded values must equal the upstream
//! reference values.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::needless_range_loop)]

use gmx_core::RVec;
use gmx_io::xdr::{XdrReader, XdrWriter};
use gmx_io::xdr3d::{XtcMagic, read_compressed_coords, write_compressed_coords};
use gmx_testkit::refdata;

struct Frame {
    magic: XtcMagic,
    step: i32,
    time: f32,
    box_: [f32; 9],
    x: Vec<RVec>,
    precision: f32,
    /// Byte range of the coordinate block in the file.
    block: std::ops::Range<usize>,
}

/// Frame header as written by `xtc_header` in xtcio.cpp (ported in the next unit).
fn frames(bytes: &[u8]) -> Vec<Frame> {
    let mut r = XdrReader::new(bytes);
    let mut out = Vec::new();
    while !r.is_at_end() {
        let magic = XtcMagic::from_number(r.read_i32().unwrap()).expect("magic number");
        let natoms = r.read_i32().unwrap() as usize;
        let step = r.read_i32().unwrap();
        let time = r.read_f32().unwrap();
        let mut box_ = [0.0f32; 9];
        r.read_f32_into(&mut box_).unwrap();
        let start = r.position();
        let (x, precision) = read_compressed_coords(&mut r, Some(natoms), magic).unwrap();
        out.push(Frame { magic, step, time, box_, x, precision, block: start..r.position() });
    }
    out
}

fn load(name: &str) -> Vec<u8> {
    std::fs::read(refdata::path(&format!("fileio/{name}"))).unwrap()
}

#[test]
fn upstream_files_round_trip_bitwise() {
    // (file, atoms, frames)
    let files = [
        ("spc2-traj.xtc", 6, 2),
        ("lysozyme.xtc", 156, 3),
        ("msd_traj.xtc", 0, 0),
        ("msd_traj_rounding_fail.xtc", 0, 0),
        ("trpcage.xtc", 0, 0),
        ("freevolume.xtc", 0, 0),
        ("alanine_vsite_solvated.xtc", 0, 0),
    ];
    let (mut nframes, mut natoms, mut compressed) = (0, 0, 0);
    for (name, atoms, count) in files {
        let bytes = load(name);
        let fs = frames(&bytes);
        assert!(!fs.is_empty(), "{name}");
        if count > 0 {
            assert_eq!((fs[0].x.len(), fs.len()), (atoms, count), "{name}");
        }
        for (i, f) in fs.iter().enumerate() {
            let mut w = XdrWriter::new();
            // An uncompressed frame reports -1; any precision writes it back.
            let p = if f.precision < 0.0 { 1000.0 } else { f.precision };
            write_compressed_coords(&mut w, &f.x, p, f.magic).unwrap();
            assert_eq!(w.as_bytes(), &bytes[f.block.clone()], "{name} frame {i}");
            nframes += 1;
            natoms += f.x.len();
            compressed += usize::from(f.precision > 0.0);
        }
    }
    println!("{nframes} frames, {natoms} atoms, {compressed} compressed frames round-trip bitwise");
    assert!(compressed >= 10, "{compressed}");
}

/// `XtcTest.ReadTrajectoryFromSimulationDataBase`.
#[test]
fn spc2_matches_upstream_reference_values() {
    let fs = frames(&load("spc2-traj.xtc"));
    let ints = refdata::ints("fileio/XtcTest_ReadTrajectoryFromSimulationDataBase.xml").unwrap();
    let reals = refdata::reals("fileio/XtcTest_ReadTrajectoryFromSimulationDataBase.xml").unwrap();
    // Per frame: time, precision, 9 box elements, 6 atoms.
    const PER_FRAME: usize = 2 + 9 + 18;
    assert_eq!(reals.len(), fs.len() * PER_FRAME);
    assert_eq!(ints[0], 6);
    for (f, r) in fs.iter().zip(reals.as_chunks::<PER_FRAME>().0) {
        assert_eq!(f.x.len(), 6);
        assert!(ints.contains(&i64::from(f.step)));
        let mut ours = vec![f.time, f.precision];
        ours.extend_from_slice(&f.box_);
        ours.extend(f.x.iter().flatten());
        for (o, e) in ours.iter().zip(r) {
            // The reference prints floats with enough digits to restore them exactly.
            assert_eq!(o.to_bits(), (*e as f32).to_bits(), "{o} vs {e}");
        }
    }
}
