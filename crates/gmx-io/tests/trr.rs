// SPDX-License-Identifier: LGPL-2.1-or-later
//! Reference and property tests of TRR frames (`gmx_io::trr`); no oracle needed.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::GmxError;
use gmx_io::trr::{self, TRR_MAX_ATOMS, TrrFrame, TrrVecs};
use gmx_io::xdr::{XdrReader, XdrWriter};
use gmx_testkit::{Gen, refdata};

fn bytes_of(frames: &[TrrFrame]) -> Vec<u8> {
    let mut w = XdrWriter::new();
    for f in frames {
        trr::write_frame(&mut w, f).unwrap();
    }
    w.into_bytes()
}

fn sample(g: &mut Gen, natoms: usize, double: bool) -> TrrFrame {
    let mut vecs = |present: bool| {
        present.then(|| {
            if double {
                TrrVecs::Double(
                    (0..natoms).map(|_| [g.f64(-9.0, 9.0), g.f64(-9.0, 9.0), 1.0e-300]).collect(),
                )
            } else {
                TrrVecs::Single((0..natoms).map(|_| g.point(-9.0, 9.0)).collect())
            }
        })
    };
    TrrFrame {
        double,
        natoms,
        step: 42,
        time: if double { 0.1 } else { f64::from(0.1_f32) },
        lambda: 0.5,
        box_: Some([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [1.5, 1.5, 2.0]]),
        x: vecs(true),
        v: vecs(natoms.is_multiple_of(2)),
        f: vecs(natoms.is_multiple_of(3)),
    }
}

#[test]
fn upstream_files_round_trip_bitwise() {
    let mut frames = 0;
    for name in [
        "spc2-traj.trr",
        "spc2-traj-double.trr",
        "spc2.trr",
        "rotref.0.trr",
        "essentialdynamics-eigenvec.trr",
        "extract_cluster.trr",
    ] {
        let bytes = std::fs::read(refdata::path(&format!("fileio/{name}"))).unwrap();
        let fs = trr::read_frames(&bytes).unwrap();
        assert_eq!(bytes_of(&fs), bytes, "{name}");
        let index = trr::index_frames(&bytes).unwrap();
        assert_eq!(index.len(), fs.len());
        let mut r = XdrReader::new(&bytes);
        for ((offset, h), f) in index.iter().zip(&fs) {
            r.seek(*offset).unwrap();
            assert_eq!(trr::read_frame(&mut r).unwrap().as_ref(), Some(f));
            assert_eq!((h.natoms, h.step, h.double), (f.natoms, f.step, f.double));
            assert_eq!((h.has_x, h.has_v, h.has_f), (f.x.is_some(), f.v.is_some(), f.f.is_some()));
        }
        frames += fs.len();
    }
    assert!(frames >= 37);
    // Known content: two SPC waters, with velocities, in a 3.01 nm box.
    let fs =
        trr::read_frames(&std::fs::read(refdata::path("fileio/spc2-traj.trr")).unwrap()).unwrap();
    assert_eq!(fs[0].natoms, 6);
    assert!(!fs[0].double);
    let b = fs[0].box_.unwrap();
    assert_eq!(b[0][0] as f32, 3.01);
    let d = trr::read_frames(&std::fs::read(refdata::path("fileio/spc2-traj-double.trr")).unwrap())
        .unwrap();
    assert!(d[0].double);
    assert_eq!(d[0].x.as_ref().unwrap().to_f64().len(), 6);
}

#[test]
fn both_precisions_round_trip_exactly() {
    let mut g = Gen::new(0x7e_1001);
    for double in [false, true] {
        for natoms in [0usize, 1, 5, 6, 64] {
            let mut frames = vec![sample(&mut g, natoms, double), sample(&mut g, natoms, double)];
            if natoms == 0 {
                // Empty vector sets have size zero in the header: absent when read.
                for f in &mut frames {
                    (f.x, f.v, f.f) = (None, None, None);
                }
            }
            let bytes = bytes_of(&frames);
            assert_eq!(bytes.len() % 4, 0);
            assert_eq!(trr::read_frames(&bytes).unwrap(), frames);
        }
    }
    // Only a box; only forces.
    let mut f = sample(&mut g, 3, false);
    f.x = None;
    f.v = None;
    f.f = None;
    assert_eq!(trr::read_frames(&bytes_of(std::slice::from_ref(&f))).unwrap(), [f.clone()]);
    f.box_ = None;
    f.f = Some(TrrVecs::Single(vec![[1.0, 2.0, 3.0]; 3]));
    assert_eq!(trr::read_frames(&bytes_of(std::slice::from_ref(&f))).unwrap(), [f]);
}

#[test]
fn inconsistent_frames_are_refused_and_nothing_is_written() {
    let mut g = Gen::new(0x7e_1002);
    let good = sample(&mut g, 6, false);
    let mut w = XdrWriter::new();
    let mut bad = good.clone();
    bad.v = Some(TrrVecs::Single(vec![[0.0; 3]; 5]));
    assert!(matches!(trr::write_frame(&mut w, &bad), Err(GmxError::InconsistentInput(_))));
    let mut bad = good.clone();
    bad.f = Some(TrrVecs::Double(vec![[0.0; 3]; 6]));
    assert!(matches!(trr::write_frame(&mut w, &bad), Err(GmxError::InconsistentInput(_))));
    let mut bad = good;
    bad.natoms = TRR_MAX_ATOMS;
    bad.x = None;
    bad.v = None;
    bad.f = None;
    assert!(matches!(trr::write_frame(&mut w, &bad), Err(GmxError::Api(_))));
    assert!(w.is_empty());
}

#[test]
fn damaged_input_gives_errors_not_panics() {
    let mut g = Gen::new(0x7e_1003);
    let frames = vec![sample(&mut g, 6, false), sample(&mut g, 6, true), sample(&mut g, 6, false)];
    let bytes = bytes_of(&frames);
    let index = trr::index_frames(&bytes).unwrap();
    for cut in 1..bytes.len() {
        let ends = index.iter().map(|(o, _)| *o).skip(1).chain([bytes.len()]);
        let whole = ends.filter(|end| *end <= cut).count();
        let mut r = XdrReader::new(&bytes[..cut]);
        for f in frames.iter().take(whole) {
            assert_eq!(trr::read_frame(&mut r).unwrap().as_ref(), Some(f));
        }
        if !r.is_at_end() {
            let at = r.position();
            assert!(matches!(trr::read_frame(&mut r), Err(GmxError::FileIo(_))), "cut {cut}");
            assert_eq!(r.position(), at);
            assert!(trr::index_frames(&bytes[..cut]).is_err());
        }
    }
    // Wrong magic; legacy blocks; absurd sizes.
    let mut bad = bytes.clone();
    bad[3] = 0;
    assert!(matches!(trr::read_frames(&bad), Err(GmxError::InvalidInput(_))));
    for word in [6usize, 7, 11, 12] {
        // ir_size, e_size, top_size, sym_size follow magic, slen, string (4 words).
        let mut bad = bytes.clone();
        bad[4 * word + 3] = 8;
        let err = trr::read_frames(&bad).unwrap_err();
        assert!(
            matches!(&err, GmxError::InvalidInput(m) if m.contains("in trr file")),
            "{word}: {err:?}"
        );
    }
    for _ in 0..30_000 {
        let mut bad = bytes.clone();
        for _ in 0..1 + g.below(3) {
            let at = g.below(120.min(bad.len() as u64)) as usize;
            let any = g.u64() as u8;
            bad[at] = g.pick(&[0u8, 1, 4, 8, 0x7f, 0x80, 0xff, any]);
        }
        let _ = trr::read_frames(&bad);
        let _ = trr::index_frames(&bad);
    }
    // No box, vectors, zero atoms: upstream divides by zero.
    let mut w = XdrWriter::new();
    w.write_i32(1993);
    w.write_i32(13);
    w.write_string(b"GMX_trn_file").unwrap();
    for v in [0, 0, 0, 0, 0, 0, 0, 12, 0, 0, 0, 0, 0] {
        w.write_i32(v);
    }
    w.write_f32(0.0);
    w.write_f32(0.0);
    assert!(matches!(trr::read_frames(w.as_bytes()), Err(GmxError::InvalidInput(_))));
}
