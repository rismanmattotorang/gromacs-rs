// SPDX-License-Identifier: LGPL-2.1-or-later
//! Differential tests: `gmx_io::xtc` against `write_xtc` / `read_next_xtc` of the C++
//! oracle, through real files. Tolerance class T0.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use gmx_io::xdr::XdrWriter;
use gmx_io::xtc::{self, XtcFrame};
use gmx_oracle::oracle::{self, OracleXtcFrame};
use gmx_testkit::cmp::{assert_bits_eq, flat};
use gmx_testkit::coords::{self, SHAPES};
use gmx_testkit::{Gen, boxes, refdata};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gmx-rs-xtc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

fn assert_same(ours: &[XtcFrame], theirs: &[OracleXtcFrame], label: &dyn std::fmt::Debug) {
    assert_eq!(ours.len(), theirs.len(), "{label:?}");
    for (a, b) in ours.iter().zip(theirs) {
        assert_eq!(i64::from(a.step), b.step, "{label:?}");
        assert_bits_eq(&[a.time, a.precision], &[b.time, b.precision], label);
        assert_bits_eq(&flat(&a.box_), &flat(&b.box_), label);
        assert_bits_eq(&flat(&a.x), &flat(&b.x), label);
    }
}

#[test]
fn files_written_by_both_are_identical_and_read_back_identically() {
    let mut g = Gen::new(0x7c_0001);
    let (mut files, mut frames_total) = (0, 0);
    for shape in SHAPES {
        for natoms in [1usize, 9, 10, 57, 900] {
            let nframes = 1 + g.below(6) as usize;
            let mut frames = Vec::new();
            for f in 0..nframes {
                let box_ = g.pick(&[
                    boxes::rectangular(3.0, 4.0, 5.0),
                    boxes::rhombic_dodecahedron(6.0),
                    [[0.0; 3]; 3],
                ]);
                frames.push(OracleXtcFrame {
                    // Steps beyond 32 bits wrap in the file.
                    step: g.pick(&[f as i64, 5_000_000_000 + f as i64, -3, i64::from(i32::MAX)]),
                    time: g.f32(-10.0, 1.0e6),
                    box_,
                    x: coords::frame(&mut g, shape, natoms, 6.0),
                    precision: g.pick(&[1000.0f32, 100.0, 2500.0]),
                });
            }
            let path = scratch(&format!("{shape:?}-{natoms}.xtc"));
            oracle::xtc_write_file(&path, &frames).unwrap();
            let theirs = std::fs::read(&path).unwrap();

            let mut w = XdrWriter::new();
            for f in &frames {
                xtc::write_frame(&mut w, f.step, f.time, &f.box_, &f.x, f.precision).unwrap();
            }
            assert_eq!(w.as_bytes(), theirs.as_slice(), "{shape:?} {natoms}");

            // SAFETY: GROMACS wrote this file a moment ago with `natoms` atoms per frame.
            let read_theirs = unsafe { oracle::xtc_read_file(&path, natoms, 16) }.unwrap();
            let read_ours = xtc::read_file(&path).unwrap();
            assert_same(&read_ours, &read_theirs, &(shape, natoms));
            assert_eq!(read_ours.len(), nframes);

            // The index agrees with the frames and covers the file exactly.
            let index = xtc::index_frames(&theirs).unwrap();
            assert_eq!(index.len(), nframes);
            assert_eq!(index.iter().map(|i| i.len).sum::<usize>(), theirs.len());
            for (i, f) in index.iter().zip(&read_ours) {
                assert_eq!(
                    (i.natoms, i.step, i.time.to_bits()),
                    (natoms, f.step, f.time.to_bits())
                );
            }

            // A file written by the port is read by GROMACS.
            let ours_path = scratch(&format!("{shape:?}-{natoms}-rs.xtc"));
            xtc::write_file(&ours_path, &read_ours).unwrap();
            assert_eq!(std::fs::read(&ours_path).unwrap(), theirs);
            // SAFETY: bitwise equal to the file GROMACS wrote (asserted above).
            let again = unsafe { oracle::xtc_read_file(&ours_path, natoms, 16) }.unwrap();
            assert_same(&read_ours, &again, &"reread");
            files += 1;
            frames_total += nframes;
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(&ours_path);
        }
    }
    println!("xtc files: {files} files, {frames_total} frames identical");
    assert!(files == 30 && frames_total > 60);
}

#[test]
fn upstream_files_are_read_identically() {
    let mut total = 0;
    for name in [
        "spc2-traj.xtc",
        "lysozyme.xtc",
        "msd_traj.xtc",
        "msd_traj_rounding_fail.xtc",
        "trpcage.xtc",
        "freevolume.xtc",
        "alanine_vsite_solvated.xtc",
    ] {
        let path = refdata::path(&format!("fileio/{name}"));
        let ours = xtc::read_file(&path).unwrap();
        // SAFETY: a trajectory shipped with GROMACS; all frames have the same size
        // (the port has just read it with that check).
        let theirs = unsafe { oracle::xtc_read_file(&path, ours[0].x.len(), 4096) }.unwrap();
        assert_same(&ours, &theirs, &name);
        total += ours.len();
    }
    println!("upstream xtc files: {total} frames identical");
    assert!(total >= 45);
}
