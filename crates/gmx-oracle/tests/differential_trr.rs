// SPDX-License-Identifier: LGPL-2.1-or-later
//! Differential tests: `gmx_io::trr` against `gmx_trr_write_frame` /
//! `gmx_trr_read_frame` of the C++ oracle, through real files. Tolerance class T0.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use gmx_core::RVec;
use gmx_io::trr::{self, TrrFrame, TrrVecs};
use gmx_oracle::oracle::{self, OracleTrrFrame};
use gmx_testkit::cmp::{assert_bits_eq, flat};
use gmx_testkit::{Gen, boxes, refdata};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gmx-rs-trr-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

fn to_port(f: &OracleTrrFrame, natoms: usize) -> TrrFrame {
    let vecs = |v: &Option<Vec<RVec>>| v.clone().map(TrrVecs::Single);
    TrrFrame {
        double: false,
        natoms,
        step: f.step as i32,
        time: f64::from(f.time),
        lambda: f64::from(f.lambda),
        box_: f.box_.map(|b| b.map(|r| r.map(f64::from))),
        x: vecs(&f.x),
        v: vecs(&f.v),
        f: vecs(&f.f),
    }
}

/// The port's frame against what a mixed-precision GROMACS returns for it.
fn assert_same(ours: &[TrrFrame], theirs: &[OracleTrrFrame], label: &dyn std::fmt::Debug) {
    assert_eq!(ours.len(), theirs.len(), "{label:?}");
    for (a, b) in ours.iter().zip(theirs) {
        assert_eq!((i64::from(a.step), a.double), (b.step, b.double), "{label:?}");
        assert_bits_eq(&[a.time as f32, a.lambda as f32], &[b.time, b.lambda], label);
        assert_eq!(a.box_.is_some(), b.box_.is_some(), "{label:?}");
        if let (Some(x), Some(y)) = (&a.box_, &b.box_) {
            assert_bits_eq(&flat(&x.map(|r| r.map(|c| c as f32))), &flat(y), label);
        }
        for (x, y) in [(&a.x, &b.x), (&a.v, &b.v), (&a.f, &b.f)] {
            assert_eq!(x.is_some(), y.is_some(), "{label:?}");
            if let (Some(x), Some(y)) = (x, y) {
                assert_bits_eq(&flat(&x.to_f32()), &flat(y), label);
            }
        }
    }
}

#[test]
fn files_written_by_both_are_identical_and_read_back_identically() {
    let mut g = Gen::new(0x7e_0001);
    let (mut files, mut total) = (0, 0);
    for natoms in [0usize, 1, 2, 17, 400] {
        for rep in 0..8 {
            let nframes = 1 + g.below(5) as usize;
            let mut frames = Vec::new();
            for i in 0..nframes {
                let vecs = |g: &mut Gen, p: f64| {
                    g.chance(p).then(|| {
                        (0..natoms)
                            .map(|_| {
                                // Raw bit patterns too: TRR must keep NaN payloads and infinities.
                                if g.chance(0.02) {
                                    [f32::from_bits(g.u64() as u32), f32::INFINITY, -0.0]
                                } else {
                                    g.point(-50.0, 50.0)
                                }
                            })
                            .collect::<Vec<RVec>>()
                    })
                };
                let x = vecs(&mut g, 0.8);
                let v = vecs(&mut g, 0.5);
                let f = vecs(&mut g, 0.4);
                let none = x.is_none() && v.is_none() && f.is_none();
                let box_ = (none || natoms == 0 || g.chance(0.7)).then(|| {
                    g.pick(&[boxes::rectangular(3.0, 4.0, 5.0), boxes::truncated_octahedron(5.0)])
                });
                frames.push(OracleTrrFrame {
                    step: g.pick(&[i as i64, 6_000_000_000 + i as i64, -2]),
                    time: g.f32(-1.0, 1.0e5),
                    lambda: g.f32(0.0, 1.0),
                    double: false,
                    box_,
                    x,
                    v,
                    f,
                });
            }
            let path = scratch(&format!("{natoms}-{rep}.trr"));
            oracle::trr_write_file(&path, natoms, &frames).unwrap();
            let theirs = std::fs::read(&path).unwrap();

            let ours: Vec<TrrFrame> = frames.iter().map(|f| to_port(f, natoms)).collect();
            let mut w = gmx_io::XdrWriter::new();
            for f in &ours {
                trr::write_frame(&mut w, f).unwrap();
            }
            assert_eq!(w.as_bytes(), theirs.as_slice(), "natoms {natoms} rep {rep}");

            let read_ours = trr::read_frames(&theirs).unwrap();
            // SAFETY: GROMACS wrote this file a moment ago with `natoms` atoms per frame.
            let read_theirs = unsafe { oracle::trr_read_file(&path, natoms, 16) }.unwrap();
            assert_same(&read_ours, &read_theirs, &(natoms, rep));
            assert_eq!(trr::index_frames(&theirs).unwrap().len(), nframes);
            // Reading and writing again reproduces the file.
            let mut w = gmx_io::XdrWriter::new();
            for f in &read_ours {
                trr::write_frame(&mut w, f).unwrap();
            }
            assert_eq!(w.as_bytes(), theirs.as_slice());
            files += 1;
            total += nframes;
            let _ = std::fs::remove_file(&path);
        }
    }
    println!("trr files: {files} files, {total} frames identical");
    assert!(files == 40 && total > 80);
}

#[test]
fn upstream_files_are_read_identically_in_both_precisions() {
    let (mut total, mut doubles) = (0, 0);
    for name in [
        "spc2-traj.trr",
        "spc2-traj-double.trr",
        "spc2.trr",
        "rotref.0.trr",
        "essentialdynamics-eigenvec.trr",
        "extract_cluster.trr",
    ] {
        let path = refdata::path(&format!("fileio/{name}"));
        let bytes = std::fs::read(&path).unwrap();
        let ours = trr::read_frames(&bytes).unwrap();
        assert!(!ours.is_empty(), "{name}");
        let natoms = ours[0].natoms;
        assert!(ours.iter().all(|f| f.natoms == natoms), "{name}");
        // SAFETY: shipped with GROMACS; the port has just parsed it with a constant
        // atom count and no legacy blocks.
        let theirs = unsafe { oracle::trr_read_file(&path, natoms, 4096) }.unwrap();
        assert_same(&ours, &theirs, &name);
        // Round trip in the file's own precision.
        let mut w = gmx_io::XdrWriter::new();
        for f in &ours {
            trr::write_frame(&mut w, f).unwrap();
        }
        assert_eq!(w.as_bytes(), bytes.as_slice(), "{name}");
        total += ours.len();
        doubles += ours.iter().filter(|f| f.double).count();
    }
    println!("upstream trr files: {total} frames identical, {doubles} in double precision");
    assert!(total >= 6 && doubles >= 1);
}
