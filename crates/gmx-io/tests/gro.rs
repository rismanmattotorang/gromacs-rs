// SPDX-License-Identifier: LGPL-2.1-or-later
//! Reference and property tests of GRO files (`gmx_io::gro`); no oracle needed.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::GmxError;
use gmx_io::gro::{self, GroFrame, GroReader};
use gmx_testkit::{Gen, refdata};

const FILES: [&str; 7] = [
    "4water.gro",
    "spc2.gro",
    "spc2-traj.gro",
    "argon12.gro",
    "spc-and-methanol-traj.gro",
    "vsite_test.gro",
    "glycine_vacuo.gro",
];

fn load(name: &str) -> Vec<u8> {
    std::fs::read(refdata::path(&format!("fileio/{name}"))).unwrap()
}

fn rewrite(f: &GroFrame) -> String {
    let mut out = String::new();
    let v = f.has_velocities.then_some(f.v.as_slice());
    gro::write_conf(&mut out, &f.title, &f.atoms, &f.x, v, &f.box_).unwrap();
    out
}

#[test]
fn upstream_files_survive_write_and_read() {
    let mut frames = 0;
    for name in FILES {
        let all = gro::read_frames(&load(name)).unwrap();
        assert!(!all.is_empty(), "{name}");
        for f in &all {
            assert_eq!(f.ndec, 3, "{name}");
            assert!(!f.box_was_generated, "{name}");
            // Three decimals in, three decimals out: the values survive exactly.
            let mut again = gro::read_conf(rewrite(f).as_bytes()).unwrap();
            if f.title.is_empty() {
                assert_eq!(again.title, "gromacs-rs");
                again.title.clear();
            }
            assert_eq!(&again, f, "{name}");
            frames += 1;
        }
    }
    assert!(frames >= 9, "{frames}");
}

#[test]
fn known_content_of_spc2() {
    let f = gro::read_conf(&load("spc2.gro")).unwrap();
    assert_eq!(f.atoms.len(), 6);
    let names: Vec<&str> = f.atoms.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(names, ["OW", "HW1", "HW2", "OW", "HW1", "HW2"]);
    assert!(f.atoms.iter().all(|a| a.resname == "SOL"));
    assert_eq!(f.residue_indices(), [0, 0, 0, 1, 1, 1]);
    assert_eq!(f.atoms[3].resnr, 2);
    assert_eq!(f.box_[0][0], 3.01);
    // Written in the standard layout, it reads back to the same values.
    let text = rewrite(&f);
    assert!(text.contains("    2SOL    HW1    5   1.498   1.495   0.784"), "{text}");
    assert!(text.ends_with("   3.01000   3.01000   3.01000\n"), "{text}");
}

#[test]
fn trajectory_frames_carry_time_and_step_in_the_title() {
    let frames = gro::read_frames(&load("spc2-traj.gro")).unwrap();
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].time(), Some(0.0));
    assert_eq!(frames[1].time(), Some(1.0));
    assert!(frames.iter().all(|f| f.atoms.len() == 6));
    let mut f = frames[0].clone();
    f.title = "Protein t= 12.50000 step= 6250".to_owned();
    assert_eq!((f.time(), f.step()), (Some(12.5), Some(6250)));
    f.title = "no time here, step=x".to_owned();
    assert_eq!((f.time(), f.step()), (None, None));
}

#[test]
fn formatting_of_awkward_values() {
    let atoms = vec![
        gro::GroAtom { resnr: 100_001, resname: "LONGNAME".into(), name: "ATOMNAME".into() },
        gro::GroAtom { resnr: -7, resname: "é".into(), name: String::new() },
    ];
    let x = [[1.0005, -0.0004, 12345.678], [f32::INFINITY, f32::NAN, -0.0]];
    let mut out = String::new();
    gro::write_conf(
        &mut out,
        "",
        &atoms,
        &x,
        None,
        &[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.0, 3.0]],
    )
    .unwrap();
    let expected = "gromacs-rs\n    2\n    1LONGNATOMN    1   1.000  -0.00012345.678\n   -7é            2     inf     nan  -0.000\n   1.00000   2.00000   3.00000   0.00000   0.00000   0.00000   0.00000   0.50000   0.00000\n";
    assert_eq!(out, expected);
    assert!(matches!(
        gro::write_conf(&mut out, "t", &atoms, &x[..1], None, &[[0.0; 3]; 3]),
        Err(GmxError::InconsistentInput(_))
    ));
}

#[test]
fn malformed_files_are_errors() {
    let good = "t\n2\n    1SOL     OW    1   0.126   1.624   1.679\n    1SOL    HW1    2   0.190   1.661   1.747\n   1.0 1.0 1.0\n";
    assert!(gro::read_conf(good.as_bytes()).is_ok());
    let cases = [
        ("", "shorter than two"),
        ("only a title\n", "shorter than two"),
        ("t\nmany\n", "number of atoms"),
        ("t\n-1\n", "negative"),
        ("t\n2\n    1SOL     OW    1   0.126   1.624   1.679\n", "Unexpected end"),
        ("t\n1\n    1SOL     OW    1   0.126   1.624\n", "Invalid line"),
        ("t\n1\n    1SOL     OW    1   0126    1624    1679    extra\n", "does not contain a '.'"),
        ("t\n1\n    1SOL     OW    1   0.126    1.624   1.679 \n", "not consistent"),
        ("t\n1\n    1SOL     OW    1   0.126   x.624   1.679\n", "fixed format"),
        ("t\n1\n    1SOL     OW    1   0.1 6   1.624   1.679\n", "fixed format"),
        ("t\n999999999\n", "Unexpected end"),
    ];
    for (text, needle) in cases {
        let err = gro::read_conf(text.as_bytes()).unwrap_err();
        assert!(
            matches!(&err, GmxError::InvalidInput(m) if m.contains(needle)),
            "{text:?}: {err:?}"
        );
    }
    // A second frame of another size.
    let two = format!("{good}t\n1\n    1SOL     OW    1   0.126   1.624   1.679\n 1 1 1\n");
    assert!(gro::read_frames(two.as_bytes()).is_err());
    let mut r = GroReader::new(two.as_bytes());
    assert_eq!(r.read_frame().unwrap().unwrap().atoms.len(), 2);
    assert_eq!(r.read_frame().unwrap().unwrap().atoms.len(), 1);
    assert!(r.read_frame().unwrap().is_none());
    // A missing or bad box line gives a box around the coordinates.
    for tail in ["", "garbage\n", "1.0 2.0\n"] {
        let text = format!("{}{tail}", &good[..good.len() - 15]);
        let f = gro::read_conf(text.as_bytes()).unwrap();
        assert!(f.box_was_generated, "{tail:?}");
        assert_eq!(f.box_[0][0], 0.190_f32 - 0.126_f32);
        assert_eq!(f.box_[1][0], 0.0);
    }
}

#[test]
fn random_damage_never_panics() {
    let mut g = Gen::new(0x9_1001);
    let good = load("4water.gro");
    for _ in 0..30_000 {
        let mut bad = good.clone();
        for _ in 0..1 + g.below(4) {
            let at = g.below(bad.len() as u64) as usize;
            match g.below(3) {
                0 => bad[at] = g.pick(b" .\n\r\t0-9eEx\0\xff"),
                1 => {
                    bad.remove(at);
                }
                _ => bad.insert(at, g.pick(b" .1\n")),
            }
        }
        let _ = gro::read_frames(&bad);
    }
}

/// Malformed numbers in the box are read as glibc reads them, on every platform (F-46).
#[test]
fn unfinished_numbers_in_the_box() {
    let nan = f32::NAN;
    for (line, want) in [
        ("1 2 3 4 5 6 7 8e 9", [[1.0, 4.0, 5.0], [6.0, 2.0, 7.0], [8.0, 9.0, 3.0]]),
        ("1 2 3 4 5 6 7 8 0x", [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]),
        ("1 2 0x", [[0.0; 3]; 3]),
        ("1 2 infi 4", [[0.0; 3]; 3]),
        ("1 2 nan(1) 4 5 6 7 8 9", [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, nan]]),
    ] {
        let text = format!("t\n1\n    1SOL     OW    1   0.126   1.624   1.679\n{line}\n");
        let frame = gro::read_conf(text.as_bytes()).unwrap();
        for (a, b) in frame.box_.iter().flatten().zip(want.iter().flatten()) {
            assert!(a == b || (a.is_nan() && b.is_nan()), "{line}: {:?}", frame.box_);
        }
    }
}
