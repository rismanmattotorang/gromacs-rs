// SPDX-License-Identifier: LGPL-2.1-or-later
//! Differential tests: `gmx_io::gro` against `gmx_gro_read_conf` / `write_conf_p` of
//! the C++ oracle. Tolerance class T0: floats bitwise, text byte for byte.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use gmx_io::gro::{self, GroAtom, GroFrame};
use gmx_oracle::oracle::{self, OracleConf};
use gmx_testkit::cmp::{assert_bits_eq, flat};
use gmx_testkit::{Gen, boxes};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gmx-rs-gro-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

fn assert_same(ours: &GroFrame, theirs: &OracleConf, label: &dyn std::fmt::Debug) {
    assert_eq!(ours.title, theirs.title, "{label:?}");
    assert_eq!(ours.atoms.len(), theirs.x.len(), "{label:?}");
    let resind: Vec<i32> = ours.residue_indices().iter().map(|r| *r as i32).collect();
    assert_eq!(resind, theirs.resind, "{label:?}");
    assert_eq!(resind.last().map_or(0, |r| r + 1), theirs.nres, "{label:?}");
    for (i, a) in ours.atoms.iter().enumerate() {
        assert_eq!(
            (a.resnr, a.resname.as_str(), a.name.as_str()),
            (theirs.resnr[i], theirs.resnames[i].as_str(), theirs.names[i].as_str()),
            "{label:?} atom {i}"
        );
    }
    assert_bits_eq(&flat(&ours.x), &flat(&theirs.x), label);
    assert_bits_eq(&flat(&ours.v), &flat(theirs.v.as_ref().unwrap()), label);
    assert_bits_eq(&flat(&ours.box_), &flat(&theirs.box_), label);
}

fn check_file(path: &Path) -> GroFrame {
    let ours = gro::read_file(path).unwrap();
    // SAFETY: the port has just parsed the file without error, and all names in the
    // format are at most five bytes.
    let theirs = unsafe { oracle::gro_read(path) }.unwrap();
    assert_same(&ours, &theirs, &path);
    ours
}

#[test]
fn upstream_files_are_read_identically() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendors/gromacs/src/testutils/simulationdatabase");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "gro"))
        .collect();
    files.sort();
    let mut atoms = 0;
    for path in &files {
        atoms += check_file(path).atoms.len();
    }
    println!("gro: {} upstream files, {atoms} atoms read identically", files.len());
    assert!(files.len() >= 30 && atoms > 20_000);
}

fn random_name(g: &mut Gen, max: u64) -> String {
    const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'*+-";
    (0..1 + g.below(max)).map(|_| g.pick(CHARS) as char).collect()
}

#[test]
fn files_written_by_both_are_identical_and_read_back_identically() {
    let mut g = Gen::new(0x9_0001);
    let mut total = 0;
    for case in 0..120 {
        let natoms = g.pick(&[0usize, 1, 2, 3, 30, 300]);
        let mut atoms = Vec::new();
        let mut resind = Vec::new();
        let (mut resnr, mut resname, mut index) =
            (g.int(-3, 200_000) as i32, random_name(&mut g, 7), 0);
        for i in 0..natoms {
            if i > 0 && g.chance(0.3) {
                index += 1;
                resnr += g.int(0, 3) as i32;
                resname = random_name(&mut g, 7);
            }
            resind.push(index);
            atoms.push(GroAtom { resnr, resname: resname.clone(), name: random_name(&mut g, 7) });
        }
        // Values around rounding ties, large values that overflow the columns, and
        // non-finite values.
        let value = |g: &mut Gen| match g.below(12) {
            0 => (g.int(-9000, 9000) as f32 + 0.5) / 1000.0,
            1 => g.f32(-1.0e6, 1.0e6),
            2 => g.pick(&[f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1.0e-7, -1.0e-7]),
            _ => g.f32(-30.0, 30.0),
        };
        let x: Vec<[f32; 3]> =
            (0..natoms).map(|_| [value(&mut g), value(&mut g), value(&mut g)]).collect();
        let v: Option<Vec<[f32; 3]>> = g
            .chance(0.5)
            .then(|| (0..natoms).map(|_| [value(&mut g), value(&mut g), value(&mut g)]).collect());
        let box_ = g.pick(&[
            boxes::rectangular(3.0, 4.0, 5.0),
            boxes::truncated_octahedron(5.0),
            [[0.0; 3]; 3],
            [[1.0e5, 0.0, 0.0], [0.0, -2.5, 0.0], [0.0, 1.0e-7, 3.0]],
        ]);
        let title =
            g.pick(&["Water t=   1.50000 step= 750", "x", "  leading and trailing  ", "t= bad"]);

        let mut text = String::new();
        gro::write_conf(&mut text, title, &atoms, &x, v.as_deref(), &box_).unwrap();
        let path = scratch(&format!("w{case}.gro"));
        let conf = OracleConf {
            title: title.to_owned(),
            resnr: atoms.iter().map(|a| a.resnr).collect(),
            resind,
            resnames: atoms.iter().map(|a| a.resname.clone()).collect(),
            names: atoms.iter().map(|a| a.name.clone()).collect(),
            x,
            v,
            box_,
            nres: 0,
        };
        oracle::gro_write(&path, &conf).unwrap();
        let theirs = std::fs::read(&path).unwrap();
        assert_eq!(text.as_bytes(), theirs.as_slice(), "case {case}\n{text}");

        // Read back with both, when the text is something the reader accepts (huge
        // values break the fixed columns; the port must then refuse it too).
        if let Ok(frame) = gro::read_conf(&theirs) {
            // SAFETY: the port has just parsed the file; names are cut to five bytes.
            let read = unsafe { oracle::gro_read(&path) }.unwrap();
            assert_same(&frame, &read, &case);
            total += 1;
        }
        let _ = std::fs::remove_file(&path);
    }
    println!("gro: 120 files written identically, {total} read back identically");
    assert!(total > 40, "{total}");
}

/// Numbers that end too early (`8e`, `0x`, `infi`) and `nan(1)`: C libraries disagree on
/// what `scanf` makes of them. The port does what glibc does on every platform (F-46), so
/// only there can the oracle be asked. `gmx-io/tests/gro.rs` has them everywhere.
const UNFINISHED: &[&str] = if cfg!(target_env = "gnu") {
    &[
        "1 2 3 4 5 6 7 8e 9\n",
        "1 2 3 4 5 6 7 8 0x\n",
        "1 2 0x\n",
        "1 2 nan(1) 4 5 6 7 8 9\n",
        "1 2 infi 4\n",
    ]
} else {
    &[]
};

/// Hand-made files in the variable-precision and sloppy forms the reader accepts.
#[test]
fn unusual_but_valid_files_are_read_identically() {
    let mut g = Gen::new(0x9_0002);
    let mut count = 0;
    for ndec in 2..=9usize {
        for velocities in [false, true] {
            let natoms = 1 + g.below(40) as usize;
            let w = ndec + 5;
            let mut text = format!("precision {ndec}\n{natoms}\n");
            for i in 0..natoms {
                text.push_str(&format!(
                    "{:5}{:<5}{:>5}{:5}",
                    i / 3 + 1,
                    "RES",
                    format!("A{i}"),
                    i + 1
                ));
                for _ in 0..3 {
                    text.push_str(&format!("{:w$.ndec$}", g.f64(-99.0, 99.0)));
                }
                if velocities {
                    for _ in 0..3 {
                        text.push_str(&format!("{:w$.p$}", g.f64(-9.0, 9.0), p = ndec + 1));
                    }
                }
                text.push('\n');
            }
            let mut boxes = vec![
                "   3.00000   4.00000   5.00000\n",
                "3 4 5 0 0 1 0 2 2\n",
                "3 4\n",
                "not a box\n",
                "1e1 2.5e0 .5 1 2\n",
            ];
            boxes.extend(UNFINISHED);
            text.push_str(g.pick(&boxes));
            let path = scratch(&format!("p{ndec}{velocities}.gro"));
            std::fs::write(&path, &text).unwrap();
            let frame = check_file(&path);
            assert_eq!(frame.ndec, ndec as i32);
            assert_eq!(frame.has_velocities, velocities);
            count += 1;
        }
    }
    // Sloppy name columns, CR-LF line ends, no trailing newline, blank velocities,
    // exponents and tabs inside columns.
    // Columns: 5 residue number, 5 residue name, 5 atom name, 5 atom number, then 8
    // per value.
    let line = |resnr: &str, resname: &str, name: &str, values: &[&str]| {
        let mut l = format!("{resnr:>5}{resname:<5}{name:>5}{:>5}", 1);
        for v in values {
            l.push_str(&format!("{v:>8}"));
        }
        l.push('\n');
        l
    };
    let odd: [String; 5] = [
        "title\r\n 2\r\n    1SOL     OW    1   0.126   1.624   1.679\r\n    1SOL    HW1    2   0.190   1.661   1.747\r\n   1.86206   1.86206   1.86206\r\n".to_owned(),
        "t\n1\n12345ABCDEFGHIJ99999   1.000   2.000   3.000  0.1000  0.2000  0.3000\n 1 1 1".to_owned(),
        // Blank names (the residue name is then taken from further right), exponents,
        // hexadecimal floats, tabs, and text where velocities would be.
        format!(
            "t\n3\n{}{}{}0 0 0\n",
            line("1", "", "Y", &["1.000", "2.000", "3.000"]),
            line("1", "", "", &["-1.000", "-2.000", "-3.000"]),
            line("2", "X", "Q", &["1e0", "2.5e-1", "\t0x1p1", "junk", "0.5"]),
        ),
        format!(
            "velocities missing on later atoms\n2\n{}{} 1 2 3\n",
            line("1", "A", "B", &["0.000", "0.000", "0.000", "1.0000", "2.0000", "3.0000"]),
            line("1", "A", "C", &["0.100", "0.200", "0.300"]),
        ),
        "no atoms\n0\n   1.0 2.0 3.0\n".to_owned(),
    ];
    for (i, text) in odd.iter().enumerate() {
        let path = scratch(&format!("odd{i}.gro"));
        std::fs::write(&path, text).unwrap();
        check_file(&path);
        count += 1;
    }
    println!("gro: {count} unusual files read identically");
}
