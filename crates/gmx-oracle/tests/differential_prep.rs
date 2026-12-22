// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of the preparation tools against the pinned GROMACS.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use gmx_core::GmxError;
use gmx_oracle::prep as oracle;
use gmx_prep::cpp::Preprocessor;
use gmx_testkit::Gen;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn library() -> PathBuf {
    repo().join("vendors/gromacs/share/top")
}

fn files_with(dir: &Path, extension: &str, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files_with(&path, extension, out);
        } else if path.extension().is_some_and(|e| e == extension) {
            out.push(path);
        }
    }
    out.sort();
}

/// What `oracle::preprocess` gives, from the port. `None` where GROMACS has no result.
fn preprocess(path: &Path, options: &[&str], names: &[&str]) -> Option<String> {
    let mut p = Preprocessor::open(path, options, &[library()]).ok()?;
    let mut s = String::new();
    loop {
        match p.next_line() {
            Ok(None) => break,
            Ok(Some(line)) => {
                let line = String::from_utf8_lossy(&line);
                let file = p.current_file().display();
                writeln!(s, "{file}:{}:{line}", p.current_line_number()).unwrap();
            }
            Err(GmxError::InvalidInput(m))
                if m.len() < 200 && !m.starts_with("Line") && !m.starts_with("Too") =>
            {
                writeln!(s, "! {m}").unwrap();
            }
            Err(_) => return None,
        }
    }
    for name in names {
        match p.find_define(name) {
            Some(v) => writeln!(s, "{name}={}", String::from_utf8_lossy(v)).unwrap(),
            None => writeln!(s, "{name} undefined").unwrap(),
        }
    }
    s += &p.unused_defines_warning().unwrap_or_default();
    Some(s)
}

/// Compares the two texts; the order of the unused macros is unspecified in GROMACS.
fn assert_same(ours: &str, theirs: &str, case: &str) {
    if ours == theirs {
        return;
    }
    let sorted = |s: &str| {
        let start = s.find("The following macros").unwrap_or(s.len());
        let mut names: Vec<_> = s[start..].lines().map(str::to_owned).collect();
        names.sort();
        (s[..start].to_owned(), names)
    };
    let (ours, theirs) = (sorted(ours), sorted(theirs));
    for (n, (a, b)) in ours.0.lines().zip(theirs.0.lines()).enumerate() {
        assert_eq!(a, b, "line {n}, {case}");
    }
    assert!(ours == theirs, "{case}: {} and {} bytes", ours.0.len(), theirs.0.len());
}

#[test]
fn topologies_of_gromacs_are_preprocessed_identically() {
    let mut files = Vec::new();
    files_with(&repo().join("vendors/gromacs/src"), "top", &mut files);
    files_with(&library(), "itp", &mut files);
    let names = ["_FF_OPLS", "FLEXIBLE", "gb_2", "HEAVY_H", "POSRES_FC"];
    let mut compared = 0;
    for file in &files {
        for options in [&["-DFLEXIBLE", "-DPOSRES", "-DUNUSED=3"][..], &["-DHEAVY_H"][..]] {
            let Some(ours) = preprocess(file, options, &names) else {
                continue;
            };
            // SAFETY: the port has read all the files, without the errors GROMACS ends at.
            let theirs =
                unsafe { oracle::preprocess(&library(), &repo(), file, options, &names) }.unwrap();
            assert_same(&ours, &theirs, &file.display().to_string());
            compared += 1;
        }
    }
    println!("{compared} of {} runs compared", 2 * files.len());
    assert!(compared > 300, "{compared}");
}

fn random_line(g: &mut Gen) -> String {
    let words = ["A", "B", "AB", "A_1", "BA", "C", "x", "1.5", "AA", "ABAB", "-", ";", "C+A"];
    let mut text = String::new();
    for _ in 0..g.below(6) {
        text += g.pick(&words);
        text += g.pick(&[" ", " ", "", "\t", "  "]);
    }
    let name = g.pick(&["A", "B", "AB", "C", "A_1", "BA"]);
    match g.below(20) {
        0..=2 => format!("#define {name} {text}"),
        3 => format!(" # define\t{name}"),
        4 => format!("#undef {name} "),
        5 | 6 => format!("#ifdef {name}"),
        7 => format!("#ifndef {name}{}", g.pick(&["", "  ", " x"])),
        8 | 9 => "#else".to_owned(),
        10..=12 => g.pick(&["#endif", "  #endif ; x", "# endif"]).to_owned(),
        13 => g
            .pick(&[
                "#include \"sub/one.itp\"",
                "#include <sub/two.itp> x",
                "#include \"two.itp",
                "#include \"here.itp\"",
                "#include <deep/three.itp>",
            ])
            .to_owned(),
        14 => g
            .pick(&["#include", "#include one", "#", "#define", "#undef", "#ifdef", "#if A", "#x"])
            .to_owned(),
        _ => text,
    }
}

#[test]
fn random_files_are_preprocessed_identically() {
    let dir = std::env::temp_dir().join(format!("gmx-rs-prep-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("sub/deep")).unwrap();
    std::fs::create_dir_all(dir.join("inc")).unwrap();
    let names = ["A", "B", "AB", "C", "A_1", "BA"];
    let files =
        ["main.top", "here.itp", "sub/one.itp", "sub/two.itp", "sub/deep/three.itp", "inc/two.itp"];
    let mut g = Gen::new(20_261_222);
    let (mut compared, mut errors) = (0, 0);
    for case in 0..3000 {
        for file in files {
            let mut text = String::new();
            // Few includes in the included files, or they would include each other forever.
            for _ in 0..g.below(if file == "main.top" { 25 } else { 10 }) {
                let line = random_line(&mut g);
                if file == "main.top" || !line.contains("include") || g.chance(0.2) {
                    text += &line;
                    text += g.pick(&["\n", "\n", "\n", "\r\n"]);
                }
            }
            if g.chance(0.2) {
                text.pop();
            }
            std::fs::write(dir.join(file), text).unwrap();
        }
        let options: Vec<&str> = [
            "-Iinc", "-Isub", "-Iinc", "-DA", "-DB=x", "-DC=A B", "-DA=2", "-DAB=", "-v",
            "-DBA=B=C",
        ]
        .into_iter()
        .filter(|_| g.chance(0.4))
        .collect();
        let path = dir.join("main.top");
        let Some(ours) = preprocess(&path, &options, &names) else {
            continue;
        };
        errors += usize::from(ours.contains("! "));
        // SAFETY: as above.
        let theirs =
            unsafe { oracle::preprocess(&library(), &dir, &path, &options, &names) }.unwrap();
        assert_same(&ours, &theirs, &format!("case {case} {options:?} in {}", dir.display()));
        compared += 1;
    }
    std::fs::remove_dir_all(&dir).unwrap();
    println!("{compared} compared, {errors} with errors");
    assert!(compared > 1500 && errors > 300, "{compared} {errors}");
}
