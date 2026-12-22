// SPDX-License-Identifier: LGPL-2.1-or-later
//! `gmx pdb2gmx` against the reference data of the tests of GROMACS
//! (`gmxpreprocess/tests/pdb2gmx.cpp`): the same topologies for the same structures.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

/// The names in a directory by how the tests write them: only with letters and digits.
fn names(dir: &Path, ending: &str) -> Vec<(String, String)> {
    let files = std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().file_name());
    let files = files.map(|f| f.into_string().unwrap()).filter(|f| f.ends_with(ending));
    files.map(|f| (f.replace(['-', '.'], ""), f)).collect()
}

/// The lines of a file but those that tell how it was made. The reference data has no blanks
/// at the ends of lines.
fn lines(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|l| !l.starts_with(";\t"))
        .map(str::trim_end)
        .filter(|l| *l != ";")
        .collect()
}

/// The part of a text between two others.
fn between<'a>(text: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let rest = &text[text.find(start)? + start.len()..];
    Some(&rest[..rest.find(end)?])
}

#[test]
fn topologies_are_those_of_the_reference_data() {
    let tests = repo().join("vendors/gromacs/src/gromacs/gmxpreprocess/tests");
    let library = repo().join("vendors/gromacs/share/top");
    let (inputs, force_fields) = (names(&tests, ".pdb"), names(&library, ".ff"));
    let full = |list: &[(String, String)], short: &str| {
        list.iter().find(|(s, _)| s == short).map(|(_, name)| name.clone()).unwrap()
    };
    let mut references: Vec<PathBuf> =
        std::fs::read_dir(tests.join("refdata")).unwrap().map(|f| f.unwrap().path()).collect();
    references.sort();
    let base = Path::new(env!("CARGO_TARGET_TMPDIR")).join("pdb2gmx-reference");
    let _ = std::fs::remove_dir_all(&base);
    let mut num_files = 0;
    for path in references {
        let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
        let Some((_, case)) = name.split_once("_Pdb2gmxTest_Runs_ff_") else { continue };
        // Such as oplsaa_tip3p_vsite_h_id_or_ter_merge_no_Apdb_format_gro_match_file.
        let (force_field, rest) = case.split_once('_').unwrap();
        let (water, rest) = rest.split_once("_vsite_").unwrap();
        let (sites, rest) = rest.split_once('_').unwrap();
        let (split, rest) = rest.split_once("_merge_").unwrap();
        let (merge, rest) = rest.split_once('_').unwrap();
        let (input, rest) = rest.split_once("_format_").unwrap();
        let (format, _) = rest.split_once('_').unwrap();

        let dir = base.join(&name);
        std::fs::create_dir_all(&dir).unwrap();
        let force_field = full(&force_fields, &format!("{force_field}ff"));
        let output = Command::new(env!("CARGO_BIN_EXE_gmx"))
            .current_dir(&dir)
            .env("GMXLIB", &library)
            .args(["pdb2gmx", "-ignh", "-ff", force_field.trim_end_matches(".ff")])
            .args(["-water", water, "-vsite", sites, "-chainsep", split, "-merge", merge])
            .args(["-o", &format!("conf.{format}"), "-f"])
            .arg(tests.join(full(&inputs, input)))
            .output()
            .unwrap();
        assert!(output.status.success(), "{name}: {}", String::from_utf8_lossy(&output.stderr));

        let reference = std::fs::read_to_string(&path).unwrap();
        for part in reference.split("<File Name=\"").skip(1) {
            let file = match part.split_once('"').unwrap().0 {
                "-o" => format!("conf.{format}"),
                "-p" => "topol.top".to_owned(),
                other => other.to_owned(),
            };
            let ours = std::fs::read_to_string(dir.join(&file)).unwrap();
            if let Some(count) = between(part, "<Int Name=\"Number of atoms\">", "<") {
                assert_eq!(ours.lines().nth(1).unwrap().trim(), count, "{name}");
                continue;
            }
            let theirs = between(part, "<![CDATA[\n", "]]>").unwrap();
            // The files have other directories and the name of the test.
            let theirs = theirs.replace(&format!("{name}_"), "");
            let ours = ours.replace(&format!("{}/", library.display()), "");
            for (i, (a, b)) in lines(&ours).iter().zip(lines(&theirs)).enumerate() {
                assert_eq!(*a, b, "{name}, {file}, line {}", i + 1);
            }
            assert_eq!(lines(&ours).len(), lines(&theirs).len(), "{name}, {file}");
            num_files += 1;
        }
    }
    assert!(num_files > 120, "{num_files}");
}
