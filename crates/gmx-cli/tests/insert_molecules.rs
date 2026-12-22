// SPDX-License-Identifier: LGPL-2.1-or-later
//! The program `gmx insert-molecules` and its files. `gmx-oracle` compares with GROMACS.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::Command;

use gmx_io::gro;

fn upstream(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendors/gromacs").join(path)
}

#[test]
fn molecules_are_inserted() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("insert-molecules");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let run = |args: &str, more: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_gmx"))
            .current_dir(&dir)
            .env("GMXLIB", upstream("share/top"))
            .arg("insert-molecules")
            .args(args.split_whitespace())
            .args(more)
            .output()
            .unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let read = |name: &str| gro::read_file(&dir.join(name)).unwrap();
    std::fs::copy(upstream("share/top/spc216.gro"), dir.join("water.gro")).unwrap();
    let ion = "Ion\n1\n    1NA      NA    1   0.000   0.000   0.000\n   1.0 1.0 1.0\n";
    std::fs::write(dir.join("insert.gro"), ion).unwrap();

    // The number of the option, and that of a concentration.
    let (done, text) = run("-box 3 -nmol 7 -o ions", &[]);
    assert!(done && text.contains("Added 7 molecules (out of 7 requested)"), "{text}");
    assert_eq!(read("ions.gro").atoms.len(), 7);
    let (done, text) = run("-box 3 -nmol 7 -conc 0.5 -o ions", &[]);
    assert!(done && read("ions.gro").atoms.len() == 8, "{text}");

    // At places, with the water in the way removed.
    std::fs::write(dir.join("positions.dat"), "0.2 0.3 0.4\n1 1 1\n").unwrap();
    let (done, text) = run("-f water -ip -rot none -scale 1.2 -replace", &["resname SOL"]);
    assert!(done && text.contains("Replaced "), "{text}");
    let out = read("out.gro");
    let is_ion = |i: &usize| out.atoms[*i].name == "NA";
    let ions: Vec<_> = (0..out.atoms.len()).filter(is_ion).map(|i| out.x[i]).collect();
    assert_eq!(ions, [[0.2, 0.3, 0.4], [1.0, 1.0, 1.0]]);
    assert!(out.atoms.len() < 650);
    let (done, text) = run("-f water -ip -replace", &["name OW HW1 HW2"]);
    assert!(done, "{text}");

    std::fs::write(dir.join("two.dat"), "1 2\n").unwrap();
    std::fs::write(dir.join("empty.dat"), "# 1 2\n").unwrap();
    for (args, more, message) in [
        ("-box 3", &[][..], "Either -nmol or -conc must be larger"),
        ("-nmol 3", &[], "a box size (-box) must be specified"),
        ("-box 3 -nmol 1 -replace all", &[], "only makes sense together"),
        ("-box 3 -nmol 1 -rot x", &[], "is xyz, z or none"),
        ("-box 3 -conc 1e-9", &[], "Very low concentration"),
        ("-box 3 -conc 1e30", &[], "too high"),
        ("-box 3 -ip two", &[], "Expected 3 columns"),
        ("-box 3 -ip empty", &[], "No positions"),
        ("-f water -nmol 1 -replace", &["resname XYZ"], "never matches any atoms"),
        ("-f water -nmol 1 -replace", &["resname SOL and name OW"], "the selection"),
        ("-f water -nmol 1 -replace", &["water"], "the selection"),
    ] {
        let (done, text) = run(args, more);
        assert!(!done && text.contains(message), "{args}: {text}");
    }
}
