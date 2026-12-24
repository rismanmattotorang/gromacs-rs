// SPDX-License-Identifier: LGPL-2.1-or-later
//! The program `gmx editconf` and its files. `gmx-oracle` compares its results with GROMACS.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use gmx_io::gro;

fn upstream(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendors/gromacs").join(path)
}

#[test]
fn structures_are_changed() {
    // The force fields and the peptide are files of GROMACS.
    if !upstream("share/top").is_dir() {
        assert!(std::env::var_os("GMX_ORACLE_REQUIRED").is_none(), "GROMACS is not fetched");
        return;
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("editconf");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let run = |args: &str, input: &str| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_gmx"))
            .current_dir(&dir)
            .env("GMXLIB", upstream("share/top"))
            .arg("editconf")
            .args(args.split_whitespace())
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // It may end before it reads anything.
        let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
        let out = child.wait_with_output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let peptide = upstream("src/gromacs/gmxpreprocess/tests/A.pdb");
    std::fs::copy(peptide, dir.join("a.pdb")).unwrap();

    // The default names, a box around the peptide and the same in another format.
    let (done, text) = run("-f a.pdb -bt o -d 1 -o conf", "");
    assert!(done && text.contains("new box angles  :  70.53 109.47  70.53 (degrees)"), "{text}");
    let (done, text) = run("", "");
    assert!(done, "{text}");
    let [conf, out] = ["conf.gro", "out.gro"].map(|n| gro::read_file(&dir.join(n)).unwrap());
    assert!(out.box_[2][2] > 2.0 && conf.box_ == out.box_ && conf.x == out.x);

    // One group of the default ones.
    let (done, text) = run("-ndef -resnr 5 -quiet", "nothing\nC-alpha\n");
    assert!(done && text.contains("No such group 'nothing'"), "{text}");
    let out = gro::read_file(&dir.join("out.gro")).unwrap();
    assert!(out.atoms.iter().all(|a| a.name == "CA") && out.atoms[0].resnr == 5);
    assert!(out.atoms.len() > 1);

    let (done, text) = run("-ndef -legend", "0\n");
    assert!(!done && text.contains("cannot do bfactors with an index group"), "{text}");

    for (name, content) in
        [("zero.dat", "2\n1 0\n2 0\n"), ("far.dat", "1\n9999 3\n"), ("short.dat", "2\n1 3\n")]
    {
        std::fs::write(dir.join(name), content).unwrap();
    }
    for (args, message) in [
        ("-bt x", "is triclinic, cubic, dodecahedron or octahedron"),
        ("-grasp", "should be a .pdb file"),
        ("-conect", "should be a .pdb file"),
        ("-mead", "should be a .tpr file"),
        ("-visbox 1", "with a pdb file"),
        ("-visbox 1 -ndef", "box with index groups"),
        ("-princ", "Cannot read from input"),
        ("-o x.pdb -bf zero", "all zero"),
        ("-o x.pdb -bf far -atom", "B-factor for atom 9999"),
        ("-o x.pdb -bf short", "Cannot read string"),
        ("-o x.xtc", "not that of a structure file"),
        ("-f none", "none.gro"),
    ] {
        let (done, text) = run(args, "");
        assert!(!done && text.contains(message), "{args}: {text}");
    }
}
