// SPDX-License-Identifier: LGPL-2.1-or-later
//! The program `gmx genion` and its files. `gmx-oracle` compares the ions with GROMACS.
//! The cases are those of `gmxpreprocess/tests/genion.cpp`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use gmx_io::gro;

fn upstream(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendors/gromacs").join(path)
}

/// Runs `gmx` in a directory, with a text as its input.
fn gmx(dir: &Path, args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_gmx"))
        .current_dir(dir)
        .env("GMXLIB", upstream("share/top"))
        .env_remove("GMX_MAXBACKUP")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // It may end before it reads anything.
    let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
    child.wait_with_output().unwrap()
}

fn text(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

#[test]
fn ions_take_the_place_of_water() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("genion");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let system = upstream("src/testutils/simulationdatabase/spc216_with_methane");
    let names = [system.with_extension("gro"), system.with_extension("top")];
    let [structure, topology] = names.each_ref().map(|n| n.to_str().unwrap());
    let parameters = "verlet-buffer-tolerance =-1\nrcoulomb=0.5\nrvdw = 0.5\nrlist = 0.5\n";
    std::fs::write(dir.join("grompp.mdp"), parameters).unwrap();
    let made = gmx(&dir, &["grompp", "-c", structure, "-p", topology], "");
    assert!(made.status.success(), "{}", text(&made));
    let read = |name: &str| gro::read_file(&dir.join(name)).unwrap();
    let count = |name: &str, atom: &str| {
        read(name).atoms.iter().filter(|a| a.name == atom && a.resname == atom).count()
    };
    let options = ["genion", "-seed", "1997", "-rmin", "0.6", "-conc"];

    // Nothing to add, and no question.
    let same = gmx(&dir, &[&options[..], &["0.0", "-o", "same"]].concat(), "");
    assert!(same.status.success(), "{}", text(&same));
    assert_eq!(read("same.gro").atoms.len(), 653);

    let old = std::fs::read_to_string(topology).unwrap();
    // Its force field has the ions in a file of their own.
    let water = "#include \"oplsaa.ff/spce.itp\"\n";
    let old = old.replace(water, &format!("{water}#include \"oplsaa.ff/ions.itp\"\n"));
    // Twice, so that the second makes backups.
    for _ in 0..2 {
        std::fs::write(dir.join("topol.top"), &old).unwrap();
        let done = gmx(&dir, &[&options[..], &["1.0", "-p"]].concat(), "nothing\nSOL");
        let printed = text(&done);
        assert!(done.status.success(), "{printed}");
        assert!(printed.contains("Error: No such group 'nothing'"), "{printed}");
        assert_eq!(read("out.gro").atoms.len(), 637);
        assert_eq!((count("out.gro", "NA"), count("out.gro", "CL")), (4, 4));
    }
    assert!(dir.join("#out.gro.1#").exists());
    assert_eq!(std::fs::read_to_string(dir.join("#topol.top.1#")).unwrap(), old);
    let new = std::fs::read_to_string(dir.join("topol.top")).unwrap();
    assert!(
        new.contains("SOL         208\nNA               4\nCL               4\nmethane"),
        "{new}"
    );

    // The new files belong together.
    let made = gmx(&dir, &["grompp", "-c", "out.gro", "-o", "ions"], "");
    assert!(made.status.success(), "{}", text(&made));

    // Too many ions change nothing.
    let failed = gmx(&dir, &["genion", "-np", "200", "-p", "-o", "none"], "SOL");
    assert!(!failed.status.success() && !dir.join("none.gro").exists(), "{}", text(&failed));
    assert_eq!(std::fs::read_to_string(dir.join("topol.top")).unwrap(), new);
}
