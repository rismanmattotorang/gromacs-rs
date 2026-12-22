// SPDX-License-Identifier: LGPL-2.1-or-later
//! The program `gmx solvate` and its files. `gmx-oracle` compares the systems with GROMACS.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use gmx_io::gro;

fn upstream(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendors/gromacs").join(path)
}

fn gmx(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gmx"))
        .current_dir(dir)
        .env("GMXLIB", upstream("share/top"))
        .env_remove("GMX_MAXBACKUP")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn a_box_is_filled_and_can_be_simulated() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("solvate");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let run = |args: &[&str]| {
        let out = gmx(&dir, args);
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        (out.status.success(), text)
    };
    let read = |name: &str| gro::read_file(&dir.join(name)).unwrap();

    // The solvent comes from the library, or a file of that name here.
    let (done, text) = run(&["solvate", "-box", "2", "-o", "water"]);
    assert!(done && text.contains("Density                :     826.409 (g/l)"), "{text}");
    assert_eq!(read("water.gro").atoms.len(), 663);
    let (done, text) = run(&["solvate", "-box", "2", "2", "2.5", "-maxsol", "100"]);
    assert!(done, "{text}");
    assert_eq!(read("out.gro").atoms.len(), 300);

    let topology = "#include \"oplsaa.ff/forcefield.itp\"\n#include \"oplsaa.ff/spce.itp\"\n\
                    [ system ]\nMore\n[ molecules ]\nSOL 100\n";
    std::fs::write(dir.join("topol.top"), topology).unwrap();
    let args = ["solvate", "-cp", "out", "-p", "-o", "full", "-quiet"];
    let (done, text) = run(&args);
    assert!(done && !text.contains("Density"), "{text}");
    let added = read("full.gro").atoms.len() / 3 - 100;
    let new = std::fs::read_to_string(dir.join("topol.top")).unwrap();
    let end = format!("More in water\n[ molecules ]\nSOL 100\nSOL             {added:5}\n");
    assert!(added > 50 && new.ends_with(&end), "{new}");
    assert_eq!(std::fs::read_to_string(dir.join("#topol.top.1#")).unwrap(), topology);
    std::fs::write(dir.join("grompp.mdp"), "rcoulomb = 0.8\nrvdw = 0.8\nrlist = 0.8\n").unwrap();
    let (done, text) = run(&["grompp", "-c", "full"]);
    assert!(done, "{text}");

    for (args, message) in [
        (&["solvate"][..], "a box size (-box) must be specified"),
        (&["solvate", "-box", "1", "2"], "needs 1 or 3 numbers"),
        (&["solvate", "-box", "0"], "Undefined solute box"),
        (&["solvate", "-box", "2", "-cs", "none"], "none.gro not found"),
    ] {
        let (done, text) = run(args);
        assert!(!done && text.contains(message), "{text}");
    }
}
