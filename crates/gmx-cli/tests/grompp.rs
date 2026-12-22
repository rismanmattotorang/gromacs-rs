// SPDX-License-Identifier: LGPL-2.1-or-later
//! The program `gmx grompp` and its files, also against those of upstream
//! (`tests/refdata/runs`). `gmx-oracle` compares many more with GROMACS itself.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use gmx_io::{gro, tpr};
use gmx_testkit::refdata;

fn upstream(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendors/gromacs").join(path)
}

/// An empty directory that is removed at the end of the test.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("grompp-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    /// Runs `gmx grompp` for a system that GROMACS tests with.
    fn grompp(&self, system: &str, parameters: &str, more: &str) -> Output {
        std::fs::write(self.0.join("grompp.mdp"), parameters).unwrap();
        let system = upstream(&format!("src/testutils/simulationdatabase/{system}"));
        Command::new(env!("CARGO_BIN_EXE_gmx"))
            .current_dir(&self.0)
            .env("GMXLIB", upstream("share/top"))
            .env_remove("GMX_MAXBACKUP")
            .args(["grompp", "-c"])
            .arg(system.with_extension("gro"))
            .arg("-p")
            .arg(system.with_extension("top"))
            .args(more.split_whitespace())
            .output()
            .unwrap()
    }

    fn has(&self, name: &str) -> bool {
        self.0.join(name).exists()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

/// The parameters that all runs in `generate.sh` have.
const COMMON: &str = "
dt = 0.002\nnstxout = 20\nnstvout = 20\nverlet-buffer-tolerance = -1
rlist = 0.9\nrcoulomb = 0.8\nrvdw = 0.8\ncoulombtype = Reaction-Field\nepsilon-rf = 0
gen-temp = 300\ngen-seed = 1993\nld-seed = 1993\nref-t = 300\ntau-t = 0.1
tc-grps = System\ntau-p = 1\nref-p = 1\ncompressibility = 4.5e-5\ncontinuation = yes
tcoupl = v-rescale\n";

#[test]
fn input_files_are_those_of_upstream() {
    let dir = Scratch::new("same");
    let runs = [
        (
            "md-continuation",
            "integrator = md\npcoupl = c-rescale\nnsttcouple = 5\nnstpcouple = 5\n\
             nstcalcenergy = 5\nnstenergy = 5\ninit-step = 3\nnsteps = 17\nnstlog = 10\n\
             nstcomm = 10",
        ),
        (
            "vv-continuation",
            "integrator = md-vv\nnsttcouple = 4\nnstcalcenergy = 6\nnstenergy = 6\nnstlog = 5\n\
             nstcomm = 7\npcoupl = berendsen\nnstpcouple = 3\nnsteps = 20",
        ),
    ];
    let index = upstream("src/testutils/simulationdatabase/spc216.ndx");
    std::fs::copy(index, dir.0.join("index.ndx")).unwrap();
    for (name, parameters) in runs {
        let out = dir.grompp("spc216", &format!("{COMMON}{parameters}\n"), "-maxwarn 20 -n");
        assert!(out.status.success(), "{}", text(&out));
        let theirs = std::fs::read(refdata::path(&format!("runs/{name}.tpr"))).unwrap();
        let version = tpr::read_header(&theirs).unwrap().version_string;
        let ours = tpr::read_file(dir.0.join("topol.tpr")).unwrap();
        assert!(ours.header.version_string.starts_with("VERSION gromacs-rs "));
        let ours = tpr::write(&ours, version.strip_prefix("VERSION ").unwrap()).unwrap();
        assert!(ours == theirs, "{name}");
    }
    // The files of the first run are still there.
    assert!(dir.has("#topol.tpr.1#") && dir.has("#mdout.mdp.1#"));

    // The parameters that are written give the same input.
    let first = std::fs::read(dir.0.join("topol.tpr")).unwrap();
    std::fs::rename(dir.0.join("mdout.mdp"), dir.0.join("again.mdp")).unwrap();
    let out = dir.grompp("spc216", "", "-maxwarn 20 -n index -f again -o again");
    assert!(out.status.success(), "{}", text(&out));
    assert!(std::fs::read(dir.0.join("again.tpr")).unwrap() == first);
}

#[test]
fn a_run_can_be_prepared_and_simulated() {
    let dir = Scratch::new("run");
    let parameters = "nsteps = 2\ncoulombtype = PME\nrcoulomb = 0.8\nrvdw = 0.8\nrlist = 0.9\n\
                      verlet-buffer-tolerance = -1\ngen-vel = yes\ntcoupl = v-rescale\n\
                      tc-grps = System\ntau-t = 1\nref-t = 300\nimd-group = SOL\n";
    let out = dir.grompp("spc216", parameters, "-pp -imd group");
    assert!(out.status.success(), "{}", text(&out));
    let all = std::fs::read_to_string(dir.0.join("processed.top")).unwrap();
    assert!(all.contains("[ atomtypes ]") && !all.contains("#include"));
    let group = gro::read_conf(&std::fs::read(dir.0.join("group.gro")).unwrap()).unwrap();
    let input = tpr::read_file(dir.0.join("topol.tpr")).unwrap();
    assert_eq!((group.x.len(), group.v.len()), (648, 648));
    let v = input.state.v.unwrap();
    assert!(v.iter().zip(&group.v).all(|(a, b)| (a[0] - b[0]).abs() < 1e-4));
    // Seeds that are not given differ from run to run.
    let seed = |input: Option<tpr::InputRec>| input.unwrap().ld_seed;
    assert!(dir.grompp("spc216", parameters, "-o other").status.success());
    let other = tpr::read_file(dir.0.join("other.tpr")).unwrap();
    assert_ne!(seed(input.ir), seed(other.ir));

    let parameters = parameters.replace("imd-group = SOL\n", "");
    assert!(dir.grompp("spc216", &parameters, "-o short").status.success());
    let mdrun = Command::new(env!("CARGO_BIN_EXE_gmx"))
        .current_dir(&dir.0)
        .args(["mdrun", "-s", "short"])
        .output()
        .unwrap();
    assert!(mdrun.status.success() && dir.has("confout.gro"), "{}", text(&mdrun));
}

#[test]
fn mistakes_are_reported() {
    let dir = Scratch::new("mistakes");
    let warns = "tcoupl = berendsen\ntc-grps = System\ntau-t = 1\nref-t = 300\n";
    for (parameters, more, expected) in [
        ("integrator = none", "", "Invalid enum 'none'"),
        (warns, "", "Too many warnings (1)"),
        ("tc-grps = Nobody\ntau-t = 1\nref-t = 1\ntcoupl = v-rescale", "", "Group Nobody"),
        ("", "-n missing", "missing.ndx"),
        ("", "-t missing.trr", "missing.trr"),
        ("", "-x", "unknown option"),
        ("", "-maxwarn many", "not a number"),
        ("pull = yes", "", "should contain 2 pull group indices"),
        ("awh = yes", "", "NotImplemented"),
        ("colvars-active = yes", "", "NotImplemented"),
    ] {
        let out = dir.grompp("spc2", parameters, more);
        let said = text(&out);
        assert!(!out.status.success() && said.contains(expected), "{parameters} {more}: {said}");
        assert!(!dir.has("topol.tpr"));
    }
    let out = dir.grompp("argon12", "", "-p other");
    assert!(!out.status.success());
}
