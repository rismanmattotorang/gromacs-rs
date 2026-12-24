// SPDX-License-Identifier: LGPL-2.1-or-later
//! The program `gmx mdrun` and its files, also against those of upstream
//! (`tests/refdata/runs`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::process::Command;

use gmx_io::cpt::Checkpoint;
use gmx_io::{edr, gro, trr, xtc};
use gmx_testkit::refdata;

fn input(name: &str) -> PathBuf {
    refdata::path(&format!("runs/{name}"))
}

/// An empty directory that is removed at the end of the test.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("mdrun-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.path(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    fn log(&self, name: &str) -> String {
        String::from_utf8(self.read(name)).unwrap()
    }

    fn names(&self) -> Vec<String> {
        let mut out: Vec<String> = std::fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        out.sort();
        out
    }

    /// Runs `gmx mdrun -s system.tpr` and more; the error message if it fails.
    fn mdrun(&self, system: &str, more: &str) -> Result<String, String> {
        self.mdrun_with(system, &more.split_whitespace().map(str::to_owned).collect::<Vec<_>>())
    }

    fn mdrun_with(&self, system: &str, more: &[String]) -> Result<String, String> {
        self.mdrun_in(system, more, &[])
    }

    /// With variables of the environment.
    fn mdrun_in(
        &self,
        system: &str,
        more: &[String],
        variables: &[(&str, &str)],
    ) -> Result<String, String> {
        let out = Command::new(env!("CARGO_BIN_EXE_gmx"))
            .current_dir(&self.0)
            .envs(variables.iter().copied())
            .args(["mdrun", "-s"])
            .arg(input(&format!("{system}.tpr")))
            .args(more)
            .output()
            .unwrap();
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        let all = text(&out.stdout) + &text(&out.stderr);
        if out.status.success() { Ok(all) } else { Err(all) }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Energies and full trajectories have tests of their own (`gmx-integrate`, `runs.rs`);
/// here it is what the program adds.
#[test]
fn files_are_those_of_upstream() {
    const NAME: &str = "mdrun-files";
    let dir = Scratch::new("files");
    dir.mdrun(NAME, "").unwrap();
    let all = ["confout.gro", "ener.edr", "md.log", "state.cpt", "traj.trr", "traj_comp.xtc"];
    assert_eq!(dir.names(), all);

    let ours = xtc::read_file(&dir.path("traj_comp.xtc")).unwrap();
    let theirs = xtc::read_file(&input(&format!("{NAME}.xtc"))).unwrap();
    assert_eq!(ours.len(), 5);
    assert_eq!(theirs.len(), 5);
    for (a, b) in ours.iter().zip(&theirs) {
        assert_eq!(
            (a.step, a.time, a.precision, a.x.len()),
            (b.step, b.time, b.precision, b.x.len())
        );
        for (a, b) in a.x.iter().flatten().zip(b.x.iter().flatten()) {
            // One unit of the compressed format.
            assert!((a - b).abs() < 1.01 / 2000.0, "{a} {b}");
        }
    }

    let ours = gro::read_file(&dir.path("confout.gro")).unwrap();
    let theirs = gro::read_file(&input(&format!("{NAME}.gro"))).unwrap();
    assert_eq!((&ours.title, &ours.atoms), (&theirs.title, &theirs.atoms));
    let near = |a: &[[f32; 3]], b: &[[f32; 3]], bound: f32| {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
            assert!((a - b).abs() < bound, "{a} {b}");
        }
    };
    near(&ours.x, &theirs.x, 0.0011);
    near(&ours.v, &theirs.v, 0.003);

    let ours = trr::read_file(&dir.path("traj.trr")).unwrap();
    let theirs = trr::read_file(&input(&format!("{NAME}.trr"))).unwrap();
    assert_eq!(ours.len(), theirs.len());
    for (a, b) in ours.iter().zip(&theirs) {
        assert_eq!((a.step, a.time, a.lambda, a.natoms), (b.step, b.time, b.lambda, b.natoms));
        assert_eq!(a.f.is_some(), b.f.is_some());
        near(&a.x.as_ref().unwrap().to_f32(), &b.x.as_ref().unwrap().to_f32(), 1e-5);
        near(&a.v.as_ref().unwrap().to_f32(), &b.v.as_ref().unwrap().to_f32(), 3e-3);
    }

    let ours = edr::EdrFile::read(&dir.path("ener.edr")).unwrap();
    let theirs = edr::EdrFile::read(&input(&format!("{NAME}.edr"))).unwrap();
    assert_eq!(ours.names, theirs.names);
    let steps = |f: &edr::EdrFile| f.frames.iter().map(|f| f.step).collect::<Vec<_>>();
    assert_eq!(steps(&ours), steps(&theirs));

    let end = Checkpoint::read(&dir.path("state.cpt")).unwrap();
    assert_eq!((end.header.step, end.header.simulation_part), (20, 1));
    let files: Vec<&str> = end.output_files.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(files, ["md.log", "traj.trr", "traj_comp.xtc", "ener.edr"]);
}

/// `dhdl.xvg` has the header and the times of upstream; its numbers are compared in `runs.rs`.
#[test]
fn free_energy_goes_to_a_file() {
    const NAME: &str = "fep-restraints";
    let dir = Scratch::new("dhdl");
    dir.mdrun(NAME, "").unwrap();
    let ours = dir.log("dhdl.xvg");
    assert!(ours.starts_with("# Created by "), "{ours}");
    let theirs = std::fs::read_to_string(input(&format!("{NAME}.xvg"))).unwrap();
    let ours: Vec<&str> = ours.lines().filter(|l| !l.starts_with('#')).collect();
    let theirs: Vec<&str> = theirs.lines().collect();
    assert_eq!(ours.len(), theirs.len());
    for (a, b) in ours.iter().zip(&theirs) {
        if b.starts_with('@') {
            assert_eq!(a, b);
        } else {
            assert_eq!(a.split(' ').next(), b.split(' ').next());
        }
    }
    let end = Checkpoint::read(&dir.path("state.cpt")).unwrap();
    assert!(end.output_files.iter().any(|f| f.name == "dhdl.xvg"));
    // The name can be another one, and there is no file when the energy file has the data.
    let dir = Scratch::new("dhdl-name");
    dir.mdrun(NAME, "-nsteps 1 -dhdl other").unwrap();
    assert!(dir.path("other.xvg").exists() && !dir.path("dhdl.xvg").exists());
    let dir = Scratch::new("dhdl-none");
    dir.mdrun("fep-posres", "-nsteps 1").unwrap();
    assert!(!dir.path("dhdl.xvg").exists());
}

/// The files of pulling have the names and headers of upstream; `runs.rs` compares the numbers.
#[test]
fn pulling_goes_to_files() {
    const NAME: &str = "pull-distances";
    let dir = Scratch::new("pull");
    dir.mdrun(NAME, "").unwrap();
    for file in ["pullx.xvg", "pullf.xvg"] {
        let ours = dir.log(file);
        let theirs = std::fs::read_to_string(input(&format!("{NAME}.{file}"))).unwrap();
        let columns = |s: &str| -> Vec<(String, usize)> {
            let lines = s.lines().filter(|l| !l.starts_with('#'));
            lines
                .map(|l| match l.split_once('\t') {
                    Some((time, rest)) => (time.to_owned(), rest.split('\t').count()),
                    None => (l.to_owned(), 0),
                })
                .collect()
        };
        assert_eq!(columns(&ours), columns(&theirs));
    }
    let end = Checkpoint::read(&dir.path("state.cpt")).unwrap();
    let names: Vec<&str> = end.output_files.iter().map(|f| f.name.as_str()).collect();
    assert!(names.ends_with(&["pullx.xvg", "pullf.xvg"]), "{names:?}");
    // With one name for all files, these two get another end.
    let dir = Scratch::new("pull-deffnm");
    dir.mdrun(NAME, "-nsteps 1 -deffnm a.b -noappend").unwrap();
    assert!(dir.path("a.b.part0001_pullx.xvg").exists(), "{:?}", dir.names());
    assert!(dir.path("a.b.part0001_pullf.xvg").exists());
    let dir = Scratch::new("pull-names");
    dir.mdrun(NAME, "-nsteps 1 -deffnm a -px b").unwrap();
    assert!(dir.path("b.xvg").exists() && dir.path("a.xvg").exists());
    let error = dir.mdrun(NAME, "-nsteps 1 -px c -pf c").unwrap_err().to_string();
    assert!(error.contains("Identical pull_x and pull_f output filenames c.xvg"), "{error}");
}

/// A run that ended after a checkpoint goes on from there, and its files are those of the
/// run without interruption, whatever had been written after the checkpoint.
#[test]
fn an_appended_run_gives_the_same_files() {
    for name in ["mdrun-files", "md-nosehoover", "vv-nosehoover", "sd", "cpt-fep", "cpt-pull"] {
        let dir = Scratch::new(&format!("append-{name}"));
        dir.mdrun(name, "-deffnm run -cpt 0 -cpnum").unwrap();
        let files: Vec<String> = dir.names().into_iter().filter(|n| !n.ends_with("cpt")).collect();
        let before: Vec<_> = files.iter().map(|f| dir.read(f)).collect();
        dir.mdrun(name, "-deffnm run -cpi run_step10.cpt").unwrap();
        for (file, before) in files.iter().zip(before) {
            let now = dir.read(file);
            if file == "run.log" {
                let known = &Checkpoint::read(&dir.path("run_step10.cpt")).unwrap().output_files[0];
                let start = usize::try_from(known.offset).unwrap();
                assert_eq!(now[..start], before[..start]);
                let rest = std::str::from_utf8(&now[start..]).unwrap();
                assert!(rest.starts_with("\nRestarting from checkpoint"), "{rest}");
                assert!(rest.contains("Part 2, from step 10, until step 20\n"));
            } else {
                assert!(now == before, "{name}: {file}");
            }
        }
        // The structure is written again, and the one before is kept.
        assert!(dir.path("#run.gro.1#").exists());
    }
}

#[test]
fn new_files_get_the_number_of_the_part() {
    let dir = Scratch::new("parts");
    dir.mdrun("mdrun-files", "-deffnm run -nsteps 10").unwrap();
    // The number of steps on the command line counts from the checkpoint.
    dir.mdrun("mdrun-files", "-deffnm run -cpi -noappend -nsteps 5").unwrap();
    let ending = |e: &str| format!("run.part0002.{e}");
    for e in ["edr", "gro", "log", "trr", "xtc"] {
        assert!(dir.path(&ending(e)).exists(), "{e}");
    }
    assert!(dir.log("run.part0002.log").contains("Part 2, from step 10, until step 15\n"));
    let end = Checkpoint::read(&dir.path("run.cpt")).unwrap();
    assert_eq!((end.header.step, end.header.simulation_part), (15, 2));
    assert_eq!(Checkpoint::read(&dir.path("run_prev.cpt")).unwrap().header.step, 10);
    // Numbered files cannot be appended to: the next part follows without being asked for.
    let error = dir.mdrun("mdrun-files", "-deffnm run -cpi -append").unwrap_err();
    assert!(error.contains("-noappend"), "{error}");
    // Files that are named otherwise than those of the checkpoint are not guessed.
    assert!(dir.mdrun("mdrun-files", "-deffnm other -cpi run.cpt").is_err());
    assert!(!dir.path("other.log").exists());
}

/// The files that are there stay as they are when a run cannot go on.
#[test]
fn changed_files_are_not_appended_to() {
    let dir = Scratch::new("changed");
    dir.mdrun("mdrun-files", "-deffnm run -cpt 0 -cpnum").unwrap();
    let names = dir.names();
    let energies = dir.read("run.edr");
    let trajectory = dir.read("run.trr");

    let mut other = energies.clone();
    other[1000] ^= 1;
    std::fs::write(dir.path("run.edr"), &other).unwrap();
    let go_on = "-deffnm run -cpi run_step10.cpt";
    let error = dir.mdrun("mdrun-files", go_on).unwrap_err();
    assert!(error.contains("run.edr has been replaced or changed"), "{error}");
    assert!(dir.read("run.trr") == trajectory && dir.read("run.edr") == other);

    std::fs::write(dir.path("run.edr"), &energies[..100]).unwrap();
    assert!(dir.mdrun("mdrun-files", go_on).is_err());

    std::fs::remove_file(dir.path("run.edr")).unwrap();
    let error = dir.mdrun("mdrun-files", go_on).unwrap_err();
    assert!(error.contains("run.edr") && error.contains("-noappend"), "{error}");
    std::fs::write(dir.path("run.edr"), &energies).unwrap();

    // Another program has the files open.
    let log = std::fs::File::options().write(true).open(dir.path("run.log")).unwrap();
    #[cfg(unix)]
    rustix::fs::fcntl_lock(&log, rustix::fs::FlockOperation::LockExclusive).unwrap();
    #[cfg(not(unix))]
    log.lock().unwrap();
    let error = dir.mdrun("mdrun-files", go_on).unwrap_err();
    assert!(error.contains("locked"), "{error}");
    assert!(dir.read("run.trr") == trajectory);
    drop(log);

    // The wrong system.
    assert!(dir.mdrun("md-nve", go_on).is_err());
    assert_eq!(dir.names(), names);
    dir.mdrun("mdrun-files", go_on).unwrap();
}

#[test]
fn runs_end_when_they_are_told_to() {
    let dir = Scratch::new("end");
    // No end, but for the time: 0.99 * 0.36 s, seen at the next search for pairs.
    let text = dir.mdrun("md-vrescale", "-nsteps -1 -maxh 0.0001 -cpt -1").unwrap();
    assert!(text.contains("the time is up"), "{text}");
    let end = Checkpoint::read(&dir.path("state.cpt")).unwrap();
    assert!(end.header.step > 0 && end.header.step % 10 == 0);
    // The run is not complete, so there is no final structure.
    assert!(!dir.path("confout.gro").exists());

    let text = dir.mdrun("md-vrescale", "-nsteps 0 -noconfout -deffnm a -v").unwrap();
    assert!(text.contains("step 0\n"), "{text}");
    assert!(dir.path("a.edr").exists());
    assert!(!dir.path("a.gro").exists() && !dir.path("a.cpt").exists());
}

#[test]
fn existing_files_are_backed_up() {
    let dir = Scratch::new("backup");
    dir.mdrun("md-vrescale", "-nsteps 2").unwrap();
    let first = dir.log("md.log");
    // A first part may have -cpi already.
    dir.mdrun("md-vrescale", "-nsteps 1 -cpi none.cpt").unwrap();
    assert_eq!(dir.log("#md.log.1#"), first);
    for name in ["#confout.gro.1#", "#ener.edr.1#", "#traj.trr.1#", "state_prev.cpt"] {
        assert!(dir.path(name).exists(), "{name}");
    }
    assert!(dir.mdrun("md-vrescale", "-cpi none.cpt -append").is_err());
}

#[test]
fn what_cannot_be_done_is_refused_before_files_change() {
    let dir = Scratch::new("refused");
    for more in [
        "-ntomp -1",
        "-nt 2 -ntomp 3",
        "-ntmpi 2",
        "-nb some",
        "-nb gpu -reprod",
        "-nb gpu -gpu_id 99",
        "-pme gpu",
        "-pme some",
        "-tunepme",
        "-nsteps -3",
        "-nsteps x",
        "-stepout 0",
        "-maxh nan",
        "-c end.pdb",
        "-multidir a b",
    ] {
        let error = dir.mdrun("md-vrescale", more).unwrap_err();
        assert!(!error.is_empty(), "{more}");
        assert!(dir.names().is_empty(), "{more}: {:?}", dir.names());
    }
    for (name, why) in [("fep-coul", "free-energy"), ("md-groups", "energy groups")] {
        let error = dir.mdrun(name, "-nb gpu").unwrap_err();
        assert!(error.contains(why) && dir.names().is_empty(), "{name}: {error}");
    }
    // The first runs into missing short-range forces, the others may find no card.
    for (name, more) in [
        ("md-nve", "-pme gpu"),
        ("md-shake", "-nb gpu -pme gpu"),
        ("md-p3m-ljpme", "-nb gpu -pme gpu"),
        ("md-nve", "-bonded gpu"),
        ("md-nve", "-nb gpu -bonded gpu"),
        ("md-nve", "-update gpu"),
        ("sd", "-nb gpu -update gpu"),
        ("vv-nve", "-nb gpu -update gpu"),
        ("md-cosine", "-nb gpu -update gpu"),
        ("md-shake", "-nb gpu -update gpu"),
    ] {
        assert!(dir.mdrun(name, more).is_err() && dir.names().is_empty(), "{name}");
    }
    assert!(dir.mdrun("missing", "").unwrap_err().contains("missing.tpr"));
    let help = dir.mdrun("md-vrescale", "-h").unwrap();
    assert!(help.contains("-deffnm") && dir.names().is_empty());
}

#[test]
fn a_first_part_can_have_its_number() {
    let dir = Scratch::new("first");
    dir.mdrun("mdrun-files", "-deffnm run -nsteps 10 -noappend").unwrap();
    let names = ["edr", "gro", "log", "trr", "xtc"].map(|e| format!("run.part0001.{e}"));
    assert_eq!(dir.names(), [&["run.cpt".to_owned()][..], &names].concat());
}

/// A run input that writes other trajectories than the one before.
#[test]
fn trajectories_can_change_in_an_appended_run() {
    let dir = Scratch::new("other");
    dir.mdrun("mdrun-no-xtc", "-deffnm run -cpt 0 -cpnum").unwrap();
    let whole = dir.read("run.trr");
    // The same system, which writes compressed positions as well.
    dir.mdrun("mdrun-files", "-deffnm run -cpi run_step10.cpt").unwrap();
    assert!(dir.read("run.trr").starts_with(&whole[..1000]));
    let frames = xtc::read_file(&dir.path("run.xtc")).unwrap();
    assert_eq!(frames.iter().map(|f| f.step).collect::<Vec<_>>(), [10, 15, 20]);
    // The other way round, the compressed trajectory ends at the checkpoint.
    dir.mdrun("mdrun-files", "-deffnm b -cpt 0 -cpnum").unwrap();
    dir.mdrun("mdrun-no-xtc", "-deffnm b -cpi b_step10.cpt").unwrap();
    let frames = xtc::read_file(&dir.path("b.xtc")).unwrap();
    assert_eq!(frames.last().unwrap().step, 5);
}

/// Jobs are ended with a signal by queueing systems.
#[cfg(unix)]
#[test]
fn a_signal_ends_a_run_with_a_checkpoint() {
    let dir = Scratch::new("signal");
    let mut child = Command::new(env!("CARGO_BIN_EXE_gmx"))
        .current_dir(&dir.0)
        .args(["mdrun", "-nsteps", "-1", "-s"])
        .arg(input("md-vrescale.tpr"))
        .stderr(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    // A few energy frames: the run is going.
    let going = (0..1200).any(|_| {
        std::thread::sleep(std::time::Duration::from_millis(50));
        std::fs::metadata(dir.path("ener.edr")).is_ok_and(|m| m.len() > 2000)
    });
    let pid = rustix::process::Pid::from_child(&child);
    rustix::process::kill_process(pid, rustix::process::Signal::TERM).unwrap();
    assert!(child.wait().unwrap().success() && going);
    assert!(dir.log("md.log").contains("Received a signal"));
    let end = Checkpoint::read(&dir.path("state.cpt")).unwrap();
    assert_eq!(end.header.step % 10, 0);
}

#[test]
fn tables_of_bonded_interactions_are_read() {
    let dir = Scratch::new("tables");
    let files = |names: &[&str]| -> String {
        names.iter().map(|n| format!(" {}", input(&format!("table_{n}.xvg")).display())).collect()
    };
    dir.mdrun("md-nmr-tables", &format!("-tableb{}", files(&["b2", "b0", "a1", "d0"]))).unwrap();
    let log = dir.log("md.log");
    // As in the log of upstream.
    let b2 = files(&["b2"]);
    for expected in [
        format!("Read user tables from{b2} with 301 data points.\nTabscale = 100 points/nm\n"),
        "Generating forces for table 1, boundary conditions: V''' at 0, V''' at 3\n".to_owned(),
        format!("Read user tables from{} with 181 data points.\n", files(&["a1"])),
    ] {
        assert!(log.contains(&expected), "{expected}{log}");
    }
    assert!(!log.contains("WARNING"));
    let error = dir.mdrun("md-nmr-tables", &format!("-tableb{b2}")).unwrap_err();
    assert!(error.contains("'Tab. Bonds' or 'Tab. Bonds NC' with index 0"), "{error}");
    // Names can lack their ending and have spaces.
    let _ = std::fs::create_dir(dir.path("a b"));
    let mut args = vec!["-tableb".to_owned()];
    for name in ["b2", "b0", "a1", "d0"] {
        let to = dir.path(&format!("a b/table_{name}.xvg"));
        std::fs::copy(input(&format!("table_{name}.xvg")), &to).unwrap();
        args.push(to.with_extension("").to_string_lossy().into_owned());
    }
    dir.mdrun_with("md-nmr-tables", &args).unwrap();
    let error = dir.mdrun("md-nmr-tables", "").unwrap_err();
    assert!(error.contains("'_b0.xvg'"), "{error}");
}

#[test]
fn tables_of_walls_are_read() {
    let dir = Scratch::new("walls");
    for wall in ["wall0", "wall1"] {
        let name = format!("table_System_{wall}.xvg");
        std::fs::copy(input(&name), dir.path(&name)).unwrap();
    }
    let base = dir.path("table.xvg");
    let option = format!("-table {}", base.display());
    // The file is not used, but upstream wants to have it.
    let error = dir.mdrun("sd-walls-tables", &option).unwrap_err();
    assert!(error.contains("does not exist"), "{error}");
    std::fs::write(&base, "").unwrap();
    dir.mdrun("sd-walls-tables", &option).unwrap();
    let log = dir.log("md.log");
    let file = |wall: u8| dir.path(&format!("table_System_wall{wall}.xvg"));
    // As in the log of upstream.
    for expected in [
        "Reading user tables for 1 energy groups with 2 walls\n".to_owned(),
        format!("Read user tables from {} with 301 data points.\n", file(0).display()),
        "Tabscale = 100 points/nm\n".to_owned(),
        "Generating forces for table 2, boundary conditions: V''' at 0, V''' at 3\n".to_owned(),
    ] {
        assert!(log.contains(&expected), "{expected}{log}");
    }
    // Without the option they are looked for in the directory.
    dir.mdrun("sd-walls-tables", "").unwrap();
    // Or under the name of all files.
    for wall in 0..2 {
        std::fs::rename(file(wall), dir.path(&format!("all_System_wall{wall}.xvg"))).unwrap();
    }
    dir.mdrun("sd-walls-tables", &format!("-deffnm {}", dir.path("all").display())).unwrap();
    let error = dir.mdrun("sd-walls-tables", "").unwrap_err();
    assert!(error.contains("table_System_wall0.xvg"), "{error}");
}

/// The lines are those in the log files of upstream, compiled without SIMD, for the same
/// inputs and options.
#[test]
fn the_interval_between_searches_is_that_of_upstream() {
    let dir = Scratch::new("interval");
    for (system, more, expected) in [
        ("spc216-pme-npt", "", "Changing nstlist from 10 to 25, rlist from 0.9 to 0.909"),
        (
            "spc216-pme-npt",
            "-nstlist 30",
            "Changing nstlist from 10 to 30, rlist from 0.9 to 0.918",
        ),
        (
            "spc216-pme-npt",
            "-cpi -noappend",
            "Changing nstlist from 10 to 25, rlist from 0.9 to 0.909",
        ),
        ("spc-methanol", "", "Changing nstlist from 10 to 100, rlist from 0.9 to 0.9"),
        ("../mdrun/spc216-rf", "", "Can not increase nstlist because an NVE ensemble is used"),
    ] {
        let more = format!("-nsteps 1 -g now.log {more}");
        let messages = dir.mdrun(&format!("../tpr/{system}"), &more).unwrap();
        let name = if more.contains("-noappend") { "now.part0002.log" } else { "now.log" };
        for text in [messages, dir.log(name)] {
            let lines: Vec<&str> = text
                .lines()
                .filter(|l| l.starts_with("Changing") || l.starts_with("Can not"))
                .collect();
            assert_eq!(lines, [expected], "{system} {more}");
        }
    }
    let error = dir.mdrun("../tpr/spc216-pme-npt", "-nsteps 1 -nstlist 400").unwrap_err();
    assert!(error.contains("the box is too small"), "{error}");
    let error = dir.mdrun("md-nve", "-nsteps 1 -nstlist 20").unwrap_err();
    assert!(error.contains("without verlet-buffer-tolerance"), "{error}");
}

/// Runs with short-range forces on a graphics card go the same way as those without, with
/// lists that are used for longer and pruned. Without a card nothing is tested, unless
/// `GMX_ACCEL_REQUIRED` is set.
#[test]
fn a_card_gives_the_same_run() {
    // The first card, or the first of the maker that `GMX_ACCEL_VENDOR` names.
    let Some(card) = gmx_accel::devices_for_tests().first().map(|d| d.id) else {
        assert!(std::env::var_os("GMX_ACCEL_REQUIRED").is_none(), "there is no card");
        return;
    };
    let dir = Scratch::new("card");
    let villin = "-nsteps 40 -nstlist 40";
    let mut trajectories = 0;
    for (name, more, on) in [
        ("md-nve", "", ""),
        ("md-nve", "", "-pme gpu"),
        ("vv-nve", "", "-pme gpu"),
        ("md-tilted", "", ""),
        ("md-walls", "", ""),
        ("../tpr/villin-pme", villin, ""),
        ("../tpr/villin-pme", villin, "-pme gpu"),
        // The update there, with each kind of coupling and output at various intervals.
        ("md-nve", "", "-update gpu"),
        ("md-nve", "", "-pme gpu -update gpu"),
        ("md-vrescale", "", "-update gpu"),
        ("md-berendsen", "", "-update gpu"),
        ("md-pr-each-step", "", "-update gpu"),
        ("md-annealing", "", "-update gpu"),
        ("md-angular", "", "-update gpu"),
        ("md-init-step", "", "-update gpu"),
        ("md-continuation", "", "-update gpu"),
        ("md-intervals", "", "-update gpu"),
        ("pull-distances", "", "-update gpu"),
        ("../tpr/villin-pme", villin, "-update gpu"),
        ("../tpr/villin-pme", villin, "-pme gpu -update gpu"),
        // All of the listed interactions there, or some, next to restraints and walls.
        ("../tpr/villin-pme", villin, "-bonded gpu"),
        ("../tpr/villin-pme", villin, "-bonded gpu -pme gpu -update gpu"),
        ("md-nmr", "", "-bonded gpu"),
        ("md-vsite-step", "", "-bonded gpu"),
        ("vv-walls-mttk", "", "-bonded gpu"),
        ("md-angular-solute", "", "-bonded gpu"),
        ("../tpr/alanine-posres", "-nsteps 20", "-bonded gpu"),
    ] {
        let mut results = Vec::new();
        for (kind, on) in [("cpu", "-nb cpu"), ("gpu", &format!("-nb gpu -gpu_id {card} {on}"))] {
            dir.mdrun(name, &format!("{on} {more} -deffnm {kind}")).unwrap();
            let log = dir.log(&format!("{kind}.log"));
            assert_eq!(log.contains("Using GPU 8x8 nonbonded"), kind == "gpu", "{name}");
            let there = log
                .lines()
                .find(|l| l.contains(&format!("computed on card {card}: ")))
                .unwrap_or("");
            assert_eq!(!there.is_empty(), kind == "gpu", "{name}");
            assert_eq!(there.contains("bonded"), on.contains("-bonded gpu"), "{name}: {there}");
            assert_eq!(there.contains("PME"), on.contains("-pme gpu"), "{name}: {there}");
            assert_eq!(there.contains("the update"), on.contains("-update gpu"), "{name}: {there}");
            if name.contains("villin") && kind == "gpu" {
                assert!(log.contains("Using a dual 8x4 pair-list setup"), "{log}");
            }
            let energies = edr::EdrFile::read(&dir.path(&format!("{kind}.edr"))).unwrap();
            let of = |term: &str| -> Vec<f64> {
                let at = energies.names.iter().position(|n| n.name == term).unwrap();
                energies.frames.iter().map(|f| f.energies[at].e).collect()
            };
            // Some of the inputs write no trajectory.
            let frames = dir.path(&format!("{kind}.trr"));
            let last = frames.exists().then(|| trr::read_file(&frames).unwrap().pop()).flatten();
            results.push((of("Potential"), of("Kinetic En."), of("Pressure"), last));
            for file in dir.names() {
                if !file.ends_with("log") {
                    std::fs::remove_file(dir.path(&file)).unwrap();
                }
            }
        }
        let what = format!("{name} {on}");
        let [cpu, gpu] = &results[..] else { panic!() };
        assert_eq!(cpu.0.len(), gpu.0.len());
        assert!(!cpu.0.is_empty());
        for frame in 0..cpu.0.len() {
            let (a, b) = (cpu.0[frame], gpu.0[frame]);
            assert!((a - b).abs() < 1e-5 * a.abs(), "{what}: potential {frame}: {a} {b}");
            // It comes out of the potential energy: villin starts nearly at rest, and there the
            // two kernels for processors differ by 0.019 of 70 kJ/mol, 7e-6 of the potential.
            let all = a.abs() + cpu.1[frame].abs();
            let (a, b) = (cpu.1[frame], gpu.1[frame]);
            assert!((a - b).abs() < 1e-5 * all, "{what}: kinetic {frame}: {a} {b}");
            // Of a sum of terms of some thousand bar. For the input with position
            // restraints the bound is wider: on the card of an iMac the two runs were 0.54 bar
            // apart at -718 bar in one of two runs of this test, and inside 0.5 in the other
            // (the card sums in an order of its own).
            let (a, b) = (cpu.2[frame], gpu.2[frame]);
            let bound = if name.ends_with("alanine-posres") { 1.5 } else { 0.5 };
            assert!((a - b).abs() < bound, "{what}: pressure {frame}: {a} {b}");
        }
        assert_eq!(cpu.3.is_some(), gpu.3.is_some(), "{what}");
        let (Some(cpu), Some(gpu)) = (&cpu.3, &gpu.3) else { continue };
        trajectories += 1;
        assert_eq!(cpu.step, gpu.step, "{what}");
        for (kind, limit, a, b) in [("x", 1e-4, &cpu.x, &gpu.x), ("v", 1e-2, &cpu.v, &gpu.v)] {
            assert_eq!(a.is_some(), b.is_some());
            let (Some(a), Some(b)) = (a, b) else { continue };
            let (a, b) = (a.to_f32(), b.to_f32());
            let off: f32 =
                a.iter().flatten().zip(b.iter().flatten()).map(|(a, b)| (a - b).powi(2)).sum();
            let off = (off / a.len() as f32).sqrt();
            assert!(off < limit, "{what}: {kind} differ by {off}");
        }
    }
    assert!(trajectories > 0);

    // A run in two parts goes the way of one on the processor.
    let input = "../tpr/villin-pme";
    dir.mdrun(input, "-nsteps 40 -nstlist 40 -nb cpu -deffnm cpu").unwrap();
    let card = "-nb gpu -pme gpu -bonded gpu -update gpu";
    dir.mdrun(input, &format!("-nsteps 20 -nstlist 40 {card} -deffnm gpu")).unwrap();
    dir.mdrun(input, &format!("-nsteps 20 -nstlist 40 {card} -deffnm gpu -cpi gpu.cpt")).unwrap();
    let [a, b] = ["cpu.cpt", "gpu.cpt"].map(|f| Checkpoint::read(&dir.path(f)).unwrap());
    assert_eq!((a.header.step, b.header.step), (40, 40));
    let positions = |c: &Checkpoint| c.state.x.clone().unwrap();
    for (a, b) in positions(&a).iter().flatten().zip(positions(&b).iter().flatten()) {
        assert!((a - b).abs() < 5e-4, "{a} {b}");
    }
}

/// One line of an energy minimization with `-v`: step, step size as printed, potential
/// energy, largest force and its atom.
fn minimization_step(line: &str) -> Option<(i64, String, f64, f64, usize)> {
    let rest = line.strip_prefix("Step=")?;
    let (step, rest) = rest.split_once(", Dmax= ")?;
    let (size, rest) = rest.split_once(" nm, Epot= ")?;
    let (energy, rest) = rest.split_once(" Fmax= ")?;
    let (force, atom) = rest.split_once(", atom= ")?;
    let number = |s: &str| s.trim().parse::<f64>().ok();
    Some((
        step.trim().parse().ok()?,
        size.to_owned(),
        number(energy)?,
        number(force)?,
        atom.trim().parse().ok()?,
    ))
}

/// What a minimization tells, from its head on, with one line for each step that was tried.
fn minimization_text(all: &str) -> Vec<String> {
    let all = all.replace('\r', "\n");
    let heads =
        ["Steepest Descents:", "Polak-Ribiere Conjugate Gradients:", "Low-Memory BFGS Minimizer:"];
    let lines = all.lines().skip_while(|l| !heads.contains(l));
    lines.take_while(|l| !l.starts_with("Finished after")).map(str::to_owned).collect()
}

/// A step of conjugate gradients as `mdrun -v` tells it: number, energy, norm of the force
/// for each atom, largest force and its atom.
fn gradient_step(line: &str) -> Option<(i64, f64, f64, f64, usize)> {
    let rest = line.strip_prefix("Step ")?;
    let (step, rest) = rest.split_once(", Epot=")?;
    let (energy, rest) = rest.split_once(", Fnorm=")?;
    let (norm, rest) = rest.split_once(", Fmax=")?;
    let (force, atom) = rest.split_once(" (atom ")?;
    let number = |s: &str| s.trim().parse::<f64>().ok();
    Some((
        step.parse().ok()?,
        number(energy)?,
        number(norm)?,
        number(force)?,
        atom.strip_suffix(')')?.parse().ok()?,
    ))
}

/// A run of a minimizer that tells its steps as conjugate gradients do, with the bounds of
/// what is compared with the reference run of upstream.
struct Search {
    name: &'static str,
    /// Of energies that are told (kJ/mol), and of forces that are told (of their size).
    energy: f64,
    force: f64,
    /// Whether all steps are compared, and the number of evaluations.
    whole: bool,
    count: bool,
    /// In the files: positions (nm), forces (of the largest), energies (of the largest term;
    /// in kJ/mol for the one molecule of the runs with free-energy perturbation), and
    /// pressures (bar).
    files: (f32, f32, f64, f64),
}

/// Whether the whole path of a search is compared: only on the system the reference runs
/// were written on.
///
/// The methods amplify every rounding over their steps, and another system has another
/// mathematical library (`acos`, `exp` and the like, which the forces of angles and of the
/// Ewald sum go through). On macOS (Intel) GROMACS itself, built there with the strict
/// settings of the reference, does not reproduce the reference of Linux: `em-cg-frozen`
/// takes 34 energy evaluations there for 35, `em-lbfgs-reset` 70 for 58 and ends at
/// -0.307 kJ/mol where the reference ends at 35,756, and the first energy of
/// `em-lbfgs-between` is 2.616061 for 2.616060. The port on macOS differs from both in the
/// same way (37 and 56 evaluations, 2.616061; and 9 evaluations for 10 in `em-lbfgs-small`,
/// which ends by an energy difference below 1.2e-7 kJ/mol, where the port and GROMACS,
/// alike to rounding only, are 2e-7 apart). So elsewhere than on Linux only the head and
/// the first lines are compared, and that the run ends and writes its files. References
/// made by GROMACS on each system would allow more.
const WHOLE_PATH: bool = cfg!(target_os = "linux");

/// [`search_like_upstream`], with a run that fails noted by its name, so that one test
/// tells of every such run and not only of the first.
fn checked(case: &Search, failed: &mut Vec<&'static str>) -> Option<(Vec<String>, String)> {
    let told = std::panic::catch_unwind(|| search_like_upstream(case));
    if told.is_err() {
        failed.push(case.name);
    }
    told.ok()
}

/// Runs a search and compares what it tells and writes with the reference. Returns what it
/// told, by lines and whole.
fn search_like_upstream(case: &Search) -> (Vec<String>, String) {
    let Search { name, energy: energy_bound, force: told_f, .. } = *case;
    let whole = case.whole && WHOLE_PATH;
    let (bound_x, bound_f, bound_e, bound_bar) = case.files;
    let dir = Scratch::new(&format!("gradients-{name}"));
    let options = ["-deffnm", "em", "-v"].map(str::to_owned);
    let all = dir.mdrun_in(name, &options, &[("GMX_DISABLE_SIMD_KERNELS", "1")]).unwrap();
    let mut ours = minimization_text(&all);
    let mut theirs =
        minimization_text(&std::fs::read_to_string(input(&format!("{name}.txt"))).unwrap());
    // A bond that rotates by more than 30 degrees in one trial is told by both, by the
    // port in its own words (docs/findings.md, F-166).
    let rotated = |lines: &[String]| lines.iter().filter(|l| l.contains("rotated")).count();
    assert_eq!(rotated(&ours), rotated(&theirs), "{name}");
    assert_eq!(rotated(&ours), usize::from(name == "em-cg-solute"), "{name}");
    let told = |l: &String| {
        let numbers = l.split_whitespace().all(|w| w.parse::<f64>().is_ok());
        let heads =
            ["Step -1", "LINCS", "relative constraint", "rms ", "bonds that", " atom 1 atom"];
        numbers || heads.iter().any(|h| l.starts_with(h))
    };
    ours.retain(|l| !told(l));
    theirs.retain(|l| !told(l));
    assert!(theirs.len() > 8, "{name}");
    assert_eq!(dir.names(), ["em.edr", "em.gro", "em.log", "em.trr"], "{name}");
    // The count of evaluations is in the log only, and the reference has that line last.
    let count = theirs.pop().unwrap();
    assert!(count.starts_with("Performed "), "{name}");
    let log = dir.log("em.log");
    assert_eq!(log.matches("energy evaluations in total.").count(), 1, "{name}");
    // In the last step of `em-cg-fep` the slope along the line changes its sign within
    // the last digit of the step size, between -151,090 at the start and 356 at 7e-6:
    // upstream looks for the point between 10 times there, and how often is a matter of
    // rounding.
    if whole && case.count {
        assert!(log.contains(&format!("\n\n{count}\n")), "{name}: {count}");
    }
    if !whole {
        // The head with the forces at the start, and how it ends.
        for (a, b) in ours.iter().zip(&theirs).take(5) {
            match (a.split_once(" = "), b.split_once(" = ")) {
                (Some((what, a)), Some((same, b))) if what.trim().starts_with("F-") => {
                    assert_eq!(what, same);
                    let number =
                        |s: &str| s.split_whitespace().next().unwrap().parse::<f64>().unwrap();
                    assert!((number(a) - number(b)).abs() < 1e-3 * number(b), "{a} {b}");
                }
                _ => match (gradient_step(a), gradient_step(b)) {
                    // The first step, where L-BFGS tells no forces before it.
                    (Some(a), Some(b)) => {
                        assert_eq!((a.0, a.4), (b.0, b.4), "{name}");
                        assert!((a.1 - b.1).abs() < energy_bound.max(1e-5 * b.1.abs()), "{name}");
                        assert!((a.2 - b.2).abs() < told_f.max(1e-3) * b.2, "{name}: {a:?} {b:?}");
                        assert!((a.3 - b.3).abs() < told_f.max(1e-3) * b.3, "{name}: {a:?} {b:?}");
                    }
                    _ => assert_eq!(a, b, "{name}"),
                },
            }
        }
        return (ours, all);
    }
    assert_eq!(ours.len(), theirs.len(), "{name}: {all}");
    let mut steps = 0;
    for (a, b) in ours.iter().zip(&theirs) {
        match (gradient_step(a), gradient_step(b)) {
            (Some(a), Some(b)) => {
                steps += 1;
                assert_eq!((a.0, a.4), (b.0, b.4), "{name}");
                assert!((a.1 - b.1).abs() < energy_bound, "{name} step {}: {a:?} {b:?}", a.0);
                assert!((a.2 - b.2).abs() < told_f * b.2, "{name} step {}: {a:?} {b:?}", a.0);
                assert!((a.3 - b.3).abs() < told_f * b.3, "{name} step {}: {a:?} {b:?}", a.0);
            }
            _ => match (a.split_once(" = "), b.split_once(" = ")) {
                (Some((what, a)), Some((same, b))) => {
                    assert_eq!(what, same, "{name}");
                    let number =
                        |s: &str| -> f64 { s.split_whitespace().next().unwrap().parse().unwrap() };
                    let bound = if what.starts_with("Potential") {
                        energy_bound
                    } else {
                        told_f * number(b).abs()
                    };
                    assert!((number(a) - number(b)).abs() <= bound, "{name}: {a} {b}");
                    let atom = |s: &str| s.split_once(" on ").map(|p| p.1.to_owned());
                    assert_eq!(atom(a), atom(b), "{name}");
                }
                _ => assert_eq!(a, b, "{name}"),
            },
        }
    }
    assert!(steps > 0, "{name}");

    let lines = ours.clone();
    let near = |a: &[[f32; 3]], b: &[[f32; 3]], bound: f32, what: &str| {
        assert_eq!(a.len(), b.len());
        let largest = b.iter().flatten().fold(1.0_f32, |m, v| m.max(v.abs()));
        let scale = if what == "f" { largest } else { 1.0 };
        let off = a.iter().flatten().zip(b.iter().flatten()).map(|(a, b)| (a - b).abs());
        let off = off.fold(0.0_f32, f32::max);
        assert!(off < bound * scale, "{name} {what}: {off} of {scale}");
    };
    let ours = gro::read_file(&dir.path("em.gro")).unwrap();
    let theirs = gro::read_file(&input(&format!("{name}.gro"))).unwrap();
    assert_eq!((&ours.title, &ours.atoms), (&theirs.title, &theirs.atoms));
    near(&ours.x, &theirs.x, bound_x + 1e-3, "structure");

    let ours = trr::read_file(&dir.path("em.trr")).unwrap();
    let theirs = trr::read_file(&input(&format!("{name}.trr"))).unwrap();
    assert_eq!(ours.len(), theirs.len(), "{name}");
    for (a, b) in ours.iter().zip(&theirs) {
        assert_eq!((a.step, a.time, a.lambda, a.natoms), (b.step, b.time, b.lambda, b.natoms));
        assert_eq!((a.x.is_some(), a.f.is_some()), (b.x.is_some(), b.f.is_some()), "{name}");
        assert!(a.v.is_none() && b.v.is_none());
        for (kind, bound, a, b) in [("x", bound_x, &a.x, &b.x), ("f", bound_f, &a.f, &b.f)] {
            if let (Some(a), Some(b)) = (a, b) {
                near(&a.to_f32(), &b.to_f32(), bound, kind);
            }
        }
    }

    let ours = edr::EdrFile::read(&dir.path("em.edr")).unwrap();
    let theirs = edr::EdrFile::read(&input(&format!("{name}.edr"))).unwrap();
    assert_eq!(ours.names, theirs.names, "{name}");
    assert_eq!(ours.frames.len(), theirs.frames.len(), "{name}");
    for (a, b) in ours.frames.iter().zip(&theirs.frames) {
        assert_eq!((a.step, a.t, a.nsum, a.nsteps), (b.step, b.t, b.nsum, b.nsteps));
        assert_eq!(a.blocks.len(), b.blocks.len(), "{name}");
        let scale = b.energies.iter().fold(1.0_f64, |m, e| m.max(e.e.abs()));
        let step = b.step;
        for ((a, b), n) in a.energies.iter().zip(&b.energies).zip(&ours.names) {
            let what = &n.name;
            let bound = match (n.unit.as_str(), name) {
                ("bar", _) => bound_bar,
                // One small molecule in a large box, as for steepest descent.
                _ if name.ends_with("-fep") => bound_e,
                _ => bound_e * scale,
            };
            assert!((a.e - b.e).abs() < bound, "{name} step {step} {what}: {a:?} {b:?}");
        }
    }
    (lines, all)
}

/// Conjugate gradients go the way of upstream (`em-cg*` of `tests/refdata/runs`, made by
/// `generate.sh`): the same steps with the same atoms of the largest force, the same texts,
/// and energies, forces and positions that agree in all files.
///
/// The method amplifies rounding. Three builds of GROMACS itself (the strict one of the
/// reference, one without vector instructions outside of the kernels, and the one that
/// upstream ships) differ after 25 steps of flexible water by 0.6 kJ/mol of 9700 in the
/// potential energy and by 1.5e-2 of the forces that are told, and make the same number of
/// evaluations; the bounds here are those. Where the search ends by precision
/// (`em-cg-small`) two of the builds end after 59 steps and before the first one: there only
/// the start and the kind of end are compared.
#[test]
fn conjugate_gradients_are_those_of_upstream() {
    // With flexible water the builds of GROMACS differ by 3.6e-5 nm, 1.9e-2, 1.7e-3 and
    // 99 bar in the files; with constraints by 1e-5 nm, 1.1e-3, 2e-5 and 1.2 bar.
    let stiff = (5e-5_f32, 2e-2_f32, 2e-3, 100.0);
    let soft = (2e-5_f32, 5e-3_f32, 1e-4, 5.0);
    let mut failed = Vec::new();
    for (name, energy, whole, files) in [
        ("em-cg", 1.0, true, stiff),
        ("em-cg-settle", 0.5, true, soft),
        ("em-cg-solute", 1.0, true, soft),
        ("em-cg-frozen", 1e-3, true, soft),
        ("em-cg-even", 1.0, true, stiff),
        ("em-cg-done", 0.5, true, soft),
        ("em-cg-small", 1e-3, false, soft),
        ("em-cg-last", 0.5, true, soft),
        ("em-cg-fep", 2e-2, true, (2e-5, 5e-3, 0.2, 5.0)),
    ] {
        // In the last step of `em-cg-fep` the slope along the line changes its sign within
        // the last digit of the step size, between -151,090 at the start and 356 at 7e-6:
        // upstream looks for the point between 10 times there, and how often is a matter of
        // rounding.
        let count = name != "em-cg-fep";
        let case = Search { name, energy, force: f64::from(files.1), whole, count, files };
        let Some((ours, all)) = checked(&case, &mut failed) else { continue };
        if !WHOLE_PATH {
            continue;
        }
        let said = |text: &str| ours.iter().any(|l| l.contains(text));
        match name {
            "em-cg-small" => {
                assert!(said("or there was no change in the energy since last step."), "{all}");
                assert!(said("Conjugate Gradients converged to machine precision in"), "{all}");
                assert!(said("but did not reach the requested Fmax < 0.001."), "{all}");
            }
            "em-cg-done" => assert!(said("Gradients converged to Fmax < 1500 in 1 steps")),
            "em-cg-last" => assert!(said("Gradients converged to Fmax < 1e+06 in 0 steps")),
            _ => {
                assert!(said("reached the maximum number of steps before the forces"), "{all}");
                assert!(said("Gradients did not converge to Fmax < 10 in"), "{name}");
            }
        }
    }
    assert!(failed.is_empty(), "not as upstream: {failed:?}");
}

/// L-BFGS goes the way of upstream (`em-lbfgs*`): the same steps, texts, frames and numbers
/// of evaluations, with numbers inside what three builds of GROMACS differ by. That is, for
/// each run in the order of the fields of [`Search`]: flexible water 0.04 kJ/mol and 1.6e-3
/// told, 3.6e-6 nm, 2.7e-3, 8.7e-5 and 5.2 bar in the files, and with a memory of one step
/// 0.82, 2e-2, 1.1e-5, 9.8e-3, 5.9e-4 and 54; virtual sites 8e-3, 9.8e-2, 9.4e-5, 3.3e-2,
/// 1.6e-2 and 0.44; frozen dimensions 1e-4, 2.3e-2, 1e-6, 0.1, 4.4e-2 and 0.04; a search to
/// the limit of precision 1e-5, 0.19, 2.4e-7, 4.3e-2, 1.6e-3 and 1e-3; one molecule with
/// free-energy perturbation 0.02, 9e-3, 1e-6, 2.4e-3, 0.55 kJ/mol and 0.54.
///
/// Upstream tells the end of every such search with a count of steps that it never
/// advances (docs/findings.md, F-172), and so does the port.
#[test]
fn l_bfgs_is_that_of_upstream() {
    let water = (2e-5_f32, 1e-2_f32, 2e-4, 10.0);
    let step = (1e-6_f32, 2e-4_f32, 5e-6, 0.1);
    let mut failed = Vec::new();
    for (name, energy, force, files) in [
        ("em-lbfgs", 1.0, 5e-3, water),
        ("em-lbfgs-vsite", 1e-2, 0.1, (1e-4, 4e-2, 2e-2, 1.0)),
        ("em-lbfgs-frozen", 1e-3, 3e-2, (1e-5, 0.1, 5e-2, 0.1)),
        ("em-lbfgs-even", 1.5, 3e-2, (3e-5, 2e-2, 1e-3, 100.0)),
        ("em-lbfgs-done", 0.05, 1e-3, step),
        ("em-lbfgs-small", 1e-4, 0.3, (1e-6, 0.1, 5e-3, 0.01)),
        ("em-lbfgs-last", 0.05, 1e-3, step),
        ("em-lbfgs-fep", 5e-2, 3e-2, (1e-5, 5e-3, 1.0, 1.0)),
        ("em-lbfgs-between", 1e-7, 1e-4, (1e-6, 1e-4, 1e-6, 1e-4)),
        ("em-lbfgs-reset", 0.5, 1e-3, (1e-5, 1e-3, 1e-4, 1.0)),
    ] {
        let case = Search { name, energy, force, whole: true, count: true, files };
        let Some((ours, all)) = checked(&case, &mut failed) else { continue };
        if !WHOLE_PATH {
            continue;
        }
        let said = |text: &str| ours.iter().any(|l| l.contains(text));
        assert!(said("Using "), "{all}");
        let head = if name == "em-lbfgs-even" {
            1
        } else if name == "em-lbfgs-frozen" {
            3
        } else if name == "em-lbfgs-reset" {
            2
        } else {
            10
        };
        assert!(said(&format!("Using {head} BFGS correction steps.")), "{all}");
        match name {
            "em-lbfgs-done" => assert!(said("BFGS Minimizer converged to Fmax < 1500 in -1 steps")),
            "em-lbfgs-last" => {
                assert!(said("BFGS Minimizer converged to Fmax < 1e+06 in -1 steps"))
            }
            "em-lbfgs-vsite" | "em-lbfgs-frozen" => {
                assert!(said("BFGS Minimizer converged to Fmax < 10 in -1 steps"), "{all}");
            }
            "em-lbfgs-reset" => {
                // Twice no lower point is found and the memory dropped: those steps tell
                // nothing.
                let told: Vec<i64> =
                    ours.iter().filter_map(|l| gradient_step(l)).map(|s| s.0).collect();
                let all_but: Vec<i64> = (0..=18).filter(|s| ![11, 13].contains(s)).collect();
                assert_eq!(told, all_but, "{all}");
                assert!(said("BFGS Minimizer converged to machine precision in 0 steps,"), "{all}");
            }
            "em-lbfgs-between" => {
                assert!(said("or there was no change in the energy since last step."), "{all}");
                assert!(said("Minimizer converged to machine precision in -1 steps,"), "{all}");
                assert!(said("but did not reach the requested Fmax < 0.0001."), "{all}");
            }
            "em-lbfgs-small" => {
                assert!(said("or there was no change in the energy since last step."), "{all}");
                assert!(said("Minimizer did not converge to Fmax < 0.001 in -1 steps."), "{all}");
            }
            _ => {
                // After the last step that was allowed.
                assert!(said("or there was no change in the energy since last step."), "{all}");
                assert!(said("BFGS Minimizer converged to machine precision in 0 steps,"), "{all}");
                assert!(!said("reached the maximum number of steps"), "{all}");
            }
        }
    }
    assert!(failed.is_empty(), "not as upstream: {failed:?}");
}

/// Steepest descent goes the way of upstream (`em-steep*` of `tests/refdata/runs`, made by
/// `generate.sh`): the same steps are accepted with the same step sizes, the texts are the
/// same, and energies, forces and positions agree in all files.
///
/// The inputs have constraints of water and of bonds, virtual sites, position restraints
/// and frozen dimensions, and searches that end by the forces, by the number of steps and by
/// the step size. In the last of them the energies of the trials come as close as single
/// precision allows, so that only its first steps and the way it ends are compared.
#[test]
fn energy_minimization_is_that_of_upstream() {
    // Name, tolerance of energies (kJ/mol), number of steps that are compared.
    for (name, energy_bound, most) in [
        ("em-steep", 0.5, usize::MAX),
        ("em-steep-settle", 0.5, usize::MAX),
        ("em-steep-solute", 1.0, usize::MAX),
        ("em-steep-frozen", 1e-3, usize::MAX),
        ("em-steep-done", 0.5, usize::MAX),
        ("em-steep-small", 1e-3, 11),
        ("em-steep-last", 0.5, usize::MAX),
        ("em-steep-wild", 0.5, usize::MAX),
        ("em-steep-fep", 5e-3, usize::MAX),
    ] {
        let dir = Scratch::new(&format!("minimization-{name}"));
        // With the kernels that the reference runs had.
        let options = ["-deffnm", "em", "-v"].map(str::to_owned);
        let all = dir.mdrun_in(name, &options, &[("GMX_DISABLE_SIMD_KERNELS", "1")]).unwrap();
        let whole = most == usize::MAX;
        let (mut ours, mut theirs) = (
            minimization_text(&all),
            minimization_text(&std::fs::read_to_string(input(&format!("{name}.txt"))).unwrap()),
        );
        if name == "em-steep-wild" {
            // The port tells in its own words that a molecule could not be constrained, and
            // writes no structures of it (docs/findings.md, F-166).
            let told = |l: &String| {
                let l = l.to_lowercase();
                l.is_empty()
                    || l.starts_with("step ")
                    || l.starts_with("check for bad contacts")
                    || l.starts_with("wrote pdb files")
            };
            ours.retain(|l| !told(l));
            theirs.retain(|l| !told(l));
        }
        assert!(!theirs.is_empty());
        if whole {
            assert_eq!(ours.len(), theirs.len(), "{name}: {all}");
        }
        let mut steps = 0;
        for (a, b) in ours.iter().zip(&theirs) {
            match (minimization_step(a), minimization_step(b)) {
                (Some(_), Some(_)) if steps >= most => {}
                (Some(a), Some(b)) => {
                    steps += 1;
                    assert_eq!((a.0, &a.1, a.4), (b.0, &b.1, b.4), "{name}");
                    // A move that cannot be constrained has an infinite energy.
                    let same = a.2 == b.2 || (a.2 - b.2).abs() < energy_bound;
                    assert!(same, "{name} step {}: {a:?} {b:?}", a.0);
                    let same = a.3 == b.3 || (a.3 - b.3).abs() < 1e-3 * b.3;
                    assert!(same, "{name} step {}: {a:?} {b:?}", a.0);
                }
                _ if !whole => {}
                _ => match (a.split_once(" = "), b.split_once(" = ")) {
                    // The lowest energy and the forces there.
                    (Some((what, a)), Some((same, b)))
                        if ["Potential Energy", "Maximum force", "Norm of force"]
                            .contains(&what.trim()) =>
                    {
                        assert_eq!(what, same, "{name}");
                        let number = |s: &str| -> f64 {
                            s.split_whitespace().next().unwrap().parse().unwrap()
                        };
                        let bound = if what.starts_with("Potential") {
                            energy_bound
                        } else {
                            1e-3 * number(b)
                        };
                        assert!((number(a) - number(b)).abs() < bound, "{name}: {a} {b}");
                        let atom = |s: &str| s.split_once(" on ").map(|p| p.1.to_owned());
                        assert_eq!(atom(a), atom(b), "{name}");
                    }
                    _ => assert_eq!(a, b, "{name}"),
                },
            }
        }
        assert!(steps > if name == "em-steep-last" { 0 } else { 4 }, "{name}");
        let said = |text: &str| ours.iter().any(|l| l.contains(text));
        match name {
            "em-steep-done" => assert!(said("converged to Fmax < 1500 in 5 steps")),
            "em-steep-small" => {
                assert!(said("tried to make a new step whose size was too"), "{all}");
                assert!(said("Steepest Descents converged to machine precision in"), "{all}");
                assert!(said("but did not reach the requested Fmax < 0.001."), "{all}");
            }
            "em-steep-last" => {
                assert!(said("reached the maximum number of steps before the forces"), "{all}");
                assert!(said("Steepest Descents converged to Fmax < 1e+06 in 1 steps"), "{all}");
            }
            "em-steep-wild" => {
                assert!(said("Epot=          inf Fmax= 0.00000e+00, atom= 1"), "{all}");
            }
            _ => assert!(said("Steepest Descents did not converge to Fmax < 10 in"), "{name}"),
        }
        assert_eq!(dir.names(), ["em.edr", "em.gro", "em.log", "em.trr"], "{name}");
        if !whole {
            continue;
        }

        let near = |a: &[[f32; 3]], b: &[[f32; 3]], bound: f32, what: &str| {
            assert_eq!(a.len(), b.len());
            let largest = b.iter().flatten().fold(1.0_f32, |m, v| m.max(v.abs()));
            let scale = if what == "f" { largest } else { 1.0 };
            for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
                assert!((a - b).abs() < bound * scale, "{name} {what}: {a} {b}");
            }
        };
        let ours = gro::read_file(&dir.path("em.gro")).unwrap();
        let theirs = gro::read_file(&input(&format!("{name}.gro"))).unwrap();
        assert_eq!((&ours.title, &ours.atoms), (&theirs.title, &theirs.atoms));
        // Without velocities.
        let width = |text: String| text.lines().nth(2).map(str::len);
        let theirs_text = std::fs::read_to_string(input(&format!("{name}.gro"))).unwrap();
        assert_eq!(width(dir.log("em.gro")), width(theirs_text), "{name}");
        // One unit of the format.
        near(&ours.x, &theirs.x, 1.1e-3, "structure");

        let ours = trr::read_file(&dir.path("em.trr")).unwrap();
        let theirs = trr::read_file(&input(&format!("{name}.trr"))).unwrap();
        assert_eq!(ours.len(), theirs.len(), "{name}");
        for (a, b) in ours.iter().zip(&theirs) {
            assert_eq!((a.step, a.time, a.lambda, a.natoms), (b.step, b.time, b.lambda, b.natoms));
            assert_eq!((a.x.is_some(), a.f.is_some()), (b.x.is_some(), b.f.is_some()), "{name}");
            assert!(a.v.is_none() && b.v.is_none());
            for (kind, bound, a, b) in [("x", 5e-5, &a.x, &b.x), ("f", 1e-3, &a.f, &b.f)] {
                if let (Some(a), Some(b)) = (a, b) {
                    near(&a.to_f32(), &b.to_f32(), bound, kind);
                }
            }
        }

        let ours = edr::EdrFile::read(&dir.path("em.edr")).unwrap();
        let theirs = edr::EdrFile::read(&input(&format!("{name}.edr"))).unwrap();
        assert_eq!(ours.names, theirs.names, "{name}");
        assert_eq!(ours.frames.len(), theirs.frames.len(), "{name}");
        for (a, b) in ours.frames.iter().zip(&theirs.frames) {
            assert_eq!((a.step, a.t, a.nsum, a.nsteps), (b.step, b.t, b.nsum, b.nsteps));
            assert_eq!(a.blocks.len(), b.blocks.len(), "{name}");
            let scale = b.energies.iter().fold(1.0_f64, |m, e| m.max(e.e.abs()));
            let step = b.step;
            for ((a, b), n) in a.energies.iter().zip(&b.energies).zip(&ours.names) {
                // Pressures are differences of large numbers.
                // The potential energy is a sum of terms: two with long-range
                // electrostatics that differ by 5e-6 of the larger each.
                let what = &n.name;
                let bound = match (n.unit.as_str(), name) {
                    ("bar", _) => 2.0,
                    // One small molecule in a large box: all terms are small next to the
                    // error of the mesh part (3e-4 kJ/mol in the energy from the first step
                    // on), and the virial is a difference of far larger numbers.
                    (_, "em-steep-fep") if what.starts_with("Vir-") => 3e-2,
                    (_, "em-steep-fep") => 5e-3,
                    _ => 2e-5 * scale,
                };
                assert!((a.e - b.e).abs() < bound, "{name} step {step} {what}: {a:?} {b:?}");
            }
        }
    }

    // What is not possible is told before any file is written.
    let dir = Scratch::new("minimization-refused");
    let error = dir.mdrun("em-steep", "-nb gpu").unwrap_err();
    assert!(error.contains("energy minimization on a graphics card"), "{error}");
    let error = dir.mdrun("em-steep", "-nstlist 20").unwrap_err();
    assert!(error.contains("Can not set nstlist without dynamics"), "{error}");
    assert!(dir.names().is_empty());
}
