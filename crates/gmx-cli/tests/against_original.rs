// SPDX-License-Identifier: LGPL-2.1-or-later
//! The program itself against the pinned GROMACS, where that is built: both get the same
//! command lines in directories with the same files, and must write the same files.
//!
//! `gmx-oracle` compares far more, but the port as a library in its own test programs, which
//! have another C library function here and there (finding F-31) and other directories.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn original() -> Option<PathBuf> {
    let build = std::env::var_os("GMX_ORACLE_BUILD_DIR")
        .map_or_else(|| repo().join("target/oracle/build"), PathBuf::from);
    let program = build.join("bin/gmx");
    let required = std::env::var_os("GMX_ORACLE_REQUIRED").is_some();
    assert!(program.exists() || !required, "GROMACS is not built");
    program.exists().then_some(program)
}

/// A test case: a directory for each of the two programs.
struct Pair {
    programs: [PathBuf; 2],
    dirs: [PathBuf; 2],
}

impl Pair {
    fn new(name: &str) -> Option<Self> {
        let base = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("pair-{name}"));
        let _ = std::fs::remove_dir_all(&base);
        let dirs = ["ours", "theirs"].map(|n| base.join(n));
        dirs.iter().for_each(|d| std::fs::create_dir_all(d).unwrap());
        Some(Self { programs: [env!("CARGO_BIN_EXE_gmx").into(), original()?], dirs })
    }

    fn write(&self, name: &str, text: impl AsRef<[u8]>) {
        self.dirs.iter().for_each(|d| std::fs::write(d.join(name), &text).unwrap());
    }

    fn start(program: &Path, dir: &Path, args: &str, input: &str) -> (bool, Vec<u8>, String) {
        let mut child = Command::new(program)
            .current_dir(dir)
            .env("GMXLIB", repo().join("vendors/gromacs/share/top"))
            .env("GMX_MAXBACKUP", "-1")
            .args(args.split_whitespace())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // It may end before it reads anything.
        let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
        let out = child.wait_with_output().unwrap();
        (out.status.success(), out.stdout, String::from_utf8_lossy(&out.stderr).into_owned())
    }

    /// Runs both, and gives whether they succeeded.
    fn run(&self, args: &str, input: &str) -> bool {
        let [ours, theirs] =
            [0, 1].map(|i| Self::start(&self.programs[i], &self.dirs[i], args, input));
        assert_eq!(ours.0, theirs.0, "{args}\n{}\n----\n{}", ours.2, theirs.2);
        ours.0
    }

    /// Both have this file with the same content.
    fn same(&self, name: &str) {
        let [ours, theirs] = [0, 1].map(|i| std::fs::read(self.dirs[i].join(name)).unwrap());
        let [a, b] = [&ours, &theirs].map(|t| String::from_utf8_lossy(t));
        for (i, (a, b)) in a.lines().zip(b.lines()).enumerate() {
            assert_eq!(a, b, "{name}, line {}", i + 1);
        }
        assert_eq!(ours.len(), theirs.len(), "{name}");
    }

    /// Both have this run input file with the same content, but for the program's name in it.
    fn same_run_input(&self, name: &str) {
        let [ours, theirs] = [0, 1].map(|i| {
            let (done, text, error) =
                Self::start(&self.programs[1], &self.dirs[i], &format!("dump -s {name}"), "");
            assert!(done, "{error}");
            String::from_utf8(text).unwrap()
        });
        for (a, b) in ours.lines().zip(theirs.lines()) {
            assert_eq!(a, b);
        }
        assert_eq!(ours.len(), theirs.len());
    }
}

fn database(name: &str) -> String {
    repo().join("vendors/gromacs/src/testutils/simulationdatabase").join(name).display().to_string()
}

#[test]
fn structures_are_scaled_to_a_density() {
    let Some(pair) = Pair::new("density") else { return };
    // Scale factors are cube roots, some of which differ between libraries in the last bit.
    for density in ["1541.3636123965923", "5", "17", "350", "1000", "2222"] {
        let file = database("alanine_vsite_solvated.gro");
        assert!(pair.run(&format!("editconf -f {file} -density {density} -o o.g96"), ""));
        pair.same("o.g96");
    }
}

#[test]
fn files_of_structures_must_have_the_right_names() {
    let Some(pair) = Pair::new("names") else { return };
    let (system, other) = (database("spc-and-methanol"), database("argon12.gro"));
    pair.write(
        "a.mdp",
        "ld-seed = 1\nrcoulomb = 0.5\nrvdw = 0.5\nverlet-buffer-tolerance = -1\nrlist = 0.5\n",
    );
    assert!(pair.run(&format!("grompp -maxwarn 9 -f a.mdp -c {system}.gro -p {system}.top"), ""));
    pair.same_run_input("topol.tpr");
    assert!(!pair.run("editconf -f topol.tpr -o o.pqr", ""));
    assert!(!pair.run("editconf -f topol.tpr -mead o.pdb", ""));
    assert!(pair.run("editconf -f topol.tpr -mead o.pqr", ""));
    pair.same("o.pqr");

    // Groups without atoms.
    pair.write("e.ndx", "[ E ]\n[ F ]\n3 1\n");
    for output in ["o.g96", "o.gro", "o.pdb"] {
        for group in ["E", "F"] {
            let args = format!("editconf -f topol.tpr -n e.ndx -o {output}");
            assert!(pair.run(&args, &format!("{group}\n")));
            pair.same(output);
        }
    }

    // Files with B-factors.
    for (text, is_good) in [
        ("2\n1 5\n2 nan\n", true),
        ("\r2\n1 5\n2 3\n", true),
        ("", false),
        ("\n1\n1 5\n", false),
        ("; none\n1\n1 5\n", false),
    ] {
        pair.write("b.dat", text);
        assert_eq!(pair.run(&format!("editconf -f {other} -bf b.dat -o o.pdb"), ""), is_good);
        if is_good {
            pair.same("o.pdb");
        }
    }
}

#[test]
fn types_of_residues_are_read_from_the_current_directory() {
    let Some(pair) = Pair::new("types") else { return };
    pair.write("residuetypes.dat", "SOL Foo\n");
    let start =
        "ld-seed = 1\nrcoulomb = 0.8\nrvdw = 0.8\nverlet-buffer-tolerance = -1\nrlist = 0.8\n";
    let system = database("spc216");
    for (groups, is_known) in [
        ("tcoupl = v-rescale\ntc-grps = System\ntau-t = 1\nref-t = 300\n", true),
        ("energygrps = Foo\n", true),
        ("energygrps = Water\n", false),
    ] {
        pair.write("a.mdp", format!("{start}{groups}"));
        let args = format!("grompp -maxwarn 9 -f a.mdp -c {system}.gro -p {system}.top");
        assert_eq!(pair.run(&args, ""), is_known);
        if is_known {
            pair.same_run_input("topol.tpr");
        }
    }

    // As many groups as there can be.
    for count in [255, 256] {
        let names = (1..=count).map(|i| format!("g{i} ")).collect::<String>();
        let groups = (1..=count).map(|i| format!("[ g{i} ]\n{i}\n")).collect::<String>();
        pair.write("a.ndx", groups + "[ SOL ]\n1\n");
        pair.write("a.mdp", format!("{start}energygrps = {names}\n"));
        let args = format!("grompp -maxwarn 9 -f a.mdp -c {system}.gro -p {system}.top -n a.ndx");
        if count == 255 {
            assert!(pair.run(&args, ""));
            pair.same_run_input("topol.tpr");
        } else {
            // GROMACS puts atoms into wrong groups.
            assert!(!Pair::start(&pair.programs[0], &pair.dirs[0], &args, "").0);
        }
    }
}

#[test]
fn a_topology_can_end_with_a_continued_line() {
    let Some(pair) = Pair::new("continued") else { return };
    pair.write(
        "a.mdp",
        "ld-seed = 1\nrcoulomb = 0.5\nrvdw = 0.5\nverlet-buffer-tolerance = -1\nrlist = 0.5\n",
    );
    let system = database("spc216");
    let top = std::fs::read_to_string(format!("{system}.top")).unwrap();
    let bonds = "\n[ intermolecular_interactions ]\n[ bonds ]\n1 4 6 0.2 100 \\\n";
    for (end, is_good) in [
        ("#endif", true),
        ("#ifdef B\n0.2 100\n", true),
        ("#ifdef B\n0.2 100\n\\", true),
        ("", false),
        ("0.2 100", true),
        ("0.2 \\\n#endif\n", false),
    ] {
        pair.write("a.top", format!("#ifndef Q\n{top}{bonds}{end}"));
        let args = format!("grompp -maxwarn 9 -f a.mdp -c {system}.gro -p a.top");
        assert_eq!(pair.run(&args, ""), is_good, "{end}");
        if is_good {
            pair.same_run_input("topol.tpr");
        }
    }
}
