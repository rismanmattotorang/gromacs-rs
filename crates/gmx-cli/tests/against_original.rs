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
    let args = format!("editconf -f {other} -bf b.dat -o o.pdb");
    for text in ["2\n1 5\n2 nan\n", "\r2\n1 5\n2 3\n"] {
        pair.write("b.dat", text);
        assert!(pair.run(&args, ""));
        pair.same("o.pdb");
    }
    // The original closes these files twice, which ends it on some systems only (F-110).
    for text in ["", "\n1\n1 5\n", "; none\n1\n1 5\n"] {
        pair.write("b.dat", text);
        assert!(!Pair::start(&pair.programs[0], &pair.dirs[0], &args, "").0);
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

impl Pair {
    /// Runs `pdb2gmx` with both, and compares all files but for the heading of topologies,
    /// which has the names of the program and its directories, and titles that are only the
    /// name of the program or, in the original, a random quote.
    fn same_topology(&self, args: &str, input: &str) -> bool {
        for dir in &self.dirs {
            // Not the inputs: force fields, which are directories, and databases.
            for file in std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()) {
                if file.is_file() && file.extension().is_none_or(|e| e != "dat") {
                    std::fs::remove_file(file).unwrap();
                }
            }
        }
        // The original leaves unfinished files on an error.
        if !self.run(&format!("pdb2gmx {args}"), input) {
            return false;
        }
        let files = |dir: &Path| {
            let files = std::fs::read_dir(dir).unwrap().map(|f| f.unwrap());
            let files = files.filter(|f| f.path().is_file()).map(|f| f.file_name());
            let mut files: Vec<String> = files.map(|f| f.into_string().unwrap()).collect();
            files.sort();
            files
        };
        let [ours, theirs] = [0, 1].map(|i| files(&self.dirs[i]));
        assert_eq!(ours, theirs, "{args}");
        assert!(ours.len() >= 2, "{args}: {ours:?}");
        // The original gives the files of its own directory without the name of that.
        let library = format!("{}/", repo().join("vendors/gromacs/share/top").display());
        for name in ours {
            let [ours, theirs] = [0, 1].map(|i| {
                let text = std::fs::read(self.dirs[i].join(&name)).unwrap();
                let text = String::from_utf8_lossy(&text).replace(&library, "");
                let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
                if name.ends_with(".gro") {
                    lines.remove(0);
                }
                lines.retain(|l| !l.starts_with("TITLE"));
                if let Some(start) = lines.iter().position(|l| l.contains("This is a")) {
                    let end = lines.iter().position(|l| !l.starts_with(';')).unwrap();
                    lines.drain(start + 1..end);
                    lines.drain(..start);
                }
                lines
            });
            for (i, (a, b)) in ours.iter().zip(&theirs).enumerate() {
                assert_eq!(a, b, "{args}: {name}, line {}", i + 1);
            }
            assert_eq!(ours.len(), theirs.len(), "{args}: {name}");
        }
        true
    }

    /// Gives both a copy of the force field OPLS-AA with another text in one of its files.
    fn change_force_field(&self, name: &str, file: &str, old: &str, new: &str) {
        let from = repo().join("vendors/gromacs/share/top/oplsaa.ff");
        for dir in &self.dirs {
            let to = dir.join(format!("{name}.ff"));
            std::fs::create_dir_all(&to).unwrap();
            for item in std::fs::read_dir(&from).unwrap().map(|f| f.unwrap()) {
                let mut text = std::fs::read_to_string(item.path()).unwrap();
                if item.file_name() == file {
                    assert!(text.contains(old), "{file}: {old}");
                    text = text.replacen(old, new, 1);
                }
                std::fs::write(to.join(item.file_name()), text).unwrap();
            }
        }
    }
}

#[test]
fn topologies_are_made_of_structures() {
    let Some(pair) = Pair::new("pdb2gmx") else { return };
    let tests = repo().join("vendors/gromacs/src/gromacs/gmxpreprocess/tests");
    let same = |args: &str, input: &str| {
        let (file, rest) = args.split_once(' ').unwrap();
        pair.same_topology(&format!("-f {}/{file}.pdb {rest}", tests.display()), input)
    };
    // Virtual sites, heavy hydrogens, and the kinds of water.
    for (force_field, water) in [
        ("oplsaa", "tip4p"),
        ("oplsaa", "tip5p"),
        ("amber99sb-ildn", "tip3p"),
        ("charmm27", "tips3p"),
        ("gromos54a7", "spce"),
    ] {
        let args = format!("-ff {force_field} -water {water} -ignh");
        assert!(same(&format!("B {args}"), ""));
        // The GROMOS force fields have no virtual sites for aromatic rings.
        let done = same(&format!("C {args} -vsite aromatics -renum"), "");
        assert_eq!(done, force_field != "gromos54a7");
        assert!(same(&format!("A {args} -vsite hydrogens -heavyh -posrefc 12.5"), ""));
        assert!(same(&format!("D {args} -deuterate -nocmap -merge all -n -q q.pdb"), ""));
    }
    // Molecules of all kinds, chains, rings, and bonds between chains.
    let mut num_done = 0;
    for file in [
        "chainTer",
        "cyc-prot",
        "cyc-rna",
        "dna-linear-chain",
        "fragments",
        "monomer",
        "mult-cyc-pep-1",
        "mult-cyc-pep-2",
        "peptide-and-other",
        "peptide-and-water",
        "popc",
        "rna-linear-chain",
        "rna-no-terminal-hydrogens",
        "tip4p",
    ] {
        for (force_field, options) in [
            ("amber99sb-ildn", "-chainsep id_or_ter"),
            ("charmm27", "-chainsep ter -ignh"),
            ("charmm27", "-chainsep id_and_ter -ignh -merge all"),
            ("oplsaa", "-chainsep id -ignh -o o.g96"),
        ] {
            let args = format!("{file} -ff {force_field} -water tip3p {options}");
            num_done += usize::from(same(&args, ""));
        }
    }
    assert!(num_done > 20, "{num_done}");
}

#[test]
fn choices_for_topologies_are_asked() {
    let Some(pair) = Pair::new("pdb2gmx-asks") else { return };
    let tests =
        repo().join("vendors/gromacs/src/gromacs/gmxpreprocess/tests").display().to_string();
    // The force field and the water, also after wrong answers.
    for input in ["1\n1\n", "8\n2\n", "0\n99\nx\n7 junk\n9\n0\n1\n", "15\n3\n"] {
        assert!(pair.same_topology(&format!("-f {tests}/B.pdb -ignh"), input), "{input:?}");
    }
    // The original never ends without an answer, so there are more than enough of them.
    // The ends of chains, protonation states, sulfur bridges, and which chains to merge.
    let args = format!("-ff oplsaa -water none -ignh -f {tests}");
    let mut num_done = 0;
    for file in ["A", "B", "E", "fragments", "monomer"] {
        for (option, answer) in [
            ("-ter", "0\n"),
            ("-ter", "1\n"),
            ("-inter", "0\ny\n"),
            ("-inter", "1\nn\n"),
            ("-ss", "y\n"),
            ("-merge interactive", "y\n"),
            ("-chainsep interactive", "n\n"),
            ("-lys -arg -asp -glu -gln -his", "1\n"),
        ] {
            let args = format!("{args}/{file}.pdb {option}");
            // These have more than one kind of end, and no bridges. A letter for a kind of
            // end is an endless loop in the original.
            let answer = if file.len() > 1 && option == "-inter" { "1\n" } else { answer };
            num_done += usize::from(pair.same_topology(&args, &answer.repeat(400)));
        }
    }
    assert!(num_done > 20, "{num_done}");
}

#[test]
fn damaged_structures_are_treated_alike() {
    let Some(pair) = Pair::new("pdb2gmx-damaged") else { return };
    let tests = repo().join("vendors/gromacs/src/gromacs/gmxpreprocess/tests");
    let text = std::fs::read_to_string(tests.join("A.pdb")).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    // One of the lines is away, there twice, or of another residue or atom.
    let mut num_done = 0;
    for case in 0..60_usize {
        let place = (case * 7919) % lines.len();
        let mut damaged: Vec<String> = lines.iter().map(|&l| l.to_owned()).collect();
        match case % 5 {
            0 => drop(damaged.remove(place)),
            1 => damaged.insert(place, lines[place].to_owned()),
            2 => damaged[place] = damaged[place].replace("ALA", "GLY").replace(" N ", " H "),
            3 => damaged.insert(place, "TER".to_owned()),
            _ => damaged[place] = damaged[place].replace(" A ", " B "),
        }
        let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join("pdb2gmx-damaged.pdb");
        std::fs::write(&input, damaged.join("\n") + "\n").unwrap();
        let options =
            ["-ff oplsaa -water tip3p", "-ff amber99sb-ildn -water tip3p -ignh"][case % 2];
        num_done +=
            usize::from(pair.same_topology(&format!("-f {} {options}", input.display()), ""));
    }
    assert!((5..60).contains(&num_done), "{num_done}");
}

#[test]
fn unusual_force_fields_are_used_alike() {
    let Some(pair) = Pair::new("pdb2gmx-force-fields") else { return };
    let tests =
        repo().join("vendors/gromacs/src/gromacs/gmxpreprocess/tests").display().to_string();
    // An angle with its atoms in another order: one works, the other does not.
    let (vsd, angle) = ("aminoacids.vsd", "  CZ    OH    HH\t113.0");
    pair.change_force_field("turned", vsd, angle, "  OH    HH    CZ\t113.0");
    pair.change_force_field("wrong", vsd, angle, "  HH    CZ    OH\t113.0");
    let args = |name| format!("-f {tests}/B.pdb -ff {name} -water none -ignh -vsite aromatics");
    assert!(pair.same_topology(&args("turned"), ""));
    assert!(!pair.same_topology(&args("wrong"), ""));

    // No type for improper dihedrals, and a name with the ending of a directory.
    let rtp = "aminoacids.rtp";
    let types =
        std::fs::read_to_string(repo().join(format!("vendors/gromacs/share/top/oplsaa.ff/{rtp}")))
            .unwrap();
    let mut lines = types.lines().skip_while(|l| !l.contains("[ bondedtypes ]")).skip(1);
    let line = lines.find(|l| !l.starts_with(';')).unwrap();
    let mut words: Vec<&str> = line.split_whitespace().collect();
    words[3] = "0";
    pair.change_force_field("untyped.ff", rtp, line, &words.join(" "));
    assert!(pair.same_topology(&format!("-f {tests}/A.pdb -ff untyped.ff -water none -ignh"), ""));
    assert!(!pair.same_topology(&format!("-f {tests}/A.pdb -ff untyped -water none -ignh"), ""));

    // Three hydrogens for water, placed in the way for two.
    let atom = |n| format!("   HW{n}   opls_117    0.41      0\n");
    let bond = |n| format!("    OW   HW{n}\n");
    let two = atom(2) + " [ bonds ]\n" + &bond(1);
    let three = atom(2) + &atom(3) + " [ bonds ]\n" + &bond(3) + &bond(1);
    pair.change_force_field("water", rtp, &two, &three);
    for dir in &pair.dirs {
        let file = dir.join("water.ff/aminoacids.hdb");
        let text = std::fs::read_to_string(&file).unwrap();
        std::fs::write(file, text.replace("2\t7\tHW\tOW", "3\t7\tHW\tOW")).unwrap();
    }
    let args = format!("-f {tests}/spc216.pdb -ff water -water spc -ignh");
    assert!(pair.same_topology(&args, ""));
}

#[test]
fn unusual_structures_are_read_alike() {
    let Some(pair) = Pair::new("pdb2gmx-structures") else { return };
    let tests = repo().join("vendors/gromacs/src/gromacs/gmxpreprocess/tests");
    let base = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let place = |name: &str| base.join(format!("pdb2gmx-{name}")).display().to_string();

    // The ending in capitals.
    std::fs::copy(tests.join("spc216.pdb"), place("water.PDB")).unwrap();
    let args = "-ff oplsaa -water spc -vsite hydrogens -o o.pdb -q q.pdb";
    assert!(pair.same_topology(&format!("-f {} {args}", place("water.PDB")), ""));

    // Each atom at two places, the second of which comes first or last. One hydrogen in
    // front of them is deleted.
    let text = std::fs::read_to_string(tests.join("A.pdb")).unwrap();
    for letters in [*b"AB", *b"BA"] {
        let mut out = String::new();
        for (i, line) in text.lines().enumerate() {
            let is_double = line.starts_with("ATOM") && i % 3 == 0;
            if !is_double {
                out += &format!("{line}\n");
                continue;
            }
            for (letter, digit) in letters.into_iter().zip(["1", "2"]) {
                let (start, rest) = (&line[..16], &line[17..]);
                // Another last digit of x.
                let x = format!("{}{digit}{}", &rest[..20], &rest[21..]);
                out += &format!("{start}{}{x}\n", char::from(letter));
            }
        }
        // Other endings are read without the letters. Then the order of the two places depends
        // on the C++ library, but not for 16 atoms or less.
        let short: String = out
            .lines()
            .take_while(|l| !l.contains("ASP"))
            .fold(String::new(), |text, l| text + l + "\n");
        for (ending, text) in [("pdb", &out), ("ent", &short), ("brk", &short)] {
            let name = place(&format!("double.{ending}"));
            std::fs::write(&name, text).unwrap();
            for (ff, options) in [("oplsaa", "-ignh"), ("charmm27", "-ignh"), ("charmm27", "")] {
                let args = format!("-f {name} -ff {ff} -water none -q q.pdb {options}");
                assert!(pair.same_topology(&args, "") || options.is_empty(), "{args}");
            }
        }
    }

    // No start of a chain, so that the hydrogen of the first nitrogen has no place.
    pair.write("residuetypes.dat", "CYS Protein\n");
    let short: Vec<&str> = text.lines().take_while(|l| !l.contains("ASP")).collect();
    std::fs::write(place("short.pdb"), short.join("\n") + "\n").unwrap();
    let args = format!("-f {} -ff oplsaa -water none -ignh", place("short.pdb"));
    assert!(!pair.same_topology(&args, ""));
}
