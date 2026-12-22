// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of the preparation tools against the pinned GROMACS.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use gmx_core::GmxError;
use gmx_oracle::prep as oracle;
use gmx_oracle::prep::TopologyOptions;
use gmx_prep::cpp::Preprocessor;
use gmx_prep::directives::{Directive, interaction_function};
use gmx_prep::topology::{self, Options, Topology};
use gmx_prep::types::InteractionTable;
use gmx_prep::warnings::{Severity, Warnings};
use gmx_prep::{BondConstraints, Coupled, Coupling};
use gmx_testkit::Gen;
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn library() -> PathBuf {
    repo().join("vendors/gromacs/share/top")
}

/// An empty directory for the files of a test.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gmx-rs-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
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

fn bits(v: f32) -> String {
    if v.is_nan() { "nan".to_owned() } else { format!("{:08x}", v.to_bits()) }
}

fn interactions_text(s: &mut String, table: &InteractionTable) {
    for f in ALL_INTERACTION_FUNCTIONS {
        let all = &table[f];
        if all.list.is_empty() {
            continue;
        }
        writeln!(s, "{} {}", f.info().name, all.list.len()).unwrap();
        for t in &all.list {
            for a in t.atoms() {
                write!(s, " {a}").unwrap();
            }
            for p in &t.params[..f.num_params()] {
                write!(s, " {}", bits(*p)).unwrap();
            }
            s.push('\n');
        }
        for t in &all.cmap_types {
            write!(s, "map {}/", t.name).unwrap();
            for (a, r) in t.atom_types.iter().zip(&t.residue_names) {
                write!(s, "{a}-{r} ").unwrap();
            }
            for v in &t.grid {
                write!(s, " {}", bits(*v)).unwrap();
            }
            s.push('\n');
        }
    }
}

/// The text of `oracle::topology` for the port's result, without its first line.
fn topology_text(t: &Topology) -> String {
    let mut s = String::new();
    writeln!(s, "system {}", t.name).unwrap();
    writeln!(
        s,
        " {} {:016x} {} {:016x} {}",
        t.combination_rule as i32,
        t.repulsion_power.to_bits(),
        bits(t.fudge_qq),
        t.charge_scaling.to_bits(),
        i32::from(t.made_for_h_bond_constraints)
    )
    .unwrap();
    for a in t.atom_types.all() {
        write!(s, "{} {} {}", a.name, bits(a.mass), bits(a.charge)).unwrap();
        write!(s, " {} {} {}", a.ptype as i32, a.bond_type, a.atomic_number).unwrap();
        writeln!(s, " {} {} {}", bits(a.params[0]), bits(a.params[1]), bits(a.params[2])).unwrap();
    }
    interactions_text(&mut s, &t.parameters);
    for m in &t.molecules {
        let processed = i32::from(m.processed);
        writeln!(s, "molecule {} {} {processed}", m.name, m.num_excluded_bonds).unwrap();
        for (i, a) in m.atoms.atom.iter().enumerate() {
            let r = &m.atoms.resinfo[a.resind as usize];
            let (name, ta, tb) =
                (&m.atoms.atomname[i], &m.atoms.atomtype[i], &m.atoms.atomtype_b[i]);
            write!(s, "{name} {ta} {tb} {} {}/{}", r.name, r.nr, r.ic).unwrap();
            write!(s, " {} {} {} {}", bits(a.m), bits(a.q), bits(a.m_b), bits(a.q_b)).unwrap();
            write!(s, " {} {} {}", a.type_, a.type_b, a.ptype as i32).unwrap();
            writeln!(s, " {} {}", a.resind, a.atomnumber).unwrap();
        }
        for i in 0..m.exclusions.len() {
            s += "excl";
            for j in m.exclusions.list(i) {
                write!(s, " {j}").unwrap();
            }
            s.push('\n');
        }
        interactions_text(&mut s, &m.interactions);
    }
    if let Some(table) = &t.intermolecular {
        s += "intermolecular\n";
        interactions_text(&mut s, table);
    }
    for b in &t.blocks {
        writeln!(s, "block {} {}", b.type_, b.nmol).unwrap();
    }
    for name in t.symbols.names() {
        writeln!(s, "name {name}").unwrap();
    }
    s
}

const CONSTRAINTS: [BondConstraints; 5] = [
    BondConstraints::None,
    BondConstraints::HBonds,
    BondConstraints::AllBonds,
    BondConstraints::HAngles,
    BondConstraints::AllAngles,
];
const COUPLED: [Coupled; 4] = [Coupled::VdwQ, Coupled::Vdw, Coupled::Q, Coupled::None];

fn port_options(o: &TopologyOptions) -> Options {
    Options {
        define: o.define.clone(),
        include: o.include.clone(),
        library: vec![library()],
        constraints: CONSTRAINTS[o.constraints as usize],
        coupling: (!o.couple_molecule.is_empty()).then(|| Coupling {
            molecule: o.couple_molecule.clone(),
            state_a: COUPLED[o.couple[0] as usize],
            state_b: COUPLED[o.couple[1] as usize],
            intramolecular: o.couple_intramolecular,
        }),
        free_energy: o.free_energy,
        zero_missing: o.zero_missing,
        full_electrostatics: o.full_electrostatics,
        user_vdw: o.user_vdw,
    }
}

/// What came of comparing a topology.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Outcome {
    Same,
    BothFail,
    /// GROMACS has no defined result, and the port fails.
    Undefined,
}

/// Parts of the messages of the port where GROMACS goes on with undefined values, hangs, or
/// does not check what the port does.
const UNDEFINED: [&str; 10] = [
    "Not enough parameters: there are none",
    "Unknown bond_atomtype for",
    "Expected a molecule type name and nrexcl",
    "Too few parameters on line",
    "Cannot constrain the angle",
    "in virtual_sitesn out of bounds",
    "Exclusions were given before the last atom",
    "does not belong to a molecule type",
    "Invalid cmap-type grid extent",
    "Invalid function type for cmap torsion",
];

/// Reads a topology with both. Where the port fails, GROMACS must fail too.
fn check_topology(path: &Path, options: &TopologyOptions) -> Outcome {
    let mut warnings = Warnings::new(true);
    let ours = topology::read(path, &port_options(options), &mut warnings);
    let case = format!("{} {options:?}", path.display());
    let fatal = ours.as_ref().err().map(|e| e.message().to_owned()).unwrap_or_default();
    let mut texts = warnings.messages().iter().filter(|m| m.severity == Severity::Error);
    let undefined = |text: &str, all: &[&str]| all.iter().any(|u| text.contains(u));
    if undefined(&fatal, &UNDEFINED) || texts.any(|m| undefined(&m.text, &UNDEFINED[..3])) {
        return Outcome::Undefined;
    }
    let written = std::env::temp_dir().join(format!("gmx-rs-pp-{}.top", std::process::id()));
    // SAFETY: the files of the tests have nothing that is undefined.
    let theirs = unsafe { oracle::topology(&library(), path, &written, options) }.unwrap();
    let (counts, theirs) = theirs.split_once('\n').unwrap();
    let count = |s| warnings.count(s);
    let our_counts = format!(
        "{} notes, {} warnings, {} errors",
        count(Severity::Note),
        count(Severity::Warning),
        count(Severity::Error)
    );
    match ours {
        Err(e) => {
            assert!(theirs.starts_with("fatal"), "{case}: only the port fails: {e}");
            assert_eq!(our_counts, counts, "{case}: {e} {theirs}");
            Outcome::BothFail
        }
        Ok(t) => {
            assert!(!theirs.starts_with("fatal"), "{case}: the port does not fail: {theirs}");
            let ours = topology_text(&t);
            for (n, (a, b)) in ours.lines().zip(theirs.lines()).enumerate() {
                assert_eq!(a, b, "line {n}, {case}");
            }
            assert_eq!(ours.lines().count(), theirs.lines().count(), "{case}");
            assert_eq!(our_counts, counts, "{case}: {:#?}", warnings.messages());
            let theirs = std::fs::read(&written).unwrap();
            assert!(t.preprocessed == theirs, "{case}: the preprocessed files differ");
            Outcome::Same
        }
    }
}

/// Reads a topology of GROMACS with all choices for constraints and some for the rest.
fn check_with_options(paths: &[PathBuf], every: usize) -> [usize; 3] {
    let mut counts = [0; 3];
    for (i, path) in paths.iter().enumerate() {
        for k in (i % every..10).step_by(every) {
            let options = TopologyOptions {
                define: ["", "-DFLEXIBLE", "-DPOSRES -DNONE"][k % 3].to_owned(),
                couple_molecule: ["", "system"][k / 5].to_owned(),
                constraints: (k % 5) as i32,
                couple: [(k % 4) as i32, (k / 2 % 4) as i32],
                couple_intramolecular: k % 2 == 0,
                free_energy: k % 3 != 1,
                zero_missing: k == 3,
                full_electrostatics: k % 2 == 1,
                user_vdw: k == 4,
                ..TopologyOptions::default()
            };
            counts[check_topology(path, &options) as usize] += 1;
        }
    }
    counts
}

#[test]
fn topologies_of_gromacs_are_read_identically() {
    let mut files = Vec::new();
    files_with(&repo().join("vendors/gromacs/src"), "top", &mut files);
    // One run for each file, as GROMACS takes seconds for a large force field.
    let [same, fail, undefined] = check_with_options(&files, 10);
    println!("{same} topologies, {fail} failures, {undefined} undefined");
    assert!(same > 45 && fail > 0, "{same} {fail} {undefined}");
}

/// A topology with ten molecules for each file with molecule types of each force field.
#[test]
fn force_fields_are_read_identically() {
    let dir = scratch("ff");
    let mut files = Vec::new();
    let mut fields: Vec<_> =
        std::fs::read_dir(library()).unwrap().map(|e| e.unwrap().path()).collect();
    fields.sort();
    for field in fields.iter().filter(|p| p.extension().is_some_and(|e| e == "ff")) {
        let name = field.file_name().unwrap().to_str().unwrap();
        let mut itps = Vec::new();
        files_with(field, "itp", &mut itps);
        let mut text = format!("#include \"{name}/forcefield.itp\"\n");
        let mut molecules = String::new();
        // All ions and one more file, which changes with the force field.
        let is_molecule =
            |p: &&PathBuf| std::fs::read_to_string(p).unwrap().contains("moleculetype");
        let of_molecules: Vec<_> = itps.iter().filter(is_molecule).collect();
        let water = files.len() % of_molecules.len().max(1);
        for (i, itp) in of_molecules.iter().enumerate() {
            let itp_name = itp.file_name().unwrap().to_str().unwrap();
            if i != water && itp_name != "ions.itp" {
                continue;
            }
            writeln!(text, "#include \"{name}/{itp_name}\"").unwrap();
            let contents = std::fs::read_to_string(itp).unwrap();
            let mut lines = contents.lines();
            while let Some(line) = lines.next() {
                if line.contains("moleculetype") {
                    let line =
                        lines.by_ref().find(|l| !l.trim().is_empty() && !l.trim().starts_with(';'));
                    let molecule = line.unwrap().split_whitespace().next().unwrap();
                    if !molecules.contains(&format!("\n{molecule} ")) {
                        write!(molecules, "\n{molecule} 10").unwrap();
                    }
                }
            }
        }
        if molecules.is_empty() {
            text += "[ moleculetype ]\nnothing 1\n[ atoms ]\n";
        }
        writeln!(text, "[ system ]\nall of {name}\n[ molecules ]{molecules}").unwrap();
        let path = dir.join(format!("{name}.top"));
        std::fs::write(&path, text).unwrap();
        files.push(path);
    }
    let [same, fail, undefined] = check_with_options(&files, 7);
    println!("{same} topologies, {fail} failures, {undefined} undefined");
    assert!(same > 15, "{same} {fail} {undefined}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A number as in a topology.
fn number(g: &mut Gen) -> String {
    match g.below(12) {
        0 => "0".to_owned(),
        1 => format!("-{:.3}", g.f64(0.0, 9.0)),
        2 => format!("{:.4e}", g.f64(0.0, 1e-3)),
        3 => g.int(1, 9).to_string(),
        _ => format!("{:.5}", g.f64(0.05, 200.0)),
    }
}

fn random_defaults(g: &mut Gen) -> String {
    let last = if g.chance(0.02) { 13 } else { 12 };
    g.pick(
        &[
            "1 1 no",
            "1 1 yes 0.5 0.5",
            "1 2 yes 0.5 0.8333",
            "1 2 yes 0.5 0.8333 12 1.2",
            "1 3 yes 0.5 0.5 9.1",
            "LJ GeomSigEps y",
            "lj arithmetic",
            "2 1 no 1.0 0.7",
            "Buckingham none no",
            "none 1 no",
            "1 0 yes",
            "7 x yes 1 1 12 0",
            "2 2 yes",
        ][..last],
    )
    .to_owned()
}

/// The atom types of the random topologies.
const TYPES: [&str; 6] = ["CT", "HC", "OW", "N1", "MW", "c2"];

fn random_atom_type(g: &mut Gen, name: &str) -> String {
    let bond_type = if g.chance(0.02) { "B1" } else { g.pick(&["", name]) };
    let atomic_number = if bond_type.is_empty() { g.pick(&["", "6"]) } else { g.pick(&["", "8"]) };
    let ptype = g.pick(&["A", "A", "A", "V", "D", "S", "a"]);
    let params: Vec<String> = (0..if g.chance(0.01) { 2 } else { 3 }).map(|_| number(g)).collect();
    let mass = number(g);
    let params = params.join(" ");
    format!("{name} {bond_type} {atomic_number} {mass} {:.3} {ptype} {params}", g.f64(-1.0, 1.0))
}

/// Function numbers of a directive with their numbers of parameters in state A and in all.
fn functions(d: Directive) -> Vec<(i32, usize, usize)> {
    let one = |n: i32| {
        let f = interaction_function(d, n).ok()?;
        Some((n, f.info().num_params_a, f.num_params()))
    };
    (1..15).filter_map(one).collect()
}

/// A type number and parameters, mostly as many as there have to be.
fn random_params(g: &mut Gen, d: Directive, may_lack: bool) -> String {
    let all = functions(d);
    let (n, a, both) = all[g.below(all.len() as u64) as usize];
    let count = match g.below(if may_lack { 12 } else { 6 }) {
        0..=2 => a,
        3 | 4 => both,
        5 if g.chance(0.05) => 1 + g.below(14) as usize,
        5 => both,
        _ => 0,
    };
    let mut params: Vec<String> = (0..count).map(|_| number(g)).collect();
    // Multiplicities and table numbers may not differ between the states.
    if a >= 1 && count == both && both == 2 * a && g.chance(0.8) {
        params[2 * a - 1] = params[a - 1].clone();
    }
    format!("{n} {}", params.join(" "))
}

fn names(g: &mut Gen, n: usize, wildcard: bool) -> String {
    let one = |g: &mut Gen| {
        if wildcard && g.chance(0.3) { "X" } else { g.pick(&TYPES[..4]) }
    };
    (0..n).map(|_| one(g)).collect::<Vec<_>>().join(" ")
}

fn random_type_line(g: &mut Gen, d: Directive) -> String {
    match d {
        Directive::DihedralTypes => {
            let atoms = if g.chance(0.3) { 2 } else { 4 };
            format!("{} {}", names(g, atoms, true), random_params(g, d, false))
        }
        Directive::NonbondParams => {
            let params: Vec<String> = (0..g.pick(&[2, 2, 2, 3])).map(|_| number(g)).collect();
            format!("{} {} {}", names(g, 2, false), g.pick(&[1, 1, 2]), params.join(" "))
        }
        Directive::AngleTypes => {
            format!("{} {}", names(g, 3, false), random_params(g, d, false))
        }
        Directive::CmapTypes => {
            let residue = g.pick(&["", "", "-*", "-ALA"]);
            let atoms: Vec<String> =
                (0..5).map(|_| format!("{}{residue}", g.pick(&TYPES[..3]))).collect();
            let grid: Vec<String> = (0..4).map(|_| number(g)).collect();
            let name = g.pick(&["", "map1", "map2"]);
            format!("{} 1 2 2 {name}\\\n{}", atoms.join(" "), grid.join(" "))
        }
        _ => format!("{} {}", names(g, 2, false), random_params(g, d, false)),
    }
}

fn random_atoms(g: &mut Gen, n: usize, text: &mut String) {
    *text += "[ atoms ]\n";
    let mut residue = 1;
    let perturbed = g.chance(0.25);
    for i in 1..=n {
        residue += i32::from(g.chance(0.2));
        let insertion = g.pick(&["", "", "", "A"]);
        let name = g.pick(&["C1", "H1", "H2", "OW", "HW1", "1HB", "N"]);
        let residue_name = g.pick(&["ALA", "SOL"]);
        write!(text, "{i} {} {residue}{insertion} {residue_name} {name} {i}", names(g, 1, false))
            .unwrap();
        if g.chance(0.8) {
            write!(text, " {:.3}", g.f64(-1.0, 1.0)).unwrap();
            if g.chance(0.8) {
                write!(text, " {:.3}", g.f64(1.0, 20.0)).unwrap();
                if perturbed && g.chance(0.5) {
                    write!(text, " {}", names(g, 1, false)).unwrap();
                    for _ in 0..g.below(3) {
                        write!(text, " {:.2}", g.f64(0.0, 2.0)).unwrap();
                    }
                }
            }
        }
        *text += "\n";
    }
}

/// Directives of molecule types with their numbers of atoms.
const INTERACTIONS: [(Directive, usize); 21] = [
    (Directive::Bonds, 2),
    (Directive::Bonds, 2),
    (Directive::Pairs, 2),
    (Directive::PairsNb, 2),
    (Directive::Angles, 3),
    (Directive::Angles, 3),
    (Directive::Dihedrals, 4),
    (Directive::Dihedrals, 4),
    (Directive::Constraints, 2),
    (Directive::Settles, 1),
    (Directive::VirtualSites1, 2),
    (Directive::VirtualSites2, 3),
    (Directive::VirtualSites3, 4),
    (Directive::VirtualSites4, 5),
    (Directive::Polarization, 2),
    (Directive::WaterPolarization, 5),
    (Directive::TholePolarization, 4),
    (Directive::PositionRestraints, 1),
    (Directive::AngleRestraints, 4),
    (Directive::DistanceRestraints, 2),
    (Directive::DihedralRestraints, 4),
];

fn random_atom_numbers(g: &mut Gen, count: usize, num_atoms: usize) -> String {
    // Mostly different atoms.
    let first = g.below(num_atoms as u64) as usize;
    let mut out = String::new();
    for i in 0..count {
        let n = if g.chance(0.002) { g.int(-1, 12) } else { ((first + i) % num_atoms + 1) as i64 };
        write!(out, "{n} ").unwrap();
    }
    out
}

fn random_interactions(g: &mut Gen, num_atoms: usize, sections: u64, text: &mut String) {
    for _ in 0..sections {
        if g.chance(0.05) {
            *text += "[ cmap ]\n";
            for _ in 0..g.below(3) {
                let maps = g.pick(&["1", "1", "1 1", "1 2", "", "map1", "1 map1"]);
                writeln!(text, "{} 1 {maps}", random_atom_numbers(g, 5, num_atoms)).unwrap();
            }
        }
        if g.chance(0.12) {
            *text += "[ virtual_sitesn ]\n";
            let (site, number) = (g.below(num_atoms as u64) + 1, g.int(1, 3));
            write!(text, "{site} {number}").unwrap();
            for _ in 0..if g.chance(0.02) { 0 } else { g.pick(&[1, 2, 2, 3]) } {
                write!(text, " {}", g.below(num_atoms as u64) + 1).unwrap();
                if number == 3 {
                    write!(text, " {:.2}", g.f64(0.0, 1.0)).unwrap();
                }
            }
            *text += "\n";
        }
        let (d, atoms) = g.pick(&INTERACTIONS);
        if d == Directive::Settles && g.chance(0.95) {
            if num_atoms >= 3 {
                *text += "[ settles ]\n1 1 0.1 0.16\n";
            }
            continue;
        }
        writeln!(text, "[ {} ]", d.name()).unwrap();
        for _ in 0..g.below(4) {
            let atoms = random_atom_numbers(g, atoms, num_atoms);
            let params = if g.chance(0.05) { String::new() } else { random_params(g, d, true) };
            writeln!(text, "{atoms} {params}").unwrap();
        }
    }
}

fn random_topology(g: &mut Gen) -> String {
    let mut text = String::new();
    if g.chance(0.15) {
        text += "#define _FF_AMBER_LEAP_ATOM_REORDERING\n";
    }
    writeln!(text, "[ defaults ]\n{}\n[ atomtypes ]", random_defaults(g)).unwrap();
    for name in TYPES {
        text += &random_atom_type(g, name);
        text += "\n";
    }
    if g.chance(0.1) {
        text += &random_atom_type(g, "CT");
        text += "\n";
    }
    let of_types = [
        Directive::BondTypes,
        Directive::ConstraintTypes,
        Directive::PairTypes,
        Directive::AngleTypes,
        Directive::DihedralTypes,
        Directive::DihedralTypes,
        Directive::NonbondParams,
        Directive::CmapTypes,
    ];
    for d in of_types.into_iter().filter(|_| g.chance(0.7)).collect::<Vec<_>>() {
        writeln!(text, "[ {} ]", d.name()).unwrap();
        for _ in 0..g.below(8) {
            let line = random_type_line(g, d);
            for _ in 0..g.pick(&[1, 1, 1, 2]) {
                text += &line;
                text += "\n";
            }
            if d == Directive::DihedralTypes && g.chance(0.5) {
                // The terms of one dihedral, of which any but the first may differ.
                let atoms = names(g, 4, true);
                for n in 1..2 + g.below(4) {
                    writeln!(text, "{atoms} 9 {} {} {n}", number(g), number(g)).unwrap();
                }
            }
        }
    }
    if g.chance(0.5) {
        text += "[ dihedraltypes ]\nX X X X 4 180 1 2\n";
    }
    let sizes = [3 + g.below(6) as usize, 1 + g.below(4) as usize];
    for (name, n) in ["one", "Two"].into_iter().zip(sizes) {
        writeln!(text, "[ moleculetype ]\n{name} {}", g.below(4)).unwrap();
        random_atoms(g, n, &mut text);
        if g.chance(0.3) {
            // A chain with all its angles, which can be constrained.
            let bond = g.pick(&[1, 1, 1, 2, 6]);
            text += "[ bonds ]\n";
            for i in 1..n {
                writeln!(text, "{i} {} {bond} 0.1{} 1000", i + 1, g.below(9)).unwrap();
            }
            text += "[ angles ]\n";
            for i in 1..n.saturating_sub(1) {
                writeln!(text, "{i} {} {} 1 10{} 50", i + 1, i + 2, g.below(9)).unwrap();
            }
        }
        if g.chance(0.3) && n > 3 {
            // Impropers that LEaP orders, with the same atoms in both molecule types.
            text += "[ dihedrals ]\n1 2 3 4 4\n2 1 3 4 4\n4 1 3 2 4\n";
        }
        if g.chance(0.3) && n > 3 {
            writeln!(text, "[ dihedrals ]\n1 2 3 4 9\n4 3 2 1 9").unwrap();
        }
        let sections = g.below(7);
        random_interactions(g, n, sections, &mut text);
        if g.chance(0.3) {
            text += "[ bonds ]\n[ exclusions ]\n";
            for _ in 0..g.below(3) {
                text += &random_atom_numbers(g, 3, n);
                text += "\n";
            }
        }
    }
    text += g.pick(&["[ system ]\na system\n", "[ system ]\n", "[ System ]\nx\ny  z ; c\n"]);
    text += g.pick(&["[ molecules ]\none 1\n", "[ molecules ]\ntwo 2\none 3\nTwo 1\n"]);
    if g.chance(0.2) {
        text += "[ intermolecular_interactions ]\n";
        let total = sizes[0];
        let (d, atoms) = g.pick(&[(Directive::Bonds, 2), (Directive::Angles, 3)]);
        writeln!(text, "[ {} ]", d.name()).unwrap();
        for _ in 0..g.below(3) {
            let atoms = random_atom_numbers(g, atoms, total);
            writeln!(text, "{atoms} {}", random_params(g, d, false)).unwrap();
        }
    }
    text
}

/// Changes a word here and there, but not in `[ defaults ]`.
fn with_mistakes(g: &mut Gen, text: &str) -> String {
    let mut out = String::new();
    for (i, line) in text.lines().enumerate() {
        if i < 4 || line.ends_with('\\') || !g.chance(0.02) {
            out += line;
            out += "\n";
            continue;
        }
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let place = g.below(words.len() as u64 + 1) as usize;
        let new = g.pick(&["x", "1", "-1", "CT", "1.5x", "[", "]", ";", "0", "nan", "+", "9", "2"]);
        match g.below(4) {
            0 if place < words.len() => {
                words.remove(place);
            }
            1 => words.insert(place, new),
            2 => words.truncate(place),
            _ if place < words.len() => words[place] = new,
            _ => {}
        }
        out += &words.join(" ");
        out += "\n";
    }
    out
}

#[test]
fn random_topologies_are_read_identically() {
    let dir = scratch("random-top");
    let path = dir.join("main.top");
    let mut g = Gen::new(20_261_223);
    let mut counts = [0; 3];
    for _ in 0..8000 {
        let mut text = random_topology(&mut g);
        if g.chance(0.5) {
            text = with_mistakes(&mut g, &text);
        }
        std::fs::write(&path, text).unwrap();
        let options = TopologyOptions {
            couple_molecule: g
                .pick(&["", "", "", "", "", "", "one", "one", "one", "system", "System", "none"])
                .to_owned(),
            constraints: g.pick(&[0, 0, 1, 2, 3, 4]),
            couple: [g.int(0, 3) as i32, g.int(0, 3) as i32],
            couple_intramolecular: g.chance(0.5),
            free_energy: g.chance(0.5),
            zero_missing: g.chance(0.5),
            full_electrostatics: g.chance(0.5),
            user_vdw: g.chance(0.3),
            ..TopologyOptions::default()
        };
        counts[check_topology(&path, &options) as usize] += 1;
    }
    let [same, fail, undefined] = counts;
    println!("{same} topologies, {fail} failures, {undefined} undefined");
    assert!(same > 1500 && fail > 1500 && undefined < 2500, "{same} {fail} {undefined}");
    std::fs::remove_dir_all(&dir).unwrap();
}
