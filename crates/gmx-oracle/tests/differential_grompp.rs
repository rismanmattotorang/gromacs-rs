// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of the preparation of runs: `gmx grompp` of the pinned GROMACS and
//! the port get the same files and options, and must write the same run input file, the same
//! parameters and the same messages, or both refuse.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use gmx_core::GmxError;
use gmx_io::tpr;
use gmx_oracle as _; // for its `cbrt`, see finding F-31
use gmx_prep::estimates::VectorUnits;
use gmx_prep::grompp::{Files, Report, Settings, prepare};
use gmx_prep::warnings::{Severity, Warnings};
use gmx_testkit::Gen;

use common::{UNDEFINED, random_topology, sound_topology};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn build() -> PathBuf {
    std::env::var_os("GMX_ORACLE_BUILD_DIR")
        .map_or_else(|| repo().join("target/oracle/build"), PathBuf::from)
}

fn database() -> PathBuf {
    repo().join("vendors/gromacs/src/testutils/simulationdatabase")
}

/// The vector units that the pinned GROMACS was built for.
fn vector_units() -> VectorUnits {
    let config = std::fs::read_to_string(build().join("src/include/config.h")).unwrap();
    let has = |name: &str| config.contains(&format!("#define {name} 1"));
    let width = if has("GMX_SIMD_X86_AVX_512") {
        16
    } else if has("GMX_SIMD_X86_AVX2_256") || has("GMX_SIMD_X86_AVX_256") {
        8
    } else if has("GMX_SIMD_NONE") {
        1
    } else {
        4
    };
    let no_fma = ["GMX_SIMD_X86_SSE2", "GMX_SIMD_X86_SSE4_1", "GMX_SIMD_X86_AVX_256"];
    VectorUnits { width, fused_multiply_add: width > 1 && !no_fma.iter().any(|n| has(n)) }
}

/// A directory for the files of a test.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("gmx-rs-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn compact(text: &str) -> String {
    text.split_ascii_whitespace().collect()
}

fn without_comments(text: &str) -> Vec<&str> {
    text.lines().filter(|l| !l.starts_with(';')).collect()
}

/// Checks that the messages are in what GROMACS printed, in their order, and no others are.
fn compare_messages(w: &Warnings, printed: &str, case: &str) {
    let start = |l: &&str| ["NOTE ", "WARNING ", "ERROR "].iter().any(|s| l.starts_with(s));
    let theirs = printed.lines().filter(start).filter(|l| l.trim_end().ends_with(':')).count();
    let mut rest = compact(printed);
    let mut numbers = [0; 3];
    for m in w.messages() {
        let name = match m.severity {
            Severity::Note => "NOTE",
            Severity::Warning => "WARNING",
            Severity::Error => "ERROR",
        };
        let number = &mut numbers[m.severity as usize];
        *number += 1;
        // Without files read before the first, there is no place.
        let place = m.file.as_ref().map_or_else(String::new, |f| {
            let name = f.file_name().unwrap().to_string_lossy();
            m.line.map_or_else(|| format!("{name}]:"), |l| format!("{name},line{l}]:"))
        });
        let head = format!("{name}{number}");
        let at = rest.find(&head).unwrap_or_else(|| panic!("no {head}: {m:?}\n{printed}\n{case}"));
        rest.drain(..at + head.len());
        let ours = compact(&format!("{place}{}", m.text));
        let at = rest.find(&ours);
        let between = at.map(|at| &rest[..at]);
        assert!(
            between.is_some_and(|b| !b.contains("]:")),
            "{head} is {ours}, but should be\n{rest}\n{case}"
        );
        rest.drain(..ours.len());
    }
    assert_eq!(w.messages().len(), theirs, "{:?}\n{printed}\n{case}", w.messages());
}

/// What both make of a case.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Outcome {
    Prepared,
    Refused,
    /// GROMACS has no defined result, or the port has none.
    Skipped,
}

/// Runs both and compares.
fn compare(dir: &Path, text: &str, files: &Files, settings: &Settings) -> Outcome {
    let mut files = files.clone();
    files.parameters = dir.join("a.mdp");
    files.library = vec![repo().join("vendors/gromacs/share/top")];
    std::fs::write(&files.parameters, text).unwrap();

    let case = format!("{text}\n{files:?}\n{settings:?}");
    // First, as GROMACS may never end where nothing is defined.
    let mut report = Report::default();
    let mut w = Warnings::new(true);
    let ours = prepare(&files, settings, &mut || 0, &mut report, &mut w);
    let undefined = |text: &str| UNDEFINED.iter().any(|u| text.contains(u));
    if w.messages().iter().any(|m| m.severity == Severity::Error && undefined(&m.text)) {
        return Outcome::Skipped;
    }
    match &ours {
        Err(GmxError::NotImplemented(_)) => return Outcome::Skipped,
        Err(e) if undefined(e.message()) => return Outcome::Skipped,
        // GROMACS then uses a dimension of -1.
        Err(e) if e.message().contains("cosine weighting without a periodic dimension") => {
            return Outcome::Skipped;
        }
        // The number of degrees of freedom is 0, and so is what it is divided by.
        Err(e) if e.message() == "The Verlet buffer needs a temperature" => {
            return Outcome::Skipped;
        }
        _ => {}
    }

    let [input, parameters, topology] = ["o.tpr", "o.mdp", "o.top"].map(|n| dir.join(n));
    let _ = std::fs::remove_file(&input);
    let mut command = Command::new(build().join("bin/gmx"));
    command.args(["-quiet", "grompp", "-maxwarn", &settings.max_warnings.to_string()]);
    command.env("GMXLIB", &files.library[0]).env("GMX_MAXBACKUP", "-1").current_dir(dir);
    let given = [
        ("-f", Some(&files.parameters)),
        ("-c", Some(&files.structure)),
        ("-p", Some(&files.topology)),
        ("-r", Some(&files.restraints)),
        ("-rb", files.restraints_b.as_ref()),
        ("-n", files.index.as_ref()),
        ("-t", files.trajectory.as_ref()),
        ("-e", files.energies.as_ref()),
        ("-o", Some(&input)),
        ("-po", Some(&parameters)),
        ("-pp", Some(&topology)),
    ];
    for (option, path) in given {
        if let Some(path) = path {
            command.arg(option).arg(path);
        }
    }
    command.args(["-time", &settings.time.to_string()]);
    command.arg(if settings.verbose { "-v" } else { "-nov" });
    command.arg(if settings.remove_constant { "-rmvsbds" } else { "-normvsbds" });
    command.arg(if settings.zero_missing { "-zero" } else { "-nozero" });
    command.arg(if settings.renumber { "-renum" } else { "-norenum" });
    let theirs = command.output().unwrap();
    let printed = String::from_utf8_lossy(&theirs.stderr);

    assert_eq!(ours.is_ok(), theirs.status.success(), "{:?}\n{printed}\n{case}", ours.err());
    compare_messages(&w, &printed, &case);
    let Ok(ours) = ours else { return Outcome::Refused };

    let theirs = std::fs::read(&input).unwrap();
    let version = tpr::read_header(&theirs).unwrap().version_string;
    let version = version.strip_prefix("VERSION ").unwrap();
    let bytes = tpr::write(&ours.input, version).unwrap();
    if bytes != theirs {
        let theirs = tpr::read(&theirs).unwrap();
        assert_eq!(format!("{:#?}", ours.input.ir), format!("{:#?}", theirs.ir), "{case}");
        assert_eq!(format!("{:?}", ours.input.state), format!("{:?}", theirs.state), "{case}");
        panic!("the topologies differ\n{case}");
    }
    let read = |path| String::from_utf8_lossy(&std::fs::read(path).unwrap()).into_owned();
    assert_eq!(without_comments(&report.parameters), without_comments(&read(&parameters)));
    assert!(report.topology == std::fs::read(&topology).unwrap(), "topology\n{case}");
    Outcome::Prepared
}

/// The systems that GROMACS tests with: topology, structure and index file.
fn systems() -> Vec<(PathBuf, PathBuf, Option<PathBuf>)> {
    let entries = |dir: &Path| -> Vec<PathBuf> {
        let mut all: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        all.sort();
        all
    };
    let validation = repo().join("vendors/gromacs/tests/physicalvalidation/systems");
    let dirs = std::iter::once(database())
        .chain(entries(&database().join("freeenergy")).into_iter().filter(|p| p.is_dir()))
        .chain(entries(&validation).into_iter().map(|p| p.join("input")).filter(|p| p.is_dir()));
    let mut out = Vec::new();
    for dir in dirs {
        let all = entries(&dir);
        let gro: Vec<_> =
            all.iter().filter(|p| p.extension().is_some_and(|e| e == "gro")).collect();
        for top in all.iter().filter(|p| p.extension().is_some_and(|e| e == "top")) {
            let with = |e: &str| Some(top.with_extension(e)).filter(|p| p.exists());
            let only = || gro.first().filter(|_| gro.len() == 1).map(|p| (*p).clone());
            let structure = with("gro").or_else(|| with("g96")).or_else(|| with("pdb"));
            let Some(structure) = structure.or_else(only) else { continue };
            if std::fs::metadata(&structure).unwrap().len() < 1_500_000 {
                out.push((top.clone(), structure, with("ndx")));
            }
        }
    }
    assert!(out.len() > 50, "{out:?}");
    out
}

/// Parameters by name.
#[derive(Debug, Default)]
struct Mdp(BTreeMap<String, String>);

impl Mdp {
    fn set(&mut self, name: impl Into<String>, value: impl Into<String>) {
        self.0.insert(name.into(), value.into());
    }
    fn get(&self, name: &str) -> &str {
        self.0.get(name).map_or("", String::as_str)
    }
    fn number(&self, name: &str) -> f32 {
        self.get(name).parse().unwrap()
    }
    fn text(&self) -> String {
        self.0.iter().map(|(k, v)| format!("{k} = {v}\n")).collect()
    }
}

/// The groups in an index file whose names have no blanks.
fn groups(index: Option<&PathBuf>) -> Vec<String> {
    let text = index.map_or_else(String::new, |p| std::fs::read_to_string(p).unwrap());
    let names = text.split('[').skip(1).filter_map(|s| Some(s.split_once(']')?.0.trim()));
    let mut out: Vec<String> = names.filter(|n| !n.contains(' ')).map(str::to_owned).collect();
    if out.is_empty() {
        out.push("System".into());
    }
    out
}

/// A name of a group, or of a few that make up the system.
fn split(g: &mut Gen, known: &[String]) -> Vec<String> {
    let all: [&[&str]; 6] = [
        &["System"],
        &["Protein", "non-Protein"],
        &["Protein", "Water"],
        &["SOL", "Methanol"],
        &["Protein", "Water_and_ions"],
        &["Other", "Water"],
    ];
    let one = g.pick(&all);
    let one = if one.iter().all(|n| known.iter().any(|k| k == n)) || g.chance(0.05) {
        one
    } else {
        all[0]
    };
    one.iter().map(|n| (*n).to_owned()).collect()
}

fn free_energy(g: &mut Gen, m: &mut Mdp, topology: &Path) {
    m.set("free-energy", g.pick(&["yes", "yes", "expanded", "no"]));
    m.set("delta-lambda", g.pick(&["0", "0", "0.001", "-0.001"]));
    if g.chance(0.4) {
        m.set("init-lambda", g.pick(&["0", "0.5", "1"]));
    } else {
        m.set("init-lambda-state", g.pick(&["0", "1", "2"]));
        if g.chance(0.5) {
            m.set("fep-lambdas", "0 0.5 1");
        } else {
            m.set("vdw-lambdas", "0 0.3 1");
            m.set("coul-lambdas", g.pick(&["0 0 0", "1 1 1", "0 0.5 1"]));
        }
        for (name, values) in [
            ("bonded-lambdas", "0 0.3 1"),
            ("mass-lambdas", "0 0 1"),
            ("restraint-lambdas", "0 1 1"),
            ("temperature-lambdas", "0 0.2 1"),
        ] {
            if g.chance(0.2) {
                m.set(name, values);
            }
        }
    }
    if g.chance(0.6) {
        m.set("sc-alpha", g.pick(&["0.5", "0"]));
        m.set("sc-coul", g.pick(&["yes", "no"]));
    }
    if g.chance(0.15) {
        m.set("sc-function", "gapsys");
    }
    if g.chance(0.3) {
        m.set("nstdhdl", g.pick(&["0", "10", "50"]));
        m.set("dhdl-print-energy", g.pick(&["no", "total", "potential"]));
    }
    let text = std::fs::read_to_string(topology).unwrap();
    let molecules = text.split_once("molecules ]").map_or("", |(_, rest)| rest);
    let molecules: Vec<&str> = molecules
        .lines()
        .skip(1)
        .filter(|l| !l.starts_with([';', '#', '[']))
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    if !molecules.is_empty() && g.chance(0.3) {
        m.set("couple-moltype", g.pick(&molecules));
        m.set("couple-lambda0", g.pick(&["vdw-q", "none", "q"]));
        m.set("couple-lambda1", g.pick(&["none", "vdw"]));
        m.set("couple-intramol", g.pick(&["yes", "no"]));
    }
    if g.chance(0.3) {
        m.set("lmc-stats", g.pick(&["wang-landau", "metropolis-transition"]));
        m.set("lmc-move", "metropolis");
        m.set("nstexpanded", g.pick(&["100", "10"]));
    }
}

fn coupling(g: &mut Gen, m: &mut Mdp, known: &[String]) {
    if g.chance(0.75) {
        let names = split(g, known);
        m.set(
            "tcoupl",
            g.pick(&[
                "v-rescale",
                "berendsen",
                "nose-hoover",
                "andersen-massive",
                "andersen",
                "no",
            ]),
        );
        let mut each = |values: &[&'static str]| {
            names.iter().map(|_| g.pick(values)).collect::<Vec<_>>().join(" ")
        };
        m.set("ref-t", each(&["300", "310", "0"]));
        m.set("tau-t", each(&["1", "1", "1", "0.1", "2", "-1", "0", "0.01"]));
        if g.chance(0.15) {
            let each = |v: &str| vec![v; names.len()].join(" ");
            m.set("annealing", each(g.pick(&["single", "periodic", "no"])));
            m.set("annealing-npoints", each("2"));
            m.set("annealing-time", each(g.pick(&["0 5", "0 5", "0 0", "5 3"])));
            m.set("annealing-temp", each("300 320"));
        }
        m.set("tc-grps", names.join(" "));
        if g.chance(0.2) {
            m.set("ensemble-temperature-setting", g.pick(&["constant", "variable", "auto"]));
            m.set("ensemble-temperature", g.pick(&["300", "0", "-1"]));
        }
        m.set("nh-chain-length", g.pick(&["10", "1", "4"]));
        m.set("nsttcouple", g.pick(&["-1", "-1", "1", "5", "10"]));
    }
    if g.chance(0.45) {
        m.set("pcoupl", g.pick(&["berendsen", "c-rescale", "parrinello-rahman", "mttk"]));
        let (kind, pressure, compressibility) = g.pick(&[
            ("isotropic", "1", "4.5e-5"),
            ("isotropic", "1", "0"),
            ("semiisotropic", "1 1", "4.5e-5 0"),
            ("surface-tension", "1 1", "4.5e-5 4.5e-5"),
            ("anisotropic", "1 1 1 0 0 0", "4.5e-5 4.5e-5 4.5e-5 0 0 0"),
            ("anisotropic", "1 1 1 0 0 0", "4.5e-5 4.5e-5 4.5e-5 1e-5 0 1e-5"),
        ]);
        m.set("pcoupltype", kind);
        m.set("ref-p", pressure);
        m.set("compressibility", compressibility);
        m.set("tau-p", g.pick(&["1", "5", "0.1"]));
        m.set("refcoord-scaling", g.pick(&["No", "All", "COM"]));
        m.set("nstpcouple", g.pick(&["-1", "-1", "1", "5", "10"]));
    }
}

/// Parameters of which most, but not all, go together.
#[allow(clippy::too_many_lines)] // one block for each kind of parameters
fn parameters(g: &mut Gen, known: &[String], topology: &Path) -> Mdp {
    let mut m = Mdp::default();
    m.set("integrator", "md");
    if g.chance(0.6) {
        let all = ["sd", "bd", "md-vv", "md-vv", "md-vv-avek", "steep", "cg", "l-bfgs", "tpi"];
        m.set("integrator", g.pick(&all));
    }
    m.set("dt", g.pick(&["0.001", "0.002", "0.0005", "0.004"]));
    m.set("nsteps", g.pick(&["0", "10", "1000", "-1", "5000000"]));
    let cutoff = g.pick(&["0.6", "0.8", "0.9", "1.0", "0.35"]);
    for name in ["rlist", "rcoulomb", "rvdw"] {
        m.set(name, cutoff);
    }
    let coulomb = ["Cut-off", "Reaction-Field", "PME", "PME", "PME", "Ewald"];
    m.set("coulombtype", g.pick(&coulomb));
    m.set("vdwtype", g.pick(&["Cut-off", "Cut-off", "PME"]));
    let numbers: [(&str, f64, &[&str]); 20] = [
        ("vdw-modifier", 0.4, &["Potential-shift", "None", "Force-switch", "Potential-switch"]),
        ("lj-pme-comb-rule", 0.3, &["Geometric", "Lorentz-Berthelot"]),
        ("epsilon-rf", 0.3, &["0", "78", "1", "5"]),
        ("DispCorr", 0.4, &["EnerPres", "Ener", "AllEner", "AllEnerPres"]),
        ("fourierspacing", 0.4, &["0.1", "0.15", "0.2"]),
        ("pme-order", 0.3, &["4", "6", "8", "5"]),
        ("ewald-geometry", 0.2, &["3d", "3dc"]),
        ("verlet-buffer-tolerance", 0.3, &["-1", "0.001", "0.05", "0.005", "1e-4", "1e-4"]),
        ("nstlist", 0.3, &["1", "5", "20", "40"]),
        ("constraints", 0.6, &["h-bonds", "all-bonds", "h-angles", "all-angles"]),
        ("constraint-algorithm", 0.2, &["shake", "lincs"]),
        ("define", 0.25, &["-DFLEXIBLE", "-DPOSRES", "-DPOSRES_WATER -DFLEXIBLE"]),
        ("morse", 0.1, &["yes"]),
        ("mass-repartition-factor", 0.1, &["3", "2", "0.5", "5"]),
        ("disre", 0.1, &["simple", "ensemble"]),
        ("orire", 0.1, &["yes", "no"]),
        ("tinit", 0.1, &["5"]),
        ("electric-field-z", 0.1, &["0.2 150 5 1"]),
        ("lincs-iter", 0.3, &["2", "1"]),
        ("lincs-order", 0.2, &["6", "4", "3"]),
    ];
    for (name, chance, values) in numbers {
        if g.chance(chance) {
            m.set(name, g.pick(values));
        }
    }
    for name in [
        "nstxout",
        "nstvout",
        "nstfout",
        "nstlog",
        "nstenergy",
        "nstcalcenergy",
        "nstxout-compressed",
    ] {
        if g.chance(0.25) {
            m.set(name, g.pick(&["0", "1", "10", "50", "100", "500", "7"]));
        }
    }
    if g.chance(0.1) {
        for name in ["fourier-nx", "fourier-ny", "fourier-nz"] {
            m.set(name, g.pick(&["24", "24", "20", "0", "8"]));
        }
    }
    m.set("gen-seed", g.int(1, 99_999).to_string());
    m.set("ld-seed", g.int(1, 99_999).to_string());
    m.set("lmc-seed", g.int(1, 99_999).to_string());
    if g.chance(0.6) {
        m.set("gen-vel", "yes");
        m.set("gen-temp", g.pick(&["300", "10", "0", "298.15"]));
    } else if g.chance(0.3) {
        m.set("continuation", "yes");
    }
    coupling(g, &mut m, known);
    if g.chance(0.1) {
        m.set("pbc", "xy");
        m.set("nwall", g.pick(&["2", "2", "1"]));
        m.set("wall-atomtype", g.pick(&["CA CA", "OW OW", "XX XX", "C C"]));
        m.set("wall-type", g.pick(&["9-3", "10-4", "12-6"]));
        m.set("wall-density", "5 5");
        m.set("ewald-geometry", "3dc");
    }
    if g.chance(0.05) {
        m.set("periodic-molecules", "yes");
    }
    if g.chance(0.3) {
        let modes = ["Linear", "Angular", "None", "Linear-acceleration-correction"];
        m.set("comm-mode", g.pick(&modes));
        m.set("nstcomm", g.pick(&["0", "1", "10", "100", "7"]));
    }
    if g.chance(0.15) {
        m.set("comm-grps", split(g, known).join(" "));
    }
    for (name, chance, with) in [
        ("energygrps", 0.2, None),
        ("compressed-x-grps", 0.2, None),
        ("user1-grps", 0.1, None),
        ("imd-group", 0.1, None),
        ("freezegrps", 0.1, Some(("freezedim", ["Y Y Y", "N N Y", "Y N Y"]))),
        ("acc-grps", 0.1, Some(("accelerate", ["0.1 0 0.2", "0 0 0", "1 -1 0"]))),
    ] {
        if g.chance(chance) {
            m.set(name, known[g.below(known.len() as u64) as usize].clone());
            if let Some((other, values)) = with {
                m.set(other, g.pick(&values));
            }
        }
    }
    if g.chance(0.08) {
        m.set("cos-acceleration", "0.1");
    }
    if g.chance(0.08) {
        m.set("deform", g.pick(&["0 0 0 0.5 0 0", "0.1 0 0 0 0 0", "0 0 0 0 0 -0.1"]));
        m.set("deform-init-flow", g.pick(&["yes", "no"]));
    }
    if g.chance(0.25) || topology.to_string_lossy().contains("freeenergy") {
        free_energy(g, &mut m, topology);
    }
    if g.chance(0.9) {
        reconcile(g, &mut m, known);
    }
    m
}

/// Changes what GROMACS refuses in most cases.
fn reconcile(g: &mut Gen, m: &mut Mdp, known: &[String]) {
    if m.get("integrator") == "tpi" && g.chance(0.8) {
        m.set("integrator", "md");
    }
    let integrator = m.get("integrator").to_owned();
    let is_vv = integrator.starts_with("md-vv");
    if m.get("coulombtype") == "Ewald" {
        m.set("coulombtype", "PME");
    }
    if m.get("vdwtype") == "PME" && m.get("vdw-modifier").ends_with("switch") {
        m.set("vdw-modifier", "None");
    }
    if m.number("rvdw") > 0.7 {
        m.set("rvdw-switch", "0.7");
    } else {
        m.set("rvdw-switch", "0.2");
    }
    if integrator == "md-vv-avek" {
        m.set("nsttcouple", "1");
        m.set("nstpcouple", "1");
    }
    if integrator != "md-vv" && m.get("free-energy") == "expanded" {
        m.set("free-energy", "yes");
    }
    if m.get("tcoupl").starts_with("andersen") {
        if is_vv {
            m.set("tcoupl", "andersen-massive");
            m.set("nstcomm", "0");
            m.set("comm-mode", "None");
        } else {
            m.set("tcoupl", "v-rescale");
        }
    }
    if m.get("pcoupl") == "mttk" {
        if is_vv {
            m.set("tcoupl", "nose-hoover");
            m.set("constraints", "none");
        } else {
            m.set("pcoupl", "parrinello-rahman");
        }
    }
    if integrator != "md" {
        m.0.remove("cos-acceleration");
    }
    if m.get("pbc") == "xy" {
        m.set("nwall", "2");
        m.0.remove("pcoupl");
    }
    if !known.iter().any(|k| k == "System") && m.get("tc-grps") == "System" {
        for name in ["tcoupl", "tc-grps", "tau-t", "ref-t"] {
            m.0.remove(name);
        }
    }
}

/// Random cases; at least `least` must be prepared by both.
fn random_cases(name: &str, seed: u64, count: usize, least: usize) {
    let dir = Scratch::new(name);
    let systems = systems();
    let vector_units = vector_units();
    let mut g = Gen::new(seed);
    let mut prepared = 0;
    for _ in 0..count {
        let (topology, structure, index) = &systems[g.below(systems.len() as u64) as usize];
        let index = index.clone().filter(|_| g.chance(0.7));
        let mdp = parameters(&mut g, &groups(index.as_ref()), topology);
        let files = Files {
            structure: structure.clone(),
            topology: topology.clone(),
            restraints: structure.clone(),
            index,
            ..Files::default()
        };
        let settings = Settings {
            verbose: g.chance(0.3),
            remove_constant: g.chance(0.9),
            max_warnings: g.pick(&[99, 99, 99, 0]),
            zero_missing: g.chance(0.1),
            renumber: g.chance(0.9),
            vector_units,
            ..Settings::default()
        };
        let outcome = compare(&dir.0, &mdp.text(), &files, &settings);
        prepared += usize::from(outcome == Outcome::Prepared);
    }
    println!("{prepared} of {count} prepared");
    assert!(prepared >= least, "only {prepared} of {count} prepared");
}

#[test]
fn random_parameters_give_the_same_input_a() {
    random_cases("grompp-a", 2027, 200, 55);
}

#[test]
fn random_parameters_give_the_same_input_b() {
    random_cases("grompp-b", 77, 200, 55);
}

/// An index file with the whole system and `count` groups `p1`, `p2`, …; returns their sizes.
fn pull_index(g: &mut Gen, file: &Path, num_atoms: usize, count: usize) -> Vec<usize> {
    let mut text = "[ System ]\n".to_owned();
    (1..=num_atoms).for_each(|a| text += &format!("{a}\n"));
    let mut sizes = Vec::new();
    for i in 1..=count {
        let most = g.pick(&[1, 3, 6, 6, 20, num_atoms]).min(num_atoms);
        let size = 1 + g.below(most as u64) as usize;
        let first = 1 + g.below((num_atoms - size + 1) as u64) as usize;
        text += &format!("[ p{i} ]\n");
        (first..first + size).for_each(|a| text += &format!("{a}\n"));
        sizes.push(size);
    }
    if g.chance(0.02) {
        text += "[ p1 ]\n1\n[ none ]\n[ beyond ]\n1 1000000\n";
    }
    std::fs::write(file, text).unwrap();
    sizes
}

/// Parameters of pulling on groups `p1`, `p2`, … of these sizes.
fn pulling(g: &mut Gen, m: &mut Mdp, sizes: &[usize]) {
    const GEOMETRIES: [&str; 8] = [
        "distance",
        "direction",
        "cylinder",
        "direction-periodic",
        "direction-relative",
        "angle",
        "dihedral",
        "angle-axis",
    ];
    const TYPES: [&str; 5] =
        ["umbrella", "constraint", "constant-force", "flat-bottom", "flat-bottom-high"];
    // Whether some of the values are wrong.
    let odd = g.chance(0.3);
    m.set("pull", "yes");
    let options: [(&str, &[&str]); 10] = [
        ("cylinder-r", &["0.5", "1.2", "x"]),
        ("constr-tol", &["1e-5", "0.001"]),
        ("print-com", &["yes", "no"]),
        ("print-ref-value", &["yes", "no"]),
        ("print-components", &["yes", "maybe"]),
        ("nstxout", &["10", "0", "1.5"]),
        ("nstfout", &["10", "0"]),
        ("pbc-ref-prev-step-com", &["yes", "yes", "no"]),
        ("xout-average", &["yes", "no"]),
        ("fout-average", &["yes", "no"]),
    ];
    for (name, values) in options {
        if g.chance(0.15) {
            // The last value of some is wrong.
            let value = if !odd || g.chance(0.9) { values[0] } else { g.pick(values) };
            m.set(format!("pull-{name}"), value);
        }
    }
    let count = sizes.len();
    m.set("pull-ngroups", if odd && g.chance(0.05) { "0".into() } else { count.to_string() });
    for (i, size) in sizes.iter().enumerate() {
        let i = i + 1;
        let names = ["none", "beyond", "missing", "P1", ""];
        let name = if odd && g.chance(0.03) { g.pick(&names).to_owned() } else { format!("p{i}") };
        m.set(format!("pull-group{i}-name"), name);
        if g.chance(0.4) || *size > 100 {
            let atom = g.below(sizes[i - 1] as u64 + 1) as i64;
            let atom = if g.chance(0.04) { -1 } else { atom };
            m.set(format!("pull-group{i}-pbcatom"), atom.to_string());
        }
        if *size <= 100 && g.chance(0.1) {
            let n = if odd && g.chance(0.2) { size + 1 } else { *size };
            let weights: Vec<String> = (0..n).map(|_| g.int(1, 30).to_string()).collect();
            m.set(format!("pull-group{i}-weights"), weights.join(" "));
        }
    }
    let coordinates = g.int(1, 3);
    m.set("pull-ncoords", coordinates.to_string());
    let mut cylinders = true;
    for i in 1..=coordinates {
        let mut set = |name: &str, value: String| m.set(format!("pull-coord{i}-{name}"), value);
        let mut geometry = g.pick(&GEOMETRIES);
        // GROMACS mixes up the cylinders after a coordinate without one (F-149).
        if geometry == "cylinder" && !cylinders {
            geometry = "direction";
        }
        cylinders &= geometry == "cylinder";
        let periodic = ["distance", "direction", "direction-periodic"].contains(&geometry);
        set("geometry", geometry.into());
        let mut kind = g.pick(&TYPES);
        if kind == "constraint" && !periodic && !(odd && g.chance(0.2)) {
            kind = "umbrella";
        }
        set("type", kind.into());
        let needed = match geometry {
            "dihedral" => 6,
            "angle" | "direction-relative" => 4,
            _ => 2,
        };
        let mut groups: Vec<usize> =
            (0..needed).map(|_| 1 + g.below(count as u64) as usize).collect();
        for n in 1..needed {
            if groups[n] == groups[n - 1] && !(odd && g.chance(0.2)) {
                groups[n] = groups[n] % count + 1;
            }
        }
        if geometry != "cylinder" && g.chance(0.15) {
            groups[0] = 0;
        }
        if odd && g.chance(0.03) {
            groups.push(1);
        }
        if odd && g.chance(0.03) {
            groups[1] = g.pick(&[0, count + 1]);
        }
        let groups: Vec<String> = groups.iter().map(ToString::to_string).collect();
        set("groups", groups.join(" "));
        let mut dim = "Y Y Y";
        if geometry != "dihedral" && g.chance(0.3) || odd && g.chance(0.1) {
            let all = ["Y Y N", "yes no yes", "N N Y", "n y n", "N N N", "Y Y", "Y ? Y"];
            let sound = if geometry.starts_with("angle") { 2 } else { 4 };
            dim = g.pick(&all[..if odd { 7 } else { sound }]);
            set("dim", dim.into());
        }
        let has_vector =
            ["direction", "cylinder", "direction-periodic", "angle-axis"].contains(&geometry);
        if has_vector && !(odd && g.chance(0.05)) || g.chance(0.05) {
            let along = match dim {
                "N N Y" => "0 0 -2",
                "Y Y N" => "1 0.3 0",
                "yes no yes" => "0.1 0 1",
                "n y n" => "0 1 0",
                _ if odd => g.pick(&["0 0 1", "1 2 3", "0 1 0", "1 0 0 0", "1 1"]),
                _ => g.pick(&["0 0 1", "1 2 3", "0 -1 0"]),
            };
            set("vec", if odd && g.chance(0.1) { "0 0 1" } else { along }.into());
        }
        if groups[0] == "0" && g.chance(0.7) || odd && g.chance(0.03) {
            let all = ["1 1 1", "0.5 1.5 2", "3 2 1", "0 0"];
            set("origin", g.pick(&all[..if odd { 4 } else { 3 }]).into());
        }
        if g.chance(0.7) {
            set("start", "yes".into());
        }
        if g.chance(0.5) {
            let all = ["0.5", "0.1", "0", "1.2", "30", "-0.2", "-10", "200"];
            set("init", g.pick(&all[..if odd { 8 } else { 5 }]).into());
        }
        for (name, values) in
            [("rate", ["0.6", "-0.01", "0"]), ("k", ["1000", "50", "0"]), ("kB", ["5", "0", "z"])]
        {
            if g.chance(0.4) {
                set(name, values[if !odd || g.chance(0.9) { 0 } else { 2 }].into());
            }
        }
    }
}

#[test]
fn random_pulling_gives_the_same_input() {
    const COUNT: usize = 1000;
    let dir = Scratch::new("grompp-pull");
    let systems = systems();
    let vector_units = vector_units();
    let mut g = Gen::new(151);
    let (mut prepared, mut refused) = (0, 0);
    for _ in 0..COUNT {
        let (topology, structure, _) = &systems[g.below(systems.len() as u64) as usize];
        let text = std::fs::read(structure).unwrap();
        let text = String::from_utf8_lossy(&text);
        let num_atoms = text.lines().nth(1).and_then(|l| l.trim().parse().ok());
        let Some(num_atoms) = num_atoms.filter(|n| *n > 5) else { continue };
        let index = dir.0.join("pull.ndx");
        let count = g.int(2, 7) as usize;
        let sizes = pull_index(&mut g, &index, num_atoms, count);
        let known = ["System".to_owned(), "p1".to_owned(), "p2".to_owned()];
        let mut mdp = if g.chance(0.25) {
            parameters(&mut g, &known, topology)
        } else {
            let mut m = Mdp::default();
            for (name, value) in [("rlist", "0.6"), ("rcoulomb", "0.6"), ("rvdw", "0.6")] {
                m.set(name, value);
            }
            m.set("integrator", g.pick(&["md", "md", "sd", "bd", "md-vv", "steep"]));
            m.set("ld-seed", "17");
            m.set("gen-seed", "17");
            m.set("tc-grps", "System");
            m.set("tcoupl", g.pick(&["v-rescale", "no"]));
            m.set("tau-t", "0.5");
            m.set("ref-t", "300");
            m.set("compressibility", "4.5e-5");
            if g.chance(0.15) {
                // So much output that there is a note of its size.
                m.set("nsteps", "500000000");
                m.set("nstlog", "10");
            }
            m.set("tinit", g.pick(&["0", "10"]));
            m.set("init-step", g.pick(&["0", "1000"]));
            if g.chance(0.4) {
                m.set("free-energy", "yes");
                if g.chance(0.3) {
                    m.set("init-lambda", "0.3");
                } else {
                    m.set("init-lambda-state", "1");
                    m.set("fep-lambdas", "0 0.2 1");
                    m.set("mass-lambdas", "0 0.9 1");
                }
            }
            m
        };
        pulling(&mut g, &mut mdp, &sizes);
        let files = Files {
            structure: structure.clone(),
            topology: topology.clone(),
            restraints: structure.clone(),
            index: Some(index),
            ..Files::default()
        };
        let settings = Settings {
            verbose: g.chance(0.3),
            max_warnings: g.pick(&[99, 99, 99, 0]),
            vector_units,
            ..Settings::default()
        };
        match compare(&dir.0, &mdp.text(), &files, &settings) {
            Outcome::Prepared => prepared += 1,
            Outcome::Refused => refused += 1,
            Outcome::Skipped => {}
        }
    }
    println!("{prepared} of {COUNT} prepared, {refused} refused by both");
    assert!(prepared >= 100 && refused >= 100, "{prepared} prepared, {refused} refused");
}

/// Topologies with all kinds of interactions and virtual sites, and atoms in random places.
#[test]
fn random_topologies_give_the_same_input() {
    const COUNT: usize = 1200;
    let dir = Scratch::new("grompp-top");
    let (topology, structure) = (dir.0.join("main.top"), dir.0.join("conf.gro"));
    let vector_units = vector_units();
    let mut g = Gen::new(99);
    let mut counts = [0; 3];
    for _ in 0..COUNT {
        let text = if g.chance(0.85) { sound_topology(&mut g) } else { random_topology(&mut g) };
        std::fs::write(&topology, text).unwrap();
        // The number of atoms is that of the topology, if it can be read at all.
        let options = gmx_prep::topology::Options { zero_missing: true, ..Default::default() };
        let read = gmx_prep::topology::read(&topology, &options, &mut Warnings::new(true));
        let num_atoms = read.map_or(1, |t| {
            let size = |b: &gmx_topology::MolBlock| {
                b.nmol as usize * t.molecules[b.type_ as usize].atoms.len()
            };
            t.blocks.iter().map(size).sum()
        });
        let mut text = format!("random\n{num_atoms}\n");
        let size = g.pick(&[3.0, 0.8, 0.8]);
        for i in 0..num_atoms {
            let [x, y, z] = g.point(0.0, size);
            text += &format!("{:5}MOL  {:>5}{:5}{x:8.3}{y:8.3}{z:8.3}\n", 1, "CT", i + 1);
        }
        text += "3 3.2 3.4\n";
        std::fs::write(&structure, text).unwrap();
        let mut m = parameters(&mut g, &["System".to_owned()], &topology);
        m.set("rcoulomb", "0.9");
        m.set("rvdw", "0.9");
        if g.chance(0.4) {
            m.set("coulombtype", "PME");
            m.set("rvdw", "0.7");
        }
        let files = Files {
            structure: structure.clone(),
            topology: topology.clone(),
            restraints: structure.clone(),
            ..Files::default()
        };
        let settings = Settings {
            remove_constant: g.chance(0.8),
            max_warnings: 99,
            zero_missing: g.chance(0.7),
            renumber: g.chance(0.7),
            vector_units,
            ..Settings::default()
        };
        counts[compare(&dir.0, &m.text(), &files, &settings) as usize] += 1;
    }
    let [prepared, refused, skipped] = counts;
    println!("{prepared} prepared, {refused} refused, {skipped} skipped");
    assert!(prepared >= 120, "{prepared} {refused} {skipped}");
}

/// Runs that go on from checkpoints and trajectories, with and without an energy file.
#[test]
fn starts_from_other_runs_are_the_same() {
    let dir = Scratch::new("grompp-start");
    let runs = repo().join("tests/refdata/runs");
    let mut g = Gen::new(5);
    let all = [
        ("md-nve", "trr"),
        ("md-pr-each-step", "trr"),
        ("vv-mttk", "trr"),
        ("vv-nosehoover", "trr"),
        ("cpt-md", "cpt"),
        ("cpt-vv-mttk", "cpt"),
        ("cpt-deform", "cpt"),
    ];
    let mut prepared = 0;
    for _ in 0..90 {
        let (name, extension) = g.pick(&all);
        let mut m = Mdp::default();
        let is_vv = g.chance(0.4);
        let integrator = if is_vv { "md-vv" } else { g.pick(&["md", "md", "sd", "steep"]) };
        let barostat = if is_vv { "mttk" } else { "berendsen" };
        let (kind, pressure, compressibility) = g.pick(&[
            ("isotropic", "1", "4.5e-5"),
            ("anisotropic", "1 1 1 0 0 0", "4.5e-5 4.5e-5 4.5e-5 0 0 0"),
            ("anisotropic", "1 1 1 0 0 0", "4.5e-5 4.5e-5 4.5e-5 1e-5 1e-5 1e-5"),
        ]);
        for (name, value) in [
            ("integrator", integrator),
            ("dt", "0.0005"),
            ("define", "-DFLEXIBLE"),
            ("rcoulomb", "0.8"),
            ("rvdw", "0.8"),
            ("gen-vel", g.pick(&["no", "no", "yes"])),
            ("gen-seed", "5"),
            ("ld-seed", "8"),
            ("tcoupl", g.pick(&["nose-hoover", "v-rescale", "no"])),
            ("tc-grps", "System"),
            ("ref-t", "300"),
            ("tau-t", "1"),
            ("nh-chain-length", g.pick(&["1", "4"])),
            ("pcoupl", g.pick(&["no", "parrinello-rahman", barostat])),
            ("pcoupltype", kind),
            ("tau-p", "2"),
            ("ref-p", pressure),
            ("compressibility", compressibility),
            ("nsttcouple", "1"),
            ("nstpcouple", "1"),
            ("tinit", g.pick(&["0", "3"])),
        ] {
            m.set(name, value);
        }
        if g.chance(0.1) {
            m.set("freezegrps", "System");
            m.set("freezedim", "N Y N");
        }
        // The other system has another number of atoms.
        let system = database().join(if g.chance(0.95) { "spc216" } else { "spc2" });
        let run = runs.join(name);
        let files = Files {
            structure: system.with_extension("gro"),
            topology: system.with_extension("top"),
            restraints: system.with_extension("gro"),
            trajectory: Some(run.with_extension(extension)),
            energies: g.chance(0.6).then(|| run.with_extension("edr")),
            ..Files::default()
        };
        let settings = Settings {
            time: g.pick(&[-1.0, -1.0, 0.0, 0.005, 0.01, 0.02, 0.04, 1.0]),
            max_warnings: 99,
            vector_units: vector_units(),
            ..Settings::default()
        };
        let outcome = compare(&dir.0, &m.text(), &files, &settings);
        prepared += usize::from(outcome == Outcome::Prepared);
    }
    println!("{prepared} of 90 prepared");
    assert!(prepared >= 40, "only {prepared} prepared");
}
