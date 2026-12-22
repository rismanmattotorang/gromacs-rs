// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of the reading of parameter files against the pinned GROMACS.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use gmx_core::GmxError;
use gmx_io::tpr::{self, Tpr};
use gmx_oracle::prep as oracle;
use gmx_prep::parameter_checks;
use gmx_prep::run_parameters::{self, RunParameters};
use gmx_prep::warnings::{Severity, Warnings};
use gmx_prep::{BondConstraints, Coupled};
use gmx_testkit::Gen;

/// The seed the port gets; that of GROMACS is random.
const SEED: i32 = 12_345;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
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

fn bits(v: f32) -> String {
    if v.is_nan() { "nan".to_owned() } else { format!("{:08x}", v.to_bits()) }
}

/// The options for the preparation as the oracle writes them.
fn options_text(run: &RunParameters) -> String {
    let o = &run.options;
    let constraints = match o.constraints {
        BondConstraints::None => 0,
        BondConstraints::HBonds => 1,
        BondConstraints::AllBonds => 2,
        BondConstraints::HAngles => 3,
        BondConstraints::AllAngles => 4,
    };
    let mut s = format!("include {}\ndefine {}\n", o.include, o.define);
    writeln!(
        s,
        " {constraints} {} {} {} {} {} {} {}",
        i32::from(o.generate_velocities),
        bits(o.temperature),
        i32::from(o.made_seed),
        if o.made_seed { 0 } else { o.seed },
        i32::from(o.orientation_restraints),
        i32::from(o.morse),
        i32::from(o.deform_init_flow)
    )
    .unwrap();
    for name in &o.wall_atom_types {
        writeln!(s, "wall {name}").unwrap();
    }
    if let Some(c) = &o.coupling {
        let state = |c| match c {
            Coupled::VdwQ => 0,
            Coupled::Vdw => 1,
            Coupled::Q => 2,
            Coupled::None => 3,
        };
        let (a, b) = (state(c.state_a), state(c.state_b));
        writeln!(s, "couple {} {a} {b} {}", c.molecule, i32::from(c.intramolecular)).unwrap();
    }
    s
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Outcome {
    /// Read by both, without errors.
    Same,
    /// Errors, the same number in both.
    Errors,
    /// Parameters that are not ported, or that have no result in GROMACS.
    Skipped,
}

/// The messages in the order in which GROMACS printed them, without blanks, as it breaks lines.
fn compare_messages(w: &Warnings, printed: &[u8], theirs: &str, text: &[u8]) {
    let compact = |s: &str| s.split_ascii_whitespace().collect::<String>();
    let printed = compact(&String::from_utf8_lossy(printed));
    let mut rest = printed.as_str();
    let mut numbers = [0; 3];
    for m in w.messages() {
        let (name, number) = match m.severity {
            Severity::Note => ("NOTE", &mut numbers[0]),
            Severity::Warning => ("WARNING", &mut numbers[1]),
            Severity::Error => ("ERROR", &mut numbers[2]),
        };
        *number += 1;
        let file = m.file.as_ref().map_or_else(String::new, |f| {
            let line = m.line.map_or_else(String::new, |l| format!(",line{l}"));
            format!("[file{}{line}]", f.display())
        });
        let ours = format!("{name}{number}{file}:{}", compact(&m.text));
        let at = rest.find(&ours).filter(|at| !rest[..*at].contains("[file"));
        let Some(at) = at else {
            panic!("{ours}\nis not in\n{rest}\n{theirs}\n{}", String::from_utf8_lossy(text));
        };
        rest = &rest[at + ours.len()..];
    }
}

struct Checker {
    dir: PathBuf,
    template_path: PathBuf,
    template: Tpr,
}

impl Checker {
    fn new(name: &str) -> Self {
        let template_path = repo().join("tests/refdata/tpr/argon12-md.tpr");
        let template = tpr::read_file(&template_path).unwrap();
        Self { dir: scratch(name), template_path, template }
    }

    /// Reads the file, and checks the parameters if `check`.
    fn compare(&self, text: &[u8], check: bool) -> Outcome {
        let mdp = self.dir.join("a.mdp");
        let (mdp_out, tpr_out) = (self.dir.join("out.mdp"), self.dir.join("out.tpr"));
        let printed = self.dir.join("messages");
        std::fs::write(&mdp, text).unwrap();
        let mut w = Warnings::new(true);
        let ours = run_parameters::read(text, &mdp, || u64::from(SEED.unsigned_abs()), &mut w)
            .and_then(|mut run| {
                if check {
                    parameter_checks::check(&mut run, &mdp, &mut w)?;
                }
                Ok(run)
            });
        match &ours {
            Err(GmxError::NotImplemented(_)) => return Outcome::Skipped,
            Err(e)
                if ["types of ions", "UTF-8", "number of walls", "conditions are not set"]
                    .iter()
                    .any(|m| e.message().contains(m)) =>
            {
                return Outcome::Skipped;
            }
            _ => {}
        }
        if let (true, Ok(run)) = (check, &ours) {
            // The step at which the only state is reached is 0/0, and a multiple of a time step
            // that does not exist has no remainder.
            let fep = &run.input.fepvals;
            let one_state = fep.n_lambda == 1 && fep.init_fep_state == 0 && fep.delta_lambda != 0.0;
            let mts = run.input.use_mts
                && run.input.epc != 0
                && run.input.mts_levels.last().is_none_or(|l| l.step_factor == 0);
            let far = w.messages().iter().any(|m| m.text.contains(&i64::MAX.to_string()));
            if one_state || mts || far {
                return Outcome::Skipped;
            }
        }
        // GROMACS reads beyond lists with words that are not numbers, and beyond the names of
        // the periodic boundary conditions when it does not find one.
        let undefined = ["Expected a real number", "for variable pbc"];
        if w.messages().iter().any(|m| undefined.iter().any(|u| m.text.contains(u))) {
            return Outcome::Skipped;
        }
        // SAFETY: what is undefined in GROMACS has been excluded above; the values are short.
        let theirs = unsafe {
            oracle::run_parameters(&mdp, &mdp_out, &self.template_path, &tpr_out, &printed, check)
        }
        .unwrap();
        // Modules that need a library that is not there end GROMACS after reading.
        if check && theirs.contains("not been compiled with") {
            return Outcome::Skipped;
        }
        compare_messages(&w, &std::fs::read(&printed).unwrap(), &theirs, text);
        let case = || format!("{}\n{ours:?}\n{:?}", String::from_utf8_lossy(text), w.messages());
        let (counts, theirs) = theirs.split_once('\n').unwrap();
        let count = |severity| w.count(severity);
        assert_eq!(
            format!(
                "{} notes, {} warnings, {} errors",
                count(Severity::Note),
                count(Severity::Warning),
                count(Severity::Error)
            ),
            counts,
            "{theirs}\n{}",
            case()
        );
        let Ok(run) = &ours else {
            assert!(theirs.starts_with("fatal "), "{}\n{theirs}", case());
            return Outcome::Errors;
        };
        assert!(!theirs.starts_with("fatal "), "{}\n{theirs}", case());
        assert_eq!(options_text(run), theirs, "{}", case());

        let written = std::fs::read_to_string(&mdp_out).unwrap();
        let mut lines = written.lines();
        for line in run.text.lines() {
            let theirs = lines.next().unwrap_or("nothing");
            let seed = run.options.made_seed && line.ends_with(&format!(" = {SEED}"));
            assert!(seed || line == theirs, "{line}\n{theirs}\n{}", case());
        }
        assert_eq!(lines.next(), None, "{}", case());

        // Our record goes through a file as well, which fills in what is not in it.
        let mut file = self.template.clone();
        file.ir = Some(run.input.clone());
        file.pbc_type = run.input.pbc_type;
        file.periodic_mols = run.input.periodic_mols;
        let ours = tpr::read(&tpr::write(&file, "test").unwrap()).unwrap();
        let theirs = tpr::read_file(&tpr_out).unwrap();
        let (a, b) = (format!("{:#?}", ours.ir), format!("{:#?}", theirs.ir));
        for (a, b) in a.lines().zip(b.lines()) {
            assert_eq!(a, b, "{}", case());
        }
        assert_eq!(a, b);
        assert_eq!((ours.pbc_type, ours.periodic_mols), (theirs.pbc_type, theirs.periodic_mols));
        if count(Severity::Error) > 0 { Outcome::Errors } else { Outcome::Same }
    }
}

impl Drop for Checker {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn parameter_files_of_gromacs_are_read_identically() {
    let mut files = Vec::new();
    for dir in ["src", "tests", "share"] {
        files_with(&repo().join("vendors/gromacs").join(dir), "mdp", &mut files);
    }
    let checker = Checker::new("mdp-files");
    for check in [false, true] {
        let mut same = 0;
        for file in &files {
            let text = std::fs::read(file).unwrap();
            same += usize::from(checker.compare(&text, check) == Outcome::Same);
        }
        println!("{same} of {} files", files.len());
        assert!(same > 30);
    }
}

/// The parameters that have names as values.
const NAMED: &[(&str, &[&str])] = &[
    (
        "integrator",
        &[
            "md",
            "steep",
            "cg",
            "bd",
            "sd2 - removed",
            "nm",
            "l_bfgs",
            "tpi",
            "sd",
            "MD-VV",
            "mimic",
        ],
    ),
    ("comm-mode", &["linear", "angular", "none", "Linear-acceleration-correction"]),
    ("cutoff-scheme", &["verlet", "group"]),
    ("pbc", &["xyz", "no", "xy", "screw", "unset"]),
    ("coulombtype", &["cut-off", "cutoff", "PME", "reaction-field", "User", "pme-switch", "FMM"]),
    ("coulomb-modifier", &["none", "potential-shift", "Exact-cutoff", "force-switch"]),
    ("vdw-type", &["cut-off", "PME", "switch", "shift", "user"]),
    ("vdwtype", &["cut-off", "PME", "Encad-shift (unused)"]),
    ("vdw-modifier", &["none", "potential-switch", "force-switch"]),
    ("DispCorr", &["no", "ener", "EnerPres", "AllEner", "AllEnerPres"]),
    ("lj-pme-comb-rule", &["geometric", "lorentz-berthelot"]),
    ("ewald-geometry", &["3d", "3dc"]),
    ("implicit-solvent", &["no"]),
    ("ensemble-temperature-setting", &["auto", "constant", "variable", "not available"]),
    ("tcoupl", &["no", "berendsen", "nose-hoover", "yes", "andersen", "v-rescale"]),
    ("pcoupl", &["no", "berendsen", "Parrinello-Rahman", "isotropic", "MTTK", "c-rescale"]),
    ("pcoupltype", &["isotropic", "semiisotropic", "anisotropic", "surface-tension"]),
    ("refcoord-scaling", &["no", "all", "com"]),
    ("constraints", &["none", "h-bonds", "hbonds", "all-bonds", "h-angles", "all-angles"]),
    ("constraint-algorithm", &["lincs", "shake"]),
    ("wall-type", &["9-3", "10-4", "table", "12-6"]),
    ("disre", &["no", "simple", "ensemble"]),
    ("disre-weighting", &["conservative", "equal"]),
    ("free-energy", &["no", "yes", "yes", "static", "slow-growth", "expanded", "expanded"]),
    ("couple-lambda0", &["vdw-q", "vdw", "q", "none"]),
    ("couple-lambda1", &["vdw-q", "vdw", "q", "none"]),
    ("dhdl-print-energy", &["no", "total", "potential", "yes"]),
    ("sc-function", &["beutler", "gapsys"]),
    ("separate-dhdl-file", &["yes", "no"]),
    ("dhdl-derivatives", &["yes", "no"]),
    ("simulated-tempering-scaling", &["geometric", "exponential", "linear"]),
    ("lmc-stats", &["no", "metropolis-transition", "minvar", "wang-landau"]),
    ("lmc-move", &["no", "metropolis", "barker", "gibbs", "metropolized-gibbs"]),
    ("lmc-weights-equil", &["no", "yes", "wl-delta", "number-steps", "count-ratio"]),
    ("swapcoords", &["no", "X", "y", "Z"]),
    ("adress", &["no"]),
    ("mts-level2-forces", &["longrange-nonbonded", "nonbonded Pair angle", "dihedral pull awh x"]),
    ("fmm-backend", &["inactive", "exafmm", "fmsolvr", "f", "ina"]),
    ("fmm-exafmm-direct-provider", &["GROMACS", "FMM", "F"]),
    ("fmm-exafmm-tree-type", &["uniform", "adaptive"]),
    ("fmm-fmsolvr-direct-provider", &["GROMACS", "FMM", "G"]),
    (
        "density-guided-simulation-similarity-measure",
        &["inner-product", "cross", "relative-entropy"],
    ),
    ("density-guided-simulation-atom-spreading-weight", &["unity", "m", "charge"]),
    ("qmmm-cp2k-qmmethod", &["PBE", "PBE-", "B3LYP-D3", "GFN", "INPUT", "SCC-DFTB"]),
    ("qmmm-cp2k-dftb-electrostatic-coupling", &["point-charge", "gauss"]),
    ("nnpot-embedding", &["mechanical", "electrostatic-model"]),
];

const YES_NO: &[&str] = &[
    "mts",
    "periodic-molecules",
    "print-nose-hoover-chain-variables",
    "QMMM",
    "gen-vel",
    "continuation",
    "unconstrained-start",
    "Shake-SOR",
    "morse",
    "disre-mixed",
    "orire",
    "couple-intramol",
    "sc-coul",
    "deform-init-flow",
    "simulated-tempering",
    "symmetrized-transition-matrix",
    "wl-oneovert",
    "massw-split0",
    "massw-split1",
    "density-guided-simulation-active",
    "density-guided-simulation-normalize-densities",
    "density-guided-simulation-adaptive-force-scaling",
    "qmmm-cp2k-active",
    "colvars-active",
    "nnpot-active",
    "fmm-fmsolvr-dipole-compensation",
    "fmm-fmsolvr-sparse",
];

const INTEGERS: &[&str] = &[
    "nsteps",
    "init-step",
    "simulation-part",
    "mts-levels",
    "mts-level2-factor",
    "nstcomm",
    "ld-seed",
    "niter",
    "nstcgsteep",
    "nbfgscorr",
    "nstxout",
    "nstvout",
    "nstfout",
    "nstlog",
    "nstcalcenergy",
    "nstenergy",
    "nstxout-compressed",
    "nstxtcout",
    "nstlist",
    "fourier-nx",
    "fourier-ny",
    "fourier-nz",
    "pme-order",
    "nsttcouple",
    "nh-chain-length",
    "nstpcouple",
    "gen-seed",
    "lincs-order",
    "lincs-iter",
    "nstdisreout",
    "nstorireout",
    "init-lambda-state",
    "nstdhdl",
    "calc-lambda-neighbors",
    "sc-power",
    "dh_hist_size",
    "nstexpanded",
    "weight-equil-number-all-lambda",
    "weight-equil-number-samples",
    "weight-equil-number-steps",
    "lmc-seed",
    "lmc-repeats",
    "lmc-gibbsdelta",
    "lmc-forced-nstart",
    "nst-transition-matrix",
    "mininum-var-min",
    "weight-c-range",
    "swap-frequency",
    "coupl-steps",
    "iontype0-in-A",
    "iontype1-in-B",
    "userint1",
    "userint2",
    "userint3",
    "userint4",
    "density-guided-simulation-nst",
    "qmmm-cp2k-qmcharge",
    "qmmm-cp2k-qmmultiplicity",
    "colvars-seed",
    "fmm-exafmm-order",
    "fmm-exafmm-direct-range",
    "fmm-exafmm-tree-depth",
    "fmm-exafmm-max-particles-per-cell",
    "fmm-fmsolvr-order",
    "fmm-fmsolvr-direct-range",
    "fmm-fmsolvr-tree-depth",
];

const REALS: &[&str] = &[
    "tinit",
    "dt",
    "mass-repartition-factor",
    "bd-fric",
    "emtol",
    "emstep",
    "fcstep",
    "rtpi",
    "compressed-x-precision",
    "xtc-precision",
    "verlet-buffer-tolerance",
    "verlet-buffer-drift",
    "verlet-buffer-pressure-tolerance",
    "rlist",
    "rcoulomb-switch",
    "rcoulomb",
    "epsilon-r",
    "epsilon-rf",
    "rvdw-switch",
    "rvdw",
    "table-extension",
    "fourierspacing",
    "ewald-rtol",
    "ewald-rtol-lj",
    "epsilon-surface",
    "ensemble-temperature",
    "tau-p",
    "gen-temp",
    "shake-tol",
    "lincs-warnangle",
    "wall-r-linpot",
    "wall-ewald-zfac",
    "disre-fc",
    "disre-tau",
    "orire-fc",
    "orire-tau",
    "init-lambda",
    "delta-lambda",
    "sc-alpha",
    // sc-r-power is not here: run input files with other values than 6 are not read.
    "sc-sigma",
    "sc-gapsys-scale-linpoint-lj",
    "sc-gapsys-scale-linpoint-q",
    "sc-gapsys-sigma-lj",
    "dh_hist_spacing",
    "cos-acceleration",
    "sim-temp-low",
    "sim-temp-high",
    "weight-equil-wl-delta",
    "weight-equil-count-ratio",
    "mc-temperature",
    "wl-scale",
    "wl-ratio",
    "init-wl-delta",
    "cyl0-r",
    "cyl0-up",
    "cyl0-down",
    "cyl1-r",
    "cyl1-up",
    "cyl1-down",
    "bulk-offsetA",
    "bulk-offsetB",
    "threshold",
    "userreal1",
    "userreal2",
    "userreal3",
    "userreal4",
    "density-guided-simulation-force-constant",
    "density-guided-simulation-gaussian-transform-spreading-width",
    "density-guided-simulation-gaussian-transform-spreading-range-in-multiples-of-width",
    "density-guided-simulation-adaptive-force-scaling-time-constant",
    "nnpot-link-distance",
    "nnpot-pair-cutoff",
    "nnpot-nnp-charge",
];

const TEXTS: &[&str] = &[
    "include",
    "define",
    "title",
    "ns-type",
    "cpp",
    "comm-grps",
    "compressed-x-grps",
    "xtc-grps",
    "energygrps",
    "energygrp-table",
    "tc-grps",
    "tau-t",
    "ref-t",
    "QMMM-grps",
    "annealing",
    "annealing-npoints",
    "annealing-time",
    "annealing-temp",
    "energygrp-excl",
    "IMD-group",
    "orire-fitgrp",
    "couple-moltype",
    "acc-grps",
    "accelerate",
    "freezegrps",
    "freezedim",
    "split-group0",
    "split-group1",
    "solvent-group",
    "iontype0-name",
    "iontype1-name",
    "user1-grps",
    "user2-grps",
    "density-guided-simulation-group",
    "density-guided-simulation-reference-density-filename",
    "qmmm-cp2k-qmgroup",
    "qmmm-cp2k-qmfilenames",
    "colvars-configfile",
    "nnpot-modelfile",
    "nnpot-input-group",
    "nnpot-link-type",
    "unknown",
    "nstcheckpoint",
];

/// Parameters with several numbers, and how many.
const LISTS: &[(&str, &[u64])] = &[
    ("compressibility", &[1, 2, 6]),
    ("ref-p", &[1, 2, 6]),
    ("deform", &[6, 6, 6, 5, 7]),
    ("electric-field-x", &[4, 4, 4, 3]),
    ("electric-field-y", &[4, 4, 4, 5]),
    ("electric-field-z", &[4]),
    ("density-guided-simulation-shift-vector", &[3, 3, 2]),
    ("density-guided-simulation-transformation-matrix", &[9, 9, 8]),
    ("wall-density", &[1, 2]),
];

const LAMBDAS: &[&str] = &[
    "fep-lambdas",
    "foreign-lambda",
    "mass-lambdas",
    "coul-lambdas",
    "vdw-lambdas",
    "bonded-lambdas",
    "restraint-lambdas",
    "temperature-lambdas",
    "init-lambda-weights",
    "init-lambda-counts",
    "init-wl-histogram-counts",
];

fn integer(g: &mut Gen, careful: bool) -> String {
    match if careful { 3 + g.below(37) } else { g.below(40) } {
        0 => g.pick(&["1.0", "x", "0x10", "3 4", "+", "1e3"]).to_owned(),
        1 => g.pick(&["2147483648", "-2147483649", "9223372036854775807"]).to_owned(),
        2 => g.pick(&["9223372036854775808", "-99999999999999999999"]).to_owned(),
        3..=9 => g.int(-5, 2).to_string(),
        10 => format!("+{}", g.below(9)),
        11 => format!("00{}", g.below(99)),
        _ => g.int(0, 5000).to_string(),
    }
}

fn real(g: &mut Gen, careful: bool) -> String {
    match if careful { 2 + g.below(58) } else { g.below(60) } {
        0 => g.pick(&["x", "1,5", "1.0.0", "1e", "--1", "1 2"]).to_owned(),
        1 => g.pick(&["inf", "nan", "1e39", "1e-46", "-1e400", "1e-310", "1e-400"]).to_owned(),
        2 => g.pick(&["0x1.8p1", "1e+05", ".5", "5.", "-0", "1E-3"]).to_owned(),
        3..=9 => g.int(-2, 2).to_string(),
        10..=19 => format!("{:.3e}", g.f64(0.0, 1e-3)),
        _ => format!("{:.4}", g.f64(0.0, 3.0)),
    }
}

/// The name as people write it.
fn variant(g: &mut Gen, name: &str) -> String {
    match g.below(8) {
        0 => name.replace('-', "_"),
        1 => name.to_uppercase(),
        2 => name.replacen('-', "", 1),
        _ => name.to_owned(),
    }
}

fn random_file(g: &mut Gen) -> String {
    let mut lines = Vec::new();
    // Most files have few mistakes, or nothing would be compared.
    let careful = g.chance(0.6);
    let state = g.below(7);
    for (name, values) in NAMED {
        if g.chance(0.12) {
            let value = if !careful && g.chance(0.05) { "wrong" } else { g.pick(values) };
            lines.push((name.to_string(), variant(g, value)));
        }
    }
    for name in YES_NO {
        if g.chance(0.15) {
            let value = if name.contains("active") || name.contains("mm-") || name.contains("dens")
            {
                g.pick(&["yes", "TRUE", "1", "no", "false", "0"])
            } else {
                g.pick(&["yes", "no", "Yes"])
            };
            lines.push((name.to_string(), value.to_owned()));
        }
    }
    let share = if careful { 0.03 } else { 0.2 };
    for name in INTEGERS {
        if g.chance(share) {
            lines.push((name.to_string(), integer(g, careful)));
        }
    }
    for name in REALS {
        if g.chance(share) {
            lines.push((name.to_string(), real(g, careful)));
        }
    }
    for name in TEXTS {
        if g.chance(0.05) {
            let text = g.pick(&["System", "a b  c", "-DA=B", "0.1 0.2", "name;comment", "Ü"]);
            lines.push((name.to_string(), text.to_owned()));
        }
    }
    for (name, counts) in LISTS {
        if g.chance(0.12) {
            let n = if careful && counts.len() > 3 { counts[0] } else { g.pick(counts) };
            let list: Vec<_> = (0..n).map(|_| real(g, careful)).collect();
            lines.push((name.to_string(), list.join(" ")));
        }
    }
    for name in LAMBDAS {
        if g.chance(0.25) {
            let n = if !careful && g.chance(0.05) { state + 1 } else { state };
            let list: Vec<_> = (0..n)
                .map(|_| {
                    if name.contains("counts") && (careful || g.chance(0.95)) {
                        g.below(1000).to_string()
                    } else {
                        format!("{:.2}", g.f64(0.0, 1.0))
                    }
                })
                .collect();
            lines.push((name.to_string(), list.join("  ")));
        }
    }
    if g.chance(0.1) {
        let n = g.int(0, 3);
        lines.push(("nwall".to_owned(), n.to_string()));
        let types = ["CA", "CB", "CC"][..usize::try_from(n).unwrap()].join(" ");
        lines.push(("wall_atomtype".to_owned(), types));
        let density: Vec<_> = (0..n).map(|_| format!("{:.2}", g.f64(-0.1, 9.0))).collect();
        lines.push(("wall-density".to_owned(), density.join(" ")));
    }
    if g.chance(0.1) {
        lines.push(("iontypes".to_owned(), g.int(-1, 3).to_string()));
        lines.push(("swapcoords".to_owned(), "z".to_owned()));
    }
    let mut text = String::new();
    while !lines.is_empty() {
        let n = usize::try_from(g.below(lines.len() as u64)).unwrap();
        let (name, value) = lines.swap_remove(n);
        if !careful && g.chance(0.01) {
            text += g.pick(&["=\n", "word\n", "= x\n", "\t = = 2\n", "a = b = c\n"]);
        }
        let blank = g.pick(&[" ", "", "\t", "   "]);
        let end = g.pick(&["\n", "\n", " ; c = d\n", "\r\n", "  \n\n"]);
        write!(text, "{}{blank}={blank}{value}{end}", variant(g, &name)).unwrap();
    }
    text
}

#[test]
fn random_parameter_files_are_read_identically() {
    let mut g = Gen::new(0x4d44_5001);
    let checker = Checker::new("mdp-random");
    let mut counts = [0; 3];
    for _ in 0..3000 {
        counts[checker.compare(random_file(&mut g).as_bytes(), g.chance(0.5)) as usize] += 1;
    }
    let [same, errors, skipped] = counts;
    println!("{same} read, {errors} with errors, {skipped} skipped");
    assert!(same > 500 && errors > 300 && skipped < 1200, "{counts:?}");
}

/// Values around the limits of the checks, for parameters that go into them.
const LIMITS: &[(&str, &[&str])] = &[
    (
        "integrator",
        &["md", "md", "md-vv", "md-vv-avek", "sd", "bd", "l-bfgs", "steep", "tpi", "mimic"],
    ),
    ("dt", &["0.002", "0.002", "0", "0.5", "-0.001"]),
    ("nsteps", &["1000", "0", "-1", "10"]),
    ("mts", &["yes", "no"]),
    ("mts-level2-factor", &["2", "4", "1", "3", "0"]),
    ("mts-level2-forces", &["longrange-nonbonded", "longrange-nonbonded nonbonded pair", "angle"]),
    ("comm-mode", &["linear", "angular", "none", "Linear-acceleration-correction"]),
    ("nstcomm", &["100", "0", "-10", "1", "10"]),
    ("nstcalcenergy", &["100", "-1", "0", "1", "7", "12"]),
    ("nstenergy", &["100", "0", "10", "50", "13"]),
    ("nstlog", &["100", "0", "7"]),
    ("nstfout", &["0", "3", "8"]),
    ("nstdhdl", &["50", "0", "10", "3", "200"]),
    ("nstlist", &["10", "11", "0", "1", "-1", "20"]),
    ("cutoff-scheme", &["verlet", "verlet", "verlet", "verlet", "verlet", "group"]),
    ("pbc", &["xyz", "xyz", "no", "xy", "screw", "unset"]),
    ("periodic-molecules", &["yes", "no"]),
    ("verlet-buffer-tolerance", &["0.005", "-1", "-1", "0"]),
    ("verlet-buffer-pressure-tolerance", &["0.5", "-1", "0"]),
    ("rlist", &["1", "1.2", "0", "-1", "0.9"]),
    ("rcoulomb", &["1", "1", "1.2", "0", "-1", "0.8"]),
    ("rvdw", &["1", "1", "1.2", "0", "-1", "0.8"]),
    ("rcoulomb-switch", &["0", "0.95", "0.94", "1", "1.1"]),
    ("rvdw-switch", &["0", "0.9", "0.5", "0.4", "1", "1.1"]),
    (
        "coulombtype",
        &[
            "cut-off",
            "PME",
            "PME",
            "Ewald",
            "P3M-AD",
            "Poisson",
            "Switch",
            "Shift",
            "User",
            "reaction-field",
            "Generalized-Reaction-Field (unused)",
            "Generalized-Born (unused)",
            "Reaction-Field-nec (unsupported)",
            "PME-User",
            "PME-Switch",
            "PME-User-Switch",
            "Reaction-Field-zero",
            "FMM",
        ],
    ),
    (
        "coulomb-modifier",
        &["none", "potential-shift", "Potential-shift-Verlet", "Potential-switch", "force-switch"],
    ),
    ("vdwtype", &["cut-off", "PME", "switch", "shift", "user", "Encad-shift (unused)"]),
    (
        "vdw-modifier",
        &["none", "potential-shift", "potential-switch", "force-switch", "Exact-cutoff"],
    ),
    ("epsilon-r", &["1", "2", "0", "-1", "78"]),
    ("epsilon-rf", &["0", "1", "2", "78"]),
    ("epsilon-surface", &["0", "1"]),
    ("DispCorr", &["no", "EnerPres"]),
    ("pme-order", &["4", "3", "2", "8", "9", "12", "13"]),
    ("ewald-geometry", &["3d", "3dc"]),
    (
        "tcoupl",
        &["no", "yes", "berendsen", "nose-hoover", "andersen", "andersen-massive", "v-rescale"],
    ),
    ("nsttcouple", &["1", "10"]),
    ("nh-chain-length", &["1", "0", "10"]),
    (
        "pcoupl",
        &["no", "berendsen", "Parrinello-Rahman", "isotropic", "MTTK", "c-rescale", "c-rescale"],
    ),
    ("pcoupltype", &["isotropic", "semiisotropic", "surface-tension"]),
    ("nstpcouple", &["-1", "-1", "1", "10", "11"]),
    ("tau-p", &["5", "0", "0.05", "0.4", "1.3", "-1"]),
    ("compressibility", &["4.5e-5 4.5e-5", "0 0", "-1 1", "1 -1"]),
    ("continuation", &["yes", "no"]),
    ("ld-seed", &["-1", "5"]),
    ("gen-vel", &["yes", "no"]),
    ("constraints", &["none", "h-bonds"]),
    ("morse", &["yes", "no"]),
    ("free-energy", &["yes", "yes", "no", "expanded", "expanded", "slow-growth"]),
    ("init-lambda", &["-1", "0", "0.5", "1.5", "1"]),
    ("init-lambda-state", &["-1", "0", "1", "3", "5"]),
    ("delta-lambda", &["0", "0", "0.001", "-0.001", "1e-6"]),
    ("sc-alpha", &["0", "0.5", "-1"]),
    ("sc-power", &["1", "2", "3"]),
    ("sc-coul", &["yes", "no"]),
    ("sc-function", &["beutler", "gapsys"]),
    ("sc-gapsys-scale-linpoint-lj", &["0", "1", "0.5", "-0.1"]),
    ("sc-gapsys-scale-linpoint-q", &["0", "0.3", "-0.1"]),
    ("couple-moltype", &["SOL"]),
    ("couple-lambda0", &["vdw-q", "vdw", "q", "none"]),
    ("couple-lambda1", &["vdw-q", "vdw", "q", "none"]),
    ("simulated-tempering", &["yes", "no"]),
    ("simulated-tempering-scaling", &["geometric", "exponential", "linear"]),
    ("sim-temp-low", &["300", "0", "-1", "310"]),
    ("sim-temp-high", &["310", "350", "0", "-1"]),
    ("nstexpanded", &["-1", "0", "100", "70"]),
    (
        "lmc-weights-equil",
        &[
            "no",
            "yes",
            "wl-delta",
            "number-all-lambda",
            "number-steps",
            "number-samples",
            "count-ratio",
        ],
    ),
    ("weight-equil-number-all-lambda", &["-1", "0", "5"]),
    ("weight-equil-number-samples", &["-1", "0", "5"]),
    ("weight-equil-number-steps", &["-1", "0", "5"]),
    ("weight-equil-wl-delta", &["-1", "0", "0.5"]),
    ("weight-equil-count-ratio", &["-1", "0", "0.5"]),
    (
        "lmc-stats",
        &["no", "metropolis-transition", "minvar", "wang-landau", "weighted-wang-landau"],
    ),
    ("lmc-move", &["no", "metropolis", "gibbs"]),
    ("lmc-repeats", &["1", "0"]),
    ("lmc-forced-nstart", &["0", "5", "-1"]),
    ("mininum-var-min", &["100", "0"]),
    ("weight-c-range", &["0", "-1"]),
    ("wl-scale", &["0.8", "0", "1"]),
    ("wl-ratio", &["0.8", "0", "1"]),
    ("init-wl-delta", &["1", "0", "-1"]),
    ("mc-temperature", &["-1", "0", "300"]),
    ("nst-transition-matrix", &["0", "100", "21", "-7"]),
    ("nbfgscorr", &["10", "0"]),
    ("QMMM", &["no", "no", "no", "yes"]),
    ("cos-acceleration", &["0", "0.1"]),
    ("deform", &["1 0 0 0 0 0", "0 0 0 0 0 -1", "0 0 0 0 0 0"]),
    ("deform-init-flow", &["yes", "no"]),
    ("density-guided-simulation-active", &["yes", "no"]),
    ("density-guided-simulation-nst", &["1", "5", "100"]),
];

/// A file of parameters that go together, but for some of them.
fn limits_file(g: &mut Gen) -> String {
    let mut text = String::new();
    let share = g.pick(&[0.05, 0.15, 0.4, 0.8]);
    for (name, values) in LIMITS {
        if g.chance(share) {
            writeln!(text, "{name} = {}", g.pick(values)).unwrap();
        }
    }
    let states = g.below(9);
    let whole = g.chance(0.3);
    let limit = g.pick(&[1.0, 1.0, 1.2]);
    for name in &LAMBDAS[..8] {
        if g.chance(share) && *name != "foreign-lambda" {
            let least = g.pick(&[0.0, 0.0, 0.0, -0.1]);
            let list: Vec<_> = (0..states)
                .map(|_| match (whole, g.below(6)) {
                    (true, n) => (n % 2).to_string(),
                    (_, 0) => "0".to_owned(),
                    (_, 1) => "1.0".to_owned(),
                    _ => format!("{:.3}", g.f64(least, limit)),
                })
                .collect();
            writeln!(text, "{name} = {}", list.join(" ")).unwrap();
        }
    }
    if g.chance(share) {
        let n = g.pick(&[1, 2, 2, 2]);
        let density = g.pick(&["1", "3.5", "0.001"]);
        let last = g.pick(&["1", "2", "0"]);
        let words = |a, b| if n == 1 { b } else { a };
        let types = words("CA CB", "CA");
        writeln!(text, "nwall = {n}\nwall-atomtype = {types}").unwrap();
        writeln!(text, "wall-density = {}", words(&format!("{density} {last}"), density)).unwrap();
        writeln!(text, "wall-ewald-zfac = {}", g.pick(&["3", "2", "1.9"])).unwrap();
        writeln!(text, "{}", g.pick(&["", "pbc = xy", "pbc = xy"])).unwrap();
    }
    if g.chance(share / 2.0) {
        let list = |g: &mut Gen| (0..6).map(|_| g.pick(&["1", "0", "2"])).collect::<Vec<_>>();
        writeln!(text, "pcoupltype = anisotropic\nref-p = {}", list(g).join(" ")).unwrap();
        writeln!(text, "compressibility = {}", list(g).join(" ")).unwrap();
    }
    // The first of the lines with the same name counts.
    let mut seen = std::collections::HashSet::new();
    let lines = text
        .lines()
        .rev()
        .filter(|l| l.split_once(" = ").is_some_and(|(name, _)| seen.insert(name.to_owned())));
    let text: String = lines.map(|l| l.to_owned() + "\n").collect();
    // Whether 300 - 300 exp(1)/e is exactly 0 depends on the compiler and the C library.
    if text.contains("exponential") { text.replace("high = 0", "high = 1e-3") } else { text }
}

#[test]
fn parameters_are_checked_identically() {
    let mut g = Gen::new(0x4d44_5002);
    let checker = Checker::new("mdp-limits");
    let mut counts = [0; 3];
    for _ in 0..3000 {
        counts[checker.compare(limits_file(&mut g).as_bytes(), true) as usize] += 1;
    }
    let [same, errors, skipped] = counts;
    println!("{same} accepted, {errors} with errors, {skipped} skipped");
    assert!(same > 100 && errors > 1000 && skipped < 800, "{counts:?}");
}
