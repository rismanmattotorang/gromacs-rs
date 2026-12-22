// SPDX-License-Identifier: LGPL-2.1-or-later
//! Measures how much builds of the C++ GROMACS differ from each other, and how much
//! `gmx mdrun` of this repository differs from them: the base of the tolerance classes
//! (SPECS §13.2). Writes a report in Markdown.
//!
//! Started by `cargo xtask calibrate`. Arguments: directory of the oracle builds, the
//! program `gmx` of this repository, and the file for the report.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use gmx_io::kvt::KvtValue;
use gmx_io::tpr::{self, Tpr};
use gmx_io::{edr, trr};
use gmx_testkit::refdata;

/// Steps of the short runs.
const STEPS: i64 = 200;
/// Steps after which positions are compared.
const AT: [usize; 6] = [1, 10, 20, 50, 100, 200];
/// Steps of the runs that measure the drift of the energy, and the parts they are cut into.
const DRIFT_STEPS: i64 = 100_000;
const DRIFT_PARTS: usize = 5;

/// Systems that together use all parts of the force field and of the step loop.
const SYSTEMS: [(&str, &str); 14] = [
    ("runs/md-nve", "water, PME"),
    ("runs/md-nosehoover", "water, PME, Nosé–Hoover, Parrinello–Rahman"),
    ("runs/sd-flexible", "flexible water, SD"),
    ("runs/vv-nve", "water, PME, velocity Verlet"),
    ("runs/vv-mttk", "flexible water, MTTK"),
    ("runs/avek-nosehoover", "water, average kinetic energies"),
    ("runs/md-shake", "peptide in water, SHAKE"),
    ("runs/md-solute", "peptide in water, virtual sites, position restraints"),
    ("runs/md-nmr", "protein fragment, distance and orientation restraints"),
    ("mdrun/spc216-ljpme", "water, LJ-PME"),
    ("mdrun/spc216-ewald", "water, plain Ewald sum"),
    ("mdrun/methanol-pme", "methanol, PME"),
    ("mdrun/alanine-field", "peptide in water, electric field"),
    ("mdrun/villin-pme", "protein in vacuum at an energy minimum, PME"),
];

/// One program that runs a system.
struct Engine {
    name: &'static str,
    program: PathBuf,
    plain_kernels: bool,
}

/// Results of a run.
struct Run {
    names: Vec<edr::EnergyName>,
    energies: Vec<Vec<f64>>,
    x: Vec<Vec<[f64; 3]>>,
    f: Vec<Vec<[f64; 3]>>,
}

/// The run with another length and output, and with a pair search in each step, so that no
/// program misses pairs that another one happens to have in its list.
fn prepare(tpr: &mut Tpr, steps: i64, every: i32, search: bool) {
    let ir = tpr.ir.as_mut().unwrap();
    ir.nsteps = steps;
    if search {
        ir.nstlist = 1;
    }
    let Some((_, KvtValue::Object(output))) =
        ir.params.properties.iter_mut().find(|(k, _)| k == "output-control")
    else {
        panic!("no output control")
    };
    for (key, value) in &mut output.properties {
        let n = match key.as_str() {
            "nstxout" | "nstfout" if search => 1,
            "nstcalcenergy" | "nstenergy" => every,
            "nstxout" | "nstfout" | "nstvout" | "nstlog" | "nstxout-compressed" => 0,
            _ => continue,
        };
        *value = KvtValue::Int(n);
    }
}

fn run(engine: &Engine, dir: &Path, input: &Path) -> Option<Run> {
    if !engine.program.is_file() {
        return None;
    }
    std::fs::create_dir_all(dir).unwrap();
    let mut command = Command::new(&engine.program);
    command
        .current_dir(dir)
        .args(["mdrun", "-ntmpi", "1", "-ntomp", "1", "-reprod", "-noconfout", "-s"])
        .arg(input)
        .env("GMX_DD_SINGLE_RANK", "0")
        .env("GMX_DISABLE_MODULAR_SIMULATOR", "1")
        .env("GMX_MAXBACKUP", "-1");
    if engine.plain_kernels {
        command.env("GMX_DISABLE_SIMD_KERNELS", "1");
    }
    let out = command.output().unwrap();
    if !out.status.success() {
        let text = String::from_utf8_lossy(&out.stderr);
        let tail: Vec<&str> = text.lines().rev().take(12).collect();
        eprintln!("{} failed in {}: {tail:?}", engine.name, dir.display());
        return None;
    }
    let file = edr::EdrFile::read(&dir.join("ener.edr")).unwrap();
    let frames = trr::read_file(&dir.join("traj.trr")).unwrap_or_default();
    let vectors = |v: &trr::TrrVecs| -> Vec<[f64; 3]> {
        match v {
            trr::TrrVecs::Single(v) => v.iter().map(|v| v.map(f64::from)).collect(),
            trr::TrrVecs::Double(v) => v.clone(),
        }
    };
    let run = Run {
        names: file.names,
        energies: file.frames.iter().map(|f| f.energies.iter().map(|e| e.e).collect()).collect(),
        x: frames.iter().filter_map(|f| f.x.as_ref()).map(vectors).collect(),
        f: frames.iter().filter_map(|f| f.f.as_ref()).map(vectors).collect(),
    };
    std::fs::remove_dir_all(dir).unwrap();
    Some(run)
}

fn rms(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a.iter().flatten().zip(b.iter().flatten()).map(|(a, b)| (a - b).powi(2)).sum();
    (sum / a.len() as f64).sqrt()
}

/// Root mean square difference of forces, relative to the forces.
fn force(a: &Run, b: &Run) -> f64 {
    rms(&a.f[0], &b.f[0]) / rms(&b.f[0], &vec![[0.0; 3]; b.f[0].len()])
}

/// Positions whose difference is a box vector are the same.
fn position(a: &Run, b: &Run, step: usize) -> f64 {
    match (a.x.get(step), b.x.get(step)) {
        (Some(a), Some(b)) => rms(a, b),
        _ => f64::NAN,
    }
}

/// The largest difference of energies (or of the virial) in the first step, relative to the
/// largest energy.
fn energy(a: &Run, b: &Run, virial: bool) -> f64 {
    let mut largest = 0.0_f64;
    let mut worst = 0.0_f64;
    for (i, name) in b.names.iter().enumerate().filter(|(_, n)| n.unit == "kJ/mol") {
        largest = largest.max(b.energies[0][i].abs());
        let j = a.names.iter().position(|n| n.name == name.name).unwrap();
        if name.name.starts_with("Vir-") == virial {
            worst = worst.max((a.energies[0][j] - b.energies[0][i]).abs());
        }
    }
    worst / largest
}

/// The slope of the energy of a run without coupling, in kJ/mol/ps per atom: the mean over
/// parts of the run, and its standard error.
fn drift(run: &Run, atoms: f64, ps: f64) -> (f64, f64) {
    let term = run.names.iter().position(|n| n.name == "Total Energy").unwrap();
    let y: Vec<f64> = run.energies.iter().map(|e| e[term]).collect();
    let interval = ps / (y.len() - 1) as f64;
    let slope = |y: &[f64]| {
        let n = y.len() as f64;
        let mean = y.iter().sum::<f64>() / n;
        let middle = (n - 1.0) / 2.0;
        let (mut top, mut bottom) = (0.0, 0.0);
        for (i, y) in y.iter().enumerate() {
            top += (i as f64 - middle) * (y - mean);
            bottom += (i as f64 - middle).powi(2);
        }
        top / bottom / interval / atoms
    };
    let slopes: Vec<f64> = y.chunks_exact(y.len() / DRIFT_PARTS).map(slope).collect();
    let n = slopes.len() as f64;
    let mean = slopes.iter().sum::<f64>() / n;
    let variance = slopes.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (variance / n).sqrt())
}

/// Largest value over pairs of builds of the C++ GROMACS in mixed precision.
fn spread(runs: &BTreeMap<&str, Run>, f: &dyn Fn(&Run, &Run) -> f64) -> f64 {
    let own: Vec<&Run> = MIXED.iter().filter_map(|n| runs.get(n)).collect();
    let mut worst = 0.0_f64;
    for i in 0..own.len() {
        for j in 0..i {
            worst = worst.max(f(own[i], own[j]));
        }
    }
    worst
}

/// Smallest and largest difference of our run from those builds.
fn ours(runs: &BTreeMap<&str, Run>, f: &dyn Fn(&Run, &Run) -> f64) -> (f64, f64) {
    let port = &runs[PORT];
    MIXED
        .iter()
        .filter_map(|n| runs.get(n))
        .map(|r| f(port, r))
        .fold((f64::INFINITY, 0.0), |(low, high), d| (low.min(d), high.max(d)))
}

const MIXED: [&str; 3] = ["plain", "simd", "none"];
const AGAIN: &str = "again";
const DOUBLE: &str = "double";
const PORT: &str = "port";

fn main() {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [builds, port, report] = &args[..] else {
        panic!("usage: calibrate <directory of builds> <gmx> <report>")
    };
    // The programs are started in other directories.
    let (builds, port) = (builds.canonicalize().unwrap(), port.canonicalize().unwrap());
    let engine = |name, program: PathBuf, plain_kernels| Engine { name, program, plain_kernels };
    let engines = [
        engine("plain", builds.join("build/bin/gmx"), true),
        engine(AGAIN, builds.join("build/bin/gmx"), true),
        engine("simd", builds.join("build/bin/gmx"), false),
        engine("none", builds.join("build-none/bin/gmx"), false),
        engine(DOUBLE, builds.join("build-double/bin/gmx_d"), true),
        engine(PORT, port, false),
    ];
    let work = std::env::temp_dir().join(format!("gmx-calibrate-{}", std::process::id()));
    std::fs::create_dir_all(&work).unwrap();
    let all = |name: &str, steps: i64, every: i32, search: bool| -> BTreeMap<&str, Run> {
        let mut tpr = tpr::read_file(refdata::path(&format!("{name}.tpr"))).unwrap();
        prepare(&mut tpr, steps, every, search);
        let input = work.join("input.tpr");
        tpr::write_file(&input, &tpr, "calibrate").unwrap();
        std::thread::scope(|s| {
            let runs: Vec<_> = engines
                .iter()
                .filter(|e| search || e.name != AGAIN)
                .map(|e| (e.name, s.spawn(|| run(e, &work.join(e.name), &input))))
                .collect();
            runs.into_iter().filter_map(|(n, r)| Some((n, r.join().unwrap()?))).collect()
        })
    };

    let mut forces = String::new();
    let mut energies = String::new();
    let mut positions = String::new();
    // Runs that were done twice with the same program, and those with the same result.
    let (mut repeated, mut identical) = (0, 0);
    for (name, what) in SYSTEMS {
        eprintln!("{name}");
        let runs = all(name, STEPS, 1, true);
        assert!(runs.contains_key(PORT), "{name}: our run failed");
        if runs.len() < engines.len() {
            eprintln!("{name}: only {:?}", runs.keys());
        }
        if let (Some(a), Some(b)) = (runs.get("plain"), runs.get(AGAIN)) {
            repeated += 1;
            identical += usize::from(a.x == b.x && a.f == b.f && a.energies == b.energies);
        }
        let short = name.rsplit('/').next().unwrap();
        // How far mixed precision is from double precision.
        let precision = |f: &dyn Fn(&Run, &Run) -> f64| match runs.get(DOUBLE) {
            Some(double) => {
                let own = MIXED.iter().filter_map(|n| runs.get(n)).map(|r| f(r, double));
                format!("{:.1e} | {:.1e}", own.fold(0.0, f64::max), f(&runs[PORT], double))
            }
            None => "– | –".into(),
        };
        let row = |f: &dyn Fn(&Run, &Run) -> f64| {
            let (low, high) = ours(&runs, f);
            format!("{:.1e} | {low:.1e} | {high:.1e} | {}", spread(&runs, f), precision(f))
        };
        writeln!(forces, "| `{short}` | {what} | {} |", row(&force)).unwrap();
        for virial in [false, true] {
            let kind = if virial { "virial" } else { "energies" };
            let f = |a: &Run, b: &Run| energy(a, b, virial);
            writeln!(energies, "| `{short}` | {kind} | {} |", row(&f)).unwrap();
        }
        let cell = |step: usize| {
            let f = |a: &Run, b: &Run| position(a, b, step);
            format!("{:.0e} / {:.0e}", spread(&runs, &f), ours(&runs, &f).0)
        };
        let cells: Vec<String> = AT.iter().map(|&s| cell(s)).collect();
        writeln!(positions, "| `{short}` | {} |", cells.join(" | ")).unwrap();
    }

    let mut drifts = String::new();
    let drifters: Vec<&str> = engines.iter().map(|e| e.name).filter(|n| *n != AGAIN).collect();
    for name in ["runs/md-nve", "runs/vv-nve"] {
        eprintln!("{name}, drift");
        let runs = all(name, DRIFT_STEPS, 10, false);
        let tpr = tpr::read_file(refdata::path(&format!("{name}.tpr"))).unwrap();
        let atoms = f64::from(tpr.mtop.unwrap().natoms);
        let ps = DRIFT_STEPS as f64 * tpr.ir.unwrap().delta_t;
        let cell = |r: &Run| {
            let (mean, error) = drift(r, atoms, ps);
            format!("{:.1} ± {:.1}", 1e6 * mean, 1e6 * error)
        };
        let cells: Vec<String> =
            drifters.iter().map(|n| runs.get(n).map_or("–".into(), cell)).collect();
        writeln!(drifts, "| `{}` | {} |", name.rsplit('/').next().unwrap(), cells.join(" | "))
            .unwrap();
    }
    let _ = std::fs::remove_dir_all(&work);

    let columns = "C++, largest difference | ours, nearest C++ | ours, farthest C++ | \
                   C++ to double | ours to double";
    let text = format!(
        "The same program gave the same positions, forces and energies, bit for bit, in \
         {identical} of {repeated} runs that were repeated.\n\n\
         ## Forces of the first step (T1)\n\n\
         Root mean square difference, relative to the forces.\n\n\
         | Run | System | {columns} |\n|---|---|---|---|---|---|---|\n{forces}\n\
         ## Energies and virial of the first step (T2)\n\n\
         Largest difference of any term, relative to the largest term.\n\n\
         | Run | Terms | {columns} |\n|---|---|---|---|---|---|---|\n{energies}\n\
         ## Positions (T3)\n\n\
         Root mean square difference in nm after some steps: largest between builds of the C++ \
         GROMACS / ours from the nearest of them.\n\n\
         | Run | {} |\n|---|{}\n{positions}\n\
         ## Drift of the total energy at constant energy (T5)\n\n\
         {} ps with the pair list of the input, in 1e-6 kJ/mol/ps per atom: mean and standard \
         error of {DRIFT_PARTS} parts.\n\n\
         | Run | {} |\n|---|{}\n{drifts}",
        AT.map(|s| s.to_string()).join(" | "),
        "---|".repeat(AT.len()),
        DRIFT_STEPS as f64 * 0.002,
        drifters.join(" | "),
        "---|".repeat(drifters.len()),
    );
    std::fs::write(report, text).unwrap();
}
