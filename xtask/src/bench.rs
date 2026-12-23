// SPDX-License-Identifier: LGPL-2.1-or-later
//! Benchmarks of whole runs: the port against the production build of GROMACS on one input
//! (SPECS §14.1), and how the time of GROMACS divides (P0).
//!
//! Both programs write the same table of times at the end of the log, which is what is read
//! here. They run in turn, so that a change of the load of the machine meets both, and the
//! fastest of the repeats counts. GROMACS can divide the cores among threads of one rank or
//! among ranks, and would choose by itself; both are run, and the faster one counts.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::oracle;
use crate::util::{self, Ctx, Res, capture, read, run};

/// Rows of the table that the port can at best equal: arithmetic with as many operations as
/// upstream's. Their share of the time of GROMACS is p of rule R10, and a program that did
/// all the rest in no time would be 1/p times as fast (SPECS §3, proposition 9). What is
/// left is searching, copying, output and waiting.
const PARITY: [&str; 7] = [
    "Force",
    "PME mesh",
    "Vsite constr.",
    "Vsite spread",
    "Update",
    "Constraints",
    "Kinetic energy",
];

/// Systems of SPECS §14.1 with the name of the file that is looked for.
const SYSTEMS: [(&str, &str); 3] = [("P1", "benchMEM"), ("P2", "benchRIB"), ("P3", "benchPEP")];

/// What to run.
#[derive(Debug, PartialEq)]
pub(crate) struct Plan {
    pub(crate) tpr: PathBuf,
    pub(crate) steps: u32,
    pub(crate) repeats: u32,
    pub(crate) threads: Vec<u32>,
}

/// One row of a table of times: name and seconds.
type Row = (String, f64);

/// What the end of a log says.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Times {
    /// The first part of the table, whose rows add up to the total.
    activities: Vec<Row>,
    /// Parts of those rows.
    parts: Vec<Row>,
    total: f64,
    pub(crate) ns_per_day: f64,
    pub(crate) ms_per_step: f64,
    /// Steps, from the number of calls of the forces.
    steps: f64,
    /// Ranks of the run; the port has one.
    ranks: u32,
}

impl Times {
    /// Reads the last table of a log.
    fn parse(log: &str) -> Res<Self> {
        let start = log
            .rfind("A C C O U N T I N G")
            .ok_or("the log has no table of times: the run did not finish")?;
        let mut times = Self::default();
        let mut in_parts = false;
        for line in log[start..].lines() {
            if line.starts_with(" Breakdown") {
                in_parts = true;
            } else if let Some(rest) = line.strip_prefix("Performance:") {
                let numbers: Vec<f64> =
                    rest.split_whitespace().filter_map(|w| w.parse().ok()).collect();
                let [ns_per_day, _, ms_per_step, ..] = numbers[..] else {
                    return Err(format!("cannot read the performance: {line}"));
                };
                (times.ns_per_day, times.ms_per_step) = (ns_per_day, ms_per_step);
            } else if let Some((name, count, seconds)) = row(line) {
                match name {
                    "Total" => times.total = seconds,
                    _ if in_parts => times.parts.push((name.to_owned(), seconds)),
                    _ => times.activities.push((name.to_owned(), seconds)),
                }
                if name == "Force" {
                    times.steps = count;
                }
            }
        }
        if times.total <= 0.0 || times.ms_per_step <= 0.0 || times.steps <= 0.0 {
            return Err("the table of times is not complete".to_owned());
        }
        Ok(times)
    }

    fn seconds(&self, name: &str) -> f64 {
        self.activities.iter().chain(&self.parts).find(|r| r.0 == name).map_or(0.0, |r| r.1)
    }

    /// Milliseconds per step of a row.
    fn ms(&self, name: &str) -> f64 {
        self.seconds(name) / self.steps * 1000.0
    }

    /// p of rule R10.
    fn parity_share(&self) -> f64 {
        let parity: f64 = PARITY.iter().map(|n| self.seconds(n)).sum();
        parity / self.total
    }
}

/// A line of the table: name, number of calls (0 for sums), and seconds.
fn row(line: &str) -> Option<(&str, f64, f64)> {
    let line = line.strip_prefix(' ')?;
    let name = line.split("  ").next()?.trim();
    // The numbers end with seconds, cycles, and percentage.
    let numbers: Option<Vec<f64>> =
        line[name.len()..].split_whitespace().map(|w| w.parse().ok()).collect();
    match numbers?[..] {
        [_, _, calls, seconds, _, _] if !name.is_empty() => Some((name, calls, seconds)),
        [seconds, _, _] if !name.is_empty() => Some((name, 0.0, seconds)),
        _ => None,
    }
}

impl Plan {
    pub(crate) fn parse(ctx: &Ctx, system: &str, options: &[&str]) -> Res<Self> {
        let known = SYSTEMS.iter().find(|s| s.0 == system);
        let mut plan = Self {
            tpr: known.map_or_else(
                || PathBuf::from(system),
                |s| ctx.root.join(format!("target/bench/systems/{}.tpr", s.1)),
            ),
            steps: 1000,
            repeats: 3,
            threads: sweep(std::thread::available_parallelism().map_or(1, |n| n.get() as u32)),
        };
        let mut options = options.iter();
        while let Some(option) = options.next() {
            let value = options.next().ok_or_else(|| format!("{option} needs a value"))?;
            let number = |v: &str| match v.parse::<u32>() {
                Ok(n) if n > 0 => Ok(n),
                _ => Err(format!("{option}: {v} is not a positive number")),
            };
            match *option {
                "--steps" => plan.steps = number(value)?,
                "--repeats" => plan.repeats = number(value)?,
                "--threads" => plan.threads = value.split(',').map(number).collect::<Res<_>>()?,
                _ => return Err(format!("unknown option {option}")),
            }
        }
        if !plan.tpr.is_file() {
            return Err(match known {
                Some((id, name)) => format!(
                    "{id} is the public benchmark {name} of the Max Planck Institute for \
                     Multidisciplinary Sciences; save its run input file as {}",
                    plan.tpr.display()
                ),
                None => format!("{} is neither a file nor one of P1, P2, P3", plan.tpr.display()),
            });
        }
        plan.tpr = plan.tpr.canonicalize().map_err(|e| e.to_string())?;
        Ok(plan)
    }
}

/// 1, 2, 4, … and all of the machine.
fn sweep(max: u32) -> Vec<u32> {
    let mut threads: Vec<u32> =
        std::iter::successors(Some(1), |n| Some(n * 2)).take_while(|&n| n < max).collect();
    threads.push(max);
    threads
}

/// One run of `gmx mdrun` in `dir`, with `more` options.
pub(crate) fn mdrun(
    gmx: &Path,
    plan: &Plan,
    ranks: u32,
    threads: u32,
    dir: &Path,
    more: &[&str],
) -> Res<Times> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let text = |p: &Path| p.to_string_lossy().into_owned();
    let output = Command::new(gmx)
        .args(["mdrun", "-s", &text(&plan.tpr), "-deffnm", "bench"])
        .args(["-nsteps", &plan.steps.to_string(), "-ntomp", &threads.to_string()])
        .args(["-ntmpi", &ranks.to_string()])
        .args(more)
        .env("GMX_MAXBACKUP", "-1")
        .env("GMX_CYCLE_SUBCOUNTERS", "1")
        .env_remove("GMX_DISABLE_SIMD_KERNELS")
        .current_dir(dir)
        .stdout(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run {}: {e}", gmx.display()))?;
    if !output.status.success() {
        let error = String::from_utf8_lossy(&output.stderr);
        return Err(format!("{} mdrun failed: {}", gmx.display(), error.trim()));
    }
    Ok(Times { ranks, ..Times::parse(&read(&dir.join("bench.log"))?)? })
}

/// The best runs with one number of threads.
struct Result {
    threads: u32,
    port: Times,
    cxx: Times,
}

impl Result {
    /// Speed relative to GROMACS; 0.97 is the gate.
    fn ratio(&self) -> f64 {
        self.cxx.ms_per_step / self.port.ms_per_step
    }

    /// The rows of either table in the order of GROMACS.
    fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for times in [&self.cxx, &self.port] {
            for (name, _) in times.activities.iter().chain(&times.parts) {
                // "Rest" is what the rows leave over, which depends on the program.
                if !names.contains(&name.as_str()) {
                    names.push(name);
                }
            }
        }
        names.retain(|n| self.port.ms(n).max(self.cxx.ms(n)) >= 5e-4);
        names
    }
}

/// `cargo xtask bench <P1|P2|P3|file.tpr>`.
pub(crate) fn mdrun_against_oracle(ctx: &Ctx, system: &str, options: &[&str]) -> Res {
    let plan = Plan::parse(ctx, system, options)?;
    let cxx = ctx.oracle_build().with_file_name("build-production").join("bin/gmx");
    if !cxx.is_file() {
        return Err("no production build: run `cargo xtask oracle build production`".to_owned());
    }
    run(&ctx.root, "cargo", &["build", "--release", "-p", "gmx-cli"], &[])?;
    let port = ctx.root.join("target/release/gmx");
    let load = load_average();
    if load.is_some_and(|l| l > 0.5) {
        println!("warning: the machine is busy (load {:.1})", load.unwrap_or_default());
    }

    let dir = ctx.root.join("target/bench/runs");
    let mut results = Vec::new();
    for &threads in &plan.threads {
        let mut best: [Option<Times>; 2] = [None, None];
        for _ in 0..plan.repeats {
            let runs = [(0, &port, 1), (1, &cxx, 1), (1, &cxx, threads)];
            // With one core the last is the one before it.
            for &(program, gmx, ranks) in &runs[..if threads == 1 { 2 } else { 3 }] {
                let dir = dir.join(["port", "cxx"][program]);
                let times = mdrun(gmx, &plan, ranks, threads / ranks, &dir, &[])?;
                let best = &mut best[program];
                if best.as_ref().is_none_or(|b| times.ms_per_step < b.ms_per_step) {
                    *best = Some(times);
                }
            }
        }
        let [Some(port), Some(cxx)] = best else { return Err("no repeats".to_owned()) };
        let result = Result { threads, port, cxx };
        println!(
            "{threads:>3} threads: port {:.3} ms/step, GROMACS {:.3} ({} ranks), speed {:.2}x, p = {:.3}",
            result.port.ms_per_step,
            result.cxx.ms_per_step,
            result.cxx.ranks,
            result.ratio(),
            result.cxx.parity_share()
        );
        results.push(result);
    }

    let commit = capture(&ctx.root, "git", &["describe", "--always", "--dirty"]);
    let about = [
        ("system", plan.tpr.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into())),
        ("hardware", util::hardware()),
        ("commit", commit.map_or_else(|_| "unknown".to_owned(), |c| c.trim().to_owned())),
        ("rustc", capture(&ctx.root, "rustc", &["--version"])?.trim().to_owned()),
        ("oracle", format!("production build at {}", oracle::pinned_commit(ctx)?)),
        ("steps", plan.steps.to_string()),
        ("repeats", plan.repeats.to_string()),
        ("load_before", load.map_or_else(|| "unknown".to_owned(), |l| format!("{l:.2}"))),
    ];
    for (extension, text) in [("json", json(&about, &results)), ("html", html(&about, &results))] {
        let path = ctx.root.join(format!("target/bench/{}.{extension}", about[0].1));
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("written: {}", path.display());
    }
    Ok(())
}

/// Load of the last minute, where the system tells it.
pub(crate) fn load_average() -> Option<f64> {
    std::fs::read_to_string("/proc/loadavg").ok()?.split_whitespace().next()?.parse().ok()
}

fn quoted(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c.is_control() => _ = write!(out, "\\u{:04x}", u32::from(c)),
            c => out.push(c),
        }
    }
    out + "\""
}

fn json(about: &[(&str, String)], results: &[Result]) -> String {
    let mut out = String::from("{\n");
    for (key, value) in about {
        _ = writeln!(out, "  {}: {},", quoted(key), quoted(value));
    }
    let side = |t: &Times, names: &[&str]| {
        let rows: Vec<String> =
            names.iter().map(|n| format!("{}: {:.4}", quoted(n), t.ms(n))).collect();
        format!(
            "{{\"ranks\": {}, \"ns_per_day\": {}, \"ms_per_step\": {}, \"activities_ms\": {{{}}}}}",
            t.ranks,
            t.ns_per_day,
            t.ms_per_step,
            rows.join(", ")
        )
    };
    let results: Vec<String> = results
        .iter()
        .map(|r| {
            let names = r.names();
            format!(
                "    {{\"threads\": {}, \"speed\": {:.4}, \"p\": {:.4},\n     \"port\": {},\n     \"gromacs\": {}}}",
                r.threads,
                r.ratio(),
                r.cxx.parity_share(),
                side(&r.port, &names),
                side(&r.cxx, &names)
            )
        })
        .collect();
    _ = write!(out, "  \"results\": [\n{}\n  ]\n}}\n", results.join(",\n"));
    out
}

fn escaped(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn html(about: &[(&str, String)], results: &[Result]) -> String {
    let mut out = String::from(
        "<!DOCTYPE html>\n<html lang=\"en\"><meta charset=\"utf-8\"><title>gromacs-rs benchmark</title>\n\
         <style>body{font:15px/1.5 system-ui,sans-serif;margin:2rem auto;max-width:56rem;padding:0 1rem}\
         table{border-collapse:collapse;margin:1rem 0}td,th{padding:.2rem .8rem;border-bottom:1px solid #8884;\
         text-align:right;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}\
         </style>\n",
    );
    _ = writeln!(out, "<h1>{}</h1>\n<table>", escaped(&about[0].1));
    for (key, value) in &about[1..] {
        _ = writeln!(out, "<tr><td>{}</td><td>{}</td></tr>", escaped(key), escaped(value));
    }
    out.push_str(
        "</table>\n<h2>Whole step</h2>\n<table><tr><th>Threads</th><th>Port, ns/day</th>\
         <th>GROMACS, ns/day</th><th>Its ranks</th><th>Speed</th><th>p</th></tr>\n",
    );
    for r in results {
        _ = writeln!(
            out,
            "<tr><td>{}</td><td>{:.2}</td><td>{:.2}</td><td>{}</td><td>{:.2}×</td><td>{:.3}</td></tr>",
            r.threads,
            r.port.ns_per_day,
            r.cxx.ns_per_day,
            r.cxx.ranks,
            r.ratio(),
            r.cxx.parity_share()
        );
    }
    out.push_str("</table>\n<p>p is the share of the time of GROMACS in arithmetic that the port can at best equal.</p>\n");
    for r in results {
        _ = write!(
            out,
            "<h2>Threads: {}</h2>\n<table><tr><th>Activity, ms per step</th><th>Port</th><th>GROMACS</th></tr>\n",
            r.threads
        );
        for name in r.names() {
            let (port, cxx) = (r.port.ms(name), r.cxx.ms(name));
            _ = writeln!(
                out,
                "<tr><td>{}</td><td>{port:.3}</td><td>{cxx:.3}</td></tr>",
                escaped(name)
            );
        }
        out.push_str("</table>\n");
    }
    out + "</html>\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = "\
      R E A L   C Y C L E   A N D   T I M E   A C C O U N T I N G

On 1 MPI rank

 Activity:              Num   Num      Call    Wall time         Giga-Cycles
                        Ranks Threads  Count      (s)         total sum    %
--------------------------------------------------------------------------------
 Neighbor search           1    1          5       0.126          0.264   5.5
 Force                     1    1        201       1.538          3.229  67.5
 PME mesh                  1    1        201       0.522          1.097  22.9
 Rest                                              0.093          0.007   0.1
--------------------------------------------------------------------------------
 Total                                             2.279          4.786 100.0
--------------------------------------------------------------------------------
 Breakdown of PME mesh activities
--------------------------------------------------------------------------------
 PME 3D-FFT                1    1        402       0.230          0.483  10.1
--------------------------------------------------------------------------------

               Core t (s)   Wall t (s)        (%)
       Time:        2.279        2.279      100.0
                 (ns/day)    (hour/ns)    (ms/step)  (Matom*steps/s) 
Performance:       15.241        1.575       11.338            1.860 
";

    #[test]
    fn table_of_a_log() {
        let times = Times::parse(LOG).unwrap();
        assert_eq!((times.ns_per_day, times.ms_per_step), (15.241, 11.338));
        assert_eq!((times.total, times.steps), (2.279, 201.0));
        let names: Vec<&str> = times.activities.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(names, ["Neighbor search", "Force", "PME mesh", "Rest"]);
        assert_eq!(times.parts, [("PME 3D-FFT".to_owned(), 0.23)]);
        assert!((times.parity_share() - 2.06 / 2.279).abs() < 1e-12);
        assert!((times.ms("PME 3D-FFT") - 230.0 / 201.0).abs() < 1e-12);
        assert!(Times::parse(&LOG[..LOG.len() / 2]).is_err());
        assert!(Times::parse("no table").is_err());
    }

    #[test]
    fn threads_of_a_sweep() {
        assert_eq!(sweep(1), [1]);
        assert_eq!(sweep(4), [1, 2, 4]);
        assert_eq!(sweep(6), [1, 2, 4, 6]);
    }

    #[test]
    fn reports() {
        let slow = Times { ms_per_step: 22.676, ..Times::parse(LOG).unwrap() };
        let result = Result { threads: 1, port: slow, cxx: Times::parse(LOG).unwrap() };
        let about = [("system", "a<\"b\"".to_owned())];
        let text = json(&about, &[result]);
        assert!(text.contains(r#""system": "a<\"b\"""#) && text.contains(r#""speed": 0.5000"#));
        assert_eq!(text.matches('{').count(), text.matches('}').count());
    }
}
