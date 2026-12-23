// SPDX-License-Identifier: LGPL-2.1-or-later
//! `cargo xtask gpu`: what there is to know about the graphics cards of a machine before the
//! work of Phase 5 counts on them (docs/gpu-testing.md).
//!
//! The cards are listed, the tests that compare kernels on cards with the processor run on
//! the cards of each maker, and whole runs are timed with more and more of a step on the
//! card. With `--gromacs` a build of GROMACS for the same card is timed next to them, which is
//! what the gate of the phase compares (SPECS §14.1). Nothing stops at the first failure:
//! on a new card the list of what fails is the result. All of it goes to
//! `target/gpu/report.md`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::bench::{self, Plan};
use crate::util::{self, Ctx, Res, capture, run};

/// Makers that `--vendor` and `GMX_ACCEL_VENDOR` know, and the device that is the processor.
const VENDORS: [&str; 6] = ["nvidia", "amd", "intel", "apple", "other", "software"];

/// The tests that run kernels on cards: package, test file, and a filter for names.
const TESTS: [(&str, &str, &str); 7] = [
    ("gmx-accel", "device", ""),
    ("gmx-nbnxm", "gpu", ""),
    ("gmx-pme", "gpu", ""),
    ("gmx-bonded", "gpu", ""),
    ("gmx-constraints", "gpu", ""),
    ("gmx-integrate", "forces", "a_card_"),
    ("gmx-cli", "mdrun", "a_card_gives_the_same_run"),
];

/// What of a step is on the card, from nothing to all that can be.
const DIVISIONS: [(&str, &[&str]); 5] = [
    ("processor only", &["-nb", "cpu"]),
    ("short-range forces", &["-nb", "gpu"]),
    ("and PME", &["-nb", "gpu", "-pme", "gpu"]),
    ("and bonded forces", &["-nb", "gpu", "-pme", "gpu", "-bonded", "gpu"]),
    ("and the update", &["-nb", "gpu", "-pme", "gpu", "-bonded", "gpu", "-update", "gpu"]),
];

/// A line of the example `devices` of `gmx-accel`.
#[derive(Debug, Clone, PartialEq)]
struct Card {
    id: String,
    vendor: String,
    kind: String,
    interface: String,
    name: String,
    driver: String,
    largest_buffer: String,
    /// Whether it adds floating-point numbers atomically itself, or why it does not open.
    state: String,
}

impl Card {
    fn parse(line: &str) -> Res<Self> {
        let fields: Vec<&str> = line.split('\t').collect();
        let [id, vendor, kind, interface, name, driver, largest_buffer, state] = fields[..] else {
            return Err(format!("cannot read the line of a device: {line}"));
        };
        let own = str::to_owned;
        Ok(Self {
            id: own(id),
            vendor: own(vendor),
            kind: own(kind),
            interface: own(interface),
            name: own(name),
            driver: own(driver),
            largest_buffer: own(largest_buffer),
            state: own(state),
        })
    }

    /// What `GMX_ACCEL_VENDOR` chooses it by.
    fn group(&self) -> &str {
        if self.kind == "software" { "software" } else { &self.vendor }
    }

    fn opens(&self) -> bool {
        self.state == "true" || self.state == "false"
    }
}

/// What to do.
#[derive(Debug, PartialEq)]
struct Options {
    vendor: Option<String>,
    system: Option<String>,
    /// Options for the plan of the runs.
    plan: Vec<String>,
    gromacs: Option<PathBuf>,
    tests: bool,
}

impl Options {
    fn parse(options: &[&str]) -> Res<Self> {
        let mut parsed =
            Self { vendor: None, system: None, plan: Vec::new(), gromacs: None, tests: true };
        let mut options = options.iter();
        while let Some(&option) = options.next() {
            if option == "--no-tests" {
                parsed.tests = false;
                continue;
            }
            let value = *options.next().ok_or_else(|| format!("{option} needs a value"))?;
            match option {
                "--vendor" => {
                    let vendor = value.to_ascii_lowercase();
                    if !VENDORS.contains(&vendor.as_str()) {
                        return Err(format!("--vendor is one of {}", VENDORS.join(", ")));
                    }
                    parsed.vendor = Some(vendor);
                }
                "--system" => parsed.system = Some(value.to_owned()),
                "--steps" | "--repeats" => parsed.plan.extend([option, value].map(str::to_owned)),
                "--gromacs" => parsed.gromacs = Some(PathBuf::from(value)),
                _ => return Err(format!("unknown option {option}")),
            }
        }
        Ok(parsed)
    }
}

/// The cards to work with: those of the maker that was asked for, or all real ones.
fn chosen(all: &[Card], vendor: Option<&str>) -> Vec<Card> {
    all.iter()
        .filter(|c| match vendor {
            Some(vendor) => c.group() == vendor,
            None => c.kind != "software",
        })
        .cloned()
        .collect()
}

/// Runs a command with its output in `log`, and says whether it succeeded.
fn logged(dir: &Path, args: &[&str], env: &[(&str, &str)], log: &Path) -> Res<bool> {
    let file = |p: &Path| std::fs::File::create(p).map_err(|e| format!("{}: {e}", p.display()));
    let out = file(log)?;
    let err = out.try_clone().map_err(|e| e.to_string())?;
    let status = Command::new("cargo")
        .args(args)
        .envs(env.iter().copied())
        .current_dir(dir)
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err))
        .status()
        .map_err(|e| format!("cannot run cargo: {e}"))?;
    Ok(status.success())
}

/// The first line of an error, for a table.
fn brief(error: &str) -> String {
    let line = error.lines().find(|l| !l.trim().is_empty()).unwrap_or("failed");
    line.replace('|', "/").chars().take(160).collect()
}

/// `cargo xtask gpu`.
pub(crate) fn check(ctx: &Ctx, options: &[&str]) -> Res {
    let options = Options::parse(options)?;
    let root = &ctx.root;
    let dir = root.join("target/gpu");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;

    println!("== devices");
    let listed = capture(
        root,
        "cargo",
        &["run", "-q", "--release", "-p", "gmx-accel", "--example", "devices"],
    )?;
    let all: Vec<Card> = listed.lines().map(Card::parse).collect::<Res<_>>()?;
    let cards = chosen(&all, options.vendor.as_deref());
    let mut report = String::from("# Graphics cards: tests and times\n\n");
    let commit = capture(root, "git", &["describe", "--always", "--dirty"]);
    let commit = commit.map_or_else(|_| "unknown".to_owned(), |c| c.trim().to_owned());
    let _ = writeln!(report, "- commit: {commit}\n- processor: {}\n", util::hardware());
    report.push_str("## Devices\n\n| # | maker | kind | interface | name | driver | largest buffer | adds floats itself | chosen |\n|---|---|---|---|---|---|---|---|---|\n");
    for card in &all {
        let Card { id, vendor, kind, interface, name, driver, largest_buffer, state } = card;
        let is = if cards.contains(card) { "yes" } else { "" };
        let _ = writeln!(
            report,
            "| {id} | {vendor} | {kind} | {interface} | {name} | {driver} | {largest_buffer} | {state} | {is} |"
        );
        println!("{id}: {vendor} {kind} {interface} {name} ({driver}) {is}");
    }
    let finish = |report: &str| -> Res {
        let path = dir.join("report.md");
        std::fs::write(&path, report).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("written: {}", path.display());
        Ok(())
    };
    if cards.is_empty() {
        report.push_str("\nNo device was chosen: nothing was tested.\n");
        finish(&report)?;
        return Err(match options.vendor {
            Some(vendor) => format!("there is no device of {vendor}"),
            None => "there is no graphics card; `--vendor software` uses the processor, which \
                     shows that the kernels run but not how fast"
                .to_owned(),
        });
    }

    let mut failed = 0;
    let mut groups: Vec<&str> = cards.iter().map(Card::group).collect();
    groups.dedup();
    if options.tests {
        report.push_str("\n## Tests\n\n| maker | tests | result | log |\n|---|---|---|---|\n");
        for group in &groups {
            let env = [("GMX_ACCEL_REQUIRED", "1"), ("GMX_ACCEL_VENDOR", *group)];
            for (package, test, filter) in TESTS {
                println!("== tests of {package} ({test} {filter}) on {group}");
                let log = dir.join(format!("{group}-{package}-{test}.log"));
                let args = ["test", "--release", "-p", package, "--test", test, "--", filter];
                let passed = logged(root, &args, &env, &log)?;
                failed += usize::from(!passed);
                let result = if passed { "passed" } else { "**FAILED**" };
                println!("{result}");
                let _ = writeln!(
                    report,
                    "| {group} | {package} {test} {filter} | {result} | {} |",
                    log.strip_prefix(root).unwrap_or(&log).display()
                );
            }
        }
    }

    let system = options.system.clone().or_else(|| {
        let p1 = root.join("target/bench/systems/benchMEM.tpr");
        p1.is_file().then(|| "P1".to_owned())
    });
    let Some(system) = system else {
        report.push_str(
            "\n## Times\n\nNo system was given (`--system`), and P1 is not in \
             `target/bench/systems/`: nothing was timed.\n",
        );
        finish(&report)?;
        return if failed == 0 { Ok(()) } else { Err(format!("{failed} sets of tests failed")) };
    };
    let plan: Vec<&str> = options.plan.iter().map(String::as_str).collect();
    let plan = Plan::parse(ctx, &system, &plan)?;
    let threads = plan.threads.last().copied().unwrap_or(1);
    run(root, "cargo", &["build", "--release", "-p", "gmx-cli"], &[])?;
    let port = root.join("target/release/gmx");
    let load = bench::load_average();
    let _ = writeln!(
        report,
        "\n## Times\n\n{} with {} steps, best of {}, {threads} threads; load before: {}.\n",
        plan.tpr.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
        plan.steps,
        plan.repeats,
        load.map_or_else(|| "unknown".to_owned(), |l| format!("{l:.2}"))
    );
    report.push_str("| program | device | on the card | ms/step | ns/day | against the processor |\n|---|---|---|---|---|---|\n");
    let best = |gmx: &Path, more: &[&str], dir: &Path| -> Res<bench::Times> {
        let mut best: Option<bench::Times> = None;
        for _ in 0..plan.repeats {
            let times = bench::mdrun(gmx, &plan, 1, threads, dir, more)?;
            if best.as_ref().is_none_or(|b| times.ms_per_step < b.ms_per_step) {
                best = Some(times);
            }
        }
        best.ok_or_else(|| "no repeats".to_owned())
    };
    let mut row = |program: &str, device: &str, what: &str, times: Res<bench::Times>, base: f64| {
        let text = match &times {
            Ok(t) => {
                let speed = if base > 0.0 {
                    format!("{:.2}x", base / t.ms_per_step)
                } else {
                    String::new()
                };
                format!("{:.3} | {:.2} | {speed}", t.ms_per_step, t.ns_per_day)
            }
            Err(e) => format!("{} | |", brief(e)),
        };
        println!("{program}, {device}, {what}: {text}");
        let _ = writeln!(report, "| {program} | {device} | {what} | {text} |");
        times.map_or(0.0, |t| t.ms_per_step)
    };
    let runs = dir.join("runs");
    let mut base = 0.0;
    for (at, card) in cards.iter().enumerate() {
        for (what, more) in DIVISIONS {
            let on_card = more.contains(&"gpu");
            if !on_card && at > 0 {
                continue;
            }
            let mut more = more.to_vec();
            if on_card {
                more.extend(["-gpu_id", card.id.as_str()]);
            }
            let device = if on_card { card.name.as_str() } else { "" };
            let times = if card.opens() || !on_card {
                best(&port, &more, &runs.join("port"))
            } else {
                Err(card.state.clone())
            };
            failed += usize::from(times.is_err());
            let ms = row("gromacs-rs", device, what, times, base);
            if !on_card {
                base = ms;
            }
        }
    }
    if let Some(gromacs) = &options.gromacs {
        // GROMACS numbers the cards its own way and takes what it finds.
        let mut base = 0.0;
        for (what, more) in DIVISIONS {
            let times = best(gromacs, more, &runs.join("gromacs"));
            let ms = row("GROMACS", "its choice", what, times, base);
            if !more.contains(&"gpu") {
                base = ms;
            }
        }
    }
    finish(&report)?;
    if failed == 0 { Ok(()) } else { Err(format!("{failed} tests or runs failed; see the report")) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_of_devices_are_read() {
        let line = "1\tnvidia\tcard\tvulkan\tRTX\t550.1\t4294967296\ttrue";
        let card = Card::parse(line).unwrap();
        assert_eq!((card.id.as_str(), card.group(), card.opens()), ("1", "nvidia", true));
        let software = Card::parse("0\tother\tsoftware\tvulkan\tllvmpipe\t\t1\tdoes not open: x");
        let software = software.unwrap();
        assert_eq!((software.group(), software.opens()), ("software", false));
        assert!(Card::parse("1\tnvidia").is_err());
        let all = [card.clone(), software.clone()];
        assert_eq!(chosen(&all, None), std::slice::from_ref(&card));
        assert_eq!(chosen(&all, Some("software")), [software]);
        assert_eq!(chosen(&all, Some("amd")), []);
    }

    #[test]
    fn options_are_read() {
        let options = ["--vendor", "AMD", "--steps", "50", "--no-tests", "--gromacs", "/x/gmx"];
        let options = Options::parse(&options).unwrap();
        assert_eq!(options.vendor.as_deref(), Some("amd"));
        assert_eq!(options.plan, ["--steps", "50"]);
        assert_eq!(options.gromacs, Some(PathBuf::from("/x/gmx")));
        assert!(!options.tests && options.system.is_none());
        assert!(Options::parse(&["--vendor", "matrox"]).is_err());
        assert!(Options::parse(&["--steps"]).is_err());
        assert!(Options::parse(&["--fast", "1"]).is_err());
    }

    #[test]
    fn errors_fit_in_a_table() {
        assert_eq!(brief("\n a | b\nmore"), " a / b");
        assert_eq!(brief(""), "failed");
    }
}
