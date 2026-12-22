// SPDX-License-Identifier: LGPL-2.1-or-later
//! `cargo xtask fuzz`: the targets of `gmx-fuzz` under libFuzzer, with the stable compiler.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::util::{Ctx, Res, capture};

/// What `cargo fuzz` passes too, without the address sanitizer: that needs a nightly
/// compiler, and the readers have no `unsafe` code. Overflow and `debug_assert` are checked.
const FLAGS: [&str; 7] = [
    "-Cpasses=sancov-module",
    "-Cllvm-args=-sanitizer-coverage-level=4",
    "-Cllvm-args=-sanitizer-coverage-inline-8bit-counters",
    "-Cllvm-args=-sanitizer-coverage-pc-table",
    "-Cllvm-args=-sanitizer-coverage-trace-compares",
    "-Cdebug-assertions=on",
    "-Coverflow-checks=on",
];

/// Runs one target, or all in turn as many at a time as there are processors, for a number
/// of seconds each. Corpora stay in `target/fuzz/corpus`, so that a later run goes on.
pub(crate) fn fuzz(ctx: &Ctx, target: &str, seconds: &str) -> Res {
    let seconds: u32 = seconds.parse().map_err(|_| format!("not a number: {seconds}"))?;
    let binary = build(ctx)?;
    let names = targets(ctx)?;
    let chosen: Vec<&str> = if target == "all" {
        names.iter().map(String::as_str).collect()
    } else if let Some(name) = names.iter().find(|n| *n == target) {
        vec![name.as_str()]
    } else {
        return Err(format!("no target {target}; there are {}", names.join(", ")));
    };
    let at_once = std::thread::available_parallelism().map_or(1, usize::from);
    let mut failed = Vec::new();
    for group in chosen.chunks(at_once) {
        let results: Vec<(&str, Res<String>)> = std::thread::scope(|s| {
            let runs: Vec<_> = group
                .iter()
                .map(|name| (*name, s.spawn(|| run_target(ctx, &binary, name, seconds))))
                .collect();
            let lost = || Err("the thread ended early".to_owned());
            runs.into_iter().map(|(n, t)| (n, t.join().unwrap_or_else(|_| lost()))).collect()
        });
        for (name, result) in results {
            match result {
                Ok(summary) => println!("{name:<13} {summary}"),
                Err(e) => {
                    println!("{name:<13} FAILED: {e}");
                    failed.push(name);
                }
            }
        }
    }
    if failed.is_empty() { Ok(()) } else { Err(format!("failed: {}", failed.join(", "))) }
}

/// Builds for a named target, so that build scripts do not get the flags.
fn build(ctx: &Ctx) -> Res<PathBuf> {
    let version = capture(&ctx.root, "rustc", &["-vV"])?;
    let host = version
        .lines()
        .find_map(|l| l.strip_prefix("host: "))
        .ok_or("rustc does not name its host")?;
    let mut flags = FLAGS.join(" ");
    if host.ends_with("linux-gnu") {
        // The variable replaces the flags of .cargo/config.toml.
        flags.push_str(" -l m");
    }
    let dir = ctx.root.join("target/fuzz");
    let status = Command::new("cargo")
        .current_dir(&ctx.root)
        .args(["build", "--release", "-p", "gmx-fuzz", "--features", "libfuzzer"])
        .args(["--target", host, "--target-dir"])
        .arg(&dir)
        .env("RUSTFLAGS", flags)
        .env("CARGO_PROFILE_RELEASE_LTO", "off")
        .env("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "16")
        .status()
        .map_err(|e| format!("cargo: {e}"))?;
    if !status.success() {
        return Err("the fuzz targets do not build".to_owned());
    }
    Ok(dir.join(host).join("release/fuzz"))
}

/// Each target has seeds, in a directory of its name or as reference data.
fn targets(ctx: &Ctx) -> Res<Vec<String>> {
    let source = ctx.root.join("crates/gmx-fuzz/src/lib.rs");
    let text =
        std::fs::read_to_string(&source).map_err(|e| format!("{}: {e}", source.display()))?;
    let name =
        |l: &str| Some(l.trim().strip_prefix("Target { name: \"")?.split('"').next()?.into());
    Ok(text.lines().filter_map(name).collect())
}

fn copy_seeds(from: &Path, extension: Option<&str>, to: &Path) -> Res {
    let Ok(entries) = std::fs::read_dir(from) else { return Ok(()) };
    for path in entries.flatten().map(|e| e.path()) {
        if path.is_dir() {
            copy_seeds(&path, extension, to)?;
        } else if extension.is_none_or(|x| path.extension().is_some_and(|e| e == x))
            && let Some(name) = path.file_name()
        {
            std::fs::copy(&path, to.join(name)).map_err(|e| format!("{}: {e}", path.display()))?;
        }
    }
    Ok(())
}

fn run_target(ctx: &Ctx, binary: &Path, name: &str, seconds: u32) -> Res<String> {
    let make = |dir: PathBuf| match std::fs::create_dir_all(&dir) {
        Ok(()) => Ok(dir),
        Err(e) => Err(format!("{}: {e}", dir.display())),
    };
    let corpus = make(ctx.root.join("target/fuzz/corpus").join(name))?;
    let seeds = make(ctx.root.join("target/fuzz/seeds").join(name))?;
    let crashes = make(ctx.root.join("target/fuzz/crashes").join(name))?;
    copy_seeds(&ctx.root.join("tests/refdata"), Some(name), &seeds)?;
    for dir in ["seeds", "found"] {
        copy_seeds(&ctx.root.join("crates/gmx-fuzz").join(dir).join(name), None, &seeds)?;
    }
    let out = Command::new(binary)
        .env("FUZZ_TARGET", name)
        .args([&corpus, &seeds])
        .arg(format!("-artifact_prefix={}/", crashes.display()))
        .arg(format!("-max_total_time={seconds}"))
        .args(["-timeout=20", "-rss_limit_mb=2048", "-max_len=65536", "-print_final_stats=1"])
        .stdout(Stdio::null())
        .output()
        .map_err(|e| format!("{}: {e}", binary.display()))?;
    let log = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::write(crashes.with_extension("log"), &*log);
    if out.status.success() {
        let coverage = log.lines().rfind(|l| l.contains(" cov: ")).unwrap_or_default();
        let runs = log.lines().find_map(|l| l.strip_prefix("stat::number_of_executed_units:"));
        return Ok(format!("{} runs; {}", runs.unwrap_or("?").trim(), coverage.trim()));
    }
    let reason = log
        .lines()
        .find(|l| l.contains("panicked at") || l.contains("ERROR: libFuzzer"))
        .unwrap_or("no reason given");
    Err(format!("{reason} (inputs and log in {})", crashes.display()))
}
