// SPDX-License-Identifier: LGPL-2.1-or-later
//! `cargo xtask`: build, check, validate and benchmark orchestration for gromacs-rs.
//!
//! ```text
//! cargo xtask vendors fetch [--all | NAME ...]   fetch pinned reference sources
//! cargo xtask vendors status                     compare checkouts with vendors.toml
//! cargo xtask oracle build                       build the pinned C++ GROMACS (strict FP)
//! cargo xtask oracle build <none|double|production>  the same without SIMD, in double precision, or as upstream builds it
//! cargo xtask oracle status                      say whether the oracle is usable
//! cargo xtask check layers                       layering and unsafe policy (SPECS §5)
//! cargo xtask check porting                      PORTING.toml against sources
//! cargo xtask check all                          both checks
//! cargo xtask validate F0 [--no-oracle]          the Phase 0/1 foundation gate
//! cargo xtask validate <C1..C8|M1..M4|A1..A4>    scheduled pipelines (SPECS §14)
//! cargo xtask bench F0                           Rust vs oracle, substrate kernels
//! cargo xtask bench <P1|P2|P3|FILE.tpr> [--steps N] [--repeats N] [--threads 1,2,4]
//!                                                whole runs against the production build
//! cargo xtask gpu [--vendor NAME] [--system P1|FILE.tpr] [--steps N] [--repeats N]
//!                 [--gromacs GMX] [--no-tests]   tests and times on the graphics cards of the machine
//! cargo xtask calibrate                          spread of C++ builds, and our distance from them
//! cargo xtask fuzz <TARGET|all> <SECONDS>        libFuzzer on the file readers (ADR 0008)
//! ```

#![forbid(unsafe_code)]

mod bench;
mod check;
mod fuzz;
mod gpu;
mod oracle;
mod util;
mod vendors;

use std::process::ExitCode;

use util::{Ctx, Res, run};

const USAGE: &str = "usage: cargo xtask <vendors fetch|vendors status|oracle build|oracle status|\
check layers|check porting|check all|validate <pipeline>|bench <F0|P1|P2|P3|file.tpr>|gpu|calibrate|fuzz <target> <seconds>> [options]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("xtask: {e}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(args: &[&str]) -> Res {
    let ctx = Ctx::locate()?;
    match args {
        ["vendors", "fetch", rest @ ..] => vendors::fetch(&ctx, rest),
        ["vendors", "status"] => vendors::status(&ctx),
        ["oracle", "build"] => oracle::build(&ctx),
        ["oracle", "build", variant] => oracle::build_variant(&ctx, variant),
        ["oracle", "status"] => oracle::status(&ctx).map(|_| ()),
        ["check", "layers"] => check::layers(&ctx),
        ["check", "porting"] => check::porting(&ctx),
        ["check", "all"] => check::layers(&ctx).and_then(|()| check::porting(&ctx)),
        ["validate", pipeline, rest @ ..] => validate(&ctx, pipeline, rest),
        ["bench", "F0"] => bench_f0(&ctx),
        ["bench", system, rest @ ..] => bench::mdrun_against_oracle(&ctx, system, rest),
        ["gpu", rest @ ..] => gpu::check(&ctx, rest),
        ["calibrate"] => calibrate(&ctx),
        ["fuzz", target, seconds] => fuzz::fuzz(&ctx, target, seconds),
        _ => Err(USAGE.to_owned()),
    }
}

/// Phase in which each SPECS §14 pipeline becomes runnable.
fn scheduled_phase(pipeline: &str) -> Option<u32> {
    let phase = match pipeline.as_bytes() {
        [b'C', b'7'] => 2,
        [b'C', b'1'..=b'3' | b'5' | b'8'] => 3,
        [b'C', b'6'] | [b'P', b'0'..=b'2'] => 4,
        [b'P', b'3'..=b'8'] => 5,
        [b'C', b'4'] => 6,
        [b'W', b'1'..=b'7'] => 7,
        [b'M' | b'A' | b'H' | b'B', b'1'..=b'4'] => 8,
        _ => return None,
    };
    Some(phase)
}

fn validate(ctx: &Ctx, pipeline: &str, rest: &[&str]) -> Res {
    if pipeline != "F0" {
        return Err(match scheduled_phase(pipeline) {
            Some(phase) => format!(
                "pipeline {pipeline} is specified (SPECS §14) and scheduled for Phase {phase}; \
                 only F0 is implemented"
            ),
            None => format!("unknown pipeline {pipeline}"),
        });
    }
    let with_oracle = !rest.contains(&"--no-oracle");
    let root = &ctx.root;
    println!("== F0.1 format");
    run(root, "cargo", &["fmt", "--all", "--", "--check"], &[])?;
    println!("== F0.2 layering, unsafe policy, PORTING.toml");
    check::layers(ctx)?;
    check::porting(ctx)?;
    let oracle_env: &[(&str, &str)] =
        if with_oracle { &[("GMX_ORACLE_REQUIRED", "1")] } else { &[] };
    if with_oracle {
        println!("== F0.3 oracle");
        if !oracle::status(ctx)? {
            return Err("oracle not built: run `cargo xtask oracle build`, or pass --no-oracle \
                        (differential tests are then skipped and the gate is not met)"
                .to_owned());
        }
    }
    println!("== F0.4 clippy");
    run(
        root,
        "cargo",
        &["clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
        oracle_env,
    )?;
    println!("== F0.5 tests (unit, reference data, properties, differential)");
    run(root, "cargo", &["test", "--workspace"], oracle_env)?;
    println!("== F0.6 documentation");
    run(root, "cargo", &["doc", "--workspace", "--no-deps"], &[("RUSTDOCFLAGS", "-D warnings")])?;
    if with_oracle {
        println!("F0 passed: foundations verified against the oracle (T0).");
    } else {
        println!("F0 partial: passed without the oracle; differential tests were not run.");
    }
    Ok(())
}

fn bench_f0(ctx: &Ctx) -> Res {
    if !oracle::status(ctx)? {
        return Err("oracle not built: run `cargo xtask oracle build`".to_owned());
    }
    println!("hardware: {}", util::hardware());
    println!("rustc:    {}", util::capture(&ctx.root, "rustc", &["--version"])?.trim());
    // Both sides are compiled for the host instruction set; the oracle's CMake build
    // selects it automatically. A separate target directory keeps these flags out of
    // the normal build cache.
    let target = ctx.root.join("target/bench");
    let target = target.to_string_lossy();
    run(
        &ctx.root,
        "cargo",
        &[
            "run",
            "--quiet",
            "--release",
            "-p",
            "gmx-oracle",
            "--example",
            "bench_f0",
            "--target-dir",
            &target,
        ],
        &[("RUSTFLAGS", "-C target-cpu=native"), ("GMX_ORACLE_REQUIRED", "1")],
    )
}

/// Measures what the tolerance classes rest on, and writes `target/calibration.md`.
fn calibrate(ctx: &Ctx) -> Res {
    if !oracle::status(ctx)? {
        return Err("oracle not built: run `cargo xtask oracle build`".to_owned());
    }
    println!("hardware: {}", util::hardware());
    run(&ctx.root, "cargo", &["build", "--release", "-p", "gmx-cli"], &[])?;
    let builds = ctx.oracle_build();
    let builds = builds.parent().ok_or("the oracle build has no parent directory")?;
    let port = ctx.root.join("target/release/gmx");
    let report = ctx.root.join("target/calibration.md");
    let [builds, port, report] = [builds, &port, &report].map(|p| p.to_string_lossy());
    let program = ["run", "--quiet", "--release", "-p", "gmx-oracle", "--example", "calibrate"];
    let args: Vec<&str> = program.into_iter().chain(["--", &builds, &port, &report]).collect();
    run(&ctx.root, "cargo", &args, &[])?;
    println!("written: {report}");
    Ok(())
}
