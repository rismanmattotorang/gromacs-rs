// SPDX-License-Identifier: LGPL-2.1-or-later
//! Build of the pinned C++ GROMACS used as the differential-test oracle (ADR 0004).

use std::path::Path;

use crate::util::{Ctx, Res, capture, run};
use crate::vendors;

/// CMake options of the strict oracle. Floating-point contraction is off so that scalar
/// C++ arithmetic is IEEE-strict and comparable bit for bit with Rust, which never
/// contracts. Everything optional is off: the oracle is a library of reference
/// functions, not a production engine.
const CMAKE_OPTIONS: [&str; 18] = [
    "-GNinja",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DGMX_GPU=OFF",
    "-DGMX_MPI=OFF",
    "-DGMX_THREAD_MPI=ON",
    "-DGMX_OPENMP=OFF",
    "-DGMX_FFT_LIBRARY=fftpack",
    "-DBUILD_TESTING=OFF",
    "-DGMX_HWLOC=OFF",
    "-DGMX_USE_COLVARS=NONE",
    "-DGMX_USE_PLUMED=OFF",
    "-DGMXAPI=OFF",
    "-DGMX_PYTHON_PACKAGE=OFF",
    "-DGMX_INSTALL_NBLIB_API=OFF",
    "-DBUILD_SHARED_LIBS=ON",
    "-DGMX_DOUBLE=OFF",
    "-DCMAKE_CXX_FLAGS=-ffp-contract=off",
    "-DCMAKE_C_FLAGS=-ffp-contract=off",
];

/// Other builds: their name, and the options that differ. `none` and `double` serve the
/// calibration of tolerances (SPECS §13.2). `production` is what benchmarks compare with
/// (SPECS §13.4): the flags, threads and FFT library that GROMACS chooses by itself, which
/// needs FFTW in single precision on the machine.
const VARIANTS: [(&str, &[&str]); 3] = [
    ("none", &["-DGMX_SIMD=None"]),
    ("double", &["-DGMX_DOUBLE=ON"]),
    (
        "production",
        &[
            "-DGMX_OPENMP=ON",
            "-DGMX_FFT_LIBRARY=fftw3",
            "-DGMX_HWLOC=AUTO",
            // The table of times names the parts of the forces.
            "-DGMX_CYCLE_SUBCOUNTERS=ON",
            "-DCMAKE_CXX_FLAGS=",
            "-DCMAKE_C_FLAGS=",
        ],
    ),
];

fn source_commit(ctx: &Ctx) -> Option<String> {
    capture(&ctx.oracle_src(), "git", &["rev-parse", "HEAD"]).ok().map(|s| s.trim().to_owned())
}

/// The commit that the oracle is built from.
pub(crate) fn pinned_commit(ctx: &Ctx) -> Res<String> {
    vendors::gromacs_commit(ctx)
}

/// Configure and build `libgromacs` and the `gmx` binary from the pinned source.
pub(crate) fn build(ctx: &Ctx) -> Res {
    build_in(ctx, &ctx.oracle_build(), &[])?;
    status(ctx).map(|_| ())
}

/// The same with the options of a variant, next to the oracle.
pub(crate) fn build_variant(ctx: &Ctx, name: &str) -> Res {
    let Some((name, options)) = VARIANTS.iter().find(|v| v.0 == name) else {
        let names: Vec<&str> = VARIANTS.iter().map(|v| v.0).collect();
        return Err(format!("no variant {name} of the oracle; there are {}", names.join(", ")));
    };
    build_in(ctx, &ctx.oracle_build().with_file_name(format!("build-{name}")), options)
}

fn build_in(ctx: &Ctx, build: &Path, options: &[&str]) -> Res {
    let src = ctx.oracle_src();
    if !src.join("CMakeLists.txt").exists() {
        return Err(format!("{} not found: run `cargo xtask vendors fetch` first", src.display()));
    }
    let pinned = vendors::gromacs_commit(ctx)?;
    match source_commit(ctx) {
        Some(head) if head == pinned => {}
        Some(head) => {
            return Err(format!("oracle source is at {head}, but vendors.toml pins {pinned}"));
        }
        None => println!("warning: cannot read the commit of {}; assuming {pinned}", src.display()),
    }
    std::fs::create_dir_all(build).map_err(|e| format!("{}: {e}", build.display()))?;
    let src_arg = src.to_string_lossy();
    let mut args: Vec<&str> = vec!["-S", &src_arg, "-B", "."];
    args.extend(CMAKE_OPTIONS);
    args.extend(options);
    run(build, "cmake", &args, &[])?;
    run(build, "ninja", &["libgromacs", "gmx"], &[])
}

/// Print the oracle state; `Ok(true)` if the library is built from the pinned commit.
pub(crate) fn status(ctx: &Ctx) -> Res<bool> {
    let build = ctx.oracle_build();
    let lib = ["lib/libgromacs.dylib", "lib/libgromacs.so"]
        .iter()
        .map(|l| build.join(l))
        .find(|p| p.exists());
    let pinned = vendors::gromacs_commit(ctx)?;
    let head = source_commit(ctx);
    println!("oracle source : {}", ctx.oracle_src().display());
    println!("pinned commit : {pinned}");
    println!("source commit : {}", head.as_deref().unwrap_or("(absent)"));
    println!(
        "library       : {}",
        lib.as_ref().map_or_else(|| "(not built)".to_owned(), |p| p.display().to_string())
    );
    let strict = std::fs::read_to_string(build.join("CMakeCache.txt")).is_ok_and(|c| {
        c.lines().any(|l| l.starts_with("CMAKE_CXX_FLAGS:") && l.contains("-ffp-contract=off"))
    });
    println!("strict FP     : {}", if strict { "yes (-ffp-contract=off)" } else { "NO" });
    Ok(lib.is_some() && strict && head.as_deref() == Some(pinned.as_str()))
}
