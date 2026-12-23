// SPDX-License-Identifier: LGPL-2.1-or-later
//! Compiles the C++ shim against the pinned GROMACS build, if that build exists.
//!
//! Inputs (all optional):
//! * `GMX_ORACLE_SRC`       GROMACS source tree (default `<repo>/vendors/gromacs`)
//! * `GMX_ORACLE_BUILD_DIR` CMake build tree   (default `<repo>/target/oracle/build`)
//! * `GMX_ORACLE_REQUIRED`  if `1`, a missing oracle is a build error instead of a skip
//!
//! When the oracle is found the crate is compiled with `--cfg gmx_oracle`; otherwise the
//! FFI is absent and differential tests report that they were skipped.

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn main() -> ExitCode {
    println!("cargo::rustc-check-cfg=cfg(gmx_oracle)");
    for var in ["GMX_ORACLE_SRC", "GMX_ORACLE_BUILD_DIR", "GMX_ORACLE_REQUIRED"] {
        println!("cargo::rerun-if-env-changed={var}");
    }
    println!("cargo::rerun-if-changed=shim/gmxo_shim.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_engine.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_listed.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_nmr.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_random.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_nonbonded.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_clusters.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_constants.h");
    println!("cargo::rerun-if-changed=shim/gmxo_super.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_text.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_edr.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_cpt.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_energy.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_expanded.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_pdb.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_prep.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_pull.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_search.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_pme.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_lincs.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_lincs_plain.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_plain.h");
    println!("cargo::rerun-if-changed=shim/gmxo_constr.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_table.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_tuning.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_groups.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_walls.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_whole.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_vsite.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_coupling.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_update.cpp");
    println!("cargo::rerun-if-changed=shim/gmxo_libm.cpp");
    println!("cargo::rerun-if-changed=build.rs");

    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let repo = manifest.join("../..");
    let src =
        env::var_os("GMX_ORACLE_SRC").map_or_else(|| repo.join("vendors/gromacs"), PathBuf::from);
    let build = env::var_os("GMX_ORACLE_BUILD_DIR")
        .map_or_else(|| repo.join("target/oracle/build"), PathBuf::from);
    let required = env::var("GMX_ORACLE_REQUIRED").is_ok_and(|v| v == "1");

    let lib_dir = build.join("lib");
    let lib =
        ["libgromacs.dylib", "libgromacs.so"].iter().map(|n| lib_dir.join(n)).find(|p| p.exists());
    println!("cargo::rerun-if-changed={}", lib_dir.display());

    let (Some(lib), true) = (lib, src.join("src/gromacs").is_dir()) else {
        let msg = format!(
            "GROMACS oracle not found (source {}, build {}); run `cargo xtask oracle build`",
            src.display(),
            build.display()
        );
        if required {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
        println!("cargo::warning={msg}; differential tests will be skipped");
        return ExitCode::SUCCESS;
    };
    println!("cargo::rerun-if-changed={}", lib.display());

    let mut cc = cc::Build::new();
    cc.cpp(true)
        .std("c++17")
        .file("shim/gmxo_shim.cpp")
        .file("shim/gmxo_engine.cpp")
        .file("shim/gmxo_listed.cpp")
        .file("shim/gmxo_nmr.cpp")
        .file("shim/gmxo_random.cpp")
        .file("shim/gmxo_nonbonded.cpp")
        .file("shim/gmxo_clusters.cpp")
        .file("shim/gmxo_super.cpp")
        .file("shim/gmxo_text.cpp")
        .file("shim/gmxo_edr.cpp")
        .file("shim/gmxo_cpt.cpp")
        .file("shim/gmxo_energy.cpp")
        .file("shim/gmxo_expanded.cpp")
        .file("shim/gmxo_pdb.cpp")
        .file("shim/gmxo_prep.cpp")
        .file("shim/gmxo_pull.cpp")
        .file("shim/gmxo_search.cpp")
        .file("shim/gmxo_pme.cpp")
        .file("shim/gmxo_lincs.cpp")
        .file("shim/gmxo_lincs_plain.cpp")
        .file("shim/gmxo_constr.cpp")
        .file("shim/gmxo_table.cpp")
        .file("shim/gmxo_tuning.cpp")
        .file("shim/gmxo_groups.cpp")
        .file("shim/gmxo_walls.cpp")
        .file("shim/gmxo_whole.cpp")
        .file("shim/gmxo_vsite.cpp")
        .file("shim/gmxo_coupling.cpp")
        .file("shim/gmxo_update.cpp")
        .define("HAVE_CONFIG_H", None)
        .define("GMX_DOUBLE", "0")
        // The oracle is built without floating-point contraction (ADR 0004); the shim's
        // inlined header code must follow the same rule.
        .flag("-ffp-contract=off")
        .warnings(false);
    for dir in include_dirs(&src, &build) {
        cc.include(dir);
    }
    // Rust links its own cbrt on Linux; send it to the C library GROMACS uses (F-31).
    let share_libm = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|v| v == "linux")
        && env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|v| v == "gnu");
    if share_libm {
        cc.file("shim/gmxo_libm.cpp");
        // -u: the references are weak and would not load the shim from its archive.
        println!(
            "cargo::rustc-link-arg=-Wl,--wrap=cbrtf,--wrap=cbrt,-u,__wrap_cbrtf,-u,__wrap_cbrt"
        );
    }
    cc.compile("gmxo_shim");

    println!("cargo::rustc-link-search=native={}", lib_dir.display());
    println!("cargo::rustc-link-lib=dylib=gromacs");
    println!("cargo::rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo::rustc-cfg=gmx_oracle");
    ExitCode::SUCCESS
}

/// Include directories of a GROMACS source and build tree: the public roots plus every
/// per-module `include` directory.
fn include_dirs(src: &Path, build: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![
        src.join("src/include"),
        build.join("src/include"),
        src.join("src"),
        src.join("api/legacy/include"),
        build.join("api/legacy/include"),
        src.join("src/external"),
        src.join("src/external/thread_mpi/include"),
        src.join("src/external/muparser/include"),
    ];
    if let Ok(entries) = std::fs::read_dir(src.join("src/gromacs")) {
        let mut modules: Vec<PathBuf> =
            entries.flatten().map(|e| e.path().join("include")).filter(|p| p.is_dir()).collect();
        modules.sort();
        dirs.extend(modules);
    }
    dirs
}
