// SPDX-License-Identifier: LGPL-2.1-or-later
//! With the feature `studio`, the built front end becomes part of the program, so that a
//! server is one file and a browser needs nothing else. Without it, this writes an empty
//! table and the front-end routes answer 404.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn main() -> ExitCode {
    println!("cargo::rerun-if-changed=build.rs");
    match generate() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("cargo::error={e}");
            ExitCode::FAILURE
        }
    }
}

fn generate() -> Result<(), String> {
    let out = PathBuf::from(var("OUT_DIR")?);
    let generated = out.join("studio_assets.rs");
    if std::env::var_os("CARGO_FEATURE_STUDIO").is_none() {
        return write(&generated, "pub(crate) const ASSETS: &[Asset] = &[];\n");
    }
    let dist = PathBuf::from(var("CARGO_MANIFEST_DIR")?).join("../../apps/gmx-studio/ui/dist");
    println!("cargo::rerun-if-changed={}", dist.display());
    if !dist.join("index.html").is_file() {
        return Err(format!(
            "the feature `studio` needs the built front end at {}: run `cargo xtask ui build`",
            dist.display()
        ));
    }
    let mut files = Vec::new();
    collect(&dist, &dist, &mut files)?;
    files.sort();
    let mut code = String::from("pub(crate) const ASSETS: &[Asset] = &[\n");
    for (path, full) in &files {
        let full = full.display().to_string();
        let _ = writeln!(code, "    Asset {{ path: {path:?}, bytes: include_bytes!({full:?}) }},");
    }
    code.push_str("];\n");
    write(&generated, &code)
}

fn var(name: &str) -> Result<String, String> {
    std::env::var(name).map_err(|_| format!("cargo did not set {name}"))
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Every file below `dir`, with its path as it is served.
fn collect(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), String> {
    let entries =
        std::fs::read_dir(dir).map_err(|e| format!("cannot list {}: {e}", dir.display()))?;
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            collect(root, &path, out)?;
        } else {
            // Source maps are for development and would double the size of the program.
            if path.extension().is_some_and(|e| e == "map") {
                continue;
            }
            let served = path
                .strip_prefix(root)
                .map_err(|e| format!("{}: {e}", path.display()))?
                .to_string_lossy();
            out.push((served.replace('\\', "/"), path.clone()));
        }
    }
    Ok(())
}
