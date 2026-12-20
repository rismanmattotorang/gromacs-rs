// SPDX-License-Identifier: LGPL-2.1-or-later
//! Shared helpers: repository location and subprocess handling.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Result type of all xtask steps: the error is a message for the terminal.
pub(crate) type Res<T = ()> = Result<T, String>;

/// Where things are.
pub(crate) struct Ctx {
    /// Repository root (the directory holding the workspace `Cargo.toml`).
    pub(crate) root: PathBuf,
}

impl Ctx {
    pub(crate) fn locate() -> Res<Self> {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest
            .parent()
            .ok_or_else(|| "cannot locate the repository root".to_owned())?
            .to_path_buf();
        Ok(Self { root })
    }

    /// GROMACS source tree used for the oracle.
    pub(crate) fn oracle_src(&self) -> PathBuf {
        std::env::var_os("GMX_ORACLE_SRC")
            .map_or_else(|| self.root.join("vendors/gromacs"), PathBuf::from)
    }

    /// Build directory of the oracle.
    pub(crate) fn oracle_build(&self) -> PathBuf {
        std::env::var_os("GMX_ORACLE_BUILD_DIR")
            .map_or_else(|| self.root.join("target/oracle/build"), PathBuf::from)
    }
}

/// Run a command, inheriting the terminal; fail on a non-zero exit status.
pub(crate) fn run(dir: &Path, program: &str, args: &[&str], env: &[(&str, &str)]) -> Res {
    let status = Command::new(program)
        .args(args)
        .envs(env.iter().copied())
        .current_dir(dir)
        .status()
        .map_err(|e| format!("cannot run {program}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("`{program} {}` failed ({status})", args.join(" ")))
    }
}

/// Run a command and return its standard output.
pub(crate) fn capture(dir: &Path, program: &str, args: &[&str]) -> Res<String> {
    let out = Command::new(program)
        .args(args)
        .current_dir(dir)
        .output()
        .map_err(|e| format!("cannot run {program}: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        Err(format!(
            "`{program} {}` failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
}

/// Read a file as text.
pub(crate) fn read(path: &Path) -> Res<String> {
    std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

/// One line naming the CPU and operating system, for benchmark output.
pub(crate) fn hardware() -> String {
    let here = Path::new(".");
    let cpu = capture(here, "sysctl", &["-n", "machdep.cpu.brand_string"])
        .ok()
        .or_else(|| {
            read(Path::new("/proc/cpuinfo")).ok().and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("model name"))
                    .and_then(|l| l.split(':').nth(1))
                    .map(str::to_owned)
            })
        })
        .unwrap_or_else(|| "unknown CPU".to_owned());
    format!("{} ({} {})", cpu.trim(), std::env::consts::OS, std::env::consts::ARCH)
}

/// All `.rs` files below `dir`, recursively.
pub(crate) fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) -> Res {
    let entries =
        std::fs::read_dir(dir).map_err(|e| format!("cannot list {}: {e}", dir.display()))?;
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n != "target") {
                rust_files(&path, out)?;
            }
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
    Ok(())
}
