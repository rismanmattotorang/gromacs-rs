// SPDX-License-Identifier: LGPL-2.1-or-later
//! Running the program `gmx` of the pinned GROMACS.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub(crate) fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

/// Runs the pinned GROMACS with a text as its input, and gives whether it was successful
/// and what it printed.
pub(crate) fn gmx(dir: &Path, args: &[String], input: &str) -> (bool, String) {
    let build = std::env::var_os("GMX_ORACLE_BUILD_DIR")
        .map_or_else(|| repo().join("target/oracle/build"), PathBuf::from);
    let mut child = Command::new(build.join("bin/gmx"))
        .current_dir(dir)
        .env("GMXLIB", repo().join("vendors/gromacs/share/top"))
        .env("GMX_MAXBACKUP", "-1")
        .arg("-quiet")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // It may end before it reads anything.
    let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
    let out = child.wait_with_output().unwrap();
    let text = [out.stdout, out.stderr].concat();
    (out.status.success(), String::from_utf8_lossy(&text).into_owned())
}
