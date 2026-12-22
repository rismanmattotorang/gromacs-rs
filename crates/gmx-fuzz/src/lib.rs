// SPDX-License-Identifier: LGPL-2.1-or-later
//! Fuzz targets for the file readers (SPECS §9, goal G8). Test-only.
//!
//! A reader takes any bytes and gives a result or an error: no panic, no endless loop, no
//! memory out of proportion to the file. What it accepts must also be written without a
//! panic, and what was written must be read again.
//!
//! The same targets run in two ways:
//! - `cargo xtask fuzz <target|all> <seconds>`: libFuzzer, led by coverage (ADR 0008);
//! - the test `mutations`: a fixed set of changed files, in the normal tests.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use gmx_io::{cpt, edr, g96, gro, index, pdb, tpr, trr, xdr, xtc, xvg};
use gmx_prep::warnings::Warnings;
use gmx_prep::{run_parameters, topology};

/// A reader to feed.
#[derive(Debug, Clone, Copy)]
pub struct Target {
    /// Its name, that of the file extension.
    pub name: &'static str,
    /// Reads the bytes. Panics where the promise of this crate is broken.
    pub run: fn(&[u8]),
}

/// All targets.
pub const TARGETS: [Target; 13] = [
    Target { name: "tpr", run: tpr },
    Target { name: "cpt", run: cpt },
    Target { name: "trr", run: trr },
    Target { name: "xtc", run: xtc },
    Target { name: "edr", run: edr },
    Target { name: "gro", run: gro },
    Target { name: "g96", run: g96 },
    Target { name: "pdb", run: pdb },
    Target { name: "ndx", run: ndx },
    Target { name: "xvg", run: xvg },
    Target { name: "mdp", run: mdp },
    Target { name: "top", run: top },
    Target { name: "residuetypes", run: residue_types },
];

/// The names of [`TARGETS`].
#[must_use]
pub fn names() -> Vec<&'static str> {
    TARGETS.iter().map(|t| t.name).collect()
}

impl Target {
    /// The target of a name.
    #[must_use]
    pub fn find(name: &str) -> Option<Self> {
        TARGETS.into_iter().find(|t| t.name == name)
    }

    /// Files to start from: reference data, small files of `seeds/`, and inputs that once
    /// broke a reader (`found/`).
    #[must_use]
    pub fn seeds(self) -> Vec<PathBuf> {
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut out = Vec::new();
        for dir in ["seeds", "found"] {
            files_below(&here.join(dir).join(self.name), "", &mut out);
        }
        files_below(&here.join("../../tests/refdata"), self.name, &mut out);
        out.sort();
        out
    }
}

/// The files with an extension; with none given, all.
fn files_below(dir: &Path, extension: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for path in entries.flatten().map(|e| e.path()) {
        if path.is_dir() {
            files_below(&path, extension, out);
        } else if extension.is_empty() || path.extension().is_some_and(|e| e == extension) {
            out.push(path);
        }
    }
}

fn tpr(data: &[u8]) {
    let _ = tpr::read_header(data);
    let _ = tpr::read_without_inputrec(data);
    if let Ok(tpr) = tpr::read(data)
        && let Ok(written) = tpr::write(&tpr, "fuzz")
    {
        assert!(tpr::read(&written).is_ok(), "written, but not read again");
    }
}

fn cpt(data: &[u8]) {
    if let Ok(cpt) = cpt::Checkpoint::from_bytes(data)
        && let Ok(written) = cpt.to_bytes()
    {
        assert!(cpt::Checkpoint::from_bytes(&written).is_ok(), "written, but not read again");
    }
}

fn trr(data: &[u8]) {
    let _ = trr::index_frames(data);
    for frame in trr::read_frames(data).unwrap_or_default() {
        let mut w = xdr::XdrWriter::new();
        if trr::write_frame(&mut w, &frame).is_ok() {
            assert!(trr::read_frames(w.as_bytes()).is_ok(), "written, but not read again");
        }
    }
}

fn xtc(data: &[u8]) {
    let _ = xtc::index_frames(data);
    let _ = xtc::read_frames(data);
}

fn edr(data: &[u8]) {
    if let Ok(file) = edr::EdrFile::from_bytes(data) {
        let _ = file.to_bytes();
    }
}

fn gro(data: &[u8]) {
    let _ = gro::read_conf(data);
    let _ = gro::read_frames(data);
}

fn g96(data: &[u8]) {
    let _ = g96::read_conf(data);
    if let Ok(mut reader) = g96::G96Reader::new(data) {
        while let Ok(Some(_)) = reader.read_frame() {}
    }
}

fn pdb(data: &[u8]) {
    let _ = pdb::read_models(data);
}

fn ndx(data: &[u8]) {
    if let Ok(groups) = index::read(data) {
        let _ = index::write(&groups, None);
    }
}

fn residue_types(data: &[u8]) {
    let _ = index::ResidueTypes::parse(data);
}

fn xvg(data: &[u8]) {
    let _ = xvg::read(data);
}

fn mdp(data: &[u8]) {
    let mut w = Warnings::new(true);
    let _ = run_parameters::read(data, Path::new("a.mdp"), || 1, &mut w);
}

fn top(data: &[u8]) {
    // Another file than those of the test must not be opened: it may be a device.
    if data.windows(8).any(|w| w == b"#include") && data.contains(&b'/') {
        return;
    }
    let path = std::env::temp_dir().join(format!("gmx-fuzz-{}.top", std::process::id()));
    if std::fs::write(&path, data).is_ok() {
        let mut w = Warnings::new(true);
        let _ = topology::read(&path, &topology::Options::default(), &mut w);
        let _ = std::fs::remove_file(&path);
    }
}
