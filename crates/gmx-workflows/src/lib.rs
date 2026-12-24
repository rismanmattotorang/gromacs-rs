// SPDX-License-Identifier: LGPL-2.1-or-later
//! Workflow packs: the sequences of steps that the domain work of this project is made
//! of (layer L3, ADR 0016).
//!
//! A pack is data — `packs/<domain>/<id>.toml` — and this crate reads it, checks that it
//! holds together, and turns it with a person's answers into a [`plan::Plan`]: the steps
//! in order, their settings filled in, and, for each, whether this build can run it.
//! Nothing here runs anything; `gmx-control` does that.
//!
//! * [`pack`] — the format, and its checks.
//! * [`mod@plan`] — answers, defaults, and the plan.
//! * [`progress`] — where each step of a plan stands, as plain data.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod pack;
pub mod plan;
pub mod progress;

use std::path::{Path, PathBuf};

pub use pack::{Kind, Pack, Parameter, Requirement, Step, StepKind};
pub use plan::{Abilities, Answers, Plan, Planned, plan};
pub use progress::{Progress, Standing, State};

/// What is wrong with a pack, and which file it is in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackError {
    /// The file.
    pub path: PathBuf,
    /// What is wrong, in a sentence.
    pub message: String,
}

impl PackError {
    /// An error about `path`.
    #[must_use]
    pub fn new(path: &Path, message: impl Into<String>) -> Self {
        Self { path: path.to_path_buf(), message: message.into() }
    }
}

impl core::fmt::Display for PackError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}: {}", self.path.display(), self.message)
    }
}

impl core::error::Error for PackError {}

/// What reading a pack gives.
pub type PackResult<T> = Result<T, PackError>;

/// Reads every pack under `root`, which holds one directory per domain.
///
/// The packs come back sorted by domain and then by id, which is the order they are
/// shown in. A file that is not a pack is an error: a pack that silently disappears is
/// worse than one that is refused loudly.
///
/// # Errors
/// When the directory cannot be read, or when a pack in it does not hold together.
pub fn read_all(root: &Path) -> PackResult<Vec<Pack>> {
    let mut out = Vec::new();
    let domains = std::fs::read_dir(root)
        .map_err(|e| PackError::new(root, format!("cannot read the packs: {e}")))?;
    let mut directories: Vec<PathBuf> = Vec::new();
    for entry in domains {
        let entry = entry.map_err(|e| PackError::new(root, format!("cannot read it: {e}")))?;
        if entry.path().is_dir() {
            directories.push(entry.path());
        }
    }
    directories.sort();
    for directory in directories {
        let files = std::fs::read_dir(&directory)
            .map_err(|e| PackError::new(&directory, format!("cannot read it: {e}")))?;
        let mut paths: Vec<PathBuf> = Vec::new();
        for file in files {
            let file =
                file.map_err(|e| PackError::new(&directory, format!("cannot read it: {e}")))?;
            let path = file.path();
            if path.extension().is_some_and(|e| e == "toml") {
                paths.push(path);
            }
        }
        paths.sort();
        for path in paths {
            out.push(Pack::read(&path)?);
        }
    }
    out.sort_by(|a, b| (&a.domain, &a.id).cmp(&(&b.domain, &b.id)));
    Ok(out)
}

/// Where the packs are, when the program was not told: `packs/` beside the current
/// directory, then beside the program.
#[must_use]
pub fn default_root() -> Option<PathBuf> {
    let here = PathBuf::from("packs");
    if here.is_dir() {
        return Some(here);
    }
    let beside = std::env::current_exe().ok()?.parent()?.join("packs");
    beside.is_dir().then_some(beside)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The packs of this repository, which are the ones that are shipped.
    fn repository_packs() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs")
    }

    #[test]
    fn every_pack_of_this_repository_holds_together() {
        let root = repository_packs();
        if !root.is_dir() {
            return;
        }
        let packs = read_all(&root).expect("every pack is read");
        assert!(
            packs.len() >= 11,
            "the specification names eleven workflows, found {}",
            packs.len()
        );
        for pack in &packs {
            assert!(!pack.caveats.is_empty(), "{} says nothing about what it is not", pack.id);
            assert!(!pack.reports.is_empty(), "{} reports nothing", pack.id);
            assert!(!pack.cost.is_empty(), "{} says nothing about its cost", pack.id);
        }
    }

    #[test]
    fn every_pack_of_this_repository_plans_with_its_defaults() {
        let root = repository_packs();
        if !root.is_dir() {
            return;
        }
        for pack in read_all(&root).expect("every pack is read") {
            // A file is given by the person and so has no default; the rest must have
            // one, which is what this test is about.
            let given: Answers = pack
                .parameters
                .iter()
                .filter(|p| p.kind == Kind::File)
                .map(|p| (p.name.clone(), "a".repeat(64)))
                .collect();
            let plan = plan(&pack, &given, &Abilities::of_this_build())
                .unwrap_or_else(|e| panic!("{} does not plan with its own defaults: {e}", pack.id));
            assert!(!plan.steps.is_empty(), "{} plans no step", pack.id);
        }
    }

    #[test]
    fn the_ids_of_the_packs_are_the_ones_the_specification_names() {
        let root = repository_packs();
        if !root.is_dir() {
            return;
        }
        let ids: Vec<String> = read_all(&root).expect("packs").into_iter().map(|p| p.id).collect();
        for wanted in ["B1", "B2", "B3", "B4", "B5", "B6", "H1", "H2", "H3", "H4", "H5"] {
            assert!(ids.iter().any(|id| id == wanted), "no pack {wanted}; found {ids:?}");
        }
    }
}
