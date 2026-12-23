// SPDX-License-Identifier: LGPL-2.1-or-later
//! The control plane of gromacs-rs (SPECS §9.1): it keeps jobs, starts `gmx mdrun` for them,
//! and tells clients over HTTP what they do.
//!
//! - [`api`] has the types that travel, and says what each address does.
//! - [`store`] is a SQLite database with the jobs, and a directory of files named by their
//!   BLAKE3 hash.
//! - [`runner`] starts and stops programs. A job is a process of its own: the server can end and
//!   start again without harm to a run.
//! - [`watch`] reads energies, log and trajectory while they are written. The files of a run are
//!   the only record of its events, so a client that comes late sees the same as one that was
//!   there from the start.
//! - [`server`] answers requests. It listens on the loopback device only, and every request needs
//!   the token in the file `token` of the store, which only its owner can read. Encrypted
//!   connections for other devices do not exist yet, so they are refused.
//! - [`structure`] turns a run input file into text that a viewer reads, so that no
//!   client parses one.
//! - [`select`] answers a selection over the system of a job, in the language of
//!   `gmx-select`, so that one implementation of it serves every client.
//! - [`packs`] serves the workflow packs and turns one into a plan.
//! - [`analyses`] measures RMSD, RMSF, Rg, MSD, density, RDF, area and hydrogen bonds over
//!   the frames of a job.
//! - [`supervisor`] starts, watches and stops a local server, for the desktop shell.
//! - [`report`] writes the self-contained report of a run.
//! - [`client`] is what programs use to talk to it.

#![forbid(unsafe_code)]

pub mod analyses;
pub mod api;
pub mod client;
pub mod conductor;
mod gate;
pub mod manifest;
pub mod packs;
pub mod report;
pub mod runner;
pub mod select;
pub mod server;
pub mod store;
pub mod structure;
pub mod studio;
pub mod supervisor;
pub mod watch;

/// What can go wrong, with what a client is told about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlError {
    /// The request does not make sense.
    BadRequest(String),
    /// There is no such job or file.
    NotFound(String),
    /// The job is not in a state in which this is possible.
    Conflict(String),
    /// Something failed that is not the client's fault.
    Internal(String),
}

impl std::fmt::Display for ControlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::BadRequest(m) | Self::NotFound(m) | Self::Conflict(m) | Self::Internal(m)) =
            self;
        f.write_str(m)
    }
}

impl std::error::Error for ControlError {}

/// Result of this crate.
pub type ControlResult<T> = Result<T, ControlError>;

impl From<rusqlite::Error> for ControlError {
    fn from(e: rusqlite::Error) -> Self {
        Self::Internal(format!("the database of jobs: {e}"))
    }
}

/// An error from the file system as an internal one.
pub(crate) fn failed(
    what: &str,
    path: &std::path::Path,
) -> impl FnOnce(std::io::Error) -> ControlError + use<> {
    let what = format!("cannot {what} {}", path.display());
    move |e| ControlError::Internal(format!("{what}: {e}"))
}
