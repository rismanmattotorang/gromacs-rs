// SPDX-License-Identifier: LGPL-2.1-or-later
//! The types that travel between server and clients, all as JSON except files and frames.
//!
//! | Method | Address | Body | Answer |
//! |---|---|---|---|
//! | GET | `/v1/hello/{challenge}` | 64 characters, no token | a proof that the server knows the token |
//! | GET | `/v1/system` | | [`System`] |
//! | POST | `/v1/artefacts` | the bytes of a file | [`Artefact`] |
//! | GET | `/v1/artefacts/{hash}` | | the bytes |
//! | GET | `/v1/jobs` | | `[`[`Job`]`]`, the newest first |
//! | POST | `/v1/jobs` | [`NewJob`] | [`Job`] |
//! | GET | `/v1/jobs/{id}` | | [`Job`] |
//! | DELETE | `/v1/jobs/{id}` | | [`Job`]: a job that runs writes a checkpoint and ends |
//! | POST | `/v1/jobs/{id}/checkpoint` | | [`Job`]: it writes a checkpoint and goes on from it |
//! | POST | `/v1/jobs/{id}/fork` | [`Fork`] | [`Job`]: a new one from the last checkpoint |
//! | GET | `/v1/jobs/{id}/events?after=STEP` | | server-sent events, each an [`Event`] |
//! | GET | `/v1/jobs/{id}/frames?from=&to=&stride=` | | frames ([`FRAME_MAGIC`]) |
//!
//! An error is [`Problem`] with status 400, 401, 404, 409 or 500.

use serde::{Deserialize, Serialize};

/// First bytes of each frame of `/frames`. Then follow, little-endian: step (`i64`), time in ps
/// (`f64`), box (9 × `f32`, nm, one vector after the other), the number of atoms (`u32`), and
/// x, y, z of each atom (`f32`, nm).
pub const FRAME_MAGIC: [u8; 4] = *b"GFR1";

/// The machine and the program.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct System {
    /// Version of the server.
    pub version: String,
    /// Operating system.
    pub os: String,
    /// Architecture of the processor.
    pub arch: String,
    /// Number of threads that the machine runs at the same time.
    pub threads: usize,
    /// Widest vectors that the kernels use.
    pub simd: String,
    /// BLAKE3 hash of the program that runs jobs.
    pub engine: String,
    /// Jobs that may run at the same time.
    pub max_running: usize,
}

/// A file in the store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Artefact {
    /// BLAKE3 hash of the content, 64 hexadecimal digits.
    pub hash: String,
    /// Size in bytes.
    pub size: u64,
}

/// A request to run something.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NewJob {
    /// What people call it.
    pub name: String,
    /// Hash of the run input file (`.tpr`), which must be in the store.
    pub tpr: String,
    /// Threads; all of the machine if missing.
    #[serde(default)]
    pub threads: Option<u32>,
    /// Number of steps in place of the one in the file.
    #[serde(default)]
    pub nsteps: Option<i64>,
}

/// A request to go on from the last checkpoint of a job as a new one.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fork {
    /// Name; that of the first job if missing.
    #[serde(default)]
    pub name: Option<String>,
    /// Threads; as the first job if missing.
    #[serde(default)]
    pub threads: Option<u32>,
    /// Number of steps, counted from the start of the first job, if it changes.
    #[serde(default)]
    pub nsteps: Option<i64>,
}

/// Where a job is on its way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobState {
    /// It waits for its turn.
    Queued,
    /// It runs.
    Running,
    /// All steps are done.
    Finished,
    /// It was stopped on request.
    Cancelled,
    /// The program reported an error.
    Failed,
    /// It ended without a word, as when the machine is switched off.
    Interrupted,
}

impl JobState {
    /// Whether nothing will happen any more.
    #[must_use]
    pub const fn is_final(self) -> bool {
        !matches!(self, Self::Queued | Self::Running)
    }

    /// The word for it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Finished => "finished",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
        }
    }

    /// The state with this name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        [
            Self::Queued,
            Self::Running,
            Self::Finished,
            Self::Cancelled,
            Self::Failed,
            Self::Interrupted,
        ]
        .into_iter()
        .find(|s| s.name() == name)
    }
}

/// A file that a job wrote.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Output {
    /// Its name.
    pub name: String,
    /// Where to get it.
    #[serde(flatten)]
    pub artefact: Artefact,
}

/// A job. Times are seconds since 1970.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Job {
    /// Its number.
    pub id: i64,
    /// Its name.
    pub name: String,
    /// Where it is.
    pub state: JobState,
    /// Hash of the run input file.
    pub tpr: String,
    /// Hash of the program that runs it.
    pub engine: String,
    /// Threads; `None` for all of the machine.
    pub threads: Option<u32>,
    /// Number of atoms.
    pub atoms: i64,
    /// Number of steps from the start; -1 for no end.
    pub nsteps: i64,
    /// Length of a step as text (ps), so that it stays as it is.
    pub timestep: String,
    /// The job whose checkpoint this one started from.
    pub parent: Option<i64>,
    /// When it was submitted.
    pub created: i64,
    /// When it was started last.
    pub started: Option<i64>,
    /// When it ended.
    pub ended: Option<i64>,
    /// What the program said when it failed.
    pub error: Option<String>,
    /// The files it wrote, once it has ended.
    pub outputs: Vec<Output>,
}

/// An energy, temperature or pressure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Term {
    /// Its name in the energy file.
    pub name: String,
    /// Its unit.
    pub unit: String,
    /// Its value; `null` stands for one that is not a number.
    pub value: Option<f64>,
}

/// Something that happened in a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Event {
    /// The job is in this state now.
    State {
        /// The state.
        state: JobState,
    },
    /// Energies of a step.
    Energies {
        /// The step.
        step: i64,
        /// Its time in ps.
        time: f64,
        /// All terms of the energy file.
        terms: Vec<Term>,
        /// Speed since the client connected, once it can be measured.
        ns_per_day: Option<f64>,
    },
    /// Energies after this step do not count any more: the run went on from a checkpoint, which
    /// takes back what was written after it.
    Cut {
        /// The last step that still counts; `None` if none does.
        step: Option<i64>,
        /// Its time in ps.
        time: Option<f64>,
    },
    /// Lines of the log.
    Log {
        /// Complete lines.
        text: String,
        /// These are the first lines of a log that was cut in the same way, and not more lines.
        #[serde(default)]
        again: bool,
    },
    /// The files of the run cannot be read, and no more events follow.
    Problem {
        /// The reason.
        error: String,
    },
}

/// Why a request failed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Problem {
    /// The reason.
    pub error: String,
}
