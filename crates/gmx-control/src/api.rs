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
//! | POST | `/v1/select` | [`NewSelection`] | [`Selected`] |
//! | GET | `/v1/select/vocabulary` | | `[`[`Word`]`]` |
//! | GET | `/v1/jobs/{id}/report` | | the run's report: one HTML file that fetches nothing |
//! | GET | `/v1/jobs/{id}/observables` | | `[`[`ObservedTerm`]`]`: the energy terms of the run |
//! | GET | `/v1/packs` | | `[`[`WorkflowPack`]`]` |
//! | POST | `/v1/workflows/plan` | [`NewPlan`] | [`WorkflowPlan`] |
//! | GET | `/v1/analyses` | | `[`[`AnalysisKind`]`]`: what can be measured |
//! | POST | `/v1/analyses` | [`NewAnalysis`] | [`AnalysisAnswer`] |
//!
//! An error is [`Problem`] with status 400, 401, 404, 409 or 500.

use serde::{Deserialize, Serialize};

/// First bytes of each frame of `/frames`. Then follow, little-endian: step (`i64`), time in ps
/// (`f64`), box (9 × `f32`, nm, one vector after the other), the number of atoms (`u32`), and
/// x, y, z of each atom (`f32`, nm).
pub const FRAME_MAGIC: [u8; 4] = *b"GFR1";

/// The machine and the program.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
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
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct Artefact {
    /// BLAKE3 hash of the content, 64 hexadecimal digits.
    pub hash: String,
    /// Size in bytes.
    pub size: u64,
}

/// A request to run something.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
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
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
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
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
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
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct Output {
    /// Its name.
    pub name: String,
    /// Where to get it.
    #[serde(flatten)]
    pub artefact: Artefact,
}

/// A job. Times are seconds since 1970.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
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
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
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
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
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

/// A selection to evaluate over the system of a job or of a file in the store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct NewSelection {
    /// The selection, in the language of [`gmx_select`].
    pub text: String,
    /// The job whose system it is evaluated over.
    #[serde(default)]
    pub job: Option<i64>,
    /// Hash of a file in the store, when the selection is not over a job.
    #[serde(default)]
    pub structure: Option<String>,
    /// Which atoms the indices count: `all` (the default) or `trajectory`, the atoms a
    /// frame of the compressed trajectory holds.
    #[serde(default)]
    pub atoms: Option<String>,
    /// First step at or after which a frame of the trajectory is taken for the
    /// coordinates; those of the run input file if missing.
    #[serde(default)]
    pub frame: Option<i64>,
    /// Most indices to answer with; the rest are left out and `truncated` says so.
    #[serde(default)]
    pub limit: Option<u32>,
}

/// What a selection chose.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct Selected {
    /// Whether the selection could be read and answered; when not, `error` says why and
    /// the indices are empty. A selection that is still being typed is not an error of
    /// the request, so this answer has status 200 either way.
    pub ok: bool,
    /// Why it could not be read, in a sentence.
    pub error: Option<String>,
    /// Where in the text the trouble is, in bytes.
    pub start: u32,
    /// One past the last byte of the trouble.
    pub end: u32,
    /// How many atoms were chosen.
    pub count: u32,
    /// How many atoms the system has.
    pub total: u32,
    /// The chosen atoms, counted from 0 in the order of the system.
    pub indices: Vec<u32>,
    /// Whether the indices were cut short by `limit`.
    pub truncated: bool,
    /// What the evaluator could not answer exactly.
    pub warnings: Vec<String>,
}

/// One word of the selection language, for completion and for help.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct Word {
    /// The word itself.
    pub word: String,
    /// What kind of word it is: `class`, `property`, `number`, `operator`, `by`,
    /// `distance` or `everything`.
    pub kind: String,
    /// One line on what it selects.
    pub help: String,
}

/// A workflow pack: one of the sequences of steps the domain work is made of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct WorkflowPack {
    /// Short identifier: `B1`, `H5`.
    pub id: String,
    /// What it is called.
    pub name: String,
    /// `cosmetics` or `healthcare`.
    pub domain: String,
    /// What it does.
    pub summary: String,
    /// What it reports.
    pub reports: Vec<String>,
    /// What the result does **not** mean.
    pub caveats: Vec<String>,
    /// Roughly what it costs.
    pub cost: String,
    /// The observable the pack itself was checked against.
    pub reference: Option<String>,
    /// Force fields, programs and data it needs.
    pub requires: Vec<PackRequirement>,
    /// What the person is asked, in order.
    pub parameters: Vec<PackParameter>,
    /// How many steps it has, before any repeat is expanded.
    pub steps: u32,
    /// What it needs that this build has not.
    pub missing: Vec<String>,
}

/// Something a pack needs that is not in this program.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct PackRequirement {
    /// `forcefield`, `tool` or `data`.
    pub kind: String,
    /// Its name.
    pub name: String,
    /// What it is needed for.
    pub why: String,
    /// Where it comes from.
    pub from: Option<String>,
}

/// One question a pack's wizard asks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct PackParameter {
    /// How a step refers to it.
    pub name: String,
    /// `integer`, `number`, `text`, `choice`, `flag`, `atoms` or `file`.
    pub kind: String,
    /// The question.
    pub label: String,
    /// One or two lines under it.
    pub help: Option<String>,
    /// The answer when none is given.
    pub default: Option<String>,
    /// Smallest value, for a number.
    pub min: Option<f64>,
    /// Largest value, for a number.
    pub max: Option<f64>,
    /// What a choice may take.
    pub choices: Vec<String>,
    /// The unit, shown beside the field.
    pub unit: Option<String>,
}

/// A request for the plan of a pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct NewPlan {
    /// The pack: `B5`.
    pub pack: String,
    /// The answers, by parameter name. What is missing is taken from the defaults.
    #[serde(default)]
    pub answers: std::collections::BTreeMap<String, String>,
}

/// What a pack would do with those answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct WorkflowPlan {
    /// The pack it came from.
    pub pack: String,
    /// Its name.
    pub name: String,
    /// The answers, with the defaults filled in.
    pub answers: std::collections::BTreeMap<String, String>,
    /// The steps, in an order that respects what comes before what.
    pub steps: Vec<PlannedStep>,
    /// What the plan needs and this build has not.
    pub missing: Vec<String>,
    /// What the result does not mean.
    pub caveats: Vec<String>,
    /// How many of the steps this build can run.
    pub runnable: u32,
}

/// One step of a plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct PlannedStep {
    /// `run`, or `run.3` when the step repeats.
    pub id: String,
    /// The step of the pack it came from.
    pub step: String,
    /// What it is called.
    pub label: String,
    /// `build`, `prepare`, `run`, `analyse`, `report` or `manual`.
    pub kind: String,
    /// The steps that must be done before it.
    pub after: Vec<String>,
    /// What it does, in a sentence.
    pub note: Option<String>,
    /// Its settings, with the answers filled in.
    pub options: std::collections::BTreeMap<String, String>,
    /// What it needs that this build may not have.
    pub needs: Vec<String>,
    /// Why this build cannot run it, when it cannot.
    pub blocked: Option<String>,
}

/// A request to start a workflow: the pack, the answers, and a run input file for each
/// step that is to be run.
///
/// This build makes no run input files, so a step it is to run must be given one. A step
/// with no file is skipped when it comes up, with that said in the open rather than the
/// workflow quietly doing less than the plan showed.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct NewWorkflow {
    /// The pack, by its id: `B5`.
    pub pack: String,
    /// What to call this run of it; the pack's name if missing.
    #[serde(default)]
    pub name: Option<String>,
    /// The answers, by parameter name.
    #[serde(default)]
    pub answers: std::collections::BTreeMap<String, String>,
    /// A run input file for a step, by the step's id in the plan (`run.2`), each the hash
    /// of a file in the store.
    #[serde(default)]
    pub inputs: std::collections::BTreeMap<String, String>,
    /// Threads for every job it submits; all of the machine if missing.
    #[serde(default)]
    pub threads: Option<u32>,
    /// Why a warning was raised past zero, when one was. Without this, raising it is
    /// refused: see §7.3 of the specification.
    #[serde(default)]
    pub maxwarn: Option<MaxwarnOverride>,
}

/// Raising `-maxwarn`, and the reason a person typed for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct MaxwarnOverride {
    /// How many warnings are to be allowed past zero.
    pub count: u32,
    /// Why, in the words of whoever asked for it. Not optional, and not a tick box.
    pub justification: String,
    /// Who asked. The server does not know its people, so this is what the client said.
    #[serde(default)]
    pub who: Option<String>,
}

/// A workflow as it stands, without its steps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct WorkflowSummary {
    /// Its number.
    pub id: i64,
    /// The pack it came from.
    pub pack: String,
    /// What it is called.
    pub name: String,
    /// `running`, `finished` or `stopped`.
    pub standing: String,
    /// When it was started, in seconds since the epoch.
    pub created: i64,
    /// When it ended, if it has.
    pub ended: Option<i64>,
    /// How many steps are done.
    pub done: u32,
    /// How many steps the plan has.
    pub total: u32,
}

/// A workflow with its steps and where each one stands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct WorkflowDetail {
    /// The workflow itself.
    pub workflow: WorkflowSummary,
    /// The answers it was started with.
    pub answers: std::collections::BTreeMap<String, String>,
    /// What the result does not mean.
    pub caveats: Vec<String>,
    /// What the plan needs and this build has not.
    pub missing: Vec<String>,
    /// The steps, in the order of the plan.
    pub steps: Vec<WorkflowStep>,
}

/// One step of a workflow, and where it stands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct WorkflowStep {
    /// Its id in the plan: `run.2`.
    pub id: String,
    /// What it is called.
    pub label: String,
    /// `build`, `prepare`, `run`, `analyse`, `report` or `manual`.
    pub kind: String,
    /// The steps that must be done before it.
    pub after: Vec<String>,
    /// What it does, in a sentence, and — for a step a file was given for — that it does
    /// not wait for the steps that would have made that file.
    pub note: Option<String>,
    /// `waiting`, `running`, `done`, `failed` or `skipped`.
    pub state: String,
    /// The job that ran it, when one did.
    pub job: Option<i64>,
    /// Why it failed or was skipped.
    pub why: Option<String>,
    /// Its settings, with the answers filled in.
    pub options: std::collections::BTreeMap<String, String>,
}

/// Everything needed to say what a run was, and enough to run it again. See §7.1 of
/// `docs/gui-spec.md`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct Manifest {
    /// What shape this manifest is: `gromacs-rs/manifest/1`.
    pub schema: String,
    /// The version of the program that wrote it.
    pub gromacs_rs_version: String,
    /// BLAKE3 of the program that ran the job.
    pub engine_blake3: String,
    /// The operating system and the architecture it ran on.
    pub platform: String,
    /// The widest vectors the kernels used.
    pub simd: String,
    /// The accelerators it used; empty when it used none.
    pub devices: Vec<String>,
    /// The files that went in.
    pub inputs: Vec<ManifestFile>,
    /// What it was asked for, and what that came to.
    pub params: ManifestParams,
    /// What was checked, and what was not checked here.
    pub checks: ManifestChecks,
    /// Every time a warning was allowed past zero, with the reason given for it.
    pub maxwarn_overrides: Vec<MaxwarnOverride>,
    /// The workflow it was a step of, when it was.
    pub workflow: Option<ManifestWorkflow>,
    /// The files that came out.
    pub produced: Vec<ManifestFile>,
    /// When it ran, and how far.
    pub timing: ManifestTiming,
}

/// A file a manifest names, by its content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct ManifestFile {
    /// What it is called.
    pub name: String,
    /// What it is for: `tpr`, `energies`, `log`, `trajectory`, `checkpoint`, `structure`.
    pub role: String,
    /// BLAKE3 of its content.
    pub blake3: String,
    /// Its size in bytes.
    pub bytes: u64,
}

/// What a run was asked for, and what that came to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct ManifestParams {
    /// What it was called.
    pub name: String,
    /// Threads; `None` for all of the machine.
    pub threads: Option<u32>,
    /// Steps from the start; -1 for no end.
    pub nsteps: i64,
    /// Length of a step (ps), as text.
    pub timestep: String,
    /// Atoms in the system.
    pub atoms: i64,
    /// The job whose checkpoint it started from.
    pub parent: Option<i64>,
}

/// What was checked, in words. A field that says "not run here" means exactly that.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct ManifestChecks {
    /// What was checked about the settings of the run.
    pub mdp_validation: String,
    /// What was checked about the structure.
    pub structure: String,
    /// What is known about how it ended.
    pub post_run: String,
}

/// The workflow a run was a step of.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct ManifestWorkflow {
    /// The pack, by its id.
    pub pack: String,
    /// The workflow's number on this server.
    pub id: i64,
    /// The pack the plan came from, as the plan recorded it.
    pub version: String,
    /// Which step of the plan it was.
    pub step: String,
    /// The answers the workflow was started with.
    pub parameters: std::collections::BTreeMap<String, String>,
}

/// When a run ran, and how far it got.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct ManifestTiming {
    /// When it was submitted.
    pub created: i64,
    /// When it was last started.
    pub started: Option<i64>,
    /// When it ended.
    pub ended: Option<i64>,
    /// Steps it was asked for.
    pub steps: i64,
    /// Nanoseconds a day, when it was measured. Never guessed at: `None` means nobody
    /// measured it, not that it was slow.
    pub ns_per_day: Option<f64>,
}

/// A request to run again exactly what a manifest describes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct FromManifest {
    /// The manifest, as it was given out.
    pub manifest: Manifest,
    /// What to call the new run; the old name if missing.
    #[serde(default)]
    pub name: Option<String>,
}

/// One analysis this build can run, and what it needs to be told.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct AnalysisKind {
    /// Its name in a request: `rmsd`.
    pub id: String,
    /// What it is called on a screen.
    pub title: String,
    /// What it measures, in one line.
    pub summary: String,
    /// Which fields of [`NewAnalysis`] beyond `selection` it uses: `second`, `axis`,
    /// `bins`, `cutoff`.
    pub uses: Vec<String>,
}

/// A request to measure something over the frames of a job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct NewAnalysis {
    /// The job whose trajectory is measured.
    pub job: i64,
    /// What to measure: the `id` of an [`AnalysisKind`].
    pub kind: String,
    /// The atoms to measure, in the selection language.
    pub selection: String,
    /// The other group, for an analysis that needs two.
    pub second: Option<String>,
    /// First step to take, if not the first written.
    pub from: Option<i64>,
    /// Last step to take.
    pub to: Option<i64>,
    /// Take one frame in this many.
    pub stride: Option<u32>,
    /// The axis a profile is taken along: `x`, `y` or `z`.
    pub axis: Option<String>,
    /// How many bins a profile or a function has.
    pub bins: Option<u32>,
    /// How far a function reaches, in nm.
    pub cutoff: Option<f64>,
}

/// One line of a chart, or one column of a table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct AnalysisSeries {
    /// What it is.
    pub name: String,
    /// The unit of its values, or empty where there is none.
    pub unit: String,
    /// The values, as pairs of x and y.
    pub points: Vec<[f64; 2]>,
}

/// What an analysis measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct AnalysisAnswer {
    /// What was measured: `rmsd`.
    pub id: String,
    /// What it is called on a screen.
    pub title: String,
    /// What the x axis is.
    pub x_name: String,
    /// Its unit, or empty.
    pub x_unit: String,
    /// The lines.
    pub series: Vec<AnalysisSeries>,
    /// What the numbers are, and what they are not. Shown beside the chart, not hidden.
    pub notes: Vec<String>,
    /// How many frames it took.
    pub frames: u32,
    /// How many atoms the selection chose.
    pub atoms: u32,
    /// What the selection could not answer squarely.
    pub warnings: Vec<String>,
}

/// One term of a run's energy file, with what it did over the run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct ObservedTerm {
    /// Its name in the energy file.
    pub name: String,
    /// Its unit.
    pub unit: String,
    /// Time in ps and the value, thinned for a chart.
    pub points: Vec<[f64; 2]>,
    /// Its mean over the run.
    pub mean: Option<f64>,
    /// How far the last tenth sits from the tenth before it, as a fraction of its range:
    /// a hint that it had not settled, not a test of equilibration.
    pub drift: Option<f64>,
    /// Whether it changed at all.
    pub moved: bool,
}

/// Why a request failed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, export_to = "types.ts"))]
pub struct Problem {
    /// The reason.
    pub error: String,
}

#[cfg(test)]
mod ts {
    //! The front end's types are these types. `ts-rs` writes them to
    //! `apps/gmx-studio/ui/src/api/types.ts` when this test runs with `TS_RS_EXPORT_DIR`
    //! set, which `cargo xtask ui types` does; `cargo xtask ui check` then fails if the
    //! checked-in file differs, so a change here that the front end does not follow
    //! cannot pass.

    use ts_rs::{Config, TS};

    use super::{
        AnalysisAnswer, AnalysisKind, AnalysisSeries, Artefact, Event, Fork, FromManifest, Job,
        JobState, Manifest, ManifestChecks, ManifestFile, ManifestParams, ManifestTiming,
        ManifestWorkflow, MaxwarnOverride, NewAnalysis, NewJob, NewPlan, NewSelection, NewWorkflow,
        ObservedTerm, Output, PackParameter, PackRequirement, PlannedStep, Problem, Selected,
        System, Term, Word, WorkflowDetail, WorkflowPack, WorkflowPlan, WorkflowStep,
        WorkflowSummary,
    };

    #[test]
    fn export_bindings() {
        let cfg = Config::from_env();
        System::export_all(&cfg).unwrap();
        Artefact::export_all(&cfg).unwrap();
        NewJob::export_all(&cfg).unwrap();
        Fork::export_all(&cfg).unwrap();
        JobState::export_all(&cfg).unwrap();
        Output::export_all(&cfg).unwrap();
        Job::export_all(&cfg).unwrap();
        Term::export_all(&cfg).unwrap();
        Event::export_all(&cfg).unwrap();
        Problem::export_all(&cfg).unwrap();
        NewSelection::export_all(&cfg).unwrap();
        Selected::export_all(&cfg).unwrap();
        Word::export_all(&cfg).unwrap();
        PackRequirement::export_all(&cfg).unwrap();
        PackParameter::export_all(&cfg).unwrap();
        WorkflowPack::export_all(&cfg).unwrap();
        NewPlan::export_all(&cfg).unwrap();
        PlannedStep::export_all(&cfg).unwrap();
        WorkflowPlan::export_all(&cfg).unwrap();
        AnalysisKind::export_all(&cfg).unwrap();
        NewAnalysis::export_all(&cfg).unwrap();
        AnalysisSeries::export_all(&cfg).unwrap();
        AnalysisAnswer::export_all(&cfg).unwrap();
        ObservedTerm::export_all(&cfg).unwrap();
        MaxwarnOverride::export_all(&cfg).unwrap();
        NewWorkflow::export_all(&cfg).unwrap();
        WorkflowSummary::export_all(&cfg).unwrap();
        WorkflowStep::export_all(&cfg).unwrap();
        WorkflowDetail::export_all(&cfg).unwrap();
        ManifestFile::export_all(&cfg).unwrap();
        ManifestParams::export_all(&cfg).unwrap();
        ManifestChecks::export_all(&cfg).unwrap();
        ManifestWorkflow::export_all(&cfg).unwrap();
        ManifestTiming::export_all(&cfg).unwrap();
        Manifest::export_all(&cfg).unwrap();
        FromManifest::export_all(&cfg).unwrap();
    }
}
