// SPDX-License-Identifier: LGPL-2.1-or-later
//! Running a workflow: turning the steps of a plan into jobs, one after another, and
//! writing down what happened.
//!
//! The rule this module keeps is that **a workflow never does more than it showed**. The
//! plan a person saw says, step by step, what would be submitted and what this build
//! cannot do; running it submits exactly the steps the plan said it could run, with the
//! files the person gave for them, and says in the open why each of the others was not
//! run. Nothing is substituted, nothing is guessed at.
//!
//! The control plane makes no run input files: `gmx grompp` is a command-line program of
//! this repository, not something the server runs. So a step it is to run must be given
//! one by hash. That is a real limit and it is reported as one: a step with no
//! file is skipped with that reason, and the steps after it say that they waited for a
//! step that would never finish.
//!
//! Where a workflow stands is kept in the store as one piece of JSON, so a server that is
//! restarted takes up the workflows it left running by reading them back and asking the
//! jobs how they ended. Nothing of it lives only in a running task.

use std::sync::Arc;

use gmx_workflows::pack::Pack;
use gmx_workflows::plan::{Abilities, Answers};
use gmx_workflows::progress::{Progress, Standing, State};
use gmx_workflows::{Plan, Planned, StepKind, plan};
use serde::{Deserialize, Serialize};

use crate::api::{
    JobState, MaxwarnOverride, NewJob, NewWorkflow, WorkflowDetail, WorkflowStep, WorkflowSummary,
};
use crate::runner::Runner;
use crate::store::{Store, StoredWorkflow};
use crate::{ControlError, ControlResult};

/// Everything a running workflow carries: the plan and where each step stands, the files
/// it was given, and the reason a person gave for raising `-maxwarn`, if they did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Workflow {
    /// The plan and where each step stands.
    pub progress: Progress,
    /// A run input file for a step, by the step's id, as a hash in the store.
    #[serde(default)]
    pub inputs: std::collections::BTreeMap<String, String>,
    /// Threads for every job it submits.
    #[serde(default)]
    pub threads: Option<u32>,
    /// Why warnings were allowed past zero, when they were.
    #[serde(default)]
    pub maxwarn: Option<MaxwarnOverride>,
}

/// Starts workflows and moves them along.
pub struct Conductor {
    store: Arc<Store>,
    runner: Arc<Runner>,
}

impl Conductor {
    /// A conductor over this store and this runner.
    #[must_use]
    pub fn new(store: Arc<Store>, runner: Arc<Runner>) -> Self {
        Self { store, runner }
    }

    /// Starts a workflow from `new`, and submits whatever can start at once.
    ///
    /// # Errors
    /// `BadRequest` when the pack is not one of `packs`, when an answer is not one the
    /// pack takes, when a file is named that is not in the store, or when `-maxwarn` is
    /// raised without a reason; and those of the store.
    pub fn start(&self, new: &NewWorkflow, packs: &[Pack]) -> ControlResult<i64> {
        let Some(pack) = packs.iter().find(|p| p.id == new.pack) else {
            return Err(ControlError::BadRequest(format!("there is no pack `{}`", new.pack)));
        };
        check_maxwarn(new.maxwarn.as_ref())?;
        let answers: Answers = new.answers.clone();
        let plan = plan(pack, &answers, &Abilities::of_this_build())
            .map_err(|e| ControlError::BadRequest(e.message))?;
        self.check_inputs(&plan, new)?;
        let name = new.name.clone().unwrap_or_else(|| pack.name.clone());
        let name = name.trim();
        if name.is_empty() || name.chars().count() > 200 || name.chars().any(char::is_control) {
            return Err(ControlError::BadRequest(
                "a name has 1 to 200 characters and no control characters".to_owned(),
            ));
        }
        let plan = given_steps_do_not_wait(plan, &new.inputs);
        let workflow = Workflow {
            progress: Progress::of(plan),
            inputs: new.inputs.clone(),
            threads: new.threads,
            maxwarn: new.maxwarn.clone(),
        };
        let standing = name_of(workflow.progress.standing());
        let id = self.store.add_workflow(&pack.id, name, standing, &written(&workflow)?)?;
        self.advance(id)?;
        Ok(id)
    }

    /// Looks at every step that is running, and starts whatever may start now.
    ///
    /// Call it when a job ends, and on a tick: it is written so that calling it when
    /// nothing has changed does nothing.
    ///
    /// # Errors
    /// `NotFound` when there is no such workflow, and those of the store.
    pub fn advance(&self, id: i64) -> ControlResult<Workflow> {
        let stored = self.store.workflow(id)?;
        let mut workflow = read(&stored)?;
        if stored.standing != "running" {
            return Ok(workflow);
        }
        let mut changed = self.look_at_what_is_running(&mut workflow)?;
        changed |= self.start_what_is_ready(id, &mut workflow)?;
        if changed {
            let standing = name_of(workflow.progress.standing());
            self.store.set_workflow(id, standing, &written(&workflow)?)?;
        }
        Ok(workflow)
    }

    /// Moves every unfinished workflow along. This is what a server calls on a tick, and
    /// what it calls once at startup to take up what an earlier server left running.
    ///
    /// # Errors
    /// Those of the store. An error on one workflow does not stop the others.
    pub fn advance_all(&self) -> ControlResult<usize> {
        let unfinished = self.store.unfinished_workflows()?;
        let mut moved = 0;
        for stored in unfinished {
            if self.advance(stored.id).is_ok() {
                moved += 1;
            }
        }
        Ok(moved)
    }

    /// A workflow as a client reads it.
    ///
    /// # Errors
    /// `NotFound`, and those of the store.
    pub fn detail(&self, id: i64) -> ControlResult<WorkflowDetail> {
        let stored = self.store.workflow(id)?;
        let workflow = read(&stored)?;
        Ok(detail_of(&stored, &workflow))
    }

    /// Every workflow, the newest first.
    ///
    /// # Errors
    /// Those of the store.
    pub fn summaries(&self) -> ControlResult<Vec<WorkflowSummary>> {
        let mut out = Vec::new();
        for stored in self.store.workflows()? {
            let workflow = read(&stored)?;
            out.push(summary_of(&stored, &workflow.progress));
        }
        Ok(out)
    }

    /// The workflow a job belongs to, when it belongs to one: the row, what it carries,
    /// and which step of the plan the job ran.
    ///
    /// Every workflow is looked at, because a job carries no mark of its own: the link
    /// lives in the workflow, where it can be written down once and read back after a
    /// restart.
    #[must_use]
    pub fn workflow_of_job(&self, job: i64) -> Option<(StoredWorkflow, Workflow, String)> {
        let stored = self.store.workflows().ok()?;
        for row in stored {
            let Ok(workflow) = read(&row) else { continue };
            let step = workflow.progress.plan.steps.iter().find(|step| {
                matches!(
                    workflow.progress.state(&step.id),
                    Some(
                        State::Running { job: j }
                            | State::Done { job: Some(j) }
                            | State::Failed { job: Some(j), .. }
                    ) if *j == job
                )
            });
            if let Some(step) = step {
                let id = step.id.clone();
                return Some((row, workflow, id));
            }
        }
        None
    }

    /// Asks each running step's job how it ended, and writes that down.
    fn look_at_what_is_running(&self, workflow: &mut Workflow) -> ControlResult<bool> {
        let running: Vec<(String, i64)> = workflow
            .progress
            .steps
            .iter()
            .filter_map(|(id, state)| match state {
                State::Running { job } => Some((id.clone(), *job)),
                _ => None,
            })
            .collect();
        let mut changed = false;
        for (step, job) in running {
            let Ok(found) = self.store.job(job) else {
                // The job is gone from the store, which should not happen; the step is
                // not left running for ever on the strength of it.
                let why = format!("job {job} is no longer in the store");
                let _ = workflow.progress.failed(&step, why);
                changed = true;
                continue;
            };
            match found.state {
                JobState::Queued | JobState::Running => {}
                JobState::Finished => {
                    let _ = workflow.progress.finished(&step);
                    changed = true;
                }
                JobState::Failed | JobState::Cancelled | JobState::Interrupted => {
                    let why = found
                        .error
                        .clone()
                        .unwrap_or_else(|| format!("job {job} {}", found.state.name()));
                    let _ = workflow.progress.failed(&step, why);
                    changed = true;
                }
            }
        }
        Ok(changed)
    }

    /// Submits what may start now, and skips what this build will not run.
    fn start_what_is_ready(&self, id: i64, workflow: &mut Workflow) -> ControlResult<bool> {
        let mut changed = false;
        loop {
            let ready: Vec<Planned> = workflow.progress.ready().into_iter().cloned().collect();
            if ready.is_empty() {
                return Ok(changed);
            }
            let mut moved_this_time = false;
            for step in ready {
                changed = true;
                moved_this_time = true;
                match self.start_one(id, workflow, &step) {
                    Ok(job) => {
                        let _ = workflow.progress.started(&step.id, job);
                    }
                    Err(why) => {
                        let _ = workflow.progress.skipped(&step.id, why);
                    }
                }
            }
            if !moved_this_time {
                return Ok(changed);
            }
        }
    }

    /// Submits one step, or says why it will not be submitted.
    fn start_one(&self, id: i64, workflow: &Workflow, step: &Planned) -> Result<i64, String> {
        if step.kind != StepKind::Run {
            return Err(format!(
                "this build runs only the steps that are a run; `{}` is a {}",
                step.id,
                kind_name(step.kind)
            ));
        }
        let Some(tpr) = workflow.inputs.get(&step.id) else {
            return Err(format!(
                "No run input file was given for `{}`, and the control plane makes none: \
                 prepare one with `gmx grompp` and give it to this step.",
                step.id
            ));
        };
        let new = NewJob {
            name: format!("workflow {id} · {}", step.label),
            tpr: tpr.clone(),
            threads: workflow.threads,
            nsteps: step.options.get("nsteps").and_then(|n| n.trim().parse::<i64>().ok()),
        };
        self.runner.submit(&new).map(|job| job.id).map_err(|e| e.to_string())
    }

    /// Refuses a file that is not in the store, or that is named for a step the plan has
    /// not got, before anything is written down.
    fn check_inputs(&self, plan: &Plan, new: &NewWorkflow) -> ControlResult<()> {
        for (step, hash) in &new.inputs {
            if !plan.steps.iter().any(|s| &s.id == step) {
                return Err(ControlError::BadRequest(format!("this plan has no step `{step}`")));
            }
            self.store.artefact(hash)?;
        }
        Ok(())
    }
}

/// A step a run input file was given for does not wait for the steps that would have made
/// one.
///
/// This is the usual way a workflow is run here: the preparation was done elsewhere —
/// the control plane does not run `gmx grompp` — and what is handed over is the run input
/// file. Pretending
/// that such a step still waits for a preparation that will never happen would skip the
/// very steps the person asked for. The reason is written into the step, so that the plan
/// on screen says why it does not wait.
fn given_steps_do_not_wait(
    mut plan: Plan,
    inputs: &std::collections::BTreeMap<String, String>,
) -> Plan {
    for step in &mut plan.steps {
        if !inputs.contains_key(&step.id) || step.after.is_empty() {
            continue;
        }
        let waited = step.after.join(", ");
        let said =
            format!("A run input file was given for this step, so it does not wait for {waited}.");
        step.note = Some(match step.note.take() {
            Some(note) => format!("{note} {said}"),
            None => said,
        });
        step.after.clear();
    }
    plan
}

/// Refuses raising `-maxwarn` without a reason a person typed.
///
/// §7.3 of the specification: there is no way to raise it silently, in any client. The
/// server is where that is made true, because a client can always be rewritten.
fn check_maxwarn(over: Option<&MaxwarnOverride>) -> ControlResult<()> {
    let Some(over) = over else { return Ok(()) };
    if over.count == 0 {
        return Ok(());
    }
    let said = over.justification.trim();
    if said.chars().count() < 20 {
        return Err(ControlError::BadRequest(
            "raising -maxwarn takes a written reason of at least 20 characters, which is \
             kept with the run"
                .to_owned(),
        ));
    }
    if over.count > 10 {
        return Err(ControlError::BadRequest(
            "-maxwarn above 10 is refused: at that point the warnings are the result".to_owned(),
        ));
    }
    Ok(())
}

/// The workflow in a row, read back.
fn read(stored: &StoredWorkflow) -> ControlResult<Workflow> {
    serde_json::from_str(&stored.body).map_err(|e| {
        ControlError::Internal(format!("workflow {} cannot be read back: {e}", stored.id))
    })
}

/// The workflow as it is written down.
fn written(workflow: &Workflow) -> ControlResult<String> {
    serde_json::to_string(workflow)
        .map_err(|e| ControlError::Internal(format!("cannot write JSON: {e}")))
}

/// What a standing is called where it is stored and shown.
fn name_of(standing: Standing) -> &'static str {
    match standing {
        Standing::Running => "running",
        Standing::Finished => "finished",
        Standing::Stopped => "stopped",
    }
}

/// What a kind of step is called.
fn kind_name(kind: StepKind) -> &'static str {
    match kind {
        StepKind::Build => "build",
        StepKind::Prepare => "prepare",
        StepKind::Run => "run",
        StepKind::Analyse => "analyse",
        StepKind::Report => "report",
        StepKind::Manual => "manual",
    }
}

/// The summary of a stored workflow.
fn summary_of(stored: &StoredWorkflow, progress: &Progress) -> WorkflowSummary {
    let (done, total) = progress.counted();
    WorkflowSummary {
        id: stored.id,
        pack: stored.pack.clone(),
        name: stored.name.clone(),
        standing: stored.standing.clone(),
        created: stored.created,
        ended: stored.ended,
        done: u32::try_from(done).unwrap_or(u32::MAX),
        total: u32::try_from(total).unwrap_or(u32::MAX),
    }
}

/// A stored workflow with its steps, as a client reads it.
fn detail_of(stored: &StoredWorkflow, workflow: &Workflow) -> WorkflowDetail {
    let plan = &workflow.progress.plan;
    let steps = plan
        .steps
        .iter()
        .map(|step| {
            let (state, job, why) = match workflow.progress.state(&step.id) {
                Some(State::Waiting) | None => ("waiting", None, None),
                Some(State::Running { job }) => ("running", Some(*job), None),
                Some(State::Done { job }) => ("done", *job, None),
                Some(State::Failed { job, why }) => ("failed", *job, Some(why.clone())),
                Some(State::Skipped { why }) => ("skipped", None, Some(why.clone())),
            };
            WorkflowStep {
                id: step.id.clone(),
                label: step.label.clone(),
                note: step.note.clone(),
                kind: kind_name(step.kind).to_owned(),
                after: step.after.clone(),
                state: state.to_owned(),
                job,
                why,
                options: step.options.clone(),
            }
        })
        .collect();
    WorkflowDetail {
        workflow: summary_of(stored, &workflow.progress),
        answers: plan.answers.clone(),
        caveats: plan.caveats.clone(),
        missing: plan.missing.clone(),
        steps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raising_maxwarn_without_a_reason_is_refused() {
        let over = MaxwarnOverride { count: 1, justification: String::new(), who: None };
        let error = check_maxwarn(Some(&over)).expect_err("no reason");
        assert!(matches!(error, ControlError::BadRequest(_)), "{error}");
    }

    #[test]
    fn a_reason_too_short_to_be_one_is_refused() {
        let over = MaxwarnOverride { count: 1, justification: "ok".to_owned(), who: None };
        assert!(check_maxwarn(Some(&over)).is_err());
    }

    #[test]
    fn a_written_reason_is_accepted_and_nothing_is_asked_when_it_is_not_raised() {
        let over = MaxwarnOverride {
            count: 2,
            justification: "The box is deliberately small; the warning is about that.".to_owned(),
            who: Some("RAM".to_owned()),
        };
        assert!(check_maxwarn(Some(&over)).is_ok());
        // Zero needs no reason, because zero is the default and raises nothing.
        let none = MaxwarnOverride { count: 0, justification: String::new(), who: None };
        assert!(check_maxwarn(Some(&none)).is_ok());
        assert!(check_maxwarn(None).is_ok());
    }

    #[test]
    fn maxwarn_has_a_ceiling_whatever_the_reason() {
        let over = MaxwarnOverride {
            count: 50,
            justification: "I would like every warning to be allowed, please.".to_owned(),
            who: None,
        };
        assert!(check_maxwarn(Some(&over)).is_err());
    }

    fn a_plan_of_two_steps() -> Plan {
        use gmx_workflows::plan::Answers;
        let step = |id: &str, after: &[&str]| Planned {
            id: id.to_owned(),
            step: id.to_owned(),
            label: id.to_owned(),
            kind: StepKind::Run,
            after: after.iter().map(|a| (*a).to_owned()).collect(),
            note: None,
            options: std::collections::BTreeMap::new(),
            needs: Vec::new(),
            blocked: None,
        };
        Plan {
            pack: "T1".to_owned(),
            name: "test".to_owned(),
            answers: Answers::new(),
            steps: vec![step("prepare", &[]), step("run", &["prepare"])],
            missing: Vec::new(),
            caveats: Vec::new(),
        }
    }

    #[test]
    fn a_step_a_file_was_given_for_no_longer_waits_and_says_why() {
        let inputs = [("run".to_owned(), "a".repeat(64))].into_iter().collect();
        let plan = given_steps_do_not_wait(a_plan_of_two_steps(), &inputs);
        let run = plan.steps.iter().find(|s| s.id == "run").expect("the run");
        assert!(run.after.is_empty());
        let note = run.note.as_deref().unwrap_or_default();
        assert!(note.contains("does not wait for prepare"), "{note}");
        // The step nobody gave a file for is left exactly as the plan had it.
        let prepare = plan.steps.iter().find(|s| s.id == "prepare").expect("the preparation");
        assert_eq!(prepare.note, None);
    }

    #[test]
    fn a_plan_nobody_gave_files_for_is_not_rewritten() {
        let plan = given_steps_do_not_wait(a_plan_of_two_steps(), &Default::default());
        assert_eq!(plan, a_plan_of_two_steps());
    }

    #[test]
    fn a_standing_is_named_the_same_way_everywhere() {
        assert_eq!(name_of(Standing::Running), "running");
        assert_eq!(name_of(Standing::Finished), "finished");
        assert_eq!(name_of(Standing::Stopped), "stopped");
    }
}
