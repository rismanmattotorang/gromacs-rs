// SPDX-License-Identifier: LGPL-2.1-or-later
//! What has happened to a plan so far: which steps are waiting, which are running, which
//! are done, and which will never run because something they needed failed.
//!
//! The whole of it is plain data, so a workflow that is interrupted — the program ends,
//! the machine is restarted — is resumed by reading it back and asking again which steps
//! are ready. Nothing of the state lives in a running task.
//!
//! This module decides *what may run next*; it does not run anything. Who submits a step,
//! and to what, is the caller's business, which is why a workflow can be driven by the
//! control plane, by a test, or by a person doing the steps by hand.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::plan::{Plan, Planned};

/// Where one step of a plan stands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "lowercase")]
pub enum State {
    /// Not started: either something it waits for is not done, or nothing has picked it
    /// up yet.
    Waiting,
    /// Submitted, and running now.
    Running {
        /// The job that is running it.
        job: i64,
    },
    /// Finished, and what it left behind.
    Done {
        /// The job that ran it, when a job ran it.
        job: Option<i64>,
    },
    /// Tried and failed.
    Failed {
        /// The job that failed, when a job ran it.
        job: Option<i64>,
        /// What went wrong, in the words of whoever found out.
        why: String,
    },
    /// Never tried, and never will be in this run.
    Skipped {
        /// Why not: this build cannot run it, or a step it needed failed.
        why: String,
    },
}

impl State {
    /// Whether the step is finished, one way or another.
    #[must_use]
    pub fn settled(&self) -> bool {
        matches!(self, Self::Done { .. } | Self::Failed { .. } | Self::Skipped { .. })
    }
}

/// Where the whole workflow stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Standing {
    /// Steps are running, or are waiting to.
    Running,
    /// Every step that could run has run, and none failed.
    Finished,
    /// Nothing more will run, and at least one step failed.
    Stopped,
}

/// What has happened to a plan so far.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Progress {
    /// The plan this follows. It is kept whole: a workflow read back a year later says
    /// what it was going to do, not only what it did.
    pub plan: Plan,
    /// Where each step of the plan stands, by its id.
    pub steps: BTreeMap<String, State>,
}

impl Progress {
    /// A plan that nothing has been done to yet.
    ///
    /// A step this build cannot run starts out skipped, with the reason the planner gave,
    /// and so do the steps that wait for it: this is said once, at the start, rather than
    /// discovered one step at a time while a person watches.
    #[must_use]
    pub fn of(plan: Plan) -> Self {
        let mut steps = BTreeMap::new();
        for step in &plan.steps {
            let state = match &step.blocked {
                Some(why) => State::Skipped { why: why.clone() },
                None => State::Waiting,
            };
            steps.insert(step.id.clone(), state);
        }
        let mut progress = Self { plan, steps };
        progress.carry_the_skipping_forward();
        progress
    }

    /// The steps that may be started now: waiting, and everything they wait for is done.
    #[must_use]
    pub fn ready(&self) -> Vec<&Planned> {
        self.plan
            .steps
            .iter()
            .filter(|step| matches!(self.steps.get(&step.id), Some(State::Waiting)))
            .filter(|step| {
                step.after
                    .iter()
                    .all(|before| matches!(self.steps.get(before), Some(State::Done { .. })))
            })
            .collect()
    }

    /// Where a step stands, or `None` when the plan has no such step.
    #[must_use]
    pub fn state(&self, id: &str) -> Option<&State> {
        self.steps.get(id)
    }

    /// Says that `id` is now running as job `job`.
    ///
    /// # Errors
    /// When there is no such step, or it is not waiting. Starting a step twice is a
    /// mistake worth hearing about: it would run the same work again under a new job and
    /// leave the first one unaccounted for.
    pub fn started(&mut self, id: &str, job: i64) -> Result<(), String> {
        match self.steps.get(id) {
            None => Err(format!("this plan has no step `{id}`")),
            Some(State::Waiting) => {
                self.steps.insert(id.to_owned(), State::Running { job });
                Ok(())
            }
            Some(other) => Err(format!("step `{id}` is not waiting; it is {}", name_of(other))),
        }
    }

    /// Says that `id` has finished.
    ///
    /// # Errors
    /// When there is no such step.
    pub fn finished(&mut self, id: &str) -> Result<(), String> {
        let job = match self.steps.get(id) {
            None => return Err(format!("this plan has no step `{id}`")),
            Some(State::Running { job }) => Some(*job),
            Some(_) => None,
        };
        self.steps.insert(id.to_owned(), State::Done { job });
        Ok(())
    }

    /// Says that `id` failed, and that the steps waiting for it will not run.
    ///
    /// # Errors
    /// When there is no such step.
    pub fn failed(&mut self, id: &str, why: impl Into<String>) -> Result<(), String> {
        let job = match self.steps.get(id) {
            None => return Err(format!("this plan has no step `{id}`")),
            Some(State::Running { job }) => Some(*job),
            Some(_) => None,
        };
        self.steps.insert(id.to_owned(), State::Failed { job, why: why.into() });
        self.carry_the_skipping_forward();
        Ok(())
    }

    /// Says that `id` will not be run, and why, and that the steps waiting for it will
    /// not run either.
    ///
    /// This is for what is discovered when the step comes up rather than when the plan is
    /// made: no file was given for it, or whoever drives the workflow will not do it.
    ///
    /// # Errors
    /// When there is no such step, or it has already run.
    pub fn skipped(&mut self, id: &str, why: impl Into<String>) -> Result<(), String> {
        match self.steps.get(id) {
            None => return Err(format!("this plan has no step `{id}`")),
            Some(State::Running { .. } | State::Done { .. }) => {
                return Err(format!("step `{id}` has already run"));
            }
            Some(_) => {}
        }
        self.steps.insert(id.to_owned(), State::Skipped { why: why.into() });
        self.carry_the_skipping_forward();
        Ok(())
    }

    /// Where the whole thing stands.
    #[must_use]
    pub fn standing(&self) -> Standing {
        let settled = self.steps.values().all(State::settled);
        if !settled {
            return Standing::Running;
        }
        let failed = self.steps.values().any(|s| matches!(s, State::Failed { .. }));
        if failed { Standing::Stopped } else { Standing::Finished }
    }

    /// How many steps are done, and how many the plan has.
    #[must_use]
    pub fn counted(&self) -> (usize, usize) {
        let done = self.steps.values().filter(|s| matches!(s, State::Done { .. })).count();
        (done, self.plan.steps.len())
    }

    /// The jobs this workflow has made, in the order of the plan.
    #[must_use]
    pub fn jobs(&self) -> Vec<i64> {
        self.plan
            .steps
            .iter()
            .filter_map(|step| match self.steps.get(&step.id) {
                Some(State::Running { job } | State::Done { job: Some(job) }) => Some(*job),
                Some(State::Failed { job: Some(job), .. }) => Some(*job),
                _ => None,
            })
            .collect()
    }

    /// The step a job belongs to, when one does.
    #[must_use]
    pub fn step_of_job(&self, job: i64) -> Option<&str> {
        self.steps
            .iter()
            .find(|(_, state)| matches!(state, State::Running { job: j } if *j == job))
            .map(|(id, _)| id.as_str())
    }

    /// Marks as skipped every waiting step that can no longer be reached, and keeps doing
    /// so until nothing changes: a step after a skipped step is itself unreachable.
    fn carry_the_skipping_forward(&mut self) {
        loop {
            let mut changed = false;
            let ids: Vec<(String, Vec<String>)> =
                self.plan.steps.iter().map(|s| (s.id.clone(), s.after.clone())).collect();
            for (id, after) in ids {
                if !matches!(self.steps.get(&id), Some(State::Waiting)) {
                    continue;
                }
                let lost = after.iter().find(|before| {
                    matches!(
                        self.steps.get(*before),
                        Some(State::Failed { .. } | State::Skipped { .. })
                    )
                });
                if let Some(before) = lost {
                    let why = format!("the step it waits for, `{before}`, will not finish");
                    self.steps.insert(id, State::Skipped { why });
                    changed = true;
                }
            }
            if !changed {
                return;
            }
        }
    }
}

/// What a state is called when a message has to name it.
fn name_of(state: &State) -> &'static str {
    match state {
        State::Waiting => "waiting",
        State::Running { .. } => "running",
        State::Done { .. } => "done",
        State::Failed { .. } => "failed",
        State::Skipped { .. } => "skipped",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::StepKind;
    use crate::plan::{Answers, Plan};

    fn step(id: &str, after: &[&str], blocked: Option<&str>) -> Planned {
        Planned {
            id: id.to_owned(),
            step: id.to_owned(),
            label: id.to_owned(),
            kind: StepKind::Run,
            after: after.iter().map(|a| (*a).to_owned()).collect(),
            note: None,
            options: BTreeMap::new(),
            needs: Vec::new(),
            blocked: blocked.map(ToOwned::to_owned),
        }
    }

    fn plan(steps: Vec<Planned>) -> Plan {
        Plan {
            pack: "test".to_owned(),
            name: "test".to_owned(),
            answers: Answers::new(),
            steps,
            missing: Vec::new(),
            caveats: Vec::new(),
        }
    }

    fn chain() -> Progress {
        Progress::of(plan(vec![
            step("one", &[], None),
            step("two", &["one"], None),
            step("three", &["two"], None),
        ]))
    }

    #[test]
    fn only_the_first_step_of_a_chain_may_start() {
        let progress = chain();
        assert_eq!(progress.ready().iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["one"]);
        assert_eq!(progress.standing(), Standing::Running);
        assert_eq!(progress.counted(), (0, 3));
    }

    #[test]
    fn a_step_is_ready_once_everything_it_waits_for_is_done() {
        let mut progress = Progress::of(plan(vec![
            step("a", &[], None),
            step("b", &[], None),
            step("both", &["a", "b"], None),
        ]));
        assert_eq!(progress.ready().len(), 2);
        progress.started("a", 1).unwrap();
        progress.finished("a").unwrap();
        assert_eq!(progress.ready().iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["b"]);
        progress.started("b", 2).unwrap();
        progress.finished("b").unwrap();
        assert_eq!(progress.ready().iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["both"]);
    }

    #[test]
    fn a_step_cannot_be_started_twice() {
        let mut progress = chain();
        progress.started("one", 7).unwrap();
        let again = progress.started("one", 8);
        assert_eq!(again, Err("step `one` is not waiting; it is running".to_owned()));
        assert_eq!(progress.state("one"), Some(&State::Running { job: 7 }));
    }

    #[test]
    fn a_step_that_is_not_in_the_plan_is_refused_rather_than_invented() {
        let mut progress = chain();
        assert!(progress.started("nowhere", 1).is_err());
        assert!(progress.finished("nowhere").is_err());
        assert!(progress.failed("nowhere", "x").is_err());
    }

    #[test]
    fn a_failed_step_takes_everything_that_waited_for_it_with_it() {
        let mut progress = chain();
        progress.started("one", 1).unwrap();
        progress.failed("one", "the run ended at step 20").unwrap();
        assert_eq!(
            progress.state("one"),
            Some(&State::Failed { job: Some(1), why: "the run ended at step 20".to_owned() })
        );
        // Not only the step after it, but the step after that one too.
        for id in ["two", "three"] {
            let State::Skipped { why } = progress.state(id).unwrap() else {
                panic!("{id} should have been skipped");
            };
            assert!(why.contains("waits for"), "{why}");
        }
        assert!(progress.ready().is_empty());
        assert_eq!(progress.standing(), Standing::Stopped);
    }

    #[test]
    fn a_step_this_build_cannot_run_is_skipped_from_the_start_and_so_is_what_follows_it() {
        let progress = Progress::of(plan(vec![
            step("prepare", &[], Some("the control plane does not make run input files")),
            step("run", &["prepare"], None),
        ]));
        assert!(matches!(progress.state("prepare"), Some(State::Skipped { .. })));
        assert!(matches!(progress.state("run"), Some(State::Skipped { .. })));
        assert!(progress.ready().is_empty());
        // Nothing failed; there was simply nothing this build could do.
        assert_eq!(progress.standing(), Standing::Finished);
    }

    #[test]
    fn a_whole_plan_that_runs_through_ends_finished() {
        let mut progress = chain();
        for (id, job) in [("one", 1), ("two", 2), ("three", 3)] {
            progress.started(id, job).unwrap();
            progress.finished(id).unwrap();
        }
        assert_eq!(progress.standing(), Standing::Finished);
        assert_eq!(progress.counted(), (3, 3));
        assert_eq!(progress.jobs(), [1, 2, 3]);
    }

    #[test]
    fn a_workflow_is_taken_up_again_from_what_was_written_down() {
        let mut progress = chain();
        progress.started("one", 1).unwrap();
        progress.finished("one").unwrap();
        progress.started("two", 2).unwrap();

        let written = serde_json::to_string(&progress).unwrap();
        let read: Progress = serde_json::from_str(&written).unwrap();
        assert_eq!(read, progress);
        // The step that was running when everything stopped is still named by its job, so
        // whoever takes it up again can ask that job how it ended.
        assert_eq!(read.state("two"), Some(&State::Running { job: 2 }));
        assert_eq!(read.step_of_job(2), Some("two"));
        assert!(read.ready().is_empty());

        let mut read = read;
        read.finished("two").unwrap();
        assert_eq!(read.ready().iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["three"]);
    }

    #[test]
    fn a_step_that_is_skipped_when_it_comes_up_takes_what_follows_with_it() {
        let mut progress = chain();
        progress.skipped("one", "no run input file was given for it").unwrap();
        assert!(matches!(progress.state("two"), Some(State::Skipped { .. })));
        // Nothing failed, so the workflow ends having done what it could.
        assert_eq!(progress.standing(), Standing::Finished);
    }

    #[test]
    fn a_step_that_has_run_cannot_be_skipped_afterwards() {
        let mut progress = chain();
        progress.started("one", 1).unwrap();
        progress.finished("one").unwrap();
        assert_eq!(
            progress.skipped("one", "too late"),
            Err("step `one` has already run".to_owned())
        );
    }

    #[test]
    fn a_job_is_traced_back_to_its_step_only_while_it_runs() {
        let mut progress = chain();
        progress.started("one", 42).unwrap();
        assert_eq!(progress.step_of_job(42), Some("one"));
        progress.finished("one").unwrap();
        assert_eq!(progress.step_of_job(42), None);
        assert_eq!(progress.jobs(), [42]);
    }
}
