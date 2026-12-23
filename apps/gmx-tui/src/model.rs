// SPDX-License-Identifier: LGPL-2.1-or-later
//! What the console knows, and what keys and news do to it.

use std::collections::VecDeque;

use gmx_control::api::{Event, Job, JobState, System};

/// Values kept for each curve; about the width of a wide terminal in half blocks.
const HISTORY: usize = 400;
/// Lines of the log that are kept.
const LOG_LINES: usize = 1000;

/// The curves with the terms of the energy file that they show.
pub const CURVES: [&str; 5] = ["Potential", "Conserved En.", "Temperature", "Pressure", "Density"];

/// A key that means something.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    /// Previous job.
    Up,
    /// Next job.
    Down,
    /// Stop the job.
    Cancel,
    /// Write a checkpoint.
    Checkpoint,
    /// Branch from the last checkpoint.
    Fork,
    /// Yes, to a question.
    Yes,
    /// End the console.
    Quit,
    /// Any other key.
    Other,
}

/// What the program has to do after a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// End.
    Quit,
    /// Follow the events of this job from now on.
    Follow(i64),
    /// Ask the server to stop it.
    Cancel(i64),
    /// Ask for a checkpoint.
    Checkpoint(i64),
    /// Ask for a new job from the last checkpoint.
    Fork(i64),
}

/// A curve: its name, unit and last values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Curve {
    /// Name of the term.
    pub name: String,
    /// Its unit.
    pub unit: String,
    /// The values, the newest last.
    pub values: VecDeque<f64>,
    /// Their steps.
    pub steps: VecDeque<i64>,
}

/// Everything that is shown.
#[derive(Debug, Default)]
pub struct Model {
    /// The machine of the server.
    pub system: Option<System>,
    /// The jobs, the newest first.
    pub jobs: Vec<Job>,
    /// The job whose details are shown.
    pub selected: Option<i64>,
    /// The last step and its time (ps) of that job.
    pub progress: Option<(i64, f64)>,
    /// Its speed (ns/day).
    pub speed: Option<f64>,
    /// Its curves.
    pub curves: Vec<Curve>,
    /// The end of its log.
    pub log: VecDeque<String>,
    /// The last answer or error.
    pub message: String,
    /// The job that is stopped after a yes.
    pub asking: Option<i64>,
}

impl Model {
    /// The job whose details are shown.
    #[must_use]
    pub fn job(&self) -> Option<&Job> {
        self.selected.and_then(|id| self.jobs.iter().find(|j| j.id == id))
    }

    /// Part of the steps that are done, if the run has an end.
    #[must_use]
    pub fn part_done(&self) -> Option<f64> {
        let job = self.job().filter(|j| j.nsteps > 0)?;
        let (step, _) = self.progress?;
        Some((step as f64 / job.nsteps as f64).clamp(0.0, 1.0))
    }

    /// Takes a new list of jobs. The first job is chosen if none was.
    pub fn set_jobs(&mut self, jobs: Vec<Job>) -> Option<Action> {
        self.jobs = jobs;
        if self.job().is_none() {
            return self.jobs.first().map(|j| j.id).map(|id| self.select(id));
        }
        None
    }

    fn select(&mut self, id: i64) -> Action {
        self.selected = Some(id);
        (self.progress, self.speed) = (None, None);
        self.curves.clear();
        self.log.clear();
        Action::Follow(id)
    }

    /// Takes an event of job `id`; one of a job that is no longer shown is left out.
    pub fn event(&mut self, id: i64, event: Event) {
        if self.selected != Some(id) {
            return;
        }
        match event {
            Event::State { state } => {
                if let Some(job) = self.jobs.iter_mut().find(|j| j.id == id) {
                    job.state = state;
                }
            }
            Event::Energies { step, time, terms, ns_per_day } => {
                self.progress = Some((step, time));
                self.speed = ns_per_day.or(self.speed);
                for term in terms.iter().filter(|t| CURVES.contains(&t.name.as_str())) {
                    // A value that is no number leaves a gap in the numbers, not in the picture.
                    let Some(value) = term.value else { continue };
                    let at = self.curves.iter().position(|c| c.name == term.name);
                    let at = at.unwrap_or_else(|| {
                        self.curves.push(Curve {
                            name: term.name.clone(),
                            unit: term.unit.clone(),
                            values: VecDeque::new(),
                            steps: VecDeque::new(),
                        });
                        self.curves.len() - 1
                    });
                    push(&mut self.curves[at].values, value, HISTORY);
                    push(&mut self.curves[at].steps, step, HISTORY);
                }
            }
            Event::Cut { step, time } => {
                self.progress = step.zip(time);
                for curve in &mut self.curves {
                    while curve.steps.back().is_some_and(|&s| Some(s) > step) {
                        curve.steps.pop_back();
                        curve.values.pop_back();
                    }
                }
                self.curves.retain(|c| !c.values.is_empty());
            }
            Event::Problem { error } => self.message = error,
            Event::Log { text, again } => {
                if again {
                    self.log.clear();
                }
                for line in text.lines() {
                    push(&mut self.log, line.replace('\t', "    "), LOG_LINES);
                }
            }
        }
    }

    /// What a key does.
    pub fn key(&mut self, key: Key) -> Option<Action> {
        if let Some(id) = self.asking.take() {
            self.message.clear();
            return (key == Key::Yes).then_some(Action::Cancel(id));
        }
        let at = self.jobs.iter().position(|j| Some(j.id) == self.selected);
        let other = |by: isize| at?.checked_add_signed(by).and_then(|i| self.jobs.get(i));
        match key {
            Key::Quit => Some(Action::Quit),
            Key::Up => other(-1).map(|j| j.id).map(|id| self.select(id)),
            Key::Down => other(1).map(|j| j.id).map(|id| self.select(id)),
            Key::Cancel => {
                let job = self.job()?;
                let (id, state) = (job.id, job.state);
                if state.is_final() {
                    self.message = format!("job {id} has ended already");
                } else {
                    self.message = format!("stop job {id}? y/n");
                    self.asking = Some(id);
                }
                None
            }
            Key::Checkpoint => {
                let job = self.job()?;
                if job.state == JobState::Running {
                    return Some(Action::Checkpoint(job.id));
                }
                self.message = format!("job {} does not run", job.id);
                None
            }
            Key::Fork => self.job().map(|j| Action::Fork(j.id)),
            Key::Yes | Key::Other => None,
        }
    }
}

fn push<T>(to: &mut VecDeque<T>, value: T, most: usize) {
    if to.len() == most {
        to.pop_front();
    }
    to.push_back(value);
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmx_control::api::Term;

    pub(crate) fn job(id: i64, state: JobState) -> Job {
        Job {
            id,
            name: format!("run {id}"),
            state,
            tpr: String::new(),
            engine: String::new(),
            threads: None,
            atoms: 648,
            nsteps: 200,
            timestep: "0.002".to_owned(),
            parent: None,
            created: 0,
            started: None,
            ended: None,
            error: None,
            outputs: Vec::new(),
        }
    }

    fn energies(step: i64, value: Option<f64>) -> Event {
        let term = |name: &str| Term { name: name.to_owned(), unit: "K".to_owned(), value };
        let terms = vec![term("Bond"), term("Temperature")];
        Event::Energies { step, time: 0.002 * step as f64, terms, ns_per_day: Some(7.0) }
    }

    #[test]
    fn choosing_a_job() {
        let mut m = Model::default();
        assert_eq!(m.key(Key::Down), None);
        assert_eq!(m.set_jobs(Vec::new()), None);
        let jobs = vec![job(3, JobState::Queued), job(2, JobState::Running)];
        assert_eq!(m.set_jobs(jobs.clone()), Some(Action::Follow(3)));
        assert_eq!(m.set_jobs(jobs), None);
        assert_eq!(m.key(Key::Up), None);
        assert_eq!(m.key(Key::Down), Some(Action::Follow(2)));
        assert_eq!(m.key(Key::Down), None);
        // A job that came does not change the choice, one that went does.
        let jobs = vec![job(4, JobState::Queued), job(2, JobState::Running)];
        assert_eq!(m.set_jobs(jobs), None);
        assert_eq!(m.set_jobs(vec![job(4, JobState::Queued)]), Some(Action::Follow(4)));
    }

    #[test]
    fn events_of_the_chosen_job() {
        let mut m = Model::default();
        m.set_jobs(vec![job(2, JobState::Running), job(1, JobState::Finished)]);
        m.event(1, energies(10, Some(300.0)));
        assert_eq!((m.progress, m.curves.len()), (None, 0));
        for step in 0..=(HISTORY as i64) {
            m.event(2, energies(step, Some(step as f64)));
        }
        m.event(2, energies(50, None));
        assert_eq!(m.curves.len(), 1);
        // A run that goes on from a checkpoint takes back what came after it.
        let last = HISTORY as i64;
        m.event(2, Event::Cut { step: Some(last - 2), time: Some(1.5) });
        assert_eq!(m.progress, Some((last - 2, 1.5)));
        assert_eq!(m.curves[0].values.back(), Some(&((last - 2) as f64)));
        for step in [last - 1, last] {
            m.event(2, energies(step, Some(step as f64)));
        }
        m.event(2, energies(50, None));
        let curve = &m.curves[0];
        assert_eq!((curve.name.as_str(), curve.values.len()), ("Temperature", HISTORY));
        assert_eq!((curve.values.front(), curve.values.back()), (Some(&1.0), Some(&400.0)));
        assert_eq!((m.part_done(), m.speed), (Some(0.25), Some(7.0)));
        m.event(2, Event::Log { text: "a\n\tb\n".to_owned(), again: false });
        assert_eq!(m.log, ["a", "    b"]);
        m.event(2, Event::State { state: JobState::Finished });
        assert_eq!(m.job().map(|j| j.state), Some(JobState::Finished));
        // Another job starts with an empty picture.
        m.key(Key::Down);
        assert!(m.curves.is_empty() && m.log.is_empty() && m.speed.is_none());
    }

    #[test]
    fn stopping_needs_a_yes() {
        let mut m = Model::default();
        m.set_jobs(vec![job(2, JobState::Running), job(1, JobState::Finished)]);
        assert_eq!(m.key(Key::Cancel), None);
        assert_eq!(m.key(Key::Other), None);
        assert_eq!(m.key(Key::Yes), None);
        assert_eq!(m.key(Key::Cancel), None);
        // The list changes while the question is asked: the answer is about the same job.
        m.set_jobs(vec![job(3, JobState::Running), job(2, JobState::Running)]);
        assert_eq!(m.key(Key::Yes), Some(Action::Cancel(2)));
        assert_eq!(m.key(Key::Checkpoint), Some(Action::Checkpoint(2)));
        assert_eq!(m.key(Key::Fork), Some(Action::Fork(2)));
        m.set_jobs(vec![job(2, JobState::Finished)]);
        assert_eq!(m.key(Key::Cancel), None);
        assert_eq!(m.asking, None);
        assert_eq!(m.key(Key::Checkpoint), None);
        assert_eq!(m.key(Key::Quit), Some(Action::Quit));
    }
}
