// SPDX-License-Identifier: LGPL-2.1-or-later
//! Starts, stops and follows the processes of jobs.
//!
//! A run is stopped with SIGTERM, on which `gmx mdrun` writes a checkpoint. Going on from it
//! gives the same bits as a run that was never stopped, which is why a checkpoint on request is
//! a stop and a new start.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use gmx_io::cpt::Checkpoint;
use gmx_io::tpr;
use tokio::process::{Child, Command};
use tokio::sync::Notify;

use crate::api::{Fork, Job, JobState, NewJob, Output};
use crate::store::{Draft, Store, hash_file};
use crate::{ControlError, ControlResult, failed};

/// Why a run was asked to stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wanted {
    Cancel,
    Checkpoint,
}

#[derive(Debug, Clone, Copy)]
struct Running {
    pid: Option<i32>,
    wanted: Option<Wanted>,
}

/// A process of a job: one that this server started, or one of a server before it.
#[derive(Debug)]
enum Process {
    Child(Child),
    Adopted,
}

/// Runs the jobs of a store.
#[derive(Debug)]
pub struct Runner {
    store: Arc<Store>,
    gmx: PathBuf,
    engine: String,
    max_running: usize,
    /// Held while a process starts, so that a request finds either the old one or the new one.
    running: Mutex<HashMap<i64, Running>>,
    changed: Notify,
}

fn bad(m: impl Into<String>) -> ControlError {
    ControlError::BadRequest(m.into())
}

/// The names of the files of a job.
const INPUT: &str = "run.tpr";
const CHECKPOINT: &str = "run.cpt";
const LOG: &str = "run.log";
const MESSAGES: &str = "messages.txt";

impl Runner {
    /// Runs jobs with the program `gmx`, up to `max_running` at a time.
    ///
    /// # Errors
    /// If the program cannot be read.
    pub fn new(store: Arc<Store>, gmx: &Path, max_running: usize) -> ControlResult<Self> {
        let gmx = gmx.canonicalize().map_err(failed("find", gmx))?;
        let engine = hash_file(&gmx)?.hash;
        let max_running = max_running.max(1);
        Ok(Self {
            store,
            gmx,
            engine,
            max_running,
            running: Mutex::default(),
            changed: Notify::new(),
        })
    }

    /// Hash of the program.
    #[must_use]
    pub fn engine(&self) -> &str {
        &self.engine
    }

    /// Jobs that may run at the same time.
    #[must_use]
    pub const fn max_running(&self) -> usize {
        self.max_running
    }

    fn running(&self) -> MutexGuard<'_, HashMap<i64, Running>> {
        self.running.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Puts a job into the queue.
    ///
    /// # Errors
    /// `BadRequest` or `NotFound` for a request that cannot be run.
    pub fn submit(&self, new: &NewJob) -> ControlResult<Job> {
        let input = Input::read(&self.store.artefact(&new.tpr)?, new.nsteps)?;
        let draft = self.draft(&new.name, new.threads, &new.tpr, &input, None)?;
        let job = self.store.add(&draft, |dir| input.write(&dir.join(INPUT)))?;
        self.changed.notify_one();
        Ok(job)
    }

    fn draft(
        &self,
        name: &str,
        threads: Option<u32>,
        tpr: &str,
        input: &Input,
        parent: Option<i64>,
    ) -> ControlResult<Draft> {
        let name = name.trim();
        if name.is_empty() || name.chars().count() > 200 || name.chars().any(char::is_control) {
            return Err(bad("a name has 1 to 200 characters and no control characters"));
        }
        if threads.is_some_and(|n| n == 0 || n > 4096) {
            return Err(bad("the number of threads is 1 to 4096"));
        }
        Ok(Draft {
            name: name.to_owned(),
            tpr: tpr.to_owned(),
            engine: self.engine.clone(),
            threads,
            atoms: input.atoms,
            nsteps: input.last_step.unwrap_or(-1),
            timestep: input.timestep.clone(),
            parent,
        })
    }

    /// Makes a job that goes on from the last checkpoint of another. It starts with a copy of
    /// what the other wrote up to then.
    ///
    /// # Errors
    /// `Conflict` if there is no checkpoint yet.
    pub fn fork(&self, id: i64, fork: &Fork) -> ControlResult<Job> {
        let parent = self.store.job(id)?;
        let from = self.store.job_dir(id);
        // The checkpoint first: files may grow after it, but not lose what it knows of.
        let bytes = fs::read(from.join(CHECKPOINT)).map_err(|_| {
            ControlError::Conflict(format!("job {id} has not written a checkpoint yet"))
        })?;
        let checkpoint = Checkpoint::from_bytes(&bytes)
            .map_err(|e| ControlError::Internal(format!("the checkpoint of job {id}: {e}")))?;
        let input = Input::read(&from.join(INPUT), fork.nsteps)?;
        if input.last_step.is_some_and(|last| last <= checkpoint.header.step) {
            return Err(bad(format!(
                "the checkpoint is of step {}, so there is nothing left to do; ask for more steps",
                checkpoint.header.step
            )));
        }
        let name = fork.name.as_deref().unwrap_or(&parent.name);
        let threads = fork.threads.or(parent.threads);
        let draft = self.draft(name, threads, &parent.tpr, &input, Some(id))?;
        let job = self.store.add(&draft, |dir| {
            input.write(&dir.join(INPUT))?;
            let path = dir.join(CHECKPOINT);
            fs::write(&path, &bytes).map_err(failed("write", &path))?;
            for file in &checkpoint.output_files {
                let name = Path::new(&file.name).file_name().ok_or_else(|| {
                    ControlError::Internal(format!("the checkpoint of job {id} names no file"))
                })?;
                let (from, to) = (from.join(name), dir.join(name));
                fs::copy(&from, &to).map_err(failed("copy", &from))?;
            }
            Ok(())
        })?;
        self.changed.notify_one();
        Ok(job)
    }

    /// Ends a job; one that runs writes a checkpoint first.
    ///
    /// # Errors
    /// `Conflict` if it has ended.
    pub fn cancel(&self, id: i64) -> ControlResult<Job> {
        let mut running = self.running();
        if !self.store.cancel_queued(id)? {
            self.stop(&mut running, id, Wanted::Cancel)?;
        }
        self.store.job(id)
    }

    /// Lets a job that runs write a checkpoint now.
    ///
    /// # Errors
    /// `Conflict` if it does not run.
    pub fn checkpoint(&self, id: i64) -> ControlResult<Job> {
        self.stop(&mut self.running(), id, Wanted::Checkpoint)?;
        self.store.job(id)
    }

    fn stop(
        &self,
        running: &mut HashMap<i64, Running>,
        id: i64,
        wanted: Wanted,
    ) -> ControlResult<()> {
        let Some(entry) = running.get_mut(&id) else {
            let state = self.store.job(id)?.state.name();
            return Err(ControlError::Conflict(format!("job {id} does not run, it is {state}")));
        };
        // A second signal would end the program before it has written its checkpoint.
        if entry.wanted.is_none() {
            terminate(entry.pid)?;
        }
        if entry.wanted != Some(Wanted::Cancel) {
            entry.wanted = Some(wanted);
        }
        Ok(())
    }

    /// Starts jobs as there is room for them. Never returns.
    pub async fn schedule(self: Arc<Self>) {
        match self.store.running() {
            Ok(jobs) => {
                for (id, pid) in jobs {
                    self.running().insert(id, Running { pid, wanted: None });
                    tokio::spawn(Arc::clone(&self).follow(id, Process::Adopted));
                }
            }
            Err(e) => eprintln!("gmx-control: {e}"),
        }
        loop {
            if let Err(e) = self.start_queued() {
                eprintln!("gmx-control: {e}");
            }
            self.changed.notified().await;
        }
    }

    fn start_queued(self: &Arc<Self>) -> ControlResult<()> {
        loop {
            let mut running = self.running();
            if running.len() >= self.max_running {
                return Ok(());
            }
            let Some(job) = self.store.next_queued()? else { return Ok(()) };
            match self.start(&job, &mut running) {
                Ok(process) => {
                    tokio::spawn(Arc::clone(self).follow(job.id, process));
                }
                Err(e) => {
                    self.store.set_ended(job.id, JobState::Failed, Some(&e.to_string()), &[])?;
                }
            }
        }
    }

    fn start(&self, job: &Job, running: &mut HashMap<i64, Running>) -> ControlResult<Process> {
        let dir = self.store.job_dir(job.id);
        let messages = dir.join(MESSAGES);
        let messages = File::create(&messages).map_err(failed("write", &messages))?;
        let mut command = Command::new(&self.gmx);
        command
            .args(["mdrun", "-s", INPUT, "-deffnm", "run"])
            .current_dir(&dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(messages);
        if dir.join(CHECKPOINT).exists() {
            command.args(["-cpi", CHECKPOINT]);
        }
        if let Some(threads) = job.threads {
            command.args(["-ntomp", &threads.to_string()]);
        }
        // Ctrl-C at the terminal of the server is not meant for the runs.
        #[cfg(unix)]
        command.process_group(0);
        let child = command.spawn().map_err(failed("run", &self.gmx))?;
        let pid = child.id().and_then(|p| i32::try_from(p).ok());
        running.insert(job.id, Running { pid, wanted: None });
        self.store.set_running(job.id, pid)?;
        Ok(Process::Child(child))
    }

    /// Waits for the end of a process and notes the result.
    async fn follow(self: Arc<Self>, id: i64, mut process: Process) {
        loop {
            let end = match &mut process {
                Process::Child(child) => match child.wait().await {
                    Ok(status) if status.success() => End::Success,
                    Ok(status) if status.code().is_some() => End::Error,
                    _ => End::Killed,
                },
                Process::Adopted => {
                    let log = self.store.job_dir(id).join(LOG);
                    while is_locked(&log) {
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                    End::Unknown
                }
            };
            match self.ended(id, end) {
                Ok(Some(next)) => process = next,
                Ok(None) => break,
                Err(e) => {
                    eprintln!("gmx-control: job {id}: {e}");
                    self.running().remove(&id);
                    break;
                }
            }
        }
        self.changed.notify_one();
    }

    /// The next process of the job if it goes on.
    fn ended(&self, id: i64, end: End) -> ControlResult<Option<Process>> {
        let dir = self.store.job_dir(id);
        let job = self.store.job(id)?;
        let last_step = last_step(&dir.join(LOG));
        let complete = job.nsteps >= 0 && last_step.is_some_and(|step| step >= job.nsteps);
        let mut running = self.running();
        let wanted = running.get(&id).and_then(|r| r.wanted);
        let (state, error) = match end {
            End::Error => (JobState::Failed, Some(error_message(&dir.join(MESSAGES)))),
            End::Success | End::Unknown if complete => (JobState::Finished, None),
            _ => match wanted {
                Some(Wanted::Cancel) => (JobState::Cancelled, None),
                Some(Wanted::Checkpoint) => return self.start(&job, &mut running).map(Some),
                None => (JobState::Interrupted, None),
            },
        };
        drop(running);
        // Hashing takes a while for large files; the job counts as running until it is done.
        let outputs = self.outputs(&dir)?;
        self.store.set_ended(id, state, error.as_deref(), &outputs)?;
        self.running().remove(&id);
        Ok(None)
    }

    /// Takes the files of a run into the store.
    fn outputs(&self, dir: &Path) -> ControlResult<Vec<Output>> {
        let mut outputs = Vec::new();
        for entry in fs::read_dir(dir).map_err(failed("list", dir))? {
            let path = entry.map_err(failed("list", dir))?.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
            if name.starts_with("run") && name != INPUT && path.is_file() {
                outputs
                    .push(Output { name: name.to_owned(), artefact: self.store.put_file(&path)? });
            }
        }
        outputs.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(outputs)
    }
}

/// How a process ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Success,
    Error,
    Killed,
    /// It was not a child of this server.
    Unknown,
}

/// The run input file of a job.
struct Input {
    bytes: Vec<u8>,
    atoms: i64,
    last_step: Option<i64>,
    timestep: String,
}

impl Input {
    /// Reads a run input file, with another number of steps from the start if given.
    fn read(path: &Path, nsteps: Option<i64>) -> ControlResult<Self> {
        let bytes = fs::read(path).map_err(failed("read", path))?;
        let no_input = |e| bad(format!("this is not a run input file (.tpr): {e}"));
        let mut content = tpr::read(&bytes).map_err(no_input)?;
        let atoms = i64::from(content.header.natoms);
        let ir = content
            .ir
            .as_mut()
            .ok_or_else(|| bad("the run input file has no simulation parameters"))?;
        let bytes = match nsteps {
            Some(n) if n < -1 => return Err(bad("the number of steps is -1 (no end) or more")),
            Some(n) if n != ir.nsteps => {
                ir.nsteps = n;
                let program = concat!("gromacs-rs ", env!("CARGO_PKG_VERSION"));
                tpr::write(&content, program)
                    .map_err(|e| ControlError::Internal(format!("cannot write the input: {e}")))?
            }
            _ => bytes,
        };
        let ir = content.ir.unwrap_or_default();
        Ok(Self {
            bytes,
            atoms,
            last_step: (ir.nsteps >= 0).then(|| ir.init_step.saturating_add(ir.nsteps)),
            timestep: ir.delta_t.to_string(),
        })
    }

    fn write(&self, path: &Path) -> ControlResult<()> {
        fs::write(path, &self.bytes).map_err(failed("write", path))
    }
}

/// The last `limit` bytes of a file as text; empty if it cannot be read.
fn tail(path: &Path, limit: u64) -> String {
    let read = || {
        let mut file = File::open(path)?;
        let length = file.metadata()?.len();
        file.seek(SeekFrom::Start(length.saturating_sub(limit)))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Ok::<_, std::io::Error>(bytes)
    };
    String::from_utf8_lossy(&read().unwrap_or_default()).into_owned()
}

/// The step in the last line of the log, which is there only if the program came to its end.
fn last_step(log: &Path) -> Option<i64> {
    let text = tail(log, 4096);
    let line = text.lines().rfind(|l| !l.trim().is_empty())?;
    line.strip_prefix("Finished mdrun at step ")?.split(' ').next()?.parse().ok()
}

/// What the program said last.
fn error_message(path: &Path) -> String {
    let text = tail(path, 4096);
    match text.rfind("gmx: ") {
        Some(at) => text[at + 5..].trim().to_owned(),
        None => text.trim().to_owned(),
    }
}

#[cfg(unix)]
fn terminate(pid: Option<i32>) -> ControlResult<()> {
    use rustix::process::{Pid, Signal, kill_process};
    // 0 and negative numbers are groups of processes.
    let pid = pid.filter(|&p| p > 1).and_then(Pid::from_raw);
    let pid = pid.ok_or_else(|| ControlError::Internal("the process is not known".to_owned()))?;
    match kill_process(pid, Signal::TERM) {
        // It has just ended by itself.
        Ok(()) | Err(rustix::io::Errno::SRCH) => Ok(()),
        Err(e) => Err(ControlError::Internal(format!("cannot stop the process: {e}"))),
    }
}

#[cfg(not(unix))]
fn terminate(_: Option<i32>) -> ControlResult<()> {
    Err(ControlError::Internal("this system has no signals to stop a run with".to_owned()))
}

/// Whether a run writes to this log (`lock` of `gmx mdrun`).
#[cfg(unix)]
fn is_locked(log: &Path) -> bool {
    use rustix::fs::{FlockOperation, fcntl_lock};
    use rustix::io::Errno;
    let file = File::options().write(true).open(log);
    file.is_ok_and(|file| {
        matches!(
            fcntl_lock(&file, FlockOperation::NonBlockingLockExclusive),
            Err(Errno::ACCESS | Errno::AGAIN)
        )
    })
}

#[cfg(not(unix))]
fn is_locked(log: &Path) -> bool {
    let file = File::options().write(true).open(log);
    file.is_ok_and(|file| matches!(file.try_lock(), Err(fs::TryLockError::WouldBlock)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_end_of_a_log() {
        let path = std::env::temp_dir().join(format!("gmx-control-log-{}", std::process::id()));
        let of = |text: &str| {
            fs::write(&path, text).unwrap_or_default();
            last_step(&path)
        };
        assert_eq!(of("Finished mdrun at step 200 after 0.1 s, today\n\n"), Some(200));
        assert_eq!(of("Finished mdrun at step 200 after 0.1 s\nRestarting\n"), None);
        assert_eq!(of(""), None);
        let _ = fs::remove_file(&path);
        assert_eq!(last_step(&path), None);
    }
}
