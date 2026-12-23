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
use std::time::{Duration, SystemTime};

use gmx_io::cpt::Checkpoint;
use gmx_io::tpr;
use tokio::process::{Child, Command};
use tokio::sync::Notify;

use crate::api::{Fork, Job, JobState, NewJob, Output};
use crate::store::{Draft, Store, Wanted, hash_file};
use crate::{ControlError, ControlResult, failed};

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

/// The program, which can be replaced while the server runs.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Engine {
    hash: String,
    /// Its length and time of change.
    seen: (u64, Option<SystemTime>),
}

impl Engine {
    fn seen(gmx: &Path) -> ControlResult<(u64, Option<SystemTime>)> {
        let about = fs::metadata(gmx).map_err(failed("read", gmx))?;
        Ok((about.len(), about.modified().ok()))
    }

    fn read(gmx: &Path) -> ControlResult<Self> {
        let seen = Self::seen(gmx)?;
        Ok(Self { hash: hash_file(gmx)?.hash, seen })
    }
}

/// Why a job did not start.
struct NotStarted {
    error: ControlError,
    /// It can work later: the machine or the server is short of something.
    later: bool,
}

/// Time until something that failed for a while is tried again.
const AGAIN: Duration = Duration::from_secs(5);

/// Whether an error of the system is a shortage, and not wrong for this job.
fn is_shortage(e: &std::io::Error) -> bool {
    use std::io::ErrorKind as Kind;
    let kinds = [
        Kind::StorageFull,
        Kind::QuotaExceeded,
        Kind::OutOfMemory,
        Kind::WouldBlock,
        Kind::ResourceBusy,
        Kind::Interrupted,
        Kind::ExecutableFileBusy,
    ];
    // Too many open files, in the process and in the system, have no kind of their own.
    kinds.contains(&e.kind()) || (cfg!(unix) && matches!(e.raw_os_error(), Some(23 | 24)))
}

/// Runs the jobs of a store.
#[derive(Debug)]
pub struct Runner {
    store: Arc<Store>,
    gmx: PathBuf,
    engine: Mutex<Engine>,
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
        let engine = Mutex::new(Engine::read(&gmx)?);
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

    /// Hash of the program as it is now.
    ///
    /// # Errors
    /// If it cannot be read.
    pub fn engine(&self) -> ControlResult<String> {
        let mut engine = self.engine.lock().unwrap_or_else(PoisonError::into_inner);
        if engine.seen != Engine::seen(&self.gmx)? {
            *engine = Engine::read(&self.gmx)?;
        }
        Ok(engine.hash.clone())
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
            engine: self.engine()?,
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
        let state = self.store.job(id)?.state;
        let Some(entry) = running.get_mut(&id).filter(|_| !state.is_final()) else {
            let state = state.name();
            return Err(ControlError::Conflict(format!("job {id} does not run, it is {state}")));
        };
        // A second signal would end the program before it has written its checkpoint.
        let first = entry.wanted.is_none();
        if entry.wanted != Some(Wanted::Cancel) {
            self.store.set_wanted(id, wanted)?;
            entry.wanted = Some(wanted);
        }
        if first {
            // None is left if it has just ended by itself.
            if let Some(pid) = self.process_of(id, entry.pid)? {
                terminate(pid)?;
            }
        }
        Ok(())
    }

    /// The process that runs a job. The number that was noted is not enough: once the process
    /// has ended, another one can have it.
    fn process_of(&self, id: i64, pid: Option<i32>) -> ControlResult<Option<i32>> {
        let log = self.store.job_dir(id).join(LOG);
        if let Some(pid) = writer_of(&log).map_err(failed("look at", &log))? {
            return Ok(Some(pid));
        }
        Ok(pid.filter(|&pid| command_of(pid).is_some_and(|c| c.contains(&input_of(id)))))
    }

    /// Starts jobs as there is room for them. Never returns.
    pub async fn schedule(self: Arc<Self>) {
        match self.store.running() {
            Ok(jobs) => {
                for (id, pid, wanted) in jobs {
                    self.running().insert(id, Running { pid, wanted });
                    tokio::spawn(Arc::clone(&self).follow(id, Process::Adopted));
                }
            }
            Err(e) => eprintln!("gmx-control: {e}"),
        }
        loop {
            let later = self.start_queued().unwrap_or_else(|e| {
                eprintln!("gmx-control: {e}");
                true
            });
            let changed = self.changed.notified();
            if later {
                let _ = tokio::time::timeout(AGAIN, changed).await;
            } else {
                changed.await;
            }
        }
    }

    /// Whether a job waits that could not be started for now.
    fn start_queued(self: &Arc<Self>) -> ControlResult<bool> {
        loop {
            let mut running = self.running();
            if running.len() >= self.max_running {
                return Ok(false);
            }
            let Some(job) = self.store.next_queued()? else { return Ok(false) };
            match self.start(&job, &mut running) {
                Ok(process) => {
                    tokio::spawn(Arc::clone(self).follow(job.id, process));
                }
                Err(NotStarted { error, later: true }) => {
                    eprintln!("gmx-control: job {} waits: {error}", job.id);
                    return Ok(true);
                }
                Err(NotStarted { error, .. }) => {
                    let error = error.to_string();
                    self.store.set_ended(job.id, JobState::Failed, Some(&error), &[])?;
                }
            }
        }
    }

    fn start(&self, job: &Job, running: &mut HashMap<i64, Running>) -> Result<Process, NotStarted> {
        let of_system = |what: &'static str, path: &Path| {
            let failed = failed(what, path);
            move |e: std::io::Error| NotStarted { later: is_shortage(&e), error: failed(e) }
        };
        let later = |error| NotStarted { error, later: true };
        let engine = self.engine().map_err(later)?;
        let dir = self.store.job_dir(job.id);
        let messages = dir.join(MESSAGES);
        let messages = File::create(&messages).map_err(of_system("write", &messages))?;
        let mut command = Command::new(&self.gmx);
        command
            .args(["mdrun", "-s", &input_of(job.id), "-deffnm", "run"])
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
        let mut child = command.spawn().map_err(of_system("run", &self.gmx))?;
        let pid = child.id().and_then(|p| i32::try_from(p).ok());
        if let Err(e) = self.store.set_running(job.id, pid, &engine) {
            // A run that is not in the table would go on without anyone knowing.
            let _ = child.start_kill();
            return Err(later(e));
        }
        running.insert(job.id, Running { pid, wanted: None });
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
                    let pid = self.running().get(&id).and_then(|r| r.pid);
                    // As long as it is not known, it counts as running.
                    while !matches!(self.process_of(id, pid), Ok(None)) {
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                    End::Unknown
                }
            };
            let runner = Arc::clone(&self);
            // Hashing takes a while for large files.
            let next = tokio::task::spawn_blocking(move || runner.ended(id, end));
            match next.await {
                Ok(Some(next)) => process = next,
                Ok(None) => break,
                Err(e) => {
                    eprintln!("gmx-control: job {id}: {e}");
                    break;
                }
            }
        }
        self.running().remove(&id);
        self.changed.notify_one();
    }

    /// The next process of the job if it goes on. Otherwise its end is in the table when this
    /// returns; until then the job counts as running.
    fn ended(&self, id: i64, end: End) -> Option<Process> {
        let again = |e: ControlError| {
            eprintln!("gmx-control: job {id}: {e}");
            std::thread::sleep(AGAIN);
        };
        let job = loop {
            match self.store.job(id) {
                Ok(job) => break job,
                Err(e) => again(e),
            }
        };
        let dir = self.store.job_dir(id);
        let complete = {
            let last_step = last_step(&dir.join(LOG));
            job.nsteps >= 0 && last_step.is_some_and(|step| step >= job.nsteps)
        };
        let said = error_message(&dir.join(MESSAGES));
        let (state, mut error) = loop {
            let mut running = self.running();
            let wanted = running.get(&id).and_then(|r| r.wanted);
            break match (end, wanted) {
                (End::Error, _) => (JobState::Failed, Some(said.0)),
                (End::Success | End::Unknown, _) if complete => (JobState::Finished, None),
                (_, Some(Wanted::Cancel)) => (JobState::Cancelled, None),
                (End::Unknown, _) if said.1 => (JobState::Failed, Some(said.0)),
                (_, Some(Wanted::Checkpoint)) => match self.start(&job, &mut running) {
                    Ok(process) => return Some(process),
                    Err(NotStarted { error, later: true }) => {
                        drop(running);
                        again(error);
                        continue;
                    }
                    Err(NotStarted { error, .. }) => (JobState::Failed, Some(error.to_string())),
                },
                (_, None) => (JobState::Interrupted, None),
            };
        };
        let outputs = self.outputs(&dir).unwrap_or_else(|e| {
            // The run is what counts; its files are still in the directory.
            let note = format!("the files are only in {}: {e}", dir.display());
            error = Some(error.take().map_or(note.clone(), |said| format!("{said}; {note}")));
            Vec::new()
        });
        while let Err(e) = self.store.set_ended(id, state, error.as_deref(), &outputs) {
            again(e);
        }
        None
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

/// What the program said last, and whether it called it an error.
fn error_message(path: &Path) -> (String, bool) {
    let text = tail(path, 4096);
    match text.rfind("gmx: ") {
        Some(at) => (text[at + 5..].trim().to_owned(), true),
        None => (text.trim().to_owned(), false),
    }
}

/// The input of a job, seen from its directory. This way the command says which job it is.
fn input_of(id: i64) -> String {
    format!("../{id}/{INPUT}")
}

/// The command of a process, if there is such a process.
fn command_of(pid: i32) -> Option<String> {
    if cfg!(target_os = "linux") {
        let bytes = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
        return Some(String::from_utf8_lossy(&bytes).replace('\0', " "));
    }
    let pid = pid.to_string();
    let ps = std::process::Command::new("ps").args(["-ww", "-o", "command=", "-p", &pid]).output();
    ps.ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
}

#[cfg(unix)]
fn terminate(pid: i32) -> ControlResult<()> {
    use rustix::process::{Pid, Signal, kill_process};
    // 0 and negative numbers are groups of processes.
    let pid = Some(pid).filter(|&p| p > 1).and_then(Pid::from_raw);
    let pid = pid.ok_or_else(|| ControlError::Internal("the process is not known".to_owned()))?;
    match kill_process(pid, Signal::TERM) {
        // It has just ended by itself.
        Ok(()) | Err(rustix::io::Errno::SRCH) => Ok(()),
        Err(e) => Err(ControlError::Internal(format!("cannot stop the process: {e}"))),
    }
}

#[cfg(not(unix))]
fn terminate(_: i32) -> ControlResult<()> {
    Err(ControlError::Internal("this system has no signals to stop a run with".to_owned()))
}

/// The process that writes to this log, by its lock (`lock` of `gmx mdrun`).
#[cfg(unix)]
fn writer_of(log: &Path) -> std::io::Result<Option<i32>> {
    use rustix::process::{Flock, FlockType, fcntl_getlk};
    let file = match File::options().write(true).open(log) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    // Only asks, so that it cannot be in the way of a run that wants the lock.
    let lock = fcntl_getlk(&file, &Flock::from(FlockType::WriteLock))?;
    Ok(lock.and_then(|lock| lock.pid).map(|pid| pid.as_raw_nonzero().get()))
}

/// Without a way to ask, a run of another server counts as ended once its log is free.
#[cfg(not(unix))]
fn writer_of(log: &Path) -> std::io::Result<Option<i32>> {
    let file = match File::options().write(true).open(log) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    Ok(matches!(file.try_lock(), Err(fs::TryLockError::WouldBlock)).then_some(0))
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
