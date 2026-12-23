// SPDX-License-Identifier: LGPL-2.1-or-later
//! The control plane (`gmx-control`) with the real program `gmx`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gmx_control::ControlError;
use gmx_control::api::{
    Event, FRAME_MAGIC, Fork, FromManifest, Job, JobState, MaxwarnOverride, NewJob, NewWorkflow,
};
use gmx_control::client::Client;
use gmx_control::runner::Runner;
use gmx_control::server;
use gmx_control::store::Store;
use gmx_io::{edr, xtc};
use gmx_testkit::refdata;

/// A server with an empty store, which ends with the test.
struct Server {
    client: Client,
    address: String,
    store: Arc<Store>,
    root: PathBuf,
    runtime: Option<tokio::runtime::Runtime>,
}

impl Server {
    fn new(name: &str, max_running: usize) -> Self {
        // The process is in the name because a store belongs to one server at a time: two
        // runs of this suite at once, or one starting while the last one's tasks are still
        // ending, would otherwise wait on each other's lock.
        let root = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("control-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        Self::open(root, max_running)
    }

    fn open(root: PathBuf, max_running: usize) -> Self {
        Self::with(root, Path::new(env!("CARGO_BIN_EXE_gmx")), max_running)
    }

    fn with(root: PathBuf, gmx: &Path, max_running: usize) -> Self {
        let start = Instant::now();
        let store = loop {
            match Store::open(&root) {
                // The tasks of the server before it are still ending.
                Err(ControlError::Conflict(_)) if start.elapsed().as_secs() < 20 => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                store => break Arc::new(store.unwrap()),
            }
        };
        let runner = Arc::new(Runner::new(Arc::clone(&store), gmx, max_running).unwrap());
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let (listener, router) = runtime.block_on(async {
            let listener = server::listen("127.0.0.1:0".parse().unwrap()).await.unwrap();
            let packs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs");
            (listener, server::router(Arc::clone(&store), runner, Some(&packs)).unwrap())
        });
        let address = listener.local_addr().unwrap().to_string();
        runtime.spawn(async { server::serve(listener, router).await });
        let client = Client::of_store(&address, &root).unwrap();
        Self { client, address, store, root, runtime: Some(runtime) }
    }

    /// Ends the server as a crash would, without a word to the runs, and starts another.
    fn restart(self) -> Self {
        Self::open(self.crash(), 1)
    }

    fn crash(mut self) -> PathBuf {
        self.runtime.take().unwrap().shutdown_background();
        self.root.clone()
    }

    fn submit(&self, system: &str, nsteps: Option<i64>) -> Job {
        let tpr = std::fs::read(refdata::path(&format!("runs/{system}.tpr"))).unwrap();
        let tpr = self.client.upload(&tpr).unwrap().hash;
        let new = NewJob { name: system.to_owned(), tpr, threads: Some(1), nsteps };
        self.client.submit(&new).unwrap()
    }

    fn wait(&self, id: i64, what: &str, done: impl Fn(&Job) -> bool) -> Job {
        let start = Instant::now();
        loop {
            let job = self.client.job(id).unwrap();
            if done(&job) {
                return job;
            }
            // Long enough for a machine that runs many other tests at the same time.
            assert!(start.elapsed() < Duration::from_secs(600), "no {what}: {job:?}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Waits until the run has written energies of step `step` or later.
    fn wait_for_step(&self, id: i64, step: i64) {
        let events = self.client.events(id, None).unwrap();
        let reached = events.map(Result::unwrap).any(|e| match e {
            Event::Energies { step: s, .. } => s >= step,
            Event::State { state } => {
                assert!(!state.is_final(), "{:?}", self.client.job(id));
                false
            }
            Event::Log { .. } | Event::Cut { .. } | Event::Problem { .. } => false,
        });
        assert!(reached);
    }

    fn output(&self, job: &Job, name: &str) -> Vec<u8> {
        let output = job.outputs.iter().find(|o| o.name == name);
        let output = output.unwrap_or_else(|| panic!("no {name} in {job:?}"));
        let mut bytes = Vec::new();
        self.client.download(&output.artefact.hash).unwrap().read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes.len() as u64, output.artefact.size);
        bytes
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        // Runs would outlive the test.
        if self.runtime.is_some() {
            for job in self.client.jobs().unwrap_or_default() {
                if !job.state.is_final() {
                    let _ = self.client.cancel(job.id);
                }
            }
        }
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

/// The energies of all steps, which are the same bits only if the runs are.
fn energies(bytes: &[u8]) -> Vec<(i64, Vec<f64>)> {
    let file = edr::EdrFile::from_bytes(bytes).unwrap();
    file.frames.iter().map(|f| (f.step, f.energies.iter().map(|e| e.e).collect())).collect()
}

#[test]
fn a_job_from_start_to_end() {
    let server = Server::new("whole", 1);
    let job = server.submit("md-vrescale", None);
    assert_eq!((job.state, job.parent), (JobState::Queued, None));

    // The events are those of the files, and the last one is the end.
    let events: Vec<Event> =
        server.client.events(job.id, None).unwrap().map(Result::unwrap).collect();
    assert_eq!(events.last(), Some(&Event::State { state: JobState::Finished }));
    let job = server.client.job(job.id).unwrap();
    assert_eq!(job.state, JobState::Finished);
    assert!(job.error.is_none() && job.started.is_some() && job.ended.is_some());
    let file = energies(&server.output(&job, "run.edr"));
    let told: Vec<(i64, Vec<f64>)> = events
        .iter()
        .filter_map(|e| match e {
            Event::Energies { step, terms, .. } => {
                Some((*step, terms.iter().map(|t| t.value.unwrap()).collect()))
            }
            _ => None,
        })
        .collect();
    assert!(told.len() > 1);
    assert_eq!(told, file);
    let log: String = events
        .iter()
        .filter_map(|e| if let Event::Log { text, .. } = e { Some(text.as_str()) } else { None })
        .collect();
    assert_eq!(log.as_bytes(), server.output(&job, "run.log"));

    // Later clients can leave out what they know.
    let middle = file[file.len() / 2].0;
    let rest = server.client.events(job.id, Some(middle)).unwrap().map(Result::unwrap);
    let rest = rest.filter(|e| matches!(e, Event::Energies { .. })).count();
    assert_eq!(rest, file.iter().filter(|f| f.0 > middle).count());

    let last = job.nsteps;
    assert!(matches!(server.client.cancel(job.id), Err(ControlError::Conflict(_))));
    assert!(matches!(server.client.checkpoint(job.id), Err(ControlError::Conflict(_))));
    // Nothing is left to do for a fork without more steps.
    let fork = server.client.fork(job.id, &Fork::default());
    assert!(matches!(fork, Err(ControlError::BadRequest(_))));
    let more = Fork { nsteps: Some(last + 10), ..Fork::default() };
    let longer = server.client.fork(job.id, &more).unwrap();
    let longer = server.wait(longer.id, "end", |j| j.state.is_final());
    assert_eq!((longer.state, longer.parent), (JobState::Finished, Some(job.id)), "{longer:?}");
    let longer = energies(&server.output(&longer, "run.edr"));
    assert_eq!(longer.last().unwrap().0, last + 10);
    assert_eq!(longer[..file.len() - 1], file[..file.len() - 1]);
}

/// Stops on request do not change a run, whether it goes on by itself or as another job.
#[test]
fn checkpoints_and_forks_do_not_change_the_run() {
    const STEPS: i64 = 6000;
    let server = Server::new("checkpoint", 1);
    let whole = server.submit("md-vrescale", Some(STEPS));
    let whole = server.wait(whole.id, "end", |j| j.state.is_final());
    assert_eq!(whole.state, JobState::Finished, "{whole:?}");
    let whole = energies(&server.output(&whole, "run.edr"));
    assert_eq!(whole.last().unwrap().0, STEPS);

    let job = server.submit("md-vrescale", Some(STEPS));
    server.wait_for_step(job.id, 500);
    let started = server.client.checkpoint(job.id).unwrap();
    assert_eq!(started.state, JobState::Running);
    let checkpoint = server.store.job_dir(job.id).join("run.cpt");
    server.wait(job.id, "checkpoint", |j| checkpoint.exists() && j.state == JobState::Running);
    let fork = server.client.fork(job.id, &Fork::default()).unwrap();
    server.wait_for_step(job.id, 1500);
    let _ = server.client.cancel(job.id);
    let job = server.wait(job.id, "end", |j| j.state.is_final());
    assert_eq!(job.state, JobState::Cancelled, "{job:?}");
    let part = energies(&server.output(&job, "run.edr"));
    assert!(part.len() > 2 && part.last().unwrap().0 < STEPS);
    let common = part.len() - 1;
    assert_eq!(part[..common], whole[..common]);

    let fork = server.wait(fork.id, "end", |j| j.state.is_final());
    assert_eq!(fork.state, JobState::Finished, "{fork:?}");
    let fork = energies(&server.output(&fork, "run.edr"));
    assert_eq!(fork.last(), whole.last());
}

#[test]
fn a_new_server_finds_the_runs_of_the_old_one() {
    let server = Server::new("restart", 1);
    let running = server.submit("md-vrescale", Some(1_000_000_000));
    let waiting = server.submit("md-vrescale", None);
    server.wait_for_step(running.id, 100);
    let server = server.restart();
    assert_eq!(server.client.job(running.id).unwrap().state, JobState::Running);
    assert_eq!(server.client.job(waiting.id).unwrap().state, JobState::Queued);
    server.client.cancel(running.id).unwrap();
    let running = server.wait(running.id, "end", |j| j.state.is_final());
    assert_eq!(running.state, JobState::Cancelled, "{running:?}");
    let waiting = server.wait(waiting.id, "end", |j| j.state.is_final());
    assert_eq!(waiting.state, JobState::Finished, "{waiting:?}");
}

#[test]
fn a_run_that_is_killed() {
    let server = Server::new("killed", 1);
    let job = server.submit("md-vrescale", Some(1_000_000_000));
    server.wait_for_step(job.id, 100);
    let pid = server.store.running().unwrap()[0].1.unwrap();
    let kill = std::process::Command::new("kill").args(["-9", &pid.to_string()]).status();
    assert!(kill.unwrap().success());
    let job = server.wait(job.id, "end", |j| j.state.is_final());
    assert_eq!(job.state, JobState::Interrupted);
}

#[test]
fn frames_of_a_trajectory() {
    let server = Server::new("frames", 1);
    let job = server.submit("md-vrescale", None);
    let job = server.wait(job.id, "end", |j| j.state.is_final());
    let path = server.store.job_dir(job.id).join("run.xtc");
    let _ = std::fs::remove_file(&path);
    assert!(matches!(server.client.frames(job.id, ""), Err(ControlError::NotFound(_))));

    let box_ = [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.5, 0.0, 4.0]];
    let frames: Vec<xtc::XtcFrame> = (0..7)
        .map(|i| xtc::XtcFrame {
            magic: gmx_io::xdr3d::XtcMagic::V1995,
            step: 10 * i,
            time: 0.02 * i as f32,
            box_,
            x: (0..20).map(|a| [a as f32 * 0.125, i as f32 * 0.25, 1.0]).collect(),
            precision: 1000.0,
        })
        .collect();
    xtc::write_file(&path, &frames).unwrap();
    // Rounded as the format does it.
    let frames = xtc::read_file(&path).unwrap();
    // The end of a file that is being written.
    let whole = std::fs::read(&path).unwrap();
    let start_of_next = whole.len() / 7;
    std::fs::write(&path, [&whole[..], &whole[..start_of_next - 8]].concat()).unwrap();

    let get = |query: &str| {
        let mut bytes = Vec::new();
        server.client.frames(job.id, query).unwrap().read_to_end(&mut bytes).unwrap();
        const LENGTH: usize = 60 + 20 * 12;
        assert_eq!(bytes.len() % LENGTH, 0);
        let steps: Vec<i64> = bytes
            .chunks_exact(LENGTH)
            .map(|f| {
                assert_eq!(f[..4], FRAME_MAGIC);
                let step = i64::from_le_bytes(f[4..12].try_into().unwrap());
                let frame = &frames[usize::try_from(step / 10).unwrap()];
                let float = |at: usize| f32::from_le_bytes(f[at..at + 4].try_into().unwrap());
                let time = f64::from_le_bytes(f[12..20].try_into().unwrap());
                assert_eq!(time, f64::from(frame.time));
                assert_eq!((0..9).map(|i| float(20 + 4 * i)).collect::<Vec<_>>(), box_.concat());
                assert_eq!(u32::from_le_bytes(f[56..60].try_into().unwrap()), 20);
                assert_eq!(
                    (0..60).map(|i| float(60 + 4 * i)).collect::<Vec<_>>(),
                    frame.x.concat()
                );
                step
            })
            .collect();
        steps
    };
    assert_eq!(get(""), [0, 10, 20, 30, 40, 50, 60]);
    assert_eq!(get("from=10&to=50&stride=2"), [10, 30, 50]);
    assert_eq!(get("from=61"), [0_i64; 0]);
}

#[test]
fn requests_that_are_refused() {
    let server = Server::new("refused", 1);
    let system = server.client.system().unwrap();
    assert_eq!((system.max_running, system.engine.len()), (1, 64));

    // No answer without the token, whatever is asked.
    let raw = |request: &str| {
        use std::io::Write;
        let mut stream = std::net::TcpStream::connect(&server.address).unwrap();
        write!(stream, "{request} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n").unwrap();
        write!(stream, "Authorization: Bearer 0123\r\n\r\n").unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        answer
    };
    for request in ["GET /v1/system", "GET /v1/jobs", "DELETE /v1/jobs/1", "GET /v1/other"] {
        let answer = raw(request);
        assert!(answer.starts_with("HTTP/1.1 401 "), "{answer}");
    }
    assert!(raw("GET /v1/hello/short").starts_with("HTTP/1.1 400 "));
    // The client does not trust a server with another token either.
    let stranger = Client::new(&server.address, "0123");
    assert!(matches!(stranger.system(), Err(ControlError::BadRequest(_))));

    // Files are found by hash only.
    for hash in ["..%2F..%2Ftoken", "token", &"A".repeat(64)] {
        assert!(matches!(
            server.client.download(hash).map(|_| ()),
            Err(ControlError::BadRequest(_))
        ));
    }
    let missing = server.client.download(&"a".repeat(64)).map(|_| ());
    assert!(matches!(missing, Err(ControlError::NotFound(_))));

    let text = server.client.upload(b"no input").unwrap();
    assert_eq!(server.client.upload(b"no input").unwrap(), text);
    let tpr = std::fs::read(refdata::path("runs/md-vrescale.tpr")).unwrap();
    let tpr = server.client.upload(&tpr).unwrap().hash;
    let new = |name: &str, tpr: &str| NewJob {
        name: name.to_owned(),
        tpr: tpr.to_owned(),
        threads: None,
        nsteps: None,
    };
    for job in [
        new("x", &text.hash),
        new("", &tpr),
        new("a\nb", &tpr),
        NewJob { threads: Some(0), ..new("x", &tpr) },
        NewJob { nsteps: Some(-2), ..new("x", &tpr) },
    ] {
        let refused = server.client.submit(&job);
        assert!(matches!(refused, Err(ControlError::BadRequest(_))), "{job:?}: {refused:?}");
    }
    let refused = server.client.submit(&new("x", &"a".repeat(64)));
    assert!(matches!(refused, Err(ControlError::NotFound(_))));
    assert!(server.client.jobs().unwrap().is_empty(), "a job that was refused is there");
    assert!(matches!(server.client.job(1), Err(ControlError::NotFound(_))));
    assert!(matches!(server.client.fork(1, &Fork::default()), Err(ControlError::NotFound(_))));

    // Other devices are kept out.
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let open = runtime.block_on(server::listen("0.0.0.0:0".parse().unwrap()));
    assert!(matches!(open, Err(ControlError::BadRequest(_))));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!((mode(&server.root), mode(&server.root.join("token"))), (0o700, 0o600));
    }
}

/// A run that fails says why, and jobs wait for each other.
#[test]
fn a_run_that_fails() {
    let server = Server::new("fails", 1);
    let long = server.submit("md-vrescale", Some(1_000_000_000));
    let waiting = server.submit("md-vrescale", None);
    server.wait_for_step(long.id, 10);
    // Damage the input of the one that waits.
    std::fs::write(server.store.job_dir(waiting.id).join("run.tpr"), b"nothing").unwrap();
    assert_eq!(server.client.job(waiting.id).unwrap().state, JobState::Queued);
    let third = server.submit("md-vrescale", None);
    assert_eq!(server.client.cancel(third.id).unwrap().state, JobState::Cancelled);
    server.client.cancel(long.id).unwrap();
    let failed = server.wait(waiting.id, "end", |j| j.state.is_final());
    assert_eq!(failed.state, JobState::Failed);
    assert!(!failed.error.unwrap().is_empty());
    let ids: Vec<i64> = server.client.jobs().unwrap().iter().map(|j| j.id).collect();
    assert_eq!(ids, [third.id, waiting.id, long.id]);
}

/// What a client has that follows a run from its start is what the files have at the end.
#[test]
fn events_across_checkpoints_are_those_of_the_files() {
    follow_across_checkpoints("md-vrescale", 12_000);
    // Here the energies of the step at which a run stops are taken back as well.
    follow_across_checkpoints("../tpr/spc216-rf-nh", 12_000);
}

/// Whether the server sees what is taken back depends on the moment, so that it is not counted.
/// The tests of `gmx_control::watch` have each case.
fn follow_across_checkpoints(system: &str, steps: i64) {
    let server = Server::new(&format!("cuts-{}", system.len()), 1);
    let job = server.submit(system, Some(steps));
    let follow = {
        let events = server.client.events(job.id, None).unwrap();
        std::thread::spawn(move || {
            let (mut told, mut log) = (Vec::new(), String::new());
            for event in events.map(Result::unwrap) {
                match event {
                    Event::Energies { step, terms, .. } => {
                        told.push((step, terms.iter().map(|t| t.value.unwrap()).collect()));
                    }
                    Event::Cut { step, .. } => {
                        told.retain(|t: &(i64, Vec<f64>)| Some(t.0) <= step);
                    }
                    Event::Log { text, again } => {
                        if again {
                            log.clear();
                        }
                        log.push_str(&text);
                    }
                    Event::State { .. } => {}
                    Event::Problem { error } => panic!("{error}"),
                }
            }
            (told, log)
        })
    };
    let mut asked = 0;
    while !server.client.job(job.id).unwrap().state.is_final() {
        asked += i32::from(server.client.checkpoint(job.id).is_ok());
        std::thread::sleep(Duration::from_millis(150));
    }
    let (told, log) = follow.join().unwrap();
    let job = server.client.job(job.id).unwrap();
    assert_eq!(job.state, JobState::Finished, "{job:?}");
    assert!(asked > 1);
    assert_eq!(told, energies(&server.output(&job, "run.edr")));
    assert_eq!(log.as_bytes(), server.output(&job, "run.log"));
}

#[test]
fn a_request_survives_the_server() {
    let server = Server::new("request", 1);
    let job = server.submit("md-vrescale", Some(1_000_000_000));
    server.wait_for_step(job.id, 100);
    server.client.checkpoint(job.id).unwrap();
    let server = server.restart();
    let edr = server.store.job_dir(job.id).join("run.edr");
    let last = |bytes: &[u8]| energies(bytes).last().map_or(0, |f| f.0);
    server.wait(job.id, "new start", |j| {
        assert_eq!(j.state, JobState::Running, "{j:?}");
        server.store.running().unwrap().iter().any(|r| r.2.is_none())
    });
    let step = last(&std::fs::read(&edr).unwrap());
    server.wait_for_step(job.id, step + 200);
    server.client.cancel(job.id).unwrap();
    let server = server.restart();
    let job = server.wait(job.id, "end", |j| j.state.is_final());
    assert_eq!(job.state, JobState::Cancelled, "{job:?}");
}

/// A program that does nothing for a while and then is `gmx`.
#[cfg(unix)]
fn slow_gmx(name: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("gmx-{name}"));
    let gmx = env!("CARGO_BIN_EXE_gmx");
    std::fs::write(&path, format!("#!/bin/sh\nsleep 3\nexec '{gmx}' \"$@\"\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

#[cfg(unix)]
#[test]
fn a_run_that_has_not_locked_its_log_yet() {
    let gmx = slow_gmx("slow");
    let root = Server::new("slow", 1).crash();
    let server = Server::with(root, &gmx, 1);
    let job = server.submit("md-vrescale", None);
    server.wait(job.id, "start", |j| j.state == JobState::Running);
    let server = server.restart();
    assert!(!server.store.job_dir(job.id).join("run.log").exists());
    std::thread::sleep(Duration::from_secs(1));
    assert_eq!(server.client.job(job.id).unwrap().state, JobState::Running);
    let job = server.wait(job.id, "end", |j| j.state.is_final());
    assert_eq!(job.state, JobState::Finished, "{job:?}");
}

/// The number of a process of long ago can be that of another program now.
#[cfg(unix)]
#[test]
fn other_programs_are_left_alone() {
    let mut other = std::process::Command::new("sleep").arg("300").spawn().unwrap();
    let server = Server::new("other", 1);
    let job = server.submit("md-vrescale", Some(1_000_000_000));
    server.wait_for_step(job.id, 10);
    let pid = server.store.running().unwrap()[0].1.unwrap();
    server.store.set_running(job.id, i32::try_from(other.id()).ok(), "").unwrap();
    // The one that has the log is the right one, whatever the table says.
    let server = server.restart();
    server.client.cancel(job.id).unwrap();
    let job = server.wait(job.id, "end", |j| j.state.is_final());
    assert_eq!(job.state, JobState::Cancelled, "{job:?}");
    assert!(!Path::new(&format!("/proc/{pid}/cwd")).exists());
    // Without one, the run has ended.
    server.store.set_running(job.id, i32::try_from(other.id()).ok(), "").unwrap();
    let server = server.restart();
    let job = server.wait(job.id, "end", |j| j.state.is_final());
    assert_eq!(job.state, JobState::Interrupted, "{job:?}");
    assert!(other.try_wait().unwrap().is_none(), "another program was stopped");
    other.kill().unwrap();
    other.wait().unwrap();
}

/// A run ends in the table even when its files cannot be kept.
#[test]
fn files_that_cannot_be_kept() {
    let server = Server::new("kept", 1);
    let job = server.submit("md-vrescale", Some(2000));
    server.wait_for_step(job.id, 10);
    let artefacts = server.root.join("artefacts");
    std::fs::rename(&artefacts, server.root.join("away")).unwrap();
    std::fs::write(&artefacts, b"").unwrap();
    let job = server.wait(job.id, "end", |j| j.state.is_final());
    assert_eq!((job.state, job.outputs.len()), (JobState::Finished, 0));
    assert!(job.error.unwrap().starts_with("the files are only in "));
}

#[test]
fn a_store_has_one_server() {
    let server = Server::new("one", 1);
    assert!(matches!(Store::open(&server.root), Err(ControlError::Conflict(_))));
}

#[cfg(unix)]
#[test]
fn a_store_that_others_can_use_is_refused() {
    use std::os::unix::fs::PermissionsExt;
    let open = |p: &Path, mode| {
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    let refused = |root: &Path| {
        let e = Store::open(root).unwrap_err();
        assert!(matches!(&e, ControlError::Conflict(m) if m.contains("closed to others")), "{e:?}");
    };
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("control-others");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir(&root).unwrap();
    open(&root, 0o755);
    refused(&root);
    open(&root, 0o700);
    std::fs::write(root.join("token"), "known").unwrap();
    open(&root.join("token"), 0o644);
    refused(&root);
    open(&root.join("token"), 0o600);
    assert_eq!(Store::open(&root).unwrap().token().unwrap(), "known");
}

/// The token is not for whoever listens at the address of the server.
#[test]
fn an_impostor_does_not_get_the_token() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let impostor = std::thread::spawn(move || {
        use std::io::Write;
        let (mut stream, _) = listener.accept().unwrap();
        let mut heard = vec![0; 4096];
        let n = stream.read(&mut heard).unwrap();
        let answer = "a".repeat(64);
        write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: 64\r\n\r\n{answer}").unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        let more = stream.read(&mut heard[n..]).unwrap_or(0);
        String::from_utf8_lossy(&heard[..n + more]).into_owned()
    });
    let client = Client::new(&address, "secret");
    let refused = client.system();
    assert!(matches!(&refused, Err(ControlError::BadRequest(m)) if m.contains("not the server")));
    drop(client);
    let heard = impostor.join().unwrap();
    assert!(heard.starts_with("GET /v1/hello/") && !heard.contains("secret"), "{heard}");

    let far = Client::new("192.0.2.1:8790", "secret").system();
    assert!(matches!(&far, Err(ControlError::BadRequest(m)) if m.contains("this machine")));
}

/// Connections that say nothing cost little and end.
#[test]
fn strangers_do_not_take_all_connections() {
    let server = Server::new("strangers", 1);
    server.client.system().unwrap();
    let mut idle: Vec<_> =
        (0..40).map(|_| std::net::TcpStream::connect(&server.address).unwrap()).collect();
    // The connection that is there goes on at once, and a new one gets its turn.
    let start = Instant::now();
    server.client.system().unwrap();
    assert!(start.elapsed() < Duration::from_secs(3));
    let new = Client::of_store(&server.address, &server.root).unwrap();
    new.system().unwrap();
    idle[0].set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    assert!(matches!(idle[0].read(&mut [0; 16]), Ok(0) | Err(_)));
    assert!(start.elapsed() < Duration::from_secs(40));
}

/// A workflow of a real pack, run by the control plane.
///
/// This build has no `grompp`, so the only steps it can run are the ones a run input file
/// was given for. The test is written around that rather than past it: the workflow that
/// is given nothing does nothing and says why, and the workflow that is given a file runs
/// exactly that step.
#[test]
fn a_workflow_runs_the_steps_it_was_given_files_for() {
    let server = Server::new("workflow", 1);

    // The pack asks for two files before it will plan at all; this build runs none of the
    // steps that would read them, but a plan is not made from blanks.
    let tpr = std::fs::read(refdata::path("runs/md-vrescale.tpr")).unwrap();
    let tpr = server.client.upload(&tpr).unwrap().hash;
    let answers = || -> std::collections::BTreeMap<String, String> {
        [("target".to_owned(), tpr.clone()), ("poses".to_owned(), tpr.clone())]
            .into_iter()
            .collect()
    };

    // With no files for its steps, every step is accounted for and none is run.
    let empty = NewWorkflow { pack: "H5".to_owned(), answers: answers(), ..NewWorkflow::default() };
    let dry = server.client.start_workflow(&empty).unwrap();
    assert_eq!(dry.workflow.pack, "H5");
    assert!(dry.steps.iter().all(|s| s.state == "skipped"), "{:?}", dry.steps);
    assert!(dry.steps.iter().all(|s| s.why.is_some()));
    assert_eq!(dry.workflow.standing, "finished");
    assert_eq!(dry.workflow.done, 0);
    assert!(!dry.caveats.is_empty(), "a pack always says what its result does not mean");

    // A step that is a run, given a file, really runs. The shortest one is taken, so that
    // the test waits for a run and not for a week of simulation.
    let step = dry
        .steps
        .iter()
        .filter(|s| s.kind == "run")
        .min_by_key(|s| {
            s.options.get("nsteps").and_then(|n| n.trim().parse::<i64>().ok()).unwrap_or(0)
        })
        .expect("a run step")
        .id
        .clone();
    let new = NewWorkflow {
        pack: "H5".to_owned(),
        answers: answers(),
        name: Some("poses, one step".to_owned()),
        inputs: [(step.clone(), tpr)].into_iter().collect(),
        threads: Some(1),
        ..NewWorkflow::default()
    };
    let started = server.client.start_workflow(&new).unwrap();
    let running = started.steps.iter().find(|s| s.id == step).expect("the step");
    // A run this short can be over before the answer is written, so either is right.
    assert!(matches!(running.state.as_str(), "running" | "done"), "{running:?}");
    let job = running.job.expect("a job");
    // It does not wait for the preparation this build cannot do, and says so.
    assert!(running.note.as_deref().unwrap_or_default().contains("does not wait"));

    server.wait(job, "an end", |j| j.state.is_final());
    let id = started.workflow.id;
    let done = loop {
        let now = server.client.workflow(id).unwrap();
        if now.workflow.standing != "running" {
            break now;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let ran = done.steps.iter().find(|s| s.id == step).expect("the step");
    assert_eq!((ran.state.as_str(), ran.job), ("done", Some(job)));
    assert_eq!(done.workflow.done, 1);
    // Everything after it waited for a step that will never finish, and says that.
    let waited = done.steps.iter().filter(|s| s.state == "skipped").count();
    assert_eq!(waited, done.steps.len() - 1);
    assert_eq!(done.workflow.standing, "finished");

    // It is listed, and listing it does not change it.
    let listed = server.client.workflows().unwrap();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].id, id);
    assert_eq!(listed[0].name, "poses, one step");
}

/// `-maxwarn` cannot be raised without a reason, whatever the client does.
#[test]
fn raising_maxwarn_takes_a_written_reason() {
    let server = Server::new("maxwarn", 1);
    let tpr = std::fs::read(refdata::path("runs/md-vrescale.tpr")).unwrap();
    let tpr = server.client.upload(&tpr).unwrap().hash;
    let answers: std::collections::BTreeMap<String, String> =
        [("target".to_owned(), tpr.clone()), ("poses".to_owned(), tpr.clone())]
            .into_iter()
            .collect();
    let with = |count, justification: &str| NewWorkflow {
        pack: "H5".to_owned(),
        answers: answers.clone(),
        maxwarn: Some(MaxwarnOverride {
            count,
            justification: justification.to_owned(),
            who: None,
        }),
        ..NewWorkflow::default()
    };
    let refused = server.client.start_workflow(&with(1, "because")).unwrap_err();
    assert!(matches!(refused, ControlError::BadRequest(_)), "{refused:?}");
    let far = server.client.start_workflow(&with(99, &"a".repeat(40))).unwrap_err();
    assert!(matches!(far, ControlError::BadRequest(_)), "{far:?}");
    // With a reason, it is allowed and the reason is kept with the workflow.
    let said = "The warning is about the small box, which is deliberate here.";
    let made = server.client.start_workflow(&with(2, said)).unwrap();
    assert_eq!(made.workflow.pack, "H5");
}

/// A workflow is taken up again by the server that comes after a crash.
#[test]
fn a_workflow_is_taken_up_again_after_a_crash() {
    let server = Server::new("workflow-crash", 1);
    let tpr = std::fs::read(refdata::path("runs/md-vrescale.tpr")).unwrap();
    let tpr = server.client.upload(&tpr).unwrap().hash;
    let answers: std::collections::BTreeMap<String, String> =
        [("target".to_owned(), tpr.clone()), ("poses".to_owned(), tpr.clone())]
            .into_iter()
            .collect();
    let dry = server
        .client
        .start_workflow(&NewWorkflow {
            pack: "H5".to_owned(),
            answers: answers.clone(),
            ..NewWorkflow::default()
        })
        .unwrap();
    let step = dry
        .steps
        .iter()
        .filter(|s| s.kind == "run")
        .min_by_key(|s| {
            s.options.get("nsteps").and_then(|n| n.trim().parse::<i64>().ok()).unwrap_or(0)
        })
        .expect("a run step")
        .id
        .clone();
    let started = server
        .client
        .start_workflow(&NewWorkflow {
            pack: "H5".to_owned(),
            answers,
            inputs: [(step.clone(), tpr)].into_iter().collect(),
            threads: Some(1),
            ..NewWorkflow::default()
        })
        .unwrap();
    let id = started.workflow.id;

    let server = server.restart();
    // The new server knows nothing of what the old one was doing; it reads it back.
    let now = server.client.workflow(id).unwrap();
    assert_eq!(now.workflow.id, id);
    assert!(now.steps.iter().any(|s| s.id == step && s.job.is_some()));
}

/// A run is reproduced from its manifest alone, which is `A4` of the specification.
#[test]
fn a_run_is_submitted_again_from_its_manifest() {
    let server = Server::new("manifest", 1);
    let first = server.submit("md-vrescale", Some(20));
    server.wait(first.id, "an end", |j| j.state.is_final());

    let manifest = server.client.manifest(first.id).unwrap();
    assert_eq!(manifest.schema, "gromacs-rs/manifest/1");
    assert_eq!(manifest.engine_blake3, first.engine);
    // The run input file is named by its content, and so is everything that came out.
    let input = manifest.inputs.iter().find(|f| f.role == "tpr").expect("the input");
    assert_eq!(input.blake3, first.tpr);
    assert!(manifest.produced.iter().any(|f| f.role == "energies"), "{:?}", manifest.produced);
    assert!(manifest.produced.iter().all(|f| f.blake3.len() == 64));
    // What was not checked here says so, rather than being left out.
    assert!(manifest.checks.mdp_validation.contains("not run here"));
    assert_eq!(manifest.maxwarn_overrides, []);
    assert_eq!(manifest.timing.ns_per_day, None, "nothing measured it, so nothing claims it");

    // The same bytes run again.
    let again = server
        .client
        .resubmit(&FromManifest { manifest: manifest.clone(), name: Some("again".to_owned()) })
        .unwrap();
    assert_eq!((again.tpr.clone(), again.nsteps), (first.tpr.clone(), first.nsteps));
    assert_eq!(again.name, "again");
    let ended = server.wait(again.id, "an end", |j| j.state.is_final());
    assert_eq!(ended.state, JobState::Finished);

    // A manifest whose input is not in this store says which bytes are missing.
    let mut elsewhere = manifest;
    elsewhere.inputs[0].blake3 = "b".repeat(64);
    let refused =
        server.client.resubmit(&FromManifest { manifest: elsewhere, name: None }).unwrap_err();
    let ControlError::NotFound(said) = refused else { panic!("expected NotFound") };
    assert!(said.contains(&"b".repeat(64)), "{said}");
}
