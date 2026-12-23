// SPDX-License-Identifier: LGPL-2.1-or-later
//! The control plane (`gmx-control`) with the real program `gmx`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gmx_control::ControlError;
use gmx_control::api::{Event, FRAME_MAGIC, Fork, Job, JobState, NewJob};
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
        let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("control-{name}"));
        let _ = std::fs::remove_dir_all(&root);
        Self::open(root, max_running)
    }

    fn open(root: PathBuf, max_running: usize) -> Self {
        let store = Arc::new(Store::open(&root).unwrap());
        let gmx = Path::new(env!("CARGO_BIN_EXE_gmx"));
        let runner = Arc::new(Runner::new(Arc::clone(&store), gmx, max_running).unwrap());
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let (listener, router) = runtime.block_on(async {
            let listener = server::listen("127.0.0.1:0".parse().unwrap()).await.unwrap();
            (listener, server::router(Arc::clone(&store), runner).unwrap())
        });
        let address = listener.local_addr().unwrap().to_string();
        runtime.spawn(async { axum::serve(listener, router).await });
        let client = Client::of_store(&address, &root).unwrap();
        Self { client, address, store, root, runtime: Some(runtime) }
    }

    /// Ends the server as a crash would, without a word to the runs, and starts another.
    fn restart(mut self) -> Self {
        self.runtime.take().unwrap().shutdown_background();
        let root = self.root.clone();
        drop(self);
        Self::open(root, 1)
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
            assert!(start.elapsed() < Duration::from_secs(120), "no {what}: {job:?}");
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
            Event::Log { .. } => false,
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
        .filter_map(|e| if let Event::Log { text } = e { Some(text.as_str()) } else { None })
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
    let stranger = Client::new(&server.address, "0123");
    let refused = |r: Result<_, ControlError>| match r {
        Err(ControlError::BadRequest(m)) => assert!(m.contains("Authorization"), "{m}"),
        other => panic!("{other:?}"),
    };
    refused(stranger.system().map(|_| ()));
    refused(stranger.jobs().map(|_| ()));
    refused(stranger.cancel(1).map(|_| ()));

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
