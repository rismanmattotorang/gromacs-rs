// SPDX-License-Identifier: LGPL-2.1-or-later
//! The program `gmx-tui`.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Duration;

use gmx_control::api::{Event, Fork, Job, NewJob, System};
use gmx_control::client::Client;
use gmx_control::{ControlError, ControlResult};
use gmx_tui::model::{Action, Key, Model};
use gmx_tui::view::draw;
use ratatui::crossterm::event::{self, KeyCode, KeyEventKind, KeyModifiers};

const USAGE: &str = "\
Usage: gmx-tui --store DIR [--server 127.0.0.1:8790] [--submit FILE.tpr [--name NAME] [--threads N]]

Shows the jobs of gmx-control in the terminal, or puts one into its queue.

  --store DIR      directory of the server, which has the token
  --server ADDR    address of the server
  --submit FILE    run this input and end
  --name NAME      name of the job; the name of the file if not given
  --threads N      threads of the job; all if not given
";

/// Time between lists of jobs.
const REFRESH: Duration = Duration::from_secs(1);

struct Options {
    store: PathBuf,
    server: String,
    submit: Option<PathBuf>,
    name: Option<String>,
    threads: Option<u32>,
}

fn options(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let (mut store, mut server) = (None, "127.0.0.1:8790".to_owned());
    let (mut submit, mut name, mut threads) = (None, None, None);
    while let Some(arg) = args.next() {
        let value = args.next().ok_or_else(|| format!("{arg} needs a value"))?;
        match arg.as_str() {
            "--store" => store = Some(PathBuf::from(value)),
            "--server" => server = value,
            "--submit" => submit = Some(PathBuf::from(value)),
            "--name" => name = Some(value),
            "--threads" => {
                let n = value.parse().map_err(|_| format!("--threads: {value} is no number"))?;
                threads = Some(n);
            }
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    Ok(Options { store: store.ok_or("--store is missing")?, server, submit, name, threads })
}

/// News for the model, from the threads that talk to the server.
enum News {
    System(System),
    Jobs(Vec<Job>),
    /// An event with the number of the watch that it belongs to.
    Event(u64, i64, Event),
    Message(String),
}

fn watch_jobs(client: &Client, news: &Sender<News>) {
    let mut known = false;
    loop {
        if !known && let Ok(system) = client.system() {
            known = true;
            if news.send(News::System(system)).is_err() {
                return;
            }
        }
        let message = match client.jobs() {
            Ok(jobs) => News::Jobs(jobs),
            Err(e) => News::Message(e.to_string()),
        };
        if news.send(message).is_err() {
            return;
        }
        thread::sleep(REFRESH);
    }
}

/// Follows a job until its end, or until `current` says that another watch has begun. A
/// connection that breaks is made again, and what was shown is replaced.
fn watch_events(client: &Client, watch: u64, current: &AtomicU64, id: i64, news: &Sender<News>) {
    let send = |event| {
        current.load(Ordering::Relaxed) == watch && news.send(News::Event(watch, id, event)).is_ok()
    };
    loop {
        match client.events(id, None) {
            Ok(events) => {
                for event in events {
                    let Ok(event) = event else { break };
                    let ended = matches!(event, Event::State { state } if state.is_final());
                    if !send(event) || ended {
                        return;
                    }
                }
            }
            Err(ControlError::NotFound(_)) => return,
            Err(_) => {}
        }
        thread::sleep(REFRESH);
        if !send(Event::Cut { step: None, time: None })
            || !send(Event::Log { text: String::new(), again: true })
        {
            return;
        }
    }
}

/// Asks the server for something and tells what came of it.
fn ask(
    client: &Client,
    news: &Sender<News>,
    what: &'static str,
    request: impl FnOnce(&Client) -> ControlResult<Job> + Send + 'static,
) {
    let (client, news) = (client.clone(), news.clone());
    thread::spawn(move || {
        let message = match request(&client) {
            Ok(job) => format!("job {}: {what}", job.id),
            Err(e) => e.to_string(),
        };
        let _ = news.send(News::Message(message));
    });
}

fn key_of(event: event::KeyEvent) -> Key {
    match event.code {
        KeyCode::Char('c') if event.modifiers.contains(KeyModifiers::CONTROL) => Key::Quit,
        KeyCode::Up | KeyCode::Char('k') => Key::Up,
        KeyCode::Down | KeyCode::Char('j') => Key::Down,
        KeyCode::Char('s') => Key::Cancel,
        KeyCode::Char('c') => Key::Checkpoint,
        KeyCode::Char('f') => Key::Fork,
        KeyCode::Char('y') => Key::Yes,
        KeyCode::Char('q') => Key::Quit,
        _ => Key::Other,
    }
}

fn run(terminal: &mut ratatui::DefaultTerminal, client: &Client) -> std::io::Result<()> {
    let (send, receive): (_, Receiver<News>) = channel();
    let mut model = Model::default();
    let mut watch = 0;
    let current = Arc::new(AtomicU64::new(0));
    let (jobs_client, jobs_news) = (client.clone(), send.clone());
    thread::spawn(move || watch_jobs(&jobs_client, &jobs_news));
    loop {
        let mut actions = Vec::new();
        for news in receive.try_iter() {
            match news {
                News::System(system) => model.system = Some(system),
                News::Jobs(jobs) => actions.extend(model.set_jobs(jobs)),
                News::Event(of, id, event) if of == watch => model.event(id, event),
                News::Event(..) => {}
                News::Message(message) if model.asking.is_none() => model.message = message,
                News::Message(_) => {}
            }
        }
        terminal.draw(|frame| draw(frame, &model))?;
        if event::poll(Duration::from_millis(100))?
            && let event::Event::Key(key) = event::read()?
            && key.kind == KeyEventKind::Press
        {
            if model.asking.is_none() {
                model.message.clear();
            }
            actions.extend(model.key(key_of(key)));
        }
        for action in actions {
            match action {
                Action::Quit => return Ok(()),
                Action::Follow(id) => {
                    watch += 1;
                    current.store(watch, Ordering::Relaxed);
                    let (client, news) = (client.clone(), send.clone());
                    let current = Arc::clone(&current);
                    thread::spawn(move || watch_events(&client, watch, &current, id, &news));
                }
                Action::Cancel(id) => ask(client, &send, "stops", move |c| c.cancel(id)),
                Action::Checkpoint(id) => {
                    ask(client, &send, "writes a checkpoint", move |c| c.checkpoint(id));
                }
                Action::Fork(id) => {
                    ask(client, &send, "made", move |c| c.fork(id, &Fork::default()));
                }
            }
        }
    }
}

fn submit(client: &Client, path: &std::path::Path, options: &Options) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let name = options.name.clone().unwrap_or_else(|| {
        path.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned())
    });
    let send = || {
        let tpr = client.upload(&bytes)?.hash;
        client.submit(&NewJob { name, tpr, threads: options.threads, nsteps: None })
    };
    let job = send().map_err(|e| e.to_string())?;
    println!("job {} ({}), {} atoms", job.id, job.name, job.atoms);
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> =
        std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    if args.is_empty() || args.iter().any(|a| matches!(a.as_str(), "-h" | "--help")) {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let result = options(args.into_iter()).and_then(|options| {
        let client =
            Client::of_store(&options.server, &options.store).map_err(|e| e.to_string())?;
        match &options.submit {
            Some(path) => submit(&client, path, &options),
            None => ratatui::run(|t| run(t, &client)).map_err(|e| e.to_string()),
        }
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gmx-tui: {e}");
            ExitCode::FAILURE
        }
    }
}
