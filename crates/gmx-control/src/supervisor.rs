// SPDX-License-Identifier: LGPL-2.1-or-later
//! Starting, watching and stopping a local `gmx-control`.
//!
//! The desktop shell owns a server: it starts one when the person opens Studio and stops
//! it when they close it. That is process work, not window work, so it lives here, where
//! it is tested, and the shell is left with the three lines that call it.
//!
//! A store holds a lock while a server uses it ([`in_use`]), so a second shell on the
//! same store finds the first rather than starting a server that would refuse to run.
//! What the server says while it starts is kept line by line ([`Log`]) and shown to the
//! person, because a server that will not start must say why where they can read it.

use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::{ControlError, ControlResult};

/// How long to wait for a server to say where it listens before giving up on it.
pub const PATIENCE: Duration = Duration::from_secs(20);

/// How many lines of the server's own output are kept for the person to read.
pub const LINES: usize = 500;

/// The last lines a server wrote, oldest first.
#[derive(Debug, Default)]
pub struct Log {
    lines: VecDeque<String>,
    limit: usize,
}

impl Log {
    /// A log that keeps the last `limit` lines.
    #[must_use]
    pub fn new(limit: usize) -> Self {
        Self { lines: VecDeque::new(), limit: limit.max(1) }
    }

    /// Adds a line, dropping the oldest when the log is full.
    pub fn push(&mut self, line: impl Into<String>) {
        if self.lines.len() == self.limit {
            self.lines.pop_front();
        }
        self.lines.push_back(line.into());
    }

    /// The lines, oldest first.
    #[must_use]
    pub fn lines(&self) -> Vec<String> {
        self.lines.iter().cloned().collect()
    }

    /// The lines as one piece of text.
    #[must_use]
    pub fn text(&self) -> String {
        self.lines().join("\n")
    }

    /// How many lines are kept.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lines.len()
    }

    /// Whether the server has said nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
}

/// A log several threads read and one writes.
pub type Shared = Arc<Mutex<Log>>;

/// The address in a line such as `gmx-control listens at http://127.0.0.1:8791, the
/// token is in …`. `None` when the line says something else.
#[must_use]
pub fn address_of_line(line: &str) -> Option<SocketAddr> {
    let after = line.split("http://").nth(1)?;
    let end = after.find(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == ':'))?;
    after.get(..end)?.parse().ok()
}

/// Whether a server is already using this store.
///
/// # Errors
/// `Internal` when the lock file cannot be opened, which usually means the directory
/// cannot be written.
pub fn in_use(store: &Path) -> ControlResult<bool> {
    let path = store.join("lock");
    if !path.exists() {
        return Ok(false);
    }
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .map_err(crate::failed("open", &path))?;
    match file.try_lock() {
        Ok(()) => {
            // Nobody held it; let go at once so the server we start can take it.
            drop(file);
            Ok(false)
        }
        Err(std::fs::TryLockError::WouldBlock) => Ok(true),
        Err(std::fs::TryLockError::Error(e)) => Err(crate::failed("lock", &path)(e)),
    }
}

/// The token of a store, which a client must show on every request.
///
/// # Errors
/// `NotFound` when the store has no token yet, which means no server has ever used it.
pub fn token_of(store: &Path) -> ControlResult<String> {
    let path = store.join("token");
    let token = std::fs::read_to_string(&path)
        .map_err(|_| ControlError::NotFound(format!("{} has no token yet", path.display())))?;
    Ok(token.trim().to_owned())
}

/// A server that is already serving `store`, when one is.
///
/// A shell that was killed leaves its server running and the store locked. Rather than
/// tell the person that their own store is in use, this looks for that server on the
/// ports a shell uses and proves, with the store's own token, that what answers is it.
#[must_use]
pub fn find_running(store: &Path, ports: &[u16]) -> Option<SocketAddr> {
    for port in ports {
        let address = format!("127.0.0.1:{port}");
        let client = crate::client::Client::of_store(&address, store).ok()?;
        if client.system().is_ok() {
            return address.parse().ok();
        }
    }
    None
}

/// What to run to serve `store` at `address`.
#[must_use]
pub fn arguments(store: &Path, address: SocketAddr, packs: Option<&Path>) -> Vec<String> {
    let mut args = vec![
        "--store".to_owned(),
        store.display().to_string(),
        "--listen".to_owned(),
        address.to_string(),
    ];
    if let Some(packs) = packs {
        args.push("--packs".to_owned());
        args.push(packs.display().to_string());
    }
    args
}

/// A server this program started.
#[derive(Debug)]
pub struct Server {
    child: Child,
    log: Shared,
    address: SocketAddr,
    token: String,
    store: PathBuf,
}

impl Server {
    /// Runs `program` with `args`, waits until it says where it listens, and reads the
    /// token of `store`.
    ///
    /// # Errors
    /// `Internal` when the program cannot be run, `BadRequest` when it ends or says
    /// nothing about an address within [`PATIENCE`]; in both cases the message carries
    /// what the program said, because that is where the reason is.
    pub fn start(program: &Path, args: &[String], store: &Path) -> ControlResult<Self> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                ControlError::Internal(format!("cannot run {}: {e}", program.display()))
            })?;
        let log: Shared = Arc::new(Mutex::new(Log::new(LINES)));
        for stream in [
            child.stderr.take().map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
            child.stdout.take().map(|s| Box::new(s) as Box<dyn std::io::Read + Send>),
        ]
        .into_iter()
        .flatten()
        {
            let log = Arc::clone(&log);
            std::thread::spawn(move || {
                for line in BufReader::new(stream).lines().map_while(Result::ok) {
                    write(&log).push(line);
                }
            });
        }
        let until = Instant::now() + PATIENCE;
        loop {
            let seen = write(&log).lines().iter().find_map(|l| address_of_line(l));
            if let Some(address) = seen {
                let token = token_of(store)?;
                return Ok(Self { child, log, address, token, store: store.to_owned() });
            }
            if let Ok(Some(status)) = child.try_wait() {
                // Let the reader threads finish the lines it wrote before it ended: the
                // reason it ended is in them.
                std::thread::sleep(Duration::from_millis(50));
                let said = write(&log).text();
                return Err(ControlError::BadRequest(format!(
                    "the server ended at once ({status}):\n{said}"
                )));
            }
            if Instant::now() >= until {
                let said = write(&log).text();
                let _ = child.kill();
                return Err(ControlError::BadRequest(format!(
                    "the server did not say where it listens within {} seconds:\n{said}",
                    PATIENCE.as_secs()
                )));
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    /// Where it listens.
    #[must_use]
    pub fn address(&self) -> SocketAddr {
        self.address
    }

    /// The token a client must show it.
    #[must_use]
    pub fn token(&self) -> &str {
        &self.token
    }

    /// The store it serves.
    #[must_use]
    pub fn store(&self) -> &Path {
        &self.store
    }

    /// What it has said so far, oldest line first.
    #[must_use]
    pub fn log(&self) -> Vec<String> {
        write(&self.log).lines()
    }

    /// Whether it is still running.
    pub fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Ends it and waits for it.
    ///
    /// Runs it has started go on without it: a run writes its own checkpoint, and the
    /// next server finds it. Nothing here cancels a person's work.
    ///
    /// # Errors
    /// `Internal` when the process cannot be ended or waited for.
    pub fn stop(mut self) -> ControlResult<()> {
        let internal = |e: std::io::Error| ControlError::Internal(e.to_string());
        if self.child.try_wait().map_err(internal)?.is_some() {
            return Ok(());
        }
        self.child.kill().map_err(internal)?;
        self.child.wait().map_err(internal)?;
        Ok(())
    }
}

/// The log, even when a thread that held it panicked: a lost line is not worth losing
/// the server over.
fn write(log: &Shared) -> std::sync::MutexGuard<'_, Log> {
    log.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A directory of its own that goes away with the test. No dependency for this:
    /// adding one would need an ADR, and this is eight lines.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(what: &str) -> Self {
            let name = format!(
                "gmx-control-{what}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            );
            let path = std::env::temp_dir()
                .join(name.replace(|c: char| !c.is_alphanumeric() && c != '-', ""));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("a directory");
            // A store must belong to its owner alone, as the store itself checks.
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700))
                    .expect("a directory of our own");
            }
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A program that behaves as the server does, without being it.
    fn pretend(script: &str) -> (PathBuf, Vec<String>) {
        (PathBuf::from("/bin/sh"), vec!["-c".to_owned(), script.to_owned()])
    }

    fn store_with_token(what: &str) -> Scratch {
        let dir = Scratch::new(what);
        std::fs::write(dir.path().join("token"), format!("{}\n", "a".repeat(64))).expect("a token");
        dir
    }

    #[test]
    fn the_address_is_read_from_the_line_the_server_writes() {
        let line = "gmx-control listens at http://127.0.0.1:8791, the token is in /s/token";
        assert_eq!(address_of_line(line), Some("127.0.0.1:8791".parse().expect("an address")));
    }

    #[test]
    fn a_line_about_something_else_holds_no_address() {
        assert_eq!(address_of_line("workflow packs from packs"), None);
    }

    #[test]
    fn a_log_keeps_the_last_lines_and_no_more() {
        let mut log = Log::new(3);
        for i in 0..5 {
            log.push(format!("line {i}"));
        }
        assert_eq!(log.lines(), ["line 2", "line 3", "line 4"]);
        assert_eq!(log.len(), 3);
    }

    #[test]
    fn a_store_nobody_uses_is_free() {
        let dir = Scratch::new("free");
        assert!(!in_use(dir.path()).expect("an answer"));
    }

    #[test]
    fn a_store_a_server_holds_is_in_use() {
        let dir = Scratch::new("locked");
        let store = crate::store::Store::open(dir.path()).expect("a store");
        assert!(in_use(dir.path()).expect("an answer"));
        drop(store);
        assert!(!in_use(dir.path()).expect("an answer"));
    }

    #[test]
    fn nothing_is_found_where_no_server_listens() {
        let dir = store_with_token("none");
        // Ports nothing of ours uses; an answer here would have to prove the token.
        assert_eq!(find_running(dir.path(), &[8721, 8722]), None);
    }

    #[test]
    fn a_store_without_a_token_says_so_rather_than_answering_with_nothing() {
        let dir = Scratch::new("no-token");
        let error = token_of(dir.path()).expect_err("no token");
        assert!(format!("{error}").contains("no token yet"), "{error}");
    }

    #[test]
    fn the_arguments_name_the_store_the_address_and_the_packs() {
        let args = arguments(
            Path::new("/tmp/store"),
            "127.0.0.1:8790".parse().expect("an address"),
            Some(Path::new("/tmp/packs")),
        );
        assert_eq!(
            args,
            ["--store", "/tmp/store", "--listen", "127.0.0.1:8790", "--packs", "/tmp/packs"]
        );
    }

    #[test]
    fn a_server_that_says_where_it_listens_is_taken_up_with_its_token() {
        let dir = store_with_token("start");
        let (program, args) = pretend(
            "echo 'gmx-control listens at http://127.0.0.1:8899, the token is in t' >&2; \
             sleep 30",
        );
        let mut server = Server::start(&program, &args, dir.path()).expect("a server");
        assert_eq!(server.address().port(), 8899);
        assert_eq!(server.token(), "a".repeat(64));
        assert!(server.alive());
        server.stop().expect("it stops");
    }

    #[test]
    fn a_server_that_ends_at_once_is_reported_with_what_it_said() {
        let dir = store_with_token("ended");
        let (program, args) = pretend("echo 'the store is already in use' >&2; exit 1");
        let error = Server::start(&program, &args, dir.path()).expect_err("it ended");
        let text = format!("{error}");
        assert!(text.contains("already in use"), "{text}");
    }

    #[test]
    fn a_program_that_is_not_there_is_refused_with_its_name() {
        let dir = store_with_token("missing");
        let error =
            Server::start(Path::new("/no/such/program"), &[], dir.path()).expect_err("no program");
        assert!(format!("{error}").contains("/no/such/program"), "{error}");
    }

    #[test]
    fn what_the_server_said_can_be_read_while_it_runs() {
        let dir = store_with_token("log");
        let (program, args) = pretend(
            "echo 'gmx-control listens at http://127.0.0.1:8898, t' >&2; \
             echo 'workflow packs from packs' >&2; sleep 30",
        );
        let server = Server::start(&program, &args, dir.path()).expect("a server");
        // The second line may arrive after the first was seen; both are kept.
        std::thread::sleep(Duration::from_millis(200));
        let log = server.log();
        assert!(log.iter().any(|l| l.contains("listens at")), "{log:?}");
        server.stop().expect("it stops");
    }

    #[test]
    fn a_server_that_has_already_ended_stops_without_an_error() {
        let dir = store_with_token("gone");
        let (program, args) =
            pretend("echo 'gmx-control listens at http://127.0.0.1:8897, t' >&2; sleep 1");
        let mut server = Server::start(&program, &args, dir.path()).expect("a server");
        std::thread::sleep(Duration::from_millis(1400));
        assert!(!server.alive(), "the pretend server ends by itself");
        server.stop().expect("it stops");
    }
}
