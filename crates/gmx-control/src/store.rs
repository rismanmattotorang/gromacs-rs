// SPDX-License-Identifier: LGPL-2.1-or-later
//! What the server remembers: jobs in a SQLite database, and files by the hash of their content.
//!
//! ```text
//! store/
//!   token             what a client must show (only the owner can read it)
//!   jobs.sqlite
//!   artefacts/<hash>  files, never changed
//!   jobs/<id>/        what a run reads and writes: run.tpr, run.log, run.edr, …
//! ```

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, Row, params};

use crate::api::{Artefact, Job, JobState, Output};
use crate::{ControlError, ControlResult, failed};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    state TEXT NOT NULL,
    tpr TEXT NOT NULL,
    engine TEXT NOT NULL,
    threads INTEGER,
    atoms INTEGER NOT NULL,
    nsteps INTEGER NOT NULL,
    timestep TEXT NOT NULL,
    parent INTEGER REFERENCES jobs(id),
    created INTEGER NOT NULL,
    started INTEGER,
    ended INTEGER,
    error TEXT,
    outputs TEXT NOT NULL DEFAULT '[]',
    pid INTEGER
) STRICT;";

/// Version of the tables, in `user_version` of the database.
const VERSION: i64 = 1;

/// What is known of a job when it is made.
#[derive(Debug, Clone)]
pub struct Draft {
    /// Its name.
    pub name: String,
    /// Hash of the run input file.
    pub tpr: String,
    /// Hash of the program.
    pub engine: String,
    /// Threads, if given.
    pub threads: Option<u32>,
    /// Number of atoms.
    pub atoms: i64,
    /// Number of steps.
    pub nsteps: i64,
    /// Length of a step (ps).
    pub timestep: String,
    /// The job that it goes on from.
    pub parent: Option<i64>,
}

/// The directory of the server.
#[derive(Debug)]
pub struct Store {
    root: PathBuf,
    db: Mutex<Connection>,
}

/// Seconds since 1970.
fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

/// Whether `s` can be a hash. Only such names become names of files.
fn is_hash(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The hash of a file.
///
/// # Errors
/// If the file cannot be read.
pub fn hash_file(path: &Path) -> ControlResult<Artefact> {
    let mut file = File::open(path).map_err(failed("open", path))?;
    let (mut hasher, mut size) = (blake3::Hasher::new(), 0);
    let mut buffer = vec![0; 1 << 16];
    loop {
        let n = file.read(&mut buffer).map_err(failed("read", path))?;
        if n == 0 {
            return Ok(Artefact { hash: hasher.finalize().to_hex().to_string(), size });
        }
        hasher.update(&buffer[..n]);
        size += n as u64;
    }
}

/// A file that only its owner can read, and that must not exist.
fn private_file(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

fn random_name() -> ControlResult<String> {
    let mut bytes = [0; 32];
    getrandom::fill(&mut bytes)
        .map_err(|e| ControlError::Internal(format!("no random numbers: {e}")))?;
    Ok(blake3::Hash::from_bytes(bytes).to_hex().to_string())
}

fn job_of_row(row: &Row<'_>) -> rusqlite::Result<Job> {
    let wrong = |column: usize, e: Box<dyn std::error::Error + Send + Sync>| {
        rusqlite::Error::FromSqlConversionFailure(column, rusqlite::types::Type::Text, e)
    };
    let state: String = row.get("state")?;
    let outputs: String = row.get("outputs")?;
    Ok(Job {
        id: row.get("id")?,
        name: row.get("name")?,
        state: JobState::from_name(&state)
            .ok_or_else(|| wrong(2, format!("unknown state {state}").into()))?,
        tpr: row.get("tpr")?,
        engine: row.get("engine")?,
        threads: row.get("threads")?,
        atoms: row.get("atoms")?,
        nsteps: row.get("nsteps")?,
        timestep: row.get("timestep")?,
        parent: row.get("parent")?,
        created: row.get("created")?,
        started: row.get("started")?,
        ended: row.get("ended")?,
        error: row.get("error")?,
        outputs: serde_json::from_str(&outputs).map_err(|e| wrong(14, e.into()))?,
    })
}

impl Store {
    /// Opens the store in `root` and makes what is missing.
    ///
    /// # Errors
    /// If the directory or the database cannot be used, or is from a newer version.
    pub fn open(root: &Path) -> ControlResult<Self> {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        for dir in [root.to_owned(), root.join("artefacts"), root.join("jobs")] {
            builder.create(&dir).map_err(failed("make", &dir))?;
        }
        let root = root.canonicalize().map_err(failed("find", root))?;
        let token = root.join("token");
        if !token.exists() {
            let mut file = private_file(&token).map_err(failed("make", &token))?;
            file.write_all(random_name()?.as_bytes()).map_err(failed("write", &token))?;
        }
        let db = Connection::open(root.join("jobs.sqlite"))?;
        db.busy_timeout(std::time::Duration::from_secs(5))?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        db.pragma_update(None, "foreign_keys", true)?;
        match db.pragma_query_value(None, "user_version", |r| r.get::<_, i64>(0))? {
            0 => {
                db.execute_batch(SCHEMA)?;
                db.pragma_update(None, "user_version", VERSION)?;
            }
            VERSION => {}
            v => {
                return Err(ControlError::Internal(format!(
                    "the store {} has version {v}, this program knows {VERSION}",
                    root.display()
                )));
            }
        }
        Ok(Self { root, db: Mutex::new(db) })
    }

    /// A statement either happens or does not, so the database is fine after a panic.
    fn db(&self) -> MutexGuard<'_, Connection> {
        self.db.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What clients must show.
    ///
    /// # Errors
    /// If the file cannot be read or is empty.
    pub fn token(&self) -> ControlResult<String> {
        read_token(&self.root)
    }

    /// The directory of a job.
    #[must_use]
    pub fn job_dir(&self, id: i64) -> PathBuf {
        self.root.join("jobs").join(id.to_string())
    }

    /// Keeps `bytes`.
    ///
    /// # Errors
    /// If they cannot be written.
    pub fn put(&self, bytes: &[u8]) -> ControlResult<Artefact> {
        let hash = blake3::hash(bytes).to_hex().to_string();
        let artefact = Artefact { hash, size: bytes.len() as u64 };
        self.place(&artefact, |path| {
            let mut file = private_file(path)?;
            file.write_all(bytes)?;
            file.sync_all()
        })?;
        Ok(artefact)
    }

    /// Keeps a copy of a file.
    ///
    /// # Errors
    /// If it cannot be read, or changes at the same time.
    pub fn put_file(&self, path: &Path) -> ControlResult<Artefact> {
        let artefact = hash_file(path)?;
        self.place(&artefact, |to| fs::copy(path, to).map(|_| ()))?;
        Ok(artefact)
    }

    /// Writes under another name first, so that a file with the name of a hash is complete.
    fn place(
        &self,
        artefact: &Artefact,
        write: impl FnOnce(&Path) -> std::io::Result<()>,
    ) -> ControlResult<()> {
        let path = self.root.join("artefacts").join(&artefact.hash);
        if path.exists() {
            return Ok(());
        }
        let part = path.with_file_name(format!("{}.part", random_name()?));
        let written = write(&part).map_err(failed("write", &part)).and_then(|()| {
            if hash_file(&part)?.hash == artefact.hash {
                fs::rename(&part, &path).map_err(failed("write", &path))
            } else {
                Err(ControlError::Internal("a file changed while it was copied".to_owned()))
            }
        });
        if written.is_err() {
            let _ = fs::remove_file(&part);
        }
        written
    }

    /// The path of a file by its hash.
    ///
    /// # Errors
    /// `BadRequest` for what is no hash, `NotFound` if there is no such file.
    pub fn artefact(&self, hash: &str) -> ControlResult<PathBuf> {
        if !is_hash(hash) {
            return Err(ControlError::BadRequest(format!("{hash:?} is not a BLAKE3 hash")));
        }
        let path = self.root.join("artefacts").join(hash);
        if path.is_file() {
            Ok(path)
        } else {
            Err(ControlError::NotFound(format!("there is no file {hash}")))
        }
    }

    /// Makes a job. `prepare` fills its directory; the job exists only if that succeeds.
    ///
    /// # Errors
    /// Those of the database, the directory, and `prepare`.
    pub fn add(
        &self,
        draft: &Draft,
        prepare: impl FnOnce(&Path) -> ControlResult<()>,
    ) -> ControlResult<Job> {
        let mut db = self.db();
        let transaction = db.transaction()?;
        transaction.execute(
            "INSERT INTO jobs (name, state, tpr, engine, threads, atoms, nsteps, timestep, \
             parent, created) VALUES (?1, 'queued', ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                draft.name,
                draft.tpr,
                draft.engine,
                draft.threads,
                draft.atoms,
                draft.nsteps,
                draft.timestep,
                draft.parent,
                now()
            ],
        )?;
        let id = transaction.last_insert_rowid();
        let dir = self.job_dir(id);
        fs::create_dir(&dir).map_err(failed("make", &dir))?;
        let done = prepare(&dir).and_then(|()| Ok(transaction.commit()?));
        drop(db);
        if let Err(e) = done {
            let _ = fs::remove_dir_all(&dir);
            return Err(e);
        }
        self.job(id)
    }

    /// A job by its number.
    ///
    /// # Errors
    /// `NotFound`, and those of the database.
    pub fn job(&self, id: i64) -> ControlResult<Job> {
        self.db()
            .query_row("SELECT * FROM jobs WHERE id = ?1", [id], job_of_row)
            .optional()?
            .ok_or_else(|| ControlError::NotFound(format!("there is no job {id}")))
    }

    /// All jobs, the newest first.
    ///
    /// # Errors
    /// Those of the database.
    pub fn jobs(&self) -> ControlResult<Vec<Job>> {
        let db = self.db();
        let mut statement = db.prepare("SELECT * FROM jobs ORDER BY id DESC")?;
        let jobs = statement.query_map([], job_of_row)?.collect::<Result<_, _>>()?;
        Ok(jobs)
    }

    /// The job that waits longest.
    ///
    /// # Errors
    /// Those of the database.
    pub fn next_queued(&self) -> ControlResult<Option<Job>> {
        let query = "SELECT * FROM jobs WHERE state = 'queued' ORDER BY id LIMIT 1";
        Ok(self.db().query_row(query, [], job_of_row).optional()?)
    }

    /// Jobs that run, with their process.
    ///
    /// # Errors
    /// Those of the database.
    pub fn running(&self) -> ControlResult<Vec<(i64, Option<i32>)>> {
        let db = self.db();
        let mut statement = db.prepare("SELECT id, pid FROM jobs WHERE state = 'running'")?;
        let jobs = statement.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(jobs.collect::<Result<_, _>>()?)
    }

    /// Notes that a job runs as process `pid`.
    ///
    /// # Errors
    /// Those of the database.
    pub fn set_running(&self, id: i64, pid: Option<i32>) -> ControlResult<()> {
        self.db().execute(
            "UPDATE jobs SET state = 'running', pid = ?2, started = ?3 WHERE id = ?1",
            params![id, pid, now()],
        )?;
        Ok(())
    }

    /// Cancels a job that waits; `false` if it does not wait.
    ///
    /// # Errors
    /// Those of the database.
    pub fn cancel_queued(&self, id: i64) -> ControlResult<bool> {
        let changed = self.db().execute(
            "UPDATE jobs SET state = 'cancelled', ended = ?2 WHERE id = ?1 AND state = 'queued'",
            params![id, now()],
        )?;
        Ok(changed == 1)
    }

    /// Notes how a job ended and what it wrote.
    ///
    /// # Errors
    /// Those of the database.
    pub fn set_ended(
        &self,
        id: i64,
        state: JobState,
        error: Option<&str>,
        outputs: &[Output],
    ) -> ControlResult<()> {
        let outputs = serde_json::to_string(outputs)
            .map_err(|e| ControlError::Internal(format!("cannot write JSON: {e}")))?;
        self.db().execute(
            "UPDATE jobs SET state = ?2, error = ?3, outputs = ?4, ended = ?5, pid = NULL \
             WHERE id = ?1",
            params![id, state.name(), error, outputs, now()],
        )?;
        Ok(())
    }
}

/// The token in the store at `root`, for a client on the same machine.
///
/// # Errors
/// If the file cannot be read or is empty.
pub fn read_token(root: &Path) -> ControlResult<String> {
    let path = root.join("token");
    let token = fs::read_to_string(&path).map_err(failed("read", &path))?;
    let token = token.trim();
    if token.is_empty() {
        return Err(ControlError::Internal(format!("{} is empty", path.display())));
    }
    Ok(token.to_owned())
}
