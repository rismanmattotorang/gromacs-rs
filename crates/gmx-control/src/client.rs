// SPDX-License-Identifier: LGPL-2.1-or-later
//! Talks to a server, one request at a time on the calling thread.

use std::io::{BufRead, BufReader, Read};
use std::net::SocketAddr;
use std::path::Path;

use serde::de::DeserializeOwned;
use ureq::http::Response;
use ureq::{Agent, Body, SendBody};

use crate::api::{
    Artefact, Event, Fork, FromManifest, Job, Manifest, NewJob, NewWorkflow, Problem, System,
    WorkflowDetail, WorkflowSummary,
};
use crate::server::{proof, proof_key};
use crate::store::{random_name, read_token};
use crate::{ControlError, ControlResult};

/// A connection to a server.
#[derive(Debug, Clone)]
pub struct Client {
    agent: Agent,
    base: String,
    token: String,
    /// The address is one of this machine.
    local: bool,
}

fn broken(e: impl std::fmt::Display) -> ControlError {
    ControlError::Internal(format!("the server does not answer as expected: {e}"))
}

impl Client {
    /// Talks to the server at `address` (`127.0.0.1:8790`), which must be one of this machine,
    /// as the token travels in the clear.
    #[must_use]
    pub fn new(address: &str, token: &str) -> Self {
        // A proxy has no business with the loopback device, and must not see the token.
        let config = Agent::config_builder().http_status_as_error(false).proxy(None);
        let agent = config.build().new_agent();
        let local = address.parse::<SocketAddr>().is_ok_and(|a| a.ip().is_loopback());
        Self { agent, base: format!("http://{address}/v1"), token: token.to_owned(), local }
    }

    /// Talks to the server of the store `root` on this machine.
    ///
    /// # Errors
    /// If the token cannot be read.
    pub fn of_store(address: &str, root: &Path) -> ControlResult<Self> {
        Ok(Self::new(address, &read_token(root)?))
    }

    /// Makes sure that the one who listens knows the token before it is sent there. While the
    /// server is down, any user of the machine can take its address.
    fn know_server(&self) -> ControlResult<()> {
        if !self.local {
            return Err(ControlError::BadRequest(
                "the address of the server is not one of this machine, such as 127.0.0.1:8790; \
                 use a tunnel (ssh -L) to reach another one"
                    .to_owned(),
            ));
        }
        let challenge = random_name()?;
        let address = format!("{}/hello/{challenge}", self.base);
        let answer = self
            .agent
            .get(address)
            .call()
            .and_then(|mut a| a.body_mut().read_to_string())
            .map_err(|e| ControlError::Internal(format!("cannot reach {}: {e}", self.base)))?;
        if answer == proof(&proof_key(&self.token), &challenge) {
            return Ok(());
        }
        Err(ControlError::BadRequest(format!(
            "what listens at {} is not the server of this token",
            self.base
        )))
    }

    fn request(&self, method: &str, path: &str, body: &[u8]) -> ControlResult<Response<Body>> {
        self.know_server()?;
        let request = ureq::http::Request::builder()
            .method(method)
            .uri(format!("{}{path}", self.base))
            .header("Authorization", format!("Bearer {}", self.token));
        let answer = if body.is_empty() {
            request.body(SendBody::none()).map_err(broken).map(|r| self.agent.run(r))
        } else {
            request.body(body).map_err(broken).map(|r| self.agent.run(r))
        };
        let answer = answer?
            .map_err(|e| ControlError::Internal(format!("cannot reach {}: {e}", self.base)))?;
        let status = answer.status().as_u16();
        if answer.status().is_success() {
            return Ok(answer);
        }
        let problem = answer.into_body().read_to_string().unwrap_or_default();
        let error = serde_json::from_str(&problem).map_or(problem, |p: Problem| p.error);
        Err(match status {
            404 => ControlError::NotFound(error),
            409 => ControlError::Conflict(error),
            400..500 => ControlError::BadRequest(error),
            _ => ControlError::Internal(error),
        })
    }

    fn json<T: DeserializeOwned>(&self, method: &str, path: &str, body: &[u8]) -> ControlResult<T> {
        let answer = self.request(method, path, body)?;
        serde_json::from_reader(answer.into_body().into_reader()).map_err(broken)
    }

    /// The machine of the server.
    ///
    /// # Errors
    /// If the server cannot be reached or refuses; so for all that follow.
    pub fn system(&self) -> ControlResult<System> {
        self.json("GET", "/system", &[])
    }

    /// Sends a file.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn upload(&self, bytes: &[u8]) -> ControlResult<Artefact> {
        self.json("POST", "/artefacts", bytes)
    }

    /// Gets a file.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn download(&self, hash: &str) -> ControlResult<impl Read + use<>> {
        Ok(self.request("GET", &format!("/artefacts/{hash}"), &[])?.into_body().into_reader())
    }

    /// All jobs, the newest first.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn jobs(&self) -> ControlResult<Vec<Job>> {
        self.json("GET", "/jobs", &[])
    }

    /// One job.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn job(&self, id: i64) -> ControlResult<Job> {
        self.json("GET", &format!("/jobs/{id}"), &[])
    }

    /// Puts a job into the queue.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn submit(&self, new: &NewJob) -> ControlResult<Job> {
        self.json("POST", "/jobs", &serde_json::to_vec(new).map_err(broken)?)
    }

    /// The manifest of a job.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn manifest(&self, id: i64) -> ControlResult<Manifest> {
        self.json("GET", &format!("/jobs/{id}/manifest"), &[])
    }

    /// Runs again what a manifest describes.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn resubmit(&self, from: &FromManifest) -> ControlResult<Job> {
        self.json("POST", "/jobs", &serde_json::to_vec(from).map_err(broken)?)
    }

    /// Starts a workflow from a pack and a person's answers.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn start_workflow(&self, new: &NewWorkflow) -> ControlResult<WorkflowDetail> {
        self.json("POST", "/workflows", &serde_json::to_vec(new).map_err(broken)?)
    }

    /// Every workflow, the newest first.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn workflows(&self) -> ControlResult<Vec<WorkflowSummary>> {
        self.json("GET", "/workflows", &[])
    }

    /// One workflow with its steps, moved along first.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn workflow(&self, id: i64) -> ControlResult<WorkflowDetail> {
        self.json("GET", &format!("/workflows/{id}"), &[])
    }

    /// Ends a job.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn cancel(&self, id: i64) -> ControlResult<Job> {
        self.json("DELETE", &format!("/jobs/{id}"), &[])
    }

    /// Lets a job write a checkpoint.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn checkpoint(&self, id: i64) -> ControlResult<Job> {
        self.json("POST", &format!("/jobs/{id}/checkpoint"), &[])
    }

    /// Makes a new job from the last checkpoint of another.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn fork(&self, id: i64, fork: &Fork) -> ControlResult<Job> {
        self.json("POST", &format!("/jobs/{id}/fork"), &serde_json::to_vec(fork).map_err(broken)?)
    }

    /// Events of a job until it ends. The iterator waits for them.
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn events(
        &self,
        id: i64,
        after: Option<i64>,
    ) -> ControlResult<impl Iterator<Item = ControlResult<Event>> + use<>> {
        let after = after.map_or_else(String::new, |step| format!("?after={step}"));
        let answer = self.request("GET", &format!("/jobs/{id}/events{after}"), &[])?;
        // Each event is one line of data; other lines are empty or keep the connection alive.
        let lines = BufReader::new(answer.into_body().into_reader()).lines();
        Ok(lines.filter_map(|line| match line {
            Ok(line) => line
                .strip_prefix("data:")
                .map(|data| serde_json::from_str(data.trim_start()).map_err(broken)),
            Err(e) => Some(Err(broken(e))),
        }))
    }

    /// Frames of the compressed trajectory ([`crate::api::FRAME_MAGIC`]).
    ///
    /// # Errors
    /// See [`Self::system`].
    pub fn frames(&self, id: i64, query: &str) -> ControlResult<impl Read + use<>> {
        let path = format!("/jobs/{id}/frames?{query}");
        Ok(self.request("GET", &path, &[])?.into_body().into_reader())
    }
}
