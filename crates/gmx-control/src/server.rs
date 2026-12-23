// SPDX-License-Identifier: LGPL-2.1-or-later
//! Answers requests ([`crate::api`] lists them).

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{self, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::ReceiverStream;

use crate::api::{
    AnalysisAnswer, AnalysisKind, Artefact, Event, Fork, FromManifest, Job, Manifest, NewAnalysis,
    NewJob, NewPlan, NewSelection, NewWorkflow, ObservedTerm, Problem, Selected, System, Word,
    WorkflowDetail, WorkflowPack, WorkflowPlan, WorkflowSummary,
};
use crate::gate::{Gate, Guarded};
use crate::runner::Runner;
use crate::store::Store;
use crate::structure::{self, Atoms, Structure};
use crate::watch::{FrameRange, Watcher, frames};
use crate::{ControlError, ControlResult};

/// Largest file that can be sent; the input of a system of 12 million atoms has half of it.
const MAX_UPLOAD: usize = 1 << 30;

/// Files that are received at the same time, as each is in memory until it is complete.
const UPLOADS: usize = 2;

/// Longest selection a request may carry; a selection a person writes is far shorter.
const MAX_SELECTION: usize = 8 * 1024;

use crate::analyses::MAX_FRAMES;

/// Time between looks at the files of a run.
const POLL: Duration = Duration::from_millis(250);

struct App {
    store: Arc<Store>,
    runner: Arc<Runner>,
    /// Hash of the token; hashes are compared in constant time.
    token: blake3::Hash,
    /// What shows clients that the server knows the token, see [`proof`].
    proof: [u8; 32],
    uploads: Semaphore,
    /// Starts workflows and moves them along.
    conductor: crate::conductor::Conductor,
    /// The workflow packs this server was started with; empty when it was given none.
    packs: Vec<gmx_workflows::Pack>,
}

/// The key of the answers to `/v1/hello`.
pub(crate) fn proof_key(token: &str) -> [u8; 32] {
    blake3::derive_key("gromacs-rs gmx-control 2026-12-23 proof of the server", token.as_bytes())
}

/// The answer to the challenge of a client, which only one who knows the token can give.
pub(crate) fn proof(key: &[u8; 32], challenge: &str) -> String {
    blake3::keyed_hash(key, challenge.as_bytes()).to_hex().to_string()
}

type Shared = State<Arc<App>>;

impl IntoResponse for ControlError {
    fn into_response(self) -> Response {
        let status = match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::Conflict(_) => StatusCode::CONFLICT,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (status, Json(Problem { error: self.to_string() })).into_response()
    }
}

/// Runs what waits for files or the database where it does not hold up other requests.
async fn blocking<T: Send + 'static>(
    app: Arc<App>,
    work: impl FnOnce(&App) -> ControlResult<T> + Send + 'static,
) -> ControlResult<T> {
    tokio::task::spawn_blocking(move || work(&app))
        .await
        .map_err(|e| ControlError::Internal(format!("a request failed: {e}")))?
}

/// The answers to requests. Runs the jobs of `runner` too, which needs a runtime.
///
/// # Errors
/// If the store has no token.
pub fn router(
    store: Arc<Store>,
    runner: Arc<Runner>,
    packs: Option<&std::path::Path>,
) -> ControlResult<Router> {
    let token = store.token()?;
    let (token, proof) = (blake3::hash(token.as_bytes()), proof_key(&token));
    tokio::spawn(Arc::clone(&runner).schedule());
    // A pack that does not hold together stops the server here, with its file named,
    // rather than at the moment somebody tries to run it.
    let packs = match packs {
        Some(root) => gmx_workflows::read_all(root)
            .map_err(|e| ControlError::Internal(format!("the packs: {e}")))?,
        None => Vec::new(),
    };
    let conductor = crate::conductor::Conductor::new(Arc::clone(&store), Arc::clone(&runner));
    let app = Arc::new(App {
        store,
        runner,
        token,
        proof,
        uploads: Semaphore::new(UPLOADS),
        conductor,
        packs,
    });
    let api = Router::new()
        .route("/v1/system", get(system))
        .route("/v1/artefacts", post(upload))
        .route("/v1/artefacts/{hash}", get(download))
        .route("/v1/jobs", get(jobs).post(submit))
        .route("/v1/jobs/{id}", get(job).delete(cancel))
        .route("/v1/jobs/{id}/checkpoint", post(checkpoint))
        .route("/v1/jobs/{id}/fork", post(fork))
        .route("/v1/jobs/{id}/events", get(events))
        .route("/v1/jobs/{id}/frames", get(job_frames))
        .route("/v1/jobs/{id}/structure", get(job_structure))
        .route("/v1/jobs/{id}/report", get(job_report))
        .route("/v1/jobs/{id}/manifest", get(job_manifest))
        .route("/v1/jobs/{id}/observables", get(job_observables))
        .route("/v1/structures/{hash}", get(structure))
        .route("/v1/select", post(select_atoms))
        .route("/v1/select/vocabulary", get(select_vocabulary))
        .route("/v1/packs", get(workflow_packs))
        .route("/v1/workflows/plan", post(plan_workflow))
        .route("/v1/workflows", get(workflows).post(start_workflow))
        .route("/v1/workflows/{id}", get(workflow))
        .route("/v1/analyses", get(analysis_kinds).post(run_analysis))
        // An address under `/v1/` that this server does not have is still answered behind
        // the token: a caller without it learns nothing, not even which addresses exist.
        .route(
            "/v1/{*rest}",
            any(async || ControlError::NotFound("there is no such address".to_owned())),
        )
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .layer(middleware::from_fn_with_state(Arc::clone(&app), authorize));
    Ok(Router::new()
        .merge(api)
        // Before anything is sent to the server, so without the token.
        .route("/v1/hello/{challenge}", get(hello))
        // Anything else is the front end, when this program carries it. The page holds no
        // data of the person and asks for the token itself; every request it then makes
        // carries it and goes through the middleware above.
        .fallback(async |request: Request| {
            let path = request.uri().path().to_owned();
            if path.starts_with("/v1") || path.starts_with("/mcp") {
                return ControlError::NotFound("there is no such address".to_owned())
                    .into_response();
            }
            crate::studio::serve(&path)
        })
        .with_state(app))
}

/// Answers requests that arrive at `listener` with `router`. Ends only with an error.
///
/// # Errors
/// Those of the network.
pub async fn serve(listener: TcpListener, router: Router) -> std::io::Result<()> {
    let service = router.into_make_service_with_connect_info::<Gate>();
    axum::serve(Guarded::new(listener), service).await
}

async fn hello(State(app): Shared, Path(challenge): Path<String>) -> ControlResult<String> {
    if challenge.len() != 64 {
        return Err(ControlError::BadRequest("a challenge has 64 characters".to_owned()));
    }
    Ok(proof(&app.proof, &challenge))
}

/// Listens at `address`.
///
/// # Errors
/// `BadRequest` for an address that other devices can reach: the token would travel in the
/// clear.
pub async fn listen(address: SocketAddr) -> ControlResult<TcpListener> {
    if !address.ip().is_loopback() {
        return Err(ControlError::BadRequest(format!(
            "{address} can be reached by other devices, which needs an encrypted connection; \
             use 127.0.0.1 and a tunnel (ssh -L)"
        )));
    }
    TcpListener::bind(address)
        .await
        .map_err(|e| ControlError::Internal(format!("cannot listen at {address}: {e}")))
}

async fn authorize(State(app): Shared, request: Request, next: Next) -> Response {
    let token = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.as_bytes().strip_prefix(b"Bearer "));
    if token.is_some_and(|t| blake3::hash(t) == app.token) {
        if let Some(ConnectInfo(gate)) = request.extensions().get::<ConnectInfo<Gate>>() {
            gate.open();
        }
        return next.run(request).await;
    }
    let error = "this needs the header 'Authorization: Bearer <token>'".to_owned();
    let challenge = [(header::WWW_AUTHENTICATE, "Bearer")];
    (StatusCode::UNAUTHORIZED, challenge, Json(Problem { error })).into_response()
}

/// Reads JSON whatever the content type says.
fn parse<T: DeserializeOwned>(body: &[u8]) -> ControlResult<T> {
    serde_json::from_slice(body)
        .map_err(|e| ControlError::BadRequest(format!("cannot read the request: {e}")))
}

async fn system(State(app): Shared) -> ControlResult<Json<System>> {
    let engine = blocking(Arc::clone(&app), |app| app.runner.engine()).await?;
    Ok(Json(System {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        threads: std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
        simd: gmx_simd::Level::widest().name().to_owned(),
        engine,
        max_running: app.runner.max_running(),
    }))
}

async fn upload(State(app): Shared, request: Request) -> ControlResult<Json<Artefact>> {
    // It is never closed.
    let _place = app.uploads.acquire().await;
    let body = axum::body::to_bytes(request.into_body(), MAX_UPLOAD)
        .await
        .map_err(|e| ControlError::BadRequest(format!("cannot receive the file: {e}")))?;
    let app = Arc::clone(&app);
    blocking(app, move |app| app.store.put(&body)).await.map(Json)
}

async fn download(State(app): Shared, Path(hash): Path<String>) -> ControlResult<Response> {
    let path = app.store.artefact(&hash)?;
    let (send, receive) = mpsc::channel::<std::io::Result<Bytes>>(4);
    tokio::task::spawn_blocking(move || {
        use std::io::Read;
        let read = || {
            let mut file = std::fs::File::open(&path)?;
            loop {
                let mut chunk = Vec::new();
                if (&mut file).take(1 << 18).read_to_end(&mut chunk)? == 0
                    || send.blocking_send(Ok(chunk.into())).is_err()
                {
                    return Ok(());
                }
            }
        };
        if let Err(e) = read() {
            let _ = send.blocking_send(Err(e));
        }
    });
    Ok(binary(Body::from_stream(ReceiverStream::new(receive))))
}

fn binary(body: Body) -> Response {
    ([(header::CONTENT_TYPE, "application/octet-stream")], body).into_response()
}

async fn jobs(State(app): Shared) -> ControlResult<Json<Vec<Job>>> {
    blocking(app, |app| app.store.jobs()).await.map(Json)
}

/// Puts a job into the queue, either from what to run or from the manifest of a run that
/// has already happened.
///
/// A manifest is the way a run is reproduced: it names the run input file by its content,
/// so running it again either runs the same bytes or says plainly that those bytes are
/// not here. Nothing in between.
async fn submit(State(app): Shared, body: Bytes) -> ControlResult<Json<Job>> {
    if looks_like_a_manifest(&body) {
        let from: FromManifest = parse(&body)?;
        return blocking(app, move |app| {
            let mut new = crate::manifest::resubmit_of(&app.store, &from.manifest)?;
            if let Some(name) = from.name {
                new.name = name;
            }
            app.runner.submit(&new)
        })
        .await
        .map(Json);
    }
    let new: NewJob = parse(&body)?;
    blocking(app, move |app| app.runner.submit(&new)).await.map(Json)
}

/// Whether a body is a request to run a manifest again rather than a new job.
///
/// Both shapes refuse fields they do not know, so they cannot be told apart by trying one
/// and then the other without losing the first one's error. The key decides it.
fn looks_like_a_manifest(body: &Bytes) -> bool {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|value| value.get("manifest").map(|_| ()))
        .is_some()
}

/// The manifest of a job: what it was run with, what came out, and what was not checked.
///
/// The manifest is also kept in the store as a file of its own, so that it has a hash
/// like everything else and the same bytes can be fetched again later.
async fn job_manifest(State(app): Shared, Path(id): Path<i64>) -> ControlResult<Json<Manifest>> {
    blocking(app, move |app| {
        let manifest = crate::manifest::of_job(
            &app.store,
            &app.conductor,
            id,
            gmx_simd::Level::widest().name(),
            env!("CARGO_PKG_VERSION"),
        )?;
        let _ = crate::manifest::keep(&app.store, &manifest);
        Ok(manifest)
    })
    .await
    .map(Json)
}

async fn job(State(app): Shared, Path(id): Path<i64>) -> ControlResult<Json<Job>> {
    blocking(app, move |app| app.store.job(id)).await.map(Json)
}

async fn cancel(State(app): Shared, Path(id): Path<i64>) -> ControlResult<Json<Job>> {
    blocking(app, move |app| app.runner.cancel(id)).await.map(Json)
}

async fn checkpoint(State(app): Shared, Path(id): Path<i64>) -> ControlResult<Json<Job>> {
    blocking(app, move |app| app.runner.checkpoint(id)).await.map(Json)
}

async fn fork(State(app): Shared, Path(id): Path<i64>, body: Bytes) -> ControlResult<Json<Job>> {
    let fork: Fork = if body.is_empty() { Fork::default() } else { parse(&body)? };
    blocking(app, move |app| app.runner.fork(id, &fork)).await.map(Json)
}

#[derive(Debug, Deserialize)]
struct EventsQuery {
    after: Option<i64>,
}

async fn events(
    State(app): Shared,
    Path(id): Path<i64>,
    Query(query): Query<EventsQuery>,
) -> ControlResult<impl IntoResponse> {
    blocking(Arc::clone(&app), move |app| app.store.job(id)).await?;
    let (send, receive) = mpsc::channel(64);
    let mut watcher = Watcher::new(&app.store.job_dir(id), query.after);
    tokio::spawn(async move {
        let mut last_state = None;
        loop {
            // The state before the files, so that a final state means that nothing follows.
            let look = tokio::task::spawn_blocking({
                let app = Arc::clone(&app);
                move || {
                    let state = app.store.job(id)?.state;
                    let events = watcher.poll()?;
                    Ok::<_, ControlError>((state, events, watcher))
                }
            });
            let look = look
                .await
                .unwrap_or_else(|e| Err(ControlError::Internal(format!("a request failed: {e}"))));
            let (state, mut events, back) = match look {
                Ok(look) => look,
                Err(e) => {
                    let problem = Event::Problem { error: e.to_string() };
                    if let Ok(event) = sse::Event::default().json_data(problem) {
                        let _ = send.send(Ok(event)).await;
                    }
                    return;
                }
            };
            watcher = back;
            let idle = events.is_empty();
            let changed = last_state != Some(state);
            // The end comes after all that happened before it.
            if changed && !state.is_final() {
                events.insert(0, Event::State { state });
                last_state = Some(state);
            } else if idle && state.is_final() {
                events.push(Event::State { state });
            }
            for event in events {
                let Ok(event) = sse::Event::default().json_data(event) else { return };
                if send.send(Ok::<_, std::convert::Infallible>(event)).await.is_err() {
                    return;
                }
            }
            if idle && state.is_final() {
                return;
            }
            if idle {
                tokio::time::sleep(POLL).await;
            }
            if send.is_closed() {
                return;
            }
        }
    });
    Ok(Sse::new(ReceiverStream::new(receive)).keep_alive(KeepAlive::default()))
}

#[derive(Debug, Deserialize)]
struct StructureQuery {
    /// `all` (the default) or `trajectory`.
    atoms: Option<String>,
}

/// Which atoms a request asks for.
fn which_atoms(query: &StructureQuery) -> ControlResult<Atoms> {
    match query.atoms.as_deref() {
        None => Ok(Atoms::All),
        Some(name) => Atoms::from_name(name).ok_or_else(|| {
            ControlError::BadRequest(format!("atoms={name}: it is 'all' or 'trajectory'"))
        }),
    }
}

/// The structure of a run, from its run input file, as GRO text.
async fn job_structure(
    State(app): Shared,
    Path(id): Path<i64>,
    Query(query): Query<StructureQuery>,
) -> ControlResult<Response> {
    let which = which_atoms(&query)?;
    let made = blocking(Arc::clone(&app), move |app| {
        let job = app.store.job(id)?;
        let path = app.store.artefact(&job.tpr)?;
        let bytes = std::fs::read(&path).map_err(crate::failed("read", &path))?;
        structure::from_bytes(&bytes, &job.name, which)
    })
    .await?;
    Ok(as_structure(&made))
}

/// The structure in a file of the store, by its hash.
async fn structure(
    State(app): Shared,
    Path(hash): Path<String>,
    Query(query): Query<StructureQuery>,
) -> ControlResult<Response> {
    let which = which_atoms(&query)?;
    let made = blocking(app, move |app| {
        let path = app.store.artefact(&hash)?;
        let bytes = std::fs::read(&path).map_err(crate::failed("read", &path))?;
        structure::from_bytes(&bytes, &hash[..hash.len().min(12)], which)
    })
    .await?;
    Ok(as_structure(&made))
}

/// GRO text, with the number of atoms in a header so that a client can size its buffers
/// before it parses.
fn as_structure(made: &Structure) -> Response {
    (
        [
            (header::CONTENT_TYPE, "chemical/x-gromacs-gro".to_owned()),
            (header::HeaderName::from_static("x-gmx-atoms"), made.atoms.to_string()),
        ],
        made.text.clone(),
    )
        .into_response()
}

/// The words of the selection language, for completion and for help.
async fn select_vocabulary() -> Json<Vec<Word>> {
    Json(crate::select::vocabulary())
}

/// Answers a selection over the system of a job, or of a file in the store.
///
/// A selection that cannot be read is not an error of the request: the answer says so
/// and points at the word, which is what a command bar needs while it is being typed.
async fn select_atoms(
    State(app): Shared,
    Json(request): Json<NewSelection>,
) -> ControlResult<Json<Selected>> {
    if request.text.len() > MAX_SELECTION {
        return Err(ControlError::BadRequest(format!(
            "a selection is at most {MAX_SELECTION} characters"
        )));
    }
    let answer = blocking(Arc::clone(&app), move |app| {
        // A frame of the trajectory holds the compressed-output atoms, so asking for one
        // means asking about that set unless the request says otherwise.
        let named = request.atoms.as_deref();
        let which = match (named, request.frame) {
            (None, Some(_)) => Atoms::Trajectory,
            (name, _) => crate::select::which_atoms(name)?,
        };
        let bytes = match (request.job, request.structure.as_deref()) {
            (Some(id), _) => {
                let job = app.store.job(id)?;
                let path = app.store.artefact(&job.tpr)?;
                std::fs::read(&path).map_err(crate::failed("read", &path))?
            }
            (None, Some(hash)) => {
                let path = app.store.artefact(hash)?;
                std::fs::read(&path).map_err(crate::failed("read", &path))?
            }
            (None, None) => {
                return Err(ControlError::BadRequest(
                    "a selection needs a job or a structure to be evaluated over".to_owned(),
                ));
            }
        };
        let (mut system, _wanted) = crate::select::system_of_tpr(&bytes, which)?;
        if let (Some(step), Some(id)) = (request.frame, request.job) {
            let path = app.store.job_dir(id).join("run.xtc");
            if !path.is_file() {
                return Err(ControlError::NotFound(format!(
                    "job {id} has no compressed trajectory to take a frame from"
                )));
            }
            let range = FrameRange { from: step, to: i64::MAX, stride: 1 };
            let mut first: Option<Vec<u8>> = None;
            frames(&path, range, |frame| {
                first = Some(frame);
                false
            })?;
            let frame = first.ok_or_else(|| {
                ControlError::NotFound(format!("job {id} has written no frame at or after {step}"))
            })?;
            let (positions, cell) = crate::select::positions_of_frame(&frame)?;
            if positions.len() != system.len() {
                return Err(ControlError::BadRequest(format!(
                    "the frame holds {} atoms and this set has {}; ask for atoms=trajectory",
                    positions.len(),
                    system.len()
                )));
            }
            system = system.with_positions(positions, cell);
        }
        Ok(crate::select::answer(&request, &system))
    })
    .await?;
    Ok(Json(answer))
}

/// The workflow packs this server knows.
async fn workflow_packs(State(app): Shared) -> Json<Vec<WorkflowPack>> {
    Json(app.packs.iter().map(crate::packs::described).collect())
}

/// Turns a pack and a person's answers into a plan. Nothing is run: a plan says what
/// would be run, in what order, and which steps this build cannot run.
async fn plan_workflow(
    State(app): Shared,
    Json(request): Json<NewPlan>,
) -> ControlResult<Json<WorkflowPlan>> {
    let pack =
        app.packs.iter().find(|p| p.id.eq_ignore_ascii_case(&request.pack)).ok_or_else(|| {
            ControlError::NotFound(format!("there is no pack `{}`", request.pack))
        })?;
    crate::packs::plan(pack, &request.answers).map(Json)
}

/// Starts a workflow from a pack and a person's answers, and submits whatever can start
/// at once. What cannot be run is written down as not run, with the reason.
async fn start_workflow(State(app): Shared, body: Bytes) -> ControlResult<Json<WorkflowDetail>> {
    let request: NewWorkflow = parse(&body)?;
    blocking(app, move |app| {
        let id = app.conductor.start(&request, &app.packs)?;
        app.conductor.detail(id)
    })
    .await
    .map(Json)
}

/// Every workflow, the newest first. Each one is moved along first, so that what is
/// listed is what is true now and not what was true when something last asked.
async fn workflows(State(app): Shared) -> ControlResult<Json<Vec<WorkflowSummary>>> {
    blocking(app, |app| {
        let _ = app.conductor.advance_all();
        app.conductor.summaries()
    })
    .await
    .map(Json)
}

/// One workflow with its steps, moved along first.
async fn workflow(State(app): Shared, Path(id): Path<i64>) -> ControlResult<Json<WorkflowDetail>> {
    blocking(app, move |app| {
        app.conductor.advance(id)?;
        app.conductor.detail(id)
    })
    .await
    .map(Json)
}

/// What this build can measure.
async fn analysis_kinds() -> Json<Vec<AnalysisKind>> {
    Json(crate::analyses::kinds())
}

/// Measures something over the frames of a job.
///
/// The frames are read here and not kept: an analysis is a question asked of what is on
/// disk, so asking it twice gives the same answer, and a longer run gives a longer one.
async fn run_analysis(
    State(app): Shared,
    Json(request): Json<NewAnalysis>,
) -> ControlResult<Json<AnalysisAnswer>> {
    if request.selection.len() > MAX_SELECTION
        || request.second.as_ref().is_some_and(|s| s.len() > MAX_SELECTION)
    {
        return Err(ControlError::BadRequest(format!(
            "a selection is at most {MAX_SELECTION} characters"
        )));
    }
    let answer = blocking(Arc::clone(&app), move |app| {
        let job = app.store.job(request.job)?;
        let path = app.store.artefact(&job.tpr)?;
        let bytes = std::fs::read(&path).map_err(crate::failed("read", &path))?;
        // A frame holds the compressed-output atoms, so the selection is evaluated over
        // those and its indices are indices into the frame.
        let (system, _wanted) = crate::select::system_of_tpr(&bytes, Atoms::Trajectory)?;
        let trajectory = app.store.job_dir(request.job).join("run.xtc");
        if !trajectory.is_file() {
            return Err(ControlError::NotFound(format!(
                "job {} has no compressed trajectory to measure",
                request.job
            )));
        }
        let range = FrameRange {
            from: request.from.unwrap_or(i64::MIN),
            to: request.to.unwrap_or(i64::MAX),
            stride: request.stride.unwrap_or(1).max(1) as usize,
        };
        let mut taken: Vec<gmx_analysis::Frame> = Vec::new();
        let mut too_many = false;
        frames(&trajectory, range, |frame| {
            match crate::select::positions_of_frame(&frame) {
                Ok((positions, cell)) => {
                    let (step, time) = step_and_time(&frame);
                    taken.push(gmx_analysis::Frame::new(
                        step,
                        time,
                        cell.unwrap_or_default(),
                        positions,
                    ));
                }
                Err(_) => return false,
            }
            if taken.len() >= MAX_FRAMES {
                too_many = true;
                return false;
            }
            true
        })?;
        for frame in &taken {
            if frame.x.len() != system.len() {
                return Err(ControlError::BadRequest(format!(
                    "a frame holds {} atoms and the trajectory group has {}: the run \
                     input file and the trajectory do not belong together",
                    frame.x.len(),
                    system.len()
                )));
            }
        }
        let mut answer = crate::analyses::measure(&request, &system, &taken)?;
        if too_many {
            answer.warnings.push(format!(
                "Only the first {MAX_FRAMES} frames of this range were taken; ask for a \
                 stride to cover the whole run."
            ));
        }
        Ok(answer)
    })
    .await?;
    Ok(Json(answer))
}

/// The step and time written at the head of a frame.
fn step_and_time(frame: &[u8]) -> (i64, f64) {
    let step =
        frame.get(4..12).and_then(|b| <[u8; 8]>::try_from(b).ok()).map_or(0, i64::from_le_bytes);
    let time =
        frame.get(12..20).and_then(|b| <[u8; 8]>::try_from(b).ok()).map_or(0.0, f64::from_le_bytes);
    (step, time)
}

/// The energy terms of a run, with what each did: for comparing runs with one another.
async fn job_observables(
    State(app): Shared,
    Path(id): Path<i64>,
) -> ControlResult<Json<Vec<ObservedTerm>>> {
    let terms = blocking(Arc::clone(&app), move |app| {
        app.store.job(id)?;
        let energies = app.store.job_dir(id).join("run.edr");
        if !energies.is_file() {
            return Err(ControlError::NotFound(format!("run {id} has written no energy file yet")));
        }
        let bytes = std::fs::read(&energies).map_err(crate::failed("read", &energies))?;
        let observed = crate::report::observables(&bytes, crate::report::POINTS)?;
        Ok(observed
            .into_iter()
            .map(|one| ObservedTerm {
                mean: one.mean(),
                drift: one.drift(),
                moved: one.moved(),
                name: one.name,
                unit: one.unit,
                points: one.points,
            })
            .collect())
    })
    .await?;
    Ok(Json(terms))
}

/// The report of a run: one HTML file that opens anywhere and fetches nothing.
async fn job_report(State(app): Shared, Path(id): Path<i64>) -> ControlResult<Response> {
    let html = blocking(Arc::clone(&app), move |app| {
        let job = app.store.job(id)?;
        let energies = app.store.job_dir(id).join("run.edr");
        let mut notes = Vec::new();
        let observables = if energies.is_file() {
            let bytes = std::fs::read(&energies).map_err(crate::failed("read", &energies))?;
            crate::report::observables(&bytes, crate::report::POINTS)?
        } else {
            notes.push(
                "This run has written no energy file yet, so the report carries no \
                 observables — only what the run is."
                    .to_owned(),
            );
            Vec::new()
        };
        if !matches!(job.state, crate::api::JobState::Finished) {
            notes.push(format!(
                "This run is {:?} and not finished, so what follows is as far as it has \
                 come, not a result.",
                job.state
            ));
        }
        Ok(crate::report::report(&job, &observables, &notes))
    })
    .await?;
    Ok((
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        [(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"gromacs-rs-run-{id}.html\""),
        )],
        html,
    )
        .into_response())
}

#[derive(Debug, Deserialize)]
struct FramesQuery {
    from: Option<i64>,
    to: Option<i64>,
    stride: Option<usize>,
}

async fn job_frames(
    State(app): Shared,
    Path(id): Path<i64>,
    Query(query): Query<FramesQuery>,
) -> ControlResult<Response> {
    blocking(Arc::clone(&app), move |app| app.store.job(id)).await?;
    let path = app.store.job_dir(id).join("run.xtc");
    if !path.is_file() {
        return Err(ControlError::NotFound(format!("job {id} has no compressed trajectory")));
    }
    let range = FrameRange {
        from: query.from.unwrap_or(i64::MIN),
        to: query.to.unwrap_or(i64::MAX),
        stride: query.stride.unwrap_or(1),
    };
    let (send, receive) = mpsc::channel::<std::io::Result<Bytes>>(4);
    tokio::task::spawn_blocking(move || {
        let result = frames(&path, range, |frame| send.blocking_send(Ok(frame.into())).is_ok());
        if let Err(e) = result {
            // Cuts the answer short, which the client sees as an error.
            let _ = send.blocking_send(Err(std::io::Error::other(e)));
        }
    });
    Ok(binary(Body::from_stream(ReceiverStream::new(receive))))
}
