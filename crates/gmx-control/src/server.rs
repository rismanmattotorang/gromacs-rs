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
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::ReceiverStream;

use crate::api::{Artefact, Event, Fork, Job, NewJob, Problem, System};
use crate::gate::{Gate, Guarded};
use crate::runner::Runner;
use crate::store::Store;
use crate::watch::{FrameRange, Watcher, frames};
use crate::{ControlError, ControlResult};

/// Largest file that can be sent; the input of a system of 12 million atoms has half of it.
const MAX_UPLOAD: usize = 1 << 30;

/// Files that are received at the same time, as each is in memory until it is complete.
const UPLOADS: usize = 2;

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
pub fn router(store: Arc<Store>, runner: Arc<Runner>) -> ControlResult<Router> {
    let token = store.token()?;
    let (token, proof) = (blake3::hash(token.as_bytes()), proof_key(&token));
    tokio::spawn(Arc::clone(&runner).schedule());
    let app = Arc::new(App { store, runner, token, proof, uploads: Semaphore::new(UPLOADS) });
    Ok(Router::new()
        .route("/v1/system", get(system))
        .route("/v1/artefacts", post(upload))
        .route("/v1/artefacts/{hash}", get(download))
        .route("/v1/jobs", get(jobs).post(submit))
        .route("/v1/jobs/{id}", get(job).delete(cancel))
        .route("/v1/jobs/{id}/checkpoint", post(checkpoint))
        .route("/v1/jobs/{id}/fork", post(fork))
        .route("/v1/jobs/{id}/events", get(events))
        .route("/v1/jobs/{id}/frames", get(job_frames))
        .fallback(async || ControlError::NotFound("there is no such address".to_owned()))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .layer(middleware::from_fn_with_state(Arc::clone(&app), authorize))
        // Before anything is sent to the server, so without the token.
        .route("/v1/hello/{challenge}", get(hello))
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

async fn submit(State(app): Shared, body: Bytes) -> ControlResult<Json<Job>> {
    let new: NewJob = parse(&body)?;
    blocking(app, move |app| app.runner.submit(&new)).await.map(Json)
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
