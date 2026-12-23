// SPDX-License-Identifier: LGPL-2.1-or-later
//! Connections of those who have not shown the token yet: there are few, and they are short.
//!
//! Every user of the machine can connect. Without this, someone who opens connections and says
//! nothing could take all files that the server may have open, and runs could not start.

use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::extract::connect_info::Connected;
use axum::serve::{IncomingStream, Listener};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::time::Sleep;

/// Connections without the token at the same time.
const STRANGERS: usize = 32;
/// How long one of them may last.
const PATIENCE: Duration = Duration::from_secs(10);

/// Knows whether the other side of a connection has shown the token.
#[derive(Debug, Clone)]
pub(crate) struct Gate(Arc<State>);

#[derive(Debug)]
struct State {
    open: AtomicBool,
    /// The place among the strangers, given back when the token is there.
    place: Mutex<Option<OwnedSemaphorePermit>>,
}

impl Gate {
    pub(crate) fn open(&self) {
        self.0.open.store(true, Ordering::Release);
        self.0.place.lock().unwrap_or_else(PoisonError::into_inner).take();
    }
}

/// Accepts connections as long as there are not too many strangers.
#[derive(Debug)]
pub(crate) struct Guarded {
    listener: TcpListener,
    places: Arc<Semaphore>,
}

impl Guarded {
    pub(crate) fn new(listener: TcpListener) -> Self {
        Self { listener, places: Arc::new(Semaphore::new(STRANGERS)) }
    }
}

impl Listener for Guarded {
    type Io = Connection;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Connection, SocketAddr) {
        // The semaphore is never closed.
        let place = Arc::clone(&self.places).acquire_owned().await.ok();
        // This one waits when the system is short of something.
        let (stream, address) = Listener::accept(&mut self.listener).await;
        let state = State { open: AtomicBool::new(false), place: Mutex::new(place) };
        let gate = Gate(Arc::new(state));
        let limit = Some(Box::pin(tokio::time::sleep(PATIENCE)));
        (Connection { stream, gate, limit }, address)
    }

    fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }
}

impl Connected<IncomingStream<'_, Guarded>> for Gate {
    fn connect_info(stream: IncomingStream<'_, Guarded>) -> Self {
        stream.io().gate.clone()
    }
}

/// A connection that ends when the token does not come in time.
#[derive(Debug)]
pub(crate) struct Connection {
    stream: TcpStream,
    gate: Gate,
    limit: Option<Pin<Box<Sleep>>>,
}

impl Connection {
    /// An error once the time is over.
    fn check(&mut self, context: &mut Context<'_>) -> io::Result<()> {
        let Some(limit) = &mut self.limit else { return Ok(()) };
        if self.gate.0.open.load(Ordering::Acquire) {
            self.limit = None;
        } else if limit.as_mut().poll(context).is_ready() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(())
    }
}

impl AsyncRead for Connection {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        self.check(context)?;
        Pin::new(&mut self.stream).poll_read(context, buffer)
    }
}

impl AsyncWrite for Connection {
    fn poll_write(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.check(context)?;
        Pin::new(&mut self.stream).poll_write(context, bytes)
    }

    fn poll_flush(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_flush(context)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_shutdown(context)
    }
}
