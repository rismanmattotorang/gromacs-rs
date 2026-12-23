// SPDX-License-Identifier: LGPL-2.1-or-later
//! Ranks: the parts of one simulation that each have a share of the atoms and talk to each
//! other by messages, as the processes of MPI do.
//!
//! Here the ranks are threads of one process and a message is a value that moves from one
//! thread to another, as with upstream's thread-MPI. Another implementation behind the same
//! functions can use MPI between machines.
//!
//! What a run needs from ranks:
//! - [`Rank::send`] and [`Rank::receive`], for one sender, one receiver and a tag. Messages
//!   of one sender with one tag arrive in the order they were sent; a rank that waits for one
//!   message is not disturbed by others, which are kept until they are asked for.
//! - [`Rank::sum`] and [`Rank::reduce`] over all ranks. The values are combined in the order
//!   of the ranks, on one rank, so that a result does not depend on which thread was faster:
//!   the same run gives the same bits every time. It does depend on the number of ranks, as
//!   any sum of rounded numbers on its grouping.
//! - [`Rank::broadcast`] from one rank to all.
//! - An error on one rank ends the others: every rank that waits for a message, or asks for
//!   one later, gets an error instead of waiting for ever, and [`run`] returns the error of
//!   the rank that failed first by its number.
//! - Ranks that do not agree are told: a rank that waits for a message of a rank that has
//!   ended gets an error, and so does [`run`] when messages are left that nobody received.

use std::any::Any;
use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::Duration;

use gmx_core::{GmxError, GmxResult};

/// Tags from here on are for the functions of this module.
const RESERVED: u32 = u32::MAX - 15;
const TAG_REDUCE: u32 = RESERVED;
const TAG_REDUCED: u32 = RESERVED + 1;
const TAG_BROADCAST: u32 = RESERVED + 2;
const TAG_BARRIER: u32 = RESERVED + 3;
/// How long a rank waits before it looks whether another one has failed.
const LOOK: Duration = Duration::from_millis(5);

struct Message {
    from: usize,
    tag: u32,
    data: Box<dyn Any + Send>,
}

/// One rank of a run: its number and its connections to the others. It stays on the thread
/// that it was made for.
pub struct Rank {
    id: usize,
    to: Vec<Sender<Message>>,
    inbox: Receiver<Message>,
    /// Messages that arrived while another one was waited for, oldest first.
    kept: RefCell<Vec<Message>>,
    failed: Arc<AtomicBool>,
    /// Which ranks have ended; what they sent is in the inboxes by then.
    ended: Arc<Vec<AtomicBool>>,
}

fn other_failed() -> GmxError {
    GmxError::ParallelConsistency("another rank has failed".into())
}

impl Rank {
    /// The number of this rank, from 0.
    #[must_use]
    pub const fn id(&self) -> usize {
        self.id
    }

    /// The number of ranks.
    #[must_use]
    pub fn count(&self) -> usize {
        self.to.len()
    }

    /// Whether this is the rank that reads input and writes output (`isMainRank`).
    #[must_use]
    pub const fn is_main(&self) -> bool {
        self.id == 0
    }

    fn check(&self, rank: usize, tag: u32, own: bool) -> GmxResult<()> {
        if rank >= self.count() {
            return Err(GmxError::Range(format!("rank {rank} of {}", self.count())));
        }
        if !own && tag >= RESERVED {
            return Err(GmxError::Range(format!("tag {tag} is reserved")));
        }
        Ok(())
    }

    fn post(&self, to: usize, tag: u32, data: Box<dyn Any + Send>) -> GmxResult<()> {
        // The receiver is gone only when its rank has ended.
        self.to[to].send(Message { from: self.id, tag, data }).map_err(|_| other_failed())
    }

    fn take<T: 'static>(&self, from: usize, tag: u32) -> GmxResult<T> {
        let fits = |m: &Message| m.from == from && m.tag == tag;
        let kept = self.kept.borrow().iter().position(fits);
        let message = match kept {
            Some(at) => self.kept.borrow_mut().remove(at),
            None => loop {
                // A rank that has ended sends nothing more. Whether it has is looked at before
                // the inbox, so that its last message is not missed.
                let last = from == self.id || self.ended[from].load(Ordering::Acquire);
                let wait = if last { Duration::ZERO } else { LOOK };
                match self.inbox.recv_timeout(wait) {
                    Ok(m) if fits(&m) => break m,
                    Ok(m) => self.kept.borrow_mut().push(m),
                    // A wait for an own message does not depend on the other ranks.
                    Err(_) if from != self.id && self.failed.load(Ordering::Acquire) => {
                        return Err(other_failed());
                    }
                    Err(RecvTimeoutError::Timeout) if !last => {}
                    Err(_) => {
                        return Err(GmxError::ParallelConsistency(format!(
                            "rank {} waits for a message of rank {from} with tag {tag} that \
                             is not sent",
                            self.id
                        )));
                    }
                }
            },
        };
        message.data.downcast::<T>().map(|b| *b).map_err(|_| {
            GmxError::ParallelConsistency(format!(
                "rank {} got a message of another type from rank {from} with tag {tag}",
                self.id
            ))
        })
    }

    /// Sends `data` to the rank `to`. Does not wait until it is received. A rank can send to
    /// itself.
    ///
    /// # Errors
    /// `Range` for a rank that does not exist or a reserved tag. A message that is never
    /// received is an error of [`run`].
    pub fn send<T: Send + 'static>(&self, to: usize, tag: u32, data: T) -> GmxResult<()> {
        self.check(to, tag, false)?;
        self.post(to, tag, Box::new(data))
    }

    /// Waits for the next message of the rank `from` with this tag.
    ///
    /// # Errors
    /// `ParallelConsistency` when another rank has failed, when the sender has ended without
    /// sending it, or when the message has another type than `T`; `Range` as for
    /// [`Self::send`].
    pub fn receive<T: 'static>(&self, from: usize, tag: u32) -> GmxResult<T> {
        self.check(from, tag, false)?;
        self.take(from, tag)
    }

    /// Combines the `values` of all ranks element by element: `combine(a, b)` with `a` from
    /// the ranks so far, in their order, and `b` from the next. All ranks call this at the
    /// same place with as many values, and all get the same result.
    ///
    /// # Errors
    /// `ParallelConsistency` when the ranks have different numbers of values or another rank
    /// has failed.
    pub fn reduce<T, F>(&self, values: &mut [T], combine: F) -> GmxResult<()>
    where
        T: Copy + Send + 'static,
        F: Fn(T, T) -> T,
    {
        if self.count() == 1 {
            return Ok(());
        }
        if !self.is_main() {
            self.post(0, TAG_REDUCE, Box::new(values.to_vec()))?;
            let all: Option<Vec<T>> = self.take(0, TAG_REDUCED)?;
            return match all {
                Some(all) if all.len() == values.len() => {
                    values.copy_from_slice(&all);
                    Ok(())
                }
                _ => Err(GmxError::ParallelConsistency(
                    "ranks combine different numbers of values".into(),
                )),
            };
        }
        let mut fits = true;
        for rank in 1..self.count() {
            let more: Vec<T> = self.take(rank, TAG_REDUCE)?;
            fits &= more.len() == values.len();
            if fits {
                values.iter_mut().zip(more).for_each(|(a, b)| *a = combine(*a, b));
            }
        }
        let result = fits.then(|| values.to_vec());
        for rank in 1..self.count() {
            self.post(rank, TAG_REDUCED, Box::new(result.clone()))?;
        }
        if fits {
            Ok(())
        } else {
            Err(GmxError::ParallelConsistency("ranks combine different numbers of values".into()))
        }
    }

    /// Adds up the `values` of all ranks in double precision, in the order of the ranks
    /// (`MPI_Allreduce` with `MPI_SUM`).
    ///
    /// # Errors
    /// As [`Self::reduce`].
    pub fn sum(&self, values: &mut [f64]) -> GmxResult<()> {
        self.reduce(values, |a, b| a + b)
    }

    /// Gives all ranks the value of the rank `root`, which passes `Some`; what the others
    /// pass is ignored (`MPI_Bcast`).
    ///
    /// # Errors
    /// `InvalidInput` when the root has no value; `ParallelConsistency` when another rank has
    /// failed.
    pub fn broadcast<T: Clone + Send + 'static>(
        &self,
        root: usize,
        value: Option<T>,
    ) -> GmxResult<T> {
        self.check(root, 0, false)?;
        if self.id != root {
            return self.take(root, TAG_BROADCAST);
        }
        let value =
            value.ok_or_else(|| GmxError::InvalidInput("the root has nothing to send".into()))?;
        for rank in (0..self.count()).filter(|&r| r != root) {
            self.post(rank, TAG_BROADCAST, Box::new(value.clone()))?;
        }
        Ok(value)
    }

    /// Waits until all ranks are here (`MPI_Barrier`).
    ///
    /// # Errors
    /// `ParallelConsistency` when another rank has failed.
    pub fn barrier(&self) -> GmxResult<()> {
        for rank in (0..self.count()).filter(|&r| r != self.id) {
            self.post(rank, TAG_BARRIER, Box::new(()))?;
        }
        for rank in (0..self.count()).filter(|&r| r != self.id) {
            self.take::<()>(rank, TAG_BARRIER)?;
        }
        Ok(())
    }
}

/// Runs `work` on `count` ranks, each on a thread of its own, and returns what they return in
/// the order of the ranks. With one rank the caller's thread does the work.
///
/// # Errors
/// The error of the rank with the lowest number that failed by itself; the ranks that only
/// ended because of it do not count. `ParallelConsistency` also when a rank waits for a
/// message of a rank that has ended, and when messages are left that no rank received.
/// `InvalidInput` for no ranks. A panic on a rank goes on in the caller once all ranks have
/// ended.
pub fn run<R, F>(count: usize, work: F) -> GmxResult<Vec<R>>
where
    R: Send,
    F: Fn(&Rank) -> GmxResult<R> + Sync,
{
    if count == 0 {
        return Err(GmxError::InvalidInput("a run needs at least one rank".into()));
    }
    let failed = Arc::new(AtomicBool::new(false));
    let ended: Arc<Vec<AtomicBool>> =
        Arc::new((0..count).map(|_| AtomicBool::new(false)).collect());
    let (senders, inboxes): (Vec<_>, Vec<_>) = (0..count).map(|_| channel::<Message>()).unzip();
    let ranks: Vec<Rank> = inboxes
        .into_iter()
        .enumerate()
        .map(|(id, inbox)| Rank {
            id,
            to: senders.clone(),
            inbox,
            kept: RefCell::default(),
            failed: Arc::clone(&failed),
            ended: Arc::clone(&ended),
        })
        .collect();
    drop(senders);
    // A rank that fails tells the others before it ends.
    let guarded = |rank: Rank| {
        let result = catch_unwind(AssertUnwindSafe(|| work(&rank)));
        if !matches!(result, Ok(Ok(_))) {
            rank.failed.store(true, Ordering::Release);
        }
        rank.ended[rank.id].store(true, Ordering::Release);
        // The inbox stays until all ranks have ended: what is left in it is counted then.
        result.map(|result| (result, Some(rank)))
    };
    let mut results = if count == 1 {
        ranks.into_iter().map(guarded).collect::<Vec<_>>()
    } else {
        std::thread::scope(|scope| {
            let guarded = &guarded;
            let threads: Vec<_> = ranks
                .into_iter()
                .map(|rank| {
                    let name = format!("gmx-rank-{}", rank.id);
                    std::thread::Builder::new()
                        .name(name)
                        .spawn_scoped(scope, move || guarded(rank))
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| match thread {
                    Ok(thread) => thread.join().unwrap_or_else(Err),
                    Err(e) => {
                        failed.store(true, Ordering::Release);
                        Ok((Err(GmxError::Internal(format!("cannot start a rank: {e}"))), None))
                    }
                })
                .collect::<Vec<_>>()
        })
    };
    if let Some(at) = results.iter().position(Result::is_err)
        && let Err(panic) = results.swap_remove(at)
    {
        resume_unwind(panic);
    }
    let (results, ranks): (Vec<GmxResult<R>>, Vec<Option<Rank>>) =
        results.into_iter().filter_map(Result::ok).unzip();
    let own = |r: &GmxResult<R>| matches!(r, Err(e) if !matches!(e, GmxError::ParallelConsistency(m) if m == "another rank has failed"));
    let first = results.iter().position(own).or_else(|| results.iter().position(Result::is_err));
    match first {
        Some(at) => {
            Err(results.into_iter().nth(at).and_then(Result::err).unwrap_or_else(other_failed))
        }
        None => {
            let left = |rank: &Rank| -> Option<String> {
                let kept = rank.kept.borrow();
                let m = match kept.first() {
                    Some(m) => (m.from, m.tag),
                    None => rank.inbox.try_recv().ok().map(|m| (m.from, m.tag))?,
                };
                Some(format!(
                    "a message of rank {} to rank {} with tag {} was not received",
                    m.0, rank.id, m.1
                ))
            };
            match ranks.iter().flatten().find_map(left) {
                Some(text) => Err(GmxError::ParallelConsistency(text)),
                None => Ok(results.into_iter().filter_map(Result::ok).collect()),
            }
        }
    }
}
