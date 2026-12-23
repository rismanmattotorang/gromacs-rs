// SPDX-License-Identifier: LGPL-2.1-or-later
//! Teams of threads (layer L0, ADR 0010), and ranks that pass messages ([`ranks`]).
//!
//! The number of threads must not change a result, not even its last bit (SPECS R6, C6). So the
//! work is cut into the same pieces for any number of threads, each piece writes to its own
//! memory, and sums over pieces are taken in their order. A [`Team`] only decides who works on
//! which piece. With one thread it does them one after the other.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ranks;

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use gmx_core::{GmxError, GmxResult};
use rayon::prelude::*;

/// Threads that share the pieces of a piece of work.
#[derive(Debug, Default)]
pub struct Team {
    /// None for one thread.
    pool: Option<rayon::ThreadPool>,
    /// Vectors of [`Team::recycle`].
    memory: Mutex<Vec<Box<dyn Any + Send>>>,
}

/// Does work that others give out until `done`.
fn wait_for_work(done: &AtomicBool) {
    let mut idle = 0_u32;
    while !done.load(Ordering::Acquire) {
        if rayon::yield_now() == Some(rayon::Yield::Executed) {
            idle = 0;
            continue;
        }
        idle += 1;
        if idle.is_multiple_of(64) {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
}

/// So many vectors are kept for the next use at most.
const MAX_KEPT: usize = 64;

impl Team {
    /// A team of so many threads, the caller among them while it waits; 0 stands for as many as
    /// the processor has.
    ///
    /// # Errors
    /// `Internal` when the system refuses threads.
    pub fn new(threads: usize) -> GmxResult<Self> {
        let threads = match threads {
            0 => std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
            n => n,
        };
        if threads == 1 {
            return Ok(Self::default());
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("gmx-{i}"))
            .build()
            .map_err(|e| GmxError::Internal(format!("cannot start {threads} threads: {e}")))?;
        Ok(Self { pool: Some(pool), memory: Mutex::default() })
    }

    /// Number of threads.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.pool.as_ref().map_or(1, rayon::ThreadPool::current_num_threads)
    }

    /// Runs `work` on a thread of the team, and keeps the others awake until it is done.
    ///
    /// A thread without work falls asleep after some microseconds, and waking it up takes some
    /// tens of them. A step of a simulation gives out work about twenty times with short serial
    /// parts between, so this counts. As with OpenMP, the threads are busy while they wait; when
    /// others need the processor, they let them go first.
    pub fn enter<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        /// Tells the others to stop, also when `work` panics.
        struct Done<'a>(&'a AtomicBool);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let Some(pool) = &self.pool else { return work() };
        if pool.current_thread_index().is_some() {
            return work();
        }
        let (done, waiting) = (AtomicBool::new(false), AtomicUsize::new(0));
        pool.in_place_scope(|scope| {
            scope.spawn_broadcast(|_, _| {
                waiting.fetch_add(1, Ordering::AcqRel);
                wait_for_work(&done);
            });
            let _done = Done(&done);
            // All must wait before there is work. A thread that had a piece of it already could
            // start to wait while that piece itself waits for another one, and never finish it.
            while waiting.load(Ordering::Acquire) < self.threads() {
                std::thread::yield_now();
            }
            // One of them finds it.
            pool.install(work)
        })
    }

    /// Does `work` for each item, in any order; each thread takes a row of neighbours, the same
    /// one for the same number of items. That keeps data in the caches of a processor core from
    /// one call to the next. [`Team::for_each`] is better for items of unequal work.
    pub fn for_each_in_place<T: Send>(&self, items: Vec<T>, work: impl Fn(T) + Sync + Send) {
        match &self.pool {
            Some(pool) if items.len() > 1 => {
                let (threads, len) = (pool.current_num_threads(), items.len());
                let mut items = items.into_iter();
                let rows: Vec<Mutex<Vec<T>>> = (0..threads)
                    .map(|t| ((t + 1) * len / threads) - t * len / threads)
                    .map(|n| Mutex::new(items.by_ref().take(n).collect()))
                    .collect();
                pool.broadcast(|thread| {
                    let row =
                        &mut *rows[thread.index()].lock().unwrap_or_else(PoisonError::into_inner);
                    std::mem::take(row).into_iter().for_each(&work);
                });
            }
            _ => items.into_iter().for_each(work),
        }
    }

    /// Does `a` and `b`, at the same time if a thread is free for `b`, or one after the other.
    pub fn join<A, B>(&self, a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B + Send) -> (A, B)
    where
        A: Send,
        B: Send,
    {
        match &self.pool {
            Some(pool) => pool.join(a, b),
            None => (a(), b()),
        }
    }

    /// Does `work` for each item, in any order.
    pub fn for_each<T: Send>(&self, items: Vec<T>, work: impl Fn(T) + Sync + Send) {
        self.for_each_with(items, || (), |(), item| work(item));
    }

    /// Does `work` for each item, in any order, with memory made by `init` that each thread uses
    /// for several of them.
    pub fn for_each_with<T: Send, M>(
        &self,
        items: Vec<T>,
        init: impl Fn() -> M + Sync + Send,
        work: impl Fn(&mut M, T) + Sync + Send,
    ) {
        match &self.pool {
            Some(pool) if items.len() > 1 => {
                pool.install(|| {
                    items.into_par_iter().with_max_len(1).for_each_init(init, work);
                });
            }
            _ => {
                let mut memory = init();
                items.into_iter().for_each(|item| work(&mut memory, item));
            }
        }
    }

    /// The results of `work` for all items, in the order of the items.
    pub fn map<T: Send, R: Send>(
        &self,
        items: Vec<T>,
        work: impl Fn(T) -> R + Sync + Send,
    ) -> Vec<R> {
        match &self.pool {
            Some(pool) if items.len() > 1 => {
                pool.install(|| items.into_par_iter().with_max_len(1).map(work).collect())
            }
            _ => items.into_iter().map(work).collect(),
        }
    }

    /// Does `work` for each item, in any order. If it fails for several of them, the error is
    /// that of the first in the order of the items.
    ///
    /// # Errors
    /// Those of `work`.
    pub fn try_for_each<T: Send>(
        &self,
        items: Vec<T>,
        work: impl Fn(T) -> GmxResult<()> + Sync + Send,
    ) -> GmxResult<()> {
        self.map(items, work).into_iter().collect()
    }

    /// A vector of so many values for this step. What is in it is not said: write before you
    /// read, or take [`Team::zeroed`].
    ///
    /// Large arrays that are made in every step cost more than what is done with them: the
    /// system gives them in small pages when they are first written to, and takes them back at
    /// the end of the step. That is worse with several threads, which all wait for it. So
    /// [`Team::recycle`] keeps them.
    #[must_use]
    pub fn scratch<T: Copy + Default + Send + 'static>(&self, len: usize) -> Vec<T> {
        let kept = {
            let mut memory = self.memory.lock().unwrap_or_else(PoisonError::into_inner);
            // The smallest one that is large enough.
            let fits = |m: &Box<dyn Any + Send>| {
                m.downcast_ref::<Vec<T>>().map(Vec::capacity).filter(|&c| c >= len)
            };
            let sizes = memory.iter().enumerate().filter_map(|(i, m)| Some((fits(m)?, i)));
            sizes.min().map(|(_, i)| memory.swap_remove(i))
        };
        let mut v = kept.and_then(|m| m.downcast::<Vec<T>>().ok()).map_or_else(Vec::new, |v| *v);
        if v.is_empty() {
            return vec![T::default(); len];
        }
        v.resize(len, T::default());
        v
    }

    /// The same with the default of the type everywhere.
    #[must_use]
    pub fn zeroed<T: Copy + Default + Send + 'static>(&self, len: usize) -> Vec<T> {
        let mut v = self.scratch(len);
        v.fill(T::default());
        v
    }

    /// Takes back a vector that is no longer needed, for [`Team::scratch`].
    pub fn recycle<T: Send + 'static>(&self, v: Vec<T>) {
        let mut memory = self.memory.lock().unwrap_or_else(PoisonError::into_inner);
        if memory.len() < MAX_KEPT && !v.is_empty() {
            memory.push(Box::new(v));
        }
    }
}
