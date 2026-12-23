// SPDX-License-Identifier: LGPL-2.1-or-later
//! Every piece is done once, results keep their order, and errors do not depend on threads.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use gmx_core::GmxError;
use gmx_parallel::Team;

#[test]
fn every_item_is_done_once() {
    for threads in [1, 2, 3, 8] {
        let team = Team::new(threads).unwrap();
        assert_eq!(team.threads(), threads);
        for n in [0, 1, 2, 100, 1000] {
            let mut data = vec![0_usize; 3 * n];
            team.for_each(data.chunks_mut(3).enumerate().collect(), |(i, piece)| {
                piece.iter_mut().for_each(|v| *v += i + 1);
            });
            assert!(data.iter().enumerate().all(|(k, &v)| v == k / 3 + 1));
            assert_eq!(
                team.map((0..n).collect(), |i| i * i),
                (0..n).map(|i| i * i).collect::<Vec<_>>()
            );

            let (made, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let init = || made.fetch_add(1, Ordering::Relaxed);
            team.for_each_with(vec![(); n], init, |_, ()| {
                done.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(done.into_inner(), n);
            assert!(made.into_inner() <= n.max(1));
        }
    }
    assert!(Team::new(0).unwrap().threads() >= 1);
    assert_eq!(Team::default().threads(), 1);
}

#[test]
fn the_first_error_is_returned() {
    for threads in [1, 4] {
        let team = Team::new(threads).unwrap();
        let work = |i: usize| {
            if i % 7 == 3 { Err(GmxError::Range(format!("item {i}"))) } else { Ok(()) }
        };
        assert!(team.try_for_each(vec![0, 1, 2], work).is_ok());
        for _ in 0..50 {
            let error = team.try_for_each((0..200).collect(), work).unwrap_err();
            assert!(error.to_string().contains("item 3"), "{error}");
        }
    }
}

#[test]
fn memory_is_used_again() {
    let team = Team::default();
    for (len, wanted) in [(100, 100), (1000, 1000)] {
        let mut v = team.zeroed::<f32>(len);
        assert_eq!(v, vec![0.0; wanted]);
        v.fill(1.0);
        team.recycle(v);
    }
    // The smallest that fits, of the same type.
    let short = team.scratch::<f32>(50);
    assert_eq!((short.len(), short.capacity()), (50, 100));
    assert_eq!(team.zeroed::<u32>(60), vec![0; 60]);
    let long = team.zeroed::<f32>(70);
    assert_eq!((long.capacity(), long), (1000, vec![0.0; 70]));
    assert_eq!(team.scratch::<f32>(70), vec![0.0; 70]);
    team.recycle(short);
    assert_eq!(team.zeroed::<f32>(80), vec![0.0; 80]);
    // It does not grow without end.
    (0..1000).for_each(|_| team.recycle(vec![1_u8; 10]));
    assert_eq!(team.scratch::<u8>(0), vec![0; 0]);
}

/// Work inside of [`Team::enter`], with serial parts, nested calls and a return right after the
/// last piece. Threads that begin to wait on top of unfinished work would stop this for ever.
#[test]
fn entering_a_team_many_times() {
    for threads in [1, 2, 4, 7] {
        let team = Team::new(threads).unwrap();
        let mut sum = 0;
        for round in 0..3000_u64 {
            sum += team.enter(|| {
                let some = team.map((0..round % 23).collect(), |i| i);
                let more = AtomicU64::new(0);
                team.for_each_in_place((0..round % 7).collect(), |i| {
                    more.fetch_add(i, Ordering::Relaxed);
                });
                team.enter(|| some.iter().sum::<u64>() + more.load(Ordering::Relaxed))
            });
        }
        let want = |n: u64| n * n.saturating_sub(1) / 2;
        assert_eq!(sum, (0..3000).map(|r| want(r % 23) + want(r % 7)).sum::<u64>());
    }
}

/// Items stay with their thread, and a panic in the work of a team ends the call.
#[test]
fn items_in_place_and_panics() {
    let team = Team::new(3).unwrap();
    let place = || {
        let of = Mutex::new(vec![None; 10]);
        team.for_each_in_place((0..10).collect(), |i: usize| {
            of.lock().unwrap()[i] = std::thread::current().name().map(str::to_owned);
        });
        of.into_inner().unwrap()
    };
    let first = place();
    assert!(first.iter().all(Option::is_some));
    assert_eq!(first, place());
    assert_eq!(first, team.enter(place));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        team.enter(|| std::panic::resume_unwind(Box::new("stop")));
    }));
    assert!(result.is_err());
    assert_eq!(team.enter(|| 5), 5);
}

#[test]
fn two_things_at_the_same_time() {
    for threads in [1, 2, 4] {
        let team = Team::new(threads).unwrap();
        for _ in 0..2000 {
            // The first one gives out work of its own, as the pair forces do.
            let sum = AtomicU64::new(0);
            let (a, b) = team.enter(|| {
                team.join(
                    || {
                        team.for_each((1..=20).collect(), |i: u64| {
                            sum.fetch_add(i, Ordering::Relaxed);
                        });
                        sum.load(Ordering::Relaxed)
                    },
                    || "other",
                )
            });
            assert_eq!((a, b), (210, "other"));
        }
    }
}
