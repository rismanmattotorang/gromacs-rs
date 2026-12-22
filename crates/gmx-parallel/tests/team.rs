// SPDX-License-Identifier: LGPL-2.1-or-later
//! Every piece is done once, results keep their order, and errors do not depend on threads.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::atomic::{AtomicUsize, Ordering};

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
