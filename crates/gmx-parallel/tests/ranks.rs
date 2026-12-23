// SPDX-License-Identifier: LGPL-2.1-or-later
//! Ranks as threads: the order of messages, sums that do not depend on timing, and errors
//! that end all ranks. Every test has a time limit, since a fault here shows as waiting.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::time::Duration;

use gmx_core::{GmxError, GmxResult};
use gmx_parallel::ranks::{Rank, run};

/// The result of `test`, or a panic if it takes longer than a minute.
fn in_time<R: Send + 'static>(test: impl FnOnce() -> R + Send + 'static) -> R {
    let (done, wait) = channel();
    std::thread::spawn(move || done.send(test()));
    wait.recv_timeout(Duration::from_secs(60)).expect("ranks wait for each other")
}

#[test]
fn messages_of_a_sender_and_tag_keep_their_order() {
    let got = in_time(|| {
        run(4, |rank: &Rank| {
            assert_eq!(rank.count(), 4);
            assert_eq!(rank.is_main(), rank.id() == 0);
            // Everybody sends to everybody, with two tags mixed.
            for to in 0..rank.count() {
                for n in 0..50_usize {
                    rank.send(to, (n % 2) as u32, (rank.id(), n))?;
                }
            }
            // And asks for them in another order: the last sender first, the odd tag first.
            let mut got = Vec::new();
            for from in (0..rank.count()).rev() {
                for tag in [1, 0] {
                    for _ in 0..25 {
                        let (sender, n): (usize, usize) = rank.receive(from, tag)?;
                        assert_eq!((sender, n % 2), (from, tag as usize));
                        got.push(n);
                    }
                }
            }
            Ok(got)
        })
        .unwrap()
    });
    let odd: Vec<usize> = (0..50).filter(|n| n % 2 == 1).collect();
    let even: Vec<usize> = (0..50).filter(|n| n % 2 == 0).collect();
    let one: Vec<usize> = odd.into_iter().chain(even).collect();
    assert_eq!(got, vec![one.repeat(4); 4]);
}

/// A sum whose value depends on the order: in the order of the ranks, every time.
#[test]
fn sums_are_taken_in_the_order_of_the_ranks() {
    let parts = [1e16, 1.0, -1e16, 1.0, 3.0, 1e-3, -2.5, 7.0];
    for count in [1, 2, 3, 5, 8] {
        let expected = parts[1..count].iter().fold(parts[0], |a, b| a + b);
        let lowest = parts[..count].iter().copied().fold(f64::INFINITY, f64::min);
        for _ in 0..20 {
            let got = in_time(move || {
                run(count, |rank: &Rank| {
                    // Later ranks are there first.
                    std::thread::sleep(Duration::from_micros(200 * (count - rank.id()) as u64));
                    let mut values = [parts[rank.id()], rank.id() as f64];
                    rank.sum(&mut values)?;
                    let mut least = [parts[rank.id()]];
                    rank.reduce(&mut least, f64::min)?;
                    Ok((values, least[0]))
                })
                .unwrap()
            });
            let ids = (count * (count - 1) / 2) as f64;
            for (rank, (sum, least)) in got.iter().enumerate() {
                assert_eq!(sum[0].to_bits(), expected.to_bits(), "{count} ranks, rank {rank}");
                assert_eq!((sum[1], *least), (ids, lowest));
            }
        }
    }
    // The order matters for these numbers, or the test would say nothing.
    let backwards = parts[..4].iter().rev().fold(0.0, |a, b| a + b);
    assert_ne!(parts[..4].iter().fold(0.0, |a, b| a + b), backwards);
}

#[test]
fn a_value_goes_from_one_rank_to_all() {
    let got = in_time(|| {
        run(5, |rank: &Rank| {
            let text = rank.broadcast(3, (rank.id() == 3).then(|| "from three".to_owned()))?;
            // What the others pass is not looked at.
            let number = rank.broadcast(0, Some(10 + rank.id()))?;
            rank.barrier()?;
            Ok((text, number))
        })
        .unwrap()
    });
    assert_eq!(got, vec![("from three".to_owned(), 10); 5]);
}

/// Nobody passes a barrier before all have arrived.
#[test]
fn a_barrier_waits_for_all() {
    let arrived = std::sync::Arc::new(AtomicUsize::new(0));
    let seen = {
        let arrived = std::sync::Arc::clone(&arrived);
        in_time(move || {
            run(6, |rank: &Rank| {
                std::thread::sleep(Duration::from_millis(3 * rank.id() as u64));
                arrived.fetch_add(1, Ordering::SeqCst);
                rank.barrier()?;
                Ok(arrived.load(Ordering::SeqCst))
            })
            .unwrap()
        })
    };
    assert_eq!(seen, [6; 6]);
}

#[test]
fn one_rank_works_alone() {
    let got = run(1, |rank: &Rank| {
        rank.send(0, 7, 1.5_f32)?;
        let mut sum = [2.0];
        rank.sum(&mut sum)?;
        rank.barrier()?;
        let back: f32 = rank.receive(0, 7)?;
        Ok((back, sum[0], rank.broadcast(0, Some('a'))?, std::thread::current().id()))
    })
    .unwrap();
    // On the thread of the caller.
    assert_eq!(got, [(1.5, 2.0, 'a', std::thread::current().id())]);
}

/// A rank that fails ends those that wait for it, and its error is the one that is returned.
#[test]
fn an_error_on_one_rank_ends_all() {
    for failing in [0, 2, 3] {
        let error = in_time(move || {
            run(4, |rank: &Rank| -> GmxResult<()> {
                if rank.id() == failing {
                    std::thread::sleep(Duration::from_millis(20));
                    return Err(GmxError::SimulationInstability(format!("rank {failing}")));
                }
                // For a message that never comes.
                rank.receive::<u8>(failing, 1).map(|_| ())
            })
            .unwrap_err()
        });
        assert!(
            matches!(&error, GmxError::SimulationInstability(m) if *m == format!("rank {failing}")),
            "{error:?}"
        );
    }
    // Of two that fail by themselves, the one with the lower number.
    let error = in_time(|| {
        run(3, |rank: &Rank| -> GmxResult<()> {
            match rank.id() {
                0 => rank.barrier(),
                id => Err(GmxError::InvalidInput(format!("{id}"))),
            }
        })
        .unwrap_err()
    });
    assert!(matches!(&error, GmxError::InvalidInput(m) if m == "1"), "{error:?}");
    // Sums and broadcasts end as well.
    let error = in_time(|| {
        run(3, |rank: &Rank| -> GmxResult<f64> {
            if rank.id() == 1 {
                return Err(GmxError::Internal("one".into()));
            }
            let mut value = [1.0];
            rank.sum(&mut value)?;
            rank.broadcast(1, None::<f64>)
        })
        .unwrap_err()
    });
    assert!(matches!(&error, GmxError::Internal(m) if m == "one"), "{error:?}");
}

#[test]
fn a_panic_on_a_rank_reaches_the_caller() {
    let caught = in_time(|| {
        std::panic::catch_unwind(|| {
            run(3, |rank: &Rank| -> GmxResult<()> {
                assert!(rank.id() != 1, "rank one gives up");
                rank.receive::<u8>(1, 0).map(|_| ())
            })
        })
    });
    let panic = caught.unwrap_err();
    let text = match panic.downcast_ref::<&str>() {
        Some(text) => (*text).to_owned(),
        None => panic.downcast_ref::<String>().cloned().unwrap_or_default(),
    };
    assert!(text.contains("rank one gives up"), "{text}");
}

#[test]
fn what_makes_no_sense_is_an_error() {
    assert!(matches!(run(0, |_| Ok(())), Err(GmxError::InvalidInput(_))));
    let errors = in_time(|| {
        run(2, |rank: &Rank| {
            let other = 1 - rank.id();
            let mut errors = vec![
                rank.send(2, 0, 1_u8).unwrap_err(),
                rank.receive::<u8>(5, 0).unwrap_err(),
                rank.send(other, u32::MAX, 1_u8).unwrap_err(),
                rank.broadcast(9, Some(1_u8)).unwrap_err(),
            ];
            // A message of another type than the receiver expects.
            rank.send(other, 3, 1.0_f32)?;
            errors.push(rank.receive::<f64>(other, 3).unwrap_err());
            // Different numbers of values in a sum: all ranks are told.
            let mut values = vec![1.0; 2 + rank.id()];
            errors.push(rank.sum(&mut values).unwrap_err());
            // The ranks can go on after these.
            let mut sum = [1.0];
            rank.sum(&mut sum)?;
            assert_eq!(sum, [2.0]);
            if rank.id() == 1 {
                errors.push(rank.broadcast(1, None::<u8>).unwrap_err());
            }
            Ok(errors)
        })
        .unwrap()
    });
    for (rank, errors) in errors.iter().enumerate() {
        let kinds: Vec<&str> = errors
            .iter()
            .map(|e| match e {
                GmxError::Range(_) => "range",
                GmxError::ParallelConsistency(_) => "consistency",
                GmxError::InvalidInput(_) => "input",
                _ => "other",
            })
            .collect();
        let mut expected = vec!["range", "range", "range", "range", "consistency", "consistency"];
        if rank == 1 {
            expected.push("input");
        }
        assert_eq!(kinds, expected, "rank {rank}: {errors:?}");
    }
}

/// Many messages around a ring, with sums between: no rank waits for ever, and the result is
/// the same every time.
#[test]
fn a_ring_of_messages_and_sums() {
    let once = || {
        in_time(|| {
            run(7, |rank: &Rank| {
                let (n, id) = (rank.count(), rank.id());
                let mut value = 1.0 / (1.0 + id as f64);
                for step in 0..200 {
                    rank.send((id + 1) % n, step, value)?;
                    rank.send((id + n - 1) % n, step, -0.5 * value)?;
                    let left: f64 = rank.receive((id + n - 1) % n, step)?;
                    let right: f64 = rank.receive((id + 1) % n, step)?;
                    value = 0.3 * value + left + 0.1 * right;
                    if step % 10 == 0 {
                        let mut total = [value, value * value];
                        rank.sum(&mut total)?;
                        value += 1e-3 * total[0] / total[1].sqrt();
                    }
                }
                Ok(value.to_bits())
            })
            .unwrap()
        })
    };
    let first = once();
    assert_eq!(first.len(), 7);
    for _ in 0..5 {
        assert_eq!(once(), first);
    }
}

/// Ranks that do not agree on what they exchange are told so; none waits for ever and no
/// message is lost without a word.
#[test]
fn ranks_that_do_not_agree_are_told() {
    let text = |r: GmxResult<Vec<()>>| match r {
        Err(GmxError::ParallelConsistency(text)) => text,
        other => panic!("{other:?}"),
    };
    in_time(move || {
        for _ in 0..50 {
            // A rank waits for a message of one that ends well without sending it.
            let got = run(2, |rank: &Rank| {
                if rank.id() == 0 {
                    rank.receive::<u8>(1, 1)?;
                }
                Ok(())
            });
            assert_eq!(
                text(got),
                "rank 0 waits for a message of rank 1 with tag 1 that is not sent"
            );
            // The last message of a rank that ends is still received.
            let got = run(3, |rank: &Rank| {
                if rank.id() == 2 {
                    rank.send(0, 4, 7_u8)?;
                    return Ok(0);
                }
                std::thread::sleep(Duration::from_millis(2));
                if rank.id() == 0 { rank.receive::<u8>(2, 4) } else { Ok(0) }
            });
            assert_eq!(got.unwrap(), [7, 0, 0]);
            // A sum that one rank does not take part in.
            let got = run(3, |rank: &Rank| {
                if rank.id() < 2 {
                    rank.sum(&mut [1.0])?;
                }
                Ok(())
            });
            assert!(text(got).contains("waits for a message of rank 2"));
            // A rank waits for a message of its own.
            let got = run(2, |rank: &Rank| rank.receive::<u8>(rank.id(), 0).map(|_| ()));
            assert_eq!(
                text(got),
                "rank 0 waits for a message of rank 0 with tag 0 that is not sent"
            );
            // Every rank learns that the numbers of values differ.
            let got = run(3, |rank: &Rank| {
                let mut values = vec![1_u32; if rank.id() == 2 { 0 } else { 2 }];
                let told = rank.reduce(&mut values, |a, b| a + b).is_err();
                assert!(told, "rank {}", rank.id());
                Ok(())
            });
            got.unwrap();
            // Messages that nobody asks for, also to a rank that has ended.
            let got = run(2, |rank: &Rank| {
                rank.send(1 - rank.id(), 3, 1_u8)?;
                rank.barrier()
            });
            assert_eq!(text(got), "a message of rank 1 to rank 0 with tag 3 was not received");
            let got = run(2, |rank: &Rank| {
                if rank.id() == 0 {
                    std::thread::sleep(Duration::from_millis(3));
                    rank.send(1, 9, 1_u8)?;
                }
                Ok(())
            });
            assert_eq!(text(got), "a message of rank 0 to rank 1 with tag 9 was not received");
        }
    });
}

/// A reduction takes what the ranks so far have as its first argument and the next rank's
/// value as its second.
#[test]
fn a_reduction_goes_through_the_ranks_in_order() {
    let got = in_time(|| {
        run(4, |rank: &Rank| {
            let mut digits = [rank.id() as u64 + 1, 9 - rank.id() as u64];
            rank.reduce(&mut digits, |so_far, next| so_far * 10 + next)?;
            Ok(digits)
        })
    });
    assert_eq!(got.unwrap(), [[1234, 9876]; 4]);
}
