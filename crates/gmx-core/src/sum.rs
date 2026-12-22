// SPDX-License-Identifier: LGPL-2.1-or-later
//! Schedule-independent summation (SPECS §6.6, design rule R6, paper Prop. 6).
//!
//! Floating-point addition is not associative, so a sum reduced in thread-arrival order
//! changes with the number of threads. Here the reduction tree is a function of the
//! input length only:
//!
//! 1. the input is cut into consecutive chunks of [`CHUNK`] elements;
//! 2. each chunk is summed left to right;
//! 3. the chunk sums are combined by a fixed balanced binary tree.
//!
//! Chunks can be summed in any order and on any thread; the result is bit-identical
//! (tolerance class T0 within the engine). This module is new code for gromacs-rs, not a
//! port: GROMACS reduces per-thread buffers in thread order.
//!
//! All sums are `f64` (CLAUDE.md rule 4).

/// Number of elements per chunk. Part of the definition of the result; do not change.
pub const CHUNK: usize = 4096;

/// Sum one chunk left to right.
#[inline]
#[must_use]
pub fn chunk_sum(chunk: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for &v in chunk {
        s += v;
    }
    s
}

/// Combine partial sums with a fixed balanced binary tree.
///
/// The tree splits a range of `n` partial sums at `n.next_power_of_two() / 2`, so the
/// shape depends only on `n`.
#[must_use]
pub fn tree_reduce(partials: &[f64]) -> f64 {
    match partials {
        [] => 0.0,
        [a] => *a,
        _ => {
            let split = partials.len().next_power_of_two() / 2;
            let (left, right) = partials.split_at(split);
            tree_reduce(left) + tree_reduce(right)
        }
    }
}

/// Number of chunks an input of `len` elements is cut into.
#[inline]
#[must_use]
pub const fn num_chunks(len: usize) -> usize {
    len.div_ceil(CHUNK)
}

/// Reproducible sum of `values`.
///
/// Equal, bit for bit, to computing [`chunk_sum`] of every [`CHUNK`]-sized chunk in any
/// order and passing the results, in chunk order, to [`tree_reduce`].
#[must_use]
pub fn reproducible_sum(values: &[f64]) -> f64 {
    let partials: Vec<f64> = values.chunks(CHUNK).map(chunk_sum).collect();
    tree_reduce(&partials)
}

/// Reproducible sum of single-precision values, accumulated in double precision.
#[must_use]
pub fn reproducible_sum_f32(values: &[f32]) -> f64 {
    let partials: Vec<f64> = values
        .chunks(CHUNK)
        .map(|c| {
            let mut s = 0.0_f64;
            for &v in c {
                s += f64::from(v);
            }
            s
        })
        .collect();
    tree_reduce(&partials)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::{DefaultRandomEngine, RandomDomain, UniformRealDistribution};

    fn data(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = DefaultRandomEngine::new(seed, RandomDomain::Other);
        let mut dist = UniformRealDistribution::<f64>::new(-1.0e6, 1.0e6).unwrap();
        (0..n).map(|_| dist.sample(&mut rng).unwrap()).collect()
    }

    #[test]
    fn empty_and_single() {
        assert_eq!(reproducible_sum(&[]), 0.0);
        assert_eq!(reproducible_sum(&[2.5]), 2.5);
        assert_eq!(num_chunks(0), 0);
        assert_eq!(num_chunks(CHUNK), 1);
        assert_eq!(num_chunks(CHUNK + 1), 2);
    }

    #[test]
    fn small_inputs_are_plain_left_to_right_sums() {
        let v = data(CHUNK, 1);
        let mut s = 0.0;
        for &x in &v {
            s += x;
        }
        assert_eq!(reproducible_sum(&v).to_bits(), s.to_bits());
    }

    // Prop. 6: the result is independent of the order in which chunks are evaluated,
    // which is what a thread schedule changes.
    #[test]
    fn result_is_independent_of_chunk_schedule() {
        for (n, seed) in [(1usize, 2u64), (4097, 3), (50_000, 4), (131_072, 5), (200_001, 6)] {
            let v = data(n, seed);
            let reference = reproducible_sum(&v);
            let nchunks = num_chunks(n);
            // Evaluate chunks in several permuted orders, as different schedules would.
            for stride in [1usize, 3, 7, 11] {
                let mut partials = vec![f64::NAN; nchunks];
                let mut order: Vec<usize> = (0..nchunks).collect();
                order.rotate_left(stride % nchunks.max(1));
                order.reverse();
                for &c in &order {
                    let lo = c * CHUNK;
                    let hi = (lo + CHUNK).min(n);
                    partials[c] = chunk_sum(&v[lo..hi]);
                }
                assert_eq!(tree_reduce(&partials).to_bits(), reference.to_bits(), "n = {n}");
            }
        }
    }

    #[test]
    fn tree_shape_depends_only_on_length() {
        // Five partials: ((p0 + p1) + (p2 + p3)) + p4.
        let p = [1.0e16, 1.0, -1.0e16, 1.0, 1.0];
        let expected = ((p[0] + p[1]) + (p[2] + p[3])) + p[4];
        assert_eq!(tree_reduce(&p).to_bits(), expected.to_bits());
    }

    #[test]
    fn close_to_the_exact_sum() {
        // Integers below 2^53 sum exactly in f64 in any order.
        let v: Vec<f64> = (1..=100_000).map(f64::from).collect();
        assert_eq!(reproducible_sum(&v), 5_000_050_000.0);
        let w: Vec<f32> = (1..=100_000u32).map(|i| i as f32).collect();
        assert_eq!(reproducible_sum_f32(&w), 5_000_050_000.0);
    }

    /// Numbers of very different size, whose sum mostly is another in any other order: in
    /// plain order, with another tree, with other chunks and backwards.
    #[test]
    fn the_order_is_the_documented_one() {
        let plain = |v: &[f64]| v.iter().fold(0.0, |sum, v| sum + v);
        let mut differences = [0; 4];
        for seed in 0..20 {
            let v: Vec<f64> = data(5 * CHUNK + 17, seed)
                .iter()
                .enumerate()
                .map(|(i, v)| v * 10f64.powi(i32::try_from(i % 31).unwrap() - 15))
                .collect();
            let p: Vec<f64> = v.chunks(CHUNK).map(plain).collect();
            let want = ((p[0] + p[1]) + (p[2] + p[3])) + (p[4] + p[5]);
            assert_eq!(reproducible_sum(&v).to_bits(), want.to_bits());
            let halves: Vec<f64> = v.chunks(CHUNK / 2).map(plain).collect();
            let reversed: Vec<f64> = v.iter().rev().copied().collect();
            let others = [plain(&v), plain(&p), tree_reduce(&halves), reproducible_sum(&reversed)];
            for (n, other) in differences.iter_mut().zip(others) {
                *n += i32::from(other.to_bits() != want.to_bits());
            }
            let single: Vec<f32> = v.iter().map(|&v| v as f32).collect();
            let double: Vec<f64> = single.iter().map(|&v| f64::from(v)).collect();
            assert_eq!(
                reproducible_sum_f32(&single).to_bits(),
                reproducible_sum(&double).to_bits()
            );
        }
        assert!(differences.iter().all(|&n| n >= 5), "{differences:?}");
    }
}
