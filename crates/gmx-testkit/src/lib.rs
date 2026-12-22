// SPDX-License-Identifier: LGPL-2.1-or-later
//! `gmx-testkit` — shared test support. Never a dependency of a library crate.
//!
//! * [`Gen`]: a deterministic input generator on top of the ported Threefry engine, so
//!   that property and differential tests need no external crate and every failure is
//!   reproducible from its seed.
//! * [`boxes`]: a catalogue of simulation boxes, valid and invalid.
//! * [`cmp`]: bitwise and ULP comparisons with readable failure reports.
//! * [`refdata`]: reader for the XML reference data of the GROMACS test suite.
#![forbid(unsafe_code)]

pub mod boxes;
pub mod cmp;
pub mod coords;
pub mod refdata;

use gmx_core::random::{DefaultRandomEngine, RandomDomain};
use gmx_core::{Matrix3, RVec};

/// Deterministic generator of test inputs.
#[derive(Debug)]
pub struct Gen {
    rng: DefaultRandomEngine,
}

impl Gen {
    /// Create a generator; equal seeds give equal sequences on every platform.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self { rng: DefaultRandomEngine::new(seed, RandomDomain::Other) }
    }

    /// 64 random bits.
    pub fn u64(&mut self) -> u64 {
        // The default engine provides 2^65 values per stream; a test cannot exhaust it.
        self.rng.next_u64().unwrap_or(0)
    }

    /// Uniform integer in `0..n` (`n > 0`; slightly biased, which is fine for tests).
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.u64() % n }
    }

    /// Uniform integer in `lo..=hi`.
    pub fn int(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo) as u64 + 1;
        lo + self.below(span) as i64
    }

    /// True with probability `p`.
    pub fn chance(&mut self, p: f64) -> bool {
        self.f64(0.0, 1.0) < p
    }

    /// Uniform double in `[lo, hi)`.
    pub fn f64(&mut self, lo: f64, hi: f64) -> f64 {
        let r = (self.u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + (hi - lo) * r
    }

    /// Uniform float in `[lo, hi]`.
    pub fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        self.f64(f64::from(lo), f64::from(hi)) as f32
    }

    /// One element of a non-empty slice.
    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u64) as usize]
    }

    /// A point with each coordinate uniform in `[lo, hi]`.
    pub fn point(&mut self, lo: f32, hi: f32) -> RVec {
        [self.f32(lo, hi), self.f32(lo, hi), self.f32(lo, hi)]
    }

    /// `n` points spread around a box: most within a few box lengths, some far away and
    /// some exactly on multiples of half a box vector, where reductions change branch.
    pub fn points_around(&mut self, b: &Matrix3, n: usize) -> Vec<RVec> {
        let l = b[0][0].abs().max(b[1][1].abs()).max(b[2][2].abs());
        // Around the origin if there is no box.
        let l = if l > 0.0 && l.is_finite() { l } else { 1.0 };
        (0..n)
            .map(|_| match self.below(10) {
                0 => self.point(-40.0 * l, 40.0 * l),
                1 => {
                    let k = [self.int(-4, 4), self.int(-4, 4), self.int(-4, 4)];
                    let mut p = [0.0f32; 3];
                    for (i, row) in b.iter().enumerate() {
                        for d in 0..3 {
                            p[d] += 0.5 * k[i] as f32 * row[d];
                        }
                    }
                    p
                }
                _ => self.point(-2.5 * l, 3.5 * l),
            })
            .collect()
    }
}
