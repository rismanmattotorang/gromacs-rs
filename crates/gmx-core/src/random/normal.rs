//
// This file is part of the GROMACS molecular simulation package.
//
// Copyright 2015- The GROMACS Authors
// and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
// Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
//
// GROMACS is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public License
// as published by the Free Software Foundation; either version 2.1
// of the License, or (at your option) any later version.
//
// GROMACS is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with GROMACS; if not, see
// https://www.gnu.org/licenses, or write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
//
// If you want to redistribute modifications to GROMACS, please
// consider that scientific software is very special. Version
// control is crucial - bugs must be traceable. We will be happy to
// consider code for inclusion in the official distribution, but
// derived work must not be called official GROMACS. Details are found
// in the README & COPYING files - if they are missing, get the
// official version at https://www.gromacs.org.
//
// To help us fund GROMACS development, we humbly ask that you cite
// the research papers on the package. Check out https://www.gromacs.org.
//
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/random/normaldistribution.h @ ee69e670

use super::{CanonicalReal, RandomEngine, generate_canonical};
use crate::error::GmxResult;

/// A floating-point type [`NormalDistribution`] can produce (f32 or f64).
pub trait NormalReal: CanonicalReal {
    /// One polar Box–Muller attempt from two uniform values on `[-1, 1)`.
    ///
    /// Returns `(u * s, v * s)` with `s = sqrt(-2 ln(r) / r)`, `r = u² + v²`, or `None`
    /// if the point is rejected (`r > 1` or `r == 0`).
    fn polar(u: Self, v: Self) -> Option<(Self, Self)>;
    /// `value * stddev + mean`.
    fn scale(value: Self, stddev: Self, mean: Self) -> Self;
    /// The value -1.
    const MINUS_ONE: Self;
}

impl NormalReal for f32 {
    const MINUS_ONE: Self = -1.0;
    #[inline]
    fn polar(u: Self, v: Self) -> Option<(Self, Self)> {
        let r = u * u + v * v;
        if r > 1.0 || r == 0.0 {
            return None;
        }
        // Upstream writes `std::sqrt(-2.0 * std::log(s) / s)` with a float `s`: the
        // logarithm is evaluated in float, the product, quotient and square root in
        // double, and the result is rounded back to float.
        let s = (-2.0_f64 * f64::from(r.ln()) / f64::from(r)).sqrt() as f32;
        Some((u * s, v * s))
    }
    #[inline]
    fn scale(value: Self, stddev: Self, mean: Self) -> Self {
        value * stddev + mean
    }
}

impl NormalReal for f64 {
    const MINUS_ONE: Self = -1.0;
    #[inline]
    fn polar(u: Self, v: Self) -> Option<(Self, Self)> {
        let r = u * u + v * v;
        if r > 1.0 || r == 0.0 {
            return None;
        }
        let s = (-2.0 * r.ln() / r).sqrt();
        Some((u * s, v * s))
    }
    #[inline]
    fn scale(value: Self, stddev: Self, mean: Self) -> Self {
        value * stddev + mean
    }
}

/// Normal distribution by the polar Box–Muller method
/// (`gmx::NormalDistribution<RealType>`).
///
/// Samples are generated in pairs; the second of a pair is saved and returned by the
/// next call. Unlike the standard-library distributions, the sequence is the same on
/// every platform given the same engine, up to the host's `log` implementation.
#[derive(Debug, Clone, Copy)]
pub struct NormalDistribution<T: NormalReal> {
    mean: T,
    stddev: T,
    hot: bool,
    saved: T,
}

impl<T: NormalReal> NormalDistribution<T> {
    /// Create the distribution. Parameters are not validated, as upstream.
    #[must_use]
    pub fn new(mean: T, stddev: T) -> Self {
        Self { mean, stddev, hot: false, saved: T::ZERO }
    }

    /// Mean.
    #[must_use]
    pub fn mean(&self) -> T {
        self.mean
    }

    /// Standard deviation.
    #[must_use]
    pub fn stddev(&self) -> T {
        self.stddev
    }

    /// Forget the saved second sample of a pair.
    pub fn reset(&mut self) {
        self.hot = false;
    }

    /// Draw one sample.
    ///
    /// # Errors
    /// Propagates engine exhaustion.
    pub fn sample<G: RandomEngine + ?Sized>(&mut self, rng: &mut G) -> GmxResult<T> {
        let result = if self.hot {
            self.hot = false;
            self.saved
        } else {
            loop {
                // UniformRealDistribution(-1, 1): (b - a) * r + a.
                let u = T::affine(T::MINUS_ONE, T::ONE, generate_canonical(rng, T::DIGITS)?);
                let v = T::affine(T::MINUS_ONE, T::ONE, generate_canonical(rng, T::DIGITS)?);
                if let Some((first, second)) = T::polar(u, v) {
                    self.saved = second;
                    self.hot = true;
                    break first;
                }
            }
        };
        Ok(T::scale(result, self.stddev, self.mean))
    }
}

impl<T: NormalReal> PartialEq for NormalDistribution<T> {
    fn eq(&self, other: &Self) -> bool {
        self.mean == other.mean
            && self.stddev == other.stddev
            && self.hot == other.hot
            && (!self.hot || self.saved == other.saved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::{RandomDomain, ThreeFry2x64};

    #[test]
    fn sample_moments_match_parameters() {
        let mut rng = ThreeFry2x64::<64>::new(2027, RandomDomain::Other);
        let mut dist = NormalDistribution::<f64>::new(2.0, 5.0);
        let n = 200_000;
        let (mut s1, mut s2) = (0.0, 0.0);
        for _ in 0..n {
            let x = dist.sample(&mut rng).unwrap();
            s1 += x;
            s2 += x * x;
        }
        let mean = s1 / f64::from(n);
        let var = s2 / f64::from(n) - mean * mean;
        // Standard errors: 5/sqrt(n) = 0.011 for the mean, 25*sqrt(2/n) = 0.079 for the
        // variance; the bounds are five standard errors.
        assert!((mean - 2.0).abs() < 0.056, "mean {mean}");
        assert!((var - 25.0).abs() < 0.40, "variance {var}");
    }

    // Upstream tests NormalDistributionTest.Logical and .Reset.
    #[test]
    fn logical_and_reset() {
        let a = NormalDistribution::<f32>::new(2.0, 5.0);
        assert_eq!(a, NormalDistribution::<f32>::new(2.0, 5.0));
        assert_ne!(a, NormalDistribution::<f32>::new(3.0, 5.0));
        assert_ne!(a, NormalDistribution::<f32>::new(2.0, 4.0));

        let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
        let mut da = a;
        let mut db = a;
        let va = da.sample(&mut rng).unwrap();
        db.sample(&mut rng).unwrap();
        rng.restart(0, 0).unwrap();
        db.reset();
        assert_eq!(db.sample(&mut rng).unwrap(), va);
    }
}
