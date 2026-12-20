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
// Ported from: src/gromacs/random/uniformrealdistribution.h @ ee69e670

use super::RandomEngine;
use crate::error::{GmxError, GmxResult};

/// A floating-point type [`generate_canonical`] can produce (f32 or f64).
pub trait CanonicalReal: Copy + PartialOrd + private::Sealed {
    /// Significand bits (`std::numeric_limits<T>::digits`).
    const DIGITS: u32;
    /// Convert 64 random bits to `bits / 2^64`, rounding to nearest like the C++
    /// integer-to-float conversion followed by a division by `2^64`.
    fn from_bits_over_2_pow_64(bits: u64) -> Self;
    /// The value 1.
    const ONE: Self;
    /// The value 0.
    const ZERO: Self;
    /// `(b - a) * r + a`, evaluated in this type.
    fn affine(a: Self, b: Self, r: Self) -> Self;
}

mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

impl CanonicalReal for f32 {
    const DIGITS: u32 = f32::MANTISSA_DIGITS;
    const ONE: Self = 1.0;
    const ZERO: Self = 0.0;
    #[inline]
    fn from_bits_over_2_pow_64(bits: u64) -> Self {
        // 2^64 is exact in f32; the conversion rounds to nearest even.
        bits as f32 / 18_446_744_073_709_551_616.0_f32
    }
    #[inline]
    fn affine(a: Self, b: Self, r: Self) -> Self {
        (b - a) * r + a
    }
}

impl CanonicalReal for f64 {
    const DIGITS: u32 = f64::MANTISSA_DIGITS;
    const ONE: Self = 1.0;
    const ZERO: Self = 0.0;
    #[inline]
    fn from_bits_over_2_pow_64(bits: u64) -> Self {
        bits as f64 / 18_446_744_073_709_551_616.0_f64
    }
    #[inline]
    fn affine(a: Self, b: Self, r: Self) -> Self {
        (b - a) * r + a
    }
}

/// Uniform value in `[0, 1)` from at least `bits` random bits
/// (`gmx::generateCanonical<RealType, Bits>`).
///
/// With a 64-bit engine exactly one value is drawn for any `bits <= 64`. The C++
/// standard algorithm can return 1.0 when `bits` equals the number of significand bits;
/// as upstream, that result is replaced by 0.0, which keeps the number of engine calls
/// fixed. For smaller `bits` upstream does not apply the replacement, and neither does
/// this function.
///
/// # Errors
/// Propagates engine exhaustion.
#[inline]
pub fn generate_canonical<T: CanonicalReal, G: RandomEngine + ?Sized>(
    rng: &mut G,
    bits: u32,
) -> GmxResult<T> {
    let real_bits = T::DIGITS.min(bits);
    let result = T::from_bits_over_2_pow_64(rng.next_u64()?);
    if real_bits == T::DIGITS && result == T::ONE { Ok(T::ZERO) } else { Ok(result) }
}

/// Uniform real distribution on `[a, b)` (`gmx::UniformRealDistribution<RealType>`).
///
/// One engine value is consumed per sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformRealDistribution<T: CanonicalReal> {
    a: T,
    b: T,
}

impl<T: CanonicalReal> UniformRealDistribution<T> {
    /// Create the distribution.
    ///
    /// # Errors
    /// [`GmxError::InvalidInput`] unless `a < b` (upstream asserts).
    pub fn new(a: T, b: T) -> GmxResult<Self> {
        if a < b {
            Ok(Self { a, b })
        } else {
            Err(GmxError::InvalidInput("The uniform real distribution requires a<b".to_owned()))
        }
    }

    /// The standard distribution on `[0, 1)`.
    #[must_use]
    pub fn standard() -> Self {
        Self { a: T::ZERO, b: T::ONE }
    }

    /// Lower bound.
    #[must_use]
    pub fn a(&self) -> T {
        self.a
    }

    /// Upper bound.
    #[must_use]
    pub fn b(&self) -> T {
        self.b
    }

    /// Present for API parity; the distribution has no internal state.
    pub fn reset(&mut self) {}

    /// Draw one sample.
    ///
    /// # Errors
    /// Propagates engine exhaustion.
    #[inline]
    pub fn sample<G: RandomEngine + ?Sized>(&mut self, rng: &mut G) -> GmxResult<T> {
        let r = generate_canonical::<T, G>(rng, T::DIGITS)?;
        Ok(T::affine(self.a, self.b, r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::{RandomDomain, ThreeFry2x64};

    struct Fixed(u64);
    impl RandomEngine for Fixed {
        fn next_u64(&mut self) -> GmxResult<u64> {
            Ok(self.0)
        }
    }

    #[test]
    fn one_is_replaced_by_zero_only_at_full_precision() {
        // u64::MAX rounds to 2^64 in both formats, giving exactly 1.0.
        assert_eq!(generate_canonical::<f32, _>(&mut Fixed(u64::MAX), 24).unwrap(), 0.0);
        assert_eq!(generate_canonical::<f64, _>(&mut Fixed(u64::MAX), 53).unwrap(), 0.0);
        assert_eq!(generate_canonical::<f32, _>(&mut Fixed(u64::MAX), 23).unwrap(), 1.0);
        assert_eq!(generate_canonical::<f64, _>(&mut Fixed(0), 53).unwrap(), 0.0);
        assert_eq!(generate_canonical::<f64, _>(&mut Fixed(1 << 63), 53).unwrap(), 0.5);
    }

    #[test]
    fn samples_stay_in_range() {
        let mut rng = ThreeFry2x64::<64>::new(123456, RandomDomain::Other);
        let mut d32 = UniformRealDistribution::<f32>::new(2.0, 5.0).unwrap();
        let mut d64 = UniformRealDistribution::<f64>::new(-1.0, 1.0).unwrap();
        for _ in 0..4096 {
            let x = d32.sample(&mut rng).unwrap();
            assert!((2.0..=5.0).contains(&x));
            let y = d64.sample(&mut rng).unwrap();
            assert!((-1.0..1.0).contains(&y));
        }
    }

    #[test]
    fn invalid_bounds_are_an_error() {
        assert!(UniformRealDistribution::<f32>::new(1.0, 1.0).is_err());
        assert!(UniformRealDistribution::<f64>::new(2.0, 1.0).is_err());
        assert!(UniformRealDistribution::<f64>::new(f64::NAN, 1.0).is_err());
    }

    // Upstream test UniformRealDistributionTest.Reset.
    #[test]
    fn restart_reproduces_samples() {
        let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
        let mut a = UniformRealDistribution::<f32>::new(2.0, 5.0).unwrap();
        let mut b = a;
        let va = a.sample(&mut rng).unwrap();
        b.sample(&mut rng).unwrap();
        rng.restart(0, 0).unwrap();
        b.reset();
        assert_eq!(b.sample(&mut rng).unwrap(), va);
    }
}
