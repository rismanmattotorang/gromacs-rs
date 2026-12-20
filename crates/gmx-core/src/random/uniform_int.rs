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
// Ported from: src/gromacs/random/uniformintdistribution.h @ ee69e670

use super::RandomEngine;
use crate::error::{GmxError, GmxResult};

/// An integer type [`UniformIntDistribution`] can produce.
pub trait UniformInt: Copy + PartialOrd + private::Sealed {
    /// `std::numeric_limits<T>::max()`.
    const MAX: Self;
    /// `std::numeric_limits<T>::digits` (value bits, excluding the sign).
    const DIGITS: u32;
    /// `b - a`, or `None` if it does not fit the type (undefined behaviour upstream).
    fn range(a: Self, b: Self) -> Option<Self>;
    /// The value as an unsigned 64-bit integer; only called for non-negative values.
    fn to_u64(self) -> u64;
    /// `a + offset`, where `0 <= offset <= b - a`.
    fn offset(a: Self, offset: u64) -> Self;
}

mod private {
    pub trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
}

macro_rules! impl_uniform_int {
    ($($t:ty => $digits:expr),*) => {$(
        impl UniformInt for $t {
            const MAX: Self = <$t>::MAX;
            const DIGITS: u32 = $digits;
            #[inline]
            fn range(a: Self, b: Self) -> Option<Self> {
                b.checked_sub(a)
            }
            #[inline]
            fn to_u64(self) -> u64 {
                self as u64
            }
            #[inline]
            fn offset(a: Self, offset: u64) -> Self {
                a.wrapping_add(offset as $t)
            }
        }
    )*};
}
impl_uniform_int!(i32 => 31, i64 => 63, u32 => 32, u64 => 64);

/// Uniform integer distribution on the closed interval `[a, b]`
/// (`gmx::UniformIntDistribution<IntType>`).
///
/// Uses rejection on the smallest number of bits that covers the range and keeps unused
/// random bits between calls, so the number of engine values consumed depends on the
/// history; call [`reset`](Self::reset) after restarting the engine.
///
/// # Deviation from upstream
/// For a `u64` range `b - a >= 2^63` all 64 random bits are needed, and upstream then
/// shifts a 64-bit value by 64 bits, which is undefined behaviour in C++; the oracle's
/// output for such a range differs from this implementation, which uses the 64 bits as
/// the algorithm intends. No GROMACS code path uses such a range; all other
/// ranges are bit-identical to the oracle (T0).
#[derive(Debug, Clone, Copy)]
pub struct UniformIntDistribution<T: UniformInt> {
    a: T,
    b: T,
    saved_bits: u64,
    saved_bits_left: u32,
}

impl<T: UniformInt> UniformIntDistribution<T> {
    /// Create the distribution.
    ///
    /// # Errors
    /// [`GmxError::InvalidInput`] unless `a <= b` (upstream asserts), and
    /// [`GmxError::Range`] if `b - a` overflows the type (undefined behaviour upstream).
    pub fn new(a: T, b: T) -> GmxResult<Self> {
        if b < a {
            return Err(GmxError::InvalidInput(
                "The uniform integer distribution requires a<=b".to_owned(),
            ));
        }
        if T::range(a, b).is_none() {
            return Err(GmxError::Range(
                "The uniform integer distribution range b-a overflows the integer type".to_owned(),
            ));
        }
        Ok(Self { a, b, saved_bits: 0, saved_bits_left: 0 })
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

    /// Discard saved random bits.
    pub fn reset(&mut self) {
        self.saved_bits_left = 0;
    }

    /// Draw one sample.
    ///
    /// # Errors
    /// Propagates engine exhaustion.
    pub fn sample<G: RandomEngine + ?Sized>(&mut self, rng: &mut G) -> GmxResult<T> {
        // `new` checked that the range is representable.
        let Some(range_t) = T::range(self.a, self.b) else {
            return Err(GmxError::Internal("uniform integer range not representable".to_owned()));
        };
        let range = range_t.to_u64();
        if range == 0 {
            return Ok(self.a);
        }
        let range_bits = if range == T::MAX.to_u64() { T::DIGITS } else { range.ilog2() + 1 };
        loop {
            if self.saved_bits_left < range_bits {
                self.saved_bits = rng.next_u64()?;
                self.saved_bits_left = u64::BITS;
            }
            // Upstream computes `saved - ((saved >> bits) << bits)`, i.e. the low bits.
            // For 64 bits its shift is undefined; here all 64 bits are used.
            let (result, rest) = if range_bits >= u64::BITS {
                (self.saved_bits, 0)
            } else {
                (self.saved_bits & ((1u64 << range_bits) - 1), self.saved_bits >> range_bits)
            };
            self.saved_bits = rest;
            self.saved_bits_left -= range_bits;
            if result <= range {
                return Ok(T::offset(self.a, result));
            }
        }
    }
}

impl<T: UniformInt> PartialEq for UniformIntDistribution<T> {
    /// Distributions compare by parameters only, as upstream.
    fn eq(&self, other: &Self) -> bool {
        self.a == other.a && self.b == other.b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::{RandomDomain, ThreeFry2x64};

    #[test]
    fn samples_cover_the_closed_interval() {
        let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
        let mut dist = UniformIntDistribution::<i32>::new(-3, 4).unwrap();
        let mut seen = [false; 8];
        for _ in 0..2000 {
            let v = dist.sample(&mut rng).unwrap();
            assert!((-3..=4).contains(&v));
            seen[(v + 3) as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn degenerate_and_full_ranges() {
        let mut rng = ThreeFry2x64::<8>::new(1, RandomDomain::Other);
        let mut one = UniformIntDistribution::<u32>::new(7, 7).unwrap();
        assert_eq!(one.sample(&mut rng).unwrap(), 7);
        let mut full = UniformIntDistribution::<u64>::new(0, u64::MAX).unwrap();
        let mut reference = ThreeFry2x64::<8>::new(1, RandomDomain::Other);
        assert_eq!(full.sample(&mut rng).unwrap(), reference.next_u64().unwrap());
        let mut pos = UniformIntDistribution::<i32>::new(0, i32::MAX).unwrap();
        assert!(pos.sample(&mut rng).unwrap() >= 0);
    }

    #[test]
    fn bits_are_reused_between_calls() {
        // A range of 0..=255 needs 8 bits: one engine value serves eight samples.
        let mut rng = ThreeFry2x64::<0>::from_key(3, 4);
        let mut dist = UniformIntDistribution::<u32>::new(0, 255).unwrap();
        for _ in 0..16 {
            dist.sample(&mut rng).unwrap();
        }
        assert!(dist.sample(&mut rng).is_err(), "third engine value must be requested");
    }

    #[test]
    fn invalid_ranges_are_errors() {
        assert!(matches!(UniformIntDistribution::<i32>::new(2, 1), Err(GmxError::InvalidInput(_))));
        assert!(matches!(
            UniformIntDistribution::<i32>::new(i32::MIN, i32::MAX),
            Err(GmxError::Range(_))
        ));
    }

    // Upstream tests UniformIntDistributionTest.Logical and .Reset.
    #[test]
    fn logical_and_reset() {
        let a = UniformIntDistribution::<i32>::new(2, 5).unwrap();
        assert_eq!(a, UniformIntDistribution::<i32>::new(2, 5).unwrap());
        assert_ne!(a, UniformIntDistribution::<i32>::new(3, 5).unwrap());
        assert_ne!(a, UniformIntDistribution::<i32>::new(2, 4).unwrap());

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
