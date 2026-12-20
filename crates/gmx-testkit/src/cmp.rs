// SPDX-License-Identifier: LGPL-2.1-or-later
//! Comparisons for the tolerance classes of SPECS §13.2.

use std::fmt::Debug;

/// A value that can be compared bit for bit (tolerance class T0).
pub trait Bits {
    /// The bit pattern, widened to 64 bits.
    fn bits(&self) -> u64;
}

impl Bits for f32 {
    fn bits(&self) -> u64 {
        u64::from(self.to_bits())
    }
}
impl Bits for f64 {
    fn bits(&self) -> u64 {
        self.to_bits()
    }
}
impl Bits for i32 {
    fn bits(&self) -> u64 {
        *self as u32 as u64
    }
}
impl Bits for u64 {
    fn bits(&self) -> u64 {
        *self
    }
}

/// Index of the first element whose bits differ, or of the length mismatch.
#[must_use]
pub fn first_bit_difference<T: Bits>(ours: &[T], oracle: &[T]) -> Option<usize> {
    if ours.len() != oracle.len() {
        return Some(ours.len().min(oracle.len()));
    }
    ours.iter().zip(oracle).position(|(a, b)| a.bits() != b.bits())
}

/// Assert that two sequences are bitwise equal (T0); NaNs must have equal payloads and
/// zeros equal signs.
///
/// # Panics
/// Panics with the first differing index and a description of the case.
#[track_caller]
pub fn assert_bits_eq<T: Bits + Debug>(ours: &[T], oracle: &[T], case: &dyn Debug) {
    if let Some(i) = first_bit_difference(ours, oracle) {
        // A test assertion: panicking is its purpose.
        #[allow(clippy::panic)]
        {
            panic!(
                "T0 mismatch at index {i} of {} (oracle {}): ours {:?} ({:#x}) vs oracle {:?} ({:#x})\ncase: {case:?}",
                ours.len(),
                oracle.len(),
                ours.get(i),
                ours.get(i).map_or(0, Bits::bits),
                oracle.get(i),
                oracle.get(i).map_or(0, Bits::bits),
            );
        }
    }
}

/// Flatten vectors to scalars for [`assert_bits_eq`].
#[must_use]
pub fn flat<const N: usize, T: Copy>(v: &[[T; N]]) -> Vec<T> {
    v.iter().flatten().copied().collect()
}

/// Distance between two doubles in units in the last place; `u64::MAX` if either is NaN
/// or the signs differ (except for ±0).
#[must_use]
pub fn ulp_distance(a: f64, b: f64) -> u64 {
    if a == b {
        return 0;
    }
    if a.is_nan() || b.is_nan() || (a < 0.0) != (b < 0.0) {
        return u64::MAX;
    }
    a.to_bits().abs_diff(b.to_bits())
}

/// True if `a` and `b` agree to a relative tolerance, with an absolute floor.
#[must_use]
pub fn rel_close(a: f64, b: f64, rel: f64, abs: f64) -> bool {
    let diff = (a - b).abs();
    diff <= abs || diff <= rel * a.abs().max(b.abs())
}
