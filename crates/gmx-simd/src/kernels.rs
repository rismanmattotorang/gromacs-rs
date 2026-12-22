// SPDX-License-Identifier: LGPL-2.1-or-later
//! Kernels whose results are the same, bit for bit, at every level (T0).

use gmx_core::{GmxError, GmxResult, RVec};
use pulp::{Simd, WithSimd};

use crate::Level;

fn same_length(a: usize, b: usize) -> GmxResult<()> {
    if a == b { Ok(()) } else { Err(GmxError::InvalidInput("arrays of different lengths".into())) }
}

struct Add<'a> {
    to: &'a mut [f32],
    from: &'a [f32],
}

impl WithSimd for Add<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let (to, to_tail) = S::as_mut_simd_f32s(self.to);
        let (from, from_tail) = S::as_simd_f32s(self.from);
        for (to, from) in to.iter_mut().zip(from) {
            *to = simd.add_f32s(*to, *from);
        }
        for (to, from) in to_tail.iter_mut().zip(from_tail) {
            *to += *from;
        }
    }
}

/// Adds the forces of one buffer to another.
///
/// # Errors
/// `InvalidInput` for buffers of different lengths.
pub fn add(level: Level, to: &mut [RVec], from: &[RVec]) -> GmxResult<()> {
    same_length(to.len(), from.len())?;
    level.run(Add { to: to.as_flattened_mut(), from: from.as_flattened() });
    Ok(())
}

struct ScaledSum<'a> {
    out: &'a mut [f32],
    a: &'a [f32],
    scale: f32,
    b: &'a [f32],
}

impl WithSimd for ScaledSum<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let (out, out_tail) = S::as_mut_simd_f32s(self.out);
        let (a, a_tail) = S::as_simd_f32s(self.a);
        let (b, b_tail) = S::as_simd_f32s(self.b);
        let scale = simd.splat_f32s(self.scale);
        for ((out, a), b) in out.iter_mut().zip(a).zip(b) {
            // Not fused, as in the scalar loop below.
            *out = simd.add_f32s(*a, simd.mul_f32s(scale, *b));
        }
        for ((out, a), b) in out_tail.iter_mut().zip(a_tail).zip(b_tail) {
            *out = *a + self.scale * *b;
        }
    }
}

/// Sets `out` to `a + scale * b`: positions after a drift with velocities `b`, for one.
///
/// # Errors
/// `InvalidInput` for arrays of different lengths.
pub fn scaled_sum(
    level: Level,
    out: &mut [RVec],
    a: &[RVec],
    scale: f32,
    b: &[RVec],
) -> GmxResult<()> {
    same_length(out.len(), a.len())?;
    same_length(out.len(), b.len())?;
    let (a, b) = (a.as_flattened(), b.as_flattened());
    level.run(ScaledSum { out: out.as_flattened_mut(), a, scale, b });
    Ok(())
}
