// SPDX-License-Identifier: LGPL-2.1-or-later
//! Wrapper over the ways to use the random engine and the distributions of the pinned
//! GROMACS (`shim/gmxo_random.cpp`).

use core::ffi::c_int;

use gmx_core::GmxResult;

use crate::oracle::api;

unsafe extern "C" {
    fn gmxo_random_ops(
        engine: c_int,
        num_ops: c_int,
        ops: *const u64,
        values: *mut u64,
        failed: *mut c_int,
    );
    fn gmxo_random_draw(
        engine: c_int,
        kind: c_int,
        p: f64,
        q: f64,
        key: *const u64,
        ctr: *const u64,
        reset_each: c_int,
        n: c_int,
        out: *mut f64,
    ) -> c_int;
}

/// Engines of the shim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Engine {
    /// `ThreeFry2x64<2>`: eight numbers.
    Bits2 = 0,
    /// `ThreeFry2x64<8>`.
    Bits8 = 1,
    /// `ThreeFry2x64<64>`.
    Bits64 = 2,
    /// `ThreeFry2x64Fast<64>`, with 13 rounds.
    Fast64 = 3,
    /// `ThreeFry2x64<0>`: two numbers.
    Bits0 = 4,
}

/// Something that is done with an engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// `operator()`.
    Next,
    /// `restart`.
    Restart(u64, u64),
    /// `discard`.
    Discard(u64),
    /// `seed` with two words.
    Seed(u64, u64),
}

/// Does these things with one engine of key (0, 0) and gives the number of each, 0 where there
/// is none, or `None` where GROMACS threw an exception.
///
/// # Safety
/// With [`Engine::Bits0`] a third number, or `Discard`, writes outside of the counter.
#[must_use]
pub unsafe fn operate(engine: Engine, ops: &[Op]) -> Vec<Option<u64>> {
    let flat: Vec<u64> = ops
        .iter()
        .flat_map(|op| match *op {
            Op::Next => [0, 0, 0],
            Op::Restart(a, b) => [1, a, b],
            Op::Discard(n) => [2, n, 0],
            Op::Seed(a, b) => [3, a, b],
        })
        .collect();
    let (mut values, mut failed) = (vec![0; ops.len()], vec![0; ops.len()]);
    // SAFETY: `flat` has three numbers for each step, both results one, and the caller vouches
    // for the engine without counter.
    unsafe {
        gmxo_random_ops(
            engine as c_int,
            ops.len() as c_int,
            flat.as_ptr(),
            values.as_mut_ptr(),
            failed.as_mut_ptr(),
        );
    }
    values.iter().zip(&failed).map(|(v, f)| (*f == 0).then_some(*v)).collect()
}

/// Distributions of the shim with their parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Distribution {
    /// `UniformRealDistribution<float>(a, b)`.
    UniformF32(f32, f32),
    /// `UniformRealDistribution<double>(a, b)`.
    UniformF64(f64, f64),
    /// `NormalDistribution<float>(mean, stddev)`.
    NormalF32(f32, f32),
    /// `NormalDistribution<double>(mean, stddev)`.
    NormalF64(f64, f64),
    /// `GammaDistribution<float>(alpha, theta)`.
    Gamma(f32, f32),
    /// `TabulatedNormalDistribution<float>(mean, stddev)`.
    Tabulated(f32, f32),
    /// `UniformIntDistribution<int32_t>(a, b)`.
    Int(i32, i32),
}

/// Up to `n` numbers of a distribution on an engine with this key that starts at a counter,
/// fewer when the engine has no more. The distribution is reset before each `reset_each`-th.
///
/// # Safety
/// The parameters must be such that GROMACS takes them, and that the distribution ends; see
/// [`operate`] for the engine without counter.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] for too many numbers.
pub unsafe fn draw(
    engine: Engine,
    distribution: Distribution,
    key: [u64; 2],
    ctr: [u64; 2],
    reset_each: i32,
    n: usize,
) -> GmxResult<Vec<f64>> {
    use Distribution as D;
    let f = f64::from;
    let (kind, p, q) = match distribution {
        D::UniformF32(p, q) => (0, f(p), f(q)),
        D::UniformF64(p, q) => (1, p, q),
        D::NormalF32(p, q) => (2, f(p), f(q)),
        D::NormalF64(p, q) => (3, p, q),
        D::Gamma(p, q) => (4, f(p), f(q)),
        D::Tabulated(p, q) => (5, f(p), f(q)),
        D::Int(p, q) => (6, p.into(), q.into()),
    };
    let size = c_int::try_from(n).map_err(|_| api("too many numbers"))?;
    let mut out = vec![0.0; n];
    // SAFETY: `out` has room for `n` numbers, the key and the counter have two words each, and
    // the caller vouches for the rest.
    let got = unsafe {
        gmxo_random_draw(
            engine as c_int,
            kind,
            p,
            q,
            key.as_ptr(),
            ctr.as_ptr(),
            reset_each,
            size,
            out.as_mut_ptr(),
        )
    };
    out.truncate(usize::try_from(got).map_err(|_| api("an unknown distribution"))?);
    Ok(out)
}
