// SPDX-License-Identifier: LGPL-2.1-or-later
//! Vector code that is chosen for the processor at run time, with a scalar reference
//! (SPECS §5.2, ADR 0007).
//!
//! A kernel is written once, as a [`WithSimd`] of the crate `pulp`, for any vector width.
//! [`Level::run`] compiles it for the instructions of a [`Level`] and runs it. This replaces
//! the choice of `GMX_SIMD` when GROMACS is compiled.
//!
//! Each kernel says how its results at different levels compare: [`kernels`] has those that
//! are bit for bit the same at all of them, because each element is computed by itself and
//! without fused operations. Kernels that use fused operations, or that add up lanes, have a
//! tolerance class of their own.
//!
//! The kernel for pairs of atoms is `gmx_nbnxm::kernel_simd` (T1), next to its reference. There
//! is no `unsafe` code here; the prohibition goes when the first kernel needs `core::arch`.
#![forbid(unsafe_code)]

pub mod kernels;
pub mod real;

pub use pulp::{Simd, WithSimd};

/// Vectors of 512 bits, for kernels that treat their halves differently.
#[cfg(target_arch = "x86_64")]
pub mod wide {
    pub use pulp::x86::{V3, V4};
    pub use pulp::{b16, cast, f32x8, f32x16};
}

/// The instructions that a kernel is compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Level(Kind);

#[derive(Debug, Clone, Copy)]
enum Kind {
    Scalar,
    Four,
    Native(pulp::Arch),
}

impl PartialEq for Kind {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Native(a), Self::Native(b)) => {
                std::mem::discriminant(a) == std::mem::discriminant(b)
            }
            _ => std::mem::discriminant(self) == std::mem::discriminant(other),
        }
    }
}

impl Eq for Kind {}

struct Width;

impl WithSimd for Width {
    type Output = usize;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) -> usize {
        size_of::<S::f32s>() / size_of::<f32>()
    }
}

impl Level {
    /// One element after another: the reference.
    pub const SCALAR: Self = Self(Kind::Scalar);

    /// Four elements at a time without vector instructions. It is slow, and there for tests:
    /// kernels for vectors of 128 bits can be tested with it on every processor.
    pub const FOUR: Self = Self(Kind::Four);

    /// The best level of this processor with vectors of up to 256 bits.
    #[must_use]
    pub fn native() -> Self {
        let best = pulp::Arch::new();
        #[cfg(target_arch = "x86_64")]
        if let pulp::Arch::V4(v4) = best {
            return Self(Kind::Native(pulp::Arch::V3(*v4)));
        }
        Self(Kind::Native(best))
    }

    /// The level with the widest vectors: 512 bits with AVX-512, or [`Level::native`].
    #[must_use]
    pub fn widest() -> Self {
        Self(Kind::Native(pulp::Arch::new()))
    }

    /// A short name for people.
    #[must_use]
    pub fn name(self) -> &'static str {
        match (self.0, self.width()) {
            (Kind::Scalar, _) => "scalar",
            (_, 16) => "vectors of 512 bits",
            (_, 8) => "vectors of 256 bits",
            _ => "vectors of 128 bits",
        }
    }

    /// The instructions for vectors of 512 bits, at a level that has them.
    #[cfg(target_arch = "x86_64")]
    #[must_use]
    pub fn wide(self) -> Option<wide::V4> {
        match self.0 {
            Kind::Native(pulp::Arch::V4(v4)) => Some(v4),
            _ => None,
        }
    }

    /// The levels that can be tested on this processor.
    #[must_use]
    pub fn all() -> [Self; 4] {
        [Self::SCALAR, Self::FOUR, Self::native(), Self::widest()]
    }

    /// Number of `f32` in a vector.
    #[must_use]
    pub fn width(self) -> usize {
        self.run(Width)
    }

    /// Runs a kernel at this level.
    #[inline]
    pub fn run<K: WithSimd>(self, kernel: K) -> K::Output {
        match self.0 {
            Kind::Scalar => kernel.with_simd(pulp::Scalar::new()),
            Kind::Four => kernel.with_simd(pulp::Scalar128b),
            Kind::Native(arch) => arch.dispatch(kernel),
        }
    }
}

impl Default for Level {
    fn default() -> Self {
        Self::native()
    }
}
