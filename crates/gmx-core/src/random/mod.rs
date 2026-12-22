// SPDX-License-Identifier: LGPL-2.1-or-later
//! Counter-based random numbers (SPECS §6.3, design rule R7, CLAUDE.md rule 6).
//!
//! The engine is Threefry2x64 with 13 rounds ([`ThreeFry2x64Fast`], of which
//! [`DefaultRandomEngine`] is the 64-counter-bit instance) or 20 rounds
//! ([`ThreeFry2x64`]). A stream is keyed by `(seed, RandomDomain)`. Per-atom streams use
//! a narrow internal counter (`ThreeFry2x64<0>` or `<8>` upstream) and are restarted at
//! the counter `(step, global atom index)`; the value drawn for an atom therefore does
//! not depend on how atoms are distributed over ranks, threads or devices (paper
//! Prop. 7). An engine with 64 counter bits leaves only the first counter word to the
//! caller.
//!
//! | Item | Tolerance class against the oracle |
//! |---|---|
//! | [`ThreeFry2x64General`] output, all rounds and counter widths | T0 |
//! | [`generate_canonical`], [`UniformRealDistribution`], [`UniformIntDistribution`] | T0 |
//! | [`NormalDistribution`] | T0 on a host whose `logf`/`log` equal the oracle's |
//! | [`GammaDistribution`], [`ExponentialDistribution`] | T0 on such a host |
//! | [`TabulatedNormalDistribution`] | T0 on such a host |

mod domain;
mod gamma;
mod normal;
mod shuffle;
mod tabulated_normal;
mod threefry;
mod uniform_int;
mod uniform_real;

pub use domain::RandomDomain;
pub use gamma::{ExponentialDistribution, GammaDistribution};
pub use normal::{NormalDistribution, NormalReal};
pub use shuffle::shuffle;
pub use tabulated_normal::TabulatedNormalDistribution;
pub use threefry::{DefaultRandomEngine, ThreeFry2x64, ThreeFry2x64Fast, ThreeFry2x64General};
pub use uniform_int::{UniformInt, UniformIntDistribution};
pub use uniform_real::{CanonicalReal, UniformRealDistribution, generate_canonical};

use crate::error::GmxResult;

/// A source of uniformly distributed 64-bit integers.
///
/// Drawing can fail: a Threefry stream has a finite internal counter and reports its
/// exhaustion as [`crate::GmxError::Internal`], as upstream throws `InternalError`.
pub trait RandomEngine {
    /// Draw the next 64 random bits.
    fn next_u64(&mut self) -> GmxResult<u64>;
}
