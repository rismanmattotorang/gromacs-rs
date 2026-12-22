// SPDX-License-Identifier: LGPL-2.1-or-later
//! `gmx-core` — layer L0 of gromacs-rs.
//!
//! The substrate every other crate builds on: the error type, physical constants, small
//! vector and matrix helpers, periodic boundary conditions, the Threefry2x64 counter-based
//! random engine with its distributions, and schedule-independent summation.
//!
//! Items ported from GROMACS are bit-compatible with the pinned oracle
//! (`release-2027` @ `ee69e670`) unless their documentation states a tolerance class
//! (SPECS §13.2). Each ported file keeps the upstream licence header and is recorded in
//! `PORTING.toml`.
//!
//! This crate has no dependencies, no `unsafe` code, no I/O and no global state. The clock of
//! the system is read in [`timing`] only.
#![forbid(unsafe_code)]

pub mod eigen;
pub mod erfinv;
pub mod error;
pub mod fit;
pub mod math;
pub mod neighborhood;
pub mod pbc;
pub mod precision;
pub mod random;
pub mod softcore;
pub mod special;
pub mod sum;
pub mod timing;
pub mod units;

pub use error::{GmxError, GmxResult};
pub use math::{DVec, IVec, Matrix3, RVec};
