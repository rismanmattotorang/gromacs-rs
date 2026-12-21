// SPDX-License-Identifier: LGPL-2.1-or-later
//! Constraint algorithms of gromacs-rs (layer L1, SPECS §5.2).
//!
//! * [`settle`] — the analytical SETTLE algorithm for rigid three-site water.
//! * [`shake`] — SHAKE and RATTLE, iterative distance constraints.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod settle;
pub mod shake;

pub use settle::{SettleData, SettleParameters, csettle, settle_proj};
pub use shake::{ShakeData, ShakeOptions, ShakeVariable, constrain_shake, cshake};
