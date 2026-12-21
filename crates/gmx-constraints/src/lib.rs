// SPDX-License-Identifier: LGPL-2.1-or-later
//! Constraint algorithms of gromacs-rs (layer L1, SPECS §5.2).
//!
//! * [`settle`] — the analytical SETTLE algorithm for rigid three-site water.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod settle;

pub use settle::{SettleData, SettleParameters, csettle, settle_proj};
