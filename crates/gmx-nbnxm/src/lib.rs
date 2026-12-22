// SPDX-License-Identifier: LGPL-2.1-or-later
//! Non-bonded interactions of gromacs-rs (layer L1, SPECS §5.2).
//!
//! * [`constants`] — cut-off, reaction-field, Ewald, shift and switch constants, and the
//!   matrix of Lennard-Jones parameters.
//! * [`tables`] — the Ewald correction tables of the kernels.
//!
//! Pair search and the kernels themselves are not ported yet.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod constants;
pub mod tables;

pub use constants::{InteractionConstants, NonbondedSettings};
pub use tables::{EwaldCorrectionTable, EwaldTables};
