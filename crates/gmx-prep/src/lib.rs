// SPDX-License-Identifier: LGPL-2.1-or-later
//! Preparation of simulations (layer L3, SPECS §5.2): what the GROMACS module
//! `gmxpreprocess` does.
//!
//! * [`cpp`] — the preprocessor of topology files.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cpp;
