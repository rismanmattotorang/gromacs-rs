// SPDX-License-Identifier: LGPL-2.1-or-later
//! Preparation of simulations (layer L3, SPECS §5.2): what the GROMACS module
//! `gmxpreprocess` does.
//!
//! * [`cpp`] — the preprocessor of topology files.
//! * [`topology`] — reading topology files and the force fields they include.
//! * [`directives`] — the sections of topology files.
//! * [`mdp`] — files with run parameters.
//! * [`run_parameters`] — the run parameters in them.
//! * [`types`] — atom types, interactions and molecule types while a topology is read.
//! * [`warnings`] — notes, warnings and errors on input files.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod bonds_to_constraints;
pub mod cpp;
pub mod directives;
mod exclusions;
mod force_field;
pub mod mdp;
mod mdp_modules;
mod molecule;
pub mod parameter_checks;
pub mod run_parameters;
mod scan;
pub mod topology;
pub mod types;
pub mod warnings;

pub use bonds_to_constraints::BondConstraints;
pub use force_field::CombinationRule;
pub use molecule::{Coupled, Coupling};
