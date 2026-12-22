// SPDX-License-Identifier: LGPL-2.1-or-later
//! Preparation of simulations (layer L3, SPECS §5.2): what the GROMACS module
//! `gmxpreprocess` does.
//!
//! * [`grompp`] — making a run input file, with all that follows.
//! * [`cpp`] — the preprocessor of topology files.
//! * [`topology`] — reading topology files and the force fields they include.
//! * [`directives`] — the sections of topology files.
//! * [`mdp`] — files with run parameters.
//! * [`run_parameters`] — the run parameters in them.
//! * [`parameter_checks`] and [`system_checks`] — whether they make sense, alone and with the
//!   system.
//! * [`groups`], [`interaction_types`], [`virtual_sites`], [`correction_maps`],
//!   [`mass_repartitioning`], [`velocities`] — the parts of the run input.
//! * [`ions`] — replacing solvent by ions, and [`configuration`], the structure it changes.
//! * [`estimates`] — grids for long-range interactions, and what a run costs.
//! * [`types`] — atom types, interactions and molecule types while a topology is read.
//! * [`warnings`] — notes, warnings and errors on input files.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod bonds_to_constraints;
pub mod configuration;
pub mod conformation;
pub mod correction_maps;
pub mod cpp;
pub mod directives;
pub mod edit;
pub mod estimates;
mod exclusions;
mod force_field;
pub mod grompp;
pub mod groups;
pub mod insertion;
pub mod interaction_types;
pub mod ions;
pub mod mass_repartitioning;
pub mod mdp;
mod mdp_modules;
mod molecule;
mod morse;
pub mod parameter_checks;
pub mod pdb2gmx;
pub mod principal_axes;
pub mod pulling;
mod reference_positions;
pub mod run_parameters;
mod scan;
pub mod solvent;
mod structure;
pub mod system_checks;
pub mod topology;
pub mod types;
pub mod velocities;
pub mod virtual_sites;
pub mod warnings;

pub use bonds_to_constraints::BondConstraints;
pub use force_field::CombinationRule;
pub use molecule::{Coupled, Coupling};
