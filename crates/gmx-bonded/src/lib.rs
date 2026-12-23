// SPDX-License-Identifier: LGPL-2.1-or-later
//! Listed interactions of gromacs-rs (layer L1, SPECS §5.2).
//!
//! * [`kernels`] — the scalar kernels of `listed_forces/bonded.cpp`: bonds, angles and
//!   dihedrals, with energies, shift forces and dV/dλ; CMAP and tabulated interactions.
//! * [`pairs`] — listed Lennard-Jones and Coulomb pairs, plain and perturbed.
//! * [`posres`] — position restraints and flat-bottomed position restraints.
//! * [`distance_restraints`], [`orientation_restraints`] — restraints from NMR.
//! * [`listed`] — the driver over all functions of a local topology.
//! * [`gpu`] — bonds, angles, dihedrals and pairs on graphics cards, within rounding of the others.
//!
//! The kernels keep the operand order and the intermediate precision of the reference
//! implementation, so that their results are equal bit for bit on the same machine.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod cmap;
pub mod distance_restraints;
pub mod gpu;
pub mod kernels;
pub mod listed;
pub mod orientation_restraints;
pub mod pairs;
pub mod posres;
mod restcbt;
mod tab;
pub mod table_files;

pub use kernels::{
    Flavor, calculate_cmap, calculate_simple_bond, calculate_tabulated, is_implemented,
};
pub use tab::{BondedTable, BondedTables};
