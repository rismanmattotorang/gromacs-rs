// SPDX-License-Identifier: LGPL-2.1-or-later
//! Topology data model of gromacs-rs (layer L0, SPECS §5.2).
//!
//! * [`ifunc`] — interaction functions and their table.
//! * [`idef`] — interaction parameters and interaction lists.
//! * [`atoms`] — atoms and residues of a molecule type.
//! * [`localtop`] — all interactions with global atom indices, for one domain.
//! * [`mtop`] — the molecular topology: force-field parameters, molecule types, molecule
//!   blocks and atom groups.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod atoms;
pub mod idef;
pub mod ifunc;
pub mod localtop;
pub mod mtop;

pub use atoms::{Atom, Atoms, ParticleType, ResInfo};
pub use idef::{CmapGrid, IParams, InteractionList, InteractionLists};
pub use ifunc::{InteractionFunction, InteractionInfo, category};
pub use localtop::{LocalTopology, PerturbedSorting};
pub use mtop::{
    AtomGroupType, FfParams, ListOfLists, MolBlock, MolType, MoleculeBlockIndices, Mtop,
    SimulationGroups,
};
