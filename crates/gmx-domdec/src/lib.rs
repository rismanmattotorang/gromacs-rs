// SPDX-License-Identifier: LGPL-2.1-or-later
//! Domain decomposition: the box of a simulation is cut into a grid of cells, one for each
//! rank, and each rank computes the forces on the atoms of its cell
//! (`docs/phase6-plan.md`).
//!
//! So far: the unit cell as the decomposition sees it ([`unit_cell`]), the choice of the
//! grid for a number of ranks ([`grid`]) and the longest distances in bonded interactions,
//! which bound the size of a cell ([`bonded_distance`]).

#![forbid(unsafe_code)]

pub mod bonded_distance;
pub mod grid;
pub mod system;
pub mod unit_cell;
