// SPDX-License-Identifier: LGPL-2.1-or-later
//! Domain decomposition: the box of a simulation is cut into a grid of cells, one for each
//! rank, and each rank computes the forces on the atoms of its cell
//! (`docs/phase6-plan.md`).
//!
//! So far: the unit cell as the decomposition sees it ([`unit_cell`]) and the choice of the
//! grid for a number of ranks ([`grid`]).

#![forbid(unsafe_code)]

pub mod grid;
pub mod unit_cell;
