// SPDX-License-Identifier: LGPL-2.1-or-later
//! Non-bonded interactions of gromacs-rs (layer L1, SPECS §5.2).
//!
//! * [`constants`] — cut-off, reaction-field, Ewald, shift and switch constants, and the
//!   matrix of Lennard-Jones parameters.
//! * [`dispersion`] — energy and pressure of the Lennard-Jones interactions left out.
//! * [`tables`] — the Ewald correction tables of the kernels.
//! * [`kernel_ref`] — the plain reference kernel, for 1x1 and 4x4 cluster pair lists.
//! * [`super_grid`], [`super_list`], [`kernel_gpu_ref`] — clusters, pairs and the plain
//!   reference kernel for graphics cards.
//! * [`gpu`] — short-range forces on a graphics card.
//! * [`perturbed`] — the kernel for pairs with a perturbed atom, with soft cores.
//! * [`pairlist`] — the pair search: all atom pairs inside a radius, with exclusions.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cluster_list;
pub mod constants;
pub mod dispersion;
pub mod gpu;
pub mod grid;
pub mod kernel_gpu_ref;
pub mod kernel_ref;
pub mod kernel_simd;
pub mod pairlist;
pub mod perturbed;
mod search;
pub mod super_grid;
pub mod super_list;
pub mod tables;

pub use constants::{InteractionConstants, NonbondedSettings};
pub use kernel_ref::{KernelAtoms, KernelOutput, LjParameters, PairList, ReferenceKernel};
pub use pairlist::{SearchAtoms, atom_pair_list};
pub use tables::{EwaldCorrectionTable, EwaldTables};
