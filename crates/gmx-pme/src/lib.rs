// SPDX-License-Identifier: LGPL-2.1-or-later
//! Long-range interactions of gromacs-rs (layer L1, SPECS §5.2).
//!
//! * [`pme`] — smooth particle-mesh Ewald for Coulomb and Lennard-Jones, from the steps in
//!   [`grid`] (splines, spreading, gathering), `gmx-fft` and [`solve`].
//! * [`ewald`] — the plain Ewald sum, and the corrections for a net charge, the surface
//!   dipole and slabs.
//!
//! * [`gpu`] — PME for charges on a graphics card.
//!
//! One rank. The steps follow the scalar code of GROMACS.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ewald;
pub mod gpu;
pub mod grid;
pub mod pme;
pub mod solve;

pub use pme::{MeshOutput, Pme};
