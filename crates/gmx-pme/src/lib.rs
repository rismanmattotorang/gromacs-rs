// SPDX-License-Identifier: LGPL-2.1-or-later
//! Long-range interactions of gromacs-rs (layer L1, SPECS §5.2).
//!
//! * [`pme`] — smooth particle-mesh Ewald for Coulomb and Lennard-Jones, from the steps in
//!   [`grid`] (splines, spreading, gathering), [`fft`] and [`solve`].
//! * [`ewald`] — the plain Ewald sum, and the corrections for a net charge, the surface
//!   dipole and slabs.
//!
//! One rank and one thread. This is the reference implementation: it follows the scalar
//! code of GROMACS; its FFT is not meant to be fast.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ewald;
pub mod fft;
pub mod grid;
pub mod pme;
pub mod solve;

pub use pme::{MeshOutput, Pme};
