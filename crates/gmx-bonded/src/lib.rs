// SPDX-License-Identifier: LGPL-2.1-or-later
//! Listed interactions of gromacs-rs (layer L1, SPECS §5.2).
//!
//! * [`kernels`] — the scalar kernels of `listed_forces/bonded.cpp`: bonds, angles and
//!   dihedrals, with energies, shift forces and dV/dλ.
//!
//! The kernels keep the operand order and the intermediate precision of the reference
//! implementation, so that their results are equal bit for bit on the same machine.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod kernels;

pub use kernels::{Flavor, calculate_simple_bond, is_implemented};
