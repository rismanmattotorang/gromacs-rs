// SPDX-License-Identifier: LGPL-2.1-or-later
//! Integrators of gromacs-rs (layer L2, SPECS §5.2).
//!
//! * [`coupling`] — temperature and pressure coupling and their conserved energy;
//! * [`leapfrog`] — the leap-frog update of `integrator = md`.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod coupling;
pub mod leapfrog;

pub use leapfrog::{
    Acceleration, LeapfrogStep, PressureCoupling, SimdUpdate, TemperatureCoupling, do_per_step,
    update_md,
};
