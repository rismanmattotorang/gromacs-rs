// SPDX-License-Identifier: LGPL-2.1-or-later
//! Integrators of gromacs-rs (layer L2, SPECS §5.2).
//!
//! * [`coupling`] — temperature and pressure coupling and their conserved energy;
//! * [`leapfrog`] — the leap-frog update of `integrator = md`;
//! * [`update`] — stochastic dynamics, Brownian dynamics and velocity Verlet;
//! * [`kinetic`] — kinetic energy and temperature;
//! * [`com`] — removal of centre-of-mass motion;
//! * [`energy`] — averages of the energies, energy file and log output;
//! * [`expanded`] — the walk over states of an expanded ensemble;
//! * [`dynamics`] — the loop over the steps of a run;
//! * [`forces`] — all forces of a step, energies and virial;
//! * [`deform`] — continuous deformation of the box;
//! * [`verlet_buffer`] — the cut-off of the pair list for a tolerance of the energy drift;
//! * [`list_tuning`] — the pair list and the interval between searches that a run uses;
//! * [`walls`] — the interaction of atoms with walls;
//! * [`virial`] — the virial from positions and forces.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod card;
pub mod com;
pub mod coupling;
pub mod deform;
pub mod domain_setup;
pub mod dynamics;
pub mod energy;
pub mod expanded;
pub mod forces;
pub mod kinetic;
pub mod lambda;
pub mod leapfrog;
pub mod list_tuning;
pub mod pull;
pub mod update;
pub mod verlet_buffer;
pub mod virial;
pub mod walls;

pub use leapfrog::{
    Acceleration, LeapfrogStep, PressureCoupling, SimdUpdate, TemperatureCoupling, do_per_step,
    positions_for_constraint_virial, update_md,
};
