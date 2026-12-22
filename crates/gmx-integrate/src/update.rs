// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package.
//
// Copyright 1991- The GROMACS Authors
// and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
// Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
//
// GROMACS is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public License
// as published by the Free Software Foundation; either version 2.1
// of the License, or (at your option) any later version.
//
// GROMACS is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with GROMACS; if not, see
// https://www.gnu.org/licenses, or write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
//
// If you want to redistribute modifications to GROMACS, please
// consider that scientific software is very special. Version
// control is crucial - bugs must be traceable. We will be happy to
// consider code for inclusion in the official distribution, but
// derived work must not be called official GROMACS. Details are found
// in the README & COPYING files - if they are missing, get the
// official version at https://www.gromacs.org.
//
// To help us fund GROMACS development, we humbly ask that you cite
// the research papers on the package. Check out https://www.gromacs.org.
//
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/mdlib/update.cpp @ ee69e670

//! The updates of the integrators other than leap-frog (`update.cpp`): stochastic
//! dynamics (`sd`), Brownian dynamics (`bd`) and velocity Verlet (`md-vv`, `md-vv-avek`).
//!
//! As the leap-frog update, these write the new positions to a separate array. The caller
//! applies the constraints to it and copies it back with [`finish_update`].
//!
//! Stochastic dynamics with constraints takes two stages ([`SdStage::ForcesOnly`], then
//! the constraints, then [`SdStage::FrictionAndNoiseOnly`] and the constraints for half a
//! step); without constraints one stage does everything ([`SdStage::Combined`]).
//!
//! The noise of an atom depends on the seed, the step and its global number only, so a run
//! does not depend on the order of the atoms.

use gmx_core::random::{RandomDomain, TabulatedNormalDistribution, ThreeFry2x64};
use gmx_core::units::BOLTZ;
use gmx_core::{GmxResult, Matrix3, RVec};

use crate::coupling::pressure::Freeze;
use crate::coupling::temperature::{TemperatureGroup, check_groups};
use crate::leapfrog::bad;
use crate::{PressureCoupling, do_per_step};

/// Properties of the atoms that the updates read.
#[derive(Debug, Clone, Copy)]
pub struct UpdateAtoms<'a> {
    /// Inverse mass of each atom (0 for shells and virtual sites).
    pub inv_mass: &'a [f32],
    /// Whether each atom is a shell, which the update does not move; empty without shells.
    pub shells: &'a [bool],
    /// Freeze groups.
    pub freeze: Freeze<'a>,
    /// Temperature group of each atom; empty when all are in group 0.
    pub tc_groups: &'a [u16],
    /// Acceleration group of each atom; empty when all are in group 0.
    pub acceleration_groups: &'a [u16],
    /// Acceleration of each group (nm ps⁻²); at least one group, with zeros when there is
    /// no acceleration.
    pub acceleration: &'a [RVec],
    /// Global number of each atom; empty when they are in order.
    pub global_index: &'a [i32],
}

/// Position of `index` for atom `n`; an empty array puts all atoms in group 0.
fn group(index: &[u16], n: usize) -> usize {
    index.get(n).map_or(0, |&g| usize::from(g))
}

impl UpdateAtoms<'_> {
    fn check(&self, n: usize, ngtc: usize, lengths: &[usize]) -> GmxResult<()> {
        if lengths.iter().any(|&l| l != n)
            || self.inv_mass.len() < n
            || (!self.shells.is_empty() && self.shells.len() < n)
            || (!self.global_index.is_empty() && self.global_index.len() < n)
        {
            return Err(bad("update: arrays of different lengths"));
        }
        check_groups(self.freeze.dims.len(), self.freeze.groups, n)?;
        check_groups(ngtc, self.tc_groups, n)?;
        check_groups(self.acceleration.len(), self.acceleration_groups, n)
    }

    /// Which dimensions of atom `n` move.
    fn mobile(&self, n: usize) -> [bool; 3] {
        let shell = self.shells.get(n).is_some_and(|&s| s);
        self.freeze.dims[group(self.freeze.groups, n)].map(|frozen| !shell && !frozen)
    }

    fn global(&self, n: usize) -> u64 {
        self.global_index.get(n).map_or(n as i64, |&g| i64::from(g)) as u64
    }
}

/// Friction and noise of one temperature group (`gmx_stochd_t`: `sdc`, `sdsig`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdConstants {
    /// Factor by which friction reduces the velocity in one step.
    pub em: f64,
    /// Width of the velocity noise of an atom of mass 1.
    pub sigma_v: f32,
}

/// The constants of stochastic dynamics for a step of `dt`; call it again when annealing
/// changes the reference temperatures. A group whose `tau_t` is not positive has neither
/// friction nor noise.
#[must_use]
pub fn sd_constants(dt: f64, groups: &[TemperatureGroup]) -> Vec<SdConstants> {
    groups
        .iter()
        .map(|g| {
            let em = if g.tau_t > 0.0 { (-dt / f64::from(g.tau_t)).exp() } else { 1.0 };
            let kt = (BOLTZ * f64::from(g.reference_temperature)) as f32;
            SdConstants { em, sigma_v: (f64::from(kt) * (1.0 - em * em)).sqrt() as f32 }
        })
        .collect()
}

/// Which contributions a call of [`update_sd`] adds (`SDUpdateStage`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdStage {
    /// Forces, acceleration and pressure coupling.
    ForcesOnly,
    /// Friction and noise; `xprime` holds the constrained positions of the first stage.
    FrictionAndNoiseOnly,
    /// Everything, without constraints.
    Combined,
}

/// Parameters of one step of stochastic dynamics.
#[derive(Debug, Clone, Copy)]
pub struct SdStep<'a> {
    /// Time step (ps).
    pub dt: f32,
    /// The step number.
    pub step: i64,
    /// `ld_seed`; upstream uses its low 32 bits.
    pub seed: i64,
    /// One entry per temperature group, from [`sd_constants`].
    pub constants: &'a [SdConstants],
    /// Pressure coupling algorithm; only Parrinello-Rahman changes the update.
    pub pcoupl: PressureCoupling,
    /// `nstpcouple`.
    pub nstpcouple: i32,
    /// The Parrinello-Rahman velocity scaling matrix M.
    pub parrinello_rahman_m: &'a Matrix3,
}

fn generator(seed: i64) -> ThreeFry2x64<0> {
    ThreeFry2x64::<0>::new(i64::from(seed as i32) as u64, RandomDomain::UpdateCoordinates)
}

/// Stochastic dynamics: the leap-frog update with friction and noise of Goga et al. 2012
/// (`do_update_sd`, `doSDUpdateGeneral`).
///
/// Friction and noise change the velocity at the middle of the step, so half of the change
/// enters the positions. `f` is not read in the stage without forces. Cosine-shaped
/// acceleration does not exist for this integrator.
///
/// # Errors
/// `InvalidInput` when arrays do not match.
pub fn update_sd(
    p: &SdStep<'_>,
    stage: SdStage,
    atoms: &UpdateAtoms<'_>,
    x: &[RVec],
    xprime: &mut [RVec],
    v: &mut [RVec],
    f: &[RVec],
) -> GmxResult<()> {
    let forces = stage != SdStage::FrictionAndNoiseOnly;
    let nf = if forces { f.len() } else { x.len() };
    atoms.check(x.len(), p.constants.len(), &[xprime.len(), v.len(), nf])?;

    let dt = p.dt;
    let period = i64::from(p.nstpcouple);
    let scale_box = forces
        && p.pcoupl == PressureCoupling::ParrinelloRahman
        && do_per_step(p.step.wrapping_add(period).wrapping_sub(1), period);
    let zero = [[0.0_f32; 3]; 3];
    let m = if scale_box { p.parrinello_rahman_m } else { &zero };
    let dt_pressure_couple = if scale_box { p.nstpcouple as f32 * dt } else { 0.0 };

    let mut rng = generator(p.seed);
    let mut normal = TabulatedNormalDistribution::new(0.0, 1.0);
    for n in 0..x.len() {
        rng.restart(p.step as u64, atoms.global(n))?;
        normal.reset();
        let inv_mass = atoms.inv_mass[n];
        let inv_sqrt_mass = inv_mass.sqrt();
        let acceleration = atoms.acceleration[group(atoms.acceleration_groups, n)];
        let c = p.constants[group(atoms.tc_groups, n)];
        let old = v[n];
        let scaled =
            m.map(|row| dt_pressure_couple * (row[0] * old[0] + row[1] * old[1] + row[2] * old[2]));
        let mobile = atoms.mobile(n);
        for d in 0..3 {
            if !mobile[d] {
                if forces {
                    v[n][d] = 0.0;
                    xprime[n][d] = x[n][d];
                }
                continue;
            }
            let vn = if forces {
                old[d] + (inv_mass * f[n][d] + acceleration[d]) * dt - scaled[d]
            } else {
                old[d]
            };
            if stage == SdStage::ForcesOnly {
                v[n][d] = vn;
                xprime[n][d] = x[n][d] + vn * dt;
                continue;
            }
            let noise = inv_sqrt_mass * c.sigma_v * normal.sample(&mut rng)?;
            let new = (f64::from(vn) * c.em + f64::from(noise)) as f32;
            v[n][d] = new;
            // Half of the change by friction and noise enters the positions. After the
            // first stage, which moved the atoms with the full velocity, it is a correction.
            xprime[n][d] = if forces {
                (f64::from(x[n][d]) + 0.5 * f64::from(vn + new) * f64::from(dt)) as f32
            } else {
                (f64::from(xprime[n][d]) + 0.5 * f64::from(new - vn) * f64::from(dt)) as f32
            };
        }
    }
    Ok(())
}

/// Parameters of Brownian dynamics.
#[derive(Debug, Clone, Copy)]
pub struct BdStep<'a> {
    /// Time step (ps).
    pub dt: f64,
    /// The step number.
    pub step: i64,
    /// `ld_seed`; upstream uses its low 32 bits.
    pub seed: i64,
    /// `bd_fric` (amu/ps); 0 means that `inv_mass` holds 2/(mass · friction rate · dt).
    pub friction: f32,
    /// The temperature groups, whose reference temperature sets the noise.
    pub groups: &'a [TemperatureGroup],
}

/// Brownian (position Langevin) dynamics (`do_update_bd`). The velocities are the
/// displacements divided by the time step.
///
/// # Errors
/// `InvalidInput` when arrays do not match.
pub fn update_bd(
    p: &BdStep<'_>,
    atoms: &UpdateAtoms<'_>,
    x: &[RVec],
    xprime: &mut [RVec],
    v: &mut [RVec],
    f: &[RVec],
) -> GmxResult<()> {
    atoms.check(x.len(), p.groups.len(), &[xprime.len(), v.len(), f.len()])?;
    let width: Vec<f32> = p
        .groups
        .iter()
        .map(|g| {
            let two_kt = 2.0 * BOLTZ * f64::from(g.reference_temperature);
            if p.friction == 0.0 {
                two_kt.sqrt() as f32
            } else {
                (two_kt / (f64::from(p.friction) * p.dt)).sqrt() as f32
            }
        })
        .collect();
    let inv_friction = (1.0 / f64::from(p.friction)) as f32;
    let dt = p.dt as f32;
    let mut rng = generator(p.seed);
    let mut normal = TabulatedNormalDistribution::new(0.0, 1.0);
    for n in 0..x.len() {
        rng.restart(p.step as u64, atoms.global(n))?;
        normal.reset();
        let width = width[group(atoms.tc_groups, n)];
        let mobile = atoms.mobile(n);
        for d in 0..3 {
            if !mobile[d] {
                v[n][d] = 0.0;
                xprime[n][d] = x[n][d];
                continue;
            }
            let random = normal.sample(&mut rng)?;
            let vn = if p.friction == 0.0 {
                let half_inv_mass = 0.5 * f64::from(atoms.inv_mass[n]);
                (half_inv_mass * f64::from(f[n][d]) * f64::from(dt)
                    + half_inv_mass.sqrt() * f64::from(width) * f64::from(random))
                    as f32
            } else {
                inv_friction * f[n][d] + width * random
            };
            v[n][d] = vn;
            xprime[n][d] = x[n][d] + vn * dt;
        }
    }
    Ok(())
}

/// `sinh(x)/x` as a series (`series_sinhx`).
fn series_sinhx(x: f32) -> f32 {
    let x2 = x * x;
    1.0 + (x2 / 6.0)
        * (1.0 + (x2 / 20.0) * (1.0 + (x2 / 42.0) * (1.0 + (x2 / 72.0) * (1.0 + (x2 / 110.0)))))
}

/// The barostat velocity that velocity Verlet couples to: upstream does so with
/// Nosé-Hoover, Parrinello-Rahman and MTTK coupling, and `None` stands for all others.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxVelocity {
    /// Velocity of the logarithm of the box length (`veta`, ps⁻¹).
    pub veta: f32,
    /// Degrees of freedom of the first temperature group, which the barostat belongs to.
    pub nrdf: f32,
}

/// Half a step of velocity Verlet for the velocities (`do_update_vv_vel`).
///
/// # Errors
/// `InvalidInput` when arrays do not match.
pub fn update_vv_velocities(
    dt: f32,
    extended: Option<BoxVelocity>,
    atoms: &UpdateAtoms<'_>,
    v: &mut [RVec],
    f: &[RVec],
) -> GmxResult<()> {
    atoms.check(v.len(), usize::MAX, &[f.len()])?;
    let (mv1, mv2) = extended.map_or((1.0, 1.0), |b| {
        let alpha = (1.0 + f64::from(3.0 / b.nrdf)) as f32;
        let g = (0.25 * f64::from(dt) * f64::from(b.veta) * f64::from(alpha)) as f32;
        ((-g).exp(), series_sinhx(g))
    });
    for n in 0..v.len() {
        let w_dt = atoms.inv_mass[n] * dt;
        let acceleration = atoms.acceleration[group(atoms.acceleration_groups, n)];
        let mobile = atoms.mobile(n);
        for d in 0..3 {
            v[n][d] = if mobile[d] {
                let kick = 0.5 * f64::from(w_dt * mv2 * f[n][d]);
                (f64::from(mv1) * (f64::from(mv1 * v[n][d]) + kick)
                    + 0.5 * f64::from(acceleration[d]) * f64::from(dt)) as f32
            } else {
                0.0
            };
        }
    }
    Ok(())
}

/// A step of velocity Verlet for the positions (`do_update_vv_pos`).
///
/// # Errors
/// `InvalidInput` when arrays do not match.
pub fn update_vv_positions(
    dt: f32,
    extended: Option<BoxVelocity>,
    atoms: &UpdateAtoms<'_>,
    x: &[RVec],
    xprime: &mut [RVec],
    v: &[RVec],
) -> GmxResult<()> {
    atoms.check(x.len(), usize::MAX, &[xprime.len(), v.len()])?;
    let (mr1, mr2) = extended.map_or((1.0, 1.0), |b| {
        let g = (0.5 * f64::from(dt) * f64::from(b.veta)) as f32;
        (g.exp(), series_sinhx(g))
    });
    for n in 0..x.len() {
        let mobile = atoms.mobile(n);
        for d in 0..3 {
            xprime[n][d] =
                if mobile[d] { mr1 * (mr1 * x[n][d] + mr2 * dt * v[n][d]) } else { x[n][d] };
        }
    }
    Ok(())
}

/// Copies the new positions to the state (`finish_update`).
///
/// Constraints also move atoms along their frozen dimensions; with `constraints`, atoms
/// that are frozen in some dimensions keep their old position there. Completely frozen
/// atoms are copied unless some group is partially frozen, as upstream.
///
/// # Errors
/// `InvalidInput` when arrays do not match.
pub fn finish_update(
    freeze: &Freeze<'_>,
    constraints: bool,
    xprime: &[RVec],
    x: &mut [RVec],
) -> GmxResult<()> {
    if x.len() != xprime.len() {
        return Err(bad("update: arrays of different lengths"));
    }
    if !(constraints && have_partially_frozen_groups(freeze.dims)) {
        x.copy_from_slice(xprime);
        return Ok(());
    }
    check_groups(freeze.dims.len(), freeze.groups, x.len())?;
    for (n, (x, new)) in x.iter_mut().zip(xprime).enumerate() {
        let frozen = freeze.dims[group(freeze.groups, n)];
        for d in 0..3 {
            if !frozen[d] {
                x[d] = new[d];
            }
        }
    }
    Ok(())
}

/// Whether some group is frozen in some dimensions but not in all.
#[must_use]
pub fn have_partially_frozen_groups(dims: &[[bool; 3]]) -> bool {
    dims.iter().any(|d| d[1] != d[0] || d[2] != d[0])
}
