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
// Ported from: src/gromacs/mdlib/md_support.cpp, src/gromacs/mdlib/tgroup.cpp @ ee69e670

//! Kinetic energy and temperature (`calc_ke_part` and `compute_globals` in
//! `md_support.cpp`, `sum_ekin` in `tgroup.cpp`).
//!
//! Leap-frog has velocities at half steps. Its kinetic energy at a full step is the
//! average of those of the two half steps around it, so the previous one is kept.

use gmx_core::{GmxResult, Matrix3, RVec};

use crate::coupling::temperature::{TemperatureGroup, check_groups};
use crate::coupling::{calc_temp, trace};
use crate::deform::{SystemMomentum, flow_matrix, iprod};
use crate::leapfrog::bad;

const ZERO: Matrix3 = [[0.0; 3]; 3];

/// Kinetic energy of the whole system and what is computed along with it
/// (`gmx_ekindata_t` without the data per group).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KineticEnergy {
    /// Kinetic energy tensor at full step, summed over the groups.
    pub ekin: Matrix3,
    /// Derivative with respect to λ for perturbed masses, at the last (half) step.
    pub dekindl: f32,
    /// The same one step earlier.
    pub dekindl_old: f32,
    /// Momentum along the cosine profile times 2 (`cosacc.mvcos`).
    pub mvcos: f32,
    /// Momentum of the deformed system at half step.
    pub momentum_half: SystemMomentum,
    /// The same one step earlier.
    pub momentum_half_old: SystemMomentum,
    /// Momentum of the deformed system at full step.
    pub momentum_full: SystemMomentum,
}

/// Flow of the system that does not count as kinetic energy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FlowProfile<'a> {
    /// None.
    None,
    /// The cosine profile along x of `cos-acceleration`.
    Cosine {
        /// Amplitude of its velocity (`cosacc.vcos`).
        vcos: f32,
    },
    /// The flow of a deforming box (`deform`, nm/ps).
    Deformation(&'a Matrix3),
}

/// Masses of the two end states.
#[derive(Debug, Clone, Copy)]
pub struct PerturbedMasses<'a> {
    /// Which atoms are perturbed.
    pub perturbed: &'a [bool],
    /// Masses in state A.
    pub mass_a: &'a [f32],
    /// Masses in state B.
    pub mass_b: &'a [f32],
}

/// Input of [`compute_kinetic_energy`].
#[derive(Debug, Clone, Copy)]
pub struct KineticInput<'a> {
    /// Mass of each atom at the current λ.
    pub mass: &'a [f32],
    /// Temperature group of each atom; empty when all are in group 0.
    pub tc_groups: &'a [u16],
    /// Set when masses are perturbed.
    pub perturbation: Option<PerturbedMasses<'a>>,
    /// Flow to subtract.
    pub flow: FlowProfile<'a>,
    /// The box; read with a flow only.
    pub box_: &'a Matrix3,
    /// Positions; read with a flow only.
    pub x: &'a [RVec],
    /// Velocities.
    pub v: &'a [RVec],
}

fn add_outer(ekin: &mut Matrix3, half_mass: f32, v: &RVec) {
    for d in 0..3 {
        for m in 0..3 {
            ekin[m][d] += half_mass * v[m] * v[d];
        }
    }
}

/// Kinetic energy of the groups, at full step (`ekinf`) or at half step (`ekinh`, whose
/// last value moves to `ekinh_old`) (`calc_ke_part`).
///
/// The sign of dE/dλ differs between the two upstream kernels: positive without a cosine
/// profile and negative with one (finding F-56).
///
/// # Errors
/// `InvalidInput` when arrays do not match, with a deforming box for more than one
/// temperature group, and with a cosine profile at full step, which upstream does not
/// support.
pub fn compute_kinetic_energy(
    p: &KineticInput<'_>,
    full_step: bool,
    groups: &mut [TemperatureGroup],
    total: &mut KineticEnergy,
) -> GmxResult<()> {
    let n = p.v.len();
    check_groups(groups.len(), p.tc_groups, n)?;
    if p.mass.len() < n
        || (p.flow != FlowProfile::None && p.x.len() < n)
        || p.perturbation.is_some_and(|q| {
            [q.perturbed.len(), q.mass_a.len(), q.mass_b.len()].iter().any(|&l| l < n)
        })
    {
        return Err(bad("kinetic energy: arrays of different lengths"));
    }
    match p.flow {
        FlowProfile::Deformation(_) if groups.len() != 1 => {
            return Err(bad(
                "With box deformation a single temperature coupling group is required.",
            ));
        }
        FlowProfile::Cosine { .. } if full_step => {
            return Err(bad("cosine acceleration needs velocities at half steps"));
        }
        _ => {}
    }

    for g in groups.iter_mut() {
        g.ekinh_old = g.ekinh;
        if full_step {
            g.ekinf = ZERO;
            g.ekinscalef_nhc = 1.0;
        } else {
            g.ekinh = ZERO;
        }
    }
    total.dekindl_old = total.dekindl;

    let cosine = match p.flow {
        FlowProfile::Cosine { vcos } => {
            Some((vcos, (2.0 * std::f64::consts::PI / f64::from(p.box_[2][2])) as f32))
        }
        _ => None,
    };
    let deformation = match p.flow {
        FlowProfile::Deformation(deform) => Some(flow_matrix(deform, p.box_)),
        _ => None,
    };
    let mut momentum = SystemMomentum::default();
    let mut mvcos = 0.0_f64;
    let mut dekindl = 0.0_f32;
    for (n, v) in p.v.iter().enumerate() {
        let mass = p.mass[n];
        let half_mass = (0.5 * f64::from(mass)) as f32;
        let mut v = *v;
        if let Some((vcos, factor)) = cosine {
            let cos_z = (factor * p.x[n][2]).cos();
            mvcos += f64::from(2.0 * cos_z * mass * v[0]);
            v[0] -= cos_z * vcos;
        }
        if let Some(flow) = &deformation {
            // The zero point of this flow is arbitrary; `correct_for_flow_momentum`
            // removes its effect.
            for d in 0..3 {
                v[d] -= iprod(&p.x[n], &flow[d]);
            }
            for d in 0..3 {
                momentum.momentum[d] += f64::from(mass * v[d]);
            }
            momentum.mass += f64::from(mass);
        }
        let g = &mut groups[p.tc_groups.get(n).map_or(0, |&g| usize::from(g))];
        add_outer(if full_step { &mut g.ekinf } else { &mut g.ekinh }, half_mass, &v);
        if let Some(q) = p.perturbation.filter(|q| q.perturbed[n]) {
            let change = 0.5 * f64::from(q.mass_b[n] - q.mass_a[n]) * f64::from(iprod(&v, &v));
            let change = if cosine.is_some() { -change } else { change };
            dekindl = (f64::from(dekindl) + change) as f32;
        }
    }
    total.dekindl = dekindl;
    if cosine.is_some() {
        total.mvcos = mvcos as f32;
    }
    if deformation.is_some() {
        total.momentum_half_old = total.momentum_half;
        total.momentum_half = SystemMomentum::default();
        total.momentum_full = SystemMomentum::default();
        if full_step {
            total.momentum_full = momentum;
        } else {
            total.momentum_half = momentum;
        }
    }
    Ok(())
}

fn subtract_momentum(ekin: &mut Matrix3, m: &SystemMomentum) {
    let half_inv_mass = 0.5 / m.mass;
    for (row, p1) in ekin.iter_mut().zip(m.momentum) {
        for (e, p2) in row.iter_mut().zip(m.momentum) {
            *e = (f64::from(*e) - p1 * p2 * half_inv_mass) as f32;
        }
    }
}

/// Subtracts the kinetic energy of the centre-of-mass motion relative to the flow of a
/// deforming box (`correctEkinForBoxDeformation`). Call it once after
/// [`compute_kinetic_energy`]; `correct_old` corrects `ekinh_old` as well, when that was
/// not done in the step before.
///
/// # Errors
/// `InvalidInput` when the mass of the system is not positive.
pub fn correct_for_flow_momentum(
    groups: &mut [TemperatureGroup],
    total: &KineticEnergy,
    full_step: bool,
    correct_old: bool,
) -> GmxResult<()> {
    let check = |m: &SystemMomentum| {
        if m.mass > 0.0 { Ok(()) } else { Err(bad("Expect a positive system mass")) }
    };
    if full_step {
        check(&total.momentum_full)?;
        groups.iter_mut().for_each(|g| subtract_momentum(&mut g.ekinf, &total.momentum_full));
        return Ok(());
    }
    check(&total.momentum_half)?;
    if correct_old {
        check(&total.momentum_half_old)?;
        groups
            .iter_mut()
            .for_each(|g| subtract_momentum(&mut g.ekinh_old, &total.momentum_half_old));
    }
    groups.iter_mut().for_each(|g| subtract_momentum(&mut g.ekinh, &total.momentum_half));
    Ok(())
}

/// Sums the kinetic energy of the groups and computes their temperatures (`sum_ekin`).
/// Returns the temperature of the system and dE/dλ.
///
/// With velocities at half steps, the energy at full step is the average of
/// `ekinh_old` and `ekinh`. With velocities at full step, `ekinf` is multiplied by its
/// Nosé-Hoover scaling factor unless `already_scaled` says that the velocities were.
/// Both factors are reset to 1. A group without degrees of freedom has temperature 0 and
/// is left out.
pub fn sum_ekin(
    groups: &mut [TemperatureGroup],
    total: &mut KineticEnergy,
    full_step: bool,
    already_scaled: bool,
) -> (f32, f32) {
    let (mut t, mut nrdf) = (0.0_f32, 0.0_f32);
    total.ekin = ZERO;
    for g in groups.iter_mut() {
        if g.nrdf > 0.0 {
            if !full_step {
                for (d, row) in g.ekinf.iter_mut().enumerate() {
                    for (m, e) in row.iter_mut().enumerate() {
                        *e =
                            (0.5 * (f64::from(g.ekinh[d][m]) * g.ekinscaleh_nhc
                                + f64::from(g.ekinh_old[d][m]))) as f32;
                    }
                }
            } else if !already_scaled {
                let scale = g.ekinscalef_nhc as f32;
                g.ekinf.iter_mut().flatten().for_each(|e| *e *= scale);
            }
            for (sum, e) in total.ekin.iter_mut().flatten().zip(g.ekinf.iter().flatten()) {
                *sum += e;
            }
            g.temperature_half = calc_temp(trace(&g.ekinh), g.nrdf);
            g.temperature = calc_temp(trace(&g.ekinf), g.nrdf);
            if full_step {
                g.ekinscalef_nhc = 1.0;
            } else {
                g.ekinscaleh_nhc = 1.0;
            }
        } else {
            g.temperature = 0.0;
            g.temperature_half = 0.0;
        }
        t += g.nrdf * g.temperature;
        nrdf += g.nrdf;
    }
    if nrdf > 0.0 {
        t /= nrdf;
    }
    let dekindl = if full_step {
        total.dekindl
    } else {
        (0.5 * f64::from(total.dekindl + total.dekindl_old)) as f32
    };
    (t, dekindl)
}
