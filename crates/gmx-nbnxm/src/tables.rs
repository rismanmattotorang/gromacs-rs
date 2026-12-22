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
// Ported from: src/gromacs/tables/forcetable.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/forcerec.cpp @ ee69e670

//! Tables of what the Ewald mesh adds inside the cut-off, which the non-bonded kernels
//! subtract (`EwaldCorrectionTables`).

use crate::constants::{CoulombType, InteractionConstants, VdwType};
use gmx_core::special::{erf, erfc};
use gmx_core::{GmxError, GmxResult};

/// A quadratic-spline table of a force and its potential.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EwaldCorrectionTable {
    /// Points per nm.
    pub scale: f32,
    /// Force at each point.
    pub f: Vec<f32>,
    /// Potential at each point.
    pub v: Vec<f32>,
    /// `F[i], F[i+1] - F[i], V[i], 0` for each point; the last difference is `-F[i]`.
    pub fdv0: Vec<f32>,
}

/// Largest table; the longest useful one has a few times 10^4 points.
const MAX_POINTS: usize = 100_000_000;

/// Long-range part of the Ewald Coulomb potential for unit charges (`v_q_ewald_lr`).
#[must_use]
pub fn v_q_ewald_lr(beta: f64, r: f64) -> f64 {
    if r == 0.0 { beta * 2.0 / core::f64::consts::PI.sqrt() } else { erf(beta * r) / r }
}

fn power6(x: f64) -> f64 {
    let x3 = x * (x * x);
    x3 * x3
}

/// Long-range part of the Ewald dispersion for C6 = 1 (`v_lj_ewald_lr`).
#[must_use]
pub fn v_lj_ewald_lr(beta: f64, r: f64) -> f64 {
    if r == 0.0 {
        return power6(beta) / 6.0;
    }
    let br = beta * r;
    let br2 = br * br;
    let br4 = br2 * br2;
    (1.0 - (-br2).exp() * (1.0 + br2 + 0.5 * br4)) / power6(r)
}

/// Fills a table with the spline that minimises the error of the force
/// (`generateEwaldCorrectionTables`).
///
/// # Errors
/// `InvalidInput` for fewer than two or more than 10^8 points, or a scale that is not
/// positive.
pub fn correction_table(
    num_points: usize,
    scale: f64,
    beta: f32,
    v_lr: impl Fn(f64, f64) -> f64,
) -> GmxResult<EwaldCorrectionTable> {
    if !(2..=MAX_POINTS).contains(&num_points) || !(scale > 0.0 && scale.is_finite()) {
        return Err(GmxError::InvalidInput(format!(
            "cannot make a spline table with {num_points} points and {scale} points per nm"
        )));
    }
    let beta = f64::from(beta);
    let dx = 1.0 / scale;
    let mut f = vec![0.0_f32; num_points];
    let mut v = vec![0.0_f32; num_points];
    // Leaves a margin for dividing by the distance and by dx.
    let max = f64::from((f64::from(f32::MAX) * 0.0001) as f32);
    let out_of_range = |x: f64| x.is_nan() || x < -max || x > max;
    let mut continued = false;
    let mut last = (num_points, 0.0);
    let mut dc = 0.0_f64;
    for i in (0..num_points).rev() {
        let r0 = i as f64 * dx;
        let v0 = v_lr(beta, r0);
        v[i] = if continued {
            // Linear continuation from the last point in range.
            (last.1 - dc * (i as f64 - last.0 as f64) * dx) as f32
        } else {
            last = (i, v0);
            v0 as f32
        };
        if i == 0 {
            break;
        }
        let v1 = v_lr(beta, (i - 1) as f64 * dx);
        continued |= out_of_range(v1);
        if !continued {
            // The average second derivative over the interval, times dx. Adding it to the
            // slope is what minimises the error of the force.
            let a2dx = (v0 + v1 - 2.0 * v_lr(beta, r0 - 0.5 * dx)) / (0.25 * dx);
            dc = (v0 - v1) / dx + 0.5 * a2dx;
        }
        f[i] = if i == num_points - 1 {
            -dc as f32
        } else {
            // The average of the splines of both intervals.
            (f64::from(f[i]) + -0.5 * dc) as f32
        };
        if !continued {
            // The spline through both end points with slope dc at the right one; its
            // slope at the left one starts the next interval.
            let a2dx = (dc * dx + v1 - v0) * 2.0 / dx;
            let next = dc - a2dx;
            if out_of_range(next) {
                continued = true;
            } else {
                dc = next;
            }
        }
        f[i - 1] = (-0.5 * dc) as f32;
    }
    // The first point only has half the force so far.
    f[0] *= 2.0;
    let mut fdv0 = Vec::with_capacity(4 * num_points);
    for i in 0..num_points {
        let df = f.get(i + 1).map_or(-f[i], |next| next - f[i]);
        fdv0.extend([f[i], df, v[i], 0.0]);
    }
    Ok(EwaldCorrectionTable { scale: scale as f32, f, v, fdv0 })
}

/// `spline3_table_scale`: points per nm for a function whose third derivative is at most
/// `third_deriv_max` in units of `x_scale`.
fn table_scale(third_deriv_max: f64, x_scale: f32, energy_tolerance: f64) -> f32 {
    let x_scale = f64::from(x_scale);
    let force_tolerance = f64::from(f32::EPSILON);
    let force = (third_deriv_max / (24.0 * force_tolerance * x_scale)).sqrt() * x_scale;
    let tol = energy_tolerance.max(f64::from(f32::EPSILON));
    let energy = (third_deriv_max / (72.0 * 3.0_f64.sqrt() * tol)).cbrt() * x_scale;
    force.max(energy) as f32
}

/// Points per nm that the Coulomb table, the dispersion table or both need
/// (`ewald_spline3_table_scale`); 0 when neither is used.
#[must_use]
pub fn ewald_table_scale(ic: &InteractionConstants) -> f32 {
    let mut scale = 0.0_f32;
    if ic.coulomb.type_ == CoulombType::Ewald {
        // The largest third derivative of erf(x)/x; a tenth of the jump at the cut-off.
        let x = ic.coulomb.ewald_coeff * ic.coulomb.cutoff;
        let tol = 0.1 * f64::from(erfc(f64::from(x)) as f32);
        scale = scale.max(table_scale(1.0522, ic.coulomb.ewald_coeff, tol));
    }
    if ic.vdw.type_ == VdwType::Pme {
        // The same for x^-6 (1 - exp(-x^2) (1 + x^2 + x^4/2)).
        let x = ic.vdw.ewald_coeff * ic.vdw.cutoff;
        let x2 = f64::from(x * x);
        let tol = 0.1 * (-x2).exp() * (1.0 + x2 + x2 * x2 / 2.0);
        scale = scale.max(table_scale(0.42888, ic.vdw.ewald_coeff, tol));
    }
    scale
}

/// The tables of a simulation, each present when its method is used
/// (`init_interaction_const_tables`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EwaldTables {
    /// Coulomb.
    pub coulomb: Option<EwaldCorrectionTable>,
    /// Dispersion.
    pub vdw: Option<EwaldCorrectionTable>,
}

impl EwaldTables {
    /// Makes the tables. They reach to the Coulomb cut-off; with perturbed interactions
    /// (`free_energy`), whose excluded pairs can be further apart, to `rlist + tabext`.
    ///
    /// # Errors
    /// `InvalidInput` when the table would have a negative length or more than 10^8 points,
    /// or without a positive Ewald coefficient.
    pub fn new(
        ic: &InteractionConstants,
        rlist: f32,
        tabext: f32,
        free_energy: bool,
    ) -> GmxResult<Self> {
        let coeff_ok = |used: bool, coeff: f32| !used || (coeff > 0.0 && coeff.is_finite());
        if !coeff_ok(ic.coulomb.type_ == CoulombType::Ewald, ic.coulomb.ewald_coeff)
            || !coeff_ok(ic.vdw.type_ == VdwType::Pme, ic.vdw.ewald_coeff)
        {
            return Err(GmxError::InvalidInput("the Ewald coefficient must be positive".into()));
        }
        let scale = ewald_table_scale(ic);
        if scale == 0.0 {
            return Ok(Self::default());
        }
        let length =
            if free_energy && rlist + tabext > 0.0 { rlist + tabext } else { ic.coulomb.cutoff };
        let points = length * scale;
        if !(points >= 0.0 && points < (MAX_POINTS - 2) as f32) {
            return Err(GmxError::InvalidInput(format!(
                "an Ewald table of {length} nm with {scale} points per nm"
            )));
        }
        let size = points as usize + 2;
        let scale = f64::from(scale);
        let coulomb = if ic.coulomb.type_ == CoulombType::Ewald {
            Some(correction_table(size, scale, ic.coulomb.ewald_coeff, v_q_ewald_lr)?)
        } else {
            None
        };
        let vdw = if ic.vdw.type_ == VdwType::Pme {
            Some(correction_table(size, scale, ic.vdw.ewald_coeff, v_lj_ewald_lr)?)
        } else {
            None
        };
        Ok(Self { coulomb, vdw })
    }
}
