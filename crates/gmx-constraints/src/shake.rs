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
// Ported from: src/gromacs/mdlib/shake.cpp @ ee69e670

//! SHAKE and RATTLE (`shake.cpp`): iterative distance constraints.
//!
//! [`cshake`] is the inner kernel; [`constrain_shake`] is the driver that walks the
//! blocks of coupled constraints, corrects velocities, accumulates the constraint virial
//! and dH/dλ. The blocks themselves (`make_shake_sblock_serial`) come from the topology
//! and are an input here.
//!
//! All arithmetic is single precision as upstream, including the virial, which is
//! added straight into the caller's tensor.

use gmx_core::pbc::Pbc;
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_topology::IParams;

/// What is being constrained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShakeVariable {
    /// Positions (SHAKE).
    Positions,
    /// Velocities (RATTLE, for velocity Verlet).
    Velocities,
}

/// State of SHAKE between steps (`shakedata`).
#[derive(Debug, Clone, PartialEq)]
pub struct ShakeData {
    /// Successive over-relaxation: step of ω.
    pub delta: f32,
    /// Successive over-relaxation factor ω.
    pub omega: f32,
    /// Successive over-relaxation: iteration count of the previous step.
    pub gamma: f32,
    /// Block boundaries in constraints: block `i` holds constraints
    /// `sblock[i]..sblock[i + 1]`. Upstream stores these times three.
    pub sblock: Vec<usize>,
    /// Lagrange multiplier of every constraint after the last call.
    pub scaled_lagrange_multiplier: Vec<f32>,
}

impl Default for ShakeData {
    fn default() -> Self {
        Self {
            delta: 0.1,
            omega: 1.0,
            gamma: 1_000_000.0,
            sblock: vec![0],
            scaled_lagrange_multiplier: Vec::new(),
        }
    }
}

impl ShakeData {
    /// With the given block boundaries (in constraints, starting at 0, non-decreasing).
    #[must_use]
    pub fn with_blocks(sblock: Vec<usize>) -> Self {
        let n = sblock.last().copied().unwrap_or(0);
        Self { sblock, scaled_lagrange_multiplier: vec![0.0; n], ..Self::default() }
    }

    /// `numShakeBlocks`.
    #[must_use]
    pub fn num_shake_blocks(&self) -> usize {
        self.sblock.len().saturating_sub(1)
    }
}

/// Run parameters SHAKE reads from the input record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShakeOptions {
    /// `shake_tol`, the relative tolerance.
    pub shake_tol: f32,
    /// Whether free-energy perturbation is on (`efep != No`).
    pub fep: bool,
    /// The time step `delta_t` (ps), for dH/dλ.
    pub delta_t: f64,
    /// `bShakeSOR`: adapt ω between steps.
    pub shake_sor: bool,
}

fn bad(m: &str) -> GmxError {
    GmxError::InvalidInput(m.to_owned())
}

#[inline]
fn displacement(pbc: Option<&Pbc>, a: RVec, b: RVec) -> RVec {
    match pbc {
        Some(p) => p.dx(a, b),
        None => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
    }
}

/// The SHAKE kernel (`cshake`) on one block of constraints `type, i, j`.
///
/// Returns `(iterations, error)`; `error` is zero, or one more than the index of the
/// constraint whose current and reference vectors are (nearly) perpendicular or opposed.
///
/// # Errors
/// `InvalidInput` when the per-constraint arrays are shorter than the list or an atom
/// index is outside the positions or inverse masses.
#[allow(clippy::too_many_arguments)]
pub fn cshake(
    iatom: &[i32],
    maxnit: usize,
    constraint_distance_squared: &[f32],
    positions: &mut [RVec],
    pbc: Option<&Pbc>,
    initial_displacements: &[RVec],
    half_of_reduced_mass: &[f32],
    omega: f32,
    invmass: &[f32],
    distance_squared_tolerance: &[f32],
    scaled_lagrange_multiplier: &mut [f32],
) -> GmxResult<(usize, usize)> {
    let pairs = atom_pairs(iatom, positions.len().min(invmass.len()))?;
    let ncon = pairs.len();
    if constraint_distance_squared.len() < ncon
        || initial_displacements.len() < ncon
        || half_of_reduced_mass.len() < ncon
        || distance_squared_tolerance.len() < ncon
        || scaled_lagrange_multiplier.len() < ncon
    {
        return Err(bad("SHAKE: per-constraint arrays shorter than the constraint list"));
    }
    let mytol = 1e-10_f32;
    let mut error = 0;
    let mut converged = false;
    let mut nit = 0;
    while nit < maxnit && !converged && error == 0 {
        converged = true;
        for (ll, &(i, j)) in pairs.iter().enumerate() {
            let rij = initial_displacements[ll];
            let r_prime = displacement(pbc, positions[i], positions[j]);
            let r_prime_squared =
                r_prime[0] * r_prime[0] + r_prime[1] * r_prime[1] + r_prime[2] * r_prime[2];
            let dist2 = constraint_distance_squared[ll];
            let diff = dist2 - r_prime_squared;
            let iconvf = diff.abs() * distance_squared_tolerance[ll];
            if iconvf > 1.0 {
                converged = false;
                let r_dot_r_prime = rij[0] * r_prime[0] + rij[1] * r_prime[1] + rij[2] * r_prime[2];
                if r_dot_r_prime < dist2 * mytol {
                    error = ll + 1;
                    break;
                }
                let lagr = omega * diff * half_of_reduced_mass[ll] / r_dot_r_prime;
                scaled_lagrange_multiplier[ll] += lagr;
                let (xh, yh, zh) = (rij[0] * lagr, rij[1] * lagr, rij[2] * lagr);
                let (im, jm) = (invmass[i], invmass[j]);
                positions[i][0] += xh * im;
                positions[i][1] += yh * im;
                positions[i][2] += zh * im;
                positions[j][0] -= xh * jm;
                positions[j][1] -= yh * jm;
                positions[j][2] -= zh * jm;
            }
        }
        nit += 1;
    }
    Ok((nit, error))
}

/// `crattle`: the velocity part of RATTLE.
#[allow(clippy::too_many_arguments)]
fn crattle(
    pairs: &[(usize, usize)],
    maxnit: usize,
    constraint_distance_squared: &[f32],
    vp: &mut [RVec],
    rij: &[RVec],
    m2: &[f32],
    omega: f32,
    invmass: &[f32],
    distance_squared_tolerance: &[f32],
    scaled_lagrange_multiplier: &mut [f32],
    invdt: f32,
) -> usize {
    let mut converged = false;
    let mut nit = 0;
    while nit < maxnit && !converged {
        converged = true;
        for (ll, &(i, j)) in pairs.iter().enumerate() {
            let r = rij[ll];
            let v = [vp[i][0] - vp[j][0], vp[i][1] - vp[j][1], vp[i][2] - vp[j][2]];
            let vpijd = v[0] * r[0] + v[1] * r[1] + v[2] * r[2];
            let iconvf = vpijd.abs() * (distance_squared_tolerance[ll] / invdt);
            if iconvf > 1.0 {
                converged = false;
                let fac = omega * 2.0_f32 * m2[ll] / constraint_distance_squared[ll];
                let acor = -fac * vpijd;
                scaled_lagrange_multiplier[ll] += acor;
                let (xh, yh, zh) = (r[0] * acor, r[1] * acor, r[2] * acor);
                let (im, jm) = (invmass[i], invmass[j]);
                vp[i][0] += xh * im;
                vp[i][1] += yh * im;
                vp[i][2] += zh * im;
                vp[j][0] -= xh * jm;
                vp[j][1] -= yh * jm;
                vp[j][2] -= zh * jm;
            }
        }
        nit += 1;
    }
    nit
}

fn atom_pairs(iatom: &[i32], natoms: usize) -> GmxResult<Vec<(usize, usize)>> {
    if !iatom.len().is_multiple_of(3) {
        return Err(bad("SHAKE: constraint list length is not a multiple of three"));
    }
    iatom
        .chunks_exact(3)
        .map(|e| {
            let a = |i: i32| {
                usize::try_from(i)
                    .ok()
                    .filter(|&i| i < natoms)
                    .ok_or_else(|| bad("SHAKE: atom index out of range"))
            };
            Ok((a(e[1])?, a(e[2])?))
        })
        .collect()
}

fn constraint_lengths(iatom: &[i32], iparams: &[IParams]) -> GmxResult<Vec<(f32, f32)>> {
    iatom
        .chunks_exact(3)
        .map(|e| match usize::try_from(e[0]).ok().and_then(|t| iparams.get(t)) {
            Some(&IParams::Constraint { d_a, d_b }) => Ok((d_a, d_b)),
            _ => Err(bad(
                "SHAKE: constraint refers to parameters that are not constraint parameters",
            )),
        })
        .collect()
}

/// Applies SHAKE (positions) or RATTLE (velocities) to all blocks (`constrain_shake`).
///
/// `iatoms` is the constraint list `type, i, j`, sorted by block as `shaked.sblock`
/// says. `x` holds the reference positions; `prime` the positions (or, for
/// [`ShakeVariable::Velocities`], the velocities) that are corrected in place. With `v`
/// (positions only) the velocities are corrected by the displacement times `invdt`. The
/// constraint virial is added to `vir_r_m_dr`, and with free-energy perturbation dH/dλ
/// to `dvdlambda`.
///
/// Returns `false` when a block did not converge within 1000 iterations or a constraint
/// could not be satisfied; as upstream, the blocks before it and the failing block's
/// velocity and virial contributions have then already been applied, and the caller
/// must stop the simulation.
///
/// # Errors
/// `InvalidInput` for lists, blocks, parameters or arrays that do not fit together.
#[allow(clippy::too_many_arguments)]
pub fn constrain_shake(
    shaked: &mut ShakeData,
    invmass: &[f32],
    iatoms: &[i32],
    iparams: &[IParams],
    options: &ShakeOptions,
    x: &[RVec],
    prime: &mut [RVec],
    pbc: Option<&Pbc>,
    lambda: f32,
    dvdlambda: &mut f32,
    invdt: f32,
    mut v: Option<&mut [RVec]>,
    mut vir_r_m_dr: Option<&mut Matrix3>,
    econq: ShakeVariable,
) -> GmxResult<bool> {
    if shaked.num_shake_blocks() == 0 {
        return Ok(true);
    }
    let natoms =
        x.len().min(prime.len()).min(invmass.len()).min(v.as_ref().map_or(usize::MAX, |v| v.len()));
    let pairs = atom_pairs(iatoms, natoms)?;
    let lengths = constraint_lengths(iatoms, iparams)?;
    let ncon = pairs.len();
    if shaked.sblock.first() != Some(&0)
        || shaked.sblock.windows(2).any(|w| w[0] > w[1])
        || shaked.sblock.last().is_none_or(|&l| l != ncon)
    {
        return Err(bad("SHAKE: block boundaries do not fit the constraint list"));
    }
    if econq == ShakeVariable::Velocities {
        // RATTLE corrects no second array.
        v = None;
    }
    shaked.scaled_lagrange_multiplier.clear();
    shaked.scaled_lagrange_multiplier.resize(ncon, 0.0);

    let maxnit = 1000;
    let l1 = 1.0_f32 - lambda;
    let length = |(d_a, d_b): (f32, f32)| if options.fep { l1 * d_a + lambda * d_b } else { d_a };
    let (mut tnit, mut trij) = (0_i64, 0_i64);
    for b in 0..shaked.num_shake_blocks() {
        let (start, end) = (shaked.sblock[b], shaked.sblock[b + 1]);
        let blen = end - start;
        let block_pairs = &pairs[start..end];
        let lam = &mut shaked.scaled_lagrange_multiplier[start..end];

        // vec_shakef
        let mut rij = Vec::with_capacity(blen);
        let mut half_of_reduced_mass = Vec::with_capacity(blen);
        let mut tolerance = Vec::with_capacity(blen);
        let mut dist2 = Vec::with_capacity(blen);
        for (ll, &(i, j)) in block_pairs.iter().enumerate() {
            rij.push(displacement(pbc, x[i], x[j]));
            let mm = 2.0_f32 * (invmass[i] + invmass[j]);
            half_of_reduced_mass.push(1.0_f32 / mm);
            let d = length(lengths[start + ll]);
            let d2 = d * d;
            dist2.push(d2);
            // `0.5 / (d2 * tol)`: the product in single, the division in double.
            tolerance.push((0.5_f64 / f64::from(d2 * options.shake_tol)) as f32);
        }
        let (mut nit, error) = match econq {
            ShakeVariable::Positions => cshake(
                &iatoms[3 * start..3 * end],
                maxnit,
                &dist2,
                prime,
                pbc,
                &rij,
                &half_of_reduced_mass,
                shaked.omega,
                invmass,
                &tolerance,
                lam,
            )?,
            ShakeVariable::Velocities => (
                crattle(
                    block_pairs,
                    maxnit,
                    &dist2,
                    prime,
                    &rij,
                    &half_of_reduced_mass,
                    shaked.omega,
                    invmass,
                    &tolerance,
                    lam,
                    invdt,
                ),
                0,
            ),
        };
        if nit >= maxnit || error != 0 {
            nit = 0;
        }
        for (ll, &(i, j)) in block_pairs.iter().enumerate() {
            if let Some(v) = v.as_deref_mut() {
                let mm = lam[ll] * invmass[i] * invdt;
                for d in 0..3 {
                    v[i][d] += mm * rij[ll][d];
                }
                let mm = lam[ll] * invmass[j] * invdt;
                for d in 0..3 {
                    v[j][d] -= mm * rij[ll][d];
                }
            }
            if let Some(vir) = vir_r_m_dr.as_deref_mut() {
                let mm = lam[ll];
                for d in 0..3 {
                    let tmp = mm * rij[ll][d];
                    for d2 in 0..3 {
                        vir[d][d2] -= tmp * rij[ll][d2];
                    }
                }
            }
            // The kernels give multipliers scaled by the reciprocal constraint length.
            lam[ll] *= length(lengths[start + ll]);
        }
        if nit == 0 {
            return Ok(false);
        }
        tnit += nit as i64 * blen as i64;
        trij += blen as i64;
    }
    let _ = trij;

    if econq == ShakeVariable::Positions && options.fep {
        let dt_2 = (1.0_f64 / (options.delta_t * options.delta_t)) as f32;
        let mut dvdl = 0.0_f32;
        for ll in 0..ncon {
            let (bond_a, bond_b) = lengths[ll];
            dvdl += shaked.scaled_lagrange_multiplier[ll] * dt_2 * (bond_b - bond_a);
        }
        *dvdlambda += dvdl;
    }
    if options.shake_sor {
        if tnit as f32 > shaked.gamma {
            shaked.delta = (f64::from(shaked.delta) * -0.5) as f32;
        }
        shaked.omega += shaked.delta;
        shaked.gamma = tnit as f32;
    }
    Ok(true)
}
