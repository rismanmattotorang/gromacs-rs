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
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/gmxpreprocess/gen_maxwell_velocities.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/grompp.cpp @ ee69e670
//! The velocities that a run starts with.

use gmx_core::math::norm2;
use gmx_core::random::{RandomDomain, TabulatedNormalDistribution, ThreeFry2x64};
use gmx_core::units::BOLTZ;
use gmx_core::{GmxResult, Matrix3, RVec};
use gmx_io::tpr::InputRec;
use gmx_topology::{Mtop, ParticleType};

use crate::mdp::general;
use crate::system_checks::frozen;

/// Velocities (nm/ps) of a Maxwell distribution, scaled to the temperature (K)
/// (`maxwell_speed`).
///
/// # Errors
/// The random numbers of an atom are used up, which does not happen.
pub fn generate(
    mtop: &Mtop,
    temperature: f32,
    seed: i32,
    log: &mut Vec<String>,
) -> GmxResult<Vec<RVec>> {
    let mut rng: ThreeFry2x64 =
        ThreeFry2x64::new(i64::from(seed) as u64, RandomDomain::MaxwellVelocities);
    let mut normal = TabulatedNormalDistribution::new(0.0, 1.0);
    let mut kinetic = 0f32;
    let mut degrees = 0u64;
    let mut out = Vec::new();
    for (i, atom) in mtop.atoms().enumerate() {
        let mass = f64::from(atom.atom.m);
        let mut v = [0f32; 3];
        if mass > 0.0 {
            // The numbers of an atom do not depend on the other atoms, but for half a number
            // that the distribution keeps.
            rng.restart(i as u64, 0)?;
            let deviation = (BOLTZ * f64::from(temperature) / mass).sqrt() as f32;
            for v in &mut v {
                *v = deviation * normal.sample(&mut rng)?;
                let energy = 0.5 * mass * f64::from(*v) * f64::from(*v);
                kinetic = (f64::from(kinetic) + energy) as f32;
            }
            degrees += 3;
        }
        out.push(v);
    }
    let generated = ((2.0 * f64::from(kinetic)) / (degrees as f64 * BOLTZ)) as f32;
    if generated > 0.0 {
        let factor = (temperature / generated).sqrt();
        out.iter_mut().flatten().for_each(|v| *v *= factor);
    }
    let temperature = general(f64::from(temperature));
    log.push(format!("Velocities were taken from a Maxwell distribution at {temperature} K"));
    Ok(out)
}

/// Removes the velocity of the center of mass (`stop_cm`).
pub fn stop_center_of_mass(mtop: &Mtop, v: &mut [RVec]) {
    let mut total = 0f32;
    let mut momentum = [0f32; 3];
    for (atom, v) in mtop.atoms().zip(v.iter()) {
        total += atom.atom.m;
        (0..3).for_each(|d| momentum[d] += atom.atom.m * v[d]);
    }
    for v in v {
        (0..3).for_each(|d| v[d] -= momentum[d] / total);
    }
}

/// Removes what cannot move by itself: the frozen dimensions of atoms and, with `sites`, shells
/// and virtual sites (`clearSpecialParticleVelocities`).
pub(crate) fn clear_special(mtop: &Mtop, ir: &InputRec, sites: bool, v: &mut [RVec]) {
    for (i, (atom, v)) in mtop.atoms().zip(v).enumerate() {
        let kind = atom.atom.ptype;
        if sites && matches!(kind, ParticleType::Shell | ParticleType::Bond | ParticleType::VSite) {
            *v = [0.0; 3];
        }
        if let Some(frozen) = frozen(ir, mtop, i) {
            (0..3).filter(|d| frozen[*d] != 0).for_each(|d| v[d] = 0.0);
        }
    }
}

/// The temperature (K) that goes with the velocities (`calc_temp`).
pub(crate) fn temperature(mtop: &Mtop, ir: &InputRec, v: &[RVec]) -> f32 {
    let twice_kinetic =
        mtop.atoms().zip(v).fold(0.0, |s, (a, v)| s + f64::from(a.atom.m * norm2(*v)));
    let degrees = ir.opts.nrdf.iter().fold(0.0, |s, n| s + f64::from(*n));
    (twice_kinetic / (degrees * BOLTZ)) as f32
}

/// Adds the flow that goes with the deformation of the box (nm/ps) (`deformInitFlow`).
pub(crate) fn add_flow(deformation: &Matrix3, b: &Matrix3, x: &[RVec], v: &mut [RVec]) {
    let mut rate = [[0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rate[i][j] = deformation[i][j] / b[i][i];
        }
    }
    for (x, v) in x.iter().zip(v) {
        for i in 0..3 {
            for j in 0..3 {
                v[j] += rate[i][j] * x[i];
            }
        }
    }
}
