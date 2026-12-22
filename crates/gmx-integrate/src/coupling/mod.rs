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
// Ported from: src/gromacs/mdlib/coupling.cpp @ ee69e670

//! Temperature and pressure coupling.
//!
//! * [`temperature`]: Berendsen, v-rescale, Nosé-Hoover and Andersen coupling, simulated
//!   annealing;
//! * [`pressure`]: Berendsen, C-rescale and Parrinello-Rahman coupling;
//! * [`trotter`]: Nosé-Hoover chains and the MTTK barostat of the velocity Verlet
//!   integrators;
//! * [`npt_energy`]: what the coupling adds to the conserved energy.

pub mod pressure;
pub mod temperature;
pub mod trotter;

use gmx_core::units::{BOLTZ, PRESFAC};
use gmx_core::{GmxError, GmxResult, Matrix3};

use crate::{PressureCoupling, TemperatureCoupling};
use pressure::{PressureOptions, parrinello_rahman_inverse_mass};
use temperature::TemperatureGroup;
use trotter::{ExtendedMass, NoseHooverState};

pub(crate) fn bad(m: &str) -> GmxError {
    GmxError::InvalidInput(m.to_owned())
}

pub(crate) fn trace(m: &Matrix3) -> f32 {
    m[0][0] + m[1][1] + m[2][2]
}

pub(crate) fn det(a: &Matrix3) -> f32 {
    a[0][0] * (a[1][1] * a[2][2] - a[2][1] * a[1][2])
        - a[1][0] * (a[0][1] * a[2][2] - a[2][1] * a[0][2])
        + a[2][0] * (a[0][1] * a[1][2] - a[1][1] * a[0][2])
}

/// Pressure tensor and scalar pressure (bar) from the kinetic energy tensor and the virial
/// (`calc_pres`).
///
/// Zero without periodic boundaries, and for slabs unless there are two walls:
/// `has_volume` is false then.
#[must_use]
pub fn calc_pres(has_volume: bool, b: &Matrix3, ekin: &Matrix3, vir: &Matrix3) -> (Matrix3, f32) {
    let mut pres = [[0.0_f32; 3]; 3];
    if has_volume {
        let fac = (PRESFAC * 2.0 / f64::from(det(b))) as f32;
        for i in 0..3 {
            for j in 0..3 {
                pres[i][j] = (ekin[i][j] - vir[i][j]) * fac;
            }
        }
    }
    (pres, trace(&pres) / 3.0)
}

/// Temperature (K) of a kinetic energy with `nrdf` degrees of freedom; 0 without any
/// (`calc_temp`).
#[must_use]
pub fn calc_temp(ekin: f32, nrdf: f32) -> f32 {
    if nrdf > 0.0 { ((2.0 * f64::from(ekin)) / (f64::from(nrdf) * BOLTZ)) as f32 } else { 0.0 }
}

/// The state whose energy [`npt_energy`] adds up.
#[derive(Debug, Clone, Copy)]
pub struct CoupledState<'a> {
    /// The box.
    pub box_: &'a Matrix3,
    /// Its velocity, for Parrinello-Rahman coupling.
    pub boxv: &'a Matrix3,
    /// Heat given to each group by Berendsen or v-rescale coupling, with sign reversed.
    pub therm_integral: &'a [f64],
    /// Work of the Berendsen or C-rescale barostat, with sign reversed.
    pub baros_integral: f64,
    /// Nosé-Hoover and MTTK variables.
    pub nose_hoover: &'a NoseHooverState,
}

/// Energy of the thermostat and barostat (kJ/mol), which makes the total energy a
/// conserved quantity (`NPT_energy`).
///
/// `trotter` says that Nosé-Hoover chains are integrated by
/// [`trotter::trotter_update`] (`inputrecNvtTrotter` or `inputrecNptTrotter`).
/// `ensemble_temperature` is used with MTTK coupling only.
///
/// # Errors
/// `InvalidInput` when arrays do not match the groups, or for the unused pressure
/// coupling type `Isotropic`.
pub fn npt_energy(
    options: &PressureOptions,
    tcoupl: TemperatureCoupling,
    groups: &[TemperatureGroup],
    trotter: bool,
    ensemble_temperature: f32,
    state: &CoupledState<'_>,
    mass: &ExtendedMass,
) -> GmxResult<f32> {
    let mut energy = 0.0_f32;
    let add = |energy: &mut f32, term: f64| *energy = (f64::from(*energy) + term) as f32;
    let vol = det(state.box_);
    let pv = {
        let p = &options.ref_p;
        f64::from(vol * (p[0][0] + p[1][1] + p[2][2])) / (3.0 * PRESFAC)
    };
    match options.pcoupl {
        PressureCoupling::No => {}
        PressureCoupling::ParrinelloRahman => {
            let winv = parrinello_rahman_inverse_mass(options, state.box_);
            for d in 0..3 {
                for n in 0..=d {
                    if winv[d][n] > 0.0 {
                        let v = state.boxv[d][n];
                        let kinetic = 0.5 * f64::from(v * v);
                        add(&mut energy, kinetic / (f64::from(winv[d][n]) * PRESFAC));
                    }
                }
            }
            add(&mut energy, pv);
        }
        PressureCoupling::Mttk => {
            let veta = state.nose_hoover.veta;
            add(&mut energy, 0.5 * f64::from(veta * veta) / mass.winv);
            add(&mut energy, pv);
            energy +=
                trotter::barostat_chain_energy(state.nose_hoover, mass, ensemble_temperature)?;
        }
        PressureCoupling::Berendsen | PressureCoupling::CRescale => {
            add(&mut energy, state.baros_integral);
        }
        PressureCoupling::Isotropic => return Err(bad("no such pressure coupling")),
    }
    match tcoupl {
        TemperatureCoupling::VRescale | TemperatureCoupling::Berendsen => {
            energy += state.therm_integral.iter().fold(0.0, |s, &e| s + e) as f32;
        }
        TemperatureCoupling::NoseHoover => {
            energy += trotter::chain_energy(state.nose_hoover, mass, groups, trotter)?;
        }
        // Andersen coupling has no conserved quantity.
        TemperatureCoupling::Andersen
        | TemperatureCoupling::AndersenMassive
        | TemperatureCoupling::No => {}
        TemperatureCoupling::Yes => return Err(bad("no such temperature coupling")),
    }
    Ok(energy)
}
