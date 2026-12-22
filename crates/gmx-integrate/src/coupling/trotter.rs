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
//! Nosé-Hoover chains and the isotropic MTTK barostat, integrated by a Trotter
//! decomposition with the velocity Verlet integrators.

use gmx_core::math::det;
use gmx_core::units::{BOLTZ, PRESFAC};
use gmx_core::{GmxResult, Matrix3, RVec};

use super::pressure::PressureOptions;
use super::temperature::{TemperatureGroup, check_groups};
use super::{bad, calc_pres, trace};
use crate::{PressureCoupling, TemperatureCoupling, do_per_step};

/// Suzuki-Yoshida weights of order 5, also the number of inner steps.
const SUZUKI_YOSHIDA: [f64; 5] = [
    0.2967324292201065,
    0.2967324292201065,
    -0.186929716880426,
    0.2967324292201065,
    0.2967324292201065,
];

fn square(x: f64) -> f64 {
    x * x
}

/// Nosé-Hoover and MTTK variables. Chains follow each other in the arrays.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NoseHooverState {
    /// Length of each chain.
    pub chain_length: usize,
    /// ξ of the temperature groups.
    pub xi: Vec<f64>,
    /// Its velocity.
    pub vxi: Vec<f64>,
    /// ξ of the chains that thermostat the barostat.
    pub barostat_xi: Vec<f64>,
    /// Its velocity.
    pub barostat_vxi: Vec<f64>,
    /// Velocity of the barostat.
    pub veta: f32,
    /// The volume at the start, which fixes the mass of the barostat; 0 when not yet set.
    pub vol0: f32,
}

/// Inverse masses of the extended variables (`t_extmass`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExtendedMass {
    /// Of the chains of the temperature groups.
    pub qinv: Vec<f64>,
    /// Of the chains of the barostat.
    pub qpinv: Vec<f64>,
    /// Of the barostat.
    pub winv: f64,
}

/// The integrators that differ in their use of the extended variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integrator {
    /// `md`: leap-frog, without chains.
    LeapFrog,
    /// `md-vv`: couples to the kinetic energy at full step.
    VelocityVerlet,
    /// `md-vv-avek`: couples to the average of the half-step kinetic energies.
    VelocityVerletAveEkin,
}

/// One operation of the decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrotterPart {
    /// Nosé-Hoover chains of the temperature groups.
    Chains,
    /// Velocity of the barostat.
    Barostat,
    /// Chains of the barostat.
    BarostatChains,
}

/// The operations of the five places in the step where [`trotter_update`] is called;
/// an empty list means none.
pub type TrotterSequences = [Vec<TrotterPart>; 5];

/// Sets the inverse masses (`init_npt_masses`), and `vol0` when it is 0.
/// `ensemble_temperature` is used with velocity Verlet only.
///
/// Call it at the start of a run, after annealing has set the first reference
/// temperatures. Upstream does not repeat it when annealing changes them later, only when
/// simulated tempering does; `vol0` is not 0 then and stays.
pub fn init_npt_masses(
    integrator: Integrator,
    options: &PressureOptions,
    groups: &[TemperatureGroup],
    ensemble_temperature: f32,
    b: &Matrix3,
    state: &mut NoseHooverState,
    mass: &mut ExtendedMass,
) {
    let period2 = |tau: f32| square(f64::from(tau) / std::f64::consts::TAU);
    if integrator == Integrator::LeapFrog {
        mass.qinv = groups
            .iter()
            .map(|g| {
                if g.tau_t > 0.0 && g.reference_temperature > 0.0 {
                    1.0 / (period2(g.tau_t) * f64::from(g.reference_temperature))
                } else {
                    0.0
                }
            })
            .collect();
        return;
    }
    if state.vol0 == 0.0 {
        state.vol0 = det(b);
    }
    let c = &options.compress;
    mass.winv = (PRESFAC
        * f64::from(c[0][0] + c[1][1] + c[2][2])
        * BOLTZ
        * f64::from(ensemble_temperature))
        / (f64::from(3.0 * state.vol0) * period2(options.tau_p));
    mass.qinv.clear();
    for g in groups {
        let kt = f64::from((BOLTZ * f64::from(g.reference_temperature)) as f32);
        let coupled = g.tau_t > 0.0 && g.reference_temperature > 0.0 && g.nrdf > 0.0;
        for j in 0..state.chain_length {
            let ndj = if j == 0 { f64::from(g.nrdf) } else { 1.0 };
            mass.qinv.push(if coupled { 1.0 / (period2(g.tau_t) * ndj * kt) } else { 0.0 });
        }
    }
}

/// Sets all masses and the order of the operations (`init_npt_vars`).
///
/// `trotter` is false for the leap-frog integrator: there are no operations then.
///
/// Upstream also has sequences for MTTK coupling without Nosé-Hoover coupling, which it
/// refuses before it gets there.
///
/// # Errors
/// `InvalidInput` for that combination and without a temperature group.
#[allow(clippy::too_many_arguments)]
pub fn init_npt_vars(
    integrator: Integrator,
    options: &PressureOptions,
    tcoupl: TemperatureCoupling,
    groups: &[TemperatureGroup],
    ensemble_temperature: f32,
    b: &Matrix3,
    state: &mut NoseHooverState,
    mass: &mut ExtendedMass,
    trotter: bool,
) -> GmxResult<TrotterSequences> {
    use TrotterPart::{Barostat, BarostatChains, Chains};
    let mttk = options.pcoupl == PressureCoupling::Mttk;
    let nose_hoover = tcoupl == TemperatureCoupling::NoseHoover;
    if integrator != Integrator::LeapFrog && mttk && !nose_hoover {
        return Err(bad(
            "Cannot do MTTK pressure coupling without Nose-Hoover temperature control",
        ));
    }
    if mttk || nose_hoover || options.pcoupl == PressureCoupling::ParrinelloRahman {
        init_npt_masses(integrator, options, groups, ensemble_temperature, b, state, mass);
    }
    let mut sequences = TrotterSequences::default();
    if !trotter {
        return Ok(sequences);
    }
    let Some(first) = groups.first() else { return Err(bad("no temperature group")) };
    match (integrator, nose_hoover, mttk) {
        (Integrator::VelocityVerlet, true, true) => {
            sequences[0] = vec![Barostat];
            sequences[2] = vec![Barostat, Chains, BarostatChains];
            sequences[3] = vec![BarostatChains, Chains, Barostat];
        }
        (Integrator::VelocityVerlet, true, false) => {
            sequences[2] = vec![Chains];
            sequences[3] = vec![Chains];
        }
        (Integrator::VelocityVerletAveEkin, true, true) => {
            sequences[0] = vec![Barostat];
            sequences[1] = vec![Chains];
            sequences[2] = vec![Barostat, BarostatChains];
            sequences[3] = vec![BarostatChains, Barostat];
            sequences[4] = vec![Chains];
        }
        (Integrator::VelocityVerletAveEkin, true, false) => {
            sequences[1] = vec![Chains];
            sequences[4] = vec![Chains];
        }
        _ => {}
    }
    let kt = f64::from((BOLTZ * f64::from(ensemble_temperature)) as f32);
    let coupled = options.tau_p > 0.0 && ensemble_temperature > 0.0;
    let nh = state.chain_length;
    mass.qpinv = (0..state.barostat_xi.len())
        .map(|i| {
            // 9 is the recommended mass for an isotropic barostat.
            let qmass = if i % nh.max(1) == 0 { 9.0 } else { 1.0 };
            let period2 = square(f64::from(first.tau_t) / std::f64::consts::TAU);
            if coupled { 1.0 / (period2 * qmass * kt) } else { 0.0 }
        })
        .collect();
    Ok(sequences)
}

/// Integrates one chain over `dt` (the loop body of `NHC_trotter`) and hands each
/// factor for the velocities it is coupled to to `scaled`. `ekin` is twice their kinetic
/// energy, `nd` their number of degrees of freedom.
#[allow(clippy::too_many_arguments)]
fn integrate_chain(
    xi: &mut [f64],
    vxi: &mut [f64],
    qinv: &[f64],
    mut ekin: f64,
    nd: f64,
    kt: f64,
    dt: f64,
    mut scaled: impl FnMut(f64),
) {
    let nh = xi.len();
    let force = |qinv: &[f64], vxi: &[f64], j: usize| {
        if qinv[j + 1] > 0.0 { qinv[j + 1] * (square(vxi[j]) / qinv[j] - kt) } else { 0.0 }
    };
    let mut gq = vec![0.0; nh];
    for _ in 0..SUZUKI_YOSHIDA.len() {
        for weight in SUZUKI_YOSHIDA {
            let dt = weight * dt / SUZUKI_YOSHIDA.len() as f64;
            gq[0] = qinv[0] * (ekin - nd * kt);
            for j in 0..nh - 1 {
                gq[j + 1] = force(qinv, vxi, j);
            }
            vxi[nh - 1] += 0.25 * dt * gq[nh - 1];
            for j in (1..nh).rev() {
                let e = (-0.125 * dt * vxi[j]).exp();
                vxi[j - 1] = e * (vxi[j - 1] * e + 0.25 * dt * gq[j - 1]);
            }
            let e = (-0.5 * dt * vxi[0]).exp();
            scaled(e);
            ekin *= e * e;
            gq[0] = qinv[0] * (ekin - nd * kt);
            for j in 0..nh {
                xi[j] += 0.5 * dt * vxi[j];
            }
            for j in 0..nh - 1 {
                let e = (-0.125 * dt * vxi[j + 1]).exp();
                vxi[j] = e * (vxi[j] * e + 0.25 * dt * gq[j]);
                gq[j + 1] = force(qinv, vxi, j);
            }
            vxi[nh - 1] += 0.25 * dt * gq[nh - 1];
        }
    }
}

/// What [`trotter_update`] needs besides the state.
#[derive(Debug, Clone, Copy)]
pub struct TrotterInput<'a> {
    /// See [`TrotterSequences`].
    pub sequences: &'a TrotterSequences,
    /// Pressure coupling options.
    pub options: &'a PressureOptions,
    /// Inverse masses.
    pub mass: &'a ExtendedMass,
    /// Coupling period in steps, the same for temperature and pressure.
    pub nsttcouple: i32,
    /// Time step (ps).
    pub dt: f64,
    /// Whether the integrator is `md-vv` and not `md-vv-avek`.
    pub full_step: super::temperature::FullStepEkin,
    /// Temperature of the system (K).
    pub ensemble_temperature: f32,
    /// Whether the system has a volume, see [`calc_pres`]. To reproduce upstream, which
    /// passes a wrong number of walls, this is false for slabs (`pbc = xy`) unless the
    /// coupling is semi-isotropic, whatever walls there are (F-134).
    pub has_volume: bool,
    /// Kinetic energy tensor of the system.
    pub ekin: &'a Matrix3,
    /// Virial.
    pub vir: &'a Matrix3,
    /// The box.
    pub box_: &'a Matrix3,
    /// Temperature group of every atom; empty when all atoms are in group 0.
    pub tc_groups: &'a [u16],
}

/// Applies the operations at place `place` (0 to 4) of step `step` to the extended
/// variables, the kinetic energy scaling factors of the groups, and the velocities
/// (`trotter_update`).
///
/// # Errors
/// `InvalidInput` when arrays do not match, or when the first group has no degrees of
/// freedom and there is a barostat.
pub fn trotter_update(
    p: &TrotterInput<'_>,
    step: i64,
    place: usize,
    groups: &mut [TemperatureGroup],
    state: &mut NoseHooverState,
    v: &mut [RVec],
) -> GmxResult<()> {
    // The first calls complete the previous step.
    let step = if place <= 2 { step - 1 } else { step };
    let period = i64::from(p.nsttcouple);
    let couple = period == 1 || do_per_step(step + period, period);
    let Some(sequence) = p.sequences.get(place) else { return Err(bad("no such place")) };
    if sequence.is_empty() || !couple {
        return Ok(());
    }
    let nh = state.chain_length;
    let n = groups.len();
    check_groups(n, p.tc_groups, v.len())?;
    if nh == 0
        || [&state.xi, &state.vxi, &p.mass.qinv].iter().any(|a| a.len() < n * nh)
        || !state.barostat_xi.len().is_multiple_of(nh)
        || state.barostat_vxi.len() != state.barostat_xi.len()
        || p.mass.qpinv.len() < state.barostat_xi.len()
    {
        return Err(bad("the Nose-Hoover chains do not match"));
    }
    let dt = (f64::from(p.nsttcouple) * p.dt) as f32;
    let mut factors = vec![1.0_f64; n];
    for part in sequence {
        match part {
            TrotterPart::Barostat => barostat_velocity(p, dt, groups, &mut state.veta)?,
            TrotterPart::BarostatChains => {
                let kt = BOLTZ * f64::from(positive(p.ensemble_temperature));
                for i in (0..state.barostat_xi.len()).step_by(nh) {
                    let veta = &mut state.veta;
                    integrate_chain(
                        &mut state.barostat_xi[i..i + nh],
                        &mut state.barostat_vxi[i..i + nh],
                        &p.mass.qpinv[i..i + nh],
                        f64::from(*veta * *veta) / p.mass.winv,
                        1.0,
                        kt,
                        f64::from(dt),
                        |e| *veta = (f64::from(*veta) * e) as f32,
                    );
                }
            }
            TrotterPart::Chains => {
                for (i, g) in groups.iter_mut().enumerate() {
                    let ekin = if p.full_step {
                        f64::from(2.0 * trace(&g.ekinf)) * g.ekinscalef_nhc
                    } else {
                        f64::from(2.0 * trace(&g.ekinh)) * g.ekinscaleh_nhc
                    };
                    let range = i * nh..(i + 1) * nh;
                    integrate_chain(
                        &mut state.xi[range.clone()],
                        &mut state.vxi[range.clone()],
                        &p.mass.qinv[range],
                        ekin,
                        f64::from(g.nrdf),
                        BOLTZ * f64::from(g.reference()),
                        f64::from(dt),
                        |e| factors[i] *= e,
                    );
                    g.vscale_nhc = factors[i];
                    g.ekinscaleh_nhc *= factors[i] * factors[i];
                    g.ekinscalef_nhc *= factors[i] * factors[i];
                }
                for (a, v) in v.iter_mut().enumerate() {
                    let factor = factors[p.tc_groups.get(a).map_or(0, |&g| usize::from(g))];
                    for c in v {
                        *c = (f64::from(*c) * factor) as f32;
                    }
                }
            }
        }
    }
    Ok(())
}

fn positive(t: f32) -> f32 {
    if 0.0 < t { t } else { 0.0 }
}

/// `boxv_trotter`.
fn barostat_velocity(
    p: &TrotterInput<'_>,
    dt: f32,
    groups: &[TemperatureGroup],
    veta: &mut f32,
) -> GmxResult<()> {
    let first = &groups[0];
    if first.nrdf == 0.0 {
        return Err(bad("Barostat is coupled to a T-group with no degrees of freedom"));
    }
    let alpha = ((1.0 + 3.0 / f64::from(first.nrdf)) * first.ekinscalef_nhc) as f32;
    let ekin = p.ekin.map(|row| row.map(|c| c * alpha));
    let (_, pressure) = calc_pres(p.has_volume, p.box_, &ekin, p.vir);
    let r = &p.options.ref_p;
    let force = (f64::from(det(p.box_))
        * (p.mass.winv / PRESFAC)
        * f64::from(3.0 * pressure - (r[0][0] + r[1][1] + r[2][2]))) as f32;
    *veta = (f64::from(*veta) + 0.5 * f64::from(dt) * f64::from(force)) as f32;
    Ok(())
}

/// Energy of the Nosé-Hoover variables of the temperature groups (`energyNoseHoover`).
pub(crate) fn chain_energy(
    state: &NoseHooverState,
    mass: &ExtendedMass,
    groups: &[TemperatureGroup],
    trotter: bool,
) -> GmxResult<f32> {
    let nh = state.chain_length;
    if nh == 0 || [&state.xi, &state.vxi, &mass.qinv].iter().any(|a| a.len() < groups.len() * nh) {
        return Err(bad("the Nose-Hoover chains do not match"));
    }
    let mut energy = 0.0_f32;
    let mut add = |term: f64| energy = (f64::from(energy) + term) as f32;
    for (i, g) in groups.iter().enumerate().filter(|(_, g)| g.nrdf > 0.0) {
        let kt = f64::from((BOLTZ * f64::from(g.reference())) as f32);
        let nd = f64::from(g.nrdf);
        let k = i * nh;
        if !trotter {
            add(0.5 * BOLTZ * nd * square(state.vxi[k]) / mass.qinv[k]);
            add(nd * state.xi[k] * kt);
            continue;
        }
        for j in 0..nh {
            if mass.qinv[k + j] > 0.0 {
                add(0.5 * square(state.vxi[k + j]) / mass.qinv[k + j]);
                add(if j == 0 { nd } else { 1.0 } * state.xi[k + j] * kt);
            }
        }
    }
    Ok(energy)
}

/// Energy of the chains of the barostat (`energyPressureMTTK`).
pub(crate) fn barostat_chain_energy(
    state: &NoseHooverState,
    mass: &ExtendedMass,
    ensemble_temperature: f32,
) -> GmxResult<f32> {
    let n = state.barostat_xi.len();
    if state.barostat_vxi.len() < n || mass.qpinv.len() < n {
        return Err(bad("the Nose-Hoover chains do not match"));
    }
    let kt = f64::from((BOLTZ * f64::from(positive(ensemble_temperature))) as f32);
    let mut energy = 0.0_f32;
    for i in 0..n {
        if mass.qpinv[i] > 0.0 {
            energy =
                (f64::from(energy) + 0.5 * square(state.barostat_vxi[i]) / mass.qpinv[i]) as f32;
            energy = (f64::from(energy) + state.barostat_xi[i] * kt) as f32;
        }
    }
    Ok(energy)
}
