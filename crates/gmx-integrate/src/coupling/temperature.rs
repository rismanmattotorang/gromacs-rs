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

//! Temperature coupling: the velocity scaling factor of each group, the Andersen
//! thermostat and simulated annealing.
//!
//! The scaling factors [`TemperatureGroup::lambda`] take effect in the next leap-frog
//! update ([`crate::update_md`]) or by [`rescale_velocities`].

use gmx_core::random::{
    GammaDistribution, NormalDistribution, RandomDomain, TabulatedNormalDistribution, ThreeFry2x64,
    UniformRealDistribution,
};
use gmx_core::units::BOLTZ;
use gmx_core::{GmxResult, Matrix3, RVec};

use super::{bad, trace};
use crate::{TemperatureCoupling, do_per_step};

/// One temperature coupling group: its options and its kinetic energy
/// (`t_grpopts`, `t_grp_tcstat`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemperatureGroup {
    /// Degrees of freedom.
    pub nrdf: f32,
    /// Coupling time (ps); negative means no coupling.
    pub tau_t: f32,
    /// The current reference temperature (K), which annealing changes.
    pub reference_temperature: f32,
    /// Kinetic energy at half step.
    pub ekinh: Matrix3,
    /// Kinetic energy at the half step before.
    pub ekinh_old: Matrix3,
    /// Kinetic energy at full step.
    pub ekinf: Matrix3,
    /// Temperature at half step (`Th`).
    pub temperature_half: f32,
    /// Temperature at full step (`T`).
    pub temperature: f32,
    /// Velocity scaling factor.
    pub lambda: f32,
    /// Scaling of the full-step kinetic energy by the Nosé-Hoover chain.
    pub ekinscalef_nhc: f64,
    /// Scaling of the half-step kinetic energy by the Nosé-Hoover chain.
    pub ekinscaleh_nhc: f64,
    /// Velocity scaling factor of the last Nosé-Hoover chain update.
    pub vscale_nhc: f64,
}

impl Default for TemperatureGroup {
    /// Zeros, and 1 for all scaling factors (`gmx_ekindata_t` at the start of a run).
    fn default() -> Self {
        Self {
            nrdf: 0.0,
            tau_t: 0.0,
            reference_temperature: 0.0,
            ekinh: [[0.0; 3]; 3],
            ekinh_old: [[0.0; 3]; 3],
            ekinf: [[0.0; 3]; 3],
            temperature_half: 0.0,
            temperature: 0.0,
            lambda: 1.0,
            ekinscalef_nhc: 1.0,
            ekinscaleh_nhc: 1.0,
            vscale_nhc: 1.0,
        }
    }
}

impl TemperatureGroup {
    /// The reference temperature, at least 0.
    pub(crate) fn reference(&self) -> f32 {
        if 0.0 < self.reference_temperature { self.reference_temperature } else { 0.0 }
    }
}

/// Whether the integrator couples to the kinetic energy at full step: only velocity
/// Verlet does (`integrator = md-vv`, not `md-vv-avek`).
pub type FullStepEkin = bool;

fn check_len(n: usize, groups: &[TemperatureGroup]) -> GmxResult<()> {
    if n == groups.len() { Ok(()) } else { Err(bad("one value per temperature group is needed")) }
}

/// Berendsen weak coupling over the period `dt` (`berendsen_tcoupl`).
///
/// # Errors
/// `InvalidInput` when `therm_integral` does not have one value per group.
pub fn berendsen_tcoupl(
    groups: &mut [TemperatureGroup],
    full_step: FullStepEkin,
    dt: f32,
    therm_integral: &mut [f64],
) -> GmxResult<()> {
    check_len(therm_integral.len(), groups)?;
    for (g, integral) in groups.iter_mut().zip(therm_integral) {
        let (ek, t) = if full_step {
            (trace(&g.ekinf), g.temperature)
        } else {
            (trace(&g.ekinh), g.temperature_half)
        };
        g.lambda = if g.tau_t > 0.0 && t > 0.0 {
            let change = f64::from(dt / g.tau_t) * (f64::from(g.reference() / t) - 1.0);
            let lll = (1.0 + change).sqrt() as f32;
            // Not-a-number stays, as with std::min and std::max.
            let low = if 1.25 < lll { 1.25 } else { lll };
            if low < 0.8 { 0.8 } else { low }
        } else {
            1.0
        };
        *integral -= f64::from((g.lambda * g.lambda - 1.0) * ek);
    }
    Ok(())
}

/// Sum of the squares of `nn` normal deviates (`vrescale_sumnoises`).
fn sum_noises(
    nn: f32,
    rng: &mut ThreeFry2x64<64>,
    normal: &mut NormalDistribution<f32>,
) -> GmxResult<f32> {
    const TOLERANCE: f32 = 0.0001;
    // Upstream constructs the distribution also when it is not used, which makes a single
    // degree of freedom (nn = 0) an error (finding F-54).
    let mut gamma = GammaDistribution::new((0.5 * f64::from(nn)) as f32, 1.0)?;
    if nn < 2.0 + TOLERANCE {
        let n = nn.round_ties_even();
        if nn - n < -TOLERANCE || nn - n > TOLERANCE {
            return Err(bad(
                "v-rescale coupling of a group with fewer than 3 degrees of freedom needs an integer number of them",
            ));
        }
        let mut r = 0.0;
        for _ in 0..n as i32 {
            let gauss = normal.sample(rng)?;
            r += gauss * gauss;
        }
        Ok(r)
    } else {
        Ok(2.0 * gamma.sample(rng)?)
    }
}

/// Draws a new kinetic energy (Bussi, Donadio and Parrinello 2007, equation A7)
/// (`vrescale_resamplekin`): `kk` is the present one, `sigma` its target average for
/// `ndeg` degrees of freedom, `taut` the coupling time in units of the coupling period.
///
/// # Errors
/// `InvalidInput` for one degree of freedom or fewer, and for a fractional number below 3.
pub fn vrescale_resamplekin(
    kk: f32,
    sigma: f32,
    ndeg: f32,
    taut: f32,
    step: i64,
    seed: i64,
) -> GmxResult<f32> {
    let mut rng = ThreeFry2x64::<64>::new(seed as u64, RandomDomain::Thermostat);
    let mut normal = NormalDistribution::<f32>::new(0.0, 1.0);
    let factor =
        if f64::from(taut) > 0.1 { (-1.0 / f64::from(taut)).exp() as f32 } else { 0.0_f32 };
    rng.restart(step as u64, 0)?;
    let rr = normal.sample(&mut rng)?;
    let noises = sum_noises(ndeg - 1.0, &mut rng, &mut normal)?;
    let rest = 1.0 - f64::from(factor);
    let drift = rest * f64::from(sigma * (noises + rr * rr) / ndeg - kk);
    let noise =
        2.0 * f64::from(rr) * (f64::from(kk * sigma / ndeg) * rest * f64::from(factor)).sqrt();
    Ok((f64::from(kk) + drift + noise) as f32)
}

/// Stochastic velocity rescaling over the period `dt` (`vrescale_tcoupl`).
///
/// All groups draw from the same random stream, as upstream: their noise is correlated.
///
/// # Errors
/// As [`vrescale_resamplekin`], and when `therm_integral` does not have one value per group.
pub fn vrescale_tcoupl(
    groups: &mut [TemperatureGroup],
    full_step: FullStepEkin,
    step: i64,
    dt: f32,
    seed: i64,
    therm_integral: &mut [f64],
) -> GmxResult<()> {
    check_len(therm_integral.len(), groups)?;
    for (g, integral) in groups.iter_mut().zip(therm_integral) {
        let ek = trace(if full_step { &g.ekinf } else { &g.ekinh });
        if g.tau_t >= 0.0 && g.nrdf > 0.0 && ek > 0.0 {
            let per_degree = (0.5 * f64::from(g.reference_temperature) * BOLTZ) as f32;
            let reference = per_degree * g.nrdf;
            let new = vrescale_resamplekin(ek, reference, g.nrdf, g.tau_t / dt, step, seed)?;
            // Rounding can make the energy negative.
            g.lambda = if new <= 0.0 { 0.0 } else { (new / ek).sqrt() };
            *integral -= f64::from(new - ek);
        } else {
            g.lambda = 1.0;
        }
    }
    Ok(())
}

/// Nosé-Hoover coupling of the leap-frog integrator over the period `dt`
/// (`nosehoover_tcoupl`): no chains, one variable per group. `qinv` is
/// [`super::trotter::ExtendedMass::qinv`].
///
/// # Errors
/// `InvalidInput` when the arrays do not have a value for every group.
pub fn nosehoover_tcoupl(
    groups: &[TemperatureGroup],
    dt: f32,
    xi: &mut [f64],
    vxi: &mut [f64],
    qinv: &[f64],
) -> GmxResult<()> {
    let n = groups.len();
    if xi.len() < n || vxi.len() < n || qinv.len() < n {
        return Err(bad("one Nose-Hoover variable per temperature group is needed"));
    }
    let dt = f64::from(dt);
    for (i, g) in groups.iter().enumerate() {
        let old = f64::from(vxi[i] as f32);
        vxi[i] += dt * qinv[i] * f64::from(g.temperature_half - g.reference());
        xi[i] += dt * (old + vxi[i]) * 0.5;
    }
    Ok(())
}

/// Variables that [`update_tcouple`] integrates.
#[derive(Debug)]
pub struct ThermostatState<'a> {
    /// See [`super::CoupledState::therm_integral`].
    pub therm_integral: &'a mut [f64],
    /// Nosé-Hoover ξ.
    pub xi: &'a mut [f64],
    /// Its velocity.
    pub vxi: &'a mut [f64],
    /// Its inverse mass.
    pub qinv: &'a [f64],
}

/// When and how [`update_tcouple`] couples.
#[derive(Debug, Clone, Copy)]
pub struct TemperatureOptions {
    /// Algorithm.
    pub tcoupl: TemperatureCoupling,
    /// Coupling period in steps.
    pub nsttcouple: i32,
    /// Time step (ps).
    pub dt: f64,
    /// Whether the integrator is `md-vv` or `md-vv-avek`: coupling happens on the
    /// multiples of the period and the caller scales the velocities. Leap-frog couples one
    /// step after each multiple (steps 1, n + 1, 2n + 1, …).
    pub velocity_verlet: bool,
    /// See [`FullStepEkin`].
    pub full_step: FullStepEkin,
    /// `ld_seed`.
    pub seed: i64,
}

/// Couples on the steps that need it and sets all scaling factors to 1 on the others
/// (`update_tcouple`). Returns whether it coupled.
///
/// Upstream scales the velocities here with velocity Verlet; call
/// [`rescale_velocities`] when this returns true.
///
/// # Errors
/// As the algorithms.
pub fn update_tcouple(
    options: &TemperatureOptions,
    step: i64,
    groups: &mut [TemperatureGroup],
    state: &mut ThermostatState<'_>,
) -> GmxResult<bool> {
    let period = i64::from(options.nsttcouple);
    let ahead = if options.velocity_verlet { 0 } else { period - 1 };
    if options.tcoupl == TemperatureCoupling::No || !do_per_step(step + ahead, period) {
        for g in groups {
            g.lambda = 1.0;
        }
        return Ok(false);
    }
    let dt = (f64::from(options.nsttcouple) * options.dt) as f32;
    match options.tcoupl {
        TemperatureCoupling::Berendsen => {
            berendsen_tcoupl(groups, options.full_step, dt, state.therm_integral)?;
        }
        TemperatureCoupling::NoseHoover => {
            nosehoover_tcoupl(groups, dt, state.xi, state.vxi, state.qinv)?;
        }
        TemperatureCoupling::VRescale => vrescale_tcoupl(
            groups,
            options.full_step,
            step,
            dt,
            options.seed,
            state.therm_integral,
        )?,
        TemperatureCoupling::Yes => return Err(bad("no such temperature coupling")),
        TemperatureCoupling::No
        | TemperatureCoupling::Andersen
        | TemperatureCoupling::AndersenMassive => {}
    }
    Ok(true)
}

/// Multiplies the velocities by the scaling factor of their group (`rescale_velocities`).
///
/// # Errors
/// `InvalidInput` when a group index has no group; `tc_groups` may be empty.
pub fn rescale_velocities(
    groups: &[TemperatureGroup],
    tc_groups: &[u16],
    v: &mut [RVec],
) -> GmxResult<()> {
    check_groups(groups.len(), tc_groups, v.len())?;
    for (n, v) in v.iter_mut().enumerate() {
        let lambda = groups[tc_groups.get(n).map_or(0, |&g| usize::from(g))].lambda;
        for c in v {
            *c *= lambda;
        }
    }
    Ok(())
}

pub(crate) fn check_groups(ngroups: usize, index: &[u16], natoms: usize) -> GmxResult<()> {
    if (!index.is_empty() && index.len() < natoms)
        || (natoms > 0 && ngroups == 0)
        || index.iter().any(|&g| usize::from(g) >= ngroups)
    {
        return Err(bad("an atom has no group"));
    }
    Ok(())
}

/// The Andersen thermostat: gives atoms new velocities from the Maxwell-Boltzmann
/// distribution (`update_randomize_velocities`, `andersen_tcoupl`).
///
/// `massive` gives all atoms new velocities every `tau_t / dt` steps; otherwise each atom
/// gets one with probability `dt / tau_t` in every step. `tau_t` is that of the first
/// group. `global_index` holds the global number of each atom; empty when they are in
/// order. Returns whether velocities may have changed.
///
/// `reference_temperatures` are those of the run input file (`ref_t`), one per group:
/// upstream computes the width of the distribution once and annealing does not change it
/// (finding F-59). To follow annealing, pass the current ones.
///
/// The plain Andersen thermostat cannot be combined with constraints; upstream refuses it.
///
/// # Errors
/// `InvalidInput` when arrays do not match.
#[allow(clippy::too_many_arguments)]
pub fn andersen_randomize(
    groups: &[TemperatureGroup],
    reference_temperatures: &[f32],
    massive: bool,
    dt: f64,
    seed: i32,
    step: i64,
    global_index: &[i32],
    tc_groups: &[u16],
    inv_mass: &[f32],
    v: &mut [RVec],
) -> GmxResult<bool> {
    let Some(first) = groups.first() else { return Err(bad("no temperature group")) };
    check_len(reference_temperatures.len(), groups)?;
    check_groups(groups.len(), tc_groups, v.len())?;
    if inv_mass.len() < v.len() || (!global_index.is_empty() && global_index.len() < v.len()) {
        return Err(bad("arrays of different lengths"));
    }
    let rate = (dt / f64::from(first.tau_t)) as f32;
    let period = (1.0 / f64::from(rate)).round_ties_even() as i32;
    if massive && !do_per_step(step, i64::from(period)) {
        return Ok(false);
    }
    // k T of each group, or none for groups without coupling.
    let kt: Vec<Option<f32>> = groups
        .iter()
        .zip(reference_temperatures)
        .map(|(g, &t)| (g.tau_t > 0.0 && t > 0.0).then(|| (BOLTZ * f64::from(t)) as f32))
        .collect();
    let mut rng = ThreeFry2x64::<0>::new(i64::from(seed) as u64, RandomDomain::Thermostat);
    let mut uniform = UniformRealDistribution::<f32>::standard();
    let mut normal = TabulatedNormalDistribution::new(0.0, 1.0);
    for (i, v) in v.iter_mut().enumerate() {
        let global = global_index.get(i).map_or(i as i64, |&g| i64::from(g));
        rng.restart(step as u64, global as u64)?;
        let Some(kt) = kt[tc_groups.get(i).map_or(0, |&g| usize::from(g))] else { continue };
        if massive || uniform.sample(&mut rng)? < rate {
            let scale = (kt * inv_mass[i]).sqrt();
            normal.reset();
            for c in v {
                *c = scale * normal.sample(&mut rng)?;
            }
        }
    }
    Ok(true)
}

/// Simulated annealing schedule of one group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Annealing<'a> {
    /// Start again at the end of the schedule; otherwise the last temperature stays.
    pub periodic: bool,
    /// Times (ps), ascending.
    pub time: &'a [f32],
    /// Temperatures at these times (K).
    pub temperature: &'a [f32],
}

impl Annealing<'_> {
    /// Reference temperature at time `time` (`computeAnnealingTargetTemperature`).
    ///
    /// # Errors
    /// `InvalidInput` without points, with arrays of different lengths, or when the
    /// number of periods passed is not representable.
    pub fn temperature_at(&self, time: f32) -> GmxResult<f32> {
        const TOLERANCE: f32 = f32::EPSILON * 100.0;
        let (times, temps) = (self.time, self.temperature);
        let last = match times.len().checked_sub(1) {
            Some(last) if temps.len() == times.len() => last,
            _ => return Err(bad("annealing needs a temperature for every time")),
        };
        let mut t = time;
        if self.periodic {
            let period = times[last];
            let n = time / period;
            // Upstream converts to int, which is undefined outside its range.
            if !(n > i32::MIN as f32 && n < i32::MAX as f32) {
                return Err(bad("annealing period of zero or too many periods"));
            }
            t = time - n.trunc() * period;
            if (t - period).abs() < TOLERANCE {
                t = 0.0;
            }
        }
        let mut j = 0;
        while j < last && t > times[j + 1] {
            j += 1;
        }
        if j == last {
            return Ok(temps[last]);
        }
        let span = times[j + 1] - times[j];
        if span < TOLERANCE {
            return Ok(temps[j + 1]);
        }
        let x = (t - times[j]) / span;
        Ok(x * temps[j + 1] + (1.0 - x) * temps[j])
    }
}
