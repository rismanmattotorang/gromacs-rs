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
// Ported from: src/gromacs/listed_forces/pairs.cpp, src/gromacs/tables/forcetable.cpp @ ee69e670

//! Listed Lennard-Jones and Coulomb pairs, usually 1-4 interactions (`pairs.cpp`).
//!
//! Two kernels, as upstream: [`pairs_general`] looks potential and force up in a spline
//! table and handles energies, the virial and perturbed pairs (hard-core, Beutler and
//! Gapsys soft-core); [`pairs_simple`] evaluates plain LJ and Coulomb analytically and
//! gives forces only. [`calculate_pairs`] chooses between them like `do_pairs`. Because one
//! is tabulated and the other analytical, forces differ in the last digits between steps
//! with and without energies, as upstream.
//!
//! A pair beyond the table range contributes nothing. Upstream prints a warning once per
//! run; here the number of skipped pairs is returned and the caller reports it.

use crate::kernels::{Flavor, bad_params, d, invsqrt, u};
use gmx_core::math::{dot, sub};
use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS, Pbc};
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_topology::{IParams, InteractionFunction};

/// Numbers per table point: Y, F, G, H for Coulomb, dispersion and repulsion.
pub const PAIR_TABLE_STRIDE: usize = 12;

/// The spline table of the pair interactions (`t_forcetable` with
/// `ElectrostaticVdwRepulsionVdwDispersion`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PairTable {
    /// Distance up to which the table is valid, nm (`interactionRange`).
    pub interaction_range: f32,
    /// Points per nm.
    pub scale: f32,
    /// [`PAIR_TABLE_STRIDE`] numbers per point. The dispersion and repulsion columns carry
    /// the factors 1/6 and 1/12.
    pub data: Vec<f32>,
}

/// A table point past the filled part.
const ZERO_ROW: [f32; PAIR_TABLE_STRIDE] = [0.0; PAIR_TABLE_STRIDE];

impl PairTable {
    /// The numbers of the point below `rtab` (in points) and the fraction of the interval.
    ///
    /// Soft-core interactions can look up a distance beyond the range. Upstream allocates
    /// four times the memory it fills and reads zeros there, so that the energy and force
    /// vanish; the same is done here (F-39). `None` further out, where upstream reads
    /// outside the allocation, and for NaN.
    fn row(&self, rtab: f32) -> Option<(&[f32], f32)> {
        if rtab.is_nan() {
            return None;
        }
        let n = rtab as usize;
        let rows = self.data.len() / PAIR_TABLE_STRIDE;
        let row = if n < rows {
            &self.data[PAIR_TABLE_STRIDE * n..PAIR_TABLE_STRIDE * (n + 1)]
        } else if n < 4 * rows {
            &ZERO_ROW
        } else {
            return None;
        };
        Some((row, rtab - n as f32))
    }

    /// The table of plain Coulomb, dispersion and repulsion that listed pairs use whatever
    /// the non-bonded settings are (`make_tables` with `GMX_MAKETABLES_14ONLY`, no user
    /// tables): 500 points per nm up to `range`, linear below point 10.
    ///
    /// # Errors
    /// `InvalidInput` for a range that is not finite or too short for the table, or when the
    /// table would hold other than finite numbers.
    pub fn plain(range: f32, repulsion_power: f64) -> GmxResult<Self> {
        const NX0: usize = 10;
        let scale = 500.0_f32;
        let points = range * scale;
        if !points.is_finite() || points < (NX0 + 2) as f32 || points > 1.0e8 {
            return Err(GmxError::InvalidInput(format!("cannot make a pair table of {range} nm")));
        }
        let n = points as usize;
        // One more point than is filled: the last row stays zero, as upstream.
        let mut data = vec![0.0_f32; PAIR_TABLE_STRIDE * (n + 1)];
        let x: Vec<f64> = (0..n).map(|i| i as f64 / d(scale)).collect();
        // gmx_within_tol(reppow, 12.0, 10 * GMX_DOUBLE_EPS)
        let is_12 = (repulsion_power - 12.0).abs()
            <= 0.5 * (10.0 * f64::EPSILON) * (repulsion_power.abs() + 12.0);
        type Potential = fn(f64, f64, f64) -> (f64, f64);
        let kinds: [(f32, Potential); 3] = [
            (1.0, |r, _, _| (1.0 / r, 1.0 / (r * r))),
            ((1.0_f64 / 6.0) as f32, |r, _, _| {
                let r2 = r * r;
                let v = -(1.0 / (r2 * r2 * r2));
                (v, 6.0 * v / r)
            }),
            ((1.0_f64 / 12.0) as f32, |r, r12, power| (r12, power * r12 / r)),
        ];
        for (k, (factor, form)) in kinds.into_iter().enumerate() {
            let mut v = vec![0.0_f64; n];
            let mut f = vec![0.0_f64; n];
            for i in NX0..n {
                let r = x[i];
                let r2 = r * r;
                let r6 = 1.0 / (r2 * r2 * r2);
                let r12 = if is_12 { r6 * r6 } else { r.powf(-repulsion_power) };
                (v[i], f[i]) = form(r, r12, repulsion_power);
            }
            // Continue the table linearly to zero.
            for i in (0..NX0).rev() {
                v[i] = v[i + 1] + f[i + 1] * (x[i + 1] - x[i]);
                f[i] = f[i + 1];
            }
            // copy2table
            let factor = d(factor);
            let mut h = 0.0;
            for i in 0..n {
                let (mut gg, mut hh) = (0.0, 0.0);
                if i < n - 1 {
                    h = x[i + 1] - x[i];
                    gg = 3.0 * (v[i + 1] - v[i]) + (f[i + 1] + 2.0 * f[i]) * h;
                    hh = -2.0 * (v[i + 1] - v[i]) - (f[i + 1] + f[i]) * h;
                }
                let ff = -f[i] * h;
                let at = i * PAIR_TABLE_STRIDE + 4 * k;
                for (q, value) in [v[i], ff, gg, hh].into_iter().enumerate() {
                    data[at + q] = (factor * value) as f32;
                }
            }
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(GmxError::InvalidInput(format!(
                "a repulsion power of {repulsion_power} does not fit a single-precision table"
            )));
        }
        Ok(Self { interaction_range: range, scale, data })
    }
}

/// Form of the soft-core interaction (`SoftcoreType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftcoreType {
    /// Beutler et al. 1994.
    Beutler,
    /// Gapsys et al. 2012.
    Gapsys,
}

/// Soft-core parameters (`interaction_const_t::SoftCoreParameters`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftCoreParameters {
    /// Soft-core strength for Van der Waals.
    pub alpha_vdw: f32,
    /// Soft-core strength for Coulomb.
    pub alpha_coulomb: f32,
    /// Power of λ in the soft-core term (1 or 2).
    pub lambda_power: i32,
    /// σ⁶ of pairs with C6 or C12 zero.
    pub sigma6_with_invalid_sigma: f32,
    /// Lower bound of σ⁶.
    pub sigma6_minimum: f32,
    /// Which soft-core function.
    pub softcore_type: SoftcoreType,
    /// Gapsys: scaling of the linearisation point, Van der Waals.
    pub gapsys_scale_linpoint_vdw: f32,
    /// Gapsys: scaling of the linearisation point, Coulomb.
    pub gapsys_scale_linpoint_coul: f32,
    /// Gapsys: σ⁶ of pairs with C6 or C12 zero.
    pub gapsys_sigma6_vdw: f32,
}

/// What a free-energy run adds: `fr.efep != No`.
#[derive(Debug, Clone, Copy)]
pub struct PairPerturbation<'a> {
    /// Charges in state B. Not read when `atom_is_perturbed` is empty.
    pub charge_b: &'a [f32],
    /// Which atoms have perturbed charge or type; empty when none has.
    pub atom_is_perturbed: &'a [bool],
    /// λ of the Coulomb component.
    pub lambda_coul: f32,
    /// λ of the Van der Waals component.
    pub lambda_vdw: f32,
    /// Soft-core parameters.
    pub soft_core: &'a SoftCoreParameters,
    /// Coulomb cut-off, bounds the Gapsys linearisation point.
    pub coulomb_cutoff: f32,
}

/// Constant input of the pair kernels.
#[derive(Debug, Clone, Copy)]
pub struct PairSettings<'a> {
    /// The table.
    pub table: &'a PairTable,
    /// 1/(4πε₀εᵣ) (`coulomb.epsfac`).
    pub epsfac: f32,
    /// Scaling of 1-4 electrostatics (`fudgeQQ`).
    pub fudge_qq: f32,
    /// Charges in state A.
    pub charge: &'a [f32],
    /// Energy group of each atom.
    pub energy_group: &'a [u16],
    /// Number of energy groups.
    pub num_energy_groups: usize,
    /// Free-energy settings, if the run has any.
    pub perturbation: Option<PairPerturbation<'a>>,
}

/// Where the pair kernels add their results. Energies are in single precision per energy
/// group pair, as upstream: use one per list and sum in `f64`.
#[derive(Debug, Clone, PartialEq)]
pub struct PairOutput {
    /// Coulomb energy per group pair, `num_energy_groups²` entries.
    pub coulomb: Vec<f32>,
    /// Van der Waals energy per group pair.
    pub vdw: Vec<f32>,
    /// dV/dλ of the Coulomb component.
    pub dvdl_coul: f32,
    /// dV/dλ of the Van der Waals component.
    pub dvdl_vdw: f32,
    /// Pairs beyond the table range, which were skipped.
    pub num_beyond_table: usize,
}

impl PairOutput {
    /// Zeroed output for `num_energy_groups` groups.
    #[must_use]
    pub fn new(num_energy_groups: usize) -> Self {
        let n = num_energy_groups * num_energy_groups;
        Self {
            coulomb: vec![0.0; n],
            vdw: vec![0.0; n],
            dvdl_coul: 0.0,
            dvdl_vdw: 0.0,
            num_beyond_table: 0,
        }
    }
}

/// Spline value and derivative of one table column at `ntab`.
#[inline]
fn spline(t: &[f32], at: usize, eps: f32, eps2: f32) -> (f32, f32, f32) {
    let (y, f) = (t[at], t[at + 1]);
    let geps = eps * t[at + 2];
    let heps2 = eps2 * t[at + 3];
    let fp = f + geps + heps2;
    (y + eps * fp, fp + geps, heps2)
}

/// `evaluate_single`: returns (force / r, Coulomb energy, Van der Waals energy).
fn evaluate_single(r2: f32, t: &PairTable, qq: f32, c6: f32, c12: f32) -> Option<(f32, f32, f32)> {
    let rinv = invsqrt(r2);
    let r = r2 * rinv;
    let rtab = r * t.scale;
    let (p, eps) = t.row(rtab)?;
    let eps2 = eps * eps;
    let col = |at: usize| {
        let (v, fg, h) = spline(p, at, eps, eps2);
        (v, (d(fg) + 2.0 * d(h)) as f32)
    };
    let (vve, ffe) = col(0);
    let (vvd, ffd) = col(4);
    let (vvr, ffr) = col(8);
    let velec = qq * vve;
    let vvdw = c6 * vvd + c12 * vvr;
    let fscal = -(qq * ffe + c6 * ffd + c12 * ffr) * t.scale * rinv;
    Some((fscal, velec, vvdw))
}

#[inline]
fn sixth_root_of_inverse(r: f32) -> f32 {
    invsqrt(r.cbrt())
}

#[inline]
fn sixthroot(x: f32) -> f32 {
    x.cbrt().sqrt()
}

/// `KernelSoftcoreType`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Softcore {
    None,
    Beutler,
    Gapsys,
}

/// λ factors shared by all pairs of a list; index 0 is state A, 1 is state B.
struct LambdaFactors {
    lfc: [f32; 2],
    lfv: [f32; 2],
    dlf: [f32; 2],
    lfac_coul: [f32; 2],
    lfac_vdw: [f32; 2],
    dlfac_coul: [f32; 2],
    dlfac_vdw: [f32; 2],
}

impl LambdaFactors {
    fn new(p: &PairPerturbation) -> Self {
        let one_sixth = 1.0_f32 / 6.0;
        let lfc = [(1.0 - d(p.lambda_coul)) as f32, p.lambda_coul];
        let lfv = [(1.0 - d(p.lambda_vdw)) as f32, p.lambda_vdw];
        let dlf = [-1.0_f32, 1.0];
        let power = p.soft_core.lambda_power;
        let fac = |l: f32| if power == 2 { (1.0 - l) * (1.0 - l) } else { 1.0 - l };
        let dfac = |i: usize, l: f32| {
            dlf[i] * power as f32 * one_sixth * if power == 2 { 1.0 - l } else { 1.0 }
        };
        Self {
            lfc,
            lfv,
            dlf,
            lfac_coul: lfc.map(fac),
            lfac_vdw: lfv.map(fac),
            dlfac_coul: [dfac(0, lfc[0]), dfac(1, lfc[1])],
            dlfac_vdw: [dfac(0, lfv[0]), dfac(1, lfv[1])],
        }
    }
}

/// `free_energy_evaluate_single`: returns (force / r, Coulomb and Van der Waals energies,
/// dV/dλ of both). `c6` and `c12` include the factors 6 and 12. `None` when a soft-core
/// distance falls beyond the table.
#[allow(clippy::too_many_arguments)]
fn free_energy_evaluate_single(
    kind: Softcore,
    r2: f32,
    r_coul_cutoff: f32,
    sc: &SoftCoreParameters,
    t: &PairTable,
    qq: [f32; 2],
    c6: [f32; 2],
    c12: [f32; 2],
    facel: f32,
    l: &LambdaFactors,
) -> Option<(f32, f32, f32, f32, f32)> {
    let half = 0.5_f32;
    let rpm2 = r2 * r2;
    let rp = rpm2 * r2;
    let r = r2.sqrt();

    // σ⁶ per state: `sigma_pow` for Beutler, `gapsysSigma6VdW` for Gapsys.
    let mut sigma6 = [0.0_f32; 2];
    for i in 0..2 {
        let valid = c6[i] > 0.0 && c12[i] > 0.0;
        sigma6[i] = match kind {
            Softcore::None => 0.0,
            Softcore::Beutler if valid => {
                let s = half * c12[i] / c6[i];
                if s < sc.sigma6_minimum { sc.sigma6_minimum } else { s }
            }
            Softcore::Beutler => sc.sigma6_with_invalid_sigma,
            Softcore::Gapsys if valid => half * c12[i] / c6[i],
            Softcore::Gapsys => sc.gapsys_sigma6_vdw,
        };
    }
    // Only soft-core when one end state has no repulsion.
    let both = c12[0] > 0.0 && c12[1] > 0.0;
    let on = |v: f32| if both { 0.0 } else { v };
    let alpha_vdw = on(sc.alpha_vdw);
    let alpha_coul = on(sc.alpha_coulomb);
    let scale_lin_vdw = on(sc.gapsys_scale_linpoint_vdw);
    let scale_lin_coul = on(sc.gapsys_scale_linpoint_coul);

    let mut fscal_elec = [0.0_f32; 2];
    let mut fscal_vdw = [0.0_f32; 2];
    let mut velec = [0.0_f32; 2];
    let mut vvdw = [0.0_f32; 2];
    let mut dvdl_elec = [0.0_f32; 2];
    let mut dvdl_vdw = [0.0_f32; 2];
    let lookup = |r: f32| t.row(r * t.scale).map(|(p, eps)| (p, eps, eps * eps));
    let column = |p: &[f32], at: usize, eps: f32, eps2: f32| {
        let (v, fg, h) = spline(p, at, eps, eps2);
        (v, fg + 2.0 * h)
    };

    for i in 0..2 {
        // Only spend time on A or B state if it is non-zero
        if !(qq[i] != 0.0 || c6[i] != 0.0 || c12[i] != 0.0) {
            continue;
        }
        // Coulomb
        let (rpinv, r_coul) = if kind == Softcore::Beutler {
            let rpinv = 1.0 / (alpha_coul * l.lfac_coul[i] * sigma6[i] + rp);
            (rpinv, sixth_root_of_inverse(rpinv))
        } else {
            (1.0 / rp, r)
        };
        let mut r_q = 0.0_f32;
        let mut scale_dvdl_r_coul = 1.0_f32;
        if kind == Softcore::Gapsys {
            if facel != 0.0 && l.lfc[i] < 1.0 {
                r_q = sixthroot(1.0 - l.lfc[i]) * (1.0 + (qq[i] / facel).abs());
                r_q *= scale_lin_coul;
            }
            if r_q > r_coul_cutoff {
                r_q = r_coul_cutoff;
                scale_dvdl_r_coul = 0.0;
            }
        }
        if kind == Softcore::Gapsys && r < r_q {
            let r_inv_q = 1.0 / r_q;
            let const_fac = qq[i] * r_inv_q;
            let lin_fac = const_fac * r * r_inv_q;
            let quadr_fac = lin_fac * r * r_inv_q;
            fscal_elec[i] = -2.0 * quadr_fac + 3.0 * lin_fac;
            fscal_elec[i] *= rpinv;
            velec[i] = quadr_fac - 3.0 * (lin_fac - const_fac);
            dvdl_elec[i] += scale_dvdl_r_coul
                * l.dlf[i]
                * half
                * (l.lfc[i] / (1.0 - l.lfc[i]))
                * (quadr_fac - 2.0 * lin_fac + const_fac);
        } else {
            let (p, eps, eps2) = lookup(r_coul)?;
            let (vv, ff) = column(p, 0, eps, eps2);
            velec[i] = qq[i] * vv;
            fscal_elec[i] = -qq[i] * ff * r_coul * rpinv * t.scale;
        }

        // Van der Waals
        let (rpinv, r_vdw) = if kind == Softcore::Beutler {
            let rpinv = 1.0 / (alpha_vdw * l.lfac_vdw[i] * sigma6[i] + rp);
            (rpinv, sixth_root_of_inverse(rpinv))
        } else {
            (1.0 / rp, r)
        };
        let mut r_lj = 0.0_f32;
        if kind == Softcore::Gapsys && l.lfv[i] < 1.0 {
            r_lj = sixthroot(26.0_f32 / 7.0 * sigma6[i] * (1.0 - l.lfv[i]));
            r_lj *= scale_lin_vdw;
        }
        if kind == Softcore::Gapsys && r < r_lj {
            let c6s = c6[i] / 6.0;
            let c12s = c12[i] / 12.0;
            let r_inv = 1.0 / r_lj;
            let mut inv6 = r_inv * r_inv * r_inv;
            inv6 *= inv6;
            let mut inv7 = inv6 * r_inv;
            let mut inv8 = inv7 * r_inv;
            let inv14 = c12s * inv7 * inv7 * r2;
            let inv13 = c12s * inv7 * inv6 * r;
            let inv12 = c12s * inv6 * inv6;
            inv8 *= c6s * r2;
            inv7 *= c6s * r;
            inv6 *= c6s;
            let quadr_fac = 156.0 * inv14 - 42.0 * inv8;
            let linear_fac = 168.0 * inv13 - 48.0 * inv7;
            let const_fac = 91.0 * inv12 - 28.0 * inv6;
            fscal_vdw[i] = -quadr_fac + linear_fac;
            fscal_vdw[i] *= rpinv;
            vvdw[i] = 0.5 * quadr_fac - linear_fac + const_fac;
            dvdl_vdw[i] += l.dlf[i]
                * 28.0
                * (l.lfv[i] / (1.0 - l.lfv[i]))
                * ((6.5 * inv14 - inv8) - (13.0 * inv13 - 2.0 * inv7) + (6.5 * inv12 - inv6));
        } else {
            let (p, eps, eps2) = lookup(r_vdw)?;
            let (vv, ff) = column(p, 4, eps, eps2);
            vvdw[i] = c6[i] * vv;
            fscal_vdw[i] = -c6[i] * ff;
            let (vv, ff) = column(p, 8, eps, eps2);
            vvdw[i] += c12[i] * vv;
            fscal_vdw[i] -= c12[i] * ff;
            fscal_vdw[i] *= r_vdw * rpinv * t.scale;
        }
    }

    // Assemble A and B states
    let mut velecsum = 0.0_f32;
    let mut vvdwsum = 0.0_f32;
    let mut dvdl_coul_sum = 0.0_f32;
    let mut dvdl_vdw_sum = 0.0_f32;
    let mut fscal = 0.0_f32;
    for i in 0..2 {
        velecsum += l.lfc[i] * velec[i];
        vvdwsum += l.lfv[i] * vvdw[i];
        fscal += (l.lfc[i] * fscal_elec[i] + l.lfv[i] * fscal_vdw[i]) * rpm2;
        if kind == Softcore::Gapsys {
            dvdl_coul_sum += dvdl_elec[i];
            dvdl_vdw_sum += dvdl_vdw[i];
        }
        dvdl_coul_sum += velec[i] * l.dlf[i];
        dvdl_vdw_sum += vvdw[i] * l.dlf[i];
        if kind == Softcore::Beutler {
            dvdl_coul_sum += l.lfc[i] * alpha_coul * l.dlfac_coul[i] * fscal_elec[i] * sigma6[i];
            dvdl_vdw_sum += l.lfv[i] * alpha_vdw * l.dlfac_vdw[i] * fscal_vdw[i] * sigma6[i];
        }
    }
    Some((fscal, velecsum, vvdwsum, dvdl_coul_sum, dvdl_vdw_sum))
}

/// Parameters of one pair: charge product and LJ constants of both states, and whether the
/// pair is perturbed.
struct PairParameters {
    qq: [f32; 2],
    c6: [f32; 2],
    c12: [f32; 2],
    perturbed: bool,
}

fn pair_parameters(
    ftype: InteractionFunction,
    p: &IParams,
    ai: usize,
    aj: usize,
    s: &PairSettings,
) -> GmxResult<PairParameters> {
    let plain = |qq: f32, c6: f32, c12: f32| PairParameters {
        qq: [qq, 0.0],
        c6: [c6 * 6.0, 0.0],
        c12: [c12 * 12.0, 0.0],
        perturbed: false,
    };
    match (ftype, *p) {
        (InteractionFunction::LennardJones14, IParams::Lj14 { c6_a, c12_a, c6_b, c12_b }) => {
            let mut out = plain(s.charge[ai] * s.charge[aj] * s.epsfac * s.fudge_qq, c6_a, c12_a);
            if let Some(fep) = &s.perturbation {
                let atoms = !fep.atom_is_perturbed.is_empty()
                    && (fep.atom_is_perturbed[ai] || fep.atom_is_perturbed[aj]);
                out.perturbed = atoms || c6_a != c6_b || c12_a != c12_b;
                let qb = if fep.atom_is_perturbed.is_empty() { s.charge } else { fep.charge_b };
                out.qq[1] =
                    if out.perturbed { qb[ai] * qb[aj] * s.epsfac * s.fudge_qq } else { 0.0 };
                out.c6[1] = c6_b * 6.0;
                out.c12[1] = c12_b * 12.0;
            }
            Ok(out)
        }
        (
            InteractionFunction::LennardJonesCoulomb14Q,
            IParams::LjCoulomb14 { fqq, qi, qj, c6, c12 },
        ) => Ok(plain(qi * qj * s.epsfac * fqq, c6, c12)),
        (
            InteractionFunction::LennardJonesCoulombNonBondedPairs,
            IParams::LjCoulombNonBonded { qi, qj, c6, c12 },
        ) => Ok(plain(qi * qj * s.epsfac, c6, c12)),
        _ => Err(bad_params(ftype.info().name)),
    }
}

fn check(
    ftype: InteractionFunction,
    iatoms: &[i32],
    iparams: &[IParams],
    x: &[RVec],
    f: &[RVec],
    s: &PairSettings,
) -> GmxResult<()> {
    let bad = |m: &str| Err(GmxError::InvalidInput(m.to_owned()));
    if !matches!(
        ftype,
        InteractionFunction::LennardJones14
            | InteractionFunction::LennardJonesCoulomb14Q
            | InteractionFunction::LennardJonesCoulombNonBondedPairs
    ) {
        return bad("not a listed pair interaction");
    }
    if !iatoms.len().is_multiple_of(3) {
        return bad("pair list is not a multiple of 3");
    }
    if f.len() < x.len() || s.charge.len() < x.len() {
        return bad("force or charge array shorter than coordinates");
    }
    if s.energy_group.len() < x.len()
        || s.energy_group.iter().any(|&g| usize::from(g) >= s.num_energy_groups)
    {
        return bad("energy groups do not fit the atoms");
    }
    if let Some(p) = &s.perturbation {
        let n = p.atom_is_perturbed.len();
        if n != 0 && (n < x.len() || p.charge_b.len() < x.len()) {
            return bad("perturbation arrays shorter than coordinates");
        }
    }
    for e in iatoms.chunks_exact(3) {
        if e[0] < 0 || e[0] as usize >= iparams.len() {
            return bad("interaction type out of range");
        }
        if e[1..].iter().any(|&a| a < 0 || a as usize >= x.len()) {
            return bad("atom index out of range");
        }
    }
    Ok(())
}

/// Tabulated pairs with energies, for all three pair types and for perturbed 1-4 pairs
/// (`do_pairs_general`). Shift forces are written with
/// [`Flavor::ForcesAndVirialAndEnergy`] only.
///
/// # Errors
/// `InvalidInput` for a list or arrays that do not fit, parameters of the wrong kind, or
/// (virial flavour) atoms too many images apart for a shift vector; `Range` for atoms at the
/// same point, for an undefined soft-core distance (λ outside [0, 1]) and for one more than
/// four times the table range. Upstream reads outside the table for these (F-39).
#[allow(clippy::too_many_arguments)]
pub fn pairs_general(
    ftype: InteractionFunction,
    iatoms: &[i32],
    iparams: &[IParams],
    x: &[RVec],
    f: &mut [RVec],
    fshift: &mut [RVec],
    pbc: Option<&Pbc>,
    s: &PairSettings,
    out: &mut PairOutput,
    flavor: Flavor,
) -> GmxResult<()> {
    check(ftype, iatoms, iparams, x, f, s)?;
    let ngroups = s.num_energy_groups.saturating_mul(s.num_energy_groups);
    if out.coulomb.len() < ngroups || out.vdw.len() < ngroups {
        return Err(GmxError::InvalidInput("energy group arrays too short".into()));
    }
    if flavor.virial() && fshift.len() < NUM_SHIFT_VECTORS {
        return Err(GmxError::InvalidInput("shift force array too short".into()));
    }
    let lf = s.perturbation.as_ref().map(LambdaFactors::new);
    let range2 = s.table.interaction_range * s.table.interaction_range;
    let beyond = || GmxError::Range("a listed pair falls outside its table".into());

    for e in iatoms.chunks_exact(3) {
        let (ai, aj) = (u(e[1]), u(e[2]));
        let (gi, gj) = (usize::from(s.energy_group[ai]), usize::from(s.energy_group[aj]));
        let gid = gi.min(gj) * s.num_energy_groups + gi.max(gj);
        let p = pair_parameters(ftype, &iparams[u(e[0])], ai, aj, s)?;
        let (dx, shift) = match pbc {
            Some(pbc) => {
                let (dx, i) = pbc.dx_aiuc(x[ai], x[aj]);
                match usize::try_from(i) {
                    Ok(i) if i < NUM_SHIFT_VECTORS => (dx, i),
                    _ if flavor.virial() => {
                        return Err(GmxError::InvalidInput(
                            "two atoms of a pair are too many periodic images apart".into(),
                        ));
                    }
                    _ => (dx, CENTRAL_SHIFT_INDEX),
                }
            }
            None => (sub(x[ai], x[aj]), CENTRAL_SHIFT_INDEX),
        };
        let r2 = dot(dx, dx);
        if r2 >= range2 {
            out.num_beyond_table += 1;
            continue;
        }
        let (fscal, velec, vvdw) = match (&s.perturbation, &lf) {
            (Some(fep), Some(lf)) if p.perturbed => {
                let sc = fep.soft_core;
                let kind = match sc.softcore_type {
                    SoftcoreType::Beutler if sc.alpha_coulomb == 0.0 && sc.alpha_vdw == 0.0 => {
                        Softcore::None
                    }
                    SoftcoreType::Beutler => Softcore::Beutler,
                    SoftcoreType::Gapsys
                        if sc.gapsys_scale_linpoint_coul == 0.0
                            && sc.gapsys_scale_linpoint_vdw == 0.0 =>
                    {
                        Softcore::None
                    }
                    SoftcoreType::Gapsys => Softcore::Gapsys,
                };
                let (fscal, ve, vv, dc, dv) = free_energy_evaluate_single(
                    kind,
                    r2,
                    fep.coulomb_cutoff,
                    sc,
                    s.table,
                    p.qq,
                    p.c6,
                    p.c12,
                    s.epsfac,
                    lf,
                )
                .ok_or_else(beyond)?;
                out.dvdl_coul += dc;
                out.dvdl_vdw += dv;
                (fscal, ve, vv)
            }
            _ => evaluate_single(r2, s.table, p.qq[0], p.c6[0], p.c12[0]).ok_or_else(beyond)?,
        };
        out.coulomb[gid] += velec;
        out.vdw[gid] += vvdw;
        for m in 0..3 {
            let fm = fscal * dx[m];
            f[ai][m] += fm;
            f[aj][m] -= fm;
            if flavor.virial() && shift != CENTRAL_SHIFT_INDEX {
                fshift[shift][m] += fm;
                fshift[CENTRAL_SHIFT_INDEX][m] -= fm;
            }
        }
    }
    Ok(())
}

/// Forces of unperturbed 1-4 pairs, plain LJ and Coulomb (`do_pairs_simple`, scalar).
///
/// Atoms at the same point give NaN forces, as upstream; [`pairs_general`] refuses them.
///
/// # Errors
/// `InvalidInput` for a list or arrays that do not fit or parameters of the wrong kind.
pub fn pairs_simple(
    iatoms: &[i32],
    iparams: &[IParams],
    x: &[RVec],
    f: &mut [RVec],
    pbc: Option<&Pbc>,
    s: &PairSettings,
) -> GmxResult<()> {
    check(InteractionFunction::LennardJones14, iatoms, iparams, x, f, s)?;
    let ef = s.epsfac * s.fudge_qq;
    for e in iatoms.chunks_exact(3) {
        let (ai, aj) = (u(e[1]), u(e[2]));
        let IParams::Lj14 { c6_a, c12_a, .. } = iparams[u(e[0])] else {
            return Err(bad_params("lj14"));
        };
        let qq = s.charge[ai] * s.charge[aj];
        let c6 = 6.0 * c6_a;
        let c12 = 12.0 * c12_a;
        let dr = pbc.map_or_else(|| sub(x[ai], x[aj]), |p| p.dx_aiuc(x[ai], x[aj]).0);
        let rsq = dot(dr, dr);
        let rinv = invsqrt(rsq);
        let rinv2 = rinv * rinv;
        let rinv6 = rinv2 * rinv2 * rinv2;
        let cfr = ef * qq * rinv;
        let fr = (c12 * rinv6 - c6) * rinv6 + cfr;
        let finvr = fr * rinv2;
        for m in 0..3 {
            let fm = finvr * dr[m];
            f[ai][m] += fm;
            f[aj][m] -= fm;
        }
    }
    Ok(())
}

/// All pairs of one list (`do_pairs`): the analytical kernel for unperturbed 1-4 pairs when
/// neither energy nor virial is asked for, the tabulated one otherwise.
///
/// `have_perturbed_interactions` says whether the list holds perturbed pairs
/// (sorted to its end). The scalar analytical kernel is used where upstream may use SIMD.
///
/// # Errors
/// As [`pairs_general`].
#[allow(clippy::too_many_arguments)]
pub fn calculate_pairs(
    ftype: InteractionFunction,
    iatoms: &[i32],
    iparams: &[IParams],
    x: &[RVec],
    f: &mut [RVec],
    fshift: &mut [RVec],
    pbc: Option<&Pbc>,
    s: &PairSettings,
    have_perturbed_interactions: bool,
    out: &mut PairOutput,
    flavor: Flavor,
) -> GmxResult<()> {
    if ftype == InteractionFunction::LennardJones14
        && !have_perturbed_interactions
        && !flavor.energy()
    {
        pairs_simple(iatoms, iparams, x, f, pbc, s)
    } else {
        pairs_general(ftype, iatoms, iparams, x, f, fshift, pbc, s, out, flavor)
    }
}
