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
// Ported from: src/gromacs/listed_forces/disre.cpp @ ee69e670
// Ported from: src/gromacs/mdtypes/fcdata.h @ ee69e670
//! Distance restraints from NMR: the distance is an average over the pairs of atoms of a
//! restraint, and may be one over time.
//!
//! [`DistanceRestraints::prepare`] computes the averages, then
//! [`DistanceRestraints::forces`] the forces, and once per step
//! [`DistanceRestraints::update_history`] keeps the averages over time.
//!
//! Not ported: averages over several simulations (`GMX_DISRE_ENSEMBLE_SIZE`).

use gmx_core::pbc::Pbc;
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_topology::{IParams, InteractionFunction as F, LocalTopology, Mtop};

use crate::Flavor;
use crate::kernels::{Ctx, bad_params, d, invsqrt, u, with_list};

/// How distance restraints act, from the parameters of a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistanceRestraintSettings {
    /// Restraints of several copies of a molecule are one (`disre = ensemble`).
    pub ensemble: bool,
    /// The forces follow from the potential, instead of being equal for all pairs
    /// (`disre-weighting = conservative`).
    pub conservative: bool,
    /// The violation is the root of those of the averaged and the present distance
    /// (`disre-mixed`).
    pub mixed: bool,
    /// Force constant, which the factor of each restraint scales.
    pub force_constant: f32,
    /// Time over which distances are averaged (ps), or 0.
    pub tau: f32,
    /// Time step (ps).
    pub delta_t: f64,
}

/// Averages over time (`history_t`).
#[derive(Debug, Clone, PartialEq)]
pub struct DistanceHistory {
    /// What is missing of the averages at the start: 1 at first, then towards 0.
    pub init_factor: f32,
    /// Average of r⁻³ of each pair.
    pub rm3tav: Vec<f32>,
}

/// The distance restraints of a system (`t_disresdata`).
#[derive(Debug, Clone, PartialEq)]
pub struct DistanceRestraints {
    settings: DistanceRestraintSettings,
    /// The first of the interaction types, which are one per restraint.
    first_type: i32,
    /// Factor by which averages decay in a step, and 1 minus that.
    decay: [f32; 2],
    rt: Vec<f32>,
    rm3tav: Vec<f32>,
    /// Sums of r⁻⁶ over the pairs of each restraint: now and averaged.
    sum_now: Vec<f32>,
    sum_averaged: Vec<f32>,
    init_factor: f32,
    history: Option<DistanceHistory>,
}

fn bad(what: &str) -> GmxError {
    GmxError::InvalidInput(what.to_owned())
}

impl DistanceRestraints {
    /// The restraints of a system, if it has any (`init_disres`).
    ///
    /// # Errors
    /// `InvalidInput` for several copies of a molecule with restraints without ensemble
    /// averaging, and for a topology that is not consistent.
    pub fn new(mtop: &Mtop, settings: DistanceRestraintSettings) -> GmxResult<Option<Self>> {
        if mtop.ftype_count(F::DistanceRestraints) == 0 {
            return Ok(None);
        }
        let mut num_restraints = 0_i64;
        let mut num_pairs = 0_i64;
        let mut types: Option<(i32, i32)> = None;
        for (list, copies) in mtop.interaction_lists() {
            let list = &list[F::DistanceRestraints].iatoms;
            if copies > 1 && !list.is_empty() && !settings.ensemble {
                return Err(bad(
                    "NMR distance restraints with multiple copies of the same molecule are \
                     currently only supported with ensemble averaging. If you just want to \
                     restrain distances between atom pairs using a flat-bottomed potential, use \
                     a restraint potential (bonds type 10) instead.",
                ));
            }
            let mut pairs = 0;
            for entry in list.chunks(3) {
                let type_ = entry[0];
                let params = usize::try_from(type_).ok().and_then(|t| mtop.ffparams.iparams.get(t));
                let Some(IParams::DistanceRestraint { npair, .. }) = params else {
                    return Err(bad_params("disres"));
                };
                pairs += 1;
                if pairs == *npair {
                    num_restraints += if settings.ensemble { 1 } else { copies };
                    num_pairs += copies * i64::from(pairs);
                    pairs = 0;
                    let (first, last) = types.unwrap_or((type_, type_));
                    types = Some((first.min(type_), last.max(type_)));
                }
            }
            if pairs != 0 {
                return Err(bad("a distance restraint with another number of pairs"));
            }
        }
        let (first_type, last) = types.unwrap_or_default();
        if i64::from(last) - i64::from(first_type) + 1 != num_restraints {
            return Err(bad(
                "All distance restraint parameter entries in the topology should be consecutive",
            ));
        }
        let size = |n: i64| usize::try_from(n).map_err(|_| bad("too many distance restraints"));
        let (num_restraints, num_pairs) = (size(num_restraints)?, size(num_pairs)?);
        let averages = settings.tau != 0.0;
        let decay =
            if averages { (-(settings.delta_t / d(settings.tau))).exp() as f32 } else { 0.0 };
        Ok(Some(Self {
            settings: DistanceRestraintSettings { mixed: settings.mixed && averages, ..settings },
            first_type,
            decay: [decay, (1.0 - d(decay)) as f32],
            rt: vec![0.0; num_pairs],
            rm3tav: vec![0.0; num_pairs],
            sum_now: vec![0.0; num_restraints],
            sum_averaged: vec![0.0; num_restraints],
            init_factor: 0.0,
            history: averages
                .then(|| DistanceHistory { init_factor: 1.0, rm3tav: vec![0.0; num_pairs] }),
        }))
    }

    /// The present distances of all pairs, and the averages over time of their r⁻³, for the
    /// energy file.
    #[must_use]
    pub fn distances(&self) -> (&[f32], &[f32]) {
        (&self.rt, &self.rm3tav)
    }

    /// The averages over time up to the last step, if there are any.
    #[must_use]
    pub fn history(&self) -> Option<&DistanceHistory> {
        self.history.as_ref()
    }

    /// Goes on with averages from a checkpoint.
    ///
    /// # Errors
    /// `InvalidInput` if there are none in this run, or of another number of pairs.
    pub fn set_history(&mut self, history: DistanceHistory) -> GmxResult<()> {
        if self.history.as_ref().is_none_or(|h| h.rm3tav.len() != history.rm3tav.len()) {
            return Err(bad("averages of other distance restraints"));
        }
        self.history = Some(history);
        Ok(())
    }

    fn restraint(&self, type_: i32) -> GmxResult<usize> {
        let i = usize::try_from(i64::from(type_) - i64::from(self.first_type)).ok();
        i.filter(|&i| i < self.sum_now.len()).ok_or_else(|| bad("an unknown distance restraint"))
    }

    fn list<'a>(&self, top: &'a LocalTopology) -> GmxResult<&'a [i32]> {
        let list = &top.il[F::DistanceRestraints].iatoms;
        if list.len() == 3 * self.rt.len() {
            Ok(list)
        } else {
            Err(bad("another number of distance restraints"))
        }
    }

    /// The distances at positions `x`, and their averages (`calc_disres_R_6`).
    ///
    /// # Errors
    /// `InvalidInput` for a topology other than that of [`Self::new`].
    pub fn prepare(&mut self, top: &LocalTopology, x: &[RVec], pbc: Option<&Pbc>) -> GmxResult<()> {
        let [decay, rest] = self.decay;
        let list = self.list(top)?;
        // The forces and the averages set in smoothly.
        let (mut old, mut scale) = (0.0_f32, 0.0_f32);
        if let Some(history) = &self.history {
            self.init_factor = history.init_factor * decay;
            old = self.init_factor;
            scale = (1.0 / (1.0 - d(old))) as f32;
        }
        self.sum_now.fill(0.0);
        self.sum_averaged.fill(0.0);
        for (pair, entry) in list.chunks_exact(3).enumerate() {
            let restraint = self.restraint(entry[0])?;
            let r2 = {
                let (Some(a), Some(b)) = (x.get(u(entry[1])), x.get(u(entry[2]))) else {
                    return Err(bad("a distance restraint of an atom without position"));
                };
                let dx = pbc.map_or_else(|| gmx_core::math::sub(*a, *b), |p| p.dx_aiuc(*a, *b).0);
                gmx_core::math::dot(dx, dx)
            };
            let inverse = invsqrt(r2);
            let rm3 = inverse * inverse * inverse;
            self.rt[pair] = r2 * inverse;
            let averaged = self
                .history
                .as_ref()
                .map_or(rm3, |history| scale * ((decay - old) * history.rm3tav[pair] + rest * rm3));
            self.rm3tav[pair] = averaged;
            self.sum_now[restraint] += rm3 * rm3;
            self.sum_averaged[restraint] += averaged * averaged;
        }
        Ok(())
    }

    /// Keeps the averages of the last [`Self::prepare`] (`update_disres_history`).
    pub fn update_history(&mut self) {
        if let Some(history) = &mut self.history {
            history.init_factor = self.init_factor;
            history.rm3tav.clone_from(&self.rm3tav);
        }
    }

    /// Adds the forces at the positions of the last [`Self::prepare`] (`ta_disres`). Returns
    /// the energy and the sum of the violations (nm). With averages over time the energy
    /// does not belong to the forces.
    ///
    /// # Errors
    /// `InvalidInput` for a topology other than that of [`Self::new`], or pairs that are
    /// too many periodic images apart.
    #[allow(clippy::too_many_arguments)]
    pub fn forces(
        &self,
        top: &LocalTopology,
        iparams: &[IParams],
        x: &[RVec],
        f: &mut [RVec],
        fshift: &mut [RVec],
        pbc: Option<&Pbc>,
        flavor: Flavor,
    ) -> GmxResult<(f32, f32)> {
        let list = self.list(top)?;
        let mut violations = 0.0;
        let dvdl = &mut 0.0;
        let kind = F::DistanceRestraints;
        let energy =
            with_list(kind, list, iparams, x, &[], f, fshift, pbc, 0.0, dvdl, flavor, |c| {
                let energy;
                (energy, violations) = self.restrain(c, list, iparams)?;
                Ok(energy)
            })?;
        Ok((energy, violations))
    }

    fn restrain(&self, c: &mut Ctx, list: &[i32], iparams: &[IParams]) -> GmxResult<(f32, f32)> {
        const SEVEN_THIRDS: f32 = (7.0_f64 / 3.0) as f32;
        let inverse_sixth_root = |x: f32| invsqrt(x.cbrt());
        let settings = &self.settings;
        let mut constant = settings.force_constant;
        if self.history.is_some() {
            constant = (d(constant) * (1.0 - d(self.init_factor))) as f32;
        }
        let (mut violations, mut energy) = (0.0_f32, 0.0_f32);
        // As in GROMACS these keep their values from one restraint to the next (F-122).
        let (mut averaged_part, mut present_part) = (0.0_f32, 0.0_f32);
        for (pair, entry) in list.chunks_exact(3).enumerate() {
            let IParams::DistanceRestraint { low, up1, up2, kfac, type_, npair, .. } =
                iparams[u(entry[0])]
            else {
                return Err(bad_params("disres"));
            };
            let k = constant * kfac;
            let restraint = self.restraint(entry[0])?;
            let sum_averaged = self.sum_averaged[restraint];
            let sum_now = self.sum_now[restraint];
            let now = inverse_sixth_root(sum_now);
            // The second type never uses averages over time.
            let (conservative, mixed, averaged) = if type_ == 2 {
                (npair > 1, false, now)
            } else {
                let conservative = settings.conservative && npair > 1;
                (conservative, settings.mixed, inverse_sixth_root(sum_averaged))
            };
            let averaged_viol = if averaged > up1 {
                averaged - up1
            } else if averaged < low {
                averaged - low
            } else {
                continue;
            };

            // Each pair adds its part of the energy and of the violation.
            let part = 1.0 / npair as f32;
            let linear = up2 - up1;
            let e = if averaged_viol > linear {
                0.5 * d(k) * d(linear) * d(2.0 * averaged_viol + up1 - up2)
            } else {
                0.5 * d(k) * d(averaged_viol * averaged_viol)
            };
            energy = (d(energy) + e * d(part)) as f32;
            let (mut mixed_viol, mut present_viol) = (0.0, 0.0);
            let mut scale = if mixed {
                if now > up1 && averaged_viol > 0.0 {
                    present_viol = now - up1;
                } else if now < low && now <= up1 && averaged_viol < 0.0 {
                    present_viol = now - low;
                } else {
                    continue;
                }
                mixed_viol = (averaged_viol * present_viol).sqrt();
                violations += mixed_viol * part;
                -k * mixed_viol
            } else {
                violations += averaged_viol.abs() * part;
                -k * averaged_viol
            };

            let largest = -k * linear;
            if conservative {
                if k != 0.0 && -scale / k > linear {
                    scale = largest;
                }
                if mixed {
                    scale /= 2.0 * mixed_viol;
                    averaged_part = averaged_viol * averaged / sum_averaged;
                    present_part = present_viol * now / sum_now;
                } else {
                    scale *= averaged / sum_averaged;
                }
            } else {
                scale /= npair as f32;
                if k != 0.0 && -scale / k > linear {
                    scale = largest;
                }
            }

            let (ai, aj) = (u(entry[1]), u(entry[2]));
            let (dx, ki) = c.dx(ai, aj);
            let mut weight = invsqrt(gmx_core::math::dot(dx, dx));
            if conservative {
                let power = self.rm3tav[pair].powf(SEVEN_THIRDS);
                if settings.mixed {
                    let r = self.rt[pair];
                    let r3 = r * (r * r);
                    weight *= averaged_part * power + present_part / (r * (r3 * r3));
                } else {
                    weight *= power;
                }
            }
            c.spread_bond(scale * weight, dx, ai, aj, ki);
        }
        Ok((energy, violations))
    }
}
