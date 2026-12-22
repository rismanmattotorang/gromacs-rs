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
// Ported from: src/gromacs/listed_forces/orires.cpp @ ee69e670
// Ported from: src/gromacs/mdtypes/fcdata.h @ ee69e670
//! Orientation restraints from NMR: an order tensor is fitted to the measured values of an
//! experiment, and the forces turn the pairs of atoms so that they fit to it.
//!
//! [`OrientationRestraints::prepare`] turns the system onto a reference and fits the
//! tensors, then [`OrientationRestraints::forces`] computes the forces, and once per step
//! [`OrientationRestraints::update_history`] keeps the averages over time.
//!
//! Not ported: averages over several simulations.

use gmx_core::eigen::{invert_symmetric, jacobi};
use gmx_core::fit::fit_rotation;
use gmx_core::math::{dot, norm2, scale, sub};
use gmx_core::pbc::Pbc;
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_topology::mtop::AtomGroupType;
use gmx_topology::{IParams, InteractionFunction as F, LocalTopology, Mtop};

use crate::Flavor;
use crate::kernels::{Ctx, bad_params, d, invsqrt, u, with_list};

/// The independent elements of a symmetric matrix without trace: xx, xy, xz, yy and yz.
type Tensor = [f32; 5];

/// How orientation restraints act, from the parameters of a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrientationRestraintSettings {
    /// Force constant, which the factor of each restraint scales. With 0 there are no
    /// forces, but still tensors.
    pub force_constant: f32,
    /// Time over which orientations are averaged (ps), or 0.
    pub tau: f32,
    /// Time step (ps).
    pub delta_t: f64,
}

/// Averages over time (`history_t`).
#[derive(Debug, Clone, PartialEq)]
pub struct OrientationHistory {
    /// What is missing of the averages at the start of a run. It should go towards 0 with time,
    /// but stays 1: upstream means to store the new value, and only makes its reference point
    /// to it (F-124). The averages after a restart are thus scaled as if they were new.
    pub init_factor: f32,
    /// Averages of the tensors D of the restraints, five numbers each.
    pub tensors: Vec<f32>,
}

/// Number of values per experiment in [`OrientationRestraints::eigen_output`].
pub const NUM_EIGEN_VALUES: usize = 12;

/// The orientation restraints of a system (`t_oriresdata`).
#[derive(Debug, Clone, PartialEq)]
pub struct OrientationRestraints {
    force_constant: f32,
    /// The first of the interaction types, which are one per restraint.
    first_type: i32,
    /// Factor by which averages decay in a step, and 1 minus that.
    decay: [f32; 2],
    /// Atoms that are fitted, their masses and centred reference positions.
    fit_atoms: Vec<usize>,
    fit_masses: Vec<f32>,
    reference: Vec<RVec>,
    rotation: Matrix3,
    /// Order tensor of each experiment.
    order: Vec<Matrix3>,
    /// Tensor D of each restraint: now and averaged.
    now: Vec<Tensor>,
    averaged: Vec<Tensor>,
    /// Computed values of the restraints: now and averaged.
    orientations_now: Vec<f32>,
    orientations: Vec<f32>,
    init_factor: f32,
    /// The factor of the last step is used, and no longer the one of the history.
    is_updated: bool,
    history: Option<OrientationHistory>,
}

struct Params {
    experiment: usize,
    power: i32,
    c: f32,
    observed: f32,
    weight: f32,
}

fn bad(what: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(what.into())
}

fn params(iparams: &[IParams], type_: i32) -> GmxResult<Params> {
    match usize::try_from(type_).ok().and_then(|t| iparams.get(t)) {
        Some(&IParams::OrientationRestraint { ex, power, c, obs, kfac, .. }) => Ok(Params {
            experiment: usize::try_from(ex)
                .map_err(|_| bad("an orientation restraint of a negative experiment"))?,
            power,
            c,
            observed: obs,
            weight: kfac,
        }),
        _ => Err(bad_params("orires")),
    }
}

fn square(x: f32) -> f32 {
    x * x
}

fn turn(m: &Matrix3, v: RVec) -> RVec {
    m.map(|row| dot(row, v))
}

fn transposed(m: &Matrix3) -> Matrix3 {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

fn product(a: &Matrix3, b: &Matrix3) -> Matrix3 {
    let columns = transposed(b);
    a.map(|row| columns.map(|column| dot(row, column)))
}

/// Moves the centre of mass to the origin.
fn center(x: &mut [RVec], masses: &[f32]) {
    let (mut com, mut total) = ([0.0_f32; 3], 0.0_f64);
    for (x, &m) in x.iter().zip(masses) {
        (0..3).for_each(|d| com[d] += m * x[d]);
        total += d(m);
    }
    let com = scale((1.0 / total) as f32, com);
    x.iter_mut().for_each(|x| *x = sub(*x, com));
}

impl OrientationRestraints {
    /// The restraints of a system, if it has any (`t_oriresdata`). `x` are the positions at
    /// the start, the reference of the fit.
    ///
    /// # Errors
    /// `InvalidInput` for fewer than six restraints, periodic molecules, several copies of a
    /// molecule with restraints, and a topology that is not consistent.
    pub fn new(
        mtop: &Mtop,
        settings: OrientationRestraintSettings,
        periodic_molecules: bool,
        x: &[RVec],
    ) -> GmxResult<Option<Self>> {
        const NUM_FIT_PARAMETERS: usize = 5;
        let n = usize::try_from(mtop.ftype_count(F::OrientationRestraints)).unwrap_or(0);
        if n == 0 {
            return Ok(None);
        }
        if n <= NUM_FIT_PARAMETERS {
            return Err(bad(format!(
                "The system has {n} orientation restraints, but at least {} are required, since \
                 there are {NUM_FIT_PARAMETERS} fitting parameters.",
                NUM_FIT_PARAMETERS + 1
            )));
        }
        if periodic_molecules {
            return Err(bad(
                "Orientation restraints can not be applied when periodic molecules are present \
                 in the system",
            ));
        }
        let mut num_experiments = 0;
        let mut types: Option<(i32, i32)> = None;
        for (list, copies) in mtop.interaction_lists() {
            let list = &list[F::OrientationRestraints].iatoms;
            if copies > 1 && !list.is_empty() {
                return Err(bad(format!(
                    "Found {copies} copies of a molecule with orientation restrains while the \
                     current code only supports a single copy. If you want to ensemble average, \
                     run multiple copies of the system using the multi-sim feature of mdrun."
                )));
            }
            for entry in list.chunks(3) {
                let experiment = params(&mtop.ffparams.iparams, entry[0])?.experiment;
                num_experiments = num_experiments.max(experiment + 1);
                let (first, last) = types.unwrap_or((entry[0], entry[0]));
                types = Some((first.min(entry[0]), last.max(entry[0])));
            }
        }
        let (first_type, last) = types.unwrap_or_default();
        if usize::try_from(i64::from(last) - i64::from(first_type) + 1).ok() != Some(n) {
            return Err(bad(
                "All orientation restraint parameter entries in the topology should be \
                 consecutive",
            ));
        }
        if num_experiments > n {
            return Err(bad("an experiment without orientation restraints"));
        }

        let fits =
            |i: &usize| mtop.groups.group_of(AtomGroupType::OrientationRestraintsFit, *i) == 0;
        let atoms = mtop.atoms().enumerate().filter(|(i, _)| fits(i));
        let (fit_atoms, fit_masses): (Vec<usize>, Vec<f32>) =
            atoms.map(|(i, atom)| (i, atom.atom.m)).unzip();

        let averages = settings.tau != 0.0;
        let decay = if averages { (-settings.delta_t / d(settings.tau)).exp() as f32 } else { 0.0 };
        // GROMACS then restrains to orientations of zero, or reads outside of a list.
        if averages && !(settings.tau > 0.0 && decay > 0.0) {
            return Err(bad("orientations are averaged over a time that is not possible"));
        }
        let history =
            averages.then(|| OrientationHistory { init_factor: 1.0, tensors: vec![0.0; 5 * n] });
        let mut restraints = Self {
            force_constant: settings.force_constant,
            first_type,
            decay: [decay, (1.0 - d(decay)) as f32],
            fit_atoms,
            fit_masses,
            reference: Vec::new(),
            rotation: [[0.0; 3]; 3],
            order: vec![[[0.0; 3]; 3]; num_experiments],
            now: vec![[0.0; 5]; n],
            averaged: vec![[0.0; 5]; n],
            orientations_now: vec![0.0; n],
            orientations: vec![0.0; n],
            init_factor: 0.0,
            is_updated: false,
            history,
        };
        restraints.set_reference(x)?;
        Ok(Some(restraints))
    }

    /// The centred positions of the atoms to fit.
    fn fit_positions(&self, x: &[RVec]) -> GmxResult<Vec<RVec>> {
        let positions = self.fit_atoms.iter().map(|&i| x.get(i).copied());
        let positions: Option<Vec<RVec>> = positions.collect();
        let mut positions = positions.ok_or_else(|| bad("an atom to fit without position"))?;
        center(&mut positions, &self.fit_masses);
        Ok(positions)
    }

    /// Sets the reference of the fit.
    ///
    /// # Errors
    /// `InvalidInput` for too few positions.
    pub fn set_reference(&mut self, x: &[RVec]) -> GmxResult<()> {
        self.reference = self.fit_positions(x)?;
        Ok(())
    }

    /// The averages over time up to the last step, if there are any.
    #[must_use]
    pub fn history(&self) -> Option<&OrientationHistory> {
        self.history.as_ref()
    }

    /// Goes on with averages from a checkpoint.
    ///
    /// # Errors
    /// `InvalidInput` if there are none in this run, or of another number of restraints.
    pub fn set_history(&mut self, history: OrientationHistory) -> GmxResult<()> {
        if self.history.as_ref().is_none_or(|h| h.tensors.len() != history.tensors.len()) {
            return Err(bad("averages of other orientation restraints"));
        }
        self.history = Some(history);
        self.is_updated = false;
        Ok(())
    }

    /// The computed values of all restraints, averaged over time.
    #[must_use]
    pub fn orientations(&self) -> &[f32] {
        &self.orientations
    }

    /// The computed values of all restraints now, if there are averages over time.
    #[must_use]
    pub fn orientations_now(&self) -> Option<&[f32]> {
        self.history.is_some().then_some(&self.orientations_now)
    }

    /// Keeps the averages of the last [`Self::prepare`] (`updateHistory`).
    pub fn update_history(&mut self) {
        if let Some(history) = &mut self.history {
            self.is_updated = true;
            history.tensors.clear();
            history.tensors.extend(self.averaged.iter().flatten());
        }
    }

    fn restraint(&self, type_: i32) -> GmxResult<usize> {
        let i = usize::try_from(i64::from(type_) - i64::from(self.first_type)).ok();
        i.filter(|&i| i < self.now.len()).ok_or_else(|| bad("an unknown orientation restraint"))
    }

    /// Computes the orientations and the order tensors at positions `x`
    /// (`calc_orires_dev`). `whole` are the positions with whole molecules, for the fit.
    /// Returns the root of the weighted mean square deviation.
    ///
    /// # Errors
    /// `InvalidInput` for a topology other than that of [`Self::new`], and for positions
    /// that are not finite.
    pub fn prepare(
        &mut self,
        top: &LocalTopology,
        iparams: &[IParams],
        whole: &[RVec],
        x: &[RVec],
        pbc: Option<&Pbc>,
    ) -> GmxResult<f32> {
        const TWO_THIRDS: f32 = (2.0_f64 / 3.0) as f32;
        let list = &top.il[F::OrientationRestraints].iatoms;
        if list.len() != 3 * self.now.len() {
            return Err(bad("another number of orientation restraints"));
        }
        let [decay, rest] = self.decay;
        // Corrects for the averages that are missing at the start.
        let mut correction = 1.0_f32;
        if let Some(history) = &self.history {
            let last = if self.is_updated { self.init_factor } else { history.init_factor };
            self.init_factor = last * decay;
            correction = (1.0 / (1.0 - d(self.init_factor))) as f32;
        }

        let fitted = self.fit_positions(whole)?;
        self.rotation = fit_rotation(&self.fit_masses, &self.reference, &fitted)?;

        for entry in list.chunks_exact(3) {
            let p = params(iparams, entry[0])?;
            let i = self.restraint(entry[0])?;
            if p.experiment >= self.order.len() {
                return Err(bad("an unknown experiment"));
            }
            let (Some(a), Some(b)) = (x.get(u(entry[1])), x.get(u(entry[2]))) else {
                return Err(bad("an orientation restraint of an atom without position"));
            };
            let r = pbc.map_or_else(|| sub(*a, *b), |pbc| pbc.dx_aiuc(*a, *b).0);
            let r = turn(&self.rotation, r);
            let r2 = norm2(r);
            let inverse = invsqrt(r2);
            // This has the factor 3 of D.
            let mut factor = p.c * inverse * inverse * 3.0;
            for _ in 0..p.power {
                factor *= inverse;
            }
            self.now[i] = [
                factor * (2.0 * r[0] * r[0] + r[1] * r[1] - r2),
                factor * (2.0 * r[0] * r[1]),
                factor * (2.0 * r[0] * r[2]),
                factor * (2.0 * r[1] * r[1] + r[0] * r[0] - r2),
                factor * (2.0 * r[1] * r[2]),
            ];
        }

        // The equations for the tensors that fit best.
        let mut equations = vec![([[0.0_f32; 5]; 5], [0.0_f32; 5]); self.order.len()];
        for entry in list.chunks_exact(3) {
            let i = self.restraint(entry[0])?;
            self.averaged[i] = match &self.history {
                Some(history) => std::array::from_fn(|c| {
                    decay * history.tensors[5 * i + c] + rest * self.now[i][c]
                }),
                None => self.now[i],
            };
            let (p, t) = (params(iparams, entry[0])?, &self.averaged[i]);
            let (matrix, right) = &mut equations[p.experiment];
            for i in 0..5 {
                right[i] += t[i] * p.observed * p.weight;
                for j in 0..=i {
                    matrix[i][j] += t[i] * t[j] * p.weight;
                }
            }
        }
        for ((matrix, right), order) in equations.iter_mut().zip(&mut self.order) {
            for i in 0..5 {
                right[i] *= correction;
                matrix[i][i] *= square(correction);
                for j in 0..i {
                    matrix[i][j] *= square(correction);
                    matrix[j][i] = matrix[i][j];
                }
            }
            let (inverse, _) = invert_symmetric(matrix)?;
            let element = |row: usize| {
                (0..5).fold(0.0_f32, |sum, i| {
                    (d(sum) + 1.5 * d(inverse[row][i]) * d(right[i])) as f32
                })
            };
            let [xx, xy, xz, yy, yz]: Tensor = std::array::from_fn(element);
            *order = [[xx, xy, xz], [xy, yy, yz], [xz, yz, -xx - yy]];
        }

        let (mut deviation, mut weights) = (0.0_f32, 0.0_f32);
        for entry in list.chunks_exact(3) {
            let i = self.restraint(entry[0])?;
            let p = params(iparams, entry[0])?;
            let s = &self.order[p.experiment];
            let value = |t: &Tensor| {
                s[0][0] * t[0] + s[0][1] * t[1] + s[0][2] * t[2] + s[1][1] * t[3] + s[1][2] * t[4]
            };
            self.orientations[i] = TWO_THIRDS * correction * value(&self.averaged[i]);
            self.orientations_now[i] = TWO_THIRDS * value(&self.now[i]);
            deviation += p.weight * square(self.orientations[i] - p.observed);
            weights += p.weight;
        }
        // The tensors are turned to the system for the forces.
        let back = transposed(&self.rotation);
        for order in &mut self.order {
            *order = product(&product(&back, order), &self.rotation);
        }
        Ok((deviation / weights).sqrt())
    }

    /// Adds the forces at the positions of the last [`Self::prepare`] (`orires`) and returns
    /// the energy. With averages over time the energy does not belong to the forces.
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
    ) -> GmxResult<f32> {
        if self.force_constant == 0.0 {
            return Ok(0.0);
        }
        let list = &top.il[F::OrientationRestraints].iatoms;
        let (dvdl, kind) = (&mut 0.0, F::OrientationRestraints);
        with_list(kind, list, iparams, x, &[], f, fshift, pbc, 0.0, dvdl, flavor, |c| {
            self.restrain(c, list, iparams)
        })
    }

    fn restrain(&self, c: &mut Ctx, list: &[i32], iparams: &[IParams]) -> GmxResult<f32> {
        let mut constant = self.force_constant;
        if self.history.is_some() {
            constant = (d(constant) * (1.0 - d(self.init_factor))) as f32;
        }
        let mut energy = 0.0_f32;
        for entry in list.chunks_exact(3) {
            let i = self.restraint(entry[0])?;
            let p = params(iparams, entry[0])?;
            let order = self.order.get(p.experiment).ok_or_else(|| bad("an unknown experiment"))?;
            let (ai, aj) = (u(entry[1]), u(entry[2]));
            let (r, ki) = c.dx(ai, aj);
            let inverse = invsqrt(norm2(r));
            let inverse2 = inverse * inverse;
            let k = constant * p.weight;
            let mut deviation = self.orientations[i] - p.observed;
            energy = (d(energy) + 0.5 * d(k) * d(square(deviation))) as f32;
            if self.history.is_some() {
                // The force is the root of that of the averages times that of now.
                let now = self.orientations_now[i] - p.observed;
                let both = deviation * now;
                deviation = if both <= 0.0 {
                    0.0
                } else if now < 0.0 {
                    -both.sqrt()
                } else {
                    both.sqrt()
                };
            }
            let mut factor = k * p.c * inverse2;
            for _ in 0..p.power {
                factor *= inverse;
            }
            let sr = turn(order, r);
            let along = p.power.wrapping_add(2).wrapping_mul(2) as f32;
            let force = std::array::from_fn(|m| {
                -factor * deviation * (4.0 * sr[m] - along * inverse2 * dot(sr, r) * r[m])
            });
            c.spread_bond(1.0, force, ai, aj, ki);
        }
        Ok(energy)
    }

    /// The eigenvalues, by size, and eigenvectors of the order tensor of each experiment in
    /// the frame of the reference: [`NUM_EIGEN_VALUES`] numbers each
    /// (`diagonalize_orires_tensors`).
    ///
    /// # Errors
    /// `InvalidInput` when the tensors are not finite.
    pub fn eigen_output(&self) -> GmxResult<Vec<f32>> {
        let mut out = Vec::with_capacity(self.order.len() * NUM_EIGEN_VALUES);
        for order in &self.order {
            let turned = product(&self.rotation, order);
            let turned = product(&turned, &transposed(&self.rotation));
            let (values, vectors) = jacobi(turned.map(|row| row.map(f64::from)))?;
            let mut rank = [0, 1, 2];
            for i in 0..3 {
                for j in i + 1..3 {
                    if values[rank[j]] * values[rank[j]] > values[rank[i]] * values[rank[i]] {
                        rank.swap(i, j);
                    }
                }
            }
            out.extend(rank.map(|i| values[i] as f32));
            out.extend(rank.iter().flat_map(|&i| (0..3).map(move |j| vectors[j][i] as f32)));
        }
        Ok(out)
    }
}
