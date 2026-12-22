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
// Ported from: src/gromacs/mdtypes/enerdata.h, src/gromacs/mdlib/enerdata_utils.cpp @ ee69e670

//! Energies of one step: the terms, those between pairs of energy groups, and their
//! dependence on λ (`gmx_enerdata_t`).
//!
//! The order of a step: [`EnergyData::reset`]; the forces add to the terms, the pairs, the
//! derivatives and, for foreign λ, to [`ForeignLambdaTerms`]; [`EnergyData::sum_potential`];
//! after the update, [`EnergyData::sum_kinetic_lambda`].

use gmx_core::{GmxError, GmxResult};
use gmx_io::tpr::{FepVals, NUM_FEP_COMPONENTS};
use gmx_topology::ifunc::{InteractionFunction, NUM_INTERACTION_FUNCTIONS};

/// Components of λ (`FreeEnergyPerturbationCouplingType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
#[repr(usize)]
pub enum LambdaComponent {
    Fep,
    Mass,
    Coulomb,
    VanDerWaals,
    Bonded,
    Restraint,
    Temperature,
}

/// Non-bonded energies between pairs of energy groups (`NonBondedEnergyTerms`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
#[repr(usize)]
pub enum PairEnergy {
    CoulombShortRange,
    LennardJonesShortRange,
    BuckinghamShortRange,
    Coulomb14,
    LennardJones14,
}

/// Number of [`PairEnergy`] terms.
pub const NUM_PAIR_ENERGIES: usize = 5;

impl PairEnergy {
    /// All of them, in the order of the energy file.
    pub const ALL: [Self; NUM_PAIR_ENERGIES] = [
        Self::CoulombShortRange,
        Self::LennardJonesShortRange,
        Self::BuckinghamShortRange,
        Self::Coulomb14,
        Self::LennardJones14,
    ];

    /// The name in the energy file.
    #[must_use]
    pub const fn name(self) -> &'static str {
        ["Coul-SR", "LJ-SR", "Buck-SR", "Coul-14", "LJ-14"][self as usize]
    }
}

/// Potential energy and dH/dλ at the current λ and at foreign ones
/// (`ForeignLambdaTerms`). Entry 0 is the current λ, entry `1 + i` the foreign λ `i`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ForeignLambdaTerms {
    energies: Vec<f64>,
    dhdl: Vec<[f64; NUM_FEP_COMPONENTS]>,
    finalized: bool,
}

/// dH/dλ along the path of λ points: components count where they change (`composeDhdl`).
fn compose_dhdl(
    i: usize,
    all_lambda: &[Vec<f64>; NUM_FEP_COMPONENTS],
    dhdl: &[f64; NUM_FEP_COMPONENTS],
) -> f64 {
    let is_last = i + 1 == all_lambda[0].len();
    let mut sum = 0.0;
    for (lambda, dhdl) in all_lambda.iter().zip(dhdl) {
        // Half for the change on either side, with its sign.
        let mut factor = 0.0;
        if i > 0 {
            let change = lambda[i] - lambda[i - 1];
            if change != 0.0 {
                factor += f64::copysign(if is_last { 1.0 } else { 0.5 }, change);
            }
        }
        if !is_last {
            let change = lambda[i + 1] - lambda[i];
            if change != 0.0 {
                factor += f64::copysign(if i == 0 { 1.0 } else { 0.5 }, change);
            }
        }
        sum += factor * dhdl;
    }
    sum
}

impl ForeignLambdaTerms {
    /// For `num_lambda` foreign λ.
    #[must_use]
    pub fn new(num_lambda: usize) -> Self {
        Self {
            energies: vec![0.0; 1 + num_lambda],
            dhdl: vec![[0.0; NUM_FEP_COMPONENTS]; 1 + num_lambda],
            finalized: false,
        }
    }

    /// Number of foreign λ.
    #[must_use]
    pub fn num_lambda(&self) -> usize {
        self.energies.len().saturating_sub(1)
    }

    /// H(λ_i) - H(λ).
    #[must_use]
    pub fn delta_h(&self, i: usize) -> f64 {
        self.energies[1 + i] - self.energies[0]
    }

    /// The energies that depend on λ: the current λ, then the foreign ones.
    #[must_use]
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// Adds a contribution that is not linear in λ to an entry (`accumulate`), before
    /// [`EnergyData::sum_potential`].
    pub fn accumulate(&mut self, entry: usize, energy: f64, dvdl: &[f32; NUM_FEP_COMPONENTS]) {
        self.energies[entry] += energy;
        for (sum, dvdl) in self.dhdl[entry].iter_mut().zip(dvdl) {
            *sum += f64::from(*dvdl);
        }
    }

    fn add_constant_dhdl(&mut self, component: usize, dhdl: f64) {
        self.dhdl.iter_mut().for_each(|sums| sums[component] += dhdl);
    }

    /// `finalizePotentialContributions`: adds the contributions that are linear in λ, once.
    fn finalize_potential(
        &mut self,
        dvdl_linear: &[f64; NUM_FEP_COMPONENTS],
        lambda: &[f32; NUM_FEP_COMPONENTS],
        fep: &FepVals,
    ) {
        if self.finalized {
            return;
        }
        for (component, dvdl) in dvdl_linear.iter().enumerate() {
            self.add_constant_dhdl(component, *dvdl);
        }
        for i in 0..self.num_lambda() {
            let mut energy = 0.0;
            for j in 0..NUM_FEP_COMPONENTS {
                let change = fep.all_lambda[j][i] - f64::from(lambda[j]);
                energy += change * dvdl_linear[j];
            }
            self.energies[1 + i] += energy;
        }
        self.finalized = true;
    }

    /// `finalizeKineticContributions`.
    fn finalize_kinetic(
        &mut self,
        dhdl_constraint: f32,
        dhdl_mass: f64,
        lambda: &[f32; NUM_FEP_COMPONENTS],
        fep: &FepVals,
    ) {
        let mass = LambdaComponent::Mass as usize;
        // The perturbed masses are added to dH/dλ twice, as upstream (finding F-70).
        self.add_constant_dhdl(mass, dhdl_mass);
        let mut add = |entry: usize, energy: f64, dhdl: f64| {
            self.energies[entry] += energy;
            self.dhdl[entry][mass] += dhdl;
        };
        let constraint = f64::from(dhdl_constraint);
        add(0, 0.0, constraint);
        add(0, 0.0, dhdl_mass);
        // Constraints are extrapolated: they cannot be evaluated at a foreign λ.
        let bonded = LambdaComponent::Bonded as usize;
        let component = if fep.separate_dvdl[bonded] { bonded } else { 0 };
        for i in 0..fep.all_lambda[0].len() {
            let change = fep.all_lambda[component][i] - f64::from(lambda[component]);
            add(1 + i, change * constraint, constraint);
            let change = fep.all_lambda[mass][i] - f64::from(lambda[mass]);
            add(1 + i, change * dhdl_mass, dhdl_mass);
        }
    }

    /// Lists of H(λ_i) - H(λ) and of dH/dλ at λ_i along the path (`getTerms`).
    ///
    /// # Errors
    /// Before [`EnergyData::sum_potential`], and for parameters with another number of λ.
    pub fn terms(&self, fep: &FepVals) -> GmxResult<(Vec<f64>, Vec<f64>)> {
        if !self.finalized {
            return Err(GmxError::Internal("foreign lambda terms are not summed yet".into()));
        }
        if fep.all_lambda.iter().any(|l| l.len() != self.num_lambda()) {
            return Err(GmxError::InvalidInput("another number of lambda states".into()));
        }
        Ok((0..self.num_lambda())
            .map(|i| (self.delta_h(i), compose_dhdl(i, &fep.all_lambda, &self.dhdl[1 + i])))
            .unzip())
    }

    fn reset(&mut self) {
        self.energies.fill(0.0);
        self.dhdl.fill([0.0; NUM_FEP_COMPONENTS]);
        self.finalized = false;
    }
}

/// Energies of one step (`gmx_enerdata_t`).
#[derive(Debug, Clone, PartialEq)]
pub struct EnergyData {
    /// The value of each interaction function.
    pub term: [f32; NUM_INTERACTION_FUNCTIONS],
    /// For each [`PairEnergy`] the energies between groups `i` and `j`, for `i <= j` at
    /// `i * num_groups + j`; the rest is zero.
    pub group_pairs: [Vec<f32>; NUM_PAIR_ENERGIES],
    /// Number of energy groups.
    pub num_groups: usize,
    /// dV/dλ of what is linear in λ.
    pub dvdl_linear: [f64; NUM_FEP_COMPONENTS],
    /// dV/dλ of the rest.
    pub dvdl_nonlinear: [f64; NUM_FEP_COMPONENTS],
    /// Energies at foreign λ.
    pub foreign: ForeignLambdaTerms,
}

/// The term that has the derivative to a component of λ of its own.
fn dvdl_term(component: usize) -> InteractionFunction {
    use InteractionFunction as F;
    [
        F::DVremainingdLambda,
        F::DEkineticdLambda,
        F::DVCoulombdLambda,
        F::DVvanderWaalsdLambda,
        F::DVbondeddLambda,
        F::DVrestraintdLambda,
        F::DVremainingdLambda,
    ][component]
}

impl EnergyData {
    /// Zeros for `num_groups` energy groups and `num_lambda` foreign λ.
    #[must_use]
    pub fn new(num_groups: usize, num_lambda: usize) -> Self {
        Self {
            term: [0.0; NUM_INTERACTION_FUNCTIONS],
            group_pairs: std::array::from_fn(|_| vec![0.0; num_groups * num_groups]),
            num_groups,
            dvdl_linear: [0.0; NUM_FEP_COMPONENTS],
            dvdl_nonlinear: [0.0; NUM_FEP_COMPONENTS],
            foreign: ForeignLambdaTerms::new(num_lambda),
        }
    }

    /// Clears what the forces of a step add to (`reset_enerdata`): not the kinetic energy,
    /// the pressure and what follows from them.
    pub fn reset(&mut self) {
        use InteractionFunction as F;
        self.group_pairs.iter_mut().for_each(|e| e.fill(0.0));
        self.term[..=F::PotentialEnergy.index()].fill(0.0);
        self.term[F::PressureDispersionCorrection.index()] = 0.0;
        self.term[F::DVremainingdLambda.index()..=F::DVrestraintdLambda.index()].fill(0.0);
        self.foreign.reset();
        self.reset_dvdl();
    }

    /// `reset_dvdl_enerdata`.
    pub fn reset_dvdl(&mut self) {
        self.dvdl_linear = [0.0; NUM_FEP_COMPONENTS];
        self.dvdl_nonlinear = [0.0; NUM_FEP_COMPONENTS];
    }

    /// `sum_epot`: the terms that are sums over pairs of groups, and the potential energy.
    pub fn sum_groups(&mut self) {
        use InteractionFunction as F;
        for (pair, term) in [
            (PairEnergy::CoulombShortRange, F::CoulombShortRange),
            (PairEnergy::LennardJonesShortRange, F::LennardJonesShortRange),
            (PairEnergy::LennardJones14, F::LennardJones14),
            (PairEnergy::Coulomb14, F::Coulomb14),
            (PairEnergy::BuckinghamShortRange, F::BuckinghamShortRange),
        ] {
            self.term[term.index()] =
                self.group_pairs[pair as usize].iter().fold(0.0, |sum: f32, e| sum + e);
        }
        let not_energies =
            [F::DistanceRestraintViolations.index(), F::OrientationRestraintDeviations.index()];
        let terms = self.term[..F::PotentialEnergy.index()].iter().enumerate();
        self.term[F::PotentialEnergy.index()] =
            terms.filter(|(i, _)| !not_energies.contains(i)).fold(0.0, |sum: f32, (_, e)| sum + e);
    }

    /// `set_dhdl_output`.
    fn set_dvdl(&mut self, component: usize, fep: &FepVals) {
        let dvdl = self.dvdl_linear[component] + self.dvdl_nonlinear[component];
        if fep.separate_dvdl[component] {
            self.term[dvdl_term(component).index()] = dvdl as f32;
        } else {
            let term = &mut self.term[InteractionFunction::DVremainingdLambda.index()];
            *term = (f64::from(*term) + dvdl) as f32;
        }
    }

    fn check_lambda(&self, fep: &FepVals) -> GmxResult<()> {
        if fep.all_lambda.iter().any(|l| l.len() != self.foreign.num_lambda()) {
            return Err(GmxError::InvalidInput(
                "the numbers of foreign lambda values contradict each other".into(),
            ));
        }
        Ok(())
    }

    /// Sums the potential energy, and with `fep` also dV/dλ but for that of the masses and
    /// the energies at foreign λ (`accumulatePotentialEnergies`).
    ///
    /// # Errors
    /// If `fep` has not as many λ as this was made for.
    pub fn sum_potential(
        &mut self,
        lambda: &[f32; NUM_FEP_COMPONENTS],
        fep: Option<&FepVals>,
    ) -> GmxResult<()> {
        if let Some(fep) = fep {
            self.check_lambda(fep)?;
        }
        self.sum_groups();
        if let Some(fep) = fep {
            self.term[InteractionFunction::DVremainingdLambda.index()] = 0.0;
            // The masses come with the kinetic energy.
            for i in (0..NUM_FEP_COMPONENTS).filter(|&i| i != LambdaComponent::Mass as usize) {
                self.set_dvdl(i, fep);
            }
            self.foreign.finalize_potential(&self.dvdl_linear, lambda, fep);
        }
        Ok(())
    }

    /// Adds what constraints and perturbed masses contribute to dH/dλ and to the energies at
    /// foreign λ (`accumulateKineticLambdaComponents`).
    ///
    /// # Errors
    /// If `fep` has not as many λ as this was made for.
    pub fn sum_kinetic_lambda(
        &mut self,
        lambda: &[f32; NUM_FEP_COMPONENTS],
        fep: &FepVals,
    ) -> GmxResult<()> {
        use InteractionFunction as F;
        self.check_lambda(fep)?;
        let constraint = self.term[F::DHdLambdaConstraint.index()];
        let bonded = fep.separate_dvdl[LambdaComponent::Bonded as usize];
        let to = if bonded { F::DVbondeddLambda } else { F::DVremainingdLambda };
        self.term[to.index()] += constraint;
        let mass = LambdaComponent::Mass as usize;
        self.set_dvdl(mass, fep);
        self.foreign.finalize_kinetic(constraint, self.dvdl_linear[mass], lambda, fep);
        // It is in the other terms now.
        self.term[F::DHdLambdaConstraint.index()] = 0.0;
        Ok(())
    }
}
