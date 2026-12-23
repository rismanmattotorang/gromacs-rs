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
// Ported from: src/gromacs/nbnxm/freeenergydispatch.cpp @ ee69e670
// Ported from: src/gromacs/mdtypes/interaction_const.cpp @ ee69e670
// Ported from: src/gromacs/listed_forces/listed_forces.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/exclusionchecker.cpp @ ee69e670

//! The part of the forces that needs the perturbed state B (`dispatchFreeEnergyKernel`, the
//! foreign λ of `ListedForces::calculate`).

use gmx_bonded::listed::{ListedOutput, ListedPerturbation, ListedSetup};
use gmx_bonded::posres::RestraintFrame;
use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc, PbcType};
use gmx_core::softcore::{SoftCoreParameters, SoftcoreType};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::tpr::{FepVals, InputRec};
use gmx_nbnxm::InteractionConstants;
use gmx_nbnxm::constants::{LjPmeCombination, VdwType, lj_pme_grid_parameters};
use gmx_nbnxm::kernel_ref::{KernelOutput, LjParameters, PairList};
use gmx_nbnxm::pairlist::{
    add_distant_exclusions, num_perturbed_exclusions, perturbed_list_radius, take_perturbed_pairs,
};
use gmx_nbnxm::perturbed::{
    NonbondedLambda, PerturbedAtoms, PerturbedKernel, PerturbedList, PerturbedOutput, PerturbedWork,
};
use gmx_topology::{InteractionFunction as F, ListOfLists, LocalTopology, Mtop};

use super::{ForceStep, add_group_energies, lj_grid};
use crate::energy::data::{EnergyData, LambdaComponent, PairEnergy};
use crate::lambda::Lambdas;
use crate::leapfrog::bad;

const COULOMB: usize = LambdaComponent::Coulomb as usize;
const VDW: usize = LambdaComponent::VanDerWaals as usize;
const RESTRAINT: usize = LambdaComponent::Restraint as usize;

fn power6(x: f32) -> f32 {
    let cube = x * (x * x);
    cube * cube
}

fn soft_core(fep: &FepVals) -> GmxResult<SoftCoreParameters> {
    if fep.sc_r_power != 6.0 {
        return Err(bad("the soft core needs sc-r-power 6"));
    }
    Ok(SoftCoreParameters {
        alpha_vdw: fep.sc_alpha,
        alpha_coulomb: if fep.sc_coul { fep.sc_alpha } else { 0.0 },
        lambda_power: fep.sc_power,
        sigma6_with_invalid_sigma: power6(fep.sc_sigma),
        sigma6_minimum: if fep.sc_coul { power6(fep.sc_sigma_min) } else { 0.0 },
        softcore_type: match fep.softcore_function {
            0 => SoftcoreType::Beutler,
            1 => SoftcoreType::Gapsys,
            other => return Err(bad(&format!("soft-core function {other}"))),
        },
        gapsys_scale_linpoint_vdw: fep.sc_gapsys_scale_linpoint_lj,
        gapsys_scale_linpoint_coul: fep.sc_gapsys_scale_linpoint_q,
        gapsys_sigma6_vdw: power6(fep.sc_gapsys_sigma_lj),
    })
}

/// State B of the atoms, and what goes with it.
#[derive(Debug, Clone)]
pub(super) struct Perturbation {
    pub(super) fep: FepVals,
    /// The number of foreign λ and their components.
    foreign: Vec<Lambdas>,
    pub(super) charge: Vec<f32>,
    atom_type: Vec<u32>,
    /// Mass, charge or type of the atom are perturbed.
    pub(super) is_perturbed: Vec<bool>,
    any_atom: bool,
    /// Some charge is perturbed (`nChargePerturbed`).
    pub(super) charges: bool,
    /// Some type is perturbed (`nTypePerturbed`).
    pub(super) types: bool,
    pub(super) charge_sum: f64,
    /// As `ForceCalculator::lj_grid`, in state B.
    pub(super) lj_grid: (Vec<f32>, Vec<f32>),
    soft_core: SoftCoreParameters,
    /// `6 C6` of the Lennard-Jones grid for each pair of types.
    grid_c6: Vec<f32>,
    coulomb_cutoff: f32,
    /// Excluded pairs that must all be in the pair list: the Ewald grids act on them.
    num_exclusions: Option<usize>,
    /// What a step with energies computes of dV/dλ and of the energies at other λ: all, or as
    /// upstream without `GMX_FORCE_DHDL` only what is not summed over threads.
    pub(super) derivatives: bool,
}

impl Perturbation {
    /// `None` when the run has no free-energy perturbation.
    pub(super) fn new(
        ir: &InputRec,
        mtop: &Mtop,
        top: &LocalTopology,
        constants: &InteractionConstants,
        lj_rule: LjPmeCombination,
        uses_ewald: bool,
    ) -> GmxResult<Option<Self>> {
        if ir.efep == 0 {
            return Ok(None);
        }
        let fep = ir.fepvals.clone();
        let num_foreign = usize::try_from(fep.n_lambda).unwrap_or(0);
        if fep.all_lambda.iter().any(|l| l.len() != num_foreign) {
            return Err(bad("the numbers of lambda states contradict each other"));
        }
        let foreign = (0..num_foreign)
            .map(|i| std::array::from_fn(|j| fep.all_lambda[j][i] as f32))
            .collect();
        let atoms = || mtop.atoms().map(|a| a.atom);
        let atom_type: Vec<u32> = atoms().map(|a| u32::from(a.type_b)).collect();
        let num_types = usize::try_from(mtop.ffparams.atnr).unwrap_or(0);
        if atom_type.iter().any(|&t| t as usize >= num_types) {
            return Err(bad("an atom type of state B without parameters"));
        }
        let is_perturbed: Vec<bool> =
            atoms().map(|a| a.m_b != a.m || a.q_b != a.q || a.type_b != a.type_).collect();
        let lj_pme = constants.vdw.type_ == VdwType::Pme;
        let iparams = &mtop.ffparams.iparams;
        let any_atom = is_perturbed.contains(&true);
        Ok(Some(Self {
            foreign,
            charge: atoms().map(|a| a.q_b).collect(),
            charges: atoms().any(|a| a.q_b != a.q),
            types: atoms().any(|a| a.type_b != a.type_),
            charge_sum: atoms().map(|a| f64::from(a.q_b)).sum(),
            lj_grid: if lj_pme { lj_grid(&atom_type, mtop)? } else { Default::default() },
            soft_core: soft_core(&fep)?,
            grid_c6: if lj_pme {
                lj_pme_grid_parameters(num_types, false, iparams, lj_rule)?
            } else {
                Vec::new()
            },
            coulomb_cutoff: constants.coulomb.cutoff,
            derivatives: true,
            num_exclusions: (any_atom && uses_ewald)
                .then(|| num_perturbed_exclusions(&is_perturbed, &top.excls)),
            any_atom,
            is_perturbed,
            atom_type,
            fep,
        }))
    }

    pub(super) fn num_foreign(&self) -> usize {
        self.foreign.len()
    }

    /// The current λ, and then the foreign ones.
    fn points(&self, lambda: &Lambdas) -> impl Iterator<Item = Lambdas> {
        // Without foreign λ nothing is computed at the current one either.
        let current = (!self.foreign.is_empty()).then_some(*lambda);
        current.into_iter().chain(self.foreign.iter().copied())
    }

    /// Takes the perturbed pairs out of a new pair list, made for `x` in the box `b` with a
    /// radius of `rlist`, and adds the excluded ones that are a bit farther apart.
    ///
    /// # Errors
    /// `InconsistentInput` when an excluded pair that the Ewald grid acts on is not in it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take_pairs(
        &self,
        list: &mut PairList,
        x: &[RVec],
        pbc: PbcType,
        b: &Matrix3,
        rlist: f32,
        exclusions: &ListOfLists,
        energy_group: &[u16],
        num_groups: usize,
    ) -> GmxResult<PerturbedList> {
        if !self.any_atom {
            return Ok(PerturbedList::default());
        }
        let perturbed = &self.is_perturbed;
        let mut taken = take_perturbed_pairs(list, perturbed, energy_group, num_groups)?;
        let radii = [rlist, perturbed_list_radius(x, pbc, b, rlist)];
        add_distant_exclusions(
            &mut taken,
            x,
            pbc,
            b,
            radii,
            perturbed,
            exclusions,
            energy_group,
            num_groups,
        )?;
        let missing = self.num_exclusions.map_or(0, |n| n.saturating_sub(taken.num_excluded()));
        if missing == 0 {
            return Ok(taken);
        }
        Err(GmxError::InconsistentInput(format!(
            "There are {missing} perturbed, excluded non-bonded pair interactions beyond the \
             pair-list cut-off, which is not supported. This can happen because the system is \
             unstable or because intra-molecular interactions at long distances are excluded. \
             If the latter is the case, you can try to increase nstlist or rlist to avoid this. \
             The error is likely triggered by the use of couple-intramol=no and the maximal \
             distance in the decoupled molecule exceeding rlist."
        )))
    }

    /// Adds the forces and energies of the perturbed pairs to `out` and what depends on λ to
    /// `energies`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn short_range(
        &self,
        list: &PerturbedList,
        constants: &InteractionConstants,
        lj: &LjParameters,
        x: &[RVec],
        charge: &[f32],
        atom_type: &[u32],
        shift_vectors: &[RVec; NUM_SHIFT_VECTORS],
        lambda: &Lambdas,
        step: ForceStep,
        out: &mut KernelOutput,
        energies: &mut EnergyData,
    ) -> GmxResult<()> {
        if list.j.is_empty() {
            return Ok(());
        }
        let kernel = PerturbedKernel::new(constants, &self.soft_core, lj, &self.grid_c6)?;
        let atoms = PerturbedAtoms {
            x,
            charge: [charge, &self.charge],
            atom_type: [atom_type, &self.atom_type],
        };
        let of_pairs = |l: &Lambdas| NonbondedLambda { coulomb: l[COULOMB], vdw: l[VDW] };
        let work = PerturbedWork {
            forces: true,
            shift_forces: step.virial,
            energy: step.energy || step.virial,
        };
        let num_energies = out.vdw.len();
        let mut sum = PerturbedOutput::new(x.len(), num_energies);
        kernel.run(list, &atoms, shift_vectors, of_pairs(lambda), work, &mut sum)?;
        super::add(&mut out.f, &sum.f);
        super::add(&mut out.fshift, &sum.fshift);
        for (to, from) in [(&mut out.coulomb, &sum.coulomb), (&mut out.vdw, &sum.vdw)] {
            to.iter_mut().zip(from).for_each(|(to, from)| *to += from);
        }
        if !step.energy || !self.derivatives {
            return Ok(());
        }
        let linear = !kernel.has_soft_core();
        let dvdl = if linear { &mut energies.dvdl_linear } else { &mut energies.dvdl_nonlinear };
        dvdl[COULOMB] += f64::from(sum.dvdl_coulomb);
        dvdl[VDW] += f64::from(sum.dvdl_vdw);
        if linear {
            // The energy at another λ follows from dV/dλ.
            return Ok(());
        }
        let only_energies = PerturbedWork { forces: false, shift_forces: false, energy: true };
        for (i, point) in self.points(lambda).enumerate() {
            let mut at = PerturbedOutput::new(0, num_energies);
            kernel.run(list, &atoms, shift_vectors, of_pairs(&point), only_energies, &mut at)?;
            let mut terms = EnergyData::new(energies.num_groups, 0);
            add_group_energies(&mut terms, PairEnergy::CoulombShortRange, &at.coulomb);
            add_group_energies(&mut terms, PairEnergy::LennardJonesShortRange, &at.vdw);
            let mut dvdl = Lambdas::default();
            (dvdl[COULOMB], dvdl[VDW]) = (at.dvdl_coulomb, at.dvdl_vdw);
            energies.foreign.accumulate(i, total(&mut terms), &dvdl);
        }
        Ok(())
    }

    /// The types of state B if any atom is perturbed.
    pub(super) fn types_b(&self) -> Option<&[u32]> {
        self.any_atom.then_some(&self.atom_type)
    }

    pub(super) fn listed(&self) -> ListedPerturbation<'_> {
        ListedPerturbation {
            charge_b: &self.charge,
            atom_is_perturbed: &self.is_perturbed,
            soft_core: &self.soft_core,
            coulomb_cutoff: self.coulomb_cutoff,
        }
    }

    /// The perturbed listed interactions at the current and the foreign λ.
    pub(super) fn listed_at_points(
        &self,
        setup: &ListedSetup<'_>,
        x: &[RVec],
        pbc: &Pbc,
        frame: &RestraintFrame<'_>,
        lambda: &Lambdas,
        energies: &mut EnergyData,
    ) -> GmxResult<()> {
        let restrained = !setup.top.il[F::PositionRestraints].iatoms.is_empty();
        let sorted = setup.top.perturbed.as_ref().is_some_and(|p| p.any);
        let mut at = ListedOutput::new(x.len(), setup.num_energy_groups);
        for (i, point) in self.points(lambda).enumerate() {
            if restrained {
                let (energy, slope) = setup.position_restraints_at(x, frame, point[RESTRAINT])?;
                let mut dvdl = Lambdas::default();
                dvdl[RESTRAINT] = slope;
                energies.foreign.accumulate(i, f64::from(energy), &dvdl);
            }
            if sorted {
                setup.calculate_perturbed(x, Some(pbc), &point, &mut at)?;
                let mut terms = EnergyData::new(setup.num_energy_groups, 0);
                super::add_listed_energies(&mut terms, &at);
                energies.foreign.accumulate(i, total(&mut terms), &at.dvdl);
            }
        }
        Ok(())
    }
}

/// The potential energy of what is in `terms`.
fn total(terms: &mut EnergyData) -> f64 {
    terms.sum_groups();
    f64::from(terms.term[F::PotentialEnergy.index()])
}
