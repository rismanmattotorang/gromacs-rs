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
// Ported from: src/gromacs/listed_forces/listed_forces.cpp @ ee69e670

//! The driver of the listed forces: runs over all interaction functions of a local
//! topology and collects forces, shift forces, energies and dV/dλ (`ListedForces`).
//!
//! One thread, scalar kernels. Forces are accumulated from zero in [`ListedOutput`]'s own
//! buffers, as upstream does before it adds them to the output of the step.
//!
//! Not ported: the selection of interaction groups for multiple time stepping.

use crate::distance_restraints::DistanceRestraints;
use crate::kernels::{Flavor, calculate_cmap, calculate_simple_bond, calculate_tabulated};
use crate::orientation_restraints::OrientationRestraints;
use crate::pairs::{
    PairOutput, PairPerturbation, PairSettings, PairTable, SoftCoreParameters, calculate_pairs,
};
use crate::posres::{RestraintFrame, flat_bottomed_position_restraints, position_restraints};
use crate::tab::BondedTables;
use InteractionFunction as F;
use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc};
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_topology::ifunc::{ALL_INTERACTION_FUNCTIONS, NUM_INTERACTION_FUNCTIONS};
use gmx_topology::{FfParams, InteractionFunction, LocalTopology, category};

/// Components of λ (`FreeEnergyPerturbationCouplingType`), in upstream order.
pub mod coupling {
    /// Number of components.
    pub const COUNT: usize = 7;
    /// The general component.
    pub const FEP: usize = 0;
    /// Masses.
    pub const MASS: usize = 1;
    /// Coulomb interactions.
    pub const COUL: usize = 2;
    /// Van der Waals interactions.
    pub const VDW: usize = 3;
    /// Bonded interactions.
    pub const BONDED: usize = 4;
    /// Restraints.
    pub const RESTRAINT: usize = 5;
    /// Temperature.
    pub const TEMPERATURE: usize = 6;
}

/// The part of the perturbed state that pairs need.
#[derive(Debug, Clone, Copy)]
pub struct ListedPerturbation<'a> {
    /// Charges in state B.
    pub charge_b: &'a [f32],
    /// Whether mass, charge or type of an atom is perturbed.
    pub atom_is_perturbed: &'a [bool],
    /// Soft-core parameters.
    pub soft_core: &'a SoftCoreParameters,
    /// Coulomb cut-off (nm).
    pub coulomb_cutoff: f32,
}

/// What stays the same between steps.
#[derive(Debug, Clone, Copy)]
pub struct ListedSetup<'a> {
    /// Force-field parameters.
    pub ffparams: &'a FfParams,
    /// Interactions with global atom indices.
    pub top: &'a LocalTopology,
    /// Charges, state A.
    pub charge: &'a [f32],
    /// Energy group of each atom.
    pub energy_group: &'a [u16],
    /// Number of energy groups.
    pub num_energy_groups: usize,
    /// Table of the pair interactions; needed when there are any.
    pub pair_table: Option<&'a PairTable>,
    /// Tables of the tabulated bonded interactions.
    pub tables: &'a BondedTables,
    /// Coulomb conversion factor divided by the relative permittivity.
    pub epsfac: f32,
    /// Set for free-energy runs.
    pub perturbation: Option<ListedPerturbation<'a>>,
    /// Distance restraints, prepared for the positions; needed when there are any.
    pub distance_restraints: Option<&'a DistanceRestraints>,
    /// Orientation restraints, prepared for the positions; needed when there are any.
    pub orientation_restraints: Option<&'a OrientationRestraints>,
    /// Functions that a graphics card computes ([`crate::gpu`]), which are left out.
    pub elsewhere: &'a [InteractionFunction],
}

/// Results of one evaluation (the listed part of `gmx_enerdata_t` and `ForceOutputs`).
///
/// Energies and dV/dλ have upstream's type and order of summation, that of a run with one
/// thread: each function type is summed in single precision, and so is dV/dλ over all of
/// them. That is what makes them comparable bit for bit; it is the exception to rule 4
/// that `docs/phase3-plan.md` grants. Sums over function types, ranks and steps are the
/// caller's and belong in `f64`.
#[derive(Debug, Clone, PartialEq)]
pub struct ListedOutput {
    /// Forces of the listed interactions, without those in `f_restraints`.
    pub f: Vec<RVec>,
    /// Shift forces of `f`.
    pub fshift: Vec<RVec>,
    /// With the virial flavour, the forces of the position restraints, whose virial is
    /// `restraint_virial` and not in the shift forces. Zero otherwise: they are in `f`.
    pub f_restraints: Vec<RVec>,
    /// Diagonal of the virial of the position restraints.
    pub restraint_virial: RVec,
    /// Energy of each interaction function (kJ/mol). Pairs are in the group energies.
    pub term: [f32; NUM_INTERACTION_FUNCTIONS],
    /// Coulomb energies of the 1-4 pairs per pair of energy groups.
    pub coulomb_14: Vec<f32>,
    /// Van der Waals energies of the 1-4 pairs.
    pub vdw_14: Vec<f32>,
    /// Coulomb energies of the listed non-bonded pairs.
    pub coulomb_nb: Vec<f32>,
    /// Van der Waals energies of the listed non-bonded pairs.
    pub vdw_nb: Vec<f32>,
    /// dV/dλ of the listed interactions per component of [`coupling`].
    pub dvdl: [f32; coupling::COUNT],
    /// dV/dλ of the position restraints. Upstream discards it unless the virial is
    /// computed in the same step.
    pub dvdl_position_restraints: f32,
    /// Pairs skipped because they are beyond the table.
    pub num_pairs_beyond_table: usize,
}

impl ListedOutput {
    /// Buffers for `num_atoms` atoms and `num_energy_groups` energy groups.
    #[must_use]
    pub fn new(num_atoms: usize, num_energy_groups: usize) -> Self {
        let groups = vec![0.0; num_energy_groups * num_energy_groups];
        Self {
            f: vec![[0.0; 3]; num_atoms],
            fshift: vec![[0.0; 3]; NUM_SHIFT_VECTORS],
            f_restraints: vec![[0.0; 3]; num_atoms],
            restraint_virial: [0.0; 3],
            term: [0.0; NUM_INTERACTION_FUNCTIONS],
            coulomb_14: groups.clone(),
            vdw_14: groups.clone(),
            coulomb_nb: groups.clone(),
            vdw_nb: groups,
            dvdl: [0.0; coupling::COUNT],
            dvdl_position_restraints: 0.0,
            num_pairs_beyond_table: 0,
        }
    }

    fn clear(&mut self) {
        self.f.fill([0.0; 3]);
        self.fshift.fill([0.0; 3]);
        self.f_restraints.fill([0.0; 3]);
        self.restraint_virial = [0.0; 3];
        self.term.fill(0.0);
        for v in [&mut self.coulomb_14, &mut self.vdw_14, &mut self.coulomb_nb, &mut self.vdw_nb] {
            v.fill(0.0);
        }
        self.dvdl.fill(0.0);
        self.dvdl_position_restraints = 0.0;
        self.num_pairs_beyond_table = 0;
    }
}

fn missing(what: &str) -> GmxError {
    GmxError::InvalidInput(format!("the {what} restraints are not prepared"))
}

/// Whether the driver's main loop handles `ftype` (`functionTypeIsBondedPotential`).
fn is_bonded_potential(ftype: InteractionFunction) -> bool {
    ftype.is(category::BONDED_FORCE)
        && !matches!(
            ftype,
            F::ConnectBonds | F::PositionRestraints | F::FlatBottomedPositionRestraints
        )
}

impl ListedSetup<'_> {
    /// Computes all listed interactions (`ListedForces::calculate`, without foreign λ).
    ///
    /// `pbc` is `None` when molecules are whole; `frame` is needed for position restraints
    /// only. `out` is cleared first.
    ///
    /// # Errors
    /// Those of the kernels, and `InvalidInput` when something an interaction needs is
    /// missing. `out` then holds a part of the interactions.
    pub fn calculate(
        &self,
        x: &[RVec],
        pbc: Option<&Pbc>,
        frame: Option<&RestraintFrame>,
        lambda: &[f32; coupling::COUNT],
        flavor: Flavor,
        out: &mut ListedOutput,
    ) -> GmxResult<()> {
        out.clear();
        self.restraints(x, frame, lambda[coupling::RESTRAINT], flavor, out)?;
        for ftype in ALL_INTERACTION_FUNCTIONS {
            let list = &self.top.il[ftype].iatoms;
            if !list.is_empty() && is_bonded_potential(ftype) && !self.elsewhere.contains(&ftype) {
                let perturbed = self.top.has_perturbed(ftype);
                self.one_function(ftype, list, perturbed, x, pbc, lambda, flavor, out)?;
            }
        }
        Ok(())
    }

    /// Energies and dV/dλ of the perturbed interactions only, at another λ
    /// (`calcListedLambda`); the position restraints are not included. The forces in
    /// `out` are a by-product.
    ///
    /// # Errors
    /// As [`Self::calculate`].
    pub fn calculate_perturbed(
        &self,
        x: &[RVec],
        pbc: Option<&Pbc>,
        lambda: &[f32; coupling::COUNT],
        out: &mut ListedOutput,
    ) -> GmxResult<()> {
        let Some(sorting) = &self.top.perturbed else {
            return Err(GmxError::InvalidInput(
                "the perturbed interactions are not sorted to the end".into(),
            ));
        };
        out.clear();
        for ftype in ALL_INTERACTION_FUNCTIONS.into_iter().filter(|&f| is_bonded_potential(f)) {
            let list = &self.top.il[ftype].iatoms;
            let list = list.get(sorting.num_nonperturbed[ftype.index()]..).ok_or_else(|| {
                GmxError::InvalidInput("the sorting does not belong to the interactions".into())
            })?;
            if !list.is_empty() {
                let flavor = Flavor::ForcesAndEnergy;
                self.one_function(ftype, list, true, x, pbc, lambda, flavor, out)?;
            }
        }
        Ok(())
    }

    /// Energy and dV/dλ of the position restraints at another λ (`posres_wrapper_lambda`).
    ///
    /// # Errors
    /// As [`Self::calculate`].
    pub fn position_restraints_at(
        &self,
        x: &[RVec],
        frame: &RestraintFrame,
        lambda: f32,
    ) -> GmxResult<(f32, f32)> {
        let (list, iparams) = (&self.top.il[F::PositionRestraints], &self.top.iparams_posres);
        let mut dvdl = 0.0;
        let energy = position_restraints(&list.iatoms, iparams, x, None, frame, lambda, &mut dvdl)?;
        Ok((energy, dvdl))
    }

    fn restraints(
        &self,
        x: &[RVec],
        frame: Option<&RestraintFrame>,
        lambda: f32,
        flavor: Flavor,
        out: &mut ListedOutput,
    ) -> GmxResult<()> {
        let posres = &self.top.il[F::PositionRestraints].iatoms;
        let fbposres = &self.top.il[F::FlatBottomedPositionRestraints].iatoms;
        if posres.is_empty() && fbposres.is_empty() {
            return Ok(());
        }
        let frame = frame.ok_or_else(|| {
            GmxError::InvalidInput("position restraints need the box they refer to".into())
        })?;
        let f = if flavor.virial() { &mut out.f_restraints } else { &mut out.f };
        let virial = &mut out.restraint_virial;
        if !posres.is_empty() {
            out.term[F::PositionRestraints.index()] += position_restraints(
                posres,
                &self.top.iparams_posres,
                x,
                Some((f, virial)),
                frame,
                lambda,
                &mut out.dvdl_position_restraints,
            )?;
        }
        if !fbposres.is_empty() {
            out.term[F::FlatBottomedPositionRestraints.index()] +=
                flat_bottomed_position_restraints(
                    fbposres,
                    &self.top.iparams_fbposres,
                    x,
                    f,
                    virial,
                    frame,
                )?;
        }
        Ok(())
    }

    /// `calcOneBond`.
    #[allow(clippy::too_many_arguments)]
    fn one_function(
        &self,
        ftype: InteractionFunction,
        iatoms: &[i32],
        perturbed: bool,
        x: &[RVec],
        pbc: Option<&Pbc>,
        lambda: &[f32; coupling::COUNT],
        flavor: Flavor,
        out: &mut ListedOutput,
    ) -> GmxResult<()> {
        let iparams = &self.ffparams.iparams;
        let c = if ftype.is_restraint() { coupling::RESTRAINT } else { coupling::BONDED };
        let (f, fshift, dvdl) = (&mut out.f, &mut out.fshift, &mut out.dvdl[c]);
        let v = match ftype {
            F::LennardJones14
            | F::LennardJonesCoulomb14Q
            | F::LennardJonesCoulombNonBondedPairs => {
                return self.pairs(ftype, iatoms, perturbed, x, pbc, lambda, flavor, out);
            }
            F::DistanceRestraints => {
                let restraints = self.distance_restraints.ok_or_else(|| missing("distance"))?;
                let (energy, violations) =
                    restraints.forces(self.top, iparams, x, f, fshift, pbc, flavor)?;
                out.term[F::DistanceRestraintViolations.index()] = violations;
                energy
            }
            F::OrientationRestraints => self
                .orientation_restraints
                .ok_or_else(|| missing("orientation"))?
                .forces(self.top, iparams, x, f, fshift, pbc, flavor)?,
            F::DihedralEnergyCorrectionMap => {
                let grids = &self.ffparams.cmap_grids;
                calculate_cmap(iatoms, iparams, grids, x, f, fshift, pbc, lambda[c], dvdl, flavor)?
            }
            F::TabulatedBonds
            | F::TabulatedBondsNoCoupling
            | F::TabulatedAngles
            | F::TabulatedDihedrals => calculate_tabulated(
                ftype,
                iatoms,
                iparams,
                self.tables,
                x,
                f,
                fshift,
                pbc,
                lambda[c],
                dvdl,
                flavor,
            )?,
            _ => calculate_simple_bond(
                ftype,
                iatoms,
                iparams,
                x,
                self.charge,
                f,
                fshift,
                pbc,
                lambda[c],
                dvdl,
                flavor,
            )?,
        };
        out.term[ftype.index()] += v;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn pairs(
        &self,
        ftype: InteractionFunction,
        iatoms: &[i32],
        perturbed: bool,
        x: &[RVec],
        pbc: Option<&Pbc>,
        lambda: &[f32; coupling::COUNT],
        flavor: Flavor,
        out: &mut ListedOutput,
    ) -> GmxResult<()> {
        let table = self.pair_table.ok_or_else(|| {
            GmxError::InvalidInput("the topology has pairs but there is no pair table".into())
        })?;
        let settings = PairSettings {
            table,
            epsfac: self.epsfac,
            fudge_qq: self.ffparams.fudge_qq,
            charge: self.charge,
            energy_group: self.energy_group,
            num_energy_groups: self.num_energy_groups,
            perturbation: self.perturbation.map(|p| PairPerturbation {
                charge_b: p.charge_b,
                atom_is_perturbed: p.atom_is_perturbed,
                lambda_coul: lambda[coupling::COUL],
                lambda_vdw: lambda[coupling::VDW],
                soft_core: p.soft_core,
                coulomb_cutoff: p.coulomb_cutoff,
            }),
        };
        let (coulomb, vdw) = if ftype == F::LennardJonesCoulombNonBondedPairs {
            (&mut out.coulomb_nb, &mut out.vdw_nb)
        } else {
            (&mut out.coulomb_14, &mut out.vdw_14)
        };
        let mut sums = PairOutput {
            coulomb: core::mem::take(coulomb),
            vdw: core::mem::take(vdw),
            dvdl_coul: out.dvdl[coupling::COUL],
            dvdl_vdw: out.dvdl[coupling::VDW],
            num_beyond_table: out.num_pairs_beyond_table,
        };
        let result = calculate_pairs(
            ftype,
            iatoms,
            &self.ffparams.iparams,
            x,
            &mut out.f,
            &mut out.fshift,
            pbc,
            &settings,
            perturbed,
            &mut sums,
            flavor,
        );
        *coulomb = sums.coulomb;
        *vdw = sums.vdw;
        out.dvdl[coupling::COUL] = sums.dvdl_coul;
        out.dvdl[coupling::VDW] = sums.dvdl_vdw;
        out.num_pairs_beyond_table = sums.num_beyond_table;
        result
    }
}
