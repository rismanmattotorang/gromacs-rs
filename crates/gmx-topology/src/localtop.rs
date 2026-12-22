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
// Ported from: src/gromacs/topology/mtop_util.cpp @ ee69e670
// Ported from: src/gromacs/topology/topsort.cpp @ ee69e670

//! The local topology of a single domain: the interactions and exclusions of all molecules
//! with global atom indices (`gmx_mtop_generate_local_top`).
//!
//! Differences from upstream:
//! * Position restraints are sorted by their own parameters. Upstream looks the
//!   restraint's *index* up in the general parameter table, which by then holds unrelated
//!   parameters or ends before that index (`docs/findings.md` F-32).
//! * Inconsistent input (indices outside their table, sums beyond `int`, an unsorted
//!   intermolecular exclusion group) is an error; upstream reads out of bounds, overflows
//!   or builds an invalid list.

use crate::idef::{IParams, InteractionLists};
use crate::ifunc::{
    ALL_INTERACTION_FUNCTIONS, InteractionFunction, NUM_INTERACTION_FUNCTIONS, category,
};
use crate::mtop::{ListOfLists, MolBlock, Mtop};
use InteractionFunction as F;
use gmx_core::{GmxError, GmxResult};

/// Interactions and exclusions of the whole system (`gmx_localtop_t`).
///
/// The force-field parameters stay in [`Mtop::ffparams`]; only the position restraints get
/// parameters of their own, one entry per restraint.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LocalTopology {
    /// Interaction lists with global atom indices. `ConstraintsNoCoupling` is merged into
    /// `Constraints` for molecule types that have any.
    pub il: InteractionLists,
    /// Parameters of the position restraints; their list holds indices into this table.
    pub iparams_posres: Vec<IParams>,
    /// The same for the flat-bottomed position restraints.
    pub iparams_fbposres: Vec<IParams>,
    /// For free-energy runs, the sorting of perturbed interactions.
    pub perturbed: Option<PerturbedSorting>,
    /// Exclusions of every atom.
    pub excls: ListOfLists,
}

/// Where the perturbed interactions start in each list (`numNonperturbedInteractions`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerturbedSorting {
    /// Per function type, the number of integers of the list that belong to unperturbed
    /// interactions; zero for functions that are no bonded force.
    pub num_nonperturbed: [usize; NUM_INTERACTION_FUNCTIONS],
    /// Whether any interaction is perturbed (`ilsort == ilsortFE_SORTED`).
    pub any: bool,
}

impl LocalTopology {
    /// Builds the local topology of `mtop` for one domain.
    ///
    /// With `free_energy_at_end`, the perturbed interactions of every list are moved
    /// behind the others, both parts keeping their order.
    ///
    /// # Errors
    /// `InvalidInput` for a topology that is not consistent in itself, for position
    /// restraints without reference coordinates, and for perturbed interactions of a kind
    /// that does not support perturbation.
    pub fn generate(mtop: &Mtop, free_energy_at_end: bool) -> GmxResult<Self> {
        let mut top = Self::default();
        top.copy_lists(mtop)?;
        if free_energy_at_end {
            top.sort_perturbed(mtop)?;
        }
        top.excls = global_exclusions(mtop)?;
        if !mtop.intermolecular_exclusion_group.is_empty() {
            exclude_within_group(&mut top.excls, &mtop.intermolecular_exclusion_group)?;
        }
        Ok(top)
    }

    /// Whether some interactions of `ftype` are perturbed and sorted to the end.
    #[must_use]
    pub fn has_perturbed(&self, ftype: InteractionFunction) -> bool {
        self.perturbed
            .as_ref()
            .is_some_and(|p| p.any && p.num_nonperturbed[ftype.index()] < self.il[ftype].len())
    }

    /// `copyIListsFromMtop` with merged constraints.
    fn copy_lists(&mut self, mtop: &Mtop) -> GmxResult<()> {
        let mut natoms = 0_i32;
        for molb in &mtop.molblock {
            let molt = moltype(mtop, molb)?;
            let per_mol = i32::try_from(molt.atoms.len()).map_err(|_| too_large())?;
            if molb.nmol < 0 {
                return Err(GmxError::InvalidInput(format!("{} molecules in a block", molb.nmol)));
            }
            let old_posres = self.il[F::PositionRestraints].len() / 2;
            let old_fbposres = self.il[F::FlatBottomedPositionRestraints].len() / 2;
            let merge = !molt.ilist[F::ConstraintsNoCoupling].is_empty();
            for ftype in ALL_INTERACTION_FUNCTIONS {
                let sources: &[InteractionFunction] = match ftype {
                    F::Constraints if merge => &[F::Constraints, F::ConstraintsNoCoupling],
                    F::ConstraintsNoCoupling => &[],
                    _ => &[ftype],
                };
                if sources.iter().all(|&s| molt.ilist[s].is_empty()) {
                    continue;
                }
                let dest = &mut self.il[ftype].iatoms;
                let mut offset = natoms;
                for _ in 0..molb.nmol {
                    for &s in sources {
                        append(dest, &molt.ilist[s].iatoms, ftype, offset, per_mol)?;
                    }
                    offset = offset.checked_add(per_mol).ok_or_else(too_large)?;
                }
            }
            self.set_position_restraints(mtop, molb, old_posres, natoms)?;
            self.set_flat_bottomed_restraints(mtop, molb, old_fbposres, natoms)?;
            natoms = molb
                .nmol
                .checked_mul(per_mol)
                .and_then(|n| natoms.checked_add(n))
                .ok_or_else(too_large)?;
        }
        if let Some(inter) = &mtop.intermolecular_ilist {
            for (ftype, list) in inter.iter() {
                // Their parameters need the reference positions of a molecule block;
                // upstream would leave an index that refers to nothing.
                let restraint =
                    matches!(ftype, F::PositionRestraints | F::FlatBottomedPositionRestraints);
                if restraint && !list.is_empty() {
                    return Err(GmxError::InvalidInput(
                        "position restraints among the intermolecular interactions".into(),
                    ));
                }
                append(&mut self.il[ftype].iatoms, &list.iatoms, ftype, 0, natoms)?;
            }
        }
        Ok(())
    }

    /// `set_posres_params`: per-restraint parameters with the reference positions.
    fn set_position_restraints(
        &mut self,
        mtop: &Mtop,
        molb: &MolBlock,
        first: usize,
        atom_offset: i32,
    ) -> GmxResult<()> {
        let list = &mut self.il[F::PositionRestraints].iatoms;
        for (i, entry) in list.chunks_exact_mut(2).enumerate().skip(first) {
            let IParams::PositionRestraint { fc_a, fc_b, .. } = parameters(mtop, entry[0])? else {
                return Err(wrong_kind("position restraint"));
            };
            let a = (entry[1] - atom_offset) as usize;
            let pos0_a = *molb.posres_xa.get(a).ok_or_else(missing_reference)?;
            let pos0_b = if molb.posres_xb.is_empty() {
                pos0_a
            } else {
                *molb.posres_xb.get(a).ok_or_else(missing_reference)?
            };
            self.iparams_posres.push(IParams::PositionRestraint { pos0_a, fc_a, pos0_b, fc_b });
            entry[0] = i32::try_from(i).map_err(|_| too_large())?;
        }
        Ok(())
    }

    /// `set_fbposres_params`; there is no B state.
    fn set_flat_bottomed_restraints(
        &mut self,
        mtop: &Mtop,
        molb: &MolBlock,
        first: usize,
        atom_offset: i32,
    ) -> GmxResult<()> {
        let list = &mut self.il[F::FlatBottomedPositionRestraints].iatoms;
        for (i, entry) in list.chunks_exact_mut(2).enumerate().skip(first) {
            let IParams::FlatBottomPositionRestraint { r, k, geom, .. } =
                parameters(mtop, entry[0])?
            else {
                return Err(wrong_kind("flat-bottomed position restraint"));
            };
            let a = (entry[1] - atom_offset) as usize;
            let pos0 = *molb.posres_xa.get(a).ok_or_else(missing_reference)?;
            self.iparams_fbposres.push(IParams::FlatBottomPositionRestraint { pos0, r, k, geom });
            entry[0] = i32::try_from(i).map_err(|_| too_large())?;
        }
        Ok(())
    }

    /// `sortFreeEnergyInteractionsAtEnd` and `gmx_sort_ilist_fe`.
    fn sort_perturbed(&mut self, mtop: &Mtop) -> GmxResult<()> {
        // Only the charges of molecule types with 1-4 pairs are looked at, as upstream.
        let mut perturbed_charge = Vec::new();
        for molb in &mtop.molblock {
            let molt = moltype(mtop, molb)?;
            let has_pairs = !molt.ilist[F::LennardJones14].is_empty();
            for _ in 0..molb.nmol {
                perturbed_charge.extend(molt.atoms.atom.iter().map(|a| has_pairs && a.q_b != a.q));
            }
        }
        let mut sorting =
            PerturbedSorting { num_nonperturbed: [0; NUM_INTERACTION_FUNCTIONS], any: false };
        for ftype in ALL_INTERACTION_FUNCTIONS {
            if !ftype.is(category::BONDED_FORCE) {
                continue;
            }
            let list = &mut self.il[ftype].iatoms;
            let mut end = Vec::new();
            let mut kept = Vec::with_capacity(list.len());
            for entry in list.chunks_exact(ftype.num_atoms() + 1) {
                let params = match ftype {
                    F::PositionRestraints => self.iparams_posres[entry[0] as usize],
                    F::FlatBottomedPositionRestraints => IParams::None,
                    _ => parameters(mtop, entry[0])?,
                };
                let charge = |a: i32| perturbed_charge.get(a as usize).copied().unwrap_or(false);
                if is_perturbed(ftype, &params)?
                    || (ftype == F::LennardJones14 && (charge(entry[1]) || charge(entry[2])))
                {
                    end.extend_from_slice(entry);
                } else {
                    kept.extend_from_slice(entry);
                }
            }
            sorting.any |= !end.is_empty();
            sorting.num_nonperturbed[ftype.index()] = kept.len();
            kept.append(&mut end);
            *list = kept;
        }
        self.perturbed = Some(sorting);
        Ok(())
    }
}

/// Whether the A and B parameters of a bonded interaction differ (`ip_pert`).
///
/// # Errors
/// `InvalidInput` when they differ for a restricted or combined bending-torsion potential,
/// which cannot be perturbed, or when the parameters are not of the function's kind.
pub fn is_perturbed(ftype: InteractionFunction, ip: &IParams) -> GmxResult<bool> {
    if ftype.info().num_params_b == 0 {
        return Ok(false);
    }
    let perturbed = match (ftype, *ip) {
        (
            F::Bonds
            | F::Gromos96Bonds
            | F::HarmonicPotential
            | F::Angles
            | F::Gromos96Angles
            | F::ImproperDihedrals
            | F::RestrictedBendingPotential,
            IParams::Harmonic { r_a, kr_a, r_b, kr_b },
        ) => r_a != r_b || kr_a != kr_b,
        (F::MorsePotential, IParams::Morse { b0_a, cb_a, beta_a, b0_b, cb_b, beta_b }) => {
            b0_a != b0_b || cb_a != cb_b || beta_a != beta_b
        }
        (
            F::RestraintBonds,
            IParams::Restraint { low_a, up1_a, up2_a, k_a, low_b, up1_b, up2_b, k_b },
        ) => low_a != low_b || up1_a != up1_b || up2_a != up2_b || k_a != k_b,
        (
            F::UreyBradleyPotential,
            IParams::UreyBradley {
                theta_a,
                ktheta_a,
                r13_a,
                k_ub_a,
                theta_b,
                ktheta_b,
                r13_b,
                k_ub_b,
            },
        ) => theta_a != theta_b || ktheta_a != ktheta_b || r13_a != r13_b || k_ub_a != k_ub_b,
        (F::LinearAngles, IParams::LinearAngle { klin_a, a_a, klin_b, a_b }) => {
            klin_a != klin_b || a_a != a_b
        }
        // The multiplicity has no B state.
        (
            F::ProperDihedrals
            | F::PeriodicImproperDihedrals
            | F::AngleRestraints
            | F::AngleZAxisRestraints
            | F::RestrictedTorsionPotential,
            IParams::ProperDihedral { phi_a, cp_a, phi_b, cp_b, .. },
        ) => phi_a != phi_b || cp_a != cp_b,
        (
            F::RyckaertBellemansDihedrals | F::FourierDihedrals,
            IParams::RyckaertBellemans { rbc_a, rbc_b },
        ) => rbc_a != rbc_b,
        (
            F::TabulatedBonds
            | F::TabulatedBondsNoCoupling
            | F::TabulatedAngles
            | F::TabulatedDihedrals,
            IParams::Tabulated { k_a, k_b, .. },
        ) => k_a != k_b,
        (F::PositionRestraints, IParams::PositionRestraint { pos0_a, fc_a, pos0_b, fc_b }) => {
            pos0_a != pos0_b || fc_a != fc_b
        }
        (
            F::DihedralRestraints,
            IParams::DihedralRestraint { phi_a, dphi_a, kfac_a, phi_b, dphi_b, kfac_b },
        ) => phi_a != phi_b || dphi_a != dphi_b || kfac_a != kfac_b,
        (F::LennardJones14, IParams::Lj14 { c6_a, c12_a, c6_b, c12_b }) => {
            c6_a != c6_b || c12_a != c12_b
        }
        (F::DihedralEnergyCorrectionMap, IParams::Cmap { cmap_a, cmap_b }) => cmap_a != cmap_b,
        (
            F::CombinedBendingTorsionPotential,
            IParams::CombinedBendingTorsion { cbtc_a, cbtc_b },
        ) => cbtc_a != cbtc_b,
        _ => {
            return Err(GmxError::InvalidInput(format!(
                "cannot tell whether {} is perturbed: parameters of another kind",
                ftype.info().long_name
            )));
        }
    };
    if perturbed
        && matches!(
            ftype,
            F::RestrictedBendingPotential
                | F::RestrictedTorsionPotential
                | F::CombinedBendingTorsionPotential
        )
    {
        return Err(GmxError::InvalidInput(format!(
            "{} does not support being perturbed in free energy calculations",
            ftype.info().long_name
        )));
    }
    Ok(perturbed)
}

/// `ilistcat` for one copy; atoms must be in `0..num_atoms` before `offset` is added.
fn append(
    dest: &mut Vec<i32>,
    src: &[i32],
    ftype: InteractionFunction,
    offset: i32,
    num_atoms: i32,
) -> GmxResult<()> {
    let stride = ftype.num_atoms() + 1;
    if !src.len().is_multiple_of(stride) {
        return Err(GmxError::InvalidInput(format!(
            "the {} list ends inside an interaction",
            ftype.info().long_name
        )));
    }
    for entry in src.chunks_exact(stride) {
        dest.push(entry[0]);
        for &a in &entry[1..] {
            if !(0..num_atoms).contains(&a) {
                return Err(GmxError::InvalidInput(format!(
                    "a {} refers to atom {a} of {num_atoms}",
                    ftype.info().long_name
                )));
            }
            dest.push(offset.checked_add(a).ok_or_else(too_large)?);
        }
    }
    Ok(())
}

/// `globalExclusionLists`.
fn global_exclusions(mtop: &Mtop) -> GmxResult<ListOfLists> {
    let mut out = ListOfLists::default();
    let mut atom = 0_i32;
    for molb in &mtop.molblock {
        let molt = moltype(mtop, molb)?;
        let per_mol = i32::try_from(molt.atoms.len()).map_err(|_| too_large())?;
        let (ranges, elements) = (&molt.excls.ranges, &molt.excls.elements);
        let consistent = ranges.len() == molt.atoms.len() + 1
            && ranges[0] == 0
            && ranges.windows(2).all(|w| w[0] <= w[1])
            && ranges.last().is_some_and(|&n| usize::try_from(n) == Ok(elements.len()))
            && elements.iter().all(|e| (0..per_mol).contains(e));
        if !consistent {
            return Err(GmxError::InvalidInput(
                "the exclusions of a molecule type do not fit its atoms".into(),
            ));
        }
        for _ in 0..molb.nmol {
            // Checked before the elements are added, so that none can overflow.
            let end = atom.checked_add(per_mol).ok_or_else(too_large)?;
            let base = i32::try_from(out.elements.len()).map_err(|_| too_large())?;
            for &r in &ranges[1..] {
                out.ranges.push(base.checked_add(r).ok_or_else(too_large)?);
            }
            out.elements.extend(elements.iter().map(|&e| e + atom));
            atom = end;
        }
    }
    Ok(out)
}

/// `addMimicExclusions`: excludes all atoms of `group` from each other, which also sorts
/// every exclusion list and removes duplicates.
fn exclude_within_group(excls: &mut ListOfLists, group: &[i32]) -> GmxResult<()> {
    let n = excls.len();
    if !group.windows(2).all(|w| w[0] < w[1])
        || group.iter().any(|&a| usize::try_from(a).map_or(true, |a| a >= n))
    {
        return Err(GmxError::InvalidInput(
            "the intermolecular exclusion group is not an increasing list of atoms".into(),
        ));
    }
    let mut out = ListOfLists::default();
    let mut members = group.iter().copied().peekable();
    for i in 0..n {
        let mut list = excls.list(i).to_vec();
        if members.next_if(|&a| a as usize == i).is_some() {
            list.extend_from_slice(group);
        }
        list.sort_unstable();
        list.dedup();
        out.elements.extend_from_slice(&list);
        out.ranges.push(i32::try_from(out.elements.len()).map_err(|_| too_large())?);
    }
    *excls = out;
    Ok(())
}

fn moltype<'a>(mtop: &'a Mtop, molb: &MolBlock) -> GmxResult<&'a crate::mtop::MolType> {
    usize::try_from(molb.type_).ok().and_then(|t| mtop.moltype.get(t)).ok_or_else(|| {
        GmxError::InvalidInput(format!("molecule block refers to molecule type {}", molb.type_))
    })
}

fn parameters(mtop: &Mtop, index: i32) -> GmxResult<IParams> {
    usize::try_from(index)
        .ok()
        .and_then(|i| mtop.ffparams.iparams.get(i))
        .copied()
        .ok_or_else(|| GmxError::InvalidInput(format!("no interaction parameters {index}")))
}

fn too_large() -> GmxError {
    GmxError::InvalidInput("the topology does not fit 32-bit indices".into())
}

fn wrong_kind(what: &str) -> GmxError {
    GmxError::InvalidInput(format!("the parameters of a {what} are of another kind"))
}

fn missing_reference() -> GmxError {
    GmxError::InvalidInput("position restraint coordinates are missing".into())
}
