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
// Ported from: src/gromacs/gmxpreprocess/convparm.cpp @ ee69e670
//! Turning the interactions of the topology into those of a run: atom types with equal
//! parameters become one (`renumberTypes`), and equal parameters are stored once
//! (`convertInteractionsOfType`).

use std::collections::HashMap;

use gmx_core::units::DEG2RAD;
use gmx_core::{GmxError, GmxResult};
use gmx_topology::ifunc::{
    ALL_INTERACTION_FUNCTIONS, MAX_FORCE_PARAM, NR_CBTDIHS, NR_RBDIHS, category,
};
use gmx_topology::{
    FfParams, IParams, InteractionFunction, InteractionList, InteractionLists, Mtop,
};

use crate::force_field::CombinationRule;
use crate::types::{AtomTypes, Interaction, InteractionTable, Interactions, Molecule};
use crate::warnings::Warnings;

/// `efbposresNR`
const NUM_GEOMETRIES: i32 = 9;

fn bad_type() -> GmxError {
    GmxError::InvalidInput("An atom has a type that does not exist".into())
}

/// The types in use, found one after the other (`search_atomtypes`).
struct Used<'a> {
    types: &'a AtomTypes,
    parameters: &'a [Interaction],
    num_params: usize,
    list: Vec<usize>,
}

impl Used<'_> {
    fn find(&mut self, atom_type: usize) -> GmxResult<usize> {
        let all = self.types.all();
        let n = all.len();
        let number = all.get(atom_type).ok_or_else(bad_type)?.atomic_number;
        let row = |t: usize| self.parameters.get(n * t..n * (t + 1)).ok_or_else(bad_type);
        for (i, t) in self.list.iter().enumerate() {
            if *t == atom_type {
                return Ok(i);
            }
            let same = all[*t].atomic_number == number
                && row(*t)?
                    .iter()
                    .zip(row(atom_type)?)
                    .all(|(a, b)| a.params[..self.num_params] == b.params[..self.num_params]);
            if same {
                return Ok(i);
            }
        }
        self.list.push(atom_type);
        Ok(self.list.len() - 1)
    }

    fn renumber<T: TryFrom<usize> + TryInto<usize> + Copy>(
        &mut self,
        atom_type: &mut T,
    ) -> GmxResult<()> {
        let old = (*atom_type).try_into().map_err(|_| bad_type())?;
        *atom_type = T::try_from(self.find(old)?).map_err(|_| bad_type())?;
        Ok(())
    }
}

/// Leaves out the atom types that are not used, and makes one of those with the same
/// interactions and atomic number. Returns how many are left.
///
/// # Errors
/// An atom has a type that does not exist.
pub fn renumber_types(
    types: &mut AtomTypes,
    nonbonded: InteractionFunction,
    parameters: &mut Interactions,
    mtop: &mut Mtop,
    walls: &mut [i32; 2],
) -> GmxResult<usize> {
    let num_params = nonbonded.num_params();
    let mut used = Used { types, parameters: &parameters.list, num_params, list: Vec::new() };
    for atom in mtop.moltype.iter_mut().flat_map(|m| &mut m.atoms.atom) {
        used.renumber(&mut atom.type_)?;
        used.renumber(&mut atom.type_b)?;
    }
    for wall in walls.iter_mut().filter(|w| **w >= 0) {
        used.renumber(wall)?;
    }
    let list = used.list;
    let n = types.all().len();
    parameters.list = list
        .iter()
        .flat_map(|i| list.iter().map(move |j| (i, j)))
        .map(|(i, j)| parameters.list[n * i + j])
        .collect();
    types.keep(&list);
    Ok(list.len())
}

/// `round_check`
fn whole(
    r: f32,
    limit: i32,
    function: InteractionFunction,
    name: &str,
    w: &Warnings,
) -> GmxResult<i32> {
    let long_name = function.info().long_name;
    let i = r.round_ties_even() as i32;
    let rest = f64::from(r - i as f32);
    if !(-0.01..=0.01).contains(&rest) {
        return Err(w.end(format!(
            "A non-integer value ({r:.6}) was supplied for '{name}' in {long_name}"
        )));
    }
    if i < limit {
        return Err(w.end(format!(
            "Value of '{name}' in {long_name} is {i}, which is smaller than the minimum of \
             {limit}"
        )));
    }
    Ok(i)
}

/// How Van der Waals parameters are given.
#[derive(Clone, Copy)]
struct Form {
    rule: CombinationRule,
    /// Power of the repulsion.
    power: f64,
}

impl Form {
    /// `set_ljparams`
    fn lj(self, v: f32, w: f32) -> (f32, f32) {
        if matches!(self.rule, CombinationRule::Arithmetic | CombinationRule::GeometricSigmaEpsilon)
        {
            let (v, w) = (f64::from(v), f64::from(w));
            if v >= 0.0 {
                let cube = v * v * v;
                ((4.0 * w * (cube * cube)) as f32, (4.0 * w * v.powf(self.power)) as f32)
            } else {
                // A negative σ means no dispersion.
                (0.0, (4.0 * w * (-v).powf(self.power)) as f32)
            }
        } else {
            (v, w)
        }
    }

    /// The parameters of an interaction as they are stored, or `None` for an interaction that
    /// does nothing (`assign_param`).
    #[allow(clippy::too_many_lines)]
    fn assign(
        self,
        function: InteractionFunction,
        old: &[f32; MAX_FORCE_PARAM],
        w: &Warnings,
    ) -> GmxResult<Option<IParams>> {
        use InteractionFunction as F;
        let zero = |p: &f32| p.abs() < f32::MIN_POSITIVE;
        if old.iter().all(zero)
            && (function.is(category::ANGLE)
                || function.is_restraint()
                || matches!(
                    function,
                    F::ImproperDihedrals
                        | F::ProperDihedrals
                        | F::PeriodicImproperDihedrals
                        | F::RyckaertBellemansDihedrals
                        | F::FourierDihedrals
                ))
        {
            return Ok(None);
        }
        let d = f64::from;
        let cos = |angle: f32| (d(angle) * DEG2RAD).cos() as f32;
        let integer = |i: usize, limit, name| whole(old[i], limit, function, name, w);
        Ok(Some(match function {
            F::Gromos96Angles => {
                IParams::Harmonic { r_a: cos(old[0]), kr_a: old[1], r_b: cos(old[2]), kr_b: old[3] }
            }
            F::Gromos96Bonds => IParams::Harmonic {
                r_a: old[0] * old[0],
                kr_a: old[1],
                r_b: old[2] * old[2],
                kr_b: old[3],
            },
            F::FeneBonds => IParams::Fene { bm: old[0], kb: old[1] },
            F::RestraintBonds => IParams::Restraint {
                low_a: old[0],
                up1_a: old[1],
                up2_a: old[2],
                k_a: old[3],
                low_b: old[4],
                up1_b: old[5],
                up2_b: old[6],
                k_b: old[7],
            },
            F::TabulatedBonds
            | F::TabulatedBondsNoCoupling
            | F::TabulatedAngles
            | F::TabulatedDihedrals => IParams::Tabulated {
                table: integer(0, 0, "table index")?,
                k_a: old[1],
                k_b: old[3],
            },
            F::CrossBondBonds => IParams::CrossBondBond { r1e: old[0], r2e: old[1], krr: old[2] },
            F::CrossBondAngles => {
                IParams::CrossBondAngle { r1e: old[0], r2e: old[1], r3e: old[2], krt: old[3] }
            }
            F::UreyBradleyPotential => IParams::UreyBradley {
                theta_a: old[0],
                ktheta_a: old[1],
                r13_a: old[2],
                k_ub_a: old[3],
                theta_b: old[4],
                ktheta_b: old[5],
                r13_b: old[6],
                k_ub_b: old[7],
            },
            F::QuarticAngles => {
                IParams::QuarticAngle { theta: old[0], c: std::array::from_fn(|i| old[i + 1]) }
            }
            F::LinearAngles => {
                IParams::LinearAngle { a_a: old[0], klin_a: old[1], a_b: old[2], klin_b: old[3] }
            }
            F::Bonds
            | F::Angles
            | F::HarmonicPotential
            | F::ImproperDihedrals
            | F::RestrictedBendingPotential => {
                IParams::Harmonic { r_a: old[0], kr_a: old[1], r_b: old[2], kr_b: old[3] }
            }
            F::MorsePotential => IParams::Morse {
                b0_a: old[0],
                cb_a: old[1],
                beta_a: old[2],
                b0_b: old[3],
                cb_b: old[4],
                beta_b: old[5],
            },
            F::CubicBonds => IParams::Cubic { b0: old[0], kb: old[1], kcub: old[2] },
            F::Polarization => IParams::Polarize { alpha: old[0] },
            F::AnharmonicPolarization => {
                IParams::AnharmonicPolarize { alpha: old[0], drcut: old[1], khyp: old[2] }
            }
            F::WaterPolarization => IParams::WaterPolarize {
                al_x: old[0],
                al_y: old[1],
                al_z: old[2],
                r_oh: old[3],
                r_hh: old[4],
                r_od: old[5],
            },
            F::TholePolarization => IParams::Thole { a: old[0], alpha1: old[1], alpha2: old[2] },
            F::BuckinghamShortRange => IParams::Buckingham { a: old[0], b: old[1], c: old[2] },
            F::LennardJones14 => {
                let (c6_a, c12_a) = self.lj(old[0], old[1]);
                let (c6_b, c12_b) = self.lj(old[2], old[3]);
                IParams::Lj14 { c6_a, c12_a, c6_b, c12_b }
            }
            F::LennardJonesCoulomb14Q => {
                let (c6, c12) = self.lj(old[3], old[4]);
                IParams::LjCoulomb14 { fqq: old[0], qi: old[1], qj: old[2], c6, c12 }
            }
            F::LennardJonesCoulombNonBondedPairs => {
                let (c6, c12) = self.lj(old[2], old[3]);
                IParams::LjCoulombNonBonded { qi: old[0], qj: old[1], c6, c12 }
            }
            F::LennardJonesShortRange => {
                let (c6, c12) = self.lj(old[0], old[1]);
                IParams::Lj { c6, c12 }
            }
            F::ProperDihedrals
            | F::PeriodicImproperDihedrals
            | F::AngleRestraints
            | F::AngleZAxisRestraints => {
                if zero(&old[1]) && zero(&old[4]) {
                    return Ok(None);
                }
                IParams::ProperDihedral {
                    phi_a: old[0],
                    cp_a: old[1],
                    // Amber uses negative multiplicities.
                    mult: integer(2, -99, "multiplicity")?,
                    phi_b: old[3],
                    cp_b: old[4],
                }
            }
            F::RestrictedTorsionPotential => IParams::ProperDihedral {
                phi_a: old[0],
                cp_a: old[1],
                mult: 0,
                phi_b: old[2],
                cp_b: old[3],
            },
            F::PositionRestraints => IParams::PositionRestraint {
                fc_a: [old[0], old[1], old[2]],
                fc_b: [old[3], old[4], old[5]],
                pos0_a: [old[6], old[7], old[8]],
                pos0_b: [old[9], old[10], old[11]],
            },
            F::FlatBottomedPositionRestraints => {
                let geom = integer(0, 0, "geometry")?;
                if !(1..NUM_GEOMETRIES).contains(&geom) {
                    return Err(w.end(format!(
                        "Invalid geometry for flat-bottomed position restraint.\nExpected number \
                         between 1 and {}. Found {geom}\n",
                        NUM_GEOMETRIES - 1
                    )));
                }
                IParams::FlatBottomPositionRestraint {
                    pos0: [old[3], old[4], old[5]],
                    r: old[1],
                    k: old[2],
                    geom,
                }
            }
            F::DistanceRestraints => IParams::DistanceRestraint {
                label: integer(0, 0, "label")?,
                type_: integer(1, 1, "type'")?,
                low: old[2],
                up1: old[3],
                up2: old[4],
                kfac: old[5],
                npair: 0,
            },
            F::OrientationRestraints => IParams::OrientationRestraint {
                ex: integer(0, 1, "experiment")? - 1,
                label: integer(1, 1, "label")?,
                power: integer(2, 0, "power")?,
                c: old[3],
                obs: old[4],
                kfac: old[5],
            },
            F::DihedralRestraints => IParams::DihedralRestraint {
                phi_a: old[0],
                dphi_a: old[1],
                kfac_a: old[2],
                phi_b: old[3],
                dphi_b: old[4],
                kfac_b: old[5],
            },
            F::RyckaertBellemansDihedrals => IParams::RyckaertBellemans {
                rbc_a: std::array::from_fn(|i| old[i]),
                rbc_b: std::array::from_fn(|i| old[NR_RBDIHS + i]),
            },
            F::CombinedBendingTorsionPotential => IParams::CombinedBendingTorsion {
                cbtc_a: std::array::from_fn(|i| old[i]),
                cbtc_b: std::array::from_fn(|i| old[NR_CBTDIHS + i]),
            },
            F::FourierDihedrals => {
                // As the Ryckaert-Bellemans dihedral that is the same.
                let convert = |o: &[f32]| {
                    [
                        (d(o[1]) + 0.5 * d(o[0] + o[2])) as f32,
                        (0.5 * (3.0 * d(o[2]) - d(o[0]))) as f32,
                        (4.0 * d(o[3]) - d(o[1])) as f32,
                        (-2.0 * d(o[2])) as f32,
                        (-4.0 * d(o[3])) as f32,
                        0.0,
                    ]
                };
                IParams::RyckaertBellemans { rbc_a: convert(&old[..4]), rbc_b: convert(&old[4..]) }
            }
            F::Constraints | F::ConstraintsNoCoupling => {
                IParams::Constraint { d_a: old[0], d_b: old[1] }
            }
            F::Settle => IParams::Settle { doh: old[0], dhh: old[1] },
            F::VirtualSite1 => IParams::None,
            F::VirtualSite2
            | F::VirtualSite2FixedDistance
            | F::VirtualSite3
            | F::VirtualSite3FixedDistance
            | F::VirtualSite3FixedAngleDistance
            | F::VirtualSite3Outside
            | F::VirtualSite4FixedDistance
            | F::VirtualSite4FixedDistanceNormalization => {
                let (a, b) = if function == F::VirtualSite3FixedAngleDistance {
                    let (sin, cos) = (DEG2RAD * d(old[0])).sin_cos();
                    ((d(old[1]) * cos) as f32, (d(old[1]) * sin) as f32)
                } else {
                    (old[0], old[1])
                };
                IParams::VirtualSite { a, b, c: old[2], d: old[3], e: old[4], f: old[5] }
            }
            F::VirtualSiteN => {
                IParams::VirtualSiteN { n: integer(0, 1, "number of atoms")?, a: old[1] }
            }
            F::DihedralEnergyCorrectionMap => {
                IParams::Cmap { cmap_a: old[0] as i32, cmap_b: old[1] as i32 }
            }
            F::ConnectBonds
            | F::GeneralizedBorn12PolarizationUnused
            | F::GeneralizedBorn13PolarizationUnused
            | F::GeneralizedBorn14PolarizationUnused => IParams::None,
            other => {
                return Err(w.end(format!("unknown function type {}", other.index())));
            }
        }))
    }

    /// Adds the interactions of one function to a list, and their parameters unless they are
    /// among those added here before (`enter_function`).
    fn enter(
        self,
        interactions: &Interactions,
        function: InteractionFunction,
        params: &mut FfParams,
        list: &mut InteractionList,
        w: &Warnings,
    ) -> GmxResult<()> {
        // Each position restraint has parameters of its own. Distance restraints with the same
        // label follow each other, so only the last one can be equal.
        let append = matches!(
            function,
            InteractionFunction::PositionRestraints
                | InteractionFunction::FlatBottomedPositionRestraints
        );
        let mut known = HashMap::new();
        let mut last = None;
        if function == InteractionFunction::DistanceRestraints
            && params.functype.last() == Some(&function)
        {
            last = params.iparams.last().map(|p| (p.union_cells(), params.num_types() - 1));
        }
        for interaction in &interactions.list {
            let Some(new) = self.assign(function, &interaction.params, w)? else { continue };
            let cells = new.union_cells();
            let found = if append {
                None
            } else if function == InteractionFunction::DistanceRestraints {
                last.filter(|(c, _)| *c == cells).map(|(_, i)| i)
            } else {
                known.get(&cells).copied()
            };
            let number = found.unwrap_or_else(|| {
                params.iparams.push(new);
                params.functype.push(function);
                params.num_types() - 1
            });
            last = Some((cells, number));
            known.entry(cells).or_insert(number);
            if interaction.atoms().len() != function.num_atoms() {
                return Err(GmxError::Internal(format!(
                    "An interaction {} of {} atoms",
                    function.info().name,
                    interaction.atoms().len()
                )));
            }
            let number = i32::try_from(number)
                .map_err(|_| GmxError::InvalidInput("Too many parameters".into()))?;
            list.push(number, interaction.atoms());
        }
        Ok(())
    }
}

/// The interactions of the system with their parameters, except those with a function that a
/// run does not compute from lists.
///
/// `nonbonded` has the parameters of all pairs of the types that are in use.
///
/// # Errors
/// A parameter that has to be a whole number is not, or is too small; or there is an
/// interaction between molecules that cannot be.
#[allow(clippy::too_many_arguments)]
pub fn convert(
    num_types: usize,
    nonbonded: (InteractionFunction, &Interactions),
    molecules: &[Molecule],
    intermolecular: Option<&InteractionTable>,
    rule: CombinationRule,
    power: f64,
    fudge_qq: f32,
    mtop: &mut Mtop,
    w: &Warnings,
) -> GmxResult<()> {
    let params = &mut mtop.ffparams;
    params.atnr = i32::try_from(num_types).map_err(|_| bad_type())?;
    params.functype.clear();
    params.iparams.clear();
    params.reppow = power;
    // `enter_params` takes the power as a `real`.
    let form = Form { rule, power: f64::from(power as f32) };
    for interaction in &nonbonded.1.list {
        if let Some(new) = form.assign(nonbonded.0, &interaction.params, w)? {
            params.iparams.push(new);
            params.functype.push(nonbonded.0);
        }
    }
    for (kind, molecule) in mtop.moltype.iter_mut().zip(molecules) {
        for function in ALL_INTERACTION_FUNCTIONS {
            let list = &mut kind.ilist[function];
            *list = InteractionList::default();
            let converted = function
                .is(category::BONDED_FORCE | category::VIRTUAL_SITE | category::CONSTRAINT)
                && function != InteractionFunction::LennardJonesShortRange
                && function != InteractionFunction::BuckinghamShortRange;
            if converted {
                form.enter(&molecule.interactions[function], function, params, list, w)?;
            }
        }
    }
    mtop.intermolecular_ilist = None;
    if let Some(table) = intermolecular {
        let mut lists = InteractionLists::default();
        let mut any = false;
        for function in ALL_INTERACTION_FUNCTIONS {
            if table[function].list.is_empty() {
                continue;
            }
            if !function.is(category::BONDED_FORCE) {
                return Err(w.end(
                    "The intermolecular_interaction section may only contain bonded potentials",
                ));
            }
            if function.num_atoms() == 1 {
                return Err(w.end(
                    "Single atom interactions don't make sense in the intermolecular_interaction \
                     section, you can put them in the moleculetype section",
                ));
            }
            if function.is(category::CHEMICAL_BOND) {
                return Err(w.end(
                    "The intermolecular_interaction can not contain chemically bonding \
                     interactions",
                ));
            }
            form.enter(&table[function], function, params, &mut lists[function], w)?;
            any = true;
        }
        if any {
            mtop.intermolecular_ilist = Some(lists);
        }
    }
    params.fudge_qq = fudge_qq;
    Ok(())
}
