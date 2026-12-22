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
// Ported from: src/gromacs/gmxpreprocess/pdb2top.cpp @ ee69e670

//! The topology of a chain.
//!
//! # Differences from GROMACS
//! * Of bonds between the same two atoms with different names of the same length, the first
//!   stays. In GROMACS that depends on the C++ library.
//! * A terminus that adds bonds to atoms after the last one is an error.

use gmx_core::GmxResult;
use gmx_core::math::{norm2, sub};
use gmx_io::index::ResidueTypes;
use gmx_topology::InteractionFunction as F;

use super::chains::{Settings, VirtualSites};
use super::database::{BondedKind, BondedLists, BuildingBlock, ForceField, PatchBlock, PatchKind};
use super::dialog::Dialog;
use super::generation::generate;
use super::invalid;
use super::model::{Missing, Model, RingEnds, has_type};
use super::special_bonds::FoundBond;
use super::terms::{Term, Terms, find_entry, write_atoms, write_exclusions, write_terms};
use super::vsites::{Site, make_sites, scale_hydrogens};
use crate::types::AtomTypes;

/// The bonds of the building blocks and those to atoms that termini add (`at2bonds`).
fn find_bonds(
    model: &Model,
    changes: &[PatchBlock],
    settings: &Settings,
    rings: &RingEnds,
    dialog: &mut Dialog,
) -> GmxResult<Vec<Term>> {
    let square = |v: f32| v * v;
    let (longest, shortest) = (square(settings.long_bond), square(settings.short_bond));
    let atoms = &model.atoms;
    let mut bonds = Vec::new();
    let mut i = 0;
    for (r, change) in changes.iter().enumerate() {
        if i >= atoms.len() {
            break;
        }
        for bond in &change.bonded[BondedKind::Bonds].list {
            let a = model.find(&bond.atoms[0], i, Missing::Fine, rings)?;
            let b = model.find(&bond.atoms[1], i, Missing::Fine, rings)?;
            let (Some(a), Some(b)) = (a, b) else { continue };
            let distance = norm2(sub(atoms[a].x, atoms[b].x));
            if distance > longest || distance < shortest {
                let what = if distance > longest { "Long" } else { "Short" };
                let distance = distance.sqrt();
                dialog.say(&format!("{what} Bond ({}-{} = {distance} nm)", a + 1, b + 1))?;
            }
            bonds.push(Term::named(&[a, b], &bond.params));
        }
        while atoms.get(i).is_some_and(|a| a.residue() == r) {
            for patch in &change.patches {
                if (patch.geometry == 0 && patch.kind() != PatchKind::Add)
                    || patch.anchor() != atoms[i].name
                {
                    continue;
                }
                let mut bond = |a: usize, b: usize| {
                    if b >= atoms.len() {
                        return Err(invalid(format!(
                            "An atom that should be bonded to atom {} is not there",
                            a + 1
                        )));
                    }
                    bonds.push(Term::new(&[a, b], &[]));
                    Ok(())
                };
                if patch.geometry == 9 {
                    // -COOH
                    bond(i, i + 1)?;
                    bond(i, i + 2)?;
                    bond(i + 2, i + 3)?;
                } else {
                    (0..patch.count).try_for_each(|k| bond(i, i + k + 1))?;
                }
            }
            i += 1;
        }
    }
    Ok(bonds)
}

/// Sorts bonds and removes double ones, except the one with the longest name
/// (`clean_bonds`).
fn clean_bonds(bonds: &mut Vec<Term>, dialog: &mut Dialog) -> GmxResult<()> {
    bonds.iter_mut().for_each(Term::sort_atoms);
    bonds.sort_by_key(|t| (t.atoms[0], t.atoms[1], std::cmp::Reverse(t.name.len())));
    let old = bonds.len();
    bonds.dedup_by(|b, a| a.atoms == b.atoms);
    dialog.say(&format!("Number of bonds was {old}, now {}", bonds.len()))
}

/// Sets what atoms without a mass are, and counts the atoms that are not there (`name2type`).
fn set_types(
    model: &mut Model,
    blocks: &[BuildingBlock],
    types: &ResidueTypes,
    dialog: &mut Dialog,
) -> GmxResult<usize> {
    let mut num_missing = 0;
    let mut start = 0;
    while let Some(first) = model.atoms.get(start) {
        let r = first.residue();
        let residue = &model.residues[r];
        let is_first = r == 0 && has_type(types, &residue.info.name, "Protein");
        let end = start + model.atoms[start..].iter().take_while(|a| a.residue() == r).count();
        let block = &blocks[r];
        for atom in &mut model.atoms[start..end] {
            let a = &mut atom.atom;
            if a.m == 0.0 {
                let entry = block.atoms[find_entry(block, &atom.name, is_first)?].1;
                a.type_ = u16::try_from(entry.type_).map_err(|_| invalid("Too many types"))?;
                a.q = entry.charge;
                a.m = entry.mass;
            }
            (a.type_b, a.q_b, a.m_b) = (a.type_, a.q, a.m);
        }
        for (name, _) in &block.atoms {
            if model.atoms[start..end].iter().any(|a| a.name.eq_ignore_ascii_case(name)) {
                continue;
            }
            num_missing += 1;
            dialog.say(&format!(
                "atom {name} is missing in residue {} {} in the pdb file",
                residue.info.name, residue.info.nr
            ))?;
            if name.starts_with(['H', 'h']) {
                dialog.say(&format!(
                    "You might need to add atom {name} to the hydrogen database of building \
                     block {} in the file {}.hdb (see the manual)",
                    residue.block_name(),
                    block.file
                ))?;
            }
        }
        start = end;
    }
    Ok(num_missing)
}

/// The correction maps of the building blocks (`gen_cmap`).
fn find_correction_maps(
    model: &Model,
    blocks: &[BuildingBlock],
    rings: &RingEnds,
) -> GmxResult<Vec<Term>> {
    let mut maps = Vec::new();
    let mut start = 0;
    for (r, block) in blocks.iter().enumerate() {
        'maps: for map in &block.bonded[BondedKind::Cmap].list {
            let mut atoms: Vec<usize> = Vec::new();
            for name in &map.atoms {
                let is_outside =
                    (name.contains('-') && r == 0) || (name.contains('+') && r + 1 == blocks.len());
                if rings.is_empty() && is_outside {
                    continue 'maps;
                }
                let found = model.find(name, start, Missing::Fine, rings)?;
                let Some(atom) = found else { continue 'maps };
                let chain = |i: usize| model.residues[model.atoms[i].residue()].chain.number;
                if atoms.first().is_some_and(|first| chain(*first) != chain(atom)) {
                    continue 'maps;
                }
                atoms.push(atom);
            }
            maps.push(Term::named(&atoms, &map.params));
        }
        start += model.atoms[start..].iter().take_while(|a| a.residue() <= r).count();
    }
    Ok(maps)
}

/// Shows the mass and the charge of atoms (`print_sums`).
pub(super) fn show_sums(models: &[Model], whose: &str, dialog: &mut Dialog) -> GmxResult<()> {
    let sum = |of: fn(&gmx_topology::atoms::Atom) -> f32| {
        models.iter().flat_map(|m| &m.atoms).fold(0.0, |s, a| s + f64::from(of(&a.atom)))
    };
    let (mass, charge) = (sum(|a| a.m), sum(|a| a.q));
    dialog.say(&format!("Total mass{whose} {mass:.3} a.m.u."))?;
    dialog.say(&format!("Total charge{whose} {charge:.3} e"))
}

/// What a topology is made from, besides the atoms.
pub(super) struct Ingredients<'a> {
    pub force_field: &'a ForceField,
    pub types: &'a AtomTypes,
    /// All building blocks.
    pub all_blocks: &'a [BuildingBlock],
    /// The kinds of residues in the library, without those of the force field.
    pub residue_types: &'a ResidueTypes,
    pub settings: &'a Settings,
    /// How much heavier hydrogens get.
    pub hydrogen_mass_factor: f32,
}

/// Makes the topology of a chain and writes it as a molecule type (`pdb2top`). `blocks` and
/// `changes` are those of its residues. Virtual sites can add atoms.
///
/// # Errors
/// `InvalidInput` if atoms are missing, unless the settings allow that.
#[allow(clippy::too_many_arguments)]
pub(super) fn make_topology(
    ingredients: &Ingredients,
    name: &str,
    restraints: &str,
    model: &mut Model,
    blocks: &[BuildingBlock],
    changes: &[PatchBlock],
    special_bonds: &[FoundBond],
    rings: &RingEnds,
    dialog: &mut Dialog,
) -> GmxResult<String> {
    let Ingredients { settings, types, residue_types, .. } = *ingredients;
    let factor = ingredients.hydrogen_mass_factor;
    let mut terms = Terms::default();
    let mut bonds = find_bonds(model, changes, settings, rings, dialog)?;
    let missing = if settings.can_miss {
        Missing::Allowed("special bond")
    } else {
        Missing::Wrong("special bond")
    };
    for bond in special_bonds {
        let a = model.find_in(&bond.atoms[0], bond.residues[0], missing)?;
        let b = model.find_in(&bond.atoms[1], bond.residues[1], missing)?;
        let (Some(a), Some(b)) = (a, b) else {
            return Err(invalid(format!(
                "Trying to make impossible special bond ({}-{})!",
                bond.atoms[0], bond.atoms[1]
            )));
        };
        bonds.push(Term::new(&[a, b], &[]));
    }
    let num_missing = set_types(model, blocks, residue_types, dialog)?;
    if num_missing > 0 {
        let text = format!("There were {num_missing} missing atoms in molecule {name}");
        if !settings.can_miss {
            return Err(invalid(format!(
                "{text}, if you want to use this incomplete topology anyhow, use the option \
                 -missing"
            )));
        }
        dialog.say(&text)?;
    }
    clean_bonds(&mut bonds, dialog)?;
    terms[F::Bonds] = bonds;

    let sites = if settings.virtual_sites == VirtualSites::None {
        vec![Site::default(); model.atoms.len()]
    } else {
        make_sites(
            model,
            &mut terms,
            ingredients.all_blocks,
            types,
            residue_types,
            ingredients.force_field,
            settings.virtual_sites == VirtualSites::Aromatics,
            factor,
            dialog,
        )?
    };
    let mut bonded: Vec<BondedLists> = changes.iter().map(|c| c.bonded.clone()).collect();
    let exclusions = generate(
        model,
        blocks,
        &mut bonded,
        &mut terms,
        rings,
        special_bonds,
        settings.can_miss,
        dialog,
    )?;
    if settings.correction_maps {
        terms[F::DihedralEnergyCorrectionMap] = find_correction_maps(model, blocks, rings)?;
    }
    if factor != 1.0 {
        let is_deuterium = settings.deuterium;
        scale_hydrogens(model, &terms[F::Bonds], &sites, factor, is_deuterium)?;
    }
    const SITES: [(&str, F); 7] = [
        ("virtual_sites2", F::VirtualSite2),
        ("virtual_sites3", F::VirtualSite3),
        ("virtual_sites3", F::VirtualSite3FixedDistance),
        ("virtual_sites3", F::VirtualSite3FixedAngleDistance),
        ("virtual_sites3", F::VirtualSite3Outside),
        ("virtual_sites4", F::VirtualSite4FixedDistance),
        ("virtual_sites4", F::VirtualSite4FixedDistanceNormalization),
    ];
    dialog.say(&format!(
        "There are {} dihedrals, {} impropers, {} angles, {} pairs, {} bonds, {} correction maps \
         and {} virtual sites",
        terms[F::ProperDihedrals].len(),
        terms[F::ImproperDihedrals].len(),
        terms[F::Angles].len(),
        terms[F::LennardJones14].len(),
        terms[F::Bonds].len(),
        terms[F::DihedralEnergyCorrectionMap].len(),
        SITES.iter().map(|(_, f)| terms[*f].len()).sum::<usize>(),
    ))?;
    show_sums(std::slice::from_ref(model), "", dialog)?;
    if settings.renumber {
        for (r, residue) in (1..).zip(&mut model.residues) {
            residue.info.nr = r;
            residue.info.ic = b' ';
        }
    }

    // All residues have the same settings.
    let first = &blocks[0];
    let kind = |kind: BondedKind| first.bonded[kind].function;
    let mut out = format!(
        "[ moleculetype ]\n; {:<15} {:>5}\n{name:<15} {:>5}\n\n",
        "Name", "nrexcl", first.num_excluded_bonds
    );
    let uses_blocks = settings.residue_names.uses_blocks(ingredients.all_blocks);
    write_atoms(&mut out, model, types, uses_blocks)?;
    write_terms(&mut out, "bonds", F::Bonds, kind(BondedKind::Bonds), &terms);
    write_terms(&mut out, "constraints", F::Constraints, 0, &terms);
    write_terms(&mut out, "constraints", F::ConstraintsNoCoupling, 0, &terms);
    write_terms(&mut out, "pairs", F::LennardJones14, 0, &terms);
    write_exclusions(&mut out, &exclusions);
    for (section, f, k) in [
        ("angles", F::Angles, BondedKind::Angles),
        ("dihedrals", F::ProperDihedrals, BondedKind::ProperDihedrals),
        ("dihedrals", F::ImproperDihedrals, BondedKind::ImproperDihedrals),
        ("cmap", F::DihedralEnergyCorrectionMap, BondedKind::Cmap),
    ] {
        write_terms(&mut out, section, f, kind(k), &terms);
    }
    for (section, f) in SITES {
        write_terms(&mut out, section, f, 0, &terms);
    }
    out.push_str(&format!(
        "; Include Position restraint file\n#ifdef POSRES\n#include \"{restraints}\"\n#endif\n\n"
    ));
    Ok(out)
}
