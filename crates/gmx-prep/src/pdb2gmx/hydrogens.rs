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
// Ported from: src/gromacs/gmxpreprocess/genhydro.cpp @ ee69e670

//! Adding hydrogens and the atoms of termini to a chain.
//!
//! # Differences from GROMACS
//! * More than four atoms cannot be added at once; GROMACS then reads undefined positions.
//! * If atoms may miss, those that are placed by a missing one are at the origin, and the user
//!   is told; GROMACS puts them at undefined positions.
//! * An atom that is added next to one of its own name is an error; GROMACS does not end.

use gmx_core::GmxResult;
use gmx_topology::atoms::Atom;

use super::database::{BondedKind, BuildingBlock, Patch, PatchBlock, PatchKind};
use super::dialog::Dialog;
use super::invalid;
use super::model::{Missing, Model, ModelAtom, RingEnds};
use super::placement::{MAX_NEW, WaterOrientation, place};
use crate::types::NOT_SET;

/// The two ends of a chain, and how they are changed.
#[derive(Debug, Clone, Copy)]
pub(super) struct Termini<'a> {
    /// The first residue.
    pub start: usize,
    /// The last residue.
    pub end: usize,
    /// The changes to the first.
    pub start_patches: Option<&'a PatchBlock>,
    /// The changes to the last.
    pub end_patches: Option<&'a PatchBlock>,
}

/// The number at the end of an atom name after `stem`: its digits, or how many primes more
/// than a stem that has some itself (`numericSuffixAfterStem`). None if it does not fit.
fn number_after(name: &str, stem: &str) -> Option<u64> {
    let start = name.as_bytes().get(..stem.len())?;
    if !start.eq_ignore_ascii_case(stem.as_bytes()) {
        return None;
    }
    let rest = &name.as_bytes()[stem.len()..];
    if stem.ends_with('\'') && rest.iter().all(|b| *b == b'\'') {
        return Some(rest.len() as u64);
    }
    (!rest.is_empty() && rest.iter().all(u8::is_ascii_digit))
        .then(|| rest.iter().fold(0_u64, |n, b| n.saturating_mul(10) + u64::from(b - b'0')))
}

/// The names in a building block of the hydrogens that a patch adds
/// (`findHydrogenAtomNamesInResidue`): those bonded to its atom with names that fit.
fn hydrogen_names(block: &BuildingBlock, patch: &Patch) -> GmxResult<Vec<String>> {
    let mut names: Vec<(u64, &String)> = Vec::new();
    for bond in &block.bonded[BondedKind::Bonds].list {
        let other = match &bond.atoms[..] {
            [a, b] if a == patch.anchor() => b,
            [a, b] if b == patch.anchor() => a,
            _ => continue,
        };
        if patch.count == 1 {
            if other.eq_ignore_ascii_case(&patch.new_name) {
                names.push((0, other));
            }
        } else if let Some(number) = number_after(other, &patch.new_name) {
            names.push((number, other));
        }
    }
    names.sort_by_key(|n| n.0);
    if names.len() != patch.count {
        return Err(invalid(format!(
            "Could not match {} atom names for hydrogen database entry '{}' attached to atom \
             '{}' in residue building block '{}'; found {} matching names in the .rtp entry",
            patch.count,
            patch.new_name,
            patch.anchor(),
            block.name,
            names.len()
        )));
    }
    Ok(names.into_iter().map(|n| n.1.clone()).collect())
}

/// Collects the changes at an atom, one for each new atom, and those at the new atoms
/// (`expand_hackblocks_one`).
fn expand(
    patches: &[Patch],
    atom: &str,
    block: &BuildingBlock,
    ends: (bool, bool),
    depth: usize,
    out: &mut Vec<Patch>,
) -> GmxResult<()> {
    if depth > 100 {
        return Err(invalid(format!("Atom {atom} is added to itself in '{}'", block.name)));
    }
    for patch in patches {
        let is_outside = patch
            .control
            .iter()
            .any(|c| (ends.0 && c.starts_with('-')) || (ends.1 && c.starts_with('+')));
        let adds = patch.kind() == PatchKind::Add;
        if is_outside || !(if adds { patch.anchor() == atom } else { patch.old_name == atom }) {
            continue;
        }
        let is_water = matches!(patch.geometry, 10 | 11);
        let names = if adds && patch.atom.is_none() && !is_water {
            Some(hydrogen_names(block, patch)?)
        } else {
            None
        };
        for k in 0..patch.count {
            let new_name = match (patch.geometry, k, &names) {
                (10, 2, _) if patch.new_name.starts_with('H') => {
                    format!("M{}", &patch.new_name[1..])
                }
                (10, 2, _) => {
                    return Err(invalid(format!(
                        "A virtual site of water cannot be made from '{}'",
                        patch.new_name
                    )));
                }
                (11, 2.., _) => format!("LP{}", k - 1),
                (_, _, Some(names)) => names[k].clone(),
                _ if patch.count > 1 => format!("{}{}", patch.new_name, k + 1),
                _ => patch.new_name.clone(),
            };
            out.push(Patch { new_name, ..patch.clone() });
        }
        if adds {
            for k in 0..patch.count {
                // Counted from the end, which the changes at the atoms before this one moved.
                let name = out[out.len() - patch.count + k].new_name.clone();
                expand(patches, &name, block, ends, depth + 1, out)?;
            }
        }
    }
    Ok(())
}

/// The changes to all residues (`getMoleculePatchDatabases`).
fn residue_patches(
    model: &Model,
    hydrogens: &[PatchBlock],
    termini: &[Termini],
) -> Vec<Vec<Patch>> {
    let mut patches: Vec<Vec<Patch>> = vec![Vec::new(); model.residues.len()];
    for ends in termini {
        if let Some(start) = ends.start_patches {
            patches[ends.start].clone_from(&start.patches);
        }
        if let Some(end) = ends.end_patches {
            patches[ends.end].extend_from_slice(&end.patches);
        }
    }
    for (patches, residue) in patches.iter_mut().zip(&model.residues) {
        let name = residue.block_name();
        if let Some(block) = hydrogens.iter().find(|h| h.name.eq_ignore_ascii_case(name)) {
            patches.extend_from_slice(&block.patches);
        }
    }
    patches
}

/// The position of an atom that is to be added (`hacksearch_atom`).
fn find_new<'a>(
    name: &str,
    residue: usize,
    model: &Model,
    patches: &'a [Vec<Patch>],
) -> Option<&'a Patch> {
    let (name, residue) = match name.strip_prefix('-') {
        Some(name) => (name, residue.checked_sub(1)?),
        None => (name, residue),
    };
    let first = model.first_atom(residue)?;
    (first..model.atoms.len())
        .take_while(|i| model.atoms[*i].residue() == residue)
        .find_map(|i| patches[i].iter().find(|p| p.new_name == name))
}

/// Places all atoms that are to be added (`calc_all_pos`), those that are there already too.
fn place_all(
    model: &Model,
    patches: &mut [Vec<Patch>],
    rings: &RingEnds,
    is_check: bool,
) -> GmxResult<()> {
    let mut orientation = WaterOrientation::default();
    let missing = if is_check { Missing::Wrong("atom") } else { Missing::Fine };
    for i in 0..model.atoms.len() {
        let residue = model.atoms[i].residue();
        let mut n = 0;
        while let Some(patch) = patches[i].get(n) {
            let (count, geometry) = (patch.count, patch.geometry);
            let start = n;
            n += count;
            if patch.kind() != PatchKind::Add {
                continue;
            }
            if count > MAX_NEW {
                return Err(invalid(format!("{count} atoms cannot be added at once")));
            }
            let mut control = [[0.0; 3]; 4];
            let mut has_all = true;
            for (x, name) in control.iter_mut().zip(&patch.control) {
                // Residues follow each other, so that the first atom is a good start.
                let first = model.first_atom(residue).unwrap_or(i);
                if let Some(a) = model.find(name, first, missing, rings)? {
                    *x = model.atoms[a].x;
                } else if let Some(new) = find_new(name, residue, model, patches) {
                    // One that is not placed yet gives a position that is far away.
                    *x = new.x.unwrap_or([NOT_SET; 3]);
                } else if is_check {
                    let info = &model.residues[residue].info;
                    return Err(invalid(format!(
                        "Atom {name} not found in residue {} {}, rtp entry {} while adding \
                         hydrogens",
                        info.name,
                        info.nr,
                        model.residues[residue].block_name()
                    )));
                } else {
                    has_all = false;
                    break;
                }
            }
            if has_all {
                let new = place(geometry, &control, &mut orientation)?;
                for (patch, x) in patches[i][start..n].iter_mut().zip(new) {
                    patch.x = Some(x);
                }
            }
        }
    }
    Ok(())
}

/// Adds and changes atoms once (`add_h_low`). Returns how many there are.
fn add_once(
    model: &mut Model,
    hydrogens: &[PatchBlock],
    blocks: &[BuildingBlock],
    termini: &[Termini],
    rings: &RingEnds,
    is_check: bool,
    dialog: &mut Dialog,
) -> GmxResult<usize> {
    let of_residues = residue_patches(model, hydrogens, termini);
    let mut patches = Vec::with_capacity(model.atoms.len());
    for atom in &model.atoms {
        let r = atom.residue();
        let ends = (termini.iter().any(|t| t.start == r), termini.iter().any(|t| t.end == r));
        let mut list = Vec::new();
        expand(&of_residues[r], &atom.name, &blocks[r], ends, 0, &mut list)?;
        patches.push(list);
    }
    place_all(model, &mut patches, rings, is_check)?;

    let mut change = 0_i64;
    for (atom, patches) in model.atoms.iter().zip(&mut patches) {
        for patch in patches {
            match patch.kind() {
                PatchKind::Add => {
                    patch.present =
                        model.find_in(&patch.new_name, atom.residue(), Missing::Fine)?;
                    change += i64::from(patch.present.is_none());
                }
                PatchKind::Delete => change -= 1,
                PatchKind::Replace => {}
            }
        }
    }
    // As many added as removed also counts as no change.
    if change == 0 {
        return Ok(model.atoms.len());
    }

    let mut new: Vec<ModelAtom> = Vec::with_capacity(model.atoms.len());
    let mut i = 0;
    while i < model.atoms.len() {
        if patches[i].first().is_some_and(|p| p.new_name.is_empty()) {
            i += 1;
            continue;
        }
        new.push(model.atoms[i].clone());
        let mut num_present = 0;
        for patch in &patches[i] {
            if patch.kind() == PatchKind::Add {
                if let Some(present) = patch.present {
                    // One that follows in the input stays in its place among the new ones.
                    if present == i + 1 + num_present {
                        new.push(model.atoms[present].clone());
                        num_present += 1;
                    }
                    continue;
                }
                let resind = model.atoms[i].atom.resind;
                if patch.x.is_none() {
                    let residue = &model.residues[model.atoms[i].residue()].info;
                    dialog.say(&format!(
                        "WARNING: The atom {} of residue {} {} is put at the origin, because an \
                         atom next to it is missing",
                        patch.new_name, residue.name, residue.nr
                    ))?;
                }
                new.push(ModelAtom {
                    name: String::new(),
                    atom: Atom { resind, ..Atom::default() },
                    altloc: b' ',
                    x: [0.0; 3],
                });
            }
            if let Some(last) = new.last_mut()
                && !patch.new_name.is_empty()
                && (patch.old_name.is_empty() || patch.old_name == last.name)
            {
                last.name.clone_from(&patch.new_name);
                last.x = patch.x.unwrap_or(last.x);
            }
        }
        i += 1 + num_present;
    }
    model.atoms = new;
    Ok(model.atoms.len())
}

/// Adds the hydrogens of a chain, and changes its termini (`add_h`). `blocks` has the
/// building block of each residue. It is repeated for atoms that are placed by new ones.
///
/// # Errors
/// `InvalidInput` for names that do not fit those of the building blocks, and, unless
/// `can_miss`, if an atom that others are placed by is not there.
pub(super) fn add_hydrogens(
    model: &mut Model,
    hydrogens: &[PatchBlock],
    blocks: &[BuildingBlock],
    termini: &[Termini],
    rings: &RingEnds,
    can_miss: bool,
    dialog: &mut Dialog,
) -> GmxResult<()> {
    let mut old = 0;
    for _ in 0..100 {
        let count = add_once(model, hydrogens, blocks, termini, rings, false, dialog)?;
        if count <= old {
            if !can_miss {
                add_once(model, hydrogens, blocks, termini, rings, true, dialog)?;
            }
            return Ok(());
        }
        old = count;
    }
    Err(invalid(
        "More than 100 iterations of add_h. Maybe you are trying to replace an added atom (this \
         is not supported)?",
    ))
}
