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

//! The building blocks of the residues of a chain, with the changes to its termini.
//!
//! # Differences from GROMACS
//! * A terminus that replaces an atom without saying what the new one is, or that deletes an
//!   atom twice, is an error. GROMACS reads outside of lists.
//! * The atom that a renamed one comes after is looked up with an index that belongs to
//!   another list, as in GROMACS; where that is outside of the list, it is an error.

use gmx_core::GmxResult;

use super::database::{
    AtomEntry, BondedKind, BuildingBlock, Patch, PatchBlock, PatchKind, find_building_block,
};
use super::dialog::Dialog;
use super::hydrogens::Termini;
use super::invalid;
use super::model::Model;

/// All residues of a molecule need the same settings (`check_restp_types`).
fn check_settings(a: &BuildingBlock, b: &BuildingBlock) -> GmxResult<()> {
    let settings = |b: &BuildingBlock| {
        let mut list = vec![
            ("all dihedrals", i32::from(b.keep_all_dihedrals)),
            ("nrexcl", b.num_excluded_bonds),
            ("HH14", i32::from(b.hydrogen_pairs)),
            ("remove dihedrals", i32::from(b.impropers_replace_dihedrals)),
        ];
        list.extend(BondedKind::ALL.map(|kind| (kind.name(), b.bonded[kind].function)));
        list
    };
    for ((name, a), (_, b)) in settings(a).into_iter().zip(settings(b)) {
        if a != b {
            return Err(invalid(format!(
                "Residues in one molecule have a different '{name}' type: {a} and {b}"
            )));
        }
    }
    Ok(())
}

/// What the new atoms of a change are.
fn new_entry(patch: &Patch) -> GmxResult<AtomEntry> {
    patch.atom.ok_or_else(|| {
        invalid(format!("The force field does not say what the atom '{}' is", patch.new_name))
    })
}

/// Adds the atoms of a change after atom `after` (`add_atom_to_restp`).
fn add_atoms(block: &mut BuildingBlock, after: usize, patch: &Patch) -> GmxResult<()> {
    let entry = new_entry(patch)?;
    for k in 0..patch.count {
        let number = if patch.count > 1 { (k + 1).to_string() } else { String::new() };
        block.atoms.insert(after + 1 + k, (format!("{}{number}", patch.new_name), entry));
    }
    Ok(())
}

/// Finds the building block of each residue, and applies the changes to termini
/// (`get_hackblocks_rtp`). Also returns those changes for each residue, with all its
/// interactions.
///
/// # Errors
/// `InvalidInput` for residues without a building block, and, unless `can_miss`, for a bond
/// to a residue before or after the chain that no terminus replaces.
pub(super) fn combine(
    model: &mut Model,
    all: &[BuildingBlock],
    termini: &[Termini],
    can_miss: bool,
    dialog: &mut Dialog,
) -> GmxResult<(Vec<BuildingBlock>, Vec<PatchBlock>)> {
    let mut changes = vec![PatchBlock::default(); model.residues.len()];
    for t in termini {
        if let Some(patches) = t.start_patches {
            changes[t.start] = patches.clone();
        }
        if let Some(patches) = t.end_patches {
            let change = &mut changes[t.end];
            change.patches.extend_from_slice(&patches.patches);
            change.bonded.merge(&patches.bonded, false, false);
        }
    }
    let mut blocks: Vec<BuildingBlock> = Vec::new();
    for (r, residue) in model.residues.iter_mut().enumerate() {
        let block = find_building_block(residue.block_name(), all, dialog)?;
        residue.block = Some(block.name.clone());
        check_settings(blocks.first().unwrap_or(block), block)?;
        blocks.push(block.clone());

        let start = termini.iter().find(|t| t.start == r);
        let end = termini.iter().find(|t| t.end == r);
        let removed = changes[r].bonded.merge(&block.bonded, start.is_some(), end.is_some());
        let ends = [start.map(|t| t.start_patches), end.map(|t| t.end_patches)];
        let mut ends = ends.iter().flatten();
        let what = if !removed {
            continue;
        } else if ends.clone().any(Option::is_none) {
            "the force field does not provide terminal entries or files. Fix your terminal \
             residues so that they match the residue database (.rtp) entries, or provide \
             terminal database entries (.tdb)."
        } else if ends.any(|e| e.is_some_and(|p| p.patches.is_empty())) {
            "the terminus that was chosen changes no atoms. Fix your coordinate file, add a new \
             terminal database entry (.tdb), or select the proper existing terminal entry."
        } else {
            continue;
        };
        let text =
            format!("There is a dangling bond at at least one of the terminal ends, and {what}");
        if !can_miss {
            return Err(invalid(text));
        }
        dialog.say(&text)?;
    }
    for (r, (block, change)) in blocks.iter_mut().zip(&changes).enumerate() {
        for patch in change.patches.iter().filter(|p| p.count != 0) {
            let name =
                if patch.old_name.is_empty() { patch.anchor() } else { patch.old_name.as_str() };
            let found = block.atoms.iter().position(|(n, _)| n == name);
            match (patch.kind(), found) {
                (PatchKind::Add, None) => {
                    return Err(invalid(format!(
                        "atom {name} not found in buiding block {}{} while combining tdb and rtp",
                        r + 1,
                        model.residues[r].block_name()
                    )));
                }
                (PatchKind::Add, Some(i)) => add_atoms(block, i, patch)?,
                (PatchKind::Delete, Some(i)) => {
                    block.atoms.remove(i);
                }
                (PatchKind::Replace, Some(i)) => {
                    block.atoms[i] = (patch.new_name.clone(), new_entry(patch)?);
                }
                // It may be only in the structure.
                (PatchKind::Delete | PatchKind::Replace, None) => {}
            }
        }
    }
    Ok((blocks, changes))
}

/// Which of the atoms that `patch` adds has this name (`atomname_cmp_nr`), from 1 on; 0 if it
/// adds only one.
fn number_among(name: &str, patch: &Patch) -> Option<usize> {
    if patch.count == 1 {
        return name.eq_ignore_ascii_case(&patch.new_name).then_some(0);
    }
    let digit = name.bytes().last().filter(u8::is_ascii_digit)?;
    let number = usize::from(digit - b'0');
    let stem = &name[..name.len() - 1];
    ((1..=patch.count).contains(&number) && stem.eq_ignore_ascii_case(&patch.new_name))
        .then_some(number)
}

/// Adds the new name of an atom to a building block, if one of the changes adds an atom with
/// that name.
fn add_renamed(block: &mut BuildingBlock, change: &PatchBlock, patch: &Patch) -> GmxResult<()> {
    let name = &patch.new_name;
    // GROMACS uses the number of atoms in the building block as an index of the changes.
    let k = block.atoms.len();
    let mut is_added = false;
    for add in change.patches.iter().filter(|p| p.kind() == PatchKind::Add) {
        let Some(number) = number_among(name, add) else { continue };
        let other = change.patches.get(k).ok_or_else(|| {
            invalid(format!(
                "Cannot tell where the renamed atom '{name}' belongs in building block '{}'",
                block.name
            ))
        })?;
        let start = if number <= 1 {
            other.anchor().to_owned()
        } else {
            format!("{}{}", other.new_name, number - 1)
        };
        let after = block.find(&start).ok_or_else(|| {
            invalid(format!(
                "Could not find atom '{start}' in residue building block '{}' to add atom \
                 '{name}' to",
                block.name
            ))
        })?;
        add_atoms(block, after, patch)?;
        is_added = true;
    }
    if is_added {
        return Ok(());
    }
    Err(invalid(format!(
        "Could not find an 'add' entry for atom named '{name}' corresponding to the 'replace' \
         entry from atom name '{}' to '{name}' for tdb or hdb database of residue type '{}'",
        patch.old_name, block.name
    )))
}

/// Renames and removes the atoms that are not in the building blocks, as the changes to
/// termini say (`match_atomnames_with_rtp`).
pub(super) fn match_names(
    model: &mut Model,
    blocks: &mut [BuildingBlock],
    changes: &[PatchBlock],
    is_verbose: bool,
    dialog: &mut Dialog,
) -> GmxResult<()> {
    let mut i = 0;
    while let Some(atom) = model.atoms.get(i) {
        let r = atom.residue();
        let old = atom.name.clone();
        let (block, change) = (&mut blocks[r], &changes[r]);
        let name = block.name.clone();
        let mut tell = |what: String| {
            let number = model.residues[r].info.nr;
            let text = format!("{what}, residue '{name}' {number}");
            if is_verbose { dialog.say(&text) } else { Ok(()) }
        };
        if block.find(&old).is_some() {
            i += 1;
            continue;
        }
        let mut is_deleted = false;
        for (p, patch) in change.patches.iter().enumerate() {
            if !patch.old_name.eq_ignore_ascii_case(&old) {
                continue;
            }
            match patch.kind() {
                PatchKind::Add => {}
                PatchKind::Replace => {
                    let is_again = change.patches.iter().enumerate().any(|(q, other)| {
                        q != p
                            && other.kind() == PatchKind::Replace
                            && other.new_name.eq_ignore_ascii_case(&patch.old_name)
                    });
                    if is_again {
                        continue;
                    }
                    tell(format!("Renaming atom '{old}' to '{}'", patch.new_name))?;
                    if let Some(atom) = model.atoms.get_mut(i) {
                        atom.name.clone_from(&patch.new_name);
                    }
                    if block.find(&patch.new_name).is_none() {
                        add_renamed(block, change, patch)?;
                    }
                }
                PatchKind::Delete if block.find(&old).is_none() => {
                    if is_deleted {
                        return Err(invalid(format!("The atom '{old}' is deleted twice")));
                    }
                    tell(format!("Deleting atom '{old}'"))?;
                    // As in GROMACS, the letters of alternate locations stay where they were,
                    // so that the atoms that follow get that of the one before them.
                    for k in (i + 1..model.atoms.len()).rev() {
                        model.atoms[k].altloc = model.atoms[k - 1].altloc;
                    }
                    model.atoms.remove(i);
                    is_deleted = true;
                }
                PatchKind::Delete => {}
            }
        }
        i += usize::from(!is_deleted);
    }
    Ok(())
}
