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
// Ported from: src/gromacs/gmxpreprocess/pgutil.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/xlate.cpp @ ee69e670

//! The atoms and residues of a chain, how to find atoms by name, and the names that atoms
//! have in a force field.

use gmx_core::{GmxResult, RVec};
use gmx_io::index::ResidueTypes;
use gmx_topology::atoms::{Atom, ResInfo};

use super::database::{BuildingBlock, Lines, Words};
use super::dialog::Dialog;
use super::invalid;
use crate::configuration::Chain;

/// An atom of a chain.
#[derive(Debug, Clone)]
pub(super) struct ModelAtom {
    /// Its name.
    pub name: String,
    /// What it is, and the index of its residue.
    pub atom: Atom,
    /// The letter of its alternate location.
    pub altloc: u8,
    /// Its position (nm).
    pub x: RVec,
}

impl ModelAtom {
    /// The index of its residue. There are none before the first.
    pub(super) fn residue(&self) -> usize {
        usize::try_from(self.atom.resind).unwrap_or(0)
    }
}

/// A residue of a chain.
#[derive(Debug, Clone)]
pub(super) struct ModelResidue {
    /// Its name and number.
    pub info: ResInfo,
    /// The chain it is in.
    pub chain: Chain,
    /// The name of its building block, once it is known.
    pub block: Option<String>,
}

impl ModelResidue {
    /// The name of its building block, or else its own.
    pub(super) fn block_name(&self) -> &str {
        self.block.as_deref().unwrap_or(&self.info.name)
    }
}

/// Residues with atoms, in the order of the residues.
#[derive(Debug, Clone, Default)]
pub(super) struct Model {
    /// The atoms.
    pub atoms: Vec<ModelAtom>,
    /// The residues.
    pub residues: Vec<ModelResidue>,
}

/// What to do about an atom that is not there.
#[derive(Clone, Copy)]
pub(super) enum Missing<'a> {
    /// It need not be there.
    Fine,
    /// It is allowed, but not across the closure of a ring; with the name of the interaction.
    Allowed(&'a str),
    /// It is an error; with the name of the interaction that it is for.
    Wrong(&'a str),
}

/// The residues at the two ends of chains that are closed to rings: first the beginning, then
/// the end, of each.
pub(super) type RingEnds = [usize];

/// The other end of a ring, if `residue` is at the end that `is_last` says.
pub(super) fn across_ring(rings: &RingEnds, residue: usize, is_last: bool) -> Option<usize> {
    let i = rings.iter().position(|r| *r == residue)?;
    ((i % 2 == 1) == is_last).then(|| if is_last { i - 1 } else { i + 1 }).map(|j| rings[j])
}

impl Model {
    /// Finds an atom at the other end of a ring, where nothing that is needed may miss.
    fn find_across(
        &self,
        name: &str,
        residue: usize,
        missing: Missing,
    ) -> GmxResult<Option<usize>> {
        let missing = match missing {
            Missing::Allowed(kind) => Missing::Wrong(kind),
            other => other,
        };
        self.find_in(name, residue, missing)
    }

    /// The first atom of a residue.
    pub(super) fn first_atom(&self, residue: usize) -> Option<usize> {
        let i = self.atoms.partition_point(|a| a.residue() < residue);
        self.atoms.get(i).filter(|a| a.residue() == residue).map(|_| i)
    }

    fn not_found(
        &self,
        name: &str,
        atom: usize,
        residue: usize,
        missing: Missing,
    ) -> GmxResult<()> {
        let Missing::Wrong(kind) = missing else { return Ok(()) };
        let what = if kind == "atom" {
            String::new()
        } else {
            format!("an interaction of type {kind} in ")
        };
        Err(invalid(format!(
            "Residue {} named {} of a molecule in the input file was mapped\nto an entry in the \
             topology database, but the atom {name} used in\n{what}that entry is not found in \
             the input file.\nPerhaps your atom and/or residue naming needs to be fixed.\n",
            self.atoms[atom].residue() + 1,
            self.residues[residue].info.name,
        )))
    }

    /// Finds an atom by name (`search_atom`) in the residue of atom `start`, from there on.
    /// Names with a `-` are looked up in the previous residue, and those with a `+` in all
    /// that follow; there it is no error if the next one is the last.
    ///
    /// # Errors
    /// `InvalidInput` if there is no such atom and `missing` says that it is wrong.
    pub(super) fn find(
        &self,
        name: &str,
        start: usize,
        missing: Missing,
        rings: &RingEnds,
    ) -> GmxResult<Option<usize>> {
        let Some(first) = self.atoms.get(start) else { return Ok(None) };
        let residue = first.residue();
        let is = |i: &usize, name: &str| self.atoms[*i].name.eq_ignore_ascii_case(name);
        if name.contains('-') {
            let name = without_first(name);
            if let Some(other) = across_ring(rings, residue, false) {
                return self.find_across(name, other, missing);
            }
            let end = self.atoms[..start].iter().rposition(|a| a.residue() != residue);
            let Some(last) = end else { return Ok(None) };
            let previous = self.atoms[last].residue();
            let found = (0..=last)
                .rev()
                .take_while(|i| self.atoms[*i].residue() == previous)
                .find(|i| is(i, name));
            if found.is_none() {
                self.not_found(name, last + 1, previous, missing)?;
            }
            return Ok(found);
        }
        if name.contains('+') {
            let name = without_first(name);
            if let Some(other) = across_ring(rings, residue, true) {
                return self.find_across(name, other, missing);
            }
            let next = self.atoms[start..].iter().position(|a| a.residue() != residue);
            let Some(next) = next.map(|n| start + n) else {
                // GROMACS looks at the atom after the last one.
                return self.not_found(name, start, residue, missing).map(|()| None);
            };
            let found = (next..self.atoms.len()).find(|i| is(i, name));
            let there = self.atoms[next].residue();
            if found.is_none() && Some(there) != self.atoms.last().map(ModelAtom::residue) {
                self.not_found(name, next, there, missing)?;
            }
            return Ok(found);
        }
        let found = (start..self.atoms.len())
            .take_while(|i| self.atoms[*i].residue() == residue)
            .find(|i| is(i, name));
        if found.is_none() {
            self.not_found(name, start, residue, missing)?;
        }
        Ok(found)
    }

    /// Finds an atom by name from the first atom of a residue on (`search_res_atom`).
    pub(super) fn find_in(
        &self,
        name: &str,
        residue: usize,
        missing: Missing,
    ) -> GmxResult<Option<usize>> {
        self.first_atom(residue).map_or(Ok(None), |i| self.find(name, i, missing, &[]))
    }
}

/// A name without its first letter, which says what residue it is in.
pub(super) fn without_first(name: &str) -> &str {
    let mut letters = name.chars();
    letters.next();
    letters.as_str()
}

/// An atom name in files, and the one to use for it (`t_xlate_atom`).
#[derive(Debug, Clone)]
pub(super) struct AtomAlias {
    file: String,
    /// A residue, with `?` for any letter, or a kind of residues. None for all.
    residue: Option<String>,
    atom: String,
    replacement: String,
}

/// Reads atom names and their replacements (`get_xlatoms`). `file` is the name of the file
/// without its ending.
pub(super) fn read_aliases(text: &str, file: &str) -> GmxResult<Vec<AtomAlias>> {
    let mut lines = Lines::new(text);
    let mut aliases = Vec::new();
    while lines.next()? {
        let words: Vec<String> = Words::new(&lines.line).take(4).collect();
        // Old files begin with the number of lines.
        if aliases.is_empty() && words.len() == 1 && Words::new(&words[0]).int().is_some() {
            continue;
        }
        let Ok([residue, atom, replacement]) = <[String; 3]>::try_from(words) else {
            return Err(invalid(format!(
                "Expected a residue name and two atom names in file '{file}', not '{}'",
                lines.line
            )));
        };
        aliases.push(AtomAlias {
            file: file.to_owned(),
            residue: Some(residue).filter(|r| r != "*"),
            atom: atom.replace('_', " "),
            replacement,
        });
    }
    Ok(aliases)
}

/// Whether a residue has a type (`namedResidueHasType`).
pub(super) fn has_type(types: &ResidueTypes, residue: &str, kind: &str) -> bool {
    types.type_of(residue).eq_ignore_ascii_case(kind)
}

impl AtomAlias {
    /// Whether it is for a residue of this name, that begins or ends a chain or not.
    fn fits(&self, name: &str, begins: bool, ends: bool, types: &ResidueTypes) -> bool {
        let Some(residue) = &self.residue else { return true };
        let is = |kind: &str| residue.eq_ignore_ascii_case(kind);
        (is("protein-nterm") && has_type(types, name, "Protein") && begins)
            || (is("protein-cterm") && has_type(types, name, "Protein") && ends)
            || ["protein", "DNA", "RNA"].iter().any(|k| is(k) && has_type(types, name, k))
            || (name.len() == residue.len()
                && name.bytes().zip(residue.bytes()).all(|(a, b)| a == b || b == b'?'))
    }
}

/// Whether names from files are changed to usual ones, or those to names of a force field.
#[derive(Clone, Copy)]
pub(super) enum Rename<'a> {
    /// By the names of residues, and a digit at the start of a name goes to its end.
    FromFile,
    /// By the names of these building blocks of the residues, and their files.
    ToForceField(&'a [BuildingBlock]),
}

/// Renames atoms (`rename_atoms`).
pub(super) fn rename_atoms(
    model: &mut Model,
    aliases: &[AtomAlias],
    how: Rename,
    types: &ResidueTypes,
    is_verbose: bool,
    dialog: &mut Dialog,
) -> GmxResult<()> {
    let Model { atoms, residues } = model;
    for atom in atoms {
        let i = atom.residue();
        let chain = |i: usize| residues[i].chain.number;
        let begins = i == 0 || chain(i) != chain(i - 1);
        let ends = i + 1 >= residues.len() || chain(i) != chain(i + 1);
        let (residue, file, name) = match how {
            Rename::FromFile => {
                let digits = atom.name.chars().take_while(char::is_ascii_digit).take(1).count();
                let name = format!("{}{}", &atom.name[digits..], &atom.name[..digits]);
                (residues[i].info.name.as_str(), None, name)
            }
            Rename::ToForceField(blocks) => {
                (residues[i].block_name(), Some(&blocks[i].file), atom.name.clone())
            }
        };
        let alias = aliases.iter().find(|a| {
            file.is_none_or(|f| f.eq_ignore_ascii_case(&a.file))
                && a.atom == name
                && a.fits(residue, begins, ends, types)
        });
        if is_verbose && let Some(alias) = alias {
            dialog.say(&format!(
                "Renaming atom '{}' in residue {} {} to '{}'",
                atom.name, residues[i].info.nr, residues[i].info.name, alias.replacement
            ))?;
        }
        atom.name = alias.map_or(name, |a| a.replacement.clone());
    }
    Ok(())
}
