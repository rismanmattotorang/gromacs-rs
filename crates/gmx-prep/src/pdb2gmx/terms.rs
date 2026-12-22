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
// Ported from: src/gromacs/gmxpreprocess/toputil.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/add_par.cpp @ ee69e670

//! The interactions of a molecule type while it is made, and how they are written.

use std::fmt::Write;
use std::ops::{Index, IndexMut};

use gmx_core::GmxResult;
use gmx_io::ctext::{format_exp, format_general};
use gmx_topology::InteractionFunction;
use gmx_topology::ifunc::{MAX_FORCE_PARAM, NUM_INTERACTION_FUNCTIONS};

use super::database::BuildingBlock;
use super::invalid;
use super::model::Model;
use crate::types::{AtomTypes, NOT_SET};

/// An interaction between atoms (`InteractionOfType`).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Term {
    /// The atoms.
    pub atoms: Vec<usize>,
    /// The parameters; those from the first that is [`NOT_SET`] on are left out.
    pub params: [f32; MAX_FORCE_PARAM],
    /// The parameters as text, or a macro for them.
    pub name: String,
    /// Whether the residues of a building block have it. Others are made from bonds.
    pub is_listed: bool,
    /// Whether the order of the atoms must stay.
    pub is_ordered: bool,
}

impl Term {
    pub(super) fn new(atoms: &[usize], params: &[f32]) -> Self {
        let mut all = [NOT_SET; MAX_FORCE_PARAM];
        all[..params.len()].copy_from_slice(params);
        Self {
            atoms: atoms.to_vec(),
            params: all,
            name: String::new(),
            is_listed: false,
            is_ordered: false,
        }
    }

    pub(super) fn named(atoms: &[usize], name: &str) -> Self {
        Self { name: name.to_owned(), ..Self::new(atoms, &[]) }
    }

    /// Turns the atoms around if the last has a lower number than the first (`sortAtomIds`).
    pub(super) fn sort_atoms(&mut self) {
        if !self.is_ordered && self.atoms.last() < self.atoms.first() {
            self.atoms.reverse();
        }
    }
}

/// The interactions of all kinds.
#[derive(Debug, Clone)]
pub(super) struct Terms(Vec<Vec<Term>>);

impl Default for Terms {
    fn default() -> Self {
        Self(vec![Vec::new(); NUM_INTERACTION_FUNCTIONS])
    }
}

impl Terms {
    /// The lists of all kinds.
    pub(super) fn all_mut(&mut self) -> impl Iterator<Item = &mut Term> {
        self.0.iter_mut().flatten()
    }
}

impl Index<InteractionFunction> for Terms {
    type Output = Vec<Term>;

    fn index(&self, f: InteractionFunction) -> &Vec<Term> {
        &self.0[f.index()]
    }
}

impl IndexMut<InteractionFunction> for Terms {
    fn index_mut(&mut self, f: InteractionFunction) -> &mut Vec<Term> {
        &mut self.0[f.index()]
    }
}

/// The number of a function type in a topology, unless the force field chooses it.
fn default_type(f: InteractionFunction) -> i32 {
    use InteractionFunction as F;
    match f {
        F::ImproperDihedrals
        | F::ConstraintsNoCoupling
        | F::VirtualSite3FixedDistance
        | F::VirtualSite4FixedDistanceNormalization => 2,
        F::VirtualSite3FixedAngleDistance => 3,
        F::VirtualSite3Outside => 4,
        _ => 1,
    }
}

/// Writes interactions of one kind as a section of a topology (`print_bondeds`). `type_`
/// is their function type, or 0 for the usual one.
pub(super) fn write_terms(
    out: &mut String,
    section: &str,
    f: InteractionFunction,
    type_: i32,
    terms: &Terms,
) {
    let list = &terms[f];
    if list.is_empty() {
        return;
    }
    let _ = write!(out, "[ {section} ]\n;  ai    aj");
    for letter in ('k'..).take(f.num_atoms() - 2) {
        let _ = write!(out, "    a{letter}");
    }
    out.push_str(" funct");
    for i in 0..f.num_params() {
        let _ = write!(out, " {:>12}{i}", 'c');
    }
    out.push('\n');
    let type_ = if type_ == 0 { default_type(f) } else { type_ };
    for term in list {
        for atom in &term.atoms {
            let _ = write!(out, "{:>5} ", atom + 1);
        }
        // The other hydrogen of two has a negative type.
        let is_mirrored = f != InteractionFunction::DihedralEnergyCorrectionMap
            && term.params[0] == NOT_SET
            && term.params[1] == -1.0;
        let _ = write!(out, "{:>5} ", if is_mirrored { -type_ } else { type_ });
        if term.name.is_empty() {
            for v in term.params[..f.num_params()].iter().take_while(|v| **v != NOT_SET) {
                let _ = write!(out, "{:>13} ", format_exp(f64::from(*v), 6));
            }
        } else {
            let _ = write!(out, "   {}", term.name);
        }
        out.push('\n');
    }
    out.push('\n');
}

/// Writes the atoms of a molecule type (`print_atoms`). `uses_blocks` names residues by
/// their building blocks.
pub(super) fn write_atoms(
    out: &mut String,
    model: &Model,
    types: &AtomTypes,
    uses_blocks: bool,
) -> GmxResult<()> {
    out.push_str(
        "[ atoms ]\n;   nr       type  resnr residue  atom   cgnr     charge       mass  typeB  \
         \x20 chargeB      massB\n",
    );
    let atoms = &model.atoms;
    let mut total = 0.0_f64;
    for (i, a) in atoms.iter().enumerate() {
        let r = a.residue();
        let residue = &model.residues[r];
        if i == 0 || atoms[i - 1].residue() != r {
            let charge: f64 = atoms[i..]
                .iter()
                .take_while(|a| a.residue() == r)
                .fold(0.0, |sum, a| sum + f64::from(a.atom.q));
            let charge =
                if charge.abs() < 0.001 { " 0.0".into() } else { format!("{charge:+3.1}") };
            let _ = writeln!(
                out,
                "; residue {:>3} {:<3} rtp {:<4} q {charge}",
                residue.info.nr,
                residue.info.name,
                residue.block_name(),
            );
        }
        let name = if uses_blocks { residue.block_name() } else { &residue.info.name };
        let number = |v: f32| format_general(f64::from(v), 7, false);
        let _ = write!(
            out,
            "{:>6} {:>10} {:>6}{} {:>5} {:>6} {:>6} {:>10} {:>10}",
            i + 1,
            types.get(usize::from(a.atom.type_))?.name,
            residue.info.nr,
            char::from(residue.info.ic),
            name,
            a.name,
            i + 1,
            number(a.atom.q),
            number(a.atom.m),
        );
        total += f64::from(a.atom.q);
        if total.abs() < 0.0001 {
            total = 0.0;
        }
        if atoms.get(i + 1).is_none_or(|next| next.residue() != r) {
            let _ = write!(out, "   ; qtot {}", format_general(total, 4, false));
        }
        out.push('\n');
    }
    out.push('\n');
    Ok(())
}

/// Writes the exclusions of each atom (`print_excl`).
pub(super) fn write_exclusions(out: &mut String, exclusions: &[Vec<usize>]) {
    if exclusions.iter().all(Vec::is_empty) {
        return;
    }
    out.push_str("[ exclusions ]\n;    i    excluded from i\n");
    for (i, list) in exclusions.iter().enumerate().filter(|(_, l)| !l.is_empty()) {
        let _ = write!(out, "{:>6} ", i + 1);
        for j in list {
            let _ = write!(out, " {:>5}", j + 1);
        }
        out.push('\n');
    }
    out.push('\n');
}

/// The index of an atom in a building block (`search_jtype`): that with its name, or else
/// the first with a name that begins with it. The hydrogens `H1` to `H3` of the first residue
/// of a protein can also be `H`.
///
/// # Errors
/// `InvalidInput` if there is none, or for a name longer than the buffer in GROMACS.
pub(super) fn find_entry(block: &BuildingBlock, name: &str, is_first: bool) -> GmxResult<usize> {
    if name.len() > 11 {
        return Err(invalid(format!("The atom name '{name}' is too long")));
    }
    if let Some(i) = block.find(name) {
        return Ok(i);
    }
    let name = if is_first && matches!(name, "H1" | "H2" | "H3") { "H" } else { name };
    if let Some(i) = block.find(name) {
        return Ok(i);
    }
    let shared = |other: &str| name.bytes().zip(other.bytes()).take_while(|(a, b)| a == b).count();
    let mut best = (0, None);
    for (i, (other, _)) in block.atoms.iter().enumerate() {
        if shared(other) > best.0 {
            best = (shared(other), Some(i));
        }
    }
    match best {
        (n, Some(i)) if n == name.len() => Ok(i),
        (_, like) => {
            let like = like
                .map(|i| format!(", it looks a bit like {}", block.atoms[i].0))
                .unwrap_or_default();
            Err(invalid(format!(
                "Atom {name} not found in rtp database in residue {}{like}",
                block.name
            )))
        }
    }
}
