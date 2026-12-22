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
// Ported from: src/gromacs/gmxpreprocess/specbond.cpp @ ee69e670

//! Bonds between residues that do not follow each other: disulfides, and those to a heme
//! group. They are found by the distance between atoms.
//!
//! # Differences from GROMACS
//! * A word in `specbond.dat` of more than 31 bytes is an error.

use gmx_core::GmxResult;
use gmx_core::math::{norm2, sub};
use gmx_io::ctext::lines;

use super::database::{LINE_SIZE, Words};
use super::dialog::Dialog;
use super::invalid;
use super::model::{Model, ModelAtom};

/// One side of a bond in `specbond.dat`.
#[derive(Debug, Clone)]
struct Side {
    /// The residue: only the first three letters count.
    residue: String,
    atom: String,
    /// The building block for the residue with the bond.
    block: String,
}

impl Side {
    fn fits(&self, model: &Model, atom: &ModelAtom) -> bool {
        let start = |s: &str| s.bytes().take(3).collect::<Vec<u8>>();
        start(&self.residue) == start(&model.residues[atom.residue()].info.name)
            && self.atom.eq_ignore_ascii_case(&atom.name)
    }
}

/// A kind of bond (`SpecialBond`).
#[derive(Debug, Clone)]
pub(super) struct SpecialBond {
    first: Side,
    second: Side,
    /// Its length (nm).
    length: f32,
    /// The atoms of an improper dihedral: `A-` or `B-` for the residue, and a name.
    improper: Option<[String; 4]>,
}

/// Reads `specbond.dat` (`generateSpecialBonds`).
pub(super) fn read_special_bonds(text: &str, dialog: &mut Dialog) -> GmxResult<Vec<SpecialBond>> {
    let mut lines = lines(text.as_bytes(), LINE_SIZE);
    let mut line = || -> GmxResult<Option<String>> {
        let Some(line) = lines.next() else { return Ok(None) };
        let line = line.ok_or_else(|| invalid("A line in specbond.dat is too long"))?;
        Ok(Some(String::from_utf8_lossy(line).into_owned()))
    };
    let Some(count) = line()?.and_then(|l| Words::new(&l).int()) else { return Ok(Vec::new()) };
    let mut bonds = Vec::new();
    for i in 0..count {
        let line = line()?.ok_or_else(|| {
            invalid(format!("Cannot read string from buffer (file specbond.dat, line {})", i + 2))
        })?;
        let bond = read_special_bond(&line);
        if bond.is_none() {
            dialog.say(&format!("Invalid line '{line}' in specbond.dat"))?;
        }
        if line.split_ascii_whitespace().any(|w| w.len() > 31) {
            return Err(invalid(format!("A word is too long in specbond.dat on line\n{line}")));
        }
        bonds.extend(bond);
    }
    Ok(bonds)
}

fn read_special_bond(line: &str) -> Option<SpecialBond> {
    let mut words = Words::new(line);
    // The numbers of bonds that the atoms can have are not used.
    let mut side = || Some((words.next()?, words.next()?, words.int()?));
    let ((residue1, atom1, _), (residue2, atom2, _)) = (side()?, side()?);
    let length = words.float()? as f32;
    let (block1, block2) = (words.next()?, words.next()?);
    let improper: Vec<String> = words.take(4).collect();
    let improper = if improper.is_empty() { None } else { Some(improper.try_into().ok()?) };
    Some(SpecialBond {
        first: Side { residue: residue1, atom: atom1, block: block1 },
        second: Side { residue: residue2, atom: atom2, block: block2 },
        length,
        improper,
    })
}

/// A bond that was found (`DisulfideBond`).
#[derive(Debug, Clone)]
pub(super) struct FoundBond {
    /// The residues.
    pub residues: [usize; 2],
    /// The atoms.
    pub atoms: [String; 2],
    /// The atoms of an improper dihedral.
    pub improper: Option<[String; 4]>,
}

/// Finds bonds, and sets the building blocks of their residues (`makeDisulfideBonds`). With
/// `asks`, each one is made only if the answer to a question is yes.
pub(super) fn find_bonds(
    model: &mut Model,
    kinds: &[SpecialBond],
    asks: bool,
    dialog: &mut Dialog,
) -> GmxResult<Vec<FoundBond>> {
    let mut candidates: Vec<usize> = Vec::new();
    for (i, atom) in model.atoms.iter().enumerate() {
        let is_double = candidates.last().is_some_and(|c| {
            let last = &model.atoms[*c];
            last.residue() == atom.residue() && last.name.eq_ignore_ascii_case(&atom.name)
        });
        if !is_double
            && kinds.iter().any(|k| k.first.fits(model, atom) || k.second.fits(model, atom))
        {
            candidates.push(i);
        }
    }
    let mut bonds = Vec::new();
    for (n, &i) in candidates.iter().enumerate() {
        for &j in &candidates[n + 1..] {
            // As many bonds as there are atoms are enough.
            if bonds.len() == candidates.len() {
                return Ok(bonds);
            }
            let (a, b) = (&model.atoms[i], &model.atoms[j]);
            let distance = norm2(sub(a.x, b.x)).sqrt();
            let blocks = kinds.iter().find_map(|kind| {
                let (length, distance) = (f64::from(kind.length), f64::from(distance));
                let is_near = 0.9 * length < distance && 1.1 * length > distance;
                let (first, second) = (&kind.first, &kind.second);
                if is_near && first.fits(model, a) && second.fits(model, b) {
                    Some([first.block.clone(), second.block.clone()])
                } else if is_near && first.fits(model, b) && second.fits(model, a) {
                    Some([second.block.clone(), first.block.clone()])
                } else {
                    None
                }
            });
            let Some(blocks) = blocks else { continue };
            let name = |i: usize, a: &ModelAtom| {
                let residue = &model.residues[a.residue()].info;
                format!("{}-{} {}-{}", residue.name, residue.nr, a.name, i + 1)
            };
            let what = format!("{} and {}", name(i, a), name(j, b));
            if asks {
                dialog.say(&format!("Link {what} (y/n) ?"))?;
                if !dialog.yes_or_no()? {
                    continue;
                }
            } else {
                dialog.say(&format!("Linking {what}..."))?;
            }
            let ends = [a.residue(), b.residue()];
            let mut bond = FoundBond {
                residues: ends,
                atoms: [a.name.clone(), b.name.clone()],
                improper: None,
            };
            for kind in kinds.iter().filter(|k| k.improper.is_some()) {
                let atoms = [&kind.first.atom, &kind.second.atom];
                if bond.atoms.iter().eq(atoms) {
                    bond.improper.clone_from(&kind.improper);
                } else if bond.atoms.iter().rev().eq(atoms) {
                    bond.atoms.reverse();
                    bond.residues.reverse();
                    bond.improper.clone_from(&kind.improper);
                }
            }
            bonds.push(bond);
            for (residue, block) in ends.into_iter().zip(blocks) {
                model.residues[residue].block = Some(block);
            }
        }
    }
    Ok(bonds)
}
