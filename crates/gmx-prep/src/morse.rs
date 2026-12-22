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
// Ported from: src/gromacs/gmxpreprocess/tomorse.cpp @ ee69e670
//! Replacing harmonic bonds by Morse potentials with the energies of dissociation from the
//! table `edissoc.dat` (`convert_harmonics`).

use gmx_core::GmxResult;
use gmx_io::ctext::{scan_float, scan_word};
use gmx_topology::InteractionFunction;
use gmx_topology::ifunc::{ALL_INTERACTION_FUNCTIONS, category};

use crate::types::{AtomTypes, Interaction, Molecule};

/// The energy (kJ/mol) for bonds that nothing in the table is similar to.
const DEFAULT_ENERGY: f32 = 400.0;

/// Pairs of names of atom types with their energies of dissociation.
type Table = Vec<([Vec<u8>; 2], f32)>;

/// The entries up to the first that is not two names and a number
/// (`read_dissociation_energies`).
fn read_table(mut text: &[u8]) -> Table {
    let mut out = Table::new();
    let mut next = || {
        let (first, n) = scan_word(text, usize::MAX)?;
        let rest = &text[n..];
        let (second, n) = scan_word(rest, usize::MAX)?;
        let rest = &rest[n..];
        let (energy, n) = scan_float(rest)?;
        text = &rest[n..];
        Some(([first.to_vec(), second.to_vec()], energy as f32))
    };
    while let Some(entry) = next() {
        out.push(entry);
    }
    out
}

/// How many characters two names have in common at the start, one more if they are the same
/// (`nequal`).
fn common(a: &[u8], b: &[u8]) -> usize {
    let n = a.iter().zip(b).take_while(|(a, b)| a.eq_ignore_ascii_case(b)).count();
    n + usize::from(n == a.len() && n == b.len())
}

/// The energy of the entry most similar to a pair of types (`search_e_diss`).
fn dissociation_energy(table: &Table, a: &[u8], b: &[u8]) -> f32 {
    let mut best = (0, 0);
    let mut energy = DEFAULT_ENERGY;
    for ([first, second], e) in table {
        let is =
            |x: &[u8], y: &[u8]| first.eq_ignore_ascii_case(x) && second.eq_ignore_ascii_case(y);
        if is(a, b) || is(b, a) {
            return *e;
        }
        let is_better = |n: (usize, usize), best: (usize, usize)| {
            (n.0 > best.0 && n.1 >= best.1) || (n.0 >= best.0 && n.1 > best.1)
        };
        let direct = (common(first, a), common(second, b));
        let swapped = (common(first, b), common(second, a));
        // If the direct order is better by length, the other is not looked at.
        let n = if is_better(direct, best) { direct } else { swapped };
        if is_better(n, best) && n.0 > 0 && n.1 > 0 {
            best = n;
            energy = *e;
        }
    }
    energy
}

/// Turns the bonds of all molecule types into Morse potentials. `table` is the content of
/// `edissoc.dat`.
///
/// # Errors
/// An atom has a type that does not exist.
pub(crate) fn convert(
    molecules: &mut [Molecule],
    types: &AtomTypes,
    table: &[u8],
    log: &mut Vec<String>,
) -> GmxResult<()> {
    let table = read_table(table);
    if table.is_empty() {
        log.push("No dissocation energies read".to_owned());
        return Ok(());
    }
    for (i, molecule) in molecules.iter_mut().enumerate() {
        let atoms = &molecule.atoms.atom;
        let mut morse = Vec::new();
        for function in ALL_INTERACTION_FUNCTIONS {
            if !function.is(category::B_TYPE) || function == InteractionFunction::MorsePotential {
                continue;
            }
            let bonds = std::mem::take(&mut molecule.interactions[function].list);
            let count = bonds.len();
            let mut kept = Vec::new();
            for bond in bonds {
                let name = |k: usize| {
                    let kind = atoms.get(bond.atom(k)).map_or(usize::MAX, |a| usize::from(a.type_));
                    GmxResult::Ok(types.get(kind)?.name.as_bytes())
                };
                let energy = dissociation_energy(&table, name(0)?, name(1)?);
                if energy == 0.0 {
                    kept.push(bond);
                    continue;
                }
                let [length, force, ..] = bond.params;
                let beta = (force / (2.0 * energy)).sqrt();
                morse.push(Interaction::new(&bond.atoms()[..2], &[length, energy, beta]));
            }
            log.push(format!(
                "Converted {} out of {count} {} to morse bonds for mol {i}",
                count - kept.len(),
                function.info().name
            ));
            molecule.interactions[function].list = kept;
        }
        molecule.interactions[InteractionFunction::MorsePotential].list.extend(morse);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_types_have_their_energy() {
        let table = read_table(b"C O 743\nC\tH 412\nCB CB 480\nN\n5 x");
        assert_eq!(table.len(), 3);
        let energy = |a: &str, b: &str| dissociation_energy(&table, a.as_bytes(), b.as_bytes());
        assert_eq!(
            [energy("o", "c"), energy("CT", "HC"), energy("CB", "CA")],
            [743.0, 412.0, 480.0]
        );
        assert_eq!([energy("S", "S"), energy("C", "S")], [400.0, 400.0]);
    }
}
