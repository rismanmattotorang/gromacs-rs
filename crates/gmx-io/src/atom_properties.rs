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
// Ported from: src/gromacs/topology/atomprop.cpp @ ee69e670
//! Masses, radii and other properties of atoms by the names of the atom and its residue: the
//! files `atommass.dat`, `vdwradii.dat`, `elements.dat`, `electroneg.dat` and `dgsolv.dat`.

use crate::ctext::{scan_float, scan_word};
use crate::index::{ResidueTypes, content_lines};
use gmx_core::GmxResult;

/// A property and the file that has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Property {
    /// Mass (u).
    Mass,
    /// Van der Waals radius (nm).
    Radius,
    /// Free energy of solvation (kJ/(mol nm²)).
    Solvation,
    /// Electronegativity.
    Electronegativity,
    /// Number of the element.
    Element,
}

impl Property {
    /// The name of the file in the library of GROMACS.
    #[must_use]
    pub const fn file_name(self) -> &'static str {
        match self {
            Self::Mass => "atommass.dat",
            Self::Radius => "vdwradii.dat",
            Self::Solvation => "dgsolv.dat",
            Self::Electronegativity => "electroneg.dat",
            Self::Element => "elements.dat",
        }
    }

    /// What atoms get that are not in the file.
    #[must_use]
    pub const fn default_value(self) -> f32 {
        match self {
            Self::Mass => 12.011,
            Self::Radius => 0.14,
            Self::Solvation => 0.0,
            Self::Electronegativity => 2.2,
            Self::Element => -1.0,
        }
    }

    const fn factor(self) -> f64 {
        match self {
            // From kcal/(mol Å²).
            Self::Solvation => 418.4,
            _ => 1.0,
        }
    }
}

/// How well a name fits: the number of characters, or one of these.
const NOT_FOUND: i64 = -4;
const ANY_RESIDUE: i64 = -3;
const ANY_PROTEIN: i64 = -2;

#[derive(Debug, Clone, PartialEq)]
struct Entry {
    atom: String,
    residue: String,
    value: f32,
}

/// The values of a property.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomProperties {
    property: Property,
    entries: Vec<Entry>,
}

/// All of the entry must be at the start of the name (`compareToDatabase`).
fn fit(name: &str, entry: &str) -> i64 {
    if name.as_bytes().starts_with(entry.as_bytes()) { entry.len() as i64 } else { NOT_FOUND }
}

impl AtomProperties {
    /// Reads a file. Lines that cannot be read are left out, with a message in `log`.
    ///
    /// # Errors
    /// `InvalidInput` when a line is too long.
    pub fn parse(
        property: Property,
        text: &[u8],
        types: &ResidueTypes,
        log: &mut Vec<String>,
    ) -> GmxResult<Self> {
        let mut this = Self { property, entries: Vec::new() };
        let file = property.file_name();
        for (number, line) in content_lines(text).enumerate() {
            let (line, number) = (line?, number + 1);
            let values = || {
                let (residue, n) = scan_word(line, 31)?;
                let (atom, m) = scan_word(&line[n..], 31)?;
                let rest = &line[n + m..];
                let rest = &rest[crate::ctext::skip_space(rest)..];
                // At most 20 characters of the number are read.
                let (value, _) = scan_float(&rest[..rest.len().min(20)])?;
                let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
                Some((text(residue), text(atom), (value * property.factor()) as f32))
            };
            let Some((residue, atom, value)) = values() else {
                log.push(format!("WARNING: Error in file {file} at line {number} ignored"));
                continue;
            };
            // addProperty
            let (found, is_exact) = this.find(&residue, &atom, types);
            match found.filter(|_| is_exact) {
                Some(i) if this.entries[i].value == value => log.push(format!(
                    "Warning double identical entries for {residue} {atom} on line {number} in \
                     file {file}"
                )),
                Some(i) => {
                    log.push(format!(
                        "Warning double different entries {residue} {atom} on line {number} in \
                         file {file}\nUsing last entry"
                    ));
                    this.entries[i].value = value;
                }
                None => this.entries.push(Entry { atom, residue, value }),
            }
        }
        Ok(this)
    }

    /// The entry that fits best, and whether it is for exactly this atom (`findPropertyIndex`).
    fn find(&self, residue: &str, atom: &str, types: &ResidueTypes) -> (Option<usize>, bool) {
        let is_protein = types.type_of(residue).eq_ignore_ascii_case("Protein");
        let is_any_protein = residue == "AAA";
        let (mut found, mut best_atom, mut best_residue) = (None, NOT_FOUND, NOT_FOUND);
        for (i, entry) in self.entries.iter().enumerate() {
            let mut of_residue = fit(residue, &entry.residue);
            if of_residue == NOT_FOUND {
                of_residue = match entry.residue.as_str() {
                    "*" | "???" => ANY_RESIDUE,
                    "AAA" => ANY_PROTEIN,
                    _ => NOT_FOUND,
                };
            }
            let of_atom = fit(atom, &entry.atom);
            if of_atom > NOT_FOUND
                && of_residue > NOT_FOUND
                && ((of_atom > best_atom && of_residue >= best_residue)
                    || (of_residue > best_residue && of_atom >= best_atom))
            {
                (found, best_atom, best_residue) = (Some(i), of_atom, of_residue);
            }
        }
        let is_exact = best_atom == atom.len() as i64
            && (best_residue == residue.len() as i64
                || (best_residue == ANY_PROTEIN && is_any_protein)
                || (best_residue == ANY_RESIDUE && !is_protein && !is_any_protein));
        (found, is_exact)
    }

    /// The value for an atom, if there is one (`setAtomProperty`). A digit at the start of the
    /// name of the atom counts as its last character.
    #[must_use]
    pub fn get(&self, residue: &str, atom: &str) -> Option<f32> {
        let moved = atom
            .chars()
            .next()
            .filter(char::is_ascii_digit)
            .map(|digit| format!("{}{digit}", &atom[1..]));
        // Whether the fit is exact, for which the types are, does not matter.
        let (found, _) =
            self.find(residue, moved.as_deref().unwrap_or(atom), &ResidueTypes::default());
        found.map(|i| self.entries[i].value)
    }

    /// As [`get`](Self::get), with the default value of the property for unknown atoms.
    #[must_use]
    pub fn get_or_default(&self, residue: &str, atom: &str) -> f32 {
        self.get(residue, atom).unwrap_or(self.property.default_value())
    }

    /// The name of the first atom whose value is this number (`elementFromAtomNumber`).
    #[must_use]
    pub fn name_of_number(&self, number: i32) -> Option<&str> {
        let found = self.entries.iter().find(|e| e.value.round() == number as f32);
        found.map(|e| e.atom.as_str())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_longest_names_count() {
        let types = ResidueTypes::parse(b"ALA Protein\nSOL Water\n").unwrap();
        let text = b"; radii\n??? H 0.12\n* C 0.17\n??? Cl 0.175\nSOL MW 0\nAAA CB 0.2\n\
                     ALA CB 0.3\nbroken line\n??? H 0.12 again\n??? H 0.13\n";
        let mut log = Vec::new();
        let p = AtomProperties::parse(Property::Radius, text, &types, &mut log).unwrap();
        assert_eq!(log.len(), 3, "{log:?}");
        for (residue, atom, value) in [
            ("SOL", "HW1", Some(0.13)),
            ("SOL", "1HW", Some(0.13)),
            ("XYZ", "C1", Some(0.17)),
            ("XYZ", "Cl1", Some(0.175)),
            // The names of elements are compared with regard to case.
            ("XYZ", "CL", Some(0.17)),
            ("SOL", "MW", Some(0.0)),
            ("ALA", "CB", Some(0.3)),
            ("GLY", "CB1", Some(0.2)),
            ("SOL", "OW", None),
            ("SOL", "", None),
        ] {
            assert_eq!(p.get(residue, atom), value, "{residue} {atom}");
        }
        assert_eq!(p.get_or_default("SOL", "OW"), 0.14);
    }

    #[test]
    fn elements_have_numbers() {
        let text = b"??? H 1\n??? He 2\n??? C 6\n";
        let types = ResidueTypes::default();
        let p = AtomProperties::parse(Property::Element, text, &types, &mut Vec::new()).unwrap();
        assert_eq!((p.name_of_number(2), p.name_of_number(3)), (Some("He"), None));
        assert_eq!(p.get("???", "Cx"), Some(6.0));
    }
}
