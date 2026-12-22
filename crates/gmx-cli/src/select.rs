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
// Ported from: src/gromacs/topology/index.cpp @ ee69e670

//! Asking for groups of atoms: what `get_index` does for the commands.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use gmx_core::{GmxError, GmxResult};
use gmx_io::atom_properties::{AtomProperties, Property};
use gmx_io::index::{self, IndexGroup, ResidueTypes};
use gmx_topology::Atoms;

use crate::mdrun::failed;
use crate::options::say;

/// The directories with force fields and other data of GROMACS, from `GMXLIB`.
pub(crate) fn library() -> Vec<PathBuf> {
    std::env::var_os("GMXLIB")
        .map(|v| std::env::split_paths(&v).filter(|p| !p.as_os_str().is_empty()).collect())
        .unwrap_or_default()
}

/// The path of a file of the library, which the current directory can also have.
pub(crate) fn library_file(name: &Path) -> GmxResult<PathBuf> {
    let here = Some(name.to_path_buf());
    let found = here.into_iter().chain(library().iter().map(|d| d.join(name))).find(|p| p.exists());
    found.ok_or_else(|| {
        let name = name.display();
        GmxError::FileIo(format!(
            "Library file {name} not found in the current directory and those in GMXLIB"
        ))
    })
}

fn read(path: &Path) -> GmxResult<Vec<u8>> {
    std::fs::read(path).map_err(failed("read", path))
}

/// The types of residues in the library.
pub(crate) fn residue_types() -> GmxResult<ResidueTypes> {
    ResidueTypes::parse(&read(&library_file(Path::new("residuetypes.dat"))?)?)
}

/// A property of atoms in the library.
pub(crate) fn atom_property(
    property: Property,
    types: &ResidueTypes,
    log: &mut Vec<String>,
) -> GmxResult<AtomProperties> {
    let text = read(&library_file(Path::new(property.file_name()))?)?;
    AtomProperties::parse(property, &text, types, log)
}

/// The groups in an index file, or without one the default groups of the atoms.
///
/// # Errors
/// A file is missing or has mistakes.
pub fn groups(file: Option<&Path>, atoms: &Atoms) -> GmxResult<Vec<IndexGroup>> {
    match file {
        Some(file) => index::read(&read(file)?),
        None => index::default_groups(atoms, &residue_types()?),
    }
}

/// The next word of the input; words can share a line, and blank lines are skipped.
fn word(input: &mut dyn BufRead) -> GmxResult<String> {
    let failed = |e| GmxError::FileIo(format!("cannot read the name of a group: {e}"));
    let mut out = Vec::new();
    loop {
        let data = input.fill_buf().map_err(failed)?;
        let Some(&byte) = data.first() else { break };
        if byte.is_ascii_whitespace() && !out.is_empty() {
            break;
        }
        input.consume(1);
        if !byte.is_ascii_whitespace() {
            out.push(byte);
        }
    }
    if out.is_empty() {
        return Err(GmxError::InvalidInput("Cannot read from input".into()));
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// The number at the start of a word, if all of the word is one or it is not zero (`strtol`).
fn number(word: &str) -> Option<i64> {
    let digits = word.strip_prefix(['-', '+']).unwrap_or(word);
    let end = digits.bytes().take_while(u8::is_ascii_digit).count();
    let value = digits[..end].parse::<i64>().unwrap_or(if end == 0 { 0 } else { i64::MAX });
    let value = if word.starts_with('-') { -value } else { value };
    (value != 0 || (end > 0 && end == digits.len())).then_some(value)
}

/// Shows the groups and reads the name or number of one from `input`, until there is such a
/// group. A single group is taken without a question.
///
/// # Errors
/// There are no groups, or the input ends.
pub fn select<'a>(
    groups: &'a [IndexGroup],
    input: &mut dyn BufRead,
    messages: &mut dyn Write,
) -> GmxResult<&'a IndexGroup> {
    for (i, g) in groups.iter().enumerate() {
        let text = format!("Group {i:5} ({:>15}) has {:5} elements\n", g.name, g.atoms.len());
        say(messages, &text)?;
    }
    match groups {
        [] => return Err(GmxError::InvalidInput("Error: no groups in indexfile".into())),
        [one] => {
            say(messages, "There is one group in the index\n")?;
            return Ok(one);
        }
        _ => {}
    }
    let names: Vec<&str> = groups.iter().map(|g| g.name.as_str()).collect();
    loop {
        say(messages, "Select a group: ")?;
        let word = word(input)?;
        let found = match number(&word) {
            Some(n) => usize::try_from(n).ok(),
            None => index::find_group(&word, &names)?,
        };
        if let Some((i, group)) = found.and_then(|i| Some((i, groups.get(i)?))) {
            say(messages, &format!("Selected {i}: '{}'\n", group.name))?;
            return Ok(group);
        }
        say(messages, &format!("Error: No such group '{word}'\n"))?;
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn groups_are_selected_by_name_and_number() {
        let group = |name: &str| IndexGroup { name: name.into(), atoms: vec![0] };
        let groups = ["System", "Protein", "SOL", "2x"].map(group);
        let choose = |text: &str| {
            let chosen = select(&groups, &mut text.as_bytes(), &mut Vec::new());
            chosen.map(|g| g.name.clone())
        };
        for (text, name) in [
            ("0", "System"),
            ("\n\n 2 1\n", "SOL"),
            ("sol\n", "SOL"),
            ("prot\n", "Protein"),
            // A number at the start counts, unless it is zero.
            ("2x\n", "SOL"),
            ("7 -1 nothing 0x 1\n", "Protein"),
            ("+1", "Protein"),
        ] {
            assert_eq!(choose(text).unwrap(), name, "{text:?}");
        }
        assert!(choose("9\n").is_err());
        assert!(choose("").is_err());
        let one = select(&groups[..1], &mut &b""[..], &mut Vec::new());
        assert_eq!(one.unwrap().name, "System");
        assert!(select(&[], &mut &b"0"[..], &mut Vec::new()).is_err());
    }
}
