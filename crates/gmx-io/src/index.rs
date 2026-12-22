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
// Ported from: src/gromacs/topology/index.cpp @ ee69e670
// Ported from: src/gromacs/topology/residuetypes.cpp @ ee69e670
// Ported from: src/gromacs/utility/strdb.cpp @ ee69e670

//! Index files (`.ndx`): named groups of atoms, the default groups GROMACS makes from
//! residue and atom names, and the lookup of a group by name.
//!
//! Tolerance class **T0**: the groups read, the default groups and the text written equal
//! those of GROMACS.
//!
//! # Differences from upstream
//!
//! * Everything upstream aborts on (`gmx_fatal`) is [`GmxError::InvalidInput`] here.
//! * A line longer than 4095 characters loses characters upstream, with a warning that data
//!   might be corrupted; it is an error here (F-42).
//! * Residue types are looked up by their exact name. Upstream's map ignores case when two
//!   names have the same hash, and with libstdc++ always while it has at most 20 entries;
//!   the database of GROMACS has more than 200 (F-45).
//! * Names of groups that are not UTF-8 are an error.
//! * The questions `make_ndx`-like tools ask (splitting groups by residue or atom name) are
//!   not ported.

use std::collections::HashMap;

use gmx_core::{GmxError, GmxResult};
use gmx_topology::Atoms;

use crate::ctext::{is_space, scan_word, skip_space, strtol};

/// Longest line `get_a_line` reads completely with the buffers upstream uses.
const MAX_LINE: usize = 4095;

/// A named group of atoms (`IndexGroup`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IndexGroup {
    /// Name, one word when read from a file.
    pub name: String,
    /// Atom indices, counted from 0. A file can hold any number, also numbers below 1:
    /// see [`IndexGroup::check`].
    pub atoms: Vec<i32>,
}

impl IndexGroup {
    fn new(name: &str, atoms: Vec<i32>) -> Self {
        Self { name: name.to_owned(), atoms }
    }

    /// Checks that all indices are those of atoms in a system of `num_atoms` atoms
    /// (`check_index`).
    ///
    /// # Errors
    /// `InvalidInput` naming the first index that is not.
    pub fn check(&self, num_atoms: usize) -> GmxResult<()> {
        for (i, &a) in self.atoms.iter().enumerate() {
            let what = match usize::try_from(a) {
                Err(_) => "is less than zero".to_owned(),
                Ok(a) if a >= num_atoms => {
                    format!("is larger than the number of atoms ({num_atoms})")
                }
                Ok(_) => continue,
            };
            return Err(GmxError::InvalidInput(format!(
                "{} atom number (index[{}]={}) {what}",
                self.name,
                i + 1,
                i64::from(a) + 1
            )));
        }
        Ok(())
    }
}

fn invalid(msg: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(msg.into())
}

fn text_of(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Lines without comments (`;` to the end of the line) and without blank lines
/// (`get_a_line`).
pub(crate) fn content_lines(text: &[u8]) -> impl Iterator<Item = GmxResult<&[u8]>> {
    text.split(|&b| b == b'\n').filter_map(|line| {
        if line.len() > MAX_LINE {
            return Some(Err(invalid(format!("a line is longer than {MAX_LINE} characters"))));
        }
        let end = line.iter().position(|&b| b == b';' || b == 0).unwrap_or(line.len());
        let line = &line[..end];
        (skip_space(line) < line.len()).then_some(Ok(line))
    })
}

/// The first word of the text up to a `]`, without the first `[` (`get_header`).
fn header(line: &[u8]) -> GmxResult<Option<String>> {
    let Some(open) = line.iter().position(|&b| b == b'[') else {
        return Ok(None);
    };
    let Some(close) = line[open..].iter().position(|&b| b == b']') else {
        return Err(invalid(format!("header is not terminated on line: '{}'", text_of(line))));
    };
    let mut line = line[..open + close].to_vec();
    line[open] = b' ';
    let Some((word, _)) = scan_word(&line, usize::MAX) else { return Ok(None) };
    let name = std::str::from_utf8(word)
        .map_err(|_| invalid(format!("The name of a group is not UTF-8: '{}'", text_of(word))))?;
    Ok(Some(name.to_owned()))
}

/// Reads an index file (`init_index`).
///
/// As upstream, only the first word of a header is the name, several groups can have one
/// name, and a word that is not a number reads as 0, which becomes index -1; use
/// [`IndexGroup::check`] before the indices are used.
///
/// # Errors
/// `InvalidInput` when a line comes before the first header, a header has no `]`, a
/// name is not UTF-8, or a line is too long.
pub fn read(text: &[u8]) -> GmxResult<Vec<IndexGroup>> {
    let mut groups: Vec<IndexGroup> = Vec::new();
    for line in content_lines(text) {
        let line = line?;
        if let Some(name) = header(line)? {
            groups.push(IndexGroup { name, atoms: Vec::new() });
            continue;
        }
        let Some(group) = groups.last_mut() else {
            return Err(invalid("The first header of your indexfile is invalid"));
        };
        let words = line.split(|&b| is_space(b)).filter(|w| !w.is_empty());
        group.atoms.extend(words.map(|w| (strtol(w).0 as i32).wrapping_sub(1)));
    }
    Ok(groups)
}

/// Writes groups as an index file (`write_index`), 15 atoms per line.
///
/// With `copy_after`, all groups are written a second time, named `…_copy`, with atom
/// numbers raised by that number of atoms: for systems of two equal halves.
#[must_use]
pub fn write(groups: &[IndexGroup], copy_after: Option<i32>) -> String {
    let mut out = String::new();
    let mut all = |suffix: &str, offset: i32| {
        for g in groups {
            out.push_str(&format!("[ {}{suffix} ]", g.name));
            for (k, a) in g.atoms.iter().enumerate() {
                out.push(if k % 15 == 0 { '\n' } else { ' ' });
                out.push_str(&format!("{:4}", a.wrapping_add(1).wrapping_add(offset)));
            }
            out.push('\n');
        }
    };
    all("", 0);
    if let Some(offset) = copy_after {
        all("_copy", offset);
    }
    out
}

/// Characters as the `_min` comparisons see them: upper case, without `-` and `_`.
fn minimal(name: &[u8]) -> impl Iterator<Item = (usize, u8)> {
    name.iter()
        .enumerate()
        .filter(|(_, b)| !matches!(b, b'-' | b'_'))
        .map(|(i, b)| (i, b.to_ascii_uppercase()))
}

/// `gmx_strncasecmp_min(a, b, n) == 0`: compares until the end of a name, or until `n`
/// characters of either have been read, `-` and `_` included.
fn same_start(a: &[u8], b: &[u8], n: usize) -> bool {
    let (mut a, mut b) = (minimal(a), minimal(b));
    loop {
        match (a.next(), b.next()) {
            (None, None) => return true,
            (Some((i, x)), Some((j, y))) if x == y => {
                if i + 1 >= n || j + 1 >= n {
                    return true;
                }
            }
            _ => return false,
        }
    }
}

/// Finds a group by name (`find_group`): the whole name, else its beginning, else any part
/// of it. Case, `-` and `_` make no difference, except that in the last step `-` and `_`
/// only stand for each other. `None` when no group matches.
///
/// # Errors
/// `InvalidInput` when the first of these steps that finds a group finds several.
pub fn find_group<S: AsRef<str>>(name: &str, groups: &[S]) -> GmxResult<Option<usize>> {
    let key = name.as_bytes();
    let part = |s: &[u8]| -> Vec<u8> {
        s.iter().map(|&b| if b == b'-' { b'_' } else { b.to_ascii_uppercase() }).collect()
    };
    let whole = |g: &[u8]| minimal(key).map(|c| c.1).eq(minimal(g).map(|c| c.1));
    let start = |g: &[u8]| same_start(key, g, key.len());
    let within = |g: &[u8]| {
        let (key, g) = (part(key), part(g));
        key.is_empty() || g.windows(key.len()).any(|w| w == key)
    };
    for step in 0..3 {
        let matches = |g: &[u8]| match step {
            0 => whole(g),
            1 => start(g),
            _ => within(g),
        };
        let mut found = (0..groups.len()).filter(|&i| matches(groups[i].as_ref().as_bytes()));
        match (found.next(), found.next()) {
            (None, _) => {}
            (first, None) => return Ok(first),
            _ => return Err(invalid(format!("Multiple groups '{name}' selected"))),
        }
    }
    Ok(None)
}

/// The kinds of residues (`residuetypes.dat`, `ResidueTypeMap`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResidueTypes(HashMap<String, String>);

impl ResidueTypes {
    /// Reads the database: a residue name and its type on every line. The first of several
    /// entries for one name counts.
    ///
    /// # Errors
    /// `InvalidInput` when a line has other than two words, or is too long.
    pub fn parse(text: &[u8]) -> GmxResult<Self> {
        let mut map = HashMap::new();
        for line in content_lines(text) {
            let mut rest = line?;
            let mut words = Vec::new();
            while let Some((word, n)) = scan_word(rest, 1000) {
                words.push(text_of(word));
                rest = &rest[n..];
                if words.len() == 3 {
                    break;
                }
            }
            let [name, kind] = <[String; 2]>::try_from(words).map_err(|_| {
                invalid("Incorrect number of columns (2 expected) for line in residuetypes.dat")
            })?;
            map.entry(name).or_insert(kind);
        }
        Ok(Self(map))
    }

    /// The type of a residue, `Other` when it is not in the database
    /// (`typeOfNamedDatabaseResidue`).
    #[must_use]
    pub fn type_of(&self, residue: &str) -> &str {
        self.get(residue).unwrap_or("Other")
    }

    /// The type of a residue, if it is in the database.
    #[must_use]
    pub fn get(&self, residue: &str) -> Option<&str> {
        self.0.get(residue).map(String::as_str)
    }

    /// Adds a residue, unless it is there already (`addResidue`).
    pub fn add(&mut self, residue: &str, kind: &str) {
        self.0.entry(residue.to_owned()).or_insert_with(|| kind.to_owned());
    }
}

/// How a default protein group is made from atom names.
struct ProteinGroup {
    name: &'static str,
    atom_names: &'static [&'static str],
    /// The group has the atoms that match none of the names.
    complement: bool,
    /// From this name on, atom names only have to begin with it.
    prefixes_from: usize,
}

const WHOLE: usize = usize::MAX;
const MAIN_CHAIN_H: [&str; 15] =
    ["N", "CA", "C", "O", "O1", "O2", "OC1", "OC2", "OT", "OXT", "H1", "H2", "H3", "H", "HN"];
const PROTEIN_GROUPS: [ProteinGroup; 10] = {
    const fn group(
        name: &'static str,
        atom_names: &'static [&'static str],
        complement: bool,
        prefixes_from: usize,
    ) -> ProteinGroup {
        ProteinGroup { name, atom_names, complement, prefixes_from }
    }
    [
        group("Protein", &[], true, WHOLE),
        group("Protein-H", &["H", "HN"], true, 0),
        group("C-alpha", &["CA"], false, WHOLE),
        group("Backbone", &["N", "CA", "C"], false, WHOLE),
        group(
            "MainChain",
            &["N", "CA", "C", "O", "O1", "O2", "OC1", "OC2", "OT", "OXT"],
            false,
            WHOLE,
        ),
        group(
            "MainChain+Cb",
            &["N", "CA", "CB", "C", "O", "O1", "O2", "OC1", "OC2", "OT", "OXT"],
            false,
            WHOLE,
        ),
        group("MainChain+H", &MAIN_CHAIN_H, false, WHOLE),
        group("SideChain", &MAIN_CHAIN_H, true, WHOLE),
        group("SideChain-H", &MAIN_CHAIN_H, true, 11),
        group(
            "Prot-Masses",
            &[
                "MN1", "MN2", "MCB1", "MCB2", "MCG1", "MCG2", "MCD1", "MCD2", "MCE1", "MCE2",
                "MNZ1", "MNZ2",
            ],
            true,
            WHOLE,
        ),
    ]
};

impl ProteinGroup {
    fn contains(&self, atom_name: &str) -> bool {
        // Digits before the name are skipped, as in 1HB.
        let name = atom_name.trim_start_matches(|c: char| c.is_ascii_digit()).as_bytes();
        let matches = self.atom_names.iter().enumerate().any(|(k, wanted)| {
            let wanted = wanted.as_bytes();
            if k < self.prefixes_from {
                name.eq_ignore_ascii_case(wanted)
            } else {
                name.len() >= wanted.len() && name[..wanted.len()].eq_ignore_ascii_case(wanted)
            }
        });
        self.complement != matches
    }
}

/// The groups GROMACS offers when there is no index file (`analyse`): the system, the
/// parts of a protein, water, ions, nucleic acids, and every kind of other residue.
///
/// # Errors
/// `InvalidInput` when an atom has no name or no residue.
pub fn default_groups(atoms: &Atoms, types: &ResidueTypes) -> GmxResult<Vec<IndexGroup>> {
    let n = i32::try_from(atoms.len()).map_err(|_| invalid("too many atoms"))?;
    let mut groups = vec![IndexGroup::new("System", (0..n).collect())];
    if atoms.resinfo.is_empty() {
        return Ok(groups);
    }
    let residue: Vec<usize> = atoms
        .atom
        .iter()
        .filter_map(|a| usize::try_from(a.resind).ok().filter(|&r| r < atoms.resinfo.len()))
        .collect();
    if residue.len() != atoms.len() || atoms.atomname.len() != atoms.len() {
        return Err(invalid("an atom without a name or a residue"));
    }
    let kind: Vec<&str> = atoms.resinfo.iter().map(|r| types.type_of(&r.name)).collect();
    let is = |r: usize, wanted: &str| kind[r].eq_ignore_ascii_case(wanted);
    let select = |wanted: &dyn Fn(usize) -> bool| -> Vec<i32> {
        (0..n).filter(|&a| wanted(residue[a as usize])).collect()
    };
    let part = |v: &[i32]| !v.is_empty() && v.len() < atoms.len();

    let mut categories: Vec<&str> = Vec::new();
    for k in &kind {
        if !categories.contains(k) {
            categories.push(k);
        }
    }
    let mut others_done = false;
    for category in categories {
        let members = select(&|r| is(r, category));
        if members.is_empty() {
            continue;
        }
        let named = |names: &[&str]| names.iter().any(|n| category.eq_ignore_ascii_case(n));
        if named(&["Protein"]) {
            for (k, group) in PROTEIN_GROUPS.iter().enumerate() {
                let atoms: Vec<i32> = members
                    .iter()
                    .copied()
                    .filter(|&a| group.contains(&atoms.atomname[a as usize]))
                    .collect();
                // The last group is left out when it equals an earlier one. That is meant to
                // be "Protein", but it is the group before it (F-43).
                let last = k + 1 == PROTEIN_GROUPS.len();
                if last && groups[groups.len() - 1 - k].atoms == atoms {
                    continue;
                }
                groups.push(IndexGroup::new(group.name, atoms));
            }
            let others = select(&|r| !is(r, "Protein"));
            if part(&others) {
                groups.push(IndexGroup::new("non-Protein", others));
            }
        } else if named(&["Water"]) {
            groups.push(IndexGroup::new(category, members.clone()));
            groups.push(IndexGroup::new("SOL", members));
            let others = select(&|r| !is(r, "Water"));
            if part(&others) {
                groups.push(IndexGroup::new("non-Water", others));
            }
        } else if named(&["Ion", "RNA", "DNA"]) {
            groups.push(IndexGroup::new(category, members));
        } else if !others_done {
            groups.push(IndexGroup::new(category, members));
            others_done = true;
            // One group for every residue name that is no polymer or water; ions too.
            let other = |r: usize| !["Protein", "DNA", "RNA", "Water"].iter().any(|k| is(r, k));
            let mut names: Vec<&str> = Vec::new();
            for &r in residue.iter().filter(|&&r| other(r)) {
                let name = atoms.resinfo[r].name.as_str();
                if !names.contains(&name) {
                    names.push(name);
                }
            }
            for name in names {
                groups.push(IndexGroup::new(name, select(&|r| atoms.resinfo[r].name == name)));
            }
        }
    }

    // The last group of each name counts.
    let last = |name: &str| groups.iter().rev().find(|g| g.name.eq_ignore_ascii_case(name));
    if let (Some(water), Some(ion)) = (last("Water"), last("Ion"))
        && !water.atoms.is_empty()
        && !ion.atoms.is_empty()
    {
        let both = [&water.atoms[..], &ion.atoms[..]].concat();
        groups.push(IndexGroup::new("Water_and_ions", both));
    }
    Ok(groups)
}
