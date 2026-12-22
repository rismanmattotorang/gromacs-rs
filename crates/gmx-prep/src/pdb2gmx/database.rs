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
// Ported from: src/gromacs/gmxpreprocess/fflibutil.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/extendableforcefield.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/resall.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/hackblock.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/h_db.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/ter_db.cpp @ ee69e670

//! The files of a force field that say how residues are built: atom types with their masses
//! (`.atp`), residues (`.rtp`), hydrogens (`.hdb`) and termini (`.tdb`).
//!
//! # Differences from GROMACS
//! * A word or a line that is longer than the buffer that GROMACS reads it into is an error.
//! * Bytes that are not UTF-8 are replaced.
//! * If a residue is in the hydrogen databases twice, the first one counts. In GROMACS that
//!   depends on the C++ library.
//!
//! As in GROMACS, the last line of a termini database is not read unless it ends in a newline,
//! and a file with atom types must not end in a blank line.

use std::path::{Path, PathBuf};

use gmx_core::{GmxResult, RVec};
use gmx_io::ctext::{is_space, scan_float, scan_int, scan_word, skip_space};
use gmx_topology::ParticleType;
use gmx_topology::ifunc::MAX_FORCE_PARAM;

use super::dialog::Dialog;
use super::invalid;
use crate::types::{AtomType, AtomTypes, NOT_SET};

/// The size of the buffer for a line (`STRLEN`).
pub(super) const LINE_SIZE: usize = 4096;

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// A force field: a directory with files.
#[derive(Debug, Clone)]
pub struct ForceField {
    dir: PathBuf,
}

impl ForceField {
    /// The force field in a directory.
    #[must_use]
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    /// Its directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The path of one of its files, if it exists (`findSinglePath`).
    #[must_use]
    pub fn find(&self, name: &str) -> Option<PathBuf> {
        Some(self.dir.join(name)).filter(|p| p.exists())
    }

    /// Its files with names that end in `ending`, in alphabetical order
    /// (`findAllPathsEndingWith`).
    ///
    /// # Errors
    /// Those of reading the directory.
    pub fn files(&self, ending: &str) -> GmxResult<Vec<PathBuf>> {
        let names = file_names(&self.dir, ending)
            .map_err(|e| invalid(format!("Cannot read '{}': {e}", self.dir.display())))?;
        Ok(names.iter().map(|n| self.dir.join(n)).collect())
    }
}

/// The names in a directory that end in `ending`, in alphabetical order
/// (`enumerateFilesWithExtension`).
pub(super) fn file_names(dir: &Path, ending: &str) -> std::io::Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        if let Ok(name) = entry?.file_name().into_string()
            && name.ends_with(ending)
        {
            names.push(name);
        }
    }
    names.sort_unstable();
    Ok(names)
}

/// The name of a file without directory and ending (`fflib_filename_base`).
fn base_name(path: &Path) -> String {
    path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

pub(super) fn read_file(path: &Path) -> GmxResult<String> {
    std::fs::read(path)
        .map(|b| text(&b))
        .map_err(|e| invalid(format!("Cannot read '{}': {e}", path.display())))
}

/// Lines of a file as `get_a_line` gives them: without comments and blank ones. The end of
/// the file is known only once a read went beyond it, as with `feof`.
pub(super) struct Lines<'a> {
    rest: &'a [u8],
    /// The line read last. At the end of the file, what was left of the last blank line.
    pub line: String,
    /// Whether the end of the file was seen.
    pub at_end: bool,
}

impl<'a> Lines<'a> {
    pub(super) fn new(text: &'a str) -> Self {
        Self { rest: text.as_bytes(), line: String::new(), at_end: false }
    }

    /// Reads the next line; false if there is none.
    pub(super) fn next(&mut self) -> GmxResult<bool> {
        loop {
            if self.rest.is_empty() {
                self.at_end = true;
                return Ok(false);
            }
            let newline = self.rest.iter().position(|b| *b == b'\n');
            let line = &self.rest[..newline.unwrap_or(self.rest.len())];
            if line.len() >= LINE_SIZE {
                return Err(invalid(format!("a line is longer than {LINE_SIZE} characters")));
            }
            self.at_end = newline.is_none();
            self.rest = newline.map_or(&[], |n| &self.rest[n + 1..]);
            let end = line.iter().position(|b| matches!(b, b';' | 0)).unwrap_or(line.len());
            self.line = text(&line[..end]);
            if skip_space(self.line.as_bytes()) < self.line.len() {
                return Ok(true);
            }
        }
    }

    /// The first word of the line up to a `]`, without the first `[` (`get_header`).
    pub(super) fn header(&self) -> GmxResult<Option<String>> {
        let Some((before, after)) = self.line.split_once('[') else { return Ok(None) };
        let Some((inside, _)) = after.split_once(']') else {
            return Err(invalid(format!("header is not terminated on line:\n'{}'", self.line)));
        };
        Ok(Words::new(&format!("{before} {inside}")).next())
    }
}

/// The words of a line (`sscanf` with `%s`).
pub(super) struct Words<'a>(&'a [u8]);

impl<'a> Words<'a> {
    pub(super) fn new(line: &'a str) -> Self {
        Self(line.as_bytes())
    }

    /// The next word as an integer; none, and nothing is read, if it does not begin as one.
    pub(super) fn int(&mut self) -> Option<i32> {
        let (value, n) = scan_int(self.0)?;
        self.0 = &self.0[n..];
        Some(value)
    }

    /// The same for a real number.
    pub(super) fn float(&mut self) -> Option<f64> {
        let (value, n) = scan_float(self.0)?;
        self.0 = &self.0[n..];
        Some(value)
    }

    /// What is left, without spaces before it, and spaces and tabs after it.
    pub(super) fn rest(&self) -> String {
        let rest = &self.0[skip_space(self.0)..];
        text(rest).trim_end_matches([' ', '\t']).to_owned()
    }
}

impl Iterator for Words<'_> {
    type Item = String;

    fn next(&mut self) -> Option<String> {
        let (word, n) = scan_word(self.0, usize::MAX)?;
        self.0 = &self.0[n..];
        Some(text(word))
    }
}

/// Reads the atom types and their masses (`read_atype`).
///
/// # Errors
/// `InvalidInput` for a line without a name and a mass, a file that ends in a blank line, and
/// if there is no such file.
pub fn read_atom_types(force_field: &ForceField) -> GmxResult<AtomTypes> {
    let files = force_field.files(".atp")?;
    if files.is_empty() {
        return Err(invalid(format!(
            "Could not find any files ending on '.atp' in the force field directory '{}'",
            force_field.dir.display()
        )));
    }
    let mut types = AtomTypes::default();
    for file in &files {
        let contents = read_file(file)?;
        let mut last = "";
        for line in contents.lines() {
            if line.len() + 2 > LINE_SIZE {
                return Err(invalid(format!("a line in '{}' is too long", file.display())));
            }
            let line = line.split(['\r', ';', '\0']).next().unwrap_or_default();
            last = line.trim_matches(|c| u8::try_from(c).is_ok_and(is_space));
            if !last.is_empty() {
                add_atom_type(&mut types, last)?;
            }
        }
        if last.is_empty() {
            return Err(invalid(format!(
                "Invalid atomtype format: '{}' has no atom type on its last line",
                file.display()
            )));
        }
    }
    Ok(types)
}

fn add_atom_type(types: &mut AtomTypes, line: &str) -> GmxResult<()> {
    let mut words = Words::new(line);
    let (Some(name), Some(mass)) = (words.next(), words.float()) else {
        return Err(invalid(format!("Invalid atomtype format: '{line}'")));
    };
    types.add(AtomType {
        name,
        mass: mass as f32,
        charge: 0.0,
        ptype: ParticleType::Atom,
        params: [NOT_SET; MAX_FORCE_PARAM],
        bond_type: 0,
        atomic_number: 0,
    });
    Ok(())
}

/// Kinds of interactions between atoms of residues (`BondedTypes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BondedKind {
    /// Bonds.
    Bonds,
    /// Angles.
    Angles,
    /// Proper dihedrals.
    ProperDihedrals,
    /// Improper dihedrals.
    ImproperDihedrals,
    /// Exclusions.
    Exclusions,
    /// Correction maps.
    Cmap,
}

impl BondedKind {
    /// All of them.
    pub const ALL: [Self; 6] = [
        Self::Bonds,
        Self::Angles,
        Self::ProperDihedrals,
        Self::ImproperDihedrals,
        Self::Exclusions,
        Self::Cmap,
    ];

    /// The name in the files.
    #[must_use]
    pub fn name(self) -> &'static str {
        ["bonds", "angles", "dihedrals", "impropers", "exclusions", "cmap"][self as usize]
    }

    /// How many atoms take part.
    #[must_use]
    pub fn num_atoms(self) -> usize {
        [2, 3, 4, 4, 2, 5][self as usize]
    }
}

/// An interaction between atoms of a residue and its neighbours (`BondedInteraction`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bonded {
    /// The names; those from the previous and next residue begin with `-` and `+`.
    pub atoms: Vec<String>,
    /// The parameters, or the macro for them.
    pub params: String,
    /// Whether it is used already.
    pub matched: bool,
}

impl Bonded {
    /// Whether the name of an atom begins with `c` (`contains_char`).
    fn has_prefix(&self, c: char) -> bool {
        self.atoms.iter().any(|a| a.starts_with(c))
    }

    /// Whether it has the same atoms, in this or the other order.
    fn is_between_same(&self, other: &Self) -> bool {
        self.atoms == other.atoms || self.atoms.iter().eq(other.atoms.iter().rev())
    }
}

/// Interactions of one kind (`BondedInteractionList`).
#[derive(Debug, Clone, Default)]
pub struct BondedList {
    /// The function type.
    pub function: i32,
    /// The interactions.
    pub list: Vec<Bonded>,
}

/// Interactions of all kinds.
#[derive(Debug, Clone, Default)]
pub struct BondedLists([BondedList; 6]);

impl std::ops::Index<BondedKind> for BondedLists {
    type Output = BondedList;

    fn index(&self, kind: BondedKind) -> &BondedList {
        &self.0[kind as usize]
    }
}

impl std::ops::IndexMut<BondedKind> for BondedLists {
    fn index_mut(&mut self, kind: BondedKind) -> &mut BondedList {
        &mut self.0[kind as usize]
    }
}

impl BondedLists {
    /// Adds those of `other`, but not between atoms that already had one
    /// (`mergeBondedInteractionList`). Leaves out those with the previous residue, the next
    /// one, or both, and tells if there was a bond among them.
    pub(super) fn merge(&mut self, other: &Self, no_previous: bool, no_next: bool) -> bool {
        let mut has_removed_bonds = false;
        for kind in BondedKind::ALL {
            let into = &mut self[kind].list;
            let start = into.len();
            for new in &other[kind].list {
                if into[..start].iter().any(|b| new.is_between_same(b)) {
                    continue;
                }
                if (no_previous && new.has_prefix('-')) || (no_next && new.has_prefix('+')) {
                    has_removed_bonds |= kind == BondedKind::Bonds;
                } else {
                    into.push(new.clone());
                }
            }
        }
        has_removed_bonds
    }
}

/// What an atom of a building block is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtomEntry {
    /// Its type.
    pub type_: usize,
    /// Its mass (u).
    pub mass: f32,
    /// Its charge (e).
    pub charge: f32,
}

/// A residue as the force field knows it (`PreprocessResidue`).
#[derive(Debug, Clone)]
pub struct BuildingBlock {
    /// Its name.
    pub name: String,
    /// The name of its file, without the ending.
    pub file: String,
    /// The names of its atoms, and what they are.
    pub atoms: Vec<(String, AtomEntry)>,
    /// Whether all dihedrals over a bond are kept.
    pub keep_all_dihedrals: bool,
    /// How many bonds away atoms are excluded.
    pub num_excluded_bonds: i32,
    /// Whether two hydrogens can be a 1-4 pair.
    pub hydrogen_pairs: bool,
    /// Whether an improper dihedral removes the proper ones over the same bond.
    pub impropers_replace_dihedrals: bool,
    /// Whether structures get the names of building blocks for their residues.
    pub renames_residues: bool,
    /// The interactions.
    pub bonded: BondedLists,
}

impl BuildingBlock {
    /// The index of an atom, by a name in any case.
    #[must_use]
    pub fn find(&self, name: &str) -> Option<usize> {
        self.atoms.iter().position(|(n, _)| n.eq_ignore_ascii_case(name))
    }
}

/// Whether `text` begins with the first `n` letters of `source`, in any case
/// (`equalCaseInsensitive` with a length).
pub(super) fn equal_start(source: &str, text: &str, n: usize) -> bool {
    match source.as_bytes().get(..n) {
        None => source.eq_ignore_ascii_case(text),
        Some(start) => text.as_bytes().get(..n).is_some_and(|t| t.eq_ignore_ascii_case(start)),
    }
}

/// What a file with building blocks says for all of them.
fn defaults(lines: &mut Lines, path: &Path, log: &mut Dialog) -> GmxResult<BuildingBlock> {
    let mut block = BuildingBlock {
        name: String::new(),
        file: base_name(path),
        atoms: Vec::new(),
        keep_all_dihedrals: false,
        num_excluded_bonds: 3,
        hydrogen_pairs: true,
        impropers_replace_dihedrals: true,
        renames_residues: false,
        bonded: BondedLists::default(),
    };
    for (kind, function) in BondedKind::ALL.into_iter().zip([1, 1, 1, 2, 1, 1]) {
        block.bonded[kind].function = function;
    }
    lines.next()?;
    let header = lines
        .header()?
        .ok_or_else(|| invalid(format!("in .rtp file at line:\n{}\n", lines.line)))?;
    if !equal_start("bondedtypes", &header, 5) {
        log.say(&format!(
            "Reading .rtp file '{}' without '[ bondedtypes ]' directive, with the default ones",
            path.display()
        ))?;
        return Ok(block);
    }
    lines.next()?;
    let mut words = Words::new(&lines.line);
    let numbers: Vec<i32> = std::iter::from_fn(|| words.int()).take(9).collect();
    if numbers.len() < 4 {
        return Err(invalid(format!(
            "need 4 to 8 parameters in the header of .rtp file {} at line:\n{}\n",
            path.display(),
            lines.line
        )));
    }
    for (kind, function) in BondedKind::ALL.into_iter().zip(&numbers[..4]) {
        block.bonded[kind].function = *function;
    }
    let flag = |i: usize, default| numbers.get(i).map_or(default, |v| *v != 0);
    block.keep_all_dihedrals = flag(4, false);
    block.num_excluded_bonds = numbers.get(5).copied().unwrap_or(3);
    block.hydrogen_pairs = flag(6, true);
    block.impropers_replace_dihedrals = flag(7, true);
    block.renames_residues = flag(8, false);
    lines.next()?;
    Ok(block)
}

/// Reads the atoms of a building block (`read_atoms`).
fn read_atoms(block: &mut BuildingBlock, lines: &mut Lines, types: &AtomTypes) -> GmxResult<bool> {
    block.atoms.clear();
    while lines.next()? && !lines.line.contains('[') {
        let mut words = Words::new(&lines.line);
        let (Some(name), Some(type_name), Some(charge), Some(_)) =
            (words.next(), words.next(), words.float(), words.int())
        else {
            return Ok(false);
        };
        let type_ = types.find(&type_name).ok_or_else(|| {
            invalid(format!(
                "Atom type {type_name} (residue {}) not found in atomtype database",
                block.name
            ))
        })?;
        let mass = types.get(type_)?.mass;
        block.atoms.push((name, AtomEntry { type_, mass, charge: charge as f32 }));
    }
    Ok(true)
}

/// Reads interactions of a building block (`read_bondeds`).
fn read_bonded(list: &mut BondedList, kind: BondedKind, lines: &mut Lines) -> GmxResult<bool> {
    while lines.next()? && !lines.line.contains('[') {
        let mut words = Words::new(&lines.line);
        let atoms: Vec<String> = words.by_ref().take(kind.num_atoms()).collect();
        if atoms.len() < kind.num_atoms() {
            return Ok(false);
        }
        list.list.push(Bonded { atoms, params: words.rest(), matched: false });
    }
    Ok(true)
}

/// Adds the building blocks of a file to those of others, and sorts them
/// (`readResidueDatabase`). `can_override` keeps the first of two with one name from
/// different files.
///
/// # Errors
/// `InvalidInput` for lines that do not fit, atom types that are not known, building blocks
/// without atoms, and names that are in it twice.
pub fn read_building_blocks(
    path: &Path,
    blocks: &mut Vec<BuildingBlock>,
    types: &AtomTypes,
    can_override: bool,
    log: &mut Dialog,
) -> GmxResult<()> {
    let contents = read_file(path)?;
    let mut lines = Lines::new(&contents);
    let defaults = defaults(&mut lines, path, log)?;
    let num_old = blocks.len();
    while !lines.at_end {
        let mut block = defaults.clone();
        block.name = lines
            .header()?
            .ok_or_else(|| invalid(format!("in .rtp file at line:\n{}\n", lines.line)))?;
        lines.next()?;
        loop {
            let header = lines.header()?;
            let kind = BondedKind::ALL.into_iter().find(|k| header.as_deref() == Some(k.name()));
            let is_right = match (header, kind) {
                (None, _) => false,
                (Some(_), Some(kind)) => read_bonded(&mut block.bonded[kind], kind, &mut lines)?,
                (Some(h), None) if equal_start("atoms", &h, 5) => {
                    read_atoms(&mut block, &mut lines, types)?
                }
                (Some(_), None) => break,
            };
            if !is_right {
                return Err(invalid(format!(
                    "in .rtp file in residue {} at line:\n{}\n",
                    block.name, lines.line
                )));
            }
            if lines.at_end {
                break;
            }
        }
        if block.atoms.is_empty() {
            return Err(invalid(format!(
                "No atoms found in .rtp file in residue {}\n",
                block.name
            )));
        }
        let Some(i) = blocks.iter().position(|b| b.name.eq_ignore_ascii_case(&block.name)) else {
            blocks.push(block);
            continue;
        };
        let place = path.display();
        if i >= num_old {
            return Err(invalid(format!("Found a second entry for '{}' in '{place}'", block.name)));
        }
        if !can_override {
            return Err(invalid(format!(
                "Found rtp entries for '{}' in both '{}' and '{place}'. If you want the first \
                 definition to override the second one, set the -rtpo option of pdb2gmx.",
                block.name, blocks[i].file
            )));
        }
        log.say(&format!(
            "Found another rtp entry for '{}' in '{place}', ignoring this entry and keeping the \
             one from '{}.rtp'",
            block.name, blocks[i].file
        ))?;
    }
    blocks.sort_by_key(|b| b.name.to_ascii_uppercase());
    Ok(())
}

/// How many letters two names share if they differ only in a sign at the end of one of them
/// (`neq_str_sign`).
fn equal_but_sign(a: &str, b: &str) -> usize {
    let (short, long) = if a.len() < b.len() { (a, b) } else { (b, a) };
    let is_like = long.len() == short.len() + 1
        && long.ends_with(['+', '-'])
        && long.as_bytes()[..short.len()].eq_ignore_ascii_case(short.as_bytes());
    if is_like { short.len() } else { 0 }
}

/// The building block for a residue name: the one with that name, or else the only one that
/// differs from it by a sign (`searchResidueDatabase`, `getDatabaseEntry`).
///
/// # Errors
/// `InvalidInput` if there is none, or more than one.
pub fn find_building_block<'a>(
    name: &str,
    blocks: &'a [BuildingBlock],
    log: &mut Dialog,
) -> GmxResult<&'a BuildingBlock> {
    if let Some(block) = blocks.iter().find(|b| b.name.eq_ignore_ascii_case(name)) {
        return Ok(block);
    }
    let mut length = 1;
    let mut best: Vec<&BuildingBlock> = Vec::new();
    for block in blocks {
        let n = equal_but_sign(name, &block.name);
        if n > length {
            best.clear();
        }
        if n >= length {
            length = n;
            best.push(block);
        }
    }
    match best[..] {
        [] => Err(invalid(format!("Residue '{name}' not found in residue topology database"))),
        [block] => {
            log.say(&format!(
                "'{name}' not found in residue topology database, trying to use '{}'",
                block.name
            ))?;
            Ok(block)
        }
        _ => {
            let names: Vec<&str> = best.iter().map(|b| b.name.as_str()).collect();
            Err(invalid(format!(
                "Residue '{name}' not found in residue topology database, looks a bit like {}",
                names.join(" or ")
            )))
        }
    }
}

/// What a [`Patch`] does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchKind {
    /// Adds atoms.
    Add,
    /// Removes an atom.
    Delete,
    /// Renames an atom, and changes what it is.
    Replace,
}

/// A change to the atoms of a residue (`MoleculePatch`).
#[derive(Debug, Clone, Default)]
pub struct Patch {
    /// How many atoms are added.
    pub count: usize,
    /// The name of the atom to remove or replace, else empty.
    pub old_name: String,
    /// The name of the new atom, or what the names of several begin with; else empty.
    pub new_name: String,
    /// What the new atom is, if the file says so.
    pub atom: Option<AtomEntry>,
    /// The way to place atoms, from 1 on; 0 if it adds none.
    pub geometry: usize,
    /// The names of the atoms that they are placed by.
    pub control: Vec<String>,
    /// The atom of the structure that is this one already.
    pub(super) present: Option<usize>,
    /// Where the new atom is (nm).
    pub(super) x: Option<RVec>,
}

impl Patch {
    /// What it does.
    #[must_use]
    pub fn kind(&self) -> PatchKind {
        match (self.old_name.is_empty(), self.new_name.is_empty()) {
            (true, _) => PatchKind::Add,
            (false, true) => PatchKind::Delete,
            (false, false) => PatchKind::Replace,
        }
    }

    /// The first atom that new ones are placed by.
    pub(super) fn anchor(&self) -> &str {
        self.control.first().map_or("", String::as_str)
    }
}

/// Changes to a residue (`MoleculePatchDatabase`).
#[derive(Debug, Clone, Default)]
pub struct PatchBlock {
    /// The name of the residue or terminus.
    pub name: String,
    /// The name of its file, without the ending.
    pub file: String,
    /// The changes to atoms.
    pub patches: Vec<Patch>,
    /// Interactions that take the place of those of the residue.
    pub bonded: BondedLists,
}

/// How many atoms each way to place new ones needs.
const NUM_CONTROL: [usize; 12] = [0, 3, 3, 3, 3, 4, 3, 1, 3, 3, 1, 1];

/// Reads a line on how to add atoms (`read_ab`).
fn read_addition(line: &str, path: &Path) -> GmxResult<Patch> {
    let place = path.display();
    let mut words = Words::new(line);
    let (Some(count), Some(geometry), Some(name)) = (words.int(), words.int(), words.next()) else {
        return Err(invalid(format!("wrong format in input file {place} on line\n{line}\n")));
    };
    let control: Vec<String> = words.take(4).collect();
    if control.is_empty() {
        return Err(invalid(format!("wrong format in input file {place} on line\n{line}\n")));
    }
    if name.len() > 31 || control.iter().any(|c| c.len() > 11) {
        return Err(invalid(format!("A name in {place} is too long on line\n{line}\n")));
    }
    let num_control = usize::try_from(geometry)
        .ok()
        .filter(|g| *g > 0)
        .and_then(|g| NUM_CONTROL.get(g).copied())
        .ok_or_else(|| {
            invalid(format!(
                "Error in hdb file {place}:\nH-type should be in 1-{}. Offending line:\n{line}",
                NUM_CONTROL.len() - 1
            ))
        })?;
    if control.len() != num_control {
        return Err(invalid(format!(
            "Error in hdb file {place}:\nWrong number of control atoms ({} instead of \
             {num_control}) on line:\n{line}\n",
            control.len()
        )));
    }
    Ok(Patch {
        count: usize::try_from(count).unwrap_or(0),
        new_name: name,
        geometry: geometry as usize,
        control,
        ..Patch::default()
    })
}

/// Reads the hydrogens of all residues, sorted by name (`read_h_db`).
///
/// # Errors
/// `InvalidInput` for lines that do not fit.
pub fn read_hydrogens(force_field: &ForceField) -> GmxResult<Vec<PatchBlock>> {
    let mut blocks = Vec::new();
    for path in force_field.files(".hdb")? {
        let contents = read_file(&path)?;
        let mut lines = contents.split_inclusive('\n');
        let clean = |line: &str| -> GmxResult<String> {
            if line.len() + 1 >= LINE_SIZE || line.contains('\0') {
                return Err(invalid(format!("a line in '{}' is too long", path.display())));
            }
            Ok(line.split(['\n', '\r']).next().unwrap_or_default().to_owned())
        };
        while let Some(line) = lines.next() {
            let line = clean(line)?;
            let mut words = Words::new(&line);
            let Some(name) = words.next() else { continue };
            let count = words.int().unwrap_or(0);
            let mut patches = Vec::new();
            for i in 0..count {
                let line = lines.next().ok_or_else(|| {
                    invalid(format!(
                        "Expected {count} lines of hydrogens, found only {i} while reading \
                         Hydrogen Database {} residue {name}",
                        path.display()
                    ))
                })?;
                patches.push(read_addition(&clean(line)?, &path)?);
            }
            blocks.push(PatchBlock {
                name,
                file: base_name(&path),
                patches,
                bonded: BondedLists::default(),
            });
        }
    }
    blocks.sort_by_key(|b| b.name.to_ascii_uppercase());
    Ok(blocks)
}

/// Reads what an atom of a terminus is, and its new name (`read_atom`).
fn read_terminus_atom(
    mut words: Words,
    is_added: bool,
    types: &AtomTypes,
    line: &str,
) -> GmxResult<(Option<String>, AtomEntry)> {
    let mut items: Vec<String> = words.by_ref().take(5).collect();
    if !is_added && items.len() == 4 && items[1].starts_with(|c: char| c.is_ascii_digit()) {
        items.truncate(3);
    }
    if !(3..=4).contains(&items.len()) || items.iter().any(|i| i.len() > 29) {
        return Err(invalid(format!(
            "Reading Termini Database: expected 3 or 4 items of atom data in stead of {} on \
             line\n{line}",
            items.len()
        )));
    }
    let new_name = (!is_added && items.len() == 4).then(|| items.remove(0));
    let type_ = types.find(&items[0]).ok_or_else(|| {
        invalid(format!(
            "Atom type {} specified in terminal database has not been defined in the force field",
            items[0]
        ))
    })?;
    let number = |s: &str| {
        Words::new(s).float().ok_or_else(|| {
            invalid(format!("Reading Termini Database: '{s}' is no number on line\n{line}"))
        })
    };
    let entry =
        AtomEntry { type_, mass: number(&items[1])? as f32, charge: number(&items[2])? as f32 };
    Ok((new_name, entry))
}

/// The sections of a termini database.
#[derive(Clone, Copy)]
enum TerminusSection {
    Interactions(BondedKind),
    Atoms(PatchKind),
}

/// Reads the termini in the files with names that end in `.n.tdb` or `.c.tdb`
/// (`read_ter_db`).
///
/// # Errors
/// `InvalidInput` for lines that do not fit, and atom types that are not known.
pub fn read_termini(
    force_field: &ForceField,
    ending: &str,
    types: &AtomTypes,
) -> GmxResult<Vec<PatchBlock>> {
    let mut blocks: Vec<PatchBlock> = Vec::new();
    for path in force_field.files(ending)? {
        let place = path.display();
        let contents = read_file(&path)?;
        let mut lines = Lines::new(&contents);
        // The name without both endings.
        let file = base_name(Path::new(&base_name(&path)));
        let num_old = blocks.len();
        let mut section = None;
        lines.next()?;
        while !lines.at_end {
            if let Some(header) = lines.header()? {
                let is = |name: &str| header.eq_ignore_ascii_case(name);
                section = BondedKind::ALL
                    .into_iter()
                    .find(|k| is(k.name()))
                    .map(TerminusSection::Interactions)
                    .or_else(|| {
                        let names = [
                            ("replace", PatchKind::Replace),
                            ("add", PatchKind::Add),
                            ("delete", PatchKind::Delete),
                        ];
                        names.iter().find(|n| is(n.0)).map(|n| TerminusSection::Atoms(n.1))
                    });
                if section.is_none() {
                    let file = file.clone();
                    blocks.push(PatchBlock { name: header, file, ..PatchBlock::default() });
                }
            } else {
                let line = lines.line.clone();
                let (Some(section), Some(block)) = (section, blocks[num_old..].last_mut()) else {
                    return Err(invalid(format!(
                        "reading termini database '{place}': directive expected before line:\n\
                         {line}\nThis might be a file in an old format."
                    )));
                };
                match section {
                    TerminusSection::Interactions(kind) => {
                        let mut words = Words::new(&line);
                        let atoms: Vec<String> = words.by_ref().take(kind.num_atoms()).collect();
                        if atoms.len() < kind.num_atoms() {
                            return Err(invalid(format!(
                                "Reading Termini Database '{place}': expected {} atom names \
                                 (found {}) on line\n{line}",
                                kind.num_atoms(),
                                atoms.len()
                            )));
                        }
                        let params = words.next().unwrap_or_default();
                        block.bonded[kind].list.push(Bonded { atoms, params, matched: false });
                    }
                    TerminusSection::Atoms(PatchKind::Add) => {
                        let mut patch = read_addition(&line, &path)?;
                        lines.next()?;
                        let words = Words::new(&lines.line);
                        patch.atom = Some(read_terminus_atom(words, true, types, &lines.line)?.1);
                        block.patches.push(patch);
                    }
                    TerminusSection::Atoms(kind) => {
                        let mut words = Words::new(&line);
                        let old_name = words.next().unwrap_or_default();
                        let mut patch = Patch { count: 1, old_name, ..Patch::default() };
                        if kind == PatchKind::Replace {
                            let (name, atom) = read_terminus_atom(words, false, types, &line)?;
                            patch.new_name = name.unwrap_or_else(|| patch.old_name.clone());
                            patch.atom = Some(atom);
                        }
                        block.patches.push(patch);
                    }
                }
            }
            lines.next()?;
        }
    }
    Ok(blocks)
}

/// The indices of the termini that a residue can have: first those for it, then those for any
/// residue, and `None` last (`filter_ter`).
#[must_use]
pub fn termini_for(residue: &str, termini: &[PatchBlock]) -> Vec<usize> {
    let mut list: Vec<usize> = termini
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            t.name
                .match_indices('|')
                .map(|(i, _)| i + 1)
                .chain([0])
                .any(|start| equal_start(residue, &t.name[start..], 3))
        })
        .map(|(i, _)| i)
        .collect();
    let mut none = None;
    for (i, terminus) in termini.iter().enumerate() {
        let name = &terminus.name;
        if name.eq_ignore_ascii_case("None") {
            none = Some(i);
        } else if name.find('-').is_none_or(|h| h + 1 == name.len())
            && !list.iter().any(|j| termini[*j].name.contains(name.as_str()))
        {
            // A sign at the end is no hyphen after the name of a residue.
            list.push(i);
        }
    }
    list.extend(none);
    list
}
