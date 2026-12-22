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
// Ported from: src/gromacs/gmxpreprocess/pdb2gmx.cpp @ ee69e670

//! The work of `gmx pdb2gmx`: the chains of a structure, and what becomes of each of them.
//!
//! # Differences from GROMACS
//! * The occupancies of atoms are not checked, and the database of building blocks is not
//!   written in the present format.
//! * Two atoms with the same name in a residue that also have the same second letter and
//!   location keep their order. In GROMACS that depends on the C++ library.

use gmx_core::pbc::PbcType;
use gmx_core::{GmxError, GmxResult};
use gmx_io::atom_properties::AtomProperties;
use gmx_io::index::{self, IndexGroup, ResidueTypes};
use gmx_io::pdb::{PdbAtom, is_hydrogen};
use gmx_topology::Atoms;

use super::blocks::{combine, match_names};
use super::database::{
    BondedKind, BuildingBlock, ForceField, PatchBlock, read_atom_types, read_building_blocks,
    read_file, read_hydrogens, read_termini, termini_for,
};
use super::dialog::Dialog;
use super::hydrogens::{Termini, add_hydrogens};
use super::invalid;
use super::model::{
    Missing, Model, ModelAtom, ModelResidue, Rename, read_aliases, rename_atoms, without_first,
};
use super::output::{heading, parameters, position_restraints, system};
pub use super::renaming::Questions;
use super::renaming::{BlockNames, choose_states, find_name, read_names, rename_blocks};
use super::special_bonds::{SpecialBond, find_bonds, read_special_bonds};
use super::topology::{Ingredients, make_topology, show_sums};
use crate::configuration::{Chain, Configuration};
use crate::conformation::fit_box;
use crate::types::AtomTypes;

/// Where a new chain begins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Split {
    /// At a `TER` record or another letter.
    #[default]
    IdOrTer,
    /// At a `TER` record with another letter.
    IdAndTer,
    /// At `TER` records.
    Ter,
    /// At another letter.
    Id,
    /// As for the first of these, if the user says so.
    Ask,
}

/// Whether chains become one molecule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Merge {
    /// They do not.
    #[default]
    No,
    /// All do.
    All,
    /// Those that the user says.
    Ask,
}

/// What becomes a virtual site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VirtualSites {
    /// Nothing.
    #[default]
    None,
    /// Hydrogens.
    Hydrogens,
    /// Hydrogens and the rings of amino acids.
    Aromatics,
}

/// Whether residues get the names of their building blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResidueNames {
    /// If the force field needs that.
    #[default]
    Auto,
    /// They keep their names.
    Keep,
    /// They do.
    Blocks,
}

impl ResidueNames {
    pub(super) fn uses_blocks(self, blocks: &[BuildingBlock]) -> bool {
        self == Self::Blocks || (self == Self::Auto && blocks[0].renames_residues)
    }
}

/// The settings.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct Settings {
    /// Where chains begin.
    pub split: Split,
    /// Which chains become one molecule.
    pub merge: Merge,
    /// What to ask the user.
    pub questions: Questions,
    /// The least angle of a hydrogen bond (degrees).
    pub min_angle: f32,
    /// The longest distance of a hydrogen bond (nm).
    pub max_distance: f32,
    /// Bonds longer than this get a warning (nm).
    pub long_bond: f32,
    /// Bonds shorter than this get a warning (nm).
    pub short_bond: f32,
    /// Rings with CH as one atom.
    pub united_rings: bool,
    /// Whether atoms get the order of their building blocks.
    pub sort: bool,
    /// Whether hydrogens of the structure are left out.
    pub ignore_hydrogens: bool,
    /// Whether atoms can be missing.
    pub can_miss: bool,
    /// Whether to tell more.
    pub verbose: bool,
    /// The force constant of position restraints (kJ/(mol nm^2)).
    pub restraint: f32,
    /// What becomes a virtual site.
    pub virtual_sites: VirtualSites,
    /// Whether hydrogens get four times their mass, taken from the atoms that they are at.
    pub heavy_hydrogens: bool,
    /// Whether hydrogens get twice their mass.
    pub deuterium: bool,
    /// Whether to use correction maps.
    pub correction_maps: bool,
    /// Whether residues get new numbers.
    pub renumber: bool,
    /// The names of residues.
    pub residue_names: ResidueNames,
    /// Whether `rename_blocks` is for residues with names of building blocks too.
    pub renames_termini: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            split: Split::default(),
            merge: Merge::default(),
            questions: Questions::default(),
            min_angle: 135.0,
            max_distance: 0.3,
            long_bond: 0.25,
            short_bond: 0.05,
            united_rings: false,
            sort: true,
            ignore_hydrogens: false,
            can_miss: false,
            verbose: false,
            restraint: 1000.0,
            virtual_sites: VirtualSites::default(),
            heavy_hydrogens: false,
            deuterium: false,
            correction_maps: true,
            renumber: false,
            residue_names: ResidueNames::default(),
            renames_termini: true,
        }
    }
}

/// The files of the library that are not those of a force field.
#[derive(Debug, Clone)]
pub struct Library {
    /// `residuetypes.dat`
    pub residue_types: ResidueTypes,
    /// `elements.dat`
    pub elements: AtomProperties,
    /// The text of `xlateat.dat`.
    pub atom_names: String,
    /// The text of `specbond.dat`.
    pub special_bonds: String,
}

/// The names of the files to write, and of the program that does.
#[derive(Debug, Clone, Copy)]
pub struct Names<'a> {
    /// The topology.
    pub topology: &'a str,
    /// The position restraints.
    pub restraints: &'a str,
    /// The program.
    pub made_by: &'a str,
}

/// What was made.
#[derive(Debug, Clone)]
pub struct Output {
    /// The structure as it was read, with other names.
    pub clean: Configuration,
    /// The new structure.
    pub structure: Configuration,
    /// Names and contents of the topology, of those of chains, and of position restraints.
    pub files: Vec<(String, String)>,
    /// An index file with the old numbers of the atoms of the last chain in their new order.
    pub index: Option<String>,
}

/// Reads the names, and with them the elements, of a structure as they are used here
/// (`read_pdball`).
fn clean(
    structure: &mut Configuration,
    is_pdb: bool,
    water: &str,
    library: &Library,
    types: &ResidueTypes,
    settings: &Settings,
    dialog: &mut Dialog,
) -> GmxResult<()> {
    if is_pdb {
        structure.guess_elements(&library.elements);
    }
    structure.v = None;
    // The atoms of other files have an occupancy of zero in a clean PDB file. That of a file
    // with no other occupancies would become one, so this is a bit more.
    let n = structure.atoms.atom.len();
    structure.pdb.get_or_insert_with(|| {
        vec![PdbAtom { occupancy: f32::MIN_POSITIVE, ..PdbAtom::default() }; n]
    });
    if settings.ignore_hydrogens {
        let atoms = &mut structure.atoms;
        let keep: Vec<bool> = atoms.atomname.iter().map(|n| !is_hydrogen(n)).collect();
        fn retain<T>(list: &mut Vec<T>, keep: &[bool]) {
            let mut keep = keep.iter();
            list.retain(|_| keep.next().copied().unwrap_or(false));
        }
        retain(&mut atoms.atom, &keep);
        retain(&mut atoms.atomname, &keep);
        retain(&mut structure.x, &keep);
        if let Some(pdb) = &mut structure.pdb {
            retain(pdb, &keep);
        }
    }
    if structure.atoms.atom.is_empty() {
        return Err(invalid("No atoms found in the structure file"));
    }
    for residue in &mut structure.atoms.resinfo {
        // One after the other: the new name can fit too.
        for name in ["HOH", "SOL", "WAT"] {
            if residue.name.contains(name) {
                water.clone_into(&mut residue.name);
            }
        }
    }
    let aliases = read_aliases(&library.atom_names, "xlateat")?;
    let mut model = whole_model(structure);
    rename_atoms(&mut model, &aliases, Rename::FromFile, types, settings.verbose, dialog)?;
    structure.atoms.atomname = model.atoms.into_iter().map(|a| a.name).collect();
    Ok(())
}

fn whole_model(structure: &Configuration) -> Model {
    let atoms = &structure.atoms;
    let altloc = |i: usize| structure.pdb.as_ref().and_then(|p| p.get(i)).map_or(0, |p| p.altloc);
    let list = atoms.atom.iter().zip(&atoms.atomname).zip(&structure.x).enumerate();
    let list = list.map(|(i, ((atom, name), x))| ModelAtom {
        name: name.clone(),
        atom: atom.clone(),
        altloc: altloc(i),
        x: *x,
    });
    let residues = atoms.resinfo.iter().zip(&structure.chains);
    Model {
        atoms: list.collect(),
        residues: residues
            .map(|(info, chain)| ModelResidue { info: info.clone(), chain: *chain, block: None })
            .collect(),
    }
}

/// A residue as questions show it.
fn describe(model: &Model, r: usize) -> String {
    let residue = &model.residues[r];
    let id = char::from(residue.chain.id);
    format!("{}{} (chain id '{id}')", residue.info.name, residue.info.nr)
}

/// Numbers the chains anew (`modify_chain_numbers`).
fn split_chains(model: &mut Model, split: Split, dialog: &mut Dialog) -> GmxResult<()> {
    let old: Vec<Chain> = model.residues.iter().map(|r| r.chain).collect();
    let mut number = -1;
    for (r, chain) in old.iter().enumerate() {
        let before = if r == 0 { Chain { id: b'?', number: -1 } } else { old[r - 1] };
        let (id, ter) = (chain.id != before.id, chain.number != before.number);
        let is_new = match split {
            Split::IdOrTer => id || ter,
            Split::IdAndTer => id && ter,
            Split::Ter => ter,
            Split::Id => id,
            Split::Ask if id || ter => {
                r == 0 || {
                    dialog.say(&format!(
                        "Split the chain (and introduce termini) between residue {} and residue \
                         {} ? [n/y]",
                        describe(model, r - 1),
                        describe(model, r)
                    ))?;
                    dialog.line()?.starts_with(b"y")
                }
            }
            Split::Ask => false,
        };
        number += i32::from(is_new);
        model.residues[r].chain.number = number;
    }
    Ok(())
}

/// Atoms that become one molecule, or water.
#[derive(Debug, Clone)]
struct Part {
    id: u8,
    /// The first atom, and the one after the last.
    atoms: std::ops::Range<usize>,
    is_water: bool,
    /// The first residues of the chains in it, counted from its own first.
    chains: Vec<usize>,
}

/// Divides a structure into molecules, with the water at the end.
fn find_parts(
    model: &mut Model,
    water: &str,
    merge: Merge,
    dialog: &mut Dialog,
) -> GmxResult<Vec<Part>> {
    let mut parts: Vec<Part> = Vec::new();
    let mut is_merged = false;
    let (mut start, mut part_start) = (0, 0);
    let mut before: Option<(i32, bool)> = None;
    let mut num_merged = 0;
    for i in 0..model.atoms.len() {
        let r = model.atoms[i].residue();
        if !is_merged {
            part_start = start;
        }
        let is_water = model.residues[r].info.name.eq_ignore_ascii_case(water);
        let this = Some((model.residues[r].chain.number, is_water));
        if this == before {
            continue;
        }
        start = r;
        is_merged = i > 0
            && !is_water
            && match merge {
                Merge::No => false,
                Merge::All => true,
                Merge::Ask => {
                    dialog.say(&format!(
                        "Merge chain ending with residue {} and chain starting with residue {} \
                         into a single moleculetype (keeping termini)? [n/y]",
                        describe(model, model.atoms[i - 1].residue()),
                        describe(model, r)
                    ))?;
                    dialog.line()?.starts_with(b"y")
                }
            };
        before = this;
        match parts.last_mut() {
            Some(last) if is_merged => {
                last.chains.push(r - part_start);
                num_merged += 1;
            }
            last => {
                if let Some(last) = last {
                    last.atoms.end = i;
                }
                let id = if is_water { b' ' } else { model.residues[r].chain.id };
                if id != b' ' && parts.iter().any(|p| p.id == id) {
                    dialog.say(&format!(
                        "Chain identifier '{}' is used in two non-sequential blocks. They will \
                         be treated as separate chains unless you reorder your file.",
                        char::from(id)
                    ))?;
                }
                let atoms = i..model.atoms.len();
                let chains = if is_water { Vec::new() } else { vec![0] };
                parts.push(Part { id, atoms, is_water, chains });
            }
        }
    }
    if num_merged > 0 {
        dialog.say(&format!(
            "Merged chains into joint molecule definitions at {num_merged} places."
        ))?;
    }
    let num_water = parts.iter().filter(|p| p.is_water).count();
    if num_water > 1 {
        dialog.say("Moved all the water blocks to the end")?;
    }
    parts.sort_by_key(|p| p.is_water);
    dialog.say(&format!(
        "There are {} chains and {num_water} blocks of water and {} residues with {} atoms",
        parts.len() - num_water,
        model.residues.len(),
        model.atoms.len()
    ))?;
    Ok(parts)
}

/// The atoms and residues of a part.
fn extract(model: &Model, part: &Part) -> Model {
    let mut atoms = model.atoms[part.atoms.clone()].to_vec();
    let first = atoms.first().map_or(0, ModelAtom::residue);
    let last = atoms.last().map_or(0, ModelAtom::residue);
    for atom in &mut atoms {
        atom.atom.resind -= first as i32;
    }
    let mut residues = model.residues[first..=last].to_vec();
    residues.iter_mut().for_each(|r| r.chain.id = part.id);
    Model { atoms, residues }
}

/// All residues of a chain need the same letter, and with a letter the same type
/// (`checkResidueTypeSanity`).
fn check_chain(model: &Model, start: usize, end: usize, types: &ResidueTypes) -> GmxResult<()> {
    let name = |r: usize| format!("{}{}", model.residues[r].info.name, model.residues[r].info.nr);
    let id = |r: usize| char::from(model.residues[r].chain.id);
    let kind = |r: usize| types.type_of(&model.residues[r].info.name);
    if let Some(r) = (start + 1..end).find(|r| id(*r) != id(start)) {
        return Err(invalid(format!(
            "The chain covering the range {}--{} does not have a consistent chain ID. The first \
             residue has ID '{}', while residue {} has ID '{}'.",
            name(start),
            name(end - 1),
            id(start),
            name(r),
            id(r)
        )));
    }
    if id(start) == ' ' {
        return Ok(());
    }
    match (start + 1..end).find(|r| !kind(*r).eq_ignore_ascii_case(kind(start))) {
        None => Ok(()),
        Some(r) => Err(invalid(format!(
            "The residues in the chain {}--{} do not have a consistent type. The first residue \
             has type '{}', while residue {} is of type '{}'. Either there is a mistake in your \
             chain, or it includes nonstandard residue names that have not yet been added to the \
             residuetypes.dat file in the GROMACS library directory. If there are other \
             molecules such as ligands, they should not have the same chain ID as the adjacent \
             protein chain since it's a separate molecule.",
            name(start),
            name(end - 1),
            kind(start),
            name(r),
            kind(r)
        ))),
    }
}

/// Finds the first and the last residue of a chain that are of a polymer (`find_nc_ter`).
/// After the first residue of another type, none is the last.
fn find_termini(
    model: &Model,
    start: usize,
    end: usize,
    types: &ResidueTypes,
    dialog: &mut Dialog,
) -> GmxResult<Option<[usize; 2]>> {
    const MAX_WARNINGS: usize = 5;
    // A merged part can end where the chain begins if it has no atoms.
    if start >= end {
        return Ok(None);
    }
    check_chain(model, start, end, types)?;
    let name = |r: usize| &model.residues[r].info.name;
    let number = |r: usize| model.residues[r].info.nr;
    let is_polymer =
        |kind: &str| ["Protein", "DNA", "RNA"].iter().any(|k| kind.eq_ignore_ascii_case(k));
    let mut num_warnings = 0;
    let mut first = None;
    for r in start..end {
        let Some(kind) = types.get(name(r)) else { continue };
        if is_polymer(kind) {
            first = Some((r, kind));
            break;
        }
        num_warnings += 1;
        if num_warnings <= MAX_WARNINGS {
            dialog.say(&format!(
                "Residue {}{} at the start of a chain is not of Protein, RNA or DNA but of type \
                 '{kind}', and is not linked into the chain. Please check your structure, and \
                 add the residue to residuetypes.dat if this was not correct.",
                name(r),
                number(r)
            ))?;
        }
    }
    let Some((first, kind)) = first else { return Ok(None) };
    let mut last = first;
    num_warnings = 0;
    for r in first..end {
        let Some(other) = types.get(name(r)) else { continue };
        if other.eq_ignore_ascii_case(kind) && num_warnings == 0 {
            last = r;
            continue;
        }
        num_warnings += 1;
        if num_warnings <= MAX_WARNINGS {
            dialog.say(&format!(
                "Residue {}{} in chain has type '{other}' or comes after one with another type \
                 than residue {}{} ('{kind}'), and is not linked into the chain. Please check \
                 your structure, and add the residue to residuetypes.dat if this was not correct.",
                name(r),
                number(r),
                name(first),
                number(first)
            ))?;
        }
    }
    dialog.say(&format!(
        "Identified residues {}{} and {}{} as the starting and the ending terminus.",
        name(first),
        number(first),
        name(last),
        number(last)
    ))?;
    Ok(Some([first, last]))
}

/// Whether the ends of a chain are close enough for a bond (`checkChainCyclicity`).
fn is_ring(
    model: &Model,
    [start, end]: [usize; 2],
    blocks: &[BuildingBlock],
    names: &[BlockNames],
    settings: &Settings,
) -> GmxResult<bool> {
    if start == end {
        return Ok(false);
    }
    // The bond to the residue before the first, or else to that after the last.
    for (this, other, sign) in [(start, end, '-'), (end, start, '+')] {
        let name = model.residues[this].block_name();
        let name = find_name(names, name, false, false, false)?.unwrap_or(name);
        let block = blocks.iter().find(|b| b.name.eq_ignore_ascii_case(name)).ok_or_else(|| {
            invalid(format!("Residue type '{name}' not found in residue topology database"))
        })?;
        for bond in &block.bonded[BondedKind::Bonds].list {
            let (across, here) = match &bond.atoms[..] {
                [a, b] if a.starts_with(sign) => (a, b),
                [a, b] if b.starts_with(sign) => (b, a),
                _ => continue,
            };
            let across = model.find_in(without_first(across), other, Missing::Fine)?;
            let here = model.find_in(here, this, Missing::Fine)?;
            if let (Some(a), Some(b)) = (across, here) {
                let d = gmx_core::math::sub(model.atoms[a].x, model.atoms[b].x);
                let distance = gmx_core::math::norm2(d);
                return Ok(distance < settings.long_bond * settings.long_bond
                    && distance > settings.short_bond * settings.short_bond);
            }
        }
    }
    Ok(false)
}

/// Chooses how a terminus is changed.
fn choose_terminus<'a>(
    model: &Model,
    residue: usize,
    termini: &'a [PatchBlock],
    what: &str,
    asks: bool,
    dialog: &mut Dialog,
) -> GmxResult<Option<&'a PatchBlock>> {
    if termini.is_empty() {
        return Ok(None);
    }
    let info = &model.residues[residue].info;
    let list = termini_for(&info.name, termini);
    let Some(mut chosen) = list.first().copied() else {
        dialog.say(&format!(
            "No suitable {what} terminus found in database - assuming this residue is already \
             in a terminus-specific form and skipping terminus selection."
        ))?;
        return Ok(None);
    };
    if asks {
        dialog.say(&format!("Select {what} terminus type for {}-{}", info.name, info.nr))?;
        for (i, t) in list.iter().enumerate() {
            let name = &termini[*t].name;
            let only = if name.to_ascii_uppercase().contains("ZWITTERION") {
                " (only use with zwitterions containing exactly one residue)"
            } else {
                ""
            };
            dialog.say(&format!("{i:>2}: {name}{only}"))?;
        }
        chosen = loop {
            let number = usize::try_from(dialog.number()?).ok();
            if let Some(t) = number.and_then(|n| list.get(n)) {
                break *t;
            }
        };
    }
    let name = &termini[chosen].name;
    dialog.say(&format!("The {what} terminus {}-{}: {name}", info.name, info.nr))?;
    Ok(Some(&termini[chosen]))
}

/// Gives the atoms the order of the building blocks (`sort_pdbatoms`), and returns their old
/// numbers.
fn sort(model: &mut Model, blocks: &[BuildingBlock]) -> GmxResult<Vec<i32>> {
    let mut order = Vec::new();
    for (i, atom) in model.atoms.iter().enumerate() {
        let r = atom.residue();
        let place = blocks[r].find(&atom.name).ok_or_else(|| {
            let hint = if is_hydrogen(&atom.name) {
                "\nFor a hydrogen, this can be a different protonation state, or it might have \
                 had a different number in the PDB file and was rebuilt (it might for instance \
                 have been H3, and we only expected H1 & H2). Note that hydrogens might have \
                 been added to the entry for the N-terminus. Remove this hydrogen or choose a \
                 different protonation state to solve it. Option -ignh will ignore all hydrogens \
                 in the input."
            } else {
                ""
            };
            invalid(format!(
                "Atom {} in residue {} {} was not found in rtp entry {} with {} atoms while \
                 sorting atoms.{hint}",
                atom.name,
                model.residues[r].info.name,
                model.residues[r].info.nr,
                blocks[r].name,
                blocks[r].atoms.len()
            ))
        })?;
        let second = atom.name.as_bytes().get(1).copied().unwrap_or(0);
        order.push((r, place, second as i8, atom.altloc as i8, i));
    }
    order.sort_unstable();
    model.atoms = order.iter().map(|o| model.atoms[o.4].clone()).collect();
    let number = |o: &(_, _, _, _, usize)| i32::try_from(o.4);
    let numbers: Result<Vec<i32>, _> = order.iter().map(number).collect();
    numbers.map_err(|_| GmxError::Range("too many atoms".into()))
}

/// Removes atoms with the name of the one before (`remove_duplicate_atoms`).
fn remove_doubles(model: &mut Model, dialog: &mut Dialog) -> GmxResult<()> {
    let old = model.atoms.len();
    model.atoms.dedup_by(|b, a| a.atom.resind == b.atom.resind && a.name == b.name);
    let count = model.atoms.len();
    if count == old {
        return Ok(());
    }
    dialog.say(&format!("Now there are {count} atoms. Deleted {} duplicates.", old - count))
}

/// A name with something else at the end instead of `ending`.
fn with_name(file: &str, ending: &str, name: &str) -> String {
    format!("{}_{name}", file.strip_suffix(ending).unwrap_or(file))
}

/// What a force field says.
struct Databases {
    types: AtomTypes,
    blocks: Vec<BuildingBlock>,
    hydrogens: Vec<PatchBlock>,
    starts: Vec<PatchBlock>,
    ends: Vec<PatchBlock>,
    names: Vec<BlockNames>,
    special_bonds: Vec<SpecialBond>,
}

/// A chain with its changes.
struct Prepared {
    model: Model,
    blocks: Vec<BuildingBlock>,
    changes: Vec<PatchBlock>,
    special_bonds: Vec<super::special_bonds::FoundBond>,
    rings: Vec<usize>,
    /// The first terminus.
    start: usize,
    /// The old numbers of the atoms.
    order: Option<Vec<i32>>,
}

impl Databases {
    /// Finds the termini, the building blocks and the hydrogens of a chain.
    fn complete(
        &self,
        mut model: Model,
        starts: &[usize],
        force_field: &ForceField,
        types: &ResidueTypes,
        settings: &Settings,
        dialog: &mut Dialog,
    ) -> GmxResult<Prepared> {
        let model = &mut model;
        choose_states(
            model,
            settings.united_rings,
            &settings.questions,
            (settings.min_angle, settings.max_distance),
            &self.names,
            dialog,
        )?;
        let mut rings = Vec::new();
        let mut ends = Vec::new();
        for (i, &start) in starts.iter().enumerate() {
            let end = starts.get(i + 1).copied().unwrap_or(model.residues.len());
            let Some(termini) = find_termini(model, start, end, types, dialog)? else { continue };
            if is_ring(model, termini, &self.blocks, &self.names, settings)? {
                rings.extend(termini);
            } else {
                ends.push(termini);
            }
        }
        if ends.is_empty() && rings.is_empty() {
            dialog.say(
                "This chain does not appear to contain a recognized chain molecule. If this is \
                 incorrect, you can edit residuetypes.dat to modify the behavior.",
            )?;
        }
        let asks = settings.questions.special_bonds;
        let special_bonds = find_bonds(model, &self.special_bonds, asks, dialog)?;
        rename_blocks(model, &ends, &self.names, settings.renames_termini)?;
        let asks = settings.questions.termini;
        let mut termini = Vec::new();
        for &[start, end] in &ends {
            termini.push(Termini {
                start,
                end,
                start_patches: choose_terminus(model, start, &self.starts, "start", asks, dialog)?,
                end_patches: choose_terminus(model, end, &self.ends, "end", asks, dialog)?,
            });
        }
        let can_miss = settings.can_miss;
        let (mut blocks, changes) = combine(model, &self.blocks, &termini, can_miss, dialog)?;

        let mut aliases = Vec::new();
        for path in force_field.files(".arn")? {
            let name = path.file_stem().unwrap_or_default().to_string_lossy();
            aliases.extend(read_aliases(&read_file(&path)?, &name)?);
        }
        let verbose = settings.verbose;
        rename_atoms(model, &aliases, Rename::ToForceField(&blocks), types, verbose, dialog)?;
        match_names(model, &mut blocks, &changes, verbose, dialog)?;
        let order = if settings.sort {
            let order = sort(model, &blocks)?;
            remove_doubles(model, dialog)?;
            Some(order)
        } else {
            dialog.say("Without sorting no check for duplicate atoms can be done")?;
            None
        };
        add_hydrogens(model, &self.hydrogens, &blocks, &termini, &rings, can_miss, dialog)?;
        dialog.say(&format!(
            "With hydrogens and termini there are {} residues with {} atoms",
            model.residues.len(),
            model.atoms.len()
        ))?;
        Ok(Prepared {
            model: std::mem::take(model),
            blocks,
            changes,
            special_bonds,
            rings,
            start: ends.first().map_or(0, |e| e[0]),
            order,
        })
    }
}

/// Puts the chains together again.
fn join(
    models: &[Model],
    uses_blocks: bool,
    title: &str,
    pbc_type: PbcType,
) -> GmxResult<Configuration> {
    let mut all = Configuration::empty(title);
    let mut atoms = Atoms::default();
    for model in models {
        let offset = i32::try_from(atoms.resinfo.len())
            .map_err(|_| GmxError::Range("too many residues".into()))?;
        for a in &model.atoms {
            let mut atom = a.atom.clone();
            atom.resind += offset;
            atoms.atom.push(atom);
            atoms.atomname.push(a.name.clone());
            all.x.push(a.x);
        }
        for residue in &model.residues {
            let mut info = residue.info.clone();
            if uses_blocks {
                residue.block_name().clone_into(&mut info.name);
            }
            atoms.resinfo.push(info);
            all.chains.push(residue.chain);
        }
    }
    all.atoms = atoms;
    all.pbc_type = pbc_type;
    Ok(all)
}

/// Makes a topology for a structure, and a structure with the atoms that it needs. `is_pdb`
/// says if the structure is from a PDB file, `water` is the water model.
///
/// # Errors
/// `InvalidInput` if the force field lacks something that is in the structure, if the
/// structure lacks atoms, or if the user gives no answer to a question.
#[allow(clippy::too_many_arguments)]
pub fn prepare(
    mut structure: Configuration,
    is_pdb: bool,
    force_field: &ForceField,
    water: Option<&str>,
    library: &Library,
    settings: &Settings,
    names: Names,
    dialog: &mut Dialog,
) -> GmxResult<Output> {
    let mut block_names = Vec::new();
    for path in force_field.files(".r2b")? {
        block_names.extend(read_names(&read_file(&path)?, &path.display().to_string())?);
    }
    // The names of building blocks have the types of the usual names.
    let mut types = library.residue_types.clone();
    for name in &block_names {
        if let Some(kind) = types.get(&name.usual).map(str::to_owned) {
            name.others().iter().for_each(|n| types.add(n, &kind));
        }
    }
    let water_residue = match water {
        Some(w) if w.contains("4p") || w.contains("4P") || w == "opc" || w == "OPC" => "HO4",
        Some(w) if w.contains("5p") || w.contains("5P") => "HO5",
        _ => "HOH",
    };
    clean(&mut structure, is_pdb, water_residue, library, &types, settings, dialog)?;

    let mut model = whole_model(&structure);
    split_chains(&mut model, settings.split, dialog)?;
    let parts = find_parts(&mut model, water_residue, settings.merge, dialog)?;

    let atom_types = read_atom_types(force_field)?;
    let mut blocks = Vec::new();
    for path in force_field.files(".rtp")? {
        read_building_blocks(&path, &mut blocks, &atom_types, false, dialog)?;
    }
    let first = blocks.first().ok_or_else(|| {
        invalid(format!(
            "Could not find any files ending on '.rtp' in the force field directory '{}'",
            force_field.dir().display()
        ))
    })?;
    if first.renames_residues && settings.residue_names == ResidueNames::Keep {
        return Err(invalid(
            "The selected force field requires the usage of residue types from the .rtp file as \
             residue names. Please do not use -rtpres no",
        ));
    }
    let databases = Databases {
        blocks,
        hydrogens: read_hydrogens(force_field)?,
        starts: read_termini(force_field, ".n.tdb", &atom_types)?,
        ends: read_termini(force_field, ".c.tdb", &atom_types)?,
        names: block_names,
        special_bonds: read_special_bonds(&library.special_bonds, dialog)?,
        types: atom_types,
    };
    let factor = match (settings.heavy_hydrogens, settings.deuterium) {
        (true, _) => 4.0,
        (false, true) => 2.0,
        (false, false) => 1.0,
    };
    let ingredients = Ingredients {
        force_field,
        types: &databases.types,
        all_blocks: &databases.blocks,
        residue_types: &library.residue_types,
        settings,
        hydrogen_mass_factor: factor,
    };

    let dir = force_field.dir();
    let mut topology = heading(names.topology, false, names.made_by, dir);
    topology.push_str(&parameters(force_field, factor));
    let has_includes = parts.iter().filter(|p| !p.is_water).count() > 1;
    let (mut files, mut includes) = (Vec::new(), Vec::new());
    let (mut molecules, mut models) = (Vec::new(), Vec::new());
    let mut index = None;
    for (p, part) in parts.iter().enumerate() {
        let chain = extract(&model, part);
        dialog.say(&format!(
            "Processing chain {} '{}' ({} atoms, {} residues)",
            p + 1,
            char::from(part.id),
            chain.atoms.len(),
            chain.residues.len()
        ))?;
        let mut chain =
            databases.complete(chain, &part.chains, force_field, &types, settings, dialog)?;
        if let Some(atoms) = chain.order {
            let group = IndexGroup { name: "prot_sort".to_owned(), atoms };
            index = Some(index::write(&[group], None));
        }
        let mut name = String::from("Water");
        if !part.is_water {
            name = types.type_of(&chain.model.residues[chain.start].info.name).to_owned();
            if part.id != b' ' {
                name.push_str(&format!("_chain_{}", char::from(part.id)));
            }
            let same = parts[..p].iter().filter(|q| q.id == part.id).count();
            if same > 0 {
                name.push_str(&(same + 1).to_string());
            }
        }
        let mut restraints = names.restraints.to_owned();
        let mut include = None;
        if has_includes && !part.is_water {
            let file = with_name(names.topology, ".top", &name) + ".itp";
            restraints = with_name(names.restraints, ".itp", &name);
            restraints.push_str(if restraints.clone() + ".itp" == file {
                "_pr.itp"
            } else {
                ".itp"
            });
            include = Some(file);
        }
        let text = make_topology(
            &ingredients,
            &name,
            &restraints,
            &mut chain.model,
            &chain.blocks,
            &chain.changes,
            &chain.special_bonds,
            &chain.rings,
            dialog,
        )?;
        if part.is_water {
            molecules.push(("SOL".to_owned(), chain.model.residues.len()));
        } else {
            match include {
                None => topology.push_str(&text),
                Some(file) => {
                    let path = std::path::Path::new(&file);
                    let short = path.file_name().unwrap_or_default().to_string_lossy();
                    includes.push(short.into_owned());
                    let text = heading(&file, true, names.made_by, dir) + &text;
                    files.push((file, text));
                }
            }
            files.push((restraints, position_restraints(&chain.model, settings.restraint)));
            molecules.push((name, 1));
        }
        models.push(chain.model);
    }
    if water.is_none() && parts.iter().any(|p| p.is_water) {
        return Err(invalid(
            "You have chosen not to include a water model, but there is water in the input file. \
             Select a water model or remove the water from your input file.",
        ));
    }
    let title = &structure.title;
    topology.push_str(&system(title, force_field, water, &includes, &molecules)?);
    files.insert(0, (names.topology.to_owned(), topology));

    let uses_blocks = settings.residue_names.uses_blocks(&databases.blocks);
    if models.len() > 1 {
        show_sums(&models, " in system", dialog)?;
    }
    let mut new = join(&models, uses_blocks, title, structure.pbc_type)?;
    new.box_ = structure.box_;
    if new.box_[0][0] == 0.0 {
        fit_box(&mut new.x, &mut new.box_, [0.0; 3], false);
    }
    Ok(Output { clean: structure, structure: new, files, index })
}
