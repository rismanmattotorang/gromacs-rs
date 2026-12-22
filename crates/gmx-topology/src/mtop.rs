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
// Ported from: src/gromacs/topology/topology.cpp @ ee69e670

//! The molecular topology (`gmx_mtop_t`): force-field parameters, molecule types,
//! molecule blocks and atom groups.
//!
//! Names are owned strings; the symbol table of the file formats is kept only as the
//! list of strings it was (`Mtop::symtab`) so that a file can be written back unchanged.

use crate::atoms::{Atom, Atoms};
use crate::idef::{CmapGrid, IParams, InteractionLists};
use crate::ifunc::InteractionFunction;
use gmx_core::{GmxError, GmxResult, RVec};

/// Force-field parameters (`gmx_ffparams_t`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FfParams {
    /// Number of non-bonded atom types.
    pub atnr: i32,
    /// Function of each interaction type.
    pub functype: Vec<InteractionFunction>,
    /// Parameters of each interaction type.
    pub iparams: Vec<IParams>,
    /// Repulsion power of the Van der Waals interaction.
    pub reppow: f64,
    /// Scaling factor of 1-4 electrostatics.
    pub fudge_qq: f32,
    /// CMAP correction grids.
    pub cmap_grids: Vec<CmapGrid>,
}

impl FfParams {
    /// Number of interaction types (`numTypes`).
    #[must_use]
    pub fn num_types(&self) -> usize {
        self.functype.len()
    }
}

/// Exclusions of each atom of a molecule type (`gmx::ListOfLists<int>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListOfLists {
    /// `ranges[i]..ranges[i + 1]` are the elements of list `i`; starts with 0.
    pub ranges: Vec<i32>,
    /// All elements.
    pub elements: Vec<i32>,
}

impl Default for ListOfLists {
    fn default() -> Self {
        Self { ranges: vec![0], elements: Vec::new() }
    }
}

impl ListOfLists {
    /// Builds the lists, checking that the ranges are consistent with the elements.
    pub fn new(ranges: Vec<i32>, elements: Vec<i32>) -> GmxResult<Self> {
        let ok = ranges.first() == Some(&0)
            && ranges.windows(2).all(|w| w[0] <= w[1])
            && ranges.last().copied().map(i64::from) == Some(elements.len() as i64);
        if ok {
            Ok(Self { ranges, elements })
        } else {
            Err(GmxError::InvalidInput(
                "list ranges do not start at 0, decrease, or do not end at the number of elements"
                    .into(),
            ))
        }
    }

    /// Number of lists.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ranges.len() - 1
    }

    /// Whether there is no list.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// List `i`.
    #[must_use]
    pub fn list(&self, i: usize) -> &[i32] {
        &self.elements[self.ranges[i] as usize..self.ranges[i + 1] as usize]
    }
}

/// A molecule type (`gmx_moltype_t`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MolType {
    /// Name of the molecule type.
    pub name: String,
    /// Its atoms and residues.
    pub atoms: Atoms,
    /// Its interactions, atom indices local to the molecule.
    pub ilist: InteractionLists,
    /// Non-bonded exclusions of each atom.
    pub excls: ListOfLists,
}

/// A block of identical molecules (`gmx_molblock_t`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MolBlock {
    /// Index of the molecule type.
    pub type_: i32,
    /// Number of molecules.
    pub nmol: i32,
    /// Position-restraint reference coordinates, state A.
    pub posres_xa: Vec<RVec>,
    /// Position-restraint reference coordinates, state B.
    pub posres_xb: Vec<RVec>,
}

/// Kinds of atom groups (`SimulationAtomGroupType`), in upstream order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum AtomGroupType {
    /// Temperature coupling groups.
    TemperatureCoupling = 0,
    /// Energy output groups.
    EnergyOutput,
    /// Acceleration groups.
    Acceleration,
    /// Freeze groups.
    Freeze,
    /// User groups 1.
    User1,
    /// User groups 2.
    User2,
    /// Groups for centre-of-mass motion removal.
    MassCenterVelocityRemoval,
    /// Groups written to compressed trajectories.
    CompressedPositionOutput,
    /// Fitting groups of orientation restraints.
    OrientationRestraintsFit,
    /// QM groups.
    QuantumMechanics,
}

/// Number of atom group kinds (`SimulationAtomGroupType::Count`).
pub const NUM_ATOM_GROUP_TYPES: usize = 10;

/// Atom groups of the simulation (`SimulationGroups`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SimulationGroups {
    /// Per kind: indices into `group_names` of the groups of that kind.
    pub groups: [Vec<i32>; NUM_ATOM_GROUP_TYPES],
    /// Names of all groups.
    pub group_names: Vec<String>,
    /// Per kind: the group number of every atom; empty when all atoms are in group 0.
    pub group_numbers: [Vec<u8>; NUM_ATOM_GROUP_TYPES],
}

impl SimulationGroups {
    /// Group number of `atom` for `kind` (`getGroupType`).
    #[must_use]
    pub fn group_of(&self, kind: AtomGroupType, atom: usize) -> u8 {
        self.group_numbers[kind as usize].get(atom).copied().unwrap_or(0)
    }
}

/// Where the molecules of one block are in the global numbering (`MoleculeBlockIndices`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MoleculeBlockIndices {
    /// Number of atoms of one molecule.
    pub num_atoms_per_molecule: i32,
    /// Global index of the first atom of the block.
    pub global_atom_start: i32,
    /// Global index one past the last atom of the block.
    pub global_atom_end: i32,
    /// Global index of the first residue of the block.
    pub global_residue_start: i32,
    /// First residue number when the residues of the block are renumbered.
    pub residue_number_start: i32,
    /// Global index of the first molecule of the block.
    pub molecule_index_start: i32,
}

/// The molecular topology (`gmx_mtop_t`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mtop {
    /// Name of the system.
    pub name: String,
    /// Force-field parameters.
    pub ffparams: FfParams,
    /// Molecule types.
    pub moltype: Vec<MolType>,
    /// Molecule blocks, in the order of the atoms.
    pub molblock: Vec<MolBlock>,
    /// Interactions between molecules, with global atom indices, if there are any.
    pub intermolecular_ilist: Option<InteractionLists>,
    /// Total number of atoms.
    pub natoms: i32,
    /// Atom groups.
    pub groups: SimulationGroups,
    /// The strings of the symbol table the topology was read with, in file order.
    pub symtab: Vec<String>,
    /// Atoms whose non-bonded interactions with each other are excluded.
    pub intermolecular_exclusion_group: Vec<i32>,
    /// Derived by [`Mtop::finalize`]: where each block is in the global numbering.
    pub molecule_block_indices: Vec<MoleculeBlockIndices>,
    /// Derived by [`Mtop::finalize`] (`maxResiduesPerMoleculeToTriggerRenumber`).
    pub max_residues_per_molecule_to_trigger_renumber: i32,
    /// Derived by [`Mtop::finalize`] (`maxResNumberNotRenumbered`).
    pub max_res_number_not_renumbered: i32,
}

impl Mtop {
    /// Derives the block indices and the residue renumbering limits
    /// (`gmx_mtop_t::finalize`).
    ///
    /// Upstream reads the environment variable `GMX_MAXRESRENUM` here; a library does
    /// not, so its value is the argument `max_res_renum` (`None` when it is unset).
    pub fn finalize(&mut self, max_res_renum: Option<i32>) -> GmxResult<()> {
        let mut limit = if self.molblock.len() == 1 && self.molblock[0].nmol == 1 { 0 } else { 1 };
        if let Some(v) = max_res_renum {
            limit = v;
        }
        if limit == -1 {
            limit = i32::MAX;
        }
        self.max_residues_per_molecule_to_trigger_renumber = limit;
        // gmx_mtop_maxresnr
        let mut maxresnr = 0;
        for mt in &self.moltype {
            if mt.atoms.resinfo.len() as i64 > i64::from(limit) {
                for r in &mt.atoms.resinfo {
                    maxresnr = maxresnr.max(r.nr);
                }
            }
        }
        self.max_res_number_not_renumbered = maxresnr;
        // buildMolblockIndices; the sums are checked, upstream overflows `int` silently.
        let overflow =
            || GmxError::InvalidInput("the topology has more than 2^31 atoms or residues".into());
        let mut out = Vec::with_capacity(self.molblock.len());
        let mut atom_index = 0i32;
        let mut residue_index = 0i32;
        let mut residue_number_start = maxresnr.checked_add(1).ok_or_else(overflow)?;
        let mut molecule_index_start = 0i32;
        for molb in &self.molblock {
            let mt = usize::try_from(molb.type_)
                .ok()
                .and_then(|t| self.moltype.get(t))
                .ok_or_else(|| {
                    GmxError::InvalidInput(format!(
                        "molecule block refers to molecule type {}",
                        molb.type_
                    ))
                })?;
            let natoms = i32::try_from(mt.atoms.len()).map_err(|_| overflow())?;
            let nres = i32::try_from(mt.atoms.resinfo.len()).map_err(|_| overflow())?;
            let mut ind = MoleculeBlockIndices {
                num_atoms_per_molecule: natoms,
                global_atom_start: atom_index,
                global_residue_start: residue_index,
                ..Default::default()
            };
            atom_index = molb
                .nmol
                .checked_mul(natoms)
                .and_then(|v| atom_index.checked_add(v))
                .ok_or_else(overflow)?;
            let block_res = molb.nmol.checked_mul(nres).ok_or_else(overflow)?;
            residue_index = residue_index.checked_add(block_res).ok_or_else(overflow)?;
            ind.global_atom_end = atom_index;
            ind.residue_number_start = residue_number_start;
            if nres <= limit {
                residue_number_start =
                    residue_number_start.checked_add(block_res).ok_or_else(overflow)?;
            }
            ind.molecule_index_start = molecule_index_start;
            molecule_index_start =
                molecule_index_start.checked_add(molb.nmol).ok_or_else(overflow)?;
            out.push(ind);
        }
        self.molecule_block_indices = out;
        Ok(())
    }

    /// Number of molecules in all blocks.
    #[must_use]
    pub fn num_molecules(&self) -> i64 {
        self.molblock.iter().map(|b| i64::from(b.nmol)).sum()
    }

    /// The atoms in global order with their molecule block and index in the molecule.
    /// Requires [`Mtop::finalize`].
    pub fn atoms(&self) -> impl Iterator<Item = GlobalAtom<'_>> {
        self.molblock.iter().enumerate().flat_map(move |(mb, molb)| {
            let mt = &self.moltype[molb.type_ as usize];
            (0..molb.nmol.max(0)).flat_map(move |_| {
                mt.atoms.atom.iter().enumerate().map(move |(i, atom)| GlobalAtom {
                    atom,
                    name: &mt.atoms.atomname[i],
                    molblock: mb,
                    index_in_molecule: i,
                })
            })
        })
    }

    /// Number and name of the residue of each atom (`AtomProxy::residueNumber`): residues
    /// of small molecules are numbered through, after the numbers of the large ones.
    #[must_use]
    pub fn residue_of_atoms(&self) -> Vec<(i32, &str)> {
        let mut highest = self.max_res_number_not_renumbered;
        let mut out = Vec::new();
        for block in &self.molblock {
            let kind = usize::try_from(block.type_).ok().and_then(|t| self.moltype.get(t));
            let Some(atoms) = kind.map(|k| &k.atoms) else { continue };
            let count = i32::try_from(atoms.resinfo.len()).unwrap_or(i32::MAX);
            let renumber = count <= self.max_residues_per_molecule_to_trigger_renumber;
            for _ in 0..block.nmol {
                for atom in &atoms.atom {
                    let residue =
                        usize::try_from(atom.resind).ok().and_then(|r| atoms.resinfo.get(r));
                    out.push(match residue {
                        Some(r) if renumber => {
                            (highest.wrapping_add(1).wrapping_add(atom.resind), r.name.as_str())
                        }
                        Some(r) => (r.nr, r.name.as_str()),
                        None => (0, ""),
                    });
                }
                if renumber {
                    highest = highest.wrapping_add(count);
                }
            }
        }
        out
    }

    /// The interactions of each block of molecules and its number of molecules, then those
    /// between molecules (`IListRange`).
    ///
    /// # Panics
    /// If a block has a type of molecule that is not there.
    pub fn interaction_lists(&self) -> impl Iterator<Item = (&InteractionLists, i64)> {
        let blocks = self.molblock.iter();
        blocks
            .map(|b| (&self.moltype[b.type_ as usize].ilist, i64::from(b.nmol)))
            .chain(self.intermolecular_ilist.iter().map(|list| (list, 1)))
    }

    /// Number of interactions of function `f` in the whole system
    /// (`gmx_mtop_ftype_count`).
    #[must_use]
    pub fn ftype_count(&self, f: InteractionFunction) -> i64 {
        let per = (f.num_atoms() + 1) as i64;
        let mut n: i64 = self
            .molblock
            .iter()
            .map(|b| i64::from(b.nmol) * self.moltype[b.type_ as usize].ilist[f].len() as i64 / per)
            .sum();
        if let Some(il) = &self.intermolecular_ilist {
            n += il[f].len() as i64 / per;
        }
        n
    }
}

/// One atom of the system as seen by [`Mtop::atoms`].
#[derive(Debug, Clone, Copy)]
pub struct GlobalAtom<'a> {
    /// The particle.
    pub atom: &'a Atom,
    /// Its name.
    pub name: &'a str,
    /// Index of its molecule block.
    pub molblock: usize,
    /// Its index in the molecule.
    pub index_in_molecule: usize,
}
