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
// Ported from: src/gromacs/gmxpreprocess/gpp_atomtype.cpp @ ee69e670
//! What is known of a system while its topology is read: atom types, interactions with
//! their parameters as a list of numbers, and molecule types.

use std::collections::{BTreeSet, HashMap};
use std::ops::{Index, IndexMut};

use gmx_core::{GmxError, GmxResult};
use gmx_topology::ifunc::{MAX_ATOM_LIST, MAX_FORCE_PARAM, NUM_INTERACTION_FUNCTIONS};
use gmx_topology::{Atoms, InteractionFunction, ListOfLists, ParticleType};

/// The value of a parameter that is not given (`NOTSET`).
pub const NOT_SET: f32 = -409_203.0;

/// Parameters of an interaction, or of a type of interactions, and its atoms or atom types
/// (`InteractionOfType`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interaction {
    atoms: [i32; MAX_ATOM_LIST],
    num_atoms: u8,
    /// The parameters.
    pub params: [f32; MAX_FORCE_PARAM],
}

impl Interaction {
    /// An interaction of at most six atoms; parameters that are not given are [`NOT_SET`].
    /// More atoms or parameters than fit are left out.
    #[must_use]
    pub fn new(atoms: &[i32], params: &[f32]) -> Self {
        let mut this =
            Self { atoms: [0; MAX_ATOM_LIST], num_atoms: 0, params: [NOT_SET; MAX_FORCE_PARAM] };
        for (to, from) in this.atoms.iter_mut().zip(atoms) {
            *to = *from;
            this.num_atoms += 1;
        }
        for (to, from) in this.params.iter_mut().zip(params) {
            *to = *from;
        }
        this
    }

    /// The atoms, from 0.
    #[must_use]
    pub fn atoms(&self) -> &[i32] {
        &self.atoms[..usize::from(self.num_atoms)]
    }

    /// The atoms, to change them.
    pub fn atoms_mut(&mut self) -> &mut [i32] {
        &mut self.atoms[..usize::from(self.num_atoms)]
    }

    /// Atom `i` as an index.
    pub(crate) fn atom(&self, i: usize) -> usize {
        usize::try_from(self.atoms[i]).unwrap_or(usize::MAX)
    }
}

/// A type of dihedral energy correction maps (`CmapInteractionType`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CmapType {
    /// Number of points along each angle.
    pub extent: usize,
    /// The energies, row by row.
    pub grid: Vec<f32>,
    /// The bonded types of the five atoms.
    pub atom_types: [i32; 5],
    /// The names of their residues: empty for any, `*` as a wildcard.
    pub residue_names: [String; 5],
    /// A name to choose the map by; empty without one.
    pub name: String,
}

/// The interactions, or types of interactions, of one function (`InteractionsOfType`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Interactions {
    /// The interactions.
    pub list: Vec<Interaction>,
    /// Correction maps.
    pub cmap_types: Vec<CmapType>,
    /// The types of impropers met so far, for the order of atoms of Amber LEaP.
    pub(crate) leap_types: BTreeSet<[String; 4]>,
    /// The atoms of the first improper of each of these types.
    pub(crate) leap_atoms: BTreeSet<[i32; 4]>,
    /// Impropers whose atoms were in the order of LEaP.
    pub(crate) leap_kept: usize,
    /// Impropers whose atoms were reordered.
    pub(crate) leap_reordered: usize,
}

/// The interactions of every function.
#[derive(Debug, Clone, PartialEq)]
pub struct InteractionTable(Vec<Interactions>);

impl Default for InteractionTable {
    fn default() -> Self {
        Self(vec![Interactions::default(); NUM_INTERACTION_FUNCTIONS])
    }
}

impl Index<InteractionFunction> for InteractionTable {
    type Output = Interactions;
    fn index(&self, f: InteractionFunction) -> &Interactions {
        &self.0[f.index()]
    }
}

impl IndexMut<InteractionFunction> for InteractionTable {
    fn index_mut(&mut self, f: InteractionFunction) -> &mut Interactions {
        &mut self.0[f.index()]
    }
}

/// An atom type (`AtomTypeData`).
#[derive(Debug, Clone, PartialEq)]
pub struct AtomType {
    /// Its name.
    pub name: String,
    /// Mass (u).
    pub mass: f32,
    /// Charge (e).
    pub charge: f32,
    /// Kind of particle.
    pub ptype: ParticleType,
    /// Van der Waals parameters.
    pub params: [f32; MAX_FORCE_PARAM],
    /// Its type in bonded interactions, or -1.
    pub bond_type: i32,
    /// Atomic number, or -1.
    pub atomic_number: i32,
}

/// The atom types in the order of their definition (`PreprocessingAtomTypes`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AtomTypes {
    types: Vec<AtomType>,
    index: HashMap<String, usize>,
}

impl AtomTypes {
    /// The number of a type, by its name.
    #[must_use]
    pub fn find(&self, name: &str) -> Option<usize> {
        self.index.get(name).copied()
    }

    /// All types.
    #[must_use]
    pub fn all(&self) -> &[AtomType] {
        &self.types
    }

    /// Type `i`.
    ///
    /// # Errors
    /// [`GmxError::Internal`] if there is no such type.
    pub fn get(&self, i: usize) -> GmxResult<&AtomType> {
        self.types.get(i).ok_or_else(|| GmxError::Internal(format!("There is no atom type {i}")))
    }

    /// Adds a type unless there is one with its name (`addType`).
    pub fn add(&mut self, atom_type: AtomType) -> usize {
        if let Some(i) = self.find(&atom_type.name) {
            return i;
        }
        self.index.insert(atom_type.name.clone(), self.types.len());
        self.types.push(atom_type);
        self.types.len() - 1
    }

    /// Replaces type `i` by another definition of the same name (`setType`).
    pub(crate) fn replace(&mut self, i: usize, atom_type: AtomType) {
        self.types[i] = atom_type;
    }

    /// Keeps only the types of `list`, in its order.
    pub(crate) fn keep(&mut self, list: &[usize]) {
        self.types = list.iter().map(|i| self.types[*i].clone()).collect();
        self.index = self.types.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
    }
}

/// The names of the types in bonded interactions (`PreprocessingBondAtomType`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BondTypes {
    names: Vec<String>,
    index: HashMap<String, i32>,
}

impl BondTypes {
    /// The number of a type, by its name.
    #[must_use]
    pub fn find(&self, name: &str) -> Option<i32> {
        self.index.get(name).copied()
    }

    /// All names.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The number of a type, which is new if there is none with this name.
    pub fn add(&mut self, name: &str) -> i32 {
        if let Some(i) = self.find(name) {
            return i;
        }
        let i = i32::try_from(self.names.len()).unwrap_or(i32::MAX);
        self.names.push(name.to_owned());
        self.index.insert(name.to_owned(), i);
        i
    }
}

/// A molecule type while the topology is read (`MoleculeInformation`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Molecule {
    /// Its name.
    pub name: String,
    /// Atoms at most this number of bonds apart are excluded from non-bonded interactions.
    pub num_excluded_bonds: i32,
    /// Whether the molecule has been used in the system, which completes it.
    pub processed: bool,
    /// Its atoms.
    pub atoms: Atoms,
    /// The exclusions of each atom.
    pub exclusions: ListOfLists,
    /// Its interactions.
    pub interactions: InteractionTable,
}

/// The names in run input files, in the order in which they were met (`t_symtab`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SymbolTable {
    names: Vec<String>,
    index: HashMap<String, usize>,
}

impl SymbolTable {
    /// Adds a name without the blanks around it, and gives it back (`put_symtab`).
    ///
    /// # Errors
    /// [`GmxError::InvalidInput`] for a name of more than 1,022 bytes.
    pub fn put(&mut self, name: &str) -> GmxResult<String> {
        if name.len() > 1022 {
            return Err(GmxError::InvalidInput(format!(
                "String '{name}' ({}) is longer than buffer (1022).",
                name.len()
            )));
        }
        let name = name.trim_matches(' ');
        if !self.index.contains_key(name) {
            self.index.insert(name.to_owned(), self.names.len());
            self.names.push(name.to_owned());
        }
        Ok(name.to_owned())
    }

    /// The names.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }
}
