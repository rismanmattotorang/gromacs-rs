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
// Ported from: src/gromacs/topology/include/gromacs/topology/atoms.h @ ee69e670

//! Atoms and residues of one molecule type (`atoms.h`).

/// Kind of particle (`ParticleType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum ParticleType {
    /// A normal atom.
    #[default]
    Atom = 0,
    /// A nucleus of a polarisable model.
    Nucleus = 1,
    /// A shell (Drude) particle.
    Shell = 2,
    /// A bond particle (obsolete).
    Bond = 3,
    /// A virtual site.
    VSite = 4,
}

impl ParticleType {
    /// The particle type with file number `value`.
    #[must_use]
    pub fn from_i32(value: i32) -> Option<Self> {
        Some(match value {
            0 => Self::Atom,
            1 => Self::Nucleus,
            2 => Self::Shell,
            3 => Self::Bond,
            4 => Self::VSite,
            _ => return None,
        })
    }
}

/// One particle (`t_atom`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Atom {
    /// Mass, state A (u).
    pub m: f32,
    /// Charge, state A (e).
    pub q: f32,
    /// Mass, state B (u).
    pub m_b: f32,
    /// Charge, state B (e).
    pub q_b: f32,
    /// Atom type, state A.
    pub type_: u16,
    /// Atom type, state B.
    pub type_b: u16,
    /// Kind of particle.
    pub ptype: ParticleType,
    /// Index into the residues of the molecule type.
    pub resind: i32,
    /// Atomic number, or 0 (`-1` when unknown).
    pub atomnumber: i32,
    /// Element symbol, at most three characters.
    pub elem: String,
}

/// One residue (`t_resinfo`, without the PDB-only chain fields).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResInfo {
    /// Residue name.
    pub name: String,
    /// Residue number.
    pub nr: i32,
    /// Insertion code, a blank when there is none.
    pub ic: u8,
}

/// The atoms of one molecule type (`t_atoms`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Atoms {
    /// The particles.
    pub atom: Vec<Atom>,
    /// Atom names, one per particle.
    pub atomname: Vec<String>,
    /// Atom type names, state A.
    pub atomtype: Vec<String>,
    /// Atom type names, state B.
    pub atomtype_b: Vec<String>,
    /// The residues.
    pub resinfo: Vec<ResInfo>,
}

impl Atoms {
    /// Number of particles (`nr`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.atom.len()
    }

    /// Whether there is no particle.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.atom.is_empty()
    }
}

/// Element symbol of the atomic numbers the run input reader knows
/// (`atomicnumber_to_element` in `tpxio.cpp`); empty for all others.
#[must_use]
pub fn atomic_number_to_element(atomic_number: i32) -> &'static str {
    match atomic_number {
        1 => "H",
        5 => "B",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        11 => "Na",
        12 => "Mg",
        15 => "P",
        16 => "S",
        17 => "Cl",
        18 => "Ar",
        19 => "K",
        20 => "Ca",
        25 => "Mn",
        26 => "Fe",
        28 => "Ni",
        29 => "Cu",
        30 => "Zn",
        35 => "Br",
        47 => "Ag",
        _ => "",
    }
}
