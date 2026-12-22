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

//! Coordinates and a topology from a structure, like `gmx pdb2gmx`.
//!
//! The parts are the database files of a force field, the atoms of a chain and how they are
//! found by name, the hydrogens that are added, the bonds between residues, the angles and
//! dihedrals that follow from bonds, virtual sites, and the files that are written.

mod blocks;
mod chains;
pub mod database;
pub mod dialog;
mod generation;
mod histidine;
mod hydrogens;
mod model;
mod output;
pub mod placement;
mod renaming;
pub mod selection;
mod special_bonds;
mod terms;
mod topology;
mod vsites;

use gmx_core::GmxError;

pub use chains::{
    Library, Merge, Names, Output, Questions, ResidueNames, Settings, Split, VirtualSites, prepare,
};

fn invalid(message: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(message.into())
}
