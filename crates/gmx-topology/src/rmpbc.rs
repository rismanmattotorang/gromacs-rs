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
// Ported from: src/gromacs/pbcutil/rmpbc.cpp @ ee69e670
//! Whole molecules in the frames of a trajectory.
//!
//! [`PbcRemover`] keeps the bonds of a system, and makes the molecules of each frame whole. A
//! frame may have only the first atoms of the system. Files without bonds, where each atom is
//! next to the one before it, are left to `gmx_prep::edit` (`rm_gropbc`).

use gmx_core::pbc::{PbcType, guess_pbc_type};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

use crate::ifunc::ALL_INTERACTION_FUNCTIONS;
use crate::whole::{MoleculeGraph, shifted};
use crate::{InteractionList, InteractionLists};

/// Makes molecules whole, frame by frame (`gmx_rmpbc`).
#[derive(Debug)]
pub struct PbcRemover<'a> {
    lists: &'a InteractionLists,
    num_atoms: usize,
    pbc_type: PbcType,
    /// The graphs for the numbers of atoms that have come.
    graphs: Vec<(usize, MoleculeGraph)>,
}

impl<'a> PbcRemover<'a> {
    /// For a system of `num_atoms` atoms with these interactions (`gmx_rmpbc_init`). With
    /// [`PbcType::Unset`] the kind of periodicity is guessed from the box of each frame.
    #[must_use]
    pub fn new(lists: &'a InteractionLists, pbc_type: PbcType, num_atoms: usize) -> Self {
        Self { lists, num_atoms, pbc_type, graphs: Vec::new() }
    }

    fn graph(&mut self, num_atoms: usize) -> GmxResult<&MoleculeGraph> {
        let known = self.graphs.iter().position(|(n, _)| *n == num_atoms);
        let index = if let Some(known) = known {
            known
        } else {
            if num_atoms > self.num_atoms {
                return Err(GmxError::InconsistentInput(format!(
                    "Structure or trajectory file has more atoms ({num_atoms}) than the topology \
                     ({})",
                    self.num_atoms
                )));
            }
            let graph = MoleculeGraph::new(&first_atoms(self.lists, num_atoms)?, num_atoms)?;
            self.graphs.push((num_atoms, graph));
            self.graphs.len() - 1
        };
        Ok(&self.graphs[index].1)
    }

    /// The positions with whole molecules (`gmx_rmpbc_copy`, `gmx_rmpbc_apply`), and the number
    /// of bonds that do not fit, as in a molecule that is bonded to its own periodic image.
    ///
    /// # Errors
    /// `InconsistentInput` for more atoms than the system has, or when some interactions have
    /// only a part of their atoms in the frame; and the errors of [`MoleculeGraph::shifts`].
    pub fn whole(&mut self, b: &Matrix3, x: &[RVec]) -> GmxResult<(Vec<RVec>, usize)> {
        let pbc_type = match self.pbc_type {
            PbcType::Unset => guess_pbc_type(b),
            known => known,
        };
        if pbc_type == PbcType::No {
            return Ok((x.to_vec(), 0));
        }
        let (shifts, errors) = self.graph(x.len())?.shifts(pbc_type, b, x)?;
        Ok((shifted(&shifts, b, x), errors))
    }
}

/// The interactions of the first `n` atoms.
fn first_atoms(lists: &InteractionLists, n: usize) -> GmxResult<InteractionLists> {
    let is_in = |a: i32| usize::try_from(a).map_or(true, |a| a < n);
    let mut first = InteractionLists::default();
    for &kind in ALL_INTERACTION_FUNCTIONS.iter().filter(|k| k.num_atoms() > 1) {
        let mut iatoms = Vec::new();
        for entry in lists[kind].iatoms.chunks(kind.num_atoms() + 1) {
            if !entry.get(1).is_some_and(|&a| is_in(a)) {
                continue;
            }
            if entry.last().is_some_and(|&a| !is_in(a)) {
                return Err(GmxError::InconsistentInput(format!(
                    "Molecule in topology has atom numbers below and above natoms ({n}).\nYou are \
                     probably trying to use a trajectory which does not match the first {n} atoms \
                     of the run input file.\nYou can make a matching run input file with gmx \
                     convert-tpr."
                )));
            }
            iatoms.extend(entry);
        }
        first[kind] = InteractionList { iatoms };
    }
    Ok(first)
}
