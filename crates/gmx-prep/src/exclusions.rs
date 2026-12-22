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
// Ported from: src/gromacs/gmxpreprocess/gpp_nextnb.cpp @ ee69e670
//! Exclusions of atoms a small number of bonds apart, and those given in the topology.

use gmx_core::{GmxError, GmxResult};
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;
use gmx_topology::{InteractionFunction, ListOfLists, category};

use crate::types::InteractionTable;

/// Whether a function makes a chemical bond (`IS_CHEMBOND`).
fn is_chemical_bond(f: InteractionFunction) -> bool {
    f.num_atoms() == 2 && f.is(category::CHEMICAL_BOND)
}

/// The atoms at most `num_bonds` bonds from each atom, itself included, in ascending order
/// (`generate_excl`).
///
/// Upstream builds lists for each number of bonds, then sorts and merges them. The result
/// is the same.
///
/// # Errors
/// [`GmxError::InvalidInput`] for a negative number of bonds.
pub(crate) fn within_bonds(
    num_bonds: i32,
    num_atoms: usize,
    interactions: &InteractionTable,
) -> GmxResult<Vec<Vec<i32>>> {
    let num_bonds = usize::try_from(num_bonds)
        .map_err(|_| GmxError::InvalidInput(format!("Can't have {num_bonds} exclusions...")))?;
    let mut neighbours = vec![Vec::new(); num_atoms];
    for f in ALL_INTERACTION_FUNCTIONS.into_iter().filter(|f| is_chemical_bond(*f)) {
        for bond in &interactions[f].list {
            neighbours[bond.atom(0)].push(bond.atom(1));
            neighbours[bond.atom(1)].push(bond.atom(0));
        }
    }
    let mut found_by = vec![usize::MAX; num_atoms];
    let mut out = Vec::with_capacity(num_atoms);
    for i in 0..num_atoms {
        let mut found = vec![i];
        found_by[i] = i;
        let mut shell = 0..1;
        for _ in 0..num_bonds {
            for k in shell.clone() {
                for &j in &neighbours[found[k]] {
                    if found_by[j] != i {
                        found_by[j] = i;
                        found.push(j);
                    }
                }
            }
            shell = shell.end..found.len();
            if shell.is_empty() {
                break;
            }
        }
        found.sort_unstable();
        out.push(found.into_iter().map(|j| i32::try_from(j).unwrap_or(i32::MAX)).collect());
    }
    Ok(out)
}

/// Adds the exclusions of the topology, if there are any (`mergeExclusions`).
///
/// # Errors
/// [`GmxError::InvalidInput`] if they are not for the same number of atoms.
pub(crate) fn merge(lists: &mut [Vec<i32>], more: &[Vec<i32>]) -> GmxResult<()> {
    if !more.is_empty() && more.len() != lists.len() {
        return Err(GmxError::InvalidInput(
            "Exclusions were given before the last atom of the molecule type".to_owned(),
        ));
    }
    for (list, more) in lists.iter_mut().zip(more) {
        list.extend_from_slice(more);
        list.sort_unstable();
        list.dedup();
    }
    Ok(())
}

/// Puts the lists one after the other.
pub(crate) fn join(lists: &[Vec<i32>]) -> GmxResult<ListOfLists> {
    let mut ranges = vec![0];
    let mut elements = Vec::new();
    for list in lists {
        elements.extend_from_slice(list);
        ranges.push(i32::try_from(elements.len()).map_err(|_| {
            GmxError::InvalidInput("There are more than 2^31 exclusions".to_owned())
        })?);
    }
    ListOfLists::new(ranges, elements)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::Interaction;

    #[test]
    fn atoms_of_a_chain_and_a_ring() {
        let mut table = InteractionTable::default();
        for (i, j) in [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 4)] {
            table[InteractionFunction::Bonds].list.push(Interaction::new(&[i, j], &[]));
        }
        // SETTLE is no bond of two atoms, and an angle is no bond.
        table[InteractionFunction::Settle].list.push(Interaction::new(&[0, 6, 5], &[]));
        table[InteractionFunction::Angles].list.push(Interaction::new(&[0, 6, 5], &[]));
        let mut lists = within_bonds(2, 7, &table).unwrap();
        assert_eq!(lists[0], [0, 1, 2]);
        assert_eq!(lists[1], [0, 1, 2, 3]);
        assert_eq!(lists[4], [4, 5, 6]);
        assert_eq!(within_bonds(0, 7, &table).unwrap()[3], [3]);
        assert!(within_bonds(-1, 7, &table).is_err());
        merge(&mut lists, &[]).unwrap();
        assert!(merge(&mut lists, &[vec![1]]).is_err());
        let mut more = vec![Vec::new(); 7];
        more[0] = vec![6, 1];
        merge(&mut lists, &more).unwrap();
        let joined = join(&lists).unwrap();
        assert_eq!((joined.len(), joined.list(0)), (7, &[0, 1, 2, 6][..]));
    }
}
