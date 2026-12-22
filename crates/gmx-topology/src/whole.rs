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
// Ported from: src/gromacs/pbcutil/mshift.cpp, src/gromacs/pbcutil/pbc.cpp @ ee69e670

//! Molecules that are broken over periodic boundaries are made whole again.
//!
//! [`MoleculeGraph`] has the bonds of a molecule; it is walked along them, and each atom goes
//! next to the one before it. [`make_molecules_whole`] does that for all molecules
//! (`do_pbc_mtop`, `do_pbc_first_mtop`).
//!
//! Not ported: screw boundaries, which upstream does not support here either, and the graph
//! for SHAKE blocks (`bShakeOnly`), which nothing uses.

use std::ops::Range;

use gmx_core::pbc::{Pbc, PbcType, box_deformation_rate, correct_velocity_for_displacement};
use gmx_core::{GmxError, GmxResult, IVec, Matrix3, RVec};

use crate::ifunc::{ALL_INTERACTION_FUNCTIONS, category};
use crate::{InteractionFunction, InteractionLists, Mtop};

fn bad(m: impl Into<String>) -> GmxError {
    GmxError::InconsistentInput(m.into())
}

/// Whether bonds connect all atoms of a molecule (`BondedParts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BondedParts {
    /// They do.
    Single,
    /// Other interactions connect some of the parts.
    MultipleConnected,
    /// Nothing connects the parts.
    MultipleDisconnected,
}

/// The atoms of a molecule and what connects them (`t_graph`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoleculeGraph {
    /// Neighbours of each atom.
    edges: Vec<Vec<usize>>,
    parts: BondedParts,
    /// From the first to the last atom with a neighbour (`edgeAtomBegin`, `edgeAtomEnd`).
    connected: Range<usize>,
}

#[derive(Clone, Copy, PartialEq)]
enum Colour {
    White,
    Grey,
    Black,
}

/// Adds the interactions of one kind (`mk_igraph`), with `part` only those that connect
/// different parts. Interactions of atoms behind the last one are left out. Returns whether
/// there were any.
fn add_edges(
    edges: &mut [Vec<usize>],
    kind: InteractionFunction,
    iatoms: &[i32],
    part: Option<&[usize]>,
) -> GmxResult<bool> {
    let num_atoms = kind.num_atoms();
    if num_atoms < 2 {
        return Ok(false);
    }
    let n = edges.len();
    let mut added = false;
    let mut add = |a: usize, b: usize| {
        if !edges[a].contains(&b) {
            edges[a].push(b);
            edges[b].push(a);
        }
        added = true;
    };
    for entry in iatoms.chunks(num_atoms + 1) {
        let atoms = entry[1..]
            .iter()
            .map(|&a| usize::try_from(a).ok())
            .collect::<Option<Vec<usize>>>()
            .filter(|a| a.len() == num_atoms)
            .ok_or_else(|| bad("an interaction of a molecule with atoms it does not have"))?;
        if atoms[0] >= n {
            continue;
        }
        if atoms.iter().any(|&a| a >= n) {
            return Err(GmxError::InconsistentInput(format!(
                "Molecule in topology has atom numbers below and above natoms ({n}).\nYou are \
                 probably trying to use a trajectory which does not match the first {n} atoms of \
                 the run input file.\nYou can make a matching run input file with gmx convert-tpr."
            )));
        }
        if kind == InteractionFunction::Settle {
            add(atoms[0], atoms[1]);
            add(atoms[0], atoms[2]);
            continue;
        }
        for pair in atoms.windows(2) {
            if part.is_none_or(|part| part[pair[0]] != part[pair[1]]) {
                add(pair[0], pair[1]);
            }
        }
    }
    Ok(added)
}

/// The number of the first atom of the part that each atom is in (`determine_graph_parts`).
fn parts_of(edges: &[Vec<usize>]) -> Vec<usize> {
    let mut part = vec![usize::MAX; edges.len()];
    let mut next = Vec::new();
    for first in 0..edges.len() {
        if part[first] == usize::MAX {
            next.push(first);
        }
        while let Some(a) = next.pop() {
            if part[a] == usize::MAX {
                part[a] = first;
                next.extend(&edges[a]);
            }
        }
    }
    part
}

impl MoleculeGraph {
    /// The graph of a molecule of `num_atoms` atoms (`mk_graph_moltype`): its chemical bonds,
    /// and other interactions only between atoms that no bonds connect.
    ///
    /// # Errors
    /// `InconsistentInput` when an interaction has an atom out of range.
    pub fn new(lists: &InteractionLists, num_atoms: usize) -> GmxResult<Self> {
        for kind in ALL_INTERACTION_FUNCTIONS.iter().filter(|k| k.num_atoms() > 0) {
            let stride = kind.num_atoms() + 1;
            let atoms = lists[*kind].iatoms.iter().enumerate().filter(|(i, _)| i % stride != 0);
            if atoms.into_iter().any(|(_, &a)| usize::try_from(a).map_or(true, |a| a >= num_atoms))
            {
                return Err(bad("an interaction of a molecule with atoms it does not have"));
            }
        }
        Self::of_first_atoms(lists, num_atoms)
    }

    /// The graph of the first `num_atoms` atoms of a system (`mk_graph`). Interactions that
    /// start at a later atom are left out.
    ///
    /// # Errors
    /// `InconsistentInput` when an interaction that is needed has only a part of its atoms
    /// there: a bond, or, if bonds do not connect all atoms, any other. GROMACS looks at the
    /// first and the last atom of an interaction and has no defined result where only one in
    /// the middle is missing.
    pub fn of_first_atoms(lists: &InteractionLists, num_atoms: usize) -> GmxResult<Self> {
        let mut edges = vec![Vec::new(); num_atoms];
        let is_bond = |k: &InteractionFunction| k.is(category::CHEMICAL_BOND);
        for &kind in ALL_INTERACTION_FUNCTIONS.iter().filter(|k| is_bond(k)) {
            add_edges(&mut edges, kind, &lists[kind].iatoms, None)?;
        }
        let part = parts_of(&edges);
        let mut parts = BondedParts::Single;
        if part.iter().any(|&p| p != 0) {
            parts = BondedParts::MultipleDisconnected;
            for &kind in ALL_INTERACTION_FUNCTIONS.iter().filter(|k| !is_bond(k)) {
                if add_edges(&mut edges, kind, &lists[kind].iatoms, Some(&part))? {
                    parts = BondedParts::MultipleConnected;
                }
            }
        }
        let has_edge = |e: &Vec<usize>| !e.is_empty();
        let begin = edges.iter().position(has_edge).unwrap_or(num_atoms);
        let end = edges.iter().rposition(has_edge).map_or(num_atoms, |last| last + 1);
        Ok(Self { edges, parts, connected: begin..end })
    }

    /// Whether bonds connect all atoms.
    #[must_use]
    pub fn parts(&self) -> BondedParts {
        self.parts
    }

    /// The number of box vectors to add to each atom so that connected atoms are closest to
    /// each other (`mk_mshift`), and the number of connections that do not fit, as in a
    /// molecule that is bonded to its own periodic image.
    ///
    /// # Errors
    /// `InvalidInput` for a wrong number of atoms, `NotImplemented` for screw boundaries
    /// and `SimulationInstability` when connections do not fit and one of them is longer
    /// than a quarter of the box.
    pub fn shifts(
        &self,
        pbc_type: PbcType,
        b: &Matrix3,
        x: &[RVec],
    ) -> GmxResult<(Vec<IVec>, usize)> {
        let n = self.edges.len();
        if x.len() != n {
            return Err(GmxError::InvalidInput("a molecule of another number of atoms".into()));
        }
        let mut shift: Vec<IVec> = vec![[0; 3]; n];
        let dims = match pbc_type {
            PbcType::No => return Ok((shift, 0)),
            PbcType::Screw => {
                return Err(GmxError::NotImplemented("whole molecules with screw pbc".into()));
            }
            PbcType::XY => 2,
            _ => 3,
        };
        let mut colour = vec![Colour::White; n];
        let mut errors = 0;
        for first in 0..n {
            if colour[first] != Colour::White || self.edges[first].is_empty() {
                continue;
            }
            colour[first] = Colour::Grey;
            let mut num_grey = 1;
            let mut grey = first;
            while num_grey > 0 {
                // There is one at or after `grey`.
                while colour[grey] != Colour::Grey {
                    grey += 1;
                }
                let i = grey;
                colour[i] = Colour::Black;
                num_grey -= 1;
                for &j in &self.edges[i] {
                    let s = neighbour_shift(dims, b, &x[i], &x[j], &shift[i]);
                    if colour[j] == Colour::White {
                        grey = grey.min(j);
                        colour[j] = Colour::Grey;
                        shift[j] = s;
                        num_grey += 1;
                    } else if s != shift[j] {
                        errors += 1;
                    }
                }
            }
        }
        if errors > 0 {
            self.check_lengths(pbc_type, dims, b, x)?;
        }
        Ok((shift, errors))
    }

    /// Adds shifts to positions (`shift_self`). Atoms before the first and after the last that
    /// is connected are left alone; for the others even a shift of 0 makes +0 of -0.
    fn shift_positions(&self, shifts: &[IVec], b: &Matrix3, x: &mut [RVec]) {
        let triclinic = b[1][0] != 0.0 || b[2][0] != 0.0 || b[2][1] != 0.0;
        for (x, s) in x.iter_mut().zip(shifts).take(self.connected.end).skip(self.connected.start) {
            let [tx, ty, tz] = s.map(|s| s as f32);
            if triclinic {
                x[0] = x[0] + tx * b[0][0] + ty * b[1][0] + tz * b[2][0];
                x[1] = x[1] + ty * b[1][1] + tz * b[2][1];
            } else {
                x[0] += tx * b[0][0];
                x[1] += ty * b[1][1];
            }
            x[2] += tz * b[2][2];
        }
    }

    /// Positions with the shifts of [`Self::shifts`], which put bonded atoms next to each
    /// other (`shift_x`).
    #[must_use]
    pub fn shifted(&self, shifts: &[IVec], b: &Matrix3, x: &[RVec]) -> Vec<RVec> {
        let mut x = x.to_vec();
        self.shift_positions(shifts, b, &mut x);
        x
    }

    fn check_lengths(
        &self,
        pbc_type: PbcType,
        dims: usize,
        b: &Matrix3,
        x: &[RVec],
    ) -> GmxResult<()> {
        let pbc = Pbc::new(pbc_type, b)?;
        let norm2 = |v: &RVec| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        let mut longest = 0.0_f32;
        // GROMACS takes the wrong atom where the first ones have no neighbours: finding F-127.
        for (i, neighbours) in self.edges[self.connected.clone()].iter().enumerate() {
            for &j in neighbours {
                longest = longest.max(norm2(&pbc.dx(x[i], x[j])));
            }
        }
        let longest = longest.sqrt();
        let smallest = b[..dims].iter().map(|v| norm2(v).sqrt()).fold(f32::INFINITY, f32::min);
        if longest < 0.25 * smallest {
            return Ok(());
        }
        let above = if longest >= 0.5 * smallest { "above" } else { "close to" };
        let why = if self.parts == BondedParts::MultipleConnected {
            "This molecule type consists of multiple parts, e.g. monomers, that are connected by \
             interactions that are not chemical bonds, e.g. restraints. Such systems can not be \
             treated. The only solution is increasing the box size."
        } else {
            "Either you have excessively large distances between atoms in bonded interactions or \
             your system is exploding."
        };
        Err(GmxError::SimulationInstability(format!(
            "There are inconsistent shifts over periodic boundaries in a molecule type consisting \
             of {} atoms. The longest distance involved in such interactions is {longest:.3} nm \
             which is {above} half the box length. {why}",
            self.edges.len()
        )))
    }
}

/// The shift of an atom at `xj` that is bonded to one at `xi` with shift `si`
/// (`mk_1shift`, `mk_1shift_tric`).
fn neighbour_shift(dims: usize, b: &Matrix3, xi: &RVec, xj: &RVec, si: &IVec) -> IVec {
    let mut dx: RVec = std::array::from_fn(|d| xi[d] - xj[d]);
    let mut shift = [0; 3];
    // In a rectangular box the terms with other dimensions vanish.
    for m in (0..dims).rev() {
        let half = b[m][m] * 0.5;
        shift[m] = si[m];
        if dx[m] < -half {
            shift[m] -= 1;
            (0..m).for_each(|d| dx[d] += b[m][d]);
        } else if dx[m] >= half {
            shift[m] += 1;
            (0..m).for_each(|d| dx[d] -= b[m][d]);
        }
    }
    shift
}

/// Makes all molecules whole (`do_pbc_mtop`). `deformation` has the velocities of the box
/// and of the atoms in a box that deforms, which are corrected for the displacement.
///
/// Returns the number of connections that do not fit, see [`MoleculeGraph::shifts`].
///
/// # Errors
/// `InconsistentInput` when positions, velocities and topology do not match, and those of
/// [`MoleculeGraph`].
pub fn make_molecules_whole(
    mtop: &Mtop,
    pbc_type: PbcType,
    b: &Matrix3,
    x: &mut [RVec],
    deformation: Option<(&Matrix3, &mut [RVec])>,
) -> GmxResult<usize> {
    let (rate, mut v) = match deformation {
        Some((deform, v)) if v.len() == x.len() => (box_deformation_rate(deform, b), Some(v)),
        Some(_) => return Err(bad("positions and velocities of different numbers of atoms")),
        None => ([[0.0; 3]; 3], None),
    };
    let mut start = 0;
    let mut errors = 0;
    for block in &mtop.molblock {
        let molecule = usize::try_from(block.type_)
            .ok()
            .and_then(|t| mtop.moltype.get(t))
            .ok_or_else(|| bad("a block of molecules without type"))?;
        let n = molecule.atoms.atom.len();
        let graph = MoleculeGraph::new(&molecule.ilist, n)?;
        for _ in 0..block.nmol {
            let range = start..start + n;
            start += n;
            let x = x.get_mut(range.clone()).ok_or_else(|| bad("fewer positions than atoms"))?;
            if n == 1 {
                continue;
            }
            let (shifts, wrong) = graph.shifts(pbc_type, b, x)?;
            errors += wrong;
            let before = v.is_some().then(|| x.to_vec());
            graph.shift_positions(&shifts, b, x);
            if let (Some(v), Some(before)) = (&mut v, before) {
                for ((v, x), old) in v[range].iter_mut().zip(x.iter()).zip(&before) {
                    let moved = std::array::from_fn(|d| x[d] - old[d]);
                    correct_velocity_for_displacement(true, &rate, v, moved);
                }
            }
        }
    }
    if start == x.len() { Ok(errors) } else { Err(bad("more positions than atoms")) }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    const BOX: Matrix3 = [[4.0, 0.0, 0.0], [1.0, 4.0, 0.0], [1.0, 1.0, 4.0]];

    fn lists(kind: InteractionFunction, iatoms: &[i32]) -> InteractionLists {
        let mut lists = InteractionLists::default();
        lists[kind].iatoms = iatoms.to_vec();
        lists
    }

    #[test]
    fn bonded_atoms_come_together() {
        let bonds = lists(InteractionFunction::Bonds, &[0, 0, 1, 0, 1, 2]);
        let graph = MoleculeGraph::new(&bonds, 3).unwrap();
        assert_eq!(graph.parts(), BondedParts::Single);
        // The second atom is one a and one c further, the third one c more.
        let x = [[0.5, 0.5, 0.5], [5.75, 1.5, 4.5], [6.75, 2.5, 8.5]];
        let (shifts, errors) = graph.shifts(PbcType::Xyz, &BOX, &x).unwrap();
        assert_eq!((&shifts[..], errors), (&[[0, 0, 0], [-1, 0, -1], [-1, 0, -2]][..], 0));
        // Without periodicity along z that stays.
        assert!(graph.shifts(PbcType::XY, &BOX, &x).unwrap().0.iter().all(|s| s[2] == 0));
        assert_eq!(graph.shifts(PbcType::No, &BOX, &x).unwrap().0, [[0; 3]; 3]);
        assert!(graph.shifts(PbcType::Screw, &BOX, &x).is_err());
        assert!(graph.shifts(PbcType::Xyz, &BOX, &x[1..]).is_err());
    }

    #[test]
    fn parts_and_what_connects_them() {
        let mut two = lists(InteractionFunction::Bonds, &[0, 0, 1, 0, 2, 3]);
        let graph = |lists: &InteractionLists| MoleculeGraph::new(lists, 4);
        assert_eq!(graph(&two).unwrap().parts(), BondedParts::MultipleDisconnected);
        // An angle over the gap; within a part it adds nothing.
        two[InteractionFunction::Angles].iatoms = vec![0, 0, 1, 2];
        let connected = graph(&two).unwrap();
        assert_eq!(connected.parts(), BondedParts::MultipleConnected);
        assert_eq!(connected.edges, [vec![1], vec![0, 2], vec![3, 1], vec![2]]);
        two[InteractionFunction::Angles].iatoms = vec![0, 0, 1, 4];
        assert!(graph(&two).is_err());
    }

    #[test]
    fn a_molecule_bonded_to_its_image() {
        let ring =
            lists(InteractionFunction::Bonds, &[0, 0, 1, 0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 0]);
        let graph = MoleculeGraph::new(&ring, 5).unwrap();
        let along = |step: f32| [0.0, 1.0, 2.0, 3.0, 4.0].map(|i| [i * step, 0.0, 0.0]);
        let b = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
        // The bonds go around the box, but none is longer than a quarter of it.
        assert!(graph.shifts(PbcType::Xyz, &b, &along(0.8)).unwrap().1 > 0);
        let mut wide = along(0.8);
        wide[1][0] = 1.1;
        assert!(matches!(
            graph.shifts(PbcType::Xyz, &b, &wide),
            Err(GmxError::SimulationInstability(_))
        ));
    }
}
