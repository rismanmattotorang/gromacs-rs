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
// Ported from: src/gromacs/gmxpreprocess/grompp.cpp @ ee69e670
//! The reference positions of position restraints (`gen_posres`, `calcPosresCom`).
//!
//! # Differences from GROMACS
//! * A file with fewer atoms than the molecules with restraints need is an error; GROMACS
//!   reads beyond the end of its list.

use std::path::Path;

use gmx_core::pbc::num_pbc_dimensions;
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_integrate::coupling::pressure::invert_box_matrix;
use gmx_io::ctext::fmt_f;
use gmx_topology::mtop::AtomGroupType;
use gmx_topology::{InteractionFunction, Mtop};

use crate::structure::Structure;
use crate::system_checks::periodicity;
use crate::types::Molecule;
use crate::warnings::Warnings;

/// `RefCoordScaling::All`
const SCALE_ALL: i32 = 1;

/// The number of periodic dimensions.
fn periodic(pbc_type: i32) -> GmxResult<usize> {
    Ok(usize::try_from(num_pbc_dimensions(periodicity(pbc_type))?).unwrap_or(0))
}

/// Positions as multiples of the first `n` box vectors.
fn to_fractions(x: &mut RVec, inverse: &Matrix3, n: usize) {
    for j in 0..n {
        x[j] *= inverse[j][j];
        for k in j + 1..n {
            x[j] += inverse[k][j] * x[k];
        }
    }
}

/// Reads the positions for one of the states from a structure file (`read_posres`).
///
/// # Errors
/// The structure has too few atoms, or its box cannot be used.
pub(crate) fn set(
    mtop: &mut Mtop,
    molecules: &[Molecule],
    state_b: bool,
    file: &Path,
    structure: &Structure,
    (scaling, pbc_type): (i32, i32),
    w: &mut Warnings,
) -> GmxResult<()> {
    use InteractionFunction::{FlatBottomedPositionRestraints, PositionRestraints};
    let num_atoms = structure.x.len();
    let (name, total) = (file.display(), mtop.natoms);
    if i32::try_from(num_atoms).ok() != Some(total) {
        w.warning(format!(
            "The number of atoms in {name} ({num_atoms}) does not match the number of atoms in the \
             topology ({total}). Will assume that the first {} atoms in the topology and {name} \
             match.",
            num_atoms.min(usize::try_from(total).unwrap_or(0))
        ));
    }
    let dimensions = periodic(pbc_type)?;
    let mut inverse = None;
    if scaling != 0 {
        let mut b = structure.box_;
        for d in dimensions..3 {
            b[d] = [0.0; 3];
            b[d][d] = 1.0;
        }
        inverse = (scaling == SCALE_ALL).then_some(invert_box_matrix(&b)?);
    }
    let mut first = 0;
    for block in &mut mtop.molblock {
        let kind = usize::try_from(block.type_).ok().and_then(|t| molecules.get(t));
        let kind = kind.ok_or_else(|| GmxError::Internal("no such molecule type".into()))?;
        let count = usize::try_from(block.nmol).unwrap_or(0) * kind.atoms.len();
        let restraints = [PositionRestraints, FlatBottomedPositionRestraints]
            .map(|f| &kind.interactions[f].list);
        for restraint in restraints.into_iter().flatten() {
            let atom = restraint.atom(0);
            if atom >= num_atoms {
                return Err(GmxError::InvalidInput(format!(
                    "Position restraint atom index ({}) in moltype '{}' is larger than number of \
                     atoms in {name} ({num_atoms}).\n",
                    atom + 1,
                    kind.name
                )));
            }
        }
        if restraints.iter().any(|r| !r.is_empty()) {
            let x = structure.x.get(first..first + count).ok_or_else(|| {
                GmxError::InvalidInput(format!(
                    "{name} has no positions for all molecules of type '{}'",
                    kind.name
                ))
            })?;
            let mut x = x.to_vec();
            if let Some(inverse) = &inverse {
                x.iter_mut().for_each(|x| to_fractions(x, inverse, dimensions));
            }
            *if state_b { &mut block.posres_xb } else { &mut block.posres_xa } = x;
        }
        first += count;
    }
    Ok(())
}

/// Mass and position of the center of mass of a group while it is summed up.
#[derive(Debug, Clone, Default)]
struct Center {
    atoms: usize,
    sum: [f64; 3],
    mass: f64,
}

impl Center {
    fn position(&self) -> RVec {
        if self.mass > 0.0 {
            let inverse = 1.0 / self.mass as f32;
            self.sum.map(|s| s as f32 * inverse)
        } else {
            [0.0; 3]
        }
    }
}

/// Makes the reference positions of a state relative to the center of mass, for each group of
/// which the motion of the center is removed. Gives the centers in units of the box vectors
/// (`calcPosresCom`).
///
/// # Errors
/// The box cannot be used.
pub(crate) fn subtract_centers(
    mtop: &mut Mtop,
    state_b: bool,
    pbc_type: i32,
    b: &Matrix3,
    log: &mut Vec<String>,
) -> GmxResult<Vec<RVec>> {
    let kind = AtomGroupType::MassCenterVelocityRemoval;
    let groups = &mtop.groups;
    let num_groups = groups.groups[kind as usize].len();
    let mut centers = vec![Center::default(); num_groups + 1];
    let dimensions = periodic(pbc_type)?;
    let start = |i: usize| {
        let start = mtop.molecule_block_indices.get(i).map(|m| m.global_atom_start);
        start.and_then(|s| usize::try_from(s).ok()).unwrap_or(0)
    };
    for (i, block) in mtop.molblock.iter().enumerate() {
        let atoms = usize::try_from(block.type_).ok().and_then(|t| mtop.moltype.get(t));
        let Some(atoms) = atoms.map(|k| &k.atoms.atom) else { continue };
        let x = if state_b { &block.posres_xb } else { &block.posres_xa };
        for (a, x) in x.iter().enumerate() {
            let mass = f64::from(atoms[a % atoms.len()].m);
            let group = usize::from(groups.group_of(kind, start(i) + a));
            let center = centers
                .get_mut(group)
                .ok_or_else(|| GmxError::Internal("an atom without a group".into()))?;
            (0..3).for_each(|d| center.sum[d] += mass * f64::from(x[d]));
            center.mass += mass;
            center.atoms += 1;
        }
    }
    let rest = centers[num_groups].atoms;
    if rest == 0 {
        centers.pop();
    }
    let mut centers: Vec<RVec> = centers.iter().map(Center::position).collect();
    let starts: Vec<usize> = (0..mtop.molblock.len()).map(start).collect();
    for (block, start) in mtop.molblock.iter_mut().zip(starts) {
        let x = if state_b { &mut block.posres_xb } else { &mut block.posres_xa };
        for (a, x) in x.iter_mut().enumerate() {
            let group = usize::from(groups.group_of(kind, start + a));
            if let Some(center) = centers.get(group) {
                (0..dimensions).for_each(|d| x[d] -= center[d]);
            }
        }
    }
    for (i, center) in centers.iter().enumerate() {
        let index = groups.groups[kind as usize].get(i).and_then(|g| usize::try_from(*g).ok());
        let name = match index.and_then(|g| groups.group_names.get(g)) {
            Some(name) => format!("{name}:"),
            None => format!("rest or system ({rest}):"),
        };
        let [x, y, z] = center.map(|c| fmt_f(f64::from(c), 6, 3));
        log.push(format!("  {name:<12}\t{x} {y} {z}"));
    }
    let inverse = invert_box_matrix(b)?;
    centers.iter_mut().for_each(|c| to_fractions(c, &inverse, dimensions));
    Ok(centers)
}
