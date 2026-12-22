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
// Ported from: src/gromacs/gmxpreprocess/topshake.cpp @ ee69e670
//! Bonds and angles turned into constraints, as the run parameter `constraints` asks.

use gmx_core::units::DEG2RAD;
use gmx_core::{GmxError, GmxResult};
use gmx_io::pdb::is_hydrogen;
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;
use gmx_topology::{InteractionFunction, category};

use crate::types::{Interaction, InteractionTable};

/// What to constrain (`eshNONE` and so on).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BondConstraints {
    /// Only what the topology constrains.
    #[default]
    None,
    /// Bonds with hydrogen.
    HBonds,
    /// All bonds.
    AllBonds,
    /// All bonds and the angles with two hydrogens, or with a hydrogen at an oxygen.
    HAngles,
    /// All bonds and angles.
    AllAngles,
}

/// Replaces bonds and angles by constraints (`make_shake`).
///
/// # Errors
/// [`GmxError::InvalidInput`] if an angle cannot be constrained, because it has a bond
/// without a length, no bond, or bonds of two functions. Upstream never returns then.
pub(crate) fn make_constraints(
    interactions: &mut InteractionTable,
    atom_names: &[String],
    what: BondConstraints,
) -> GmxResult<()> {
    if what == BondConstraints::None {
        return Ok(());
    }
    let name = |i: usize| atom_names.get(i).map_or("", String::as_str);
    let hydrogens =
        |t: &Interaction, n: usize| (0..n).filter(|i| is_hydrogen(name(t.atom(*i)))).count();
    if matches!(what, BondConstraints::HAngles | BondConstraints::AllAngles) {
        let of = |flag| ALL_INTERACTION_FUNCTIONS.into_iter().filter(move |f| f.is(flag));
        for bond in of(category::CHEMICAL_BOND) {
            if interactions[bond].list.is_empty() {
                continue;
            }
            for angle in of(category::ANGLE) {
                let mut n = 0;
                while let Some(&this) = interactions[angle].list.get(n) {
                    let count = hydrogens(&this, 3);
                    let centre = name(this.atom(1)).as_bytes().first().copied();
                    let constrain = what == BondConstraints::AllAngles
                        || count > 1
                        || (count == 1 && matches!(centre, Some(b'o' | b'O')));
                    if !constrain {
                        n += 1;
                        continue;
                    }
                    let length = angle_length(&this, &interactions[bond].list)?;
                    if bond == InteractionFunction::ConnectBonds {
                        return Err(GmxError::InvalidInput(format!(
                            "Can not constrain all angles when they involved bonds of type {}",
                            bond.info().long_name
                        )));
                    }
                    let ends = [this.atoms()[0], this.atoms()[2]];
                    let constraint = Interaction::new(&ends, &[length, length]);
                    interactions[InteractionFunction::Constraints].list.push(constraint);
                    interactions[angle].list.swap_remove(n);
                }
            }
        }
    }
    for f in ALL_INTERACTION_FUNCTIONS.into_iter().filter(|f| f.is(category::B_TYPE)) {
        let mut constraints = Vec::new();
        interactions[f].list.retain(|t| {
            let constrain = what != BondConstraints::HBonds || hydrogens(t, 2) > 0;
            if constrain {
                constraints.push(Interaction::new(t.atoms(), &[t.params[0], t.params[2]]));
            }
            !constrain
        });
        interactions[InteractionFunction::Constraints].list.append(&mut constraints);
    }
    Ok(())
}

/// The distance between the ends of an angle.
fn angle_length(angle: &Interaction, bonds: &[Interaction]) -> GmxResult<f32> {
    let [i, j, k] = [0, 1, 2].map(|n| angle.atoms()[n]);
    let (mut b_ij, mut b_jk) = (0.0f32, 0.0f32);
    for bond in bonds {
        let (a, b) = (bond.atoms()[0], bond.atoms()[1]);
        if (a, b) == (i, j) || (a, b) == (j, i) {
            b_ij = bond.params[0];
        }
        if (a, b) == (k, j) || (a, b) == (j, k) {
            b_jk = bond.params[0];
        }
    }
    if b_ij == 0.0 || b_jk == 0.0 {
        return Err(GmxError::InvalidInput(format!(
            "Cannot constrain the angle of atoms {} {} {}: its two bonds must have the same \
             function and a length",
            i + 1,
            j + 1,
            k + 1
        )));
    }
    let squares = b_ij * b_ij + b_jk * b_jk;
    let cosine = (DEG2RAD * f64::from(angle.params[0])).cos();
    let product = 2.0 * f64::from(b_ij) * f64::from(b_jk) * cosine;
    Ok((f64::from(squares) - product).sqrt() as f32)
}
