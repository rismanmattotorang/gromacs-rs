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
// Ported from: src/gromacs/gmxpreprocess/massrepartitioning.cpp @ ee69e670
//! Making light atoms heavier at the cost of the atoms that they are bound to, so that
//! longer time steps are possible (`repartitionAtomMasses`).

use gmx_core::{GmxError, GmxResult};
use gmx_topology::ifunc::category;
use gmx_topology::{InteractionFunction, MolType, Mtop};

use crate::mdp::general;
use crate::warnings::Warnings;

/// What an atom is bound to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Partner {
    None,
    One(usize),
    Several,
}

/// The partner of each atom. The first atom of a molecule with SETTLE counts as bound to the
/// first atom of the molecule.
fn partners(kind: &MolType) -> GmxResult<Vec<Partner>> {
    let mut out = vec![Partner::None; kind.atoms.len()];
    let index = |a: i32| {
        let a = usize::try_from(a).ok().filter(|a| *a < kind.atoms.len());
        a.ok_or_else(|| GmxError::InvalidInput("A bond has an atom that does not exist".into()))
    };
    let mut bind = |a: usize, b: usize| {
        out[a] = if out[a] == Partner::None { Partner::One(b) } else { Partner::Several };
    };
    let bonds = kind.ilist.with_category(category::CHEMICAL_BOND);
    for (_, list) in bonds.filter(|(f, _)| *f != InteractionFunction::Settle) {
        for (_, atoms) in list.entries(2) {
            let (a, b) = (index(atoms[0])?, index(atoms[1])?);
            bind(a, b);
            bind(b, a);
        }
    }
    for (_, atoms) in kind.ilist[InteractionFunction::Settle].entries(3) {
        let heavy = index(atoms[0])?;
        for light in &atoms[1..] {
            let light = index(*light)?;
            out[light] =
                if out[light] == Partner::None { Partner::One(heavy) } else { Partner::Several };
        }
        out[heavy] = Partner::One(0);
    }
    Ok(out)
}

/// Gives all atoms at least `factor` times the smallest mass in the system, if they are bound
/// to one other atom that is heavy enough. Mistakes are messages in `w`.
///
/// # Errors
/// A bond has atoms that do not exist.
pub fn repartition(
    mtop: &mut Mtop,
    free_energy: bool,
    factor: f32,
    log: &mut Vec<String>,
    w: &mut Warnings,
) -> GmxResult<()> {
    let masses = mtop.moltype.iter().flat_map(|k| &k.atoms.atom).map(|a| a.m);
    let smallest = masses.filter(|m| *m > 0.0).fold(f32::MAX, |a, b| if b < a { b } else { a });
    let least = factor * smallest;
    log.push(format!(
        "The smallest mass in the system is {}, setting the minimum mass to {}",
        general(f64::from(smallest)),
        general(f64::from(least))
    ));
    let mut partner_too_light = false;
    let (mut unbound, mut several) = (0, 0);
    for kind in &mut mtop.moltype {
        let partners = partners(kind)?;
        let atoms = &mut kind.atoms.atom;
        let changes = |a: usize| atoms[a].m != atoms[a].m_b;
        let bad = (0..atoms.len()).any(|a| {
            let of_partner = matches!(partners[a], Partner::One(b) if changes(b));
            (atoms[a].m < least || atoms[a].m_b < least) && (changes(a) || of_partner)
        });
        if free_energy && bad {
            w.error("Hydrogen mass repartitioning is not supported with perturbed masses");
            return Ok(());
        }
        let original: Vec<f32> = atoms.iter().map(|a| a.m).collect();
        for a in 0..atoms.len() {
            if original[a] <= 0.0 || original[a] >= least || original[a].is_nan() {
                continue;
            }
            match partners[a] {
                Partner::None => unbound += 1,
                Partner::Several => several += 1,
                Partner::One(b) => {
                    let missing = least - atoms[a].m;
                    if original[b] - missing < least {
                        partner_too_light = true;
                        continue;
                    }
                    atoms[a].m = least;
                    atoms[a].m_b = least;
                    atoms[b].m -= missing;
                    atoms[b].m_b -= missing;
                    partner_too_light |= atoms[b].m < least;
                }
            }
        }
    }
    if partner_too_light {
        w.error(
            "Light atoms are bound to at least one atom that has a too low mass for repartitioning",
        );
    }
    if unbound > 0 {
        w.warning(format!(
            "The are {unbound} atoms that have a mass below the mass repartitioning limit but are \
             not bound. These masses cannot be repartitioned."
        ));
    }
    if several > 0 {
        w.error(format!(
            "The are {several} atoms that have a mass below the mass repartitioning limit and have \
             multiple bonds, whereas they should have only one bond."
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::float_cmp)]
mod tests {
    // The tests of `gmxpreprocess/tests/massrepartitioning.cpp`, and more.
    use gmx_topology::{InteractionFunction, MolBlock, MolType};

    use super::*;
    use crate::warnings::Severity;

    fn run(masses: &[f32], bonds: &[[i32; 2]], factor: f32) -> (Vec<f32>, [usize; 2]) {
        let mut kind = MolType::default();
        for m in masses {
            kind.atoms.atom.push(gmx_topology::Atom { m: *m, m_b: *m, ..Default::default() });
        }
        for [a, b] in bonds {
            kind.ilist[InteractionFunction::ConnectBonds].iatoms.extend([0, *a, *b]);
        }
        let mut mtop = Mtop {
            moltype: vec![kind],
            molblock: vec![MolBlock { type_: 0, nmol: 1, ..Default::default() }],
            ..Default::default()
        };
        let mut w = Warnings::new(true);
        repartition(&mut mtop, false, factor, &mut Vec::new(), &mut w).unwrap();
        let masses = mtop.moltype[0].atoms.atom.iter().map(|a| a.m).collect();
        (masses, [Severity::Error, Severity::Warning].map(|s| w.count(s)))
    }

    #[test]
    fn light_atoms_get_mass_from_their_partner() {
        let bonds = [[0, 2], [1, 2]];
        assert_eq!(run(&[2.0, 3.0, 20.0], &bonds, 3.0), (vec![6.0, 6.0, 13.0], [0, 0]));
        // A mass of zero is none, and one that is large enough stays.
        let bonds = [[0, 1], [2, 1]];
        assert_eq!(run(&[2.0, 20.0, 0.0], &bonds, 3.0), (vec![6.0, 16.0, 0.0], [0, 0]));
        assert_eq!(run(&[2.0, 20.0, 6.0], &bonds, 3.0), (vec![6.0, 16.0, 6.0], [0, 0]));
    }

    #[test]
    fn what_cannot_be_repartitioned_is_reported() {
        assert_eq!(run(&[2.0, 20.0], &[], 3.0).1, [0, 1]);
        assert_eq!(run(&[2.0, 3.0, 12.0], &[[0, 2], [1, 2]], 3.0).1, [1, 0]);
        assert_eq!(run(&[2.0, 20.0, 20.0], &[[0, 1], [0, 2]], 3.0).1, [1, 0]);
    }
}
