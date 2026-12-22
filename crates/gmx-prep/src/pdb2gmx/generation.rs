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
// Ported from: src/gromacs/gmxpreprocess/gen_ad.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/gpp_nextnb.cpp @ ee69e670

//! Angles, dihedrals, pairs and exclusions, made from the bonds and the building blocks of a
//! chain.
//!
//! # Differences from GROMACS
//! * Two improper dihedrals between the same atoms keep their order. In GROMACS that depends
//!   on the C++ library.

use gmx_core::GmxResult;
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;
use gmx_topology::{InteractionFunction, category};

use super::database::{Bonded, BondedKind, BondedLists, BuildingBlock};
use super::dialog::Dialog;
use super::invalid;
use super::model::{Missing, Model, RingEnds, across_ring, without_first};
use super::special_bonds::FoundBond;
use super::terms::{Term, Terms};

/// The atoms with a chemical bond to each atom, in ascending order (`gen_nnb`). An atom with
/// two bonds to another is in the list twice.
fn neighbours(terms: &Terms, num_atoms: usize) -> Vec<Vec<usize>> {
    let mut lists = vec![Vec::new(); num_atoms];
    for f in ALL_INTERACTION_FUNCTIONS {
        if f.num_atoms() == 2 && f.is(category::CHEMICAL_BOND) {
            for term in &terms[f] {
                lists[term.atoms[0]].push(term.atoms[1]);
                lists[term.atoms[1]].push(term.atoms[0]);
            }
        }
    }
    for list in &mut lists {
        list.sort_unstable();
    }
    lists
}

/// Whether two atoms with three bonds between them are not closer by another way
/// (`nb_dist`).
fn is_far(near: &[Vec<usize>], a: usize, b: usize) -> bool {
    a != b && !near[a].contains(&b) && !near[a].iter().any(|i| near[*i].contains(&b))
}

/// The atom names as the building block of a residue has them (`get_atomnames_min`).
fn names_in(model: &Model, atoms: &[usize], residue: usize) -> Vec<String> {
    let name = |i: &usize| {
        let atom = &model.atoms[*i];
        let sign = match atom.residue().cmp(&residue) {
            std::cmp::Ordering::Less => "-",
            std::cmp::Ordering::Equal => "",
            std::cmp::Ordering::Greater => "+",
        };
        format!("{sign}{}", atom.name)
    };
    atoms.iter().map(name).collect()
}

/// Calls `found` for the interactions in the building blocks that are between these atoms, in
/// one or the other order. Only those of the first and the last of their residues are
/// searched.
fn search(
    model: &Model,
    atoms: &[usize],
    kind: BondedKind,
    bonded: &mut [BondedLists],
    mut found: impl FnMut(&Bonded),
) {
    let residues = || atoms.iter().map(|i| model.atoms[*i].residue());
    let (Some(first), Some(last)) = (residues().min(), residues().max()) else { return };
    for r in [first, last].into_iter().take(if first == last { 1 } else { 2 }) {
        let names = names_in(model, atoms, r);
        for item in &mut bonded[r][kind].list {
            if names == item.atoms || names.iter().rev().eq(&item.atoms) {
                item.matched = true;
                found(item);
            }
        }
    }
}

/// Finds the atoms of an interaction of the building block of a residue that was not found
/// by bonds. They need not all be there.
fn find_atoms(
    model: &Model,
    item: &Bonded,
    residue: usize,
    kind: &str,
    rings: &RingEnds,
) -> GmxResult<Option<Vec<usize>>> {
    let mut atoms = Vec::new();
    for name in &item.atoms {
        let (name, residue) = if name.starts_with('-') {
            let previous = across_ring(rings, residue, false).or_else(|| residue.checked_sub(1));
            (without_first(name), previous)
        } else if name.starts_with('+') {
            let next = across_ring(rings, residue, true).unwrap_or(residue + 1);
            (without_first(name), Some(next))
        } else {
            (name.as_str(), Some(residue))
        };
        let Some(residue) = residue else { return Ok(None) };
        let Some(atom) = model.find_in(name, residue, Missing::Allowed(kind))? else {
            return Ok(None);
        };
        atoms.push(atom);
    }
    Ok(Some(atoms))
}

/// Whether two dihedrals turn about the same bond (`is_dihedral_on_same_bond`).
fn is_on_same_bond(a: &Term, b: &Term) -> bool {
    let (a, b) = (&a.atoms, &b.atoms);
    (a[1] == b[1] && a[2] == b[2]) || (a[1] == b[2] && a[2] == b[1])
}

/// How many of the two ends of a dihedral are hydrogens (`n_hydro`).
fn num_hydrogens(model: &Model, term: &Term) -> usize {
    let is_hydrogen = |i: usize| match model.atoms[i].name.as_bytes() {
        [b'H' | b'h', ..] => true,
        [d, b'H' | b'h', ..] => d.is_ascii_digit(),
        _ => false,
    };
    usize::from(is_hydrogen(term.atoms[0])) + usize::from(is_hydrogen(term.atoms[3]))
}

/// Keeps those dihedrals that the force field wants (`clean_dih`): the listed ones, and for
/// other bonds that with the fewest hydrogens at its ends, or all.
fn clean_dihedrals(
    model: &Model,
    dihedrals: &[Term],
    impropers: &[Term],
    block: &BuildingBlock,
    dialog: &mut Dialog,
) -> GmxResult<Vec<Term>> {
    let mut kept = Vec::new();
    let mut i = 0;
    while let Some(first) = dihedrals.get(i) {
        i += 1;
        if !first.is_listed
            && block.impropers_replace_dihedrals
            && impropers.iter().any(|t| is_on_same_bond(first, t))
        {
            continue;
        }
        if block.keep_all_dihedrals {
            kept.push(first.clone());
            continue;
        }
        let more =
            dihedrals[i..].iter().take_while(|t| is_on_same_bond(first, t) && !t.is_listed).count();
        let mut best = first;
        for term in &dihedrals[i..i + more] {
            if num_hydrogens(model, term) < num_hydrogens(model, best) {
                best = term;
            }
        }
        i += more;
        if first.is_listed && num_hydrogens(model, best) < num_hydrogens(model, first) {
            let name = |t: &Term| {
                let numbers: Vec<String> = t.atoms.iter().map(|a| (a + 1).to_string()).collect();
                numbers.join("-")
            };
            dialog.say(&format!(
                "WARNING: Generated dihedral {} with more heavy atoms is\n         ignored since \
                 {} was set in the rtp entry.",
                name(best),
                name(first)
            ))?;
        }
        kept.push(if first.is_listed { first } else { best }.clone());
    }
    Ok(kept)
}

/// The improper dihedrals of the building blocks and of special bonds (`get_impropers`).
fn find_impropers(
    model: &Model,
    bonded: &[BondedLists],
    missing: Missing,
    rings: &RingEnds,
    special_bonds: &[FoundBond],
) -> GmxResult<Vec<Term>> {
    let mut impropers = Vec::new();
    let mut start = 0;
    for (r, lists) in bonded.iter().enumerate() {
        for item in &lists[BondedKind::ImproperDihedrals].list {
            let mut atoms = Vec::new();
            for name in &item.atoms {
                let Some(atom) = model.find(name, start, missing, rings)? else { break };
                atoms.push(atom);
            }
            if atoms.len() == 4 {
                impropers.push(Term::named(&atoms, &item.params));
            }
        }
        start += model.atoms[start..].iter().take_while(|a| a.residue() == r).count();
    }
    for bond in special_bonds {
        let Some(names) = &bond.improper else { continue };
        let mut atoms = Vec::new();
        for name in names {
            let residue = match (name.as_bytes().first(), name.get(2..)) {
                (Some(b'A'), Some(_)) => bond.residues[0],
                (Some(b'B'), Some(_)) => bond.residues[1],
                _ => {
                    return Err(invalid(format!(
                        "Format of custom improper dihedral atom {name} in specbond.dat is \
                         incorrect."
                    )));
                }
            };
            let missing = Missing::Allowed("improper");
            let Some(atom) = model.find_in(&name[2..], residue, missing)? else { break };
            atoms.push(atom);
        }
        if atoms.len() == 4 {
            impropers.push(Term { is_ordered: true, ..Term::new(&atoms, &[]) });
        }
    }
    Ok(impropers)
}

/// The exclusions that the building blocks have (`gen_excls`), at the atom with the lower
/// number.
fn find_exclusions(
    model: &Model,
    bonded: &[BondedLists],
    missing: Missing,
    rings: &RingEnds,
) -> GmxResult<Vec<Vec<usize>>> {
    let mut exclusions = vec![Vec::new(); model.atoms.len()];
    let mut start = 0;
    while let Some(first) = model.atoms.get(start) {
        let r = first.residue();
        for item in &bonded[r][BondedKind::Exclusions].list {
            let a = model.find(&item.atoms[0], start, missing, rings)?;
            let b = model.find(&item.atoms[1], start, missing, rings)?;
            if let (Some(a), Some(b)) = (a, b) {
                exclusions[a.min(b)].push(a.max(b));
            }
        }
        start += model.atoms[start..].iter().take_while(|a| a.residue() == r).count();
    }
    for list in &mut exclusions {
        list.sort_unstable();
    }
    Ok(exclusions)
}

/// Removes exclusions that already follow from the bonds, up to three of them
/// (`clean_excls`). After one is removed the next in the list is not looked at.
fn clean_exclusions(near: &[Vec<usize>], num_bonds: i32, exclusions: &mut [Vec<usize>]) {
    fn remove(list: &mut Vec<usize>, atom: usize) {
        let mut e = 0;
        while e < list.len() {
            if list[e] == atom {
                list.remove(e);
            }
            e += 1;
        }
    }
    for (i, list) in exclusions.iter_mut().enumerate().filter(|(_, l)| !l.is_empty()) {
        for &j in near[i].iter().filter(|_| num_bonds >= 1) {
            remove(list, j);
            for &k in near[j].iter().filter(|_| num_bonds >= 2) {
                remove(list, k);
                for &l in near[k].iter().filter(|_| num_bonds >= 3) {
                    remove(list, l);
                }
            }
        }
    }
}

/// Makes the interactions of a chain that follow from its bonds, and those that its building
/// blocks list, and returns its exclusions (`gen_pad`). `bonded` has the lists for each
/// residue, with the changes to termini, and `blocks` its building block.
///
/// # Errors
/// `InvalidInput` if an atom of an exclusion or an improper dihedral is not there, unless
/// `can_miss`.
#[allow(clippy::too_many_arguments)]
pub(super) fn generate(
    model: &Model,
    blocks: &[BuildingBlock],
    bonded: &mut [BondedLists],
    terms: &mut Terms,
    rings: &RingEnds,
    special_bonds: &[FoundBond],
    can_miss: bool,
    dialog: &mut Dialog,
) -> GmxResult<Vec<Vec<usize>>> {
    let near = neighbours(terms, model.atoms.len());
    let missing = |kind| if can_miss { Missing::Allowed(kind) } else { Missing::Wrong(kind) };
    let mut exclusions = find_exclusions(model, bonded, missing("exclusion"), rings)?;
    let starts_with_h = |i: usize| model.atoms[i].name.starts_with('H');
    let (mut angles, mut dihedrals, mut pairs) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..near.len() {
        for &j in &near[i] {
            for &k in near[j].iter().filter(|k| **k != i) {
                if i < k {
                    let mut term = Term::new(&[i, j, k], &[]);
                    let atoms = term.atoms.clone();
                    search(model, &atoms, BondedKind::Angles, bonded, |b| {
                        term.name.clone_from(&b.params);
                    });
                    angles.push(term);
                }
                if j >= k {
                    continue;
                }
                for &l in near[k].iter().filter(|l| **l != i && **l != j) {
                    let atoms = [i, j, k, l];
                    let old = dihedrals.len();
                    search(model, &atoms, BondedKind::ProperDihedrals, bonded, |b| {
                        dihedrals.push(Term { is_listed: true, ..Term::named(&atoms, &b.params) });
                    });
                    if dihedrals.len() == old {
                        dihedrals.push(Term::new(&atoms, &[]));
                    }
                    let (a, b) = (i.min(l), i.max(l));
                    if is_far(&near, i, l)
                        && !exclusions[a].contains(&b)
                        && (blocks[0].hydrogen_pairs || !(starts_with_h(a) && starts_with_h(b)))
                    {
                        pairs.push(Term::new(&[a, b], &[]));
                    }
                }
            }
        }
    }
    // Those that are not along bonds.
    for r in 0..bonded.len() {
        for (kind, name, terms) in [
            (BondedKind::Angles, "angle", &mut angles),
            (BondedKind::ProperDihedrals, "dihedral", &mut dihedrals),
        ] {
            for item in bonded[r][kind].list.iter_mut().filter(|b| !b.matched) {
                if let Some(atoms) = find_atoms(model, item, r, name, rings)? {
                    item.matched = true;
                    terms.push(Term::named(&atoms, &item.params));
                }
            }
        }
    }
    angles.sort_by_key(|t| (t.atoms[1], t.atoms[0], t.atoms[2]));
    dihedrals.sort_by(|a, b| {
        let key = |t: &Term| (t.atoms[1], t.atoms[2], !t.is_listed, t.atoms[0], t.atoms[3]);
        key(a).cmp(&key(b)).then_with(|| a.name.as_bytes().cmp(b.name.as_bytes()))
    });
    pairs.sort_by(|a, b| a.atoms.cmp(&b.atoms));
    pairs.dedup_by(|a, b| a.atoms == b.atoms);

    let mut impropers = find_impropers(model, bonded, missing("improper"), rings, special_bonds)?;
    // As in GROMACS, a single one keeps its order.
    if impropers.len() > 1 {
        impropers.iter_mut().for_each(Term::sort_atoms);
    }
    impropers.sort_by_key(|t| (t.atoms[0], t.atoms[3], t.atoms[1], t.atoms[2]));
    let dihedrals = clean_dihedrals(model, &dihedrals, &impropers, &blocks[0], dialog)?;

    terms[InteractionFunction::Angles].extend(angles);
    terms[InteractionFunction::ProperDihedrals].extend(dihedrals);
    terms[InteractionFunction::ImproperDihedrals].extend(impropers);
    terms[InteractionFunction::LennardJones14].extend(pairs);
    clean_exclusions(&near, blocks[0].num_excluded_bonds, &mut exclusions);
    Ok(exclusions)
}
