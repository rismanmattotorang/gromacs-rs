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
// Ported from: src/gromacs/gmxpreprocess/toppush.cpp @ ee69e670
//! The lines of a topology that make up a molecule type: atoms, and interactions with their
//! parameters, given or looked up in the force field.

use gmx_core::{GmxError, GmxResult};
use gmx_io::ctext::strtol;
use gmx_topology::ifunc::MAX_FORCE_PARAM;
use gmx_topology::{Atom, Atoms, InteractionFunction, ResInfo, category};

use crate::directives::{Directive, interaction_function};
use crate::scan::Scan;
use crate::types::{
    AtomTypes, Interaction, InteractionTable, Interactions, Molecule, NOT_SET, SymbolTable,
};
use crate::warnings::Warnings;

type F = InteractionFunction;

/// What the lines of all molecule types need.
pub(crate) struct Context<'a> {
    /// The parameters of the force field.
    pub(crate) table: &'a mut InteractionTable,
    /// The atom types.
    pub(crate) types: &'a AtomTypes,
    /// Whether parameters of 1-4 pairs are generated.
    pub(crate) generate_pairs: bool,
    /// Scaling of 1-4 electrostatics.
    pub(crate) fudge_qq: f32,
    /// Factor for all charges.
    pub(crate) charge_scaling: f64,
    /// Whether missing parameters are taken to be zero.
    pub(crate) zero_missing: bool,
    /// Whether atoms of dihedrals are ordered as Amber LEaP does.
    pub(crate) leap_order: bool,
    /// Whether to warn about parameters given only for state A.
    pub(crate) warn_copy: &'a mut bool,
    /// The messages.
    pub(crate) warnings: &'a mut Warnings,
}

/// Whether an atom differs between the states (`PERTURBED`).
fn perturbed(a: &Atom) -> bool {
    a.m_b != a.m || a.q_b != a.q || a.type_b != a.type_
}

/// A line of `[ atoms ]` (`push_atom`, `push_atom_now`).
pub(crate) fn atom(
    line: &[u8],
    atoms: &mut Atoms,
    types: &AtomTypes,
    charge_scaling: f64,
    symbols: &mut SymbolTable,
    warnings: &mut Warnings,
) -> GmxResult<()> {
    let mut scan = Scan::new(line);
    let mut words: [String; 5] = Default::default();
    for word in &mut words {
        *word = scan.word().unwrap_or_default();
    }
    if scan.int().is_none() {
        warnings.too_few();
        return Ok(());
    }
    let [id, type_name, residue_number, residue_name, name] = words;
    let not_found = |w: &mut Warnings, name: &str| w.fatal(format!("Atomtype {name} not found"));
    let find = |w: &mut Warnings, name: &str| types.find(name).ok_or_else(|| not_found(w, name));
    let type_a = find(warnings, &type_name)?;
    let info = types.get(type_a)?;
    let (mut mass_a, mut charge_a) = (info.mass, f64::from(info.charge));
    let (mut type_b, mut type_name_b) = (type_a, type_name.clone());
    let (mut mass_b, mut charge_b) = (mass_a, charge_a);
    let mut scan = Scan::new(line).skip_words(6);
    if let Some(q) = scan.float() {
        (charge_a, charge_b) = (q, q);
    }
    if let Some(m) = scan.float() {
        (mass_a, mass_b) = (m as f32, m as f32);
    }
    if let Some(other) = scan.word() {
        type_b = find(warnings, &other)?;
        if type_b != type_a {
            type_name_b = other;
        }
        charge_b = f64::from(types.get(type_b)?.charge);
        mass_b = types.get(type_b)?.mass;
    }
    if let Some(q) = scan.float() {
        charge_b = q;
    }
    if let Some(m) = scan.float() {
        mass_b = m as f32;
    }
    if scan.word().is_some() {
        warnings.error("Too many parameters");
    }

    let number = Scan::new(id.as_bytes()).int();
    if number.and_then(|n| usize::try_from(n).ok()) != Some(atoms.len() + 1) {
        return Err(warnings.fatal(format!(
            "Atoms in the .top are not numbered consecutively from 1 (rather, atomnr = {id}, \
             while at->nr = {})",
            atoms.len()
        )));
    }
    let digits = residue_number.as_bytes();
    let ic = match digits {
        [.., last] if last.is_ascii_digit() => b' ',
        [.., before, last] if before.is_ascii_digit() => *last,
        _ => {
            return Err(
                warnings.fatal(format!("Invalid residue number '{residue_number}' for atom {id}"))
            );
        }
    };
    let nr = strtol(digits).0 as i32;
    let is_new =
        atoms.resinfo.last().is_none_or(|r| r.name != residue_name || r.nr != nr || r.ic != ic);
    if is_new {
        atoms.resinfo.push(ResInfo { name: symbols.put(&residue_name)?, nr, ic });
    }
    atoms.atom.push(Atom {
        m: mass_a,
        q: (charge_a * charge_scaling) as f32,
        m_b: mass_b,
        q_b: (charge_b * charge_scaling) as f32,
        type_: type_a as u16,
        type_b: type_b as u16,
        ptype: info.ptype,
        resind: i32::try_from(atoms.resinfo.len() - 1).unwrap_or(i32::MAX),
        atomnumber: info.atomic_number,
        elem: String::new(),
    });
    atoms.atomname.push(symbols.put(&name)?);
    atoms.atomtype.push(symbols.put(&type_name)?);
    atoms.atomtype_b.push(symbols.put(&type_name_b)?);
    Ok(())
}

/// A line of `[ moleculetype ]` (`push_molt`).
pub(crate) fn molecule_type(
    line: &[u8],
    molecules: &mut Vec<Molecule>,
    symbols: &mut SymbolTable,
    warnings: &mut Warnings,
) -> GmxResult<()> {
    let mut scan = Scan::new(line);
    let name = scan.word().unwrap_or_default();
    let num_excluded_bonds = scan.int().unwrap_or_else(|| {
        warnings.error("Expected a molecule type name and nrexcl");
        0
    });
    if molecules.iter().any(|m| m.name == name) {
        return Err(warnings.fatal(format!("moleculetype {name} is redefined")));
    }
    let name = symbols.put(&name)?;
    molecules.push(Molecule { name, num_excluded_bonds, ..Molecule::default() });
    Ok(())
}

/// Looks up the parameters of a pair by the non-bonded types of its atoms, from parameter
/// `start` on, and says if they were found (`default_nb_params`).
fn default_pair_params(
    table: &InteractionTable,
    atoms: &Atoms,
    pair: &mut Interaction,
    start: usize,
    state_b: bool,
    generated: bool,
) -> bool {
    let list = &table[F::LennardJones14].list;
    let info = F::LennardJones14.info();
    let (n_a, n_b) = (info.num_params_a, info.num_params_b);
    let type_of = |i: usize| {
        let a = &atoms.atom[pair.atom(i)];
        i32::from(if state_b { a.type_b } else { a.type_ })
    };
    let types = [type_of(0), type_of(1)];
    let matches = |t: &&Interaction| t.atoms() == types;
    let direct = || {
        let n = list.len().isqrt();
        list.get(n * types[0] as usize + types[1] as usize).filter(matches)
    };
    let found =
        generated.then(direct).flatten().or_else(|| list.iter().find(matches)).map(|t| t.params);
    match found {
        Some(params) if state_b => {
            for (to, from) in pair.params[n_a..].iter_mut().zip(params).take(n_b).skip(start) {
                *to = from;
            }
        }
        Some(params) => {
            for (to, from) in pair.params.iter_mut().zip(params).take(n_a).skip(start) {
                *to = from;
            }
        }
        // For state B, too, these are the parameters of state A.
        None => {
            for j in start..n_a {
                pair.params[j] = 0.0;
            }
        }
    }
    found.is_some()
}

/// Finds the type of a bonded interaction by the types of its atoms: its place in the list,
/// and for dihedrals the number of terms (`defaultInteractionsOfType`).
fn default_type(
    f: F,
    table: &mut InteractionTable,
    types: &AtomTypes,
    atoms: &mut [i32],
    atom_types: &[i32],
    leap_order: bool,
) -> Option<(usize, usize)> {
    let is_improper = matches!(f, F::ImproperDihedrals | F::PeriodicImproperDihedrals);
    let has_wildcards =
        is_improper || matches!(f, F::ProperDihedrals | F::RyckaertBellemansDihedrals);
    if !has_wildcards {
        return table[f].list.iter().position(|t| t.atoms() == atom_types).map(|i| (i, 1));
    }
    // The first type with the most atoms that are no wildcards.
    let mut best = None;
    for (i, t) in table[f].list.iter().enumerate() {
        let fits = t.atoms().iter().zip(atom_types).all(|(t, a)| t == a || *t == -1);
        let exact = t.atoms().iter().zip(atom_types).filter(|(t, a)| t == a).count();
        if fits && best.is_none_or(|(_, n)| exact > n) {
            best = Some((i, exact));
        }
    }
    let (found, _) = best?;
    let this = table[f].list[found];
    if leap_order {
        order_as_leap(&mut table[f], types, atoms, &this, is_improper);
    }
    let same = |t: &&Interaction| t.atoms() == this.atoms();
    let terms = table[f].list[found..].iter().step_by(2).take_while(same).count();
    Some((found, terms))
}

/// Orders the atoms of a dihedral by the names of their types, as Amber LEaP does.
///
/// Like upstream, this takes the numbers of bonded types for those of atom types to find
/// the names.
fn order_as_leap(
    types_of_f: &mut Interactions,
    types: &AtomTypes,
    atoms: &mut [i32],
    this: &Interaction,
    is_improper: bool,
) {
    let name =
        |i: usize| types.all().get(this.atom(i)).map_or_else(|| " ".to_owned(), |t| t.name.clone());
    let mut named = [0, 1, 2, 3].map(|i| (name(i), atoms[i]));
    if this.params[1] != 0.0 {
        let outer = named[0].0.cmp(&named[3].0);
        if outer.then_with(|| named[1].0.cmp(&named[2].0)).is_gt() {
            named.reverse();
            for (atom, (_, number)) in atoms.iter_mut().zip(&named) {
                *atom = *number;
            }
        }
    }
    if !is_improper {
        return;
    }
    let names = named.clone().map(|(name, _)| name);
    let numbers = named.clone().map(|(_, number)| number);
    if !types_of_f.leap_types.contains(&names) && !types_of_f.leap_atoms.contains(&numbers) {
        // The first improper of a type stays as it is.
        types_of_f.leap_types.insert(names);
        types_of_f.leap_atoms.insert(numbers);
        return;
    }
    // The third atom is the central one.
    let [a, b, _, d] = named;
    let given = [a, b, d];
    let mut sorted = given.clone();
    sorted.sort();
    if sorted == given {
        types_of_f.leap_kept += 1;
    } else {
        (atoms[0], atoms[1], atoms[3]) = (sorted[0].1, sorted[1].1, sorted[2].1);
        types_of_f.leap_reordered += 1;
    }
}

/// Checks atom numbers that count from 1, and makes them count from 0.
fn check_atoms(
    d: Directive,
    numbers: &[i32],
    num_atoms: usize,
    repeats_are_allowed: bool,
    warnings: &mut Warnings,
) -> GmxResult<Vec<i32>> {
    let name = d.name();
    let mut out = Vec::new();
    for (i, &number) in numbers.iter().enumerate() {
        if number < 1 || usize::try_from(number).is_ok_and(|n| n > num_atoms) {
            return Err(warnings.fatal(format!(
                "Atom index ({number}) in {name} out of bounds (1-{num_atoms}).\nThis probably \
                 means that you have inserted topology section \"{name}\"\nin a part belonging \
                 to a different molecule than you intended to.\nIn that case move the \"{name}\" \
                 section to the right molecule."
            )));
        }
        for _ in numbers[i + 1..].iter().filter(|other| **other == number) {
            let text = format!("Duplicate atom index ({number}) in {name}");
            if repeats_are_allowed { warnings.note(text) } else { warnings.error(text) }
        }
        out.push(number - 1);
    }
    Ok(out)
}

/// A line with an interaction (`push_bond`): its atoms, a type number, and parameters. If
/// those are missing, they come from the force field.
pub(crate) fn interaction(
    d: Directive,
    line: &[u8],
    atoms: &Atoms,
    into: &mut InteractionTable,
    context: &mut Context<'_>,
) -> GmxResult<()> {
    let text = String::from_utf8_lossy(line);
    let mut f = interaction_function(d, 1)?;
    let num_atoms = f.num_atoms();
    // For SETTLE, only the first of the three atoms is given.
    let num_read = if f == F::Settle { 1 } else { num_atoms };
    let mut scan = Scan::new(line);
    let mut numbers: Vec<i32> = (0..=num_read).map_while(|_| scan.int()).collect();
    if numbers.len() < num_read {
        context.warnings.too_few();
        return Ok(());
    }
    let has_type = numbers.len() > num_read;
    let mut swap_parity = false;
    if has_type {
        let number = numbers.pop().unwrap_or(0);
        // A negative number is for virtual sites on the other side.
        swap_parity = number < 0;
        f = interaction_function(d, number.wrapping_abs())?;
        if swap_parity && !matches!(f, F::VirtualSite3FixedAngleDistance | F::VirtualSite3Outside) {
            return Err(context.warnings.fatal(format!(
                "Negative function types only allowed for {} and {}",
                F::VirtualSite3FixedAngleDistance.info().long_name,
                F::VirtualSite3Outside.info().long_name
            )));
        }
    }
    if f == F::Settle {
        numbers.extend([numbers[0].wrapping_add(1), numbers[0].wrapping_add(2)]);
    }
    let repeats = f == F::AngleRestraints;
    let indices = check_atoms(d, &numbers, atoms.len(), repeats, context.warnings)?;
    let members: Vec<&Atom> = indices.iter().map(|i| &atoms.atom[*i as usize]).collect();
    let any_perturbed = members.iter().any(|a| perturbed(a));

    let info = f.info();
    let (n, n_a, n_b) = (f.num_params(), info.num_params_a, info.num_params_b);
    let mut new = Interaction::new(&indices, &[0.0; MAX_FORCE_PARAM]);
    let (mut found_a, mut found_b) = (None, None);
    let (has_a, has_b) = match f {
        F::LennardJones14 => {
            let g = context.generate_pairs;
            let a = default_pair_params(context.table, atoms, &mut new, 0, false, g);
            let b = default_pair_params(context.table, atoms, &mut new, 0, true, g);
            (a, b)
        }
        F::LennardJonesCoulomb14Q => {
            new.params[0] = context.fudge_qq;
            new.params[1] = members[0].q;
            new.params[2] = members[1].q;
            // From parameter 3 on, so none are copied: they stay zero.
            let g = context.generate_pairs;
            (default_pair_params(context.table, atoms, &mut new, 3, false, g), true)
        }
        F::LennardJonesCoulombNonBondedPairs => (false, true),
        _ => {
            let bonded_type = |t: u16| context.types.get(usize::from(t)).map(|t| t.bond_type);
            let types_a: Vec<i32> =
                members.iter().map(|a| bonded_type(a.type_)).collect::<GmxResult<_>>()?;
            let types_b: Vec<i32> =
                members.iter().map(|a| bonded_type(a.type_b)).collect::<GmxResult<_>>()?;
            if n_a > 0 {
                let (table, leap) = (&mut *context.table, context.leap_order);
                let found = default_type(f, table, context.types, new.atoms_mut(), &types_a, leap);
                if let Some((i, _)) = found {
                    new.params[..n].copy_from_slice(&context.table[f].list[i].params[..n]);
                }
                found_a = found;
            }
            if n_b > 0 {
                // State B does not change the order of the atoms.
                let table = &mut *context.table;
                let found = default_type(f, table, context.types, new.atoms_mut(), &types_b, false);
                if let Some((i, _)) = found {
                    let params = &context.table[f].list[i].params;
                    new.params[n_a..n].copy_from_slice(&params[n_a..n]);
                }
                found_b = found;
            }
            (n_a == 0 || found_a.is_some(), n_b == 0 || found_b.is_some())
        }
    };

    let mut use_default = n > 0;
    let mut num_given = 0;
    if has_type {
        let mut c = [0.0; MAX_FORCE_PARAM + 1];
        let mut scan = Scan::new(line).skip_words(num_read + 1);
        scan.floats(&mut c);
        num_given = usize::try_from(scan.result()).unwrap_or(0);
        if num_given == n_a && n_b != 0 {
            if any_perturbed && *context.warn_copy {
                context.warnings.warning(
                    "Some parameters for bonded interaction involving perturbed atoms are \
                     specified explicitly in state A, but not B - copying A to B",
                );
                *context.warn_copy = false;
            }
            for i in 0..n_b {
                c[num_given + i] = c[i];
            }
            num_given += n_b;
        }
        let only_fudge = f == F::LennardJonesCoulomb14Q && num_given == 1;
        if num_given != 0 && num_given != n && !only_fudge {
            return Err(context.warnings.fatal(format!(
                "Incorrect number of parameters in interaction - found {num_given}, expected \
                 {n_a} or {n} for {} (after the function type). The interaction was\n'{text}'.",
                info.long_name
            )));
        }
        if num_given == n {
            match f {
                F::LennardJonesCoulomb14Q => {
                    c[1] *= context.charge_scaling;
                    c[2] *= context.charge_scaling;
                }
                F::LennardJonesCoulombNonBondedPairs => {
                    c[0] *= context.charge_scaling;
                    c[1] *= context.charge_scaling;
                }
                _ => {}
            }
            use_default = false;
        }
        for (to, from) in new.params.iter_mut().zip(&c[..num_given]) {
            *to = *from as f32;
        }
    }

    if use_default {
        let terms = |found: Option<(usize, usize)>| found.map_or(0, |(_, terms)| terms);
        let place = |found: Option<(usize, usize)>| found.map(|(i, _)| i);
        let (terms_a, terms_b) = (terms(found_a), terms(found_b));
        if f == F::ProperDihedrals
            && (terms_a != terms_b
                || ((terms_a > 1 || terms_b > 1) && place(found_a) != place(found_b)))
        {
            context.warnings.error(
                "Cannot automatically perturb a torsion with multiple terms to different \
                 form.\nPlease specify perturbed parameters manually for this torsion in your \
                 topology!",
            );
        }
        if num_given > 0 && num_given < n_a {
            context.warnings.error(format!(
                "Not enough parameters in interaction, there should be at least {n_a} (or 0 for \
                 defaults). The interaction was\n'{text}'."
            ));
        }
        if num_given == 0 {
            use_defaults(f, &mut new, has_a, swap_parity, &text, context);
            if !has_b && any_perturbed {
                context.warnings.warning(format!(
                    "No default {} types for perturbed atoms in interaction, using normal \
                     values. The interaction was\n'{text}'.",
                    info.long_name
                ));
            }
        }
    }

    let p = &new.params;
    let has_multiplicity =
        matches!(f, F::ProperDihedrals | F::AngleRestraints | F::AngleZAxisRestraints);
    if has_multiplicity && p[5] != p[2] {
        return Err(context.warnings.fatal(format!(
            "{} multiplicity can not be perturbed {:.6}!={:.6}",
            info.long_name, p[2], p[5]
        )));
    }
    if f.is(category::TABULATED) && p[0] != p[2] {
        // Upstream shows the number of state A twice (finding F-103).
        let table = p[0].round_ties_even() as i32;
        return Err(context.warnings.fatal(format!(
            "{} table number can not be perturbed {table}!={table}",
            info.long_name
        )));
    }
    if f == F::RyckaertBellemansDihedrals && p[..n].iter().all(|v| *v == 0.0) {
        return Ok(());
    }
    into[f].list.push(new);
    // The further terms of a proper dihedral of type 9.
    if let Some((first, terms)) = found_a.filter(|_| use_default && f == F::ProperDihedrals) {
        for term in 1..terms {
            new.params[..n].copy_from_slice(&context.table[f].list[first + 2 * term].params[..n]);
            into[f].list.push(new);
        }
    }
    Ok(())
}

/// The case of `push_bond` that a line has no parameters: they are in `new` if the force
/// field has them.
fn use_defaults(
    f: F,
    new: &mut Interaction,
    found: bool,
    swap_parity: bool,
    text: &str,
    context: &mut Context<'_>,
) {
    if found {
        if swap_parity {
            match f {
                F::VirtualSite3FixedAngleDistance => new.params[0] = 360.0 - new.params[0],
                F::VirtualSite3Outside => new.params[2] = -new.params[2],
                _ => {}
            }
        }
    } else if f.is(category::VIRTUAL_SITE) {
        // They are computed later from the geometry; the second keeps the parity.
        new.params = [NOT_SET; MAX_FORCE_PARAM];
        if swap_parity {
            new.params[1] = -1.0;
        }
    } else if !context.zero_missing {
        context
            .warnings
            .error(format!("No default {} types for interaction\n'{text}'.", f.info().long_name));
    }
}

/// A line of `[ cmap ]` (`push_cmap`): five atoms, the type number, and the maps of the
/// states, by name or number, if they are not to be looked up.
pub(crate) fn cmap(
    line: &[u8],
    atoms: &Atoms,
    into: &mut InteractionTable,
    context: &mut Context<'_>,
) -> GmxResult<()> {
    const CMAP: F = F::DihedralEnergyCorrectionMap;
    let mut scan = Scan::new(line);
    let numbers: Vec<i32> = (0..6).map_while(|_| scan.int()).collect();
    let [numbers @ .., number] = numbers.as_slice() else {
        context.warnings.too_few();
        return Ok(());
    };
    if numbers.len() < 5 {
        context.warnings.too_few();
        return Ok(());
    }
    if *number != 1 {
        return Err(context.warnings.fatal("Invalid function type for cmap torsion: must be 1"));
    }
    let chosen = [scan.word(), scan.word()];
    let indices = check_atoms(Directive::Cmap, numbers, atoms.len(), false, context.warnings)?;
    let as_number = |word: &str| {
        let (value, used) = strtol(word.as_bytes());
        usize::try_from(value as i32).ok().filter(|v| *v > 0 && used == word.len())
    };
    if let [Some(a), Some(b)] = &chosen
        && as_number(a).is_some() != as_number(b).is_some()
    {
        return Err(context.warnings.fatal(format!(
            "CMAP A-state and B-state types must both be names or both be indices, but got '{a}' \
             and '{b}'"
        )));
    }
    if chosen[0].is_none() && atoms.resinfo.is_empty() {
        // Between molecules, there are no residues to compare.
        return Err(context.warnings.fatal(
            "The type of a cmap torsion between molecules has to be given by name or number",
        ));
    }
    let maps = &context.table[CMAP].cmap_types;
    let mut bond_types = Vec::new();
    let mut residues = Vec::new();
    for i in &indices {
        let atom = &atoms.atom[*i as usize];
        bond_types.push(context.types.get(usize::from(atom.type_))?.bond_type);
        residues.push(usize::try_from(atom.resind).ok().and_then(|r| atoms.resinfo.get(r)));
    }
    let find = |word: Option<&String>| match word.map(|w| (as_number(w), w)) {
        None => maps.iter().position(|map| {
            let residue_fits = |i: usize| {
                let name = &map.residue_names[i];
                name.is_empty() || name == "*" || residues[i].is_some_and(|r| r.name == *name)
            };
            map.atom_types == bond_types[..] && (0..5).all(residue_fits)
        }),
        Some((Some(number), _)) => Some(number - 1).filter(|i| *i < maps.len()),
        Some((None, name)) => maps.iter().position(|map| map.name == *name),
    };
    let first = find(chosen[0].as_ref());
    let second = if chosen[1].is_some() { find(chosen[1].as_ref()) } else { first };
    let (Some(first), Some(second)) = (first, second) else {
        let [a, b, c, d, e] = [0, 1, 2, 3, 4].map(|i| numbers[i]);
        return Err(context.warnings.fatal(format!(
            "Unable to assign a cmap type to torsion between atoms {a} {b} {c} {d} and {e}"
        )));
    };
    let mut params = [0.0; MAX_FORCE_PARAM];
    (params[0], params[1]) = (first as f32, second as f32);
    into[CMAP].list.push(Interaction::new(&indices, &params));
    Ok(())
}

/// A line of `[ virtual_sitesn ]` (`push_vsitesn`): the site, the type number, and the atoms,
/// each with its weight for type 3.
///
/// Upstream does not check the atoms of this directive.
pub(crate) fn virtual_site_n(
    line: &[u8],
    atoms: &Atoms,
    into: &mut InteractionTable,
    warnings: &mut Warnings,
) -> GmxResult<()> {
    let name = Directive::VirtualSitesN.name();
    let mut scan = Scan::new(line);
    let (Some(site), Some(number)) = (scan.int(), scan.int()) else {
        return Err(warnings.fatal(format!("Expected an atom index in section \"{name}\"")));
    };
    let check = |number: i32, warnings: &mut Warnings| {
        check_atoms(Directive::VirtualSitesN, &[number], atoms.len(), false, warnings).map(|v| v[0])
    };
    let site = check(site, warnings)?;
    let mut members = Vec::new();
    let mut total = 0.0;
    // Each atom starts anew, as its number may be followed by something else.
    let mut rest = scan.rest();
    loop {
        let mut scan = Scan::new(rest);
        let Some(atom) = scan.int() else { break };
        let atom = check(atom, warnings)?;
        let weight = match number {
            1 => 1.0,
            2 => f64::from(atoms.atom[atom as usize].m),
            3 => scan.float().filter(|w| w.is_nan() || *w >= 0.0).ok_or_else(|| {
                warnings.fatal(format!(
                    "No weight or negative weight found for vsiten constructing atom {} (atom \
                     index {})",
                    members.len() + 1,
                    atom + 1
                ))
            })?,
            _ => return Err(warnings.fatal(format!("Unknown vsiten type {number}"))),
        };
        rest = scan.rest();
        total += weight;
        members.push((atom, weight));
    }
    if members.is_empty() {
        return Err(
            warnings.fatal(format!("Expected more than one atom index in section \"{name}\""))
        );
    }
    if total == 0.0 {
        return Err(warnings.fatal("The total mass of the construting atoms is zero"));
    }
    for (atom, weight) in &members {
        let mut params = [0.0; MAX_FORCE_PARAM];
        (params[0], params[1]) = (members.len() as f32, (weight / total) as f32);
        into[F::VirtualSiteN].list.push(Interaction::new(&[site, *atom], &params));
    }
    Ok(())
}

/// A line of `[ exclusions ]` (`push_excl`): each atom after the first is excluded from its
/// interactions, and the other way round.
pub(crate) fn exclusions(
    line: &[u8],
    lists: &mut [Vec<i32>],
    warnings: &mut Warnings,
) -> GmxResult<()> {
    let index = |n: i32| usize::try_from(n).ok().filter(|n| (1..=lists.len()).contains(n));
    let mut scan = Scan::new(line);
    let Some(first) = scan.int().and_then(index) else {
        return Ok(());
    };
    let mut pairs = Vec::new();
    while let Some(number) = scan.int() {
        let Some(other) = index(number) else {
            return Err(
                warnings.fatal(format!("Invalid Atomnr j: {number}, b2->nr: {}\n", lists.len()))
            );
        };
        pairs.push(other);
    }
    let atom = |n: usize| i32::try_from(n - 1).unwrap_or(i32::MAX);
    for other in pairs {
        lists[first - 1].push(atom(other));
        lists[other - 1].push(atom(first));
    }
    Ok(())
}

/// A line of `[ molecules ]` (`push_mol`): the molecule type and the number of molecules.
pub(crate) fn molecules(
    line: &[u8],
    molecules: &[Molecule],
    warnings: &mut Warnings,
) -> GmxResult<(usize, i32)> {
    let mut scan = Scan::new(line);
    let (Some(name), Some(count)) = (scan.word(), scan.int()) else {
        // Upstream only warns, and goes on with an undefined molecule type.
        return Err(warnings.fatal("Too few parameters on line"));
    };
    let find = |same: &dyn Fn(&str) -> bool| {
        let found: Vec<usize> =
            (0..molecules.len()).filter(|i| same(&molecules[*i].name)).collect();
        found
    };
    let exact = find(&|n| n == name);
    let similar = find(&|n| n.eq_ignore_ascii_case(&name));
    match (exact.as_slice(), similar.as_slice()) {
        ([i], _) | (_, [i]) => Ok((*i, count)),
        (_, []) => Err(warnings.fatal(format!("No such moleculetype {name}"))),
        _ => Err(warnings.fatal(format!(
            "For moleculetype '{name}' in [ system ] {} case insensitive matches, but {} case \
             sensitive matches were found. Check the case of the characters in the \
             moleculetypes.",
            similar.len(),
            exact.len()
        ))),
    }
}

/// What interactions a molecule type has with the rest at one end of a coupling
/// (`ecouplamVDWQ` and so on).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Coupled {
    /// Van der Waals and electrostatic.
    #[default]
    VdwQ,
    /// Van der Waals.
    Vdw,
    /// Electrostatic.
    Q,
    /// None.
    None,
}

/// A molecule type to couple to the rest with λ.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Coupling {
    /// The molecule type, or `system` for all.
    pub molecule: String,
    /// The interactions in state A.
    pub state_a: Coupled,
    /// The interactions in state B.
    pub state_b: Coupled,
    /// Whether interactions within the molecule are coupled as well.
    pub intramolecular: bool,
}

impl Coupling {
    /// Whether an atom type without Van der Waals interactions is needed.
    pub(crate) fn needs_type(&self) -> bool {
        [self.state_a, self.state_b].iter().any(|c| matches!(c, Coupled::None | Coupled::Q))
    }
}

/// Sets up a molecule type to be coupled (`convert_moltype_couple`).
pub(crate) fn couple(
    molecule: &mut Molecule,
    decoupled_type: usize,
    fudge_qq: f32,
    coupling: &Coupling,
    f: InteractionFunction,
    pair_params: &[Interaction],
    warnings: &mut Warnings,
) -> GmxResult<()> {
    let atoms = &mut molecule.atoms;
    // 1-4 pairs keep the charges they have in state A.
    let pairs = std::mem::take(&mut molecule.interactions[F::LennardJones14].list);
    for pair in pairs {
        let charge = |i: usize| atoms.atom[pair.atom(i)].q;
        let params = [fudge_qq, charge(0), charge(1), pair.params[0], pair.params[1]];
        let new = Interaction::new(pair.atoms(), &params);
        molecule.interactions[F::LennardJonesCoulomb14Q].list.push(new);
    }
    if !coupling.intramolecular {
        // All pairs within the molecule become listed interactions, without a cut-off.
        let n = atoms.len();
        let num_types = pair_params.len().isqrt();
        for i in 0..n {
            for j in i + 1..n {
                let (ii, jj) = (i as i32, j as i32);
                if molecule.exclusions.list(i).contains(&jj) {
                    continue;
                }
                if f != F::LennardJonesShortRange {
                    return Err(warnings.fatal(
                        "Can only generate non-bonded pair interactions for Van der Waals type \
                         Lennard-Jones",
                    ));
                }
                let (a, b) = (&atoms.atom[i], &atoms.atom[j]);
                let k = num_types * usize::from(a.type_) + usize::from(b.type_);
                let vdw = pair_params.get(k).map(|p| p.params).ok_or_else(|| {
                    GmxError::Internal("An atom type has no parameters".to_owned())
                })?;
                molecule.interactions[F::LennardJonesCoulombNonBondedPairs]
                    .list
                    .push(Interaction::new(&[ii, jj], &[a.q, b.q, vdw[0], vdw[1]]));
            }
        }
        let all: Vec<i32> = (0..n as i32).collect();
        molecule.exclusions = crate::exclusions::join(&vec![all; n])?;
    }
    for (i, atom) in atoms.atom.iter_mut().enumerate() {
        if atom.q_b != atom.q || atom.type_b != atom.type_ {
            return Err(warnings.fatal(format!(
                "Atom {} in molecule type '{}' has different A and B state charges and/or atom \
                 types set in the topology file as well as through the mdp option \
                 'couple-moltype'. You can not use both these methods simultaneously.",
                i + 1,
                molecule.name
            )));
        }
        let states = [
            (coupling.state_a, &mut atom.q, &mut atom.type_),
            (coupling.state_b, &mut atom.q_b, &mut atom.type_b),
        ];
        for (coupled, charge, type_) in states {
            if matches!(coupled, Coupled::None | Coupled::Vdw) {
                *charge = 0.0;
            }
            if matches!(coupled, Coupled::None | Coupled::Q) {
                *type_ = decoupled_type as u16;
            }
        }
    }
    Ok(())
}
