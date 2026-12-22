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
// Ported from: src/gromacs/gmxpreprocess/vsite_parm.cpp @ ee69e670
//! Virtual sites: construction parameters from the bonds and angles of the force field, and
//! removal of the interactions that do not change because of the constructions.
//!
//! # Differences from GROMACS
//! The debug output is left out.

use gmx_core::units::{DEG2RAD, RAD2DEG};
use gmx_core::{GmxError, GmxResult};
use gmx_topology::ifunc::{ALL_INTERACTION_FUNCTIONS, category};
use gmx_topology::{Atom, InteractionFunction, MolType, ParticleType};

use crate::types::{AtomTypes, Interaction, InteractionTable, Molecule, NOT_SET};
use crate::warnings::Warnings;

use InteractionFunction as F;

fn d(x: f32) -> f64 {
    f64::from(x)
}

fn bad_atom() -> GmxError {
    GmxError::InvalidInput("An interaction has an atom that does not exist".into())
}

/// Checks that the interactions are of atoms of the molecule, so that the code below can use
/// the numbers.
fn check_atoms(table: &InteractionTable, num_atoms: usize) -> GmxResult<()> {
    let known = |a: &i32| usize::try_from(*a).is_ok_and(|a| a < num_atoms);
    for function in ALL_INTERACTION_FUNCTIONS {
        if function.is(category::BONDED_FORCE | category::VIRTUAL_SITE | category::CONSTRAINT)
            && !table[function].list.iter().all(|i| i.atoms().iter().all(known))
        {
            return Err(bad_atom());
        }
    }
    Ok(())
}

/// The number of atoms of the bonded functions that say something about the geometry
/// (`vsite_bond_nrcheck`).
fn geometry_atoms(function: InteractionFunction) -> usize {
    let used = function.is(category::B_TYPE | category::CONSTRAINT | category::ANGLE)
        || function == F::ImproperDihedrals;
    if used { function.num_atoms() } else { 0 }
}

/// The bonds and angles at the atoms of a virtual site.
struct Geometry {
    bonds: Vec<([i32; 2], f32)>,
    angles: Vec<([i32; 3], f32)>,
}

impl Geometry {
    /// `createVsiteBondedInformation`
    fn new(
        table: &InteractionTable,
        atoms: &[i32],
        of_atom: &[Vec<(InteractionFunction, usize)>],
    ) -> Self {
        let mut this = Self { bonds: Vec::new(), angles: Vec::new() };
        for (function, i) in atoms.iter().flat_map(|a| &of_atom[*a as usize]) {
            let interaction = &table[*function].list[*i];
            match *interaction.atoms() {
                [i, j] => this.bonds.push(([i, j], interaction.params[0])),
                [i, j, k] => this.angles.push(([i, j, k], interaction.params[0])),
                _ => {}
            }
        }
        this
    }

    /// `get_bond_length`
    fn bond(&self, i: i32, j: i32) -> f32 {
        let found = self.bonds.iter().find(|(a, _)| *a == [i, j] || *a == [j, i]);
        found.map_or(NOT_SET, |(_, length)| *length)
    }

    /// `get_angle`
    fn angle(&self, i: i32, j: i32, k: i32) -> f32 {
        let found = self.angles.iter().find(|(a, _)| *a == [i, j, k] || *a == [k, j, i]);
        found.map_or(NOT_SET, |(_, angle)| (DEG2RAD * d(*angle)) as f32)
    }
}

/// Whether the name of the type of an atom begins so; of the type in state B if that in state
/// A is the decoupled one (`cmp_atomtype_name_AB`).
fn type_begins(atom: &Atom, types: &AtomTypes, with: &str) -> GmxResult<bool> {
    let name = &types.get(usize::from(atom.type_))?.name;
    let name =
        if name.contains("decoupled") { &types.get(usize::from(atom.type_b))?.name } else { name };
    Ok(name.get(..with.len()).is_some_and(|n| n.eq_ignore_ascii_case(with)))
}

/// Whether two atoms are the masses that stand for an NH2, NH3 or CH3 group.
fn are_group_masses(atoms: &[Atom], types: &AtomTypes, k: i32, l: i32) -> GmxResult<bool> {
    let (k, l) = (&atoms[k as usize], &atoms[l as usize]);
    Ok((type_begins(k, types, "MNH")? && type_begins(l, types, "MNH")?)
        || (type_begins(k, types, "MCH3")? && type_begins(l, types, "MCH3")?))
}

/// The parameters of a virtual site, or `None` if a bond or an angle is missing.
type Found = Option<Vec<f32>>;

/// `calc_vsite3_param`
fn site3(
    atoms: &[Atom],
    types: &AtomTypes,
    g: &Geometry,
    a: &[i32],
    w: &Warnings,
) -> GmxResult<Found> {
    let (i, j, k, l) = (a[0], a[1], a[2], a[3]);
    if !are_group_masses(atoms, types, k, l)? {
        return Err(w.end(format!(
            "calc_vsite3_param not implemented for the general case (atom {})",
            i + 1
        )));
    }
    let (bjk, bjl) = (g.bond(j, k), g.bond(j, l));
    // The atom X of the group XH2 or XH3 is the first one after the masses.
    let x = k.max(l) + 1;
    let (masses, heavy_x) = (g.bond(k, l), g.bond(j, x));
    if [bjk, bjl, masses, heavy_x].contains(&NOT_SET) || bjk != bjl {
        return Ok(None);
    }
    let half = (0.5 * d(masses)) as f32;
    let distance = (bjk * bjk - half * half).sqrt();
    if i == x {
        let a = (0.5 * d(heavy_x) / d(distance)) as f32;
        return Ok(Some(vec![a, a]));
    }
    let (bond, angle) = (g.bond(x, i), g.angle(j, x, i));
    if bond == NOT_SET || angle == NOT_SET {
        return Ok(None);
    }
    let along = heavy_x - bond * angle.cos();
    let across = bond * angle.sin();
    Ok(Some(vec![
        (0.5 * d(along / distance + across / half)) as f32,
        (0.5 * d(along / distance - across / half)) as f32,
    ]))
}

/// `calc_vsite3fd_param`
fn site3_fixed_distance(g: &Geometry, a: &[i32]) -> Found {
    let (i, j, k, l) = (a[0], a[1], a[2], a[3]);
    let (bij, bjk, bjl) = (g.bond(i, j), g.bond(j, k), g.bond(j, l));
    let (aijk, aijl) = (g.angle(i, j, k), g.angle(i, j, l));
    if [bij, bjk, bjl, aijk, aijl].contains(&NOT_SET) {
        return None;
    }
    let (rk, rl) = (bjk * aijk.sin(), bjl * aijl.sin());
    Some(vec![rk / (rk + rl), -bij])
}

/// `calc_vsite3fad_param`
fn site3_fixed_angle(g: &Geometry, a: &[i32], swap_parity: bool) -> Found {
    let (bij, aijk) = (g.bond(a[0], a[1]), g.angle(a[0], a[1], a[2]));
    if bij == NOT_SET || aijk == NOT_SET {
        return None;
    }
    let angle = (RAD2DEG * d(aijk)) as f32;
    Some(vec![if swap_parity { 360.0 - angle } else { angle }, bij])
}

/// `calc_vsite3out_param`
fn site3_outside(
    atoms: &[Atom],
    types: &AtomTypes,
    g: &Geometry,
    atom: &[i32],
    swap_parity: bool,
) -> GmxResult<Found> {
    let (i, j, k, l) = (atom[0], atom[1], atom[2], atom[3]);
    let (bjk, bjl) = (g.bond(j, k), g.bond(j, l));
    let group = are_group_masses(atoms, types, k, l)?;
    if bjk == NOT_SET || bjl == NOT_SET {
        return Ok(None);
    }
    let (a, b, c);
    if group {
        let x = k.max(l) + 1;
        let (masses, heavy_x) = (g.bond(k, l), g.bond(j, x));
        let (bond, angle) = (g.bond(x, i), g.angle(j, x, i));
        if bjk != bjl || [masses, heavy_x, bond, angle].contains(&NOT_SET) {
            return Ok(None);
        }
        let along = heavy_x - bond * angle.cos();
        let across = bond * angle.sin();
        // The hydrogens are taken to be distributed symmetrically.
        let across_x = (d(across) * (DEG2RAD * 30.0).cos()) as f32;
        let across_y = (d(across) * (DEG2RAD * 30.0).sin()) as f32;
        let half = (0.5 * d(masses)) as f32;
        let distance = (bjk * bjk - half * half).sqrt();
        a = (0.5 * d(along / distance - across_y / half)) as f32;
        b = (0.5 * d(along / distance + across_y / half)) as f32;
        c = across_x / (2.0 * distance * half);
    } else {
        let bij = g.bond(i, j);
        let (aijk, aijl, akjl) = (g.angle(i, j, k), g.angle(i, j, l), g.angle(k, j, l));
        if [bij, aijk, aijl, akjl].contains(&NOT_SET) {
            return Ok(None);
        }
        let (pijk, pijl) = (aijk.cos() * bij, aijl.cos() * bij);
        let (sin, cos) = (akjl.sin(), akjl.cos());
        let sin2 = sin * sin;
        a = (pijk + (pijk * cos - pijl) * cos / sin2) / bjk;
        b = (pijl + (pijl * cos - pijk) * cos / sin2) / bjl;
        let out = bij * bij - (pijk * pijk - 2.0 * pijk * pijl * cos + pijl * pijl) / sin2;
        c = -out.sqrt() / (bjk * bjl * sin);
    }
    Ok(Some(vec![a, b, if swap_parity { -c } else { c }]))
}

/// The bonds and angles between the site, its first atom and the three others.
fn arms(g: &Geometry, a: &[i32]) -> Option<(f32, [f32; 3], [f32; 3])> {
    let (i, j) = (a[0], a[1]);
    let bij = g.bond(i, j);
    let bonds = [2, 3, 4].map(|n| g.bond(j, a[n]));
    let angles = [2, 3, 4].map(|n| g.angle(i, j, a[n]));
    let missing = bij == NOT_SET || bonds.contains(&NOT_SET) || angles.contains(&NOT_SET);
    (!missing).then_some((bij, bonds, angles))
}

fn report_angles(site: i32, angles: [f32; 3], log: &mut Vec<String>) {
    let [k, l, m] = angles.map(|a| RAD2DEG * d(a));
    log.push(format!(
        "virtual site {}: angle ijk = {k:.6}, angle ijl = {l:.6}, angle ijm = {m:.6}",
        site + 1
    ));
}

/// `calc_vsite4fd_param`
fn site4_fixed_distance(
    g: &Geometry,
    a: &[i32],
    log: &mut Vec<String>,
    w: &Warnings,
) -> GmxResult<Found> {
    let arms = arms(g, a);
    let (akjm, akjl) = (g.angle(a[2], a[1], a[4]), g.angle(a[2], a[1], a[3]));
    let Some((bij, bonds, angles)) = arms else { return Ok(None) };
    if akjm == NOT_SET || akjl == NOT_SET {
        return Ok(None);
    }
    let [aijk, aijl, aijm] = angles;
    let [pk, pl, pm] = [0, 1, 2].map(|i| bonds[i] * angles[i].sin());
    let cosakl = (akjl.cos() - aijk.cos() * aijl.cos()) / (aijk.sin() * aijl.sin());
    let cosakm = (akjm.cos() - aijk.cos() * aijm.cos()) / (aijk.sin() * aijm.sin());
    if !(-1.0..=1.0).contains(&cosakl) && !cosakl.is_nan()
        || !(-1.0..=1.0).contains(&cosakm) && !cosakm.is_nan()
    {
        report_angles(a[0], angles, log);
        return Err(w.end(format!(
            "invalid construction in calc_vsite4fd for atom {}: cosakl={cosakl:.6}, \
             cosakm={cosakm:.6}\n",
            a[0] + 1
        )));
    }
    let sinakl = (1.0 - cosakl * cosakl).sqrt();
    let sinakm = (1.0 - cosakm * cosakm).sqrt();
    // There is a '+' because of the way the sines are calculated.
    let cl = -pk / (pl * cosakl - pk + pl * sinakl * (pm * cosakm - pk) / (pm * sinakm));
    let cm = -pk / (pm * cosakm - pk + pm * sinakm * (pl * cosakl - pk) / (pl * sinakl));
    Ok(Some(vec![cl, cm, -bij]))
}

/// `calc_vsite4fdn_param`
fn site4_normalized(
    g: &Geometry,
    a: &[i32],
    log: &mut Vec<String>,
    w: &Warnings,
) -> GmxResult<Found> {
    let Some((bij, bonds, angles)) = arms(g, a) else { return Ok(None) };
    // The bonds j-k, j-l and j-m along the direction i-j.
    let [pk, pl, pm] = [0, 1, 2].map(|i| -bonds[i] * angles[i].cos());
    let small = |p: f32| p.abs() < 1000.0 * f32::MIN_POSITIVE;
    if small(pl) || small(pm) {
        report_angles(a[0], angles, log);
        return Err(w.end(format!(
            "invalid construction in calc_vsite4fdn for atom {}: pl={pl:.6}, pm={pm:.6}\n",
            a[0] + 1
        )));
    }
    Ok(Some(vec![pk / pl, pk / pm, bij]))
}

/// Computes the parameters of the virtual sites that have none, and returns the number of
/// interactions that construct sites (`set_vsites`).
///
/// # Errors
/// The force field does not have the bonds and angles for it, or the construction needs
/// parameters.
pub fn set_parameters(
    molecule: &mut Molecule,
    types: &AtomTypes,
    log: &mut Vec<String>,
    w: &Warnings,
) -> GmxResult<usize> {
    let atoms = &molecule.atoms.atom;
    let table = &mut molecule.interactions;
    check_atoms(table, atoms.len())?;
    // The interactions of each atom that say something about the geometry.
    let mut of_atom: Option<Vec<Vec<(InteractionFunction, usize)>>> = None;
    let mut num_sites = 0;
    for function in ALL_INTERACTION_FUNCTIONS {
        if !function.is(category::VIRTUAL_SITE) {
            continue;
        }
        num_sites += table[function].list.len();
        if function == F::VirtualSiteN {
            continue;
        }
        for i in 0..table[function].list.len() {
            let site = table[function].list[i];
            if !site.params[..function.num_params()].contains(&NOT_SET) {
                continue;
            }
            let of_atom = of_atom.get_or_insert_with(|| {
                log.push("Calculating parameters for virtual sites".to_owned());
                let mut of_atom = vec![Vec::new(); atoms.len()];
                for f in ALL_INTERACTION_FUNCTIONS {
                    for (n, interaction) in table[f].list.iter().enumerate() {
                        for a in interaction.atoms().iter().take(geometry_atoms(f)) {
                            of_atom[*a as usize].push((f, n));
                        }
                    }
                }
                of_atom
            });
            let g = Geometry::new(table, site.atoms(), of_atom);
            let swap_parity = site.params[1] == -1.0;
            let a = site.atoms();
            let long_name = function.info().long_name;
            let found = match function {
                F::VirtualSite3 => site3(atoms, types, &g, a, w)?,
                F::VirtualSite3FixedDistance => site3_fixed_distance(&g, a),
                F::VirtualSite3FixedAngleDistance => site3_fixed_angle(&g, a, swap_parity),
                F::VirtualSite3Outside => site3_outside(atoms, types, &g, a, swap_parity)?,
                F::VirtualSite4FixedDistance => site4_fixed_distance(&g, a, log, w)?,
                F::VirtualSite4FixedDistanceNormalization => site4_normalized(&g, a, log, w)?,
                _ => {
                    return Err(w.end(format!(
                        "Automatic parameter generation not supported for {long_name} atom {}",
                        a[0] + 1
                    )));
                }
            };
            let Some(params) = found else {
                return Err(w.end(format!(
                    "Automatic parameter generation not supported for {long_name} atom {} for \
                     this bonding configuration",
                    a[0] + 1
                )));
            };
            table[function].list[i].params[..params.len()].copy_from_slice(&params);
        }
    }
    Ok(num_sites)
}

/// Makes the atoms that are constructed virtual sites (`set_vsites_ptype`).
///
/// # Errors
/// An interaction has an atom that does not exist.
pub fn set_particle_type(kind: &mut MolType) -> GmxResult<()> {
    for function in ALL_INTERACTION_FUNCTIONS {
        if function.is(category::VIRTUAL_SITE) {
            for (_, atoms) in kind.ilist[function].entries(function.num_atoms()) {
                let site = usize::try_from(atoms[0]).ok();
                let atom = site.and_then(|a| kind.atoms.atom.get_mut(a)).ok_or_else(bad_atom)?;
                atom.ptype = ParticleType::VSite;
            }
        }
    }
    Ok(())
}

/// What constructs each atom: the function, and the interaction unless it is
/// `VirtualSiteN`.
type Sites = Vec<Option<(InteractionFunction, usize)>>;

/// The atoms that the virtual sites of an interaction are made of.
struct Constructed {
    /// The number of virtual sites among its atoms, up to where the answer was clear.
    num_sites: usize,
    /// The atoms that construct the first one.
    from: Vec<i32>,
    /// Whether another one is made of others.
    differs: bool,
}

impl Constructed {
    /// Adds a virtual site.
    fn add(&mut self, site: &Interaction, compare_number: bool) {
        self.num_sites += 1;
        let from = &site.atoms()[1..];
        if self.num_sites == 1 {
            self.from = from.to_vec();
        } else if from.len() == self.from.len() {
            self.differs |= !from.iter().all(|a| self.from.contains(a));
        } else {
            self.differs |= compare_number;
        }
    }

    fn new() -> Self {
        Self { num_sites: 0, from: Vec::new(), differs: false }
    }

    /// Whether all atoms that are no virtual sites are among those of the construction, and
    /// whether these are the first two.
    fn uses(&self, atoms: &[i32], sites: &Sites) -> (bool, bool) {
        let mut first_two = true;
        for atom in atoms.iter().filter(|a| sites[**a as usize].is_none()) {
            match self.from.iter().position(|f| f == atom) {
                Some(m) => first_two &= m < 2,
                None => return (false, first_two),
            }
        }
        (true, first_two)
    }

    /// The pairs of neighbours in the ring of the constructing atoms.
    fn ring(&self) -> impl Iterator<Item = (i32, i32)> + '_ {
        let n = self.from.len();
        (0..n).map(move |m| (self.from[m], self.from[(m + 1) % n]))
    }
}

fn constructed_by(sites: &Sites, atom: i32) -> Option<(InteractionFunction, usize)> {
    sites[atom as usize].filter(|(f, _)| *f != F::VirtualSiteN)
}

/// Removes the bonds or constraints that virtual sites keep at a constant length
/// (`clean_vsite_bonds`).
fn clean_bonds(
    table: &mut InteractionTable,
    sites: &Sites,
    function: InteractionFunction,
    log: &mut Vec<String>,
) {
    let old = std::mem::take(&mut table[function].list);
    let is_constraint = function.is(category::CONSTRAINT);
    let mut kept: Vec<Interaction> = Vec::with_capacity(old.len());
    let mut num_removed = 0;
    let mut num_outside = 0;
    for (n, bond) in old.iter().enumerate() {
        let atoms = &bond.atoms()[..2];
        let mut c = Constructed::new();
        let mut remove = false;
        let mut all_fixed = true;
        for (k, atom) in atoms.iter().enumerate() {
            if c.differs || remove {
                break;
            }
            let Some((f, i)) = constructed_by(sites, *atom) else { continue };
            let fixed = matches!(
                f,
                F::VirtualSite3FixedDistance
                    | F::VirtualSite3FixedAngleDistance
                    | F::VirtualSite4FixedDistance
                    | F::VirtualSite4FixedDistanceNormalization
            );
            let outside = f == F::VirtualSite3Outside && is_constraint;
            all_fixed &= fixed;
            let site = &table[f].list[i];
            let other = atoms[1 - k];
            if (fixed || outside) && sites[other as usize].is_none() && other == site.atoms()[1] {
                remove = true;
                num_outside += usize::from(outside);
            }
            // The site counts even if the bond is removed, but that is decided already.
            c.add(site, true);
        }
        let mut keep = false;
        if !remove {
            let (used, first_two) = c.uses(atoms, sites);
            keep = c.num_sites == 0 || c.differs || !used;
            if !keep && !(all_fixed && first_two) {
                // Constraints between virtual sites made of the same atoms are removed if
                // these atoms are at fixed distances.
                keep = !c.ring().all(|(a, b)| {
                    let joins = |i: &Interaction| {
                        let atoms = &i.atoms()[..2];
                        atoms == [a, b] || atoms == [b, a]
                    };
                    let here = is_constraint && kept.iter().chain(&old[n..]).any(joins);
                    here || ALL_INTERACTION_FUNCTIONS
                        .into_iter()
                        .filter(|f| f.is(category::CONSTRAINT))
                        .any(|f| table[f].list.iter().any(joins))
                });
            }
        }
        if keep {
            kept.push(*bond);
        } else {
            num_removed += 1;
            if function.is(category::CHEMICAL_BOND) {
                table[F::ConnectBonds].list.push(*bond);
            }
        }
    }
    let left = kept.len();
    let long_name = function.info().long_name;
    if num_removed > 0 && function.is(category::CHEMICAL_BOND) {
        log.push(format!(
            "Converted {num_removed:4} {long_name:>15}s with virtual sites to connections, \
             {left} left"
        ));
    } else if num_removed > 0 {
        log.push(removed(num_removed, function, left));
    }
    if num_outside > 0 {
        log.push(format!(
            "Warning: removed {num_outside} {long_name}s with vsite with {} construction\n         \
             This vsite construction does not guarantee constant bond-length\n         If the \
             constructions were generated by pdb2gmx ignore this warning",
            F::VirtualSite3Outside.info().long_name
        ));
    }
    table[function].list = kept;
}

fn removed(number: usize, function: InteractionFunction, left: usize) -> String {
    format!(
        "Removed   {number:4} {:>15}s with virtual sites, {left} left",
        function.info().long_name
    )
}

/// Removes the interactions of a function for which `keep` is false.
fn clean(
    table: &mut InteractionTable,
    function: InteractionFunction,
    log: &mut Vec<String>,
    keep: impl Fn(&InteractionTable, &[i32]) -> bool,
) {
    let mut list = std::mem::take(&mut table[function].list);
    let old = list.len();
    list.retain(|i| keep(table, i.atoms()));
    if list.len() < old {
        log.push(removed(old - list.len(), function, list.len()));
    }
    table[function].list = list;
}

/// Whether an angle can change (`clean_vsite_angles`).
fn keeps_angle(
    table: &InteractionTable,
    atoms: &[i32],
    sites: &Sites,
    constrained_to: &[Vec<i32>],
) -> bool {
    let atoms = &atoms[..3];
    let mut c = Constructed::new();
    let mut all_fixed_angle = true;
    for atom in atoms {
        if let Some((f, i)) = constructed_by(sites, *atom) {
            all_fixed_angle &= f == F::VirtualSite3FixedAngleDistance;
            c.add(&table[f].list[i], true);
        }
    }
    let (used, first_two) = c.uses(atoms, sites);
    c.differs
        || !used
        || !(all_fixed_angle && first_two)
            && !c.ring().all(|(a, b)| constrained_to[a as usize].contains(&b))
}

/// Whether a dihedral can change (`clean_vsite_dihs`).
fn keeps_dihedral(table: &InteractionTable, atoms: &[i32], sites: &Sites) -> bool {
    let atoms = &atoms[..4];
    let mut c = Constructed::new();
    for atom in atoms {
        if let Some((f, i)) = constructed_by(sites, *atom) {
            c.add(&table[f].list[i], false);
        }
    }
    c.num_sites == 0 || c.differs || !c.uses(atoms, sites).0
}

/// Removes the constraints, and with `bonded` the other bonded interactions, that are constant
/// because of the way in which virtual sites are constructed (`clean_vsite_bondeds`).
///
/// # Errors
/// An atom is constructed twice, or a virtual site is in a constraint that is left.
pub fn clean_bonded(
    molecule: &mut Molecule,
    bonded: bool,
    log: &mut Vec<String>,
    w: &Warnings,
) -> GmxResult<()> {
    let num_atoms = molecule.atoms.len();
    let table = &mut molecule.interactions;
    check_atoms(table, num_atoms)?;
    let mut sites: Sites = vec![None; num_atoms];
    let mut any = false;
    for function in ALL_INTERACTION_FUNCTIONS {
        if !function.is(category::VIRTUAL_SITE) {
            continue;
        }
        let mut last = None;
        for (i, interaction) in table[function].list.iter().enumerate() {
            any = true;
            let atom = interaction.atoms()[0];
            // The interactions of a site made of any number of atoms follow each other.
            if function == F::VirtualSiteN && last == Some(atom) {
                continue;
            }
            last = Some(atom);
            if sites[atom as usize].replace((function, i)).is_some() {
                return Err(w.end(format!("multiple vsite constructions for atom {}", atom + 1)));
            }
        }
    }
    if !any {
        return Ok(());
    }
    log.push(format!(
        "Cleaning up constraints {}with virtual sites",
        if bonded { "and constant bonded interactions " } else { "" }
    ));
    let mut constrained_to: Vec<Vec<i32>> = vec![Vec::new(); num_atoms];
    let constraints =
        || ALL_INTERACTION_FUNCTIONS.into_iter().filter(|f| f.is(category::CONSTRAINT));
    for interaction in constraints().flat_map(|f| &table[f].list) {
        let (i, j) = (interaction.atoms()[0], interaction.atoms()[1]);
        constrained_to[i as usize].push(j);
        constrained_to[j as usize].push(i);
    }
    for function in ALL_INTERACTION_FUNCTIONS {
        if !(function.is(category::BONDED_FORCE) && bonded || function.is(category::CONSTRAINT)) {
            continue;
        }
        if function.is(category::B_TYPE | category::CONSTRAINT) {
            clean_bonds(table, &sites, function, log);
        } else if function.is(category::ANGLE) {
            clean(table, function, log, |table, atoms| {
                keeps_angle(table, atoms, &sites, &constrained_to)
            });
        } else if matches!(function, F::ProperDihedrals | F::ImproperDihedrals) {
            clean(table, function, log, |table, atoms| keeps_dihedral(table, atoms, &sites));
        }
    }
    for function in constraints() {
        let mut n = 0;
        for interaction in &table[function].list {
            let (i, j) = (interaction.atoms()[0], interaction.atoms()[1]);
            for atom in [i, j].into_iter().filter(|a| sites[*a as usize].is_some()) {
                log.push(format!(
                    "ERROR: Cannot have constraint ({}-{}) with virtual site ({})",
                    i + 1,
                    j + 1,
                    atom + 1
                ));
                n += 1;
            }
        }
        if n > 0 {
            return Err(w.end(format!("There were {n} virtual sites involved in constraints")));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use gmx_topology::ParticleType;

    use super::*;
    use crate::types::AtomType;

    #[test]
    fn hydrogens_of_a_methyl_group_need_their_bond_and_angle() {
        let mut types = AtomTypes::default();
        types.add(AtomType {
            name: "MCH3".into(),
            mass: 0.0,
            charge: 0.0,
            ptype: ParticleType::Atom,
            params: [0.0; gmx_topology::ifunc::MAX_FORCE_PARAM],
            bond_type: 0,
            atomic_number: 0,
        });
        let atoms = vec![Atom::default(); 6];
        // The neighbour is atom 0, the masses 1 and 2, the carbon 3 and the hydrogens 4 and 5.
        let g = Geometry {
            bonds: vec![([0, 1], 0.17), ([0, 2], 0.17), ([1, 2], 0.09), ([0, 3], 0.153)],
            angles: Vec::new(),
        };
        let w = Warnings::new(true);
        let find = |g: &Geometry, i| site3(&atoms, &types, g, &[i, 0, 1, 2], &w).unwrap();
        // That of the carbon needs no more.
        let carbon = find(&g, 3).unwrap();
        assert!(carbon[0] == carbon[1] && (carbon[0] - 0.4667).abs() < 1e-3, "{carbon:?}");
        let (bond, angle) = (([3, 4], 0.109), ([0, 3, 4], 110.0));
        let with = |bond: &[_], angle: &[_]| {
            let bonds = [&g.bonds[..], bond].concat();
            find(&Geometry { bonds, angles: angle.to_vec() }, 4)
        };
        assert_eq!(with(&[bond], &[]), None);
        assert_eq!(with(&[], &[angle]), None);
        let hydrogen = with(&[bond], &[angle]).unwrap();
        let along = 0.153 - 0.109 * 110f32.to_radians().cos();
        let distance = (0.17f32 * 0.17 - 0.045 * 0.045).sqrt();
        assert!((hydrogen[0] + hydrogen[1] - along / distance).abs() < 1e-5);
    }
}
