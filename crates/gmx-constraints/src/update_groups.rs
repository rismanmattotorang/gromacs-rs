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
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/mdlib/updategroups.cpp @ ee69e670

//! Update groups: atoms that are constrained to each other, with the virtual sites built
//! from them, which a domain decomposition keeps on one rank, so that constraints and
//! virtual sites need no communication (`makeUpdateGroupingsPerMoleculeType`,
//! `computeMaxUpdateGroupRadius`, `makeUpdateGroups`).

use gmx_core::units::{BOLTZ, DEG2RAD};
use gmx_core::{GmxError, GmxResult};
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;
use gmx_topology::{IParams, InteractionFunction as F, InteractionList, MolType, Mtop, category};

/// Why a system cannot have update groups (`IncompatibilityReasons`), in upstream's words.
pub const REASONS: [&str; 5] = [
    "flexible constraints are present",
    "an incompatible virtual site type is used",
    "the construction atoms of a virtual site are only partly with a group of constrained atoms",
    "atoms that are (in)directly constrained together are interdispersed with other atoms",
    "there are three or more consecutively coupled constraints",
];

/// The lists of a category with their functions, in the order of the functions
/// (`extractILists`).
fn lists(molecule: &MolType, flags: u32) -> impl Iterator<Item = (F, &InteractionList)> {
    ALL_INTERACTION_FUNCTIONS
        .iter()
        .filter(move |f| f.is(flags))
        .map(|&f| (f, &molecule.ilist[f]))
        .filter(|(_, list)| !list.iatoms.is_empty())
}

fn stride(f: F) -> usize {
    1 + f.num_atoms()
}

fn constraint_lengths(iparams: &[IParams], index: i32) -> (f32, f32) {
    match iparams.get(index as usize) {
        Some(IParams::Constraint { d_a, d_b }) => (*d_a, *d_b),
        _ => (0.0, 0.0),
    }
}

/// `hasFlexibleConstraints`
fn has_flexible_constraints(molecule: &MolType, iparams: &[IParams]) -> bool {
    lists(molecule, category::CONSTRAINT).filter(|(f, _)| *f != F::Settle).any(|(f, list)| {
        list.iatoms.chunks(stride(f)).any(|c| constraint_lengths(iparams, c[0]) == (0.0, 0.0))
    })
}

/// `hasIncompatibleVsites`: only sites between two or three atoms, inside them.
fn has_incompatible_vsites(molecule: &MolType, iparams: &[IParams]) -> bool {
    for (f, list) in lists(molecule, category::VIRTUAL_SITE) {
        if f != F::VirtualSite2 && f != F::VirtualSite3 {
            return true;
        }
        for site in list.iatoms.chunks(stride(f)) {
            let Some(IParams::VirtualSite { a, b, .. }) = iparams.get(site[0] as usize) else {
                return true;
            };
            // `std::min`: the first unless the second is smaller, also for NaN.
            let least = if f != F::VirtualSite2 && *b < *a { *b } else { *a };
            let sum = if f == F::VirtualSite2 { *a } else { a + b };
            if least < 0.0 || sum > 1.0 {
                return true;
            }
        }
    }
    false
}

/// All constraints as pairs of atoms, those of SETTLE as three (`jointConstraintList`).
fn joint_constraints(molecule: &MolType) -> Vec<[i32; 2]> {
    let mut pairs = Vec::new();
    for (f, list) in lists(molecule, category::CONSTRAINT) {
        for c in list.iatoms.chunks(stride(f)) {
            if f == F::Settle {
                pairs.extend([[c[1], c[2]], [c[1], c[3]], [c[2], c[3]]]);
            } else {
                pairs.push([c[1], c[2]]);
            }
        }
    }
    pairs
}

/// For each atom the constraints it is in (`make_at2con` with flexible ones).
fn atom_to_constraints(natoms: usize, pairs: &[[i32; 2]]) -> Vec<Vec<usize>> {
    let mut of_atom = vec![Vec::new(); natoms];
    for (c, pair) in pairs.iter().enumerate() {
        of_atom[pair[0] as usize].push(c);
        of_atom[pair[1] as usize].push(c);
    }
    of_atom
}

/// The lowest and the highest of the atoms that the virtual site `a` is built from
/// (`vsiteConstructRange`).
fn vsite_construct_range(a: i32, molecule: &MolType) -> Option<(i32, i32)> {
    for (f, list) in lists(molecule, category::VIRTUAL_SITE) {
        for site in list.iatoms.chunks(stride(f)) {
            if site[1] == a {
                let from = &site[2..];
                return Some((*from.iter().min()?, *from.iter().max()?));
            }
        }
    }
    None
}

/// `buildIsParticleVsite`
fn is_vsite(molecule: &MolType) -> Vec<bool> {
    let mut is = vec![false; molecule.atoms.len()];
    for (f, list) in lists(molecule, category::VIRTUAL_SITE) {
        for site in list.iatoms.chunks(stride(f)) {
            is[site[1] as usize] = true;
        }
    }
    is
}

/// The number of atoms of the group that starts at `first`, or the index of the reason why
/// there is none (`detectGroup`).
fn detect_group(
    first: i32,
    molecule: &MolType,
    is_vsite: &[bool],
    of_atom: &[Vec<usize>],
    pairs: &[[i32; 2]],
) -> Result<usize, usize> {
    const SPLIT: usize = 2;
    const ORDER: usize = 3;
    const NO_CENTRE: usize = 4;
    const ASSERTION: usize = usize::MAX;
    if !is_vsite[first as usize] && of_atom[first as usize].is_empty() {
        return Ok(1);
    }
    let (mut with_constraints, mut most) = (0, 0);
    let mut last = first;
    let mut a = first;
    while a <= last {
        if is_vsite[a as usize] {
            let (low, high) = vsite_construct_range(a, molecule).ok_or(SPLIT)?;
            if low < first {
                return Err(SPLIT);
            }
            last = last.max(high);
        } else {
            let constraints = &of_atom[a as usize];
            if constraints.is_empty() {
                return Err(ORDER);
            }
            with_constraints += 1;
            most = most.max(constraints.len());
            // `constraintAtomRange`
            let atoms = constraints.iter().flat_map(|&c| pairs[c]);
            let (low, high) = atoms.fold((a, a), |(low, high), j| (low.min(j), high.max(j)));
            if low < first {
                return Err(ORDER);
            }
            last = last.max(high);
        }
        a += 1;
    }
    // A virtual site right after the group that is built from atoms of the group only.
    if last + 1 < molecule.atoms.len() as i32 && is_vsite[(last + 1) as usize] {
        let (low, high) = vsite_construct_range(last + 1, molecule).ok_or(SPLIT)?;
        if low < first {
            return Err(SPLIT);
        } else if high <= last {
            last += 1;
        } else if low <= last {
            return Err(SPLIT);
        }
    }
    // Upstream ends with a failed assertion here: a constraint of an atom with itself, or
    // two constraints of the same pair.
    if most >= with_constraints {
        return Err(ASSERTION);
    }
    // One atom must be constrained to all others.
    if most + 1 != with_constraints {
        return Err(NO_CENTRE);
    }
    Ok((last - first + 1) as usize)
}

/// Whether the lists of constraints and virtual sites of a molecule name only atoms it has.
fn check_lists(molecule: &MolType) -> GmxResult<()> {
    let n = molecule.atoms.len();
    for (f, list) in lists(molecule, category::CONSTRAINT | category::VIRTUAL_SITE) {
        let stride = stride(f);
        let whole = list.iatoms.len().is_multiple_of(stride);
        let atoms = list.iatoms.iter().enumerate().filter(|(i, _)| i % stride != 0);
        if !whole || atoms.into_iter().any(|(_, &a)| usize::try_from(a).map_or(true, |a| a >= n)) {
            return Err(GmxError::InvalidInput(
                "A constraint or virtual site with an atom that its molecule does not have".into(),
            ));
        }
    }
    Ok(())
}

/// The update groups of each molecule type as numbers of consecutive atoms, or why the
/// system cannot have them, one of [`REASONS`] (`makeUpdateGroupingsPerMoleculeType`).
///
/// # Errors
/// [`GmxError::InvalidInput`] for lists with atoms that a molecule does not have, and for a
/// constraint of an atom with itself or two constraints of one pair in a group, where
/// upstream ends with a failed assertion.
pub fn groupings(mtop: &Mtop) -> GmxResult<Result<Vec<Vec<usize>>, &'static str>> {
    let iparams = &mtop.ffparams.iparams;
    let mut all = Vec::with_capacity(mtop.moltype.len());
    for molecule in &mtop.moltype {
        check_lists(molecule)?;
        if has_flexible_constraints(molecule, iparams) {
            return Ok(Err(REASONS[0]));
        }
        if has_incompatible_vsites(molecule, iparams) {
            return Ok(Err(REASONS[1]));
        }
        let pairs = joint_constraints(molecule);
        let natoms = molecule.atoms.len() as i32;
        let of_atom = atom_to_constraints(natoms as usize, &pairs);
        let is_vsite = is_vsite(molecule);
        let mut groups = Vec::new();
        let mut first = 0;
        while first < natoms {
            let size = match detect_group(first, molecule, &is_vsite, &of_atom, &pairs) {
                Ok(size) => size,
                Err(reason) => {
                    let Some(reason) = REASONS.get(reason) else {
                        return Err(GmxError::InvalidInput(
                            "A constraint of an atom with itself, or two of one pair of atoms"
                                .into(),
                        ));
                    };
                    return Ok(Err(reason));
                }
            };
            groups.push(size);
            first += size as i32;
        }
        all.push(groups);
    }
    Ok(Ok(all))
}

/// The radius of a group of a central atom with 2 or 3 partners at one constraint length
/// whose angles have one harmonic potential: the largest distance of an atom from the
/// centre of geometry at angles up to 6 sigma (`constraintGroupRadius`). `None` if the
/// group is not of this kind.
fn angle_group_radius(
    molecule: &MolType,
    iparams: &[IParams],
    centre: i32,
    constraints: &[usize],
    length: f32,
    temperature: f32,
) -> Option<f32> {
    let n = constraints.len();
    let plain = &molecule.ilist[F::Constraints].iatoms;
    let mut partners = Vec::with_capacity(n);
    for &c in constraints {
        // Only constraints of the first kind.
        let at = plain.get(3 * c..3 * c + 3)?;
        partners.push(if at[1] == centre { at[2] } else { at[1] });
    }
    let mut angle_type = None;
    let mut angles = vec![0; n];
    let mut one_type = true;
    for angle in molecule.ilist[F::Angles].iatoms.chunks(4).filter(|a| a[2] == centre) {
        let ends = [angle[1], angle[3]];
        let found: usize = ends.iter().map(|e| partners.iter().filter(|p| *p == e).count()).sum();
        if found == 2 {
            match angle_type {
                None => angle_type = Some(angle[0]),
                Some(t) if t != angle[0] => one_type = false,
                Some(_) => {}
            }
            for e in ends {
                for (i, p) in partners.iter().enumerate() {
                    angles[i] += usize::from(*p == e);
                }
            }
        }
    }
    if !one_type || angles.iter().any(|&a| a != n - 1) {
        return None;
    }
    let Some(IParams::Harmonic { r_a, kr_a, r_b, kr_b }) = iparams.get(angle_type? as usize) else {
        return None;
    };
    if r_b != r_a || kr_b != kr_a {
        return None;
    }
    const NUM_SIGMA: f32 = 6.0;
    let eq_angle = (f64::from(*r_a) * DEG2RAD) as f32;
    let stiffness = (n - 1) as f32 * kr_a;
    let widest = f64::from(NUM_SIGMA) * BOLTZ * f64::from(temperature) / f64::from(stiffness);
    let max_angle = (f64::from(eq_angle) + widest) as f32;
    if f64::from(max_angle) >= std::f64::consts::PI {
        return None;
    }
    let (half_max, len) = (0.5 * f64::from(max_angle), f64::from(length));
    let sq = |v: f32| v * v;
    if n == 2 {
        let mid_partner = (half_max.sin() * len) as f32;
        let central_mid = (half_max.cos() * len) as f32;
        let cog_mid = central_mid * 2.0 / 3.0;
        Some((sq(mid_partner) + sq(cog_mid)).sqrt())
    } else {
        let half_eq_partner = ((0.5 * f64::from(eq_angle)).sin() * len) as f32;
        let partner_outlier = (2.0 * half_max.sin() * len) as f32;
        let mid_outlier = (sq(partner_outlier) - sq(half_eq_partner)).sqrt();
        let mid_centre_in_plane =
            (0.5 * f64::from(mid_outlier - sq(half_eq_partner) / mid_outlier)) as f32;
        let central_to_plane = (sq(length) - sq(half_eq_partner) - sq(mid_centre_in_plane)).sqrt();
        let cog_outlier_h = central_to_plane / 4.0;
        let cog_outlier_p = mid_outlier - (mid_outlier + mid_centre_in_plane) / 4.0;
        Some((sq(cog_outlier_h) + sq(cog_outlier_p)).sqrt())
    }
}

/// `computeMaxUpdateGroupRadius` for one molecule type.
fn max_radius_of(
    molecule: &MolType,
    iparams: &[IParams],
    groups: &[usize],
    temperature: f32,
) -> f32 {
    let plain = &molecule.ilist[F::Constraints].iatoms;
    let uncoupled = &molecule.ilist[F::ConstraintsNoCoupling].iatoms;
    let pairs: Vec<[i32; 2]> =
        plain.chunks(3).chain(uncoupled.chunks(3)).map(|c| [c[1], c[2]]).collect();
    let of_atom = atom_to_constraints(molecule.atoms.len(), &pairs);
    let mut largest = 0.0_f32;
    let mut first = 0;
    for &size in groups {
        let atoms = first..first + size;
        first += size;
        if size == 1 {
            continue;
        }
        // The first atom with the most constraints is the central one; a group of SETTLE
        // has none.
        let mut centre: Option<usize> = None;
        for a in atoms {
            if of_atom[a].len() > centre.map_or(0, |c| of_atom[c].len()) {
                centre = Some(a);
            }
        }
        let Some(centre) = centre else { continue };
        let constraints = &of_atom[centre];
        let (mut one_type, mut kind) = (true, None);
        let (mut longest, mut sum) = (0.0_f32, 0.0_f32);
        for &c in constraints {
            let index = match plain.get(3 * c) {
                Some(&index) => index,
                None => uncoupled.get(3 * c - plain.len()).copied().unwrap_or(-1),
            };
            match kind {
                None => kind = Some(index),
                Some(k) if k != index => one_type = false,
                Some(_) => {}
            }
            let (d_a, d_b) = constraint_lengths(iparams, index);
            let length = d_a.max(d_b);
            longest = longest.max(length);
            sum += length;
        }
        let n = constraints.len();
        let radius = if n == 1 {
            0.5 * longest
        } else {
            let mut radius = None;
            if n == 2 && one_type && temperature > 0.0 {
                radius = angle_group_radius(
                    molecule,
                    iparams,
                    centre as i32,
                    constraints,
                    longest,
                    temperature,
                );
            }
            if n == 3 && one_type && temperature >= 0.0 {
                radius = angle_group_radius(
                    molecule,
                    iparams,
                    centre as i32,
                    constraints,
                    longest,
                    temperature,
                );
                // Without a temperature the angles are those of the minimum: a margin.
                if temperature == 0.0 {
                    radius = radius.map(|r| r * 1.1);
                }
            }
            // All partners on one side: no group is larger.
            radius.unwrap_or(longest + (sum - 2.0 * longest) / (n + 1) as f32)
        };
        largest = largest.max(radius);
    }
    for settle in molecule.ilist[F::Settle].iatoms.chunks(4) {
        let Some(IParams::Settle { doh, dhh }) = iparams.get(settle[0] as usize) else {
            continue;
        };
        // The squares of the distances of the oxygen and a hydrogen from the centre.
        let oxygen = (4.0 * doh * doh - dhh * dhh) / 9.0;
        let hydrogen = (doh * doh + 2.0 * dhh * dhh) / 9.0;
        largest = largest.max(oxygen.max(hydrogen).sqrt());
    }
    largest
}

/// The largest distance of an atom from the centre of geometry of its group, for groups
/// from [`groupings`] (`computeMaxUpdateGroupRadius`). The temperature widens groups whose
/// shape depends on angles; negative for one that is not known.
///
/// # Errors
/// [`GmxError::InvalidInput`] for groups that do not fit the molecule types.
pub fn max_radius(mtop: &Mtop, groupings: &[Vec<usize>], temperature: f32) -> GmxResult<f32> {
    let iparams = &mtop.ffparams.iparams;
    let fits = |(molecule, groups): (&MolType, &Vec<usize>)| {
        groups.iter().sum::<usize>() == molecule.atoms.len()
    };
    if groupings.len() != mtop.moltype.len() || !mtop.moltype.iter().zip(groupings).all(fits) {
        return Err(GmxError::InvalidInput(
            "The update groups do not fit the molecule types".into(),
        ));
    }
    for molecule in &mtop.moltype {
        check_lists(molecule)?;
    }
    Ok(mtop
        .moltype
        .iter()
        .zip(groupings)
        .map(|(molecule, groups)| max_radius_of(molecule, iparams, groups, temperature))
        .fold(0.0, f32::max))
}

/// `systemHasConstraintsOrVsites`
#[must_use]
pub fn has_constraints_or_vsites(mtop: &Mtop) -> bool {
    // Of the molecule types that blocks use, and between molecules.
    let flags = category::CONSTRAINT | category::VIRTUAL_SITE;
    mtop.interaction_lists().any(|(lists, _)| {
        ALL_INTERACTION_FUNCTIONS.iter().any(|f| f.is(flags) && !lists[*f].iatoms.is_empty())
    })
}

/// What decides whether groups that can be made are used (`makeUpdateGroups`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Usage {
    /// The run computes a trajectory again.
    pub rerun: bool,
    /// The run has a domain decomposition.
    pub domain_decomposition: bool,
    /// [`has_constraints_or_vsites`]
    pub constraints_or_vsites: bool,
    /// The environment variable `GMX_NO_UPDATEGROUPS` is set.
    pub forbidden: bool,
    /// The largest cut-off that the box allows less that of the pair list.
    pub cutoff_margin: f32,
}

/// Whether update groups of this radius are used; if not, the text for the log
/// (`makeUpdateGroups`).
///
/// # Errors
/// The text with the reasons.
pub fn usable(max_radius: f32, usage: &Usage) -> Result<(), String> {
    let reasons = [
        (usage.rerun, "Rerun does not support update groups"),
        (
            !usage.domain_decomposition,
            "Domain decomposition is not active, so there is no need for update groups",
        ),
        (
            !usage.constraints_or_vsites,
            "No constraints or virtual sites are in use, so it is best not to use update groups",
        ),
        (
            usage.forbidden,
            "Environment variable GMX_NO_UPDATEGROUPS prohibited the use of update groups",
        ),
        (
            2.0 * max_radius >= usage.cutoff_margin,
            "The combination of rlist and box size prohibits the use of update groups",
        ),
    ];
    let mut text = String::new();
    for (_, reason) in reasons.iter().filter(|(holds, _)| *holds) {
        if text.is_empty() {
            text.push_str("When checking whether update groups are usable:");
        }
        text.push_str("\n  ");
        text.push_str(reason);
    }
    if text.is_empty() { Ok(()) } else { Err(text) }
}
