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
// Ported from: src/gromacs/domdec/computemultibodycutoffs.cpp @ ee69e670

//! The largest distances between atoms of one bonded interaction at the start of a run
//! (`dd_bonded_cg_distance`). A cell of the decomposition must not be smaller, or
//! interactions could not find their atoms on neighbouring ranks.

use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::tpr::InputRec;
use gmx_topology::ifunc::{ALL_INTERACTION_FUNCTIONS, category};
use gmx_topology::whole::MoleculeGraph;
use gmx_topology::{InteractionFunction, InteractionLists, MolType, Mtop};

/// The longest distance of a kind of interaction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondedDistance {
    /// The distance (nm).
    pub r: f32,
    /// The function of the interaction, or nothing for an exclusion.
    pub function: Option<InteractionFunction>,
    /// The two atoms, counted from 0 in the system.
    pub atoms: [usize; 2],
}

/// The longest distances at the start of a run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BondedDistances {
    /// In interactions of two atoms, and exclusions where they bring forces.
    pub two_body: Option<BondedDistance>,
    /// In interactions of more atoms.
    pub multi_body: Option<BondedDistance>,
}

impl BondedDistances {
    /// The two distances, zero where there is no interaction.
    #[must_use]
    pub fn radii(&self) -> (f32, f32) {
        (self.two_body.map_or(0.0, |d| d.r), self.multi_body.map_or(0.0, |d| d.r))
    }

    /// What the log says, or nothing if both distances are zero.
    #[must_use]
    pub fn log(&self) -> String {
        let (two, multi) = self.radii();
        let mut text = String::new();
        if two > 0.0 || multi > 0.0 {
            text += "Initial maximum distances in bonded interactions:\n";
        }
        let name = |d: &BondedDistance| d.function.map_or("Exclusion", |f| f.info().long_name);
        for (d, head) in [(self.two_body, "    two"), (self.multi_body, "  multi")] {
            if let Some(d) = d.filter(|d| d.r > 0.0) {
                let [i, j] = d.atoms.map(|a| a + 1);
                text += &format!(
                    "{head}-body bonded interactions: {:5.3} nm, {}, atoms {i} {j}\n",
                    d.r,
                    name(&d)
                );
            }
        }
        text
    }
}

/// The longest squared distance so far (`bonded_distance_t`).
#[derive(Clone, Copy)]
struct Longest {
    r2: f32,
    function: Option<InteractionFunction>,
    atoms: [usize; 2],
}

/// `update_max_bonded_distance`: the first, or a longer one.
fn update(
    best: &mut Option<Longest>,
    r2: f32,
    function: Option<InteractionFunction>,
    atoms: [usize; 2],
) {
    if best.is_none_or(|b| r2 > b.r2) {
        *best = Some(Longest { r2, function, atoms });
    }
}

fn bad(text: &str) -> GmxError {
    GmxError::InvalidInput(text.to_owned())
}

/// Whether a function is one whose atoms the decomposition must find (`dd_check_ftype`
/// without constraints and SETTLE). With `all` also those that vanish at large distances.
fn is_checked(f: InteractionFunction, all: bool) -> bool {
    f.is(category::BONDED_FORCE)
        && !f.is(category::VIRTUAL_SITE)
        && (all || !f.is(category::ZERO_AT_LARGE_DISTANCES))
}

/// The pairs of atoms of all interactions of some lists that are checked, with the function
/// and whether the interaction has two atoms.
fn pairs(
    lists: &InteractionLists,
    all: bool,
    num_atoms: usize,
    mut f: impl FnMut(InteractionFunction, bool, usize, usize),
) -> GmxResult<()> {
    for function in ALL_INTERACTION_FUNCTIONS.into_iter().filter(|f| is_checked(*f, all)) {
        let n = function.num_atoms();
        if n == 0 {
            continue;
        }
        for (_, atoms) in lists[function].entries(n) {
            for (k, &i) in atoms.iter().enumerate() {
                for &j in &atoms[k + 1..] {
                    let at = |a: i32| {
                        usize::try_from(a)
                            .ok()
                            .filter(|a| *a < num_atoms)
                            .ok_or_else(|| bad("An interaction with an atom that does not exist"))
                    };
                    f(function, n == 2, at(i)?, at(j)?);
                }
            }
        }
    }
    Ok(())
}

fn distance2(a: RVec, b: RVec) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

fn norm2(d: RVec) -> f32 {
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

/// `bonded_cg_distance_mol`: the longest distances in one molecule at `x`, with the periodic
/// image if there is a `pbc`.
fn in_molecule(
    molt: &MolType,
    all: bool,
    exclusions: bool,
    pbc: Option<&Pbc>,
    x: &[RVec],
) -> GmxResult<[Option<Longest>; 2]> {
    let r2 = |i: usize, j: usize| match pbc {
        Some(pbc) => norm2(pbc.dx(x[i], x[j])),
        None => distance2(x[i], x[j]),
    };
    let (mut two, mut multi) = (None, None);
    pairs(&molt.ilist, all, x.len(), |function, pair, i, j| {
        // Not for interactions of one atom, and not between an atom and itself.
        if i != j {
            update(if pair { &mut two } else { &mut multi }, r2(i, j), Some(function), [i, j]);
        }
    })?;
    if exclusions {
        for i in 0..molt.excls.len() {
            for &j in molt.excls.list(i) {
                let j = usize::try_from(j).ok().filter(|j| *j < x.len());
                let j = j.ok_or_else(|| bad("An exclusion with an atom that does not exist"))?;
                if i >= x.len() {
                    return Err(bad("Exclusions of more atoms than the molecule has"));
                }
                if i != j {
                    update(&mut two, r2(i, j), None, [i, j]);
                }
            }
        }
    }
    Ok([two, multi])
}

/// The periodicity of a run.
fn pbc_type(ir: &InputRec) -> GmxResult<PbcType> {
    [PbcType::Xyz, PbcType::No, PbcType::XY, PbcType::Screw]
        .into_iter()
        .find(|t| *t as i32 == ir.pbc_type)
        .ok_or_else(|| bad("A periodicity that does not exist"))
}

/// Exclusions bring forces with full electrostatics and with a reaction field
/// (`inputrecExclForces`).
fn exclusions_have_forces(coulombtype: i32) -> bool {
    // PME and its kinds, Ewald, P3M, Poisson, FMM; the reaction fields.
    matches!(coulombtype, 3 | 4 | 5 | 6 | 13 | 14 | 15 | 17 | 1 | 2 | 11 | 16)
}

/// The longest distances between two atoms of one bonded interaction for the positions `x`
/// in the box `b` (`dd_bonded_cg_distance`). With `check_all` (the default of `mdrun`,
/// `-ddcheck`) also interactions that vanish at large distances count.
///
/// Molecules are made whole first unless they are periodic, and their virtual sites are
/// placed: `construct_sites` gets the index of a molecule type that has sites and the
/// positions of one molecule.
///
/// # Errors
/// [`GmxError::InvalidInput`] for a topology that does not fit the positions; what making
/// a molecule whole returns if a molecule is longer than the box allows.
pub fn bonded_distances(
    mtop: &Mtop,
    ir: &InputRec,
    x: &[RVec],
    b: &Matrix3,
    check_all: bool,
    construct_sites: &mut dyn FnMut(usize, &mut [RVec]) -> GmxResult<()>,
) -> GmxResult<BondedDistances> {
    let pbc_type = pbc_type(ir)?;
    let exclusions = exclusions_have_forces(ir.coulombtype);
    let pbc = if ir.periodic_mols { Some(Pbc::new(pbc_type, b)?) } else { None };
    let (mut two, mut multi): (Option<Longest>, Option<Longest>) = (None, None);
    let mut offset = 0usize;
    for block in &mtop.molblock {
        let kind = usize::try_from(block.type_).ok().filter(|t| *t < mtop.moltype.len());
        let kind = kind.ok_or_else(|| bad("A block of molecules without a molecule type"))?;
        let molt = &mtop.moltype[kind];
        let n = molt.atoms.len();
        let count = usize::try_from(block.nmol).unwrap_or(0);
        let end = offset + count * n;
        if end > x.len() {
            return Err(bad("Fewer positions than the topology has atoms"));
        }
        if n == 1 || count == 0 {
            offset = end;
            continue;
        }
        let graph =
            if pbc_type == PbcType::No { None } else { Some(MoleculeGraph::new(&molt.ilist, n)?) };
        let has_sites = ALL_INTERACTION_FUNCTIONS
            .into_iter()
            .any(|f| f.is(category::VIRTUAL_SITE) && !molt.ilist[f].iatoms.is_empty());
        for _ in 0..count {
            let here = &x[offset..offset + n];
            let found = if let Some(pbc) = &pbc {
                in_molecule(molt, check_all, exclusions, Some(pbc), here)?
            } else {
                // `getWholeMoleculeCoordinates`
                let mut whole = match &graph {
                    Some(graph) => {
                        let (shifts, _) = graph.shifts(pbc_type, b, here)?;
                        let whole = graph.shifted(&shifts, b, here);
                        // Upstream looks for shifts again, which heals nothing here but can
                        // end the run for a molecule that does not fit the box.
                        graph.shifts(pbc_type, b, &whole)?;
                        whole
                    }
                    None => here.to_vec(),
                };
                if has_sites {
                    construct_sites(kind, &mut whole)?;
                }
                in_molecule(molt, check_all, exclusions, None, &whole)?
            };
            for (best, found) in [&mut two, &mut multi].into_iter().zip(found) {
                if let Some(d) = found {
                    update(best, d.r2, d.function, d.atoms.map(|a| a + offset));
                }
            }
            offset += n;
        }
    }
    if let Some(lists) = &mtop.intermolecular_ilist {
        // `bonded_distance_intermol`
        let pbc = Pbc::new(pbc_type, b)?;
        pairs(lists, check_all, x.len(), |function, pair, i, j| {
            let r2 = norm2(pbc.dx(x[i], x[j]));
            update(if pair { &mut two } else { &mut multi }, r2, Some(function), [i, j]);
        })?;
    }
    let done = |d: Option<Longest>| {
        d.map(|d| BondedDistance { r: d.r2.sqrt(), function: d.function, atoms: d.atoms })
    };
    Ok(BondedDistances { two_body: done(two), multi_body: done(multi) })
}
