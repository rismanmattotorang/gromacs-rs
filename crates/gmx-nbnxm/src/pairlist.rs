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
// Ported from: src/gromacs/nbnxm/pairlist.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/grid.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/gridset.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/exclusionchecker.cpp @ ee69e670

//! Pair search: the list of atom pairs inside a radius, with periodic shifts and
//! exclusions.
//!
//! This is not a function-by-function port. GROMACS bins atoms in columns, sorts them into
//! clusters of 4 or 8 that suit SIMD units and GPUs, and lists cluster pairs whose bounding
//! boxes are close. The list made here is for the 1x1 kernel. Atoms keep their order and
//! the list has exactly the pairs inside the radius. The contract is the same: every pair
//! of atoms inside the radius is in the list once, with the shift of the periodic image,
//! and excluded pairs are marked, not left out.

use gmx_core::pbc::{
    CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS, PbcType, calc_shifts, check_box, max_cutoff2,
    shift_index_to_xyz,
};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_topology::ListOfLists;

use crate::kernel_ref::{IEntry, INTERACTION_MASK_ALL, JEntry, PairList};
use crate::perturbed::{PerturbedI, PerturbedJ, PerturbedList};

/// Atoms further outside the box than this fraction of it are refused. It allows for the
/// rounding in `put_atoms_in_box`, not more: an atom further out could be close to an
/// image that has no shift index.
const BOX_TOLERANCE: f64 = 4.0 * f32::EPSILON as f64;

/// What the search needs to know about the system besides positions.
#[derive(Debug, Clone, Copy)]
pub struct SearchAtoms<'a> {
    /// The atom has a Lennard-Jones interaction with some type of atom.
    pub has_lj: &'a [bool],
    /// The atom has a charge.
    pub has_charge: &'a [bool],
    /// Atoms that do not interact with each atom. The list of atom `i` must name each
    /// excluded atom above `i`, in any order; the atom itself needs no entry.
    pub exclusions: &'a ListOfLists,
}

/// Uniform cells over the bounding box of the atoms.
struct Cells {
    low: [f64; 3],
    high: [f64; 3],
    per_length: [f64; 3],
    count: [u64; 3],
    /// The cell of each entry of `atoms`, in rising order. Only cells with atoms take
    /// memory: one atom far away must not make the cells of the others larger.
    keys: Vec<u64>,
    atoms: Vec<u32>,
}

impl Cells {
    fn new(x: &[RVec], radius: f64) -> Self {
        /// Cells per dimension, so that the number of all cells fits a `u64`.
        const MOST: f64 = (1 << 20) as f64;
        let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in x {
            for d in 0..3 {
                low[d] = low[d].min(f64::from(p[d]));
                high[d] = high[d].max(f64::from(p[d]));
            }
        }
        // Cells of half the radius.
        let count: [u64; 3] = std::array::from_fn(|d| {
            (2.0 * (high[d] - low[d]) / radius).floor().clamp(1.0, MOST) as u64
        });
        let per_length = std::array::from_fn(|d| {
            let extent = high[d] - low[d];
            if extent > 0.0 { count[d] as f64 / extent } else { 0.0 }
        });
        let mut cells = Self { low, high, per_length, count, keys: Vec::new(), atoms: Vec::new() };
        let mut sorted: Vec<(u64, u32)> = x
            .iter()
            .enumerate()
            .map(|(a, p)| {
                let c: [u64; 3] = std::array::from_fn(|d| cells.cell(d, f64::from(p[d])));
                (cells.row(c[0], c[1]) + c[2], a as u32)
            })
            .collect();
        sorted.sort_unstable();
        (cells.keys, cells.atoms) = sorted.into_iter().unzip();
        cells
    }

    /// Number of the first cell with these x and y.
    fn row(&self, cx: u64, cy: u64) -> u64 {
        (cx * self.count[1] + cy) * self.count[2]
    }

    /// The atoms in the cells `first` to `last`.
    fn atoms_in(&self, first: u64, last: u64) -> &[u32] {
        let from = self.keys.partition_point(|&k| k < first);
        let length = self.keys[from..].partition_point(|&k| k <= last);
        &self.atoms[from..from + length]
    }

    /// The cell of a coordinate; never decreases with it.
    fn cell(&self, d: usize, v: f64) -> u64 {
        (((v - self.low[d]) * self.per_length[d]) as u64).min(self.count[d] - 1)
    }

    /// The cells within `radius` of `p`, or `None` when no atom can be that close.
    fn range(&self, p: RVec, radius: f64) -> Option<[std::ops::RangeInclusive<u64>; 3]> {
        let mut out = [0..=0, 0..=0, 0..=0];
        for (d, range) in out.iter_mut().enumerate() {
            let v = f64::from(p[d]);
            if v + radius < self.low[d] || v - radius > self.high[d] {
                return None;
            }
            *range = self.cell(d, v - radius)..=self.cell(d, v + radius);
        }
        Some(out)
    }
}

/// Checks the box, and that all atoms are in the brick with the diagonal of the box, where
/// `put_atoms_in_box` puts them, along the periodic directions.
fn check_in_box(x: &[RVec], pbc_type: PbcType, b: &Matrix3) -> GmxResult<()> {
    let periodic = match pbc_type {
        PbcType::No => 0,
        PbcType::XY => 2,
        PbcType::Xyz => 3,
        _ => return Err(GmxError::NotImplemented(format!("pair search with {pbc_type:?}"))),
    };
    if periodic > 0 {
        if b.iter().flatten().any(|v| !v.is_finite()) || (0..periodic).any(|d| b[d][d] <= 0.0) {
            return Err(GmxError::InvalidInput("the box is not finite or has no volume".into()));
        }
        if let Some(problem) = check_box(pbc_type, b) {
            return Err(GmxError::InvalidInput(problem.to_owned()));
        }
    }
    for (i, p) in x.iter().enumerate() {
        if p.iter().any(|v| !v.is_finite()) {
            return Err(GmxError::InvalidInput(format!("atom {i} has no finite position")));
        }
        for d in 0..periodic {
            let s = f64::from(p[d]) / f64::from(b[d][d]);
            if !(-BOX_TOLERANCE..=1.0 + BOX_TOLERANCE).contains(&s) {
                return Err(GmxError::InvalidInput(format!(
                    "atom {i} is outside the box; put the atoms in the box before the search"
                )));
            }
        }
    }
    Ok(())
}

/// Makes the list of all atom pairs closer than `radius` (nm), for the 1x1 kernel.
///
/// The atoms must be in the box (`put_atoms_in_box`). Every pair is listed once, below its
/// lower atom, with the shift that brings that atom next to the other one; distances are
/// computed as the kernel computes them. An i-entry in the central shift begins with the
/// pair of the atom with itself, which the self-energy needs.
///
/// Pairs with a perturbed atom are in the list too; [`take_perturbed_pairs`] moves them out.
///
/// # Errors
/// * `InvalidInput` when the arrays do not fit together, a position is not finite or
///   outside the box, the box is not one `check_box` accepts, or the radius is not positive or too long for the box.
/// * `NotImplemented` for screw boundary conditions.
/// * `Range` when the list has more pairs than its indices can count.
pub fn atom_pair_list(
    x: &[RVec],
    pbc_type: PbcType,
    b: &Matrix3,
    radius: f32,
    atoms: &SearchAtoms<'_>,
) -> GmxResult<PairList> {
    let n = x.len();
    let bad = |what: &str| Err(GmxError::InvalidInput(format!("pair search: {what}")));
    if atoms.has_lj.len() != n || atoms.has_charge.len() != n || atoms.exclusions.len() != n {
        return bad("the numbers of positions and atoms differ");
    }
    if u32::try_from(n).is_err() {
        return bad("too many atoms");
    }
    if radius.is_nan() || radius <= 0.0 {
        return bad("the radius must be positive");
    }
    check_in_box(x, pbc_type, b)?;
    let radius2 = radius * radius;
    if pbc_type != PbcType::No && radius2 >= max_cutoff2(pbc_type, b) {
        return bad("the radius is longer than half the shortest box vector");
    }
    let mut list = PairList { cluster_size: 1, i: Vec::new(), j: Vec::new() };
    if n == 0 {
        return Ok(list);
    }

    // The margin covers the rounding of positions and distances to single precision.
    let largest = x.iter().flatten().chain(b.iter().flatten()).fold(0.0_f32, |m, v| m.max(v.abs()));
    let reach =
        f64::from(radius) * (1.0 + 1e-5) + 8.0 * f64::from(largest) * f64::from(f32::EPSILON);
    let cells = Cells::new(x, f64::from(radius));
    let shifts =
        if pbc_type == PbcType::No { [[0.0; 3]; NUM_SHIFT_VECTORS] } else { calc_shifts(b) };
    let used: Vec<usize> = std::iter::once(CENTRAL_SHIFT_INDEX)
        .chain((0..NUM_SHIFT_VECTORS).filter(|&s| {
            s != CENTRAL_SHIFT_INDEX
                && match pbc_type {
                    PbcType::No => false,
                    // Not the vector: the third box vector may be zero.
                    PbcType::XY => shift_index_to_xyz(s as i32)[2] == 0,
                    _ => true,
                }
                && (0..3)
                    .all(|d| f64::from(shifts[s][d]).abs() <= cells.high[d] - cells.low[d] + reach)
        }))
        .collect();

    let mut excluded = vec![false; n];
    let mut close: Vec<u32> = Vec::new();
    for i in 0..n {
        let exclusions = atoms.exclusions.list(i);
        for &j in exclusions {
            match usize::try_from(j) {
                Ok(j) if j < n => excluded[j] = true,
                _ => return bad("an exclusion is out of range"),
            }
        }
        for &s in &used {
            let p: RVec = std::array::from_fn(|d| x[i][d] + shifts[s][d]);
            let Some([rx, ry, rz]) = cells.range(p, reach) else { continue };
            close.clear();
            for cx in rx {
                for cy in ry.clone() {
                    let row = cells.row(cx, cy);
                    let atoms = cells.atoms_in(row + rz.start(), row + rz.end());
                    close.extend(atoms.iter().copied().filter(|&j| {
                        let q = x[j as usize];
                        let (dx, dy, dz) = (p[0] - q[0], p[1] - q[1], p[2] - q[2]);
                        j as usize > i && dx * dx + dy * dy + dz * dz < radius2
                    }));
                }
            }
            let central = s == CENTRAL_SHIFT_INDEX;
            if close.is_empty() && !central {
                continue;
            }
            close.sort_unstable();
            let index = |v: usize| {
                u32::try_from(v).map_err(|_| GmxError::Range("too many atom pairs".to_owned()))
            };
            let j_start = index(list.j.len())?;
            if central {
                list.j.push(JEntry { cluster: i as u32, interacts: 0 });
            }
            list.j.extend(close.iter().map(|&j| JEntry {
                cluster: j,
                interacts: if excluded[j as usize] { 0 } else { INTERACTION_MASK_ALL },
            }));
            list.i.push(IEntry {
                cluster: i as u32,
                shift: s as u32,
                do_lj: atoms.has_lj[i],
                half_lj: false,
                do_coulomb: atoms.has_charge[i],
                j_start,
                j_end: index(list.j.len())?,
            });
        }
        for &j in exclusions {
            excluded[j as usize] = false;
        }
    }
    Ok(list)
}

/// Moves the pairs with a perturbed atom out of a list of atom pairs into one for
/// [`crate::perturbed::PerturbedKernel`] (`make_fep_list`).
///
/// `energy_group` is read when there is more than one of the `num_groups` groups. The
/// energies of groups `i` and `j` have the place `min * num_groups + max`.
///
/// # Errors
/// `InvalidInput` for a list of clusters of several atoms, and when the arrays are too short
/// for the atoms in the list or a group is out of range.
pub fn take_perturbed_pairs(
    list: &mut PairList,
    is_perturbed: &[bool],
    energy_group: &[u16],
    num_groups: usize,
) -> GmxResult<PerturbedList> {
    let bad = |what: &str| Err(GmxError::InvalidInput(format!("perturbed pairs: {what}")));
    let atoms = list.i.iter().map(|e| e.cluster).chain(list.j.iter().map(|j| j.cluster));
    if list.cluster_size != 1 {
        return bad("the list is not one of atoms");
    }
    if atoms.max().is_some_and(|last| last as usize >= is_perturbed.len()) {
        return bad("an atom of the list is not among the atoms");
    }
    if num_groups > 1
        && (energy_group.len() != is_perturbed.len()
            || energy_group.iter().any(|&g| usize::from(g) >= num_groups))
    {
        return bad("missing energy group, or one out of range");
    }
    let group = |atom: u32| {
        if num_groups > 1 { u32::from(energy_group[atom as usize]) } else { 0 }
    };
    let mut perturbed = PerturbedList::default();
    let (mut kept_i, mut kept_j) = (Vec::new(), Vec::new());
    for e in &list.i {
        let start = kept_j.len() as u32;
        let i_perturbed = is_perturbed[e.cluster as usize];
        let gi = group(e.cluster);
        let mut open = false;
        for j in &list.j[e.j_start as usize..e.j_end as usize] {
            if !(i_perturbed || is_perturbed[j.cluster as usize]) {
                kept_j.push(*j);
                continue;
            }
            let gj = group(j.cluster);
            let energy_pair = gi.min(gj) * num_groups as u32 + gi.max(gj);
            let at = perturbed.j.len() as u32;
            perturbed.j.push(PerturbedJ { atom: j.cluster, interacts: j.interacts & 1 != 0 });
            match perturbed.i.last_mut() {
                Some(last) if open && last.energy_pair == energy_pair => last.j_end = at + 1,
                _ => perturbed.i.push(PerturbedI {
                    atom: e.cluster,
                    shift: e.shift,
                    energy_pair,
                    j_start: at,
                    j_end: at + 1,
                }),
            }
            open = true;
        }
        if kept_j.len() > start as usize {
            kept_i.push(IEntry { j_start: start, j_end: kept_j.len() as u32, ..*e });
        }
    }
    (list.i, list.j) = (kept_i, kept_j);
    Ok(perturbed)
}

/// The radius up to which excluded pairs with a perturbed atom are listed (`rFepListSquared`):
/// that of the list and a tenth of the size of two cells of the grid, for the atoms `x` in
/// the box.
///
/// The cells are those of upstream for clusters of 4 atoms (`Grid::setDimensions`); for
/// wider clusters upstream has larger ones.
#[must_use]
pub fn perturbed_list_radius(x: &[RVec], pbc_type: PbcType, b: &Matrix3, radius: f32) -> f32 {
    const CLUSTER_SIZE: f32 = 4.0;
    /// Beyond this ratio of the density where the atoms are to that of the whole box the
    /// cells are made for the former.
    const DENSITY_RATIO: f32 = 1.5;
    if pbc_type == PbcType::No || x.is_empty() {
        return radius;
    }
    let size: RVec = std::array::from_fn(|d| b[d][d]);
    let num_cells = |density: f32| {
        let target = (CLUSTER_SIZE / density).cbrt();
        // At most a cell for each atom in a direction, which matters for flat boxes only.
        size.map(|size| ((size / target) as usize).clamp(1, x.len()))
    };
    let mut density = x.len() as f32 / (size[0] * size[1] * size[2]);
    let mut cells = num_cells(density);
    let mut count = std::collections::BTreeMap::<[usize; 3], u64>::new();
    for x in x {
        let cell = std::array::from_fn(|d| {
            let inverse = 1.0 / (size[d] / cells[d] as f32);
            ((x[d] * inverse) as usize).min(cells[d] - 1)
        });
        *count.entry(cell).or_default() += 1;
    }
    let squares: u64 = count.values().map(|n| n * n).sum();
    let total = x.len() as f32;
    let ratio = squares as f32 * cells[0] as f32 * cells[1] as f32 * cells[2] as f32;
    let effective = ratio / (total * total) * density;
    if effective > density * DENSITY_RATIO {
        density = effective;
        cells = num_cells(density);
    }
    let cell = (size[0] / cells[0] as f32).min(size[1] / cells[1] as f32);
    let longer = radius + 0.1 * (cell + cell);
    let limit = (longer * longer).min(max_cutoff2(pbc_type, b)).sqrt();
    // Not a number without a volume.
    if limit > radius { limit } else { radius }
}

/// Adds the excluded pairs with a perturbed atom at distances from `radii[0]` to `radii[1]`
/// to a list made up to `radii[0]`. The Ewald grid acts on them wherever they are, so that a
/// decoupled molecule may be a bit larger than the radius of the list.
///
/// `x`, `pbc_type` and `b` are those of [`atom_pair_list`], the groups those of
/// [`take_perturbed_pairs`].
///
/// # Errors
/// `InvalidInput` when the arrays do not fit together.
#[allow(clippy::too_many_arguments)]
pub fn add_distant_exclusions(
    list: &mut PerturbedList,
    x: &[RVec],
    pbc_type: PbcType,
    b: &Matrix3,
    radii: [f32; 2],
    is_perturbed: &[bool],
    exclusions: &ListOfLists,
    energy_group: &[u16],
    num_groups: usize,
) -> GmxResult<()> {
    let bad = |what: &str| GmxError::InvalidInput(format!("perturbed pairs: {what}"));
    let n = x.len();
    if is_perturbed.len() != n || exclusions.len() != n {
        return Err(bad("the numbers of positions and atoms differ"));
    }
    if num_groups > 1
        && (energy_group.len() != n || energy_group.iter().any(|&g| usize::from(g) >= num_groups))
    {
        return Err(bad("missing energy group, or one out of range"));
    }
    let group = |atom: usize| if num_groups > 1 { u32::from(energy_group[atom]) } else { 0 };
    let shifts =
        if pbc_type == PbcType::No { [[0.0; 3]; NUM_SHIFT_VECTORS] } else { calc_shifts(b) };
    let used = |s: &usize| match pbc_type {
        PbcType::No => *s == CENTRAL_SHIFT_INDEX,
        PbcType::XY => shift_index_to_xyz(*s as i32)[2] == 0,
        _ => true,
    };
    let used: Vec<usize> = (0..NUM_SHIFT_VECTORS).filter(used).collect();
    let [near2, far2] = radii.map(|r| r * r);
    let mut others = Vec::new();
    for i in 0..n {
        others.clear();
        others.extend(exclusions.list(i).iter().filter_map(|&j| usize::try_from(j).ok()));
        others.retain(|&j| j > i && j < n && (is_perturbed[i] || is_perturbed[j]));
        others.sort_unstable();
        others.dedup();
        for &j in &others {
            for &s in &used {
                // As in the search.
                let p: RVec = std::array::from_fn(|d| x[i][d] + shifts[s][d]);
                let (dx, dy, dz) = (p[0] - x[j][0], p[1] - x[j][1], p[2] - x[j][2]);
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < near2 || r2 >= far2 {
                    continue;
                }
                let at = list.j.len() as u32;
                list.j.push(PerturbedJ { atom: j as u32, interacts: false });
                list.i.push(PerturbedI {
                    atom: i as u32,
                    shift: s as u32,
                    energy_pair: group(i).min(group(j)) * num_groups as u32
                        + group(i).max(group(j)),
                    j_start: at,
                    j_end: at + 1,
                });
            }
        }
    }
    Ok(())
}

/// Number of excluded pairs with a perturbed atom, an atom with itself included
/// (`computeNumGlobalPerturbedExclusions`).
///
/// With Ewald electrostatics the grid acts on all of them, however far apart they are, and
/// only pairs in the list are corrected. A run must stop when
/// [`PerturbedList::num_excluded`] is less.
#[must_use]
pub fn num_perturbed_exclusions(is_perturbed: &[bool], exclusions: &ListOfLists) -> usize {
    let mut later = Vec::new();
    let mut count = 0;
    for (i, &perturbed) in is_perturbed.iter().enumerate() {
        later.clear();
        later.extend(exclusions.list(i).iter().filter_map(|&j| {
            usize::try_from(j)
                .ok()
                .filter(|&j| j > i && is_perturbed.get(j).is_some_and(|&other| perturbed || other))
        }));
        later.sort_unstable();
        later.dedup();
        count += later.len() + usize::from(perturbed);
    }
    count
}
