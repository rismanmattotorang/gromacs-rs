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
// Ported from: src/gromacs/nbnxm/pairlist.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/pairlist_simd_kernel.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/pairlist_imask.h @ ee69e670

//! The list of pairs of clusters inside a radius (`nbnxm_make_pairlist_part`).
//!
//! Tolerance class **T0**: the list has the entries of upstream in their order, for lists of
//! the CPU with j-clusters of 4 or 8 atoms, one domain and one thread.
//!
//! Every pair of atoms inside the radius is in the list once, with the shift of the periodic
//! image. The list has pairs outside of it too, because clusters come as a whole; this buffer
//! lets a list live longer than its radius says (`calcVerletBufferSize`). Excluded pairs are
//! marked, not left out.
//!
//! # Differences from upstream
//!
//! * Upstream adds the squares of distances with vector instructions, which fuse a product
//!   with a sum on many processors. A pair of clusters whose distance is the radius to the
//!   last bit can be in one list and not in the other.
//! * Upstream makes as many lists as there are threads. [`cluster_pair_lists`] cuts the list
//!   into parts whose number depends on the number of clusters only.
//! * Open: pairs of perturbed atoms (`make_fep_list`), and lists for GPUs.

use std::ops::Range;

use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, PbcType, max_cutoff2, xyz_to_shift_index};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_parallel::Team;
use gmx_topology::ListOfLists;

use crate::grid::{BoundingBox, ClusterGrid, FILLER, GridDimensions, I_CLUSTER};
use crate::kernel_ref::{IEntry, INTERACTION_MASK_ALL, JEntry};

/// A list of pairs of clusters (`NbnxmPairlistCpu`): i-clusters of 4 atoms with j-clusters
/// of 4 or 8.
///
/// With j-clusters of `n` atoms, bit `i * n + j` of [`JEntry::interacts`] is that of atoms `i` and `j`. The pair of a
/// cluster with itself comes first in its entry, and pairs with excluded atoms before those
/// without.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClusterPairList {
    /// Atoms of a j-cluster and places for atoms in the grid of the search.
    of: (usize, usize),
    i: Vec<IEntry>,
    j: Vec<JEntry>,
    /// Which blocks of [`BLOCK`] places have atoms of the list.
    touched: Vec<bool>,
}

/// Places for atoms that are looked at as one when forces of several lists are added up.
pub(crate) const BLOCK: usize = 64;

impl ClusterPairList {
    /// The i-clusters.
    #[must_use]
    pub fn i(&self) -> &[IEntry] {
        &self.i
    }

    /// The j-clusters.
    #[must_use]
    pub fn j(&self) -> &[JEntry] {
        &self.j
    }

    /// Fills the list with those pairs of another one that `in_range` finds for each of its
    /// i-clusters. An i-cluster without any is left out.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn refill(
        &mut self,
        outer: &Self,
        mut in_range: impl FnMut(&IEntry, &mut Selection<'_>),
    ) {
        self.of = outer.of;
        self.i.clear();
        // Without a branch each pair is written, and stays if it is in range.
        self.j.resize(outer.j.len(), JEntry::default());
        let mut count = 0;
        for i in &outer.i {
            let from = &outer.j[i.j_start as usize..i.j_end as usize];
            let mut selection = Selection { from, to: &mut self.j[count..], count: 0 };
            in_range(i, &mut selection);
            let selected = selection.count;
            if selected > 0 {
                let (start, end) = (count as u32, (count + selected) as u32);
                self.i.push(IEntry { j_start: start, j_end: end, ..*i });
                count += selected;
            }
        }
        self.j.truncate(count);
        self.note_blocks();
    }

    fn note_blocks(&mut self) {
        let (size, places) = self.of;
        self.touched.clear();
        self.touched.resize(places.div_ceil(BLOCK), false);
        for i in &self.i {
            self.touched[i.cluster as usize * I_CLUSTER / BLOCK] = true;
        }
        for j in &self.j {
            self.touched[j.cluster as usize * size / BLOCK] = true;
        }
    }

    pub(crate) fn touched(&self) -> &[bool] {
        &self.touched
    }

    /// Whether the clusters are those of a grid of this size.
    pub(crate) fn is_of(&self, grid: &ClusterGrid) -> bool {
        self.of == (grid.j_cluster, grid.atom.len())
    }
}

/// The j-clusters of an i-cluster to choose from.
pub(crate) struct Selection<'a> {
    from: &'a [JEntry],
    to: &'a mut [JEntry],
    count: usize,
}

impl Selection<'_> {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn in_range(&mut self, keep: impl Fn(usize) -> bool) {
        for j in self.from {
            self.to[self.count] = *j;
            self.count += usize::from(keep(j.cluster as usize));
        }
    }
}

/// The interactions of a cluster with itself or a j-cluster it is part of, without those that
/// are counted for the other atom (`getImask`).
#[inline]
pub(crate) fn diagonal_mask(ci: usize, cj: usize, j_size: usize) -> u32 {
    let ratio = j_size / I_CLUSTER;
    let Some(half) = ci.checked_sub(cj * ratio).filter(|&half| half < ratio) else {
        return INTERACTION_MASK_ALL;
    };
    let mut mask = 0;
    for i in 0..I_CLUSTER {
        for j in half * I_CLUSTER + i + 1..j_size {
            mask |= 1 << (i * j_size + j);
        }
    }
    mask
}

fn square(v: f32) -> f32 {
    v * v
}

/// The columns along one dimension that may have atoms in range of a box from `b0` to `b1`
/// whose squared distance along the others is `d2` (`get_cell_range`).
fn cell_range(
    grid: &GridDimensions,
    dim: usize,
    [b0, b1]: [f32; 2],
    d2: f32,
    radius2: f32,
) -> (i32, i32) {
    let last = grid.num_cells[dim] as i32 - 1;
    let cell = |b: f32| ((b - grid.lower[dim]) * grid.inv_cell_size[dim]) as i32;
    // The box can be below the grid, and so can the cell.
    let lower = |cell: i32| grid.lower[dim] + cell as f32 * grid.cell_size[dim];
    let mut from = cell(b0).max(0);
    while from > 0 && d2 + square(b0 - lower(from)) < radius2 {
        from -= 1;
    }
    let mut to = cell(b1).min(last);
    while to < last && d2 + square(lower(to + 1) - b1) < radius2 {
        to += 1;
    }
    (from, to)
}

/// An i-cluster at the place of a periodic image.
struct Image {
    cluster: usize,
    b: BoundingBox,
    x: [[f32; I_CLUSTER]; 3],
}

/// The search for the pairs of one i-cluster.
struct Search<'a> {
    grid: &'a ClusterGrid,
    list: &'a mut ClusterPairList,
    radius2: f32,
    /// Boxes closer than this are taken without a look at the atoms.
    box_only2: f32,
}

impl Search<'_> {
    fn is_close(&self, image: &Image, cj: usize) -> bool {
        let d2 = image.b.distance2(&self.grid.j_boxes()[cj]);
        if d2 < self.box_only2 {
            return true;
        }
        d2 < self.radius2 && {
            let n = self.grid.j_cluster;
            let x = &self.grid.x()[cj * 3 * n..(cj + 1) * 3 * n];
            let ((x, y), z) = (x[..2 * n].split_at(n), &x[2 * n..]);
            (0..I_CLUSTER).any(|i| {
                let [xi, yi, zi] = [image.x[0][i], image.x[1][i], image.x[2][i]];
                // Without a branch in the loop, so that it can be vector code.
                x.iter().zip(y).zip(z).fold(false, |any, ((x, y), z)| {
                    let d2 = square(xi - x) + square(yi - y) + square(zi - z);
                    any | (d2 < self.radius2)
                })
            })
        }
    }

    /// Adds the j-clusters in range among those of the clusters `first` to `last`
    /// (`makeClusterListSimple`). The range is shortened at both ends only.
    fn add(&mut self, image: &Image, first: usize, last: usize, central: bool) {
        let ratio = self.grid.j_cluster / I_CLUSTER;
        let (first, last) = (first / ratio, last / ratio);
        let Some(first) = (first..=last).find(|&cj| self.is_close(image, cj)) else { return };
        let last = (first + 1..=last).rev().find(|&cj| self.is_close(image, cj)).unwrap_or(first);
        let size = self.grid.j_cluster;
        self.list.j.extend((first..=last).map(|cj| JEntry {
            cluster: cj as u32,
            interacts: if central {
                diagonal_mask(image.cluster, cj, size)
            } else {
                INTERACTION_MASK_ALL
            },
        }));
    }
}

/// Clears the bits of excluded pairs in the j-clusters of an i-cluster
/// (`setExclusionsForIEntry`).
fn set_exclusions(
    entries: &mut [JEntry],
    cluster: usize,
    central: bool,
    grid: &ClusterGrid,
    exclusions: &ListOfLists,
) {
    let (Some(first), Some(last)) = (entries.first(), entries.last()) else { return };
    let (first, last) = (first.cluster, last.cluster);
    let size = grid.j_cluster as u32;
    // So many entries at the start follow each other.
    let direct = entries.iter().zip(first..).take_while(|(e, c)| e.cluster == *c).count() as u32;
    for i in 0..I_CLUSTER {
        let place = cluster * I_CLUSTER + i;
        let atom = grid.atom[place];
        if atom == FILLER {
            continue;
        }
        for &other in exclusions.list(atom as usize) {
            let other_place = grid.place[other as usize];
            if other as u32 == atom || central && other_place as usize <= place {
                continue;
            }
            let cj = other_place / size;
            if cj < first || cj > last {
                continue;
            }
            let index = if cj < first + direct {
                Some((cj - first) as usize)
            } else {
                entries.binary_search_by_key(&cj, |e| e.cluster).ok()
            };
            if let Some(index) = index {
                entries[index].interacts &= !(1 << (i as u32 * size + other_place % size));
            }
        }
    }
}

/// Puts entries with excluded pairs first (`sort_cj_excl`).
fn sort_on_exclusions(entries: &mut [JEntry], work: &mut Vec<JEntry>) {
    let is_full = |e: &JEntry| e.interacts == INTERACTION_MASK_ALL;
    if entries.iter().skip(1).all(is_full) {
        return;
    }
    work.clear();
    work.extend(entries.iter().filter(|e| !is_full(e)));
    work.extend(entries.iter().filter(|e| is_full(e)));
    entries.copy_from_slice(work);
}

/// Clusters whose pairs make one part of a list, and the largest number of parts.
const CLUSTERS_PER_PART: usize = 256;
const MAX_PARTS: usize = 32;

/// Makes the list of [`cluster_pair_list`] in parts, for a team of threads. One after the other
/// the parts are that list. Their number does not depend on the team.
///
/// # Errors
/// As [`cluster_pair_list`].
pub fn cluster_pair_lists(
    grid: &ClusterGrid,
    pbc_type: PbcType,
    b: &Matrix3,
    radius: f32,
    exclusions: &ListOfLists,
    team: &Team,
    lists: &mut Vec<ClusterPairList>,
) -> GmxResult<()> {
    let clusters = grid.i_boxes.len();
    let parts = (clusters / CLUSTERS_PER_PART).clamp(1, MAX_PARTS);
    lists.resize_with(parts, ClusterPairList::default);
    team.try_for_each(lists.iter_mut().enumerate().collect(), |(part, list)| {
        let range = part * clusters / parts..(part + 1) * clusters / parts;
        list_of_part(grid, pbc_type, b, radius, exclusions, range, list)
    })
}

/// Makes the list of pairs of clusters for a radius (nm).
///
/// `exclusions` has for each atom those that it does not interact with. Unlike for the list
/// of atoms, both atoms of a pair must name each other, as topologies of GROMACS do.
///
/// # Errors
/// `InvalidInput` when the radius is not positive or too long for the box, or exclusions do
/// not fit the atoms; `NotImplemented` for screw boundary conditions.
pub fn cluster_pair_list(
    grid: &ClusterGrid,
    pbc_type: PbcType,
    b: &Matrix3,
    radius: f32,
    exclusions: &ListOfLists,
    list: &mut ClusterPairList,
) -> GmxResult<()> {
    list_of_part(grid, pbc_type, b, radius, exclusions, 0..grid.i_boxes.len(), list)
}

/// The pairs of the i-clusters in a range.
fn list_of_part(
    grid: &ClusterGrid,
    pbc_type: PbcType,
    b: &Matrix3,
    radius: f32,
    exclusions: &ListOfLists,
    part: Range<usize>,
    list: &mut ClusterPairList,
) -> GmxResult<()> {
    let bad = |what: &str| Err(GmxError::InvalidInput(format!("search for clusters: {what}")));
    let num_atoms = grid.num_atoms();
    list.of = (grid.j_cluster, grid.atom.len());
    list.i.clear();
    list.j.clear();
    list.touched.clear();
    if radius.is_nan() || radius <= 0.0 {
        return bad("the radius must be positive");
    }
    let num_pbc = match pbc_type {
        PbcType::No => 0,
        PbcType::XY => 2,
        PbcType::Xyz => 3,
        _ => return Err(GmxError::NotImplemented(format!("pair search with {pbc_type:?}"))),
    };
    let radius2 = radius * radius;
    let longest2 = if num_pbc > 0 { max_cutoff2(pbc_type, b) } else { f32::INFINITY };
    if longest2.is_nan() || radius2 >= longest2 {
        return bad("the radius is longer than half the shortest box vector");
    }
    if exclusions.len() != num_atoms {
        return bad("the numbers of atoms and lists of exclusions differ");
    }
    if exclusions.elements.iter().any(|&j| usize::try_from(j).map_or(true, |j| j >= num_atoms)) {
        return bad("an exclusion is out of range");
    }
    if num_atoms == 0 {
        return Ok(());
    }

    let columns = grid.dimensions;
    let [dx, dy] = columns.cell_size;
    let box_only = f64::from(radius) - 0.5 * f64::from((dx * dx + dy * dy).sqrt());
    let box_only = box_only.max(0.0) as f32;
    let mut search = Search { grid, list, radius2, box_only2: box_only * box_only };
    let range: [i32; 3] = std::array::from_fn(|d| match d {
        _ if d >= num_pbc => 0,
        0 if b[0][0] - b[1][0].abs() - b[2][0].abs() < radius => 2,
        _ => 1,
    });
    let mut work = Vec::new();

    let clusters_of = |c: usize| grid.first_cluster[c]..grid.first_cluster[c + 1];
    for column in 0..grid.first_cluster.len() - 1 {
        if clusters_of(column).end <= part.start || clusters_of(column).start >= part.end {
            continue;
        }
        let (ci_x, ci_y) = (column / columns.num_cells[1], column % columns.num_cells[1]);
        let in_column = clusters_of(column).len() as f32;
        for ci in clusters_of(column).filter(|ci| part.contains(ci) && grid.flags[*ci].any()) {
            let own_box = grid.i_boxes[ci];
            for tz in -range[2]..=range[2] {
                let shift_z = tz as f32 * b[2][2];
                let [z0, z1] = grid.z_bounds[ci].map(|z| z + shift_z);
                let d2z = match tz {
                    ..0 => square(z1),
                    0 => 0.0,
                    _ => square(z0 - b[2][2]),
                };
                if d2z >= radius2 {
                    continue;
                }
                let z1_part = (z1 / in_column).max(0.0);
                for ty in -range[1]..=range[1] {
                    let shift_y = ty as f32 * b[1][1] + tz as f32 * b[2][1];
                    let [y0, y1] = [own_box.lower[1] + shift_y, own_box.upper[1] + shift_y];
                    let (cy0, cy1) = cell_range(&columns, 1, [y0, y1], d2z, radius2);
                    if cy0 > cy1 {
                        continue;
                    }
                    let mut d2zy = d2z;
                    if y1 < columns.lower[1] {
                        d2zy += square(columns.lower[1] - y1);
                    } else if y0 > columns.upper[1] {
                        d2zy += square(y0 - columns.upper[1]);
                    }
                    for tx in -range[0]..=range[0] {
                        let shift = xyz_to_shift_index(tx, ty, tz) as usize;
                        // Each pair is found from one of its atoms only.
                        if shift > CENTRAL_SHIFT_INDEX {
                            continue;
                        }
                        let central = shift == CENTRAL_SHIFT_INDEX;
                        let shift_x =
                            tx as f32 * b[0][0] + ty as f32 * b[1][0] + tz as f32 * b[2][0];
                        let [x0, x1] = [own_box.lower[0] + shift_x, own_box.upper[0] + shift_x];
                        let (mut cx0, cx1) = cell_range(&columns, 0, [x0, x1], d2zy, radius2);
                        if cx0 > cx1 {
                            continue;
                        }
                        if central {
                            cx0 = cx0.max(ci_x as i32);
                        }
                        let vector: RVec = [shift_x, shift_y, shift_z];
                        let image = image(grid, ci, vector);
                        let j_start = search.list.j.len();
                        for cx in cx0..=cx1 {
                            let cx = cx as usize;
                            let (lower, upper) =
                                (columns.cell_lower(0, cx), columns.cell_lower(0, cx + 1));
                            let mut d2zx = d2z;
                            if lower > x1 {
                                d2zx += square(lower - x1);
                            } else if upper < x0 {
                                d2zx += square(upper - x0);
                            }
                            let skip_half = central && cx == 0 && cy0 < ci_y as i32;
                            let cy0 = if skip_half { ci_y } else { cy0 as usize };
                            for cy in cy0..=cy1 as usize {
                                let (lower, upper) =
                                    (columns.cell_lower(1, cy), columns.cell_lower(1, cy + 1));
                                let mut d2 = d2zx;
                                if lower > y1 {
                                    d2 += square(lower - y1);
                                } else if upper < y0 {
                                    d2 += square(upper - y0);
                                }
                                let clusters = clusters_of(cx * columns.num_cells[1] + cy);
                                if clusters.is_empty() || d2 >= radius2 {
                                    continue;
                                }
                                let d2xy = d2 - d2z;
                                let z = [z0, z1];
                                let start = z1_part * clusters.len() as f32;
                                let bounds = &grid.z_bounds[clusters.clone()];
                                let Some((first, last)) =
                                    z_range(bounds, z, start as usize, d2xy, radius2)
                                else {
                                    continue;
                                };
                                let mut first = first + clusters.start;
                                let last = last + clusters.start;
                                if central {
                                    first = first.max(ci);
                                }
                                if first <= last {
                                    search.add(&image, first, last, central);
                                }
                            }
                        }
                        let entries = &mut search.list.j[j_start..];
                        if entries.is_empty() {
                            continue;
                        }
                        set_exclusions(entries, ci, central, grid, exclusions);
                        sort_on_exclusions(entries, &mut work);
                        let index = |v: usize| {
                            u32::try_from(v)
                                .map_err(|_| GmxError::Range("too many pairs of clusters".into()))
                        };
                        let flags = grid.flags[ci];
                        let entry = IEntry {
                            cluster: ci as u32,
                            shift: shift as u32,
                            do_lj: flags.do_lj,
                            half_lj: flags.half_lj,
                            do_coulomb: flags.do_coulomb,
                            j_start: index(j_start)?,
                            j_end: index(search.list.j.len())?,
                        };
                        search.list.i.push(entry);
                    }
                }
            }
        }
    }
    list.note_blocks();
    Ok(())
}

fn image(grid: &ClusterGrid, ci: usize, shift: RVec) -> Image {
    let n = grid.j_cluster;
    let place = ci * I_CLUSTER;
    let start = place / n * 3 * n + place % n;
    let x = grid.x();
    let x = std::array::from_fn(|d| std::array::from_fn(|i| x[start + d * n + i] + shift[d]));
    Image { cluster: ci, b: grid.i_boxes[ci].shifted(shift), x }
}

/// The first and last cluster of a column that can be in range of `z0` to `z1`, going down and
/// up from `start`.
fn z_range(
    bounds: &[[f32; 2]],
    [z0, z1]: [f32; 2],
    start: usize,
    d2xy: f32,
    radius2: f32,
) -> Option<(usize, usize)> {
    let middle = start.min(bounds.len() - 1);
    let below =
        bounds[..=middle].iter().rposition(|b| !(b[1] >= z0 || d2xy + square(b[1] - z0) < radius2));
    let above = bounds[middle + 1..]
        .iter()
        .position(|b| !(b[0] <= z1 || d2xy + square(b[0] - z1) < radius2));
    let first = below.map_or(0, |c| c + 1);
    let end = above.map_or(bounds.len(), |c| middle + 1 + c);
    (first < end).then(|| (first, end - 1))
}
