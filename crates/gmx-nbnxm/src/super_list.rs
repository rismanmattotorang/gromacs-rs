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
// Ported from: src/gromacs/nbnxm/pairlist.h @ ee69e670
// Ported from: src/gromacs/nbnxm/nbnxm_geometry.cpp @ ee69e670

//! The list of pairs of clusters for a graphics card (`NbnxmPairlistGpu`): bins of 8 clusters
//! of 8 atoms with groups of 4 clusters.
//!
//! Tolerance class **T0**: the list has the entries of upstream in their order, for clusters
//! of 8 atoms in bins of 8, one domain, and as many parts as upstream has threads.
//!
//! Pairs of clusters are in the list when the boxes around their atoms are in range. The
//! kernel on the card drops those without a pair of atoms in range, which it does faster than
//! the processor. Every pair of atoms inside the radius is in the list once, and excluded
//! pairs are marked.
//!
//! # Differences from upstream
//!
//! * The number of parts is an argument, and does not follow the number of threads. Lists of
//!   upstream differ with the number of its threads, and so do its forces in the last bits.
//! * Upstream leaves the unused clusters at the end of an entry undefined; they are 0 here.
//! * See [`crate::cluster_list`] for squares of distances in vector code.
//! * Open: pairs of perturbed atoms (`make_fep_list`).

use std::f64::consts::PI;

use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, PbcType};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_parallel::Team;
use gmx_topology::ListOfLists;

use crate::grid::{BoundingBox, FILLER};
use crate::search::{BinSearch, Bins, Walk, square};
use crate::super_grid::{BIN, CLUSTER, CLUSTERS_PER_BIN, PER_SIDE, SuperClusterGrid};

/// Clusters of a group, so that a group has a bit for each of its pairs with a bin.
pub const GROUP: usize = 32 / CLUSTERS_PER_BIN;
/// Atoms of half a j-cluster: a card runs the 32 pairs of one with an i-cluster together.
pub const HALF: usize = CLUSTER / 2;

/// A bin and the groups of clusters that it has pairs with (`nbnxm_sci_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct BinEntry {
    /// The bin.
    pub bin: u32,
    /// Index of the shift vector of its atoms.
    pub shift: u32,
    /// First group.
    pub start: u32,
    /// One past the last group.
    pub end: u32,
}

/// What the pairs of a group with one half of its clusters are (`nbnxm_im_ei_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct HalfGroup {
    /// Bit `j * 8 + i` is that of cluster `j` of the group with cluster `i` of the bin.
    pub pairs: u32,
    /// Index of the [`Exclusions`]; those at 0 exclude nothing.
    pub exclusions: u32,
}

/// Four clusters with their pairs (`nbnxm_cj_packed_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Group {
    /// The clusters.
    pub clusters: [u32; GROUP],
    /// Their atoms 0 to 3, and 4 to 7.
    pub halves: [HalfGroup; 2],
}

/// The pairs of atoms that interact (`nbnxm_excl_t`): bit `b` of value `j * 8 + i` is that of
/// atoms `i` and `j` of the pair of clusters `b` in [`HalfGroup::pairs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Exclusions(pub [u32; HALF * CLUSTER]);

impl Default for Exclusions {
    fn default() -> Self {
        Self([u32::MAX; HALF * CLUSTER])
    }
}

/// A list of pairs of clusters for a graphics card.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SuperClusterPairList {
    radius: f32,
    bins: Vec<BinEntry>,
    groups: Vec<Group>,
    exclusions: Vec<Exclusions>,
    num_pairs: usize,
}

impl SuperClusterPairList {
    /// The bins, those with most groups first.
    #[must_use]
    pub fn bins(&self) -> &[BinEntry] {
        &self.bins
    }

    /// The groups of clusters.
    #[must_use]
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// The pairs of atoms that do not interact.
    #[must_use]
    pub fn exclusions(&self) -> &[Exclusions] {
        &self.exclusions
    }

    /// The radius of the list (nm).
    #[must_use]
    pub fn radius(&self) -> f32 {
        self.radius
    }

    /// Number of pairs of clusters.
    #[must_use]
    pub fn num_pairs(&self) -> usize {
        self.num_pairs
    }

    fn clear(&mut self, radius: f32) {
        self.radius = radius;
        self.bins.clear();
        self.groups.clear();
        self.exclusions.clear();
        self.exclusions.push(Exclusions::default());
        self.num_pairs = 0;
    }

    /// The exclusions of half a group, for changes (`get_exclusion_mask`).
    fn exclusions_of(&mut self, group: usize, half: usize) -> &mut Exclusions {
        let half = &mut self.groups[group].halves[half];
        if half.exclusions == 0 {
            half.exclusions = self.exclusions.len() as u32;
            self.exclusions.push(Exclusions::default());
        }
        &mut self.exclusions[half.exclusions as usize]
    }

    /// Adds the entries of another part (`combine_nblists`).
    fn append(&mut self, other: &Self) {
        let (groups, exclusions) = (self.groups.len() as u32, self.exclusions.len() as u32);
        self.bins.extend(other.bins.iter().map(|e| BinEntry {
            start: e.start + groups,
            end: e.end + groups,
            ..*e
        }));
        self.groups.extend(other.groups.iter().map(|g| Group {
            clusters: g.clusters,
            halves: g.halves.map(|h| HalfGroup { exclusions: h.exclusions + exclusions, ..h }),
        }));
        self.exclusions.extend_from_slice(&other.exclusions);
        self.num_pairs += other.num_pairs;
    }

    /// Puts bins with many groups first, which keeps a card busy to the end (`sort_sci`).
    fn sort(&mut self) {
        if self.groups.len() <= self.bins.len() {
            return;
        }
        // Sizes up to twice the average count.
        let most = (2 * self.groups.len() / self.bins.len()) as u32;
        self.bins.sort_by_key(|e| std::cmp::Reverse((e.end - e.start).min(most)));
    }
}

/// How to cut the groups of a bin into several entries, for a card that needs many of them.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Balance {
    /// Pairs of clusters per entry; 0 for no cuts.
    target: i32,
    /// Estimate of all pairs of clusters.
    total: f32,
}

impl Balance {
    /// `get_nsubpair_target`, for one domain.
    fn new(grid: &SuperClusterGrid, radius: f32, min_entries: usize) -> Self {
        const SMALLEST_TARGET: i32 = 36;
        if min_entries == 0 || grid.num_bins() >= min_entries || grid.num_bins() == 0 {
            return Self::default();
        }
        let size = CLUSTER as f32;
        let [lx, ly] = grid.dimensions.cell_size.map(|v| v / PER_SIDE as f32);
        let lz = size / (grid.density * lx * ly);
        // `nbnxm_get_rlist_effective_inc`
        let diagonal = (lx * lx + ly * ly + lz * lz).sqrt();
        let r = radius + 0.6 * square((size - 1.0) / size) * 0.5 * diagonal;

        // A cluster, and what is in range of its faces, edges and corners.
        let mut volume = lx * ly * lz;
        volume += (lx * ly + lx * lz + ly * lz) * r;
        volume = (f64::from(volume)
            + f64::from(2.0 * (lx + ly + lz)) * 0.25 * PI * f64::from(square(r)))
            as f32;
        volume = (f64::from(volume) + 0.5 * 4.0 / 3.0 * PI * f64::from(r * (r * r))) as f32;
        let clusters = grid.clusters_in_bin.iter().sum::<u32>() as f32;
        let total = (clusters * volume * grid.density / size).max(clusters * 14.0);
        let target = (total / min_entries as f32).round_ties_even() as i32;
        Self { target: target.max(SMALLEST_TARGET), total }
    }

    /// The pairs per entry: more at the start of the list, and fewer at its end.
    fn pairs_per_entry(&self, before: usize, (part, parts): (usize, usize)) -> i32 {
        let estimate = (self.total * part as f32) / parts as f32 + before as f32;
        (f64::from(self.target) * (f64::from(self.total) * 1.5 / f64::from(estimate + self.total)))
            as i32
    }
}

/// The part of a search that one list is made for.
struct Search<'a> {
    grid: &'a SuperClusterGrid,
    list: &'a mut SuperClusterPairList,
    exclusions: &'a ListOfLists,
    radius2: f32,
    /// Boxes closer than this are taken without a look at the atoms.
    box_only2: f32,
    balance: Balance,
    part: (usize, usize),
    /// Clusters in groups so far, with those that fill the last group of an entry.
    num_clusters: usize,
    /// The bin at hand with its shift.
    bin: usize,
    central: bool,
    boxes: [BoundingBox; CLUSTERS_PER_BIN],
    x: [RVec; BIN],
}

impl BinSearch for Search<'_> {
    fn extent(&self, _bin: usize, column: [usize; 2]) -> Option<[[f32; 2]; 2]> {
        // Not that of the atoms.
        let of = &self.grid.dimensions;
        Some([0, 1].map(|d| [of.cell_lower(d, column[d]), of.cell_lower(d, column[d] + 1)]))
    }

    fn begin(&mut self, bin: usize, shift: usize, vector: RVec) {
        let groups = self.list.groups.len() as u32;
        self.list.bins.push(BinEntry {
            bin: bin as u32,
            shift: shift as u32,
            start: groups,
            end: groups,
        });
        self.bin = bin;
        self.central = shift == CENTRAL_SHIFT_INDEX;
        let boxes = &self.grid.boxes[bin * CLUSTERS_PER_BIN..];
        self.boxes = std::array::from_fn(|c| boxes[c].shifted(vector));
        let xq = &self.grid.xq()[bin * BIN..];
        self.x = std::array::from_fn(|i| std::array::from_fn(|d| xq[i][d] + vector[d]));
    }

    /// `make_cluster_list_supersub`
    fn add(&mut self, first: usize, last: usize) {
        for bin in first..=last {
            let own = self.central && bin == self.bin;
            for c in 0..self.grid.clusters_in_bin[bin] as usize {
                let others = if own { c + 1 } else { self.grid.clusters_in_bin[self.bin] as usize };
                self.add_cluster(bin * CLUSTERS_PER_BIN + c, others, own.then_some(c));
            }
        }
    }

    /// `closeIEntry`
    fn end(&mut self) -> GmxResult<()> {
        if self.list.groups.len() * BIN > i32::MAX as usize {
            return Err(GmxError::Range("too many pairs of clusters".into()));
        }
        self.set_exclusions();
        let Some(entry) = self.list.bins.last() else { return Ok(()) };
        if entry.start == entry.end {
            self.list.bins.pop();
            return Ok(());
        }
        // The next entry starts with a group of its own.
        self.num_clusters = self.list.groups.len() * GROUP;
        if self.balance.target > 0 {
            self.split();
        }
        Ok(())
    }
}

impl Search<'_> {
    /// Adds a cluster if it is in range of the first `others` clusters of the bin. `own` is its
    /// number in this bin when it is part of it.
    fn add_cluster(&mut self, cluster: usize, others: usize, own: Option<usize>) {
        let (group, in_group) = (self.num_clusters / GROUP, self.num_clusters % GROUP);
        let b = &self.grid.boxes[cluster];
        let mut distance2 = [0.0; CLUSTERS_PER_BIN];
        let mut pairs = 0_u32;
        for i in 0..others {
            distance2[i] = self.boxes[i].distance2(b);
            pairs |= u32::from(distance2[i] < self.radius2) << i;
        }
        if pairs.count_ones() == 1 {
            // A group without a pair of atoms in range would be work for nothing.
            let i = pairs.trailing_zeros() as usize;
            if distance2[i] >= self.box_only2 && !self.is_in_range(i, cluster) {
                return;
            }
        }
        if pairs == 0 {
            return;
        }
        if group == self.list.groups.len() {
            self.list.groups.push(Group::default());
        }
        self.list.groups[group].clusters[in_group] = cluster as u32;
        if let Some(own) = own {
            self.exclude_self(group, 1 << (in_group * CLUSTERS_PER_BIN + own));
        }
        for half in &mut self.list.groups[group].halves {
            half.pairs |= pairs << (in_group * CLUSTERS_PER_BIN);
        }
        self.num_clusters += 1;
        self.list.num_pairs += pairs.count_ones() as usize;
        if let Some(entry) = self.list.bins.last_mut() {
            entry.end = group as u32 + 1;
        }
    }

    /// Whether a pair of atoms is in range (`clusterpairInRange`).
    fn is_in_range(&self, i: usize, cluster: usize) -> bool {
        let of_j = &self.grid.xq()[cluster * CLUSTER..(cluster + 1) * CLUSTER];
        self.x[i * CLUSTER..(i + 1) * CLUSTER].iter().any(|xi| {
            of_j.iter().any(|xj| {
                square(xi[0] - xj[0]) + square(xi[1] - xj[1]) + square(xi[2] - xj[2]) < self.radius2
            })
        })
    }

    /// Takes atoms with themselves and one of the two places of other pairs out of the pair of
    /// a cluster with itself (`setSelfAndNewtonExclusionsGpu`).
    fn exclude_self(&mut self, group: usize, pair: u32) {
        for half in 0..2 {
            let excluded = self.list.exclusions_of(group, half);
            for j in 0..HALF {
                for i in half * HALF + j..CLUSTER {
                    excluded.0[j * CLUSTER + i] &= !pair;
                }
            }
        }
    }

    /// Marks the excluded pairs of the last entry (`setExclusionsForIEntry`).
    fn set_exclusions(&mut self) {
        let Some(entry) = self.list.bins.last() else { return };
        if entry.start == entry.end {
            return;
        }
        let start = entry.start as usize * GROUP;
        let count = self.num_clusters - start;
        let cluster = |list: &SuperClusterPairList, i: usize| {
            list.groups[(start + i) / GROUP].clusters[(start + i) % GROUP]
        };
        let (first, last) = (cluster(self.list, 0), cluster(self.list, count - 1));
        // So many clusters at the start follow each other.
        let direct = (1..count).find(|&i| cluster(self.list, i) != first + i as u32);
        let direct = direct.unwrap_or(count);
        for i in 0..BIN {
            let place = self.bin * BIN + i;
            let atom = self.grid.atom[place];
            if atom == FILLER {
                continue;
            }
            for &other in self.exclusions.list(atom as usize) {
                let other_place = self.grid.place[other as usize] as usize;
                if other as u32 == atom || self.central && other_place <= place {
                    continue;
                }
                let j = (other_place / CLUSTER) as u32;
                if j < first || j > last {
                    continue;
                }
                let index = if ((j - first) as usize) < direct {
                    (j - first) as usize
                } else {
                    // Clusters are in order.
                    let (mut low, mut high) = (direct, count);
                    while low < high {
                        let middle = usize::midpoint(low, high);
                        if cluster(self.list, middle) < j {
                            low = middle + 1;
                        } else {
                            high = middle;
                        }
                    }
                    if low == count || cluster(self.list, low) != j {
                        continue;
                    }
                    low
                };
                let index = start + index;
                let pair = 1 << (index % GROUP * CLUSTERS_PER_BIN + i / CLUSTER);
                if self.list.groups[index / GROUP].halves[0].pairs & pair != 0 {
                    let (i, j) = (i % CLUSTER, other_place % CLUSTER);
                    let excluded = self.list.exclusions_of(index / GROUP, j / HALF);
                    excluded.0[j % HALF * CLUSTER + i] &= !pair;
                }
            }
        }
    }

    /// Cuts the last entry into some with about as many pairs as wanted (`split_sci_entry`).
    fn split(&mut self) {
        let most = self.balance.pairs_per_entry(self.list.num_pairs, self.part);
        let Some(&whole) = self.list.bins.last() else { return };
        let groups = whole.start..whole.end;
        if groups.len() <= 1 || (groups.len() * CLUSTERS_PER_BIN * GROUP) as i64 <= i64::from(most)
        {
            return;
        }
        let bins = &mut self.list.bins;
        let mut current = bins.len() - 1;
        let (mut pairs, mut pairs_before, mut last_of_before, mut in_group) = (0, 0, 0, 0);
        for group in groups {
            let in_previous = in_group;
            in_group = self.list.groups[group as usize].halves[0].pairs.count_ones() as i32;
            // Cut here if this group leads further away from the number wanted.
            if pairs > 0 && most - pairs < pairs + in_group - most {
                bins[current].end = group;
                bins.push(BinEntry { start: group, ..whole });
                current += 1;
                pairs_before = pairs;
                last_of_before = in_previous;
                pairs = 0;
            }
            pairs += in_group;
        }
        bins[current].end = whole.end;
        // The last group of the entry before the last one may be better in the last one.
        if pairs_before - last_of_before >= pairs + last_of_before {
            bins[current - 1].end -= 1;
            bins[current].start -= 1;
        }
    }
}

/// The bins of a part in blocks of consecutive ones (`ThreadedBinIndexer`).
fn blocks(bins: usize, part: usize, parts: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    let mut size = bins.div_ceil(parts);
    if size > 1 && (parts - 1) * size >= bins {
        // Some parts would be empty.
        size -= 1;
    }
    let first = part * size;
    (first..bins).step_by((parts * size).max(1)).map(move |at| at..(at + size).min(bins))
}

/// Makes the list of pairs of clusters for a radius (nm).
///
/// The search is cut into `parts` that a team of threads works on. The list depends on their
/// number, but not on that of the threads. If the grid has fewer bins than `min_entries`, the
/// pairs of a bin are cut into several entries to come near to this number of them.
///
/// `exclusions` has for each atom those that it does not interact with. Both atoms of a pair
/// must name each other, as topologies of GROMACS do.
///
/// # Errors
/// `InvalidInput` without parts, when the radius is not positive or too long for the box, or
/// exclusions do not fit the atoms; `NotImplemented` for screw boundary conditions; `Range` for
/// a list with more groups than indices of 32 bits.
#[allow(clippy::too_many_arguments)]
pub fn super_cluster_pair_list(
    grid: &SuperClusterGrid,
    pbc_type: PbcType,
    b: &Matrix3,
    radius: f32,
    exclusions: &ListOfLists,
    (parts, min_entries): (usize, usize),
    team: &Team,
    list: &mut SuperClusterPairList,
) -> GmxResult<()> {
    list.clear(radius);
    if parts == 0 {
        return Err(GmxError::InvalidInput("a list of pairs in no parts".into()));
    }
    let walk = Walk::new(pbc_type, b, radius, grid.num_atoms(), exclusions)?;
    if grid.num_atoms() == 0 {
        return Ok(());
    }
    let balance = Balance::new(grid, radius, min_entries);
    let bins = Bins { columns: grid.dimensions, first: &grid.first_bin, z_bounds: &grid.z_bounds };
    let make = |part: usize, list: &mut SuperClusterPairList| {
        let mut search = Search {
            grid,
            list,
            exclusions,
            radius2: walk.radius2,
            box_only2: walk.box_only2(grid.dimensions.cell_size.map(|v| v / PER_SIDE as f32)),
            balance,
            part: (part, parts),
            num_clusters: 0,
            bin: 0,
            central: false,
            boxes: [BoundingBox::default(); CLUSTERS_PER_BIN],
            x: [[0.0; 3]; BIN],
        };
        blocks(grid.num_bins(), part, parts)
            .try_for_each(|block| walk.run(&bins, block, &mut search))
    };
    let mut others = vec![SuperClusterPairList::default(); parts - 1];
    let all = std::iter::once(&mut *list).chain(&mut others).enumerate().collect();
    team.try_for_each(all, |(part, list): (usize, &mut SuperClusterPairList)| {
        list.clear(radius);
        make(part, list)
    })?;
    let groups: usize = others.iter().map(|o| o.groups.len()).sum::<usize>() + list.groups.len();
    if groups * BIN > i32::MAX as usize {
        return Err(GmxError::Range("too many pairs of clusters".into()));
    }
    others.iter().for_each(|other| list.append(other));
    list.sort();
    Ok(())
}
