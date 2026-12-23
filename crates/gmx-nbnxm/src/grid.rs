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
// Ported from: src/gromacs/nbnxm/grid.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/grid.h @ ee69e670
// Ported from: src/gromacs/nbnxm/gridset.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/atomdata.cpp @ ee69e670

//! Clusters of atoms: a grid of columns along z in which atoms are sorted and cut into
//! clusters of four.
//!
//! Tolerance class **T0**: order of the atoms, clusters and bounding boxes are those of
//! upstream for the lists of the CPU with j-clusters of 4 or 8 atoms.
//!
//! # Differences from upstream
//!
//! * One domain, so one grid; no filler atoms and no update groups, which come with domain
//!   decomposition. Clusters of clusters are in [`crate::super_grid`].
//! * Atoms outside of a box that is not periodic in z are in its end columns' first or last
//!   cell when the density is estimated. Upstream counts them in memory that is not theirs;
//!   `grompp` lets no such run through.
//! * Atoms are sorted with the sort of the standard library. The one of upstream gives the
//!   same order, by coordinate and then by index.

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

/// Atoms of an i-cluster.
pub const I_CLUSTER: usize = 4;

/// The index of a place in a cluster without an atom.
pub const FILLER: u32 = u32::MAX;

/// Where places without an atom are (nm): far from all others.
pub(crate) const FAR_AWAY: f32 = -1_000_000.0;

/// The corners of the box around the atoms of a cluster (`BoundingBox`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BoundingBox {
    /// Lower corner.
    pub lower: RVec,
    /// Upper corner.
    pub upper: RVec,
}

impl BoundingBox {
    fn union(&self, other: &Self) -> Self {
        Self {
            lower: std::array::from_fn(|d| self.lower[d].min(other.lower[d])),
            upper: std::array::from_fn(|d| self.upper[d].max(other.upper[d])),
        }
    }

    /// The box moved by a shift vector.
    #[must_use]
    pub fn shifted(&self, shift: RVec) -> Self {
        Self {
            lower: std::array::from_fn(|d| self.lower[d] + shift[d]),
            upper: std::array::from_fn(|d| self.upper[d] + shift[d]),
        }
    }

    /// The squared distance of two boxes, zero when they overlap
    /// (`clusterBoundingBoxDistance2`).
    #[inline]
    #[must_use]
    pub fn distance2(&self, other: &Self) -> f32 {
        let d: RVec = std::array::from_fn(|d| {
            (self.lower[d] - other.upper[d]).max(other.lower[d] - self.upper[d]).max(0.0)
        });
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    }
}

/// What the atoms of an i-cluster interact with (`NBNXM_CI_DO_LJ` and others).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClusterFlags {
    /// Some atom has Lennard-Jones interactions.
    pub do_lj: bool,
    /// Only atoms in the first half of the cluster have them.
    pub half_lj: bool,
    /// Some atom has a charge.
    pub do_coulomb: bool,
}

impl ClusterFlags {
    /// Whether the cluster interacts at all.
    #[must_use]
    pub fn any(self) -> bool {
        self.do_lj || self.do_coulomb
    }
}

/// The columns of the grid (`GridDimensions`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GridDimensions {
    /// Lower corner of the grid (nm).
    pub lower: RVec,
    /// Upper corner (nm).
    pub upper: RVec,
    /// Size of a column along x and y (nm).
    pub cell_size: [f32; 2],
    /// Its inverse.
    pub inv_cell_size: [f32; 2],
    /// Number of columns along x and y.
    pub num_cells: [usize; 2],
}

impl GridDimensions {
    /// Lower corner of a column along x or y.
    #[inline]
    #[must_use]
    pub fn cell_lower(&self, dim: usize, cell: usize) -> f32 {
        self.lower[dim] + cell as f32 * self.cell_size[dim]
    }

    /// `Grid::setDimensions`: the columns, and the number of cells along z for the density. A
    /// column is as wide as `per_side` cubes that hold `cluster` atoms each.
    fn new(
        num_atoms: usize,
        (cluster, per_side): (usize, usize),
        upper: RVec,
        density: &mut f32,
    ) -> (Self, usize) {
        const SMALLEST: f32 = 1e-10;
        let mut out = Self { upper, ..Self::default() };
        for d in 0..3 {
            if out.upper[d] - out.lower[d] < SMALLEST {
                let correction = (out.lower[d].abs() * f32::EPSILON).max(0.5 * SMALLEST);
                out.lower[d] -= correction;
                out.upper[d] += correction;
            }
        }
        let size: RVec = std::array::from_fn(|d| out.upper[d] - out.lower[d]);
        if *density <= 0.0 {
            *density = num_atoms.max(1) as f32 / (size[0] * size[1] * size[2]);
        }
        let mut num = [1; 3];
        if num_atoms > 0 {
            let target = (cluster as f32 / *density).cbrt() * per_side as f32;
            num = size.map(|s| ((s / target) as usize).max(1));
        }
        out.num_cells = [num[0], num[1]];
        for d in 0..2 {
            out.cell_size[d] = size[d] / num[d] as f32;
            out.inv_cell_size[d] = 1.0 / out.cell_size[d];
        }
        (out, num[2])
    }

    /// The columns for these atoms, the density that they are made for, the number of atoms per
    /// column and the column of each atom. Columns are smaller where atoms fill only a part of
    /// the box.
    pub(crate) fn for_atoms(
        x: &[RVec],
        cube: (usize, usize),
        upper: RVec,
    ) -> (Self, f32, Vec<u32>, Vec<u32>) {
        let mut density = 0.0;
        let (mut dimensions, num_z) = Self::new(x.len(), cube, upper, &mut density);
        let mut cells = Vec::with_capacity(x.len());
        let (mut in_cell, effective) = dimensions.count(x, num_z, density, &mut cells);
        if !x.is_empty() && effective > density * 1.5 {
            density = effective;
            (dimensions, _) = Self::new(x.len(), cube, upper, &mut density);
            (in_cell, _) = dimensions.count(x, 1, density, &mut cells);
        }
        (dimensions, density, in_cell, cells)
    }

    /// The column of each atom, the number of atoms per column and the density that atoms
    /// see on average (`Grid::generateAndFill2D`).
    fn count(
        &self,
        x: &[RVec],
        num_z: usize,
        density: f32,
        cells: &mut Vec<u32>,
    ) -> (Vec<u32>, f32) {
        let columns = self.num_cells[0] * self.num_cells[1];
        let inv_z = num_z as f32 / (self.upper[2] - self.lower[2]);
        let mut in_cell = vec![0_u32; columns * num_z];
        cells.clear();
        cells.extend(x.iter().map(|x| {
            let column = |d: usize| {
                let c = ((x[d] - self.lower[d]) * self.inv_cell_size[d]) as usize;
                c.min(self.num_cells[d] - 1)
            };
            let z = (((x[2] - self.lower[2]) * inv_z) as usize).min(num_z - 1);
            let cell = column(0) * self.num_cells[1] + column(1);
            in_cell[cell * num_z + z] += 1;
            cell as u32
        }));
        let squares: u64 = in_cell.iter().map(|&n| u64::from(n) * u64::from(n)).sum();
        let per_column = in_cell.chunks_exact(num_z).map(|c| c.iter().sum()).collect();
        let atoms = x.len() as f32;
        let ratio = squares as f32 * columns as f32 * num_z as f32 / (atoms * atoms);
        (per_column, ratio * density)
    }
}

/// Atoms in clusters (`Grid`, `GridSetData`, and the coordinates of `nbnxm_atomdata_t`).
///
/// A place is `cluster * 4 + i`; j-clusters of 8 atoms are pairs of clusters.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ClusterGrid {
    pub(crate) j_cluster: usize,
    pub(crate) dimensions: GridDimensions,
    /// First cluster of each column, and one past the last of all.
    pub(crate) first_cluster: Vec<usize>,
    /// The atom in each place, or [`FILLER`].
    pub(crate) atom: Vec<u32>,
    /// The place of each atom.
    pub(crate) place: Vec<u32>,
    pub(crate) i_boxes: Vec<BoundingBox>,
    pub(crate) j_boxes: Vec<BoundingBox>,
    /// Lower and upper z of each cluster; empty ones have those of the last one before.
    pub(crate) z_bounds: Vec<[f32; 2]>,
    pub(crate) flags: Vec<ClusterFlags>,
    /// Coordinates in packs, see [`Self::x`].
    x: Vec<f32>,
}

impl ClusterGrid {
    /// Sorts atoms into clusters (`GridSet::putOnGrid`). They must be in the box, which
    /// `put_atoms_in_box` sees to. `has_lj` and `has_charge` say which atoms interact.
    ///
    /// # Errors
    /// `InvalidInput` for j-clusters of other than 4 or 8 atoms, arrays that differ in length,
    /// positions that are not finite, and a box without a volume.
    pub fn new(
        x: &[RVec],
        b: &Matrix3,
        j_cluster: usize,
        has_lj: &[bool],
        has_charge: &[bool],
    ) -> GmxResult<Self> {
        let bad = |what: &str| Err(GmxError::InvalidInput(format!("clusters of atoms: {what}")));
        if j_cluster != 4 && j_cluster != 8 {
            return bad("a j-cluster has 4 or 8 atoms");
        }
        if has_lj.len() != x.len() || has_charge.len() != x.len() {
            return bad("the numbers of positions and atoms differ");
        }
        let upper = upper_corner(x, b)?;
        let cube = (I_CLUSTER.max(j_cluster), 1);
        let (dimensions, _, in_cell, cells) = GridDimensions::for_atoms(x, cube, upper);
        let mut first_cluster = Vec::with_capacity(in_cell.len() + 1);
        first_cluster.push(0);
        let mut num_clusters = 0;
        for &n in &in_cell {
            num_clusters += (n as usize).div_ceil(j_cluster) * (j_cluster / I_CLUSTER);
            first_cluster.push(num_clusters);
        }
        let far = BoundingBox { lower: [FAR_AWAY; 3], upper: [FAR_AWAY; 3] };
        let mut out = Self {
            j_cluster,
            dimensions,
            first_cluster,
            atom: vec![FILLER; num_clusters * I_CLUSTER],
            place: vec![0; x.len()],
            i_boxes: vec![far; num_clusters],
            j_boxes: Vec::new(),
            z_bounds: vec![[0.0; 2]; num_clusters],
            flags: vec![ClusterFlags::default(); num_clusters],
            x: Vec::new(),
        };
        let mut filled = vec![0_usize; in_cell.len()];
        for (i, &cell) in cells.iter().enumerate() {
            let cell = cell as usize;
            out.atom[out.first_cluster[cell] * I_CLUSTER + filled[cell]] = i as u32;
            filled[cell] += 1;
        }
        for (cell, &n) in filled.iter().enumerate() {
            out.fill_column(cell, n, x, has_lj, has_charge);
        }
        for (place, &atom) in out.atom.iter().enumerate() {
            if atom != FILLER {
                out.place[atom as usize] = place as u32;
            }
        }
        if j_cluster == 2 * I_CLUSTER {
            // The number of clusters in a column is even.
            let boxes = out.i_boxes.chunks_exact(2).zip(out.atom.chunks_exact(2 * I_CLUSTER));
            out.j_boxes = boxes
                .map(|(b, a)| if a[I_CLUSTER] == FILLER { b[0] } else { b[0].union(&b[1]) })
                .collect();
        }
        out.x = vec![FAR_AWAY; out.atom.len() * 3];
        out.set_positions(x)?;
        Ok(out)
    }

    /// Sorts one column and cuts it (`Grid::sortCellsCpuGeometry`, `fillBin`).
    fn fill_column(
        &mut self,
        cell: usize,
        num_atoms: usize,
        x: &[RVec],
        has_lj: &[bool],
        has_charge: &[bool],
    ) {
        let clusters = self.first_cluster[cell]..self.first_cluster[cell + 1];
        let start = clusters.start * I_CLUSTER;
        let atoms = &mut self.atom[start..start + num_atoms];
        // Zero has no sign here.
        let z = |a: &u32| x[*a as usize][2] + 0.0;
        atoms.sort_unstable_by(|a, b| z(a).total_cmp(&z(b)).then(a.cmp(b)));
        let mut last = [0.0; 2];
        for (c, atoms) in clusters.clone().zip(atoms.chunks_mut(I_CLUSTER)) {
            self.flags[c] = sort_on_flags(atoms, has_lj, has_charge);
            let b = box_around(atoms, x);
            self.i_boxes[c] = b;
            last = [b.lower[2], b.upper[2]];
            self.z_bounds[c] = last;
        }
        for c in clusters.start + num_atoms.div_ceil(I_CLUSTER)..clusters.end {
            self.z_bounds[c] = last;
        }
    }

    /// Copies the positions of all atoms into the clusters
    /// (`nbnxm_atomdata_copy_x_to_nbat_x`).
    ///
    /// # Errors
    /// `InconsistentInput` for another number of atoms.
    pub fn set_positions(&mut self, x: &[RVec]) -> GmxResult<()> {
        if x.len() != self.place.len() {
            return Err(GmxError::InconsistentInput("clusters: another number of atoms".into()));
        }
        let pack = self.j_cluster;
        for (out, atoms) in self.x.chunks_exact_mut(3 * pack).zip(self.atom.chunks_exact(pack)) {
            for (i, &a) in atoms.iter().enumerate() {
                if let Some(x) = x.get(a as usize) {
                    (0..3).for_each(|d| out[d * pack + i] = x[d]);
                }
            }
        }
        Ok(())
    }

    /// Atoms of a j-cluster, 4 or 8.
    #[must_use]
    pub fn j_cluster_size(&self) -> usize {
        self.j_cluster
    }

    /// Number of atoms.
    #[must_use]
    pub fn num_atoms(&self) -> usize {
        self.place.len()
    }

    /// Positions in packs of the size of a j-cluster: all x, then all y, then all z of it.
    #[must_use]
    pub fn x(&self) -> &[f32] {
        &self.x
    }

    /// The atom in each place, or [`FILLER`]: the order of the atoms in the clusters.
    #[must_use]
    pub fn atoms(&self) -> &[u32] {
        &self.atom
    }

    /// The place of each atom.
    #[must_use]
    pub fn places(&self) -> &[u32] {
        &self.place
    }

    /// The box around the atoms of each i-cluster; that of a cluster without atoms is far
    /// away.
    #[must_use]
    pub fn boxes(&self) -> &[BoundingBox] {
        &self.i_boxes
    }

    /// The box around the atoms of each j-cluster.
    #[must_use]
    pub fn j_boxes(&self) -> &[BoundingBox] {
        if self.j_boxes.is_empty() { &self.i_boxes } else { &self.j_boxes }
    }

    /// What each i-cluster interacts with.
    #[must_use]
    pub fn flags(&self) -> &[ClusterFlags] {
        &self.flags
    }

    /// The columns.
    #[must_use]
    pub fn dimensions(&self) -> &GridDimensions {
        &self.dimensions
    }

    /// A value for every place from one per atom, with `filler` in places without an atom.
    #[must_use]
    pub fn sorted<T: Copy>(&self, of_atoms: &[T], filler: T) -> Vec<T> {
        self.atom.iter().map(|&a| of_atoms.get(a as usize).copied().unwrap_or(filler)).collect()
    }
}

/// The upper corner of the grid for atoms in a box, both of which must be finite.
pub(crate) fn upper_corner(x: &[RVec], b: &Matrix3) -> GmxResult<RVec> {
    let bad = |what: &str| Err(GmxError::InvalidInput(format!("clusters of atoms: {what}")));
    if x.len() >= (u32::MAX / 128) as usize {
        return bad("too many atoms");
    }
    if x.iter().flatten().any(|v| !v.is_finite()) {
        return bad("an atom has no finite position");
    }
    let upper: RVec = std::array::from_fn(|d| b[d][d]);
    if upper.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return bad("the box is not finite or has no volume");
    }
    Ok(upper)
}

/// The box around some atoms, of which there must be one.
pub(crate) fn box_around(atoms: &[u32], x: &[RVec]) -> BoundingBox {
    let point = |a: u32| BoundingBox { lower: x[a as usize], upper: x[a as usize] };
    atoms[1..].iter().fold(point(atoms[0]), |b, &a| b.union(&point(a)))
}

/// Puts atoms with Lennard-Jones interactions first if they fill no more than half of the
/// cluster, and says what the cluster needs (`sort_cluster_on_flag`).
fn sort_on_flags(atoms: &mut [u32], has_lj: &[bool], has_charge: &[bool]) -> ClusterFlags {
    let lj = |a: &u32| has_lj[*a as usize];
    let num_lj = atoms.iter().filter(|a| lj(a)).count();
    let half_lj = num_lj > 0 && 2 * num_lj <= I_CLUSTER;
    if half_lj && atoms.iter().rposition(&lj).is_some_and(|last| 2 * last >= I_CLUSTER) {
        // Stable, as upstream.
        atoms.sort_by_key(|a| !lj(a));
    }
    let do_coulomb = atoms.iter().any(|&a| has_charge[a as usize]);
    ClusterFlags { do_lj: num_lj > 0, half_lj, do_coulomb }
}
