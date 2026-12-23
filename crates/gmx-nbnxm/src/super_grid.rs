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
// Ported from: src/gromacs/nbnxm/atomdata.cpp @ ee69e670

//! Clusters of clusters of atoms, for the list of pairs of a graphics card: the columns of the
//! grid are cut into bins of 2 x 2 x 2 clusters of 8 atoms.
//!
//! Tolerance class **T0**: order of the atoms, clusters and bounding boxes are those of
//! upstream for clusters of 8 atoms in bins of 8.
//!
//! # Differences from upstream
//!
//! * Those of [`crate::grid`].
//! * Bins of 4 clusters and clusters of 4 atoms, which upstream makes for some cards of Intel,
//!   are left out.

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

use crate::grid::{BoundingBox, FAR_AWAY, FILLER, GridDimensions, box_around, upper_corner};

/// Atoms of a cluster.
pub const CLUSTER: usize = 8;
/// Clusters of a bin.
pub const CLUSTERS_PER_BIN: usize = 8;
/// Atoms of a bin.
pub const BIN: usize = CLUSTER * CLUSTERS_PER_BIN;
/// Clusters of a bin along each dimension.
pub(crate) const PER_SIDE: usize = 2;

/// Atoms in clusters of 8 and bins of 8 clusters (`Grid` with the geometry for graphics cards).
///
/// A place is `cluster * 8 + i`, and cluster `c` is in bin `c / 8`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SuperClusterGrid {
    pub(crate) dimensions: GridDimensions,
    /// Atoms per volume that the columns are made for (1/nm^3).
    pub(crate) density: f32,
    /// First bin of each column, and one past the last of all.
    pub(crate) first_bin: Vec<usize>,
    /// The atom in each place, or [`FILLER`].
    pub(crate) atom: Vec<u32>,
    /// The place of each atom.
    pub(crate) place: Vec<u32>,
    /// Clusters with atoms of each bin.
    pub(crate) clusters_in_bin: Vec<u32>,
    pub(crate) boxes: Vec<BoundingBox>,
    /// Lower and upper z of each bin.
    pub(crate) z_bounds: Vec<[f32; 2]>,
    /// Position and charge of each place.
    xq: Vec<[f32; 4]>,
}

impl SuperClusterGrid {
    /// Sorts atoms into clusters (`GridSet::putOnGrid`, `Grid::sortCellsGpuGeometry`). They must
    /// be in the box, which `put_atoms_in_box` sees to.
    ///
    /// # Errors
    /// `InvalidInput` for arrays that differ in length, positions that are not finite, and a box
    /// without a volume.
    pub fn new(x: &[RVec], charges: &[f32], b: &Matrix3) -> GmxResult<Self> {
        if charges.len() != x.len() {
            return Err(GmxError::InvalidInput(
                "clusters of atoms: the numbers of positions and charges differ".into(),
            ));
        }
        let upper = upper_corner(x, b)?;
        let (dimensions, density, in_cell, cells) =
            GridDimensions::for_atoms(x, (CLUSTER, PER_SIDE), upper);

        let mut first_bin = Vec::with_capacity(in_cell.len() + 1);
        first_bin.push(0);
        let mut num_bins = 0;
        for &n in &in_cell {
            num_bins += (n as usize).div_ceil(BIN);
            first_bin.push(num_bins);
        }
        let far = BoundingBox { lower: [FAR_AWAY; 3], upper: [FAR_AWAY; 3] };
        let mut out = Self {
            dimensions,
            density,
            first_bin,
            atom: vec![FILLER; num_bins * BIN],
            place: vec![0; x.len()],
            clusters_in_bin: vec![0; num_bins],
            boxes: vec![far; num_bins * CLUSTERS_PER_BIN],
            z_bounds: vec![[0.0; 2]; num_bins],
            xq: vec![[FAR_AWAY, FAR_AWAY, FAR_AWAY, 0.0]; num_bins * BIN],
        };
        let mut filled = vec![0_usize; in_cell.len()];
        for (i, &cell) in cells.iter().enumerate() {
            let cell = cell as usize;
            out.atom[out.first_bin[cell] * BIN + filled[cell]] = i as u32;
            filled[cell] += 1;
        }
        for (cell, &n) in filled.iter().enumerate() {
            out.fill_column(cell, n, x);
        }
        for (place, &atom) in out.atom.iter().enumerate() {
            if atom != FILLER {
                out.place[atom as usize] = place as u32;
                out.xq[place][3] = charges[atom as usize];
            }
        }
        out.set_positions(x)?;
        Ok(out)
    }

    /// Sorts one column along z, slabs of it along y and rows of these along x, and cuts it.
    fn fill_column(&mut self, cell: usize, num_atoms: usize, x: &[RVec]) {
        let bins = self.first_bin[cell]..self.first_bin[cell + 1];
        let atoms = &mut self.atom[bins.start * BIN..][..num_atoms];
        sort(atoms, x, 2, false);
        for (bin, atoms) in bins.zip(atoms.chunks_mut(BIN)) {
            self.clusters_in_bin[bin] = atoms.len().div_ceil(CLUSTER) as u32;
            let z = |a: u32| x[a as usize][2];
            self.z_bounds[bin] = [z(atoms[0]), z(atoms[atoms.len() - 1])];
            // Every other slab and row is sorted backwards, so that clusters that follow each
            // other are near.
            for (s, slab) in atoms.chunks_mut(CLUSTER * PER_SIDE * PER_SIDE).enumerate() {
                sort(slab, x, 1, s % 2 == 1);
                for (r, row) in slab.chunks_mut(CLUSTER * PER_SIDE).enumerate() {
                    sort(row, x, 0, r % 2 == 1);
                }
            }
            let boxes = &mut self.boxes[bin * CLUSTERS_PER_BIN..];
            for (b, atoms) in boxes.iter_mut().zip(atoms.chunks(CLUSTER)) {
                *b = box_around(atoms, x);
            }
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
        for (out, &a) in self.xq.iter_mut().zip(&self.atom) {
            if let Some(x) = x.get(a as usize) {
                out[..3].copy_from_slice(x);
            }
        }
        Ok(())
    }

    /// Number of atoms.
    #[must_use]
    pub fn num_atoms(&self) -> usize {
        self.place.len()
    }

    /// Number of bins.
    #[must_use]
    pub fn num_bins(&self) -> usize {
        self.z_bounds.len()
    }

    /// Position and charge of each place; one without an atom is far away and has no charge.
    #[must_use]
    pub fn xq(&self) -> &[[f32; 4]] {
        &self.xq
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

    /// The box around the atoms of each cluster; that of a cluster without atoms is far away.
    #[must_use]
    pub fn boxes(&self) -> &[BoundingBox] {
        &self.boxes
    }

    /// The number of clusters with atoms of each bin. They are its first ones.
    #[must_use]
    pub fn clusters_in_bin(&self) -> &[u32] {
        &self.clusters_in_bin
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

/// Sorts atoms by a coordinate and then by index, or in the opposite order (`sort_atoms`).
fn sort(atoms: &mut [u32], x: &[RVec], dim: usize, backwards: bool) {
    // Zero has no sign here.
    let value = |a: &u32| x[*a as usize][dim] + 0.0;
    atoms.sort_unstable_by(|a, b| {
        let order = value(a).total_cmp(&value(b)).then(a.cmp(b));
        if backwards { order.reverse() } else { order }
    });
}
