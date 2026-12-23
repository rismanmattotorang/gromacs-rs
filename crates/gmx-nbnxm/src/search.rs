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

//! The way through a grid of columns from each i-bin to the j-bins that may be in range
//! (the loops of `nbnxm_make_pairlist_part`). A bin is a cluster of 4 atoms in lists for the
//! CPU and one of 64 in those for graphics cards.
//!
//! Tolerance class **T0**: the lists made with it have the entries of upstream in their order.

use std::ops::Range;

use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, PbcType, max_cutoff2, xyz_to_shift_index};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_topology::ListOfLists;

use crate::grid::GridDimensions;

/// The bins of a grid.
pub(crate) struct Bins<'a> {
    pub(crate) columns: GridDimensions,
    /// First bin of each column, and one past the last of all.
    pub(crate) first: &'a [usize],
    /// Lower and upper z of each bin.
    pub(crate) z_bounds: &'a [[f32; 2]],
}

/// What is done with the bins that [`Walk::run`] finds.
pub(crate) trait BinSearch {
    /// Lower and upper end of an i-bin along x and y; `None` when it interacts with nothing.
    fn extent(&self, bin: usize, column: [usize; 2]) -> Option<[[f32; 2]; 2]>;
    /// The search for a periodic image of an i-bin starts.
    fn begin(&mut self, bin: usize, shift: usize, vector: RVec);
    /// These j-bins, `first` to `last` of a column, may be in range.
    fn add(&mut self, first: usize, last: usize);
    /// The search that began last is over.
    fn end(&mut self) -> GmxResult<()>;
}

/// The box and radius of a search.
pub(crate) struct Walk<'a> {
    b: &'a Matrix3,
    radius: f32,
    pub(crate) radius2: f32,
    /// Number of dimensions with periodic images.
    num_pbc: usize,
}

impl<'a> Walk<'a> {
    /// Checks what a search needs.
    ///
    /// # Errors
    /// See [`crate::cluster_list::cluster_pair_list`].
    pub(crate) fn new(
        pbc_type: PbcType,
        b: &'a Matrix3,
        radius: f32,
        num_atoms: usize,
        exclusions: &ListOfLists,
    ) -> GmxResult<Self> {
        let bad = |what: &str| Err(GmxError::InvalidInput(format!("search for clusters: {what}")));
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
        if exclusions.elements.iter().any(|&j| usize::try_from(j).map_or(true, |j| j >= num_atoms))
        {
            return bad("an exclusion is out of range");
        }
        Ok(Self { b, radius, radius2, num_pbc })
    }

    /// The squared distance of the boxes of two clusters up to which they are taken as in range
    /// without a look at the atoms, for columns of clusters of this size
    /// (`boundingbox_only_distance2`).
    pub(crate) fn box_only2(&self, [dx, dy]: [f32; 2]) -> f32 {
        let box_only = f64::from(self.radius) - 0.5 * f64::from((dx * dx + dy * dy).sqrt());
        let box_only = box_only.max(0.0) as f32;
        box_only * box_only
    }

    /// Visits the i-bins of a range.
    pub(crate) fn run<S: BinSearch>(
        &self,
        bins: &Bins<'_>,
        part: Range<usize>,
        search: &mut S,
    ) -> GmxResult<()> {
        let &Self { b, radius, radius2, num_pbc } = self;
        let columns = bins.columns;
        let range: [i32; 3] = std::array::from_fn(|d| match d {
            _ if d >= num_pbc => 0,
            0 if b[0][0] - b[1][0].abs() - b[2][0].abs() < radius => 2,
            _ => 1,
        });
        let bins_of = |c: usize| bins.first[c]..bins.first[c + 1];
        for column in 0..bins.first.len() - 1 {
            if bins_of(column).end <= part.start || bins_of(column).start >= part.end {
                continue;
            }
            let (ci_x, ci_y) = (column / columns.num_cells[1], column % columns.num_cells[1]);
            let in_column = bins_of(column).len() as f32;
            for ci in bins_of(column).filter(|ci| part.contains(ci)) {
                let Some([own_x, own_y]) = search.extent(ci, [ci_x, ci_y]) else { continue };
                for tz in -range[2]..=range[2] {
                    let shift_z = tz as f32 * b[2][2];
                    let [z0, z1] = bins.z_bounds[ci].map(|z| z + shift_z);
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
                        let [y0, y1] = own_y.map(|y| y + shift_y);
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
                            let [x0, x1] = own_x.map(|x| x + shift_x);
                            let (mut cx0, cx1) = cell_range(&columns, 0, [x0, x1], d2zy, radius2);
                            if cx0 > cx1 {
                                continue;
                            }
                            if central {
                                cx0 = cx0.max(ci_x as i32);
                            }
                            search.begin(ci, shift, [shift_x, shift_y, shift_z]);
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
                                    let found = bins_of(cx * columns.num_cells[1] + cy);
                                    if found.is_empty() || d2 >= radius2 {
                                        continue;
                                    }
                                    let d2xy = d2 - d2z;
                                    let z = [z0, z1];
                                    let start = z1_part * found.len() as f32;
                                    let bounds = &bins.z_bounds[found.clone()];
                                    let Some((first, last)) =
                                        z_range(bounds, z, start as usize, d2xy, radius2)
                                    else {
                                        continue;
                                    };
                                    let mut first = first + found.start;
                                    let last = last + found.start;
                                    if central {
                                        first = first.max(ci);
                                    }
                                    if first <= last {
                                        search.add(first, last);
                                    }
                                }
                            }
                            search.end()?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn square(v: f32) -> f32 {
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
