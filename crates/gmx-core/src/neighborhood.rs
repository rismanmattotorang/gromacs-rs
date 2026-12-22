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
// Ported from: src/gromacs/selection/nbsearch.cpp @ ee69e670
//! Pairs of positions within a cut-off, as the tools for analysis and preparation find them.
//!
//! [`Neighborhood`] is `AnalysisNeighborhood` and its search: a grid over the box or, without
//! periodicity, around the positions, and a comparison of all pairs where a grid does not
//! pay. The pairs come in the order of GROMACS, on which the results of some tools depend.
//!
//! Exclusions, lists of indices, searches in the xy plane and among the positions of one set
//! are not ported.
//!
//! # Differences from GROMACS
//! * Positions that are not finite, or a million boxes away, are an error in place of an endless
//!   loop.
//! * Without periodicity, GROMACS reads outside of its grid for positions beyond the last one
//!   (finding F-107). They have no pairs here.

use crate::error::{GmxError, GmxResult};
use crate::math::{IVec, Matrix3, RVec, is_triclinic, norm2, sub};
use crate::pbc::{Pbc, PbcType};

/// A pair of positions within the cut-off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pair {
    /// The position in the set that was searched.
    pub reference: usize,
    /// The square of the distance.
    pub distance2: f32,
}

/// What to do after a pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Next {
    /// Go on.
    Pair,
    /// Leave out the rest of the pairs with this position.
    Position,
    /// Stop.
    End,
}

/// Cells with the positions in them.
#[derive(Debug, Clone)]
struct Grid {
    periodic: [bool; 3],
    is_triclinic: bool,
    origin: RVec,
    cell_size: RVec,
    /// Zero where there is only one cell.
    inv_cell_size: RVec,
    /// Shifts in units of cells across periodic boundaries.
    shift_zx: f32,
    shift_zy: f32,
    shift_yx: f32,
    counts: IVec,
    cells: Vec<Vec<usize>>,
}

/// A set of positions, made ready to look for those near others.
#[derive(Debug, Clone)]
pub struct Neighborhood {
    cutoff: f32,
    cutoff2: f32,
    pbc: Pbc,
    grid: Option<Grid>,
    /// With a grid, in the unit cell.
    positions: Vec<RVec>,
}

fn d(x: f32) -> f64 {
    f64::from(x)
}

/// Numbers of cells for about ten positions in each, or `None` if a grid does not pay
/// (`initGridCells`).
fn cell_counts(
    b: &Matrix3,
    periodic: [bool; 3],
    single: &mut [bool; 3],
    num_positions: usize,
) -> Option<IVec> {
    // The largest number of positions is far below 2^31.
    let num_positions = num_positions as f32;
    let mut target = 0.0f32;
    let mut previous = 4;
    loop {
        let mut volume = 1.0f32;
        let mut dimensions = 3;
        for i in 0..3 {
            if b[i][i] < target {
                single[i] = true;
                if periodic[i] {
                    return None;
                }
            }
            if single[i] {
                dimensions -= 1;
            } else {
                volume *= b[i][i];
            }
        }
        if dimensions == 0 || dimensions == previous {
            break;
        }
        target = (volume * 10.0 / num_positions).powf((1.0 / f64::from(dimensions)) as f32);
        previous = dimensions;
    }
    let mut counts = [1; 3];
    for i in 0..3 {
        if !single[i] {
            counts[i] = ((b[i][i] / target) as i32).max(1);
            if periodic[i] && counts[i] < 3 {
                return None;
            }
        }
    }
    let total = counts.iter().try_fold(1i32, |n, c| n.checked_mul(*c))?;
    (total > 3).then_some(counts)
}

impl Grid {
    /// `initGrid`
    fn new(pbc: &Pbc, positions: &[RVec], cutoff: f32) -> Option<Self> {
        let periodic = match pbc.pbc_type {
            PbcType::No => [false; 3],
            PbcType::XY => [true, true, false],
            PbcType::Xyz => [true; 3],
            _ => return None,
        };
        let (mut low, mut high) = (*positions.first()?, *positions.first()?);
        for x in positions {
            for i in 0..3 {
                if low[i] > x[i] {
                    low[i] = x[i];
                }
                if high[i] < x[i] {
                    high[i] = x[i];
                }
            }
        }
        let size = sub(high, low);
        let mut b = pbc.box_;
        let mut origin = [0.0; 3];
        let mut single = [false; 3];
        for i in 0..3 {
            if !periodic[i] {
                origin[i] = low[i];
                b[i] = [0.0; 3];
                b[i][i] = size[i];
            }
            if b[i][i] <= 0.0 {
                single[i] = true;
                b[i] = [0.0; 3];
                b[i][i] = 1.0;
            }
        }
        let counts = cell_counts(&b, periodic, &mut single, positions.len())?;
        let (mut cell_size, mut inv_cell_size) = ([0.0f32; 3], [0.0f32; 3]);
        for i in 0..3 {
            cell_size[i] = b[i][i] / counts[i] as f32;
            if !single[i] {
                inv_cell_size[i] = (1.0 / d(cell_size[i])) as f32;
                // Two cells must have a single shift.
                if (2.0 * cutoff * inv_cell_size[i]).ceil() >= counts[i] as f32 {
                    return None;
                }
            }
        }
        let is_triclinic = is_triclinic(&pbc.box_);
        let shift =
            |i: usize, j: usize| if is_triclinic { b[i][j] * inv_cell_size[j] } else { 0.0 };
        let num_cells = counts.iter().map(|c| *c as usize).product();
        Some(Self {
            periodic,
            is_triclinic,
            origin,
            cell_size,
            inv_cell_size,
            shift_zx: shift(2, 0),
            shift_zy: shift(2, 1),
            shift_yx: shift(1, 0),
            counts,
            cells: vec![Vec::new(); num_cells],
        })
    }

    /// The place of a position in units of cells, and the position in the unit cell
    /// (`mapPointToGridCell`).
    fn place(&self, b: &Matrix3, x: RVec) -> (RVec, RVec) {
        let mut x = sub(x, self.origin);
        let mut cell = [0.0; 3];
        for i in (0..3).rev() {
            let mut place = x[i] * self.inv_cell_size[i];
            if self.periodic[i] {
                let count = self.counts[i] as f32;
                while place < 0.0 {
                    place += count;
                    (0..3).for_each(|j| x[j] += b[i][j]);
                }
                while place >= count {
                    place -= count;
                    (0..3).for_each(|j| x[j] -= b[i][j]);
                }
            }
            cell[i] = place;
        }
        (cell, x)
    }

    /// `getGridCellIndex`
    fn index(&self, cell: IVec) -> i32 {
        cell[0] + cell[1] * self.counts[0] + cell[2] * self.counts[0] * self.counts[1]
    }

    fn index_of_place(&self, cell: RVec) -> i32 {
        let place = |i: usize| {
            let place = cell[i].floor() as i32;
            if self.periodic[i] { place } else { place.clamp(0, self.counts[i] - 1) }
        };
        self.index([place(0), place(1), place(2)])
    }

    /// How far the sphere reaches along a dimension, for a row or plane of cells
    /// (`computeCutoffExtent`).
    fn extent(&self, center: RVec, cell: IVec, dim: usize, cutoff: f32, cutoff2: f32) -> f32 {
        if dim == 2 {
            return cutoff;
        }
        let mut dist2 = 0.0f32;
        for i in dim + 1..3 {
            let mut dist = cell[i] as f32 - center[i];
            if dist < -1.0 {
                dist += 1.0;
            } else if dist <= 0.0 {
                continue;
            }
            dist2 += dist * dist * self.cell_size[i] * self.cell_size[i];
        }
        if dist2 >= cutoff2 { 0.0 } else { (cutoff2 - dist2).sqrt() }
    }

    /// The first and last cell along a dimension (`initCellRange`).
    fn start_range(&self, center: RVec, walk: &mut Walk, dim: usize, cutoff: f32, cutoff2: f32) {
        let mut shifted = center;
        let cell = &mut walk.cell;
        if self.is_triclinic {
            let mut shift = |along: usize, across: usize, by: f32| {
                if cell[across] < 0 {
                    shifted[along] += by;
                } else if cell[across] >= self.counts[across] {
                    shifted[along] -= by;
                }
            };
            if dim == 0 {
                shift(0, 2, self.shift_zx);
                shift(0, 1, self.shift_yx);
            }
            if dim < 2 {
                shift(1, 2, self.shift_zy);
            }
        }
        let range = self.extent(shifted, *cell, dim, cutoff, cutoff2) * self.inv_cell_size[dim];
        let (mut start, mut end) = (shifted[dim] - range, shifted[dim] + range);
        if !self.periodic[dim] {
            if start < 0.0 {
                start = 0.0;
            }
            let last = (self.counts[dim] - 1) as f32;
            if end > last {
                end = last;
            }
        }
        cell[dim] = start.floor() as i32;
        walk.last[dim] = end.floor() as i32;
    }

    /// `nextCell`
    fn next_cell(&self, center: RVec, walk: &mut Walk, cutoff: f32, cutoff2: f32) -> bool {
        let mut dim = 0;
        'dimension: while dim < 3 {
            walk.cell[dim] += 1;
            if walk.cell[dim] > walk.last[dim] {
                dim += 1;
                continue;
            }
            for i in (0..dim).rev() {
                self.start_range(center, walk, i, cutoff, cutoff2);
                if walk.cell[i] > walk.last[i] {
                    dim = i + 1;
                    continue 'dimension;
                }
            }
            return true;
        }
        false
    }

    /// The positions in a cell that may be across a boundary, and the shift to them
    /// (`shiftCell`).
    fn content(&self, b: &Matrix3, mut cell: IVec) -> (&[usize], RVec) {
        let mut shift = [0.0f32; 3];
        for i in 0..3 {
            if self.periodic[i] {
                while cell[i] < 0 {
                    cell[i] += self.counts[i];
                    (0..3).for_each(|j| shift[j] += b[i][j]);
                }
                while cell[i] >= self.counts[i] {
                    cell[i] -= self.counts[i];
                    (0..3).for_each(|j| shift[j] -= b[i][j]);
                }
            }
        }
        // Beside a grid without periodicity there is nothing.
        let content = usize::try_from(self.index(cell)).ok().and_then(|i| self.cells.get(i));
        (content.map_or(&[], Vec::as_slice), shift)
    }
}

/// The cells around a position.
#[derive(Debug, Default)]
struct Walk {
    cell: IVec,
    last: IVec,
}

fn check(positions: &[RVec], pbc: &Pbc) -> GmxResult<()> {
    const MOST_BOXES: f32 = 1e6;
    let limit = (0..3)
        .filter(|i| *i < 2 || pbc.pbc_type != PbcType::XY)
        .map(|i| if pbc.pbc_type == PbcType::No { f32::MAX } else { pbc.box_[i][i] * MOST_BOXES })
        .fold(f32::MAX, f32::min);
    if positions.iter().flatten().all(|x| x.abs() <= limit) {
        Ok(())
    } else {
        Err(GmxError::InvalidInput("A position is not a number, or far outside of the box".into()))
    }
}

impl Neighborhood {
    /// Makes positions ready for searches; a cut-off that is not positive is an infinite one.
    ///
    /// # Errors
    /// `InvalidInput` for positions that are not finite.
    pub fn new(cutoff: f32, pbc: &Pbc, positions: &[RVec]) -> GmxResult<Self> {
        check(positions, pbc)?;
        let (cutoff, cutoff2) =
            if cutoff <= 0.0 { (f32::MAX, f32::MAX) } else { (cutoff, cutoff * cutoff) };
        let mut grid = if cutoff == f32::MAX { None } else { Grid::new(pbc, positions, cutoff) };
        let mut positions = positions.to_vec();
        if let Some(grid) = &mut grid {
            for (i, x) in positions.iter_mut().enumerate() {
                let place;
                (place, *x) = grid.place(&pbc.box_, *x);
                let cell = usize::try_from(grid.index_of_place(place)).ok();
                let cell = cell.and_then(|c| grid.cells.get_mut(c));
                cell.ok_or_else(|| GmxError::Internal("no such cell".into()))?.push(i);
            }
        }
        Ok(Self { cutoff, cutoff2, pbc: pbc.clone(), grid, positions })
    }

    /// Calls `found` for the pairs of `positions`, one of these after the other, with the
    /// number of the position and the pair.
    ///
    /// # Errors
    /// `InvalidInput` for positions that are not finite.
    pub fn search(
        &self,
        positions: &[RVec],
        mut found: impl FnMut(usize, Pair) -> Next,
    ) -> GmxResult<()> {
        check(positions, &self.pbc)?;
        for (i, x) in positions.iter().enumerate() {
            if self.search_one(*x, |pair| found(i, pair)) == Next::End {
                break;
            }
        }
        Ok(())
    }

    fn search_one(&self, x: RVec, mut found: impl FnMut(Pair) -> Next) -> Next {
        let mut test = |reference: usize, distance2: f32| {
            if distance2 <= self.cutoff2 {
                found(Pair { reference, distance2 })
            } else {
                Next::Pair
            }
        };
        let Some(grid) = &self.grid else {
            for (i, reference) in self.positions.iter().enumerate() {
                let dx = if self.pbc.pbc_type == PbcType::No {
                    sub(*reference, x)
                } else {
                    self.pbc.dx(*reference, x)
                };
                let next = test(i, norm2(dx));
                if next != Next::Pair {
                    return next;
                }
            }
            return Next::Pair;
        };
        let (center, x) = grid.place(&self.pbc.box_, x);
        let mut walk = Walk::default();
        for dim in (0..3).rev() {
            grid.start_range(center, &mut walk, dim, self.cutoff, self.cutoff2);
        }
        loop {
            let (content, shift) = grid.content(&self.pbc.box_, walk.cell);
            for i in content {
                let next = test(*i, norm2(sub(sub(self.positions[*i], x), shift)));
                if next != Next::Pair {
                    return next;
                }
            }
            if !grid.next_cell(center, &mut walk, self.cutoff, self.cutoff2) {
                return Next::Pair;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn pairs(n: &Neighborhood, x: RVec) -> Vec<usize> {
        let mut out = Vec::new();
        n.search(&[x], |_, pair| {
            out.push(pair.reference);
            Next::Pair
        })
        .unwrap();
        out
    }

    #[test]
    fn pairs_across_boundaries_are_found() {
        let b = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]];
        // A grid of points, 0.5 nm apart.
        let point = |i: i32| [i % 10, i / 10 % 10, i / 100].map(|c| c as f32 * 0.5);
        let positions: Vec<RVec> = (0..1000).map(point).collect();
        let pbc = Pbc::new(PbcType::Xyz, &b).unwrap();
        let near = Neighborhood::new(0.6, &pbc, &positions).unwrap();
        assert!(near.grid.is_some());
        let mut found = pairs(&near, [0.0, 0.0, 5.0]);
        found.sort_unstable();
        assert_eq!(found, [0, 1, 9, 10, 90, 100, 900]);

        let none = Pbc::new(PbcType::No, &b).unwrap();
        let open = Neighborhood::new(0.6, &none, &positions).unwrap();
        assert!(open.grid.is_some());
        let mut found = pairs(&open, [0.0; 3]);
        found.sort_unstable();
        assert_eq!(found, [0, 1, 10, 100]);
        for far in [[9.0, 0.0, 0.0], [0.0, 99.0, 0.0], [0.0, 0.0, 7.0], [-9.0, 0.0, 0.0]] {
            assert!(pairs(&open, far).is_empty(), "{far:?}");
        }
        // Without a cut-off everything is near.
        let all = Neighborhood::new(0.0, &none, &positions).unwrap();
        assert_eq!(pairs(&all, [1e3; 3]).len(), 1000);
    }

    #[test]
    fn a_search_can_end_early() {
        let pbc = Pbc::new(PbcType::No, &[[0.0; 3]; 3]).unwrap();
        let n = Neighborhood::new(1.0, &pbc, &[[0.0; 3], [0.1; 3]]).unwrap();
        for (next, expected) in [(Next::Pair, 4), (Next::Position, 2), (Next::End, 1)] {
            let mut count = 0;
            n.search(&[[0.0; 3]; 2], |_, _| {
                count += 1;
                next
            })
            .unwrap();
            assert_eq!(count, expected);
        }
        for bad in [f32::NAN, f32::INFINITY] {
            assert!(Neighborhood::new(1.0, &pbc, &[[bad; 3]]).is_err());
            assert!(n.search(&[[bad; 3]], |_, _| Next::Pair).is_err());
        }
    }
}
