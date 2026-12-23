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
// Ported from: src/gromacs/ewald/calculate_spline_moduli.cpp @ ee69e670
// Ported from: src/gromacs/ewald/pme_spread.cpp @ ee69e670
// Ported from: src/gromacs/ewald/pme_gather.cpp @ ee69e670
// Ported from: src/gromacs/ewald/pme_grid.cpp @ ee69e670

//! The particle side of PME: B-splines, spreading of coefficients on a grid, and gathering
//! of forces from it.
//!
//! Tolerance class **T0** against the scalar code of GROMACS. With SIMD, GROMACS spreads
//! and gathers orders 4 and 5 with fused operations, which round differently. The port has code
//! of its own for these orders too: spreading gives the same bits as the code for any order, and
//! gathering is **T1**, since the sums are taken in the order of vectors.

use std::sync::{Mutex, PoisonError};

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_parallel::Team;
use gmx_simd::real::{MAX_WIDTH, Real, Vector};
use gmx_simd::{Level, Simd, WithSimd};

/// Highest interpolation order.
pub const MAX_ORDER: usize = 12;
/// Atoms can be this many unit cells below the box in fractional coordinates
/// (`c_pmeMaxUnitcellShift`).
const MAX_CELL_SHIFT: i32 = 2;
/// Unit cells that fractional coordinates can fall in.
const NUM_CELLS: usize = 2 * MAX_CELL_SHIFT as usize + 1;

fn invalid(msg: String) -> GmxError {
    GmxError::InvalidInput(msg)
}

fn check_grid(n: [usize; 3], order: usize) -> GmxResult<()> {
    if !(3..=MAX_ORDER).contains(&order) {
        return Err(invalid(format!("PME order {order} is not between 3 and {MAX_ORDER}")));
    }
    if n.iter().any(|&n| n < 2 * (order - 1)) {
        return Err(invalid(format!(
            "a PME grid of {n:?} points: each dimension needs {} for order {order}",
            2 * (order - 1)
        )));
    }
    Ok(())
}

/// Squared moduli of the Fourier coefficients of the B-spline, per dimension
/// (`make_bspline_moduli`).
///
/// # Errors
/// `InvalidInput` for an order outside 3 to 12 or a grid smaller than `2 (order - 1)`.
pub fn bspline_moduli(n: [usize; 3], order: usize) -> GmxResult<[Vec<f32>; 3]> {
    check_grid(n, order)?;
    let spline_order = order - 1;
    let mut data = vec![0.0_f64; spline_order];
    data[0] = 1.0;
    for k in 2..=spline_order {
        let div = 1.0 / k as f64;
        for m in (1..k).rev() {
            data[m] = div * ((k - m) as f64 * data[m - 1] + (m + 1) as f64 * data[m]);
        }
        data[0] *= div;
    }
    Ok(n.map(|n| dft_moduli(&data, n)))
}

/// `make_dft_mod`.
fn dft_moduli(data: &[f64], n: usize) -> Vec<f32> {
    let mut moduli: Vec<f32> = (0..n)
        .map(|i| {
            let (mut sc, mut ss) = (0.0_f64, 0.0_f64);
            for (j, d) in data.iter().enumerate() {
                let arg = (2.0 * std::f64::consts::PI * i as f64 * (j + 1) as f64) / n as f64;
                sc += d * arg.cos();
                ss += d * arg.sin();
            }
            (sc * sc + ss * ss) as f32
        })
        .collect();
    if data.len().is_multiple_of(2) && n.is_multiple_of(2) {
        // Zero, which would be divided by. The mean of the neighbours is accurate enough,
        // see Essmann et al., J. Chem. Phys. 103, 8577.
        moduli[n / 2] = (f64::from(moduli[n / 2 - 1] + moduli[n / 2 + 1]) * 0.5) as f32;
    }
    moduli
}

/// Highest interpolation order of P3M.
pub const MAX_P3M_ORDER: usize = 8;

/// The same factors for P3M: with them the influence function is the one that is optimal for
/// analytical differentiation (`make_p3m_bspline_moduli`), see Ballenegger et al., J. Chem.
/// Theory Comput. 8, 936 (2012).
///
/// # Errors
/// `InvalidInput` for an order outside 3 to 8 or a grid smaller than `2 (order - 1)`.
pub fn p3m_moduli(n: [usize; 3], order: usize) -> GmxResult<[Vec<f32>; 3]> {
    if order > MAX_P3M_ORDER {
        return Err(invalid("The current P3M code only supports orders up to 8".to_owned()));
    }
    check_grid(n, order)?;
    Ok(n.map(|n| {
        let half = n.div_ceil(2);
        (0..n)
            .map(|i| {
                if i == 0 {
                    return 1.0;
                }
                // The waves of the upper half have negative numbers.
                let wave = if i < half { i as f64 } else { i as f64 - n as f64 };
                let z = std::f64::consts::PI / n as f64 * wave;
                let sine = z.sin();
                let influence = p3m_influence(sine, order);
                (influence * influence * (sine / z).powf(-2.0 * order as f64)) as f32
            })
            .collect()
    }))
}

/// `do_p3m_influence`, for orders from 3 to 8.
fn p3m_influence(z: f64, order: usize) -> f64 {
    let z2 = z * z;
    let z4 = z2 * z2;
    match order {
        3 => 1.0 - z2 + 2.0 * z4 / 15.0,
        4 => 1.0 - 4.0 * z2 / 3.0 + 2.0 * z4 / 5.0 + 4.0 * z2 * z4 / 315.0,
        5 => {
            1.0 - 5.0 * z2 / 3.0 + 7.0 * z4 / 9.0 - 17.0 * z2 * z4 / 189.0 + 2.0 * z4 * z4 / 2835.0
        }
        6 => {
            1.0 - 2.0 * z2 + 19.0 * z4 / 15.0 - 256.0 * z2 * z4 / 945.0
                + 62.0 * z4 * z4 / 4725.0
                + 4.0 * z2 * z4 * z4 / 155_925.0
        }
        7 => {
            1.0 - 7.0 * z2 / 3.0 + 28.0 * z4 / 15.0 - 16.0 * z2 * z4 / 27.0 + 26.0 * z4 * z4 / 405.0
                - 2.0 * z2 * z4 * z4 / 1485.0
                + 4.0 * z4 * z4 * z4 / 6_081_075.0
        }
        _ => {
            1.0 - 8.0 * z2 / 3.0 + 116.0 * z4 / 45.0 - 344.0 * z2 * z4 / 315.0
                + 914.0 * z4 * z4 / 4725.0
                - 248.0 * z4 * z4 * z2 / 22275.0
                + 21844.0 * z4 * z4 * z4 / 212_837_625.0
                - 8.0 * z4 * z4 * z4 * z2 / 638_512_875.0
        }
    }
}

/// The unit cell as PME uses it (`PmeUnitCell`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitCell {
    /// The inverse of the box.
    pub recip: Matrix3,
    /// Volume (nm³).
    pub volume: f32,
}

impl UnitCell {
    /// The cell of a box (`makePmeUnitCell`, `invertBoxMatrix`).
    ///
    /// # Errors
    /// `InvalidInput` when the box is not finite, not lower triangular with a positive
    /// diagonal, or its volume is too small to invert.
    pub fn new(b: &Matrix3) -> GmxResult<Self> {
        let finite = b.iter().flatten().all(|v| v.is_finite());
        let upper = [b[0][1], b[0][2], b[1][2]];
        let volume = b[0][0] * b[1][1] * b[2][2];
        if !finite
            || upper.iter().any(|&v| v != 0.0)
            || (0..3).any(|d| b[d][d] <= 0.0)
            || volume.is_nan()
            || volume <= 100.0 * f32::MIN_POSITIVE
            || volume.is_infinite()
        {
            return Err(invalid(format!("PME cannot use the box {b:?}")));
        }
        let mut r = Matrix3::default();
        for d in 0..3 {
            r[d][d] = 1.0 / b[d][d];
        }
        r[2][0] = (b[1][0] * b[2][1] * r[1][1] - b[2][0]) * r[0][0] * r[2][2];
        r[1][0] = -b[1][0] * r[0][0] * r[1][1];
        r[2][1] = -b[2][1] * r[1][1] * r[2][2];
        Ok(Self { recip: r, volume })
    }
}

/// Grid positions and B-splines of atoms (`calc_interpolation_idx`, `make_bsplines`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Splines {
    /// Number of grid points per dimension that an atom touches.
    pub order: usize,
    /// First grid point of each atom.
    pub index: Vec<[usize; 3]>,
    /// Weights: `order` values for each atom, per dimension.
    pub theta: [Vec<f32>; 3],
    /// Derivatives of the weights.
    pub dtheta: [Vec<f32>; 3],
}

impl Splines {
    /// Splines of all atoms.
    ///
    /// # Errors
    /// * `InvalidInput` for an order outside 3 to 12.
    /// * `Range` for an atom more than two unit cells away from the box, or without a finite
    ///   position. Upstream reads outside its tables then.
    pub fn new(
        x: &[RVec],
        cell: &UnitCell,
        n: [usize; 3],
        order: usize,
        team: &Team,
    ) -> GmxResult<Self> {
        let sizes = (0..x.len()).step_by(ATOMS_AT_A_TIME);
        let sizes = sizes.map(|i| ATOMS_AT_A_TIME.min(x.len() - i)).collect::<Vec<_>>();
        let mut out = Self::room(x.len(), n, order, team)?;
        let mut rest = x;
        let pieces = out.pieces(&sizes).map(|room| {
            let (x, others) = rest.split_at(room.index.len());
            rest = others;
            (x, room)
        });
        let pieces = pieces.collect();
        team.try_for_each(pieces, |(x, room)| room.fill(x, cell, n, order))?;
        Ok(out)
    }

    /// Splines of all atoms in the order of `slabs`.
    ///
    /// # Errors
    /// As [`Splines::new`].
    pub fn of_slabs(
        slabs: &Slabs,
        x: &[RVec],
        cell: &UnitCell,
        n: [usize; 3],
        order: usize,
        team: &Team,
    ) -> GmxResult<Self> {
        let mut out = Self::room(x.len(), n, order, team)?;
        let mut sorted: Vec<RVec> = team.scratch(x.len());
        let sizes: Vec<usize> = slabs.starts.windows(2).map(|w| w[1] - w[0]).collect();
        let mut rest = sorted.as_mut_slice();
        let pieces = out.pieces(&sizes).map(|room| {
            let (own, others) = std::mem::take(&mut rest).split_at_mut(room.index.len());
            rest = others;
            (own, room)
        });
        let failure = Mutex::new(None);
        team.for_each_in_place(pieces.collect(), |(sorted, room): (&mut [RVec], Room)| {
            for (to, &a) in sorted.iter_mut().zip(&slabs.atoms[room.first..]) {
                *to = x[a as usize];
            }
            if let Err(e) = room.fill(sorted, cell, n, order) {
                *failure.lock().unwrap_or_else(PoisonError::into_inner) = Some(e);
            }
        });
        team.recycle(sorted);
        failure.into_inner().unwrap_or_else(PoisonError::into_inner).map_or(Ok(out), Err)
    }

    fn room(atoms: usize, n: [usize; 3], order: usize, team: &Team) -> GmxResult<Self> {
        if !(3..=MAX_ORDER).contains(&order) || n.iter().any(|&n| n == 0 || n > 1 << 24) {
            return Err(invalid(format!("no PME splines of order {order} on {n:?} points")));
        }
        let weights = || std::array::from_fn(|_| team.scratch(order * atoms));
        Ok(Self { order, index: team.scratch(atoms), theta: weights(), dtheta: weights() })
    }

    /// Cuts the arrays into pieces for so many atoms each.
    fn pieces<'a>(&'a mut self, sizes: &'a [usize]) -> impl Iterator<Item = Room<'a>> {
        fn take<'a, T>(rest: &mut &'a mut [T], n: usize) -> &'a mut [T] {
            let (own, others) = std::mem::take(rest).split_at_mut(n);
            *rest = others;
            own
        }
        let order = self.order;
        let mut index = self.index.as_mut_slice();
        let mut theta = self.theta.each_mut().map(Vec::as_mut_slice);
        let mut dtheta = self.dtheta.each_mut().map(Vec::as_mut_slice);
        let mut next = 0;
        sizes.iter().map(move |&size| {
            let first = next;
            next += size;
            Room {
                first,
                index: take(&mut index, size),
                theta: theta.each_mut().map(|t| take(t, order * size)),
                dtheta: dtheta.each_mut().map(|t| take(t, order * size)),
            }
        })
    }

    /// Gives the memory back that [`Splines::new`] took from the team.
    pub fn recycle(self, team: &Team) {
        team.recycle(self.index);
        self.theta.into_iter().chain(self.dtheta).for_each(|v| team.recycle(v));
    }
}

/// Atoms that one thread takes at a time.
const ATOMS_AT_A_TIME: usize = 1024;

/// Room for the splines of some of the atoms.
struct Room<'a> {
    /// Number of the first of them.
    first: usize,
    index: &'a mut [[usize; 3]],
    theta: [&'a mut [f32]; 3],
    dtheta: [&'a mut [f32]; 3],
}

impl Room<'_> {
    fn fill(self, x: &[RVec], cell: &UnitCell, n: [usize; 3], order: usize) -> GmxResult<()> {
        let level = Level::widest();
        match order {
            4 => level.run(Fill::<4> { x, room: self, cell, n, order }),
            5 => level.run(Fill::<5> { x, room: self, cell, n, order }),
            _ => level.run(Fill::<0> { x, room: self, cell, n, order }),
        }
    }
}

/// The error for an atom.
fn too_far(atom: usize) -> GmxError {
    GmxError::Range(format!(
        "atom {atom} is more than {MAX_CELL_SHIFT} unit cells away from the box"
    ))
}

/// Coordinates of an atom in grid points, moved so that none is negative.
#[inline(always)]
#[allow(clippy::inline_always)]
fn grid_coordinates(p: &RVec, cell: &UnitCell, n: [usize; 3]) -> [f32; 3] {
    let (r, shift) = (&cell.recip, MAX_CELL_SHIFT as f32);
    [
        n[0] as f32 * (p[0] * r[0][0] + p[1] * r[1][0] + p[2] * r[2][0] + shift),
        n[1] as f32 * (p[1] * r[1][1] + p[2] * r[2][1] + shift),
        n[2] as f32 * (p[2] * r[2][2] + shift),
    ]
}

/// The coordinates of atoms in grid points with their charges, for a card.
///
/// # Errors
/// `Range` for an atom more than two unit cells away from the box, or without a finite
/// position.
pub(crate) fn coordinates(
    x: &[RVec],
    charge: &[f32],
    cell: &UnitCell,
    n: [usize; 3],
) -> GmxResult<Vec<[f32; 4]>> {
    let ends = n.map(|n| (NUM_CELLS * n) as f32);
    x.iter()
        .zip(charge)
        .enumerate()
        .map(|(atom, (x, &q))| {
            let t = grid_coordinates(x, cell, n);
            if t.iter().zip(ends).all(|(t, end)| *t >= 0.0 && *t < end) {
                Ok([t[0], t[1], t[2], q])
            } else {
                Err(too_far(atom))
            }
        })
        .collect()
}

/// Atoms sorted by slabs of the grid in x, in their own order within a slab.
///
/// A slab is as wide as splines reach into the next one, so that threads can work on every
/// other slab at the same time. One thread computes the splines of a slab, spreads its atoms
/// and gathers their forces, which keeps the data in the cache of one processor core.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Slabs {
    /// Numbers of the atoms.
    pub atoms: Vec<u32>,
    /// First atom of each slab, and the number of all atoms.
    pub starts: Vec<usize>,
}

impl Slabs {
    /// Sorts atoms.
    ///
    /// # Errors
    /// As [`Splines::new`].
    pub fn new(
        x: &[RVec],
        cell: &UnitCell,
        n: [usize; 3],
        order: usize,
        team: &Team,
    ) -> GmxResult<Self> {
        if !(3..=MAX_ORDER).contains(&order) || n.iter().any(|&n| n == 0 || n > 1 << 24) {
            return Err(invalid(format!("no PME splines of order {order} on {n:?} points")));
        }
        let (width, num_slabs) = slab_size(n[0], order);
        let ends = n.map(|n| (NUM_CELLS * n) as f32);
        let mut slabs: Vec<u32> = team.scratch(x.len());
        let pieces = x.chunks(ATOMS_AT_A_TIME).zip(slabs.chunks_mut(ATOMS_AT_A_TIME));
        let pieces = pieces.enumerate().collect();
        let counts = team.map(pieces, |(piece, (x, slabs)): (usize, (&[RVec], &mut [u32]))| {
            let mut counts = vec![0_usize; num_slabs];
            for (i, (p, slab)) in x.iter().zip(slabs).enumerate() {
                let t = grid_coordinates(p, cell, n);
                if !(0..3).all(|d| t[d] >= 0.0 && t[d] < ends[d]) {
                    return Err(too_far(piece * ATOMS_AT_A_TIME + i));
                }
                let point = (t[0] as u32 % n[0] as u32) as usize;
                let k = (point / width).min(num_slabs - 1);
                *slab = k as u32;
                counts[k] += 1;
            }
            Ok(counts)
        });
        let mut starts = vec![0_usize; num_slabs + 1];
        for counts in counts {
            starts[1..].iter_mut().zip(counts?).for_each(|(s, c)| *s += c);
        }
        (0..num_slabs).for_each(|k| starts[k + 1] += starts[k]);
        let (mut next, mut atoms) = (starts.clone(), team.scratch::<u32>(x.len()));
        for (a, &k) in slabs.iter().enumerate() {
            let place = &mut next[k as usize];
            atoms[*place] = a as u32;
            *place += 1;
        }
        team.recycle(slabs);
        Ok(Self { atoms, starts })
    }

    /// Gives the memory back to the team.
    pub fn recycle(self, team: &Team) {
        team.recycle(self.atoms);
    }
}

/// Width of a slab in grid points, and the number of slabs.
fn slab_size(nx: usize, order: usize) -> (usize, usize) {
    let width = order - 1;
    (width, (nx / width).max(1))
}

/// Fills the room. `O` is the order if the compiler shall know it, or 0.
struct Fill<'a, const O: usize> {
    x: &'a [RVec],
    room: Room<'a>,
    cell: &'a UnitCell,
    n: [usize; 3],
    order: usize,
}

#[allow(clippy::inline_always)]
impl<const O: usize> WithSimd for Fill<'_, O> {
    type Output = GmxResult<()>;

    /// Several atoms at a time, with the same operations for each as upstream (T0).
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> GmxResult<()> {
        let Self { x, room, cell, n, order } = self;
        let order = if O > 0 { O } else { order };
        let Room { first, index, theta, dtheta } = room;
        let width = Vector::<S>::WIDTH.min(MAX_WIDTH);
        for (group, (x, index)) in x.chunks(width).zip(index.chunks_mut(width)).enumerate() {
            let start = group * width;
            let mut t = [[0.0_f32; MAX_WIDTH]; 3];
            for (l, p) in x.iter().enumerate() {
                let of_atom = grid_coordinates(p, cell, n);
                (0..3).for_each(|d| t[d][l] = of_atom[d]);
            }
            for d in 0..3 {
                let end = (NUM_CELLS * n[d]) as f32;
                if let Some(l) = t[d][..x.len()].iter().position(|t| !(*t >= 0.0 && *t < end)) {
                    return Err(too_far(first + start + l));
                }
                let mut dr = [0.0_f32; MAX_WIDTH];
                for (l, index) in index.iter_mut().enumerate() {
                    let whole = t[d][l] as u32;
                    dr[l] = t[d][l] - whole as f32;
                    // The division of the processor for 32 bits; that for 64 is slower.
                    index[d] = (whole % n[d] as u32) as usize;
                }
                let (of_atoms, derivatives) = bspline::<O, _>(Vector::load(simd, &dr), order);
                let theta = &mut theta[d][start * order..][..x.len() * order];
                let dtheta = &mut dtheta[d][start * order..][..x.len() * order];
                for k in 0..order {
                    let (of_atoms, derivatives) =
                        (of_atoms[k].to_array(), derivatives[k].to_array());
                    for (l, (t, d)) in theta
                        .chunks_exact_mut(order)
                        .zip(dtheta.chunks_exact_mut(order))
                        .enumerate()
                    {
                        t[k] = of_atoms[l % MAX_WIDTH];
                        d[k] = derivatives[l % MAX_WIDTH];
                    }
                }
            }
        }
        Ok(())
    }
}

/// Weights of order `k` from those of the order below.
#[inline(always)]
#[allow(clippy::inline_always)]
fn raise_order<T: Real>(data: &mut [T; MAX_ORDER], dr: T, k: usize) {
    let c = |v: f32| dr.splat(v);
    let div = c((1.0 / (k as f64 - 1.0)) as f32);
    data[k - 1] = div * dr * data[k - 2];
    for l in 1..k - 1 {
        data[k - l - 1] = div
            * ((dr + c(l as f32)) * data[k - l - 2] + (c((k - l) as f32) - dr) * data[k - l - 1]);
    }
    data[0] = data[0] * (div * (c(1.0) - dr));
}

/// Weights and derivatives at the distance `dr` above a grid point (`CALC_SPLINE`).
#[inline(always)]
#[allow(clippy::inline_always)]
fn bspline<const O: usize, T: Real>(dr: T, order: usize) -> ([T; MAX_ORDER], [T; MAX_ORDER]) {
    let order = if O > 0 { O } else { order };
    let c = |v: f32| dr.splat(v);
    let mut data = [c(0.0); MAX_ORDER];
    let mut dtheta = [c(0.0); MAX_ORDER];
    data[1] = dr;
    data[0] = c(1.0) - dr;
    for k in 3..order {
        raise_order(&mut data, dr, k);
    }
    dtheta[0] = -data[0];
    for k in 1..order {
        dtheta[k] = data[k - 1] - data[k];
    }
    raise_order(&mut data, dr, order);
    (data, dtheta)
}

/// Size of the grid with room for splines beyond the periodic boundary.
fn extended(n: [usize; 3], order: usize) -> [usize; 3] {
    n.map(|n| n + order - 1)
}

/// Spreads coefficients on a periodic grid `[x][y][z]` of `n` points
/// (`spread_coefficients_bsplines_thread`, `wrap_periodic_pmegrid`), one atom after the other.
///
/// # Errors
/// `InconsistentInput` when there are not as many coefficients as splines, or a dimension of
/// the grid is smaller than the overlap.
pub fn spread(s: &Splines, coefficient: &[f32], n: [usize; 3]) -> GmxResult<Vec<f32>> {
    check(s, coefficient, n)?;
    let [mx, my, mz] = extended(n, s.order);
    let mut g = vec![0.0_f32; mx * my * mz];
    let atoms = 0..coefficient.len() as u32;
    add_charges_of(s, coefficient, [my, mz], atoms, 0, &mut g);
    Ok(wrap(g, n, s.order, &Team::default()))
}

/// The same for a team of threads, with atoms in the order of slabs: `s` and `coefficient` are
/// in that order.
///
/// First the atoms of all even slabs are spread, then those of the odd ones, so that no two
/// threads write to the same points. The order of the sums is that of slabs and not of atoms:
/// the last bits differ from [`spread`], but not between numbers of threads.
///
/// # Errors
/// As [`spread`]; `InconsistentInput` when the slabs are not those of the splines.
pub fn spread_in_slabs(
    slabs: &Slabs,
    s: &Splines,
    coefficient: &[f32],
    n: [usize; 3],
    team: &Team,
) -> GmxResult<Vec<f32>> {
    check(s, coefficient, n)?;
    let [mx, my, mz] = extended(n, s.order);
    let (width, num_slabs) = slab_size(n[0], s.order);
    if slabs.starts.len() != num_slabs + 1 || slabs.starts[num_slabs] != s.index.len() {
        return Err(GmxError::InconsistentInput("PME slabs of other atoms".to_owned()));
    }
    let mut g: Vec<f32> = team.scratch(mx * my * mz);
    team.for_each_in_place(g.chunks_exact_mut(my * mz).collect(), |plane| plane.fill(0.0));
    for parity in 0..2 {
        let mut rest = g.get_mut(parity * width * my * mz..).unwrap_or_default();
        let mut pieces = Vec::with_capacity(num_slabs / 2 + 1);
        for k in (parity..num_slabs).step_by(2) {
            // The last one has what is left.
            let size = if k + 2 < num_slabs { 2 * width * my * mz } else { rest.len() };
            let (own, others) = rest.split_at_mut(size);
            rest = others;
            pieces.push((k, own));
        }
        team.for_each_in_place(pieces, |(k, g)| {
            let atoms = slabs.starts[k] as u32..slabs.starts[k + 1] as u32;
            add_charges_of(s, coefficient, [my, mz], atoms, k * width, g);
        });
    }
    Ok(wrap(g, n, s.order, team))
}

/// Adds what lies beyond the boundary in z, y and x to the first points, and leaves it out.
fn wrap(mut g: Vec<f32>, n: [usize; 3], order: usize, team: &Team) -> Vec<f32> {
    let [_, my, mz] = extended(n, order);
    let overlap = order - 1;
    let add = |to: &mut [f32], from: &[f32]| to.iter_mut().zip(from).for_each(|(a, b)| *a += b);
    team.for_each_in_place(g.chunks_exact_mut(my * mz).collect(), |plane: &mut [f32]| {
        for row in plane.chunks_exact_mut(mz) {
            let (row, beyond) = row.split_at_mut(n[2]);
            add(&mut row[..overlap], beyond);
        }
        let (plane, beyond) = plane.split_at_mut(n[1] * mz);
        for (to, from) in plane.chunks_exact_mut(mz).zip(beyond.chunks_exact(mz)) {
            add(&mut to[..n[2]], &from[..n[2]]);
        }
    });
    let (planes, beyond) = g.split_at_mut(n[0] * my * mz);
    for (to, from) in planes.chunks_exact_mut(my * mz).zip(beyond.chunks_exact(my * mz)) {
        for (to, from) in to.chunks_exact_mut(mz).zip(from.chunks_exact(mz)).take(n[1]) {
            add(&mut to[..n[2]], &from[..n[2]]);
        }
    }
    let mut out = team.scratch(n.iter().product());
    let pieces = out.chunks_exact_mut(n[1] * n[2]).zip(planes.chunks_exact(my * mz)).collect();
    team.for_each_in_place(pieces, |(to, from): (&mut [f32], &[f32])| {
        for (to, from) in to.chunks_exact_mut(n[2]).zip(from.chunks_exact(mz)) {
            to.copy_from_slice(&from[..n[2]]);
        }
    });
    team.recycle(g);
    out
}

/// Spreads some of the atoms on a grid that starts at the plane `first`.
fn add_charges_of(
    s: &Splines,
    coefficient: &[f32],
    size: [usize; 2],
    atoms: impl Iterator<Item = u32>,
    first: usize,
    g: &mut [f32],
) {
    match s.order {
        4 => add_charges::<4>(s, coefficient, size, atoms, first, g),
        5 => add_charges::<5>(s, coefficient, size, atoms, first, g),
        _ => add_charges_of_any_order(s, coefficient, size, atoms, first, g),
    }
}

/// `do_spline_spread` for an order that the compiler knows, so that it uses vectors; every
/// value is computed as in [`add_charges_of_any_order`].
fn add_charges<const O: usize>(
    s: &Splines,
    coefficient: &[f32],
    [my, mz]: [usize; 2],
    atoms: impl Iterator<Item = u32>,
    first: usize,
    g: &mut [f32],
) {
    let [tx, ty, tz] = [0, 1, 2].map(|d| s.theta[d].as_chunks::<O>().0);
    for a in atoms.map(|a| a as usize) {
        let (q, [i0, j0, k0]) = (coefficient[a], s.index[a]);
        if q == 0.0 {
            continue;
        }
        let (tx, ty, tz) = (&tx[a], &ty[a], &tz[a]);
        for (ix, &tx) in tx.iter().enumerate() {
            let valx = q * tx;
            let plane = &mut g[((i0 - first + ix) * my + j0) * mz + k0..][..(O - 1) * mz + O];
            for (iy, &ty) in ty.iter().enumerate() {
                let valxy = valx * ty;
                let row = &mut plane[iy * mz..][..O];
                for k in 0..O {
                    row[k] += valxy * tz[k];
                }
            }
        }
    }
}

fn add_charges_of_any_order(
    s: &Splines,
    coefficient: &[f32],
    [my, mz]: [usize; 2],
    atoms: impl Iterator<Item = u32>,
    first: usize,
    g: &mut [f32],
) {
    let order = s.order;
    for a in atoms.map(|a| a as usize) {
        let (q, [i0, j0, k0]) = (coefficient[a], s.index[a]);
        if q == 0.0 {
            continue;
        }
        let [tx, ty, tz] = [0, 1, 2].map(|d| &s.theta[d][a * order..][..order]);
        for (ix, &tx) in tx.iter().enumerate() {
            let valx = q * tx;
            for (iy, &ty) in ty.iter().enumerate() {
                let valxy = valx * ty;
                let row = &mut g[((i0 - first + ix) * my + j0 + iy) * mz + k0..][..order];
                for (g, &tz) in row.iter_mut().zip(tz) {
                    *g += valxy * tz;
                }
            }
        }
    }
}

fn check(s: &Splines, coefficient: &[f32], n: [usize; 3]) -> GmxResult<()> {
    let sizes_fit = (0..3).all(|d| {
        s.theta[d].len() == s.order * s.index.len() && s.dtheta[d].len() == s.theta[d].len()
    });
    let inside = s.index.iter().all(|i| (0..3).all(|d| i[d] < n[d]));
    if !(3..=MAX_ORDER).contains(&s.order)
        || !sizes_fit
        || !inside
        || coefficient.len() != s.index.len()
        || n.iter().any(|&n| n < s.order - 1)
    {
        return Err(GmxError::InconsistentInput(format!(
            "{} coefficients for {} splines on {n:?} points",
            coefficient.len(),
            s.index.len()
        )));
    }
    Ok(())
}

/// Adds the forces of a potential on the grid, times `scale`, to `f` (`gather_f_bsplines`,
/// `unwrap_periodic_pmegrid`).
///
/// # Errors
/// `InconsistentInput` when the sizes of the arguments do not fit together.
#[allow(clippy::too_many_arguments)]
pub fn gather(
    s: &Splines,
    coefficient: &[f32],
    grid: &[f32],
    n: [usize; 3],
    cell: &UnitCell,
    scale: f32,
    f: &mut [RVec],
    team: &Team,
) -> GmxResult<()> {
    if f.len() != s.index.len() {
        return Err(GmxError::InconsistentInput("PME forces of another size".to_owned()));
    }
    let mut own: Vec<RVec> = team.scratch(f.len());
    let mut starts: Vec<usize> = (0..f.len()).step_by(ATOMS_AT_A_TIME).collect();
    starts.push(f.len());
    forces(&starts, s, coefficient, grid, n, cell, scale, &mut own, team)?;
    f.iter_mut().zip(&own).for_each(|(f, own)| (0..3).for_each(|d| f[d] += own[d]));
    team.recycle(own);
    Ok(())
}

/// The same with splines and coefficients in the order of slabs, and forces in the order of the
/// atoms.
///
/// # Errors
/// As [`gather`].
#[allow(clippy::too_many_arguments)]
pub fn gather_in_slabs(
    slabs: &Slabs,
    s: &Splines,
    coefficient: &[f32],
    grid: &[f32],
    n: [usize; 3],
    cell: &UnitCell,
    scale: f32,
    f: &mut [RVec],
    team: &Team,
) -> GmxResult<()> {
    if f.len() != s.index.len() || slabs.atoms.len() != f.len() {
        return Err(GmxError::InconsistentInput("PME forces of another size".to_owned()));
    }
    let mut own: Vec<RVec> = team.scratch(f.len());
    forces(&slabs.starts, s, coefficient, grid, n, cell, scale, &mut own, team)?;
    for (own, &a) in own.iter().zip(&slabs.atoms) {
        (0..3).for_each(|d| f[a as usize][d] += own[d]);
    }
    team.recycle(own);
    Ok(())
}

/// Forces of all atoms, in pieces that begin at `starts`.
#[allow(clippy::too_many_arguments)]
fn forces(
    starts: &[usize],
    s: &Splines,
    coefficient: &[f32],
    grid: &[f32],
    n: [usize; 3],
    cell: &UnitCell,
    scale: f32,
    f: &mut [RVec],
    team: &Team,
) -> GmxResult<()> {
    check(s, coefficient, n)?;
    if grid.len() != n.iter().product::<usize>() {
        return Err(GmxError::InconsistentInput("PME grid of another size".to_owned()));
    }
    let mut rest = f;
    let mut pieces = Vec::with_capacity(starts.len());
    for w in starts.windows(2) {
        let (own, others) = std::mem::take(&mut rest).split_at_mut(w[1] - w[0]);
        rest = others;
        pieces.push((w[0], own));
    }
    let order = s.order;
    let [mx, my, mz] = extended(n, order);
    let mut g = team.scratch(mx * my * mz);
    let planes = g.chunks_exact_mut(my * mz).enumerate().collect();
    team.for_each_in_place(planes, |(ix, plane): (usize, &mut [f32])| {
        for (iy, to) in plane.chunks_exact_mut(mz).enumerate() {
            let row = &grid[((ix % n[0]) * n[1] + iy % n[1]) * n[2]..][..n[2]];
            let (to, beyond) = to.split_at_mut(n[2]);
            to.copy_from_slice(row);
            beyond.copy_from_slice(&row[..order - 1]);
        }
    });
    match order {
        4 => add_forces(s, coefficient, n, cell, scale, pieces, team, sums::<4>(s, &g, [my, mz])),
        5 => add_forces(s, coefficient, n, cell, scale, pieces, team, sums::<5>(s, &g, [my, mz])),
        _ => {
            let sums = sums_of_any_order(s, &g, [my, mz]);
            add_forces(s, coefficient, n, cell, scale, pieces, team, sums);
        }
    }
    team.recycle(g);
    Ok(())
}

/// Forces from the slopes of the potential that `sums` gives for an atom.
#[allow(clippy::too_many_arguments)]
fn add_forces(
    s: &Splines,
    coefficient: &[f32],
    n: [usize; 3],
    cell: &UnitCell,
    scale: f32,
    pieces: Vec<(usize, &mut [RVec])>,
    team: &Team,
    sums: impl Fn(usize, [usize; 3]) -> [f32; 3] + Sync + Send,
) {
    let r = &cell.recip;
    let [nx, ny, nz] = n.map(|n| n as f32);
    team.for_each_in_place(pieces, |(first, f): (usize, &mut [RVec])| {
        for (a, f) in (first..).zip(f) {
            *f = [0.0; 3];
            let q = scale * coefficient[a];
            if q == 0.0 {
                continue;
            }
            let v = sums(a, s.index[a]);
            f[0] = -q * (v[0] * nx * r[0][0]);
            f[1] = -q * (v[0] * nx * r[1][0] + v[1] * ny * r[1][1]);
            f[2] = -q * (v[0] * nx * r[2][0] + v[1] * ny * r[2][1] + v[2] * nz * r[2][2]);
        }
    });
}

/// `do_fspline` with vectors, for an order that the compiler knows: the grid points of a row
/// are added up over all rows first, and then with the weights in z. T1, as upstream, which
/// has vector code for these orders.
fn sums<'a, const O: usize>(
    s: &'a Splines,
    g: &'a [f32],
    [my, mz]: [usize; 2],
) -> impl Fn(usize, [usize; 3]) -> [f32; 3] + Sync + Send + 'a {
    let theta = [0, 1, 2].map(|d| s.theta[d].as_chunks::<O>().0);
    let dtheta = [0, 1, 2].map(|d| s.dtheta[d].as_chunks::<O>().0);
    move |a, [i0, j0, k0]| {
        let ([tx, ty, tz], [dx, dy, dz]) = (theta.map(|t| &t[a]), dtheta.map(|t| &t[a]));
        let mut v = [[0.0_f32; O]; 3];
        for ix in 0..O {
            let plane = &g[((i0 + ix) * my + j0) * mz + k0..][..(O - 1) * mz + O];
            for iy in 0..O {
                let row = &plane[iy * mz..][..O];
                let weights = [dx[ix] * ty[iy], tx[ix] * dy[iy], tx[ix] * ty[iy]];
                for (v, w) in v.iter_mut().zip(weights) {
                    for k in 0..O {
                        v[k] += w * row[k];
                    }
                }
            }
        }
        let dot = |a: &[f32; O], b: &[f32; O]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        [dot(&v[0], tz), dot(&v[1], tz), dot(&v[2], dz)]
    }
}

/// `do_fspline` without vectors.
fn sums_of_any_order<'a>(
    s: &'a Splines,
    g: &'a [f32],
    [my, mz]: [usize; 2],
) -> impl Fn(usize, [usize; 3]) -> [f32; 3] + Sync + Send + 'a {
    let order = s.order;
    move |a, [i0, j0, k0]| {
        let [tx, ty, tz] = [0, 1, 2].map(|d| &s.theta[d][a * order..][..order]);
        let [dx, dy, dz] = [0, 1, 2].map(|d| &s.dtheta[d][a * order..][..order]);
        let mut v = [0.0_f32; 3];
        for ix in 0..order {
            for iy in 0..order {
                let row = &g[((i0 + ix) * my + j0 + iy) * mz + k0..][..order];
                let (mut fxy, mut fz) = (0.0_f32, 0.0_f32);
                for iz in 0..order {
                    fxy += tz[iz] * row[iz];
                    fz += dz[iz] * row[iz];
                }
                v[0] += dx[ix] * ty[iy] * fxy;
                v[1] += tx[ix] * dy[iy] * fxy;
                v[2] += tx[ix] * ty[iy] * fz;
            }
        }
        v
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use gmx_testkit::Gen;

    /// The code for orders 4 and 5 spreads to the same bits as that for any order, and gathers
    /// the same but for rounding.
    #[test]
    fn known_orders_are_the_same_as_any_order() {
        let mut g = Gen::new(0x4401);
        let cell = UnitCell::new(&[[2.0, 0.0, 0.0], [0.3, 1.9, 0.0], [-0.4, 0.5, 2.2]]).unwrap();
        for order in [4, 5] {
            let n = [17, 20, 13];
            let x: Vec<RVec> = (0..300).map(|_| g.point(-1.5, 3.5)).collect();
            let q: Vec<f32> =
                (0..300).map(|i| if i % 7 == 0 { 0.0 } else { g.f32(-1.0, 1.0) }).collect();
            let s = Splines::new(&x, &cell, n, order, &Team::default()).unwrap();
            let mut any = s.clone();
            any.theta.iter_mut().chain(&mut any.dtheta).flatten().for_each(|v| *v = 0.0);
            let [theta, dtheta] =
                [&mut any.theta, &mut any.dtheta].map(|t| t.each_mut().map(Vec::as_mut_slice));
            let room = Room { first: 0, index: &mut any.index, theta, dtheta };
            Level::FOUR.run(Fill::<0> { x: &x, room, cell: &cell, n, order }).unwrap();
            assert_eq!(s, any);
            let [mx, my, mz] = extended(n, order);
            let (mut a, mut b) = (vec![0.0; mx * my * mz], vec![0.0; mx * my * mz]);
            if order == 4 {
                add_charges::<4>(&s, &q, [my, mz], 0..q.len() as u32, 0, &mut a);
            } else {
                add_charges::<5>(&s, &q, [my, mz], 0..q.len() as u32, 0, &mut a);
            }
            add_charges_of_any_order(&s, &q, [my, mz], 0..q.len() as u32, 0, &mut b);
            assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));

            let slow = sums_of_any_order(&s, &a, [my, mz]);
            for (i, &index) in s.index.iter().enumerate() {
                let got = if order == 4 {
                    sums::<4>(&s, &a, [my, mz])(i, index)
                } else {
                    sums::<5>(&s, &a, [my, mz])(i, index)
                };
                let want = slow(i, index);
                assert!((0..3).all(|d| (got[d] - want[d]).abs() < 2e-6), "{got:?} {want:?}");
            }
        }
    }

    /// Slabs give the sums of the plain loop but for rounding, and the same bits for any number
    /// of threads, on grids of any width. So do splines and forces.
    #[test]
    fn threads_change_nothing() {
        let mut g = Gen::new(0x4402);
        let cell = UnitCell::new(&[[2.0, 0.0, 0.0], [0.3, 1.9, 0.0], [-0.4, 0.5, 2.2]]).unwrap();
        let teams = [1, 2, 5].map(|n| Team::new(n).unwrap());
        for round in 0..60 {
            let order = 3 + g.below(6) as usize;
            let least = order as u64 - 1;
            let n = std::array::from_fn(|_| (least + g.below(30)) as usize);
            let num = g.pick(&[3_usize, 300, 2500]);
            let x: Vec<RVec> = (0..num).map(|_| g.point(-1.5, 3.5)).collect();
            let q: Vec<f32> = (0..num).map(|_| g.f32(-1.0, 1.0)).collect();
            let s = Splines::new(&x, &cell, n, order, &teams[0]).unwrap();
            let want = spread(&s, &q, n).unwrap();
            let mut gathered = Vec::new();
            let slabs = teams.each_ref().map(|t| {
                let slabs = Slabs::new(&x, &cell, n, order, t).unwrap();
                let sorted: Vec<f32> = slabs.atoms.iter().map(|&a| q[a as usize]).collect();
                let splines = Splines::of_slabs(&slabs, &x, &cell, n, order, t).unwrap();
                for (i, &a) in slabs.atoms.iter().enumerate() {
                    let a = a as usize;
                    assert_eq!(splines.index[i], s.index[a]);
                    for d in 0..3 {
                        let of = |v: &[f32], i: usize| v[i * order..][..order].to_vec();
                        assert_eq!(of(&splines.theta[d], i), of(&s.theta[d], a));
                        assert_eq!(of(&splines.dtheta[d], i), of(&s.dtheta[d], a));
                    }
                }
                let grid = spread_in_slabs(&slabs, &splines, &sorted, n, t).unwrap();
                let mut f = vec![[0.0; 3]; num];
                gather_in_slabs(&slabs, &splines, &sorted, &want, n, &cell, 0.7, &mut f, t)
                    .unwrap();
                gathered.push(f);
                grid
            });
            assert!(slabs[0] == slabs[1] && slabs[0] == slabs[2], "round {round}");
            let largest = want.iter().fold(1.0_f32, |m, v| m.max(v.abs()));
            for (a, b) in slabs[0].iter().zip(&want) {
                assert!((a - b).abs() < 2e-6 * largest, "round {round}: {a} {b}");
            }
            let forces = teams.each_ref().map(|t| {
                assert_eq!(s, Splines::new(&x, &cell, n, order, t).unwrap());
                let mut f = vec![[0.0; 3]; num];
                gather(&s, &q, &want, n, &cell, 0.7, &mut f, t).unwrap();
                f
            });
            assert!(forces.iter().chain(&gathered).all(|f| *f == forces[0]), "round {round}");
        }
    }
}
