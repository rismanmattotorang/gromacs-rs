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
//! and gathers orders 4 and 5 with fused operations, which round differently.

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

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
    pub fn new(x: &[RVec], cell: &UnitCell, n: [usize; 3], order: usize) -> GmxResult<Self> {
        if !(3..=MAX_ORDER).contains(&order) || n.iter().any(|&n| n == 0 || n > 1 << 24) {
            return Err(invalid(format!("no PME splines of order {order} on {n:?} points")));
        }
        let r = &cell.recip;
        let shift = MAX_CELL_SHIFT as f32;
        let size = order * x.len();
        let mut out = Self {
            order,
            index: Vec::with_capacity(x.len()),
            theta: std::array::from_fn(|_| Vec::with_capacity(size)),
            dtheta: std::array::from_fn(|_| Vec::with_capacity(size)),
        };
        for (i, p) in x.iter().enumerate() {
            let t = [
                n[0] as f32 * (p[0] * r[0][0] + p[1] * r[1][0] + p[2] * r[2][0] + shift),
                n[1] as f32 * (p[1] * r[1][1] + p[2] * r[2][1] + shift),
                n[2] as f32 * (p[2] * r[2][2] + shift),
            ];
            let mut index = [0; 3];
            for d in 0..3 {
                if !(t[d] >= 0.0 && t[d] < (NUM_CELLS * n[d]) as f32) {
                    return Err(GmxError::Range(format!(
                        "atom {i} is more than {MAX_CELL_SHIFT} unit cells away from the box"
                    )));
                }
                let whole = t[d] as usize;
                index[d] = whole % n[d];
                let (theta, dtheta) = bspline(t[d] - whole as f32, order);
                out.theta[d].extend_from_slice(&theta[..order]);
                out.dtheta[d].extend_from_slice(&dtheta[..order]);
            }
            out.index.push(index);
        }
        Ok(out)
    }
}

/// Weights and derivatives at the distance `dr` above a grid point (`CALC_SPLINE`).
fn bspline(dr: f32, order: usize) -> ([f32; MAX_ORDER], [f32; MAX_ORDER]) {
    let mut data = [0.0_f32; MAX_ORDER];
    let mut dtheta = [0.0_f32; MAX_ORDER];
    let raise = |data: &mut [f32; MAX_ORDER], k: usize| {
        let div = (1.0 / (k as f64 - 1.0)) as f32;
        data[k - 1] = div * dr * data[k - 2];
        for l in 1..k - 1 {
            data[k - l - 1] =
                div * ((dr + l as f32) * data[k - l - 2] + ((k - l) as f32 - dr) * data[k - l - 1]);
        }
        data[0] *= div * (1.0 - dr);
    };
    data[1] = dr;
    data[0] = 1.0 - dr;
    for k in 3..order {
        raise(&mut data, k);
    }
    dtheta[0] = -data[0];
    for k in 1..order {
        dtheta[k] = data[k - 1] - data[k];
    }
    raise(&mut data, order);
    (data, dtheta)
}

/// Size of the grid with room for splines beyond the periodic boundary.
fn extended(n: [usize; 3], order: usize) -> [usize; 3] {
    n.map(|n| n + order - 1)
}

/// Spreads coefficients on a periodic grid `[x][y][z]` of `n` points
/// (`spread_coefficients_bsplines_thread`, `wrap_periodic_pmegrid`).
///
/// # Errors
/// `InconsistentInput` when there are not as many coefficients as splines, or a dimension of
/// the grid is smaller than the overlap.
pub fn spread(s: &Splines, coefficient: &[f32], n: [usize; 3]) -> GmxResult<Vec<f32>> {
    check(s, coefficient, n)?;
    let order = s.order;
    let [mx, my, mz] = extended(n, order);
    let mut g = vec![0.0_f32; mx * my * mz];
    for (a, (&q, &[i0, j0, k0])) in coefficient.iter().zip(&s.index).enumerate() {
        if q == 0.0 {
            continue;
        }
        let [tx, ty, tz] = [0, 1, 2].map(|d| &s.theta[d][a * order..][..order]);
        for (ix, &tx) in tx.iter().enumerate() {
            let valx = q * tx;
            for (iy, &ty) in ty.iter().enumerate() {
                let valxy = valx * ty;
                let row = &mut g[((i0 + ix) * my + j0 + iy) * mz + k0..][..order];
                for (g, &tz) in row.iter_mut().zip(tz) {
                    *g += valxy * tz;
                }
            }
        }
    }
    let overlap = order - 1;
    let at = |ix: usize, iy: usize, iz: usize| (ix * my + iy) * mz + iz;
    for ix in 0..mx {
        for iy in 0..my {
            for iz in 0..overlap {
                g[at(ix, iy, iz)] += g[at(ix, iy, n[2] + iz)];
            }
        }
    }
    for ix in 0..mx {
        for iy in 0..overlap {
            for iz in 0..n[2] {
                g[at(ix, iy, iz)] += g[at(ix, n[1] + iy, iz)];
            }
        }
    }
    for ix in 0..overlap {
        for iy in 0..n[1] {
            for iz in 0..n[2] {
                g[at(ix, iy, iz)] += g[at(n[0] + ix, iy, iz)];
            }
        }
    }
    let mut out = Vec::with_capacity(n.iter().product());
    for ix in 0..n[0] {
        for iy in 0..n[1] {
            out.extend_from_slice(&g[at(ix, iy, 0)..][..n[2]]);
        }
    }
    Ok(out)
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
pub fn gather(
    s: &Splines,
    coefficient: &[f32],
    grid: &[f32],
    n: [usize; 3],
    cell: &UnitCell,
    scale: f32,
    f: &mut [RVec],
) -> GmxResult<()> {
    check(s, coefficient, n)?;
    if grid.len() != n.iter().product::<usize>() || f.len() != s.index.len() {
        return Err(GmxError::InconsistentInput("PME grid or forces of another size".to_owned()));
    }
    let order = s.order;
    let [mx, my, mz] = extended(n, order);
    let mut g = Vec::with_capacity(mx * my * mz);
    for ix in 0..mx {
        for iy in 0..my {
            let row = &grid[((ix % n[0]) * n[1] + iy % n[1]) * n[2]..][..n[2]];
            g.extend_from_slice(row);
            g.extend_from_slice(&row[..order - 1]);
        }
    }
    let r = &cell.recip;
    let [nx, ny, nz] = n.map(|n| n as f32);
    for (a, (&q, &[i0, j0, k0])) in coefficient.iter().zip(&s.index).enumerate() {
        let q = scale * q;
        if q == 0.0 {
            continue;
        }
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
        f[a][0] += -q * (v[0] * nx * r[0][0]);
        f[a][1] += -q * (v[0] * nx * r[1][0] + v[1] * ny * r[1][1]);
        f[a][2] += -q * (v[0] * nx * r[2][0] + v[1] * ny * r[2][1] + v[2] * nz * r[2][2]);
    }
    Ok(())
}
