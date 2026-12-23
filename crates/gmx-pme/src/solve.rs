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
// Ported from: src/gromacs/ewald/pme_solve.cpp @ ee69e670

//! The reciprocal-space side of PME: multiplies the transformed grids by the influence
//! function and sums energy and virial (`PmeSolve`).
//!
//! Tolerance class **T1**: upstream's exponential and complementary error function are SIMD
//! approximations in most builds, and the port's `erfc` is its own (F-33). The terms are
//! computed in the precision upstream uses; their sums over the grid are `f64` here and
//! `real` upstream.

use gmx_core::special::erfc;
use gmx_core::units::ONE_4PI_EPS0;
use gmx_core::{GmxError, GmxResult};

use crate::grid::UnitCell;
use gmx_fft::Complex;
use gmx_parallel::Team;
use gmx_simd::real::{MAX_WIDTH, Vector};
use gmx_simd::{Level, Simd, WithSimd};

const PI: f64 = std::f64::consts::PI;

/// Number of grids of Lennard-Jones PME with the Lorentz-Berthelot rule.
pub const NUM_LB_GRIDS: usize = 7;
/// Pascal's triangle over 2⁶, folded: the grids `i` and `6 - i` are used as a pair.
const LB_SCALE_SYMMETRIC: [f32; 4] = [2.0 / 64.0, 12.0 / 64.0, 30.0 / 64.0, 20.0 / 64.0];

/// Energy and virial of the mesh part.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MeshOutput {
    /// Energy (kJ/mol).
    pub energy: f64,
    /// Virial (kJ/mol), -½ Σ x f.
    pub virial: [[f64; 3]; 3],
}

/// Sums over the grid; the virial as xx, xy, xz, yy, yz, zz.
#[derive(Default)]
pub(crate) struct Sums {
    pub(crate) energy: f64,
    pub(crate) virial: [f64; 6],
}

impl Sums {
    /// Adds the energy term of a point and the factor of its outer product.
    fn add(&mut self, m: [f32; 3], energy: f32, factor: f32) {
        self.energy += f64::from(energy);
        let mut k = 0;
        for a in 0..3 {
            for b in a..3 {
                let v = factor * m[a] * m[b];
                self.virial[k] += f64::from(if a == b { v - energy } else { v });
                k += 1;
            }
        }
    }

    pub(crate) fn output(&self) -> MeshOutput {
        let [xx, xy, xz, yy, yz, zz] = self.virial.map(|v| 0.25 * v);
        MeshOutput { energy: 0.5 * self.energy, virial: [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]] }
    }
}

/// One line of the complex grid along x.
struct Row {
    /// First value of the line in the grid.
    start: usize,
    ky: usize,
    kz: usize,
    /// Half for the planes that are their own mirror image.
    corner: f32,
}

/// The number of a wave: those of the upper half are negative.
#[inline(always)]
#[allow(clippy::inline_always)]
fn signed(k: usize, n: usize) -> f32 {
    if k < n.div_ceil(2) { k as f32 } else { k as f32 - n as f32 }
}

/// Points of the reciprocal lattice for a grid.
struct Lattice<'a> {
    n: [usize; 3],
    cell: &'a UnitCell,
}

impl Lattice<'_> {
    fn rows(&self) -> impl Iterator<Item = Row> {
        (0..self.n[1]).flat_map(|ky| self.rows_at(ky))
    }

    fn rows_at(&self, ky: usize) -> impl Iterator<Item = Row> + use<> {
        let [nx, _, nz] = self.n;
        let nzc = nz / 2 + 1;
        (0..nzc).map(move |kz| {
            let corner = if kz == 0 || kz == nz.div_ceil(2) { 0.5 } else { 1.0 };
            Row { start: (ky * nzc + kz) * nx, ky, kz, corner }
        })
    }

    /// The reciprocal vector of a point and its squared length.
    fn vector(&self, kx: usize, row: &Row) -> ([f32; 3], f32) {
        let r = &self.cell.recip;
        let (mx, my) = (signed(kx, self.n[0]), signed(row.ky, self.n[1]));
        let mz = row.kz as f32;
        let m =
            [mx * r[0][0], mx * r[1][0] + my * r[1][1], mx * r[2][0] + my * r[2][1] + mz * r[2][2]];
        (m, m[0] * m[0] + m[1] * m[1] + m[2] * m[2])
    }
}

fn check(
    grids: &[&[Complex]],
    n: [usize; 3],
    moduli: &[Vec<f32>; 3],
    coefficient: f32,
) -> GmxResult<()> {
    let size = n[0] * n[1] * (n[2] / 2 + 1);
    if grids.iter().any(|g| g.len() != size) || (0..3).any(|d| moduli[d].len() != n[d]) {
        return Err(GmxError::InconsistentInput(format!(
            "PME solver: a grid or moduli not made for {n:?} points"
        )));
    }
    if !(coefficient.is_finite() && coefficient > 0.0) {
        return Err(GmxError::InvalidInput(format!("Ewald coefficient {coefficient}")));
    }
    Ok(())
}

/// Solves for the Coulomb potential of charges on the grid (`solveCoulombYZX`). Energy and
/// virial are computed on request.
///
/// # Errors
/// `InconsistentInput` when the grid or the moduli have another size, `InvalidInput` when a
/// coefficient is not positive.
#[allow(clippy::too_many_arguments)]
pub fn solve_coulomb(
    grid: &mut [Complex],
    n: [usize; 3],
    moduli: &[Vec<f32>; 3],
    cell: &UnitCell,
    ewald_coefficient: f32,
    epsilon_r: f32,
    energy: bool,
    team: &Team,
) -> GmxResult<Option<MeshOutput>> {
    check(&[grid], n, moduli, ewald_coefficient)?;
    if !(epsilon_r.is_finite() && epsilon_r > 0.0) {
        return Err(GmxError::InvalidInput(format!("relative permittivity {epsilon_r}")));
    }
    let factor = (PI * PI / f64::from(ewald_coefficient * ewald_coefficient)) as f32;
    let elfac = (ONE_4PI_EPS0 / f64::from(epsilon_r)) as f32;
    let lattice = Lattice { n, cell };
    // All lines of one place in y, with sums of their own.
    let of_plane = |(ky, grid): (usize, &mut [Complex])| {
        Level::widest().run(Plane { grid, ky, lattice: &lattice, moduli, factor, elfac, energy })
    };
    let planes = grid.chunks_exact_mut((n[2] / 2 + 1) * n[0]).enumerate().collect();
    let mut total = Sums::default();
    for sums in team.map(planes, of_plane) {
        total.energy += sums.energy;
        total.virial.iter_mut().zip(sums.virial).for_each(|(a, b)| *a += b);
    }
    Ok(energy.then(|| total.output()))
}

/// The points of one plane of the grid, for [`solve_coulomb`].
struct Plane<'a> {
    grid: &'a mut [Complex],
    ky: usize,
    lattice: &'a Lattice<'a>,
    moduli: &'a [Vec<f32>; 3],
    factor: f32,
    elfac: f32,
    energy: bool,
}

#[allow(clippy::inline_always)]
impl WithSimd for Plane<'_> {
    type Output = Sums;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Sums {
        let Self { grid, ky, lattice, moduli, factor, elfac, energy } = self;
        let c = |v: f32| Vector::new(simd, v);
        let r = &lattice.cell.recip;
        let nx = lattice.n[0];
        let width = Vector::<S>::WIDTH.min(MAX_WIDTH);
        let by = (PI * f64::from(lattice.cell.volume) * f64::from(moduli[1][ky])) as f32;
        let my = signed(ky, lattice.n[1]);
        let mut sums = Sums::default();
        for (row, points) in lattice.rows_at(ky).zip(grid.chunks_exact_mut(nx)) {
            let bz = moduli[2][row.kz];
            let mz = row.kz as f32;
            // No potential from the mean charge.
            let mean = (ky == 0 && row.kz == 0).then(|| points[0]);
            for (group, points) in points.chunks_mut(width).enumerate() {
                let first = group * width;
                let mx = Vector::from_fn(simd, |l| signed(first + l, nx));
                let bx = Vector::from_fn(simd, |l| moduli[0].get(first + l).map_or(1.0, |v| *v));
                let m = [
                    mx * c(r[0][0]),
                    mx * c(r[1][0]) + c(my * r[1][1]),
                    mx * c(r[2][0]) + c(my * r[2][1]) + c(mz * r[2][2]),
                ];
                let m2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
                let denominator = c(1.0) / (m2 * c(bz) * c(by) * bx);
                let eterm = c(elfac) * (c(-factor) * m2).exp() * denominator;
                let eterm = eterm.to_array();
                if energy {
                    let (m, m2) = (m.map(Vector::to_array), m2.to_array());
                    for (l, d) in points.iter().enumerate() {
                        if first + l == 0 && mean.is_some() {
                            continue;
                        }
                        let struct2 = 2.0 * (d.re * d.re + d.im * d.im);
                        let ets2 = row.corner * (eterm[l] * struct2);
                        let vfactor = ((f64::from(factor * m2[l]) + 1.0)
                            * 2.0
                            * f64::from(1.0 / m2[l])) as f32;
                        sums.add([m[0][l], m[1][l], m[2][l]], ets2, ets2 * vfactor);
                    }
                }
                for (p, e) in points.iter_mut().zip(eterm) {
                    p.re *= e;
                    p.im *= e;
                }
            }
            if let Some(mean) = mean {
                points[0] = mean;
            }
        }
        sums
    }
}

/// Solves for the dispersion potential (`solveLJYZX`): of one grid with the geometric
/// combination rule, or of seven with the Lorentz-Berthelot rule.
///
/// # Errors
/// As [`solve_coulomb`]; `InvalidInput` for another number of grids.
pub fn solve_lennard_jones(
    grids: &mut [Vec<Complex>],
    n: [usize; 3],
    moduli: &[Vec<f32>; 3],
    cell: &UnitCell,
    ewald_coefficient: f32,
    energy: bool,
) -> GmxResult<Option<MeshOutput>> {
    let views: Vec<&[Complex]> = grids.iter().map(Vec::as_slice).collect();
    check(&views, n, moduli, ewald_coefficient)?;
    if grids.len() != 1 && grids.len() != NUM_LB_GRIDS {
        return Err(GmxError::InvalidInput(format!("{} grids for Lennard-Jones PME", grids.len())));
    }
    let beta = f64::from(ewald_coefficient);
    let factor = (PI * PI / f64::from(ewald_coefficient * ewald_coefficient)) as f32;
    let lattice = Lattice { n, cell };
    let mut sums = Sums::default();
    for row in lattice.rows() {
        let by = (3.0 * f64::from(cell.volume) * f64::from(moduli[1][row.ky])
            / (PI * PI.sqrt() * beta * beta * beta)) as f32;
        let bz = moduli[2][row.kz];
        for kx in 0..n[0] {
            let at = row.start + kx;
            let (m, m2) = lattice.vector(kx, &row);
            let denominator = 1.0 / (bz * by * moduli[0][kx]);
            let gauss = (-factor * m2).exp();
            let mk = (factor * m2).sqrt();
            let tail = (PI.sqrt() * f64::from(mk) * f64::from(erfc(f64::from(mk)) as f32)) as f32;
            let m2k = f64::from(factor * m2);
            let eterm = -((1.0 - 2.0 * m2k) * f64::from(gauss) + 2.0 * m2k * f64::from(tail));
            let eterm = eterm as f32 * denominator;
            if energy {
                let vterm = (3.0 * f64::from(-gauss + tail)) as f32 * denominator;
                let struct2 = if grids.len() == 1 {
                    let d = grids[0][at];
                    2.0 * (d.re * d.re + d.im * d.im)
                } else {
                    let mut sum = 0.0_f32;
                    for (ig, scale) in LB_SCALE_SYMMETRIC.iter().enumerate() {
                        let (a, b) = (grids[ig][at], grids[NUM_LB_GRIDS - 1 - ig][at]);
                        sum += 2.0 * scale * (a.re * b.re + a.im * b.im);
                    }
                    sum
                };
                let ets2 = row.corner * (eterm * struct2);
                let vterm = 2.0 * factor * (vterm * struct2);
                sums.add(m, ets2, row.corner * vterm);
            }
            for grid in grids.iter_mut() {
                let d = &mut grid[at];
                *d = Complex { re: d.re * eterm, im: d.im * eterm };
            }
        }
    }
    Ok(energy.then(|| sums.output()))
}
