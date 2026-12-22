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
// Ported from: src/gromacs/listed_forces/bonded.cpp @ ee69e670

//! The CMAP dihedral energy correction (`cmap_dihs`).

use crate::kernels::{Ctx, Dihedral, bad_params, d, one_minus, u};
use gmx_core::math::{cross, dot};
use gmx_core::units::RAD2DEG;
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_topology::{CmapGrid, IParams};
use std::f64::consts::PI;

/// `cmap_coeff_matrix`: the bicubic interpolation matrix, row `k` × column `idx`.
#[rustfmt::skip]
const CMAP_COEFF_MATRIX: [i8; 256] = [
    1,  0,  -3, 2,  0,  0, 0,  0,  -3, 0,  9,  -6, 2, 0,  -6, 4,  0,  0,  0, 0,  0, 0, 0,  0,
    3,  0,  -9, 6,  -2, 0, 6,  -4, 0,  0,  0,  0,  0, 0,  0,  0,  0,  0,  9, -6, 0, 0, -6, 4,
    0,  0,  3,  -2, 0,  0, 0,  0,  0,  0,  -9, 6,  0, 0,  6,  -4, 0,  0,  0, 0,  1, 0, -3, 2,
    -2, 0,  6,  -4, 1,  0, -3, 2,  0,  0,  0,  0,  0, 0,  0,  0,  -1, 0,  3, -2, 1, 0, -3, 2,
    0,  0,  0,  0,  0,  0, 0,  0,  0,  0,  -3, 2,  0, 0,  3,  -2, 0,  0,  0, 0,  0, 0, 3,  -2,
    0,  0,  -6, 4,  0,  0, 3,  -2, 0,  1,  -2, 1,  0, 0,  0,  0,  0,  -3, 6, -3, 0, 2, -4, 2,
    0,  0,  0,  0,  0,  0, 0,  0,  0,  3,  -6, 3,  0, -2, 4,  -2, 0,  0,  0, 0,  0, 0, 0,  0,
    0,  0,  -3, 3,  0,  0, 2,  -2, 0,  0,  -1, 1,  0, 0,  0,  0,  0,  0,  3, -3, 0, 0, -2, 2,
    0,  0,  0,  0,  0,  1, -2, 1,  0,  -2, 4,  -2, 0, 1,  -2, 1,  0,  0,  0, 0,  0, 0, 0,  0,
    0,  -1, 2,  -1, 0,  1, -2, 1,  0,  0,  0,  0,  0, 0,  0,  0,  0,  0,  1, -1, 0, 0, -1, 1,
    0,  0,  0,  0,  0,  0, -1, 1,  0,  0,  2,  -2, 0, 0,  -1, 1,
];

/// `cmap_setup_grid_index` for an index in `0..extent`: the cell index and the index of
/// the next grid line. (The corrections upstream makes outside that range are unreachable:
/// the angle is in `[0, 2π)`.)
fn grid_index(ip: i32, extent: i32) -> (i32, i32) {
    (ip, if ip == extent - 1 { 0 } else { ip + 1 })
}

/// `evaluateCmapBicubic`: energy and the gradients along both angles.
fn bicubic(grid: &[[f32; 4]], pos: [usize; 4], dx: f32, tt: f32, tu: f32) -> (f32, f32, f32) {
    let mut tx = [0.0_f32; 16];
    for (q, &p) in pos.iter().enumerate() {
        tx[q] = grid[p][0];
        tx[4 + q] = grid[p][1] * dx;
        tx[8 + q] = grid[p][2] * dx;
        tx[12 + q] = grid[p][3] * dx * dx;
    }
    let mut tc = [0.0_f32; 16];
    for (idx, t) in tc.iter_mut().enumerate() {
        for (k, &x) in tx.iter().enumerate() {
            *t += f32::from(CMAP_COEFF_MATRIX[k * 16 + idx]) * x;
        }
    }
    let mut e = 0.0_f32;
    let mut df1 = 0.0_f32;
    let mut df2 = 0.0_f32;
    for i in (0..4).rev() {
        let row = &tc[i * 4..i * 4 + 4];
        let (l1, l2, l3) = (tc[i + 12], tc[i + 8], tc[i + 4]);
        e = tt * e + ((row[3] * tu + row[2]) * tu + row[1]) * tu + row[0];
        df1 = (d(tu * df1) + (3.0 * d(l1) * d(tt) + 2.0 * d(l2)) * d(tt) + d(l3)) as f32;
        df2 =
            (d(tt * df2) + (3.0 * d(row[3]) * d(tu) + 2.0 * d(row[2])) * d(tu) + d(row[1])) as f32;
    }
    let fac = (RAD2DEG / d(dx)) as f32;
    (e, df1 * fac, df2 * fac)
}

/// One of the two torsions: its geometry and its angle shifted to `[0, 2π)`.
struct Torsion {
    g: Dihedral,
    a: RVec,
    b: RVec,
    ra2r: f32,
    rb2r: f32,
    rgr: f32,
    rg: f32,
    xphi: f32,
}

fn torsion(c: &Ctx, at: [usize; 4]) -> Torsion {
    let g = c.dih_angle(at);
    let cos_phi = g.phi.cos();
    let a = cross(g.r_ij, g.r_kj);
    let b = cross(g.r_kl, g.r_kj);
    let (h, _) = c.dx(at[3], at[2]);
    let ra2 = dot(a, a);
    let rb2 = dot(b, b);
    let rg2 = dot(g.r_kj, g.r_kj);
    let rg = rg2.sqrt();
    let rgr = 1.0 / rg;
    let ra2r = 1.0 / ra2;
    let rb2r = 1.0 / rb2;
    let rabr = (ra2r * rb2r).sqrt();
    let sin_phi = -(rg * rabr * dot(a, h));
    // Written as upstream writes it, so that NaN takes the same branch.
    #[allow(clippy::manual_range_contains)]
    let mut phi = if cos_phi < -0.5 || cos_phi > 0.5 {
        let p = sin_phi.asin();
        if cos_phi < 0.0 {
            if p > 0.0 { (PI - d(p)) as f32 } else { (-PI - d(p)) as f32 }
        } else {
            p
        }
    } else {
        let p = cos_phi.acos();
        if sin_phi < 0.0 { -p } else { p }
    };
    phi = (d(phi) + PI) as f32;
    // Range mangling
    if phi < 0.0 {
        phi = (d(phi) + 2.0 * PI) as f32;
    } else if d(phi) >= 2.0 * PI {
        phi = (d(phi) - 2.0 * PI) as f32;
    }
    Torsion { g, a, b, ra2r, rb2r, rgr, rg, xphi: phi }
}

impl Ctx<'_> {
    /// `accumulateCmapForces` for one torsion.
    fn cmap_forces(&mut self, at: [usize; 4], t: &Torsion, df: f32) {
        let fg = dot(t.g.r_ij, t.g.r_kj);
        let hg = dot(t.g.r_kl, t.g.r_kj);
        let fga = fg * t.ra2r * t.rgr;
        let hgb = hg * t.rb2r * t.rgr;
        let gaa = -t.ra2r * t.rg;
        let gbb = t.rb2r * t.rg;
        let mut f = [[0.0_f32; 3]; 4];
        for i in 0..3 {
            let ff = gaa * t.a[i] * df;
            let gg = (fga * t.a[i] - hgb * t.b[i]) * df;
            let hh = gbb * t.b[i] * df;
            f[0][i] = ff;
            f[1][i] = -ff - gg;
            f[2][i] = hh + gg;
            f[3][i] = -hh;
        }
        self.spread_dihedral(at, [t.g.t1, t.g.t2], &f);
    }
}

/// `cmap_dihs`.
pub(crate) fn cmap_dihs(
    c: &mut Ctx,
    ia: &[i32],
    ip: &[IParams],
    grids: &[CmapGrid],
) -> GmxResult<f32> {
    let grid = |i: i32| {
        usize::try_from(i)
            .ok()
            .and_then(|i| grids.get(i))
            .filter(|g| g.extent > 0 && Some(g.points.len()) == g.extent.checked_mul(g.extent))
            .ok_or_else(|| GmxError::InvalidInput(format!("no usable CMAP grid {i}")))
    };
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(6) {
        let IParams::Cmap { cmap_a, cmap_b } = ip[u(e[0])] else {
            return Err(bad_params("cmap"));
        };
        let ga = grid(cmap_a)?;
        let gb = grid(cmap_b)?;
        if ga.extent != gb.extent {
            return Err(GmxError::InconsistentInput(
                "CMAP A and B grids must have the same grid extent".into(),
            ));
        }
        let extent = ga.extent;
        let n = i32::try_from(extent)
            .map_err(|_| GmxError::InvalidInput("CMAP grid too large".into()))?;

        let at = [u(e[1]), u(e[2]), u(e[3]), u(e[4]), u(e[5])];
        let at1 = [at[0], at[1], at[2], at[3]];
        let at2 = [at[1], at[2], at[3], at[4]];
        let t1 = torsion(c, at1);
        let t2 = torsion(c, at2);

        let dx = (2.0 * PI / extent as f64) as f32;
        // Three atoms on a line: the angle is NaN, which upstream converts to an index.
        if t1.xphi.is_nan() || t2.xphi.is_nan() {
            return Err(GmxError::InvalidInput(
                "a CMAP torsion angle is undefined (coincident or collinear atoms)".into(),
            ));
        }
        // For some extents an angle just below 2π divides to `extent`, where upstream reads
        // the next row or past the grid; the last cell holds the same point (F-34).
        let (iphi1, ip1p1) = grid_index(((t1.xphi / dx) as i32).min(n - 1), n);
        let (iphi2, ip2p1) = grid_index(((t2.xphi / dx) as i32).min(n - 1), n);
        let at_grid = |i: i32, j: i32| u(i) * extent + u(j);
        let pos = [
            at_grid(iphi1, iphi2),
            at_grid(ip1p1, iphi2),
            at_grid(ip1p1, ip2p1),
            at_grid(iphi1, ip2p1),
        ];

        // Switch to degrees
        let dx = (360.0 / extent as f64) as f32;
        let xphi1 = (d(t1.xphi) * RAD2DEG) as f32;
        let xphi2 = (d(t2.xphi) * RAD2DEG) as f32;
        let tt = (xphi1 - iphi1 as f32 * dx) / dx;
        let tu = (xphi2 - iphi2 as f32 * dx) / dx;

        let (en, df1, df2) = bicubic(&ga.points, pos, dx, tt, tu);
        let (df1, df2) = if cmap_a == cmap_b {
            vtot += en;
            (df1, df2)
        } else {
            let (en_b, df1_b, df2_b) = bicubic(&gb.points, pos, dx, tt, tu);
            let lambda = c.lambda;
            let l1 = one_minus(lambda);
            vtot += l1 * en + lambda * en_b;
            *c.dvdl += en_b - en;
            (l1 * df1 + lambda * df1_b, l1 * df2 + lambda * df2_b)
        };
        c.cmap_forces(at1, &t1, df1);
        c.cmap_forces(at2, &t2, df2);
    }
    Ok(vtot)
}
