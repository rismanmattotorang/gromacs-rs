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

//! Tabulated bonds, angles and dihedrals (`bonded_tab`, `tab_bonds`, `tab_angles`,
//! `tab_dihs`).

use crate::kernels::{Ctx, bad_params, d, invsqrt, u};
use gmx_core::math::dot;
use gmx_core::{GmxError, GmxResult};
use gmx_topology::IParams;

/// A cubic spline table for a bonded interaction (`bondedtable_t`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BondedTable {
    /// Number of points; a coordinate up to `n / scale` can be looked up.
    pub n: usize,
    /// Points per nm (bonds) or per radian (angles and dihedrals).
    pub scale: f32,
    /// Four numbers per point: the spline coefficients Y, F, G, H.
    pub data: Vec<f32>,
}

/// The tables of a run, by table number (`t_fcdata::{bondtab, angletab, dihtab}`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BondedTables {
    /// Tables for bonds.
    pub bond: Vec<BondedTable>,
    /// Tables for angles.
    pub angle: Vec<BondedTable>,
    /// Tables for dihedrals.
    pub dihedral: Vec<BondedTable>,
}

/// `bonded_tab`: returns (dV/dλ, V, F).
fn bonded_tab(
    kind: &str,
    table_nr: i32,
    tables: &[BondedTable],
    k_a: f32,
    k_b: f32,
    r: f32,
    lambda: f32,
) -> GmxResult<(f32, f32, f32)> {
    let table = usize::try_from(table_nr)
        .ok()
        .and_then(|i| tables.get(i))
        .filter(|t| t.data.len() / 4 >= t.n)
        .ok_or_else(|| {
            GmxError::InvalidInput(format!("no usable table {table_nr} for tabulated {kind}s"))
        })?;
    let k = ((1.0 - d(lambda)) * d(k_a) + d(lambda * k_b)) as f32;
    let rt = r * table.scale;
    // `rt` is NaN only for undefined geometry; upstream then indexes with it.
    if rt.is_nan() || rt <= -1.0 || rt as i64 >= table.n as i64 {
        return Err(GmxError::Range(format!(
            "a tabulated {kind} interaction (table {table_nr}) is out of the table range: \
             r {r}, table length {}",
            table.n
        )));
    }
    let n0 = rt as usize;
    let eps = rt - n0 as f32;
    let eps2 = eps * eps;
    let p = &table.data[4 * n0..4 * n0 + 4];
    let (yt, ft) = (p[0], p[1]);
    let geps = p[2] * eps;
    let heps2 = p[3] * eps2;
    let fp = ft + geps + heps2;
    let vv = yt + fp * eps;
    let ff = (d(fp + geps) + 2.0 * d(heps2)) as f32;
    Ok(((k_b - k_a) * vv, k * vv, -k * ff * table.scale))
}

fn tab_params(p: &IParams) -> GmxResult<(i32, f32, f32)> {
    match *p {
        IParams::Tabulated { table, k_a, k_b } => Ok((table, k_a, k_b)),
        _ => Err(bad_params("tab")),
    }
}

/// `tab_bonds`. Coincident atoms contribute nothing: upstream looks the table up at a NaN
/// distance, which is undefined and leaves a NaN in dV/dλ, and then skips energy and force
/// (F-35).
pub(crate) fn tab_bonds(
    c: &mut Ctx,
    ia: &[i32],
    ip: &[IParams],
    t: &BondedTables,
) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(3) {
        let (table, k_a, k_b) = tab_params(&ip[u(e[0])])?;
        let (ai, aj) = (u(e[1]), u(e[2]));
        let (dx, ki) = c.dx(ai, aj);
        let dr2 = dot(dx, dx);
        if dr2 == 0.0 {
            continue;
        }
        let dr = dr2 * invsqrt(dr2);
        let (dvdl, v, mut f) = bonded_tab("bond", table, &t.bond, k_a, k_b, dr, c.lambda)?;
        *c.dvdl += dvdl;
        vtot += v;
        f *= invsqrt(dr2);
        c.spread_bond(f, dx, ai, aj, ki);
    }
    Ok(vtot)
}

/// `tab_angles`.
pub(crate) fn tab_angles(
    c: &mut Ctx,
    ia: &[i32],
    ip: &[IParams],
    t: &BondedTables,
) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(4) {
        let (table, k_a, k_b) = tab_params(&ip[u(e[0])])?;
        let a = [u(e[1]), u(e[2]), u(e[3])];
        let g = c.bond_angle(a[0], a[1], a[2]);
        let (dvdl, v, f) = bonded_tab("angle", table, &t.angle, k_a, k_b, g.theta, c.lambda)?;
        *c.dvdl += dvdl;
        vtot += v;
        c.angle_forces_div(a, &g, f);
    }
    Ok(vtot)
}

/// `tab_dihs`.
pub(crate) fn tab_dihs(
    c: &mut Ctx,
    ia: &[i32],
    ip: &[IParams],
    t: &BondedTables,
) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(5) {
        let (table, k_a, k_b) = tab_params(&ip[u(e[0])])?;
        let a = [u(e[1]), u(e[2]), u(e[3]), u(e[4])];
        let g = c.dih_angle(a);
        let phi = (d(g.phi) + std::f64::consts::PI) as f32;
        let (dvdl, v, f) = bonded_tab("dihedral", table, &t.dihedral, k_a, k_b, phi, c.lambda)?;
        *c.dvdl += dvdl;
        vtot += v;
        c.dih_fup(a, -f, &g);
    }
    Ok(vtot)
}
