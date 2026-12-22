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
// Ported from: src/gromacs/gmxpreprocess/grompp.cpp @ ee69e670
//! Grids of the energy corrections for two dihedrals with the derivatives that the
//! interpolation needs (`fillCmapGrids`).

use gmx_core::{GmxError, GmxResult};
use gmx_topology::idef::CmapGrid;

use crate::types::CmapType;

/// The second derivatives of a natural cubic spline through `y` (`spline1d`).
fn spline(dx: f64, y: &[f64], work: &mut [f64], out: &mut [f64]) {
    let n = y.len();
    out[0] = 0.0;
    work[0] = 0.0;
    for i in 1..n - 1 {
        let p = 0.5 * out[i - 1] + 2.0;
        out[i] = -0.5 / p;
        let q = (y[i + 1] - 2.0 * y[i] + y[i - 1]) / dx;
        work[i] = (3.0 * q / dx - 0.5 * work[i - 1]) / p;
    }
    out[n - 1] = 0.0;
    for i in (0..n - 1).rev() {
        out[i] = out[i] * out[i + 1] + work[i];
    }
}

/// The value and the derivative of a spline (`interpolate1d`).
fn interpolate(start: f64, dx: f64, y: &[f64], second: &[f64], x: f64) -> [f64; 2] {
    let i = ((x - start) / dx) as usize;
    let a = (start + (i + 1) as f64 * dx - x) / dx;
    let b = (x - start - i as f64 * dx) / dx;
    let value = a * y[i]
        + b * y[i + 1]
        + ((a * a * a - a) * second[i] + (b * b * b - b) * second[i + 1]) * (dx * dx) / 6.0;
    let slope = (y[i + 1] - y[i]) / dx - (3.0 * a * a - 1.0) / 6.0 * dx * second[i]
        + (3.0 * b * b - 1.0) / 6.0 * dx * second[i + 1];
    [value, slope]
}

fn grid(kind: &CmapType) -> CmapGrid {
    let n = kind.extent;
    let double = 2 * n;
    let dx = 360.0 / n as f64;
    let start = -180.0 - dx * n as f64 / 2.0;
    // The energies are periodic; the splines go half a period beyond each end.
    let wrapped = |i: usize| (i + n - n / 2) % n;
    let rows: Vec<Vec<f64>> = (0..double)
        .map(|i| {
            let row = wrapped(i) * n;
            (0..double).map(|j| f64::from(kind.grid[row + wrapped(j)])).collect()
        })
        .collect();
    let mut work = vec![0.0; double];
    let seconds: Vec<Vec<f64>> = rows
        .iter()
        .map(|row| {
            let mut second = vec![0.0; double];
            spline(dx, row, &mut work, &mut second);
            second
        })
        .collect();
    let mut points = Vec::with_capacity(n * n);
    let mut second = vec![0.0; double];
    let angle = |i: usize| i as f64 * dx - 180.0;
    for i in 0..n {
        for j in 0..n {
            let (values, slopes): (Vec<f64>, Vec<f64>) = rows
                .iter()
                .zip(&seconds)
                .map(|(row, second)| {
                    <(f64, f64)>::from(interpolate(start, dx, row, second, angle(j)))
                })
                .unzip();
            spline(dx, &values, &mut work, &mut second);
            let [_, along_phi] = interpolate(start, dx, &values, &second, angle(i));
            spline(dx, &slopes, &mut work, &mut second);
            let [along_psi, both] = interpolate(start, dx, &slopes, &second, angle(i));
            let energy = kind.grid[i * n + j];
            points.push([energy, along_phi as f32, along_psi as f32, both as f32]);
        }
    }
    CmapGrid { extent: n, points }
}

/// The grids of all maps.
///
/// # Errors
/// The maps differ in size, or have less than two points along an angle.
pub fn grids(kinds: &[CmapType]) -> GmxResult<Vec<CmapGrid>> {
    let extent = kinds.first().map_or(0, |k| k.extent);
    if kinds.iter().any(|k| k.extent != extent || k.extent < 2 || k.grid.len() != extent * extent) {
        return Err(GmxError::InvalidInput("All cmap grids must have the same size".into()));
    }
    Ok(kinds.iter().map(grid).collect())
}
