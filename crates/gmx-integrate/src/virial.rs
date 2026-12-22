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
// To help us fund GROMACS development, we humbly ask that you cite
// the research papers on the package. Check out https://www.gromacs.org.
//
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/mdlib/calcvir.cpp @ ee69e670

//! Virial from positions and forces (`calcvir.cpp`).

use gmx_core::{GmxResult, Matrix3, RVec};

use crate::leapfrog::bad;

/// Adds −½ Σ x fᵀ to `vir` (`calc_vir`).
///
/// For the sum over shift vectors with a screw boundary, `screw` holds the box: `x` are
/// then the shift vectors in the order of the shift index, and those with an odd number of
/// boxes along x get the box diagonal added.
///
/// # Errors
/// `InvalidInput` when the arrays have different lengths.
pub fn calc_vir(
    x: &[RVec],
    f: &[RVec],
    screw: Option<&Matrix3>,
    vir: &mut Matrix3,
) -> GmxResult<()> {
    if x.len() != f.len() {
        return Err(bad("virial: arrays of different lengths"));
    }
    let mut x_times_f = [[0.0_f32; 3]; 3];
    for (i, (x, f)) in x.iter().zip(f).enumerate() {
        for d in 0..3 {
            for n in 0..3 {
                x_times_f[d][n] += x[d] * f[n];
            }
        }
        // The shift along x runs fastest, from -2 to 2.
        if let Some(b) = screw.filter(|_| matches!(i % 5, 1 | 3)) {
            for d in 0..3 {
                for n in 0..3 {
                    x_times_f[d][n] += b[d][d] * f[n];
                }
            }
        }
    }
    for (vir, xf) in vir.iter_mut().flatten().zip(x_times_f.iter().flatten()) {
        *vir = (f64::from(*vir) - 0.5 * f64::from(*xf)) as f32;
    }
    Ok(())
}
