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
// Ported from: src/gromacs/math/do_fit.cpp @ ee69e670
//! The rotation that puts a structure onto a reference.

use crate::eigen::{Square, jacobi};
use crate::error::GmxResult;
use crate::math::cross;
use crate::{Matrix3, RVec};

/// The matrix that turns positions `x` onto `reference` with the smallest sum of weighted
/// squared distances (`calc_fit_R` in three dimensions). Both are centred already; atoms
/// beyond the shortest of the lists do not count.
///
/// # Errors
/// `InvalidInput` when positions or weights are not finite.
pub fn fit_rotation(weights: &[f32], reference: &[RVec], x: &[RVec]) -> GmxResult<Matrix3> {
    let mut u: Matrix3 = [[0.0; 3]; 3];
    for ((&weight, reference), x) in weights.iter().zip(reference).zip(x) {
        if weight != 0.0 {
            for c in 0..3 {
                for r in 0..3 {
                    let product = f64::from(weight) * f64::from(x[r]) * f64::from(reference[c]);
                    u[c][r] = (f64::from(u[c][r]) + product) as f32;
                }
            }
        }
    }
    let mut omega: Square<6> = [[0.0; 6]; 6];
    for r in 0..3 {
        for c in 0..3 {
            omega[r + 3][c] = f64::from(u[r][c]);
            omega[c][r + 3] = f64::from(u[r][c]);
        }
    }
    let (mut values, vectors) = jacobi(omega)?;

    // The eigenvectors of the two largest eigenvalues, and one normal to them, so that
    // nothing is mirrored.
    let (mut vh, mut vk): (Matrix3, Matrix3) = ([[0.0; 3]; 3], [[0.0; 3]; 3]);
    for j in 0..2 {
        let first = (0..6).fold(0, |best, i| if values[i] > values[best] { i } else { best });
        values[first] = f64::NEG_INFINITY;
        for i in 0..3 {
            vh[j][i] = (std::f64::consts::SQRT_2 * vectors[i][first]) as f32;
            vk[j][i] = (std::f64::consts::SQRT_2 * vectors[i + 3][first]) as f32;
        }
    }
    vh[2] = cross(vh[0], vh[1]);
    vk[2] = cross(vk[0], vk[1]);
    Ok(std::array::from_fn(|r| {
        std::array::from_fn(|c| (0..3).fold(0.0, |sum, s| sum + vk[s][r] * vh[s][c]))
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::math::{det, dot};

    #[test]
    fn a_turned_structure_is_turned_back() {
        let reference = [[1.0, 0.2, 0.0], [-0.5, 1.5, 0.3], [-0.6, -1.0, 1.0], [0.1, -0.7, -1.3]];
        let (sin, cos) = 1.1_f32.sin_cos();
        let turn: Matrix3 = [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]];
        let x = reference.map(|r| turn.map(|row| dot(row, r)));
        let back = fit_rotation(&[1.0, 2.0, 3.0, 4.0], &reference, &x).unwrap();
        assert!((det(&back) - 1.0).abs() < 1e-5);
        for (x, reference) in x.iter().zip(&reference) {
            for d in 0..3 {
                assert!((dot(back[d], *x) - reference[d]).abs() < 1e-5);
            }
        }
        assert!(fit_rotation(&[1.0], &[[f32::NAN; 3]], &[[1.0; 3]]).is_err());
    }

    #[test]
    fn flat_structures_are_not_mirrored() {
        let reference = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, -1.0, 0.0]];
        let mirrored = reference.map(|[x, y, z]| [-x, y, z]);
        let r = fit_rotation(&[1.0; 3], &reference, &mirrored).unwrap();
        assert!((det(&r) - 1.0).abs() < 1e-5);
    }
}
