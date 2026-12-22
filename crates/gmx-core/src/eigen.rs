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
// Ported from: src/gromacs/math/nrjac.cpp @ ee69e670
//! Eigenvalues of small symmetric matrices.

use crate::error::{GmxError, GmxResult};

type Matrix = [[f64; 3]; 3];

/// Rotates two elements (`do_rotate`).
fn turn(a: &mut Matrix, [i, j, k, l]: [usize; 4], tau: f64, s: f64) {
    let (g, h) = (a[i][j], a[k][l]);
    a[i][j] = g - s * (h + g * tau);
    a[k][l] = h + s * (g - h * tau);
}

/// The eigenvalues of a symmetric matrix, not in order, and a matrix whose columns are the
/// eigenvectors, by Jacobi rotations (`jacobi`).
///
/// # Errors
/// `InvalidInput` if the elements are not finite, for which no result is found.
pub fn jacobi(mut a: Matrix) -> GmxResult<([f64; 3], Matrix)> {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut d = [a[0][0], a[1][1], a[2][2]];
    let (mut b, mut z) = (d, [0.0; 3]);
    for sweep in 1..=50 {
        let sum = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if sum == 0.0 {
            return Ok((d, v));
        }
        let threshold = if sweep < 4 { 0.2 * sum / 9.0 } else { 0.0 };
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let g = 100.0 * a[p][q].abs();
            let is_small = |x: f64| x.abs() + g == x.abs();
            if sweep > 4 && is_small(d[p]) && is_small(d[q]) {
                a[p][q] = 0.0;
            } else if a[p][q].abs() > threshold {
                let h = d[q] - d[p];
                let t = if is_small(h) {
                    a[p][q] / h
                } else {
                    let theta = 0.5 * h / a[p][q];
                    let t = 1.0 / (theta.abs() + (1.0 + theta * theta).sqrt());
                    if theta < 0.0 { -t } else { t }
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let tau = s / (1.0 + c);
                let h = t * a[p][q];
                z[p] -= h;
                z[q] += h;
                d[p] -= h;
                d[q] += h;
                a[p][q] = 0.0;
                for j in 0..p {
                    turn(&mut a, [j, p, j, q], tau, s);
                }
                for j in p + 1..q {
                    turn(&mut a, [p, j, j, q], tau, s);
                }
                for j in q + 1..3 {
                    turn(&mut a, [p, j, q, j], tau, s);
                }
                for j in 0..3 {
                    turn(&mut v, [j, p, j, q], tau, s);
                }
            }
        }
        for p in 0..3 {
            b[p] += z[p];
            d[p] = b[p];
            z[p] = 0.0;
        }
    }
    Err(GmxError::InvalidInput("No eigenvalues are found for a matrix".into()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn eigenvectors_are_found() {
        let a = [[4.0, 1.0, -2.0], [1.0, 2.0, 0.5], [-2.0, 0.5, 3.0]];
        let (values, v) = jacobi(a).unwrap();
        for k in 0..3 {
            for row in 0..3 {
                let product: f64 = (0..3).map(|i| a[row][i] * v[i][k]).sum();
                assert!((product - values[k] * v[row][k]).abs() < 1e-12);
            }
        }
        assert_eq!(jacobi([[0.0; 3]; 3]).unwrap().0, [0.0; 3]);
        assert!(jacobi([[f64::NAN; 3]; 3]).is_err());
    }
}
