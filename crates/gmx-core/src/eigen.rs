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
//! Eigenvalues and inverses of small symmetric matrices.

use crate::error::{GmxError, GmxResult};

/// A square matrix of `N` rows.
pub type Square<const N: usize> = [[f64; N]; N];

/// Rotates two elements (`do_rotate`).
fn turn<const N: usize>(a: &mut Square<N>, [i, j, k, l]: [usize; 4], tau: f64, s: f64) {
    let (g, h) = (a[i][j], a[k][l]);
    a[i][j] = g - s * (h + g * tau);
    a[k][l] = h + s * (g - h * tau);
}

/// The eigenvalues of a symmetric matrix, not in order, and a matrix whose columns are the
/// eigenvectors, by Jacobi rotations (`jacobi`).
///
/// # Errors
/// `InvalidInput` if the elements are not finite, for which no result is found.
pub fn jacobi<const N: usize>(mut a: Square<N>) -> GmxResult<([f64; N], Square<N>)> {
    let mut v = [[0.0; N]; N];
    (0..N).for_each(|i| v[i][i] = 1.0);
    let mut d: [f64; N] = std::array::from_fn(|i| a[i][i]);
    let (mut b, mut z) = (d, [0.0; N]);
    let pairs = || (0..N).flat_map(|p| (p + 1..N).map(move |q| (p, q)));
    for sweep in 1..=50 {
        let sum = pairs().fold(0.0, |sum, (p, q)| sum + a[p][q].abs());
        if sum == 0.0 {
            return Ok((d, v));
        }
        let threshold = if sweep < 4 { 0.2 * sum / (N * N) as f64 } else { 0.0 };
        for (p, q) in pairs() {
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
                for j in q + 1..N {
                    turn(&mut a, [p, j, q, j], tau, s);
                }
                for j in 0..N {
                    turn(&mut v, [j, p, j, q], tau, s);
                }
            }
        }
        for p in 0..N {
            b[p] += z[p];
            d[p] = b[p];
            z[p] = 0.0;
        }
    }
    Err(GmxError::InvalidInput("No eigenvalues are found for a matrix".into()))
}

/// The inverse of a symmetric matrix, and how many of its eigenvalues are left out because
/// they are almost zero (`m_inv_gen`).
///
/// # Errors
/// As for [`jacobi`].
pub fn invert_symmetric<const N: usize>(m: &[[f32; N]; N]) -> GmxResult<([[f32; N]; N], usize)> {
    let a = m.map(|row| row.map(f64::from));
    let trace = (0..N).fold(0.0, |sum, i| sum + a[i][i].abs());
    let tolerance = 1e-6 * trace / N as f64;
    let (mut values, v) = jacobi(a)?;
    let mut num_zero = 0;
    for value in &mut values {
        if value.abs() < tolerance {
            *value = 0.0;
            num_zero += 1;
        } else {
            *value = 1.0 / *value;
        }
    }
    let element =
        |i: usize, j: usize| (0..N).fold(0.0, |sum, k| sum + values[k] * v[i][k] * v[j][k]) as f32;
    Ok((std::array::from_fn(|i| std::array::from_fn(|j| element(i, j))), num_zero))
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

    #[test]
    fn matrices_are_inverted() {
        let m: [[f32; 5]; 5] = std::array::from_fn(|i| {
            std::array::from_fn(|j| 1.0 / (i + j + 1) as f32 + if i == j { 2.0 } else { 0.0 })
        });
        let (inverse, num_zero) = invert_symmetric(&m).unwrap();
        assert_eq!(num_zero, 0);
        for i in 0..5 {
            for j in 0..5 {
                let product: f32 = (0..5).map(|k| m[i][k] * inverse[k][j]).sum();
                assert!((product - f32::from(u8::from(i == j))).abs() < 1e-6);
            }
        }
        // The part of a matrix without an inverse that has one.
        let flat = [[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]];
        let inverse = [[0.5, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.0]];
        assert_eq!(invert_symmetric(&flat).unwrap(), (inverse, 1));
    }
}
