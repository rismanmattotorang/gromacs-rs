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
// Ported from: src/gromacs/gmxana/princ.cpp @ ee69e670
//! Principal axes of inertia.

use gmx_core::eigen::jacobi;
use gmx_core::math::{add, det, dot, sub};
use gmx_core::{GmxResult, Matrix3, RVec};
use gmx_topology::Atom;

/// The axes of the atoms in `group`, around the origin, one in each row and with the smallest
/// moment first (`principal_comp`).
///
/// # Errors
/// `InvalidInput` for positions or masses that are not finite.
pub fn principal_axes(group: &[usize], atoms: &[Atom], x: &[RVec]) -> GmxResult<Matrix3> {
    let mut t = [[0.0f64; 3]; 3];
    for &i in group {
        let m = atoms[i].m;
        let [rx, ry, rz] = x[i];
        t[0][0] += f64::from(m * (ry * ry + rz * rz));
        t[1][1] += f64::from(m * (rx * rx + rz * rz));
        t[2][2] += f64::from(m * (rx * rx + ry * ry));
        t[1][0] -= f64::from(m * (ry * rx));
        t[2][0] -= f64::from(m * (rx * rz));
        t[2][1] -= f64::from(m * (rz * ry));
    }
    (t[0][1], t[0][2], t[1][2]) = (t[1][0], t[2][0], t[2][1]);
    let (mut values, mut vectors) = jacobi(t)?;
    for i in [0, 1, 0] {
        if values[i + 1].abs() < values[i].abs() {
            // Upstream keeps one of the two in single precision meanwhile.
            (values[i], values[i + 1]) = (values[i + 1], f64::from(values[i] as f32));
            vectors.iter_mut().for_each(|row| row.swap(i, i + 1));
        }
    }
    Ok([0, 1, 2].map(|i| [0, 1, 2].map(|m| vectors[m][i] as f32)))
}

/// Multiplies vectors by a matrix (`rotate_atoms`, `mvmul`).
pub fn transform<'a>(x: impl IntoIterator<Item = &'a mut RVec>, matrix: &Matrix3) {
    x.into_iter().for_each(|x| *x = matrix.map(|row| dot(row, *x)));
}

/// Turns all atoms so that the axes of a group are those of the coordinates, around the centre
/// of mass of the group (`orient_princ`).
///
/// # Errors
/// As [`principal_axes`].
pub fn orient(
    group: &[usize],
    atoms: &[Atom],
    x: &mut [RVec],
    v: Option<&mut [RVec]>,
) -> GmxResult<()> {
    let (mut center, mut mass) = ([0.0f32; 3], 0.0f32);
    for &i in group {
        mass += atoms[i].m;
        (0..3).for_each(|d| center[d] += atoms[i].m * x[i][d]);
    }
    let center = center.map(|c| c / mass);
    x.iter_mut().for_each(|x| *x = sub(*x, center));
    let mut axes = principal_axes(group, atoms, x)?;
    // It must not become its mirror image.
    if det(&axes) < 0.0 {
        axes[2] = axes[2].map(|c| -c);
    }
    transform(x.iter_mut(), &axes);
    if let Some(v) = v {
        transform(v, &axes);
    }
    x.iter_mut().for_each(|x| *x = add(*x, center));
    Ok(())
}
