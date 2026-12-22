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
// Ported from: src/gromacs/mdlib/boxdeformation.cpp @ ee69e670

//! Continuous deformation of the box (`deform`).

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

use crate::leapfrog::bad;

pub(crate) fn iprod(a: &RVec, b: &RVec) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Momentum and mass of the whole system (`SystemMomentum`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SystemMomentum {
    /// Momentum (amu nm/ps).
    pub momentum: [f64; 3],
    /// Mass (amu).
    pub mass: f64,
}

/// The matrix whose product with a position is the velocity of the flow there
/// (`setBoxDeformationFlowMatrix`).
#[must_use]
pub fn flow_matrix(deform: &Matrix3, b: &Matrix3) -> Matrix3 {
    let mut m = [[0.0; 3]; 3];
    for d1 in 0..3 {
        for d2 in 0..3 {
            m[d1][d2] = deform[d2][d1] / b[d2][d2];
        }
    }
    m
}

/// Adds box vector `j` times `sign` to vector `i`.
fn shift(b: &mut Matrix3, i: usize, j: usize, sign: f32) -> GmxResult<()> {
    let before = b[i][j];
    for k in 0..3 {
        b[i][k] += sign * b[j][k];
    }
    if b[i][j] == before {
        return Err(GmxError::Range("a box vector is too long".to_owned()));
    }
    Ok(())
}

/// A box that changes at constant velocity (`BoxDeformation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxDeformation {
    /// Time step (ps).
    pub dt: f64,
    /// The step at which the box was `reference_box`.
    pub initial_step: i64,
    /// Velocity of the box elements (nm/ps).
    pub deform: Matrix3,
    /// The box at the initial step.
    pub reference_box: Matrix3,
}

impl BoxDeformation {
    /// Sets the deformed elements of the box to their values after step `step`
    /// (`BoxDeformation::apply`).
    ///
    /// An off-diagonal element that would change by more than half a box length is moved
    /// back by box vectors, so that shift vectors keep their meaning.
    ///
    /// # Errors
    /// `InvalidInput` when a diagonal element of the new box is not positive, which
    /// upstream does not check, and `Range` when an off-diagonal element is too large to
    /// be reduced, where upstream does not end.
    pub fn apply(&self, b: &mut Matrix3, step: i64) -> GmxResult<()> {
        let elapsed = ((step + 1 - self.initial_step) as f64 * self.dt) as f32;
        let mut new = *b;
        for i in 0..3 {
            for j in 0..3 {
                if self.deform[i][j] != 0.0 {
                    new[i][j] = self.reference_box[i][j] + elapsed * self.deform[i][j];
                }
            }
        }
        if (0..3).any(|d| new[d][d].is_nan() || new[d][d] <= 0.0)
            || new.as_flattened().iter().any(|c| !c.is_finite())
        {
            return Err(bad("the box has shrunk to nothing"));
        }
        for i in 1..3 {
            for j in (0..i).rev() {
                // Two loops, as upstream: within rounding of half a box length both
                // directions can be possible in turn.
                while new[i][j] - b[i][j] > 0.5 * new[j][j] {
                    shift(&mut new, i, j, -1.0)?;
                }
                while new[i][j] - b[i][j] < -0.5 * new[j][j] {
                    shift(&mut new, i, j, 1.0)?;
                }
            }
        }
        *b = new;
        Ok(())
    }
}
