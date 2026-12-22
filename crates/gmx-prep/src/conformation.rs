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
// Ported from: src/gromacs/gmxlib/conformation_utilities.cpp @ ee69e670
//! Turning structures and boxes around them.

use gmx_core::{Matrix3, RVec};

/// Turns positions or velocities around the x axis, then y, then z (`rotate_conf`), by angles
/// in radians.
pub fn rotate(x: &mut [RVec], [alpha, beta, gamma]: RVec) {
    let (sa, ca) = (alpha.sin(), alpha.cos());
    let (sb, cb) = (beta.sin(), beta.cos());
    let (sc, cc) = (gamma.sin(), gamma.cos());
    for x in x {
        let old = *x;
        let old = [old[0], ca * old[1] - sa * old[2], sa * old[1] + ca * old[2]];
        let old = [cb * old[0] + sb * old[2], old[1], -sb * old[0] + cb * old[2]];
        *x = [old[0] * cc - old[1] * sc, old[0] * sc + old[1] * cc, old[2]];
    }
}

/// Makes the edges of the box as long as the positions reach and twice the space
/// (`make_new_box`), and moves the positions to its centre if asked. The rest of the box is
/// left as it is, all of it without positions.
pub fn fit_box(x: &mut [RVec], box_: &mut Matrix3, space: RVec, center: bool) {
    let Some(&first) = x.first() else { return };
    let (mut low, mut high) = (first, first);
    for x in x.iter() {
        for m in 0..3 {
            low[m] = if x[m] < low[m] { x[m] } else { low[m] };
            high[m] = if high[m] < x[m] { x[m] } else { high[m] };
        }
    }
    for m in 0..3 {
        box_[m][m] = high[m] - low[m] + 2.0 * space[m];
    }
    if center {
        for x in x {
            for m in 0..3 {
                let shift = 0.5 * f64::from(box_[m][m] - low[m] - high[m]);
                x[m] = (f64::from(x[m]) + shift) as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_fit() {
        let mut x = [[1.0, 2.0, 3.0], [-1.0, 5.0, 3.0]];
        let mut b = [[0.0; 3]; 3];
        fit_box(&mut x, &mut b, [0.5, 0.0, 1.0], true);
        assert_eq!(b, [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 2.0]]);
        assert_eq!(x, [[2.5, 0.0, 1.0], [0.5, 3.0, 1.0]]);
        let old = b;
        fit_box(&mut [], &mut b, [0.0; 3], true);
        assert_eq!(b, old);
    }

    #[test]
    fn turns_are_in_order() {
        let quarter = std::f32::consts::FRAC_PI_2;
        let mut x = [[0.0, 1.0, 0.0]];
        rotate(&mut x, [quarter, quarter, 0.0]);
        assert!((x[0][0] - 1.0).abs() < 1e-6, "{x:?}");
        rotate(&mut x, [0.0, 0.0, quarter]);
        assert!((x[0][1] - 1.0).abs() < 1e-6, "{x:?}");
    }
}
