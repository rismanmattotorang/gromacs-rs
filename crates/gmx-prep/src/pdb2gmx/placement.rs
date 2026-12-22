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
// Ported from: src/gromacs/gmxpreprocess/calch.cpp @ ee69e670

//! Where new atoms go: hydrogens and the oxygens of a terminus, placed by atoms that are
//! already there.

use std::f64::consts::PI;

use gmx_core::math::{cross, norm2, sub};
use gmx_core::{GmxError, GmxResult, RVec};

/// The most atoms that are placed at once.
pub(super) const MAX_NEW: usize = 4;

/// The distance to a hydrogen (nm).
const DIST_H: f64 = 0.1;

/// Where the next water molecule gets its hydrogens: one of six orientations.
#[derive(Debug, Default)]
pub struct WaterOrientation(usize);

/// Places `count` atoms of a water molecule, from Gromos (`gen_waterhydrogen`).
fn water(count: usize, at: RVec, orientation: &mut WaterOrientation) -> [RVec; MAX_NEW] {
    const A: f64 = 0.081_649;
    const C: f64 = 0.057_735_0;
    const FIRST: [[f64; 3]; 6] =
        [[A, 0.0, C], [A, 0.0, C], [A, 0.0, C], [-A, 0.0, C], [-A, 0.0, C], [0.0, A, -C]];
    const SECOND: [[f64; 3]; 6] =
        [[-A, 0.0, C], [0.0, A, -C], [0.0, -A, -C], [0.0, A, -C], [0.0, -A, -C], [0.0, -A, -C]];
    let add = |d: [f64; 3]| std::array::from_fn(|m| (f64::from(at[m]) + d[m]) as f32);
    let i = orientation.0;
    orientation.0 = (i + 1) % 6;
    // The third and the fourth are at the oxygen.
    let other = |n: usize| if n < count { at } else { [0.0; 3] };
    [add(FIRST[i]), add(SECOND[i]), other(2), other(3)]
}

/// The positions of atoms placed in way `geometry` by the atoms at `control`
/// (`calc_h_pos`). Those that it does not place are at the origin.
///
/// # Errors
/// [`GmxError::InvalidInput`] if there is no such way.
pub fn place(
    geometry: usize,
    control: &[RVec; 4],
    orientation: &mut WaterOrientation,
) -> GmxResult<[RVec; MAX_NEW]> {
    let tetrahedral = (-1.0_f64 / 3.0).acos();
    let [i, j, k, l] = *control;
    let mut new = [[0.0; 3]; MAX_NEW];

    // The direction from `j` to `i`, one normal to the plane of `i`, `j` and `k`, and one
    // normal to both.
    let frame = || {
        let back = sub(j, k);
        let along = sub(i, j);
        let normal = cross(along, back);
        let (rij, ra) = (norm2(along).sqrt(), norm2(normal).sqrt());
        let along = along.map(|v| v / rij);
        let normal = normal.map(|v| v / ra);
        (along.map(f64::from), normal.map(f64::from), cross(normal, along).map(f64::from))
    };
    let i64 = i.map(f64::from);
    // An atom at an angle to the bond, on the side of `side`.
    let bent = |dist: f64, angle: f64, sign: f64, along: [f64; 3], side: [f64; 3]| -> RVec {
        std::array::from_fn(|d| {
            (i64[d] + sign * dist * angle.sin() * side[d] - dist * angle.cos() * along[d]) as f32
        })
    };
    match geometry {
        // One planar hydrogen, as in peptides and rings.
        1 => {
            let (a, b) = (sub(i, j), sub(i, k));
            let (ra, rb) = (norm2(a).sqrt(), norm2(b).sqrt());
            let sum: RVec = std::array::from_fn(|d| a[d] / ra + b[d] / rb);
            let r = f64::from(norm2(sum).sqrt());
            new[0] = std::array::from_fn(|d| (i64[d] + DIST_H * f64::from(sum[d]) / r) as f32);
        }
        // One hydrogen, as in a hydroxyl group.
        2 => {
            let (along, _, side) = frame();
            new[0] = bent(DIST_H, tetrahedral, 1.0, along, side);
        }
        // Two planar hydrogens, as in -NH2.
        3 => {
            let (along, _, side) = frame();
            let angle = 2.0 * PI / 3.0;
            new[0] = bent(DIST_H, angle, -1.0, along, side);
            new[1] = bent(DIST_H, angle, 1.0, along, side);
        }
        // Two or three tetrahedral hydrogens, as in -CH3.
        4 => {
            let (along, normal, side) = frame();
            let s6 = f64::from((0.5 * 3.0_f64.sqrt()) as f32);
            let (sin, cos) = (DIST_H * tetrahedral.sin(), DIST_H * tetrahedral.cos());
            new[0] = bent(DIST_H, tetrahedral, 1.0, along, side);
            for (new, sign) in new[1..3].iter_mut().zip([1.0, -1.0]) {
                *new = std::array::from_fn(|d| {
                    (i64[d] - sin * 0.5 * side[d] + sign * sin * s6 * normal[d] - cos * along[d])
                        as f32
                });
            }
        }
        // One tetrahedral hydrogen, as in C3CH.
        5 => {
            let away: RVec = std::array::from_fn(|d| {
                let center = (f64::from(j[d] + k[d] + l[d]) / 3.0) as f32;
                i[d] - center
            });
            let r = f64::from(norm2(away).sqrt());
            new[0] = std::array::from_fn(|d| (i64[d] + f64::from(away[d]) * DIST_H / r) as f32);
        }
        // Two tetrahedral hydrogens, as in C-CH2-C.
        6 => {
            let away: RVec =
                std::array::from_fn(|d| (i64[d] - 0.5 * f64::from(j[d] + k[d])) as f32);
            let normal = cross(sub(i, j), sub(i, k));
            let (b, n) = (f64::from(norm2(away).sqrt()), f64::from(norm2(normal).sqrt()));
            let (sin, cos) = (tetrahedral / 2.0).sin_cos();
            for (new, sign) in new[..2].iter_mut().zip([1.0, -1.0]) {
                *new = std::array::from_fn(|d| {
                    let (away, normal) = (f64::from(away[d]), f64::from(normal[d]));
                    (i64[d] + DIST_H * (cos * away / b + sign * (sin * normal / n))) as f32
                });
            }
        }
        // Water with two hydrogens, with a virtual site too, and with two of those.
        7 => new = water(2, i, orientation),
        10 => new = water(3, i, orientation),
        11 => new = water(4, i, orientation),
        // The oxygens of -COO-.
        8 => {
            let (along, _, side) = frame();
            let angle = PI / 180.0 * 117.0;
            new[0] = bent(0.136, angle, -1.0, along, side);
            new[1] = bent(0.136, angle, 1.0, along, side);
        }
        // The oxygens and the hydrogen of -COOH.
        9 => {
            let (along, _, side) = frame();
            new[0] = bent(0.123, PI / 180.0 * 121.0, -1.0, along, side);
            new[1] = bent(0.125, PI / 180.0 * 115.0, 1.0, along, side);
            new[2] = place(2, &[new[1], i, j, k], orientation)?[0];
        }
        _ => {
            return Err(GmxError::InvalidInput(format!(
                "There is no way {geometry} to place hydrogens"
            )));
        }
    }
    Ok(new)
}
