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
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/domdec/box.cpp @ ee69e670

//! The unit cell as the domain decomposition sees it (`gmx_ddbox_t`, `set_ddbox`): its size in
//! each dimension, also where the box does not bound the system, and for a triclinic box the
//! factors between the width of a slab of cells and its thickness.

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::tpr::InputRec;

/// `ir.pbc_type` of a box that is periodic in x and y.
const PBC_XY: i32 = 2;
/// `ir.pbc_type` without periodicity.
const PBC_NO: i32 = 1;
/// `ir.pbc_type` with a screw axis.
pub(crate) const PBC_SCREW: i32 = 3;
/// `ir.pbc_type` of a box that is periodic in all dimensions.
pub(crate) const PBC_XYZ: i32 = 0;
/// Half the width, in standard deviations of the positions, of the cells where nothing
/// bounds the system (`c_gridStdDevFactor`).
#[allow(clippy::excessive_precision)]
const GRID_STD_DEV_FACTOR: f32 = 1.732_050_807_57;

/// `numPbcDimensions`.
pub(crate) fn num_pbc_dimensions(ir: &InputRec) -> GmxResult<usize> {
    match ir.pbc_type {
        PBC_XYZ | PBC_SCREW => Ok(3),
        PBC_XY => Ok(2),
        PBC_NO => Ok(0),
        other => Err(GmxError::InvalidInput(format!("periodicity {other}"))),
    }
}

/// `inputrec2nboundeddim`: the dimensions in which the box or walls bound the system.
pub(crate) fn num_bounded_dimensions(ir: &InputRec) -> GmxResult<usize> {
    if ir.pbc_type == PBC_XY && ir.nwall == 2 { Ok(3) } else { num_pbc_dimensions(ir) }
}

/// The unit cell of a decomposition (`gmx_ddbox_t`).
#[derive(Debug, Clone, PartialEq)]
pub struct UnitCell {
    /// Number of periodic dimensions.
    pub npbcdim: usize,
    /// Number of dimensions that the box or walls bound.
    pub nboundeddim: usize,
    /// The lower corner.
    pub box0: RVec,
    /// The size along each dimension.
    pub box_size: RVec,
    /// Whether the cell boundaries of a dimension are tilted.
    pub tric_dir: [bool; 3],
    /// Thickness of a slab of cells of a dimension over its width along that dimension.
    pub skew_fac: RVec,
    /// For each dimension, vectors in the tilted plane of its boundaries.
    pub v: [[RVec; 3]; 3],
    /// For each dimension the normal of its boundaries, of length `skew_fac`.
    pub normal: [RVec; 3],
}

impl UnitCell {
    /// The unit cell for a box and, where the box does not bound the system, the positions
    /// `x` (`set_ddbox_MpiComm`, `get_ddbox`). With the numbers of cells it is checked that
    /// they fit a triclinic box.
    ///
    /// # Errors
    /// `InvalidInput` for cells that cannot be made in this box, with upstream's text, and
    /// for an unknown periodicity.
    pub fn new(
        ir: &InputRec,
        b: &Matrix3,
        num_domains: Option<[i32; 3]>,
        x: &[RVec],
    ) -> GmxResult<Self> {
        let (npbcdim, nboundeddim) = (num_pbc_dimensions(ir)?, num_bounded_dimensions(ir)?);
        let mut cell = Self {
            npbcdim,
            nboundeddim,
            box0: [0.0; 3],
            box_size: [0.0; 3],
            tric_dir: [false; 3],
            skew_fac: [1.0; 3],
            v: [[[0.0; 3]; 3]; 3],
            normal: [[0.0; 3]; 3],
        };
        for d in 0..nboundeddim {
            cell.box_size[d] = b[d][d];
        }
        if nboundeddim < 3 {
            let (average, deviation) = average_and_deviation(x);
            for d in nboundeddim..3 {
                let b0 = average[d] - GRID_STD_DEV_FACTOR * deviation[d];
                let b1 = average[d] + GRID_STD_DEV_FACTOR * deviation[d];
                cell.box0[d] = b0;
                cell.box_size[d] = b1 - b0;
            }
        }
        cell.set_tilt(num_domains, b)?;
        Ok(cell)
    }

    /// `set_tric_dir`.
    fn set_tilt(&mut self, num_domains: Option<[i32; 3]>, b: &Matrix3) -> GmxResult<()> {
        for d in 0..3 {
            self.tric_dir[d] = false;
            for j in d + 1..self.npbcdim {
                if b[j][d] != 0.0 {
                    self.tric_dir[d] = true;
                    if let Some(n) = num_domains
                        && n[j] > 1
                        && n[d] == 1
                    {
                        return Err(GmxError::InvalidInput(format!(
                            "Domain decomposition has not been implemented for box vectors \
                             that have non-zero components in directions that do not use \
                             domain decomposition: ncells = {} {} {}, box vector[{}] = {:.6} \
                             {:.6} {:.6}",
                            n[0],
                            n[1],
                            n[2],
                            j + 1,
                            b[j][0],
                            b[j][1],
                            b[j][2]
                        )));
                    }
                }
            }
            if !self.tric_dir[d] {
                self.skew_fac[d] = 1.0;
                for i in 0..3 {
                    self.v[d][i] = [0.0; 3];
                    self.v[d][i][i] = 1.0;
                }
                self.normal[d] = [0.0; 3];
                self.normal[d][d] = 1.0;
                continue;
            }
            // Vectors that are perpendicular to the tilted plane of this dimension, with a
            // diagonal of 1.
            let mut inv_skew_fac2 = 1.0_f32;
            if d < 2 {
                let v = &mut self.v[d];
                let scale = 1.0 / b[d + 1][d + 1];
                v[d + 1] = b[d + 1].map(|c| scale * c);
                for i in 0..d {
                    v[d + 1][i] = 0.0;
                }
                inv_skew_fac2 += v[d + 1][d] * v[d + 1][d];
                if d == 0 {
                    let scale = 1.0 / b[2][2];
                    v[2] = b[2].map(|c| scale * c);
                    // Shifted along the other one until the y component is zero.
                    let dep = v[2][1] / v[1][1];
                    for i in 0..3 {
                        v[2][i] -= dep * v[1][i];
                    }
                    inv_skew_fac2 += v[2][0] * v[2][0];
                    let (a, c) = (v[1], v[2]);
                    self.normal[d] = [
                        a[1] * c[2] - a[2] * c[1],
                        a[2] * c[0] - a[0] * c[2],
                        a[0] * c[1] - a[1] * c[0],
                    ];
                } else {
                    // The cross product with (1, 0, 0).
                    self.normal[d] = [0.0, v[d + 1][2], -v[d + 1][1]];
                }
            }
            self.skew_fac[d] = (1.0 / f64::from(inv_skew_fac2.sqrt())) as f32;
            let n = self.normal[d];
            let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let dep = self.skew_fac[d] / length;
            self.normal[d] = n.map(|c| dep * c);
        }
        Ok(())
    }
}

/// `calc_pos_av_stddev`, on one rank.
fn average_and_deviation(x: &[RVec]) -> (RVec, RVec) {
    let (mut s1, mut s2) = ([0.0_f64; 3], [0.0_f64; 3]);
    for coord in x {
        for d in 0..3 {
            s1[d] += f64::from(coord[d]);
            s2[d] += f64::from(coord[d] * coord[d]);
        }
    }
    let inverse = 1.0 / x.len() as f64;
    let (mut average, mut deviation) = ([0.0_f32; 3], [0.0_f32; 3]);
    for d in 0..3 {
        let (m1, m2) = (inverse * s1[d], inverse * s2[d]);
        average[d] = m1 as f32;
        deviation[d] = (m2 - m1 * m1).sqrt() as f32;
    }
    (average, deviation)
}
