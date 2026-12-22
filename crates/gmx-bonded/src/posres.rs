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
// Ported from: src/gromacs/listed_forces/position_restraints.cpp @ ee69e670

//! Position restraints and flat-bottomed position restraints.
//!
//! Unlike the other listed interactions they act on absolute coordinates: the distance to
//! the reference position is taken with the full periodic treatment and the virial is
//! computed here, not from shift forces. Only its diagonal is non-zero.

use crate::kernels::u;
use gmx_core::pbc::{Pbc, PbcType, num_pbc_dimensions};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_topology::IParams;

/// How reference positions follow the box (`RefCoordScaling`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RefCoordScaling {
    /// They do not.
    #[default]
    No,
    /// They are stored relative to the box and scale with it.
    All,
    /// The centre of mass of the reference positions scales with the box.
    Com,
}

impl RefCoordScaling {
    /// Converts the value stored in a run input file.
    #[must_use]
    pub fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::No),
            1 => Some(Self::All),
            2 => Some(Self::Com),
            _ => None,
        }
    }
}

/// What the reference positions are relative to.
#[derive(Debug, Clone, Copy)]
pub struct RestraintFrame<'a> {
    /// Full periodic boundary conditions, also when molecules are whole.
    pub pbc: &'a Pbc,
    /// The kind of periodicity `pbc` was made for.
    pub pbc_type: PbcType,
    /// The box `pbc` was made for.
    pub box_: &'a Matrix3,
    /// Scaling of the reference positions.
    pub scaling: RefCoordScaling,
    /// Centres of mass of the reference positions in box units, state A, one per group.
    pub com_a: &'a [RVec],
    /// The same for state B.
    pub com_b: &'a [RVec],
    /// Centre-of-mass group of each atom; empty when all are in group 0.
    pub com_group: &'a [u16],
}

impl RestraintFrame<'_> {
    fn scaled_com(&self, com: &[RVec], npbcdim: usize) -> Vec<RVec> {
        if self.scaling != RefCoordScaling::Com {
            return Vec::new();
        }
        com.iter()
            .map(|c| {
                let mut s = [0.0_f32; 3];
                for m in 0..npbcdim {
                    for d in m..npbcdim {
                        s[m] += c[d] * self.box_[d][m];
                    }
                }
                s
            })
            .collect()
    }

    fn com_of(&self, scaled: &[RVec], atom: usize) -> GmxResult<RVec> {
        if self.scaling != RefCoordScaling::Com {
            return Ok([0.0; 3]);
        }
        let group = if self.com_group.is_empty() {
            0
        } else {
            usize::from(*self.com_group.get(atom).ok_or_else(|| {
                GmxError::InvalidInput(format!("atom {atom} has no centre-of-mass group"))
            })?)
        };
        scaled.get(group).copied().ok_or_else(|| {
            GmxError::InvalidInput(format!("no reference centre of mass for group {group}"))
        })
    }

    /// `posres_dx`: returns dx, rdist and dpdl.
    fn dx(
        &self,
        x: RVec,
        pos0: [RVec; 2],
        com: [RVec; 2],
        lambda: f32,
        npbcdim: usize,
    ) -> [RVec; 3] {
        let l1 = one_minus(lambda);
        let (mut pos, mut rdist, mut dpdl) = ([0.0_f32; 3], [0.0_f32; 3], [0.0_f32; 3]);
        for m in 0..3 {
            let (mut a, mut b) = (pos0[0][m], pos0[1][m]);
            let reference;
            if m < npbcdim && self.scaling == RefCoordScaling::No {
                reference = 0.0;
                rdist[m] = l1 * a + lambda * b;
                dpdl[m] = b - a;
            } else if m < npbcdim && self.scaling == RefCoordScaling::Com {
                reference = l1 * com[0][m] + lambda * com[1][m];
                rdist[m] = l1 * a + lambda * b;
                dpdl[m] = com[1][m] - com[0][m] + b - a;
            } else {
                if m < npbcdim {
                    // Box-relative coordinates are stored for the periodic dimensions.
                    a *= self.box_[m][m];
                    b *= self.box_[m][m];
                    for d in m + 1..npbcdim {
                        a += pos0[0][d] * self.box_[d][m];
                        b += pos0[1][d] * self.box_[d][m];
                    }
                }
                reference = l1 * a + lambda * b;
                rdist[m] = 0.0;
                dpdl[m] = b - a;
            }
            // With the reference alone we could be up to half a box vector wrong.
            pos[m] = reference + rdist[m];
        }
        [self.pbc.dx(x, pos), rdist, dpdl]
    }
}

/// `1.0 - lambda`, evaluated in double as upstream.
fn one_minus(lambda: f32) -> f32 {
    (1.0 - f64::from(lambda)) as f32
}

fn check(iatoms: &[i32], num_params: usize, num_atoms: usize) -> GmxResult<()> {
    let ok = iatoms.len().is_multiple_of(2)
        && iatoms.chunks_exact(2).all(|e| {
            usize::try_from(e[0]).is_ok_and(|t| t < num_params)
                && usize::try_from(e[1]).is_ok_and(|a| a < num_atoms)
        });
    if ok {
        Ok(())
    } else {
        Err(GmxError::InvalidInput("a position restraint refers to a missing atom or type".into()))
    }
}

/// `posres`: harmonic position restraints.
///
/// `iatoms` holds `index, atom` per restraint and `iparams` the parameters of each
/// restraint. With `forces`, the forces and the diagonal of the virial are added to it.
/// dV/dλ is added to `dvdlambda`; the energy is returned.
///
/// # Errors
/// `InvalidInput` for indices or parameters that do not fit, or a missing centre of mass.
pub fn position_restraints(
    iatoms: &[i32],
    iparams: &[IParams],
    x: &[RVec],
    mut forces: Option<(&mut [RVec], &mut RVec)>,
    frame: &RestraintFrame,
    lambda: f32,
    dvdlambda: &mut f32,
) -> GmxResult<f32> {
    let num_forces = forces.as_ref().map_or(x.len(), |(f, _)| f.len());
    check(iatoms, iparams.len(), x.len().min(num_forces))?;
    let npbcdim = num_pbc_dimensions(frame.pbc_type)? as usize;
    let com_a = frame.scaled_com(frame.com_a, npbcdim);
    let com_b = frame.scaled_com(frame.com_b, npbcdim);
    let l1 = one_minus(lambda);
    let mut vtot = 0.0_f32;
    for e in iatoms.chunks_exact(2) {
        let ai = u(e[1]);
        let IParams::PositionRestraint { pos0_a, fc_a, pos0_b, fc_b } = iparams[u(e[0])] else {
            return Err(GmxError::InvalidInput("not position restraint parameters".into()));
        };
        let com = [frame.com_of(&com_a, ai)?, frame.com_of(&com_b, ai)?];
        let [dx, rdist, dpdl] = frame.dx(x[ai], [pos0_a, pos0_b], com, lambda, npbcdim);
        for m in 0..3 {
            let kk = l1 * fc_a[m] + lambda * fc_b[m];
            let fm = -kk * dx[m];
            let dxm = f64::from(dx[m]);
            vtot = (f64::from(vtot) + 0.5 * f64::from(kk) * dxm * dxm) as f32;
            *dvdlambda = (f64::from(*dvdlambda)
                + (0.5 * f64::from(fc_b[m] - fc_a[m]) * dxm * dxm + f64::from(fm * dpdl[m])))
                as f32;
            if let Some((f, virial)) = &mut forces {
                f[ai][m] += fm;
                // The distance included rdist.
                virial[m] = (f64::from(virial[m])
                    - 0.5 * f64::from(dx[m] + rdist[m]) * f64::from(fm))
                    as f32;
            }
        }
    }
    Ok(vtot)
}

/// Half of `kk` times the square of `d`, rounded once.
fn half_k_sq(kk: f32, d: f32) -> f32 {
    (0.5 * f64::from(kk) * f64::from(d * d)) as f32
}

/// `do_fbposres_cylinder`: the axis is along `axis`.
fn cylinder(axis: usize, dx: RVec, rfb: f32, kk: f32, invert: bool) -> (f32, RVec) {
    let mut fm = [0.0_f32; 3];
    let rfb2 = rfb * rfb;
    let mut dr2 = 0.0_f32;
    for d in (0..3).filter(|&d| d != axis) {
        dr2 += dx[d] * dx[d];
    }
    if !(dr2 > 0.0 && ((dr2 > rfb2 && !invert) || (dr2 < rfb2 && invert))) {
        return (0.0, fm);
    }
    let dr = dr2.sqrt();
    let invdr = (1.0 / f64::from(dr)) as f32;
    for d in (0..3).filter(|&d| d != axis) {
        // Towards the axis.
        fm[d] = -kk * (dr - rfb) * dx[d] * invdr;
    }
    (half_k_sq(kk, dr - rfb), fm)
}

/// The potential and force of one flat-bottomed restraint of the given geometry.
fn flat_bottomed(geom: i32, dx: RVec, r: f32, kk: f32) -> (f32, RVec) {
    // A negative radius pushes the particle out of the volume.
    let invert = r < 0.0;
    let rfb2 = r * r;
    let rfb = if invert { -r } else { r };
    let mut fm = [0.0_f32; 3];
    match geom {
        1 => {
            let dr2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
            if dr2 > 0.0 && ((dr2 > rfb2 && !invert) || (dr2 < rfb2 && invert)) {
                let dr = dr2.sqrt();
                let fact = -kk * (dr - rfb) / dr;
                (half_k_sq(kk, dr - rfb), dx.map(|v| fact * v))
            } else {
                (0.0, fm)
            }
        }
        // Geometry 2 is the older name of the cylinder along z.
        2 | 8 => cylinder(2, dx, rfb, kk, invert),
        6 => cylinder(0, dx, rfb, kk, invert),
        7 => cylinder(1, dx, rfb, kk, invert),
        3..=5 => {
            let d = (geom - 3) as usize;
            let dr = dx[d];
            if (dr > rfb && !invert) || (0.0 < dr && dr < rfb && invert) {
                fm[d] = -kk * (dr - rfb);
                (half_k_sq(kk, dr - rfb), fm)
            } else if (dr < -rfb && !invert) || (-rfb < dr && dr < 0.0 && invert) {
                fm[d] = -kk * (dr + rfb);
                (half_k_sq(kk, dr + rfb), fm)
            } else {
                (0.0, fm)
            }
        }
        // No force for an unknown geometry, as upstream.
        _ => (0.0, fm),
    }
}

/// `fbposres`: flat-bottomed position restraints; they have no B state.
///
/// Forces and the diagonal of the virial are added to `f` and `virial`; the energy is
/// returned.
///
/// # Errors
/// As [`position_restraints`].
pub fn flat_bottomed_position_restraints(
    iatoms: &[i32],
    iparams: &[IParams],
    x: &[RVec],
    f: &mut [RVec],
    virial: &mut RVec,
    frame: &RestraintFrame,
) -> GmxResult<f32> {
    check(iatoms, iparams.len(), x.len().min(f.len()))?;
    let npbcdim = num_pbc_dimensions(frame.pbc_type)? as usize;
    let com = frame.scaled_com(frame.com_a, npbcdim);
    let mut vtot = 0.0_f32;
    for e in iatoms.chunks_exact(2) {
        let ai = u(e[1]);
        let IParams::FlatBottomPositionRestraint { pos0, r, k, geom } = iparams[u(e[0])] else {
            return Err(GmxError::InvalidInput("not flat-bottomed restraint parameters".into()));
        };
        let c = frame.com_of(&com, ai)?;
        let [dx, rdist, _] = frame.dx(x[ai], [pos0, pos0], [c, c], 0.0, npbcdim);
        let (v, fm) = flat_bottomed(geom, dx, r, k);
        vtot += v;
        for m in 0..3 {
            f[ai][m] += fm[m];
            virial[m] = (f64::from(virial[m])
                - 0.5 * f64::from(dx[m] + rdist[m]) * f64::from(fm[m]))
                as f32;
        }
    }
    Ok(vtot)
}
