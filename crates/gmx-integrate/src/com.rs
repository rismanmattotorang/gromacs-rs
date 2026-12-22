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
// Ported from: src/gromacs/mdlib/vcm.cpp @ ee69e670

//! Removal of centre-of-mass motion (`vcm.cpp`).
//!
//! In a step: [`ComRemoval::accumulate`] sums momenta and masses,
//! [`ComRemoval::process`] turns them into velocities, and [`ComRemoval::remove`]
//! subtracts these from the atoms.

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

use crate::coupling::det;
use crate::coupling::pressure::Freeze;
use crate::coupling::temperature::check_groups;
use crate::leapfrog::bad;

/// `ComRemovalAlgorithm`, in the order of the run input file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComRemovalMode {
    /// Translation.
    Linear,
    /// Translation and rotation.
    Angular,
    /// Nothing.
    No,
    /// Translation, with a correction of the positions for a constant acceleration
    /// since the last removal.
    LinearAccelerationCorrection,
}

/// Sums and velocities of one group.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ComGroup {
    /// Three times the number of atoms.
    pub ndf: f32,
    /// Mass.
    pub mass: f32,
    /// Momentum.
    pub p: RVec,
    /// Velocity of the centre of mass.
    pub v: RVec,
    /// Centre of mass (before [`ComRemoval::process`]: times the mass).
    pub x: RVec,
    /// Angular momentum.
    pub j: RVec,
    /// Angular velocity.
    pub w: RVec,
    /// Σ m x xᵀ, not the tensor of inertia itself.
    pub inertia: Matrix3,
}

/// A group whose centre of mass moves faster than expected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComWarning {
    /// The group.
    pub group: usize,
    /// Set to the temperature (K, without the Boltzmann constant) of its motion if above 1.
    pub temperature: Option<f32>,
    /// Set to the energy of its rotation (kJ/mol) if above 1; angular mode only.
    pub rotation: Option<f32>,
}

/// Number of dimensions in which the centre of mass moves freely (`ndof_com`); with a
/// screw boundary, 1. `slab_with_walls` stands for `pbc = xy` with walls.
#[must_use]
pub fn com_dimensions(slab_with_walls: bool, screw: bool) -> usize {
    match (screw, slab_with_walls) {
        (true, _) => 1,
        (false, true) => 2,
        (false, false) => 3,
    }
}

/// State of the removal (`t_vcm`).
#[derive(Debug, Clone, PartialEq)]
pub struct ComRemoval {
    mode: ComRemovalMode,
    ndim: usize,
    time_step: f32,
    /// The groups, and at the end the rest group, whose motion is not removed.
    groups: Vec<ComGroup>,
}

fn cprod(a: &RVec, b: &RVec) -> RVec {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn add_inertia(x: &RVec, m: f32, i: &mut Matrix3) {
    let (xy, xz, yz) = (x[0] * x[1] * m, x[0] * x[2] * m, x[1] * x[2] * m);
    for d in 0..3 {
        i[d][d] += x[d] * x[d] * m;
    }
    for ((a, b), c) in [((0, 1), xy), ((0, 2), xz), ((1, 2), yz)] {
        i[a][b] += c;
        i[b][a] += c;
    }
}

/// Inverse of any matrix (`invertMatrix`).
fn invert(s: &Matrix3) -> GmxResult<Matrix3> {
    let determinant = det(s);
    let c = 1.0 / determinant;
    if c.abs() <= 1.0e-24 || c.abs() >= 1.0e24 {
        return Err(GmxError::Range(format!(
            "Can not invert matrix, determinant = {determinant:e}"
        )));
    }
    Ok([
        [
            c * (s[1][1] * s[2][2] - s[2][1] * s[1][2]),
            -c * (s[0][1] * s[2][2] - s[2][1] * s[0][2]),
            c * (s[0][1] * s[1][2] - s[1][1] * s[0][2]),
        ],
        [
            -c * (s[1][0] * s[2][2] - s[2][0] * s[1][2]),
            c * (s[0][0] * s[2][2] - s[2][0] * s[0][2]),
            -c * (s[0][0] * s[1][2] - s[1][0] * s[0][2]),
        ],
        [
            c * (s[1][0] * s[2][1] - s[2][0] * s[1][1]),
            -c * (s[0][0] * s[2][1] - s[2][0] * s[0][1]),
            c * (s[0][0] * s[1][1] - s[1][0] * s[0][1]),
        ],
    ])
}

/// Inverse of the tensor of inertia that belongs to Σ m x xᵀ (`get_minv`).
fn inverse_inertia(a: &Matrix3) -> GmxResult<Matrix3> {
    let mut t = [
        [a[1][1] + a[2][2], -a[0][1], -a[0][2]],
        [-a[0][1], a[0][0] + a[2][2], -a[1][2]],
        [-a[0][2], -a[1][2], a[0][0] + a[1][1]],
    ];
    let mean = f64::from((t[0][0] + t[1][1] + t[2][2]) / 3.0);
    if mean == 0.0 {
        return Err(bad("Can not stop center of mass: maybe 2dimensional system"));
    }
    let factor = 1.0 / mean;
    let scale = |m: &mut Matrix3| {
        m.iter_mut().flatten().for_each(|c| *c = (f64::from(*c) * factor) as f32);
    };
    scale(&mut t);
    let mut inverse = invert(&t)?;
    scale(&mut inverse);
    Ok(inverse)
}

impl ComRemoval {
    /// Removal in the first `ndim` dimensions (see [`com_dimensions`]) every `nstcomm`
    /// steps of `dt`, for `ngroups` groups. `group_of_atom` is the group of every atom of
    /// the system, `ngroups` for the rest group.
    ///
    /// # Errors
    /// `InvalidInput` for a group out of range or a number of dimensions other than 1 to
    /// 3, and for angular removal in fewer than three dimensions.
    pub fn new(
        mode: ComRemovalMode,
        ndim: usize,
        nstcomm: i32,
        dt: f64,
        ngroups: usize,
        group_of_atom: &[u16],
    ) -> GmxResult<Self> {
        let mode = if nstcomm > 0 { mode } else { ComRemovalMode::No };
        if !(1..=3).contains(&ndim) || (mode == ComRemovalMode::Angular && ndim < 3) {
            return Err(bad("Can not have angular comm removal in fewer than three dimensions"));
        }
        let mut groups = vec![ComGroup::default(); ngroups + 1];
        check_groups(groups.len(), group_of_atom, group_of_atom.len())?;
        for &g in group_of_atom {
            groups[usize::from(g)].ndf += 3.0;
        }
        Ok(Self { mode, ndim, time_step: (f64::from(nstcomm) * dt) as f32, groups })
    }

    /// The groups; the last one is the rest group.
    #[must_use]
    pub fn groups(&self) -> &[ComGroup] {
        &self.groups
    }

    /// Sums mass and momentum of each group, and angular momentum and inertia in angular
    /// mode, where `x` is read (`calc_vcm_grp`). `index` may be empty.
    ///
    /// # Errors
    /// `InvalidInput` when arrays do not match.
    pub fn accumulate(
        &mut self,
        mass: &[f32],
        index: &[u16],
        x: &[RVec],
        v: &[RVec],
    ) -> GmxResult<()> {
        if self.mode == ComRemovalMode::No {
            return Ok(());
        }
        let angular = self.mode == ComRemovalMode::Angular;
        check_groups(self.groups.len(), index, v.len())?;
        if mass.len() < v.len() || (angular && x.len() < v.len()) {
            return Err(bad("centre-of-mass removal: arrays of different lengths"));
        }
        for g in &mut self.groups {
            *g = ComGroup { ndf: g.ndf, v: g.v, ..ComGroup::default() };
        }
        for (n, v) in v.iter().enumerate() {
            let m0 = mass[n];
            let g = &mut self.groups[index.get(n).map_or(0, |&g| usize::from(g))];
            g.mass += m0;
            for d in 0..3 {
                g.p[d] += m0 * v[d];
            }
            if angular {
                let j0 = cprod(&x[n], v);
                for d in 0..3 {
                    g.j[d] += m0 * j0[d];
                    g.x[d] += m0 * x[n][d];
                }
                add_inertia(&x[n], m0, &mut g.inertia);
            }
        }
        Ok(())
    }

    /// Computes the velocities to remove (`process_and_check_cm_grp`). Returns the groups
    /// that moved fast; upstream logs them, those that rotate only when the integrator
    /// conserves momentum.
    ///
    /// # Errors
    /// `InvalidInput` or `Range` when the inertia of a group cannot be inverted, for
    /// example for atoms on a line.
    pub fn process(&mut self) -> GmxResult<Vec<ComWarning>> {
        let mut warnings = Vec::new();
        if self.mode == ComRemovalMode::No {
            return Ok(warnings);
        }
        let angular = self.mode == ComRemovalMode::Angular;
        let ngroups = self.groups.len() - 1;
        for (group, g) in self.groups[..ngroups].iter_mut().enumerate() {
            let tm = g.mass;
            if tm == 0.0 {
                continue;
            }
            let tm_1 = (1.0 / f64::from(tm)) as f32;
            g.v = g.p.map(|p| tm_1 * p);
            if angular {
                g.x = g.x.map(|x| x * tm_1);
                // What the motion of the centre of mass adds to both tensors.
                let j_com = cprod(&g.x, &g.v);
                let mut i_com = [[0.0; 3]; 3];
                add_inertia(&g.x, tm, &mut i_com);
                for d in 0..3 {
                    g.j[d] -= tm * j_com[d];
                    for n in 0..3 {
                        g.inertia[d][n] -= i_com[d][n];
                    }
                }
                let inverse = inverse_inertia(&g.inertia)?;
                g.w = inverse.map(|r| r[0] * g.j[0] + r[1] * g.j[1] + r[2] * g.j[2]);
            }
            if g.ndf > 0.0 {
                let mut ekin = 0.0_f32;
                for v in &g.v[..self.ndim] {
                    ekin += v * v;
                }
                ekin = (f64::from(ekin) * (0.5 * f64::from(tm))) as f32;
                let temperature = Some(2.0 * ekin / g.ndf).filter(|&t| t > 1.0);
                let rotation = if angular {
                    let e = g.j[0] * g.w[0] + g.j[1] * g.w[1] + g.j[2] * g.w[2];
                    Some((0.5 * f64::from(e)) as f32).filter(|&e| e > 1.0)
                } else {
                    None
                };
                if temperature.is_some() || rotation.is_some() {
                    warnings.push(ComWarning { group, temperature, rotation });
                }
            }
        }
        Ok(warnings)
    }

    /// Subtracts the motion from the velocities (`do_stopcm_grp`).
    ///
    /// Angular mode needs `x`. With acceleration correction, `x` is corrected too; pass
    /// `None` at the start of a run. Only the translation in the other two modes respects
    /// the freeze groups, as upstream.
    ///
    /// # Errors
    /// `InvalidInput` when arrays do not match or `x` is missing.
    pub fn remove(
        &self,
        index: &[u16],
        freeze: Option<&Freeze<'_>>,
        x: Option<&mut [RVec]>,
        v: &mut [RVec],
    ) -> GmxResult<()> {
        if self.mode == ComRemovalMode::No {
            return Ok(());
        }
        check_groups(self.groups.len(), index, v.len())?;
        if let Some(f) = freeze {
            check_groups(f.dims.len(), f.groups, v.len())?;
        }
        if x.as_ref().is_some_and(|x| x.len() < v.len()) {
            return Err(bad("centre-of-mass removal: arrays of different lengths"));
        }
        let group_of = |n: usize| &self.groups[index.get(n).map_or(0, |&g| usize::from(g))];
        let x = match (self.mode, x) {
            (ComRemovalMode::LinearAccelerationCorrection, Some(x)) => {
                let factor = (0.5 * f64::from(self.time_step)) as f32;
                for (n, (x, v)) in x.iter_mut().zip(v).enumerate() {
                    let com = group_of(n).v;
                    for d in 0..self.ndim {
                        x[d] -= com[d] * factor;
                        v[d] -= com[d];
                    }
                }
                return Ok(());
            }
            (ComRemovalMode::Angular, None) => {
                return Err(bad("Need x to compute angular momentum correction"));
            }
            (ComRemovalMode::Angular, Some(x)) => Some(&*x),
            _ => None,
        };
        for (n, v) in v.iter_mut().enumerate() {
            let com = group_of(n);
            let frozen = freeze
                .map_or([false; 3], |f| f.dims[f.groups.get(n).map_or(0, |&g| usize::from(g))]);
            for d in 0..self.ndim {
                if !frozen[d] {
                    v[d] -= com.v[d];
                }
            }
            if let Some(x) = x {
                let dx = [x[n][0] - com.x[0], x[n][1] - com.x[1], x[n][2] - com.x[2]];
                let dv = cprod(&com.w, &dx);
                for d in 0..3 {
                    v[d] -= dv[d];
                }
            }
        }
        Ok(())
    }
}
