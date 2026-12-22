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
// Ported from: src/gromacs/listed_forces/restcbt.cpp, src/gromacs/listed_forces/bonded.cpp @ ee69e670

//! Restricted bending, restricted torsion and combined bending-torsion potentials
//! (`restcbt.cpp` and the kernels `restrangles`, `restrdihs`, `cbtdihs`).
//!
//! None of the three has a perturbed state: λ and dV/dλ are not used, as upstream.

use crate::kernels::{Ctx, bad_params, d, invsqrt, u};
use gmx_core::math::dot;
use gmx_core::pbc::CENTRAL_SHIFT_INDEX;
use gmx_core::units::DEG2RAD;
use gmx_core::{GmxResult, RVec};
use gmx_topology::IParams;

const REAL_EPS: f32 = f32::EPSILON;

/// `restrangles`.
pub(crate) fn restrangles(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(4) {
        let IParams::Harmonic { r_a, kr_a, .. } = ip[u(e[0])] else {
            return Err(bad_params("restrangles"));
        };
        let a = [u(e[1]), u(e[2]), u(e[3])];
        let t1 = c.dx(a[0], a[1]).1;
        let (ante, _) = c.dx(a[1], a[0]);
        let (post, t2) = c.dx(a[2], a[1]);

        // compute_factors_restangles: double precision throughout, except the products of
        // the difference vectors.
        let k = d(kr_a);
        let theta_equil = std::f64::consts::PI - d(r_a) * DEG2RAD;
        let cos_equil = theta_equil.cos();
        let c_ante = d(dot(ante, ante));
        let c_cros = d(dot(ante, post));
        let c_post = d(dot(post, post));
        let norm = 1.0 / (c_ante * c_post).sqrt();
        let cos_theta = c_cros * norm;
        let sine_sq = 1.0 - cos_theta * cos_theta;
        let ratio_ante = c_cros / c_ante;
        let ratio_post = c_cros / c_post;
        let delta = cos_theta - cos_equil;
        let term = 1.0 - cos_theta * cos_equil;
        let prefactor = -k * delta * norm * term / (sine_sq * sine_sq);
        let v = (k * 0.5 * delta * delta / sine_sq) as f32;

        let mut f_i = [0.0_f32; 3];
        let mut f_j = [0.0_f32; 3];
        let mut f_k = [0.0_f32; 3];
        for m in 0..3 {
            let (da, dp) = (d(ante[m]), d(post[m]));
            f_i[m] = (prefactor * (ratio_ante * da - dp)) as f32;
            f_j[m] = (prefactor * ((ratio_post + 1.0) * dp - (ratio_ante + 1.0) * da)) as f32;
            f_k[m] = (prefactor * (da - ratio_post * dp)) as f32;
        }
        vtot += v;
        c.spread_angle(a, [t1, t2], f_i, f_j, f_k);
    }
    Ok(vtot)
}

/// Scalar products of the three bond vectors of a dihedral and what follows from them.
struct Products {
    self_ante: f32,
    self_crnt: f32,
    self_post: f32,
    cros_ante: f32,
    cros_acrs: f32,
    cros_post: f32,
    c_prod: f32,
    d_ante: f32,
    d_post: f32,
}

impl Products {
    fn new(ante: RVec, crnt: RVec, post: RVec) -> Self {
        let self_ante = dot(ante, ante);
        let self_crnt = dot(crnt, crnt);
        let self_post = dot(post, post);
        let cros_ante = dot(ante, crnt);
        let cros_acrs = dot(ante, post);
        let cros_post = dot(crnt, post);
        let c_prod = cros_ante * cros_post - self_crnt * cros_acrs;
        let mut d_ante = self_ante * self_crnt - cros_ante * cros_ante;
        let mut d_post = self_post * self_crnt - cros_post * cros_post;
        // Three aligned beads give values close to zero. (NaN stays NaN, as upstream.)
        if d_ante < REAL_EPS {
            d_ante = REAL_EPS;
        }
        if d_post < REAL_EPS {
            d_post = REAL_EPS;
        }
        Self {
            self_ante,
            self_crnt,
            self_post,
            cros_ante,
            cros_acrs,
            cros_post,
            c_prod,
            d_ante,
            d_post,
        }
    }

    /// The `factor_phi_*` of the four atoms, each for (ante, crnt, post).
    fn phi_factors(&self) -> [[f32; 3]; 4] {
        let ra = self.c_prod / self.d_ante;
        let rp = self.c_prod / self.d_post;
        let p = self;
        [
            [ra * p.self_crnt, -p.cros_post - ra * p.cros_ante, p.self_crnt],
            [
                -p.cros_post - ra * (p.self_crnt + p.cros_ante),
                (d(p.cros_post)
                    + d(p.cros_acrs) * 2.0
                    + d(ra * (p.self_ante + p.cros_ante))
                    + d(rp * p.self_post)) as f32,
                -(p.cros_ante + p.self_crnt) - rp * p.cros_post,
            ],
            [
                p.cros_post + p.self_crnt + ra * p.cros_ante,
                (-(d(p.cros_ante) + d(p.cros_acrs) * 2.0)
                    - d(ra * p.self_ante)
                    - d(rp * (p.self_post + p.cros_post))) as f32,
                p.cros_ante + rp * (p.self_crnt + p.cros_post),
            ],
            [-p.self_crnt, p.cros_ante + rp * p.cros_post, -rp * p.self_crnt],
        ]
    }
}

/// `prefactor * (f0 * ante + f1 * crnt + f2 * post)` per component.
#[inline]
fn combine(prefactor: f32, fac: [f32; 3], ante: RVec, crnt: RVec, post: RVec) -> RVec {
    core::array::from_fn(|m| prefactor * (fac[0] * ante[m] + fac[1] * crnt[m] + fac[2] * post[m]))
}

/// The difference vectors both dihedral kernels use, with the shifts of the outer atoms.
fn differences(c: &Ctx, a: [usize; 4]) -> ([RVec; 3], usize, usize) {
    let t1 = c.dx(a[0], a[1]).1;
    let (ante, _) = c.dx(a[1], a[0]);
    let (crnt, t2) = c.dx(a[2], a[1]);
    let (post, _) = c.dx(a[3], a[2]);
    ([ante, crnt, post], t1, t2)
}

/// `restrdihs`.
pub(crate) fn restrdihs(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(5) {
        let IParams::ProperDihedral { phi_a, cp_a, .. } = ip[u(e[0])] else {
            return Err(bad_params("restrdihs"));
        };
        let a = [u(e[1]), u(e[2]), u(e[3]), u(e[4])];
        let ([ante, crnt, post], t1, t2) = differences(c, a);

        // compute_factors_restrdihs
        let phi0 = (d(phi_a) * DEG2RAD) as f32;
        let cos_phi0 = phi0.cos();
        let p = Products::new(ante, crnt, post);
        let norm_phi = invsqrt(p.d_ante * p.d_post);
        let cos_phi = p.c_prod * norm_phi;
        let mut sine_sq = (1.0 - d(cos_phi * cos_phi)) as f32;
        if sine_sq < 0.0 {
            sine_sq = 0.0;
        }
        let delta = cos_phi - cos_phi0;
        let term = 1.0 - cos_phi * cos_phi0;
        let prefactor = -cp_a * delta * norm_phi * term / (sine_sq * sine_sq);
        let v = (d(cp_a) * 0.5 * d(delta) * d(delta) / d(sine_sq)) as f32;

        let f = p.phi_factors().map(|fac| combine(prefactor, fac, ante, crnt, post));
        vtot += v;
        c.spread_dihedral(a, [t1, t2], &f);
    }
    Ok(vtot)
}

/// `cbtdihs`.
pub(crate) fn cbtdihs(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(5) {
        let IParams::CombinedBendingTorsion { cbtc_a: k, .. } = ip[u(e[0])] else {
            return Err(bad_params("cbtdihs"));
        };
        let a = [u(e[1]), u(e[2]), u(e[3]), u(e[4])];
        let ([ante, crnt, post], t1, t2) = differences(c, a);

        // compute_factors_cbtdihs, part 1: common factors.
        let p = Products::new(ante, crnt, post);
        let norm_phi = invsqrt(p.d_ante * p.d_post);
        let norm_theta_ante = invsqrt(p.self_ante * p.self_crnt);
        let norm_theta_post = invsqrt(p.self_crnt * p.self_post);
        let cos_phi = p.c_prod * norm_phi;
        let cos_ante = p.cros_ante * norm_theta_ante;
        let cos_post = p.cros_post * norm_theta_post;
        let mut sq_ante = 1.0 - cos_ante * cos_ante;
        let mut sq_post = 1.0 - cos_post * cos_post;
        if sq_ante < 0.0 {
            sq_ante = 0.0;
        }
        if sq_post < 0.0 {
            sq_post = 0.0;
        }
        let sin_ante = sq_ante.sqrt();
        let sin_post = sq_post.sqrt();
        let r = cos_phi;
        let r2 = r * r;
        let poly = k[1] + k[2] * r + k[3] * r2 + k[4] * (r * r2) + k[5] * (r * (r * r2));

        // Part 2: derivatives with respect to the dihedral angle.
        let dpoly = d(k[2])
            + d(k[3]) * 2.0 * d(cos_phi)
            + d(k[4]) * 3.0 * d(r2)
            + d(4.0 * k[5] * r * r * r);
        let prefactor_phi =
            (d(-k[0] * norm_phi) * dpoly * d(sq_ante) * d(sin_ante) * d(sq_post) * d(sin_post))
                as f32;
        let f_phi = p.phi_factors().map(|fac| combine(prefactor_phi, fac, ante, crnt, post));

        // Part 3: derivatives with respect to the first bending angle.
        let ratio_aa = p.cros_ante / p.self_ante;
        let ratio_ac = p.cros_ante / p.self_crnt;
        let pre_ante = (d(-k[0] * norm_theta_ante * poly)
            * -3.0
            * d(cos_ante)
            * d(sin_ante)
            * d(sq_post)
            * d(sin_post)) as f32;
        // Part 4: derivatives with respect to the second bending angle.
        let ratio_pc = p.cros_post / p.self_crnt;
        let ratio_pp = p.cros_post / p.self_post;
        let pre_post = (d(-k[0] * norm_theta_post * poly * sq_ante * sin_ante)
            * -3.0
            * d(cos_post)
            * d(sin_post)) as f32;

        let mut f = [[0.0_f32; 3]; 4];
        for m in 0..3 {
            let (da, dc, dp) = (ante[m], crnt[m], post[m]);
            let ante_i = pre_ante * (ratio_aa * da - dc);
            let ante_j =
                (d(pre_ante) * ((d(ratio_ac) + 1.0) * d(dc) - (d(ratio_aa) + 1.0) * d(da))) as f32;
            let ante_k = pre_ante * (da - ratio_ac * dc);
            let post_j = pre_post * (ratio_pc * dc - dp);
            let post_k =
                (d(pre_post) * ((d(ratio_pp) + 1.0) * d(dp) - (d(ratio_pc) + 1.0) * d(dc))) as f32;
            let post_l = pre_post * (dc - ratio_pp * dp);
            f[0][m] = f_phi[0][m] + ante_i;
            f[1][m] = f_phi[1][m] + ante_j + post_j;
            f[2][m] = f_phi[2][m] + ante_k + post_k;
            f[3][m] = f_phi[3][m] + post_l;
        }
        vtot += k[0] * poly * sq_ante * sin_ante * sq_post * sin_post;
        c.spread_dihedral(a, [t1, t2], &f);
    }
    Ok(vtot)
}

impl Ctx<'_> {
    /// Adds the four forces of a dihedral and their shift forces.
    pub(crate) fn spread_dihedral(&mut self, a: [usize; 4], t: [usize; 2], f: &[RVec; 4]) {
        for (&i, fi) in a.iter().zip(f) {
            for m in 0..3 {
                self.f[i][m] += fi[m];
            }
        }
        if self.virial {
            let t3 = if self.pbc.is_some() { self.dx(a[3], a[1]).1 } else { CENTRAL_SHIFT_INDEX };
            for (s, fi) in [t[0], CENTRAL_SHIFT_INDEX, t[1], t3].into_iter().zip(f) {
                for m in 0..3 {
                    self.fshift[s][m] += fi[m];
                }
            }
        }
    }
}
