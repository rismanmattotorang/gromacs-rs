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
// Ported from: src/gromacs/listed_forces/bonded.cpp @ ee69e670

//! Scalar kernels for bonds, angles and dihedrals (`bonded.cpp`).
//!
//! Every kernel walks an interaction list (`type, atom, atom, …`), adds forces to `f`,
//! shift forces to `fshift` when the virial is asked for, dV/dλ to `dvdlambda`, and
//! returns the potential energy of the list in single precision, as upstream does; the
//! caller accumulates the system-wide sums in double precision. That holds for dV/dλ and
//! the shift forces as well: they are single-precision accumulators of one list, so hand
//! in buffers per list (or per thread) and reduce them in `f64`.
//!
//! Floating-point evaluation follows the C++ source exactly: an expression that mixes a
//! `real` with a `double` constant is evaluated in `f64` here too, and operand order is
//! kept. The elementary functions (`acos`, `sin`, `cos`, `exp`, `log`, `atan2`) come from
//! the platform's C library on both sides, so equality is per machine.

use crate::tab::BondedTables;
use gmx_core::math::{cross, dot, sub};
use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS, Pbc};
use gmx_core::units::{DEG2RAD, ONE_4PI_EPS0};
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_topology::{CmapGrid, IParams, InteractionFunction};

/// What a kernel computes besides forces (`BondedKernelFlavor`, without the SIMD flavour).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    /// Forces only (`ForcesNoSimd`).
    Forces,
    /// Forces, shift forces for the virial, and energies (`ForcesAndVirialAndEnergy`).
    ForcesAndVirialAndEnergy,
    /// Forces and energies (`ForcesAndEnergy`).
    ForcesAndEnergy,
}

impl Flavor {
    pub(crate) const fn virial(self) -> bool {
        matches!(self, Self::ForcesAndVirialAndEnergy)
    }
    pub(crate) const fn energy(self) -> bool {
        matches!(self, Self::ForcesAndVirialAndEnergy | Self::ForcesAndEnergy)
    }
}

const FLOAT_EPS: f32 = 1.192_092_9e-7;

pub(crate) struct Ctx<'a> {
    pub(crate) x: &'a [RVec],
    charge: &'a [f32],
    pub(crate) f: &'a mut [RVec],
    pub(crate) fshift: &'a mut [RVec],
    pub(crate) pbc: Option<&'a Pbc>,
    pub(crate) virial: bool,
    energy: bool,
    pub(crate) lambda: f32,
    pub(crate) dvdl: &'a mut f32,
    /// Set when a minimum-image shift had no shift vector (see [`Ctx::dx`]).
    bad_shift: std::cell::Cell<bool>,
}

#[inline]
pub(crate) fn d(v: f32) -> f64 {
    f64::from(v)
}

#[inline]
pub(crate) fn invsqrt(x: f32) -> f32 {
    1.0 / x.sqrt()
}

#[inline]
fn norm(a: RVec) -> f32 {
    dot(a, a).sqrt()
}

/// `1 - lambda`, written `1.0 - lambda` upstream: one double operation rounded to single.
#[inline]
pub(crate) fn one_minus(lambda: f32) -> f32 {
    (1.0_f64 - d(lambda)) as f32
}

#[inline]
fn deg2rad(v: f32) -> f32 {
    (d(v) * DEG2RAD) as f32
}

pub(crate) fn bad_params(what: &str) -> GmxError {
    GmxError::InvalidInput(format!("interaction parameters are not of the kind `{what}`"))
}

impl Ctx<'_> {
    /// `pbc_rvec_sub`.
    #[inline]
    pub(crate) fn dx(&self, i: usize, j: usize) -> (RVec, usize) {
        match self.pbc {
            Some(pbc) => {
                let (dx, s) = pbc.dx_aiuc(self.x[i], self.x[j]);
                // In a triclinic box two atoms more than about one image apart can get a
                // shift outside the table of shift vectors; upstream then writes outside
                // `fshift` (undefined). The shift is only used for the virial.
                match usize::try_from(s) {
                    Ok(s) if s < NUM_SHIFT_VECTORS => (dx, s),
                    _ => {
                        if self.virial {
                            self.bad_shift.set(true);
                        }
                        (dx, CENTRAL_SHIFT_INDEX)
                    }
                }
            }
            None => (sub(self.x[i], self.x[j]), CENTRAL_SHIFT_INDEX),
        }
    }

    /// `spreadBondForces`.
    #[inline]
    pub(crate) fn spread_bond(&mut self, fbond: f32, dx: RVec, ai: usize, aj: usize, ki: usize) {
        for m in 0..3 {
            let fij = fbond * dx[m];
            self.f[ai][m] += fij;
            self.f[aj][m] -= fij;
            if self.virial {
                self.fshift[ki][m] += fij;
                self.fshift[CENTRAL_SHIFT_INDEX][m] -= fij;
            }
        }
    }

    /// Adds the three forces of an angle and their shift forces.
    #[inline]
    pub(crate) fn spread_angle(
        &mut self,
        a: [usize; 3],
        t: [usize; 2],
        f_i: RVec,
        f_j: RVec,
        f_k: RVec,
    ) {
        for m in 0..3 {
            self.f[a[0]][m] += f_i[m];
            self.f[a[1]][m] += f_j[m];
            self.f[a[2]][m] += f_k[m];
        }
        if self.virial {
            for m in 0..3 {
                self.fshift[t[0]][m] += f_i[m];
            }
            for m in 0..3 {
                self.fshift[CENTRAL_SHIFT_INDEX][m] += f_j[m];
            }
            for m in 0..3 {
                self.fshift[t[1]][m] += f_k[m];
            }
        }
    }

    /// `bond_angle`: the angle i-j-k, its cosine, both bond vectors and their shifts.
    #[inline]
    pub(crate) fn bond_angle(&self, ai: usize, aj: usize, ak: usize) -> Angle {
        let (r_ij, t1) = self.dx(ai, aj);
        let (r_kj, t2) = self.dx(ak, aj);
        let cos_theta = cos_angle(r_ij, r_kj);
        Angle { theta: cos_theta.acos(), cos_theta, r_ij, r_kj, t1, t2 }
    }

    /// `dih_angle`.
    #[inline]
    pub(crate) fn dih_angle(&self, a: [usize; 4]) -> Dihedral {
        let (r_ij, t1) = self.dx(a[0], a[1]);
        let (r_kj, t2) = self.dx(a[2], a[1]);
        let (r_kl, _) = self.dx(a[2], a[3]);
        let m = cross(r_ij, r_kj);
        let n = cross(r_kj, r_kl);
        // gmx_angle
        let w = cross(m, n);
        let wlen = norm(w);
        let s = dot(m, n);
        let phi = wlen.atan2(s);
        let ipr = dot(r_ij, n);
        let sign: f32 = if ipr < 0.0 { -1.0 } else { 1.0 };
        Dihedral { phi: sign * phi, r_ij, r_kj, r_kl, m, n, t1, t2 }
    }

    /// `do_dih_fup`.
    pub(crate) fn dih_fup(&mut self, a: [usize; 4], ddphi: f32, g: &Dihedral) {
        let iprm = dot(g.m, g.m);
        let iprn = dot(g.n, g.n);
        let nrkj2 = dot(g.r_kj, g.r_kj);
        let toler = nrkj2 * FLOAT_EPS;
        if iprm > toler && iprn > toler {
            let nrkj_1 = invsqrt(nrkj2);
            let nrkj_2 = nrkj_1 * nrkj_1;
            let nrkj = nrkj2 * nrkj_1;
            let aa = -ddphi * nrkj / iprm;
            let f_i = [aa * g.m[0], aa * g.m[1], aa * g.m[2]];
            let b = ddphi * nrkj / iprn;
            let f_l = [b * g.n[0], b * g.n[1], b * g.n[2]];
            let mut p = dot(g.r_ij, g.r_kj);
            p *= nrkj_2;
            let mut q = dot(g.r_kl, g.r_kj);
            q *= nrkj_2;
            let mut f_j = [0.0_f32; 3];
            let mut f_k = [0.0_f32; 3];
            for c in 0..3 {
                let uvec = p * f_i[c];
                let vvec = q * f_l[c];
                let svec = uvec - vvec;
                f_j[c] = f_i[c] - svec;
                f_k[c] = f_l[c] + svec;
            }
            for c in 0..3 {
                self.f[a[0]][c] += f_i[c];
            }
            for c in 0..3 {
                self.f[a[1]][c] -= f_j[c];
            }
            for c in 0..3 {
                self.f[a[2]][c] -= f_k[c];
            }
            for c in 0..3 {
                self.f[a[3]][c] += f_l[c];
            }
            if self.virial {
                let t3 =
                    if self.pbc.is_some() { self.dx(a[3], a[1]).1 } else { CENTRAL_SHIFT_INDEX };
                for c in 0..3 {
                    self.fshift[g.t1][c] += f_i[c];
                }
                for c in 0..3 {
                    self.fshift[CENTRAL_SHIFT_INDEX][c] -= f_j[c];
                }
                for c in 0..3 {
                    self.fshift[g.t2][c] -= f_k[c];
                }
                for c in 0..3 {
                    self.fshift[t3][c] += f_l[c];
                }
            }
        }
    }

    /// The force part shared by the angle kernels that divide by the squared lengths
    /// (Urey-Bradley, quartic).
    #[inline]
    pub(crate) fn angle_forces_div(&mut self, a: [usize; 3], g: &Angle, dvdt: f32) {
        let cos_theta2 = g.cos_theta * g.cos_theta;
        if cos_theta2 < 1.0 {
            let st = dvdt * invsqrt(1.0 - cos_theta2);
            let sth = st * g.cos_theta;
            let nrkj2 = dot(g.r_kj, g.r_kj);
            let nrij2 = dot(g.r_ij, g.r_ij);
            let cik = st * invsqrt(nrkj2 * nrij2);
            let cii = sth / nrij2;
            let ckk = sth / nrkj2;
            let mut f_i = [0.0_f32; 3];
            let mut f_j = [0.0_f32; 3];
            let mut f_k = [0.0_f32; 3];
            for m in 0..3 {
                f_i[m] = -(cik * g.r_kj[m] - cii * g.r_ij[m]);
                f_k[m] = -(cik * g.r_ij[m] - ckk * g.r_kj[m]);
                f_j[m] = -f_i[m] - f_k[m];
            }
            self.spread_angle(a, [g.t1, g.t2], f_i, f_j, f_k);
        }
    }
}

pub(crate) struct Angle {
    pub(crate) theta: f32,
    pub(crate) cos_theta: f32,
    pub(crate) r_ij: RVec,
    pub(crate) r_kj: RVec,
    pub(crate) t1: usize,
    pub(crate) t2: usize,
}

pub(crate) struct Dihedral {
    pub(crate) phi: f32,
    pub(crate) r_ij: RVec,
    pub(crate) r_kj: RVec,
    pub(crate) r_kl: RVec,
    pub(crate) m: RVec,
    pub(crate) n: RVec,
    pub(crate) t1: usize,
    pub(crate) t2: usize,
}

/// `cos_angle`: the cosine of the angle between two vectors, with double intermediates.
fn cos_angle(a: RVec, b: RVec) -> f32 {
    let mut ip = 0.0_f64;
    let mut ipa = 0.0_f64;
    let mut ipb = 0.0_f64;
    for m in 0..3 {
        let aa = d(a[m]);
        let bb = d(b[m]);
        ip += aa * bb;
        ipa += aa * aa;
        ipb += bb * bb;
    }
    let ipab = ipa * ipb;
    let cosval = if ipab > 0.0 { (ip * (1.0 / ipab.sqrt())) as f32 } else { 1.0 };
    if cosval > 1.0 {
        return 1.0;
    }
    if cosval < -1.0 {
        return -1.0;
    }
    cosval
}

/// `harmonic` and `g96harmonic`: returns (dV/dλ, V, F).
#[inline]
fn harmonic(k_a: f32, k_b: f32, x_a: f32, x_b: f32, x: f32, lambda: f32) -> (f32, f32, f32) {
    let half = 0.5_f32;
    let l1 = one_minus(lambda);
    let kk = l1 * k_a + lambda * k_b;
    let x0 = l1 * x_a + lambda * x_b;
    let dx = x - x0;
    let dx2 = dx * dx;
    let f = -kk * dx;
    let v = half * kk * dx2;
    let dvdlambda = half * (k_b - k_a) * dx2 + (x_a - x_b) * kk * dx;
    (dvdlambda, v, f)
}

fn harmonic_params(p: &IParams) -> GmxResult<(f32, f32, f32, f32)> {
    match *p {
        IParams::Harmonic { r_a, kr_a, r_b, kr_b } => Ok((r_a, kr_a, r_b, kr_b)),
        _ => Err(bad_params("harmonic")),
    }
}

#[inline]
pub(crate) fn u(i: i32) -> usize {
    i as usize
}

fn bonds(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(3) {
        let (r_a, kr_a, r_b, kr_b) = harmonic_params(&ip[u(e[0])])?;
        let (ai, aj) = (u(e[1]), u(e[2]));
        let (dx, ki) = c.dx(ai, aj);
        let dr2 = dot(dx, dx);
        let dr = dr2.sqrt();
        let (dvdl, vbond, mut fbond) = harmonic(kr_a, kr_b, r_a, r_b, dr, c.lambda);
        *c.dvdl += dvdl;
        if dr2 == 0.0 {
            continue;
        }
        vtot += vbond;
        fbond *= invsqrt(dr2);
        c.spread_bond(fbond, dx, ai, aj, ki);
    }
    Ok(vtot)
}

fn g96bonds(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(3) {
        let (r_a, kr_a, r_b, kr_b) = harmonic_params(&ip[u(e[0])])?;
        let (ai, aj) = (u(e[1]), u(e[2]));
        let (dx, ki) = c.dx(ai, aj);
        let dr2 = dot(dx, dx);
        let (dvdl, vbond, fbond) = harmonic(kr_a, kr_b, r_a, r_b, dr2, c.lambda);
        *c.dvdl += dvdl;
        vtot = (d(vtot) + 0.5 * d(vbond)) as f32;
        c.spread_bond(fbond, dx, ai, aj, ki);
    }
    Ok(vtot)
}

fn morse_bonds(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let one = 1.0_f32;
    let two = 2.0_f32;
    let lambda = c.lambda;
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(3) {
        let IParams::Morse { b0_a, cb_a, beta_a, b0_b, cb_b, beta_b } = ip[u(e[0])] else {
            return Err(bad_params("morse"));
        };
        let (ai, aj) = (u(e[1]), u(e[2]));
        let l1 = one - lambda;
        let b0 = l1 * b0_a + lambda * b0_b;
        let be = l1 * beta_a + lambda * beta_b;
        let cb = l1 * cb_a + lambda * cb_b;
        let (dx, ki) = c.dx(ai, aj);
        let dr2 = dot(dx, dx);
        let dr = dr2 * invsqrt(dr2);
        let temp = (-be * (dr - b0)).exp();
        if temp == one {
            *c.dvdl += cb_b - cb_a;
            continue;
        }
        let omtemp = one - temp;
        let cbomtemp = cb * omtemp;
        let vbond = cbomtemp * omtemp;
        let fbond = -two * be * temp * cbomtemp * invsqrt(dr2);
        vtot += vbond;
        *c.dvdl += (cb_b - cb_a) * omtemp * omtemp
            - (2.0 - 2.0 * omtemp)
                * omtemp
                * cb
                * ((b0_b - b0_a) * be - (beta_b - beta_a) * (dr - b0));
        c.spread_bond(fbond, dx, ai, aj, ki);
    }
    Ok(vtot)
}

fn cubic_bonds(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let three = 3.0_f32;
    let two = 2.0_f32;
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(3) {
        let IParams::Cubic { b0, kb, kcub } = ip[u(e[0])] else {
            return Err(bad_params("cubic"));
        };
        let (ai, aj) = (u(e[1]), u(e[2]));
        let (dx, ki) = c.dx(ai, aj);
        let dr2 = dot(dx, dx);
        if dr2 == 0.0 {
            continue;
        }
        let dr = dr2 * invsqrt(dr2);
        let dist = dr - b0;
        let kdist = kb * dist;
        let kdist2 = kdist * dist;
        let vbond = kdist2 + kcub * kdist2 * dist;
        let fbond = -(two * kdist + three * kdist2 * kcub) / dr;
        vtot += vbond;
        c.spread_bond(fbond, dx, ai, aj, ki);
    }
    Ok(vtot)
}

fn fene_bonds(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let half = 0.5_f32;
    let one = 1.0_f32;
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(3) {
        let IParams::Fene { bm, kb } = ip[u(e[0])] else {
            return Err(bad_params("fene"));
        };
        let (ai, aj) = (u(e[1]), u(e[2]));
        let (dx, ki) = c.dx(ai, aj);
        let dr2 = dot(dx, dx);
        if dr2 == 0.0 {
            continue;
        }
        let bm2 = bm * bm;
        if dr2 >= bm2 {
            // gmx_fatal upstream
            return Err(GmxError::SimulationInstability(format!(
                "r^2 ({dr2}) >= bm^2 ({bm2}) in FENE bond between atoms {} and {}",
                ai + 1,
                aj + 1
            )));
        }
        let omdr2obm2 = one - dr2 / bm2;
        let vbond = -half * kb * bm2 * omdr2obm2.ln();
        let fbond = -kb / omdr2obm2;
        vtot += vbond;
        c.spread_bond(fbond, dx, ai, aj, ki);
    }
    Ok(vtot)
}

fn restraint_bonds(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let lambda = c.lambda;
    let l1 = one_minus(lambda);
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(3) {
        let IParams::Restraint { low_a, up1_a, up2_a, k_a, low_b, up1_b, up2_b, k_b } = ip[u(e[0])]
        else {
            return Err(bad_params("restraint"));
        };
        let (ai, aj) = (u(e[1]), u(e[2]));
        let (dx, ki) = c.dx(ai, aj);
        let dr2 = dot(dx, dx);
        let dr = dr2 * invsqrt(dr2);

        let low = l1 * low_a + lambda * low_b;
        let dlow = -low_a + low_b;
        let up1 = l1 * up1_a + lambda * up1_b;
        let dup1 = -up1_a + up1_b;
        let up2 = l1 * up2_a + lambda * up2_b;
        let dup2 = -up2_a + up2_b;
        let k = l1 * k_a + lambda * k_b;
        let dk = -k_a + k_b;

        let vbond: f32;
        let mut fbond: f32;
        if dr < low {
            let drh = dr - low;
            let drh2 = drh * drh;
            vbond = (0.5 * d(k) * d(drh2)) as f32;
            fbond = -k * drh;
            *c.dvdl = (d(*c.dvdl) + (0.5 * d(dk) * d(drh2) - d(k * dlow * drh))) as f32;
        } else if dr <= up1 {
            vbond = 0.0;
            fbond = 0.0;
        } else if dr <= up2 {
            let drh = dr - up1;
            let drh2 = drh * drh;
            vbond = (0.5 * d(k) * d(drh2)) as f32;
            fbond = -k * drh;
            *c.dvdl = (d(*c.dvdl) + (0.5 * d(dk) * d(drh2) - d(k * dup1 * drh))) as f32;
        } else {
            let drh = dr - up2;
            let w = 0.5 * d(up2 - up1) + d(drh);
            vbond = (d(k * (up2 - up1)) * w) as f32;
            fbond = -k * (up2 - up1);
            *c.dvdl = (d(*c.dvdl)
                + (d(dk * (up2 - up1)) * w + d(k * (dup2 - dup1) * (up2 - up1 + drh))
                    - d(k * (up2 - up1) * dup2))) as f32;
        }

        if dr2 == 0.0 {
            continue;
        }
        vtot += vbond;
        fbond *= invsqrt(dr2);
        c.spread_bond(fbond, dx, ai, aj, ki);
    }
    Ok(vtot)
}

fn angles(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(4) {
        let (r_a, kr_a, r_b, kr_b) = harmonic_params(&ip[u(e[0])])?;
        let a = [u(e[1]), u(e[2]), u(e[3])];
        let g = c.bond_angle(a[0], a[1], a[2]);
        let (dvdl, va, dvdt) = harmonic(kr_a, kr_b, deg2rad(r_a), deg2rad(r_b), g.theta, c.lambda);
        *c.dvdl += dvdl;
        vtot += va;
        let cos_theta2 = g.cos_theta * g.cos_theta;
        if cos_theta2 < 1.0 {
            let st = dvdt * invsqrt(1.0 - cos_theta2);
            let sth = st * g.cos_theta;
            let nrij2 = dot(g.r_ij, g.r_ij);
            let nrkj2 = dot(g.r_kj, g.r_kj);
            let nrij_1 = invsqrt(nrij2);
            let nrkj_1 = invsqrt(nrkj2);
            let cik = st * nrij_1 * nrkj_1;
            let cii = sth * nrij_1 * nrij_1;
            let ckk = sth * nrkj_1 * nrkj_1;
            let mut f_i = [0.0_f32; 3];
            let mut f_j = [0.0_f32; 3];
            let mut f_k = [0.0_f32; 3];
            for m in 0..3 {
                f_i[m] = -(cik * g.r_kj[m] - cii * g.r_ij[m]);
                f_k[m] = -(cik * g.r_ij[m] - ckk * g.r_kj[m]);
                f_j[m] = -f_i[m] - f_k[m];
            }
            c.spread_angle(a, [g.t1, g.t2], f_i, f_j, f_k);
        }
    }
    Ok(vtot)
}

fn g96angles(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(4) {
        let (r_a, kr_a, r_b, kr_b) = harmonic_params(&ip[u(e[0])])?;
        let a = [u(e[1]), u(e[2]), u(e[3])];
        let (r_ij, t1) = c.dx(a[0], a[1]);
        let (r_kj, t2) = c.dx(a[2], a[1]);
        let cos_theta = cos_angle(r_ij, r_kj);
        let (dvdl, va, dvdt) = harmonic(kr_a, kr_b, r_a, r_b, cos_theta, c.lambda);
        *c.dvdl += dvdl;
        vtot += va;
        let rij_1 = invsqrt(dot(r_ij, r_ij));
        let rkj_1 = invsqrt(dot(r_kj, r_kj));
        let rij_2 = rij_1 * rij_1;
        let rkj_2 = rkj_1 * rkj_1;
        let rijrkj_1 = rij_1 * rkj_1;
        let mut f_i = [0.0_f32; 3];
        let mut f_j = [0.0_f32; 3];
        let mut f_k = [0.0_f32; 3];
        for m in 0..3 {
            f_i[m] = dvdt * (r_kj[m] * rijrkj_1 - r_ij[m] * rij_2 * cos_theta);
            f_k[m] = dvdt * (r_ij[m] * rijrkj_1 - r_kj[m] * rkj_2 * cos_theta);
            f_j[m] = -f_i[m] - f_k[m];
        }
        c.spread_angle(a, [t1, t2], f_i, f_j, f_k);
    }
    Ok(vtot)
}

fn linear_angles(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let lambda = c.lambda;
    let l1 = 1.0_f32 - lambda;
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(4) {
        let IParams::LinearAngle { klin_a, a_a, klin_b, a_b } = ip[u(e[0])] else {
            return Err(bad_params("linangle"));
        };
        let at = [u(e[1]), u(e[2]), u(e[3])];
        let klin = l1 * klin_a + lambda * klin_b;
        let a = l1 * a_a + lambda * a_b;
        let b = 1.0_f32 - a;
        let (r_ij, t1) = c.dx(at[0], at[1]);
        let (r_kj, t2) = c.dx(at[2], at[1]);
        let r_ik = sub(r_ij, r_kj);
        let mut dr2 = 0.0_f32;
        let mut dx = [0.0_f32; 3];
        let mut f_i = [0.0_f32; 3];
        let mut f_j = [0.0_f32; 3];
        let mut f_k = [0.0_f32; 3];
        for m in 0..3 {
            let dr = -a * r_ij[m] - b * r_kj[m];
            dr2 += dr * dr;
            dx[m] = dr;
            f_i[m] = a * klin * dr;
            f_k[m] = b * klin * dr;
            f_j[m] = -(f_i[m] + f_k[m]);
        }
        let va = (0.5 * d(klin) * d(dr2)) as f32;
        *c.dvdl = (d(*c.dvdl)
            + (0.5 * d(klin_b - klin_a) * d(dr2) + d(klin * (a_b - a_a) * dot(dx, r_ik))))
            as f32;
        vtot += va;
        c.spread_angle(at, [t1, t2], f_i, f_j, f_k);
    }
    Ok(vtot)
}

fn urey_bradley(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(4) {
        let IParams::UreyBradley {
            theta_a,
            ktheta_a,
            r13_a,
            k_ub_a,
            theta_b,
            ktheta_b,
            r13_b,
            k_ub_b,
        } = ip[u(e[0])]
        else {
            return Err(bad_params("u_b"));
        };
        let a = [u(e[1]), u(e[2]), u(e[3])];
        let th0_a = deg2rad(theta_a);
        let th0_b = deg2rad(theta_b);
        let g = c.bond_angle(a[0], a[1], a[2]);
        let (dvdl, va, dvdt) = harmonic(ktheta_a, ktheta_b, th0_a, th0_b, g.theta, c.lambda);
        *c.dvdl += dvdl;
        vtot += va;

        let (r_ik, ki) = c.dx(a[0], a[2]);
        let dr2 = dot(r_ik, r_ik);
        let dr = dr2 * invsqrt(dr2);
        let (dvdl, vbond, mut fbond) = harmonic(k_ub_a, k_ub_b, r13_a, r13_b, dr, c.lambda);
        *c.dvdl += dvdl;

        c.angle_forces_div(a, &g, dvdt);

        if dr2 == 0.0 {
            continue;
        }
        vtot += vbond;
        fbond *= invsqrt(dr2);
        c.spread_bond(fbond, r_ik, a[0], a[2], ki);
    }
    Ok(vtot)
}

fn quartic_angles(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(4) {
        let IParams::QuarticAngle { theta, c: coef } = ip[u(e[0])] else {
            return Err(bad_params("qangle"));
        };
        let a = [u(e[1]), u(e[2]), u(e[3])];
        let g = c.bond_angle(a[0], a[1], a[2]);
        let dt = (d(g.theta) - d(theta) * DEG2RAD) as f32;
        let mut dvdt = 0.0_f32;
        let mut va = coef[0];
        let mut dtp = 1.0_f32;
        for j in 1..=4 {
            let cj = coef[j];
            dvdt -= j as f32 * cj * dtp;
            dtp *= dt;
            va += cj * dtp;
        }
        vtot += va;
        c.angle_forces_div(a, &g, dvdt);
    }
    Ok(vtot)
}

fn cross_bond_bond(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(4) {
        let IParams::CrossBondBond { r1e, r2e, krr } = ip[u(e[0])] else {
            return Err(bad_params("cross_bb"));
        };
        let a = [u(e[1]), u(e[2]), u(e[3])];
        let (r_ij, t1) = c.dx(a[0], a[1]);
        let (r_kj, t2) = c.dx(a[2], a[1]);
        let r1 = norm(r_ij);
        let r2 = norm(r_kj);
        let s1 = r1 - r1e;
        let s2 = r2 - r2e;
        let vrr = krr * s1 * s2;
        vtot += vrr;
        let ci = -krr * s2 / r1;
        let ck = -krr * s1 / r2;
        let f_i = [ci * r_ij[0], ci * r_ij[1], ci * r_ij[2]];
        let f_k = [ck * r_kj[0], ck * r_kj[1], ck * r_kj[2]];
        let mut f_j = [0.0_f32; 3];
        for m in 0..3 {
            f_j[m] = -f_i[m] - f_k[m];
        }
        c.spread_angle(a, [t1, t2], f_i, f_j, f_k);
    }
    Ok(vtot)
}

fn cross_bond_angle(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(4) {
        let IParams::CrossBondAngle { r1e, r2e, r3e, krt } = ip[u(e[0])] else {
            return Err(bad_params("cross_ba"));
        };
        let a = [u(e[1]), u(e[2]), u(e[3])];
        let (r_ij, t1) = c.dx(a[0], a[1]);
        let (r_kj, t2) = c.dx(a[2], a[1]);
        let (r_ik, _) = c.dx(a[0], a[2]);
        let r1 = norm(r_ij);
        let r2 = norm(r_kj);
        let r3 = norm(r_ik);
        let s1 = r1 - r1e;
        let s2 = r2 - r2e;
        let s3 = r3 - r3e;
        let vrt = krt * s3 * (s1 + s2);
        vtot += vrt;
        let k1 = -krt * (s3 / r1);
        let k2 = -krt * (s3 / r2);
        let k3 = -krt * (s1 + s2) / r3;
        let mut f_i = [0.0_f32; 3];
        let mut f_j = [0.0_f32; 3];
        let mut f_k = [0.0_f32; 3];
        for m in 0..3 {
            f_i[m] = k1 * r_ij[m] + k3 * r_ik[m];
            f_k[m] = k2 * r_kj[m] - k3 * r_ik[m];
            f_j[m] = -f_i[m] - f_k[m];
        }
        c.spread_angle(a, [t1, t2], f_i, f_j, f_k);
    }
    Ok(vtot)
}

/// `dopdihs`: returns the force factor; adds energy and dV/dλ when energies are asked for.
#[inline]
#[allow(clippy::too_many_arguments)]
fn dopdihs(
    energy: bool,
    cp_a: f32,
    cp_b: f32,
    phi_a: f32,
    phi_b: f32,
    mult: i32,
    phi: f32,
    lambda: f32,
    v: &mut f32,
    dvdlambda: &mut f32,
) -> f32 {
    let l1 = one_minus(lambda);
    let ph0 = (d(l1 * phi_a + lambda * phi_b) * DEG2RAD) as f32;
    let dph0 = (d(phi_b - phi_a) * DEG2RAD) as f32;
    let cp = l1 * cp_a + lambda * cp_b;
    let mult = mult as f32;
    let mdphi = mult * phi - ph0;
    let sdphi = mdphi.sin();
    let ddphi = -cp * mult * sdphi;
    if energy {
        let v1 = 1.0 + mdphi.cos();
        *v += cp * v1;
        *dvdlambda += (cp_b - cp_a) * v1 + cp * dph0 * sdphi;
    }
    ddphi
}

fn pdihs(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    let n = ia.len();
    let mut i = 0;
    while i < n {
        let atoms = [ia[i + 1], ia[i + 2], ia[i + 3], ia[i + 4]];
        let a = [u(atoms[0]), u(atoms[1]), u(atoms[2]), u(atoms[3])];
        let g = c.dih_angle(a);
        let mut ddphi_tot = 0.0_f32;
        loop {
            let IParams::ProperDihedral { phi_a, cp_a, mult, phi_b, cp_b } = ip[u(ia[i])] else {
                return Err(bad_params("pdihs"));
            };
            ddphi_tot += dopdihs(
                c.energy, cp_a, cp_b, phi_a, phi_b, mult, g.phi, c.lambda, &mut vtot, c.dvdl,
            );
            i += 5;
            if !(i < n && ia[i + 1..i + 5] == atoms) {
                break;
            }
        }
        c.dih_fup(a, ddphi_tot, &g);
    }
    Ok(vtot)
}

/// `makePeriodic` for the period 2π in single precision.
#[inline]
fn make_periodic(x: f32, period: f32) -> f32 {
    let half_period = 0.5_f32 * period;
    if x > half_period {
        x - period
    } else if x < -half_period {
        x + period
    } else {
        x
    }
}

fn idihs(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let lambda = c.lambda;
    let l1 = one_minus(lambda);
    let mut dvdl_term = 0.0_f32;
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(5) {
        let (p_a, k_a, p_b, k_b) = harmonic_params(&ip[u(e[0])])?;
        let a = [u(e[1]), u(e[2]), u(e[3]), u(e[4])];
        let g = c.dih_angle(a);
        let kk = l1 * k_a + lambda * k_b;
        let phi0 = (d(l1 * p_a + lambda * p_b) * DEG2RAD) as f32;
        let dphi0 = (d(p_b - p_a) * DEG2RAD) as f32;
        let mut dp = g.phi - phi0;
        dp = make_periodic(dp, (2.0 * std::f64::consts::PI) as f32);
        let dp2 = dp * dp;
        vtot = (d(vtot) + 0.5 * d(kk) * d(dp2)) as f32;
        let ddphi = -kk * dp;
        dvdl_term = (d(dvdl_term) + (0.5 * d(k_b - k_a) * d(dp2) - d(kk * dphi0 * dp))) as f32;
        c.dih_fup(a, -ddphi, &g);
    }
    *c.dvdl += dvdl_term;
    Ok(vtot)
}

fn rbdihs(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let lambda = c.lambda;
    let l1 = one_minus(lambda);
    let mut dvdl_term = 0.0_f32;
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(5) {
        let IParams::RyckaertBellemans { rbc_a, rbc_b } = ip[u(e[0])] else {
            return Err(bad_params("rbdihs"));
        };
        let a = [u(e[1]), u(e[2]), u(e[3]), u(e[4])];
        let g = c.dih_angle(a);
        // Change to polymer convention
        let phi = if g.phi < 0.0 {
            (d(g.phi) + std::f64::consts::PI) as f32
        } else {
            (d(g.phi) - std::f64::consts::PI) as f32
        };
        let cos_phi = phi.cos();
        let sin_phi = phi.sin();
        let mut parm = [0.0_f32; 6];
        for j in 0..6 {
            parm[j] = l1 * rbc_a[j] + lambda * rbc_b[j];
        }
        let mut v = parm[0];
        dvdl_term += rbc_b[0] - rbc_a[0];
        let mut ddphi = 0.0_f32;
        let mut cosfac = 1.0_f32;
        for j in 1..6 {
            let rbp = parm[j];
            let rbp_ba = rbc_b[j] - rbc_a[j];
            if j == 1 {
                ddphi += rbp * cosfac;
            } else {
                ddphi += j as f32 * rbp * cosfac;
            }
            cosfac *= cos_phi;
            v += cosfac * rbp;
            dvdl_term += cosfac * rbp_ba;
        }
        ddphi = -ddphi * sin_phi;
        c.dih_fup(a, ddphi, &g);
        vtot += v;
    }
    *c.dvdl += dvdl_term;
    Ok(vtot)
}

/// The spring constant of a shell: `q² / (4πε₀ α)`.
#[inline]
fn shell_constant(q: f32, alpha: f32) -> f32 {
    (d(q * q) * ONE_4PI_EPS0 / d(alpha)) as f32
}

fn polarize(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(3) {
        let IParams::Polarize { alpha } = ip[u(e[0])] else {
            return Err(bad_params("polarize"));
        };
        let (ai, aj) = (u(e[1]), u(e[2]));
        let ksh = shell_constant(c.charge[aj], alpha);
        let (dx, ki) = c.dx(ai, aj);
        let dr2 = dot(dx, dx);
        let dr = dr2.sqrt();
        let (dvdl, vbond, mut fbond) = harmonic(ksh, ksh, 0.0, 0.0, dr, c.lambda);
        *c.dvdl += dvdl;
        if dr2 == 0.0 {
            continue;
        }
        vtot += vbond;
        fbond *= invsqrt(dr2);
        c.spread_bond(fbond, dx, ai, aj, ki);
    }
    Ok(vtot)
}

fn anharm_polarize(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(3) {
        let IParams::AnharmonicPolarize { alpha, drcut, khyp } = ip[u(e[0])] else {
            return Err(bad_params("anharm_polarize"));
        };
        let (ai, aj) = (u(e[1]), u(e[2]));
        let ksh = shell_constant(c.charge[aj], alpha);
        let (dx, ki) = c.dx(ai, aj);
        let dr2 = dot(dx, dx);
        let dr = dr2 * invsqrt(dr2);
        let (dvdl, mut vbond, mut fbond) = harmonic(ksh, ksh, 0.0, 0.0, dr, c.lambda);
        *c.dvdl += dvdl;
        if dr2 == 0.0 {
            continue;
        }
        if dr > drcut {
            let ddr = dr - drcut;
            let ddr3 = ddr * ddr * ddr;
            vbond += khyp * ddr * ddr3;
            fbond -= 4.0 * khyp * ddr3;
        }
        fbond *= invsqrt(dr2);
        vtot += vbond;
        c.spread_bond(fbond, dx, ai, aj, ki);
    }
    Ok(vtot)
}

/// Anisotropic polarisability of water: a shell on a spring whose constant differs along
/// the three axes of the molecular frame.
fn water_pol(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut vtot = 0.0_f32;
    if ia.is_empty() {
        return Ok(0.0);
    }
    let type0 = ia[0];
    let IParams::WaterPolarize { al_x, al_y, al_z, r_hh, .. } = ip[u(type0)] else {
        return Err(bad_params("wpol"));
    };
    let q_s = c.charge[u(ia[5])];
    let kk = [shell_constant(q_s, al_x), shell_constant(q_s, al_y), shell_constant(q_s, al_z)];
    let r_hh = (1.0_f64 / d(r_hh)) as f32;
    for e in ia.chunks_exact(6) {
        if e[0] != type0 {
            // gmx_fatal upstream
            return Err(GmxError::InvalidInput(format!(
                "water polarization: type {} differs from the first type {type0}",
                e[0]
            )));
        }
        let (a_o, a_h1, a_h2, a_d, a_s) = (u(e[1]), u(e[2]), u(e[3]), u(e[4]), u(e[5]));
        let (d_oh1, _) = c.dx(a_h1, a_o);
        let (d_oh2, _) = c.dx(a_h2, a_o);
        let (mut d_hh, _) = c.dx(a_h2, a_h1);
        let (mut d_od, _) = c.dx(a_d, a_o);
        let (d_ds, ki) = c.dx(a_s, a_d);
        let mut n_w = cross(d_oh1, d_oh2);
        let r_nw = invsqrt(dot(n_w, n_w));
        let r_od = invsqrt(dot(d_od, d_od));
        for m in 0..3 {
            n_w[m] *= r_nw;
            d_hh[m] *= r_hh;
            d_od[m] *= r_od;
        }
        let mut dx = [0.0_f32; 3];
        dx[2] = dot(d_ds, d_od);
        let mut proj = [0.0_f32; 3];
        for m in 0..3 {
            proj[m] = d_ds[m] - dx[2] * d_od[m];
        }
        dx[0] = dot(proj, n_w);
        for m in 0..3 {
            proj[m] -= dx[0] * n_w[m];
        }
        dx[1] = dot(proj, d_hh);
        let kdx = [kk[0] * dx[0], kk[1] * dx[1], kk[2] * dx[2]];
        vtot += dot(dx, kdx);
        for m in 0..3 {
            let tx = n_w[m] * kdx[0];
            let ty = d_hh[m] * kdx[1];
            let tz = d_od[m] * kdx[2];
            let fij = -tx - ty - tz;
            c.f[a_s][m] += fij;
            c.f[a_d][m] -= fij;
            if c.virial {
                c.fshift[ki][m] += fij;
                c.fshift[CENTRAL_SHIFT_INDEX][m] -= fij;
            }
        }
    }
    Ok((0.5 * d(vtot)) as f32)
}

/// `do_1_thole`: one screened charge pair.
fn do_1_thole(c: &mut Ctx, i: usize, j: usize, qq: f32, afac: f32) -> f32 {
    let (r12, t) = c.dx(i, j);
    let r12sq = dot(r12, r12);
    let r12_1 = invsqrt(r12sq);
    let r12bar = afac / r12_1;
    let v0 = (d(qq) * ONE_4PI_EPS0 * d(r12_1)) as f32;
    let ebar = (-r12bar).exp();
    let v1 = (1.0 - (1.0 + 0.5 * d(r12bar)) * d(ebar)) as f32;
    let fscal = ((d((v0 * r12_1) * v1) - d(v0) * 0.5 * d(afac) * d(ebar) * d(r12bar + 1.0))
        * d(r12_1)) as f32;
    for m in 0..3 {
        let fff = fscal * r12[m];
        c.f[i][m] += fff;
        c.f[j][m] -= fff;
        if c.virial {
            c.fshift[t][m] += fff;
            c.fshift[CENTRAL_SHIFT_INDEX][m] -= fff;
        }
    }
    v0 * v1
}

fn thole_pol(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let mut v = 0.0_f32;
    for e in ia.chunks_exact(5) {
        let IParams::Thole { a, alpha1, alpha2 } = ip[u(e[0])] else {
            return Err(bad_params("thole"));
        };
        let (a1, da1, a2, da2) = (u(e[1]), u(e[2]), u(e[3]), u(e[4]));
        let qq = c.charge[da1] * c.charge[da2];
        let afac = a * invsqrt((alpha1 * alpha2).cbrt());
        v += do_1_thole(c, a1, a2, qq, afac);
        v += do_1_thole(c, da1, a2, -qq, afac);
        v += do_1_thole(c, a1, da2, -qq, afac);
        v += do_1_thole(c, da1, da2, qq, afac);
    }
    Ok(v)
}

/// `dopdihs_min`: returns (dV/dλ, V, F).
#[inline]
fn dopdihs_min(
    cp_a: f32,
    cp_b: f32,
    phi_a: f32,
    phi_b: f32,
    mult: i32,
    phi: f32,
    lambda: f32,
) -> (f32, f32, f32) {
    let l1 = one_minus(lambda);
    let ph0 = (d(l1 * phi_a + lambda * phi_b) * DEG2RAD) as f32;
    let dph0 = (d(phi_b - phi_a) * DEG2RAD) as f32;
    let cp = l1 * cp_a + lambda * cp_b;
    let mult = mult as f32;
    let mdphi = mult * (phi - ph0);
    let sdphi = mdphi.sin();
    let ddphi = cp * mult * sdphi;
    let v1 = (1.0_f64 - d(mdphi.cos())) as f32;
    let v = cp * v1;
    let dvdlambda = (cp_b - cp_a) * v1 + cp * dph0 * sdphi;
    (dvdlambda, v, ddphi)
}

/// `low_angres`: restraint on the angle between two vectors, or between one vector and z.
fn low_angres(c: &mut Ctx, ia: &[i32], ip: &[IParams], z_axis: bool) -> GmxResult<f32> {
    let stride = if z_axis { 3 } else { 5 };
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(stride) {
        let IParams::ProperDihedral { phi_a, cp_a, mult, phi_b, cp_b } = ip[u(e[0])] else {
            return Err(bad_params("pdihs"));
        };
        let (ai, aj) = (u(e[1]), u(e[2]));
        let (r_ij, t1) = c.dx(aj, ai);
        let (ak, al, r_kl, t2) = if z_axis {
            (0, 0, [0.0, 0.0, 1.0], 0)
        } else {
            let (ak, al) = (u(e[3]), u(e[4]));
            let (r_kl, t2) = c.dx(al, ak);
            (ak, al, r_kl, t2)
        };
        let cos_phi = cos_angle(r_ij, r_kl);
        let phi = cos_phi.acos();
        let (dvdl, vid, dvdphi) = dopdihs_min(cp_a, cp_b, phi_a, phi_b, mult, phi, c.lambda);
        *c.dvdl += dvdl;
        vtot += vid;
        let cos_phi2 = cos_phi * cos_phi;
        if cos_phi2 < 1.0 {
            let st = -dvdphi * invsqrt(1.0 - cos_phi2);
            let sth = st * cos_phi;
            let nrij2 = dot(r_ij, r_ij);
            let nrkl2 = dot(r_kl, r_kl);
            let cc = st * invsqrt(nrij2 * nrkl2);
            let cij = sth / nrij2;
            let ckl = sth / nrkl2;
            let mut f_i = [0.0_f32; 3];
            let mut f_k = [0.0_f32; 3];
            for m in 0..3 {
                f_i[m] = cc * r_kl[m] - cij * r_ij[m];
                c.f[ai][m] += f_i[m];
                c.f[aj][m] -= f_i[m];
                if !z_axis {
                    f_k[m] = cc * r_ij[m] - ckl * r_kl[m];
                    c.f[ak][m] += f_k[m];
                    c.f[al][m] -= f_k[m];
                }
            }
            if c.virial {
                for m in 0..3 {
                    c.fshift[t1][m] += f_i[m];
                }
                for m in 0..3 {
                    c.fshift[CENTRAL_SHIFT_INDEX][m] -= f_i[m];
                }
                if !z_axis {
                    for m in 0..3 {
                        c.fshift[t2][m] += f_k[m];
                    }
                    for m in 0..3 {
                        c.fshift[CENTRAL_SHIFT_INDEX][m] -= f_k[m];
                    }
                }
            }
        }
    }
    Ok(vtot)
}

fn angres(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    low_angres(c, ia, ip, false)
}

fn angresz(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    low_angres(c, ia, ip, true)
}

fn dihres(c: &mut Ctx, ia: &[i32], ip: &[IParams]) -> GmxResult<f32> {
    let lambda = c.lambda;
    let l1 = one_minus(lambda);
    let d2r = DEG2RAD as f32;
    let mut vtot = 0.0_f32;
    for e in ia.chunks_exact(5) {
        let IParams::DihedralRestraint { phi_a, dphi_a, kfac_a, phi_b, dphi_b, kfac_b } =
            ip[u(e[0])]
        else {
            return Err(bad_params("dihres"));
        };
        let a = [u(e[1]), u(e[2]), u(e[3]), u(e[4])];
        let phi0_a = phi_a * d2r;
        let dphi_a = dphi_a * d2r;
        let phi0_b = phi_b * d2r;
        let dphi_b = dphi_b * d2r;
        let phi0 = l1 * phi0_a + lambda * phi0_b;
        let dphi = l1 * dphi_a + lambda * dphi_b;
        let kfac = l1 * kfac_a + lambda * kfac_b;
        let g = c.dih_angle(a);
        let mut dp = g.phi - phi0;
        dp = make_periodic(dp, (2.0 * std::f64::consts::PI) as f32);
        let ddp = if dp > dphi {
            dp - dphi
        } else if dp < -dphi {
            dp + dphi
        } else {
            0.0
        };
        if ddp != 0.0 {
            let ddp2 = ddp * ddp;
            vtot = (d(vtot) + 0.5 * d(kfac) * d(ddp2)) as f32;
            let ddphi = kfac * ddp;
            *c.dvdl = (d(*c.dvdl) + 0.5 * d(kfac_b - kfac_a) * d(ddp2)) as f32;
            if ddp > 0.0 {
                *c.dvdl -= kfac * ddp * ((dphi_b - dphi_a) + (phi0_b - phi0_a));
            } else if ddp < 0.0 {
                *c.dvdl += kfac * ddp * ((dphi_b - dphi_a) - (phi0_b - phi0_a));
            }
            c.dih_fup(a, ddphi, &g);
        }
    }
    Ok(vtot)
}

type Kernel = fn(&mut Ctx, &[i32], &[IParams]) -> GmxResult<f32>;

fn kernel(ftype: InteractionFunction) -> Option<Kernel> {
    use InteractionFunction as F;
    Some(match ftype {
        F::Bonds | F::HarmonicPotential => bonds,
        F::Gromos96Bonds => g96bonds,
        F::MorsePotential => morse_bonds,
        F::CubicBonds => cubic_bonds,
        F::FeneBonds => fene_bonds,
        F::RestraintBonds => restraint_bonds,
        F::Angles => angles,
        F::Gromos96Angles => g96angles,
        F::RestrictedBendingPotential => crate::restcbt::restrangles,
        F::LinearAngles => linear_angles,
        F::CrossBondBonds => cross_bond_bond,
        F::CrossBondAngles => cross_bond_angle,
        F::UreyBradleyPotential => urey_bradley,
        F::QuarticAngles => quartic_angles,
        F::ProperDihedrals | F::PeriodicImproperDihedrals => pdihs,
        F::RyckaertBellemansDihedrals | F::FourierDihedrals => rbdihs,
        F::RestrictedTorsionPotential => crate::restcbt::restrdihs,
        F::CombinedBendingTorsionPotential => crate::restcbt::cbtdihs,
        F::ImproperDihedrals => idihs,
        F::Polarization => polarize,
        F::AnharmonicPolarization => anharm_polarize,
        F::WaterPolarization => water_pol,
        F::TholePolarization => thole_pol,
        F::AngleRestraints => angres,
        F::AngleZAxisRestraints => angresz,
        F::DihedralRestraints => dihres,
        _ => return None,
    })
}

/// Whether [`calculate_simple_bond`] has a kernel for this function type.
#[must_use]
pub fn is_implemented(ftype: InteractionFunction) -> bool {
    kernel(ftype).is_some()
}

/// Computes one function type's interactions (`calculateSimpleBond`).
///
/// `iatoms` holds `type, atoms…` per interaction; `iparams` the parameters the types
/// index; `charge` is read by the polarisation kernels only. Forces are added to `f`, shift forces to `fshift` (only for
/// [`Flavor::ForcesAndVirialAndEnergy`]) and dV/dλ to `dvdlambda`. Returns the energy in
/// kJ/mol; for [`Flavor::Forces`] the proper-dihedral kernel skips energy and dV/dλ, the
/// others compute them regardless, as upstream.
///
/// # Errors
/// `InvalidInput` for a list whose length, type or atom indices do not fit the arrays, or
/// whose parameters are of the wrong kind; `NotImplemented` for a function type without a
/// kernel here; `SimulationInstability` for a FENE bond stretched beyond its maximum
/// (a fatal error upstream); `InvalidInput` with the virial flavour when two atoms are so
/// many periodic images apart that their shift has no shift vector (upstream writes
/// outside `fshift`). After an error from inside a list (wrong parameter kind, FENE, far
/// apart atoms) `f`, `fshift` and `dvdlambda` hold the contributions made so far.
#[allow(clippy::too_many_arguments)]
pub fn calculate_simple_bond(
    ftype: InteractionFunction,
    iatoms: &[i32],
    iparams: &[IParams],
    x: &[RVec],
    charge: &[f32],
    f: &mut [RVec],
    fshift: &mut [RVec],
    pbc: Option<&Pbc>,
    lambda: f32,
    dvdlambda: &mut f32,
    flavor: Flavor,
) -> GmxResult<f32> {
    let Some(k) = kernel(ftype) else {
        return Err(GmxError::NotImplemented(format!(
            "no kernel for interaction function {}",
            ftype.info().name
        )));
    };
    with_list(ftype, iatoms, iparams, x, charge, f, fshift, pbc, lambda, dvdlambda, flavor, |c| {
        k(c, iatoms, iparams)
    })
}

/// The CMAP energy correction (`cmap_dihs`) of one interaction list; `grids` are the
/// correction maps the parameters refer to. Otherwise as [`calculate_simple_bond`].
///
/// # Errors
/// As [`calculate_simple_bond`]; also for a parameter that names no usable grid, for A and
/// B grids of different size, and for an undefined torsion angle (three atoms on a line),
/// which upstream converts to a grid index.
#[allow(clippy::too_many_arguments)]
pub fn calculate_cmap(
    iatoms: &[i32],
    iparams: &[IParams],
    grids: &[CmapGrid],
    x: &[RVec],
    f: &mut [RVec],
    fshift: &mut [RVec],
    pbc: Option<&Pbc>,
    lambda: f32,
    dvdlambda: &mut f32,
    flavor: Flavor,
) -> GmxResult<f32> {
    let ftype = InteractionFunction::DihedralEnergyCorrectionMap;
    with_list(ftype, iatoms, iparams, x, &[], f, fshift, pbc, lambda, dvdlambda, flavor, |c| {
        crate::cmap::cmap_dihs(c, iatoms, iparams, grids)
    })
}

/// Tabulated bonds, angles and dihedrals (`tab_bonds`, `tab_angles`, `tab_dihs`) of one
/// interaction list. Otherwise as [`calculate_simple_bond`].
///
/// # Errors
/// As [`calculate_simple_bond`]; also [`GmxError::Range`] for a distance or angle beyond
/// the table (a fatal error upstream) and `InvalidInput` for a missing table.
#[allow(clippy::too_many_arguments)]
pub fn calculate_tabulated(
    ftype: InteractionFunction,
    iatoms: &[i32],
    iparams: &[IParams],
    tables: &BondedTables,
    x: &[RVec],
    f: &mut [RVec],
    fshift: &mut [RVec],
    pbc: Option<&Pbc>,
    lambda: f32,
    dvdlambda: &mut f32,
    flavor: Flavor,
) -> GmxResult<f32> {
    use InteractionFunction as F;
    let k = match ftype {
        F::TabulatedBonds | F::TabulatedBondsNoCoupling => crate::tab::tab_bonds,
        F::TabulatedAngles => crate::tab::tab_angles,
        F::TabulatedDihedrals => crate::tab::tab_dihs,
        _ => {
            return Err(GmxError::InvalidInput(format!(
                "{} is not a tabulated interaction",
                ftype.info().name
            )));
        }
    };
    with_list(ftype, iatoms, iparams, x, &[], f, fshift, pbc, lambda, dvdlambda, flavor, |c| {
        k(c, iatoms, iparams, tables)
    })
}

/// Checks the list against the arrays, runs a kernel on it and reports an unusable shift.
#[allow(clippy::too_many_arguments)]
pub(crate) fn with_list(
    ftype: InteractionFunction,
    iatoms: &[i32],
    iparams: &[IParams],
    x: &[RVec],
    charge: &[f32],
    f: &mut [RVec],
    fshift: &mut [RVec],
    pbc: Option<&Pbc>,
    lambda: f32,
    dvdlambda: &mut f32,
    flavor: Flavor,
    run: impl FnOnce(&mut Ctx) -> GmxResult<f32>,
) -> GmxResult<f32> {
    let stride = ftype.num_atoms() + 1;
    if !iatoms.len().is_multiple_of(stride) {
        return Err(GmxError::InvalidInput(format!(
            "interaction list of {} entries is not a multiple of {stride}",
            iatoms.len()
        )));
    }
    let needs_charge = matches!(
        ftype,
        InteractionFunction::Polarization
            | InteractionFunction::AnharmonicPolarization
            | InteractionFunction::WaterPolarization
            | InteractionFunction::TholePolarization
    );
    if needs_charge && charge.len() < x.len() {
        return Err(GmxError::InvalidInput("charge array shorter than coordinates".into()));
    }
    if f.len() < x.len() {
        return Err(GmxError::InvalidInput("force array shorter than coordinates".into()));
    }
    if flavor.virial() && fshift.len() < NUM_SHIFT_VECTORS {
        return Err(GmxError::InvalidInput("shift force array too short".into()));
    }
    for e in iatoms.chunks_exact(stride) {
        if e[0] < 0 || e[0] as usize >= iparams.len() {
            return Err(GmxError::InvalidInput(format!("interaction type {} out of range", e[0])));
        }
        if let Some(&a) = e[1..].iter().find(|&&a| a < 0 || a as usize >= x.len()) {
            return Err(GmxError::InvalidInput(format!("atom index {a} out of range")));
        }
    }
    let mut ctx = Ctx {
        x,
        charge,
        f,
        fshift,
        pbc,
        virial: flavor.virial(),
        energy: flavor.energy(),
        lambda,
        dvdl: dvdlambda,
        bad_shift: std::cell::Cell::new(false),
    };
    let energy = run(&mut ctx)?;
    if ctx.bad_shift.get() {
        return Err(GmxError::InvalidInput(
            "two atoms of a bonded interaction are too many periodic images apart for a shift vector; make molecules whole first".into(),
        ));
    }
    Ok(energy)
}
