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
// Ported from: src/gromacs/mdlib/settle.cpp @ ee69e670

//! SETTLE: analytical constraints for rigid water (`settle.cpp`), scalar path.
//!
//! [`csettle`] resets the positions after an unconstrained update so that the two O-H
//! distances and the H-H distance have their reference values, optionally corrects the
//! velocities and accumulates the constraint virial. [`settle_proj`] projects the
//! constraint components out of a derivative (velocities or forces).
//!
//! Precision follows upstream: the geometric parameters are derived in double precision
//! and stored in single; the kernel works in single precision, and so does its virial
//! accumulator (upstream adds the single-precision sum of one call to the caller's
//! tensor), which is what makes the result comparable bit for bit.

use std::sync::Arc;

use gmx_core::pbc::Pbc;
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_parallel::Team;
use gmx_simd::real::{MAX_WIDTH, Real, Vector};
use gmx_simd::{Level, Simd, WithSimd};
use gmx_topology::{IParams, InteractionFunction, Mtop};

/// Parameters of one water model for SETTLE (`SettleParameters`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(missing_docs)]
pub struct SettleParameters {
    pub m_o: f32,
    pub m_h: f32,
    pub wh: f32,
    pub d_oh: f32,
    pub d_hh: f32,
    pub ra: f32,
    pub rb: f32,
    pub rc: f32,
    pub irc2: f32,
    pub im_o: f32,
    pub im_h: f32,
    pub inv_d_oh: f32,
    pub inv_d_hh: f32,
    /// Inverse of the constraint coupling matrix, for [`settle_proj`].
    pub invmat: Matrix3,
}

#[inline]
fn d(v: f32) -> f64 {
    f64::from(v)
}

/// `invertMatrix`: inverse of a 3×3 matrix by cofactors.
fn invert_matrix(src: &Matrix3) -> GmxResult<Matrix3> {
    let determinant = src[0][0] * (src[1][1] * src[2][2] - src[2][1] * src[1][2])
        - src[1][0] * (src[0][1] * src[2][2] - src[2][1] * src[0][2])
        + src[2][0] * (src[0][1] * src[1][2] - src[1][1] * src[0][2]);
    let c = 1.0_f32 / determinant;
    let fc = c.abs();
    // As upstream: a NaN determinant passes this test and gives a NaN matrix.
    if fc <= 1.0e-24 || fc >= 1.0e24 {
        return Err(GmxError::InvalidInput(format!(
            "Can not invert matrix, determinant = {determinant:e}"
        )));
    }
    let mut dest = [[0.0_f32; 3]; 3];
    dest[0][0] = c * (src[1][1] * src[2][2] - src[2][1] * src[1][2]);
    dest[0][1] = -c * (src[0][1] * src[2][2] - src[2][1] * src[0][2]);
    dest[0][2] = c * (src[0][1] * src[1][2] - src[1][1] * src[0][2]);
    dest[1][0] = -c * (src[1][0] * src[2][2] - src[2][0] * src[1][2]);
    dest[1][1] = c * (src[0][0] * src[2][2] - src[2][0] * src[0][2]);
    dest[1][2] = -c * (src[0][0] * src[1][2] - src[1][0] * src[0][2]);
    dest[2][0] = c * (src[1][0] * src[2][1] - src[2][0] * src[1][1]);
    dest[2][1] = -c * (src[0][0] * src[2][1] - src[2][0] * src[0][1]);
    dest[2][2] = c * (src[0][0] * src[1][1] - src[1][0] * src[0][1]);
    Ok(dest)
}

/// `initializeProjectionMatrix`.
fn projection_matrix(inv_m_o: f32, inv_m_h: f32, d_oh: f32, d_hh: f32) -> GmxResult<Matrix3> {
    // Inverse masses relative to the oxygen's, so that almost-zero masses of frozen
    // particles stay inside the single-precision range.
    let inv_m_o_relative = 1.0_f64;
    let inv_m_h_relative = d(inv_m_h) / d(inv_m_o);
    let distance_ratio = d(d_hh) / d(d_oh);
    let mut mat = [[0.0_f32; 3]; 3];
    mat[0][0] = (inv_m_o_relative + inv_m_h_relative) as f32;
    mat[0][1] = (inv_m_o_relative * (1.0 - 0.5 * (distance_ratio * distance_ratio))) as f32;
    mat[0][2] = (inv_m_h_relative * 0.5 * distance_ratio) as f32;
    mat[1][1] = mat[0][0];
    mat[1][2] = mat[0][2];
    mat[2][2] = (inv_m_h_relative + inv_m_h_relative) as f32;
    mat[1][0] = mat[0][1];
    mat[2][0] = mat[0][2];
    mat[2][1] = mat[1][2];
    let mut inv = invert_matrix(&mat)?;
    let r = 1.0_f32 / inv_m_o;
    for row in &mut inv {
        for v in row {
            *v *= r;
        }
    }
    Ok(inv)
}

/// `settleParameters`: the derived geometry of a water model.
///
/// # Errors
/// `InvalidInput` when the constraint coupling matrix cannot be inverted (masses or
/// distances that are zero or not finite); a fatal error upstream.
pub fn settle_parameters(
    m_o: f32,
    m_h: f32,
    inv_m_o: f32,
    inv_m_h: f32,
    d_oh: f32,
    d_hh: f32,
) -> GmxResult<SettleParameters> {
    let wohh = d(m_o) + 2.0 * d(m_h);
    let rc = d(d_hh) / 2.0;
    // dOH * dOH is a single-precision product upstream.
    let h = (d(d_oh * d_oh) - rc * rc).sqrt();
    let ra = 2.0 * d(m_h) * h / wohh;
    Ok(SettleParameters {
        m_o,
        m_h,
        wh: (d(m_h) / wohh) as f32,
        d_oh,
        d_hh,
        ra: ra as f32,
        rb: (h - ra) as f32,
        rc: rc as f32,
        irc2: (1.0 / d(d_hh)) as f32,
        im_o: inv_m_o,
        im_h: inv_m_h,
        inv_d_oh: (1.0 / d(d_oh)) as f32,
        inv_d_hh: (1.0 / d(d_hh)) as f32,
        invmat: projection_matrix(inv_m_o, inv_m_h, d_oh, d_hh)?,
    })
}

/// The SETTLE constraints of a system and their parameters (`SettleData`).
#[derive(Debug, Clone)]
pub struct SettleData {
    mass_weighted: Option<SettleParameters>,
    all_masses1: SettleParameters,
    ow1: Vec<usize>,
    hw2: Vec<usize>,
    hw3: Vec<usize>,
    virfac: Vec<f32>,
    team: Arc<Team>,
}

impl SettleData {
    /// For a water model with the given O-H and H-H distances.
    ///
    /// # Errors
    /// See [`settle_parameters`].
    pub fn new(d_oh: f32, d_hh: f32) -> GmxResult<Self> {
        Ok(Self {
            mass_weighted: None,
            all_masses1: settle_parameters(1.0, 1.0, 1.0, 1.0, d_oh, d_hh)?,
            ow1: Vec::new(),
            hw2: Vec::new(),
            hw3: Vec::new(),
            virfac: Vec::new(),
            team: Arc::default(),
        })
    }

    /// Uses these threads from now on. Their number does not change results.
    pub fn set_team(&mut self, team: &Arc<Team>) {
        self.team = Arc::clone(team);
    }

    /// From a topology (`getSettleTopologyData`): all SETTLE interactions must use the
    /// same masses and distances.
    ///
    /// # Errors
    /// `InvalidInput` when the hydrogens of a SETTLE differ in mass, when two molecule
    /// types have different SETTLE parameters or masses, or when the lists refer to atoms
    /// or parameters that do not exist; `InconsistentInput` when there is no SETTLE at all
    /// (an assertion upstream).
    pub fn from_mtop(mtop: &Mtop) -> GmxResult<Self> {
        let bad = |m: &str| GmxError::InvalidInput(m.to_owned());
        let mut found: Option<[f32; 6]> = None;
        for molt in &mtop.moltype {
            let ilist = &molt.ilist[InteractionFunction::Settle];
            let atoms = &molt.atoms.atom;
            for e in ilist.iatoms.chunks_exact(4) {
                let at = |i: i32| {
                    usize::try_from(i)
                        .ok()
                        .and_then(|i| atoms.get(i))
                        .ok_or_else(|| bad("SETTLE refers to an atom outside its molecule type"))
                };
                let (o, h1, h2) = (at(e[1])?, at(e[2])?, at(e[3])?);
                let params = usize::try_from(e[0]).ok().and_then(|i| mtop.ffparams.iparams.get(i));
                let Some(&IParams::Settle { doh, dhh }) = params else {
                    return Err(bad("SETTLE refers to parameters that are not SETTLE parameters"));
                };
                if h1.m != h2.m || h1.m_b != h2.m_b {
                    return Err(bad(
                        "The hydrogens involved in SETTLE need to have indentical masses",
                    ));
                }
                let this = [o.m, o.m_b, h1.m, h1.m_b, doh, dhh];
                match found {
                    None => found = Some(this),
                    Some(first) if first != this => {
                        return Err(bad(
                            "The [molecules] section of your topology specifies more than one block of a [moleculetype] with a [settles] block which are not identical. Multiple [settles] are only allowed when the masses and SETTLE parameters are identical.",
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
        let Some([_, _, _, _, d_oh, d_hh]) = found else {
            return Err(GmxError::InconsistentInput(
                "getSettleTopologyData expects to find at least one settle type".into(),
            ));
        };
        Self::new(d_oh, d_hh)
    }

    /// Sets the constrained molecules from a SETTLE interaction list `type, O, H, H`
    /// (`setConstraints`). The mass-weighted parameters are taken from the first water the
    /// first time a non-empty list is set. Molecules whose oxygen index is below
    /// `num_home_atoms` contribute to the virial.
    ///
    /// # Errors
    /// `InvalidInput` for a list whose length is not a multiple of four or whose atoms
    /// are outside the mass arrays, and for an atom that is in two molecules: the result would
    /// depend on their order and, upstream, on the vectors and threads.
    pub fn set_constraints(
        &mut self,
        il_settle: &[i32],
        num_home_atoms: usize,
        masses: &[f32],
        inverse_masses: &[f32],
    ) -> GmxResult<()> {
        let bad = |m: &str| GmxError::InvalidInput(m.to_owned());
        if !il_settle.len().is_multiple_of(4) {
            return Err(bad("SETTLE list length is not a multiple of four"));
        }
        let n = masses.len().min(inverse_masses.len());
        let mut atoms = Vec::with_capacity(il_settle.len() / 4);
        for e in il_settle.chunks_exact(4) {
            let a = |i: i32| {
                usize::try_from(i)
                    .ok()
                    .filter(|&i| i < n)
                    .ok_or_else(|| bad("SETTLE atom index out of range"))
            };
            atoms.push([a(e[1])?, a(e[2])?, a(e[3])?]);
        }
        let mut seen = vec![false; n];
        if atoms.iter().flatten().any(|&a| std::mem::replace(&mut seen[a], true)) {
            return Err(bad("an atom is part of two SETTLE constraints"));
        }
        self.ow1.clear();
        self.hw2.clear();
        self.hw3.clear();
        self.virfac.clear();
        if let Some(first) = atoms.first() {
            if self.mass_weighted.is_none() {
                self.mass_weighted = Some(settle_parameters(
                    masses[first[0]],
                    masses[first[1]],
                    inverse_masses[first[0]],
                    inverse_masses[first[1]],
                    self.all_masses1.d_oh,
                    self.all_masses1.d_hh,
                )?);
            }
            for a in &atoms {
                self.ow1.push(a[0]);
                self.hw2.push(a[1]);
                self.hw3.push(a[2]);
                self.virfac.push(if a[0] < num_home_atoms { 1.0 } else { 0.0 });
            }
        }
        Ok(())
    }

    /// Number of constrained water molecules.
    #[must_use]
    pub fn num_settles(&self) -> usize {
        self.ow1.len()
    }

    /// The atoms of each water: oxygen, hydrogen, hydrogen.
    pub(crate) fn waters(&self) -> impl Iterator<Item = [usize; 3]> + '_ {
        let hydrogens = self.hw2.iter().zip(&self.hw3);
        self.ow1.iter().zip(hydrogens).map(|(&o, (&h2, &h3))| [o, h2, h3])
    }

    /// Parameters with the masses of the system; `None` until constraints were set.
    #[must_use]
    pub fn parameters_mass_weighted(&self) -> Option<&SettleParameters> {
        self.mass_weighted.as_ref()
    }

    /// Parameters with all masses one, used for projecting forces.
    #[must_use]
    pub fn parameters_all_masses1(&self) -> &SettleParameters {
        &self.all_masses1
    }

    fn check_atoms(&self, n: usize) -> GmxResult<()> {
        let max = self.ow1.iter().chain(&self.hw2).chain(&self.hw3).max();
        match max {
            Some(&m) if m >= n => Err(GmxError::InvalidInput(format!(
                "SETTLE atom {m} is outside the coordinate array of {n} atoms"
            ))),
            _ => Ok(()),
        }
    }
}

#[inline]
fn dx(pbc: Option<&Pbc>, a: RVec, b: RVec) -> RVec {
    match pbc {
        Some(p) => p.dx_aiuc(a, b).0,
        None => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
    }
}

/// Molecules that one thread takes at a time.
const MOLECULES_AT_A_TIME: usize = 512;

/// What [`settle`] finds for a molecule.
#[derive(Debug, Clone, Copy, Default)]
struct Moved {
    /// Displacements of O, H and H.
    dx: [RVec; 3],
    /// Reference vectors from O to H and H.
    dist: [RVec; 2],
    /// The molecule was too distorted.
    failed: bool,
}

/// What [`settle`] computes for one molecule, or for one in each element of vectors.
struct Solution<T> {
    /// Displacements of O, H and H.
    dx: [[T; 3]; 3],
    /// `1 - sin²` of the angle out of the plane: a molecule is too distorted when it is not
    /// above [`ALMOST_ZERO`].
    flatness: T,
}

const ALMOST_ZERO: f32 = 1e-12;

/// Constrains a molecule: vectors from O to H and H for the reference positions, and for the
/// updated ones.
#[inline(always)]
#[allow(clippy::inline_always)]
fn settle<T: Real>(
    p: &SettleParameters,
    [dist21, dist31]: [[T; 3]; 2],
    [doh2, doh3]: [[T; 3]; 2],
) -> Solution<T> {
    let c = |v: f32| dist21[0].splat(v);
    let invsqrt = |v: T| c(1.0) / v.sqrt();
    let (wh, rc, ra, rb, irc2) = (c(p.wh), c(p.rc), c(p.ra), c(p.rb), c(p.irc2));

    // Only distances are used, never the centre of mass: this keeps systematic
    // rounding out of the oxygen velocity.
    let mut a1 = [c(0.0); 3];
    let mut b1 = [c(0.0); 3];
    let mut c1 = [c(0.0); 3];
    for k in 0..3 {
        a1[k] = -(doh2[k] + doh3[k]) * wh;
    }
    for k in 0..3 {
        b1[k] = doh2[k] + a1[k];
    }
    for k in 0..3 {
        c1[k] = doh3[k] + a1[k];
    }

    let xakszd = dist21[1] * dist31[2] - dist21[2] * dist31[1];
    let yakszd = dist21[2] * dist31[0] - dist21[0] * dist31[2];
    let zakszd = dist21[0] * dist31[1] - dist21[1] * dist31[0];
    let xaksxd = a1[1] * zakszd - a1[2] * yakszd;
    let yaksxd = a1[2] * xakszd - a1[0] * zakszd;
    let zaksxd = a1[0] * yakszd - a1[1] * xakszd;
    let xaksyd = yakszd * zaksxd - zakszd * yaksxd;
    let yaksyd = zakszd * xaksxd - xakszd * zaksxd;
    let zaksyd = xakszd * yaksxd - yakszd * xaksxd;

    let axlng = invsqrt(xaksxd * xaksxd + yaksxd * yaksxd + zaksxd * zaksxd);
    let aylng = invsqrt(xaksyd * xaksyd + yaksyd * yaksyd + zaksyd * zaksyd);
    let azlng = invsqrt(xakszd * xakszd + yakszd * yakszd + zakszd * zakszd);

    let trns1 = [xaksxd * axlng, xaksyd * aylng, xakszd * azlng];
    let trns2 = [yaksxd * axlng, yaksyd * aylng, yakszd * azlng];
    let trns3 = [zaksxd * axlng, zaksyd * aylng, zakszd * azlng];

    let mut b0d = [c(0.0); 2];
    let mut c0d = [c(0.0); 2];
    for k in 0..2 {
        b0d[k] = trns1[k] * dist21[0] + trns2[k] * dist21[1] + trns3[k] * dist21[2];
        c0d[k] = trns1[k] * dist31[0] + trns2[k] * dist31[1] + trns3[k] * dist31[2];
    }
    let a1d_z = trns1[2] * a1[0] + trns2[2] * a1[1] + trns3[2] * a1[2];
    let mut b1d = [c(0.0); 3];
    let mut c1d = [c(0.0); 3];
    for k in 0..3 {
        b1d[k] = trns1[k] * b1[0] + trns2[k] * b1[1] + trns3[k] * b1[2];
        c1d[k] = trns1[k] * c1[0] + trns2[k] * c1[1] + trns3[k] * c1[2];
    }

    let sinphi = a1d_z * invsqrt(ra * ra);
    let mut tmp2 = c(1.0) - sinphi * sinphi;
    // Close to or beyond zero: a severely distorted molecule. The maximum lets the
    // loop continue; the caller is told through the return value.
    let flatness = tmp2;
    tmp2 = tmp2.at_least(c(ALMOST_ZERO));
    let tmp = invsqrt(tmp2);
    let cosphi = tmp2 * tmp;
    let sinpsi = (b1d[2] - c1d[2]) * irc2 * tmp;
    tmp2 = c(1.0) - sinpsi * sinpsi;
    let cospsi = tmp2 * invsqrt(tmp2);

    let a2d_y = ra * cosphi;
    let b2d_x = -rc * cospsi;
    let t1 = -rb * cosphi;
    let t2 = rc * sinpsi * sinphi;
    let b2d_y = t1 - t2;
    let c2d_y = t1 + t2;

    let alpha = b2d_x * (b0d[0] - c0d[0]) + b0d[1] * b2d_y + c0d[1] * c2d_y;
    let beta = b2d_x * (c0d[1] - b0d[1]) + b0d[0] * b2d_y + c0d[0] * c2d_y;
    let gamma = b0d[0] * b1d[1] - b1d[0] * b0d[1] + c0d[0] * c1d[1] - c1d[0] * c0d[1];
    let al2be2 = alpha * alpha + beta * beta;
    tmp2 = al2be2 - gamma * gamma;
    let sinthe = (alpha * gamma - beta * tmp2 * invsqrt(tmp2)) * invsqrt(al2be2 * al2be2);

    tmp2 = c(1.0) - sinthe * sinthe;
    let costhe = tmp2 * invsqrt(tmp2);

    let a3d = [-a2d_y * sinthe, a2d_y * costhe, a1d_z];
    let b3d = [b2d_x * costhe - b2d_y * sinthe, b2d_x * sinthe + b2d_y * costhe, b1d[2]];
    let c3d = [-b2d_x * costhe - c2d_y * sinthe, -b2d_x * sinthe + c2d_y * costhe, c1d[2]];

    let back = |t: &[T; 3], q: &[T; 3]| t[0] * q[0] + t[1] * q[1] + t[2] * q[2];
    let a3 = [back(&trns1, &a3d), back(&trns2, &a3d), back(&trns3, &a3d)];
    let b3 = [back(&trns1, &b3d), back(&trns2, &b3d), back(&trns3, &b3d)];
    let c3 = [back(&trns1, &c3d), back(&trns2, &c3d), back(&trns3, &c3d)];

    let difference = |a: [T; 3], b: [T; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    Solution { dx: [difference(a3, a1), difference(b3, b1), difference(c3, c1)], flatness }
}

/// Constrains some of the molecules, as many at a time as there are elements in a vector.
struct Molecules<'a> {
    p: &'a SettleParameters,
    pbc: Option<&'a Pbc>,
    /// The atoms O, H and H.
    atoms: [&'a [usize]; 3],
    x: &'a [RVec],
    xprime: &'a [RVec],
    moved: &'a mut [Moved],
}

/// Vectors from the atoms `from` to the atoms `to`.
#[inline(always)]
#[allow(clippy::inline_always)]
fn bonds<S: Simd>(
    simd: S,
    pbc: Option<&Pbc>,
    short: Vector<S>,
    x: &[RVec],
    from: &[usize; MAX_WIDTH],
    to: &[usize; MAX_WIDTH],
) -> [Vector<S>; 3] {
    let mut d = [[0.0_f32; MAX_WIDTH]; 3];
    for (l, (&a, &b)) in to.iter().zip(from).enumerate() {
        let (a, b) = (x[a], x[b]);
        (0..3).for_each(|k| d[k][l] = a[k] - b[k]);
    }
    let v = d.map(
        #[inline(always)]
        |d| Vector::load(simd, &d),
    );
    if (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).all_less_than(short) {
        return v;
    }
    for (l, (&a, &b)) in to.iter().zip(from).enumerate() {
        let shortest = dx(pbc, x[a], x[b]);
        (0..3).for_each(|k| d[k][l] = shortest[k]);
    }
    d.map(
        #[inline(always)]
        |d| Vector::load(simd, &d),
    )
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn arrays<S: Simd>(v: [Vector<S>; 3]) -> [[f32; MAX_WIDTH]; 3] {
    [v[0].to_array(), v[1].to_array(), v[2].to_array()]
}

#[allow(clippy::inline_always)]
impl WithSimd for Molecules<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self { p, pbc, atoms, x, xprime, moved } = self;
        let width = Vector::<S>::WIDTH.min(MAX_WIDTH);
        let short = Vector::new(simd, pbc.map_or(f32::INFINITY, Pbc::unshifted_length2));
        for (group, moved) in moved.chunks_mut(width).enumerate() {
            // The last molecule fills what is left of the vectors.
            let last = group * width + moved.len() - 1;
            let [o, h2, h3]: [[usize; MAX_WIDTH]; 3] =
                atoms.map(|a| std::array::from_fn(|l| a[(group * width + l).min(last)]));
            let dist = [bonds(simd, pbc, short, x, &o, &h2), bonds(simd, pbc, short, x, &o, &h3)];
            let updated = [
                bonds(simd, pbc, short, xprime, &o, &h2),
                bonds(simd, pbc, short, xprime, &o, &h3),
            ];
            let solution = settle(p, dist, updated);
            let dist = dist.map(arrays);
            let dx = solution.dx.map(arrays);
            let flatness = solution.flatness.to_array();
            for (l, moved) in moved.iter_mut().enumerate() {
                let l = l % MAX_WIDTH;
                *moved = Moved {
                    dx: dx.map(|v| [v[0][l], v[1][l], v[2][l]]),
                    dist: dist.map(|v| [v[0][l], v[1][l], v[2][l]]),
                    failed: flatness[l] <= ALMOST_ZERO,
                };
            }
        }
    }
}

/// Constrains the water molecules of `settled` (`csettle`, scalar path).
///
/// `x` holds the reference positions (before the update), `xprime` the updated positions,
/// which are corrected in place. With `v`, the velocities are corrected by the position
/// change times `invdt`. With `vir_r_m_dr`, the constraint virial contribution
/// −Σ r ⊗ m Δr is added to the tensor.
///
/// Returns `true` when a molecule was too distorted to be settled (`bErrorHasOccurred`);
/// the positions are then not meaningful and the caller must stop the simulation.
///
/// # Errors
/// `InvalidInput` when constraints were not set, or when arrays are shorter than the
/// atom indices of the constraints.
pub fn csettle(
    settled: &SettleData,
    pbc: Option<&Pbc>,
    x: &[RVec],
    xprime: &mut [RVec],
    invdt: f32,
    mut v: Option<&mut [RVec]>,
    vir_r_m_dr: Option<&mut Matrix3>,
) -> GmxResult<bool> {
    if settled.num_settles() == 0 {
        return Ok(false);
    }
    let Some(p) = settled.parameters_mass_weighted() else {
        return Err(GmxError::InvalidInput("SETTLE constraints were not set".into()));
    };
    let n = x.len().min(xprime.len()).min(v.as_ref().map_or(usize::MAX, |v| v.len()));
    settled.check_atoms(n)?;

    let calc_virial = vir_r_m_dr.is_some();
    let mut error = false;
    let mut sum_r_m_dr = [[0.0_f32; 3]; 3];
    let mut apply = |i: usize, moved: &Moved, xprime: &mut [RVec]| {
        let atoms = [settled.ow1[i], settled.hw2[i], settled.hw3[i]];
        error |= moved.failed;
        for (atom, dx) in atoms.into_iter().zip(&moved.dx) {
            (0..3).for_each(|k| xprime[atom][k] += dx[k]);
        }
        if let Some(v) = v.as_deref_mut() {
            // gmx::fma of the scalar back end: a product and a sum, not fused.
            for (atom, dx) in atoms.into_iter().zip(&moved.dx) {
                (0..3).for_each(|k| v[atom][k] += dx[k] * invdt);
            }
        }
        if calc_virial {
            let ([dx_ow1, dx_hw2, dx_hw3], [dist21, dist31]) = (moved.dx, moved.dist);
            let x_ow1 = x[atoms[0]];
            let filter = settled.virfac[i];
            let m_of = filter * p.m_o;
            let m_hf = filter * p.m_h;
            let mut mdo = [0.0_f32; 3];
            let mut mdb = [0.0_f32; 3];
            let mut mdc = [0.0_f32; 3];
            for k in 0..3 {
                mdb[k] = m_hf * dx_hw2[k];
                mdc[k] = m_hf * dx_hw3[k];
                mdo[k] = m_of * dx_ow1[k] + mdb[k] + mdc[k];
            }
            for d2 in 0..3 {
                for k in 0..3 {
                    sum_r_m_dr[d2][k] -=
                        x_ow1[d2] * mdo[k] + dist21[d2] * mdb[k] + dist31[d2] * mdc[k];
                }
            }
        }
    };
    let team = &settled.team;
    let some = |first: usize, xprime: &[RVec], moved: &mut [Moved]| {
        let atoms =
            [&settled.ow1, &settled.hw2, &settled.hw3].map(|a| &a[first..first + moved.len()]);
        Level::widest().run(Molecules { p, pbc, atoms, x, xprime, moved });
    };
    if team.threads() == 1 {
        // In pieces that stay in the cache.
        let mut moved = [Moved::default(); 64];
        for first in (0..settled.num_settles()).step_by(moved.len()) {
            let count = moved.len().min(settled.num_settles() - first);
            some(first, xprime, &mut moved[..count]);
            (first..).zip(&moved[..count]).for_each(|(i, moved)| apply(i, moved, xprime));
        }
    } else {
        // The threads compute, and the results are applied in the order of the molecules.
        let mut all: Vec<Moved> = team.scratch(settled.num_settles());
        let shared = &*xprime;
        let pieces = all.chunks_mut(MOLECULES_AT_A_TIME).enumerate().collect();
        team.for_each(pieces, |(piece, moved): (usize, &mut [Moved])| {
            some(piece * MOLECULES_AT_A_TIME, shared, moved);
        });
        all.iter().enumerate().for_each(|(i, moved)| apply(i, moved, xprime));
        team.recycle(all);
    }

    if let Some(vir) = vir_r_m_dr {
        for d2 in 0..3 {
            for k in 0..3 {
                vir[d2][k] += sum_r_m_dr[d2][k];
            }
        }
    }
    Ok(error)
}

/// Projects the SETTLE constraint components out of a derivative (`settle_proj`).
///
/// `der` is the derivative of the coordinates `x` (velocities, or forces when
/// `for_force`, which selects the parameters with unit masses); the correction is
/// subtracted from `derp`, which may hold the same values as `der`. `iatoms` is a SETTLE
/// list `type, O, H, H`. Molecules whose oxygen index is below three times
/// `calcvir_atom_end` add to `vir_r_m_dder` when it is given (as upstream, see the source).
///
/// # Errors
/// `InvalidInput` when the mass-weighted parameters are needed but constraints were not
/// set, or when the list refers to atoms outside the arrays.
#[allow(clippy::too_many_arguments)]
pub fn settle_proj(
    settled: &SettleData,
    for_force: bool,
    iatoms: &[i32],
    pbc: Option<&Pbc>,
    x: &[RVec],
    der: &[RVec],
    derp: &mut [RVec],
    calcvir_atom_end: usize,
    mut vir_r_m_dder: Option<&mut Matrix3>,
) -> GmxResult<()> {
    let bad = |m: &str| GmxError::InvalidInput(m.to_owned());
    let p = if for_force {
        settled.parameters_all_masses1()
    } else {
        settled.parameters_mass_weighted().ok_or_else(|| bad("SETTLE constraints were not set"))?
    };
    if !iatoms.len().is_multiple_of(4) {
        return Err(bad("SETTLE list length is not a multiple of four"));
    }
    let n = x.len().min(der.len()).min(derp.len());
    let (im_o, im_h, d_oh, d_hh, inv_d_oh, inv_d_hh) =
        (p.im_o, p.im_h, p.d_oh, p.d_hh, p.inv_d_oh, p.inv_d_hh);
    let invmat = p.invmat;
    for e in iatoms.chunks_exact(4) {
        let a = |i: i32| {
            usize::try_from(i)
                .ok()
                .filter(|&i| i < n)
                .ok_or_else(|| bad("SETTLE atom index out of range"))
        };
        let (ow1, hw2, hw3) = (a(e[1])?, a(e[2])?, a(e[3])?);
        let mut roh2 = dx(pbc, x[ow1], x[hw2]);
        let mut roh3 = dx(pbc, x[ow1], x[hw3]);
        let mut rhh = dx(pbc, x[hw2], x[hw3]);
        for m in 0..3 {
            roh2[m] *= inv_d_oh;
            roh3[m] *= inv_d_oh;
            rhh[m] *= inv_d_hh;
        }
        // Projections of the derivative on the three bonds.
        let mut dc = [0.0_f32; 3];
        for m in 0..3 {
            dc[0] += (der[ow1][m] - der[hw2][m]) * roh2[m];
            dc[1] += (der[ow1][m] - der[hw3][m]) * roh3[m];
            dc[2] += (der[hw2][m] - der[hw3][m]) * rhh[m];
        }
        let mut fc = [0.0_f32; 3];
        for m in 0..3 {
            fc[m] = invmat[m][0] * dc[0] + invmat[m][1] * dc[1] + invmat[m][2] * dc[2];
        }
        for m in 0..3 {
            derp[ow1][m] -= im_o * (fc[0] * roh2[m] + fc[1] * roh3[m]);
            derp[hw2][m] -= im_h * (-fc[0] * roh2[m] + fc[2] * rhh[m]);
            derp[hw3][m] -= im_h * (-fc[1] * roh3[m] - fc[2] * rhh[m]);
        }
        // Upstream multiplies the bound by DIM and compares it with the atom index (the
        // index was once an offset into a flat array): the bound is three times as far.
        if ow1 < calcvir_atom_end.saturating_mul(3)
            && let Some(vir) = vir_r_m_dder.as_deref_mut()
        {
            for m in 0..3 {
                for m2 in 0..3 {
                    vir[m][m2] += d_oh * roh2[m] * roh2[m2] * fc[0]
                        + d_oh * roh3[m] * roh3[m2] * fc[1]
                        + d_hh * rhh[m] * rhh[m2] * fc[2];
                }
            }
        }
    }
    Ok(())
}
