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
// Ported from: src/gromacs/mdlib/coupling.cpp @ ee69e670
// Ported from: src/gromacs/mdtypes/state.cpp @ ee69e670
// Ported from: src/gromacs/pbcutil/boxutilities.cpp @ ee69e670
// Ported from: src/gromacs/math/include/gromacs/math/boxmatrix.h @ ee69e670

//! Pressure coupling: the change of the box and the scaling of the coordinates.
//!
//! Berendsen and C-rescale coupling scale after the coordinate update, from the pressure
//! of that step. Parrinello-Rahman coupling gives the box a velocity before the update,
//! which acts on the velocities ([`ParrinelloRahman::m`], for
//! [`crate::LeapfrogStep::parrinello_rahman_m`]), and moves box and coordinates after it.

use gmx_core::math::is_triclinic;
use gmx_core::random::{NormalDistribution, RandomDomain, ThreeFry2x64};
use gmx_core::units::{BOLTZ, PRESFAC};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

use super::bad;
use super::temperature::check_groups;
use crate::{PressureCoupling, do_per_step};

/// `PressureCouplingType`, in the order of the run input file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum PressureCouplingType {
    Isotropic,
    SemiIsotropic,
    Anisotropic,
    SurfaceTension,
}

/// `PressureCouplingOptions` and the box deformation of the run input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PressureOptions {
    /// Algorithm.
    pub pcoupl: PressureCoupling,
    /// Which box components change together.
    pub kind: PressureCouplingType,
    /// Coupling period in steps.
    pub nstpcouple: i32,
    /// Coupling time (ps).
    pub tau_p: f32,
    /// Reference pressure (bar); with surface tension coupling, the xx and yy elements
    /// are surface tension times number of surfaces (bar nm).
    pub ref_p: Matrix3,
    /// Compressibility (1/bar).
    pub compress: Matrix3,
    /// Box deformation rate (nm/ps); its non-zero elements are not kept proportional.
    pub deform: Matrix3,
}

impl PressureOptions {
    /// Whether some elements of the box keep their ratio to the xx element.
    pub(crate) fn preserves_shape(&self) -> bool {
        self.preserved_columns() > 0
    }

    /// The number of leading columns of the box that keep their ratio to the xx element,
    /// 0 when the box shape is free (`shouldPreserveBoxShape`).
    fn preserved_columns(&self) -> usize {
        if self.pcoupl == PressureCoupling::No || self.deform[0][0] != 0.0 {
            return 0;
        }
        match self.kind {
            PressureCouplingType::Isotropic => 3,
            PressureCouplingType::SemiIsotropic => 2,
            PressureCouplingType::Anisotropic | PressureCouplingType::SurfaceTension => 0,
        }
    }

    fn factor(&self, i: usize, j: usize, dt: f32) -> f32 {
        self.compress[i][j] * dt / self.tau_p
    }
}

/// Calls `f` for the elements of the second and third box vectors that keep their ratio
/// to the xx element (`do_box_rel`).
fn for_preserved(
    options: &PressureOptions,
    b: &mut Matrix3,
    mut f: impl FnMut(&mut Matrix3, usize, usize),
) {
    let deform = &options.deform;
    for d in 1..3 {
        for n in 0..options.preserved_columns() {
            // The zx element also changes when a deformed zy element is wrapped.
            let coupled =
                d == 2 && n == 0 && deform[2][1] != 0.0 && (b[1][0] != 0.0 || deform[1][0] != 0.0);
            if deform[d][n] == 0.0 && !coupled {
                f(b, d, n);
            }
        }
    }
}

/// The ratios of the box elements to the xx element that coupling keeps
/// (`do_box_rel` with `bInit`, called by `set_box_rel`, which corrects the box first).
#[must_use]
pub fn box_shape(options: &PressureOptions, b: &Matrix3) -> Matrix3 {
    let mut rel = [[0.0; 3]; 3];
    for_preserved(options, &mut b.clone(), |b, d, n| rel[d][n] = b[d][n] / b[0][0]);
    rel
}

/// Restores the shape `box_rel` (from [`box_shape`]) of a box or box velocity
/// (`preserveBoxShape`).
pub fn preserve_box_shape(options: &PressureOptions, box_rel: &Matrix3, b: &mut Matrix3) {
    for_preserved(options, b, |b, d, n| b[d][n] = b[0][0] * box_rel[d][n]);
}

fn is_box_matrix(m: &Matrix3) -> bool {
    m[0][1] == 0.0 && m[0][2] == 0.0 && m[1][2] == 0.0
}

/// Inverse of a lower triangular matrix (`invertBoxMatrix`).
///
/// # Errors
/// `Range` when the determinant is too close to zero, `InvalidInput` when an element
/// above the diagonal is not zero (upstream asserts).
pub fn invert_box_matrix(src: &Matrix3) -> GmxResult<Matrix3> {
    if !is_box_matrix(src) {
        return Err(bad("the box matrix is not lower triangular"));
    }
    if f64::from((src[0][0] * src[1][1] * src[2][2]).abs()) <= f64::from(100.0 * f32::MIN_POSITIVE)
    {
        return Err(GmxError::Range(
            "Cannot invert matrix, determinant is too close to zero".to_owned(),
        ));
    }
    let mut m = [[0.0_f32; 3]; 3];
    m[0][0] = 1.0 / src[0][0];
    m[1][1] = 1.0 / src[1][1];
    m[2][2] = 1.0 / src[2][2];
    m[2][0] = (src[1][0] * src[2][1] * m[1][1] - src[2][0]) * m[0][0] * m[2][2];
    m[1][0] = -src[1][0] * m[0][0] * m[1][1];
    m[2][1] = -src[2][1] * m[1][1] * m[2][2];
    Ok(m)
}

/// Inverse mass of each box element, without the pressure unit
/// (`calcParrinelloRahmanInvMass`).
pub(crate) fn parrinello_rahman_inverse_mass(options: &PressureOptions, b: &Matrix3) -> Matrix3 {
    let larger = |a: f32, b: f32| if a < b { b } else { a };
    let length = larger(larger(b[0][0], b[1][1]), b[2][2]);
    let below = f64::from(3.0 * options.tau_p * options.tau_p * length);
    let pi = std::f64::consts::PI;
    options.compress.map(|row| row.map(|c| ((4.0 * pi * pi * f64::from(c)) / below) as f32))
}

/// `productOfInvBoxAndBoxMatrix`: exactly diagonal without off-diagonal compressibility.
fn inverse_times(options: &PressureOptions, a: &Matrix3, b: &Matrix3) -> Matrix3 {
    let mut m = [[0.0_f32; 3]; 3];
    for d in 0..3 {
        m[d][d] = a[d][d] * b[d][d];
    }
    if is_triclinic(&options.compress) {
        m[1][0] = a[1][0] * b[0][0] + a[1][1] * b[1][0];
        m[2][0] = a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0];
        m[2][1] = a[2][1] * b[1][1] + a[2][2] * b[2][1];
    }
    m
}

/// What Parrinello-Rahman coupling does to the particles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParrinelloRahman {
    /// Velocity scaling matrix M.
    pub m: Matrix3,
    /// Relative change µ of the box, which scales the coordinates.
    pub mu: Matrix3,
    /// A box element changes by more than 1% of the box length: the system may not be
    /// equilibrated. Upstream writes a warning to the log.
    pub large_change: bool,
}

fn scaling_from_velocity(
    options: &PressureOptions,
    dt: f32,
    b: &Matrix3,
    box_rel: &Matrix3,
    boxv: &mut Matrix3,
) -> GmxResult<ParrinelloRahman> {
    let inverse = invert_box_matrix(b)?;
    preserve_box_shape(options, box_rel, boxv);
    let m = inverse_times(options, &inverse, boxv);
    // The box at the end of the period.
    let mut next = [[0.0_f32; 3]; 3];
    for d in 0..3 {
        for n in 0..=d {
            next[d][n] = b[d][n] + dt * boxv[d][n];
        }
    }
    preserve_box_shape(options, box_rel, &mut next);
    let mu = inverse_times(options, &inverse, &next);
    Ok(ParrinelloRahman { m, mu, large_change: false })
}

/// Scaling matrices for a present box velocity, at the start of a run
/// (`init_parrinellorahman`). `dt` is the coupling period.
///
/// # Errors
/// As [`invert_box_matrix`].
pub fn init_parrinello_rahman(
    options: &PressureOptions,
    dt: f32,
    b: &Matrix3,
    box_rel: &Matrix3,
    boxv: &mut Matrix3,
) -> GmxResult<ParrinelloRahman> {
    scaling_from_velocity(options, dt, b, box_rel, boxv)
}

/// Accelerates the box towards the reference pressure over the period `dt`
/// (`parrinellorahman_pcoupl`).
///
/// # Errors
/// As [`invert_box_matrix`].
pub fn parrinello_rahman_pcoupl(
    options: &PressureOptions,
    dt: f32,
    pres: &Matrix3,
    b: &Matrix3,
    box_rel: &Matrix3,
    boxv: &mut Matrix3,
) -> GmxResult<ParrinelloRahman> {
    let vol = b[0][0] * b[1][1] * b[2][2];
    let inverse = invert_box_matrix(b)?;
    let winv = parrinello_rahman_inverse_mass(options, b);

    let mut pdiff = [[0.0_f32; 3]; 3];
    for d in 0..3 {
        for n in 0..3 {
            pdiff[d][n] = pres[d][n] - options.ref_p[d][n];
        }
    }
    if options.kind == PressureCouplingType::SurfaceTension {
        let xy = (0.5 * f64::from(pres[0][0] + pres[1][1])) as f32;
        for d in 0..2 {
            pdiff[d][d] = xy - (pres[2][2] - options.ref_p[d][d] / b[d][d]);
        }
    }

    // The "force" on the box: transpose(inverse) · pdiff.
    let mut t1 = [[0.0_f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            t1[i][j] = inverse[0][i] * pdiff[0][j]
                + inverse[1][i] * pdiff[1][j]
                + inverse[2][i] * pdiff[2][j];
        }
    }
    // Move the elements above the diagonal below it: the box stays lower triangular.
    for d in 0..3 {
        for n in 0..d {
            t1[d][n] += t1[n][d];
            t1[n][d] = 0.0;
        }
    }
    match options.kind {
        PressureCouplingType::Anisotropic => {
            for d in 0..3 {
                for n in 0..=d {
                    t1[d][n] *= winv[d][n] * vol;
                }
            }
        }
        PressureCouplingType::Isotropic => {
            // Equal relative accelerations with the same change of volume.
            let total = b[0][0] * b[1][1] * t1[2][2]
                + b[0][0] * t1[1][1] * b[2][2]
                + t1[0][0] * b[1][1] * b[2][2];
            let relative = total / (3.0 * vol);
            for d in 0..3 {
                for n in 0..=d {
                    t1[d][n] = winv[0][0] * vol * relative * b[d][n];
                }
            }
        }
        PressureCouplingType::SemiIsotropic | PressureCouplingType::SurfaceTension => {
            // The same for the area in the xy plane.
            let total = b[0][0] * t1[1][1] + t1[0][0] * b[1][1];
            let relative = total / (2.0 * b[0][0] * b[1][1]);
            for d in 0..2 {
                for n in 0..=d {
                    t1[d][n] = winv[d][n] * vol * relative * b[d][n];
                }
            }
            for n in 0..3 {
                t1[2][n] *= winv[2][n] * vol;
            }
        }
    }

    let mut largest = 0.0_f32;
    for d in 0..3 {
        for n in 0..=d {
            boxv[d][n] += dt * t1[d][n];
            let change = (dt * boxv[d][n] / b[d][d]).abs();
            if change > largest {
                largest = change;
            }
        }
    }
    let scaling = scaling_from_velocity(options, dt, b, box_rel, boxv)?;
    Ok(ParrinelloRahman { large_change: f64::from(largest) > 0.01, ..scaling })
}

/// Input of [`scaling_matrix`] besides the options and the box.
#[derive(Debug, Clone, Copy)]
pub struct PressureStep<'a> {
    /// The step number, for the noise of C-rescale coupling.
    pub step: i64,
    /// Coupling period (ps).
    pub dt: f32,
    /// `ld_seed`.
    pub seed: i64,
    /// Temperature of the system (K), for the noise of C-rescale coupling.
    pub ensemble_temperature: f32,
    /// Pressure tensor (bar).
    pub pres: &'a Matrix3,
    /// Virial of the forces.
    pub force_virial: &'a Matrix3,
    /// Virial of the constraints.
    pub constraint_virial: &'a Matrix3,
    /// Velocity of the MTTK barostat ([`super::trotter::NoseHooverState::veta`]).
    pub veta: f32,
}

/// The scaling matrix µ of Berendsen or C-rescale coupling
/// (`pressureCouplingCalculateScalingMatrix`). The work it does on the system is
/// subtracted from `baros_integral`.
///
/// Returns µ and whether it scales a dimension by more than 1%, for which upstream
/// prints a warning.
///
/// # Errors
/// `InvalidInput` for other algorithms and for C-rescale coupling with anisotropic
/// scaling, which upstream does not have.
pub fn scaling_matrix(
    options: &PressureOptions,
    p: &PressureStep<'_>,
    b: &Matrix3,
    baros_integral: &mut f64,
) -> GmxResult<(Matrix3, bool)> {
    let (mut scalar, mut xy) = (0.0_f32, 0.0_f32);
    for d in 0..3 {
        scalar += p.pres[d][d] / 3.0;
        if d != 2 {
            xy += p.pres[d][d] / 2.0;
        }
    }
    let mut mu = match options.pcoupl {
        PressureCoupling::Berendsen => berendsen(options, p, b, scalar, xy),
        PressureCoupling::CRescale => c_rescale(options, p, b, scalar, xy)?,
        _ => return Err(bad("this pressure coupling algorithm has no scaling matrix")),
    };
    // Rotate the box back to lower triangular, to first order.
    for (d, n) in [(1, 0), (2, 0), (2, 1)] {
        mu[d][n] += mu[n][d];
        mu[n][d] = 0.0;
    }
    for d in 0..3 {
        for n in 0..=d {
            let one = if n == d { 1.0 } else { 0.0 };
            let virial = p.force_virial[d][n] + p.constraint_virial[d][n];
            *baros_integral -= f64::from(2.0 * (mu[d][n] - one) * virial);
        }
    }
    let large = (0..3).any(|d| {
        let m = f64::from(mu[d][d]);
        m < 0.99 || m > 1.01
    });
    Ok((mu, large))
}

fn berendsen(
    options: &PressureOptions,
    p: &PressureStep<'_>,
    b: &Matrix3,
    scalar: f32,
    xy: f32,
) -> Matrix3 {
    let (ref_p, pres) = (&options.ref_p, p.pres);
    let from_one = |change: f32| (1.0 - f64::from(change)) as f32;
    let element = |d: usize, n: usize, pressure: f32| {
        options.factor(d, n, p.dt) * (ref_p[d][n] - pressure) / 3.0
    };
    let mut mu = [[0.0_f32; 3]; 3];
    match options.kind {
        PressureCouplingType::Isotropic => {
            for d in 0..3 {
                mu[d][d] = from_one(element(d, d, scalar));
            }
        }
        PressureCouplingType::SemiIsotropic => {
            for (d, pressure) in [xy, xy, pres[2][2]].into_iter().enumerate() {
                mu[d][d] = from_one(element(d, d, pressure));
            }
        }
        PressureCouplingType::Anisotropic => {
            for d in 0..3 {
                for n in 0..3 {
                    let change = element(d, n, pres[d][n]);
                    mu[d][n] = if d == n { from_one(change) } else { 0.0 - change };
                }
            }
        }
        PressureCouplingType::SurfaceTension => {
            // Without compressibility along z there is no correction of its pressure.
            let correction = if options.compress[2][2] == 0.0 {
                0.0
            } else {
                p.dt / options.tau_p * (ref_p[2][2] - pres[2][2])
            };
            mu[2][2] = from_one(options.compress[2][2] * correction);
            for d in 0..2 {
                let change = options.factor(d, d, p.dt)
                    * (ref_p[d][d] / (mu[2][2] * b[2][2]) - (pres[2][2] + correction - xy))
                    / 2.0;
                mu[d][d] = (1.0 + f64::from(change)) as f32;
            }
        }
    }
    mu
}

fn c_rescale(
    options: &PressureOptions,
    p: &PressureStep<'_>,
    b: &Matrix3,
    scalar: f32,
    xy: f32,
) -> GmxResult<Matrix3> {
    let mut rng = ThreeFry2x64::<64>::new(p.seed as u64, RandomDomain::Barostat);
    let mut normal = NormalDistribution::<f32>::new(0.0, 1.0);
    rng.restart(p.step as u64, 0)?;
    let vol = f64::from(b[0][0] * b[1][1] * b[2][2]);
    let kt = (f64::from(p.ensemble_temperature) * BOLTZ) as f32;
    let kt = f64::from(if kt < 0.0 { 0.0 } else { kt });
    let ref_p = &options.ref_p;
    let element = |d: usize, mean: f32, noise: &dyn Fn(f64) -> f64| {
        let factor = options.factor(d, d, p.dt);
        let drift = -factor * mean / 3.0;
        (f64::from(drift) + noise(f64::from(factor))).exp() as f32
    };
    let mut mu = [[0.0_f32; 3]; 3];
    let gauss = f64::from(normal.sample(&mut rng)?);
    match options.kind {
        PressureCouplingType::Isotropic => {
            for d in 0..3 {
                mu[d][d] = element(d, ref_p[d][d] - scalar, &|factor| {
                    (2.0 * kt * factor * PRESFAC / vol).sqrt() * gauss / 3.0
                });
            }
        }
        PressureCouplingType::SemiIsotropic => {
            let gauss2 = f64::from(normal.sample(&mut rng)?);
            for d in 0..2 {
                mu[d][d] = element(d, ref_p[d][d] - xy, &|factor| {
                    (4.0 * kt * factor * PRESFAC / vol / 3.0).sqrt() / 2.0 * gauss
                });
            }
            mu[2][2] = element(2, ref_p[2][2] - p.pres[2][2], &|factor| {
                (2.0 * kt * factor * PRESFAC / vol / 3.0).sqrt() * gauss2
            });
        }
        PressureCouplingType::SurfaceTension => {
            let gauss2 = f64::from(normal.sample(&mut rng)?);
            for d in 0..2 {
                mu[d][d] = element(d, ref_p[2][2] - ref_p[d][d] / b[2][2] - xy, &|factor| {
                    (4.0 / 3.0 * kt * factor * PRESFAC / vol).sqrt() / 2.0 * gauss
                });
            }
            mu[2][2] = element(2, ref_p[2][2] - p.pres[2][2], &|factor| {
                (2.0 / 3.0 * kt * factor * PRESFAC / vol).sqrt() * gauss2
            });
        }
        PressureCouplingType::Anisotropic => {
            return Err(bad("C-rescale pressure coupling type Anisotropic not supported yet"));
        }
    }
    Ok(mu)
}

/// Freeze groups: their frozen dimensions, and the group of each atom (empty when all
/// atoms are in group 0).
#[derive(Debug, Clone, Copy)]
pub struct Freeze<'a> {
    /// Frozen dimensions of each group.
    pub dims: &'a [[bool; 3]],
    /// Group of each atom.
    pub groups: &'a [u16],
}

/// Scales vectors by the transpose of the lower triangular matrix `mu`, except along
/// frozen dimensions.
fn scale(mu: &Matrix3, freeze: Option<&Freeze<'_>>, x: &mut [RVec]) {
    for (n, x) in x.iter_mut().enumerate() {
        let frozen =
            freeze.map_or([false; 3], |f| f.dims[f.groups.get(n).map_or(0, |&g| usize::from(g))]);
        if !frozen[0] {
            x[0] = mu[0][0] * x[0] + mu[1][0] * x[1] + mu[2][0] * x[2];
        }
        if !frozen[1] {
            x[1] = mu[1][1] * x[1] + mu[2][1] * x[2];
        }
        if !frozen[2] {
            x[2] *= mu[2][2];
        }
    }
}

/// Box variables that pressure coupling changes.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BarostatState {
    /// The box.
    pub box_: Matrix3,
    /// Its shape, from [`box_shape`].
    pub box_rel: Matrix3,
    /// Its velocity (Parrinello-Rahman and MTTK).
    pub boxv: Matrix3,
    /// See [`super::CoupledState::baros_integral`].
    pub baros_integral: f64,
}

/// The part of pressure coupling before the coordinate update, for Parrinello-Rahman
/// coupling one step after each multiple of the coupling period (steps 1, n + 1, …)
/// (`update_pcouple_before_coordinates`). `pres` is the pressure of the previous step.
/// Returns `None` when there is nothing to do; the matrices of the last call then stay
/// in use.
///
/// # Errors
/// As [`parrinello_rahman_pcoupl`].
pub fn update_pcouple_before_coordinates(
    options: &PressureOptions,
    step: i64,
    dt: f32,
    pres: &Matrix3,
    state: &mut BarostatState,
) -> GmxResult<Option<ParrinelloRahman>> {
    let period = i64::from(options.nstpcouple);
    if options.pcoupl != PressureCoupling::ParrinelloRahman
        || !do_per_step(step + period - 1, period)
    {
        return Ok(None);
    }
    let dt = options.nstpcouple as f32 * dt;
    let BarostatState { box_, box_rel, boxv, .. } = state;
    parrinello_rahman_pcoupl(options, dt, pres, box_, box_rel, boxv).map(Some)
}

/// Whether [`update_pcouple_after_coordinates`] changes positions or velocities in this step.
pub(crate) fn scales_coordinates(options: &PressureOptions, step: i64) -> bool {
    let period = i64::from(options.nstpcouple);
    match options.pcoupl {
        PressureCoupling::Berendsen | PressureCoupling::CRescale => do_per_step(step, period),
        PressureCoupling::ParrinelloRahman => do_per_step(step + period - 1, period),
        _ => false,
    }
}

/// The part of pressure coupling after the coordinate update
/// (`update_pcouple_after_coordinates`): changes the box and scales the coordinates `x`,
/// and with C-rescale coupling the velocities `v`.
///
/// `p.dt` is the time step here, not the coupling period. `mu` is the matrix of
/// [`update_pcouple_before_coordinates`]; Berendsen and C-rescale coupling set it.
/// Returns whether the box was scaled by more than 1% (Berendsen and C-rescale only).
///
/// Upstream deforms the box last; call [`crate::deform::BoxDeformation::apply`] after it.
///
/// # Errors
/// As [`scaling_matrix`]; `InvalidInput` when arrays do not match.
pub fn update_pcouple_after_coordinates(
    options: &PressureOptions,
    p: &PressureStep<'_>,
    freeze: &Freeze<'_>,
    mu: &mut Matrix3,
    state: &mut BarostatState,
    x: &mut [RVec],
    v: &mut [RVec],
) -> GmxResult<bool> {
    check_groups(freeze.dims.len(), freeze.groups, x.len())?;
    if v.len() != x.len() {
        return Err(bad("arrays of different lengths"));
    }
    let period = i64::from(options.nstpcouple);
    let dt = options.nstpcouple as f32 * p.dt;
    match options.pcoupl {
        PressureCoupling::Berendsen | PressureCoupling::CRescale => {
            if !do_per_step(p.step, period) {
                return Ok(false);
            }
            let p = PressureStep { dt, ..*p };
            let large;
            (*mu, large) = scaling_matrix(options, &p, &state.box_, &mut state.baros_integral)?;
            if options.pcoupl == PressureCoupling::CRescale {
                scale(&invert_box_matrix(mu)?, Some(freeze), v);
            }
            scale(mu, Some(freeze), x);
            scale(mu, None, &mut state.box_);
            preserve_box_shape(options, &state.box_rel, &mut state.box_);
            Ok(large)
        }
        PressureCoupling::ParrinelloRahman => {
            if do_per_step(p.step + period - 1, period) {
                for d in 0..3 {
                    for n in 0..=d {
                        state.box_[d][n] += dt * state.boxv[d][n];
                    }
                }
                preserve_box_shape(options, &state.box_rel, &mut state.box_);
                // As upstream, frozen dimensions count only when atoms have groups.
                let freeze = (!freeze.groups.is_empty()).then_some(freeze);
                scale(mu, freeze, x);
            }
            Ok(false)
        }
        PressureCoupling::Mttk => {
            if options.kind == PressureCouplingType::Isotropic {
                let growth = (p.veta * p.dt).exp();
                state.box_ = state.box_.map(|row| row.map(|c| growth * c));
                state.boxv = state.box_.map(|row| row.map(|c| p.veta * c));
            }
            Ok(false)
        }
        PressureCoupling::No | PressureCoupling::Isotropic => Ok(false),
    }
}
