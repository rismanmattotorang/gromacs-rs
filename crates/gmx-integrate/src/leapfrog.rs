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
// Ported from: src/gromacs/mdlib/update.cpp @ ee69e670

//! The leap-frog update of `integrator = md` (`do_update_md` in `update.cpp`).
//!
//! One call advances the velocities by a full step and writes the new positions to a
//! separate array; constraints and the copy back to the state come afterwards, as
//! upstream (hard rule 5: the kick and the drift are not merged or reordered).
//!
//! Upstream has three kernels and picks one per step:
//!
//! * the *general* kernel, for Nosé-Hoover coupling, an anisotropic Parrinello-Rahman
//!   matrix, or acceleration (group or cosine);
//! * the *simple* kernel with per-dimension inverse masses, for several temperature
//!   scaling groups, a diagonal Parrinello-Rahman matrix, partially frozen atoms, or a
//!   build without SIMD;
//! * the *SIMD* kernel otherwise, which uses one inverse mass per atom and combines
//!   product and sum with the SIMD `fma`, a fused operation on hardware that has one.
//!
//! The SIMD kernel therefore rounds differently from the simple kernel, and which one
//! runs depends on the build of the reference program. [`SimdUpdate`] names that choice.

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

use crate::deform::{SystemMomentum, flow_matrix, iprod};

/// `TemperatureCoupling`, in the order of the run input file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum TemperatureCoupling {
    No,
    Berendsen,
    NoseHoover,
    Yes,
    Andersen,
    AndersenMassive,
    VRescale,
}

/// `PressureCoupling`, in the order of the run input file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum PressureCoupling {
    No,
    Berendsen,
    ParrinelloRahman,
    Isotropic,
    Mttk,
    CRescale,
}

/// What the reference build's update does when the SIMD kernel applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdUpdate {
    /// A build without SIMD: the simple kernel with per-dimension inverse masses.
    None,
    /// SIMD with a fused multiply-add (ARM Neon, AVX2, AVX-512): `fma(a, b, c)` is rounded once.
    Fused,
    /// SIMD without a fused multiply-add (SSE, AVX-256): `a * b + c`, rounded twice.
    Unfused,
}

/// Non-equilibrium acceleration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Acceleration<'a> {
    /// None.
    None,
    /// Constant acceleration per group.
    Group {
        /// Acceleration group of every atom; empty when all atoms are in group 0.
        groups: &'a [u16],
        /// Acceleration of every group (nm ps⁻²).
        acceleration: &'a [RVec],
    },
    /// Cosine-shaped acceleration along x as a function of z.
    Cosine {
        /// `ekind->cosacc.vcos`, the current velocity amplitude of the profile.
        vcos: f32,
        /// `cos_accel`, the acceleration amplitude (nm ps⁻²).
        cos_accel: f32,
    },
    /// The flow of a deforming box, which temperature coupling does not scale; without
    /// effect on steps without temperature coupling.
    Deformation {
        /// Velocity of the box elements (`deform`, nm/ps).
        deform: &'a Matrix3,
        /// Momentum of the system relative to the flow, at the last half step.
        momentum: SystemMomentum,
    },
}

/// Everything one leap-frog step needs besides the state.
#[derive(Debug, Clone, Copy)]
pub struct LeapfrogStep<'a> {
    /// Time step (ps).
    pub dt: f32,
    /// The step number.
    pub step: i64,
    /// Temperature coupling algorithm.
    pub tcoupl: TemperatureCoupling,
    /// Pressure coupling algorithm.
    pub pcoupl: PressureCoupling,
    /// `nsttcouple`.
    pub nsttcouple: i32,
    /// `nstpcouple`.
    pub nstpcouple: i32,
    /// Temperature coupling group of every atom; empty when all atoms are in group 0.
    pub tc_groups: &'a [u16],
    /// Velocity scaling factor λ of every temperature coupling group (`tcstat[].lambda`).
    pub tc_lambda: &'a [f32],
    /// Nosé-Hoover ξ velocities per group; read with Nosé-Hoover coupling only.
    pub nh_vxi: &'a [f64],
    /// Acceleration.
    pub acceleration: Acceleration<'a>,
    /// Inverse mass per atom.
    pub inv_mass: &'a [f32],
    /// Inverse mass per atom and dimension (zero in frozen dimensions).
    pub inv_mass_per_dim: &'a [RVec],
    /// The box; read with cosine acceleration (the zz element) and deformation.
    pub box_: &'a Matrix3,
    /// The Parrinello-Rahman velocity scaling matrix M.
    pub parrinello_rahman_m: &'a Matrix3,
    /// Whether a freeze group freezes some dimensions but not all.
    pub have_partially_frozen_atoms: bool,
    /// The SIMD property of the reference build to reproduce.
    pub simd: SimdUpdate,
}

/// When coupling acts on the velocities of a leap-frog step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CouplingSteps {
    pub(crate) step: i64,
    pub(crate) tcoupl: TemperatureCoupling,
    pub(crate) pcoupl: PressureCoupling,
    pub(crate) nsttcouple: i32,
    pub(crate) nstpcouple: i32,
}

impl CouplingSteps {
    /// Whether velocities are scaled with the λ of their group in this step.
    pub(crate) fn temperature(&self) -> bool {
        self.tcoupl != TemperatureCoupling::No && self.is_after(self.nsttcouple)
    }

    /// Whether Parrinello-Rahman coupling acts on velocities in this step.
    pub(crate) fn pressure(&self) -> bool {
        self.pcoupl == PressureCoupling::ParrinelloRahman && self.is_after(self.nstpcouple)
    }

    /// Whether the step before is one of those with this period.
    fn is_after(&self, period: i32) -> bool {
        // Wrapping, as the reference's two's complement arithmetic at the ends of the range.
        let period = i64::from(period);
        do_per_step(self.step.wrapping_add(period).wrapping_sub(1), period)
    }
}

/// `do_per_step`: whether something with period `nstep` happens at `step`.
#[must_use]
pub fn do_per_step(step: i64, nstep: i64) -> bool {
    nstep != 0 && step % nstep == 0
}

pub(crate) fn bad(m: &str) -> GmxError {
    GmxError::InvalidInput(m.to_owned())
}

/// Leap-frog update of all atoms (`do_update_md`): `v` becomes v(t+½Δt) and `xprime`
/// x(t+Δt), from positions `x`, velocities v(t−½Δt) in `v` and forces `f`.
///
/// # Errors
/// `InvalidInput` when arrays have different lengths, a group index has no group, or
/// there is no temperature coupling group at all.
pub fn update_md(
    p: &LeapfrogStep<'_>,
    x: &[RVec],
    xprime: &mut [RVec],
    v: &mut [RVec],
    f: &[RVec],
) -> GmxResult<()> {
    let n = x.len();
    if xprime.len() != n
        || v.len() != n
        || f.len() != n
        || p.inv_mass.len() != n
        || p.inv_mass_per_dim.len() != n
    {
        return Err(bad("leap-frog: arrays of different lengths"));
    }
    if p.tc_lambda.is_empty() {
        return Err(bad("leap-frog: no temperature coupling group"));
    }
    if !p.tc_groups.is_empty()
        && (p.tc_groups.len() != n
            || p.tc_groups.iter().any(|&g| usize::from(g) >= p.tc_lambda.len()))
    {
        return Err(bad("leap-frog: temperature coupling group out of range"));
    }
    if let Acceleration::Group { groups, acceleration } = p.acceleration {
        let ok = if groups.is_empty() {
            !acceleration.is_empty()
        } else {
            groups.len() == n && groups.iter().all(|&g| usize::from(g) < acceleration.len())
        };
        if !ok {
            return Err(bad("leap-frog: acceleration group out of range"));
        }
    }

    let dt = p.dt;
    let couples = CouplingSteps {
        step: p.step,
        tcoupl: p.tcoupl,
        pcoupl: p.pcoupl,
        nsttcouple: p.nsttcouple,
        nstpcouple: p.nstpcouple,
    };
    let do_temp_couple = couples.temperature();
    let do_nose_hoover = p.tcoupl == TemperatureCoupling::NoseHoover && do_temp_couple;
    let do_pr = couples.pressure();
    let m = p.parrinello_rahman_m;
    let anisotropic = do_pr && (m[1][0] != 0.0 || m[2][0] != 0.0 || m[2][1] != 0.0);
    let dt_pressure_couple = if do_pr { p.nstpcouple as f32 * dt } else { 0.0 };

    // The flow of a deforming box matters only because the thermostat must not scale it.
    let acceleration = match p.acceleration {
        Acceleration::Deformation { .. } if !do_temp_couple => Acceleration::None,
        a => a,
    };
    if do_nose_hoover || anisotropic || acceleration != Acceleration::None {
        if do_nose_hoover && p.nh_vxi.len() < p.tc_lambda.len() {
            return Err(bad("leap-frog: fewer Nose-Hoover velocities than coupling groups"));
        }
        let zero = [[0.0_f32; 3]; 3];
        general(
            &LeapfrogStep { acceleration, ..*p },
            do_nose_hoover,
            dt_pressure_couple,
            if do_pr { m } else { &zero },
            x,
            xprime,
            v,
            f,
        );
        return Ok(());
    }

    let ntcg = p.tc_lambda.len();
    let multiple = do_temp_couple && ntcg > 1;
    if multiple && p.tc_groups.is_empty() {
        return Err(bad("leap-frog: several temperature coupling groups but no group indices"));
    }
    let single = do_temp_couple && ntcg == 1;
    let lambda_of = |a: usize| {
        if multiple {
            p.tc_lambda[usize::from(p.tc_groups[a])]
        } else if single {
            p.tc_lambda[0]
        } else {
            1.0_f32
        }
    };

    if do_pr {
        let diag = [m[0][0], m[1][1], m[2][2]];
        for a in 0..n {
            let lambda = lambda_of(a);
            for d in 0..3 {
                let mut v_new = lambda * v[a][d] + f[a][d] * p.inv_mass_per_dim[a][d] * dt;
                v_new -= dt_pressure_couple * diag[d] * v[a][d];
                v[a][d] = v_new;
                xprime[a][d] = x[a][d] + v_new * dt;
            }
        }
    } else if p.simd != SimdUpdate::None && !multiple && !p.have_partially_frozen_atoms {
        let fused = p.simd == SimdUpdate::Fused;
        let fma = |a: f32, b: f32, c: f32| if fused { a.mul_add(b, c) } else { a * b + c };
        let lambda = p.tc_lambda[0];
        for a in 0..n {
            let inv_mass = p.inv_mass[a];
            for d in 0..3 {
                let v_old = if single { lambda * v[a][d] } else { v[a][d] };
                let v_new = fma(f[a][d] * inv_mass, dt, v_old);
                v[a][d] = v_new;
                xprime[a][d] = fma(v_new, dt, x[a][d]);
            }
        }
    } else {
        for a in 0..n {
            let lambda = lambda_of(a);
            for d in 0..3 {
                let v_new = lambda * v[a][d] + f[a][d] * p.inv_mass_per_dim[a][d] * dt;
                v[a][d] = v_new;
                xprime[a][d] = x[a][d] + v_new * dt;
            }
        }
    }
    Ok(())
}

/// `updateMDLeapfrogGeneral`.
#[allow(clippy::too_many_arguments)]
fn general(
    p: &LeapfrogStep<'_>,
    do_nose_hoover: bool,
    dt_pressure_couple: f32,
    m: &Matrix3,
    x: &[RVec],
    xprime: &mut [RVec],
    v: &mut [RVec],
    f: &[RVec],
) {
    let dt = p.dt;
    let omega_z = 2.0_f32 * std::f32::consts::PI / p.box_[2][2];
    let deformation = match p.acceleration {
        Acceleration::Deformation { deform, momentum } => Some((
            flow_matrix(deform, p.box_),
            momentum.momentum.map(|c| (c / momentum.mass) as f32),
        )),
        _ => None,
    };
    for n in 0..x.len() {
        let gt = if p.tc_groups.is_empty() { 0 } else { usize::from(p.tc_groups[n]) };
        let lg = p.tc_lambda[gt];
        let mut v_rel = v[n];
        let mut v_flow = [0.0_f32; 3];
        let mut ga = 0;
        let (mut cosine_z, mut v_cosine) = (0.0_f32, 0.0_f32);
        match p.acceleration {
            Acceleration::None => {}
            Acceleration::Group { groups, .. } => {
                if !groups.is_empty() {
                    ga = usize::from(groups[n]);
                }
            }
            Acceleration::Cosine { vcos, .. } => {
                cosine_z = (x[n][2] * omega_z).cos();
                v_cosine = cosine_z * vcos;
                v_rel[0] -= v_cosine;
            }
            Acceleration::Deformation { .. } => {
                if let Some((flow, system_velocity)) = &deformation {
                    for d in 0..3 {
                        v_flow[d] = iprod(&x[n], &flow[d]) - system_velocity[d];
                        v_rel[d] -= v_flow[d];
                    }
                }
            }
        }
        // `0.5 * nsttcouple * dt * nh_vxi[gt]` is a double expression stored in a real.
        let factor_nh = if do_nose_hoover {
            (0.5_f64 * f64::from(p.nsttcouple) * f64::from(dt) * p.nh_vxi[gt]) as f32
        } else {
            0.0
        };
        let mut scaled = [0.0_f32; 3];
        for i in 0..3 {
            let mut r = 0.0_f32;
            for j in 0..3 {
                r += m[i][j] * v_rel[j];
            }
            scaled[i] = dt_pressure_couple * r;
        }
        for d in 0..3 {
            let mut v_new = (lg * v_rel[d]
                + (f[n][d] * p.inv_mass_per_dim[n][d] * dt - factor_nh * v_rel[d] - scaled[d]))
                / (1.0_f32 + factor_nh);
            match p.acceleration {
                Acceleration::None => {}
                Acceleration::Group { acceleration, .. } => v_new += acceleration[ga][d] * dt,
                Acceleration::Cosine { cos_accel, .. } => {
                    if d == 0 {
                        v_new += v_cosine + cosine_z * cos_accel * dt;
                    }
                }
                Acceleration::Deformation { .. } => v_new += v_flow[d],
            }
            v[n][d] = v_new;
            xprime[n][d] = x[n][d] + v_new * dt;
        }
    }
}

/// Positions after a step whose velocities are not kept, for the virial of the constraints
/// on the steps of a run with multiple time stepping that need the virial or dH/dλ (`doUpdateMDDoNotUpdateVelocities`). Reads `dt`, the masses,
/// `have_partially_frozen_atoms`, `simd` and the scaling factor of the first temperature
/// group, which upstream applies to all atoms.
///
/// # Errors
/// As [`update_md`].
pub fn positions_for_constraint_virial(
    p: &LeapfrogStep<'_>,
    x: &[RVec],
    xprime: &mut [RVec],
    v: &[RVec],
    f: &[RVec],
) -> GmxResult<()> {
    let n = x.len();
    let lengths = [xprime.len(), v.len(), f.len(), p.inv_mass.len(), p.inv_mass_per_dim.len()];
    if lengths != [n; 5] {
        return Err(bad("leap-frog: arrays of different lengths"));
    }
    let Some(&lambda) = p.tc_lambda.first() else {
        return Err(bad("leap-frog: no temperature coupling group"));
    };
    let dt = p.dt;
    let simd = if p.have_partially_frozen_atoms { SimdUpdate::None } else { p.simd };
    for a in 0..n {
        for d in 0..3 {
            let v_old = lambda * v[a][d];
            xprime[a][d] = match simd {
                SimdUpdate::None => {
                    x[a][d] + (v_old + f[a][d] * p.inv_mass_per_dim[a][d] * dt) * dt
                }
                SimdUpdate::Fused => {
                    (f[a][d] * p.inv_mass[a]).mul_add(dt, v_old).mul_add(dt, x[a][d])
                }
                SimdUpdate::Unfused => (f[a][d] * p.inv_mass[a] * dt + v_old) * dt + x[a][d],
            };
        }
    }
    Ok(())
}
