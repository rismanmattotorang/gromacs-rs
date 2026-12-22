// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_update.cpp`: the integrators other than leap-frog,
//! kinetic energy, removal of centre-of-mass motion, box deformation and virial. Every
//! wrapper holds the process-wide oracle lock.

use std::ffi::c_int;

use gmx_core::{GmxResult, Matrix3, RVec};

use crate::oracle::{api, serial};

/// `GmxoUpdate` of the shim.
#[repr(C)]
struct UpdateRaw {
    integrator: c_int,
    part: c_int,
    etc: c_int,
    epc: c_int,
    nstpcouple: c_int,
    constraints: c_int,
    natoms: c_int,
    ngtc: c_int,
    ngfrz: c_int,
    ngacc: c_int,
    deformed: c_int,
    dt: f64,
    step: i64,
    seed: i64,
    bd_fric: f32,
    veta: f32,
    nrdf: *const f32,
    tau_t: *const f32,
    ref_t: *const f32,
    lambda: *const f32,
    n_freeze: *const c_int,
    acceleration: *const f32,
    c_tc: *const u16,
    c_freeze: *const u16,
    c_acc: *const u16,
    shells: *const u8,
    inv_mass: *const f32,
    inv_mass_per_dim: *const f32,
    box9: *const f32,
    pr_m9: *const f32,
    deform9: *const f32,
    momentum4: *const f64,
}

mod sys {
    use super::UpdateRaw;
    use std::ffi::c_int;
    unsafe extern "C" {
        pub(super) fn gmxo_update(
            p: *const UpdateRaw,
            finish: c_int,
            virial_only: c_int,
            x: *mut f32,
            v: *mut f32,
            f: *const f32,
            xprime: *mut f32,
            moved: *const f32,
        ) -> c_int;
        pub(super) fn gmxo_globals(
            integrator: c_int,
            flow: c_int,
            scale_ekin: c_int,
            read_ekin: c_int,
            need_old_reduction: c_int,
            deform9: *const f32,
            box9: *const f32,
            ngtc: c_int,
            groups30: *mut f32,
            scale2: *mut f64,
            total8: *mut f32,
            momenta12: *mut f64,
            natoms: c_int,
            c_tc: *const u16,
            mass: *const f32,
            mass_a: *const f32,
            mass_b: *const f32,
            perturbed: *const u8,
            x: *const f32,
            v: *const f32,
            force_vir9: *const f32,
            shake_vir9: *const f32,
            ekin9: *mut f32,
            pres9: *mut f32,
        ) -> c_int;
        pub(super) fn gmxo_com(
            mode: c_int,
            pbc_type: c_int,
            nwall: c_int,
            nstcomm: c_int,
            dt: f64,
            ngroups: c_int,
            natoms: c_int,
            group_of_atom: *const u8,
            c_vcm: *const u16,
            ngfrz: c_int,
            n_freeze: *const c_int,
            c_freeze: *const u16,
            mass: *const f32,
            have_x: c_int,
            x: *mut f32,
            v: *mut f32,
            groups26: *mut f32,
            warnings: *mut c_int,
        ) -> c_int;
        pub(super) fn gmxo_deform_box(
            dt: f64,
            init_step: i64,
            deform9: *const f32,
            reference9: *const f32,
            box9: *mut f32,
            step: i64,
        ) -> c_int;
        pub(super) fn gmxo_calc_vir(
            n: c_int,
            x: *const f32,
            f: *const f32,
            screw: c_int,
            box9: *const f32,
            vir9: *mut f32,
        ) -> c_int;
    }
}

const ZERO: Matrix3 = [[0.0; 3]; 3];

fn int(n: usize) -> GmxResult<c_int> {
    c_int::try_from(n).map_err(|_| api("array too long"))
}

fn status(rc: c_int) -> GmxResult<()> {
    if rc == 0 { Ok(()) } else { Err(api("the oracle threw an exception")) }
}

/// Null for an empty index array, after a check that every atom has a group.
fn index_ptr(index: &[u16], n: usize, ngroups: usize) -> GmxResult<*const u16> {
    if ngroups == 0 || index.iter().any(|&g| usize::from(g) >= ngroups) {
        return Err(api("group index out of range"));
    }
    match index.len() {
        0 => Ok(std::ptr::null()),
        len if len >= n => Ok(index.as_ptr()),
        _ => Err(api("group index too short")),
    }
}

fn freeze_flags(dims: &[[bool; 3]]) -> Vec<c_int> {
    dims.iter().flatten().map(|&d| c_int::from(d)).collect()
}

/// What [`update`] does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateKind {
    /// `integrator = md`.
    Leapfrog,
    /// Leap-frog that leaves the velocities alone (`update_for_constraint_virial`).
    ConstraintVirial,
    /// `sd` in one stage.
    Stochastic,
    /// `sd` in two stages, with a constraint object that constrains nothing in between.
    StochasticTwoStages,
    /// `bd`.
    Brownian,
    /// Velocities of `md-vv`.
    VerletVelocities,
    /// Positions of `md-vv`.
    VerletPositions,
}

/// Input of [`update`]; empty index arrays put all atoms in group 0.
#[derive(Debug, Clone)]
#[allow(missing_docs)]
pub struct UpdateIn<'a> {
    pub kind: UpdateKind,
    pub etc: i32,
    pub epc: i32,
    pub nstpcouple: i32,
    pub dt: f64,
    pub step: i64,
    pub seed: i64,
    pub bd_fric: f32,
    pub veta: f32,
    pub nrdf: &'a [f32],
    pub tau_t: &'a [f32],
    pub ref_t: &'a [f32],
    pub lambda: &'a [f32],
    pub freeze: &'a [[bool; 3]],
    pub acceleration: &'a [RVec],
    pub c_tc: &'a [u16],
    pub c_freeze: &'a [u16],
    pub c_acc: &'a [u16],
    pub shells: &'a [bool],
    pub inv_mass: &'a [f32],
    pub inv_mass_per_dim: &'a [RVec],
    pub box_: &'a Matrix3,
    pub pr_m: &'a Matrix3,
    /// Box velocity, and momentum and mass of the system; leap-frog only.
    pub deform: Option<(&'a Matrix3, [f64; 4])>,
    /// Also `finish_update`, with constraints or without.
    pub finish: Option<bool>,
    /// Replaces the new positions before `finish_update`, as constraints would.
    pub moved: Option<&'a [RVec]>,
}

/// One update. `x` changes only with `finish`. Returns the new positions before it.
///
/// # Errors
/// `Api` when arrays do not match, or when GROMACS throws.
pub fn update(
    p: &UpdateIn<'_>,
    x: &mut [RVec],
    v: &mut [RVec],
    f: &[RVec],
) -> GmxResult<Vec<RVec>> {
    let (n, ngtc) = (x.len(), p.nrdf.len());
    let shells: Vec<u8> = p.shells.iter().map(|&s| u8::from(s)).collect();
    if [v.len(), f.len(), p.inv_mass.len(), p.inv_mass_per_dim.len(), shells.len()] != [n; 5]
        || [p.tau_t.len(), p.ref_t.len(), p.lambda.len()] != [ngtc; 3]
    {
        return Err(api("inconsistent array lengths"));
    }
    if p.moved.is_some_and(|m| m.len() != n) {
        return Err(api("inconsistent array lengths"));
    }
    if !(0..=6).contains(&p.etc) || !(0..=5).contains(&p.epc) {
        return Err(api("algorithm out of range"));
    }
    let two_stages = p.kind == UpdateKind::StochasticTwoStages;
    let constraints = p.finish.unwrap_or(false) || two_stages;
    if constraints && p.kind == UpdateKind::Stochastic {
        return Err(api("one stage cannot be combined with constraints"));
    }
    if p.finish == Some(true) && p.c_freeze.is_empty() {
        return Err(api("finish_update reads the freeze groups without a check"));
    }
    let n_freeze = freeze_flags(p.freeze);
    let raw = UpdateRaw {
        integrator: match p.kind {
            UpdateKind::Leapfrog | UpdateKind::ConstraintVirial => 0,
            UpdateKind::Stochastic | UpdateKind::StochasticTwoStages => 9,
            UpdateKind::Brownian => 3,
            UpdateKind::VerletVelocities | UpdateKind::VerletPositions => 10,
        },
        part: c_int::from(p.kind != UpdateKind::VerletVelocities),
        etc: p.etc,
        epc: p.epc,
        nstpcouple: p.nstpcouple,
        constraints: c_int::from(constraints),
        natoms: int(n)?,
        ngtc: int(ngtc)?,
        ngfrz: int(p.freeze.len())?,
        ngacc: int(p.acceleration.len())?,
        deformed: c_int::from(p.deform.is_some()),
        dt: p.dt,
        step: p.step,
        seed: p.seed,
        bd_fric: p.bd_fric,
        veta: p.veta,
        nrdf: p.nrdf.as_ptr(),
        tau_t: p.tau_t.as_ptr(),
        ref_t: p.ref_t.as_ptr(),
        lambda: p.lambda.as_ptr(),
        n_freeze: n_freeze.as_ptr(),
        acceleration: p.acceleration.as_ptr().cast(),
        c_tc: index_ptr(p.c_tc, n, ngtc)?,
        c_freeze: index_ptr(p.c_freeze, n, p.freeze.len())?,
        c_acc: index_ptr(p.c_acc, n, p.acceleration.len())?,
        shells: shells.as_ptr(),
        inv_mass: p.inv_mass.as_ptr(),
        inv_mass_per_dim: p.inv_mass_per_dim.as_ptr().cast(),
        box9: p.box_.as_ptr().cast(),
        pr_m9: p.pr_m.as_ptr().cast(),
        deform9: p.deform.as_ref().map_or(std::ptr::null(), |d| d.0.as_ptr().cast()),
        momentum4: p.deform.as_ref().map_or(std::ptr::null(), |d| d.1.as_ptr()),
    };
    let mut xprime = vec![[0.0f32; 3]; n];
    let _serial = serial();
    // SAFETY: every array per atom holds `n` elements, every array per group one element
    // per group, and every index names a group (all checked above); `raw` borrows from `p`
    // and from locals that outlive the call; the shim copies what kernels read in whole
    // registers into padded buffers.
    status(unsafe {
        sys::gmxo_update(
            &raw const raw,
            c_int::from(p.finish.is_some()),
            c_int::from(p.kind == UpdateKind::ConstraintVirial),
            x.as_mut_ptr().cast(),
            v.as_mut_ptr().cast(),
            f.as_ptr().cast(),
            xprime.as_mut_ptr().cast(),
            p.moved.map_or(std::ptr::null(), |m| m.as_ptr().cast()),
        )
    })?;
    Ok(xprime)
}

/// Degrees of freedom, `T`, `Th`, and the tensors `ekinh`, `ekinh_old` and `ekinf`.
pub type KineticGroup = [f32; 30];

/// Flow subtracted from the velocities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Flow<'a> {
    /// None.
    None,
    /// Cosine profile; its amplitude is `total[3]`.
    Cosine,
    /// Box velocity.
    Deform(&'a Matrix3),
}

/// Input of [`globals`].
#[derive(Debug, Clone, Copy)]
#[allow(missing_docs)]
pub struct GlobalsIn<'a> {
    /// Velocity Verlet (`md-vv`) instead of leap-frog.
    pub velocity_verlet: bool,
    pub flow: Flow<'a>,
    pub scale_ekin: bool,
    /// Take the kinetic energy at full step as it is instead of computing it.
    pub read_ekin: bool,
    pub need_old_reduction: bool,
    pub box_: &'a Matrix3,
    pub c_tc: &'a [u16],
    pub mass: &'a [f32],
    /// Masses in states A and B, and which atoms are perturbed.
    pub perturbation: Option<(&'a [f32], &'a [f32], &'a [bool])>,
    pub x: &'a [RVec],
    pub v: &'a [RVec],
    pub force_vir: &'a Matrix3,
    pub shake_vir: &'a Matrix3,
}

/// In and out of [`globals`].
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalsState {
    /// Values per group.
    pub groups: Vec<KineticGroup>,
    /// `ekinscalef_nhc` and `ekinscaleh_nhc` per group.
    pub scale: Vec<[f64; 2]>,
    /// `dekindl`, `dekindl_old`, `mvcos`, `vcos`; out also temperature, kinetic energy,
    /// dV/dλ and pressure.
    pub total: [f32; 8],
    /// Momentum and mass at half step, at the old half step and at full step.
    pub momenta: [[f64; 4]; 3],
    /// Kinetic energy tensor (out).
    pub ekin: Matrix3,
    /// Pressure tensor (out).
    pub pres: Matrix3,
}

/// `compute_globals` for kinetic energy, temperature and pressure.
///
/// # Errors
/// `Api` when arrays do not match, or for input that aborts GROMACS.
pub fn globals(p: &GlobalsIn<'_>, s: &mut GlobalsState) -> GmxResult<()> {
    let (n, ngtc) = (p.v.len(), s.groups.len());
    let c_tc = index_ptr(p.c_tc, n, ngtc)?;
    let (mass_a, mass_b, flags) = match p.perturbation {
        Some((a, b, flags)) => (a, b, flags.iter().map(|&f| u8::from(f)).collect()),
        None => (p.mass, p.mass, vec![0u8; n]),
    };
    if [p.mass.len(), p.x.len(), mass_a.len(), mass_b.len(), flags.len()] != [n; 5]
        || s.scale.len() != ngtc
    {
        return Err(api("inconsistent array lengths"));
    }
    let (flow, deform) = match p.flow {
        Flow::None => (0, &ZERO),
        Flow::Cosine => (1, &ZERO),
        Flow::Deform(d) => (2, d),
    };
    if flow == 2 && ngtc != 1 {
        return Err(api("GROMACS would abort"));
    }
    let _serial = serial();
    // SAFETY: lengths and group indices are checked above; matrices hold nine floats and
    // the arrays of the state have the sizes that the shim documents.
    status(unsafe {
        sys::gmxo_globals(
            if p.velocity_verlet { 10 } else { 0 },
            flow,
            c_int::from(p.scale_ekin),
            c_int::from(p.read_ekin),
            c_int::from(p.need_old_reduction),
            deform.as_ptr().cast(),
            p.box_.as_ptr().cast(),
            int(ngtc)?,
            s.groups.as_mut_ptr().cast(),
            s.scale.as_mut_ptr().cast(),
            s.total.as_mut_ptr(),
            s.momenta.as_mut_ptr().cast(),
            int(n)?,
            c_tc,
            p.mass.as_ptr(),
            mass_a.as_ptr(),
            mass_b.as_ptr(),
            if p.perturbation.is_some() { flags.as_ptr() } else { std::ptr::null() },
            p.x.as_ptr().cast(),
            p.v.as_ptr().cast(),
            p.force_vir.as_ptr().cast(),
            p.shake_vir.as_ptr().cast(),
            s.ekin.as_mut_ptr().cast(),
            s.pres.as_mut_ptr().cast(),
        )
    })
}

/// Input of [`remove_com_motion`].
#[derive(Debug, Clone, Copy)]
#[allow(missing_docs)]
pub struct ComIn<'a> {
    /// `ComRemovalAlgorithm` as its integer: linear, angular, none, acceleration.
    pub mode: i32,
    pub pbc_type: i32,
    pub nwall: i32,
    pub nstcomm: i32,
    pub dt: f64,
    pub ngroups: usize,
    /// Group of every atom, for the numbers of degrees of freedom.
    pub group_of_atom: &'a [u8],
    /// The same for the removal; may be empty.
    pub c_vcm: &'a [u16],
    pub freeze: &'a [[bool; 3]],
    pub c_freeze: &'a [u16],
    pub mass: &'a [f32],
}

/// Result per group: ndf, mass, p, v, x, j, ω and the tensor (the last four zero unless
/// angular).
pub type ComGroupOut = [f32; 26];

/// `calc_vcm_grp` and `process_and_stopcm_grp`. Returns the groups and the numbers of
/// warnings about translation and rotation.
///
/// # Errors
/// `Api` when arrays do not match, and for combinations that abort GROMACS: angular mode
/// without positions, in fewer than three dimensions, or for a group of fewer than three
/// atoms, whose inertia may be singular.
pub fn remove_com_motion(
    p: &ComIn<'_>,
    x: Option<&mut [RVec]>,
    v: &mut [RVec],
) -> GmxResult<(Vec<ComGroupOut>, [i32; 2])> {
    let n = v.len();
    let angular = p.mode == 1 && p.nstcomm > 0;
    let count = |g: usize| p.group_of_atom.iter().filter(|&&a| usize::from(a) == g).count();
    if p.mass.len() != n
        || p.group_of_atom.len() != n
        || p.group_of_atom.iter().any(|&g| usize::from(g) > p.ngroups)
        || x.as_ref().is_some_and(|x| x.len() != n)
    {
        return Err(api("inconsistent arrays"));
    }
    // PbcType: Xyz, No, XY, Screw.
    if !(0..=3).contains(&p.mode)
        || !(0..=3).contains(&p.pbc_type)
        || (angular
            && (x.is_none()
                || p.pbc_type == 3
                || (p.pbc_type == 2 && p.nwall > 0)
                || (0..p.ngroups).any(|g| (1..3).contains(&count(g)))))
    {
        return Err(api("GROMACS would abort"));
    }
    let c_vcm = index_ptr(p.c_vcm, n, p.ngroups + 1)?;
    let c_freeze = index_ptr(p.c_freeze, n, p.freeze.len())?;
    let n_freeze = freeze_flags(p.freeze);
    let mut groups = vec![[0.0f32; 26]; p.ngroups];
    let mut warnings = [0; 2];
    let have_x = c_int::from(x.is_some());
    let _serial = serial();
    // SAFETY: lengths and indices are checked above; `x` is null only with `have_x` 0.
    status(unsafe {
        sys::gmxo_com(
            p.mode,
            p.pbc_type,
            p.nwall,
            p.nstcomm,
            p.dt,
            int(p.ngroups)?,
            int(n)?,
            p.group_of_atom.as_ptr(),
            c_vcm,
            int(p.freeze.len())?,
            n_freeze.as_ptr(),
            c_freeze,
            p.mass.as_ptr(),
            have_x,
            x.map_or(std::ptr::null_mut(), |x| x.as_mut_ptr().cast()),
            v.as_mut_ptr().cast(),
            groups.as_mut_ptr().cast(),
            warnings.as_mut_ptr(),
        )
    })?;
    Ok((groups, warnings))
}

/// `BoxDeformation::apply`.
///
/// # Errors
/// `Api` when the new box would have a diagonal element below 0.01 nm or an off-diagonal
/// one above 1000 nm: the loops of GROMACS may not end then.
pub fn deform_box(
    dt: f64,
    init_step: i64,
    deform: &Matrix3,
    reference: &Matrix3,
    b: &mut Matrix3,
    step: i64,
) -> GmxResult<()> {
    let t = (step - init_step + 1) as f64 * dt;
    for i in 0..3 {
        for j in 0..3 {
            let new = if deform[i][j] == 0.0 {
                f64::from(b[i][j])
            } else {
                f64::from(reference[i][j]) + t * f64::from(deform[i][j])
            };
            let ok = if i == j { new > 0.01 } else { new.abs() < 1000.0 };
            if !ok || !new.is_finite() {
                return Err(api("degenerate box"));
            }
        }
    }
    let _serial = serial();
    // SAFETY: all matrices hold nine floats.
    status(unsafe {
        sys::gmxo_deform_box(
            dt,
            init_step,
            deform.as_ptr().cast(),
            reference.as_ptr().cast(),
            b.as_mut_ptr().cast(),
            step,
        )
    })
}

/// `calc_vir`; `screw` holds the box for the sum over shift vectors with a screw boundary.
///
/// # Errors
/// `Api` when the arrays have different lengths.
pub fn calc_vir(
    x: &[RVec],
    f: &[RVec],
    screw: Option<&Matrix3>,
    vir: &mut Matrix3,
) -> GmxResult<()> {
    if x.len() != f.len() {
        return Err(api("inconsistent array lengths"));
    }
    let _serial = serial();
    // SAFETY: both arrays hold `x.len()` vectors, the matrices nine floats.
    status(unsafe {
        sys::gmxo_calc_vir(
            int(x.len())?,
            x.as_ptr().cast(),
            f.as_ptr().cast(),
            c_int::from(screw.is_some()),
            screw.unwrap_or(&ZERO).as_ptr().cast(),
            vir.as_mut_ptr().cast(),
        )
    })
}
