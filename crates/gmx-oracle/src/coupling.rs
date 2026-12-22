// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_coupling.cpp`: temperature and pressure coupling. Every
//! wrapper holds the process-wide oracle lock.

use std::ffi::c_int;

use gmx_core::{GmxResult, Matrix3, RVec};

use crate::oracle::{api, serial};

mod sys {
    use std::ffi::c_int;
    unsafe extern "C" {
        pub(super) fn gmxo_calc_pres(
            pbc_type: c_int,
            nwall: c_int,
            box9: *const f32,
            ekin9: *const f32,
            vir9: *const f32,
            pres9: *mut f32,
            scalar: *mut f32,
        ) -> c_int;
        pub(super) fn gmxo_calc_temp(ekin: f32, nrdf: f32) -> f32;
        pub(super) fn gmxo_update_tcouple(
            etc: c_int,
            e_i: c_int,
            nsttcouple: c_int,
            dt: f64,
            seed: i64,
            step: i64,
            ngtc: c_int,
            groups: *mut f32,
            therm: *mut f64,
            xi: *mut f64,
            vxi: *mut f64,
            qinv: *const f64,
            natoms: c_int,
            c_tc: *const u16,
            v: *mut f32,
        ) -> c_int;
        pub(super) fn gmxo_andersen(
            massive: c_int,
            dt: f64,
            seed: c_int,
            step: i64,
            ngtc: c_int,
            groups: *const f32,
            natoms: c_int,
            c_tc: *const u16,
            inv_mass: *const f32,
            v: *mut f32,
            randomized: *mut c_int,
        ) -> c_int;
        pub(super) fn gmxo_annealing(
            periodic: c_int,
            npoints: c_int,
            time: *const f32,
            temperature: *const f32,
            t: f32,
            result: *mut f32,
        ) -> c_int;
        pub(super) fn gmxo_pcouple(
            operation: c_int,
            epc: c_int,
            epct: c_int,
            nstpcouple: c_int,
            options28: *const f32,
            step: i64,
            dt: f32,
            seed: i64,
            ensemble_temperature: f32,
            force_virial9: *const f32,
            constraint_virial9: *const f32,
            state38: *mut f32,
            baros: *mut f64,
            mu9: *mut f32,
            m9: *mut f32,
            ngfrz: c_int,
            n_freeze: *const c_int,
            c_freeze: *const u16,
            natoms: c_int,
            x: *mut f32,
            v: *mut f32,
            warned: *mut c_int,
        ) -> c_int;
        pub(super) fn gmxo_trotter(
            e_i: c_int,
            etc: c_int,
            epc: c_int,
            epct: c_int,
            options28: *const f32,
            nsttcouple: c_int,
            dt: f64,
            step: i64,
            place: c_int,
            ensemble_temperature: f32,
            ngtc: c_int,
            groups: *const f32,
            nhc3: *mut f64,
            nh: c_int,
            nnhpres: c_int,
            xi: *mut f64,
            vxi: *mut f64,
            pxi: *mut f64,
            pvxi: *mut f64,
            veta_vol0: *mut f32,
            ekin_vir_box27: *const f32,
            boxv9: *const f32,
            therm: *const f64,
            baros: f64,
            natoms: c_int,
            c_tc: *const u16,
            inv_mass: *const f32,
            v: *mut f32,
            masses: *mut f64,
            sequences15: *mut c_int,
            energy: *mut f32,
        ) -> c_int;
    }
}

/// Values of one temperature group: number of degrees of freedom, τ, reference
/// temperature, half-step and full-step temperature, λ, and the kinetic energy tensors
/// at half step and full step.
pub type GroupValues = [f32; 24];

/// τ, reference pressure, compressibility and box deformation.
pub type PressureValues = [f32; 28];

const ZERO: Matrix3 = [[0.0; 3]; 3];

fn int(n: usize) -> GmxResult<c_int> {
    c_int::try_from(n).map_err(|_| api("array too long"))
}

fn status(rc: c_int) -> GmxResult<()> {
    if rc == 0 { Ok(()) } else { Err(api("the oracle threw an exception")) }
}

/// Null for an empty index array.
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

fn lower_triangular(b: &Matrix3) -> bool {
    b[0][1] == 0.0 && b[0][2] == 0.0 && b[1][2] == 0.0
}

/// `calc_pres`: pressure tensor and scalar pressure.
///
/// # Errors
/// `Api` for a periodic boundary type out of range.
pub fn calc_pres(
    pbc_type: i32,
    nwall: i32,
    b: &Matrix3,
    ekin: &Matrix3,
    vir: &Matrix3,
) -> GmxResult<(Matrix3, f32)> {
    if !(0..5).contains(&pbc_type) {
        return Err(api("periodic boundary type"));
    }
    let (mut pres, mut scalar) = (ZERO, 0.0);
    let _serial = serial();
    // SAFETY: all matrices hold nine floats.
    status(unsafe {
        sys::gmxo_calc_pres(
            pbc_type,
            nwall,
            b.as_ptr().cast(),
            ekin.as_ptr().cast(),
            vir.as_ptr().cast(),
            pres.as_mut_ptr().cast(),
            &raw mut scalar,
        )
    })?;
    Ok((pres, scalar))
}

/// `calc_temp`.
#[must_use]
pub fn calc_temp(ekin: f32, nrdf: f32) -> f32 {
    // SAFETY: a function of two numbers.
    unsafe { sys::gmxo_calc_temp(ekin, nrdf) }
}

/// Options of [`update_tcouple`]: algorithm and integrator as in the run input file.
#[derive(Debug, Clone, Copy)]
#[allow(missing_docs)]
pub struct TcoupleIn<'a> {
    pub etc: i32,
    pub e_i: i32,
    pub nsttcouple: i32,
    pub dt: f64,
    pub seed: i64,
    pub step: i64,
    pub qinv: &'a [f64],
    pub c_tc: &'a [u16],
}

/// `update_tcouple`: λ of `groups`, the energy integrals, the Nosé-Hoover variables and,
/// with velocity Verlet, the velocities.
///
/// # Errors
/// `Api` for input that aborts GROMACS (a fractional number of degrees of freedom below
/// 3 with v-rescale) and when it throws.
pub fn update_tcouple(
    p: &TcoupleIn<'_>,
    groups: &mut [GroupValues],
    therm: &mut [f64],
    xi: &mut [f64],
    vxi: &mut [f64],
    v: &mut [RVec],
) -> GmxResult<()> {
    let n = groups.len();
    if [therm.len(), xi.len(), vxi.len(), p.qinv.len()] != [n; 4] {
        return Err(api("one value per group is needed"));
    }
    if ![0, 1, 2, 4, 5, 6].contains(&p.etc) || ![0, 10, 11].contains(&p.e_i) {
        return Err(api("algorithm out of range"));
    }
    let fatal = |nrdf: f32| nrdf < 3.001 && (nrdf - nrdf.round()).abs() > 0.5e-4;
    if groups.iter().flatten().any(|c| !c.is_finite())
        || (p.etc == 6 && groups.iter().any(|g| fatal(g[0])))
    {
        return Err(api("GROMACS would abort"));
    }
    let c_tc = index_ptr(p.c_tc, v.len(), n)?;
    let _serial = serial();
    // SAFETY: the arrays per group hold `n` elements, the arrays per atom `v.len()`, and
    // the group of every atom exists (all checked above).
    status(unsafe {
        sys::gmxo_update_tcouple(
            p.etc,
            p.e_i,
            p.nsttcouple,
            p.dt,
            p.seed,
            p.step,
            int(n)?,
            groups.as_mut_ptr().cast(),
            therm.as_mut_ptr(),
            xi.as_mut_ptr(),
            vxi.as_mut_ptr(),
            p.qinv.as_ptr(),
            int(v.len())?,
            c_tc,
            v.as_mut_ptr().cast(),
        )
    })
}

/// `update_randomize_velocities`. Returns whether it randomized.
///
/// # Errors
/// `Api` when arrays do not match, or for a coupling time so long that the period does
/// not fit an `int`.
#[allow(clippy::too_many_arguments)]
pub fn andersen(
    groups: &[GroupValues],
    massive: bool,
    dt: f64,
    seed: i32,
    step: i64,
    c_tc: &[u16],
    inv_mass: &[f32],
    v: &mut [RVec],
) -> GmxResult<bool> {
    let index = index_ptr(c_tc, v.len(), groups.len())?;
    if inv_mass.len() < v.len() || (f64::from(groups[0][1]) / dt).abs() > 2.0e9 {
        return Err(api("masses missing or coupling time too long"));
    }
    let mut randomized = 0;
    let _serial = serial();
    // SAFETY: as in `update_tcouple`; `inv_mass` holds a value for every atom.
    status(unsafe {
        sys::gmxo_andersen(
            c_int::from(massive),
            dt,
            seed,
            step,
            int(groups.len())?,
            groups.as_ptr().cast(),
            int(v.len())?,
            index,
            inv_mass.as_ptr(),
            v.as_mut_ptr().cast(),
            &raw mut randomized,
        )
    })?;
    Ok(randomized != 0)
}

/// The reference temperature that annealing gives at time `t`.
///
/// # Errors
/// `Api` without points, and when the number of periods does not fit an `int`.
pub fn annealing(periodic: bool, time: &[f32], temperature: &[f32], t: f32) -> GmxResult<f32> {
    let Some(&end) = time.last() else { return Err(api("no annealing points")) };
    let periods = t / end;
    if temperature.len() != time.len() || (periodic && (periods.is_nan() || periods.abs() >= 2.0e9))
    {
        return Err(api("undefined annealing schedule"));
    }
    let mut result = 0.0;
    let _serial = serial();
    // SAFETY: both arrays hold `time.len()` values.
    status(unsafe {
        sys::gmxo_annealing(
            c_int::from(periodic),
            int(time.len())?,
            time.as_ptr(),
            temperature.as_ptr(),
            t,
            &raw mut result,
        )
    })?;
    Ok(result)
}

/// What [`pcouple`] does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcoupleOperation {
    /// `set_box_rel`.
    BoxShape,
    /// `init_parrinellorahman`, with `dt` as the coupling period.
    Init,
    /// `update_pcouple_before_coordinates`.
    Before,
    /// `update_pcouple_after_coordinates`.
    After,
}

/// Options of [`pcouple`]; algorithm and type as in the run input file.
#[derive(Debug, Clone, Copy)]
#[allow(missing_docs)]
pub struct PcoupleIn<'a> {
    pub epc: i32,
    pub epct: i32,
    pub nstpcouple: i32,
    pub options: &'a PressureValues,
    pub step: i64,
    pub dt: f32,
    pub seed: i64,
    pub ensemble_temperature: f32,
    pub pres: &'a Matrix3,
    pub force_virial: &'a Matrix3,
    pub constraint_virial: &'a Matrix3,
    pub n_freeze: &'a [[bool; 3]],
    pub c_freeze: &'a [u16],
}

/// Variables that [`pcouple`] changes.
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct PcoupleState {
    pub box_: Matrix3,
    pub box_rel: Matrix3,
    pub boxv: Matrix3,
    pub veta: f32,
    pub baros: f64,
    pub mu: Matrix3,
    pub m: Matrix3,
    pub x: Vec<RVec>,
    pub v: Vec<RVec>,
}

/// Pressure coupling. Returns whether GROMACS warned about scaling by more than 1%.
///
/// # Errors
/// `Api` for input that aborts GROMACS (C-rescale with anisotropic coupling) and when it
/// throws.
pub fn pcouple(
    operation: PcoupleOperation,
    p: &PcoupleIn<'_>,
    s: &mut PcoupleState,
) -> GmxResult<bool> {
    if ![0, 1, 2, 4, 5].contains(&p.epc) || !(0..4).contains(&p.epct) || (p.epc == 5 && p.epct == 2)
    {
        return Err(api("algorithm GROMACS refuses"));
    }
    if ![&s.box_, &s.box_rel, &s.boxv, &s.mu].into_iter().all(lower_triangular) {
        return Err(api("not a box matrix"));
    }
    let n = s.x.len();
    if s.v.len() != n {
        return Err(api("one velocity per atom is needed"));
    }
    let c_freeze = index_ptr(p.c_freeze, n, p.n_freeze.len())?;
    let n_freeze: Vec<c_int> = p.n_freeze.iter().flatten().map(|&f| c_int::from(f)).collect();
    let mut state = [0.0_f32; 38];
    for (part, m) in state.chunks_mut(9).zip([&s.box_, &s.box_rel, &s.boxv, p.pres]) {
        part.copy_from_slice(m.as_flattened());
    }
    state[36] = s.veta;
    let mut warned = 0;
    let _serial = serial();
    // SAFETY: the matrices hold nine floats, `state` 38, `options` 28; `x` and `v` hold
    // `n` vectors, `n_freeze` three values per group, and the freeze group of every atom
    // exists (checked above).
    status(unsafe {
        sys::gmxo_pcouple(
            operation as c_int,
            p.epc,
            p.epct,
            p.nstpcouple,
            p.options.as_ptr(),
            p.step,
            p.dt,
            p.seed,
            p.ensemble_temperature,
            p.force_virial.as_ptr().cast(),
            p.constraint_virial.as_ptr().cast(),
            state.as_mut_ptr(),
            &raw mut s.baros,
            s.mu.as_mut_ptr().cast(),
            s.m.as_mut_ptr().cast(),
            int(p.n_freeze.len())?,
            n_freeze.as_ptr(),
            c_freeze,
            int(n)?,
            s.x.as_mut_ptr().cast(),
            s.v.as_mut_ptr().cast(),
            &raw mut warned,
        )
    })?;
    for (part, m) in state.chunks(9).zip([&mut s.box_, &mut s.box_rel, &mut s.boxv]) {
        m.as_flattened_mut().copy_from_slice(part);
    }
    Ok(warned != 0)
}

/// Options of [`trotter`]; algorithms as in the run input file.
#[derive(Debug, Clone, Copy)]
#[allow(missing_docs)]
pub struct TrotterIn<'a> {
    pub e_i: i32,
    pub etc: i32,
    pub epc: i32,
    pub epct: i32,
    pub options: &'a PressureValues,
    pub nsttcouple: i32,
    pub dt: f64,
    pub step: i64,
    /// Where in the step (0 to 4) to call `trotter_update`, or not at all.
    pub place: Option<usize>,
    pub ensemble_temperature: f32,
    pub groups: &'a [GroupValues],
    pub ekin: &'a Matrix3,
    pub vir: &'a Matrix3,
    pub box_: &'a Matrix3,
    pub boxv: &'a Matrix3,
    pub therm: &'a [f64],
    pub baros: f64,
    pub c_tc: &'a [u16],
    pub inv_mass: &'a [f32],
}

/// Variables that [`trotter`] changes or returns.
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct TrotterState {
    /// `ekinscalef_nhc`, `ekinscaleh_nhc` and `vscale_nhc` of each group.
    pub nhc: Vec<[f64; 3]>,
    pub chain_length: usize,
    pub xi: Vec<f64>,
    pub vxi: Vec<f64>,
    pub pxi: Vec<f64>,
    pub pvxi: Vec<f64>,
    pub veta_vol0: [f32; 2],
    pub v: Vec<RVec>,
    /// Output: `Qinv`, `QPinv`, `Winv`.
    pub masses: Vec<f64>,
    /// Output: the five sequences of three operations.
    pub sequences: [i32; 15],
}

/// `init_npt_vars`, `trotter_update` and `NPT_energy`; returns the energy.
///
/// # Errors
/// `Api` for input that aborts GROMACS (MTTK without Nosé-Hoover coupling; a barostat
/// with a first group without degrees of freedom) and when it throws.
pub fn trotter(p: &TrotterIn<'_>, s: &mut TrotterState) -> GmxResult<f32> {
    let (n, nh) = (p.groups.len(), s.chain_length);
    if ![0, 10, 11].contains(&p.e_i)
        || ![0, 1, 2, 6].contains(&p.etc)
        || ![0, 1, 2, 4, 5].contains(&p.epc)
        || !(0..4).contains(&p.epct)
        || (p.epc == 4 && (p.etc != 2 || p.e_i == 0 || p.groups[0][0] == 0.0))
    {
        return Err(api("algorithms GROMACS refuses"));
    }
    if nh == 0
        || (p.e_i == 0 && nh != 1)
        || [s.xi.len(), s.vxi.len()] != [n * nh; 2]
        || s.pvxi.len() != s.pxi.len()
        || !s.pxi.len().is_multiple_of(nh)
        || s.nhc.len() != n
        || p.therm.len() != n
        || p.inv_mass.len() < s.v.len()
        || p.place.is_some_and(|place| place > 4)
        || p.nsttcouple < 1
    {
        return Err(api("inconsistent array lengths"));
    }
    let c_tc = index_ptr(p.c_tc, s.v.len(), n)?;
    let three = [*p.ekin, *p.vir, *p.box_];
    s.masses = vec![0.0; n * nh + s.pxi.len() + 1];
    let mut energy = 0.0;
    let _serial = serial();
    // SAFETY: the arrays hold `n` groups, `n` and `pxi.len() / nh` chains of `nh`, and
    // `v.len()` atoms whose group exists (checked above); `masses` and `sequences` have
    // room for the output.
    status(unsafe {
        sys::gmxo_trotter(
            p.e_i,
            p.etc,
            p.epc,
            p.epct,
            p.options.as_ptr(),
            p.nsttcouple,
            p.dt,
            p.step,
            p.place.map_or(-1, |place| place as c_int),
            p.ensemble_temperature,
            int(n)?,
            p.groups.as_ptr().cast(),
            s.nhc.as_mut_ptr().cast(),
            int(nh)?,
            int(s.pxi.len() / nh)?,
            s.xi.as_mut_ptr(),
            s.vxi.as_mut_ptr(),
            s.pxi.as_mut_ptr(),
            s.pvxi.as_mut_ptr(),
            s.veta_vol0.as_mut_ptr(),
            three.as_ptr().cast(),
            p.boxv.as_ptr().cast(),
            p.therm.as_ptr(),
            p.baros,
            int(s.v.len())?,
            c_tc,
            p.inv_mass.as_ptr(),
            s.v.as_mut_ptr().cast(),
            s.masses.as_mut_ptr(),
            s.sequences.as_mut_ptr(),
            &raw mut energy,
        )
    })?;
    Ok(energy)
}
