// SPDX-License-Identifier: LGPL-2.1-or-later
//! Wrapper over the pull code of the pinned GROMACS (`shim/gmxo_pull.cpp`).

use core::ffi::{c_char, c_int};
use std::ffi::CString;
use std::path::Path;

use gmx_core::{DVec, GmxResult, Matrix3, RVec};

use crate::oracle::{api, serial};

/// What the step does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Potentials, and their forces on the atoms.
    Potential,
    /// Constraints, applied so many times.
    Constrain(i32),
}

/// Where the centres of the step before come from.
#[derive(Debug, Clone, Copy)]
pub enum Previous<'a> {
    /// They are not used.
    None,
    /// These, one for each group.
    Given(&'a [DVec]),
    /// They are found with the reference atoms.
    ReferenceAtoms,
}

/// The input of a step.
#[derive(Debug, Clone, Copy)]
#[allow(missing_docs)]
pub struct PullStep<'a> {
    pub action: Action,
    pub previous: Previous<'a>,
    pub t: f64,
    pub lambda: f32,
    /// λ for the masses at the start.
    pub mass_lambda: f32,
    pub box_: Matrix3,
    pub masses: &'a [f32],
    pub x: &'a [RVec],
    /// For the test of the distances from the reference atoms.
    pub margins: [f32; 2],
}

/// The state of a pull coordinate.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
#[allow(missing_docs)]
pub struct Coordinate {
    pub value: f64,
    pub reference: f64,
    pub force: f64,
    pub dr: [DVec; 3],
    pub cylinder: DVec,
}

/// The state of a pull group.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
#[allow(missing_docs)]
pub struct Group {
    pub x: DVec,
    pub x_new: DVec,
    /// Scales of mass and weight, and the inverse mass.
    pub scales: DVec,
}

/// What a step gives.
#[derive(Debug, Clone, Default)]
#[allow(missing_docs)]
pub struct PullResult {
    pub energy: f32,
    pub dvdl: f32,
    pub virial: Matrix3,
    pub coordinates: Vec<Coordinate>,
    pub groups: Vec<Group>,
    /// Whether the atoms of each group are within the margins.
    pub within: Vec<[bool; 2]>,
    pub log: String,
}

unsafe extern "C" {
    fn gmxo_pull(
        tpr: *const c_char,
        constrain: c_int,
        use_previous: c_int,
        t: f64,
        lambda: f32,
        mass_lambda: f32,
        box9: *const f32,
        masses: *const f32,
        x3: *const f32,
        new_x3: *mut f32,
        v3: *mut f32,
        f3: *mut f32,
        margins2: *const f32,
        results: *mut f32,
        coordinates: *mut f64,
        groups: *mut f64,
        previous: *const f64,
        margins: *mut c_int,
        log: *mut c_char,
        log_size: c_int,
    ) -> c_int;
}

/// A step with the pull parameters of a run input, or `None` for a fatal error. Constraints
/// change `x_new` and `v`; the forces of potentials are added to `f`.
///
/// # Safety
/// The caller makes sure that the run input has pulling without external potentials, with
/// `counts` coordinates and groups, and as many atoms as the arrays, and that no assertion of
/// GROMACS fails.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws or the lengths do not fit.
pub unsafe fn pull(
    tpr: &Path,
    counts: [usize; 2],
    step: &PullStep<'_>,
    x_new: &mut [RVec],
    v: &mut [RVec],
    f: &mut [RVec],
) -> GmxResult<Option<PullResult>> {
    let n = step.x.len();
    let previous = match step.previous {
        Previous::Given(centres) => centres,
        _ => &[],
    };
    if [step.masses.len(), x_new.len(), v.len(), f.len()].iter().any(|&l| l != n)
        || (matches!(step.previous, Previous::Given(_)) && previous.len() != counts[1])
    {
        return Err(api("pull: the lengths do not fit"));
    }
    let path = tpr.to_str().and_then(|p| CString::new(p).ok()).ok_or_else(|| api("bad path"))?;
    let mut results = [0.0_f32; 11];
    let mut coordinates = vec![Coordinate::default(); counts[0]];
    let mut groups = vec![Group::default(); counts[1]];
    let mut within = vec![[0 as c_int; 2]; counts[1]];
    let mut log = vec![0_u8; 1 << 16];
    let _guard = serial();
    // SAFETY: the lengths were checked above, `Coordinate` and `Group` are 15 and 9 numbers in
    // a row, and the caller vouches for the run input and the number of coordinates and groups.
    let status = unsafe {
        gmxo_pull(
            path.as_ptr(),
            if let Action::Constrain(times) = step.action { times } else { 0 },
            match step.previous {
                Previous::None => 0,
                Previous::Given(_) => 1,
                Previous::ReferenceAtoms => 2,
            },
            step.t,
            step.lambda,
            step.mass_lambda,
            step.box_.as_ptr().cast(),
            step.masses.as_ptr(),
            step.x.as_ptr().cast(),
            x_new.as_mut_ptr().cast(),
            v.as_mut_ptr().cast(),
            f.as_mut_ptr().cast(),
            step.margins.as_ptr(),
            results.as_mut_ptr(),
            coordinates.as_mut_ptr().cast(),
            groups.as_mut_ptr().cast(),
            previous.as_ptr().cast(),
            within.as_mut_ptr().cast(),
            log.as_mut_ptr().cast(),
            log.len() as c_int,
        )
    };
    match status {
        0 => {}
        1 => return Ok(None),
        _ => return Err(api("GROMACS failed to pull")),
    }
    log.truncate(log.iter().position(|&c| c == 0).unwrap_or(0));
    Ok(Some(PullResult {
        energy: results[0],
        dvdl: results[1],
        virial: std::array::from_fn(|i| std::array::from_fn(|j| results[2 + 3 * i + j])),
        coordinates,
        groups,
        within: within.into_iter().map(|w| w.map(|w| w != 0)).collect(),
        log: String::from_utf8(log).map_err(|_| api("the log is not text"))?,
    }))
}
