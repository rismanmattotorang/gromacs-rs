// SPDX-License-Identifier: LGPL-2.1-or-later
//! Wrappers over the local topology, the position restraints and the listed-forces driver
//! of the pinned GROMACS (`shim/gmxo_listed.cpp`).

use core::ffi::{c_char, c_int};
use std::ffi::CString;
use std::path::Path;

use gmx_core::pbc::PbcType;
use gmx_core::{GmxResult, Matrix3, RVec};

use crate::oracle::{api, serial};

mod ffi {
    use super::{c_char, c_int};
    unsafe extern "C" {
        pub(super) fn gmxo_listed_take(out: *mut u32, n: i64);
        pub(super) fn gmxo_local_top(
            path: *const c_char,
            sort_free_energy: c_int,
            group: *const c_int,
            ngroup: c_int,
        ) -> i64;
        pub(super) fn gmxo_listed(
            path: *const c_char,
            x: *const f32,
            natoms: c_int,
            mode: c_int,
            mol_pbc: c_int,
            lambda7: *const f32,
        ) -> i64;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_position_restraints(
            flat: c_int,
            n: c_int,
            iatoms: *const c_int,
            cells: *const u32,
            ntypes: c_int,
            x: *const f32,
            f: *mut f32,
            natoms: c_int,
            virial3: *mut f32,
            pbc_type: c_int,
            box9: *const f32,
            scaling: c_int,
            com: *const f32,
            num_com: c_int,
            com_group: *const u16,
            lambda: f32,
            dvdl: *mut f32,
            energy: *mut f32,
        ) -> c_int;
    }
}

/// Copies the shim's cells; the caller holds the serial lock.
fn take(n: i64, what: &str) -> GmxResult<Vec<u32>> {
    let len = usize::try_from(n).map_err(|_| api(&format!("{what} failed with status {n}")))?;
    let mut out = vec![0u32; len];
    // SAFETY: `out` has the `n` elements the shim reported for its buffer.
    unsafe { ffi::gmxo_listed_take(out.as_mut_ptr(), n) };
    Ok(out)
}

fn c_path(path: &Path) -> GmxResult<CString> {
    if !path.is_file() {
        return Err(api("no such file (GROMACS would abort)"));
    }
    CString::new(path.to_string_lossy().as_bytes()).map_err(|_| api("a path with a NUL byte"))
}

/// `gmx_mtop_generate_local_top` as a stream of cells (see the shim for the order).
///
/// # Safety
/// The file must be a run input file GROMACS reads without a fatal error; `group` must be
/// an increasing list of its atoms, or empty to use the file's own.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] when GROMACS threw.
pub unsafe fn local_top(path: &Path, sort: bool, group: &[i32]) -> GmxResult<Vec<u32>> {
    let c = c_path(path)?;
    let _guard = serial();
    // SAFETY: valid pointers and lengths; the caller vouches for the file and the group.
    let n = unsafe {
        ffi::gmxo_local_top(c.as_ptr(), c_int::from(sort), group.as_ptr(), group.len() as c_int)
    };
    take(n, "gmx_mtop_generate_local_top")
}

/// `ListedForces::calculate` as a stream of cells (see the shim for the order).
///
/// # Safety
/// As [`local_top`]; no interaction may make a kernel read out of bounds or exit, and the
/// file must have no tabulated interactions.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] when GROMACS threw or the file has unsupported restraints.
pub unsafe fn listed(
    path: &Path,
    x: &[RVec],
    mode: i32,
    mol_pbc: bool,
    lambda: &[f32; 7],
) -> GmxResult<Vec<u32>> {
    let c = c_path(path)?;
    let _guard = serial();
    // SAFETY: `x` has 3 * natoms floats and the shim checks natoms against the file.
    let n = unsafe {
        ffi::gmxo_listed(
            c.as_ptr(),
            x.as_ptr().cast(),
            x.len() as c_int,
            mode,
            c_int::from(mol_pbc),
            lambda.as_ptr(),
        )
    };
    take(n, "ListedForces::calculate")
}

/// Input of [`position_restraints`].
#[derive(Debug, Clone, Copy)]
#[allow(missing_docs)]
pub struct RestraintsIn<'a> {
    pub flat: bool,
    pub iatoms: &'a [i32],
    pub iparam_cells: &'a [[u32; 12]],
    pub x: &'a [RVec],
    pub f0: &'a [RVec],
    pub virial0: RVec,
    pub pbc_type: PbcType,
    pub box_: &'a Matrix3,
    pub scaling: i32,
    /// Centres of mass, state A then state B, at least one each.
    pub com: &'a [RVec],
    pub com_group: Option<&'a [u16]>,
    pub lambda: f32,
    pub dvdl0: f32,
}

/// Output of [`position_restraints`].
#[derive(Debug, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct RestraintsOut {
    pub energy: f32,
    pub dvdl: f32,
    pub f: Vec<RVec>,
    pub virial: RVec,
}

/// `posres_wrapper` or `fbposres_wrapper`.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] for indices outside their arrays, or when GROMACS threw.
pub fn position_restraints(i: &RestraintsIn) -> GmxResult<RestraintsOut> {
    let n = i.x.len();
    let ok = i.f0.len() == n
        && i.iatoms.len().is_multiple_of(2)
        && i.iatoms.chunks_exact(2).all(|e| {
            (0..i.iparam_cells.len() as i32).contains(&e[0]) && (0..n as i32).contains(&e[1])
        })
        && (0..=2).contains(&i.scaling)
        && !i.com.is_empty()
        && i.com.len().is_multiple_of(2)
        && i.com_group
            .is_none_or(|g| g.len() == n && g.iter().all(|&g| usize::from(g) < i.com.len() / 2));
    if !ok {
        return Err(api("position restraint arguments do not fit together"));
    }
    let _guard = serial();
    let mut out = RestraintsOut { energy: 0.0, dvdl: i.dvdl0, f: i.f0.to_vec(), virial: i.virial0 };
    // SAFETY: all pointers cover the lengths passed with them, checked above.
    let status = unsafe {
        ffi::gmxo_position_restraints(
            c_int::from(i.flat),
            i.iatoms.len() as c_int,
            i.iatoms.as_ptr(),
            i.iparam_cells.as_ptr().cast(),
            i.iparam_cells.len() as c_int,
            i.x.as_ptr().cast(),
            out.f.as_mut_ptr().cast(),
            n as c_int,
            out.virial.as_mut_ptr(),
            i.pbc_type as c_int,
            i.box_.as_ptr().cast(),
            i.scaling,
            i.com.as_ptr().cast(),
            (i.com.len() / 2) as c_int,
            i.com_group.map_or(core::ptr::null(), <[u16]>::as_ptr),
            i.lambda,
            &mut out.dvdl,
            &mut out.energy,
        )
    };
    if status == 0 { Ok(out) } else { Err(api("GROMACS threw in the position restraints")) }
}
