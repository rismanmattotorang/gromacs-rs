// SPDX-License-Identifier: LGPL-2.1-or-later
//! Wrapper over `do_pbc_first_mtop` of the pinned GROMACS (`shim/gmxo_whole.cpp`).

use core::ffi::{c_char, c_int};
use std::path::Path;

use gmx_core::pbc::PbcType;
use gmx_core::{GmxResult, Matrix3, RVec};

use crate::oracle::{api, serial};
use crate::text::c_path;

unsafe extern "C" {
    fn gmxo_do_pbc_mtop(
        tpr: *const c_char,
        natoms: c_int,
        pbc_type: c_int,
        b: *const f32,
        deform: *const f32,
        x: *mut f32,
        v: *mut f32,
    ) -> c_int;
}

/// Makes the molecules of a run input file whole, and with `deform` corrects velocities.
/// GROMACS ends the program when a molecule cannot be made whole and has bonds longer than a
/// quarter of the box.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if the file has another number of atoms or GROMACS throws.
pub fn do_pbc_first_mtop(
    tpr: &Path,
    pbc_type: PbcType,
    b: &Matrix3,
    deform: Option<&Matrix3>,
    x: &mut [RVec],
    v: &mut [RVec],
) -> GmxResult<()> {
    if x.len() != v.len() {
        return Err(api("positions and velocities of different numbers of atoms"));
    }
    let tpr = c_path(tpr)?;
    let _guard = serial();
    // SAFETY: the path is NUL-terminated, matrices have nine and both arrays three numbers
    // per atom; the shim compares the number of atoms with the file before it uses them.
    let result = unsafe {
        gmxo_do_pbc_mtop(
            tpr.as_ptr(),
            x.len() as c_int,
            pbc_type as c_int,
            b.as_ptr().cast(),
            deform.map_or(core::ptr::null(), |d| d.as_ptr().cast()),
            x.as_mut_ptr().cast(),
            v.as_mut_ptr().cast(),
        )
    };
    if result == 0 { Ok(()) } else { Err(api("GROMACS failed to make molecules whole")) }
}
