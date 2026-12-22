// SPDX-License-Identifier: LGPL-2.1-or-later
//! Wrapper over the distance and orientation restraints of the pinned GROMACS
//! (`shim/gmxo_nmr.cpp`).

use core::ffi::{c_char, c_int};
use std::ffi::CString;
use std::path::Path;

use gmx_core::{GmxResult, RVec};

use crate::oracle::{api, serial};

mod ffi {
    use super::{c_char, c_int};
    unsafe extern "C" {
        pub(super) fn gmxo_nmr_take(out: *mut f32, n: i64);
        pub(super) fn gmxo_nmr(
            path: *const c_char,
            x: *const f32,
            natoms: c_int,
            num_steps: c_int,
            mol_pbc: c_int,
            virial: c_int,
        ) -> i64;
    }
}

/// The restraints of a run input file at the positions of some steps, as a list of values
/// (see the shim for the order).
///
/// # Safety
/// The file must be a run input file GROMACS reads without a fatal error, whose restraints
/// it accepts.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] when GROMACS threw or the numbers of atoms differ.
pub unsafe fn restraints(
    path: &Path,
    steps: &[Vec<RVec>],
    mol_pbc: bool,
    virial: bool,
) -> GmxResult<Vec<f32>> {
    if !path.is_file() {
        return Err(api("no such file (GROMACS would abort)"));
    }
    let c = CString::new(path.to_string_lossy().as_bytes());
    let c = c.map_err(|_| api("a path with a NUL byte"))?;
    let n = steps.first().map_or(0, Vec::len);
    if steps.iter().any(|x| x.len() != n) {
        return Err(api("steps with different numbers of atoms"));
    }
    let x: Vec<RVec> = steps.concat();
    let _guard = serial();
    // SAFETY: `x` has 3 floats for each atom and step, and the shim checks the number of atoms
    // against the file, for which the caller vouches.
    let len = unsafe {
        ffi::gmxo_nmr(
            c.as_ptr(),
            x.as_ptr().cast(),
            n as c_int,
            steps.len() as c_int,
            c_int::from(mol_pbc),
            c_int::from(virial),
        )
    };
    let size = usize::try_from(len);
    let size = size.map_err(|_| api(&format!("the restraints failed with status {len}")))?;
    let mut out = vec![0.0; size];
    // SAFETY: `out` has the number of values the shim reported for its buffer.
    unsafe { ffi::gmxo_nmr_take(out.as_mut_ptr(), len) };
    Ok(out)
}
