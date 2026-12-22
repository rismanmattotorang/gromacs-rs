// SPDX-License-Identifier: LGPL-2.1-or-later
//! Wrapper over `do_pbc_first_mtop` and `gmx_rmpbc` of the pinned GROMACS (`shim/gmxo_whole.cpp`).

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
        message: *mut c_char,
    ) -> c_int;
    fn gmxo_rmpbc(
        tpr: *const c_char,
        num_frames: c_int,
        num_atoms: *const c_int,
        pbc_type: c_int,
        boxes: *const f32,
        x: *mut f32,
        way: c_int,
        messages: *mut c_char,
    ) -> c_int;
}

/// Space for a message in the shim.
const MESSAGE: usize = 1024;

/// The message, if there is one.
fn message(buffer: &[u8]) -> Option<String> {
    let end = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    (end > 0).then(|| String::from_utf8_lossy(&buffer[..end]).into_owned())
}

/// Makes the molecules of a run input file whole, and with `deform` corrects velocities.
/// GROMACS ends the program when a molecule cannot be made whole and has bonds longer than a
/// quarter of the box.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] with the message of a fatal error, and if the file has another
/// number of atoms or GROMACS throws.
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
    let mut text = vec![0_u8; MESSAGE];
    let _guard = serial();
    // SAFETY: the path is NUL-terminated, matrices have nine and both arrays three numbers
    // per atom, and there is the space for a message; the shim compares the number of atoms with
    // the file before it uses them.
    let result = unsafe {
        gmxo_do_pbc_mtop(
            tpr.as_ptr(),
            x.len() as c_int,
            pbc_type as c_int,
            b.as_ptr().cast(),
            deform.map_or(core::ptr::null(), |d| d.as_ptr().cast()),
            x.as_mut_ptr().cast(),
            v.as_mut_ptr().cast(),
            text.as_mut_ptr().cast(),
        )
    };
    match (result, message(&text)) {
        (0, _) => Ok(()),
        (1, Some(message)) => Err(gmx_core::GmxError::Api(message)),
        _ => Err(api("GROMACS failed to make molecules whole")),
    }
}

/// Makes the molecules in frames with the first atoms of a run input file whole, with one
/// `gmx_rmpbc` for all of them. `way` is 0 for `gmx_rmpbc_copy`, 1 for `gmx_rmpbc_apply` and
/// 2 for `gmx_rmpbc_trxfr`. Returns for each frame the message of a fatal error, if there was
/// one; the frame is then unchanged.
///
/// # Safety
/// The caller makes sure that no interaction has only atoms in the middle out of a frame.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws.
pub unsafe fn rmpbc(
    tpr: &Path,
    pbc_type: PbcType,
    frames: &mut [(Matrix3, Vec<RVec>)],
    way: c_int,
) -> GmxResult<Vec<Option<String>>> {
    let tpr = c_path(tpr)?;
    let mut texts = vec![0_u8; MESSAGE * frames.len()];
    let num_atoms: Vec<c_int> = frames.iter().map(|(_, x)| x.len() as c_int).collect();
    let boxes: Vec<Matrix3> = frames.iter().map(|(b, _)| *b).collect();
    let mut x: Vec<RVec> = frames.iter().flat_map(|(_, x)| x).copied().collect();
    let _guard = serial();
    // SAFETY: the path is NUL-terminated, there are nine numbers for each box and three for
    // each atom of all frames; the caller vouches for the frames.
    let result = unsafe {
        gmxo_rmpbc(
            tpr.as_ptr(),
            frames.len() as c_int,
            num_atoms.as_ptr(),
            pbc_type as c_int,
            boxes.as_ptr().cast(),
            x.as_mut_ptr().cast(),
            way,
            texts.as_mut_ptr().cast(),
        )
    };
    let mut rest = &x[..];
    for (_, to) in frames {
        let (now, later) = rest.split_at(to.len());
        to.copy_from_slice(now);
        rest = later;
    }
    if result == 0 {
        Ok(texts.chunks(MESSAGE).map(message).collect())
    } else {
        Err(api("GROMACS failed to make frames whole"))
    }
}
