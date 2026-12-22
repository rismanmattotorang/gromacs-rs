// SPDX-License-Identifier: LGPL-2.1-or-later
//! Wrapper over `make_bonded_table` and `make_tables` of the pinned GROMACS
//! (`shim/gmxo_table.cpp`).

use core::ffi::{c_char, c_int};
use std::path::Path;

use gmx_core::GmxResult;

use crate::oracle::{api, serial};
use crate::text::c_path;

const TEXT: usize = 4096;

unsafe extern "C" {
    fn gmxo_bonded_table(
        file: *const c_char,
        angle: c_int,
        scale: *mut f32,
        data: *mut f32,
        capacity: c_int,
        text: *mut c_char,
        text_size: c_int,
    ) -> c_int;
}

/// A table that GROMACS made.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    /// Number of points.
    pub n: usize,
    /// Points per nm or radian.
    pub scale: f32,
    /// Four numbers per point, eight for a wall.
    pub data: Vec<f32>,
    /// What the log has of it.
    pub log: String,
}

/// Reads a table for bonds (0), angles (1), dihedrals (2) or a wall (3) with up to `most`
/// points. The inner error is the message of a fatal error.
///
/// # Safety
/// The caller makes sure that the file has a potential or force that is not zero if all forces
/// are zero, and coordinates that grow.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws or the table is longer.
pub unsafe fn bonded_table(
    file: &Path,
    angle: c_int,
    most: usize,
) -> GmxResult<Result<Table, String>> {
    let file = c_path(file)?;
    let per_point = if angle == 3 { 8 } else { 4 };
    let mut data = vec![0.0; per_point * most];
    let mut text = vec![0_u8; TEXT];
    let mut scale = 0.0;
    let _guard = serial();
    // SAFETY: the path is NUL-terminated and the sizes are those of the buffers; the caller
    // vouches for the contents of the file.
    let n = unsafe {
        gmxo_bonded_table(
            file.as_ptr(),
            angle,
            &mut scale,
            data.as_mut_ptr(),
            data.len() as c_int,
            text.as_mut_ptr().cast(),
            TEXT as c_int,
        )
    };
    let end = text.iter().position(|&c| c == 0).unwrap_or(TEXT);
    let text = String::from_utf8_lossy(&text[..end]).into_owned();
    match usize::try_from(n) {
        Ok(n) => {
            data.truncate(per_point * n);
            Ok(Ok(Table { n, scale, data, log: text }))
        }
        Err(_) if n == -1 => Ok(Err(text)),
        Err(_) => Err(api("GROMACS failed to read a table")),
    }
}
