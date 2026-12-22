// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_prep.cpp`: the preparation tools. Every wrapper holds the
//! process-wide oracle lock; results come as text.

use std::path::Path;

use gmx_core::GmxResult;

use crate::oracle::serial;
use crate::text::{c_path, c_strings, int, pointers, text};

mod sys {
    use std::ffi::{c_char, c_int};
    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_cpp(
            lib: *const c_char,
            cwd: *const c_char,
            path: *const c_char,
            options: *const *const c_char,
            num_options: c_int,
            names: *const *const c_char,
            num_names: c_int,
            out: *mut u8,
            cap: c_int,
        ) -> c_int;
    }
}

/// Reads `path` from the directory `cwd` with the preprocessor to its end, past errors.
/// Gives lines `file:number:text`, or `! message` for an error, then the values of the
/// macros in `names` and the warning on unused macros.
///
/// # Safety
/// GROMACS ends the process if a file is not found or a line outgrows its buffer, does not
/// return for a macro without a name, and overruns a buffer when it reports an error at a
/// line of more than about 100 characters.
///
/// # Errors
/// `Api` when GROMACS threw or could not open the file.
pub unsafe fn preprocess(
    lib: &Path,
    cwd: &Path,
    path: &Path,
    options: &[&str],
    names: &[&str],
) -> GmxResult<String> {
    let _serial = serial();
    let (lib, cwd, path) = (c_path(lib)?, c_path(cwd)?, c_path(path)?);
    let (options, names) = (c_strings(options)?, c_strings(names)?);
    let (o, n) = (pointers(&options), pointers(&names));
    let (num_options, num_names) = (int(o.len())?, int(n.len())?);
    // SAFETY: the arrays and the buffer have the lengths passed; the caller vouches for the
    // files.
    text(|out, cap| unsafe {
        sys::gmxo_cpp(
            lib.as_ptr(),
            cwd.as_ptr(),
            path.as_ptr(),
            o.as_ptr(),
            num_options,
            n.as_ptr(),
            num_names,
            out,
            cap,
        )
    })
}
