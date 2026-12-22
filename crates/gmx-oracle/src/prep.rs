// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_prep.cpp`: the preparation tools. Every wrapper holds the
//! process-wide oracle lock; results come as text.

use std::ffi::{CString, c_char, c_int};
use std::path::Path;

use gmx_core::GmxResult;

use crate::oracle::serial;
use crate::text::{c_path, c_strings, int, pointers, text, text_of};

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
        pub(super) fn gmxo_topology(
            lib: *const c_char,
            path: *const c_char,
            preprocessed: *const c_char,
            options: *const super::RawOptions,
            out: *mut u8,
            cap: c_int,
        ) -> c_int;
        pub(super) fn gmxo_run_parameters(
            mdp: *const c_char,
            mdp_out: *const c_char,
            tpr_in: *const c_char,
            tpr_out: *const c_char,
            messages: *const c_char,
            check: c_int,
            out: *mut u8,
            cap: c_int,
        ) -> c_int;
    }
}

/// `GmxoTopologyOptions` of the shim.
#[repr(C)]
struct RawOptions {
    define: *const c_char,
    include: *const c_char,
    couple_molecule: *const c_char,
    constraints: c_int,
    couple_a: c_int,
    couple_b: c_int,
    couple_intramolecular: c_int,
    free_energy: c_int,
    zero_missing: c_int,
    full_electrostatics: c_int,
    user_vdw: c_int,
}

/// The run parameters that matter for a topology; numbers are those of the C++ enumerations.
#[derive(Debug, Clone, Default)]
pub struct TopologyOptions {
    /// `define`
    pub define: String,
    /// `include`
    pub include: String,
    /// `couple-moltype`, or empty
    pub couple_molecule: String,
    /// `constraints`
    pub constraints: i32,
    /// `couple-lambda0` and `couple-lambda1`
    pub couple: [i32; 2],
    /// `couple-intramol`
    pub couple_intramolecular: bool,
    /// Whether `free-energy` is on
    pub free_energy: bool,
    /// `-zero`
    pub zero_missing: bool,
    /// PME instead of a cut-off
    pub full_electrostatics: bool,
    /// `vdwtype = user`
    pub user_vdw: bool,
}

/// Reads a topology with `do_top`, which writes it to `preprocessed` without directives of
/// the preprocessor. The first line has the numbers of notes, warnings and
/// errors; the rest is the result, or `fatal` with the message GROMACS would end with.
///
/// # Safety
/// The file must not have what `docs/findings.md` lists as undefined for this function.
///
/// # Errors
/// `Api` when GROMACS threw something else.
pub unsafe fn topology(
    lib: &Path,
    path: &Path,
    preprocessed: &Path,
    options: &TopologyOptions,
) -> GmxResult<String> {
    let _serial = serial();
    let (lib, path, preprocessed) = (c_path(lib)?, c_path(path)?, c_path(preprocessed)?);
    let strings: Vec<CString> =
        c_strings(&[&options.define, &options.include, &options.couple_molecule])?;
    let raw = RawOptions {
        define: strings[0].as_ptr(),
        include: strings[1].as_ptr(),
        couple_molecule: strings[2].as_ptr(),
        constraints: options.constraints,
        couple_a: options.couple[0],
        couple_b: options.couple[1],
        couple_intramolecular: c_int::from(options.couple_intramolecular),
        free_energy: c_int::from(options.free_energy),
        zero_missing: c_int::from(options.zero_missing),
        full_electrostatics: c_int::from(options.full_electrostatics),
        user_vdw: c_int::from(options.user_vdw),
    };
    // SAFETY: the strings live as long as the call, the buffer has the length passed, and the
    // caller vouches for the file.
    text_of(1 << 26, |out, cap| unsafe {
        sys::gmxo_topology(lib.as_ptr(), path.as_ptr(), preprocessed.as_ptr(), &raw, out, cap)
    })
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

/// Reads the parameter file `mdp` with `get_ir`, which writes it to `mdp_out`, and checks it
/// with `check_ir` if `check`. What is printed goes to the file `messages`. The input record
/// goes to `tpr_out`, with the topology and the state of the run input file `tpr_in`. The text
/// has the messages counted, then the options for the preparation; after a fatal error it is
/// `fatal message`.
///
/// # Safety
/// GROMACS copies most values of the file to buffers of 4,096 bytes without a check, reads
/// beyond a list of λ values that has words that are not numbers, and writes beyond the list
/// of groups for a negative number of types of ions. `tpr_in` must be a valid file.
///
/// # Errors
/// `Api` when a path has a NUL or GROMACS threw something that is no exception.
pub unsafe fn run_parameters(
    mdp: &Path,
    mdp_out: &Path,
    tpr_in: &Path,
    tpr_out: &Path,
    messages: &Path,
    check: bool,
) -> GmxResult<String> {
    let _serial = serial();
    let paths =
        [c_path(mdp)?, c_path(mdp_out)?, c_path(tpr_in)?, c_path(tpr_out)?, c_path(messages)?];
    let [mdp, mdp_out, tpr_in, tpr_out, messages] = paths.each_ref().map(|p| p.as_ptr());
    let check = c_int::from(check);
    // SAFETY: the paths live as long as the call, the buffer has the length passed, and the
    // caller vouches for the files.
    text(|out, cap| unsafe {
        sys::gmxo_run_parameters(mdp, mdp_out, tpr_in, tpr_out, messages, check, out, cap)
    })
}
