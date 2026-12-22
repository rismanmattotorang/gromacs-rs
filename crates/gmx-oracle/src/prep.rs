// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_prep.cpp` and `shim/gmxo_search.cpp`: the preparation tools.
//! Every wrapper holds the process-wide oracle lock; most results come as text.

use std::ffi::{CString, c_char, c_int};
use std::path::Path;

use gmx_core::pbc::PbcType;
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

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
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_neighborhood_pairs(
            cutoff: f32,
            pbc_type: c_int,
            box9: *const f32,
            num_reference: c_int,
            reference: *const f32,
            num_test: c_int,
            test: *const f32,
            skip_every: c_int,
            cap: c_int,
            pairs2: *mut c_int,
            distances2: *mut f32,
        ) -> c_int;
        pub(super) fn gmxo_jacobi(a9: *mut f64, values3: *mut f64, vectors9: *mut f64);
        pub(super) fn gmxo_principal_axes(
            n: c_int,
            masses: *const f32,
            x: *mut f32,
            axes9: *mut f32,
        );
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

/// The pairs of positions within a cut-off as `AnalysisNeighborhood` finds them: number of the
/// position in `positions`, number in `reference`, and square of the distance. After every
/// `skip_every`-th pair the rest of those of its position is left out, unless it is 0.
///
/// # Safety
/// GROMACS reads outside of its grid if a dimension is not periodic and a position is beyond
/// the last one of `reference` by more than the cut-off, or for positions that are not finite.
///
/// # Errors
/// `Api` if GROMACS threw an exception.
pub unsafe fn neighborhood_pairs(
    cutoff: f32,
    pbc_type: PbcType,
    box_: &Matrix3,
    reference: &[RVec],
    positions: &[RVec],
    skip_every: usize,
) -> GmxResult<Vec<(usize, usize, f32)>> {
    let _serial = serial();
    let mut capacity = 1 << 16;
    loop {
        let mut pairs = vec![0; 2 * capacity];
        let mut distances = vec![0.0; capacity];
        // SAFETY: all pointers are to slices of the lengths passed; the caller vouches for the
        // positions.
        let n = unsafe {
            sys::gmxo_neighborhood_pairs(
                cutoff,
                pbc_type as c_int,
                box_.as_ptr().cast(),
                int(reference.len())?,
                reference.as_ptr().cast(),
                int(positions.len())?,
                positions.as_ptr().cast(),
                int(skip_every)?,
                int(capacity)?,
                pairs.as_mut_ptr(),
                distances.as_mut_ptr(),
            )
        };
        let n = usize::try_from(n).map_err(|_| GmxError::Api("the search failed".into()))?;
        if n <= capacity {
            let pairs = pairs.chunks_exact(2).zip(&distances).take(n);
            return Ok(pairs.map(|(p, d)| (p[0] as usize, p[1] as usize, *d)).collect());
        }
        capacity = n;
    }
}

/// The eigenvalues and eigenvectors of a symmetric matrix, as `jacobi` finds them.
///
/// # Errors
/// `InvalidInput` if an element is not finite, for which GROMACS ends the program.
pub fn jacobi(mut a: [[f64; 3]; 3]) -> GmxResult<([f64; 3], [[f64; 3]; 3])> {
    if !a.as_flattened().iter().all(|v| v.is_finite()) {
        return Err(GmxError::InvalidInput("A matrix is not finite".into()));
    }
    let (mut values, mut vectors) = ([0.0; 3], [[0.0; 3]; 3]);
    let _serial = serial();
    // SAFETY: the arrays have the sizes that the shim wants, and the elements are finite.
    unsafe {
        sys::gmxo_jacobi(a.as_mut_ptr().cast(), values.as_mut_ptr(), vectors.as_mut_ptr().cast());
    }
    Ok((values, vectors))
}

/// The principal axes of atoms as `principal_comp` finds them.
///
/// # Errors
/// `InvalidInput` if there are not as many masses as positions, or one is not finite.
pub fn principal_axes(masses: &[f32], x: &[RVec]) -> GmxResult<Matrix3> {
    let mut x = x.to_vec();
    if masses.len() != x.len() || !masses.iter().chain(x.as_flattened()).all(|v| v.is_finite()) {
        return Err(GmxError::InvalidInput("Masses or positions are wrong".into()));
    }
    let mut axes = Matrix3::default();
    let _serial = serial();
    // SAFETY: both slices have `n` elements, and the axes nine.
    unsafe {
        sys::gmxo_principal_axes(
            int(masses.len())?,
            masses.as_ptr(),
            x.as_mut_ptr().cast(),
            axes.as_mut_ptr().cast(),
        );
    }
    Ok(axes)
}
