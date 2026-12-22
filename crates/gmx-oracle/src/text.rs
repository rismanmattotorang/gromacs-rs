// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_text.cpp`, `shim/gmxo_edr.cpp`, `shim/gmxo_cpt.cpp` and
//! `shim/gmxo_pdb.cpp`: index files, default index groups, GROMOS-96 files, energy files and
//! PDB files. Every wrapper holds the process-wide oracle lock.
//!
//! Results come as text: a group per line, `[name] 0 1 2`; for a G96 file lines `title`,
//! `frame`, `step`, one line per atom, and `x`, `v` and `box` with the bits of each value.

use std::ffi::{CString, c_char, c_int};
use std::path::Path;

use gmx_core::GmxResult;

use crate::oracle::{api, serial};

mod sys {
    use std::ffi::{c_char, c_int};
    unsafe extern "C" {
        pub(super) fn gmxo_index_read(path: *const c_char, out: *mut u8, cap: c_int) -> c_int;
        pub(super) fn gmxo_index_rewrite(
            from: *const c_char,
            to: *const c_char,
            duplicate: c_int,
            num_atoms: c_int,
        ) -> c_int;
        pub(super) fn gmxo_find_group(
            path: *const c_char,
            names: *const *const c_char,
            n: c_int,
            found: *mut c_int,
        ) -> c_int;
        pub(super) fn gmxo_default_groups(
            lib: *const c_char,
            tpr: *const c_char,
            out: *mut u8,
            cap: c_int,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_default_groups_of(
            lib: *const c_char,
            nr: c_int,
            nres: c_int,
            resind: *const c_int,
            atom_names: *const *const c_char,
            res_names: *const *const c_char,
            out: *mut u8,
            cap: c_int,
        ) -> c_int;
        pub(super) fn gmxo_pdb_read(
            path: *const c_char,
            rewrite: *const c_char,
            options: *const super::PdbOptions,
            max_atoms: c_int,
            out: *mut u8,
            cap: c_int,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_pdb_write(
            path: *const c_char,
            title: *const c_char,
            model: c_int,
            pbc_type: c_int,
            box9: *const f32,
            n: c_int,
            atoms: *const super::PdbAtomIn,
            options: *const super::PdbOptions,
        ) -> c_int;
        pub(super) fn gmxo_pdb_connections(tpr: *const c_char, out: *mut u8, cap: c_int) -> c_int;
        pub(super) fn gmxo_edr_read(
            path: *const c_char,
            rewrite: *const c_char,
            force_nsum: c_int,
            out: *mut u8,
            cap: c_int,
        ) -> c_int;
        pub(super) fn gmxo_cpt_read(
            path: *const c_char,
            rewrite: *const c_char,
            header_only: c_int,
            out: *mut u8,
            cap: c_int,
        ) -> c_int;
        pub(super) fn gmxo_g96_read(
            path: *const c_char,
            rewrite: *const c_char,
            max_atoms: c_int,
            out: *mut u8,
            cap: c_int,
        ) -> c_int;
    }
}

fn c_string(s: &str) -> GmxResult<CString> {
    CString::new(s).map_err(|_| api("a string with a NUL byte"))
}

pub(crate) fn c_path(path: &Path) -> GmxResult<CString> {
    c_string(&path.to_string_lossy())
}

pub(crate) fn c_strings(v: &[&str]) -> GmxResult<Vec<CString>> {
    v.iter().map(|s| c_string(s)).collect()
}

pub(crate) fn pointers(v: &[CString]) -> Vec<*const c_char> {
    v.iter().map(|s| s.as_ptr()).collect()
}

pub(crate) fn int(v: usize) -> GmxResult<c_int> {
    c_int::try_from(v).map_err(|_| api("too many entries"))
}

/// Calls `f` with a buffer, again with a larger one when the text did not fit.
pub(crate) fn text(f: impl Fn(*mut u8, c_int) -> c_int) -> GmxResult<String> {
    text_of(1 << 16, f)
}

/// [`text`] with the size of the first buffer, for calls that take long.
pub(crate) fn text_of(size: usize, f: impl Fn(*mut u8, c_int) -> c_int) -> GmxResult<String> {
    let mut buffer = vec![0u8; size];
    loop {
        let needed = usize::try_from(f(buffer.as_mut_ptr(), int(buffer.len())?))
            .map_err(|_| api("reading failed in GROMACS"))?;
        if needed <= buffer.len() {
            buffer.truncate(needed);
            return String::from_utf8(buffer).map_err(|_| api("text that is not UTF-8"));
        }
        buffer.resize(needed, 0);
    }
}

/// `init_index`.
///
/// # Safety
/// GROMACS ends the process on a malformed file: the file must have a header on its first
/// line with content and a `]` in every line with a `[`.
///
/// # Errors
/// `Api` when GROMACS threw.
pub unsafe fn index_read(path: &Path) -> GmxResult<String> {
    let _serial = serial();
    let path = c_path(path)?;
    // SAFETY: the buffer has the size passed; the caller vouches for the file.
    text(|out, cap| unsafe { sys::gmxo_index_read(path.as_ptr(), out, cap) })
}

/// `init_index` of one file, then `write_index` to another.
///
/// # Safety
/// As [`index_read`]; `to` must be writable.
///
/// # Errors
/// `Api` when GROMACS threw.
pub unsafe fn index_rewrite(from: &Path, to: &Path, copy_after: Option<i32>) -> GmxResult<()> {
    let _serial = serial();
    let (from, to) = (c_path(from)?, c_path(to)?);
    // SAFETY: two valid strings; the caller vouches for the files.
    let rc = unsafe {
        sys::gmxo_index_rewrite(
            from.as_ptr(),
            to.as_ptr(),
            c_int::from(copy_after.is_some()),
            copy_after.unwrap_or(0),
        )
    };
    if rc == 0 { Ok(()) } else { Err(api("write_index failed in GROMACS")) }
}

/// `find_group` for each name among the groups of a file: the index, or -1 for no group and
/// for several.
///
/// # Safety
/// As [`index_read`]; names must be shorter than 4096 bytes.
///
/// # Errors
/// `Api` when GROMACS threw.
pub unsafe fn find_group(path: &Path, names: &[&str]) -> GmxResult<Vec<i32>> {
    let _serial = serial();
    let (path, names) = (c_path(path)?, c_strings(names)?);
    let mut found = vec![0; names.len()];
    // SAFETY: as many names and results as passed; the caller vouches for the file.
    let rc = unsafe {
        sys::gmxo_find_group(
            path.as_ptr(),
            pointers(&names).as_ptr(),
            int(names.len())?,
            found.as_mut_ptr(),
        )
    };
    if rc == 0 { Ok(found) } else { Err(api("find_group failed in GROMACS")) }
}

/// `analyse` for the atoms of a run input file. `lib` has the file `residuetypes.dat`.
///
/// # Safety
/// GROMACS ends the process when one of the files is missing or malformed.
///
/// # Errors
/// `Api` when GROMACS threw.
pub unsafe fn default_groups(lib: &Path, tpr: &Path) -> GmxResult<String> {
    let _serial = serial();
    let (lib, tpr) = (c_path(lib)?, c_path(tpr)?);
    // SAFETY: the buffer has the size passed; the caller vouches for the files.
    text(|out, cap| unsafe { sys::gmxo_default_groups(lib.as_ptr(), tpr.as_ptr(), out, cap) })
}

/// `analyse` for atoms given by the residue of each, the names of the atoms and of the
/// residues.
///
/// # Safety
/// As [`default_groups`] for `lib`.
///
/// # Errors
/// `Api` for a residue out of range, or when GROMACS threw.
pub unsafe fn default_groups_of(
    lib: &Path,
    residue: &[i32],
    atom_names: &[&str],
    residue_names: &[&str],
) -> GmxResult<String> {
    let _serial = serial();
    let known = |&r: &i32| usize::try_from(r).is_ok_and(|r| r < residue_names.len());
    if residue.len() != atom_names.len() || !residue.iter().all(known) {
        return Err(api("inconsistent atoms"));
    }
    let lib = c_path(lib)?;
    let (atoms, residues) = (c_strings(atom_names)?, c_strings(residue_names)?);
    let (atom_pointers, residue_pointers) = (pointers(&atoms), pointers(&residues));
    let (nr, nres) = (int(atoms.len())?, int(residues.len())?);
    // SAFETY: the arrays have the lengths passed and the residues are in range.
    text(|out, cap| unsafe {
        sys::gmxo_default_groups_of(
            lib.as_ptr(),
            nr,
            nres,
            residue.as_ptr(),
            atom_pointers.as_ptr(),
            residue_pointers.as_ptr(),
            out,
            cap,
        )
    })
}

/// Reads all frames of a G96 file with `read_g96_conf` and, with `rewrite`, writes them to
/// another file with `write_g96_conf`.
///
/// # Safety
/// GROMACS ends the process on a malformed file and reads stale memory for atom lines
/// shorter than 24 characters and incomplete time steps: the file must have none.
///
/// # Errors
/// `Api` when the file cannot be read or GROMACS threw.
pub unsafe fn g96_read(path: &Path, rewrite: Option<&Path>) -> GmxResult<String> {
    let _serial = serial();
    let bytes = std::fs::read(path).map_err(|_| api("cannot read the file"))?;
    let lines = int(bytes.iter().filter(|&&b| b == b'\n').count() + 1)?;
    let path = c_path(path)?;
    let rewrite = rewrite.map(c_path).transpose()?;
    let to = rewrite.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
    // SAFETY: the buffer has the size passed; no block has more atoms than the file lines.
    text(|out, cap| unsafe { sys::gmxo_g96_read(path.as_ptr(), to, lines, out, cap) })
}

/// `open_enx`, `readEnxNames` and `do_enx` until the end. With `rewrite` all frames are also
/// written to that file, with `nsum` replaced by the number given, if any.
///
/// The text has a line `single` or `double`, `name|unit` per term, and per frame `frame`
/// (time, step, steps, time step, number of steps in the sums), `e` per energy (with the sums
/// if there are any), `block` with the id and `sub` with the type and the values.
///
/// # Safety
/// The file must be an energy file that GROMACS can open: it exits on others. After the
/// header of the first frame it may end anywhere except inside the header of a frame, and
/// it must not have string subblocks, which GROMACS reads into the wrong memory.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws or a name is not UTF-8.
pub unsafe fn edr_read(
    path: &Path,
    rewrite: Option<&Path>,
    force_nsum: Option<u16>,
) -> GmxResult<String> {
    let path = c_path(path)?;
    let rewrite = rewrite.map(c_path).transpose()?;
    let rewrite = rewrite.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
    let nsum = force_nsum.map_or(-1, c_int::from);
    let _guard = serial();
    text(|out, cap| {
        // SAFETY: the strings are NUL-terminated, `out` has `cap` bytes, and the caller
        // vouches for the file.
        unsafe { sys::gmxo_edr_read(path.as_ptr(), rewrite, nsum, out, cap) }
    })
}

/// `read_checkpoint_simulation_part_and_filenames` and, if the file is to be read as a whole,
/// `load_checkpoint`. With `rewrite` the content, without the data of the modular simulator,
/// is also written to that file by `write_checkpoint_data`.
///
/// The text has a line per item: its name upstream and its values.
///
/// # Safety
/// The file must be a checkpoint that GROMACS can read: it exits on others. Without
/// `header_only` it must be of version 6 or newer, and the Nosé-Hoover and thermostat
/// vectors must have the length that follows from the header. For `rewrite` the flags of the
/// expanded ensemble history must be a set that GROMACS writes.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws or a string is not UTF-8.
pub unsafe fn cpt_read(
    path: &Path,
    rewrite: Option<&Path>,
    header_only: bool,
) -> GmxResult<String> {
    let path = c_path(path)?;
    let rewrite = rewrite.map(c_path).transpose()?;
    let rewrite = rewrite.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
    let _guard = serial();
    text(|out, cap| {
        // SAFETY: the strings are NUL-terminated, `out` has `cap` bytes, and the caller
        // vouches for the file.
        unsafe { sys::gmxo_cpt_read(path.as_ptr(), rewrite, c_int::from(header_only), out, cap) }
    })
}

/// Options of `write_pdbfile_indexed`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct PdbOptions {
    /// Chain for all atoms; a space takes those of the residues.
    pub chain: c_int,
    /// Write every n-th atom; at least 1.
    pub every: c_int,
    /// PQR format if not 0.
    pub pqr: c_int,
    /// Standard compliant mode if not 0.
    pub standard: c_int,
    /// Write the connections if not 0; only for files that were read.
    pub conect: c_int,
}

/// An atom, in a residue of its own, for [`pdb_write`].
#[derive(Debug, Clone, Copy)]
#[repr(C)]
#[allow(missing_docs)]
pub struct PdbAtomIn {
    /// Ends with a NUL, as the next two.
    pub name: [u8; 16],
    pub resname: [u8; 16],
    pub elem: [u8; 4],
    pub hetatm: c_int,
    pub altloc: c_int,
    pub resnr: c_int,
    pub ic: c_int,
    pub chain: c_int,
    pub anisotropic: c_int,
    pub uij: [c_int; 6],
    pub occup: f32,
    pub bfac: f32,
    pub x: [f32; 3],
}

/// `read_pdbfile` until a call finds no atom. With `rewrite` every model is also written to
/// that file.
///
/// The text has per model `title`, `model` (number, 0 without one, and periodicity), `box`,
/// a line per atom, `residue` lines and `conect`.
///
/// # Safety
/// The file must be one that GROMACS reads without undefined behaviour: at most `max_atoms`
/// atoms per model, atom lines of 78 characters or more, complete unit cells.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws or a name is not UTF-8.
pub unsafe fn pdb_read(
    path: &Path,
    rewrite: Option<&Path>,
    options: &PdbOptions,
    max_atoms: usize,
) -> GmxResult<String> {
    if options.every < 1 {
        return Err(api("every n-th atom needs n > 0"));
    }
    let path = c_path(path)?;
    let rewrite = rewrite.map(c_path).transpose()?;
    let rewrite = rewrite.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
    let max_atoms = int(max_atoms)?;
    let _guard = serial();
    text(|out, cap| {
        // SAFETY: the strings are NUL-terminated, `out` has `cap` bytes, and the caller
        // vouches for the file.
        unsafe { sys::gmxo_pdb_read(path.as_ptr(), rewrite, options, max_atoms, out, cap) }
    })
}

/// `write_pdbfile_indexed` without connections. `pbc_type` is the number of the `PbcType`.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] for an empty title, names without a NUL, or if GROMACS throws.
pub fn pdb_write(
    path: &Path,
    title: &str,
    model: i32,
    pbc_type: u8,
    box_: &[[f32; 3]; 3],
    atoms: &[PdbAtomIn],
    options: &PdbOptions,
) -> GmxResult<()> {
    let ends = |a: &PdbAtomIn| a.name[15] == 0 && a.resname[15] == 0 && a.elem[3] == 0;
    if title.is_empty() || options.every < 1 || pbc_type > 4 || !atoms.iter().all(ends) {
        return Err(api("unusable input for a PDB file"));
    }
    let (path, title) = (c_path(path)?, c_string(title)?);
    let _guard = serial();
    // SAFETY: strings and names end with a NUL, `atoms` has the length given, the box nine
    // values, and both structs have the layout of the shim's.
    let rc = unsafe {
        sys::gmxo_pdb_write(
            path.as_ptr(),
            title.as_ptr(),
            model,
            c_int::from(pbc_type),
            box_.as_flattened().as_ptr(),
            int(atoms.len())?,
            atoms.as_ptr(),
            options,
        )
    };
    if rc == 0 { Ok(()) } else { Err(api("writing failed in GROMACS")) }
}

/// `gmx_conect_generate` for the system of a run input file, as the `conect` line of
/// [`pdb_read`].
///
/// # Safety
/// GROMACS must be able to read the file.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws.
pub unsafe fn pdb_connections(tpr: &Path) -> GmxResult<String> {
    let tpr = c_path(tpr)?;
    let _guard = serial();
    // SAFETY: the path is NUL-terminated and `out` has `cap` bytes.
    text(|out, cap| unsafe { sys::gmxo_pdb_connections(tpr.as_ptr(), out, cap) })
}
