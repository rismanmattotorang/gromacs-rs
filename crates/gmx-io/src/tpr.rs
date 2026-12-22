// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package.
//
// Copyright 1991- The GROMACS Authors
// and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
// Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
//
// GROMACS is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public License
// as published by the Free Software Foundation; either version 2.1
// of the License, or (at your option) any later version.
//
// GROMACS is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with GROMACS; if not, see
// https://www.gnu.org/licenses, or write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
//
// If you want to redistribute modifications to GROMACS, please
// consider that scientific software is very special. Version
// control is crucial - bugs must be traceable. We will be happy to
// consider code for inclusion in the official distribution, but
// derived work must not be called official GROMACS. Details are found
// in the README & COPYING files - if they are missing, get the
// official version at https://www.gromacs.org.
//
// Ported from: src/gromacs/fileio/tpxio.cpp @ ee69e670

//! Run input files (`.tpr`).
//!
//! A run input file holds a header, the box, the topology, coordinates and velocities,
//! and the simulation parameters. Files written since GROMACS 2020 (version 119) store
//! everything after the header as one block in a second encoding; both encodings are
//! read. Versions 58 (GROMACS 4.0) to 140 (the pinned GROMACS) are accepted, as upstream.
//!
//! Files are written in the current version only, as upstream does.
//!
//! # Deviations from upstream
//!
//! * Every `gmx_fatal`, assertion or out-of-bounds read on damaged input is an error.
//!   Counts are checked against the data that is left before anything is allocated.
//! * Files older than version 107 with pulling and older than version 105 with computational
//!   electrophysiology give [`GmxError::NotImplemented`] from [`read`];
//!   [`read_without_inputrec`] reads the rest of such files, since the simulation parameters
//!   come last.
//! * A file whose header says it has no topology is an error (upstream: fatal whenever
//!   the caller asks for the topology, as every reader of a whole file does).
//! * `GMX_MAXRESRENUM` is not read from the environment ([`Mtop::finalize`]).
//! * Strings that are not UTF-8 are converted with replacement characters.
//! * The notes upstream prints to `stderr` are not printed.

mod inputrec;
pub mod modules;
mod topology;
pub mod version;
mod write;

pub use inputrec::{
    ExpandedVals, FepVals, GroupOptions, InputRec, MtsLevel, NUM_FEP_COMPONENTS, SimTempVals,
};

pub use crate::kvt::{KvtObject, KvtValue};

use crate::serializer::{Decoder, Encoder};
use crate::xtc::io_error;
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_topology::{InteractionFunction, Mtop};
use std::path::Path;
use version::{
    GENERATION_ADD_SIZE_FIELD, TPX_GENERATION, TPX_INCOMPATIBLE_VERSION, TPX_TAG_RELEASE,
    TPX_VERSION, tpxv,
};

/// The header of a run input file (`TpxFileHeader`).
#[derive(Debug, Clone, PartialEq)]
pub struct TpxHeader {
    /// The version string, for example `VERSION 2027.0`.
    pub version_string: String,
    /// The file has simulation parameters.
    pub has_inputrec: bool,
    /// The file has a topology.
    pub has_topology: bool,
    /// The file has coordinates.
    pub has_x: bool,
    /// The file has velocities.
    pub has_v: bool,
    /// The file has forces.
    pub has_f: bool,
    /// The file has a box.
    pub has_box: bool,
    /// Number of atoms.
    pub natoms: i32,
    /// Number of temperature coupling groups.
    pub ngtc: i32,
    /// Free-energy state.
    pub fep_state: i32,
    /// Free-energy coupling parameter.
    pub lambda: f32,
    /// File version.
    pub file_version: i32,
    /// File generation.
    pub file_generation: i32,
    /// The tag of the code that wrote the file, `release` for released versions.
    pub file_tag: String,
    /// Reals are stored in double precision.
    pub is_double: bool,
    /// Size of the body in bytes; 0 in files older than version 119.
    pub body_size: i64,
}

/// The state stored in a run input file (the part of `t_state` that is in the file).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TprState {
    /// The box.
    pub box_: Matrix3,
    /// Relative box vectors, to preserve the box shape.
    pub box_rel: Matrix3,
    /// Box velocities.
    pub boxv: Matrix3,
    /// Coordinates (nm), if stored.
    pub x: Option<Vec<RVec>>,
    /// Velocities (nm/ps), if stored.
    pub v: Option<Vec<RVec>>,
}

/// The content of a run input file.
#[derive(Debug, Clone, PartialEq)]
pub struct Tpr {
    /// The header.
    pub header: TpxHeader,
    /// Box, coordinates and velocities.
    pub state: TprState,
    /// The topology, if stored.
    pub mtop: Option<Mtop>,
    /// The simulation parameters, if stored and asked for.
    pub ir: Option<InputRec>,
    /// Type of periodic boundary conditions (`PbcType`: 0 xyz, 1 none, 2 xy, 3 screw,
    /// -1 unset).
    pub pbc_type: i32,
    /// Molecules are periodic, that is, bonded over the periodic boundaries.
    pub periodic_mols: bool,
    /// Bytes left after the last item that was read: 0 when the whole file was read,
    /// the size of the simulation parameters when they were skipped.
    pub unread_bytes: usize,
}

fn bad(msg: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(msg.into())
}

/// `do_tpxheader`, reading. `top_only_ok` permits files newer than this code, of which
/// then only the topology can be read.
fn do_header(d: &mut Decoder<'_>, top_only_ok: bool) -> GmxResult<TpxHeader> {
    let version_string = d.string()?;
    if !version_string.starts_with("VERSION") {
        return Err(bad(
            "Can not read the run input file: it is not a run input file, or it is from a GROMACS version older than 2.0",
        ));
    }
    let precision = d.int()?;
    let is_double = precision == 8;
    if precision != 4 && !is_double {
        return Err(bad(format!(
            "Unknown precision in the run input file: real is {precision} bytes instead of 4 or 8"
        )));
    }
    d.set_double(is_double);
    let file_version = d.int()?;
    let mut file_tag = None;
    // Versions 77-79 had the tag before the generation.
    if (tpxv::PRE96_VERSION77..=tpxv::PRE96_VERSION79).contains(&file_version) {
        file_tag = Some(d.string()?);
    }
    let file_generation = d.int()?;
    if file_version >= tpxv::PRE96_VERSION81 {
        file_tag = Some(d.string()?);
    }
    // Versions before 77 have no tag: they are releases. Version 80 (used by two
    // development branches) reads none either and keeps an empty tag, which the check
    // below refuses, as upstream does.
    let file_tag = file_tag.unwrap_or_else(|| {
        if file_version < tpxv::PRE96_VERSION77 {
            TPX_TAG_RELEASE.to_owned()
        } else {
            String::new()
        }
    });
    if file_tag != TPX_TAG_RELEASE && file_version < TPX_VERSION {
        return Err(bad(format!(
            "tpx tag/version mismatch: reading tpx file version {file_version}, tag '{file_tag}' with program for tpx version {TPX_VERSION}, tag '{TPX_TAG_RELEASE}'"
        )));
    }
    if file_version <= TPX_INCOMPATIBLE_VERSION
        || (file_version > TPX_VERSION && !top_only_ok)
        || file_generation > TPX_GENERATION
    {
        return Err(bad(format!(
            "reading tpx file version {file_version} with version {TPX_VERSION} program"
        )));
    }
    let natoms = d.int()?;
    let ngtc = d.int()?;
    if file_version < tpxv::PRE96_VERSION62 {
        d.int()?;
        d.real()?;
    }
    let fep_state = if file_version >= tpxv::PRE96_VERSION79 { d.int()? } else { 0 };
    let lambda = d.real()?;
    let has_inputrec = d.bool()?;
    let has_topology = d.bool()?;
    let has_x = d.bool()?;
    let has_v = d.bool()?;
    let has_f = d.bool()?;
    let has_box = d.bool()?;
    let mut body_size = 0;
    if file_version >= tpxv::ADD_SIZE_FIELD && file_generation >= GENERATION_ADD_SIZE_FIELD {
        body_size = d.int64()?;
    }
    Ok(TpxHeader {
        version_string,
        has_inputrec,
        has_topology,
        has_x,
        has_v,
        has_f,
        has_box,
        natoms,
        ngtc,
        fep_state,
        lambda,
        file_version,
        file_generation,
        file_tag,
        is_double,
        body_size,
    })
}

/// Reads the header of a run input file (`readTpxHeader`).
///
/// # Errors
/// [`GmxError::FileIo`] if the data ends early; [`GmxError::InvalidInput`] if it is not a
/// run input file this code can read.
pub fn read_header(data: &[u8]) -> GmxResult<TpxHeader> {
    do_header(&mut Decoder::new(data, true, false), true)
}

fn matrix(d: &mut Decoder<'_>) -> GmxResult<Matrix3> {
    Ok([d.rvec()?, d.rvec()?, d.rvec()?])
}

/// `do_tpx_body`, reading.
fn do_body(d: &mut Decoder<'_>, header: &TpxHeader, want_ir: bool) -> GmxResult<Tpr> {
    let fv = header.file_version;
    let natoms = d.check_count(i64::from(header.natoms), 0, "atoms")?;
    let ngtc = d.check_count(i64::from(header.ngtc), 0, "temperature coupling groups")?;
    // do_tpx_state_first
    let mut state = TprState::default();
    if !header.has_box {
        return Err(bad("No box in input file"));
    }
    state.box_ = matrix(d)?;
    state.box_rel = matrix(d)?;
    state.boxv = matrix(d)?;
    if ngtc > 0 {
        // Thermostat variables of old files: read and dropped.
        if fv < tpxv::PRE96_VERSION69 {
            d.real_array(ngtc)?;
        }
        d.real_array(ngtc)?;
    }
    // do_tpx_mtop
    if !header.has_topology {
        // do_test: fatal upstream whenever the caller asks for the topology.
        return Err(bad("No mtop in input file"));
    }
    let mtop = Some(topology::do_mtop(d, fv)?);
    // do_tpx_state_second
    if header.has_x {
        state.x = Some(d.rvec_array(natoms)?);
    }
    if header.has_v {
        state.v = Some(d.rvec_array(natoms)?);
    }
    if header.has_f {
        d.rvec_array(natoms)?;
    }
    // do_tpx_ir
    let mut pbc_type = -1;
    let mut periodic_mols = false;
    let mut ir = None;
    if header.has_inputrec {
        pbc_type = d.int()?;
        periodic_mols = d.bool()?;
        if want_ir && fv <= TPX_VERSION {
            let mut rec = inputrec::do_inputrec(d, fv)?;
            rec.pbc_type = pbc_type;
            rec.periodic_mols = periodic_mols;
            reserialisation_effects(&mut rec);
            ir = Some(rec);
        }
    } else if want_ir {
        return Err(bad("No ir in input file"));
    }
    // do_tpx_finalize
    if let (Some(rec), Some(top)) = (&mut ir, &mtop) {
        const REFCOORD_SCALING_COM: i32 = 2;
        if fv < tpxv::REF_SCALE_MULTIPLE_COMS
            && ((top.ftype_count(InteractionFunction::PositionRestraints) == 0
                && top.ftype_count(InteractionFunction::FlatBottomedPositionRestraints) == 0)
                || rec.refcoord_scaling != REFCOORD_SCALING_COM)
        {
            rec.posres_com.clear();
            rec.posres_com_b.clear();
        }
    }
    Ok(Tpr {
        header: header.clone(),
        state,
        mtop,
        ir,
        pbc_type,
        periodic_mols,
        unread_bytes: d.remaining(),
    })
}

/// What `readTpxBody` does to the parameters after reading them: it writes the body
/// again in the current format to keep it for checkpoints, and the writing code changes
/// some values (docs/findings.md F-15). The result of reading upstream therefore has
/// them, and so has this one.
fn reserialisation_effects(ir: &mut InputRec) {
    // do_inputrec stores the version it is called with, here the current one. The
    // version of the file stays in the header.
    ir.tpx_file_version = TPX_VERSION;
    // Values of removed features are reset in the branches for the current version.
    ir.andersen_seed = 0;
    ir.use_twin_range = false;
    ir.adress = false;
    // do_fepvals derives the window of lambda states again, now also for files that are
    // too old to have stored `lambda_neighbors`.
    let f = &mut ir.fepvals;
    if f.lambda_neighbors >= 0 && f.init_fep_state >= 0 && f.init_lambda_without_states < 0.0 {
        f.lambda_start_n = f.init_fep_state.wrapping_sub(f.lambda_neighbors).max(0);
        f.lambda_stop_n = f.init_fep_state.wrapping_add(f.lambda_neighbors).wrapping_add(1);
        if f.lambda_stop_n >= f.n_lambda {
            f.lambda_stop_n = f.n_lambda;
        }
    } else {
        f.lambda_start_n = 0;
        f.lambda_stop_n = f.n_lambda;
    }
    // do_expandedvals resets the window.
    if ir.expanded {
        f.lambda_start_n = 0;
        f.lambda_stop_n = f.n_lambda;
    }
}

fn read_impl(data: &[u8], want_ir: bool) -> GmxResult<Tpr> {
    let mut d = Decoder::new(data, true, false);
    let header = do_header(&mut d, !want_ir)?;
    if header.file_version >= tpxv::ADD_SIZE_FIELD
        && header.file_generation >= GENERATION_ADD_SIZE_FIELD
    {
        let size = usize::try_from(header.body_size)
            .ok()
            .filter(|&s| s <= d.remaining())
            .ok_or_else(|| {
                bad(format!("the run input file announces a body of {} bytes", header.body_size))
            })?;
        let body = d.xdr_opaque(size)?;
        do_body(&mut Decoder::new(body, false, header.is_double), &header, want_ir)
    } else {
        do_body(&mut d, &header, want_ir)
    }
}

/// Reads a run input file from memory (`read_tpx_state`).
///
/// # Errors
/// [`GmxError::FileIo`] if the data ends early, [`GmxError::InvalidInput`] if it is
/// damaged or of a version that cannot be read, [`GmxError::NotImplemented`] if it uses a
/// module that is not read yet (see the module documentation).
pub fn read(data: &[u8]) -> GmxResult<Tpr> {
    read_impl(data, true)
}

/// Reads everything but the simulation parameters; `ir` of the result is `None`. This
/// also reads the topology of files that are newer than this code, as upstream does when
/// no parameters are asked for.
///
/// # Errors
/// As [`read`], without [`GmxError::NotImplemented`].
pub fn read_without_inputrec(data: &[u8]) -> GmxResult<Tpr> {
    read_impl(data, false)
}

/// Reads the run input file `path`.
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be read, and the errors of [`read`].
pub fn read_file(path: impl AsRef<Path>) -> GmxResult<Tpr> {
    let path = path.as_ref();
    read(&std::fs::read(path).map_err(|e| io_error(path, "read", &e))?)
}

/// Writes a run input file in the current version (`write_tpx_state`). Of the header, only
/// the number of atoms and coupling groups, λ and its state are used; `program` is the
/// version that the file names, for example `2027.0`.
///
/// # Errors
/// [`GmxError::InvalidInput`] if there is no topology or the lengths of lists do not fit
/// each other.
pub fn write(tpr: &Tpr, program: &str) -> GmxResult<Vec<u8>> {
    let mut body = Encoder::new(false);
    write::do_body(&mut body, tpr)?;
    let body = body.into_bytes();
    // do_tpxheader
    let mut e = Encoder::new(true);
    e.string(&format!("VERSION {program}"))?;
    e.ints(&[4, TPX_VERSION, TPX_GENERATION]);
    e.string(TPX_TAG_RELEASE)?;
    let h = &tpr.header;
    e.ints(&[h.natoms, h.ngtc, h.fep_state]);
    e.real(h.lambda);
    let state = &tpr.state;
    for has in [tpr.ir.is_some(), true, state.x.is_some(), state.v.is_some(), false, true] {
        e.bool(has);
    }
    e.int64(body.len() as i64);
    e.opaque(&body);
    Ok(e.into_bytes())
}

/// Writes the run input file `path`, see [`write()`].
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be written, and the errors of [`write()`].
pub fn write_file(path: impl AsRef<Path>, tpr: &Tpr, program: &str) -> GmxResult<()> {
    let path = path.as_ref();
    std::fs::write(path, write(tpr, program)?).map_err(|e| io_error(path, "write", &e))
}
