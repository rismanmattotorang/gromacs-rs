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
// To help us fund GROMACS development, we humbly ask that you cite
// the research papers on the package. Check out https://www.gromacs.org.
//
// Ported from: src/gromacs/fileio/trrio.cpp @ ee69e670
// Ported from: src/gromacs/fileio/trrio.h @ ee69e670

//! TRR trajectory frames: full-precision coordinates, velocities and forces.
//!
//! A frame is a header (magic number 1993, the version string `GMX_trn_file`, thirteen
//! sizes, step, time, lambda) followed by the box and whichever of x, v and f are
//! present. Reals are `float` or `double`, decided per frame from the sizes in the
//! header. Tolerance class **T0**: frames written equal those of
//! `gmx_trr_write_frame`, and both precisions are read without loss.
//!
//! # Differences from upstream
//!
//! * Upstream aborts on a wrong magic number, on legacy blocks (input record,
//!   energies, topology, symbol table), and on a real size that is neither 4 nor 8;
//!   here these are errors.
//! * Upstream divides by the atom count to find the real size; a frame with vectors
//!   but zero atoms and no box divides by zero. Here that is an error.
//! * A mixed-precision GROMACS converts a double-precision file to `float` while
//!   reading. Here the file's precision is kept ([`TrrVecs`]); [`TrrVecs::to_f32`]
//!   gives what such a GROMACS returns.
//! * The step is stored in 32 bits and wraps, as upstream.

use std::path::Path;

use gmx_core::{DVec, GmxError, GmxResult, RVec};

use crate::xdr::{XdrReader, XdrWriter};
use crate::xtc::io_error;

/// Magic number that starts every TRR frame.
pub const TRR_MAGIC: i32 = 1993;
/// Version string in every frame header.
pub const TRR_VERSION: &[u8] = b"GMX_trn_file";
/// Atom counts must be below this (`sc_trrMaxAtomCount`, `UINT_MAX / 3`).
pub const TRR_MAX_ATOMS: usize = (u32::MAX / 3) as usize;

/// A set of vectors in the precision of the file.
#[derive(Debug, Clone, PartialEq)]
pub enum TrrVecs {
    /// Single precision (what a mixed-precision GROMACS writes).
    Single(Vec<RVec>),
    /// Double precision.
    Double(Vec<DVec>),
}

impl TrrVecs {
    /// Number of vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Single(v) => v.len(),
            Self::Double(v) => v.len(),
        }
    }

    /// True if there are no vectors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True for double precision.
    #[must_use]
    pub const fn is_double(&self) -> bool {
        matches!(self, Self::Double(_))
    }

    /// The vectors as `f32`, rounding doubles to nearest as a mixed-precision GROMACS
    /// does when it reads them.
    #[must_use]
    pub fn to_f32(&self) -> Vec<RVec> {
        match self {
            Self::Single(v) => v.clone(),
            Self::Double(v) => v.iter().map(|a| a.map(|c| c as f32)).collect(),
        }
    }

    /// The vectors as `f64` (exact).
    #[must_use]
    pub fn to_f64(&self) -> Vec<DVec> {
        match self {
            Self::Single(v) => v.iter().map(|a| a.map(f64::from)).collect(),
            Self::Double(v) => v.clone(),
        }
    }
}

/// One TRR frame.
#[derive(Debug, Clone, PartialEq)]
pub struct TrrFrame {
    /// True if the reals of the frame are doubles.
    pub double: bool,
    /// Number of atoms (also when no vectors are present).
    pub natoms: usize,
    /// MD step.
    pub step: i32,
    /// Time in ps (exact for either precision).
    pub time: f64,
    /// Free-energy coupling parameter.
    pub lambda: f64,
    /// Box vectors in nm, one per row.
    pub box_: Option<[[f64; 3]; 3]>,
    /// Coordinates in nm.
    pub x: Option<TrrVecs>,
    /// Velocities in nm/ps.
    pub v: Option<TrrVecs>,
    /// Forces in kJ/(mol nm).
    pub f: Option<TrrVecs>,
}

fn write_real(w: &mut XdrWriter, v: f64, double: bool) {
    if double {
        w.write_f64(v);
    } else {
        w.write_f32(v as f32);
    }
}

fn check_vecs(name: &str, v: Option<&TrrVecs>, natoms: usize, double: bool) -> GmxResult<()> {
    if let Some(v) = v {
        if v.len() != natoms {
            return Err(GmxError::InconsistentInput(format!(
                "TRR frame of {natoms} atoms with {} {name} vectors",
                v.len()
            )));
        }
        if v.is_double() != double {
            return Err(GmxError::InconsistentInput(format!(
                "TRR frame mixes precisions ({name})"
            )));
        }
    }
    Ok(())
}

/// Append a frame (`gmx_trr_write_frame`). The sizes in the header follow from which
/// parts are present and from `frame.double`.
///
/// # Errors
/// [`GmxError::Api`] for [`TRR_MAX_ATOMS`] atoms or more;
/// [`GmxError::InconsistentInput`] if a vector set has another length than `natoms` or
/// another precision than the frame. Nothing is appended on error.
pub fn write_frame(w: &mut XdrWriter, frame: &TrrFrame) -> GmxResult<()> {
    let natoms = frame.natoms;
    if natoms >= TRR_MAX_ATOMS {
        return Err(GmxError::Api("Can not write more than max_int/3 atoms to trr".to_owned()));
    }
    let double = frame.double;
    check_vecs("coordinate", frame.x.as_ref(), natoms, double)?;
    check_vecs("velocity", frame.v.as_ref(), natoms, double)?;
    check_vecs("force", frame.f.as_ref(), natoms, double)?;
    let real: u32 = if double { 8 } else { 4 };
    let vec_size = |present: bool| if present { natoms as u32 * 3 * real } else { 0 };

    w.write_i32(TRR_MAGIC);
    // `gmx_fio_do_string`: the length including the terminator, then an XDR string.
    w.write_i32(TRR_VERSION.len() as i32 + 1);
    w.write_u32(TRR_VERSION.len() as u32);
    w.write_opaque(TRR_VERSION);
    w.write_i32(0); // ir_size
    w.write_i32(0); // e_size
    w.write_i32(if frame.box_.is_some() { 9 * real as i32 } else { 0 });
    w.write_i32(0); // vir_size
    w.write_i32(0); // pres_size
    w.write_i32(0); // top_size
    w.write_i32(0); // sym_size
    w.write_u32(vec_size(frame.x.is_some()));
    w.write_u32(vec_size(frame.v.is_some()));
    w.write_u32(vec_size(frame.f.is_some()));
    w.write_i32(natoms as i32);
    w.write_i32(frame.step);
    w.write_i32(0); // nre
    write_real(w, frame.time, double);
    write_real(w, frame.lambda, double);
    if let Some(b) = &frame.box_ {
        for v in b.as_flattened() {
            write_real(w, *v, double);
        }
    }
    for vecs in [&frame.x, &frame.v, &frame.f].into_iter().flatten() {
        match vecs {
            TrrVecs::Single(v) => w.write_f32_slice(v.as_flattened()),
            TrrVecs::Double(v) => {
                for c in v.as_flattened() {
                    w.write_f64(*c);
                }
            }
        }
    }
    Ok(())
}

/// The header of a TRR frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrrHeader {
    /// True if the reals of the frame are doubles.
    pub double: bool,
    /// Number of atoms.
    pub natoms: usize,
    /// MD step.
    pub step: i32,
    /// Time in ps.
    pub time: f64,
    /// Lambda.
    pub lambda: f64,
    /// A box follows.
    pub has_box: bool,
    /// A virial follows (legacy; skipped).
    pub has_vir: bool,
    /// A pressure tensor follows (legacy; skipped).
    pub has_pres: bool,
    /// Coordinates follow.
    pub has_x: bool,
    /// Velocities follow.
    pub has_v: bool,
    /// Forces follow.
    pub has_f: bool,
}

impl TrrHeader {
    /// Bytes of frame data that follow the header.
    #[must_use]
    pub fn data_len(&self) -> Option<usize> {
        let real = if self.double { 8usize } else { 4 };
        let tensors =
            usize::from(self.has_box) + usize::from(self.has_vir) + usize::from(self.has_pres);
        let vecs = usize::from(self.has_x) + usize::from(self.has_v) + usize::from(self.has_f);
        self.natoms.checked_mul(3 * real * vecs)?.checked_add(tensors * 9 * real)
    }
}

fn invalid(msg: &str) -> GmxError {
    GmxError::InvalidInput(msg.to_owned())
}

fn read_real(r: &mut XdrReader<'_>, double: bool) -> GmxResult<f64> {
    if double { r.read_f64() } else { r.read_f32().map(f64::from) }
}

/// Read the header at the position of `r` (`gmx_trr_read_frame_header`). `Ok(None)` at
/// the end of the data.
///
/// # Errors
/// [`GmxError::FileIo`] for a truncated header, [`GmxError::InvalidInput`] for a wrong
/// magic number, legacy blocks, a negative atom count or an undeterminable precision.
/// The position of `r` is unchanged on error.
pub fn read_header(r: &mut XdrReader<'_>) -> GmxResult<Option<TrrHeader>> {
    if r.is_at_end() {
        return Ok(None);
    }
    let start = r.position();
    read_header_inner(r).map(Some).inspect_err(|_| {
        let _ = r.seek(start);
    })
}

fn read_header_inner(r: &mut XdrReader<'_>) -> GmxResult<TrrHeader> {
    if r.read_i32()? != TRR_MAGIC {
        return Err(invalid(
            "Failed to find GROMACS magic number in trr frame header, so this is not a trr file!",
        ));
    }
    let slen = usize::try_from(r.read_i32()?)
        .map_err(|_| invalid("negative version string length in trr frame header"))?;
    // The version string is not checked upstream either (it is printed once).
    r.read_string(slen)?;
    let ir_size = r.read_i32()?;
    let e_size = r.read_i32()?;
    let box_size = r.read_i32()?;
    let vir_size = r.read_i32()?;
    let pres_size = r.read_i32()?;
    let top_size = r.read_i32()?;
    let sym_size = r.read_i32()?;
    let x_size = r.read_u32()?;
    let v_size = r.read_u32()?;
    let f_size = r.read_u32()?;
    let natoms_i32 = r.read_i32()?;

    // nFloatSize.
    let natoms3 = (natoms_i32 as u32).wrapping_mul(3);
    let per_atom = |size: u32| -> GmxResult<u32> {
        size.checked_div(natoms3).ok_or_else(|| {
            invalid("trr frame with vectors but no atoms: cannot determine precision")
        })
    };
    let real_size = if box_size != 0 {
        (box_size / 9) as u32
    } else if x_size != 0 {
        per_atom(x_size)?
    } else if v_size != 0 {
        per_atom(v_size)?
    } else if f_size != 0 {
        per_atom(f_size)?
    } else {
        return Err(GmxError::FileIo("Can not determine precision of trr file".to_owned()));
    };
    let double = match real_size {
        4 => false,
        8 => true,
        n => return Err(invalid(&format!("Float size {n}. Maybe different CPU?"))),
    };
    let natoms = usize::try_from(natoms_i32)
        .map_err(|_| invalid("negative number of atoms in trr frame header"))?;

    let step = r.read_i32()?;
    let _nre = r.read_i32()?;
    let time = read_real(r, double)?;
    let lambda = read_real(r, double)?;
    for (size, what) in [
        (ir_size, "inputrec"),
        (e_size, "energies"),
        (top_size, "topology"),
        (sym_size, "symbol table"),
    ] {
        if size != 0 {
            return Err(invalid(&format!("{what} in trr file")));
        }
    }
    Ok(TrrHeader {
        double,
        natoms,
        step,
        time,
        lambda,
        has_box: box_size != 0,
        has_vir: vir_size != 0,
        has_pres: pres_size != 0,
        has_x: x_size != 0,
        has_v: v_size != 0,
        has_f: f_size != 0,
    })
}

fn read_tensor(r: &mut XdrReader<'_>, double: bool) -> GmxResult<[[f64; 3]; 3]> {
    let mut m = [[0.0_f64; 3]; 3];
    for v in m.as_flattened_mut() {
        *v = read_real(r, double)?;
    }
    Ok(m)
}

fn read_vecs(r: &mut XdrReader<'_>, natoms: usize, double: bool) -> GmxResult<TrrVecs> {
    let short = || GmxError::FileIo("unexpected end of trr frame".to_owned());
    let bytes = natoms.checked_mul(if double { 24 } else { 12 }).ok_or_else(short)?;
    if bytes > r.remaining() {
        return Err(short());
    }
    if double {
        let mut v = vec![[0.0_f64; 3]; natoms];
        for c in v.as_flattened_mut() {
            *c = r.read_f64()?;
        }
        Ok(TrrVecs::Double(v))
    } else {
        let mut v = vec![[0.0_f32; 3]; natoms];
        r.read_f32_into(v.as_flattened_mut())?;
        Ok(TrrVecs::Single(v))
    }
}

/// Read the frame at the position of `r` (`gmx_trr_read_frame`). `Ok(None)` at the end
/// of the data.
///
/// # Errors
/// As [`read_header`], and [`GmxError::FileIo`] for truncated data. The position of
/// `r` is unchanged on error.
pub fn read_frame(r: &mut XdrReader<'_>) -> GmxResult<Option<TrrFrame>> {
    let start = r.position();
    let Some(h) = read_header(r)? else {
        return Ok(None);
    };
    read_data(r, &h).map(Some).inspect_err(|_| {
        let _ = r.seek(start);
    })
}

fn read_data(r: &mut XdrReader<'_>, h: &TrrHeader) -> GmxResult<TrrFrame> {
    let box_ = if h.has_box { Some(read_tensor(r, h.double)?) } else { None };
    if h.has_vir {
        read_tensor(r, h.double)?;
    }
    if h.has_pres {
        read_tensor(r, h.double)?;
    }
    let mut part = |present: bool| -> GmxResult<Option<TrrVecs>> {
        if present { read_vecs(r, h.natoms, h.double).map(Some) } else { Ok(None) }
    };
    let x = part(h.has_x)?;
    let v = part(h.has_v)?;
    let f = part(h.has_f)?;
    Ok(TrrFrame {
        double: h.double,
        natoms: h.natoms,
        step: h.step,
        time: h.time,
        lambda: h.lambda,
        box_,
        x,
        v,
        f,
    })
}

/// All frames in `bytes`.
///
/// # Errors
/// As [`read_frame`].
pub fn read_frames(bytes: &[u8]) -> GmxResult<Vec<TrrFrame>> {
    let mut r = XdrReader::new(bytes);
    let mut out = Vec::new();
    while let Some(frame) = read_frame(&mut r)? {
        out.push(frame);
    }
    Ok(out)
}

/// The headers of all frames in `bytes` with their byte offsets, without reading the
/// vectors.
///
/// # Errors
/// As [`read_header`], and [`GmxError::FileIo`] if a frame is cut short.
pub fn index_frames(bytes: &[u8]) -> GmxResult<Vec<(usize, TrrHeader)>> {
    let mut r = XdrReader::new(bytes);
    let mut out = Vec::new();
    loop {
        let offset = r.position();
        let Some(h) = read_header(&mut r)? else {
            return Ok(out);
        };
        let short = || GmxError::FileIo("unexpected end of trr frame".to_owned());
        let end = h.data_len().and_then(|n| r.position().checked_add(n)).ok_or_else(short)?;
        r.seek(end).map_err(|_| short())?;
        out.push((offset, h));
    }
}

/// Read a whole `.trr` file.
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be read, otherwise as [`read_frames`].
pub fn read_file(path: &Path) -> GmxResult<Vec<TrrFrame>> {
    let bytes = std::fs::read(path).map_err(|e| io_error(path, "read", &e))?;
    read_frames(&bytes)
}

/// Write `frames` to a new `.trr` file, replacing an existing one.
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be written, otherwise as [`write_frame`].
pub fn write_file(path: &Path, frames: &[TrrFrame]) -> GmxResult<()> {
    let mut w = XdrWriter::new();
    for f in frames {
        write_frame(&mut w, f)?;
    }
    std::fs::write(path, w.as_bytes()).map_err(|e| io_error(path, "write", &e))
}
