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
// Ported from: src/gromacs/fileio/xtcio.cpp @ ee69e670

//! XTC trajectory frames (`write_xtc`, `read_first_xtc`, `read_next_xtc`).
//!
//! A frame is: magic number (1995 or 2023), atom count, step (`i32`), time (`f32`),
//! the box (nine `f32`) and the coordinate block of [`crate::xdr3d`]. Tolerance class
//! **T0**: files written here equal those of `write_xtc`, and frames read are bitwise
//! those of `read_next_xtc`.
//!
//! # Differences from upstream
//!
//! * Upstream aborts (`gmx_fatal`) on a wrong magic number or when a later frame has
//!   more atoms than the first; here both are errors.
//! * A frame with fewer atoms than the first is accepted, as upstream (which then
//!   leaves the tail of the caller's buffer as it was; here the frame is simply shorter).
//! * Frames are located by walking the headers ([`index_frames`]); the block length is
//!   in each header, so nothing is decompressed. Upstream finds frames for seeking by
//!   searching the byte stream for something that looks like a header
//!   (`xtc_get_next_frame_start`), which can be fooled by coordinate data and is not
//!   reproduced.
//! * The step is stored in 32 bits; a larger step wraps, as upstream (where the
//!   conversion is implementation-defined and wraps on every supported compiler).

use std::path::Path;

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

use crate::xdr::{XdrReader, XdrWriter, padding};
use crate::xdr3d::{
    MAX_UNCOMPRESSED_ATOMS, XtcMagic, read_compressed_coords, write_compressed_coords,
};

/// One trajectory frame.
#[derive(Debug, Clone, PartialEq)]
pub struct XtcFrame {
    /// Format generation of the frame.
    pub magic: XtcMagic,
    /// MD step.
    pub step: i32,
    /// Time in ps.
    pub time: f32,
    /// Box vectors in nm, one per row.
    pub box_: Matrix3,
    /// Coordinates in nm.
    pub x: Vec<RVec>,
    /// Precision of the stored coordinates (units per nm); `-1` if stored uncompressed.
    pub precision: f32,
}

/// Where a frame is in a file and what its header says ([`index_frames`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XtcFrameInfo {
    /// Byte offset of the frame.
    pub offset: usize,
    /// Length of the frame in bytes.
    pub len: usize,
    /// Format generation.
    pub magic: XtcMagic,
    /// Number of atoms.
    pub natoms: usize,
    /// MD step.
    pub step: i32,
    /// Time in ps.
    pub time: f32,
}

/// Bytes of the fixed part of a frame: magic, atom count, step, time and box.
const HEADER_BYTES: usize = 4 * 4 + 9 * 4;

/// Append a frame as `write_xtc` does: the 2023 format only for more than
/// 298,261,617 atoms.
///
/// # Errors
/// As [`write_compressed_coords`]. Nothing is appended on error.
pub fn write_frame(
    w: &mut XdrWriter,
    step: i64,
    time: f32,
    box_: &Matrix3,
    x: &[RVec],
    precision: f32,
) -> GmxResult<()> {
    write_frame_as(w, XtcMagic::for_atoms(x.len()), step, time, box_, x, precision)
}

/// Append a frame in a chosen format generation. GROMACS reads either for any size.
///
/// # Errors
/// As [`write_compressed_coords`]. Nothing is appended on error.
pub fn write_frame_as(
    w: &mut XdrWriter,
    magic: XtcMagic,
    step: i64,
    time: f32,
    box_: &Matrix3,
    x: &[RVec],
    precision: f32,
) -> GmxResult<()> {
    let start = w.len();
    let natoms = i32::try_from(x.len())
        .map_err(|_| GmxError::Api(format!("an XTC frame cannot hold {} atoms", x.len())))?;
    w.write_i32(magic.number());
    w.write_i32(natoms);
    // XTC stores the step as a signed 32-bit integer.
    w.write_i32(step as i32);
    w.write_f32(time);
    w.write_f32_slice(box_.as_flattened());
    write_compressed_coords(w, x, precision, magic).inspect_err(|_| w.truncate(start))
}

fn read_header(r: &mut XdrReader<'_>) -> GmxResult<(XtcMagic, usize, i32, f32)> {
    let number = r.read_i32()?;
    let magic = XtcMagic::from_number(number).ok_or_else(|| {
        GmxError::InvalidInput(format!(
            "Magic Number Error in XTC file (read {number}, should be 1995 or 2023)"
        ))
    })?;
    let natoms = r.read_i32()?;
    let natoms = usize::try_from(natoms).map_err(|_| {
        GmxError::InvalidInput(format!("XTC frame with a negative number of atoms ({natoms})"))
    })?;
    let step = r.read_i32()?;
    let time = r.read_f32()?;
    Ok((magic, natoms, step, time))
}

/// Read the frame at the position of `r`. `Ok(None)` at the end of the data.
///
/// With `max_natoms` (the atom count of the first frame, as `read_next_xtc` is given) a
/// frame of more atoms is an error.
///
/// # Errors
/// [`GmxError::FileIo`] for a truncated frame, [`GmxError::InvalidInput`] for a wrong
/// magic number or corrupted data, [`GmxError::InconsistentInput`] for an unexpected
/// atom count. The position of `r` is unchanged on error.
pub fn read_frame(r: &mut XdrReader<'_>, max_natoms: Option<usize>) -> GmxResult<Option<XtcFrame>> {
    if r.is_at_end() {
        return Ok(None);
    }
    let start = r.position();
    read_frame_inner(r, max_natoms).map(Some).inspect_err(|_| {
        let _ = r.seek(start);
    })
}

fn read_frame_inner(r: &mut XdrReader<'_>, max_natoms: Option<usize>) -> GmxResult<XtcFrame> {
    let (magic, natoms, step, time) = read_header(r)?;
    if let Some(max) = max_natoms
        && natoms > max
    {
        return Err(GmxError::InconsistentInput(format!(
            "Frame contains more atoms ({natoms}) than expected ({max})"
        )));
    }
    let mut box_ = [[0.0_f32; 3]; 3];
    r.read_f32_into(box_.as_flattened_mut())?;
    let (x, precision) = read_compressed_coords(r, Some(natoms), magic)?;
    Ok(XtcFrame { magic, step, time, box_, x, precision })
}

/// The header of the frame at the position of `r`, moving `r` past the frame without
/// decompressing it. `Ok(None)` at the end of the data.
///
/// # Errors
/// As [`read_frame`], except that damage inside the compressed data goes unnoticed.
pub fn skip_frame(r: &mut XdrReader<'_>) -> GmxResult<Option<XtcFrameInfo>> {
    if r.is_at_end() {
        return Ok(None);
    }
    let offset = r.position();
    skip_frame_inner(r, offset).map(Some).inspect_err(|_| {
        let _ = r.seek(offset);
    })
}

/// Bytes at the start of a frame that [`frame_info`] needs, if the frame is that long.
pub const FRAME_INFO_BYTES: usize = HEADER_BYTES + 4 + 4 + 6 * 4 + 4 + 8;

/// Header and length of the frame that starts with `head`, whose offset is 0. For files that
/// are too large to be read at once, or still being written.
///
/// # Errors
/// As [`skip_frame`]; `FileIo` if `head` is shorter than the frame and [`FRAME_INFO_BYTES`].
pub fn frame_info(head: &[u8]) -> GmxResult<XtcFrameInfo> {
    info_of_frame(&mut XdrReader::new(head), 0)
}

fn skip_frame_inner(r: &mut XdrReader<'_>, offset: usize) -> GmxResult<XtcFrameInfo> {
    let info = info_of_frame(r, offset)?;
    r.seek(offset + info.len)
        .map_err(|_| GmxError::FileIo("unexpected end of XTC frame".to_owned()))?;
    Ok(info)
}

fn info_of_frame(r: &mut XdrReader<'_>, offset: usize) -> GmxResult<XtcFrameInfo> {
    let (magic, natoms, step, time) = read_header(r)?;
    let short = || GmxError::FileIo("unexpected end of XTC frame".to_owned());
    // Box, then the atom count repeated at the start of the coordinate block.
    r.seek(offset + HEADER_BYTES).map_err(|_| short())?;
    let stored = r.read_i32()?;
    if usize::try_from(stored).ok() != Some(natoms) {
        return Err(GmxError::InvalidInput(format!(
            "XTC frame header states {natoms} atoms, its coordinate block {stored}"
        )));
    }
    let rest = if natoms <= MAX_UNCOMPRESSED_ATOMS {
        natoms * 12
    } else {
        // Precision, bounding box (6 ints) and size index.
        let fixed = 4 + 6 * 4 + 4;
        r.seek(r.position().checked_add(fixed).ok_or_else(short)?).map_err(|_| short())?;
        let len = match magic {
            XtcMagic::V2023 => usize::try_from(r.read_i64()?).ok(),
            XtcMagic::V1995 => usize::try_from(r.read_i32()?).ok(),
        }
        .ok_or_else(|| {
            GmxError::InvalidInput("negative length of compressed XTC data".to_owned())
        })?;
        len.checked_add(padding(len)).ok_or_else(short)?
    };
    let end = r.position().checked_add(rest).ok_or_else(short)?;
    Ok(XtcFrameInfo { offset, len: end - offset, magic, natoms, step, time })
}

/// The headers and positions of all frames in `bytes`.
///
/// # Errors
/// As [`skip_frame`].
pub fn index_frames(bytes: &[u8]) -> GmxResult<Vec<XtcFrameInfo>> {
    let mut r = XdrReader::new(bytes);
    let mut out = Vec::new();
    while let Some(info) = skip_frame(&mut r)? {
        out.push(info);
    }
    Ok(out)
}

/// All frames in `bytes`. No frame may have more atoms than the first.
///
/// # Errors
/// As [`read_frame`].
pub fn read_frames(bytes: &[u8]) -> GmxResult<Vec<XtcFrame>> {
    let mut r = XdrReader::new(bytes);
    let mut out: Vec<XtcFrame> = Vec::new();
    let mut natoms = None;
    while let Some(frame) = read_frame(&mut r, natoms)? {
        natoms = natoms.or(Some(frame.x.len()));
        out.push(frame);
    }
    Ok(out)
}

/// Index of the first frame whose time is at least `time` (`xdr_xtc_seek_time` finds
/// the same frame in a file with increasing times). `None` if there is none.
#[must_use]
pub fn first_frame_at_or_after(index: &[XtcFrameInfo], time: f32) -> Option<usize> {
    index.iter().position(|f| f.time >= time)
}

pub(crate) fn io_error(path: &Path, what: &str, e: &std::io::Error) -> GmxError {
    GmxError::FileIo(format!("cannot {what} {}: {e}", path.display()))
}

/// Read a whole `.xtc` file.
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be read, otherwise as [`read_frames`].
pub fn read_file(path: &Path) -> GmxResult<Vec<XtcFrame>> {
    let bytes = std::fs::read(path).map_err(|e| io_error(path, "read", &e))?;
    read_frames(&bytes)
}

/// Write `frames` to a new `.xtc` file (replacing an existing one), each in the format
/// generation it names.
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be written, otherwise as [`write_frame_as`];
/// no file is written if a frame cannot be encoded.
pub fn write_file(path: &Path, frames: &[XtcFrame]) -> GmxResult<()> {
    let mut w = XdrWriter::new();
    for f in frames {
        write_frame_as(&mut w, f.magic, i64::from(f.step), f.time, &f.box_, &f.x, f.precision)?;
    }
    std::fs::write(path, w.as_bytes()).map_err(|e| io_error(path, "write", &e))
}
