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
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/fileio/enxio.cpp @ ee69e670
// Ported from: src/gromacs/fileio/enxio.h @ ee69e670
// Ported from: src/gromacs/trajectory/energyframe.h @ ee69e670

//! EDR energy files: named energy terms per frame, their sums, and blocks of extra data.
//!
//! A file is a list of names and units followed by frames. A frame holds time and step,
//! the number of steps the sums run over, one [`Energy`] per name, and [`Block`]s (free
//! energy data, restraints, AWH). Files are written in format version 5; versions 1 to 5
//! are read, in single and in double precision. Tolerance class **T0**: files written
//! equal those of `writeEnxNames` and `do_enx` byte for byte, and what is read is equal.
//!
//! # Differences from upstream
//!
//! * Upstream aborts, or warns if `GMX_ENX_NO_FATAL` is set, when a frame does not start
//!   with the magic number; here that is an error. A file that ends inside a frame ends
//!   there, as upstream; [`EdrReader::is_incomplete`] tells instead of a warning.
//! * A mixed-precision GROMACS converts a double-precision file to `float` while reading.
//!   Here the values are kept; `e as f32` gives what such a GROMACS returns.
//! * Upstream leaves the sums of an earlier frame in place when a frame has none
//!   (`nsum` 0); here they are 0.
//! * Blocks of files before version 4 hold reals in the precision of the file. Upstream
//!   reads them in the precision it was compiled for (finding F-60).
//! * A double-precision file whose first frame has a negative time is read; upstream takes
//!   it for a damaged file and ends (finding F-65).
//! * A signalling NaN in single precision becomes a quiet one.
//! * Blocks of strings are written and read as `do_enx` declares them; upstream handles
//!   the pointers instead of the strings (finding F-61). No part of GROMACS writes them.

use std::path::Path;

use gmx_core::{GmxError, GmxResult};

use crate::xdr::{XdrReader, XdrWriter};
use crate::xtc::io_error;

/// Version of the files written (`enx_version`).
pub const EDR_VERSION: i32 = 5;
const NAMES_MAGIC: i32 = -55555;
const FRAME_MAGIC: i32 = -7_777_777;
/// Starts a frame; files of version 1 have the time there.
const FIRST_REAL: f64 = -2e10;
/// Longest name or unit in bytes (`STRLEN`).
const MAX_STRING: usize = 4096;

/// What the known block ids mean (`enxOR` to `enxAWH`).
pub mod block_id {
    /// Time and ensemble averaged orientation restraints.
    pub const ORIENTATION_RESTRAINTS: i32 = 0;
    /// Instantaneous orientation restraints.
    pub const ORIENTATION_RESTRAINTS_INSTANT: i32 = 1;
    /// Order tensors of the orientation restraints.
    pub const ORIENTATION_TENSOR: i32 = 2;
    /// Distance restraints.
    pub const DISTANCE_RESTRAINTS: i32 = 3;
    /// Data about the free-energy blocks of the frame.
    pub const FREE_ENERGY: i32 = 4;
    /// Histogram for BAR.
    pub const DH_HISTOGRAM: i32 = 5;
    /// Energy differences for BAR.
    pub const DH_RAW: i32 = 6;
    /// Accelerated weight histogram.
    pub const AWH: i32 = 7;
}

/// Name and unit of an energy term (`gmx_enxnm_t`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EnergyName {
    /// Name, for example `Potential`.
    pub name: String,
    /// Unit, for example `kJ/mol`.
    pub unit: String,
}

/// One energy term of a frame (`t_energy`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Energy {
    /// The energy at the step of the frame.
    pub e: f64,
    /// Sum of the squared deviations from the average over [`EdrFrame::nsum`] steps.
    pub sum_sq_dev: f64,
    /// Sum of the energies over [`EdrFrame::nsum`] steps.
    pub esum: f64,
}

/// Values of one type in a [`Block`] (`t_enxsubblock`).
#[derive(Debug, Clone, PartialEq)]
pub enum SubBlock {
    /// 32-bit integers.
    Int(Vec<i32>),
    /// Single precision.
    Float(Vec<f32>),
    /// Double precision.
    Double(Vec<f64>),
    /// 64-bit integers.
    Int64(Vec<i64>),
    /// Bytes.
    Char(Vec<u8>),
    /// Strings.
    String(Vec<String>),
}

impl SubBlock {
    /// Number of the type in the file (`XdrDataType`).
    #[must_use]
    pub const fn type_number(&self) -> i32 {
        match self {
            Self::Int(_) => 0,
            Self::Float(_) => 1,
            Self::Double(_) => 2,
            Self::Int64(_) => 3,
            Self::Char(_) => 4,
            Self::String(_) => 5,
        }
    }

    /// Number of values.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Int(v) => v.len(),
            Self::Float(v) => v.len(),
            Self::Double(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::Char(v) => v.len(),
            Self::String(v) => v.len(),
        }
    }

    /// True if there are no values.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Extra data of a frame (`t_enxblock`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Block {
    /// What the block holds, see [`block_id`]. Files can have ids not known here.
    pub id: i32,
    /// The data.
    pub sub: Vec<SubBlock>,
}

/// One frame (`t_enxframe`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EdrFrame {
    /// Time in ps.
    pub t: f64,
    /// MD step.
    pub step: i64,
    /// Number of steps since the previous frame.
    pub nsteps: i64,
    /// Time step in ps; 0 in files before version 5.
    pub dt: f64,
    /// Number of steps in the sums; 0 when the frame has no sums. A frame written with 1
    /// is stored without sums and read back with 0.
    pub nsum: i32,
    /// The energies, in the order of the names. A frame can have none.
    pub energies: Vec<Energy>,
    /// Extra data.
    pub blocks: Vec<Block>,
}

impl EdrFrame {
    /// The first block with this id at index `from` or later
    /// (`find_block_id_enxframe`), with its index.
    #[must_use]
    pub fn find_block(&self, id: i32, from: usize) -> Option<(usize, &Block)> {
        self.blocks.iter().enumerate().skip(from).find(|(_, b)| b.id == id)
    }

    /// The energy called `name` (`find_energy`). If a name occurs twice, the first counts.
    ///
    /// # Errors
    /// [`GmxError::InconsistentInput`] if there is none.
    pub fn energy(&self, names: &[EnergyName], name: &str) -> GmxResult<Energy> {
        let i = names.iter().position(|n| n.name == name);
        i.and_then(|i| self.energies.get(i)).copied().ok_or_else(|| {
            GmxError::InconsistentInput(format!(
                "Could not find energy term named '{name}'. Either the energy file is from a \
                 different run or this state variable is not stored in the energy file."
            ))
        })
    }
}

fn invalid(msg: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(msg.into())
}

fn count(n: usize, what: &str) -> GmxResult<i32> {
    i32::try_from(n).map_err(|_| GmxError::Range(format!("too many {what} for an energy file")))
}

// ---------------------------------------------------------------------------
// Writing

/// The bytes that upstream sees: up to the first NUL.
fn c_str(s: &str) -> &[u8] {
    s.as_bytes().split(|&b| b == 0).next().unwrap_or_default()
}

/// Append the names and units (`writeEnxNames`), which start a file.
///
/// # Errors
/// [`GmxError::Range`] for a name or unit longer than 4096 bytes. Nothing is appended on
/// error.
pub fn write_names(w: &mut XdrWriter, names: &[EnergyName]) -> GmxResult<()> {
    let nre = count(names.len(), "energy terms")?;
    if names.iter().any(|n| c_str(&n.name).len().max(c_str(&n.unit).len()) > MAX_STRING) {
        return Err(GmxError::Range("the name of an energy term is too long".to_owned()));
    }
    w.write_i32(NAMES_MAGIC);
    w.write_i32(EDR_VERSION);
    w.write_i32(nre);
    for n in names {
        w.write_string(c_str(&n.name))?;
        w.write_string(c_str(&n.unit))?;
    }
    Ok(())
}

fn write_real(w: &mut XdrWriter, v: f64, double: bool) {
    if double {
        w.write_f64(v);
    } else {
        w.write_f32(v as f32);
    }
}

/// Append a frame (`do_enx` of a file opened for writing). `double` chooses the precision
/// of the energies, which must be the same for all frames of a file; a mixed-precision
/// GROMACS writes single precision.
///
/// # Errors
/// [`GmxError::Range`] if a count does not fit 32 bits. Nothing is appended on error.
pub fn write_frame(w: &mut XdrWriter, frame: &EdrFrame, double: bool) -> GmxResult<()> {
    let start = w.len();
    write_frame_inner(w, frame, double).inspect_err(|_| w.truncate(start))
}

fn write_frame_inner(w: &mut XdrWriter, frame: &EdrFrame, double: bool) -> GmxResult<()> {
    let real = if double { 8 } else { 4 };
    let e_size = count(frame.energies.len().saturating_mul(4 * real), "energies")?;

    write_real(w, FIRST_REAL, double);
    w.write_i32(FRAME_MAGIC);
    w.write_i32(EDR_VERSION);
    w.write_f64(frame.t);
    w.write_i64(frame.step);
    // Sums of length 1 are not stored, they add no information.
    w.write_i32(if frame.nsum == 1 { 0 } else { frame.nsum });
    w.write_i64(frame.nsteps);
    w.write_f64(frame.dt);
    w.write_i32(count(frame.energies.len(), "energies")?);
    w.write_i32(0); // reserved
    w.write_i32(count(frame.blocks.len(), "blocks")?);
    for block in &frame.blocks {
        w.write_i32(block.id);
        w.write_i32(count(block.sub.len(), "subblocks")?);
        for sub in &block.sub {
            w.write_i32(sub.type_number());
            w.write_i32(count(sub.len(), "values in a block")?);
        }
    }
    w.write_i32(e_size);
    w.write_i32(0); // reserved
    w.write_i32(0); // reserved

    for energy in &frame.energies {
        write_real(w, energy.e, double);
        if frame.nsum > 1 {
            write_real(w, energy.sum_sq_dev, double);
            write_real(w, energy.esum, double);
        }
    }
    for sub in frame.blocks.iter().flat_map(|b| &b.sub) {
        match sub {
            SubBlock::Int(v) => v.iter().for_each(|&x| w.write_i32(x)),
            SubBlock::Float(v) => w.write_f32_slice(v),
            SubBlock::Double(v) => v.iter().for_each(|&x| w.write_f64(x)),
            SubBlock::Int64(v) => v.iter().for_each(|&x| w.write_i64(x)),
            SubBlock::Char(v) => v.iter().for_each(|&x| w.write_u32(u32::from(x))),
            SubBlock::String(v) => {
                for s in v {
                    let bytes = c_str(s);
                    w.write_i32(count(bytes.len().saturating_add(1), "bytes in a string")?);
                    w.write_string(bytes)?;
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Reading

/// The header of a frame, with type number and length of each subblock.
struct Header {
    version: i32,
    t: f64,
    step: i64,
    nsteps: i64,
    dt: f64,
    nsum: i32,
    nre: i32,
    blocks: Vec<(i32, Vec<(i32, i32)>)>,
    e_size: i32,
}

/// What `do_eheader` can find.
enum HeaderRead {
    /// No more frames.
    End,
    /// The data ends inside the header.
    Truncated,
    /// The header makes no sense in this precision.
    WrongPrecision,
    Header(Header),
}

/// Reading fails only at the end of the data.
struct EndOfData;

impl From<GmxError> for EndOfData {
    fn from(_: GmxError) -> Self {
        Self
    }
}

fn read_real(r: &mut XdrReader<'_>, double: bool) -> GmxResult<f64> {
    if double { r.read_f64() } else { r.read_f32().map(f64::from) }
}

/// `do_eheader`. `nre_test` is the number of names when the precision is being tried.
fn read_header(
    r: &mut XdrReader<'_>,
    double: bool,
    nre_test: Option<i32>,
) -> GmxResult<HeaderRead> {
    // Upstream compares in `real`, which makes no difference: both numbers are far apart.
    let Ok(first) = read_real(r, double) else {
        return Ok(HeaderRead::End);
    };
    read_header_after(r, double, nre_test, first).unwrap_or(Ok(HeaderRead::Truncated))
}

fn read_header_after(
    r: &mut XdrReader<'_>,
    double: bool,
    nre_test: Option<i32>,
    first: f64,
) -> Result<GmxResult<HeaderRead>, EndOfData> {
    let mut h = Header {
        version: 1,
        t: first,
        step: 0,
        nsteps: 0,
        dt: 0.0,
        nsum: 0,
        nre: 0,
        blocks: Vec::new(),
        e_size: 0,
    };
    if first > -1e10 {
        h.step = i64::from(r.read_i32()?);
    } else {
        if r.read_i32()? != FRAME_MAGIC {
            return Ok(Err(invalid(
                "Energy header magic number mismatch, this is not a GROMACS edr file",
            )));
        }
        h.version = r.read_i32()?;
        if h.version > EDR_VERSION {
            return Ok(Err(newer(h.version)));
        }
        h.t = r.read_f64()?;
        h.step = r.read_i64()?;
        h.nsum = r.read_i32()?;
        h.nsteps = if h.version >= 3 { r.read_i64()? } else { i64::from(h.nsum.max(1)) };
        h.dt = if h.version >= 5 { r.read_f64()? } else { 0.0 };
    }
    h.nre = r.read_i32()?;
    let mut ndisre = r.read_i32()?;
    if h.version >= 4 {
        ndisre = 0; // reserved
    }
    let mut nblock = r.read_i32()?;
    if nblock < 0 {
        // Upstream gives up here even while it tries the precision, so that it cannot open
        // a double-precision file that starts at a negative time.
        let wrong = nre_test.is_some_and(|n| (h.nre > 0 && h.nre != n) || h.nre < 0);
        return Ok(Ok(if wrong { HeaderRead::WrongPrecision } else { HeaderRead::Truncated }));
    }
    if ndisre != 0 {
        nblock = nblock.wrapping_add(1);
    }
    if let Some(n) = nre_test
        && ((h.nre > 0 && h.nre != n) || h.nre < 0 || ndisre < 0 || nblock < 0)
    {
        return Ok(Ok(HeaderRead::WrongPrecision));
    }
    if h.version == 1 && (h.t < 0.0 || h.t > 1e20 || h.step < 0) {
        return Ok(Err(invalid(
            "edr file with negative step number or unreasonable time (and without version number).",
        )));
    }

    let real_type = if double { 2 } else { 1 };
    if ndisre > 0 {
        // The instantaneous data and the time average.
        let sub = vec![(real_type, ndisre); 2];
        h.blocks.push((block_id::DISTANCE_RESTRAINTS, sub));
    }
    let first_block = i32::from(ndisre > 0);
    for b in first_block..nblock {
        if h.version < 4 {
            h.blocks.push((b - first_block, vec![(real_type, r.read_i32()?)]));
        } else {
            let id = r.read_i32()?;
            let mut sub = Vec::new();
            for _ in 0..r.read_i32()? {
                sub.push((r.read_i32()?, r.read_i32()?));
            }
            h.blocks.push((id, sub));
        }
    }
    h.e_size = r.read_i32()?;
    r.read_i32()?; // reserved
    r.read_i32()?; // reserved
    Ok(Ok(HeaderRead::Header(h)))
}

fn newer(version: i32) -> GmxError {
    invalid(format!("reading energy file version {version} with version {EDR_VERSION} program"))
}

fn read_name(r: &mut XdrReader<'_>) -> GmxResult<String> {
    let bytes = r.read_string(MAX_STRING)?;
    let bytes = bytes.split(|&b| b == 0).next().unwrap_or_default();
    Ok(String::from_utf8_lossy(bytes).into_owned())
}

/// `readEnxNames`: the names, and whether the file has format version 1.
fn read_names(r: &mut XdrReader<'_>) -> GmxResult<(Vec<EnergyName>, bool)> {
    let magic = r.read_i32()?;
    let old = magic > 0;
    let (version, nre) = if old {
        (1, magic)
    } else {
        if magic != NAMES_MAGIC {
            return Err(invalid(
                "Energy names magic number mismatch, this is not a GROMACS edr file",
            ));
        }
        let version = r.read_i32()?;
        if version > EDR_VERSION {
            return Err(newer(version));
        }
        (version, r.read_i32()?)
    };
    if nre < 0 {
        return Err(invalid("negative number of energy terms"));
    }
    let mut names = Vec::new();
    for _ in 0..nre {
        let name = read_name(r)?;
        let unit = if version >= 2 { read_name(r)? } else { "kJ/mol".to_owned() };
        names.push(EnergyName { name, unit });
    }
    Ok((names, old))
}

/// What is needed to turn the sums of a version 1 file, which run from the start of the
/// simulation, into sums between frames (`ener_old_t`).
#[derive(Debug, Clone, Default)]
struct OldSums {
    /// False if the names have a version number: nothing is converted then.
    convert: bool,
    /// Step of the first version 1 frame. Like the next, 32 bits wide upstream.
    first_step: Option<i32>,
    step_prev: i32,
    nsum_prev: i32,
    /// Sum and squared deviations of each term up to the previous frame.
    prev: Vec<(f64, f64)>,
}

impl OldSums {
    /// `convert_full_sums`. Returns false if the sums do not fit the steps.
    fn convert_sums(&mut self, frame: &mut EdrFrame) -> bool {
        if frame.nsum > 0 {
            let any_energy = frame.energies.iter().any(|e| e.e != 0.0);
            let any_sum = frame.energies.iter().any(|e| e.esum != 0.0);
            if any_energy && !any_sum {
                // Not all sums are there.
                frame.nsum = 0;
            }
        }
        let first_step = i64::from(self.first_step.unwrap_or(0));
        let nstep_all = frame.step.wrapping_sub(first_step).wrapping_add(1) as i32;
        let mut consistent = true;
        if frame.nsum > 1 && frame.nsum == nstep_all && self.nsum_prev > 0 {
            frame.nsum = frame.step.wrapping_sub(i64::from(self.step_prev)) as i32;
            let all = f64::from(nstep_all);
            let before = f64::from(nstep_all.wrapping_sub(frame.nsum));
            for (e, prev) in frame.energies.iter_mut().zip(&mut self.prev) {
                let (esum_all, dev_all) = (e.esum, e.sum_sq_dev);
                e.esum = esum_all - prev.0;
                let d = prev.0 / before - esum_all / all;
                e.sum_sq_dev = dev_all - prev.1 - d * d * before * all / f64::from(frame.nsum);
                *prev = (esum_all, dev_all);
            }
            self.nsum_prev = nstep_all;
        } else if frame.nsum > 0 {
            consistent = frame.nsum == nstep_all;
            self.nsum_prev = if consistent { nstep_all } else { 0 };
            for (e, prev) in frame.energies.iter().zip(&mut self.prev) {
                *prev = (e.esum, e.sum_sq_dev);
            }
        }
        self.step_prev = frame.step as i32;
        consistent
    }
}

/// Reads the frames of an energy file (`open_enx`, `do_enx`).
#[derive(Debug, Clone)]
pub struct EdrReader<'a> {
    r: XdrReader<'a>,
    names: Vec<EnergyName>,
    double: bool,
    old: OldSums,
    incomplete: bool,
    sums_consistent: bool,
}

impl<'a> EdrReader<'a> {
    /// Read the names and find the precision from the first frame.
    ///
    /// # Errors
    /// [`GmxError::FileIo`] if the names or the header of the first frame are cut short,
    /// [`GmxError::InvalidInput`] if this is not an energy file, is from a newer version,
    /// or its first frame has no energies (also when there is no frame).
    pub fn new(bytes: &'a [u8]) -> GmxResult<Self> {
        if bytes.is_empty() {
            return Err(invalid("the energy file is empty"));
        }
        let mut r = XdrReader::new(bytes);
        let (names, old) = read_names(&mut r)?;
        let nre = count(names.len(), "energy terms")?;
        let start = r.position();
        for double in [false, true] {
            r.seek(start)?;
            let real = if double { 8 } else { 4 };
            match read_header(&mut r, double, Some(nre))? {
                HeaderRead::Truncated => {
                    return Err(GmxError::FileIo(
                        "Cannot read energy file header. Corrupt file?".to_owned(),
                    ));
                }
                HeaderRead::Header(h)
                    if h.e_size != 0
                        && h.nre == nre
                        && i64::from(nre) * 4 * real == i64::from(h.e_size) =>
                {
                    r.seek(start)?;
                    let prev = vec![(0.0, 0.0); if old { names.len() } else { 0 }];
                    let old = OldSums { convert: old, prev, ..OldSums::default() };
                    return Ok(Self {
                        r,
                        names,
                        double,
                        old,
                        incomplete: false,
                        sums_consistent: true,
                    });
                }
                _ => {}
            }
        }
        Err(invalid("Energy file not recognized, maybe different CPU?"))
    }

    /// Names and units of the energies.
    #[must_use]
    pub fn names(&self) -> &[EnergyName] {
        &self.names
    }

    /// True if the energies are stored in double precision.
    #[must_use]
    pub const fn is_double(&self) -> bool {
        self.double
    }

    /// True once the end of the data was found inside a frame, as after a crash.
    /// [`Self::position`] is then the end of the last complete frame.
    #[must_use]
    pub const fn is_incomplete(&self) -> bool {
        self.incomplete
    }

    /// False once the sums of a version 1 file did not fit its steps; averages from sums
    /// are then not exact.
    #[must_use]
    pub const fn sums_are_consistent(&self) -> bool {
        self.sums_consistent
    }

    /// Offset of the next frame in bytes.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.r.position()
    }

    /// The next frame, or `None` at the end or at an incomplete frame.
    ///
    /// # Errors
    /// [`GmxError::InvalidInput`] for a frame with a wrong magic number, a newer version or
    /// an unknown type of data, and for a version 1 file with more energies than names.
    pub fn next_frame(&mut self) -> GmxResult<Option<EdrFrame>> {
        let start = self.r.position();
        let result = self.read_frame();
        if !matches!(result, Ok(Some(_))) {
            self.r.seek(start)?;
        }
        result
    }

    fn read_frame(&mut self) -> GmxResult<Option<EdrFrame>> {
        let mut h = match read_header(&mut self.r, self.double, None)? {
            HeaderRead::Header(h) => h,
            HeaderRead::End => return Ok(None),
            HeaderRead::Truncated | HeaderRead::WrongPrecision => {
                self.incomplete = true;
                return Ok(None);
            }
        };
        if h.version == 1 {
            let old = &mut self.old;
            let first = *old.first_step.get_or_insert_with(|| {
                old.step_prev = h.step as i32;
                old.nsum_prev = 0;
                h.step as i32
            });
            h.nsum = h.step.wrapping_sub(i64::from(first)).wrapping_add(1) as i32;
            h.nsteps = h.step.wrapping_sub(i64::from(old.step_prev));
        }
        let Ok(frame) = read_data(&mut self.r, &h, self.double) else {
            self.incomplete = true;
            return Ok(None);
        };
        let mut frame = frame?;
        if self.old.convert {
            if frame.energies.len() > self.old.prev.len() {
                return Err(invalid("energy frame with more energies than names"));
            }
            self.sums_consistent &= self.old.convert_sums(&mut frame);
        }
        Ok(Some(frame))
    }
}

/// The part of `do_enx` that follows the header.
fn read_data(
    r: &mut XdrReader<'_>,
    h: &Header,
    double: bool,
) -> Result<GmxResult<EdrFrame>, EndOfData> {
    let mut frame = EdrFrame {
        t: h.t,
        step: h.step,
        nsteps: h.nsteps,
        dt: h.dt,
        nsum: h.nsum,
        ..EdrFrame::default()
    };
    for _ in 0..h.nre {
        let mut energy = Energy { e: read_real(r, double)?, ..Energy::default() };
        if h.version == 1 || h.nsum > 0 {
            energy.sum_sq_dev = read_real(r, double)?;
            energy.esum = read_real(r, double)?;
            if h.version == 1 {
                read_real(r, double)?; // unused
            }
        }
        frame.energies.push(energy);
    }
    for (id, subs) in &h.blocks {
        let mut block = Block { id: *id, sub: Vec::new() };
        for &(kind, nr) in subs {
            block.sub.push(match kind {
                0 => SubBlock::Int(read_values(r, nr, XdrReader::read_i32)?),
                1 => SubBlock::Float(read_values(r, nr, XdrReader::read_f32)?),
                2 => SubBlock::Double(read_values(r, nr, XdrReader::read_f64)?),
                3 => SubBlock::Int64(read_values(r, nr, XdrReader::read_i64)?),
                4 => SubBlock::Char(read_values(r, nr, |r| r.read_u32().map(|v| v as u8))?),
                5 => SubBlock::String(read_values(r, nr, read_block_string)?),
                _ => {
                    return Ok(Err(invalid(
                        "Unknown block type: this file is corrupted or from the future",
                    )));
                }
            });
        }
        frame.blocks.push(block);
    }
    Ok(Ok(frame))
}

fn read_block_string(r: &mut XdrReader<'_>) -> GmxResult<String> {
    let len = usize::try_from(r.read_i32()?).unwrap_or(0);
    r.read_string(len).map(|b| String::from_utf8_lossy(b).into_owned())
}

/// `n` values, none if `n` is negative. Memory grows only with the data that is there.
fn read_values<'a, T>(
    r: &mut XdrReader<'a>,
    n: i32,
    read: impl Fn(&mut XdrReader<'a>) -> GmxResult<T>,
) -> GmxResult<Vec<T>> {
    (0..n).map(|_| read(r)).collect()
}

/// An energy file in memory.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EdrFile {
    /// Names and units of the energies.
    pub names: Vec<EnergyName>,
    /// The frames.
    pub frames: Vec<EdrFrame>,
    /// True if the energies are stored in double precision.
    pub double: bool,
}

impl EdrFile {
    /// All complete frames of the file in `bytes`.
    ///
    /// # Errors
    /// As [`EdrReader::new`] and [`EdrReader::next_frame`].
    pub fn from_bytes(bytes: &[u8]) -> GmxResult<Self> {
        let mut reader = EdrReader::new(bytes)?;
        let mut frames = Vec::new();
        while let Some(frame) = reader.next_frame()? {
            frames.push(frame);
        }
        Ok(Self { double: reader.double, names: reader.names, frames })
    }

    /// The bytes of the file, in format version 5.
    ///
    /// # Errors
    /// As [`write_names`] and [`write_frame`].
    pub fn to_bytes(&self) -> GmxResult<Vec<u8>> {
        let mut w = XdrWriter::new();
        write_names(&mut w, &self.names)?;
        for frame in &self.frames {
            write_frame(&mut w, frame, self.double)?;
        }
        Ok(w.into_bytes())
    }

    /// Read an `.edr` file.
    ///
    /// # Errors
    /// [`GmxError::FileIo`] if the file cannot be read, otherwise as [`Self::from_bytes`].
    pub fn read(path: &Path) -> GmxResult<Self> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| io_error(path, "read", &e))?)
    }

    /// Write an `.edr` file, replacing an existing one.
    ///
    /// # Errors
    /// [`GmxError::FileIo`] if the file cannot be written, otherwise as
    /// [`Self::to_bytes`].
    pub fn write(&self, path: &Path) -> GmxResult<()> {
        std::fs::write(path, self.to_bytes()?).map_err(|e| io_error(path, "write", &e))
    }
}
