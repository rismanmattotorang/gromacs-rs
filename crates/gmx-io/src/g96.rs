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
// Ported from: src/gromacs/fileio/g96io.cpp @ ee69e670

//! GROMOS-96 structure files and trajectories (`read_g96_conf`, `write_g96_conf`).
//!
//! Text in blocks from a keyword line to `END`: `TITLE`, `TIMESTEP`, `POSITION` or
//! `POSITIONRED`, `VELOCITY` or `VELOCITYRED`, `BOX`. The `RED` blocks have coordinates
//! only; the others begin with 24 characters for residue number and name, atom name and
//! atom number. Numbers have nine decimals. A trajectory has one title and many frames.
//!
//! Tolerance class **T0**: values read are the `float`s GROMACS reads, and text written
//! equals what GROMACS writes.
//!
//! # Differences from upstream
//!
//! * Everything upstream aborts on (`gmx_fatal`) is [`GmxError::InvalidInput`] here.
//! * An atom line shorter than 24 characters makes upstream read what an earlier, longer
//!   line left in the buffer, usually the coordinates of the atom before. It is an error
//!   here (F-44). A time step without two numbers leaves the time undefined upstream; it is
//!   an error too.
//! * The numbers of velocities and positions of a frame must be the same. Upstream refuses
//!   more velocities when the number of atoms was known before; with fewer it takes their
//!   number for the number of atoms, or leaves the rest of the velocities zero, depending on
//!   the caller. A velocity block after the last `BOX`, which upstream returns as a frame
//!   without positions, is an error too.
//! * Bytes that are not UTF-8 in the title and in names become U+FFFD, and the sign of a NaN
//!   is not written.
//! * Names longer than five characters are cut in `VELOCITY` blocks as in `POSITION` blocks.
//!   Upstream writes them in full there, which moves the velocities out of their columns
//!   (F-44).

use std::path::Path;

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

use crate::ctext::{self, fmt_f, scan_float, scan_int, scan_word, skip_space, strtol};
use crate::gro::GroAtom;

/// Buffer size of upstream's `fgets2` calls (`STRLEN`).
const LINE_BUFFER: usize = 4096;
/// Width of the columns before the coordinates.
const PREFIX: usize = 24;

/// One frame.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct G96Frame {
    /// Step and time (ps) of a `TIMESTEP` block.
    pub step_time: Option<(i64, f64)>,
    /// Residues and names of a `POSITION` block; `None` for a `POSITIONRED` block. Atoms
    /// next to each other with the same residue number are one residue, named by its
    /// first atom.
    pub atoms: Option<Vec<GroAtom>>,
    /// Positions (nm).
    pub x: Vec<RVec>,
    /// Velocities (nm/ps), one per position.
    pub v: Option<Vec<RVec>>,
    /// The box.
    pub box_: Option<Matrix3>,
}

fn invalid(msg: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(msg.into())
}

fn text_of(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// `sscanf("%15lf…")`: up to `N` numbers of at most 15 characters each, and their count.
fn numbers<const N: usize>(mut s: &[u8]) -> ([f64; N], usize) {
    let mut out = [0.0; N];
    for (k, v) in out.iter_mut().enumerate() {
        s = &s[skip_space(s)..];
        let Some((value, n)) = scan_float(&s[..s.len().min(15)]) else {
            return (out, k);
        };
        *v = value;
        s = &s[n..];
    }
    (out, N)
}

/// The columns before the coordinates, `sscanf("%5d%c%5s%c%5s%7d")`; `None` when one is
/// missing.
fn atom_columns(line: &[u8]) -> Option<GroAtom> {
    let int = |s: &[u8], width: usize| -> Option<(i32, usize)> {
        let start = skip_space(s);
        let end = s.len().min(start + width);
        scan_int(&s[start..end]).map(|(v, n)| (v, start + n))
    };
    let (resnr, n) = int(line, 5)?;
    let rest = line.get(n + 1..)?;
    let (resname, n) = scan_word(rest, 5)?;
    let rest = rest.get(n + 1..)?;
    let (name, n) = scan_word(rest, 5)?;
    int(&rest[n..], 7)?;
    Some(GroAtom { resnr, resname: text_of(resname), name: text_of(name) })
}

/// Reads frames one after another from a text.
#[derive(Debug, Clone)]
pub struct G96Reader<'a> {
    lines: Vec<&'a [u8]>,
    next: usize,
    /// The last line read: a frame can end with the keyword of the next one.
    line: &'a [u8],
    title: String,
}

impl<'a> G96Reader<'a> {
    /// A reader at the first frame of `text`: reads the title.
    ///
    /// # Errors
    /// `InvalidInput` when a line is too long or has a NUL.
    pub fn new(text: &'a [u8]) -> GmxResult<Self> {
        let lines = ctext::lines(text, LINE_BUFFER).collect::<Option<Vec<&[u8]>>>();
        let lines = lines.ok_or_else(|| {
            invalid(format!("a line has a NUL or more than {} characters", LINE_BUFFER - 2))
        })?;
        let mut r = Self { lines, next: 0, line: b"", title: String::new() };
        while r.advance() && r.line != b"TITLE" {}
        r.advance();
        r.title = text_of(r.line);
        while r.advance() && r.line != b"END" {}
        r.advance();
        Ok(r)
    }

    /// The first line of the title.
    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Takes the next line. At the end of the text the last one stays.
    fn advance(&mut self) -> bool {
        match self.lines.get(self.next) {
            Some(line) => {
                self.line = line;
                self.next += 1;
                true
            }
            None => false,
        }
    }

    /// The next line of a block that is no comment; `None` at its end.
    fn block_line(&mut self) -> Option<&'a [u8]> {
        while self.advance() {
            if self.line.starts_with(b"END") {
                return None;
            }
            if self.line.first() != Some(&b'#') {
                return Some(self.line);
            }
        }
        None
    }

    fn vectors(
        &mut self,
        prefix: usize,
        what: &str,
        mut atom: impl FnMut(&[u8]),
    ) -> GmxResult<Vec<RVec>> {
        let mut out: Vec<RVec> = Vec::new();
        while let Some(line) = self.block_line() {
            let (v, count) = numbers::<3>(line.get(prefix..).unwrap_or_default());
            if count != 3 {
                let n = out.len() + 1;
                return Err(invalid(format!("Did not find 3 {what} for atom {n}")));
            }
            atom(line);
            out.push(v.map(|v| v as f32));
        }
        Ok(out)
    }

    fn positions(&mut self, frame: &mut G96Frame, with_atoms: bool) -> GmxResult<()> {
        if !with_atoms {
            frame.x = self.vectors(0, "coordinates", |_| ())?;
            return Ok(());
        }
        let mut atoms: Vec<GroAtom> = Vec::new();
        frame.x = self.vectors(PREFIX, "coordinates", |line| {
            let last = atoms.last();
            let mut atom = atom_columns(line).unwrap_or_else(|| match last {
                Some(last) if last.resnr >= 0 => GroAtom { name: "???".to_owned(), ..last.clone() },
                _ => GroAtom { resnr: 1, resname: "???".to_owned(), name: "???".to_owned() },
            });
            if let Some(last) = last.filter(|last| last.resnr == atom.resnr) {
                atom.resname.clone_from(&last.resname);
            }
            atoms.push(atom);
        })?;
        frame.atoms = Some(atoms);
        Ok(())
    }

    fn time_step(&mut self) -> GmxResult<(i64, f64)> {
        let missing = || invalid("no step and time in a TIMESTEP block");
        let line = loop {
            if !self.advance() {
                return Err(missing());
            }
            if self.line.first() != Some(&b'#') {
                break self.line;
            }
        };
        let start = skip_space(line);
        let (step, n) = strtol(&line[start..line.len().min(start + 15)]);
        let (time, count) = numbers::<1>(&line[start + n..]);
        if n == 0 || count == 0 {
            return Err(missing());
        }
        Ok((step, time[0]))
    }

    fn read_box(&mut self) -> GmxResult<Matrix3> {
        let mut b = Matrix3::default();
        while let Some(line) = self.block_line() {
            let (v, count) = numbers::<9>(line);
            if count < 3 {
                return Err(invalid("Found a BOX line, but no box"));
            }
            let v = v.map(|v| v as f32);
            (b[0][0], b[1][1], b[2][2]) = (v[0], v[1], v[2]);
            if count == 9 {
                (b[0][1], b[0][2], b[1][0]) = (v[3], v[4], v[5]);
                (b[1][2], b[2][0], b[2][1]) = (v[6], v[7], v[8]);
            }
        }
        Ok(b)
    }

    /// The next frame. It ends after a `BOX` block, or before a second `TIMESTEP` or
    /// `POSITION` block. `Ok(None)` when no more positions follow.
    ///
    /// # Errors
    /// `InvalidInput` for a malformed block.
    pub fn read_frame(&mut self) -> GmxResult<Option<G96Frame>> {
        let mut frame = G96Frame::default();
        let mut have_x = false;
        loop {
            match self.line {
                b"TIMESTEP" => {
                    if frame.step_time.is_some() || have_x {
                        break;
                    }
                    frame.step_time = Some(self.time_step()?);
                }
                b"POSITION" | b"POSITIONRED" => {
                    if have_x {
                        break;
                    }
                    let with_atoms = self.line == b"POSITION";
                    self.positions(&mut frame, with_atoms)?;
                    have_x = true;
                }
                b"BOX" => {
                    frame.box_ = Some(self.read_box()?);
                    break;
                }
                line if line.starts_with(b"VELOCITY") => {
                    let prefix = if line == b"VELOCITYRED" { 0 } else { PREFIX };
                    frame.v = Some(self.vectors(prefix, "velocities", |_| ())?);
                }
                _ => {}
            }
            if !self.advance() {
                break;
            }
        }
        if let Some(v) = &frame.v
            && v.len() != frame.x.len()
        {
            return Err(invalid(format!(
                "Found {} velocities, expected {}",
                v.len(),
                frame.x.len()
            )));
        }
        if frame.x.is_empty() {
            return Ok(None);
        }
        Ok(Some(frame))
    }
}

/// The title and the first frame of a text.
///
/// # Errors
/// `InvalidInput` when it is malformed or has no positions.
pub fn read_conf(text: &[u8]) -> GmxResult<(String, G96Frame)> {
    let mut reader = G96Reader::new(text)?;
    let frame = reader.read_frame()?.ok_or_else(|| invalid("a g96 file without positions"))?;
    Ok((reader.title, frame))
}

/// The first five bytes of a name, padded on the right.
fn name5(out: &mut String, name: &str) {
    let mut end = name.len().min(5);
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    out.push_str(&name[..end]);
    out.extend(std::iter::repeat_n(' ', 5 - end));
}

fn write_vectors(out: &mut String, keyword: &str, atoms: Option<&[GroAtom]>, v: &[RVec]) {
    out.push_str(keyword);
    out.push_str(if atoms.is_some() { "\n" } else { "RED\n" });
    for (i, v) in v.iter().enumerate() {
        if let Some(atom) = atoms.and_then(|a| a.get(i)) {
            out.push_str(&format!("{:5} ", atom.resnr % 100_000));
            name5(out, &atom.resname);
            out.push(' ');
            name5(out, &atom.name);
            out.push_str(&format!("{:7}", (i + 1) % 10_000_000));
        }
        for c in v {
            out.push_str(&fmt_f(f64::from(*c), 15, 9));
        }
        out.push('\n');
    }
    out.push_str("END\n");
}

/// Appends a title block and a frame (`write_g96_conf`).
///
/// # Errors
/// [`GmxError::InconsistentInput`] when the frame has different numbers of atoms,
/// positions and velocities.
pub fn write_conf(out: &mut String, title: &str, frame: &G96Frame) -> GmxResult<()> {
    let n = frame.x.len();
    if frame.atoms.as_ref().is_some_and(|a| a.len() != n)
        || frame.v.as_ref().is_some_and(|v| v.len() != n)
    {
        return Err(GmxError::InconsistentInput(
            "g96 frame with different numbers of atoms, positions and velocities".to_owned(),
        ));
    }
    out.push_str(&format!("TITLE\n{title}\nEND\n"));
    if let Some((step, time)) = frame.step_time {
        out.push_str(&format!("TIMESTEP\n{step:15}{}\nEND\n", fmt_f(time, 15, 6)));
    }
    let atoms = frame.atoms.as_deref();
    write_vectors(out, "POSITION", atoms, &frame.x);
    if let Some(v) = &frame.v {
        write_vectors(out, "VELOCITY", atoms, v);
    }
    if let Some(b) = &frame.box_ {
        let off_diagonal = [b[0][1], b[0][2], b[1][0], b[1][2], b[2][0], b[2][1]];
        out.push_str("BOX\n");
        let all = [b[0][0], b[1][1], b[2][2]].into_iter().chain(off_diagonal);
        let count = if off_diagonal.iter().any(|&c| c != 0.0) { 9 } else { 3 };
        for c in all.take(count) {
            out.push_str(&fmt_f(f64::from(c), 15, 9));
        }
        out.push_str("\nEND\n");
    }
    Ok(())
}

fn io_error(path: &Path, what: &str, e: &std::io::Error) -> GmxError {
    GmxError::FileIo(format!("could not {what} {}: {e}", path.display()))
}

/// Reads the title and the first frame of a file.
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be read, otherwise as [`read_conf`].
pub fn read_file(path: &Path) -> GmxResult<(String, G96Frame)> {
    read_conf(&std::fs::read(path).map_err(|e| io_error(path, "read", &e))?)
}

/// Writes a file with one frame, replacing an existing one.
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be written, otherwise as [`write_conf`].
pub fn write_file(path: &Path, title: &str, frame: &G96Frame) -> GmxResult<()> {
    let mut out = String::new();
    write_conf(&mut out, title, frame)?;
    std::fs::write(path, out).map_err(|e| io_error(path, "write", &e))
}
