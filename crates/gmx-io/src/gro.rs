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
// Ported from: src/gromacs/fileio/groio.cpp @ ee69e670

//! GRO structure files (`gmx_gro_read_conf`, `write_conf_p`, `gro_next_x_or_v`).
//!
//! Fixed-format text: a title line, the number of atoms, one line per atom (residue
//! number and name, atom name and number in columns of five, then coordinates and
//! optionally velocities in columns whose width is taken from the first atom line), and
//! a box line. Several frames may follow each other.
//!
//! Tolerance class **T0**: values read are the `float`s GROMACS reads, and text written
//! equals what `write_conf_p` writes.
//!
//! # Differences from upstream
//!
//! * Everything upstream aborts on (`gmx_fatal`) is [`GmxError::InvalidInput`] here.
//! * A missing box line: upstream scans whatever is left in its line buffer (the last
//!   atom line). Here it is treated as a bad box line, with the same replacement: a
//!   box spanning the coordinates, and [`GroFrame::box_was_generated`] set.
//! * An empty title is written as `gromacs-rs`; upstream writes a random quotation.
//! * A coordinate column wider than 255 characters overflows a buffer upstream and is
//!   an error here.

use std::path::Path;

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

use crate::ctext::{self, fmt_f, scan_float, scan_int, scan_word, strtod, strtol};
use crate::xtc::io_error;

/// Buffer size of upstream's `fgets2` calls (`STRLEN`).
const LINE_BUFFER: usize = 4096;

/// The identity of one atom in a GRO file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroAtom {
    /// Residue number as written in the file (it wraps at 100000).
    pub resnr: i32,
    /// Residue name (at most five characters in the file).
    pub resname: String,
    /// Atom name, without surrounding spaces.
    pub name: String,
}

/// One frame of a GRO file.
#[derive(Debug, Clone, PartialEq)]
pub struct GroFrame {
    /// The title line.
    pub title: String,
    /// Atom identities.
    pub atoms: Vec<GroAtom>,
    /// Coordinates in nm.
    pub x: Vec<RVec>,
    /// Velocities in nm/ps; zero where the file has none.
    pub v: Vec<RVec>,
    /// True if at least one velocity was present in the file.
    pub has_velocities: bool,
    /// Box vectors in nm, one per row.
    pub box_: Matrix3,
    /// Number of decimals of the coordinates in the file (3 in files GROMACS writes).
    pub ndec: i32,
    /// True if the box line was missing or unreadable and the box was made from the
    /// extent of the coordinates.
    pub box_was_generated: bool,
}

impl GroFrame {
    /// Index of the residue of each atom, counted as upstream does while reading: a new
    /// residue starts whenever the residue number or name changes.
    #[must_use]
    pub fn residue_indices(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.atoms.len());
        let mut index = 0usize;
        for (i, a) in self.atoms.iter().enumerate() {
            if i > 0 {
                let prev = &self.atoms[i - 1];
                if prev.resnr != a.resnr || prev.resname != a.resname {
                    index += 1;
                }
            }
            out.push(index);
        }
        out
    }

    /// The time in ps given as `t=` in the title, as trajectory frames have it.
    #[must_use]
    pub fn time(&self) -> Option<f64> {
        let at = self.title.find("t=")?;
        scan_float(&self.title.as_bytes()[at + 2..]).map(|(v, _)| v)
    }

    /// The step given as `step=` in the title.
    #[must_use]
    pub fn step(&self) -> Option<i64> {
        let at = self.title.find("step=")?;
        match strtol(&self.title.as_bytes()[at + 5..]) {
            (_, 0) => None,
            (v, _) => Some(v),
        }
    }
}

fn invalid(msg: String) -> GmxError {
    GmxError::InvalidInput(msg)
}

fn text_of(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// `put_symtab`: the name without leading and trailing spaces.
fn trimmed(bytes: &[u8]) -> &[u8] {
    let start = bytes.iter().take_while(|b| **b == b' ').count();
    let end = bytes.len() - bytes[start..].iter().rev().take_while(|b| **b == b' ').count();
    &bytes[start..end]
}

/// The next `width` bytes at `*pos` (fewer at the end of the line).
fn field<'a>(line: &'a [u8], pos: &mut usize, width: usize) -> &'a [u8] {
    let start = (*pos).min(line.len());
    let end = start.saturating_add(width).min(line.len());
    *pos = end;
    &line[start..end]
}

/// Reads GRO frames one after another from a text.
#[derive(Debug, Clone)]
pub struct GroReader<'a> {
    lines: Vec<Option<&'a [u8]>>,
    next: usize,
}

impl<'a> GroReader<'a> {
    /// A reader at the start of `text`.
    #[must_use]
    pub fn new(text: &'a [u8]) -> Self {
        Self { lines: ctext::lines(text, LINE_BUFFER).collect(), next: 0 }
    }

    fn line(&mut self) -> GmxResult<Option<&'a [u8]>> {
        let Some(line) = self.lines.get(self.next).copied() else {
            return Ok(None);
        };
        let line = line.ok_or_else(|| {
            invalid(format!(
                "An input file contains a NUL or a line longer than {} characters",
                LINE_BUFFER - 2
            ))
        })?;
        self.next += 1;
        Ok(Some(line))
    }

    /// The next frame (`get_w_conf`). `Ok(None)` when no title and atom-count line are
    /// left.
    ///
    /// # Errors
    /// [`GmxError::InvalidInput`] for a malformed frame; the reader then stays at the
    /// start of that frame.
    pub fn read_frame(&mut self) -> GmxResult<Option<GroFrame>> {
        let start = self.next;
        self.read_frame_inner().inspect_err(|_| self.next = start)
    }

    fn read_frame_inner(&mut self) -> GmxResult<Option<GroFrame>> {
        let Some(title) = self.line()? else {
            return Ok(None);
        };
        let Some(count_line) = self.line()? else {
            return Ok(None);
        };
        let natoms = scan_int(count_line).map(|(n, _)| n).ok_or_else(|| {
            invalid("gro file does not have the number of atoms on the second line".to_owned())
        })?;
        // Upstream callers allocate from this count; a negative one aborts there.
        let natoms = usize::try_from(natoms)
            .map_err(|_| invalid(format!("gro file with a negative number of atoms ({natoms})")))?;
        if natoms > self.lines.len() {
            return Err(invalid(format!(
                "Unexpected end of file: {natoms} atoms announced, {} lines in the file",
                self.lines.len()
            )));
        }

        let mut atoms = Vec::with_capacity(natoms);
        let mut x = vec![[0.0_f32; 3]; natoms];
        let mut v = vec![[0.0_f32; 3]; natoms];
        let mut has_velocities = false;
        let mut ddist = 0usize;
        let mut resname: Vec<u8> = Vec::new();
        for i in 0..natoms {
            let line = self.line()?.ok_or_else(|| {
                invalid(format!("Unexpected end of file in gro file at line {}", i + 2))
            })?;
            if line.len() < 39 {
                return Err(invalid(format!(
                    "Invalid line in gro file for atom {}:\n{}",
                    i + 1,
                    text_of(line)
                )));
            }
            if i == 0 {
                // The precision follows from the distance between the decimal points.
                let no_point =
                    || invalid("A coordinate in the gro file does not contain a '.'".to_owned());
                let find =
                    |from: usize| line[from..].iter().position(|b| *b == b'.').map(|n| from + n);
                let p1 = find(0).ok_or_else(no_point)?;
                let p2 = find(p1 + 1).ok_or_else(no_point)?;
                let p3 = find(p2 + 1).ok_or_else(no_point)?;
                ddist = p2 - p1;
                if p3 - p2 != ddist {
                    return Err(invalid(
                        "The spacing of the decimal points in the gro file is not consistent for x, y and z"
                            .to_owned(),
                    ));
                }
                if ddist > 255 {
                    return Err(invalid("coordinate columns wider than 255 characters".to_owned()));
                }
            }
            let resnr = strtol(&line[..5]).0 as i32;
            // `sscanf(line + 5, "%5s")`: if nothing is found the previous name stays.
            if let Some((word, _)) = scan_word(&line[5..], 5) {
                resname.clear();
                resname.extend_from_slice(word);
            }
            atoms.push(GroAtom {
                resnr,
                resname: text_of(trimmed(&resname)),
                name: text_of(trimmed(&line[10..15])),
            });

            let mut pos = 20;
            for m in 0..3 {
                let buf = field(line, &mut pos, ddist);
                // Exactly one number in the column, or the file is malformed.
                let parsed = strtod(buf).filter(|(_, n)| strtod(&buf[*n..]).is_none());
                let (value, _) = parsed.ok_or_else(|| {
                    invalid(
                        "Something is wrong in the coordinate formatting of the gro file. Note that gro is fixed format (see the manual)"
                            .to_owned(),
                    )
                })?;
                x[i][m] = value as f32;
            }
            for m in 0..3 {
                let buf = field(line, &mut pos, ddist);
                if let Some((value, _)) = strtod(buf) {
                    v[i][m] = value as f32;
                    has_velocities = true;
                }
            }
        }

        let box_line = self.line()?;
        let mut box_ = [[0.0_f32; 3]; 3];
        let mut values = [0.0_f64; 9];
        let mut count = 0;
        if let Some(line) = box_line {
            let mut rest = line;
            while count < 9 {
                let Some((value, n)) = scan_float(rest) else { break };
                values[count] = value;
                count += 1;
                rest = &rest[n..];
            }
        }
        let box_was_generated = count < 3;
        if box_was_generated {
            // Bad box: a rectangular box spanning the coordinates.
            if let Some(first) = x.first() {
                let mut lo = *first;
                let mut hi = *first;
                for xi in &x[1..] {
                    for m in 0..3 {
                        lo[m] = lo[m].min(xi[m]);
                        hi[m] = hi[m].max(xi[m]);
                    }
                }
                for m in 0..3 {
                    box_[m][m] = hi[m] - lo[m];
                }
            }
        } else {
            if count < 9 {
                values[3..].fill(0.0);
            }
            box_[0][0] = values[0] as f32;
            box_[1][1] = values[1] as f32;
            box_[2][2] = values[2] as f32;
            box_[0][1] = values[3] as f32;
            box_[0][2] = values[4] as f32;
            box_[1][0] = values[5] as f32;
            box_[1][2] = values[6] as f32;
            box_[2][0] = values[7] as f32;
            box_[2][1] = values[8] as f32;
        }
        Ok(Some(GroFrame {
            title: text_of(title),
            atoms,
            x,
            v,
            has_velocities,
            box_,
            ndec: ddist as i32 - 5,
            box_was_generated,
        }))
    }
}

/// The first frame of a GRO text (`gmx_gro_read_conf`).
///
/// # Errors
/// [`GmxError::InvalidInput`] if the text is shorter than two lines or malformed.
pub fn read_conf(text: &[u8]) -> GmxResult<GroFrame> {
    GroReader::new(text)
        .read_frame()?
        .ok_or_else(|| invalid("gro file is shorter than two required lines".to_owned()))
}

/// All frames of a GRO text. Frames after the first must have the atom count of the
/// first, as `gro_next_x_or_v` requires.
///
/// # Errors
/// [`GmxError::InvalidInput`] for a malformed frame or a change of the atom count.
pub fn read_frames(text: &[u8]) -> GmxResult<Vec<GroFrame>> {
    let mut reader = GroReader::new(text);
    let mut out: Vec<GroFrame> = Vec::new();
    while let Some(frame) = reader.read_frame()? {
        if let Some(first) = out.first()
            && first.atoms.len() != frame.atoms.len()
        {
            return Err(invalid(format!(
                "Number of atoms in gro frame ({}) doesn't match the number in the previous frame ({})",
                frame.atoms.len(),
                first.atoms.len()
            )));
        }
        out.push(frame);
    }
    Ok(out)
}

/// `%-5.5s` and `%5.5s`: at most five bytes, padded to five.
fn name5(out: &mut String, name: &str, left: bool) {
    let mut end = name.len().min(5);
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    let cut = &name[..end];
    // C pads by bytes.
    let pad = 5 - cut.len();
    if left {
        out.push_str(cut);
        out.extend(std::iter::repeat_n(' ', pad));
    } else {
        out.extend(std::iter::repeat_n(' ', pad));
        out.push_str(cut);
    }
}

/// Append a frame as `write_conf_p` writes it: three decimals for coordinates, four
/// for velocities (written if `v` is given).
///
/// # Errors
/// [`GmxError::InconsistentInput`] if `atoms`, `x` and `v` differ in length.
pub fn write_conf(
    out: &mut String,
    title: &str,
    atoms: &[GroAtom],
    x: &[RVec],
    v: Option<&[RVec]>,
    box_: &Matrix3,
) -> GmxResult<()> {
    let all: Vec<usize> = (0..atoms.len()).collect();
    write_conf_of(out, title, atoms, &all, x, v, box_)
}

/// As [`write_conf`] for some atoms of a system, with their indices in it
/// (`write_hconf_indexed_p`).
///
/// # Errors
/// As there, also for `index`.
pub fn write_conf_of(
    out: &mut String,
    title: &str,
    atoms: &[GroAtom],
    index: &[usize],
    x: &[RVec],
    v: Option<&[RVec]>,
    box_: &Matrix3,
) -> GmxResult<()> {
    if atoms.len() != x.len() || atoms.len() != index.len() || v.is_some_and(|v| v.len() != x.len())
    {
        return Err(GmxError::InconsistentInput(
            "gro frame with different numbers of atoms, coordinates and velocities".to_owned(),
        ));
    }
    out.push_str(if title.is_empty() { "gromacs-rs" } else { title });
    out.push('\n');
    out.push_str(&format!("{:5}\n", atoms.len() as i32));
    for (i, (atom, xi)) in atoms.iter().zip(x).enumerate() {
        out.push_str(&format!("{:5}", atom.resnr % 100_000));
        name5(out, &atom.resname, true);
        name5(out, &atom.name, false);
        out.push_str(&format!("{:5}", ((index[i] + 1) % 100_000) as i32));
        for c in xi {
            out.push_str(&fmt_f(f64::from(*c), 8, 3));
        }
        if let Some(v) = v {
            for c in &v[i] {
                out.push_str(&fmt_f(f64::from(*c), 8, 4));
            }
        }
        out.push('\n');
    }
    let b = box_;
    let triclinic = [b[0][1], b[0][2], b[1][0], b[1][2], b[2][0], b[2][1]];
    out.push_str(&fmt_f(f64::from(b[0][0]), 10, 5));
    for c in [b[1][1], b[2][2]] {
        out.push(' ');
        out.push_str(&fmt_f(f64::from(c), 9, 5));
    }
    if triclinic.iter().any(|c| *c != 0.0) {
        for c in triclinic {
            out.push(' ');
            out.push_str(&fmt_f(f64::from(c), 9, 5));
        }
    }
    out.push('\n');
    Ok(())
}

/// Read the first frame of a `.gro` file.
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be read, otherwise as [`read_conf`].
pub fn read_file(path: &Path) -> GmxResult<GroFrame> {
    let bytes = std::fs::read(path).map_err(|e| io_error(path, "read", &e))?;
    read_conf(&bytes)
}

/// Write one frame to a new `.gro` file, replacing an existing one.
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be written, otherwise as [`write_conf`].
pub fn write_file(
    path: &Path,
    title: &str,
    atoms: &[GroAtom],
    x: &[RVec],
    v: Option<&[RVec]>,
    box_: &Matrix3,
) -> GmxResult<()> {
    let mut out = String::new();
    write_conf(&mut out, title, atoms, x, v, box_)?;
    std::fs::write(path, out).map_err(|e| io_error(path, "write", &e))
}
