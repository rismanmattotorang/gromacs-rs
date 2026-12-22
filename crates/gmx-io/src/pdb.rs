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
// Ported from: src/gromacs/fileio/pdbio.cpp @ ee69e670
// Ported from: src/gromacs/fileio/include/gromacs/fileio/pdbio.h @ ee69e670

//! PDB structure files (`read_pdbfile`, `write_pdbfile_indexed`), and PQR output.
//!
//! A file holds one or more models: atoms from `ATOM` and `HETATM` records, anisotropic
//! displacements, a unit cell, a title and connections. Tolerance class **T0**: what is read
//! equals what GROMACS reads, and what is written equals its files byte for byte.
//!
//! # Behaviour taken over from upstream
//!
//! * A new residue starts when the number, the insertion code or the name changes, not when
//!   the chain identifier does.
//! * The element is read one column too far to the right (finding F-62), so `CL` becomes `L`.
//! * `CONECT` records and unit cells are split at white space, not at columns. Numbers that
//!   touch, as in `CONECT` records for atoms from 10000 on, are not read correctly (F-63).
//! * The first word behind `TITLE ` is lost if only one space precedes it.
//!
//! # Differences from upstream
//!
//! * Fields beyond the end of a short line are empty. Upstream reads what earlier, longer
//!   lines left in its buffer (F-64).
//! * A unit cell with a known space group and less than six readable numbers is an error;
//!   upstream uses variables without a value.
//! * Names and titles are [`String`]s: bytes that are not UTF-8 are replaced.
//! * A NaN is written as `nan`; upstream writes `-nan` for a negative one on Linux.
//! * An empty title is written as `gromacs-rs`; upstream writes a random quotation.
//! * Upstream ends the program when an `ATOM` record that does not start in the first column
//!   makes the number of atoms larger than it has counted; here such records are read.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use gmx_core::math::{cross, dot, norm2};
use gmx_core::pbc::{PbcType, guess_pbc_type};
use gmx_core::units::{DEG2RAD, RAD2DEG};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_topology::Mtop;
use gmx_topology::ifunc::category;

use crate::ctext::{self, fmt_f, is_space, scan_float, scan_int, scan_word, strtod, strtol};
use crate::xtc::io_error;

/// Buffer size of upstream's `fgets2` calls (`STRLEN`).
const LINE_BUFFER: usize = 4096;

/// The two records that hold atoms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AtomRecord {
    /// `ATOM`: standard residues.
    #[default]
    Atom,
    /// `HETATM`: all others.
    Hetatm,
}

impl AtomRecord {
    const fn name(self) -> &'static str {
        match self {
            Self::Atom => "ATOM  ",
            Self::Hetatm => "HETATM",
        }
    }
}

/// An atom of a PDB file (`t_atom`, `t_pdbinfo`). Single characters are bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct PdbAtom {
    /// Record type.
    pub record: AtomRecord,
    /// Number in the file. Not used for writing.
    pub serial: i32,
    /// Atom name without surrounding spaces.
    pub name: String,
    /// The four columns of the name without spaces at the end; in the PDB format the name
    /// of a two-letter element starts in the first of them.
    pub column_name: String,
    /// Alternate location; written as a space unless it is a letter or a digit.
    pub altloc: u8,
    /// Index in [`PdbModel::residues`].
    pub residue: usize,
    /// Element symbol, at most two characters; see the module about its columns.
    pub element: String,
    /// Occupancy.
    pub occupancy: f32,
    /// B-factor (Å²).
    pub b_factor: f32,
    /// Anisotropic displacements U11, U22, U33, U12, U13, U23 (10⁻⁴ Å²).
    pub anisotropic: Option<[i32; 6]>,
}

impl Default for PdbAtom {
    /// `gmx_pdbinfo_init_default`: a full occupancy, the rest empty.
    fn default() -> Self {
        Self {
            record: AtomRecord::Atom,
            serial: 0,
            name: String::new(),
            column_name: String::new(),
            altloc: b' ',
            residue: 0,
            element: String::new(),
            occupancy: 1.0,
            b_factor: 0.0,
            anisotropic: None,
        }
    }
}

/// A residue (`t_resinfo`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdbResidue {
    /// Name.
    pub name: String,
    /// Number.
    pub number: i32,
    /// Insertion code, a space if there is none.
    pub insertion_code: u8,
    /// Chain identifier.
    pub chain_id: u8,
    /// Number of `TER` records before the residue.
    pub chain_number: i32,
}

/// Pairs of connected atoms, counted from 0, in the order they were added
/// (`gmx_conect_t`).
#[derive(Debug, Clone, Default)]
pub struct Connections {
    pairs: Vec<(i32, i32)>,
    known: HashSet<(i32, i32)>,
}

impl PartialEq for Connections {
    fn eq(&self, other: &Self) -> bool {
        self.pairs == other.pairs
    }
}

impl Connections {
    /// Adds a pair unless it is there, in either order (`gmx_conect_add`).
    pub fn add(&mut self, i: i32, j: i32) {
        if self.known.insert((i.min(j), i.max(j))) {
            self.pairs.push((i, j));
        }
    }

    /// Whether the two atoms are connected (`gmx_conect_exist`).
    #[must_use]
    pub fn contains(&self, i: i32, j: i32) -> bool {
        self.known.contains(&(i.min(j), i.max(j)))
    }

    /// The pairs.
    #[must_use]
    pub fn pairs(&self) -> &[(i32, i32)] {
        &self.pairs
    }

    /// The chemical bonds of a system (`gmx_conect_generate`): bonds and constraints
    /// between two atoms. As upstream, water kept rigid by SETTLE has none.
    #[must_use]
    pub fn from_topology(mtop: &Mtop) -> Self {
        let mut out = Self::default();
        let mut first = 0i32;
        for block in &mtop.molblock {
            let molecule = usize::try_from(block.type_).ok().and_then(|t| mtop.moltype.get(t));
            let Some(molecule) = molecule else { continue };
            for _ in 0..block.nmol {
                for (f, list) in molecule.ilist.with_category(category::CHEMICAL_BOND) {
                    if f.info().num_atoms != 2 {
                        continue;
                    }
                    for (_, atoms) in list.entries(2) {
                        if let [i, j] = *atoms {
                            out.add(first.wrapping_add(i), first.wrapping_add(j));
                        }
                    }
                }
                first = first.wrapping_add(molecule.atoms.len() as i32);
            }
        }
        out
    }
}

/// One model of a PDB file.
#[derive(Debug, Clone, PartialEq)]
pub struct PdbModel {
    /// Title from `TITLE`, `HEADER` or `COMPND` records.
    pub title: String,
    /// Number from the `MODEL` record.
    pub model: Option<i32>,
    /// The atoms.
    pub atoms: Vec<PdbAtom>,
    /// The residues.
    pub residues: Vec<PdbResidue>,
    /// Coordinates in nm.
    pub x: Vec<RVec>,
    /// Periodicity: [`PbcType::No`] without a unit cell, [`PbcType::Unset`] if its space
    /// group is not one that GROMACS writes.
    pub pbc_type: PbcType,
    /// Box vectors in nm, one per row; zero if there is no usable unit cell.
    pub box_: Matrix3,
    /// Connections from `CONECT` records before the end of the model.
    pub connections: Connections,
}

impl Default for PdbModel {
    fn default() -> Self {
        Self {
            title: String::new(),
            model: None,
            atoms: Vec::new(),
            residues: Vec::new(),
            x: Vec::new(),
            pbc_type: PbcType::No,
            box_: [[0.0; 3]; 3],
            connections: Connections::default(),
        }
    }
}

fn invalid(msg: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(msg.into())
}

fn text_of(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// `rtrim`: without spaces and tabs at the end.
fn trim_end(s: &[u8]) -> &[u8] {
    let end = s.iter().rposition(|&b| b != b' ' && b != b'\t').map_or(0, |i| i + 1);
    &s[..end]
}

/// `trim`: without white space at the start and spaces and tabs at the end.
fn trim(s: &[u8]) -> &[u8] {
    trim_end(&s[ctext::skip_space(s)..])
}

fn find(s: &[u8], what: &[u8]) -> Option<usize> {
    s.windows(what.len()).position(|w| w == what)
}

/// Columns `from` to `to` (exclusive, counted from 0), as far as the line has them.
fn columns(line: &[u8], from: usize, to: usize) -> &[u8] {
    &line[from.min(line.len())..to.min(line.len())]
}

/// `strtod`, with 0 for what is no number.
fn number(s: &[u8]) -> f64 {
    strtod(s).map_or(0.0, |(v, _)| v)
}

// ---------------------------------------------------------------------------
// Reading

/// Reads the models of a PDB file one after another.
#[derive(Debug, Clone)]
pub struct PdbReader<'a> {
    lines: Vec<Option<&'a [u8]>>,
    next: usize,
}

impl<'a> PdbReader<'a> {
    /// A reader at the start of `text`.
    #[must_use]
    pub fn new(text: &'a [u8]) -> Self {
        Self { lines: ctext::lines(text, LINE_BUFFER).collect(), next: 0 }
    }

    /// The next model: everything up to `ENDMDL` or the end of the file (`read_pdbfile`).
    /// `Ok(None)` at the end of the file, also when lines without atoms are left.
    ///
    /// # Errors
    /// [`GmxError::InvalidInput`] for a line that is too long or has a NUL character, and
    /// for an unreadable unit cell.
    pub fn read_model(&mut self) -> GmxResult<Option<PdbModel>> {
        let (m, complete) = self.read()?;
        Ok((complete || !m.atoms.is_empty()).then_some(m))
    }

    /// `read_pdbfile`. Also returns whether there was an `ENDMDL`.
    fn read(&mut self) -> GmxResult<(PdbModel, bool)> {
        let mut m = PdbModel::default();
        let mut chain_number = 0i32;
        let mut residue_name: &[u8] = &[];
        let mut last_atoms = HashMap::new();
        let mut has_compound = false;
        let mut complete = false;
        while let Some(line) = self.lines.get(self.next) {
            let line = line.ok_or_else(|| {
                invalid(format!(
                    "An input file contains a NUL or a line longer than {} characters",
                    LINE_BUFFER - 2
                ))
            })?;
            self.next += 1;
            let kind = columns(line, 0, 6);
            let end = kind.iter().rposition(|&b| !is_space(b)).map_or(0, |i| i + 1);
            match &kind[ctext::skip_space(kind).min(end)..end] {
                kind @ (b"ATOM" | b"HETATM") => {
                    let record =
                        if kind == b"ATOM" { AtomRecord::Atom } else { AtomRecord::Hetatm };
                    read_atom(&mut m, line, record, chain_number, &mut residue_name);
                    last_atoms.insert(atom_key(line), m.atoms.len() - 1);
                }
                // Upstream prints a note when there is no such atom.
                b"ANISOU" => {
                    if let Some(&i) = last_atoms.get(&atom_key(line)) {
                        m.atoms[i].anisotropic = read_anisou(line);
                    }
                }
                b"CRYST1" => (m.pbc_type, m.box_) = read_cryst1(line)?,
                b"TITLE" | b"HEADER" => {
                    let title = after_word(columns(line, 6, line.len()));
                    let title = &title[..find(title, b"      ").unwrap_or(title.len())];
                    if !title.is_empty() {
                        m.title = text_of(title);
                    }
                }
                b"COMPND" => {
                    let molecule = find(columns(line, 6, line.len()), b"MOLECULE:");
                    if find(line, b": ").is_none() || molecule.is_some() {
                        read_compound(&mut m.title, line, molecule, has_compound);
                        has_compound = true;
                    }
                }
                b"TER" => chain_number = chain_number.wrapping_add(1),
                b"MODEL" => {
                    if let Some((_, n)) = scan_word(line, usize::MAX)
                        && let Some((number, _)) = scan_int(&line[n..])
                    {
                        m.model = Some(number);
                    }
                }
                b"ENDMDL" => {
                    complete = true;
                    break;
                }
                b"CONECT" => read_conect(&mut m.connections, line),
                _ => {}
            }
        }
        Ok((m, complete))
    }
}

/// What follows the first word and the spaces behind it.
fn after_word(s: &[u8]) -> &[u8] {
    let word = s.iter().take_while(|&&b| b != b' ').count();
    let space = s[word..].iter().take_while(|&&b| b == b' ').count();
    &s[word + space..]
}

/// The part of `read_pdbfile` for `COMPND` records.
fn read_compound(title: &mut String, line: &[u8], molecule: Option<usize>, append: bool) {
    let name = after_word(&line[molecule.map_or(0, |i| i + 6)..]);
    let mut end = name.len();
    if let Some(gap) = find(name, b"   ") {
        end = name[..gap].iter().rposition(|&b| b != b';').map_or(0, |i| i + 1);
    }
    if end == 0 {
        return;
    }
    if append {
        // The title has room for `STRLEN` - 1 characters.
        let mut bytes = std::mem::take(title).into_bytes();
        bytes.extend_from_slice(b"; ");
        bytes.extend_from_slice(&name[..end]);
        bytes.truncate(LINE_BUFFER - 1);
        *title = text_of(&bytes);
    } else {
        *title = text_of(&name[..end]);
    }
}

/// Number and name, by which `ANISOU` records find their atom.
fn atom_key(line: &[u8]) -> (i32, &[u8]) {
    (strtol(columns(line, 6, 11)).0 as i32, trim(columns(line, 12, 16)))
}

/// `last_residue` is the name of the last residue as it stands in the file.
fn read_atom<'a>(
    m: &mut PdbModel,
    line: &'a [u8],
    record: AtomRecord,
    chain_number: i32,
    last_residue: &mut &'a [u8],
) {
    let at = |i: usize| line.get(i).copied().unwrap_or(b' ');
    let residue_name = trim(columns(line, 17, 21));
    let number_ = strtol(columns(line, 22, 26)).0 as i32;
    let insertion_code = at(26);
    // Atoms are read in order, so that the residue of the last atom is the last one.
    let same = m.residues.last().is_some_and(|r| {
        r.number == number_ && r.insertion_code == insertion_code && *last_residue == residue_name
    });
    if !same {
        *last_residue = residue_name;
        m.residues.push(PdbResidue {
            name: text_of(residue_name),
            number: number_,
            insertion_code,
            chain_id: at(21),
            chain_number,
        });
    }
    let name = columns(line, 12, 16);
    m.atoms.push(PdbAtom {
        record,
        serial: strtol(columns(line, 6, 11)).0 as i32,
        name: text_of(trim(name)),
        column_name: text_of(trim_end(name)),
        altloc: at(16),
        residue: m.residues.len() - 1,
        element: text_of(trim(columns(line, 77, 79))),
        occupancy: number(columns(line, 54, 60)) as f32,
        b_factor: number(columns(line, 60, 67)) as f32,
        anisotropic: None,
    });
    m.x.push(
        [(30, 38), (38, 46), (46, 54)].map(|(a, b)| (number(columns(line, a, b)) * 0.1) as f32),
    );
}

fn read_anisou(line: &[u8]) -> Option<[i32; 6]> {
    let mut rest = columns(line, 29, line.len());
    let mut u = [0i32; 6];
    for value in &mut u {
        let (v, n) = scan_int(rest)?;
        *value = v;
        rest = &rest[n..];
    }
    Some(u)
}

fn read_conect(connections: &mut Connections, line: &[u8]) {
    let mut words = line.split(|&b| is_space(b)).filter(|w| !w.is_empty()).skip(1);
    let Some((first, _)) = words.next().and_then(scan_int) else { return };
    for (other, _) in words.map_while(scan_int) {
        connections.add(first.wrapping_sub(1), other.wrapping_sub(1));
    }
}

fn read_cryst1(line: &[u8]) -> GmxResult<(PbcType, Matrix3)> {
    let zero = [[0.0f32; 3]; 3];
    if line.len() < 55 {
        return Ok((PbcType::Unset, zero));
    }
    // `sscanf(sg, "%c %d %d %d", …)`
    let group = columns(line, 55, 66);
    let ident = group.first().copied().unwrap_or(b' ');
    let mut sym = [0i32; 3];
    let mut rest = columns(group, 1, group.len());
    for s in &mut sym {
        let Some((v, n)) = scan_int(rest) else { break };
        *s = v;
        rest = &rest[n..];
    }
    let primitive = ident == b'P' && sym[0] == 1 && sym[1] <= 1 && sym[2] <= 1;
    let screw = ident == b'P' && sym == [21, 1, 1];
    if !primitive && !screw {
        return Ok((PbcType::Unset, zero));
    }

    let bad = || invalid(format!("Unreadable unit cell: {}", text_of(line)));
    let mut rest = &line[scan_word(line, usize::MAX).ok_or_else(bad)?.1..];
    let mut lengths = [0.0f64; 3];
    for l in &mut lengths {
        let (word, n) = scan_word(rest, usize::MAX).ok_or_else(bad)?;
        // Upstream has room for eleven characters.
        if word.len() > 11 {
            return Err(bad());
        }
        *l = number(word);
        rest = &rest[n..];
    }
    let pbc_type = if screw {
        PbcType::Screw
    } else if lengths[2] * 0.1 > 0.0 {
        PbcType::Xyz
    } else {
        PbcType::XY
    };
    if pbc_type == PbcType::Xyz && lengths == [1.0; 3] {
        // A unit cell of 1 Å stands for a structure without periodicity.
        return Ok((PbcType::No, zero));
    }
    let mut angles = [0.0f64; 3];
    for a in &mut angles {
        let (v, n) = scan_float(rest).ok_or_else(bad)?;
        *a = v;
        rest = &rest[n..];
    }

    let [mut fa, fb, fc] = lengths.map(|l| l * 0.1);
    if screw {
        fa *= 0.5;
    }
    let mut b = zero;
    b[0][0] = fa as f32;
    if angles == [90.0; 3] {
        b[1][1] = fb as f32;
        b[2][2] = fc as f32;
    } else {
        let cos = |a: f64| if a == 90.0 { 0.0 } else { (a * DEG2RAD).cos() };
        let [cosa, cosb, cosg] = angles.map(cos);
        let sing = if angles[2] == 90.0 { 1.0 } else { (angles[2] * DEG2RAD).sin() };
        b[1][0] = (fb * cosg) as f32;
        b[1][1] = (fb * sing) as f32;
        b[2][0] = (fc * cosb) as f32;
        b[2][1] = (fc * (cosa - cosb * cosg) / sing) as f32;
        let (zx, zy) = (b[2][0], b[2][1]);
        b[2][2] = (fc * fc - f64::from(zx * zx) - f64::from(zy * zy)).sqrt() as f32;
    }
    Ok((pbc_type, b))
}

/// The first model of a PDB file (`gmx_pdb_read_conf`).
///
/// # Errors
/// As [`PdbReader::read_model`]. A file without atoms gives a model without atoms.
pub fn read_conf(text: &[u8]) -> GmxResult<PdbModel> {
    Ok(PdbReader::new(text).read()?.0)
}

/// All models of a PDB file.
///
/// # Errors
/// As [`PdbReader::read_model`].
pub fn read_models(text: &[u8]) -> GmxResult<Vec<PdbModel>> {
    let mut reader = PdbReader::new(text);
    let mut out = Vec::new();
    while let Some(m) = reader.read_model()? {
        out.push(m);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Writing

/// How [`write_model`] writes.
#[derive(Debug, Clone, Copy, Default)]
pub struct PdbWriteOptions<'a> {
    /// Chain identifier for all atoms instead of those of the residues.
    pub chain_id: Option<u8>,
    /// Only these atoms, in this order. They keep their numbers.
    pub atoms: Option<&'a [usize]>,
    /// Write [`PdbModel::connections`] between the written atoms as `CONECT` records.
    pub connections: bool,
    /// PQR format: columns separated by spaces, meant for charge and radius in place of
    /// occupancy and B-factor.
    pub pqr: bool,
    /// Start with the records that the PDB standard demands instead of the title.
    pub standard_compliant: bool,
}

/// `%-W.Ps` and, with `right`, `%W.Ps`.
fn put_text(out: &mut Vec<u8>, s: &[u8], width: usize, right: bool) {
    let s = &s[..s.len().min(width)];
    let pad = std::iter::repeat_n(b' ', width - s.len());
    if right {
        out.extend(pad);
        out.extend_from_slice(s);
    } else {
        out.extend_from_slice(s);
        out.extend(pad);
    }
}

fn put(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(s.as_bytes());
}

fn put_real(out: &mut Vec<u8>, v: f32, width: usize, precision: usize) {
    put(out, &fmt_f(f64::from(v), width, precision));
}

fn norm(a: RVec) -> f32 {
    norm2(a).sqrt()
}

/// `gmx_angle` in degrees, or 90 if a vector is zero.
fn angle(a: RVec, b: RVec) -> f32 {
    if norm2(a) * norm2(b) == 0.0 {
        return 90.0;
    }
    (RAD2DEG * f64::from(norm(cross(a, b)).atan2(dot(a, b)))) as f32
}

/// Appends the unit cell (`gmx_write_pdb_box`), nothing for [`PbcType::No`]. The type is
/// guessed from the box if it is [`PbcType::Unset`].
pub fn write_box(out: &mut Vec<u8>, pbc_type: PbcType, b: &Matrix3) {
    let pbc_type = if pbc_type == PbcType::Unset { guess_pbc_type(b) } else { pbc_type };
    if pbc_type == PbcType::No {
        return;
    }
    // The cell with a screw axis has twice the length.
    let (scale, group) =
        if pbc_type == PbcType::Screw { (20.0, "P 21 1 1") } else { (10.0, "P 1") };
    put(out, "REMARK    THIS IS A SIMULATION BOX\nCRYST1");
    for v in [scale * norm(b[0]), 10.0 * norm(b[1]), 10.0 * norm(b[2])] {
        put_real(out, v, 9, 3);
    }
    for v in [angle(b[1], b[2]), angle(b[0], b[2]), angle(b[0], b[1])] {
        put_real(out, v, 7, 2);
    }
    put(out, &format!(" {group:<11}{:4}\n", 1));
}

const STANDARD_HEADER: &str = "\
HEADER    GROMACS SIMULATION BOX                  01-JAN-00   0000
TITLE     Gromacs simulation box
COMPND    MOL_ID:  1;                                                           \n\
COMPND   2 MOLECULE:  GROMACS SIMULATION BOX;                                   \n\
COMPND   3 CHAIN: A;  \n\
SOURCE    MOL_ID: 1;
SOURCE   2 SYNTHETIC
KEYWDS    GROMACS
EXPDTA    PURE PRODUCT OF COMPUTER SIMULATION
AUTHOR    GROMACS
REVDAT   1   01-JAN-00 0000    0
";

/// Appends a model (`write_pdbfile_indexed`).
///
/// If all written atoms have an occupancy of 0, 1 is written. Model numbers below 1 are
/// written as 1.
///
/// # Errors
/// [`GmxError::InconsistentInput`] if there are not as many coordinates as atoms, or an atom
/// or residue index is out of range. Nothing is appended on error.
pub fn write_model(
    out: &mut Vec<u8>,
    m: &PdbModel,
    options: &PdbWriteOptions<'_>,
) -> GmxResult<()> {
    let n = m.atoms.len();
    if m.x.len() != n
        || options.atoms.is_some_and(|a| a.iter().any(|&i| i >= n))
        || m.atoms.iter().any(|a| a.residue >= m.residues.len())
    {
        return Err(GmxError::InconsistentInput(
            "pdb model with indices or numbers of atoms that do not fit".to_owned(),
        ));
    }
    let all: Vec<usize>;
    let index = if let Some(atoms) = options.atoms {
        atoms
    } else {
        all = (0..n).collect();
        &all
    };

    if options.standard_compliant {
        put(out, STANDARD_HEADER);
    } else {
        let title = if m.title.is_empty() { "gromacs-rs" } else { &m.title };
        put(out, &format!("TITLE     {title}\n"));
    }
    if m.box_.iter().any(|&v| norm2(v) != 0.0) {
        write_box(out, m.pbc_type, &m.box_);
    }
    let no_occupancy = index.iter().all(|&i| m.atoms[i].occupancy == 0.0);
    put(out, &format!("MODEL {:8}\n", m.model.map_or(1, |n| n.max(1))));

    for &i in index {
        let atom = &m.atoms[i];
        let residue = &m.residues[atom.residue];
        let line = Line {
            atom,
            residue,
            serial: ((i + 1) as i32) % 100_000,
            number: if residue.number >= 10000 { residue.number % 10000 } else { residue.number },
            chain_id: match (options.chain_id, residue.chain_id) {
                (Some(c), _) if c != b' ' => c,
                (_, 0) => b' ',
                (_, c) => c,
            },
            x: m.x[i].map(|c| 10.0 * c),
            occupancy: if no_occupancy { 1.0 } else { atom.occupancy },
        };
        if options.pqr {
            line.write_pqr(out);
        } else {
            line.write_pdb(out);
        }
    }

    if options.standard_compliant {
        // Upstream collects these values only while it writes PDB lines.
        let last =
            index.last().filter(|_| !options.pqr).map(|&i| (i, &m.residues[m.atoms[i].residue]));
        let serial = last.map_or(0, |(i, _)| i + 1);
        put(out, &format!("TER   {serial:5}      "));
        put_text(out, last.map_or("", |(_, r)| &r.name).as_bytes(), 4, true);
        out.push(options.chain_id.unwrap_or(b' '));
        let number = last.map_or(0, |(_, r)| r.number);
        put(out, &format!("{:4}\n", if number >= 10000 { number % 10000 } else { number }));
    } else {
        put(out, "TER\n");
    }
    put(out, "ENDMDL\n");

    if options.connections {
        let written: HashSet<i32> = index.iter().map(|&i| i as i32).collect();
        for &(i, j) in m.connections.pairs() {
            if written.contains(&i) && written.contains(&j) {
                put(out, &format!("CONECT{:5}{:5}\n", i + 1, j + 1));
            }
        }
    }
    Ok(())
}

/// Appends the line of one atom at `x`, in Å, with any number (`gmx_fprintf_pdb_atomline`).
pub fn write_atom(out: &mut Vec<u8>, serial: i32, atom: &PdbAtom, residue: &PdbResidue, x: RVec) {
    let line = Line {
        atom,
        residue,
        serial: serial % 100_000,
        number: residue.number,
        chain_id: residue.chain_id,
        x,
        occupancy: atom.occupancy,
    };
    line.write_pdb(out);
}

/// The values of one atom line.
struct Line<'a> {
    atom: &'a PdbAtom,
    residue: &'a PdbResidue,
    serial: i32,
    number: i32,
    chain_id: u8,
    /// In Å.
    x: RVec,
    occupancy: f32,
}

impl Line<'_> {
    /// `gmx_fprintf_pdb_atomline`, and the `ANISOU` record.
    fn write_pdb(&self, out: &mut Vec<u8>) {
        let (atom, name) = (self.atom, self.atom.name.as_bytes());
        let element = atom.element.as_bytes();
        put(out, &format!("{}{:5} ", atom.record.name(), self.serial));
        // Names of two-letter elements and of four characters start in the first column.
        let first_column = name.len() >= 4
            || (element.len() >= 2
                && name.len() >= 2
                && name[..2].eq_ignore_ascii_case(&element[..2]));
        if first_column {
            put_text(out, name, 4, false);
        } else {
            out.push(b' ');
            put_text(out, name, 3, false);
        }
        out.push(if atom.altloc.is_ascii_alphanumeric() { atom.altloc } else { b' ' });
        let residue_name = self.residue.name.as_bytes();
        let mut padded = residue_name[..residue_name.len().min(4)].to_vec();
        padded.push(b' ');
        put_text(out, &padded, 4, true);
        out.push(self.chain_id);
        put(out, &format!("{:4}", self.number % 10000));
        out.push(self.residue.insertion_code);
        put(out, "   ");
        for c in self.x {
            put_real(out, c, 8, 3);
        }
        put_real(out, self.occupancy, 6, 2);
        put_real(out, atom.b_factor, 6, 2);
        put(out, "          ");
        // `%2s` does not cut.
        put_text(out, element, element.len().max(2), true);
        out.push(b'\n');

        if let Some(u) = atom.anisotropic {
            put(out, &format!("ANISOU{:5}  ", self.serial));
            put_text(out, name, 4, false);
            put_text(out, residue_name, 4, true);
            out.push(self.chain_id);
            put(out, &format!("{:4}", self.number));
            out.push(if self.residue.insertion_code == 0 {
                b' '
            } else {
                self.residue.insertion_code
            });
            out.push(b' ');
            for v in u {
                put(out, &format!("{v:7}"));
            }
            out.push(b'\n');
        }
    }

    /// `gmx_fprintf_pqr_atomline`.
    fn write_pqr(&self, out: &mut Vec<u8>) {
        put(out, &format!("{}{:5} ", self.atom.record.name(), self.serial));
        put_text(out, self.atom.name.as_bytes(), 4, false);
        put_text(out, self.residue.name.as_bytes(), 4, true);
        out.push(self.chain_id);
        put(out, &format!("{:4}", self.number % 10000));
        for c in self.x {
            out.push(b' ');
            put_real(out, c, 8, 3);
        }
        for v in [self.occupancy, self.atom.b_factor] {
            out.push(b' ');
            put_real(out, v, 6, 2);
        }
        out.push(b'\n');
    }
}

/// Read the first model of a `.pdb` file.
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be read, otherwise as [`read_conf`].
pub fn read_file(path: &Path) -> GmxResult<PdbModel> {
    read_conf(&std::fs::read(path).map_err(|e| io_error(path, "read", &e))?)
}

/// Write models to a new `.pdb` file, replacing an existing one.
///
/// # Errors
/// [`GmxError::FileIo`] if the file cannot be written, otherwise as [`write_model`].
pub fn write_file(
    path: &Path,
    models: &[PdbModel],
    options: &PdbWriteOptions<'_>,
) -> GmxResult<()> {
    let mut out = Vec::new();
    for m in models {
        write_model(&mut out, m, options)?;
    }
    std::fs::write(path, out).map_err(|e| io_error(path, "write", &e))
}

/// Whether an atom name is that of a hydrogen (`is_hydrogen`): `H…` or a digit and `H`.
#[must_use]
pub fn is_hydrogen(name: &str) -> bool {
    match trim(name.as_bytes()) {
        [b'H', ..] => true,
        [d, b'H', ..] => d.is_ascii_digit(),
        _ => false,
    }
}

/// Whether an atom name is that of a dummy mass (`is_dummymass`): `M…` ending in a digit.
#[must_use]
pub fn is_dummy_mass(name: &str) -> bool {
    let name = trim(name.as_bytes());
    name.first() == Some(&b'M') && name.last().is_some_and(u8::is_ascii_digit)
}
