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
// Ported from: src/gromacs/gmxpreprocess/toppush.cpp @ ee69e670
//! The lines of a topology that make up its force field: atom types and the parameters of
//! interactions between them.

use gmx_core::GmxResult;
use gmx_io::ctext::{strtod, strtol};
use gmx_topology::ifunc::MAX_FORCE_PARAM;
use gmx_topology::{InteractionFunction, ParticleType};

use crate::directives::{Directive, interaction_function};
use crate::scan::{Scan, Words};
use crate::types::{
    AtomType, AtomTypes, BondTypes, CmapType, Interaction, InteractionTable, Interactions, NOT_SET,
};
use crate::warnings::Warnings;

/// How the parameters of two atom types are combined (`CombinationRule`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum CombinationRule {
    /// None.
    None = 0,
    /// Geometric mean of C6 and C12.
    Geometric = 1,
    /// Arithmetic mean of σ, geometric mean of ε.
    Arithmetic = 2,
    /// Geometric mean of σ and ε.
    GeometricSigmaEpsilon = 3,
}

/// Parameters given for pairs of atom types: row `i` has the pairs with the types up to `i`.
#[derive(Debug, Clone, Default)]
pub(crate) struct PairMatrix(Vec<Vec<Option<[f32; 4]>>>);

impl PairMatrix {
    /// Makes room for a number of types. The last row is new even if there was one
    /// (`realloc_nb_params`).
    pub(crate) fn resize(&mut self, num_types: usize) {
        self.0.resize_with(num_types, Vec::new);
        if let Some(row) = self.0.last_mut() {
            *row = vec![None; num_types];
        }
    }

    /// Puts the parameters into the matrix of all pairs, and counts them (`copy_nbparams`).
    pub(crate) fn copy_to(&self, num_params: usize, all: &mut [Interaction]) -> usize {
        let n = self.0.len();
        let mut count = 0;
        for (i, row) in self.0.iter().enumerate() {
            for (j, given) in row.iter().enumerate() {
                if let Some(given) = given {
                    for to in [n * i + j, n * j + i] {
                        all[to].params[..num_params].copy_from_slice(&given[..num_params]);
                    }
                    count += 1;
                }
            }
        }
        count
    }
}

/// The parameters of all pairs of atom types by the combination rule (`generate_nbparams`).
pub(crate) fn combine_parameters(
    rule: CombinationRule,
    f: InteractionFunction,
    types: &AtomTypes,
    warnings: &mut Warnings,
) -> GmxResult<Vec<Interaction>> {
    let lennard_jones = f == InteractionFunction::LennardJonesShortRange;
    if lennard_jones && rule == CombinationRule::None {
        return Err(warnings.fatal("No such combination rule None"));
    }
    let types = types.all();
    let mut out = Vec::with_capacity(types.len() * types.len());
    for a in types {
        for b in types {
            let (a, b) = (&a.params, &b.params);
            let mut c = [0.0; MAX_FORCE_PARAM];
            if !lennard_jones {
                c[0] = (a[0] * b[0]).sqrt();
                if a[1] != 0.0 && b[1] != 0.0 {
                    c[1] = (2.0 / f64::from(1.0 / a[1] + 1.0 / b[1])) as f32;
                }
                c[2] = (a[2] * b[2]).sqrt();
            } else {
                c[1] = (a[1] * b[1]).sqrt();
                c[0] = match rule {
                    CombinationRule::Arithmetic => {
                        (f64::from(a[0].abs() + b[0].abs()) * 0.5) as f32
                    }
                    CombinationRule::GeometricSigmaEpsilon => (a[0] * b[0]).abs().sqrt(),
                    _ => (a[0] * b[0]).sqrt(),
                };
                // A negative σ says that C6 is to be zero.
                if rule != CombinationRule::Geometric && (a[0] < 0.0 || b[0] < 0.0) {
                    c[0] *= -1.0;
                }
            }
            out.push(Interaction::new(&[], &c));
        }
    }
    Ok(out)
}

/// The kind of particle of a letter; `D` is the old one of virtual sites.
fn particle_type(letter: &str) -> Option<ParticleType> {
    Some(match letter.to_ascii_uppercase().as_str() {
        "A" => ParticleType::Atom,
        "N" => ParticleType::Nucleus,
        "S" => ParticleType::Shell,
        "B" => ParticleType::Bond,
        "V" | "D" => ParticleType::VSite,
        _ => return None,
    })
}

/// A line of `[ atomtypes ]` (`push_at`). Between the name and the mass there can be the type
/// for bonded interactions and the atomic number.
pub(crate) fn atom_type(
    line: &[u8],
    f: Option<InteractionFunction>,
    types: &mut AtomTypes,
    bond_types: &mut BondTypes,
    matrices: [Option<&mut PairMatrix>; 2],
    warnings: &mut Warnings,
) -> GmxResult<()> {
    let mut scan = Scan::new(line);
    let mut fields = Vec::new();
    while let Some(word) = scan.word() {
        fields.push(word);
    }
    if fields.len() < 6 {
        warnings.too_few();
        return Ok(());
    }
    let is_letter = |s: &String| s.len() == 1 && s.as_bytes()[0].is_ascii_alphabetic();
    let (has_bond_type, has_number) = if is_letter(&fields[5]) {
        (true, true)
    } else if is_letter(&fields[3]) {
        (false, false)
    } else {
        let is_number = strtol(fields[1].as_bytes()).1 == fields[1].len();
        (!is_number, is_number)
    };
    let num_params = match f {
        Some(InteractionFunction::LennardJonesShortRange) => 2,
        Some(InteractionFunction::BuckinghamShortRange) => 3,
        _ => return Err(warnings.fatal("Atom types need a line in [ defaults ] before them")),
    };
    let mut scan = Scan::new(line);
    let mut read = || {
        let name = scan.word()?;
        let bond_type = if has_bond_type { scan.word()? } else { name.clone() };
        let atomic_number = if has_number { scan.int()? } else { -1 };
        let (mass, charge) = (scan.float()? as f32, scan.float()? as f32);
        let letter = scan.word()?;
        let mut params = [0.0; MAX_FORCE_PARAM];
        for p in &mut params[..num_params] {
            *p = scan.float()? as f32;
        }
        let ptype = ParticleType::Atom;
        let new = AtomType { name, mass, charge, ptype, params, bond_type: -1, atomic_number };
        Some((new, bond_type, letter))
    };
    let Some((mut new, bond_type, letter)) = read() else {
        warnings.too_few();
        return Ok(());
    };
    let is_digit = |s: &str| s.len() == 1 && s.as_bytes()[0].is_ascii_digit();
    if is_digit(&new.name) {
        return Err(warnings.fatal("Atom type names can't be single digits."));
    }
    if is_digit(&bond_type) {
        return Err(warnings.fatal("Bond atom type names can't be single digits."));
    }
    new.ptype = particle_type(&letter)
        .ok_or_else(|| warnings.fatal(format!("Invalid particle type {letter}")))?;
    new.bond_type = bond_types.add(&bond_type);
    if let Some(i) = types.find(&new.name) {
        warnings.warning(format!(
            "Atomtype {} was defined previously (e.g. in the forcefield files), and has now been \
             defined again. This could happen e.g. if you would use a self-contained molecule \
             .itp file that duplicates or replaces the contents of the standard force-field \
             files. You should check the contents of your files and remove such repetition. If \
             you know you should override the previous definition, then you could choose to \
             suppress this warning with -maxwarn.",
            new.name
        ));
        types.replace(i, new);
    } else {
        types.add(new);
        for matrix in matrices.into_iter().flatten() {
            matrix.resize(types.all().len());
        }
    }
    Ok(())
}

/// Adds the parameters of a type of bonded interactions, and those with the atoms in reverse
/// order (`push_bondtype`).
fn add_type(
    types: &mut Interactions,
    new: Interaction,
    f: InteractionFunction,
    allow_repeat: bool,
    line: &[u8],
    warnings: &mut Warnings,
) {
    let n = f.num_params();
    let line = String::from_utf8_lossy(line);
    let list = &mut types.list;
    let continues = allow_repeat && list.len() > 1 && list[list.len() - 2].atoms() == new.atoms();
    let mut add = true;
    let (mut warned, mut failed) = (false, false);
    for old in list.iter_mut() {
        let same_atoms =
            old.atoms() == new.atoms() || old.atoms().iter().eq(new.atoms().iter().rev());
        if !same_atoms {
            continue;
        }
        let identical = old.params[..n] == new.params[..n];
        if allow_repeat {
            if continues {
                if identical && !warned {
                    warnings.warning(format!(
                        "Encountered a second line of parameters for dihedral type 9 for the \
                         same atom types with the same parameters. Will generate as many \
                         dihedral potentials for these atom types as there are parameter line \
                         entries. The line is:\n{line}"
                    ));
                    warned = true;
                }
            } else if identical {
                add = false;
            } else if !failed {
                warnings.error(format!(
                    "Encountered a second block of parameters for dihedral type 9 for the same \
                     atom types, with either different parameters and/or the first block has \
                     multiple lines. This is not supported. The first line in the second block \
                     is:\n{line}"
                ));
                failed = true;
            }
            continue;
        }
        add = false;
        if identical {
            continue;
        }
        if !warned {
            let hint = if f == InteractionFunction::ProperDihedrals {
                "\nUse dihedraltype 9 to allow several multiplicity terms. Only consecutive lines \
                 are combined. Non-consective lines overwrite each other."
            } else {
                ""
            };
            warnings.warning(format!(
                "Bondtype {} was defined previously (e.g. in the forcefield files), and has now \
                 been defined again. This could happen e.g. if you would use a self-contained \
                 molecule .itp file that duplicates or replaces the contents of the standard \
                 force-field files. You should check the contents of your files and remove such \
                 repetition. If you know you should override the previous definition, then you \
                 could choose to suppress this warning with -maxwarn.{hint}",
                f.info().long_name
            ));
            warned = true;
        }
        old.params[..n].copy_from_slice(&new.params[..n]);
    }
    if add {
        let mut reversed = new;
        reversed.atoms_mut().reverse();
        // The parameter of a linear angle depends on the order of the atoms.
        if f == InteractionFunction::LinearAngles {
            reversed.params[0] = 1.0 - reversed.params[0];
            reversed.params[2] = 1.0 - reversed.params[2];
        }
        list.extend([new, reversed]);
    }
}

/// Reads the parameters after `skip` words. If those of state B are missing, they are those
/// of state A.
fn read_params(
    line: &[u8],
    skip: usize,
    f: InteractionFunction,
    warnings: &mut Warnings,
) -> [f32; MAX_FORCE_PARAM] {
    let info = f.info();
    let (n, n_a) = (f.num_params(), info.num_params_a);
    // One more than there can be, to notice if there are too many.
    let mut c = [0.0; MAX_FORCE_PARAM + 1];
    let mut scan = Scan::new(line).skip_words(skip);
    scan.floats(&mut c);
    let result = scan.result();
    let count = usize::try_from(result).unwrap_or(0);
    if result != count_as_int(n) {
        if result == count_as_int(n_a) {
            for i in 0..info.num_params_b {
                c[n_a + i] = c[i];
            }
        } else {
            // Without any, upstream writes in front of its array.
            warnings.error(if result < 0 {
                "Not enough parameters: there are none"
            } else if result < count_as_int(n_a) {
                "Not enough parameters"
            } else if count < n {
                "Too many parameters or not enough parameters for topology B"
            } else {
                "Too many parameters"
            });
        }
    }
    let mut out = [0.0; MAX_FORCE_PARAM];
    for (to, from) in out.iter_mut().zip(&c[..n]) {
        *to = *from as f32;
    }
    out
}

fn count_as_int(n: usize) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

/// A line with a type of bonds, constraints, angles or 1-4 pairs (`push_bt`). Its atom types
/// are looked for with `find`.
pub(crate) fn bonded_type(
    d: Directive,
    line: &[u8],
    num_atoms: usize,
    find: impl Fn(&str) -> Option<i32>,
    table: &mut InteractionTable,
    warnings: &mut Warnings,
) -> GmxResult<()> {
    let mut scan = Scan::new(line);
    let words: Vec<String> = (0..=num_atoms).map_while(|_| scan.word()).collect();
    if words.len() != num_atoms + 1 {
        let found = scan.result() - 1;
        warnings.error(format!("Not enough atomtypes ({found} instead of {num_atoms})"));
        return Ok(());
    }
    let f = interaction_function(d, strtol(words[num_atoms].as_bytes()).0 as i32)?;
    let params = read_params(line, num_atoms + 1, f, warnings);
    let mut atoms = Vec::new();
    for name in &words[..num_atoms] {
        let number = find(name).ok_or_else(|| {
            // Only 1-4 pairs are between atom types, the others are between their bonded types.
            warnings.fatal(if d == Directive::PairTypes {
                format!("Unknown atomtype '{name}'\n")
            } else {
                format!("Unknown bond_atomtype {name}\n")
            })
        })?;
        atoms.push(number);
    }
    add_type(&mut table[f], Interaction::new(&atoms, &params), f, false, line, warnings);
    Ok(())
}

/// A line of `[ dihedraltypes ]`, with two or four atom types (`push_dihedraltype`).
pub(crate) fn dihedral_type(
    line: &[u8],
    table: &mut InteractionTable,
    bond_types: &BondTypes,
    warnings: &mut Warnings,
) -> GmxResult<()> {
    let mut scan = Scan::new(line);
    let words: Vec<String> = (0..5).map_while(|_| scan.word()).collect();
    let digit = |i: usize| {
        words
            .get(i)
            .filter(|w| w.len() == 1 && w.as_bytes()[0].is_ascii_digit())
            .map(|w| i32::from(w.as_bytes()[0] - b'0'))
    };
    let (num_atoms, number, names) = if let Some(number) = digit(2) {
        // Of a proper dihedral the inner atoms are given, of an improper one the outer.
        let names = if number == 2 {
            [&words[0], "X", "X", &words[1]]
        } else {
            ["X", &words[0], &words[1], "X"]
        };
        (2, number, names)
    } else if let Some(number) = digit(4) {
        (4, number, [&*words[0], &words[1], &words[2], &words[3]])
    } else {
        let found = scan.result() - 1;
        warnings.error(format!(
            "Incorrect number of atomtypes for dihedral ({found} instead of 2 or 4)"
        ));
        return Ok(());
    };
    let allow_repeat = number == 9;
    let f = interaction_function(Directive::DihedralTypes, number)?;
    // Here, more parameters than needed are not noticed.
    let params = read_dihedral_params(line, num_atoms + 1, f, warnings);
    let mut atoms = [-1; 4];
    for (atom, name) in atoms.iter_mut().zip(names).filter(|(_, name)| *name != "X") {
        *atom = bond_types
            .find(name)
            .ok_or_else(|| warnings.fatal(format!("Unknown bond_atomtype {name}")))?;
    }
    add_type(&mut table[f], Interaction::new(&atoms, &params), f, allow_repeat, line, warnings);
    Ok(())
}

/// As [`read_params`], but reads only as many parameters as there are.
fn read_dihedral_params(
    line: &[u8],
    skip: usize,
    f: InteractionFunction,
    warnings: &mut Warnings,
) -> [f32; MAX_FORCE_PARAM] {
    let mut scan = Scan::new(line).skip_words(skip);
    let mut c = [0.0; MAX_FORCE_PARAM];
    scan.floats(&mut c[..f.num_params()]);
    if scan.result() == count_as_int(f.num_params()) {
        return c.map(|v| v as f32);
    }
    read_params(line, skip, f, warnings)
}

/// A line of `[ nonbond_params ]`, or of `[ pairtypes ]` when pairs are generated
/// (`push_nbt`).
pub(crate) fn pair_type(
    d: Directive,
    line: &[u8],
    expected: Option<InteractionFunction>,
    matrix: &mut PairMatrix,
    types: &AtomTypes,
    warnings: &mut Warnings,
) -> GmxResult<()> {
    let mut scan = Scan::new(line);
    let (Some(a), Some(b), Some(number)) = (scan.word(), scan.word(), scan.int()) else {
        warnings.too_few();
        return Ok(());
    };
    let f = interaction_function(d, number)?;
    if Some(f) != expected {
        let other = expected.map_or("unknown", |e| e.info().long_name);
        let new = f.info().long_name;
        warnings.error(format!("Trying to add {new} while the default nonbond type is {other}"));
        return Ok(());
    }
    let n = f.num_params();
    let mut c = [0.0; 4];
    let mut scan = Scan::new(line).skip_words(3);
    if f == InteractionFunction::LennardJones14 {
        scan.floats(&mut c);
        let count = usize::try_from(scan.result()).unwrap_or(0);
        if count < 2 {
            warnings.too_few();
            return Ok(());
        }
        // Parameters of state B that are not given are those of state A.
        for i in count..n {
            c[i] = c[i - 2];
        }
    } else {
        scan.floats(&mut c[..=n]);
        if scan.result() != count_as_int(n) {
            warnings.incorrect_number();
            return Ok(());
        }
    }
    let mut new = [0.0; 4];
    for i in 0..n {
        new[i] = c[i] as f32;
    }
    let mut find = |name: &str| {
        types.find(name).ok_or_else(|| warnings.fatal(format!("Atomtype {name} not found")))
    };
    let (i, j) = (find(&a)?, find(&b)?);
    let place = &mut matrix.0[i.max(j)][i.min(j)];
    if place.is_some_and(|old| old[..n] != new[..n]) {
        warnings.warning(
            "Non-bonded parameters were defined previously (e.g. in the forcefield files), and \
             have now been defined again. This could happen e.g. if you would use a \
             self-contained molecule .itp file that duplicates or replaces the contents of the \
             standard force-field files. You should check the contents of your files and remove \
             such repetition. If you know you should override the previous definitions, then you \
             could choose to suppress this warning with -maxwarn.",
        );
    }
    *place = Some(new);
    Ok(())
}

/// `std::stoi`: the number at the beginning of a word.
fn stoi(word: &[u8]) -> Option<i32> {
    let (value, used) = strtol(word);
    if used == 0 { None } else { i32::try_from(value).ok() }
}

/// `std::stod`: the number at the beginning of a word, unless it is out of range. A subnormal
/// number counts as out of range even if it is exact.
fn stod(word: &[u8]) -> Option<f64> {
    let (value, used) = strtod(word)?;
    let text = &word[..used];
    let is_infinite_word = text.iter().any(|c| matches!(c, b'i' | b'I'));
    let mantissa = text.split(|c| matches!(c, b'e' | b'E')).next().unwrap_or(text);
    let too_large = value.is_infinite() && !is_infinite_word;
    let too_small =
        value.abs() < f64::MIN_POSITIVE && mantissa.iter().any(|c| matches!(c, b'1'..=b'9'));
    (!too_large && !too_small).then_some(value)
}

/// A line of `[ cmaptypes ]` (`push_cmaptype`): five atom types, each with a residue name if
/// one has it, the type number, the size of the grid, a name if the map has one, and the grid.
pub(crate) fn cmap_type(
    line: &[u8],
    table: &mut InteractionTable,
    bond_types: &BondTypes,
    warnings: &mut Warnings,
) -> GmxResult<()> {
    const F: InteractionFunction = InteractionFunction::DihedralEnergyCorrectionMap;
    let mut words = Words::new(line);
    let mut buffer: &[u8] = b"";
    let text = |w: &[u8]| String::from_utf8_lossy(w).into_owned();
    let mut new = CmapType { atom_types: [-1; 5], ..CmapType::default() };
    let mut names: [String; 5] = Default::default();
    for i in 0..5 {
        if words.eof() {
            warnings.error(format!(
                "Incorrect number of atomtypes (or atomtype-residuetype pairs) for cmap type ({i} \
                 instead of 5)"
            ));
            return Ok(());
        }
        buffer = words.next().unwrap_or(buffer);
        let mut parts = buffer.splitn(3, |c| *c == b'-');
        names[i] = parts.next().map(text).unwrap_or_default();
        new.residue_names[i] = parts.next().map(text).unwrap_or_default();
        if bond_types.find(&names[i]).is_none() {
            warnings.error(format!(
                "Unknown atomtype {} found at position {} in cmap type",
                names[i],
                i + 1
            ));
        }
        if parts.next().is_some() {
            warnings.error(format!(
                "Incorrect format for cmap type: {}, required atomtype or atomtype-residuetype",
                text(buffer)
            ));
        }
    }
    let types = names.join(" ");
    let named = new.residue_names.iter().filter(|n| !n.is_empty()).count();
    let mut which = types.clone();
    if named == 5 {
        which += &format!(" residuetypes {}", new.residue_names.join(" "));
    } else if named > 0 {
        warnings.error(format!(
            "Incorrect format for cmap atomtypes {types}, residuetypes are required for all 5 \
             atomtypes or none"
        ));
    }
    buffer = words.next().unwrap_or(buffer);
    match stoi(buffer) {
        Some(1) => {}
        Some(number) => warnings
            .error(format!("Invalid function type for cmap type: must be 1, found {number}")),
        None => warnings.error(format!(
            "Invalid function type for cmap type: must be a number, found {}",
            text(buffer)
        )),
    }
    let mut extents = [0; 2];
    for extent in &mut extents {
        buffer = words.next().unwrap_or(buffer);
        let Some(value) = stoi(buffer) else {
            warnings.error(format!(
                "Invalid cmap-type grid extents in x and y dimensions: must be numbers, found {}",
                text(buffer)
            ));
            break;
        };
        *extent = usize::try_from(value).ok().filter(|v| *v > 0).ok_or_else(|| {
            warnings.fatal("Invalid cmap-type grid extent: must be larger than zero")
        })?;
    }
    let [nx, ny] = extents;
    if nx != ny {
        warnings
            .error(format!("Not the same grid extent in x and y for cmap grid: x={nx}, y={ny}"));
    }
    if let Some(first) = table[F].cmap_types.first().filter(|t| t.extent != nx) {
        warnings.error(format!(
            "In the current implementation, each CMAP must have the same grid extent. Early CMAP \
             entries used {} and then {nx} were found for line:\n {}",
            first.extent,
            text(line)
        ));
    }
    let mut ahead = words.clone();
    if let Some(name) = ahead.next()
        && strtod(name).is_none_or(|(_, used)| used != name.len())
    {
        new.name = text(name);
        words = ahead;
    }
    new.extent = nx;
    // Upstream has a message for each missing point, however large the grid is said to be.
    const MAX_MISSING: usize = 1000;
    let mut missing = 0;
    for found in 0..nx.saturating_mul(ny) {
        if words.eof() {
            warnings.error(format!(
                "Error in reading cmap parameter for atomtypes {which}: found {found}, expected {}",
                nx.saturating_mul(ny)
            ));
            missing += 1;
            if missing == MAX_MISSING {
                break;
            }
        }
        buffer = words.next().unwrap_or(buffer);
        let value = stod(buffer).unwrap_or_else(|| {
            warnings.error(format!(
                "Invalid cmap parameters for atomtypes {which}: must be real numbers, found {}",
                text(buffer)
            ));
            0.0
        });
        new.grid.push(value as f32);
    }
    if !words.eof() {
        warnings.error(format!("One or more unread cmap parameters exist for atomtypes {which}"));
    }
    for (number, name) in new.atom_types.iter_mut().zip(&names) {
        match bond_types.find(name) {
            Some(n) => *number = n,
            None => warnings
                .error(format!("Unknown bond_atomtype for {name} in cmap atomtypes {types}")),
        }
    }
    let mut params = [0.0; MAX_FORCE_PARAM];
    params[0] = NOT_SET;
    let interaction = Interaction::new(&new.atom_types, &params);
    add_type(&mut table[F], interaction, F, false, line, warnings);
    table[F].cmap_types.push(new);
    Ok(())
}
