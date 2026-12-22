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
// Ported from: src/gromacs/gmxpreprocess/genion.cpp @ ee69e670
//! Replacing molecules of a solvent by ions: what `gmx genion` does.
//!
//! # Differences from GROMACS
//! * If no molecule of the solvent is far enough from the rest, GROMACS reads in front of its
//!   list of molecules; charges of the ions that cannot neutralize the system make it add
//!   ions without end, or divide by zero. These are errors here (finding F-106).
//! * The order in which molecules are replaced is that of the GNU C++ library, see
//!   [`gmx_core::random::shuffle`].

use gmx_core::math::{det, norm2};
use gmx_core::pbc::Pbc;
use gmx_core::random::{DefaultRandomEngine, RandomDomain, shuffle};
use gmx_core::units::AVOGADRO;
use gmx_core::{GmxError, GmxResult};
use gmx_io::index::IndexGroup;

use crate::configuration::Configuration;
use crate::scan::{Scan, trim};

/// A kind of ion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ion {
    /// The name of the molecule type, the residue and, without charges at its end, the atom.
    pub name: String,
    /// How many to add.
    pub count: i32,
    /// The charge (e).
    pub charge: i32,
}

impl Ion {
    /// The name of its atom: the name without digits and signs at the end, of which two
    /// characters always stay (`aname`).
    fn atom_name(&self) -> &str {
        let mut end = self.name.len();
        let is_charge = |b: u8| b.is_ascii_digit() || b == b'+' || b == b'-';
        while end > 2 && is_charge(self.name.as_bytes()[end - 1]) {
            end -= 1;
        }
        &self.name[..end]
    }
}

fn invalid(text: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(text.into())
}

fn count(n: i64) -> GmxResult<i32> {
    i32::try_from(n).map_err(|_| GmxError::Range("too many ions".into()))
}

/// Changes the numbers of ions to those for a concentration (mol/l), if it is not zero, and
/// adds ions until the system is neutral.
///
/// # Errors
/// No number of these ions makes the system neutral, or it is too large.
pub fn choose_numbers(
    system: &Configuration,
    concentration: f32,
    neutral: bool,
    [positive, negative]: [&mut Ion; 2],
) -> GmxResult<()> {
    if positive.count < 0 || negative.count < 0 {
        return Err(invalid("Negative number of ions to add?"));
    }
    let charge: f64 = system.atoms.atom.iter().map(|a| f64::from(a.q)).sum();
    let (p, n) = (i64::from(positive.charge), i64::from(negative.charge));
    let (mut num_p, mut num_n) = (i64::from(positive.count), i64::from(negative.count));
    if concentration > 0.0 {
        let volume = det(&system.box_);
        let pairs = f64::from(concentration * volume) * AVOGADRO / 1e24;
        let pairs = i64::from(count(pairs.round_ties_even() as i64)?);
        (num_p, num_n) = ((pairs * n).abs(), (pairs * p).abs());
    }
    if neutral {
        let mut excess = num_p * p + num_n * n + charge.round_ties_even() as i64;
        let divisor = {
            let (mut a, mut b) = (p.abs(), n.abs());
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let refused =
            || invalid(format!("Can't neutralize this system using -nq {n} and -pq {p}.\n"));
        if divisor == 0 || excess % divisor != 0 {
            return Err(refused());
        }
        while excess != 0 {
            // GROMACS adds ions that do not help without end.
            if if excess < 0 { p <= 0 } else { n >= 0 } {
                let sign = if excess < 0 { "positive" } else { "negative" };
                return Err(invalid(format!("Only {sign} ions can neutralize this system")));
            }
            if excess < 0 {
                let more = (-excess + p - 1) / p;
                num_p += more;
                excess += more * p;
            } else {
                let more = (excess - n - 1) / -n;
                num_n += more;
                excess += more * n;
            }
        }
    }
    positive.count = count(num_p)?;
    negative.count = count(num_n)?;
    Ok(())
}

/// The molecules of the solvent: the first atom, and the numbers of atoms in a molecule and of
/// molecules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Solvent {
    start: usize,
    /// Atoms in a molecule.
    pub size: usize,
    /// How many molecules there are.
    pub molecules: usize,
}

impl Solvent {
    /// Molecules that are as large as the first residue of the group.
    ///
    /// # Errors
    /// The atoms of the group do not follow each other, or do not make up whole molecules, or
    /// do not exist.
    pub fn new(system: &Configuration, group: &IndexGroup) -> GmxResult<Self> {
        let list = &group.atoms;
        for (i, pair) in list.windows(2).enumerate() {
            if i64::from(pair[1]) != i64::from(pair[0]) + 1 {
                return Err(invalid(format!(
                    "The solvent group {} is not continuous: index[{}]={}, index[{}]={}",
                    group.name,
                    i + 1,
                    i64::from(pair[0]) + 1,
                    i + 2,
                    i64::from(pair[1]) + 1
                )));
            }
        }
        group.check(system.atoms.len())?;
        let start = list.first().map_or(0, |a| *a as usize);
        let atoms = &system.atoms.atom[start..start + list.len()];
        let same = atoms.windows(2).take_while(|a| a[0].resind == a[1].resind).count();
        let size = 1 + same;
        if !list.len().is_multiple_of(size) {
            return Err(invalid(format!(
                "Your solvent group size ({}) is not a multiple of {size}",
                list.len()
            )));
        }
        Ok(Self { start, size, molecules: list.len() / size })
    }

    fn atoms(&self, molecule: usize) -> std::ops::Range<usize> {
        let first = self.start + self.size * molecule;
        first..first + self.size
    }
}

/// Puts ions in the place of molecules of the solvent, at least `distance` (nm) from all other
/// atoms and ions. The positive ions, and then the negative ones, follow the solvent that
/// stays.
///
/// # Errors
/// There are not enough molecules, or not enough that are far from the rest.
pub fn add_ions(
    system: &mut Configuration,
    solvent: Solvent,
    ions: [&Ion; 2],
    distance: f32,
    seed: i32,
    log: &mut Vec<String>,
) -> GmxResult<()> {
    let (num_p, num_n) = match ions.map(|i| usize::try_from(i.count)) {
        [Ok(p), Ok(n)] if p + n <= solvent.molecules => (p, n),
        _ => return Err(invalid("Not enough solvent for adding ions")),
    };
    let atoms = &mut system.atoms;
    let pbc = Pbc::new(system.pbc_type, &system.box_)?;
    let end = solvent.start + solvent.size * solvent.molecules;
    let mut others: Vec<usize> = (0..solvent.start).chain(end..atoms.len()).collect();
    let mut order: Vec<usize> = (0..solvent.molecules).collect();
    shuffle(
        &mut order,
        &mut DefaultRandomEngine::new(i64::from(seed) as u64, RandomDomain::Other),
    )?;

    // insert_ion
    let mut replaced = vec![None; solvent.molecules];
    for (kind, ion) in ions.into_iter().enumerate() {
        for _ in 0..ion.count {
            let is_close = |molecule: usize| {
                let close = |a: &usize, b: usize| {
                    norm2(pbc.dx(system.x[*a], system.x[b])) < distance * distance
                };
                distance > 0.0
                    && others.iter().any(|a| solvent.atoms(molecule).any(|b| close(a, b)))
            };
            let molecule = loop {
                let last = order.pop().ok_or_else(|| invalid("No more replaceable solvent!"))?;
                if !is_close(last) {
                    break last;
                }
            };
            let first = solvent.atoms(molecule).start;
            log.push(format!(
                "Replacing solvent molecule {molecule} (atom {first}) with {}",
                ion.name
            ));
            others.push(first);
            replaced[molecule] = Some(kind);
            atoms.atom[solvent.atoms(molecule)].iter_mut().for_each(|a| a.q = 0.0);
            atoms.atom[first].q = ion.charge as f32;
        }
    }

    // sort_ions
    if num_p + num_n == 0 {
        return Ok(());
    }
    let old = system.x.clone();
    let mut to = solvent.start;
    for molecule in (0..solvent.molecules).filter(|m| replaced[*m].is_none()) {
        for from in solvent.atoms(molecule) {
            system.x[to] = old[from];
            to += 1;
        }
    }
    let first_atom = to;
    let first_residue = atoms.atom[first_atom].resind;
    let mut next = [0, num_p];
    for (molecule, kind) in replaced.iter().enumerate() {
        let Some(kind) = *kind else { continue };
        let (to, residue) = (first_atom + next[kind], first_residue + next[kind] as i32);
        next[kind] += 1;
        system.x[to] = old[solvent.atoms(molecule).start];
        ions[kind].atom_name().clone_into(&mut atoms.atomname[to]);
        atoms.atom[to].resind = residue;
        let residue = usize::try_from(residue).ok().and_then(|r| atoms.resinfo.get_mut(r));
        let residue = residue.ok_or_else(|| GmxError::Internal("no such residue".into()))?;
        residue.name.clone_from(&ions[kind].name);
    }
    let gone = first_atom + num_p + num_n..end;
    system.x.drain(gone.clone());
    atoms.atom.drain(gone.clone());
    atoms.atomname.drain(gone);
    Ok(())
}

/// The topology with the ions in its list of molecules in place of molecules of the solvent
/// (`update_topol`).
///
/// # Errors
/// The last line for the solvent does not have enough molecules, or there is none.
pub fn update_topology(
    text: &[u8],
    name: &str,
    solvent: &str,
    ions: [&Ion; 2],
    log: &mut Vec<String>,
) -> GmxResult<Vec<u8>> {
    /// The buffer that upstream reads lines to.
    const LONGEST: usize = 4095;
    if text.contains(&0) {
        return Err(invalid(format!("{name} is not a text file")));
    }
    let added = i64::from(ions[0].count) + i64::from(ions[1].count);
    let mut out = Vec::new();
    let mut molecules: Vec<&[u8]> = Vec::new();
    let mut found = None;
    let mut last = -1i32;
    let mut in_molecules = false;
    let lines = text.split_inclusive(|b| *b == b'\n').flat_map(|l| l.chunks(LONGEST));
    for line in lines {
        let without_end = line.strip_suffix(b"\n").unwrap_or(line);
        let start = without_end.iter().position(|b| !(b.is_ascii_whitespace() || *b == 0x0b));
        let content = &without_end[start.unwrap_or(without_end.len())..];
        if let Some(header) = content.strip_prefix(b"[") {
            if let Some(header) = trim(header).strip_suffix(b"]") {
                in_molecules = trim(header).eq_ignore_ascii_case(b"molecules");
            }
            out.extend_from_slice(line);
        } else if in_molecules {
            let mut scan = Scan::new(line);
            if scan.word().is_some_and(|w| w.eq_ignore_ascii_case(solvent)) {
                found = Some(molecules.len());
                last = scan.int().unwrap_or(last);
            }
            molecules.push(line);
        } else {
            out.extend_from_slice(line);
        }
    }
    let Some(found) = found else {
        return Err(invalid(format!(
            "No line with moleculetype '{solvent}' found the [ molecules ] section of file \
             '{name}'"
        )));
    };
    if i64::from(last) < added {
        return Err(invalid(format!(
            "The last entry for moleculetype '{solvent}' in the [ molecules ] section of file \
             '{name}' has less solvent molecules ({last}) than were replaced ({added})"
        )));
    }
    for (i, line) in molecules.into_iter().enumerate() {
        if i != found {
            out.extend_from_slice(line);
            continue;
        }
        log.push(format!(
            "Replacing {added} solute molecules in topology file ({name})  by {} {} and {} {} \
             ions.",
            ions[0].count, ions[0].name, ions[1].count, ions[1].name
        ));
        let rest = i64::from(last) - added;
        if rest > 0 {
            out.extend(format!("{solvent:<10}  {rest}\n").into_bytes());
        }
        for ion in ions.iter().filter(|i| i.count > 0) {
            out.extend(format!("{:<15}  {}\n", ion.name, ion.count).into_bytes());
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn ion(name: &str, count: i32, charge: i32) -> Ion {
        Ion { name: name.into(), count, charge }
    }

    #[test]
    fn atoms_have_names_without_charges() {
        for (name, atom) in
            [("NA", "NA"), ("CU2+", "CU"), ("K+", "K+"), ("CL-1-", "CL"), ("2+", "2+")]
        {
            assert_eq!(ion(name, 1, 1).atom_name(), atom);
        }
    }

    #[test]
    fn topologies_get_the_ions() {
        let (na, cl) = (ion("NA", 2, 1), ion("CL", 1, -1));
        let update = |text: &str| {
            let out = update_topology(text.as_bytes(), "a.top", "SOL", [&na, &cl], &mut Vec::new());
            out.map(|o| String::from_utf8(o).unwrap())
        };
        let text = "#include \"x\"\n[ molecules ]\n; a\nSOL 5\nA 1\n sol\t9 ; b\n";
        let expected = "#include \"x\"\n[ molecules ]\n; a\nSOL 5\nA 1\n\
                        SOL         6\nNA               2\nCL               1\n";
        assert_eq!(update(text).unwrap(), expected);
        // Without solvent left there is no line for it.
        assert!(!update("[molecules]\nSOL 3\n").unwrap().contains("SOL"));
        // Lines of other sections come first (finding F-105).
        let text = "[ molecules ]\nSOL 4\n[ other ]\n1 2\n";
        assert!(update(text).unwrap().starts_with("[ molecules ]\n[ other ]\n1 2\nSOL"));
        for text in ["", "[ molecules ]\nSOL 2\n", "SOL 9\n", "[ molecules ]\nSOL\n", "\0"] {
            assert!(update(text).is_err(), "{text}");
        }
    }
}
