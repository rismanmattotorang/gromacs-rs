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
// Ported from: src/gromacs/fileio/confio.cpp @ ee69e670
// Ported from: src/gromacs/topology/chainid.cpp @ ee69e670
// Ported from: src/gromacs/topology/atomsbuilder.cpp @ ee69e670
//! A structure with all that the tools for preparing systems change and write.
//!
//! # Differences from GROMACS
//! * mmCIF and ESPResSo files are not implemented.

use std::path::Path;

use gmx_core::pbc::PbcType;
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::atom_properties::AtomProperties;
use gmx_io::ctext::is_space;
use gmx_io::g96::{self, G96Frame};
use gmx_io::gro::{self, GroAtom};
use gmx_io::pdb::{self, PdbAtom, PdbModel, PdbResidue, PdbWriteOptions};
use gmx_io::tpr::{self, Tpr};
use gmx_topology::atoms::{Atom, ResInfo};
use gmx_topology::{Atoms, Mtop};

use crate::groups::all_atoms;
use crate::structure::{extension, read_file};
use crate::system_checks::periodicity;

/// The chain that a residue belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chain {
    /// Its letter or digit, or a blank.
    pub id: u8,
    /// Its number.
    pub number: i32,
}

/// The number of the next residue; none, for its own, after -2: GROMACS has -1 for that.
fn number_after(nr: i32) -> Option<i32> {
    Some(nr.wrapping_add(1)).filter(|n| *n != -1)
}

/// A structure.
#[derive(Debug, Clone)]
pub struct Configuration {
    /// The title.
    pub title: String,
    /// The atoms and their residues, with the numbers that they have in files.
    pub atoms: Atoms,
    /// The chain of each residue.
    pub chains: Vec<Chain>,
    /// What else a PDB file says of each atom; the names, residues and elements in here are
    /// not used.
    pub pdb: Option<Vec<PdbAtom>>,
    /// The positions (nm).
    pub x: Vec<RVec>,
    /// The velocities (nm/ps), if known.
    pub v: Option<Vec<RVec>>,
    /// In which directions the system is periodic.
    pub pbc_type: PbcType,
    /// The box vectors (nm).
    pub box_: Matrix3,
}

/// Gives molecules of at least 15 atoms the letters and digits as names of chains, unless
/// there is only one (`tpx_make_chain_identifiers`).
fn chains(mtop: &Mtop) -> Vec<Chain> {
    const LEAST_ATOMS: usize = 15;
    let mut ids = (b'A'..=b'Z').chain(b'a'..=b'z').chain(b'0'..=b'9');
    let mut out: Vec<Chain> = Vec::new();
    let mut number = 0;
    for block in &mtop.molblock {
        let kind = usize::try_from(block.type_).ok().and_then(|t| mtop.moltype.get(t));
        let Some(kind) = kind else { continue };
        for _ in 0..block.nmol {
            let id = if kind.atoms.len() >= LEAST_ATOMS { ids.next() } else { None };
            let chain = Chain { id: id.unwrap_or(b' '), number };
            out.extend(std::iter::repeat_n(chain, kind.atoms.resinfo.len()));
            number += 1;
        }
    }
    if ids.next() == Some(b'B') {
        out.iter_mut().for_each(|c| c.id = b' ');
    }
    out
}

impl Configuration {
    /// A structure without atoms, which has no box yet.
    #[must_use]
    pub fn empty(title: &str) -> Self {
        Self {
            title: title.to_owned(),
            atoms: Atoms::default(),
            chains: Vec::new(),
            pdb: None,
            x: Vec::new(),
            v: None,
            pbc_type: PbcType::Unset,
            box_: Matrix3::default(),
        }
    }

    /// The structure in a run input file (`read_tps_conf`).
    ///
    /// # Errors
    /// The file has no topology or no positions.
    pub fn from_run_input(input: Tpr) -> GmxResult<Self> {
        let missing = |what: &str| GmxError::InvalidInput(format!("The run input has no {what}"));
        let mtop = input.mtop.ok_or_else(|| missing("topology"))?;
        let x = input.state.x.ok_or_else(|| missing("positions"))?;
        let mut atoms = all_atoms(&mtop)?;
        if atoms.len() != x.len() {
            return Err(missing("positions for some of the atoms"));
        }
        for (atom, (number, _)) in atoms.atom.iter().zip(mtop.residue_of_atoms()) {
            let residue = usize::try_from(atom.resind).ok();
            if let Some(residue) = residue.and_then(|r| atoms.resinfo.get_mut(r)) {
                residue.nr = number;
            }
        }
        Ok(Self {
            title: mtop.name.clone(),
            chains: chains(&mtop),
            pdb: None,
            atoms,
            x,
            v: input.state.v,
            pbc_type: periodicity(input.pbc_type),
            box_: input.state.box_,
        })
    }

    /// Reads a structure file (`readConfAndAtoms`). Velocities that the file lacks are zero.
    ///
    /// # Errors
    /// The file cannot be read, or its format is not known or not implemented.
    pub fn read(path: &Path) -> GmxResult<Self> {
        let data = read_file(path)?;
        let plain = |title, list: Vec<GroAtom>, x: Vec<RVec>, v, box_| -> GmxResult<Self> {
            let mut atoms = Atoms::default();
            let mut last: Option<(i32, String)> = None;
            for a in list {
                let is_new = last.as_ref().is_none_or(|(nr, name)| {
                    // Files of the format G96 have names that change within residues.
                    *nr != a.resnr || (extension(path) == "gro" && *name != a.resname)
                });
                if is_new {
                    last = Some((a.resnr, a.resname.clone()));
                    atoms.resinfo.push(ResInfo { name: a.resname, nr: a.resnr, ic: b' ' });
                }
                let resind = i32::try_from(atoms.resinfo.len() - 1);
                let resind = resind.map_err(|_| GmxError::Range("too many residues".into()))?;
                atoms.atom.push(Atom { resind, ..Atom::default() });
                atoms.atomname.push(a.name);
            }
            Ok(Self {
                title,
                chains: vec![Chain { id: b' ', number: 0 }; atoms.resinfo.len()],
                atoms,
                pdb: None,
                x,
                v: Some(v),
                pbc_type: PbcType::Unset,
                box_,
            })
        };
        let still = |n: usize| vec![[0.0; 3]; n];
        match extension(path).as_str() {
            "gro" => {
                let f = gro::read_conf(&data)?;
                plain(f.title, f.atoms, f.x, f.v, f.box_)
            }
            "g96" => {
                let (title, f) = g96::read_conf(&data)?;
                let n = f.x.len();
                // Positions without names.
                let unnamed = || GroAtom { resnr: 0, resname: String::new(), name: String::new() };
                let atoms = f.atoms.unwrap_or_else(|| vec![unnamed(); n]);
                let v = f.v.unwrap_or_else(|| still(n));
                plain(title, atoms, f.x, v, f.box_.unwrap_or_default())
            }
            "pdb" => Self::from_pdb(pdb::read_conf(&data)?),
            // As in GROMACS, without what only this format has, such as occupancies.
            "ent" | "brk" => Ok(Self { pdb: None, ..Self::from_pdb(pdb::read_conf(&data)?)? }),
            "tpr" => {
                let mut this = Self::from_run_input(tpr::read_without_inputrec(&data)?)?;
                let n = this.x.len();
                this.v.get_or_insert_with(|| still(n));
                Ok(this)
            }
            "cif" | "esp" => {
                Err(GmxError::NotImplemented(format!("Reading {} as a structure", path.display())))
            }
            _ => Err(GmxError::InvalidInput(format!(
                "The name of {} is not that of a structure file",
                path.display()
            ))),
        }
    }

    /// As [`read`](Self::read), but the molecules of run input files are not named as chains
    /// (`readConfAndTopology`).
    ///
    /// # Errors
    /// As there.
    pub fn read_without_chains(path: &Path) -> GmxResult<Self> {
        let mut this = Self::read(path)?;
        if extension(path) == "tpr" {
            this.chains.iter_mut().for_each(|c| c.id = b' ');
        }
        Ok(this)
    }

    fn from_pdb(m: PdbModel) -> GmxResult<Self> {
        let mut atoms = Atoms::default();
        for a in &m.atoms {
            let resind = i32::try_from(a.residue);
            let resind = resind.map_err(|_| GmxError::Range("too many residues".into()))?;
            atoms.atom.push(Atom { resind, elem: a.element.clone(), ..Atom::default() });
            atoms.atomname.push(a.name.clone());
        }
        let info =
            |r: &PdbResidue| ResInfo { name: r.name.clone(), nr: r.number, ic: r.insertion_code };
        atoms.resinfo = m.residues.iter().map(info).collect();
        let chain = |r: &PdbResidue| Chain { id: r.chain_id, number: r.chain_number };
        Ok(Self {
            title: m.title,
            chains: m.residues.iter().map(chain).collect(),
            atoms,
            pdb: Some(m.atoms),
            v: Some(vec![[0.0; 3]; m.x.len()]),
            x: m.x,
            pbc_type: m.pbc_type,
            box_: m.box_,
        })
    }

    /// Finds the elements of the atoms of a PDB file from the columns of their names
    /// (`get_pdb_atomnumber`), with the database of [`Property::Element`].
    ///
    /// [`Property::Element`]: gmx_io::atom_properties::Property::Element
    pub fn guess_elements(&mut self, elements: &AtomProperties) {
        let number = |name: &[u8]| elements.get("???", &String::from_utf8_lossy(name));
        for (atom, info) in self.atoms.atom.iter_mut().zip(self.pdb.iter().flatten()) {
            let name = info.column_name.as_bytes();
            let mut found = None;
            // Names of elements with two letters start in the first column.
            if let Some(first) = name.first().filter(|c| **c != b' ')
                && !name.get(2).is_some_and(u8::is_ascii_digit)
            {
                let second = name.get(1).map(u8::to_ascii_lowercase);
                let two: Vec<u8> = std::iter::once(*first).chain(second).collect();
                found = number(&two);
            }
            let is_other = |c: &&u8| is_space(**c) || c.is_ascii_digit();
            let letter = || name.iter().find(|c| !is_other(c));
            let found = found.or_else(|| number(letter().map_or(&[][..], std::slice::from_ref)));
            let found = found.map(|n| n.round_ties_even() as i32);
            if let Some(number) = found {
                atom.atomnumber = number;
            }
            let element = found.and_then(|n| elements.name_of_number(n)).unwrap_or_default();
            atom.elem = element.chars().take(3).collect();
        }
    }

    /// Whether two atoms are in different residues.
    pub(crate) fn is_other_residue(&self, a: usize, b: usize) -> bool {
        self.atoms.atom[a].resind != self.atoms.atom[b].resind
    }

    /// Adds the atoms of another structure. Their residues get the numbers that follow
    /// (`AtomsBuilder::mergeAtoms`). If only one of the two has velocities, there are none.
    ///
    /// # Errors
    /// `Range` for too many residues, `Internal` for atoms without one.
    pub fn append(&mut self, other: &Self) -> GmxResult<()> {
        let mut next = self.atoms.resinfo.last().and_then(|r| number_after(r.nr));
        for i in 0..other.atoms.len() {
            if i == 0 || other.is_other_residue(i, i - 1) {
                let from = other.residue(i)?;
                let mut info = other.atoms.resinfo[from].clone();
                info.nr = next.unwrap_or(info.nr);
                next = number_after(info.nr);
                self.atoms.resinfo.push(info);
                self.chains.push(other.chains[from]);
            }
            let mut atom = other.atoms.atom[i].clone();
            atom.resind = i32::try_from(self.atoms.resinfo.len() - 1)
                .map_err(|_| GmxError::Range("too many residues".into()))?;
            self.atoms.atom.push(atom);
        }
        self.atoms.atomname.extend_from_slice(&other.atoms.atomname);
        if let Some(pdb) = &mut self.pdb {
            match &other.pdb {
                Some(other) => pdb.extend_from_slice(other),
                None => pdb.resize(self.atoms.atom.len(), PdbAtom::default()),
            }
        }
        self.x.extend_from_slice(&other.x);
        match (&mut self.v, &other.v) {
            (Some(v), Some(other)) => v.extend_from_slice(other),
            (v, _) => *v = None,
        }
        Ok(())
    }

    /// Marks all atoms of the residue of an atom, or takes the marks away
    /// (`AtomsRemover::markResidue`).
    pub fn mark_residue(&self, marks: &mut [bool], atom: usize, is_marked: bool) {
        let mut first = atom;
        while first > 0 && !self.is_other_residue(first - 1, atom) {
            first -= 1;
        }
        for i in (first..self.atoms.len()).take_while(|i| !self.is_other_residue(*i, atom)) {
            marks[i] = is_marked;
        }
    }

    /// Removes the marked atoms and the residues that are empty then. The other residues get
    /// numbers without gaps, from that of the first one that is left
    /// (`AtomsRemover::removeMarkedAtoms`).
    ///
    /// # Errors
    /// `Internal` for atoms without a residue.
    pub fn remove_marked(&mut self, marks: &[bool]) -> GmxResult<()> {
        let keep: Vec<usize> = (0..self.atoms.len()).filter(|i| !marks[*i]).collect();
        let pdb = self.pdb.as_ref().map(|p| keep.iter().map(|i| p[*i].clone()).collect());
        let mut out = self.with_atoms(&keep, keep.iter().map(|i| self.x[*i]).collect())?;
        out.pdb = pdb;
        *self = out;
        Ok(())
    }

    /// A structure of some of the atoms, in this order and with these positions, without what
    /// is only in PDB files. Its residues get the numbers from that of the first one on.
    ///
    /// # Errors
    /// `Internal` for atoms without a residue, `Range` for too many residues.
    pub(crate) fn with_atoms(&self, list: &[usize], x: Vec<RVec>) -> GmxResult<Self> {
        let mut atoms = Atoms::default();
        let mut chains = Vec::new();
        let mut next = None;
        for (n, &i) in list.iter().enumerate() {
            // The same residue can come twice in a row.
            if n == 0 || i <= list[n - 1] || self.is_other_residue(i, list[n - 1]) {
                let from = self.residue(i)?;
                let info = &self.atoms.resinfo[from];
                let nr = next.unwrap_or(info.nr);
                next = number_after(nr);
                atoms.resinfo.push(ResInfo { nr, ..info.clone() });
                chains.push(self.chains[from]);
            }
            let resind = i32::try_from(atoms.resinfo.len() - 1)
                .map_err(|_| GmxError::Range("too many residues".into()))?;
            atoms.atom.push(Atom { resind, ..self.atoms.atom[i].clone() });
            atoms.atomname.push(self.atoms.atomname[i].clone());
        }
        Ok(Self {
            title: self.title.clone(),
            atoms,
            chains,
            pdb: None,
            x,
            v: self.v.as_ref().map(|v| list.iter().map(|i| v[*i]).collect()),
            pbc_type: self.pbc_type,
            box_: self.box_,
        })
    }

    /// The name of the residue of an atom.
    ///
    /// # Errors
    /// `Internal` for atoms without a residue.
    pub fn residue_name(&self, atom: usize) -> GmxResult<&str> {
        Ok(&self.atoms.resinfo[self.residue(atom)?].name)
    }

    /// The residue of an atom.
    pub(crate) fn residue(&self, atom: usize) -> GmxResult<usize> {
        let residue = usize::try_from(self.atoms.atom[atom].resind).ok();
        residue
            .filter(|r| *r < self.atoms.resinfo.len())
            .ok_or_else(|| GmxError::Internal("an atom without a residue".into()))
    }

    /// The content of a structure file in the format that the name says (`write_sto_conf`).
    ///
    /// # Errors
    /// The format is not known or not implemented, or the numbers of atoms do not fit.
    pub fn to_file(&self, name: &Path) -> GmxResult<Vec<u8>> {
        self.to_file_of(name, None)
    }

    /// As [`to_file`](Self::to_file) with only the atoms of a group, in its order
    /// (`write_sto_conf_indexed`).
    ///
    /// # Errors
    /// As there, and `InconsistentInput` for atoms that do not exist.
    pub fn to_file_of(&self, name: &Path, group: Option<&[usize]>) -> GmxResult<Vec<u8>> {
        let all: Vec<usize>;
        let format = extension(name);
        // In the format G96 GROMACS writes all atoms for a group without any.
        let group = group.filter(|g| !g.is_empty() || format != "g96");
        let list = if let Some(group) = group {
            if group.iter().any(|i| *i >= self.atoms.len()) {
                return Err(GmxError::InconsistentInput("a group with unknown atoms".into()));
            }
            group
        } else {
            all = (0..self.atoms.len()).collect();
            &all
        };
        let simple = || -> GmxResult<Vec<GroAtom>> {
            let atom = |i: &usize| {
                let residue = &self.atoms.resinfo[self.residue(*i)?];
                Ok(GroAtom {
                    resnr: residue.nr,
                    resname: residue.name.clone(),
                    name: self.atoms.atomname[*i].clone(),
                })
            };
            list.iter().map(atom).collect()
        };
        let pick = |x: &[RVec]| -> Vec<RVec> { list.iter().map(|i| x[*i]).collect() };
        let (x, v) = (pick(&self.x), self.v.as_deref().map(pick));
        match format.as_str() {
            "gro" => {
                let mut out = String::new();
                let (atoms, box_) = (simple()?, &self.box_);
                gro::write_conf_of(&mut out, &self.title, &atoms, list, &x, v.as_deref(), box_)?;
                Ok(out.into_bytes())
            }
            "g96" => {
                let mut out = String::new();
                let atoms = Some(simple()?);
                let frame = G96Frame { step_time: None, atoms, x, v, box_: Some(self.box_) };
                g96::write_conf(&mut out, &self.title, &frame)?;
                Ok(out.into_bytes())
            }
            "pdb" | "ent" | "brk" => {
                let mut out = Vec::new();
                let options = PdbWriteOptions { atoms: group, ..PdbWriteOptions::default() };
                pdb::write_model(&mut out, &self.to_pdb()?, &options)?;
                Ok(out)
            }
            "cif" | "esp" => {
                Err(GmxError::NotImplemented(format!("Writing {} as a structure", name.display())))
            }
            _ => Err(GmxError::InvalidInput(format!(
                "The name of {} is not that of a structure file",
                name.display()
            ))),
        }
    }

    /// The structure as a model for a PDB file.
    ///
    /// # Errors
    /// `Internal` for atoms without a residue.
    pub fn to_pdb(&self) -> GmxResult<PdbModel> {
        let atom = |i: usize| {
            Ok(PdbAtom {
                name: self.atoms.atomname[i].clone(),
                residue: self.residue(i)?,
                element: self.atoms.atom[i].elem.clone(),
                ..self.pdb.as_ref().map_or_else(PdbAtom::default, |p| p[i].clone())
            })
        };
        let residue = |(r, c): (&ResInfo, &Chain)| PdbResidue {
            name: r.name.clone(),
            number: r.nr,
            insertion_code: r.ic,
            chain_id: c.id,
            chain_number: c.number,
        };
        Ok(PdbModel {
            title: self.title.clone(),
            atoms: (0..self.atoms.len()).map(atom).collect::<GmxResult<_>>()?,
            residues: self.atoms.resinfo.iter().zip(&self.chains).map(residue).collect(),
            x: self.x.clone(),
            pbc_type: self.pbc_type,
            box_: self.box_,
            ..PdbModel::default()
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use gmx_topology::MolType;

    use super::*;

    /// A system with so many molecules of each number of atoms.
    fn system(kinds: &[(usize, i32)]) -> Mtop {
        let mut mtop = Mtop::default();
        for (i, (atoms, count)) in kinds.iter().enumerate() {
            let mut kind = MolType::default();
            kind.atoms.atom = vec![Atom::default(); *atoms];
            kind.atoms.resinfo = vec![ResInfo::default()];
            mtop.moltype.push(kind);
            mtop.molblock.push(gmx_topology::MolBlock {
                type_: i as i32,
                nmol: *count,
                ..Default::default()
            });
        }
        mtop
    }

    #[test]
    fn large_molecules_are_chains() {
        let ids = |kinds: &[(usize, i32)]| {
            let ids = chains(&system(kinds)).iter().map(|c| c.id).collect();
            String::from_utf8(ids).unwrap()
        };
        assert_eq!(ids(&[(15, 2), (14, 1), (20, 1)]), "AB C");
        // A single chain needs no name.
        assert_eq!(ids(&[(15, 1), (14, 2)]), "   ");
        assert_eq!(&ids(&[(15, 70)])[60..], "89        ");
    }

    #[test]
    fn residues_stay_together() {
        let water = Configuration::read(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../vendors/gromacs/share/top/spc216.gro"),
        )
        .unwrap();
        let mut two = water.clone();
        two.append(&water).unwrap();
        assert_eq!((two.atoms.len(), two.atoms.resinfo.len()), (1296, 432));
        assert_eq!(two.atoms.resinfo[431].nr, 432);
        let mut marks = vec![false; 1296];
        two.mark_residue(&mut marks, 4, true);
        assert_eq!(marks.iter().position(|m| *m), Some(3));
        two.remove_marked(&marks).unwrap();
        assert_eq!((two.atoms.len(), two.x.len(), two.chains.len()), (1293, 1293, 431));
        assert_eq!(two.x[3], water.x[6]);
        assert_eq!((two.atoms.resinfo[1].nr, two.atoms.atom[1292].resind), (2, 430));
    }
}
