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
// Ported from: src/gromacs/gmxpreprocess/gen_vsite.cpp @ ee69e670

//! Hydrogens and aromatic rings as virtual sites, with dummy masses where they are needed.
//!
//! # Differences from GROMACS
//! * More than four hydrogens, or than four other atoms, at one atom are an error, as is a
//!   ring of a histidine without an atom that stays; GROMACS writes past its arrays.
//! * If dummy masses would go to places that are taken, it is an error.

use std::f64::consts::PI;

use gmx_core::math::{add, cross, det, dot, norm2, scale, sub};
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_io::ctext::{is_space, strtod};
use gmx_io::index::ResidueTypes;
use gmx_io::pdb::is_hydrogen;
use gmx_topology::atoms::Atom;
use gmx_topology::{InteractionFunction, category};

use super::database::{BuildingBlock, ForceField, Words, equal_start, read_file};
use super::dialog::Dialog;
use super::invalid;
use super::model::{Model, ModelAtom, has_type};
use super::terms::{Term, Terms, find_entry};
use crate::types::{AtomTypes, NOT_SET};

use InteractionFunction as F;

const DEG2RAD: f64 = PI / 180.0;

/// The angles of a ring of six atoms.
const ANGLE6: f64 = DEG2RAD * 120.0;

fn d(v: f32) -> f64 {
    f64::from(v)
}

/// What a virtual site is made with (`VsiteTypeAndSign`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Site {
    /// The kind; a bond for a hydrogen with a constraint, and none for other atoms.
    pub function: Option<F>,
    /// Whether it is on the other side.
    pub is_mirrored: bool,
}

impl Site {
    fn new(function: F, is_mirrored: bool) -> Self {
        Self { function: Some(function), is_mirrored }
    }

    fn is_virtual(self) -> bool {
        self.function.is_some_and(|f| f.is(category::VIRTUAL_SITE))
    }
}

/// A group of hydrogens and the atom that they are at (`VirtualSiteConfiguration`).
#[derive(Debug, Clone)]
struct Group {
    /// The type of the atom.
    atom: String,
    is_planar: bool,
    num_hydrogens: usize,
    /// The type of the atom that it is bonded to.
    next: String,
    /// The type of the dummy masses.
    mass: String,
}

/// The geometry of a ring (`VirtualSiteTopology`).
#[derive(Debug, Clone)]
struct Ring {
    residue: String,
    bonds: Vec<([String; 2], f32)>,
    angles: Vec<([String; 3], f32)>,
}

/// What the `.vsd` files of a force field say.
#[derive(Debug, Clone, Default)]
struct Database {
    groups: Vec<Group>,
    rings: Vec<Ring>,
}

/// The sections of the files.
#[derive(Clone)]
enum Section {
    Group { num_hydrogens: usize },
    Ring(String),
}

impl Database {
    /// Reads a file (`read_vsite_database`).
    fn read(&mut self, text: &str) -> GmxResult<()> {
        let mut section = None;
        for line in text.lines() {
            let line = line.split(['\r', ';', '\0']).next().unwrap_or_default();
            let line = line.trim_matches(|c| u8::try_from(c).is_ok_and(is_space));
            if let Some(header) = line.strip_prefix('[') {
                let name = header.split(']').next().unwrap_or_default().trim();
                let name = name.to_ascii_uppercase();
                section = Some(match name.as_str() {
                    "CH3" | "NH3" => Section::Group { num_hydrogens: 3 },
                    "NH2" => Section::Group { num_hydrogens: 2 },
                    "HID" | "HISD" => Section::Ring("HISA".to_owned()),
                    "HIE" | "HISE" => Section::Ring("HISB".to_owned()),
                    "HIP" => Section::Ring("HISH".to_owned()),
                    "PHE" | "TYR" | "TRP" | "HISA" | "HISB" | "HISH" => Section::Ring(name),
                    _ => {
                        return Err(invalid(format!("Invalid directive {name} in vsite database")));
                    }
                });
                continue;
            }
            let words: Vec<String> = Words::new(line).collect();
            if words.is_empty() {
                continue;
            }
            if words.iter().take(4).any(|w| w.len() > 31) {
                return Err(invalid(format!("A word in the vsite database is too long: {line}")));
            }
            let number = |w: &str| strtod(w.as_bytes()).map_or(0.0, |v| v.0) as f32;
            match (&section, &words[..]) {
                (None, _) => {
                    return Err(invalid("First entry in vsite database must be a directive.\n"));
                }
                (Some(Section::Group { .. }), [atom, planar])
                    if planar.eq_ignore_ascii_case("planar") =>
                {
                    self.groups.push(Group {
                        atom: atom.clone(),
                        is_planar: true,
                        num_hydrogens: 2,
                        next: "0".to_owned(),
                        mass: "0".to_owned(),
                    });
                }
                (Some(Section::Group { num_hydrogens }), [atom, next, mass, ..]) => {
                    self.groups.push(Group {
                        atom: atom.clone(),
                        is_planar: false,
                        num_hydrogens: *num_hydrogens,
                        next: next.clone(),
                        mass: mass.clone(),
                    });
                }
                (Some(Section::Group { .. }), _) => {
                    return Err(invalid(format!(
                        "Not enough directives in vsite database line: {line}\n"
                    )));
                }
                (Some(Section::Ring(residue)), _) => {
                    if !self.rings.iter().any(|r| r.residue == *residue) {
                        self.rings.push(Ring {
                            residue: residue.clone(),
                            bonds: Vec::new(),
                            angles: Vec::new(),
                        });
                    }
                    // Also if a section comes twice, the lines count for the ring added last.
                    let Some(ring) = self.rings.last_mut() else { continue };
                    match &words[..] {
                        [a, b, v] => ring.bonds.push(([a.clone(), b.clone()], number(v))),
                        [a, b, c, v, ..] => {
                            ring.angles.push(([a.clone(), b.clone(), c.clone()], number(v)));
                        }
                        _ => {
                            return Err(invalid(format!(
                                "Need 3 or 4 values to specify bond/angle values in the vsite \
                                 database: {line}\n"
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn ring(&self, residue: &str) -> GmxResult<&Ring> {
        self.rings.iter().find(|r| r.residue == residue).ok_or_else(|| {
            invalid(format!(
                "No vsite information for residue {residue} found in vsite database.\n"
            ))
        })
    }
}

impl Ring {
    /// The length of a bond in nm (`get_ddb_bond`).
    fn bond(&self, a: &str, b: &str) -> GmxResult<f32> {
        let found = self.bonds.iter().find(|([x, y], _)| (x == a && y == b) || (x == b && y == a));
        found.map(|f| f.1).ok_or_else(|| {
            invalid(format!(
                "Couldnt find bond {a}-{b} for residue {} in vsite database.\n",
                self.residue
            ))
        })
    }

    /// An angle in radians (`get_ddb_angle`). As in GROMACS, the atoms in the file
    /// can also be in some other orders.
    fn angle(&self, a: &str, b: &str, c: &str) -> GmxResult<f32> {
        let found = self.angles.iter().find(|(names, _)| {
            let [x, y, z] = names.each_ref().map(String::as_str);
            [(x, y, z), (z, y, x), (y, x, z), (z, x, y)].contains(&(a, b, c))
        });
        found.map(|f| (DEG2RAD * d(f.1)) as f32).ok_or_else(|| {
            invalid(format!(
                "Couldnt find angle {a}-{b}-{c} for residue {} in vsite database.\n",
                self.residue
            ))
        })
    }
}

/// The atoms at the heavy atom of a hydrogen (`count_bonds`).
struct Center {
    atom: usize,
    hydrogens: Vec<usize>,
    others: Vec<usize>,
}

impl Center {
    fn find(model: &Model, bonds: &[Term], hydrogen: usize) -> GmxResult<Self> {
        let other = |t: &Term, i: usize| match t.atoms[..] {
            [a, b] if a == i => Some(b),
            [a, b] if b == i => Some(a),
            _ => None,
        };
        let atom = bonds
            .iter()
            .find_map(|t| other(t, hydrogen))
            .ok_or_else(|| invalid(format!("unbound hydrogen atom {}", hydrogen + 1)))?;
        let (hydrogens, others): (Vec<usize>, Vec<usize>) = bonds
            .iter()
            .filter_map(|t| other(t, atom))
            .partition(|i| is_hydrogen(&model.atoms[*i].name));
        if hydrogens.len() > 4 || others.len() > 4 {
            return Err(invalid(format!("Atom {} has too many bonds", atom + 1)));
        }
        Ok(Self { atom, hydrogens, others })
    }
}

/// The parameters of a site at `at` in the plane of three atoms (`calc_vsite3_param`).
fn plane_params(at: [f32; 2], i: [f32; 2], j: [f32; 2], k: [f32; 2]) -> [f32; 2] {
    let (dx_ij, dy_ij) = (j[0] - i[0], j[1] - i[1]);
    let (dx_ik, dy_ik) = (k[0] - i[0], k[1] - i[1]);
    let a = ((at[0] - i[0]) * dy_ik - dx_ik * (at[1] - i[1])) / (dx_ij * dy_ik - dx_ik * dy_ij);
    [a, (at[1] - i[1] - a * dy_ij) / dy_ik]
}

/// The atoms of the rings, in the order that the functions here use.
const PHE: [&str; 11] = ["CG", "CD1", "HD1", "CD2", "HD2", "CE1", "HE1", "CE2", "HE2", "CZ", "HZ"];
const TRP: [&str; 16] = [
    "CB", "CG", "CD1", "HD1", "CD2", "NE1", "HE1", "CE2", "CE3", "HE3", "CZ2", "HZ2", "CZ3", "HZ3",
    "CH2", "HH2",
];
const TYR: [&str; 12] =
    ["CG", "CD1", "HD1", "CD2", "HD2", "CE1", "HE1", "CE2", "HE2", "CZ", "OH", "HH"];
const HIS: [&str; 9] = ["CG", "ND1", "HD1", "CD2", "HD2", "CE1", "HE1", "NE2", "HE2"];

/// The third side of a triangle, with the angle in double precision (`cosrule`).
fn third_side(b: f32, c: f32, angle: f64) -> f32 {
    (d(b * b + c * c) - d(2.0 * b * c) * angle.cos()).sqrt() as f32
}

/// The same in single precision.
fn third_side_single(b: f32, c: f32, angle: f32) -> f32 {
    (b * b + c * c - 2.0 * b * c * angle.cos()).sqrt()
}

/// The work on a chain.
struct Builder<'a> {
    model: &'a mut Model,
    terms: &'a mut Terms,
    types: &'a AtomTypes,
    database: Database,
    /// What becomes of each atom.
    sites: Vec<Site>,
    /// New atoms, and their numbers among all atoms.
    new: Vec<(usize, ModelAtom)>,
    /// The new numbers of the old atoms.
    moved: Vec<usize>,
}

impl Builder<'_> {
    /// Atoms that interactions refer to by their new numbers have this added to them.
    fn shift(&self) -> usize {
        10 * self.model.atoms.len()
    }

    fn constrain(&mut self, i: usize, j: usize, length: f32) {
        self.terms[F::ConstraintsNoCoupling].push(Term::new(&[i, j], &[length]));
    }

    fn add_site3(&mut self, atoms: [usize; 4], params: [f32; 2]) {
        self.terms[F::VirtualSite3].push(Term::new(&atoms, &params));
    }

    /// Adds a site without parameters, which come from bonds later (`add_vsite3_atoms`).
    fn add_site(&mut self, f: F, atoms: &[usize], is_mirrored: bool) {
        let params: &[f32] = if is_mirrored { &[NOT_SET, -1.0] } else { &[] };
        self.terms[f].push(Term::new(atoms, params));
    }

    fn mass(&self, i: usize) -> f32 {
        self.model.atoms[i].atom.m
    }

    fn set_mass(&mut self, i: usize, mass: f32) {
        let atom = &mut self.model.atoms[i].atom;
        atom.m = mass;
        atom.m_b = mass;
    }

    /// Makes an atom of a ring a virtual site.
    fn make_virtual(&mut self, i: usize) {
        self.set_mass(i, 0.0);
        self.sites[i].function = Some(F::VirtualSite3);
    }

    /// The type and the mass of an atom that has a mass, or else of its entry in the building
    /// block with the name of its residue (`get_atype`, `get_amass`).
    fn entry(
        &self,
        i: usize,
        blocks: &[BuildingBlock],
        residue_types: &ResidueTypes,
    ) -> GmxResult<(usize, f32)> {
        let atom = &self.model.atoms[i];
        if atom.atom.m != 0.0 {
            return Ok((usize::from(atom.atom.type_), atom.atom.m));
        }
        let name = &self.model.residues[atom.residue()].info.name;
        let block = blocks.iter().find(|b| b.name.eq_ignore_ascii_case(name)).ok_or_else(|| {
            invalid(format!("Residue type '{name}' not found in residue topology database"))
        })?;
        let is_first = has_type(residue_types, name, "Protein") && atom.residue() == 0;
        let entry = block.atoms[find_entry(block, &atom.name, is_first)?].1;
        Ok((entry.type_, entry.mass))
    }

    fn mass_type(&self, name: &str) -> GmxResult<u16> {
        self.types.find(name).and_then(|t| u16::try_from(t).ok()).ok_or_else(|| {
            invalid(format!("Dummy mass type ({name}) not found in atom type database"))
        })
    }

    /// Puts dummy masses before atom `before`, and returns the number of the first one.
    fn insert(&mut self, before: usize, type_: u16, masses: &[(String, f32, RVec)]) -> usize {
        let first = before + self.new.len();
        let resind = self.model.atoms[before].atom.resind;
        for (k, (name, mass, x)) in masses.iter().enumerate() {
            let atom = Atom {
                m: *mass,
                m_b: *mass,
                type_,
                type_b: type_,
                resind,
                elem: "M".to_owned(),
                ..Atom::default()
            };
            self.new.push((first + k, ModelAtom { name: name.clone(), atom, altloc: b' ', x: *x }));
        }
        for (j, moved) in self.moved.iter_mut().enumerate().skip(before) {
            *moved = j + self.new.len();
        }
        first
    }

    /// Adds the sites for the hydrogens at an atom (`add_vsites`).
    fn add_hydrogen_sites(&mut self, center: &Center) -> GmxResult<()> {
        let Center { atom, hydrogens, others } = center;
        let (atom, num_others) = (*atom, others.len());
        for &h in hydrogens {
            let site = self.sites[h];
            let Some(f) = site.function else {
                return Err(GmxError::Internal(format!("Atom {} is no virtual site", h + 1)));
            };
            let need = |n: usize| {
                if num_others < n {
                    let name = f.info().name;
                    Err(invalid(format!(
                        "Not enough heavy atoms ({}) for {name} (min {})",
                        num_others + 1,
                        n + 1
                    )))
                } else {
                    Ok(())
                }
            };
            match f {
                F::Bonds => {
                    need(1)?;
                    self.constrain(h, others[0], NOT_SET);
                }
                F::VirtualSite3 | F::VirtualSite3FixedDistance | F::VirtualSite3Outside => {
                    need(2)?;
                    self.add_site(f, &[h, atom, others[0], others[1]], site.is_mirrored);
                }
                F::VirtualSite3FixedAngleDistance => {
                    need(1)?;
                    let more = others.get(1).copied().or_else(|| {
                        self.terms[F::Bonds].iter().find_map(|t| match t.atoms[..] {
                            [a, b] if a == others[0] && b != atom => Some(b),
                            [a, b] if b == others[0] && a != atom => Some(a),
                            _ => None,
                        })
                    });
                    let more = more.ok_or_else(|| {
                        invalid(format!("Unbound molecule part {}-{}", atom + 1, hydrogens[0] + 1))
                    })?;
                    self.add_site(f, &[h, atom, others[0], more], site.is_mirrored);
                }
                F::VirtualSite4FixedDistance | F::VirtualSite4FixedDistanceNormalization => {
                    need(3)?;
                    self.add_site(f, &[h, atom, others[0], others[1], others[2]], false);
                }
                _ => {
                    return Err(invalid(format!(
                        "can't use add_vsites for interaction function {}",
                        f.info().name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Makes a ring of six atoms from three of them (`gen_vsites_6ring`). `center` is where
    /// its centre of mass is, from the middle between `CE1` and `CE2` away from `CG`.
    fn make_ring6(&mut self, ats: &[usize], cc: f32, ch: f32, center: f32, has_z: bool) {
        const CG: usize = 0;
        const CE1: usize = 5;
        const CE2: usize = 7;
        const CZ: usize = 9;
        const HZ: usize = 10;
        let side = third_side(cc, cc, ANGLE6);
        self.constrain(ats[CG], ats[CE1], side);
        self.constrain(ats[CG], ats[CE2], side);
        self.constrain(ats[CE1], ats[CE2], side);

        let mut total = 0.0;
        for (i, &atom) in ats.iter().enumerate().take(if has_z { HZ + 1 } else { HZ }) {
            total += self.mass(atom);
            if ![CG, CE1, CE2].contains(&i) && (has_z || i != CZ) {
                self.make_virtual(atom);
            }
        }
        // The masses keep the centre of mass where it is.
        let x_cg = (d(-cc) + d(cc) * ANGLE6.cos()) as f32;
        let mass_cg = center * total / x_cg;
        let rest = total - mass_cg;
        self.set_mass(ats[CG], mass_cg);
        self.set_mass(ats[CE1], rest / 2.0);
        self.set_mass(ats[CE2], rest / 2.0);

        let half = (d(side) * (ANGLE6 * 0.5).sin()) as f32;
        let height = (d(cc) * (0.5 * ANGLE6).cos() + d(half)) as f32;
        let width = half * 2.0;
        let a = -ch / width;
        self.add_site3([ats[6], ats[CE1], ats[CE2], ats[CG]], [a, a]);
        self.add_site3([ats[8], ats[CE2], ats[CE1], ats[CG]], [a, a]);
        let a = height / width;
        self.add_site3([ats[1], ats[CE2], ats[CE1], ats[CG]], [a, a]);
        self.add_site3([ats[3], ats[CE1], ats[CE2], ats[CG]], [a, a]);
        if has_z {
            self.add_site3([ats[CZ], ats[CG], ats[CE1], ats[CE2]], [a, a]);
        }
        let a = (ch + height) / width;
        self.add_site3([ats[2], ats[CE2], ats[CE1], ats[CG]], [a, a]);
        self.add_site3([ats[4], ats[CE1], ats[CE2], ats[CG]], [a, a]);
        if has_z {
            self.add_site3([ats[HZ], ats[CG], ats[CE1], ats[CE2]], [a, a]);
        }
    }

    /// The centre of mass of the first atoms of a ring of six along its axis.
    fn ring6_center(&self, ats: &[usize], cc: f32, ch: f32, num_atoms: usize) -> f32 {
        let cos = ANGLE6.cos();
        let cg = (d(-cc) + d(cc) * cos) as f32;
        let hd = (d(-cc) + d(ch) * cos) as f32;
        let he = (0.0 - d(ch) * cos) as f32;
        let cz = (d(cc) * (0.5 * ANGLE6).cos()) as f32;
        let x = [cg, -cc, hd, -cc, hd, 0.0, he, 0.0, he, cz, cz + ch];
        let (mut center, mut total) = (0.0, 0.0);
        for (x, atom) in x.iter().zip(ats).take(num_atoms) {
            center += x * self.mass(*atom);
            total += self.mass(*atom);
        }
        center / total
    }

    /// `gen_vsites_phe`
    fn make_phe(&mut self, ats: &[usize]) -> GmxResult<()> {
        let ring = self.database.ring("PHE")?;
        let (cc, ch) = (ring.bond("CD1", "CE1")?, ring.bond("CD1", "HD1")?);
        let center = self.ring6_center(ats, cc, ch, PHE.len());
        self.make_ring6(ats, cc, ch, center, true);
        Ok(())
    }

    /// `gen_vsites_tyr`: the ring from three atoms, and its oxygen linked to two of them.
    fn make_tyr(&mut self, ats: &[usize]) -> GmxResult<()> {
        const CZ: usize = 9;
        const OH: usize = 10;
        const HH: usize = 11;
        let ring = self.database.ring("TYR")?;
        let (cc, ch) = (ring.bond("CD1", "CE1")?, ring.bond("CD1", "HD1")?);
        let (co, oh) = (ring.bond("CZ", "OH")?, ring.bond("OH", "HH")?);
        let angle = ring.angle("CZ", "OH", "HH")?;
        let center = self.ring6_center(ats, cc, ch, OH);
        self.make_ring6(ats, cc, ch, center, false);

        let (ce1, ce2) = (ats[5], ats[7]);
        let a = (0.5 * d(co) / (d(co) - d(cc) * ANGLE6.cos())) as f32;
        self.add_site3([ats[CZ], ats[OH], ce1, ce2], [a, a]);
        self.set_mass(ats[CZ], 0.0);
        let side = third_side(cc, cc, ANGLE6);
        let to_oxygen = third_side(cc, co, ANGLE6);
        self.constrain(ce1, ats[OH], to_oxygen);
        self.constrain(ce2, ats[OH], to_oxygen);

        // The hydrogen is a site between the oxygen and a mass at twice its distance, which
        // is kept at the angle by its distance to CG.
        let distance = 2.0 * oh;
        let mass = self.mass(ats[HH]) / 2.0;
        let oxygen = &mut self.model.atoms[ats[OH]].atom;
        oxygen.m += mass;
        oxygen.m_b += mass;
        self.set_mass(ats[HH], 0.0);
        let type_ = self.mass_type("MW")?;
        let x_h = self.model.atoms[ats[HH]].x;
        let x = add(scale(2.0, sub(x_h, self.model.atoms[ats[OH]].x)), x_h);
        let new = self.shift() + self.insert(ats[HH], type_, &[("MW1".to_owned(), mass, x)]);
        self.sites[ats[HH]].function = Some(F::VirtualSite2);
        let to_cg = (d(cc) * (0.5 * ANGLE6).cos() + d(side) * (ANGLE6 * 0.5).sin() + d(co)) as f32;
        self.constrain(ats[0], new, third_side_single(to_cg, distance, angle));
        self.constrain(ats[OH], new, distance);
        self.terms[F::VirtualSite2].push(Term::new(&[ats[HH], ats[OH], new], &[0.5]));
        Ok(())
    }

    /// `gen_vsites_trp`: both rings from a mass in each of them and `CB`.
    fn make_trp(&mut self, ats: &[usize]) -> GmxResult<()> {
        const N: usize = TRP.len();
        const WEIGHTS: [[f32; N]; 2] = [
            [0., 1., 1., 1., 0.5, 1., 1., 0.5, 0., 0., 0., 0., 0., 0., 0., 0.],
            [0., 0., 0., 0., 0.5, 0., 0., 0.5, 1., 1., 1., 1., 1., 1., 1., 1.],
        ];
        let ring = self.database.ring("TRP")?;
        let bond = |a, b| ring.bond(a, b);
        let angle = |a, b, c| ring.angle(a, b, c);
        let b_cd2_ce2 = bond("CD2", "CE2")?;
        let a_ne1_ce2_cd2 = angle("NE1", "CE2", "CD2")?;
        let a_ce2_cd2_cg = angle("CE2", "CD2", "CG")?;
        let a_cb_cg_cd2 = angle("CB", "CG", "CD2")?;
        let a_cd2_cg_cd1 = angle("CD2", "CG", "CD1")?;
        let a_ce2_cd2_ce3 = angle("CE2", "CD2", "CE3")?;
        let a_cd2_ce2_cz2 = angle("CD2", "CE2", "CZ2")?;
        let a_cd2_ce3_cz3 = angle("CD2", "CE3", "CZ3")?;
        let a_ce3_cz3_hz3 = angle("CE3", "CZ3", "HZ3")?;
        let a_cz2_ch2_hh2 = angle("CZ2", "CH2", "HH2")?;
        let a_ce2_cz2_hz2 = angle("CE2", "CZ2", "HZ2")?;
        let a_ce2_cz2_ch2 = angle("CE2", "CZ2", "CH2")?;
        let a_cg_cd1_hd1 = angle("CG", "CD1", "HD1")?;
        let a_he1_ne1_ce2 = angle("HE1", "NE1", "CE2")?;
        let a_cd2_ce3_he3 = angle("CD2", "CE3", "HE3")?;

        // Positions in a plane where CD2 and CE2 are on the y axis at the same distance from
        // the x axis.
        let from = |p: [f32; 2], sx: f32, sy: f32, r: f32, angle: f32| {
            [p[0] + sx * (r * angle.sin()), p[1] + sy * (r * angle.cos())]
        };
        // A difference of a half turn, in double precision.
        let turned = |a: f32, half: f64, b: f32| (d(a) + half - d(b)) as f32;
        let cd2 = [0.0, (-0.5 * d(b_cd2_ce2)) as f32];
        let ce2 = [0.0, (0.5 * d(b_cd2_ce2)) as f32];
        let ne1 = from(ce2, -1.0, -1.0, bond("NE1", "CE2")?, a_ne1_ce2_cd2);
        let cg = from(cd2, -1.0, 1.0, bond("CG", "CD2")?, a_ce2_cd2_cg);
        let cb = from(cg, -1.0, 1.0, bond("CB", "CG")?, turned(a_ce2_cd2_cg, PI, a_cb_cg_cd2));
        let to_cd1 = a_ce2_cd2_cg + a_cd2_cg_cd1;
        let cd1 = from(cg, -1.0, 1.0, bond("CG", "CD1")?, turned(to_cd1, -PI, 0.0));
        let ce3 = from(cd2, 1.0, 1.0, bond("CD2", "CE3")?, a_ce2_cd2_ce3);
        let cz2 = from(ce2, 1.0, -1.0, bond("CE2", "CZ2")?, a_cd2_ce2_cz2);
        let to_cz3 = a_ce2_cd2_ce3 + a_cd2_ce3_cz3;
        let cz3 = from(ce3, 1.0, 1.0, bond("CE3", "CZ3")?, turned(to_cz3, -PI, 0.0));
        let to_ch2 = a_cd2_ce2_cz2 + a_ce2_cz2_ch2;
        let ch2 = from(cz2, 1.0, -1.0, bond("CZ2", "CH2")?, turned(to_ch2, -PI, 0.0));
        let hd1 = from(cd1, -1.0, 1.0, bond("CD1", "HD1")?, to_cd1 - a_cg_cd1_hd1);
        let he1 =
            from(ne1, -1.0, -1.0, bond("NE1", "HE1")?, turned(a_ne1_ce2_cd2, PI, a_he1_ne1_ce2));
        let he3 =
            from(ce3, 1.0, 1.0, bond("CE3", "HE3")?, turned(a_ce2_cd2_ce3, PI, a_cd2_ce3_he3));
        let hz2 =
            from(cz2, 1.0, -1.0, bond("CZ2", "HZ2")?, turned(a_cd2_ce2_cz2, PI, a_ce2_cz2_hz2));
        // The angles of these two are each other's, as in GROMACS.
        let hz3 = from(cz3, 1.0, 1.0, bond("CZ3", "HZ3")?, to_ch2 - a_cz2_ch2_hh2);
        let hh2 = from(ch2, 1.0, -1.0, bond("CH2", "HH2")?, to_cz3 - a_ce3_cz3_hz3);
        let at: [[f32; 2]; N] =
            [cb, cg, cd1, hd1, cd2, ne1, he1, ce2, ce3, he3, cz2, hz2, cz3, hz3, ch2, hh2];

        let mut masses = [0.0_f32; 2];
        let mut centers = [[0.0_f32; 2]; 2];
        for i in 1..N {
            for j in 0..2 {
                masses[j] += WEIGHTS[j][i] * self.mass(ats[i]);
                for m in 0..2 {
                    centers[j][m] += at[i][m] * WEIGHTS[j][i] * self.mass(ats[i]);
                }
            }
        }
        for (center, mass) in centers.iter_mut().zip(masses) {
            *center = center.map(|c| c / mass);
        }
        let type_ = self.mass_type("MW")?;
        let x = |i: usize| self.model.atoms[ats[i]].x;
        let (to_cb, to_cd2) = (sub(x(0), x(1)), sub(x(4), x(1)));
        let place = |center| {
            let [a, b] = plane_params(center, cg, cb, cd2);
            add(add(scale(a, to_cb), scale(b, to_cd2)), x(1))
        };
        let new = [
            ("MW1".to_owned(), masses[0], place(centers[0])),
            ("MW2".to_owned(), masses[1], place(centers[1])),
        ];
        let m1 = self.shift() + self.insert(ats[0], type_, &new);
        let m2 = m1 + 1;
        let distance = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
        self.constrain(ats[0], m1, distance(centers[0], cb));
        self.constrain(ats[0], m2, distance(centers[1], cb));
        self.constrain(m1, m2, distance(centers[0], centers[1]));
        for &atom in &ats[1..] {
            self.make_virtual(atom);
        }
        for (i, at) in at.iter().enumerate() {
            if self.sites[ats[i]].function == Some(F::VirtualSite3) {
                let params = plane_params(*at, centers[0], centers[1], cb);
                self.add_site3([ats[i], m1, m2, ats[0]], params);
            }
        }
        Ok(())
    }

    /// `gen_vsites_his`: the ring from CG, CE1 and NE2.
    fn make_his(&mut self, ats: &[Option<usize>]) -> GmxResult<()> {
        let [Some(cg), Some(nd1), hd1, Some(cd2), hd2, Some(ce1), he1, Some(ne2), he2] = *ats
        else {
            return Err(invalid("A ring of a histidine is not complete"));
        };
        let name = match (hd1, he2) {
            (Some(_), Some(_)) => "HISH",
            (Some(_), None) => "HISA",
            (None, _) => "HISB",
        };
        let ring = self.database.ring(name)?;
        let b_nd1_ce1 = ring.bond("ND1", "CE1")?;
        let b_ce1_ne2 = ring.bond("CE1", "NE2")?;
        let b_cd2_ne2 = ring.bond("CD2", "NE2")?;
        let a_nd1_ce1_ne2 = ring.angle("ND1", "CE1", "NE2")?;
        let a_ce1_ne2_cd2 = ring.angle("CE1", "NE2", "CD2")?;
        let to_ce1 =
            third_side_single(ring.bond("CG", "ND1")?, b_nd1_ce1, ring.angle("CG", "ND1", "CE1")?);
        let to_ne2 =
            third_side_single(ring.bond("CG", "CD2")?, b_cd2_ne2, ring.angle("CG", "CD2", "NE2")?);

        // Positions where CE1 and NE2 are on the y axis, and CG on the x axis.
        let cos = (to_ce1 * to_ce1 + b_ce1_ne2 * b_ce1_ne2 - to_ne2 * to_ne2)
            / (2.0 * to_ce1 * b_ce1_ne2);
        let sin = (1.0 - cos * cos).sqrt();
        let from = |p: [f32; 2], sx: f32, sy: f32, r: f32, angle: f32| {
            [p[0] + sx * (r * angle.sin()), p[1] + sy * (r * angle.cos())]
        };
        let turned = |a: f32, b: f32| (d(a) + PI - d(b)) as f32;
        let x_ce1 = [0.0, cos * to_ce1];
        let x_ne2 = [0.0, x_ce1[1] - b_ce1_ne2];
        let x_cg = [-sin * to_ce1, 0.0];
        let x_nd1 = from(x_ce1, -1.0, -1.0, b_nd1_ce1, a_nd1_ce1_ne2);
        let x_cd2 = from(x_ne2, -1.0, 1.0, b_cd2_ne2, a_ce1_ne2_cd2);
        let hydrogen = |atom: Option<usize>, place: &dyn Fn() -> GmxResult<[f32; 2]>| {
            atom.map(|i| Ok((i, place()?))).transpose()
        };
        let hd1 = hydrogen(hd1, &|| {
            let bond = ring.bond("ND1", "HD1")?;
            let angle = turned(a_nd1_ce1_ne2, ring.angle("CE1", "ND1", "HD1")?);
            Ok(from(x_nd1, -1.0, -1.0, bond, angle))
        })?;
        let hd2 = hydrogen(hd2, &|| {
            let bond = ring.bond("CD2", "HD2")?;
            let angle = turned(a_ce1_ne2_cd2, ring.angle("NE2", "CD2", "HD2")?);
            Ok(from(x_cd2, -1.0, 1.0, bond, angle))
        })?;
        let he1 = hydrogen(he1, &|| {
            Ok(from(x_ce1, 1.0, -1.0, ring.bond("CE1", "HE1")?, ring.angle("NE2", "CE1", "HE1")?))
        })?;
        let he2 = hydrogen(he2, &|| {
            Ok(from(x_ne2, 1.0, 1.0, ring.bond("NE2", "HE2")?, ring.angle("CE1", "NE2", "HE2")?))
        })?;
        self.constrain(cg, ce1, to_ce1);
        self.constrain(cg, ne2, to_ne2);

        let (nd1, cd2) = ((nd1, x_nd1), (cd2, x_cd2));
        let all = [Some((cg, x_cg)), Some(nd1), hd1, Some(cd2), hd2, Some((ce1, x_ce1)), he1];
        let (mut total, mut center) = (0.0, [0.0; 2]);
        for (i, x) in all.into_iter().chain([Some((ne2, x_ne2)), he2]).flatten() {
            total += self.mass(i);
            for m in 0..2 {
                center[m] += x[m] * self.mass(i);
            }
            if ![cg, ce1, ne2].contains(&i) {
                self.make_virtual(i);
            }
        }
        let center = center.map(|c| c / total);
        let mass_cg = center[0] * total / x_cg[0];
        let rest = total - mass_cg;
        let mass_ce1 = (center[1] - x_ne2[1]) * rest / (x_ce1[1] - x_ne2[1]);
        self.set_mass(cg, mass_cg);
        self.set_mass(ce1, mass_ce1);
        self.set_mass(ne2, rest - mass_ce1);

        let (by_ce1, by_ne2) = (true, false);
        for (site, start) in [
            (he1, by_ce1),
            (he2, by_ne2),
            (Some(nd1), by_ne2),
            (Some(cd2), by_ce1),
            (hd1, by_ne2),
            (hd2, by_ce1),
        ] {
            let Some((i, x)) = site else { continue };
            let ((a, x_a), (b, x_b)) = if start == by_ce1 {
                ((ce1, x_ce1), (ne2, x_ne2))
            } else {
                ((ne2, x_ne2), (ce1, x_ce1))
            };
            self.add_site3([i, a, b, cg], plane_params(x, x_a, x_b, x_cg));
        }
        Ok(())
    }

    /// Makes the ring of a residue from virtual sites, if it has one. The atoms are looked
    /// for from atom `start` on.
    fn make_aromatic(&mut self, start: usize) -> GmxResult<()> {
        let r = self.model.atoms[start].residue();
        let residue = &self.model.residues[r].info;
        let kinds: [(&str, &[&str]); 4] =
            [("PHE", &PHE), ("TRP", &TRP), ("TYR", &TYR), ("HIS", &HIS)];
        let name = &residue.name;
        // A histidine has several names; the last letter may differ.
        let found = kinds.into_iter().find(|(kind, _)| {
            let n = if *kind == "HIS" { name.len().wrapping_sub(1) } else { name.len() };
            ["", "N", "C"].iter().any(|end| equal_start(name, &format!("{end}{kind}"), n))
        });
        let Some((kind, names)) = found else { return Ok(()) };
        let atoms = &self.model.atoms;
        let ats: Vec<Option<usize>> = names
            .iter()
            .map(|name| {
                (start..atoms.len())
                    .take_while(|i| atoms[*i].residue() == r)
                    .find(|i| atoms[*i].name.eq_ignore_ascii_case(name))
            })
            .collect();
        let all: Vec<usize> = ats.iter().copied().flatten().collect();
        let needed = if kind == "HIS" { names.len() - 3 } else { names.len() };
        if all.len() < needed {
            return Err(invalid(format!(
                "not enough atoms found ({}, need {needed}) in residue {name} {} while\n\
                 generating aromatics virtual site construction",
                all.len(),
                residue.nr
            )));
        }
        match kind {
            "PHE" => self.make_phe(&all),
            "TRP" => self.make_trp(&all),
            "TYR" => self.make_tyr(&all),
            _ => self.make_his(&ats),
        }
    }

    /// Makes the hydrogens at an atom virtual sites, and that atom too if they turn as a
    /// group.
    fn make_hydrogens(
        &mut self,
        hydrogen: usize,
        blocks: &[BuildingBlock],
        residue_types: &ResidueTypes,
        mass_factor: f32,
    ) -> GmxResult<()> {
        let mut center = Center::find(self.model, &self.terms[F::Bonds], hydrogen)?;
        let atom = center.atom;
        let hs = center.hydrogens.clone();
        let num_bonds = hs.len() + center.others.len();
        let type_name = self.types.get(self.entry(atom, blocks, residue_types)?.0)?.name.clone();
        let x = |i: usize| self.model.atoms[i].x;
        match (hs.len(), num_bonds) {
            // -O-H
            (1, 2) => self.sites[hydrogen].function = Some(F::Bonds),
            // =CH-, -NH- or =NH+-, which can also be a pyramid.
            (1, 3) => {
                let (a, b) = (sub(x(center.others[0]), x(atom)), sub(x(hs[0]), x(atom)));
                let angle = norm2(cross(a, b)).sqrt().atan2(dot(a, b));
                let degrees = (d(angle) * (180.0 / PI)) as f32;
                self.sites[hydrogen].function = Some(if degrees < 111.0 {
                    F::VirtualSite3Outside
                } else {
                    F::VirtualSite3FixedDistance
                });
            }
            // A tertiary carbon.
            (1, 4) => {
                self.sites[hydrogen].function = Some(F::VirtualSite4FixedDistanceNormalization);
                let sides = [0, 1, 2].map(|k| sub(x(center.others[k]), x(atom)));
                if det(&sides) > 0.0 {
                    center.others.swap(0, 1);
                }
            }
            // Water stays as it is.
            (2, 2) if self.model.atoms[atom].atom.atomnumber == 8 => return Ok(()),
            // -CH2-, -NH2+-
            (2, 4) => {
                self.sites[hs[0]] = Site::new(F::VirtualSite3Outside, false);
                self.sites[hs[1]] = Site::new(F::VirtualSite3Outside, true);
            }
            (2, _) | (3, _) => {
                let is_nitrogen = hs.len() == 2 && self.model.atoms[atom].name.starts_with('N');
                let is_flat = if is_nitrogen {
                    let group =
                        self.database.groups.iter().find(|g| {
                            g.num_hydrogens == 2 && g.atom.eq_ignore_ascii_case(&type_name)
                        });
                    group
                        .ok_or_else(|| {
                            invalid(format!("No vsite database NH2 entry for type {type_name}\n"))
                        })?
                        .is_planar
                } else {
                    true
                };
                match (hs.len(), num_bonds) {
                    // =CH2, or an NH2 group in a plane.
                    (2, 3) if is_flat => {
                        self.sites[hs[0]] = Site::new(F::VirtualSite3FixedAngleDistance, false);
                        self.sites[hs[1]] = Site::new(F::VirtualSite3FixedAngleDistance, true);
                    }
                    (2, 3) | (3, 4) => {
                        return self.make_rotor(
                            &center,
                            &type_name,
                            blocks,
                            residue_types,
                            mass_factor,
                        );
                    }
                    _ => return Err(self.cannot_convert(hydrogen, &type_name, &center)),
                }
            }
            _ => return Err(self.cannot_convert(hydrogen, &type_name, &center)),
        }
        self.add_hydrogen_sites(&center)?;
        for h in hs {
            if self.sites[h].is_virtual() {
                let mass = self.mass(atom) + self.mass(h);
                self.set_mass(atom, mass);
                self.set_mass(h, 0.0);
            }
        }
        Ok(())
    }

    fn cannot_convert(&self, hydrogen: usize, type_name: &str, center: &Center) -> GmxError {
        invalid(format!(
            "Cannot convert atom {} {} (bound to a heavy atom {type_name} with \n         {} \
             bonds and {} bound hydrogens atoms) to virtual site\n",
            hydrogen + 1,
            self.model.atoms[hydrogen].name,
            center.hydrogens.len() + center.others.len(),
            center.hydrogens.len()
        ))
    }

    /// Makes all atoms of a CH3, NH3 or NH2 group virtual sites, on two masses that turn
    /// about its axis.
    fn make_rotor(
        &mut self,
        center: &Center,
        type_name: &str,
        blocks: &[BuildingBlock],
        residue_types: &ResidueTypes,
        mass_factor: f32,
    ) -> GmxResult<()> {
        const KINDS: [(F, bool); 3] = [
            (F::VirtualSite3, false),
            (F::VirtualSite3Outside, true),
            (F::VirtualSite3Outside, false),
        ];
        let Center { atom, hydrogens, others } = center;
        let atom = *atom;
        self.sites[atom].function = Some(F::VirtualSite3);
        for (&h, (f, is_mirrored)) in hydrogens.iter().zip(KINDS) {
            self.sites[h] = Site::new(f, is_mirrored);
        }
        // The parity of the heavy atom stays that of other atoms.
        let next = &self.types.get(self.entry(others[0], blocks, residue_types)?.0)?.name;
        let group =
            self.database.groups.iter().find(|g| {
                g.atom.eq_ignore_ascii_case(type_name) && g.next.eq_ignore_ascii_case(next)
            });
        let group = group.filter(|g| !g.mass.is_empty()).ok_or_else(|| {
            invalid(format!(
                "Can't find dummy mass for type {type_name} bonded to type {next} in the virtual \
                 site database (.vsd files). Add it to the database!\n"
            ))
        })?;
        let type_ = self.mass_type(&group.mass)?;

        let mut hydrogen_mass = 0.0;
        for &h in hydrogens {
            hydrogen_mass += self.entry(h, blocks, residue_types)?.1;
            self.set_mass(h, 0.0);
        }
        let mass = hydrogen_mass + self.entry(atom, blocks, residue_types)?.1;
        self.set_mass(atom, 0.0);
        if mass_factor != 1.0 {
            hydrogen_mass *= mass_factor;
        }
        let along = hydrogen_mass / mass;
        let across = along.sqrt();
        let x = |i: usize| self.model.atoms[i].x;
        let sum = hydrogens.iter().fold([0.0; 3], |sum, h| add(sum, x(*h)));
        let axis = sub(scale((1.0 / hydrogens.len() as f64) as f32, sum), x(atom));
        let side = scale(across, sub(sub(x(hydrogens[0]), x(atom)), axis));
        let middle = add(x(atom), scale(along, axis));
        let start: String = self.model.atoms[atom].name.chars().take(2).collect();
        let half = mass / 2.0;
        let new = [
            (format!("M{start}1"), half, add(middle, side)),
            (format!("M{start}2"), half, sub(middle, side)),
        ];
        let m1 = self.shift() + self.insert(atom, type_, &new);
        let m2 = m1 + 1;
        self.constrain(others[0], m1, NOT_SET);
        self.constrain(others[0], m2, NOT_SET);
        self.constrain(m1, m2, NOT_SET);
        self.add_site(F::VirtualSite3, &[atom, others[0], m1, m2], false);
        for (&h, (f, is_mirrored)) in hydrogens.iter().zip(KINDS) {
            self.add_site(f, &[h, others[0], m1, m2], is_mirrored);
        }
        Ok(())
    }
}

/// Makes the hydrogens of a chain virtual sites, and with `aromatics` its aromatic rings too
/// (`do_vsites`). Returns what each atom is, with the new ones. `mass_factor` is how much
/// heavier the hydrogens get later.
///
/// # Errors
/// `InvalidInput` for groups that cannot be made so, or are not in the force field.
#[allow(clippy::too_many_arguments)]
pub(super) fn make_sites(
    model: &mut Model,
    terms: &mut Terms,
    blocks: &[BuildingBlock],
    types: &AtomTypes,
    residue_types: &ResidueTypes,
    force_field: &ForceField,
    aromatics: bool,
    mass_factor: f32,
    dialog: &mut Dialog,
) -> GmxResult<Vec<Site>> {
    let mut database = Database::default();
    for path in force_field.files(".vsd")? {
        database.read(&read_file(&path)?)?;
    }
    let num_old = model.atoms.len();
    let mut is_done = vec![false; model.residues.len()];
    let mut builder = Builder {
        model,
        terms,
        types,
        database,
        sites: vec![Site::default(); num_old],
        new: Vec::new(),
        moved: (0..num_old).collect(),
    };
    let mut i = 0;
    while i < num_old {
        let atom = &builder.model.atoms[i];
        let r = atom.residue();
        // The ring waits until the hydrogens of the terminus are done.
        if aromatics
            && atom.name == "CA"
            && !is_done[r]
            && has_type(residue_types, &builder.model.residues[r].info.name, "Protein")
        {
            is_done[r] = true;
            builder.make_aromatic(i)?;
            i = builder.model.first_atom(r).unwrap_or(i);
        }
        if builder.sites[i].function.is_none() && is_hydrogen(&builder.model.atoms[i].name) {
            builder.make_hydrogens(i, blocks, residue_types, mass_factor)?;
        }
        i += 1;
    }

    let Builder { model, terms, sites, new, moved, .. } = builder;
    let shift = 10 * num_old;
    let num_new = new.len();
    let taken = || invalid("Added impossible amount of dummy masses");
    if num_old + num_new > shift {
        return Err(taken());
    }
    let mut all: Vec<Option<(ModelAtom, Site)>> = vec![None; num_old + num_new];
    let old = std::mem::take(&mut model.atoms).into_iter().zip(sites).zip(&moved);
    let old = old.map(|((atom, site), to)| (*to, atom, site));
    for (to, atom, site) in old.chain(new.into_iter().map(|(to, a)| (to, a, Site::default()))) {
        let place = all.get_mut(to).filter(|p| p.is_none()).ok_or_else(taken)?;
        *place = Some((atom, site));
    }
    let all: Option<Vec<(ModelAtom, Site)>> = all.into_iter().collect();
    let (atoms, sites): (Vec<ModelAtom>, Vec<Site>) = all.ok_or_else(taken)?.into_iter().unzip();
    model.atoms = atoms;
    for term in terms.all_mut() {
        for atom in &mut term.atoms {
            *atom = if *atom >= shift { *atom - shift } else { moved[*atom] };
        }
    }
    for term in &mut terms[F::ConstraintsNoCoupling] {
        term.sort_atoms();
    }
    let num_sites = sites.iter().filter(|s| s.is_virtual()).count();
    dialog.say(&format!("Made {num_sites} virtual sites and added {num_new} dummy masses"))?;
    Ok(sites)
}

/// Makes the hydrogens heavier (`do_h_mass`), and unless `is_deuterium` the atoms that they
/// are bonded to lighter by as much.
///
/// # Errors
/// `InvalidInput` for a hydrogen without a bond.
pub(super) fn scale_hydrogens(
    model: &mut Model,
    bonds: &[Term],
    sites: &[Site],
    factor: f32,
    is_deuterium: bool,
) -> GmxResult<()> {
    for i in 0..model.atoms.len() {
        if sites[i].is_virtual() || !is_hydrogen(&model.atoms[i].name) {
            continue;
        }
        let heavy = bonds.iter().find_map(|t| match t.atoms[..] {
            [a, b] if a == i && !sites[b].is_virtual() => Some(b),
            [a, b] if b == i && !sites[a].is_virtual() => Some(a),
            _ => None,
        });
        let heavy = heavy.ok_or_else(|| {
            invalid(format!("Unbound hydrogen atom ({}) found while adjusting mass", i + 1))
        })?;
        if !is_deuterium {
            let more = (d(factor) - 1.0) * d(model.atoms[i].atom.m);
            let heavy = &mut model.atoms[heavy].atom;
            heavy.m = (d(heavy.m) - more) as f32;
            heavy.m_b = (d(heavy.m_b) - more) as f32;
        }
        let atom = &mut model.atoms[i].atom;
        atom.m *= factor;
        atom.m_b *= factor;
    }
    Ok(())
}
