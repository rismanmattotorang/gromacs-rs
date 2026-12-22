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
// Ported from: src/gromacs/gmxpreprocess/solvate.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/makeexclusiondistances.cpp @ ee69e670
//! Filling a box with solvent: what `gmx solvate` does.
//!
//! # Differences from GROMACS
//! * A box of the solvent with an edge that is not positive is an error in place of an endless
//!   loop, and so is a system with more atoms than fit 32 bits.
//! * If no solvent is left, GROMACS reads the largest radius from an empty list; it ends here
//!   with a system without solvent.
//! * GROMACS says that it generated solvent of 0 atoms if there are different molecules.
//! * With a limit for the number of molecules, those to remove are random, in GROMACS with a
//!   seed that is never shown. The random numbers here are others.

use gmx_core::math::{det, is_triclinic, sub};
use gmx_core::neighborhood::{Neighborhood, Next};
use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::random::{DefaultRandomEngine, RandomDomain, UniformIntDistribution};
use gmx_core::units::AVOGADRO;
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::atom_properties::AtomProperties;
use gmx_io::ctext::{fmt_f, pad_left};
use gmx_io::pdb::is_hydrogen;

use crate::configuration::Configuration;
use crate::mdp::general;
use crate::scan::trim;

/// How close solvent and solute may be, and how much solvent there is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Factor for the radii.
    pub scale: f32,
    /// Distance for atoms without a radius (nm). It is not scaled.
    pub default_distance: f32,
    /// Thickness of a layer of solvent around the solute (nm), or 0 to fill the box.
    pub shell: f32,
    /// The most molecules of the solvent, or 0.
    pub max_molecules: i32,
}

impl Default for Settings {
    fn default() -> Self {
        Self { scale: 0.57, default_distance: 0.105, shell: 0.0, max_molecules: 0 }
    }
}

fn invalid(text: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(text.into())
}

/// The distance that others have to keep from each atom (`makeExclusionDistances`).
pub(crate) fn exclusion_distances(
    system: &Configuration,
    radii: &AtomProperties,
    default_distance: f32,
    scale: f32,
) -> GmxResult<Vec<f32>> {
    let distance = |i: usize| {
        let residue = system.residue_name(i)?;
        let radius = radii.get(residue, &system.atoms.atomname[i]);
        Ok(radius.map_or(default_distance, |r| r * scale))
    };
    (0..system.atoms.len()).map(distance).collect()
}

pub(crate) fn largest(list: &[f32]) -> f32 {
    list.iter().copied().reduce(|a, b| if a < b { b } else { a }).unwrap_or(0.0)
}

fn square(x: f32) -> f32 {
    x * x
}

/// Edges as long as each other but for rounding (`boxesAreEqual`).
fn boxes_are_equal(a: &Matrix3, b: &Matrix3) -> bool {
    let is_same = |a: f32, b: f32| {
        let tolerance = 10.0 * f64::from(f32::EPSILON) * 0.5;
        f64::from((a - b).abs()) <= tolerance * f64::from(a.abs() + b.abs())
            || f64::from((a - b).abs()) < 1e-3
    };
    (0..3).all(|i| (0..=i).all(|j| is_same(a[i][j], b[i][j])))
}

/// The solvent and its radii.
struct Solvent {
    system: Configuration,
    distances: Vec<f32>,
}

impl Solvent {
    /// The first atoms of the residues, and the number of atoms.
    fn residues(&self) -> Vec<usize> {
        let n = self.system.atoms.len();
        let is_first = |i: &usize| *i == 0 || self.system.is_other_residue(*i, *i - 1);
        (0..n).filter(is_first).chain([n]).collect()
    }

    /// Removes the marked atoms and gives their number.
    fn remove(&mut self, marks: &[bool]) -> GmxResult<usize> {
        self.system.remove_marked(marks)?;
        let mut kept = marks.iter().map(|m| !m);
        self.distances.retain(|_| kept.next().unwrap_or(true));
        Ok(marks.iter().filter(|m| **m).count())
    }

    /// Puts the residues into the box, by the mean of their heavy atoms (`rm_res_pbc`).
    fn put_in_box(&mut self) {
        let residues = self.residues();
        let box_ = self.system.box_;
        let Configuration { atoms, x, .. } = &mut self.system;
        for w in residues.windows(2) {
            let mut center = [0.0f32; 3];
            let mut count = 0;
            for i in (w[0]..w[1]).filter(|i| !is_hydrogen(&atoms.atomname[*i])) {
                (0..3).for_each(|d| center[d] += x[i][d]);
                count += 1;
            }
            if count == 0 {
                (count, center) = (1, x[w[1] - 1]);
            }
            let factor = (1.0 / f64::from(count)) as f32;
            for d in 0..3 {
                let edge = box_[d][d];
                let mut c = factor * center[d];
                while c < 0.0 {
                    x[w[0]..w[1]].iter_mut().for_each(|x| x[d] += edge);
                    c += edge;
                }
                while c >= edge {
                    x[w[0]..w[1]].iter_mut().for_each(|x| x[d] -= edge);
                    c -= edge;
                }
            }
        }
    }

    /// Stacks boxes of the solvent until they cover another one, and leaves out what is outside
    /// (`replicateSolventBox`).
    fn replicate(&mut self, target: &Matrix3, log: &mut Vec<String>) -> GmxResult<()> {
        let old = &self.system;
        let mut counts = [1i32; 3];
        let mut total = old.atoms.len() as f64;
        for i in 0..3 {
            while counts[i] as f32 * old.box_[i][i] < target[i][i] {
                counts[i] += 1;
                if f64::from(counts[i]) * total > f64::from(i32::MAX) {
                    return Err(GmxError::Range("The solvent has too many atoms".into()));
                }
            }
            total *= f64::from(counts[i]);
        }
        log.push(format!(
            "Will generate new solvent configuration of {}x{}x{} boxes",
            counts[0], counts[1], counts[2]
        ));
        let margin = 3.0 * largest(&self.distances);
        let limit = [0, 1, 2].map(|i| target[i][i] + margin);
        let residues = self.residues();
        let mut keep: Vec<usize> = Vec::new();
        let mut x: Vec<RVec> = Vec::new();
        for ix in 0..counts[0] {
            for iy in 0..counts[1] {
                for iz in 0..counts[2] {
                    let shift = [
                        ix as f32 * old.box_[0][0],
                        iy as f32 * old.box_[1][1],
                        iz as f32 * old.box_[2][2],
                    ];
                    for w in residues.windows(2) {
                        let moved = |i: usize| [0, 1, 2].map(|d| shift[d] + old.x[i][d]);
                        let is_inside = |i: usize| (0..3).all(|d| moved(i)[d] < limit[d]);
                        if (w[0]..w[1]).any(is_inside) {
                            keep.extend(w[0]..w[1]);
                            x.extend((w[0]..w[1]).map(moved));
                        }
                    }
                }
            }
        }
        let system = old.with_atoms(&keep, x)?;
        self.distances = keep.iter().map(|i| self.distances[*i]).collect();
        self.system = system;
        log.push(format!(
            "Solvent box contains {} atoms in {} residues",
            self.system.atoms.len(),
            self.system.atoms.resinfo.len()
        ));
        Ok(())
    }

    /// Removes residues that are too close to others across the boundaries of the box
    /// (`removeSolventBoxOverlap`).
    fn remove_overlap(&mut self, pbc: &Pbc, log: &mut Vec<String>) -> GmxResult<()> {
        let largest = largest(&self.distances);
        let near = Neighborhood::new(2.0 * largest, pbc, &self.system.x)?;
        let mut marks = vec![false; self.system.atoms.len()];
        let system = &self.system;
        let periodic = usize::try_from(pbc.ndim_epbc()).unwrap_or(0);
        near.search(&system.x, |i2, pair| {
            let i1 = pair.reference;
            if marks[i2] {
                return Next::Position;
            }
            let limit = square(self.distances[i1] + self.distances[i2]);
            if marks[i1] || !system.is_other_residue(i1, i2) || pair.distance2 >= limit {
                return Next::Pair;
            }
            // Longer than the distance that was found is a component that goes across the
            // boundary; the atom with the larger coordinate may be removed.
            let dx = sub(system.x[i2], system.x[i1]);
            let is_candidate2 = dx[..periodic].iter().any(|d| *d > largest);
            let is_candidate1 = dx[..periodic].iter().any(|d| *d < -largest);
            if is_candidate2 && (!is_candidate1 || i2 > i1) {
                system.mark_residue(&mut marks, i2, true);
                return Next::Position;
            }
            if is_candidate1 {
                system.mark_residue(&mut marks, i1, true);
            }
            Next::Pair
        })?;
        let n = self.remove(&marks)?;
        log.push(format!("Removed {n} solvent atoms due to solvent-solvent overlap"));
        Ok(())
    }

    /// `removeSolventOutsideShell`
    fn keep_shell(
        &mut self,
        pbc: &Pbc,
        solute: &[RVec],
        shell: f32,
        log: &mut Vec<String>,
    ) -> GmxResult<()> {
        let mut marks = vec![true; self.system.atoms.len()];
        let system = &self.system;
        Neighborhood::new(shell, pbc, solute)?.search(&system.x, |i, _| {
            system.mark_residue(&mut marks, i, false);
            Next::Position
        })?;
        let n = self.remove(&marks)?;
        log.push(format!(
            "Removed {n} solvent atoms more than {} nm from solute.",
            fmt_f(f64::from(shell), 0, 6)
        ));
        Ok(())
    }

    /// `removeSolventOverlappingWithSolute`
    fn make_room(
        &mut self,
        pbc: &Pbc,
        solute: &[RVec],
        distances: &[f32],
        log: &mut Vec<String>,
    ) -> GmxResult<()> {
        let mut marks = vec![false; self.system.atoms.len()];
        let system = &self.system;
        let cutoff = largest(&self.distances) + largest(distances);
        Neighborhood::new(cutoff, pbc, solute)?.search(&system.x, |i, pair| {
            if marks[i] {
                return Next::Position;
            }
            if pair.distance2 < square(distances[pair.reference] + self.distances[i]) {
                system.mark_residue(&mut marks, i, true);
            }
            Next::Pair
        })?;
        let n = self.remove(&marks)?;
        log.push(format!("Removed {n} solvent atoms due to solute-solvent overlap"));
        Ok(())
    }

    /// Removes so many random residues (`removeExtraSolventMolecules`).
    fn remove_residues(&mut self, mut count: usize, seed: u64) -> GmxResult<()> {
        let mut rng = DefaultRandomEngine::new(seed, RandomDomain::Other);
        let mut marks = vec![false; self.system.atoms.len()];
        let mut any = UniformIntDistribution::new(0, marks.len() as i32 - 1)?;
        while count > 0 {
            let atom = any.sample(&mut rng)? as usize;
            if !marks[atom] {
                self.system.mark_residue(&mut marks, atom, true);
                count -= 1;
            }
        }
        self.remove(&marks)?;
        Ok(())
    }

    /// Sorts the residues by name, in the order in which the names first come
    /// (`sort_molecule`).
    fn sort(&mut self, log: &mut Vec<String>) -> GmxResult<()> {
        log.push("Sorting configuration".into());
        let residues = self.residues();
        let mut kinds: Vec<(String, Vec<std::ops::Range<usize>>)> = Vec::new();
        for w in residues.windows(2) {
            let name = self.system.residue_name(w[0])?;
            let range = w[0]..w[1];
            match kinds.iter_mut().find(|(n, _)| n == name) {
                Some((_, list)) => list.push(range),
                None => kinds.push((name.to_owned(), vec![range])),
            }
        }
        let (different, plural) = if kinds.len() == 1 { ("", "") } else { (" different", "s") };
        log.push(format!("Found {}{different} molecule type{plural}:", kinds.len()));
        for (name, list) in &kinds {
            log.push(format!("{name:>7} ({:4} atoms): {:5} residues", list[0].len(), list.len()));
        }
        if kinds.len() > 1 {
            let order: Vec<usize> = kinds.into_iter().flat_map(|(_, l)| l).flatten().collect();
            let x = order.iter().map(|i| self.system.x[*i]).collect();
            self.system = self.system.with_atoms(&order, x)?;
            for (number, r) in (1i32..).zip(&mut self.system.atoms.resinfo) {
                r.nr = number;
            }
        }
        Ok(())
    }
}

/// Fills the box of `system` with a solvent, whose residues are its molecules, and gives the
/// number of residues that were there before (`add_solv`).
///
/// # Errors
/// The solvent has no atoms or no rectangular box, a position is not finite or there are too
/// many atoms.
pub fn add_solvent(
    system: &mut Configuration,
    solvent: Configuration,
    radii: &AtomProperties,
    settings: &Settings,
    seed: &mut dyn FnMut() -> u64,
    log: &mut Vec<String>,
) -> GmxResult<usize> {
    if det(&system.box_) == 0.0 {
        return Err(invalid(
            "Undefined solute box.\nCreate one with gmx editconf or give explicit -box command \
             line option",
        ));
    }
    if boxes_are_equal(&solvent.box_, &Matrix3::default()) {
        return Err(invalid(
            "No box information for solvent, please use a properly formatted file",
        ));
    }
    if solvent.atoms.is_empty() {
        return Err(invalid("No solvent, please check your input"));
    }
    let distances = |s: &Configuration| {
        exclusion_distances(s, radii, settings.default_distance, settings.scale)
    };
    let of_solute = distances(system)?;
    let mut solvent = Solvent { distances: distances(&solvent)?, system: solvent };
    log.push("Generating solvent configuration".into());
    let pbc = Pbc::new(system.pbc_type, &system.box_)?;
    if !boxes_are_equal(&solvent.system.box_, &system.box_) {
        if is_triclinic(&solvent.system.box_) {
            return Err(invalid(
                "Generating from non-rectangular solvent boxes is currently not supported.\nYou \
                 can try to pass the same box for -cp and -cs.",
            ));
        }
        // This also checks the positions.
        let own = Pbc::new(PbcType::Xyz, &solvent.system.box_)?;
        if (0..3).any(|i| solvent.system.box_[i][i] <= 0.0) {
            return Err(invalid("The box of the solvent has an edge without a length"));
        }
        Neighborhood::new(1.0, &own, &solvent.system.x)?;
        solvent.put_in_box();
        solvent.replicate(&system.box_, log)?;
        if system.pbc_type != PbcType::No {
            solvent.remove_overlap(&pbc, log)?;
        }
    }
    if !system.atoms.is_empty() {
        if settings.shell > 0.0 {
            solvent.keep_shell(&pbc, &system.x, settings.shell, log)?;
        }
        solvent.make_room(&pbc, &system.x, &of_solute, log)?;
    }
    let most = usize::try_from(settings.max_molecules).unwrap_or(0);
    let residues = solvent.system.atoms.resinfo.len();
    if most > 0 && residues > most {
        solvent.remove_residues(residues - most, seed())?;
    }
    solvent.sort(log)?;
    let before = system.atoms.resinfo.len();
    system.append(&solvent.system)?;
    log.push(format!(
        "Generated solvent containing {} atoms in {} residues",
        solvent.system.atoms.len(),
        solvent.system.atoms.resinfo.len()
    ));
    Ok(before)
}

/// Volume and density of a system with solvent after its first residues, as text.
///
/// # Errors
/// `Internal` for atoms without a residue.
pub fn describe(
    system: &Configuration,
    first_solvent: usize,
    masses: &AtomProperties,
) -> GmxResult<String> {
    let mut mass = 0.0f64;
    for i in 0..system.atoms.len() {
        let residue = system.residue_name(i)?;
        mass += f64::from(masses.get_or_default(residue, &system.atoms.atomname[i]));
    }
    let volume = f64::from(det(&system.box_));
    let show = |v: f64| pad_left(&general(v), 10);
    Ok(format!(
        "Volume                 :  {} (nm^3)\nDensity                :  {} (g/l)\nNumber of solvent \
         molecules:  {:5}   \n",
        show(volume),
        show((mass * 1e24) / (AVOGADRO * volume)),
        system.atoms.resinfo.len() - first_solvent
    ))
}

/// The topology with the solvent at the end of its list of molecules and in the name of the
/// system (`update_top`).
///
/// # Errors
/// The text has a NUL character.
pub fn update_topology(
    text: &[u8],
    name: &str,
    system: &Configuration,
    first_solvent: usize,
    log: &mut Vec<String>,
) -> GmxResult<Vec<u8>> {
    /// The buffer that upstream reads lines to.
    const LONGEST: usize = 4095;
    if text.contains(&0) {
        return Err(invalid(format!("{name} is not a text file")));
    }
    let added = &system.atoms.resinfo[first_solvent..];
    let mut out = Vec::new();
    let mut in_system = false;
    for line in text.split_inclusive(|b| *b == b'\n').flat_map(|l| l.chunks(LONGEST)) {
        let content = trim(line.strip_suffix(b"\n").unwrap_or(line));
        if let Some(header) = content.strip_prefix(b"[") {
            if let Some(header) = header.strip_suffix(b"]") {
                in_system = trim(header).eq_ignore_ascii_case(b"system");
            }
        } else if in_system && !added.is_empty() && line[0] != b';' && !content.is_empty() {
            // A second line is also changed if the first has water in it.
            if !content.windows(6).any(|w| w == b" water") {
                out.extend(content);
                out.extend(b" in water\n");
                in_system = false;
                continue;
            }
        }
        out.extend_from_slice(line);
    }
    let mut rest = added;
    while let Some(first) = rest.first() {
        let count = rest.iter().take_while(|r| r.name == first.name).count();
        log.push(format!(
            "Adding line for {count} solvent molecules with resname ({}) to topology file ({name})",
            first.name
        ));
        out.extend(format!("{:<15} {count:5}\n", first.name).into_bytes());
        rest = &rest[count..];
    }
    Ok(out)
}
