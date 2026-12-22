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
// Ported from: src/gromacs/gmxpreprocess/insert_molecules.cpp @ ee69e670
//! Putting molecules into the free space of a system: what `gmx insert-molecules` does.
//!
//! # Differences from GROMACS
//! * The number of attempts, `-try` times the number of molecules, can be larger than 2³¹.

use gmx_core::math::{add, det, sub};
use gmx_core::neighborhood::{Neighborhood, Next};
use gmx_core::pbc::Pbc;
use gmx_core::random::{DefaultRandomEngine, RandomDomain, UniformRealDistribution};
use gmx_core::units::AVOGADRO;
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_io::atom_properties::AtomProperties;

use crate::configuration::Configuration;
use crate::conformation::rotate;
use crate::solvent::{exclusion_distances, largest};

/// How molecules are turned at random.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rotation {
    /// Around all axes.
    #[default]
    Xyz,
    /// Around the z axis.
    Z,
    /// Not at all.
    None,
}

/// Where molecules go.
#[derive(Debug, Clone, PartialEq)]
pub enum Place {
    /// So many, anywhere.
    Random(i32),
    /// One near each position, by up to a distance along each axis.
    Near(Vec<[f64; 3]>, RVec),
}

/// How to insert molecules.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Where to insert them.
    pub place: Place,
    /// Attempts for each.
    pub attempts: i32,
    /// Seed of the random numbers.
    pub seed: i32,
    /// Distance for atoms without a radius (nm). It is not scaled.
    pub default_distance: f32,
    /// Factor for the radii.
    pub scale: f32,
    /// How to turn them.
    pub rotation: Rotation,
}

fn invalid(text: &str) -> GmxError {
    GmxError::InvalidInput(text.into())
}

/// The number of molecules for a concentration in the box of the system (mol/l).
///
/// # Errors
/// `InvalidInput` if it is none, or there are too many.
pub fn number_for_concentration(system: &Configuration, concentration: f32) -> GmxResult<i32> {
    if concentration <= 0.0 {
        return Err(invalid("Concentration is defined, but it is equal to zero or negative"));
    }
    let number = f64::from(concentration * det(&system.box_)) * AVOGADRO / 1e24;
    match number.round_ties_even() {
        0.0 => Err(invalid("Very low concentration is set, nothing to insert")),
        n if n.abs() < f64::from(i32::MAX) => Ok(n as i32),
        _ => Err(invalid("The concentration is too high")),
    }
}

/// Moves the mean of the positions to the origin.
fn center(x: &mut [RVec]) {
    let sum = x.iter().fold([0.0; 3], |sum, x| add(sum, *x));
    let factor = (1.0 / x.len() as f64) as f32;
    let center = sum.map(|c| factor * c);
    x.iter_mut().for_each(|x| *x = sub(*x, center));
}

/// Inserts copies of `molecule`, which has the position of its file for places that are given,
/// into `system`, and gives their number. Of the atoms that are `replaceable`, the residues
/// that are in the way are removed (`insert_mols`).
///
/// # Errors
/// `InvalidInput` without a box or atoms to insert, or for positions that are not finite.
pub fn insert(
    system: &mut Configuration,
    molecule: &Configuration,
    replaceable: &[bool],
    radii: &AtomProperties,
    settings: &Settings,
    log: &mut Vec<String>,
) -> GmxResult<usize> {
    let volume = det(&system.box_);
    if volume.is_nan() || volume <= 0.0 {
        return Err(invalid(
            "Undefined solute box.\nCreate one with gmx editconf or give explicit -box command \
             line option",
        ));
    }
    if molecule.atoms.is_empty() {
        return Err(invalid("No molecule to insert, please check your input"));
    }
    let mut molecule = molecule.clone();
    let distances = |s: &Configuration| {
        exclusion_distances(s, radii, settings.default_distance, settings.scale)
    };
    let mut present = distances(system)?;
    let inserted = distances(&molecule)?;
    let largest_inserted = largest(&inserted);
    let largest_present = largest(&present);
    let cutoff = largest_inserted
        + if !present.is_empty() && largest_inserted < largest_present {
            largest_present
        } else {
            largest_inserted
        };
    let requested = match &settings.place {
        Place::Random(count) => {
            center(&mut molecule.x);
            usize::try_from(*count).unwrap_or(0)
        }
        Place::Near(list, _) => list.len(),
    };

    let pbc = Pbc::new(system.pbc_type, &system.box_)?;
    // The seed is extended with its sign.
    let mut rng = DefaultRandomEngine::new(i64::from(settings.seed) as u64, RandomDomain::Other);
    let mut part = UniformRealDistribution::<f32>::standard();
    let mut angle = UniformRealDistribution::<f32>::new(0.0, (2.0 * std::f64::consts::PI) as f32)?;
    let attempts = i64::from(settings.attempts);
    let mut marks = vec![false; system.atoms.len()];
    let (mut done, mut failed) = (0, 0);
    let (mut trial, mut first_trial) = (0i64, 0i64);
    let mut shape = molecule.clone();
    while done < requested && trial < attempts * requested as i64 {
        let mut offset = [0.0f32; 3];
        match &settings.place {
            Place::Random(_) => {
                for d in 0..3 {
                    offset[d] = system.box_[d][d] * part.sample(&mut rng)?;
                }
            }
            Place::Near(list, range) => {
                let place = list[done];
                if trial >= first_trial + attempts {
                    log.push(format!(
                        " skipped position ({:.3}, {:.3}, {:.3})",
                        place[0], place[1], place[2]
                    ));
                    (done, failed, first_trial) = (done + 1, failed + 1, trial);
                    continue;
                }
                for d in 0..3 {
                    let shift = range[d] * (2.0 * part.sample(&mut rng)? - 1.0);
                    offset[d] = (place[d] + f64::from(shift)) as f32;
                }
            }
        }
        trial += 1;
        shape.x.clone_from(&molecule.x);
        let mut any = || angle.sample(&mut rng);
        match settings.rotation {
            Rotation::Xyz => rotate(&mut shape.x, [any()?, any()?, any()?]),
            Rotation::Z => rotate(&mut shape.x, [0.0, 0.0, any()?]),
            Rotation::None => {}
        }
        shape.x.iter_mut().for_each(|x| *x = add(*x, offset));

        let mut is_free = true;
        Neighborhood::new(cutoff, &pbc, &system.x)?.search(&shape.x, |i, pair| {
            let limit = present[pair.reference] + inserted[i];
            if pair.distance2 < limit * limit {
                // Those of an earlier molecule, or of one that did not fit, are also replaced.
                if !replaceable.get(pair.reference).copied().unwrap_or(false) {
                    is_free = false;
                    return Next::End;
                }
                system.mark_residue(&mut marks, pair.reference, true);
            }
            Next::Pair
        })?;
        if is_free {
            system.append(&shape)?;
            present.extend_from_slice(&inserted);
            marks.resize(present.len(), false);
            (done, first_trial) = (done + 1, trial);
        }
    }
    let count = done - failed;
    log.push(format!("Added {count} molecules (out of {requested} requested)"));
    let before = (system.atoms.len(), system.atoms.resinfo.len());
    // This also gives new numbers to the residues.
    system.remove_marked(&marks)?;
    if system.atoms.len() < before.0 {
        log.push(format!(
            "Replaced {} residues ({} atoms)",
            before.1 - system.atoms.resinfo.len(),
            before.0 - system.atoms.len()
        ));
    }
    Ok(count)
}
