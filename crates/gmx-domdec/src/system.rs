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
//
// Ported from: src/gromacs/domdec/domdec.cpp @ ee69e670 (getSystemInfo)

//! What a domain decomposition needs to know about the system before it chooses a grid
//! (`DDSystemInfo`, `getSystemInfo`): how far interactions reach between cells, and how
//! small a cell may be.

use gmx_core::GmxResult;
use gmx_io::tpr::InputRec;
use gmx_topology::ifunc::{ALL_INTERACTION_FUNCTIONS, category};
use gmx_topology::{InteractionFunction, Mtop};

use crate::bonded_distance::BondedDistances;

/// A cut-off that is never reached (`GMX_CUTOFF_INF`).
pub const CUTOFF_INFINITE: f32 = 1e18;

/// What the user can set (`DomdecOptions`, in part).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// The distance for bonded interactions between cells, or 0 to find it (`-rdd`).
    pub minimum_communication_range: f32,
    /// Atoms beyond the non-bonded cut-off are sent only if a bonded interaction needs them
    /// (`-ddbondcomm`).
    pub use_bonded_communication: bool,
    /// The distance for P-LINCS, or 0 to estimate it (`-rcon`).
    pub constraint_communication_range: f32,
    /// Bonded interactions that vanish at large distances count too (`-ddcheck`).
    pub check_all_bondeds: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            minimum_communication_range: 0.0,
            use_bonded_communication: true,
            constraint_communication_range: 0.0,
            check_all_bondeds: true,
        }
    }
}

/// The update groups that a run uses.
#[derive(Debug, Clone, Copy)]
pub struct UpdateGroups<'a> {
    /// The numbers of atoms of the groups of each molecule type.
    pub sizes: &'a [Vec<usize>],
    /// The largest radius of a group (nm).
    pub max_radius: f32,
}

/// `DDSystemInfo`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SystemInfo {
    /// Update groups are used.
    pub use_update_groups: bool,
    /// Their largest radius, 0 without.
    pub max_update_group_radius: f32,
    /// No molecule can be cut by a boundary between cells.
    pub molecules_are_always_whole: bool,
    /// Bonded interactions can have atoms in several cells.
    pub have_inter_domain_bondeds: bool,
    /// So can interactions of more than two atoms.
    pub have_inter_domain_multi_body_bondeds: bool,
    /// Constraints can have atoms in several cells.
    pub may_have_split_constraints: bool,
    /// SETTLEs can have atoms in several cells.
    pub may_have_split_settles: bool,
    /// The distance between cells up to which non-bonded interactions reach.
    pub cutoff: f32,
    /// The least distance for interactions of several atoms.
    pub min_cutoff_for_multi_body: f32,
    /// The smallest size of a cell.
    pub cellsize_limit: f32,
    /// Only atoms with bonded interactions are sent beyond the non-bonded cut-off.
    pub filter_bonded_communication: bool,
    /// The cut-off for interactions of several atoms grows with the cells.
    pub increase_multi_body_cutoff: bool,
    /// The distance for P-LINCS, 0 if constraints are never split.
    pub constraint_communication_range: f32,
}

/// A distance between atoms as one between cells: with update groups an atom can be a
/// radius away from the centre of its group (`atomToAtomIntoDomainToDomainCutoff`).
#[must_use]
pub fn atom_to_domain_cutoff(update_group_radius: Option<f32>, cutoff: f32) -> f32 {
    match update_group_radius {
        Some(radius) => cutoff + 2.0 * radius,
        None => cutoff,
    }
}

/// `std::max`: the first unless it is smaller than the second, also for NaN.
fn std_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// `std::min`: the first unless the second is smaller, also for NaN.
fn std_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// `multi_body_bondeds_count`
fn count_multi_body_bondeds(mtop: &Mtop) -> i64 {
    let mut n = 0i64;
    for (lists, molecules) in mtop.interaction_lists() {
        for f in ALL_INTERACTION_FUNCTIONS {
            if f.is(category::BONDED_FORCE) && f.num_atoms() > 2 {
                n += molecules * (lists[f].iatoms.len() / (f.num_atoms() + 1)) as i64;
            }
        }
    }
    n
}

impl SystemInfo {
    /// `getSystemInfo`. `displacement_limit` is the smallest cell for the displacement of
    /// atoms. `bonded` finds the longest distances in bonded interactions and
    /// `constraint_range` the range of P-LINCS with the line of the log about it; they are
    /// called only if needed. Returns the lines of the log too.
    ///
    /// # Errors
    /// Those of `bonded` and `constraint_range`.
    pub fn new(
        mtop: &Mtop,
        ir: &InputRec,
        update_groups: Option<UpdateGroups<'_>>,
        displacement_limit: f32,
        options: &Options,
        bonded: &mut dyn FnMut() -> GmxResult<BondedDistances>,
        constraint_range: &mut dyn FnMut() -> GmxResult<(f32, String)>,
    ) -> GmxResult<(Self, Vec<String>)> {
        const MARGIN: f32 = 1.1;
        let mut log = Vec::new();
        // `setupUpdateGroups`
        if let Some(groups) = update_groups {
            let mut count = 0i64;
            for block in &mtop.molblock {
                let sizes = usize::try_from(block.type_).ok().and_then(|t| groups.sizes.get(t));
                count += i64::from(block.nmol) * sizes.map_or(0, Vec::len) as i64;
            }
            log.push(format!(
                "Using update groups, nr {count}, average size {:.1} atoms, max. radius {:.3} nm\n",
                f64::from(mtop.natoms) / count as f64,
                groups.max_radius
            ));
        }
        let radius = update_groups.map(|g| g.max_radius);
        // `moleculesAreAlwaysWhole`
        let whole = match update_groups {
            Some(groups) => groups.sizes.iter().all(|sizes| sizes.len() <= 1),
            None => mtop.moltype.iter().all(|m| m.atoms.len() <= 1),
        };
        let inter_domain = !whole || mtop.intermolecular_ilist.is_some();
        let count = |f| mtop.ftype_count(f) > 0;
        let split_constraints = update_groups.is_none()
            && (count(InteractionFunction::Constraints)
                || count(InteractionFunction::ConstraintsNoCoupling));
        let mut info = Self {
            use_update_groups: update_groups.is_some(),
            max_update_group_radius: radius.unwrap_or(0.0),
            molecules_are_always_whole: whole,
            have_inter_domain_bondeds: inter_domain,
            have_inter_domain_multi_body_bondeds: inter_domain
                && count_multi_body_bondeds(mtop) > 0,
            may_have_split_constraints: split_constraints,
            may_have_split_settles: update_groups.is_none() && count(InteractionFunction::Settle),
            // Without a pair list the cut-off is so large that it never matters.
            cutoff: if ir.rlist == 0.0 {
                CUTOFF_INFINITE
            } else {
                atom_to_domain_cutoff(radius, ir.rlist)
            },
            min_cutoff_for_multi_body: 0.0,
            cellsize_limit: 0.0,
            filter_bonded_communication: false,
            increase_multi_body_cutoff: false,
            constraint_communication_range: 0.0,
        };
        // Atoms of a cell may not move beyond the next cell between two decompositions.
        log.push(format!("Minimum cell size due to atom displacement: {displacement_limit:.3} nm"));
        info.cellsize_limit = std_max(info.cellsize_limit, displacement_limit);

        if info.have_inter_domain_bondeds {
            if options.minimum_communication_range > 0.0 {
                info.min_cutoff_for_multi_body =
                    atom_to_domain_cutoff(radius, options.minimum_communication_range);
                if options.use_bonded_communication {
                    info.filter_bonded_communication = info.min_cutoff_for_multi_body > info.cutoff;
                } else {
                    info.cutoff = std_max(info.cutoff, info.min_cutoff_for_multi_body);
                }
            } else {
                let distances = bonded()?;
                let (two, multi) = distances.radii();
                log.extend(distances.log().lines().map(str::to_owned));
                // A margin of 10%, but when just below the non-bonded cut-off.
                if options.use_bonded_communication {
                    if std_max(two, multi) > info.cutoff {
                        info.min_cutoff_for_multi_body = MARGIN * std_max(two, multi);
                        info.filter_bonded_communication = true;
                    } else {
                        info.min_cutoff_for_multi_body = std_min(MARGIN * multi, info.cutoff);
                    }
                    info.increase_multi_body_cutoff = true;
                } else {
                    info.min_cutoff_for_multi_body = MARGIN * std_max(two, multi);
                    info.cutoff = std_max(info.cutoff, info.min_cutoff_for_multi_body);
                }
            }
            log.push(format!(
                "Minimum cell size due to bonded interactions: {:.3} nm",
                info.min_cutoff_for_multi_body
            ));
            info.cellsize_limit = std_max(info.cellsize_limit, info.min_cutoff_for_multi_body);
        }

        if info.may_have_split_constraints && options.constraint_communication_range <= 0.0 {
            let (range, text) = constraint_range()?;
            log.push(text);
            info.constraint_communication_range = range;
            log.push(format!("Estimated maximum distance required for P-LINCS: {range:.3} nm"));
            if range > info.cellsize_limit {
                log.push(
                    "This distance will limit the DD cell size, you can override this with -rcon"
                        .to_owned(),
                );
            }
        } else if options.constraint_communication_range > 0.0 {
            // Also without split constraints: the limit can be meant for virtual sites.
            info.constraint_communication_range = options.constraint_communication_range;
            log.push(format!(
                "User supplied maximum distance required for P-LINCS: {:.3} nm",
                info.constraint_communication_range
            ));
        }
        info.cellsize_limit = std_max(info.cellsize_limit, info.constraint_communication_range);
        Ok((info, log))
    }
}
