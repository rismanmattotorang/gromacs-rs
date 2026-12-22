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
// Ported from: src/gromacs/gmxpreprocess/topdirs.cpp @ ee69e670
//! The directives of topology files, such as `[ atoms ]`, the order in which they may
//! come, and the functions behind their type numbers.

use gmx_core::{GmxError, GmxResult};
use gmx_topology::InteractionFunction;

use crate::scan::equal_minimal;

macro_rules! directives {
    ($($(#[$doc:meta])* $variant:ident = $name:literal after [$($needed:ident),*],)*) => {
        /// A directive.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        #[repr(usize)]
        pub enum Directive {
            $($(#[$doc])* $variant,)*
        }

        impl Directive {
            /// All directives.
            pub const ALL: &[Self] = &[$(Self::$variant,)*];

            /// The name in topology files.
            #[must_use]
            pub fn name(self) -> &'static str {
                match self { $(Self::$variant => $name,)* }
            }

            /// The directives of which one must have come before; none if empty.
            fn needed(self) -> &'static [Self] {
                match self { $(Self::$variant => &[$(Self::$needed),*],)* }
            }
        }
    };
}

directives! {
    /// Function and combination rule of the non-bonded interactions.
    Defaults = "defaults" after [],
    /// Atom types.
    AtomTypes = "atomtypes" after [Defaults],
    /// Bond types.
    BondTypes = "bondtypes" after [AtomTypes],
    /// Constraint types.
    ConstraintTypes = "constrainttypes" after [AtomTypes],
    /// Types of 1-4 pairs.
    PairTypes = "pairtypes" after [AtomTypes],
    /// Angle types.
    AngleTypes = "angletypes" after [AtomTypes],
    /// Dihedral types.
    DihedralTypes = "dihedraltypes" after [AtomTypes],
    /// Non-bonded parameters of pairs of atom types.
    NonbondParams = "nonbond_params" after [AtomTypes],
    /// Ignored, from old force fields.
    ImplicitGenbornParams = "implicit_genborn_params" after [AtomTypes],
    /// Ignored, from old force fields.
    ImplicitSurfaceParams = "implicit_surface_params" after [AtomTypes],
    /// Dihedral energy correction maps.
    CmapTypes = "cmaptypes" after [AtomTypes],
    // The directives above cannot come after `moleculetype`.
    /// A molecule type.
    MoleculeType = "moleculetype" after [AtomTypes],
    /// Its atoms.
    Atoms = "atoms" after [MoleculeType],
    /// Virtual sites at an atom.
    VirtualSites1 = "virtual_sites1" after [Atoms],
    /// Virtual sites from two atoms.
    VirtualSites2 = "virtual_sites2" after [Atoms],
    /// Virtual sites from three atoms.
    VirtualSites3 = "virtual_sites3" after [Atoms],
    /// Virtual sites from four atoms.
    VirtualSites4 = "virtual_sites4" after [Atoms],
    /// Virtual sites from any number of atoms.
    VirtualSitesN = "virtual_sitesn" after [Atoms],
    /// Bonds.
    Bonds = "bonds" after [Atoms],
    /// Exclusions.
    Exclusions = "exclusions" after [Bonds, Constraints, Settles],
    /// 1-4 pairs.
    Pairs = "pairs" after [Atoms],
    /// Non-bonded interactions of single pairs.
    PairsNb = "pairs_nb" after [Atoms],
    /// Angles.
    Angles = "angles" after [Atoms],
    /// Dihedrals.
    Dihedrals = "dihedrals" after [Atoms],
    /// Constraints.
    Constraints = "constraints" after [Atoms],
    /// Rigid water molecules.
    Settles = "settles" after [Atoms],
    /// Polarisation.
    Polarization = "polarization" after [Atoms],
    /// Polarisation of water.
    WaterPolarization = "water_polarization" after [Atoms],
    /// Thole polarisation.
    TholePolarization = "thole_polarization" after [Atoms],
    /// The name of the system.
    System = "system" after [MoleculeType],
    /// The molecules in the system.
    Molecules = "molecules" after [System],
    /// Position restraints.
    PositionRestraints = "position_restraints" after [Atoms],
    /// Restraints of angles between two pairs of atoms.
    AngleRestraints = "angle_restraints" after [Atoms],
    /// Restraints of angles with the z axis.
    AngleRestraintsZ = "angle_restraints_z" after [Atoms],
    /// Distance restraints.
    DistanceRestraints = "distance_restraints" after [Atoms],
    /// Orientation restraints.
    OrientationRestraints = "orientation_restraints" after [Atoms],
    /// Dihedral restraints.
    DihedralRestraints = "dihedral_restraints" after [Atoms],
    /// Interactions with a correction map.
    Cmap = "cmap" after [Atoms],
    /// Interactions between molecules.
    IntermolecularInteractions = "intermolecular_interactions" after [Molecules],
}

impl Directive {
    /// The directive with a name, without regard to case, `-` and `_`; `dummies…` stands for
    /// `virtual_sites…` (`str2dir`).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let old = [
            ("dummies1", Self::VirtualSites1),
            ("dummies2", Self::VirtualSites2),
            ("dummies3", Self::VirtualSites3),
            ("dummies4", Self::VirtualSites4),
            ("dummiesn", Self::VirtualSitesN),
        ];
        let known = Self::ALL.iter().map(|d| (d.name(), *d));
        known.chain(old).find(|(n, _)| equal_minimal(n, name)).map(|(_, d)| d)
    }
}

/// The directives that have come so far (`DirStack`).
#[derive(Debug, Clone, Default)]
pub(crate) struct Seen(Vec<Directive>);

impl Seen {
    /// Adds a directive if it may come here (`DS_Check_Order`, `DS_Push`).
    pub(crate) fn push(&mut self, d: Directive) -> bool {
        let has = |d: &Directive| self.0.contains(d);
        if d < Directive::MoleculeType && has(&Directive::MoleculeType) {
            return false;
        }
        let allowed = d.needed().is_empty() || d.needed().iter().any(has);
        if allowed && !has(&d) {
            self.0.push(d);
        }
        allowed
    }
}

/// The function that a type number stands for (`ifunc_index`).
///
/// # Errors
/// [`GmxError::InvalidInput`] for a number that the directive does not have.
pub fn interaction_function(d: Directive, number: i32) -> GmxResult<InteractionFunction> {
    use InteractionFunction as F;
    let invalid = |what: &str| Err(GmxError::InvalidInput(format!("Invalid {what} type {number}")));
    Ok(match (d, number) {
        (Directive::BondTypes | Directive::Bonds, _) => match number {
            1 => F::Bonds,
            2 => F::Gromos96Bonds,
            3 => F::MorsePotential,
            4 => F::CubicBonds,
            5 => F::ConnectBonds,
            6 => F::HarmonicPotential,
            7 => F::FeneBonds,
            8 => F::TabulatedBonds,
            9 => F::TabulatedBondsNoCoupling,
            10 => F::RestraintBonds,
            _ => return invalid("bond"),
        },
        (Directive::Angles | Directive::AngleTypes, _) => match number {
            1 => F::Angles,
            2 => F::Gromos96Angles,
            3 => F::CrossBondBonds,
            4 => F::CrossBondAngles,
            5 => F::UreyBradleyPotential,
            6 => F::QuarticAngles,
            8 => F::TabulatedAngles,
            9 => F::LinearAngles,
            10 => F::RestrictedBendingPotential,
            _ => return invalid("angle"),
        },
        (Directive::Pairs | Directive::PairTypes, 1) | (Directive::PairTypes, 2) => {
            F::LennardJones14
        }
        (Directive::Pairs, 2) => F::LennardJonesCoulomb14Q,
        (Directive::Pairs | Directive::PairTypes, _) => return invalid("pairs"),
        (Directive::PairsNb, _) => F::LennardJonesCoulombNonBondedPairs,
        (Directive::Dihedrals | Directive::DihedralTypes, _) => match number {
            1 | 9 => F::ProperDihedrals,
            2 => F::ImproperDihedrals,
            3 => F::RyckaertBellemansDihedrals,
            4 => F::PeriodicImproperDihedrals,
            5 => F::FourierDihedrals,
            8 => F::TabulatedDihedrals,
            10 => F::RestrictedTorsionPotential,
            11 => F::CombinedBendingTorsionPotential,
            _ => return invalid("dihedral"),
        },
        (Directive::CmapTypes | Directive::Cmap, _) => F::DihedralEnergyCorrectionMap,
        (Directive::NonbondParams, 1) => F::LennardJonesShortRange,
        (Directive::NonbondParams, _) => F::BuckinghamShortRange,
        (Directive::VirtualSites1, 1) => F::VirtualSite1,
        (Directive::VirtualSites1, _) => return invalid("vsites1"),
        (Directive::VirtualSites2, 1) => F::VirtualSite2,
        (Directive::VirtualSites2, 2) => F::VirtualSite2FixedDistance,
        (Directive::VirtualSites2, _) => return invalid("vsites2"),
        (Directive::VirtualSites3, 1) => F::VirtualSite3,
        (Directive::VirtualSites3, 2) => F::VirtualSite3FixedDistance,
        (Directive::VirtualSites3, 3) => F::VirtualSite3FixedAngleDistance,
        (Directive::VirtualSites3, 4) => F::VirtualSite3Outside,
        (Directive::VirtualSites3, _) => return invalid("vsites3"),
        (Directive::VirtualSites4, 1) => F::VirtualSite4FixedDistance,
        (Directive::VirtualSites4, 2) => F::VirtualSite4FixedDistanceNormalization,
        (Directive::VirtualSites4, _) => return invalid("vsites4"),
        (Directive::VirtualSitesN, _) => F::VirtualSiteN,
        (Directive::Constraints | Directive::ConstraintTypes, 1) => F::Constraints,
        (Directive::Constraints | Directive::ConstraintTypes, 2) => F::ConstraintsNoCoupling,
        (Directive::Constraints | Directive::ConstraintTypes, _) => return invalid("constraints"),
        (Directive::Settles, _) => F::Settle,
        (Directive::PositionRestraints, 1) => F::PositionRestraints,
        (Directive::PositionRestraints, 2) => F::FlatBottomedPositionRestraints,
        (Directive::PositionRestraints, _) => return invalid("position restraint"),
        (Directive::Polarization, 1) => F::Polarization,
        (Directive::Polarization, 2) => F::AnharmonicPolarization,
        (Directive::Polarization, _) => return invalid("polarization"),
        (Directive::TholePolarization, _) => F::TholePolarization,
        (Directive::WaterPolarization, _) => F::WaterPolarization,
        (Directive::AngleRestraints, _) => F::AngleRestraints,
        (Directive::AngleRestraintsZ, _) => F::AngleZAxisRestraints,
        (Directive::DistanceRestraints, _) => F::DistanceRestraints,
        (Directive::OrientationRestraints, _) => F::OrientationRestraints,
        (Directive::DihedralRestraints, _) => F::DihedralRestraints,
        _ => {
            return Err(GmxError::Internal(format!("Directive {} has no interactions", d.name())));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_order() {
        assert_eq!(Directive::from_name("Virtual-Sites2"), Some(Directive::VirtualSites2));
        assert_eq!(Directive::from_name("dummies3"), Some(Directive::VirtualSites3));
        assert_eq!(Directive::from_name("none"), None);
        let mut seen = Seen::default();
        assert!(!seen.push(Directive::AtomTypes));
        assert!(seen.push(Directive::Defaults) && seen.push(Directive::AtomTypes));
        assert!(seen.push(Directive::MoleculeType) && !seen.push(Directive::BondTypes));
        assert!(seen.push(Directive::Atoms) && !seen.push(Directive::Exclusions));
        assert!(seen.push(Directive::Settles) && seen.push(Directive::Exclusions));
    }
}
