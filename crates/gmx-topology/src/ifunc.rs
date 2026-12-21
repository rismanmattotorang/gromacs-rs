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
// Ported from: src/gromacs/topology/include/gromacs/topology/ifunc.h @ ee69e670

//! Interaction functions (`ifunc.h`): the enumeration, its table of names, atom and
//! parameter counts, and the category flags.
//!
//! The enumeration and the table are generated from the upstream header and checked
//! against the pinned GROMACS by `differential_topology`.

/// Category flags of an interaction function (`sc_ifc*`).
pub mod category {
    /// A bonded force is calculated (`sc_ifcBondedForce`).
    pub const BONDED_FORCE: u32 = 1 << 1;
    /// A virtual site (`sc_ifcVirtualSite`).
    pub const VIRTUAL_SITE: u32 = 1 << 2;
    /// A constraint or SETTLE (`sc_ifcConstraint`).
    pub const CONSTRAINT: u32 = 1 << 3;
    /// A bond, constraint or SETTLE that expresses connectivity (`sc_ifcChemicalBond`).
    pub const CHEMICAL_BOND: u32 = 1 << 4;
    /// A two-body bond `grompp` can manipulate (`sc_ifcBType`).
    pub const B_TYPE: u32 = 1 << 5;
    /// An angle (`sc_ifcAngle`).
    pub const ANGLE: u32 = 1 << 6;
    /// A dihedral (`sc_ifcDihedral`).
    pub const DIHEDRAL: u32 = 1 << 7;
    /// A pair interaction (`sc_ifcPair`).
    pub const PAIR: u32 = 1 << 8;
    /// A tabulated interaction (`sc_ifcTabulated`).
    pub const TABULATED: u32 = 1 << 9;
    /// The potential goes to zero at large distance (`sc_ifcZeroAtLargeDistances`).
    pub const ZERO_AT_LARGE_DISTANCES: u32 = 1 << 10;
}

/// One row of the interaction function table (`t_interaction_function`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InteractionInfo {
    /// Name used in files and dumps.
    pub name: &'static str,
    /// Name for printing (at most 14 characters).
    pub long_name: &'static str,
    /// Number of atoms of one interaction, 0 for pure energy terms.
    pub num_atoms: usize,
    /// Number of A-state parameters.
    pub num_params_a: usize,
    /// Number of B-state parameters.
    pub num_params_b: usize,
    /// Category flags, see [`category`].
    pub categories: u32,
}

/// Maximum number of atoms of one interaction (`MAXATOMLIST`).
pub const MAX_ATOM_LIST: usize = 6;
/// Maximum number of parameters of one interaction (`MAXFORCEPARAM`).
pub const MAX_FORCE_PARAM: usize = 12;
/// Number of Ryckaert-Bellemans coefficients (`NR_RBDIHS`).
pub const NR_RBDIHS: usize = 6;
/// Number of combined bending-torsion coefficients (`NR_CBTDIHS`).
pub const NR_CBTDIHS: usize = 6;
/// Number of Fourier dihedral coefficients (`NR_FOURDIHS`).
pub const NR_FOURDIHS: usize = 4;

/// Interaction function, in upstream order; the discriminant is the number stored in files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(i32)]
pub enum InteractionFunction {
    /// `BONDS` (Bond).
    Bonds = 0,
    /// `G96BONDS` (G96Bond).
    Gromos96Bonds = 1,
    /// `MORSE` (Morse).
    MorsePotential = 2,
    /// `CUBICBONDS` (Cubic Bonds).
    CubicBonds = 3,
    /// `CONNBONDS` (Connect Bonds).
    ConnectBonds = 4,
    /// `HARMONIC` (Harmonic Pot.).
    HarmonicPotential = 5,
    /// `FENEBONDS` (FENE Bonds).
    FeneBonds = 6,
    /// `TABBONDS` (Tab. Bonds).
    TabulatedBonds = 7,
    /// `TABBONDSNC` (Tab. Bonds NC).
    TabulatedBondsNoCoupling = 8,
    /// `RESTRAINTPOT` (Restraint Pot.).
    RestraintBonds = 9,
    /// `ANGLES` (Angle).
    Angles = 10,
    /// `G96ANGLES` (G96Angle).
    Gromos96Angles = 11,
    /// `RESTRANGLES` (Restr. Angles).
    RestrictedBendingPotential = 12,
    /// `LINEAR_ANGLES` (Lin. Angle).
    LinearAngles = 13,
    /// `CROSS_BOND_BOND` (Bond-Cross).
    CrossBondBonds = 14,
    /// `CROSS_BOND_ANGLE` (BA-Cross).
    CrossBondAngles = 15,
    /// `UREY_BRADLEY` (U-B).
    UreyBradleyPotential = 16,
    /// `QANGLES` (Quartic Angles).
    QuarticAngles = 17,
    /// `TABANGLES` (Tab. Angles).
    TabulatedAngles = 18,
    /// `PDIHS` (Proper Dih.).
    ProperDihedrals = 19,
    /// `RBDIHS` (Ryckaert-Bell.).
    RyckaertBellemansDihedrals = 20,
    /// `RESTRDIHS` (Restr. Dih.).
    RestrictedTorsionPotential = 21,
    /// `CBTDIHS` (CBT Dih.).
    CombinedBendingTorsionPotential = 22,
    /// `FOURDIHS` (Fourier Dih.).
    FourierDihedrals = 23,
    /// `IDIHS` (Improper Dih.).
    ImproperDihedrals = 24,
    /// `PIDIHS` (Per. Imp. Dih.).
    PeriodicImproperDihedrals = 25,
    /// `TABDIHS` (Tab. Dih.).
    TabulatedDihedrals = 26,
    /// `CMAP` (CMAP Dih.).
    DihedralEnergyCorrectionMap = 27,
    /// `GB12` (GB 1-2 Pol.).
    GeneralizedBorn12PolarizationUnused = 28,
    /// `GB13` (GB 1-3 Pol.).
    GeneralizedBorn13PolarizationUnused = 29,
    /// `GB14` (GB 1-4 Pol.).
    GeneralizedBorn14PolarizationUnused = 30,
    /// `GBPOL` (GB Polariz.).
    GeneralizedBornPolarizationUnused = 31,
    /// `NPSOLVATION` (Nonpolar Sol.).
    NonpolarSolvationUnused = 32,
    /// `LJ14` (LJ-14).
    LennardJones14 = 33,
    /// `COUL14` (Coulomb-14).
    Coulomb14 = 34,
    /// `LJC14_Q` (LJC-14 q).
    LennardJonesCoulomb14Q = 35,
    /// `LJC_NB` (LJC Pairs NB).
    LennardJonesCoulombNonBondedPairs = 36,
    /// `LJ_SR` (LJ (SR)).
    LennardJonesShortRange = 37,
    /// `BHAM` (Buck.ham (SR)).
    BuckinghamShortRange = 38,
    /// `LJ_LR` (LJ).
    LennardJonesLongRangeUnused = 39,
    /// `BHAM_LR` (B.ham).
    BuckinghamLongRangeUnused = 40,
    /// `DISPCORR` (Disper. corr.).
    DispersionCorrection = 41,
    /// `COUL_SR` (Coulomb (SR)).
    CoulombShortRange = 42,
    /// `COUL_LR` (Coul).
    CoulombLongRangeUnused = 43,
    /// `RF_EXCL` (RF excl.).
    ReactionFieldExclusion = 44,
    /// `COUL_RECIP` (Coul. recip.).
    CoulombReciprocalSpace = 45,
    /// `LJ_RECIP` (LJ recip.).
    LennardJonesReciprocalSpace = 46,
    /// `DPD` (DPD).
    DissipativeParticleDynamics = 47,
    /// `POLARIZATION` (Polarization).
    Polarization = 48,
    /// `WATERPOL` (Water Pol.).
    WaterPolarization = 49,
    /// `THOLE` (Thole Pol.).
    TholePolarization = 50,
    /// `ANHARM_POL` (Anharm. Pol.).
    AnharmonicPolarization = 51,
    /// `POSRES` (Position Rest.).
    PositionRestraints = 52,
    /// `FBPOSRES` (Flat-b. P-R.).
    FlatBottomedPositionRestraints = 53,
    /// `DISRES` (Dis. Rest.).
    DistanceRestraints = 54,
    /// `DISRESVIOL` (D.R.Viol. (nm)).
    DistanceRestraintViolations = 55,
    /// `ORIRES` (Orient. Rest.).
    OrientationRestraints = 56,
    /// `ORDEV` (Ori. R. RMSD).
    OrientationRestraintDeviations = 57,
    /// `ANGRES` (Angle Rest.).
    AngleRestraints = 58,
    /// `ANGRESZ` (Angle Rest. Z).
    AngleZAxisRestraints = 59,
    /// `DIHRES` (Dih. Rest.).
    DihedralRestraints = 60,
    /// `DIHRESVIOL` (Dih. Rest. Vi.).
    DihedralRestraintViolations = 61,
    /// `CONSTR` (Constraint).
    Constraints = 62,
    /// `CONSTRNC` (Constr. No Co.).
    ConstraintsNoCoupling = 63,
    /// `SETTLE` (Settle).
    Settle = 64,
    /// `VSITE1` (Virtual site 1).
    VirtualSite1 = 65,
    /// `VSITE2` (Virtual site 2).
    VirtualSite2 = 66,
    /// `VSITE2FD` (Virt. site 2fd).
    VirtualSite2FixedDistance = 67,
    /// `VSITE3` (Virtual site 3).
    VirtualSite3 = 68,
    /// `VSITE3FD` (Virt. site 3fd).
    VirtualSite3FixedDistance = 69,
    /// `VSITE3FAD` (Vir. site 3fad).
    VirtualSite3FixedAngleDistance = 70,
    /// `VSITE3OUT` (Vir. site 3out).
    VirtualSite3Outside = 71,
    /// `VSITE4FD` (Virt. site 4fd).
    VirtualSite4FixedDistance = 72,
    /// `VSITE4FDN` (Vir. site 4fdn).
    VirtualSite4FixedDistanceNormalization = 73,
    /// `VSITEN` (Virtual site N).
    VirtualSiteN = 74,
    /// `COM_PULL` (COM Pull En.).
    CenterOfMassPullingEnergy = 75,
    /// `DENSITYFIT` (Dens. fitting).
    DensityFitting = 76,
    /// `EQM` (Quantum En.).
    QuantumMechanicalRegionEnergy = 77,
    /// `ENNPOT` (NN Potential).
    NeuralNetworkPotentialEnergy = 78,
    /// `EPOT` (Potential).
    PotentialEnergy = 79,
    /// `EKIN` (Kinetic En.).
    KineticEnergy = 80,
    /// `ETOT` (Total Energy).
    TotalEnergy = 81,
    /// `ECONS` (Conserved En.).
    ConservedEnergy = 82,
    /// `TEMP` (Temperature).
    Temperature = 83,
    /// `VTEMP` (Vir. Temp.).
    VirialTemperatureUnused = 84,
    /// `PDISPCORR` (Pres. DC).
    PressureDispersionCorrection = 85,
    /// `PRES` (Pressure).
    Pressure = 86,
    /// `DH/DL_CON` (dH/dl constr.).
    DHdLambdaConstraint = 87,
    /// `DV/DL` (dVremain/dl).
    DVremainingdLambda = 88,
    /// `DK/DL` (dEkin/dl).
    DEkineticdLambda = 89,
    /// `DVC/DL` (dVcoul/dl).
    DVCoulombdLambda = 90,
    /// `DVV/DL` (dVvdw/dl).
    DVvanderWaalsdLambda = 91,
    /// `DVB/DL` (dVbonded/dl).
    DVbondeddLambda = 92,
    /// `DVR/DL` (dVrestraint/dl).
    DVrestraintdLambda = 93,
    /// `DVT/DL` (dVtemp/dl).
    DVtemperaturedLambda = 94,
}

/// Number of interaction functions (`InteractionFunction::Count` upstream).
pub const NUM_INTERACTION_FUNCTIONS: usize = 95;

/// Every interaction function in upstream order.
pub const ALL_INTERACTION_FUNCTIONS: [InteractionFunction; NUM_INTERACTION_FUNCTIONS] = [
    InteractionFunction::Bonds,
    InteractionFunction::Gromos96Bonds,
    InteractionFunction::MorsePotential,
    InteractionFunction::CubicBonds,
    InteractionFunction::ConnectBonds,
    InteractionFunction::HarmonicPotential,
    InteractionFunction::FeneBonds,
    InteractionFunction::TabulatedBonds,
    InteractionFunction::TabulatedBondsNoCoupling,
    InteractionFunction::RestraintBonds,
    InteractionFunction::Angles,
    InteractionFunction::Gromos96Angles,
    InteractionFunction::RestrictedBendingPotential,
    InteractionFunction::LinearAngles,
    InteractionFunction::CrossBondBonds,
    InteractionFunction::CrossBondAngles,
    InteractionFunction::UreyBradleyPotential,
    InteractionFunction::QuarticAngles,
    InteractionFunction::TabulatedAngles,
    InteractionFunction::ProperDihedrals,
    InteractionFunction::RyckaertBellemansDihedrals,
    InteractionFunction::RestrictedTorsionPotential,
    InteractionFunction::CombinedBendingTorsionPotential,
    InteractionFunction::FourierDihedrals,
    InteractionFunction::ImproperDihedrals,
    InteractionFunction::PeriodicImproperDihedrals,
    InteractionFunction::TabulatedDihedrals,
    InteractionFunction::DihedralEnergyCorrectionMap,
    InteractionFunction::GeneralizedBorn12PolarizationUnused,
    InteractionFunction::GeneralizedBorn13PolarizationUnused,
    InteractionFunction::GeneralizedBorn14PolarizationUnused,
    InteractionFunction::GeneralizedBornPolarizationUnused,
    InteractionFunction::NonpolarSolvationUnused,
    InteractionFunction::LennardJones14,
    InteractionFunction::Coulomb14,
    InteractionFunction::LennardJonesCoulomb14Q,
    InteractionFunction::LennardJonesCoulombNonBondedPairs,
    InteractionFunction::LennardJonesShortRange,
    InteractionFunction::BuckinghamShortRange,
    InteractionFunction::LennardJonesLongRangeUnused,
    InteractionFunction::BuckinghamLongRangeUnused,
    InteractionFunction::DispersionCorrection,
    InteractionFunction::CoulombShortRange,
    InteractionFunction::CoulombLongRangeUnused,
    InteractionFunction::ReactionFieldExclusion,
    InteractionFunction::CoulombReciprocalSpace,
    InteractionFunction::LennardJonesReciprocalSpace,
    InteractionFunction::DissipativeParticleDynamics,
    InteractionFunction::Polarization,
    InteractionFunction::WaterPolarization,
    InteractionFunction::TholePolarization,
    InteractionFunction::AnharmonicPolarization,
    InteractionFunction::PositionRestraints,
    InteractionFunction::FlatBottomedPositionRestraints,
    InteractionFunction::DistanceRestraints,
    InteractionFunction::DistanceRestraintViolations,
    InteractionFunction::OrientationRestraints,
    InteractionFunction::OrientationRestraintDeviations,
    InteractionFunction::AngleRestraints,
    InteractionFunction::AngleZAxisRestraints,
    InteractionFunction::DihedralRestraints,
    InteractionFunction::DihedralRestraintViolations,
    InteractionFunction::Constraints,
    InteractionFunction::ConstraintsNoCoupling,
    InteractionFunction::Settle,
    InteractionFunction::VirtualSite1,
    InteractionFunction::VirtualSite2,
    InteractionFunction::VirtualSite2FixedDistance,
    InteractionFunction::VirtualSite3,
    InteractionFunction::VirtualSite3FixedDistance,
    InteractionFunction::VirtualSite3FixedAngleDistance,
    InteractionFunction::VirtualSite3Outside,
    InteractionFunction::VirtualSite4FixedDistance,
    InteractionFunction::VirtualSite4FixedDistanceNormalization,
    InteractionFunction::VirtualSiteN,
    InteractionFunction::CenterOfMassPullingEnergy,
    InteractionFunction::DensityFitting,
    InteractionFunction::QuantumMechanicalRegionEnergy,
    InteractionFunction::NeuralNetworkPotentialEnergy,
    InteractionFunction::PotentialEnergy,
    InteractionFunction::KineticEnergy,
    InteractionFunction::TotalEnergy,
    InteractionFunction::ConservedEnergy,
    InteractionFunction::Temperature,
    InteractionFunction::VirialTemperatureUnused,
    InteractionFunction::PressureDispersionCorrection,
    InteractionFunction::Pressure,
    InteractionFunction::DHdLambdaConstraint,
    InteractionFunction::DVremainingdLambda,
    InteractionFunction::DEkineticdLambda,
    InteractionFunction::DVCoulombdLambda,
    InteractionFunction::DVvanderWaalsdLambda,
    InteractionFunction::DVbondeddLambda,
    InteractionFunction::DVrestraintdLambda,
    InteractionFunction::DVtemperaturedLambda,
];

/// The table `interaction_function` of `ifunc.h`.
pub const INTERACTION_FUNCTIONS: [InteractionInfo; NUM_INTERACTION_FUNCTIONS] = [
    InteractionInfo {
        name: "BONDS",
        long_name: "Bond",
        num_atoms: 2,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE | category::CHEMICAL_BOND | category::B_TYPE,
    },
    InteractionInfo {
        name: "G96BONDS",
        long_name: "G96Bond",
        num_atoms: 2,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE | category::CHEMICAL_BOND | category::B_TYPE,
    },
    InteractionInfo {
        name: "MORSE",
        long_name: "Morse",
        num_atoms: 2,
        num_params_a: 3,
        num_params_b: 3,
        categories: category::BONDED_FORCE | category::CHEMICAL_BOND | category::B_TYPE,
    },
    InteractionInfo {
        name: "CUBICBONDS",
        long_name: "Cubic Bonds",
        num_atoms: 2,
        num_params_a: 3,
        num_params_b: 0,
        categories: category::BONDED_FORCE | category::CHEMICAL_BOND | category::B_TYPE,
    },
    InteractionInfo {
        name: "CONNBONDS",
        long_name: "Connect Bonds",
        num_atoms: 2,
        num_params_a: 0,
        num_params_b: 0,
        categories: category::BONDED_FORCE | category::CHEMICAL_BOND,
    },
    InteractionInfo {
        name: "HARMONIC",
        long_name: "Harmonic Pot.",
        num_atoms: 2,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "FENEBONDS",
        long_name: "FENE Bonds",
        num_atoms: 2,
        num_params_a: 2,
        num_params_b: 0,
        categories: category::BONDED_FORCE | category::CHEMICAL_BOND,
    },
    InteractionInfo {
        name: "TABBONDS",
        long_name: "Tab. Bonds",
        num_atoms: 2,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE
            | category::CHEMICAL_BOND
            | category::B_TYPE
            | category::TABULATED,
    },
    InteractionInfo {
        name: "TABBONDSNC",
        long_name: "Tab. Bonds NC",
        num_atoms: 2,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE
            | category::TABULATED
            | category::ZERO_AT_LARGE_DISTANCES,
    },
    InteractionInfo {
        name: "RESTRAINTPOT",
        long_name: "Restraint Pot.",
        num_atoms: 2,
        num_params_a: 4,
        num_params_b: 4,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "ANGLES",
        long_name: "Angle",
        num_atoms: 3,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE | category::ANGLE,
    },
    InteractionInfo {
        name: "G96ANGLES",
        long_name: "G96Angle",
        num_atoms: 3,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE | category::ANGLE,
    },
    InteractionInfo {
        name: "RESTRANGLES",
        long_name: "Restr. Angles",
        num_atoms: 3,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE | category::ANGLE,
    },
    InteractionInfo {
        name: "LINEAR_ANGLES",
        long_name: "Lin. Angle",
        num_atoms: 3,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE | category::ANGLE,
    },
    InteractionInfo {
        name: "CROSS_BOND_BOND",
        long_name: "Bond-Cross",
        num_atoms: 3,
        num_params_a: 3,
        num_params_b: 0,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "CROSS_BOND_ANGLE",
        long_name: "BA-Cross",
        num_atoms: 3,
        num_params_a: 4,
        num_params_b: 0,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "UREY_BRADLEY",
        long_name: "U-B",
        num_atoms: 3,
        num_params_a: 4,
        num_params_b: 4,
        categories: category::BONDED_FORCE | category::ANGLE,
    },
    InteractionInfo {
        name: "QANGLES",
        long_name: "Quartic Angles",
        num_atoms: 3,
        num_params_a: 6,
        num_params_b: 0,
        categories: category::BONDED_FORCE | category::ANGLE,
    },
    InteractionInfo {
        name: "TABANGLES",
        long_name: "Tab. Angles",
        num_atoms: 3,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE | category::TABULATED | category::ANGLE,
    },
    InteractionInfo {
        name: "PDIHS",
        long_name: "Proper Dih.",
        num_atoms: 4,
        num_params_a: 3,
        num_params_b: 3,
        categories: category::BONDED_FORCE | category::DIHEDRAL,
    },
    InteractionInfo {
        name: "RBDIHS",
        long_name: "Ryckaert-Bell.",
        num_atoms: 4,
        num_params_a: 6,
        num_params_b: 6,
        categories: category::BONDED_FORCE | category::DIHEDRAL,
    },
    InteractionInfo {
        name: "RESTRDIHS",
        long_name: "Restr. Dih.",
        num_atoms: 4,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE | category::DIHEDRAL,
    },
    InteractionInfo {
        name: "CBTDIHS",
        long_name: "CBT Dih.",
        num_atoms: 4,
        num_params_a: 6,
        num_params_b: 6,
        categories: category::BONDED_FORCE | category::DIHEDRAL,
    },
    InteractionInfo {
        name: "FOURDIHS",
        long_name: "Fourier Dih.",
        num_atoms: 4,
        num_params_a: 4,
        num_params_b: 4,
        categories: category::BONDED_FORCE | category::DIHEDRAL,
    },
    InteractionInfo {
        name: "IDIHS",
        long_name: "Improper Dih.",
        num_atoms: 4,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE | category::DIHEDRAL,
    },
    InteractionInfo {
        name: "PIDIHS",
        long_name: "Per. Imp. Dih.",
        num_atoms: 4,
        num_params_a: 3,
        num_params_b: 3,
        categories: category::BONDED_FORCE | category::DIHEDRAL,
    },
    InteractionInfo {
        name: "TABDIHS",
        long_name: "Tab. Dih.",
        num_atoms: 4,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE | category::DIHEDRAL | category::TABULATED,
    },
    InteractionInfo {
        name: "CMAP",
        long_name: "CMAP Dih.",
        num_atoms: 5,
        num_params_a: 1,
        num_params_b: 1,
        categories: category::BONDED_FORCE | category::DIHEDRAL,
    },
    InteractionInfo {
        name: "GB12",
        long_name: "GB 1-2 Pol.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "GB13",
        long_name: "GB 1-3 Pol.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "GB14",
        long_name: "GB 1-4 Pol.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "GBPOL",
        long_name: "GB Polariz.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "NPSOLVATION",
        long_name: "Nonpolar Sol.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "LJ14",
        long_name: "LJ-14",
        num_atoms: 2,
        num_params_a: 2,
        num_params_b: 2,
        categories: category::BONDED_FORCE | category::PAIR | category::ZERO_AT_LARGE_DISTANCES,
    },
    InteractionInfo {
        name: "COUL14",
        long_name: "Coulomb-14",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "LJC14_Q",
        long_name: "LJC-14 q",
        num_atoms: 2,
        num_params_a: 5,
        num_params_b: 0,
        categories: category::BONDED_FORCE | category::PAIR | category::ZERO_AT_LARGE_DISTANCES,
    },
    InteractionInfo {
        name: "LJC_NB",
        long_name: "LJC Pairs NB",
        num_atoms: 2,
        num_params_a: 4,
        num_params_b: 0,
        categories: category::BONDED_FORCE | category::PAIR | category::ZERO_AT_LARGE_DISTANCES,
    },
    InteractionInfo {
        name: "LJ_SR",
        long_name: "LJ (SR)",
        num_atoms: 2,
        num_params_a: 2,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "BHAM",
        long_name: "Buck.ham (SR)",
        num_atoms: 2,
        num_params_a: 3,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "LJ_LR",
        long_name: "LJ",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "BHAM_LR",
        long_name: "B.ham",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "DISPCORR",
        long_name: "Disper. corr.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "COUL_SR",
        long_name: "Coulomb (SR)",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "COUL_LR",
        long_name: "Coul",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "RF_EXCL",
        long_name: "RF excl.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "COUL_RECIP",
        long_name: "Coul. recip.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "LJ_RECIP",
        long_name: "LJ recip.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "DPD",
        long_name: "DPD",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "POLARIZATION",
        long_name: "Polarization",
        num_atoms: 2,
        num_params_a: 1,
        num_params_b: 0,
        categories: category::BONDED_FORCE | category::CHEMICAL_BOND,
    },
    InteractionInfo {
        name: "WATERPOL",
        long_name: "Water Pol.",
        num_atoms: 5,
        num_params_a: 6,
        num_params_b: 0,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "THOLE",
        long_name: "Thole Pol.",
        num_atoms: 4,
        num_params_a: 3,
        num_params_b: 0,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "ANHARM_POL",
        long_name: "Anharm. Pol.",
        num_atoms: 2,
        num_params_a: 3,
        num_params_b: 0,
        categories: category::BONDED_FORCE | category::CHEMICAL_BOND,
    },
    InteractionInfo {
        name: "POSRES",
        long_name: "Position Rest.",
        num_atoms: 1,
        num_params_a: 3,
        num_params_b: 3,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "FBPOSRES",
        long_name: "Flat-b. P-R.",
        num_atoms: 1,
        num_params_a: 3,
        num_params_b: 0,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "DISRES",
        long_name: "Dis. Rest.",
        num_atoms: 2,
        num_params_a: 6,
        num_params_b: 0,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "DISRESVIOL",
        long_name: "D.R.Viol. (nm)",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "ORIRES",
        long_name: "Orient. Rest.",
        num_atoms: 2,
        num_params_a: 6,
        num_params_b: 0,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "ORDEV",
        long_name: "Ori. R. RMSD",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "ANGRES",
        long_name: "Angle Rest.",
        num_atoms: 4,
        num_params_a: 3,
        num_params_b: 3,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "ANGRESZ",
        long_name: "Angle Rest. Z",
        num_atoms: 2,
        num_params_a: 3,
        num_params_b: 3,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "DIHRES",
        long_name: "Dih. Rest.",
        num_atoms: 4,
        num_params_a: 3,
        num_params_b: 3,
        categories: category::BONDED_FORCE,
    },
    InteractionInfo {
        name: "DIHRESVIOL",
        long_name: "Dih. Rest. Vi.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "CONSTR",
        long_name: "Constraint",
        num_atoms: 2,
        num_params_a: 1,
        num_params_b: 1,
        categories: category::CONSTRAINT | category::CHEMICAL_BOND,
    },
    InteractionInfo {
        name: "CONSTRNC",
        long_name: "Constr. No Co.",
        num_atoms: 2,
        num_params_a: 1,
        num_params_b: 1,
        categories: category::CONSTRAINT,
    },
    InteractionInfo {
        name: "SETTLE",
        long_name: "Settle",
        num_atoms: 3,
        num_params_a: 2,
        num_params_b: 0,
        categories: category::CONSTRAINT | category::CHEMICAL_BOND,
    },
    InteractionInfo {
        name: "VSITE1",
        long_name: "Virtual site 1",
        num_atoms: 2,
        num_params_a: 0,
        num_params_b: 0,
        categories: category::VIRTUAL_SITE,
    },
    InteractionInfo {
        name: "VSITE2",
        long_name: "Virtual site 2",
        num_atoms: 3,
        num_params_a: 1,
        num_params_b: 0,
        categories: category::VIRTUAL_SITE,
    },
    InteractionInfo {
        name: "VSITE2FD",
        long_name: "Virt. site 2fd",
        num_atoms: 3,
        num_params_a: 1,
        num_params_b: 0,
        categories: category::VIRTUAL_SITE,
    },
    InteractionInfo {
        name: "VSITE3",
        long_name: "Virtual site 3",
        num_atoms: 4,
        num_params_a: 2,
        num_params_b: 0,
        categories: category::VIRTUAL_SITE,
    },
    InteractionInfo {
        name: "VSITE3FD",
        long_name: "Virt. site 3fd",
        num_atoms: 4,
        num_params_a: 2,
        num_params_b: 0,
        categories: category::VIRTUAL_SITE,
    },
    InteractionInfo {
        name: "VSITE3FAD",
        long_name: "Vir. site 3fad",
        num_atoms: 4,
        num_params_a: 2,
        num_params_b: 0,
        categories: category::VIRTUAL_SITE,
    },
    InteractionInfo {
        name: "VSITE3OUT",
        long_name: "Vir. site 3out",
        num_atoms: 4,
        num_params_a: 3,
        num_params_b: 0,
        categories: category::VIRTUAL_SITE,
    },
    InteractionInfo {
        name: "VSITE4FD",
        long_name: "Virt. site 4fd",
        num_atoms: 5,
        num_params_a: 3,
        num_params_b: 0,
        categories: category::VIRTUAL_SITE,
    },
    InteractionInfo {
        name: "VSITE4FDN",
        long_name: "Vir. site 4fdn",
        num_atoms: 5,
        num_params_a: 3,
        num_params_b: 0,
        categories: category::VIRTUAL_SITE,
    },
    InteractionInfo {
        name: "VSITEN",
        long_name: "Virtual site N",
        num_atoms: 2,
        num_params_a: 2,
        num_params_b: 0,
        categories: category::VIRTUAL_SITE,
    },
    InteractionInfo {
        name: "COM_PULL",
        long_name: "COM Pull En.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "DENSITYFIT",
        long_name: "Dens. fitting",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "EQM",
        long_name: "Quantum En.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "ENNPOT",
        long_name: "NN Potential",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "EPOT",
        long_name: "Potential",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "EKIN",
        long_name: "Kinetic En.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "ETOT",
        long_name: "Total Energy",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "ECONS",
        long_name: "Conserved En.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "TEMP",
        long_name: "Temperature",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "VTEMP",
        long_name: "Vir. Temp.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "PDISPCORR",
        long_name: "Pres. DC",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "PRES",
        long_name: "Pressure",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "DH/DL_CON",
        long_name: "dH/dl constr.",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "DV/DL",
        long_name: "dVremain/dl",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "DK/DL",
        long_name: "dEkin/dl",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "DVC/DL",
        long_name: "dVcoul/dl",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "DVV/DL",
        long_name: "dVvdw/dl",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "DVB/DL",
        long_name: "dVbonded/dl",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "DVR/DL",
        long_name: "dVrestraint/dl",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
    InteractionInfo {
        name: "DVT/DL",
        long_name: "dVtemp/dl",
        num_atoms: 0,
        num_params_a: 0,
        num_params_b: 0,
        categories: 0,
    },
];

impl InteractionFunction {
    /// The function with file number `value`, if there is one.
    #[must_use]
    pub fn from_i32(value: i32) -> Option<Self> {
        usize::try_from(value).ok().and_then(|i| ALL_INTERACTION_FUNCTIONS.get(i).copied())
    }

    /// Position in the upstream enumeration.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The table row of this function.
    #[must_use]
    pub const fn info(self) -> &'static InteractionInfo {
        &INTERACTION_FUNCTIONS[self as usize]
    }

    /// Number of atoms of one interaction (`NRAL`).
    #[must_use]
    pub const fn num_atoms(self) -> usize {
        self.info().num_atoms
    }

    /// Number of parameters, A and B state together (`NRFP`).
    #[must_use]
    pub const fn num_params(self) -> usize {
        self.info().num_params_a + self.info().num_params_b
    }

    /// Whether any of the category flags in `flags` is set.
    #[must_use]
    pub const fn is(self, flags: u32) -> bool {
        self.info().categories & flags != 0
    }

    /// `IS_RESTRAINT_TYPE`.
    #[must_use]
    pub const fn is_restraint(self) -> bool {
        matches!(
            self,
            Self::PositionRestraints
                | Self::FlatBottomedPositionRestraints
                | Self::DistanceRestraints
                | Self::RestraintBonds
                | Self::DistanceRestraintViolations
                | Self::OrientationRestraints
                | Self::OrientationRestraintDeviations
                | Self::AngleRestraints
                | Self::AngleZAxisRestraints
                | Self::DihedralRestraints
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_and_enumeration_agree() {
        assert_eq!(NUM_INTERACTION_FUNCTIONS, 95);
        for (i, f) in ALL_INTERACTION_FUNCTIONS.iter().enumerate() {
            assert_eq!(f.index(), i);
            assert_eq!(InteractionFunction::from_i32(i as i32), Some(*f));
            assert!(f.info().long_name.len() <= 14, "{}", f.info().long_name);
            assert!(f.num_atoms() <= MAX_ATOM_LIST && f.num_params() <= MAX_FORCE_PARAM);
        }
        assert_eq!(InteractionFunction::from_i32(-1), None);
        assert_eq!(InteractionFunction::from_i32(95), None);
        assert_eq!(InteractionFunction::Settle.info().name, "SETTLE");
        assert_eq!(InteractionFunction::Bonds.num_params(), 4);
        assert_eq!(InteractionFunction::DihedralEnergyCorrectionMap.num_atoms(), 5);
        assert!(InteractionFunction::Settle.is(category::CONSTRAINT));
        assert!(!InteractionFunction::Angles.is(category::CONSTRAINT | category::VIRTUAL_SITE));
        assert!(InteractionFunction::DihedralRestraints.is_restraint());
        assert!(!InteractionFunction::Bonds.is_restraint());
        assert_eq!(InteractionFunction::DVtemperaturedLambda.index(), 94);
    }
}
