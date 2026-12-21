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
// Ported from: src/gromacs/fileio/tpxio.cpp @ ee69e670

//! Run input file versions (`enum tpxv`, `TpxGeneration`) and the table of interaction
//! functions added over time (`ftupd`). The version constants are generated from the
//! upstream enumeration.

use gmx_topology::InteractionFunction as F;

/// File versions at which the format changed (`enum tpxv`).
#[allow(missing_docs)]
pub mod tpxv {
    pub const PRE96_VERSION51: i32 = 51;
    pub const PRE96_VERSION53: i32 = 53;
    pub const PRE96_VERSION56: i32 = 56;
    pub const PRE96_VERSION57: i32 = 57;
    pub const PRE96_VERSION58: i32 = 58;
    pub const PRE96_VERSION59: i32 = 59;
    pub const PRE96_VERSION60: i32 = 60;
    pub const PRE96_VERSION61: i32 = 61;
    pub const PRE96_VERSION62: i32 = 62;
    pub const PRE96_VERSION63: i32 = 63;
    pub const PRE96_VERSION64: i32 = 64;
    pub const PRE96_VERSION65: i32 = 65;
    pub const PRE96_VERSION66: i32 = 66;
    pub const PRE96_VERSION67: i32 = 67;
    pub const PRE96_VERSION68: i32 = 68;
    pub const PRE96_VERSION69: i32 = 69;
    pub const PRE96_VERSION70: i32 = 70;
    pub const PRE96_VERSION71: i32 = 71;
    pub const PRE96_VERSION72: i32 = 72;
    pub const PRE96_VERSION73: i32 = 73;
    pub const PRE96_VERSION74: i32 = 74;
    pub const PRE96_VERSION76: i32 = 76;
    pub const PRE96_VERSION77: i32 = 77;
    pub const PRE96_VERSION78: i32 = 78;
    pub const PRE96_VERSION79: i32 = 79;
    pub const PRE96_VERSION80: i32 = 80;
    pub const PRE96_VERSION81: i32 = 81;
    pub const PRE96_VERSION82: i32 = 82;
    pub const PRE96_VERSION83: i32 = 83;
    pub const PRE96_VERSION90: i32 = 90;
    pub const PRE96_VERSION92: i32 = 92;
    pub const PRE96_VERSION93: i32 = 93;
    pub const PRE96_VERSION94: i32 = 94;
    pub const PRE96_VERSION95: i32 = 95;
    pub const COMPUTATIONAL_ELECTROPHYSIOLOGY: i32 = 96;
    pub const USE64_BIT_RANDOM_SEED: i32 = 97;
    pub const RESTRICTED_BENDING_AND_COMBINED_ANGLE_TORSION_POTENTIALS: i32 = 98;
    pub const INTERACTIVE_MOLECULAR_DYNAMICS: i32 = 99;
    pub const REMOVE_OBSOLETE_PARAMETERS1: i32 = 100;
    pub const PULL_COORD_TYPE_GEOM: i32 = 101;
    pub const PULL_GEOM_DIR_REL: i32 = 102;
    pub const INTERMOLECULAR_BONDEDS: i32 = 103;
    pub const COMP_EL_WITH_SWAP_LAYER_OFFSET: i32 = 104;
    pub const COMP_EL_POLYATOMIC_IONS_AND_MULTIPLE_ION_TYPES: i32 = 105;
    pub const REMOVE_ADRESS: i32 = 106;
    pub const PULL_COORD_NGROUP: i32 = 107;
    pub const REMOVE_TWIN_RANGE: i32 = 108;
    pub const REPLACE_PULL_PRINT_COM12: i32 = 109;
    pub const PULL_EXTERNAL_POTENTIAL: i32 = 110;
    pub const GENERIC_PARAMS_FOR_ELECTRIC_FIELD: i32 = 111;
    pub const ACCELERATED_WEIGHT_HISTOGRAM: i32 = 112;
    pub const REMOVE_IMPLICIT_SOLVATION: i32 = 113;
    pub const PULL_PREV_STEP_COMAS_REFERENCE: i32 = 114;
    pub const MIMIC_QMMM: i32 = 115;
    pub const PULL_AVERAGE: i32 = 116;
    pub const GENERIC_INTERNAL_PARAMETERS: i32 = 117;
    pub const VSITE2_FD: i32 = 118;
    pub const ADD_SIZE_FIELD: i32 = 119;
    pub const STORE_NON_BONDED_INTERACTION_EXCLUSION_GROUP: i32 = 120;
    pub const VSITE1: i32 = 121;
    pub const MTS: i32 = 122;
    pub const REMOVED_CONSTANT_ACCELERATION: i32 = 123;
    pub const TRANSFORMATION_PULL_COORD: i32 = 124;
    pub const SOFTCORE_GAPSYS: i32 = 125;
    pub const READDED_CONSTANT_ACCELERATION: i32 = 126;
    pub const REMOVE_THOLE_RFAC: i32 = 127;
    pub const REMOVE_ATOMTYPES: i32 = 128;
    pub const ENSEMBLE_TEMPERATURE: i32 = 129;
    pub const AWH_GROWTH_FACTOR: i32 = 130;
    pub const MASS_REPARTITIONING: i32 = 131;
    pub const AWH_TARGET_METRIC_SCALING: i32 = 132;
    pub const VERLET_BUFFER_PRESSURE_TOL: i32 = 133;
    pub const HANDLE_MARTINI_BONDED_BSTATE_PARAMETERS_PROPERLY: i32 = 134;
    pub const REF_SCALE_MULTIPLE_COMS: i32 = 135;
    pub const INPUT_HISTOGRAM_COUNTS: i32 = 136;
    pub const NNPOT_IFUNC_TYPE: i32 = 137;
    pub const AWH_HISTOGRAM_TOLERANCE: i32 = 138;
    pub const OUTPUT_CONTROL_IN_KEY_VALUE_TREE: i32 = 139;
    pub const CMAP_BSTATE: i32 = 140;
}

/// The version this code corresponds to (`tpx_version`).
pub const TPX_VERSION: i32 = tpxv::CMAP_BSTATE;
/// The generation this code corresponds to (`tpx_generation`).
pub const TPX_GENERATION: i32 = 29;
/// First generation with the body size in the header (`TpxGeneration::AddSizeField`).
pub const GENERATION_ADD_SIZE_FIELD: i32 = 27;
/// The newest version that can no longer be read (`tpx_incompatible_version`).
pub const TPX_INCOMPATIBLE_VERSION: i32 = tpxv::PRE96_VERSION57;
/// The tag of release files (`TPX_TAG_RELEASE`).
pub const TPX_TAG_RELEASE: &str = "release";

/// Interaction functions and the file version in which each appeared (`ftupd`).
pub(crate) const FTUPD: [(i32, F); 25] = [
    (tpxv::PRE96_VERSION70, F::RestraintBonds),
    (tpxv::RESTRICTED_BENDING_AND_COMBINED_ANGLE_TORSION_POTENTIALS, F::RestrictedBendingPotential),
    (tpxv::PRE96_VERSION76, F::LinearAngles),
    (tpxv::RESTRICTED_BENDING_AND_COMBINED_ANGLE_TORSION_POTENTIALS, F::RestrictedTorsionPotential),
    (
        tpxv::RESTRICTED_BENDING_AND_COMBINED_ANGLE_TORSION_POTENTIALS,
        F::CombinedBendingTorsionPotential,
    ),
    (tpxv::PRE96_VERSION65, F::DihedralEnergyCorrectionMap),
    (tpxv::PRE96_VERSION60, F::GeneralizedBorn12PolarizationUnused),
    (tpxv::PRE96_VERSION61, F::GeneralizedBorn13PolarizationUnused),
    (tpxv::PRE96_VERSION61, F::GeneralizedBorn14PolarizationUnused),
    (tpxv::PRE96_VERSION72, F::GeneralizedBornPolarizationUnused),
    (tpxv::PRE96_VERSION72, F::NonpolarSolvationUnused),
    (tpxv::PRE96_VERSION93, F::LennardJonesReciprocalSpace),
    (tpxv::PRE96_VERSION76, F::AnharmonicPolarization),
    (tpxv::PRE96_VERSION90, F::FlatBottomedPositionRestraints),
    (tpxv::VSITE1, F::VirtualSite1),
    (tpxv::VSITE2_FD, F::VirtualSite2FixedDistance),
    (tpxv::GENERIC_INTERNAL_PARAMETERS, F::DensityFitting),
    (tpxv::NNPOT_IFUNC_TYPE, F::NeuralNetworkPotentialEnergy),
    (tpxv::PRE96_VERSION69, F::VirialTemperatureUnused),
    (tpxv::PRE96_VERSION66, F::PressureDispersionCorrection),
    (tpxv::PRE96_VERSION79, F::DVCoulombdLambda),
    (tpxv::PRE96_VERSION79, F::DVvanderWaalsdLambda),
    (tpxv::PRE96_VERSION79, F::DVbondeddLambda),
    (tpxv::PRE96_VERSION79, F::DVrestraintdLambda),
    (tpxv::PRE96_VERSION79, F::DVtemperaturedLambda),
];
