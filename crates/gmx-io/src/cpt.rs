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
// Ported from: src/gromacs/fileio/checkpoint.cpp @ ee69e670

//! Checkpoint files (`.cpt`).
//!
//! A checkpoint holds what a simulation needs to continue exactly: the microstate, kinetic
//! energies, running averages, the histories of the methods in use, and the length and
//! checksum of the output files. Which items a file has is told by bit flags; here items
//! that can be missing are `Option`s, and the flags are derived from them.
//!
//! Files of all versions up to 23 (the pinned GROMACS) are read; version 23 is written.
//! Upstream restarts only from files of version 6 (GROMACS 4.5) or newer: see
//! [`Header::file_version`].
//!
//! # Deviations from upstream
//!
//! * Everything that ends the program or is undefined there on damaged input is an error.
//!   Counts are checked against the data that is left before anything is allocated.
//! * The positions of essential dynamics and swapping are read in the precision of the
//!   file. Upstream reads them in that of the program, so that `gmx dump` misreads files
//!   of the other precision (finding F-66).
//! * AWH grid points without their values, correlation grids of negative size and key-value
//!   trees nested deeper than 64 are errors.
//! * More ions of a type than atoms, or of all types than 16 times the atoms, are an error: upstream stores the history of only the
//!   first ion (see [`SwapIonType::channel_label`]), so that their number cannot be checked.
//! * The number of atoms of both swap channels is written; upstream writes that of the
//!   first twice (finding F-67).
//! * Strings that are not UTF-8 are converted with replacement characters.
//!
//! Not ported: `list_checkpoint` (`gmx dump`), the comparison of the file with the run
//! (`check_match`), and what `mdrun` does around the file: renaming, the previous
//! checkpoint, checksums of output files.

use crate::kvt::{self, KvtObject};
use crate::serializer::{Decoder, Encoder};
use crate::xtc::io_error;
use crate::{XdrWriter, tpr::NUM_FEP_COMPONENTS};
use gmx_core::{DVec, GmxError, GmxResult, Matrix3, RVec};
use std::path::Path;

/// The version written (`CheckPointVersion::CurrentVersion`).
pub const FILE_VERSION: i32 = 23;
const MAGIC_START: i32 = 171_817;
const MAGIC_END: i32 = 171_819;
/// Longest string (`CPTSTRLEN`).
const MAX_STRING: usize = 1024;
/// Size of the buffer for the host name.
const MAX_HOST: usize = 255;

/// The versions that changed the format (`CheckPointVersion`).
mod version {
    pub(super) const ADD_MAGIC_NUMBER: i32 = 2;
    pub(super) const SAFE_SIMULATION_PART: i32 = 3;
    pub(super) const EKIN_DATA_AND_FLAGS: i32 = 4;
    pub(super) const SAFE_STEPS: i32 = 5;
    pub(super) const FILE_CHECKSUM_AND_SIZE: i32 = 8;
    pub(super) const NOSE_HOOVER_THERMOSTAT: i32 = 10;
    pub(super) const NOSE_HOOVER_BAROSTAT: i32 = 11;
    pub(super) const HOST_INFORMATION: i32 = 12;
    pub(super) const DOUBLE_PRECISION_BUILD: i32 = 13;
    pub(super) const LAMBDA_STATE_AND_HISTORY: i32 = 14;
    pub(super) const ESSENTIAL_DYNAMICS: i32 = 15;
    pub(super) const SWAP_STATE: i32 = 16;
    pub(super) const AWH_HISTORY_FLAGS: i32 = 17;
    pub(super) const REMOVE_BUILD_MACHINE_INFORMATION: i32 = 18;
    pub(super) const MD_MODULES: i32 = 21;
    pub(super) const MODULAR_SIMULATOR: i32 = 22;
    pub(super) const AWH_LOCAL_WEIGHT_SUM: i32 = 23;
}

/// What stands at the start of the file (`CheckpointHeaderContents`), without the flags and
/// sizes that follow from the data.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Header {
    /// Version of the format. Not used for writing.
    pub file_version: i32,
    /// Version of the program.
    pub version: String,
    /// Build time, user and host: no longer filled in.
    pub build: [String; 3],
    /// The program was built in double precision; `None` before version 13.
    pub double_precision: Option<bool>,
    /// Name of the program.
    pub program: String,
    /// When the file was written.
    pub time_stamp: String,
    /// Host on which the file was written.
    pub host: String,
    /// Number of atoms.
    pub num_atoms: i32,
    /// Number of temperature coupling groups.
    pub num_temperature_groups: i32,
    /// Length of the Nosé-Hoover chains.
    pub nose_hoover_chain_length: i32,
    /// Number of Nosé-Hoover chains for pressure coupling.
    pub num_barostat_chains: i32,
    /// Number of free-energy states.
    pub num_lambda: i32,
    /// `IntegrationAlgorithm` as its number.
    pub integrator: i32,
    /// Which part of the simulation wrote the file.
    pub simulation_part: i32,
    /// Step of the state.
    pub step: i64,
    /// Time of the state (ps).
    pub time: f64,
    /// Number of ranks.
    pub num_ranks: i32,
    /// Cells of the domain decomposition.
    pub dd_cells: [i32; 3],
    /// Number of ranks for PME only.
    pub num_pme_ranks: i32,
    /// The file was written by the modular simulator.
    pub modular_simulator: bool,
}

/// The microstate (`t_state` as far as it is stored).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct State {
    /// Free-energy coupling parameters.
    pub lambda: Option<[f32; NUM_FEP_COMPONENTS]>,
    /// Box vectors (nm).
    pub box_: Option<Matrix3>,
    /// Relative box vectors, to preserve the box shape.
    pub box_rel: Option<Matrix3>,
    /// Box velocities.
    pub box_velocity: Option<Matrix3>,
    /// Pressure of the previous step.
    pub pressure_prev: Option<Matrix3>,
    /// Nosé-Hoover coordinates.
    pub nose_hoover_xi: Option<Vec<f64>>,
    /// Work of the thermostats.
    pub thermostat_integral: Option<Vec<f64>>,
    /// Coordinates (nm).
    pub x: Option<Vec<RVec>>,
    /// Velocities (nm/ps).
    pub v: Option<Vec<RVec>>,
    /// Scale of the time averages of distance restraints.
    pub disre_init: Option<f32>,
    /// Time averages of r⁻³ for distance restraints.
    pub disre_rm3tav: Option<Vec<f32>>,
    /// Scale of the time averages of orientation restraints.
    pub orire_init: Option<f32>,
    /// Time averages of the orientation tensors.
    pub orire_dtav: Option<Vec<f32>>,
    /// Constraint virial of the previous step.
    pub shake_virial_prev: Option<Matrix3>,
    /// Nosé-Hoover velocities.
    pub nose_hoover_vxi: Option<Vec<f64>>,
    /// Velocity of the isotropic barostat.
    pub veta: Option<f32>,
    /// Initial volume.
    pub vol0: Option<f32>,
    /// Nosé-Hoover coordinates of the barostat.
    pub barostat_xi: Option<Vec<f64>>,
    /// Nosé-Hoover velocities of the barostat.
    pub barostat_vxi: Option<Vec<f64>>,
    /// Force virial of the previous step.
    pub force_virial_prev: Option<Matrix3>,
    /// Free-energy state.
    pub fep_state: Option<i32>,
    /// Work of the barostat.
    pub barostat_integral: Option<f64>,
    /// Centres of mass of the pull groups at the previous step.
    pub pull_com_prev_step: Option<Vec<DVec>>,
}

/// Kinetic energies (`ekinstate_t`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EkinState {
    /// Number of tensors.
    pub num_tensors: i32,
    /// Half-step tensors; none or [`Self::num_tensors`], as for the next two.
    pub half_step: Vec<Matrix3>,
    /// Full-step tensors.
    pub full_step: Vec<Matrix3>,
    /// Half-step tensors of the previous step. Only in old files; not written.
    pub half_step_old: Vec<Matrix3>,
    /// Total kinetic energy. Only in old files; not written.
    pub total: Option<Matrix3>,
    /// Nosé-Hoover scaling factors of the full-step tensors.
    pub scale_full_step: Vec<f64>,
    /// Nosé-Hoover scaling factors of the half-step tensors.
    pub scale_half_step: Vec<f64>,
    /// Nosé-Hoover scaling factors of the velocities.
    pub velocity_scale: Vec<f64>,
    /// dEkin/dλ.
    pub dekin_dlambda: f32,
    /// Cosine component of the momentum.
    pub mvcos: f32,
    /// The file has the kinetic energies, so that they need not be computed anew
    /// (`hasReadEkinState`). Not used for writing.
    pub has_kinetic_energies: bool,
}

/// Differences to foreign states since the last energy frame (`delta_h_history_t`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DeltaHHistory {
    /// The differences for each foreign state.
    pub delta_h: Vec<Vec<f32>>,
    /// Time of the first.
    pub start_time: f64,
    /// λ at that time.
    pub start_lambda: f64,
}

/// Running sums of the energies (`energyhistory_t`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EnergyHistory {
    /// Steps since the last energy frame.
    pub num_steps: i64,
    /// Steps in the next two sums.
    pub num_sum: i64,
    /// Sum of squared deviations of each term.
    pub sum_sq_dev: Vec<f64>,
    /// Sum of each term.
    pub sum: Vec<f64>,
    /// Steps of the whole simulation.
    pub num_steps_sim: i64,
    /// Values in the next sum.
    pub num_sum_sim: i64,
    /// Sum of each term over the whole simulation.
    pub sum_sim: Vec<f64>,
    /// Differences to foreign states.
    pub delta_h: Option<DeltaHHistory>,
}

impl EnergyHistory {
    /// Whether there is something that is worth writing.
    fn is_written(&self) -> bool {
        self.num_sum > 0 || self.num_sum_sim > 0
    }
}

/// Sums for a pull coordinate (`PullCoordinateHistory`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PullCoordinateHistory {
    /// Reference value.
    pub value_ref: f64,
    /// Value.
    pub value: f64,
    /// Vectors between groups 0 and 1, 2 and 3, 4 and 5.
    pub dr: [DVec; 3],
    /// Force.
    pub scalar_force: f64,
    /// Coordinate of the dynamic groups.
    pub dyna_x: DVec,
}

/// Sums for averages over pull output (`PullHistory`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PullHistory {
    /// Values in the sums of coordinates.
    pub num_values_in_x_sum: i32,
    /// Values in the sums of forces.
    pub num_values_in_f_sum: i32,
    /// Sums of each coordinate.
    pub coordinates: Vec<PullCoordinateHistory>,
    /// Sum of the centre of each group.
    pub groups: Vec<DVec>,
}

/// History of expanded ensemble simulations (`df_history_t`). Vectors have one value per
/// state, matrices, stored by rows, one per pair of states.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FreeEnergyHistory {
    /// The weights no longer change.
    pub is_equilibrated: Option<bool>,
    /// Samples of each state for statistics.
    pub num_samples_statistics: Option<Vec<i32>>,
    /// Samples of each state to tell equilibration.
    pub num_samples_equilibration: Option<Vec<i32>>,
    /// Histogram of Wang-Landau.
    pub wang_landau_histogram: Option<Vec<f32>>,
    /// Current step of the weights in Wang-Landau.
    pub wang_landau_delta: Option<f32>,
    /// Weights.
    pub weights: Option<Vec<f32>>,
    /// Free energies.
    pub free_energies: Option<Vec<f32>>,
    /// Corrections for minimum variance.
    pub min_variance: Option<Vec<f32>>,
    /// Variances.
    pub variance: Option<Vec<f32>>,
    /// Bennett sums to the next state.
    pub accumulated_plus: Option<Vec<f32>>,
    /// Bennett sums to the previous state.
    pub accumulated_minus: Option<Vec<f32>>,
    /// Squares to the next state.
    pub accumulated_plus_squared: Option<Vec<f32>>,
    /// Squares to the previous state.
    pub accumulated_minus_squared: Option<Vec<f32>>,
    /// Transition matrix from probabilities.
    pub transitions: Option<Vec<f32>>,
    /// Transition matrix from counts.
    pub empirical_transitions: Option<Vec<f32>>,
}

/// Last whole positions of an essential dynamics data set (`edsamhistory_t`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EssentialDynamicsHistory {
    /// Reference structure (nm).
    pub reference: Vec<RVec>,
    /// Average structure (nm).
    pub average: Vec<RVec>,
}

/// A grid point of an AWH bias (`AwhPointStateHistory`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[allow(missing_docs)]
pub struct AwhPoint {
    pub target: f64,
    pub free_energy: f64,
    pub bias: f64,
    pub weight_sum_iteration: f64,
    pub weight_sum_covering: f64,
    pub weight_sum_total: f64,
    pub weight_sum_reference: f64,
    pub last_update_index: i64,
    pub log_pmf_sum: f64,
    pub visits_iteration: f64,
    pub visits_total: f64,
    /// 0 before version 23.
    pub local_weight_sum: f64,
}

/// A block of correlation data (`CorrelationBlockDataHistory`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[allow(missing_docs)]
pub struct CorrelationBlock {
    pub block_sum_weight: f64,
    pub block_sum_square_weight: f64,
    pub block_sum_weight_x: f64,
    pub block_sum_weight_y: f64,
    pub sum_square_block_weight: f64,
    pub sum_block_square_weight: f64,
    pub sum_block_weight_x: f64,
    pub sum_block_weight_y: f64,
    pub block_length: f64,
    pub previous_block_index: i32,
    pub correlation_integral: f64,
}

/// Correlation of the forces on a grid (`CorrelationGridHistory`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CorrelationGrid {
    /// Number of tensors, elements of each, and blocks of each element.
    pub shape: [i32; 3],
    /// The product of [`Self::shape`] blocks.
    pub blocks: Vec<CorrelationBlock>,
}

/// An AWH bias (`AwhBiasHistory`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AwhBias {
    /// The bias is in its initial stage.
    pub in_initial: bool,
    /// The histogram needs equilibration.
    pub equilibrate_histogram: bool,
    /// Size of the reference histogram.
    pub histogram_size: f64,
    /// Grid points.
    pub points: Vec<AwhPoint>,
    /// Point of the umbrella.
    pub umbrella_grid_point: i32,
    /// First and last point touched since the last update.
    pub update_list: [i32; 2],
    /// Logarithm of the scaled sample weight, and its maximum.
    pub log_scaled_sample_weight: [f64; 2],
    /// Number of updates.
    pub num_updates: i64,
    /// Correlation of the forces.
    pub force_correlation: CorrelationGrid,
}

/// History of the accelerated weight histogram method (`AwhHistory`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AwhHistory {
    /// The biases.
    pub biases: Vec<AwhBias>,
    /// Offset of the potential due to updates.
    pub potential_offset: f64,
}

/// An ion type in position swapping (`swapstateIons_t`). Pairs belong to the two
/// compartments or the two channels.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SwapIonType {
    /// Requested number in each compartment.
    pub requested: [i32; 2],
    /// Net number swapped into each compartment.
    pub inflow_net: [i32; 2],
    /// Numbers at the last [`SwapHistory::num_average`] attempts.
    pub past: [Vec<i32>; 2],
    /// Ions that passed each channel from A to B.
    pub flux_a_to_b: [i32; 2],
    /// Last channel of each ion (`ChannelHistory`). Because of an error upstream files hold
    /// only that of the first ion of each type; the others are 0 after reading, as they are
    /// upstream (finding F-68).
    pub channel_label: Vec<i32>,
    /// Last compartment of each ion (`Domain`); as the previous, and as long.
    pub came_from: Vec<i32>,
}

/// History of position swapping (`swaphistory_t`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SwapHistory {
    /// Direction (`SwapType`), not 0.
    pub swap_type: i32,
    /// Number of attempts to average over.
    pub num_average: i32,
    /// The ion types.
    pub ion_types: Vec<SwapIonType>,
    /// Ions that went through no channel.
    pub flux_leak: i32,
    /// Last whole positions of the channels (nm).
    pub channels: [Vec<RVec>; 2],
}

/// An output file at the time of the checkpoint (`gmx_file_position_t`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OutputFile {
    /// Name.
    pub name: String,
    /// Length in bytes; -1 if not known.
    pub offset: i64,
    /// Bytes at the end over which the checksum was taken; -1 without one.
    pub checksum_size: i32,
    /// MD5 checksum.
    pub checksum: [u8; 16],
}

/// The content of a checkpoint file.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Checkpoint {
    /// The header.
    pub header: Header,
    /// The microstate.
    pub state: State,
    /// Kinetic energies.
    pub ekin: Option<EkinState>,
    /// Running sums of the energies. Not written without sums.
    pub energy_history: Option<EnergyHistory>,
    /// Sums over pull output. Not written without values.
    pub pull_history: Option<PullHistory>,
    /// History of expanded ensemble simulations.
    pub free_energy_history: Option<FreeEnergyHistory>,
    /// Essential dynamics data sets.
    pub essential_dynamics: Vec<EssentialDynamicsHistory>,
    /// AWH biases. Not written without a bias.
    pub awh: Option<AwhHistory>,
    /// Position swapping.
    pub swap: Option<SwapHistory>,
    /// Output files.
    pub output_files: Vec<OutputFile>,
    /// Data of the simulation modules.
    pub md_modules: KvtObject,
    /// Data of the modular simulator.
    pub modular_simulator: KvtObject,
}

fn bad(msg: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(msg.into())
}

/// Bits of the state flags (`StateEntry`) and the names in messages.
mod entry {
    pub(super) const NAMES: [&str; 29] = [
        "FE-lambda",
        "box",
        "box-rel",
        "box-v",
        "pres_prev",
        "nosehoover-xi",
        "thermostat-integral",
        "x",
        "v",
        "sdx-unsupported",
        "CGp",
        "LD-rng-unsupported",
        "LD-rng-i-unsupported",
        "disre_initf",
        "disre_rm3tav",
        "orire_initf",
        "orire_Dtav",
        "svir_prev",
        "nosehoover-vxi",
        "v_eta",
        "vol0",
        "nhpres_xi",
        "nhpres_vxi",
        "fvir_prev",
        "fep_state",
        "MC-rng-unsupported",
        "MC-rng-i-unsupported",
        "barostat-integral",
        // Upstream has no name for the last entry.
        "pull-com-prev-step",
    ];
    pub(super) const ORIRE_DTAV: u32 = 16;
}

/// Bits of the flags for kinetic energies (`StateKineticEntry`) that are written: all but
/// the half-step energies of the previous step and the total.
const EKIN_WRITTEN: i32 = 0b01_1101_1111;

// ------------------------------------------------------------------ reading

/// Types of stored vectors (`XdrDataType`).
const TYPE_INT: i32 = 0;
const TYPE_FLOAT: i32 = 1;
const TYPE_DOUBLE: i32 = 2;

struct Reader<'a> {
    d: Decoder<'a>,
}

impl Reader<'_> {
    fn int(&mut self) -> GmxResult<i32> {
        self.d.int()
    }

    /// `do_cpt_bool_err`.
    fn bool(&mut self) -> GmxResult<bool> {
        Ok(self.int()? != 0)
    }

    /// `do_cpt_string_err`: what a C string of the buffer shows.
    fn string(&mut self, max: usize) -> GmxResult<String> {
        let len = self.d.int()? as u32 as usize;
        if len > max {
            return Err(bad(format!("a string of {len} bytes in the checkpoint file")));
        }
        let s = self.d.xdr_opaque(len)?;
        let s = &s[..s.iter().position(|&b| b == 0).unwrap_or(len)];
        Ok(String::from_utf8_lossy(s).into_owned())
    }

    /// Count and type of a vector (`doVectorLow`). Returns the count and whether the items
    /// are doubles.
    fn vector_header(
        &mut self,
        what: &str,
        expected: Option<usize>,
        int: bool,
    ) -> GmxResult<(usize, bool)> {
        let n = self.int()? as u32 as usize;
        let ty = self.int()?;
        if let Some(e) = expected
            && n != e
        {
            return Err(bad(format!(
                "count mismatch for checkpoint entry {what}: {e} expected, {n} in the file"
            )));
        }
        let known = if int { ty == TYPE_INT } else { ty == TYPE_FLOAT || ty == TYPE_DOUBLE };
        if !known {
            return Err(bad(format!("checkpoint entry {what} has type {ty}")));
        }
        self.d.check_count(n as i64, if ty == TYPE_DOUBLE { 8 } else { 4 }, what)?;
        Ok((n, ty == TYPE_DOUBLE))
    }

    fn ints(&mut self, what: &str, expected: Option<usize>) -> GmxResult<Vec<i32>> {
        let (n, _) = self.vector_header(what, expected, true)?;
        self.d.int_array(n)
    }

    /// Reals; doubles are narrowed.
    fn reals(&mut self, what: &str, expected: Option<usize>) -> GmxResult<Vec<f32>> {
        let (n, double) = self.vector_header(what, expected, false)?;
        if double {
            (0..n).map(|_| Ok(self.d.double()? as f32)).collect()
        } else {
            (0..n).map(|_| self.d.float()).collect()
        }
    }

    fn doubles(&mut self, what: &str, expected: Option<usize>) -> GmxResult<Vec<f64>> {
        let (n, double) = self.vector_header(what, expected, false)?;
        if double {
            self.d.double_array(n)
        } else {
            (0..n).map(|_| Ok(f64::from(self.d.float()?))).collect()
        }
    }

    /// `do_cpte_int`, `do_cpte_real` and `do_cpte_double`: vectors of one item.
    fn one_int(&mut self, what: &str) -> GmxResult<i32> {
        Ok(self.ints(what, Some(1))?[0])
    }

    fn one_real(&mut self, what: &str) -> GmxResult<f32> {
        Ok(self.reals(what, Some(1))?[0])
    }

    fn one_double(&mut self, what: &str) -> GmxResult<f64> {
        Ok(self.doubles(what, Some(1))?[0])
    }

    fn three_doubles(&mut self, what: &str) -> GmxResult<DVec> {
        Ok([self.one_double(what)?, self.one_double(what)?, self.one_double(what)?])
    }

    fn rvecs(&mut self, what: &str, n: usize) -> GmxResult<Vec<RVec>> {
        let n = n.checked_mul(3).ok_or_else(|| bad("too many atoms in the checkpoint file"))?;
        Ok(self.reals(what, Some(n))?.as_chunks().0.to_vec())
    }

    fn matrix(&mut self, what: &str) -> GmxResult<Matrix3> {
        let v = self.rvecs(what, 3)?;
        Ok([v[0], v[1], v[2]])
    }

    /// `do_cpte_matrices`.
    fn matrices(&mut self, what: &str, n: i32) -> GmxResult<Vec<Matrix3>> {
        let in_file = self.int()?;
        if in_file != n || n < 0 {
            return Err(bad(format!(
                "count mismatch for checkpoint entry {what}: {n} expected, {in_file} in the file"
            )));
        }
        Ok(self.rvecs(what, 3 * n as usize)?.as_chunks().0.to_vec())
    }

    /// An `int` count, then as many vectors without a type (`do_cpt_n_rvecs_err`).
    fn plain_rvecs(&mut self, n: i32) -> GmxResult<Vec<RVec>> {
        let n = self.d.check_count(i64::from(n), 12, "atoms")?;
        self.d.rvec_array(n)
    }
}

/// The flags and sizes of the header that say what follows.
#[derive(Debug, Default)]
struct Contents {
    state: i32,
    ekin: i32,
    energy: i32,
    free_energy: i32,
    num_ed: i32,
    swap: i32,
    awh: i32,
    pull: i32,
}

/// `do_cpt_header`, reading.
fn read_header(r: &mut Reader<'_>) -> GmxResult<(Header, Contents)> {
    use version as v;
    let magic = r.int().map_err(|_| bad("the checkpoint file is empty or corrupted"))?;
    if magic != MAGIC_START {
        return Err(bad(format!(
            "start of file magic number mismatch, checkpoint file has {magic}, should be \
             {MAGIC_START}: the file is corrupted or not a checkpoint file"
        )));
    }
    let mut h = Header {
        version: r.string(MAX_STRING)?,
        build: [r.string(MAX_STRING)?, r.string(MAX_STRING)?, r.string(MAX_STRING)?],
        program: r.string(MAX_STRING)?,
        time_stamp: r.string(MAX_STRING)?,
        file_version: r.int()?,
        ..Header::default()
    };
    let file = h.file_version;
    if file > FILE_VERSION {
        return Err(bad(format!(
            "attempting to read a checkpoint file of version {file} with code of version \
             {FILE_VERSION}"
        )));
    }
    // Items that older files do not have.
    let since = |r: &mut Reader<'_>, version: i32, default: i32| {
        if file >= version { r.int() } else { Ok(default) }
    };
    if file >= v::DOUBLE_PRECISION_BUILD {
        h.double_precision = Some(r.bool()?);
    }
    if file >= v::HOST_INFORMATION {
        h.host = r.string(MAX_HOST)?;
    }
    h.num_atoms = r.int()?;
    h.num_temperature_groups = r.int()?;
    h.nose_hoover_chain_length = since(r, v::NOSE_HOOVER_THERMOSTAT, 1)?;
    h.num_barostat_chains = since(r, v::NOSE_HOOVER_BAROSTAT, 0)?;
    h.num_lambda = since(r, v::LAMBDA_STATE_AND_HISTORY, 0)?;
    h.integrator = r.int()?;
    h.simulation_part = since(r, v::SAFE_SIMULATION_PART, 1)?;
    h.step = if file >= v::SAFE_STEPS { r.d.int64()? } else { i64::from(r.int()?) };
    h.time = r.d.double()?;
    h.num_ranks = r.int()?;
    for n in &mut h.dd_cells {
        *n = r.int()?;
    }
    h.num_pme_ranks = r.int()?;
    let mut c = Contents { state: r.int()?, ..Contents::default() };
    if file >= v::EKIN_DATA_AND_FLAGS {
        c.ekin = r.int()?;
        c.energy = r.int()?;
    } else {
        // The energy history had three bits among the state flags.
        c.energy = c.state >> (entry::ORIRE_DTAV + 1);
        c.state &= !(0b111 << (entry::ORIRE_DTAV + 1));
    }
    c.free_energy = since(r, v::LAMBDA_STATE_AND_HISTORY, 0)?;
    c.num_ed = since(r, v::ESSENTIAL_DYNAMICS, 0)?;
    c.swap = since(r, v::SWAP_STATE, 0)?;
    c.awh = since(r, v::AWH_HISTORY_FLAGS, 0)?;
    c.pull = since(r, v::REMOVE_BUILD_MACHINE_INFORMATION, 0)?;
    h.modular_simulator = since(r, v::MODULAR_SIMULATOR, 0)? != 0;
    Ok((h, c))
}

/// `do_cpt_state`, reading.
fn read_state(r: &mut Reader<'_>, flags: i32, num_atoms: i32) -> GmxResult<State> {
    let n = usize::try_from(num_atoms)
        .map_err(|_| bad(format!("{num_atoms} atoms in the checkpoint file")))?;
    let mut s = State::default();
    for (bit, name) in entry::NAMES.iter().enumerate() {
        if flags & (1 << bit) == 0 {
            continue;
        }
        match bit {
            0 => {
                let v = r.reals(name, Some(NUM_FEP_COMPONENTS))?;
                s.lambda = v.first_chunk().copied();
            }
            1 => s.box_ = Some(r.matrix(name)?),
            2 => s.box_rel = Some(r.matrix(name)?),
            3 => s.box_velocity = Some(r.matrix(name)?),
            4 => s.pressure_prev = Some(r.matrix(name)?),
            5 => s.nose_hoover_xi = Some(r.doubles(name, None)?),
            6 => s.thermostat_integral = Some(r.doubles(name, None)?),
            7 => s.x = Some(r.rvecs(name, n)?),
            8 => s.v = Some(r.rvecs(name, n)?),
            13 => s.disre_init = Some(r.one_real(name)?),
            14 => s.disre_rm3tav = Some(r.reals(name, None)?),
            15 => s.orire_init = Some(r.one_real(name)?),
            16 => s.orire_dtav = Some(r.reals(name, None)?),
            17 => s.shake_virial_prev = Some(r.matrix(name)?),
            18 => s.nose_hoover_vxi = Some(r.doubles(name, None)?),
            19 => s.veta = Some(r.one_real(name)?),
            20 => s.vol0 = Some(r.one_real(name)?),
            21 => s.barostat_xi = Some(r.doubles(name, None)?),
            22 => s.barostat_vxi = Some(r.doubles(name, None)?),
            23 => s.force_virial_prev = Some(r.matrix(name)?),
            24 => s.fep_state = Some(r.one_int(name)?),
            27 => s.barostat_integral = Some(r.one_double(name)?),
            28 => {
                // Numbers that do not make up a vector are dropped, as upstream.
                s.pull_com_prev_step = Some(r.doubles(name, None)?.as_chunks().0.to_vec());
            }
            _ => {
                return Err(bad(format!(
                    "the checkpoint file has the entry {name}, which is not supported"
                )));
            }
        }
    }
    Ok(s)
}

/// `do_cpt_ekinstate`, reading.
fn read_ekin(r: &mut Reader<'_>, flags: i32) -> GmxResult<Option<EkinState>> {
    if flags == 0 {
        return Ok(None);
    }
    let has = |bit: i32| flags & (1 << bit) != 0;
    let mut e = EkinState::default();
    if has(0) {
        e.num_tensors = r.one_int("Ekin_n")?;
    }
    if has(1) {
        e.half_step = r.matrices("Ekinh", e.num_tensors)?;
    }
    if has(2) {
        e.dekin_dlambda = r.one_real("dEkindlambda")?;
    }
    if has(3) {
        e.mvcos = r.one_real("mv_cos")?;
    }
    if has(4) {
        e.full_step = r.matrices("Ekinf", e.num_tensors)?;
    }
    if has(5) {
        e.half_step_old = r.matrices("Ekinh_old", e.num_tensors)?;
    }
    if has(6) {
        e.scale_full_step = r.doubles("EkinScaleF_NHC", None)?;
    }
    if has(7) {
        e.scale_half_step = r.doubles("EkinScaleH_NHC", None)?;
    }
    if has(8) {
        e.velocity_scale = r.doubles("Vscale_NHC", None)?;
    }
    if has(9) {
        e.total = Some(r.matrix("Ekin_Total")?);
    }
    e.has_kinetic_energies = [1, 4, 5, 6, 7, 8].into_iter().any(has);
    Ok(Some(e))
}

/// `do_cpt_enerhist`, reading.
fn read_energy_history(r: &mut Reader<'_>, flags: i32) -> GmxResult<Option<EnergyHistory>> {
    if flags == 0 {
        return Ok(None);
    }
    let has = |bit: i32| flags & (1 << bit) != 0;
    let mut e = EnergyHistory::default();
    if has(0) {
        // The number of terms, which the vectors tell as well.
        r.one_int("energy_n")?;
    }
    if has(1) {
        e.sum_sq_dev = r.doubles("energy_sum_sq_dev", None)?;
    }
    if has(2) {
        e.sum = r.doubles("energy_sum", None)?;
    }
    if has(3) {
        e.num_sum = r.d.int64()?;
    }
    if has(4) {
        e.sum_sim = r.doubles("energy_sum_sim", None)?;
    }
    if has(5) {
        e.num_sum_sim = r.d.int64()?;
    }
    if has(6) {
        e.num_steps = r.d.int64()?;
    }
    if has(7) {
        e.num_steps_sim = r.d.int64()?;
    }
    let mut dh = None;
    if has(8) {
        let n = r.d.count(if has(9) { 8 } else { 1 }, "energy differences")?;
        dh = Some(DeltaHHistory { delta_h: vec![Vec::new(); n], ..DeltaHHistory::default() });
    }
    if flags & (0b111 << 9) != 0 {
        let dh = dh.as_mut().ok_or_else(|| {
            bad("the checkpoint file has energy differences, but not their number")
        })?;
        if has(9) {
            for list in &mut dh.delta_h {
                *list = r.reals("energy_delta_h_list", None)?;
            }
        }
        if has(10) {
            dh.start_time = r.one_double("energy_delta_h_start_time")?;
        }
        if has(11) {
            dh.start_lambda = r.one_double("energy_delta_h_start_lambda")?;
        }
    }
    e.delta_h = dh;
    // Old files lack some of the items.
    if has(2) && !has(4) {
        e.sum_sim.clone_from(&e.sum);
    }
    if has(3) && !has(6) {
        e.num_steps = e.num_sum;
    }
    if has(5) && !has(7) {
        e.num_steps_sim = e.num_sum_sim;
    }
    Ok(Some(e))
}

/// `doCptPullHist`, reading.
fn read_pull_history(r: &mut Reader<'_>, flags: i32) -> GmxResult<Option<PullHistory>> {
    if flags == 0 {
        return Ok(None);
    }
    let mut n = [0i32; 4];
    for (bit, n) in n.iter_mut().enumerate() {
        if flags & (1 << bit) != 0 {
            *n = r.int()?;
        }
    }
    let [num_coords, num_groups, num_x, num_f] = n;
    let mut p = PullHistory {
        num_values_in_x_sum: num_x,
        num_values_in_f_sum: num_f,
        ..PullHistory::default()
    };
    // Without values the sums are not stored; they are zero then.
    let stored = num_x > 0 || num_f > 0;
    // 15 and 3 numbers, each with a count and a type.
    let size = |numbers: usize| if stored { numbers * 12 } else { 1 };
    let num_coords = r.d.check_count(i64::from(num_coords), size(15), "pull coordinates")?;
    let num_groups = r.d.check_count(i64::from(num_groups), size(3), "pull groups")?;
    p.coordinates = vec![PullCoordinateHistory::default(); num_coords];
    p.groups = vec![[0.0; 3]; num_groups];
    if stored {
        for c in &mut p.coordinates {
            c.value_ref = r.one_double("reference-sum")?;
            c.value = r.one_double("sum")?;
            for dr in &mut c.dr {
                *dr = r.three_doubles("dr-sum")?;
            }
            c.scalar_force = r.one_double("fscal-sum")?;
            c.dyna_x = r.three_doubles("dynax-sum")?;
        }
        for g in &mut p.groups {
            *g = r.three_doubles("coordinate-sum")?;
        }
    }
    Ok(Some(p))
}

/// `do_cpt_df_hist`, reading.
fn read_free_energy_history(
    r: &mut Reader<'_>,
    flags: i32,
    num_lambda: i32,
) -> GmxResult<Option<FreeEnergyHistory>> {
    if flags == 0 {
        return Ok(None);
    }
    let n = usize::try_from(num_lambda)
        .map_err(|_| bad(format!("{num_lambda} free-energy states in the checkpoint file")))?;
    let has = |bit: i32| flags & (1 << bit) != 0;
    let mut h = FreeEnergyHistory::default();
    if has(0) {
        h.is_equilibrated = Some(r.one_int("bEquilibrated")? != 0);
    }
    if has(1) {
        h.num_samples_statistics = Some(r.ints("Number at State Stats", Some(n))?);
    }
    if has(2) {
        h.num_samples_equilibration = Some(r.ints("Number at State Equil", Some(n))?);
    }
    if has(3) {
        h.wang_landau_histogram = Some(r.reals("Wang-Landau Histogram", Some(n))?);
    }
    if has(4) {
        h.wang_landau_delta = Some(r.one_real("Wang-Landau Delta")?);
    }
    let vectors = [
        (&mut h.weights, "Weights"),
        (&mut h.free_energies, "Free Energies"),
        (&mut h.min_variance, "minvar"),
        (&mut h.variance, "variance"),
        (&mut h.accumulated_plus, "accumulated_plus"),
        (&mut h.accumulated_minus, "accumulated_minus"),
        (&mut h.accumulated_plus_squared, "accumulated_plus_2"),
        (&mut h.accumulated_minus_squared, "accumulated_minus_2"),
        (&mut h.transitions, "Tij"),
        (&mut h.empirical_transitions, "Tij_empirical"),
    ];
    for (bit, (vector, name)) in (5..).zip(vectors) {
        if has(bit) {
            // Four vectors, then matrices.
            let len = if bit < 9 { n } else { n.saturating_mul(n) };
            *vector = Some(r.reals(name, Some(len))?);
        }
    }
    Ok(Some(h))
}

/// `do_cpt_EDstate`, reading.
fn read_essential_dynamics(r: &mut Reader<'_>, n: i32) -> GmxResult<Vec<EssentialDynamicsHistory>> {
    let n = r.d.check_count(i64::from(n), 8, "essential dynamics data sets")?;
    (0..n)
        .map(|_| {
            let num_reference = r.int()?;
            let reference = r.plain_rvecs(num_reference)?;
            let num_average = r.int()?;
            Ok(EssentialDynamicsHistory { reference, average: r.plain_rvecs(num_average)? })
        })
        .collect()
}

/// `do_cpt_awh_bias`, reading.
fn read_awh_bias(r: &mut Reader<'_>, flags: i32, file_version: i32) -> GmxResult<AwhBias> {
    let has = |bit: i32| flags & (1 << bit) != 0;
    let mut b = AwhBias::default();
    if has(0) {
        b.in_initial = r.bool()?;
    }
    if has(1) {
        b.equilibrate_histogram = r.bool()?;
    }
    if has(2) {
        b.histogram_size = r.d.double()?;
    }
    let local = file_version >= version::AWH_LOCAL_WEIGHT_SUM;
    if has(3) {
        let n = r.d.count(88 + 8 * usize::from(local), "AWH grid points")?;
        if n > 0 && !has(4) {
            return Err(bad("the checkpoint file has AWH grid points without their values"));
        }
        b.points = vec![AwhPoint::default(); n];
    }
    if has(4) {
        for p in &mut b.points {
            p.target = r.d.double()?;
            p.free_energy = r.d.double()?;
            p.bias = r.d.double()?;
            p.weight_sum_iteration = r.d.double()?;
            p.weight_sum_covering = r.d.double()?;
            p.weight_sum_total = r.d.double()?;
            p.weight_sum_reference = r.d.double()?;
            p.last_update_index = r.d.int64()?;
            p.log_pmf_sum = r.d.double()?;
            p.visits_iteration = r.d.double()?;
            p.visits_total = r.d.double()?;
            if local {
                p.local_weight_sum = r.d.double()?;
            }
        }
    }
    if has(5) {
        b.umbrella_grid_point = r.int()?;
    }
    if has(6) {
        b.update_list = [r.int()?, r.int()?];
    }
    if has(7) {
        b.log_scaled_sample_weight = [r.d.double()?, r.d.double()?];
    }
    if has(8) {
        b.num_updates = r.d.int64()?;
    }
    if has(9) {
        b.force_correlation = read_correlation_grid(r)?;
    }
    Ok(b)
}

/// `do_cpt_correlation_grid`, reading.
fn read_correlation_grid(r: &mut Reader<'_>) -> GmxResult<CorrelationGrid> {
    let shape = [r.int()?, r.int()?, r.int()?];
    let n = num_blocks(shape)?;
    let n = r.d.check_count(n, 84, "blocks of correlation data")?;
    let blocks = (0..n)
        .map(|_| {
            Ok(CorrelationBlock {
                block_sum_weight: r.d.double()?,
                block_sum_square_weight: r.d.double()?,
                block_sum_weight_x: r.d.double()?,
                block_sum_weight_y: r.d.double()?,
                sum_square_block_weight: r.d.double()?,
                sum_block_square_weight: r.d.double()?,
                sum_block_weight_x: r.d.double()?,
                sum_block_weight_y: r.d.double()?,
                block_length: r.d.double()?,
                previous_block_index: r.int()?,
                correlation_integral: r.d.double()?,
            })
        })
        .collect::<GmxResult<_>>()?;
    Ok(CorrelationGrid { shape, blocks })
}

/// Blocks of a correlation grid; upstream keeps the number in an `int`.
fn num_blocks(shape: [i32; 3]) -> GmxResult<i64> {
    let n = shape[0].checked_mul(shape[1]).and_then(|n| n.checked_mul(shape[2]));
    n.filter(|_| shape.iter().all(|&n| n >= 0))
        .map(i64::from)
        .ok_or_else(|| bad(format!("a correlation grid of {shape:?} in the checkpoint")))
}

/// `do_cpt_awh`, reading.
fn read_awh(r: &mut Reader<'_>, flags: i32, file_version: i32) -> GmxResult<Option<AwhHistory>> {
    if flags == 0 {
        return Ok(None);
    }
    let n = r.d.count(1, "AWH biases")?;
    let biases = (0..n).map(|_| read_awh_bias(r, flags, file_version)).collect::<GmxResult<_>>()?;
    Ok(Some(AwhHistory { biases, potential_offset: r.d.double()? }))
}

/// `do_cpt_swapstate`, reading.
fn read_swap(
    r: &mut Reader<'_>,
    swap_type: i32,
    max_ions: usize,
) -> GmxResult<Option<SwapHistory>> {
    if swap_type == 0 {
        return Ok(None);
    }
    if r.int()? < 2 {
        return Err(bad("the checkpoint file was written with an old version of the ion/water \
             position swapping protocol"));
    }
    let num_average = r.int()?;
    // Eight numbers at least for each ion type.
    let num_types = r.d.count(32, "ion types")?;
    let mut s = SwapHistory {
        swap_type,
        num_average,
        ion_types: vec![SwapIonType::default(); num_types],
        ..SwapHistory::default()
    };
    for ic in 0..2 {
        for ion in &mut s.ion_types {
            ion.requested[ic] = r.int()?;
            ion.inflow_net[ic] = r.int()?;
            let n = r.d.check_count(i64::from(num_average), 4, "swap attempts to average over")?;
            ion.past[ic] = r.d.int_array(n)?;
        }
    }
    for ic in 0..2 {
        for ion in &mut s.ion_types {
            ion.flux_a_to_b[ic] = r.int()?;
        }
    }
    s.flux_leak = r.int()?;
    // An atom may be in several groups, but not in very many.
    let mut left = max_ions.saturating_mul(16);
    for ion in &mut s.ion_types {
        let n = r.int()?;
        let n = usize::try_from(n)
            .ok()
            .filter(|&n| n <= max_ions && n <= left)
            .ok_or_else(|| bad(format!("{n} ions of a type in the checkpoint file")))?;
        left -= n;
        for history in [&mut ion.channel_label, &mut ion.came_from] {
            *history = vec![0; n];
            // `do_cpt_n_enum_as_int` takes success for failure and stops after one item.
            if let Some(first) = history.first_mut() {
                *first = r.int()?;
            }
        }
    }
    let num_atoms = [r.int()?, r.int()?];
    for (channel, n) in s.channels.iter_mut().zip(num_atoms) {
        *channel = r.plain_rvecs(n)?;
    }
    Ok(Some(s))
}

/// `do_cpt_files`, reading.
fn read_output_files(r: &mut Reader<'_>, file_version: i32) -> GmxResult<Vec<OutputFile>> {
    let with_checksum = file_version >= version::FILE_CHECKSUM_AND_SIZE;
    let n = r.d.count(12, "output files")?;
    (0..n)
        .map(|_| {
            let name = r.string(MAX_STRING)?;
            let (high, low) = (r.int()?, r.int()?);
            let mut file = OutputFile {
                name,
                offset: (i64::from(high) << 32) | i64::from(low as u32),
                checksum_size: -1,
                checksum: [0; 16],
            };
            if with_checksum {
                file.checksum_size = r.int()?;
                for b in &mut file.checksum {
                    *b = r.d.uchar()?;
                }
            }
            Ok(file)
        })
        .collect()
}

impl Header {
    /// Reads only the header (`read_checkpoint_part_and_step`).
    ///
    /// # Errors
    /// If this is not a checkpoint file, or one of a newer version.
    pub fn from_bytes(data: &[u8]) -> GmxResult<Self> {
        Ok(read_header(&mut Reader { d: Decoder::new(data, true, false) })?.0)
    }
}

impl Checkpoint {
    /// `read_checkpoint_data`.
    ///
    /// # Errors
    /// If the file is damaged, was written by a newer version, or has data of random
    /// number generators, which GROMACS no longer supports.
    pub fn from_bytes(data: &[u8]) -> GmxResult<Self> {
        let mut r = Reader { d: Decoder::new(data, true, false) };
        let r = &mut r;
        let (header, has) = read_header(r)?;
        r.d.set_double(header.double_precision == Some(true));
        let file_version = header.file_version;
        let state = read_state(r, has.state, header.num_atoms)?;
        let ekin = read_ekin(r, has.ekin)?;
        let energy_history = read_energy_history(r, has.energy)?;
        let pull_history = read_pull_history(r, has.pull)?;
        let free_energy_history = read_free_energy_history(r, has.free_energy, header.num_lambda)?;
        let essential_dynamics = read_essential_dynamics(r, has.num_ed)?;
        let awh = read_awh(r, has.awh, file_version)?;
        let swap = read_swap(r, has.swap, state.x.as_ref().map_or(0, Vec::len))?;
        let output_files = read_output_files(r, file_version)?;
        let mut trees = [KvtObject::default(), KvtObject::default()];
        for (tree, since) in trees.iter_mut().zip([version::MD_MODULES, version::MODULAR_SIMULATOR])
        {
            if file_version >= since {
                *tree = kvt::read_object(&mut r.d, 0)?;
            }
        }
        if file_version >= version::ADD_MAGIC_NUMBER && r.int()? != MAGIC_END {
            return Err(bad("the checkpoint file does not end as it should: it is corrupted"));
        }
        let [md_modules, modular_simulator] = trees;
        Ok(Self {
            header,
            state,
            ekin,
            energy_history,
            pull_history,
            free_energy_history,
            essential_dynamics,
            awh,
            swap,
            output_files,
            md_modules,
            modular_simulator,
        })
    }

    /// Reads the file `path`.
    ///
    /// # Errors
    /// As [`Self::from_bytes`], and if the file cannot be read.
    pub fn read(path: &Path) -> GmxResult<Self> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| io_error(path, "read", &e))?)
    }

    /// `write_checkpoint_data`: the file, of version [`FILE_VERSION`] and in single
    /// precision.
    ///
    /// # Errors
    /// If the sizes of vectors contradict each other or the header, or a string is too long.
    pub fn to_bytes(&self) -> GmxResult<Vec<u8>> {
        Writer { w: XdrWriter::new() }.checkpoint(self)
    }

    /// Writes the file `path`.
    ///
    /// # Errors
    /// As [`Self::to_bytes`], and if the file cannot be written.
    pub fn write(&self, path: &Path) -> GmxResult<()> {
        std::fs::write(path, self.to_bytes()?).map_err(|e| io_error(path, "write", &e))
    }
}

// ------------------------------------------------------------------ writing

/// The flags for a list of items, the first being bit 0.
fn flags(present: &[bool]) -> i32 {
    present.iter().rev().fold(0, |f, &p| (f << 1) | i32::from(p))
}

struct Writer {
    w: XdrWriter,
}

impl Writer {
    fn int(&mut self, v: i32) {
        self.w.write_i32(v);
    }

    fn count(&mut self, n: usize) -> GmxResult<()> {
        let n = i32::try_from(n).map_err(|_| bad(format!("{n} items for a checkpoint file")))?;
        self.int(n);
        Ok(())
    }

    fn string(&mut self, s: &str, max: usize) -> GmxResult<()> {
        // Upstream has a buffer of `max` bytes with a NUL at the end.
        if s.len() >= max || s.contains('\0') {
            return Err(bad(format!("a string that does not fit a checkpoint file: {s:?}")));
        }
        self.w.write_string(s.as_bytes())
    }

    fn vector_header(&mut self, n: usize, ty: i32) -> GmxResult<()> {
        let n = u32::try_from(n).map_err(|_| bad("vector too long for a checkpoint file"))?;
        self.w.write_u32(n);
        self.int(ty);
        Ok(())
    }

    fn ints(&mut self, v: &[i32]) -> GmxResult<()> {
        self.vector_header(v.len(), TYPE_INT)?;
        v.iter().for_each(|&v| self.int(v));
        Ok(())
    }

    fn reals(&mut self, v: &[f32]) -> GmxResult<()> {
        self.vector_header(v.len(), TYPE_FLOAT)?;
        self.w.write_f32_slice(v);
        Ok(())
    }

    fn doubles(&mut self, v: &[f64]) -> GmxResult<()> {
        self.vector_header(v.len(), TYPE_DOUBLE)?;
        self.plain_doubles(v);
        Ok(())
    }

    fn plain_doubles(&mut self, v: &[f64]) {
        v.iter().for_each(|&v| self.w.write_f64(v));
    }

    /// Each number as a vector of one.
    fn single_doubles(&mut self, v: &[f64]) -> GmxResult<()> {
        v.iter().try_for_each(|v| self.doubles(std::slice::from_ref(v)))
    }

    fn matrices(&mut self, m: &[Matrix3], n: usize) -> GmxResult<()> {
        self.count(n)?;
        if m.is_empty() {
            return self.reals(&vec![0.0; 9 * n]);
        }
        if m.len() != n {
            return Err(bad(format!("{} tensors of kinetic energy instead of {n}", m.len())));
        }
        self.reals(m.as_flattened().as_flattened())
    }

    fn checkpoint(mut self, c: &Checkpoint) -> GmxResult<Vec<u8>> {
        // Upstream sets the flag from the data, and leaves out that history with it.
        if c.header.modular_simulator == c.modular_simulator.properties.is_empty() {
            return Err(bad("the header and the data of the modular simulator contradict"));
        }
        if c.header.modular_simulator && c.free_energy_history.is_some() {
            return Err(bad("free energy history of the legacy simulator in a modular checkpoint"));
        }
        let energy_history = c.energy_history.as_ref().filter(|e| e.is_written());
        let pull_history = c
            .pull_history
            .as_ref()
            .filter(|p| p.num_values_in_x_sum > 0 || p.num_values_in_f_sum > 0);
        let awh = c.awh.as_ref().filter(|a| !a.biases.is_empty());
        self.header(c, energy_history, pull_history.is_some(), awh.is_some())?;
        self.state(&c.state, c.header.num_atoms)?;
        if let Some(e) = &c.ekin {
            self.ekin(e)?;
        }
        if let Some(e) = energy_history {
            self.energy_history(e)?;
        }
        if let Some(p) = pull_history {
            self.pull_history(p)?;
        }
        if let Some(f) = &c.free_energy_history {
            self.free_energy_history(f, c.header.num_lambda)?;
        }
        for ed in &c.essential_dynamics {
            for x in [&ed.reference, &ed.average] {
                self.count(x.len())?;
                self.w.write_f32_slice(x.as_flattened());
            }
        }
        if let Some(a) = awh {
            self.awh(a)?;
        }
        if let Some(s) = &c.swap {
            self.swap(s, c.state.x.as_ref().map_or(0, Vec::len))?;
        }
        self.count(c.output_files.len())?;
        for f in &c.output_files {
            self.string(&f.name, MAX_STRING)?;
            self.int((f.offset >> 32) as i32);
            self.int(f.offset as i32);
            self.int(f.checksum_size);
            f.checksum.iter().for_each(|&b| self.w.write_u32(u32::from(b)));
        }
        let mut trees = Encoder::new(true);
        kvt::write_object(&mut trees, &c.md_modules, 0)?;
        kvt::write_object(&mut trees, &c.modular_simulator, 0)?;
        self.w.write_opaque(&trees.into_bytes());
        self.int(MAGIC_END);
        Ok(self.w.into_bytes())
    }

    /// `do_cpt_header`, writing, with the flags of `write_checkpoint_data`.
    fn header(
        &mut self,
        c: &Checkpoint,
        energy_history: Option<&EnergyHistory>,
        has_pull_history: bool,
        has_awh: bool,
    ) -> GmxResult<()> {
        let h = &c.header;
        self.int(MAGIC_START);
        for s in [&h.version, &h.build[0], &h.build[1], &h.build[2], &h.program, &h.time_stamp] {
            self.string(s, MAX_STRING)?;
        }
        self.int(FILE_VERSION);
        self.int(0); // Double precision.
        self.string(&h.host, MAX_HOST)?;
        for n in [
            h.num_atoms,
            h.num_temperature_groups,
            h.nose_hoover_chain_length,
            h.num_barostat_chains,
            h.num_lambda,
            h.integrator,
            h.simulation_part,
        ] {
            self.int(n);
        }
        self.w.write_i64(h.step);
        self.w.write_f64(h.time);
        self.int(h.num_ranks);
        h.dd_cells.iter().for_each(|&n| self.int(n));
        self.int(h.num_pme_ranks);

        let s = &c.state;
        self.int(flags(&[
            s.lambda.is_some(),
            s.box_.is_some(),
            s.box_rel.is_some(),
            s.box_velocity.is_some(),
            s.pressure_prev.is_some(),
            s.nose_hoover_xi.is_some(),
            s.thermostat_integral.is_some(),
            s.x.is_some(),
            s.v.is_some(),
            false,
            false,
            false,
            false,
            s.disre_init.is_some(),
            s.disre_rm3tav.is_some(),
            s.orire_init.is_some(),
            s.orire_dtav.is_some(),
            s.shake_virial_prev.is_some(),
            s.nose_hoover_vxi.is_some(),
            s.veta.is_some(),
            s.vol0.is_some(),
            s.barostat_xi.is_some(),
            s.barostat_vxi.is_some(),
            s.force_virial_prev.is_some(),
            s.fep_state.is_some(),
            false,
            false,
            s.barostat_integral.is_some(),
            s.pull_com_prev_step.is_some(),
        ]));
        self.int(if c.ekin.is_some() { EKIN_WRITTEN } else { 0 });
        self.int(energy_history.map_or(0, |e| {
            let (sum, sim, dh) = (e.num_sum > 0, e.num_sum_sim > 0, e.delta_h.is_some());
            flags(&[true, sum, sum, sum, sim, sim, true, true, dh, dh, dh, dh])
        }));
        self.int(c.free_energy_history.as_ref().map_or(0, |f| {
            flags(&[
                f.is_equilibrated.is_some(),
                f.num_samples_statistics.is_some(),
                f.num_samples_equilibration.is_some(),
                f.wang_landau_histogram.is_some(),
                f.wang_landau_delta.is_some(),
                f.weights.is_some(),
                f.free_energies.is_some(),
                f.min_variance.is_some(),
                f.variance.is_some(),
                f.accumulated_plus.is_some(),
                f.accumulated_minus.is_some(),
                f.accumulated_plus_squared.is_some(),
                f.accumulated_minus_squared.is_some(),
                f.transitions.is_some(),
                f.empirical_transitions.is_some(),
            ])
        }));
        self.count(c.essential_dynamics.len())?;
        self.int(match &c.swap {
            Some(s) if s.swap_type == 0 => return Err(bad("position swapping without direction")),
            Some(s) => s.swap_type,
            None => 0,
        });
        self.int(if has_awh { 0b11_1111_1111 } else { 0 });
        self.int(if has_pull_history { 0b1111 } else { 0 });
        self.int(i32::from(h.modular_simulator));
        Ok(())
    }

    /// `do_cpt_state`, writing.
    fn state(&mut self, s: &State, num_atoms: i32) -> GmxResult<()> {
        let matrix = |w: &mut Self, m: &Option<Matrix3>| {
            m.as_ref().map_or(Ok(()), |m| w.reals(m.as_flattened()))
        };
        let doubles =
            |w: &mut Self, v: &Option<Vec<f64>>| v.as_ref().map_or(Ok(()), |v| w.doubles(v));
        let real = |w: &mut Self, v: Option<f32>| v.map_or(Ok(()), |v| w.reals(&[v]));
        let reals = |w: &mut Self, v: &Option<Vec<f32>>| v.as_ref().map_or(Ok(()), |v| w.reals(v));
        let rvecs = |w: &mut Self, v: &Option<Vec<RVec>>| match v {
            Some(v) if i32::try_from(v.len()) != Ok(num_atoms) => {
                Err(bad(format!("{} vectors for {num_atoms} atoms in a checkpoint", v.len())))
            }
            Some(v) => w.reals(v.as_flattened()),
            None => Ok(()),
        };
        if let Some(l) = &s.lambda {
            self.reals(l)?;
        }
        matrix(self, &s.box_)?;
        matrix(self, &s.box_rel)?;
        matrix(self, &s.box_velocity)?;
        matrix(self, &s.pressure_prev)?;
        doubles(self, &s.nose_hoover_xi)?;
        doubles(self, &s.thermostat_integral)?;
        rvecs(self, &s.x)?;
        rvecs(self, &s.v)?;
        real(self, s.disre_init)?;
        reals(self, &s.disre_rm3tav)?;
        real(self, s.orire_init)?;
        reals(self, &s.orire_dtav)?;
        matrix(self, &s.shake_virial_prev)?;
        doubles(self, &s.nose_hoover_vxi)?;
        real(self, s.veta)?;
        real(self, s.vol0)?;
        doubles(self, &s.barostat_xi)?;
        doubles(self, &s.barostat_vxi)?;
        matrix(self, &s.force_virial_prev)?;
        if let Some(v) = s.fep_state {
            self.ints(&[v])?;
        }
        if let Some(v) = s.barostat_integral {
            self.doubles(&[v])?;
        }
        if let Some(v) = &s.pull_com_prev_step {
            self.doubles(v.as_flattened())?;
        }
        Ok(())
    }

    /// `do_cpt_ekinstate`, writing.
    fn ekin(&mut self, e: &EkinState) -> GmxResult<()> {
        let n = usize::try_from(e.num_tensors)
            .map_err(|_| bad(format!("{} tensors of kinetic energy", e.num_tensors)))?;
        self.ints(&[e.num_tensors])?;
        self.matrices(&e.half_step, n)?;
        self.reals(&[e.dekin_dlambda])?;
        self.reals(&[e.mvcos])?;
        self.matrices(&e.full_step, n)?;
        self.doubles(&e.scale_full_step)?;
        self.doubles(&e.scale_half_step)?;
        self.doubles(&e.velocity_scale)
    }

    /// `do_cpt_enerhist`, writing.
    fn energy_history(&mut self, e: &EnergyHistory) -> GmxResult<()> {
        let n = i32::try_from(e.sum_sim.len()).map_err(|_| bad("too many energy terms"))?;
        self.ints(&[n])?;
        if e.num_sum > 0 {
            self.doubles(&e.sum_sq_dev)?;
            self.doubles(&e.sum)?;
            self.w.write_i64(e.num_sum);
        }
        if e.num_sum_sim > 0 {
            self.doubles(&e.sum_sim)?;
            self.w.write_i64(e.num_sum_sim);
        }
        self.w.write_i64(e.num_steps);
        self.w.write_i64(e.num_steps_sim);
        if let Some(dh) = &e.delta_h {
            self.count(dh.delta_h.len())?;
            dh.delta_h.iter().try_for_each(|list| self.reals(list))?;
            self.single_doubles(&[dh.start_time, dh.start_lambda])?;
        }
        Ok(())
    }

    /// `doCptPullHist`, writing.
    fn pull_history(&mut self, p: &PullHistory) -> GmxResult<()> {
        self.count(p.coordinates.len())?;
        self.count(p.groups.len())?;
        self.int(p.num_values_in_x_sum);
        self.int(p.num_values_in_f_sum);
        for c in &p.coordinates {
            self.single_doubles(&[c.value_ref, c.value])?;
            self.single_doubles(c.dr.as_flattened())?;
            self.single_doubles(&[c.scalar_force])?;
            self.single_doubles(&c.dyna_x)?;
        }
        self.single_doubles(p.groups.as_flattened())
    }

    /// `do_cpt_df_hist`, writing.
    fn free_energy_history(&mut self, f: &FreeEnergyHistory, num_lambda: i32) -> GmxResult<()> {
        let n = usize::try_from(num_lambda).map_err(|_| bad("negative number of states"))?;
        let check = |len: usize, expected: usize| {
            if len == expected {
                Ok(())
            } else {
                Err(bad(format!("{len} values instead of {expected} for {n} free-energy states")))
            }
        };
        if let Some(v) = f.is_equilibrated {
            self.ints(&[i32::from(v)])?;
        }
        for v in [&f.num_samples_statistics, &f.num_samples_equilibration].into_iter().flatten() {
            check(v.len(), n)?;
            self.ints(v)?;
        }
        if let Some(v) = &f.wang_landau_histogram {
            check(v.len(), n)?;
            self.reals(v)?;
        }
        if let Some(v) = f.wang_landau_delta {
            self.reals(&[v])?;
        }
        for v in [&f.weights, &f.free_energies, &f.min_variance, &f.variance].into_iter().flatten()
        {
            check(v.len(), n)?;
            self.reals(v)?;
        }
        let matrices = [
            &f.accumulated_plus,
            &f.accumulated_minus,
            &f.accumulated_plus_squared,
            &f.accumulated_minus_squared,
            &f.transitions,
            &f.empirical_transitions,
        ];
        for v in matrices.into_iter().flatten() {
            check(v.len(), n.saturating_mul(n))?;
            self.reals(v)?;
        }
        Ok(())
    }

    /// `do_cpt_awh`, writing.
    fn awh(&mut self, a: &AwhHistory) -> GmxResult<()> {
        self.count(a.biases.len())?;
        for b in &a.biases {
            self.int(i32::from(b.in_initial));
            self.int(i32::from(b.equilibrate_histogram));
            self.w.write_f64(b.histogram_size);
            self.count(b.points.len())?;
            for p in &b.points {
                self.plain_doubles(&[
                    p.target,
                    p.free_energy,
                    p.bias,
                    p.weight_sum_iteration,
                    p.weight_sum_covering,
                    p.weight_sum_total,
                    p.weight_sum_reference,
                ]);
                self.w.write_i64(p.last_update_index);
                self.plain_doubles(&[
                    p.log_pmf_sum,
                    p.visits_iteration,
                    p.visits_total,
                    p.local_weight_sum,
                ]);
            }
            self.int(b.umbrella_grid_point);
            b.update_list.iter().for_each(|&i| self.int(i));
            self.plain_doubles(&b.log_scaled_sample_weight);
            self.w.write_i64(b.num_updates);
            let grid = &b.force_correlation;
            if usize::try_from(num_blocks(grid.shape)?) != Ok(grid.blocks.len()) {
                return Err(bad("the size of a correlation grid does not match its data"));
            }
            grid.shape.iter().for_each(|&n| self.int(n));
            for b in &grid.blocks {
                self.plain_doubles(&[
                    b.block_sum_weight,
                    b.block_sum_square_weight,
                    b.block_sum_weight_x,
                    b.block_sum_weight_y,
                    b.sum_square_block_weight,
                    b.sum_block_square_weight,
                    b.sum_block_weight_x,
                    b.sum_block_weight_y,
                    b.block_length,
                ]);
                self.int(b.previous_block_index);
                self.w.write_f64(b.correlation_integral);
            }
        }
        self.w.write_f64(a.potential_offset);
        Ok(())
    }

    /// `do_cpt_swapstate`, writing.
    fn swap(&mut self, s: &SwapHistory, max_ions: usize) -> GmxResult<()> {
        self.int(2); // Version of this part.
        self.int(s.num_average);
        self.count(s.ion_types.len())?;
        for ic in 0..2 {
            for ion in &s.ion_types {
                if i32::try_from(ion.past[ic].len()) != Ok(s.num_average) {
                    return Err(bad("the number of past ion counts is not that to average over"));
                }
                self.int(ion.requested[ic]);
                self.int(ion.inflow_net[ic]);
                ion.past[ic].iter().for_each(|&n| self.int(n));
            }
        }
        for ic in 0..2 {
            s.ion_types.iter().for_each(|ion| self.int(ion.flux_a_to_b[ic]));
        }
        self.int(s.flux_leak);
        for ion in &s.ion_types {
            if ion.channel_label.len() != ion.came_from.len() {
                return Err(bad("the histories of the ions differ in length"));
            }
            if ion.channel_label.len() > max_ions {
                return Err(bad("more ions of a type than atoms with positions"));
            }
            self.count(ion.channel_label.len())?;
            // Only the first, see `SwapIonType::channel_label`.
            for history in [&ion.channel_label, &ion.came_from] {
                history.iter().take(1).for_each(|&n| self.int(n));
            }
        }
        for channel in &s.channels {
            self.count(channel.len())?;
        }
        for channel in &s.channels {
            self.w.write_f32_slice(channel.as_flattened());
        }
        Ok(())
    }
}
