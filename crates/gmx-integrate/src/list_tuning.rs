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
// Ported from: src/gromacs/nbnxm/pairlist_tuning.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/nbnxm_geometry.cpp @ ee69e670
// Ported from: src/gromacs/mdrun/runner.cpp @ ee69e670

//! The interval between pair searches and the cut-off of the pair list that a run uses in
//! place of those of its input (`prepare_verlet_scheme`, `increaseNstlist`).
//!
//! `mdrun` computes the buffer of the list again for the state it starts from. It then takes
//! the longest interval between searches for which the list grows by no more than a quarter,
//! or a little more, over the list for ten steps. Neither happens at constant energy or
//! without `verlet-buffer-tolerance`.
//!
//! The estimate of the size depends on the clusters of atoms that a kernel works on.
//! Upstream takes 4x8 atoms when it is compiled for wide SIMD registers and 4x4 without, so
//! builds can choose different intervals for the same input. [`PLAIN_CLUSTERS`] are those of
//! a build without SIMD, and [`clusters`] are those of the kernel that runs here.
//! [`GPU_CLUSTERS`] stand for a graphics card, which has a costlier search and a cheaper
//! pruning.
//!
//! A list for many steps is larger than needed at each of them. [`list_setup`] chooses how
//! often a smaller list is taken out of it (dynamic pruning, `setupDynamicPairlistPruning`).
//!
//! Upstream prunes on a card in parts, one every second step. Here the whole list is pruned at
//! once with the same radius and interval, so the log does not call it rolling.
//!
//! Not ported: updates on a GPU, multiple time steps, and the environment variables
//! `GMX_VERLET_BUFFER_PRESSURE_TOLERANCE`, `GMX_VERLET_BUFFER_RES` and
//! `GMX_NSTLIST_DYNAMICPRUNING`. The log has the error of the pressure for lists of clusters
//! only; upstream estimates it for lists of single atoms, too.

use gmx_core::pbc::{PbcType, max_cutoff2};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::ctext::format_general;
use gmx_io::tpr::InputRec;
use gmx_nbnxm::constants::VdwType;
use gmx_nbnxm::kernel_simd::Level;
use gmx_topology::Mtop;

use crate::energy::integrator;
use crate::verlet_buffer::{
    ClusterSizes, effective_atom_density, pair_list_cutoff, pressure_error,
};

/// The clusters of the kernels without SIMD.
pub const PLAIN_CLUSTERS: ClusterSizes = ClusterSizes { i: 4, j: 4 };

/// The clusters of the kernels for graphics cards. The log calls them 8x4 with an inner list,
/// as upstream, because they are stored in halves.
pub const GPU_CLUSTERS: ClusterSizes = ClusterSizes { i: 8, j: 8 };

/// Whether a run uses the kernel with vector instructions if it is `wanted`: not with
/// free-energy perturbation, nor with a Lorentz-Berthelot grid for Lennard-Jones PME.
#[must_use]
pub fn uses_vector_kernel(ir: &InputRec, wanted: bool) -> bool {
    let pme = VdwType::from_i32(ir.vdwtype).is_ok_and(|v| v == VdwType::Pme);
    let lorentz_berthelot_grid = pme && ir.ljpme_combination_rule == 1;
    wanted
        && ir.efep == 0
        && !lorentz_berthelot_grid
        && matches!(Level::widest().width(), 4 | 8 | 16)
}

/// The clusters of the kernel of a run (`verletbufGetListSetup`); see [`uses_vector_kernel`].
#[must_use]
pub fn clusters(ir: &InputRec, vector_kernel: bool) -> ClusterSizes {
    if uses_vector_kernel(ir, vector_kernel) {
        ClusterSizes { i: 4, j: Level::widest().width().min(8) as _ }
    } else {
        PLAIN_CLUSTERS
    }
}

/// The smallest clusters of any kernel for the same processor, which need the largest buffer
/// (`verletbufGetSafeListSetup`).
fn safe(clusters: ClusterSizes) -> ClusterSizes {
    if clusters == GPU_CLUSTERS { GPU_CLUSTERS } else { PLAIN_CLUSTERS }
}

/// The interval that others are compared with.
const REFERENCE_INTERVAL: i32 = 10;
/// The intervals to try.
const INTERVALS: [i32; 6] = [20, 25, 40, 50, 80, 100];
/// How much larger than with the reference interval the list becomes.
const SIZE_FACTOR: f32 = 1.25;
const SIZE_FACTOR_GPU: f32 = 1.4;
const SIZE_FACTOR_MARGIN: f32 = 0.1;

const CONSTANT_ENERGY: &str = "Can not increase nstlist because an NVE ensemble is used";
const NO_TOLERANCE: &str =
    "Can not increase nstlist because verlet-buffer-tolerance is not set or used";
const BOX_TOO_SMALL: &str = "Can not increase nstlist because the box is too small";

fn invalid(m: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(m.into())
}

fn general(v: f32) -> String {
    format_general(f64::from(v), 6, false)
}

/// The periodicity of a run.
///
/// # Errors
/// `InvalidInput` for one that does not exist.
pub fn pbc_type(ir: &InputRec) -> GmxResult<PbcType> {
    [PbcType::Xyz, PbcType::No, PbcType::XY, PbcType::Screw]
        .into_iter()
        .find(|t| *t as i32 == ir.pbc_type)
        .ok_or_else(|| invalid(format!("periodicity {}", ir.pbc_type)))
}

/// `EI_MD` without temperature coupling.
fn keeps_energy(ir: &InputRec) -> bool {
    integrator::is_md(ir.e_i) && ir.etc == 0
}

/// `maxReferenceTemperature` for dynamics; negative if the energy is constant.
fn reference_temperature(ir: &InputRec) -> f32 {
    if keeps_energy(ir) {
        return -1.0;
    }
    let coupled = ir.opts.ref_t.iter().zip(&ir.opts.tau_t).filter(|(_, tau)| **tau >= 0.0);
    coupled.fold(0.0, |max, (&t, _)| if max < t { t } else { max })
}

/// The increase of the radius of a list with the volume of the pairs that clusters add to it
/// (`nbnxmPairlistVolumeRadiusIncrease`).
#[must_use]
pub fn radius_increase(clusters: ClusterSizes, density: f32) -> f32 {
    const OUTSIDE_FACTOR: f32 = 0.6;
    let volume = |size: usize| (size as f32 - 1.0) / density;
    // Half of a cluster at a time.
    let j = if clusters == GPU_CLUSTERS { clusters.j / 2 } else { clusters.j };
    OUTSIDE_FACTOR * (volume(clusters.i) + volume(j)).cbrt()
}

/// Sets the interval between searches and the cut-off of the pair list for a run that starts
/// at `x` in the box `b`. `interval` is the number of steps that the user wants, if any.
/// Returns what the log tells about it.
///
/// Does nothing for integrators without dynamics.
///
/// # Errors
/// `InvalidInput` for an interval of the user that is not possible, and errors of
/// [`effective_atom_density`] and [`pair_list_cutoff`].
pub fn tune_pair_list(
    ir: &mut InputRec,
    mtop: &Mtop,
    x: &[RVec],
    b: &Matrix3,
    interval: Option<i32>,
    clusters: ClusterSizes,
) -> GmxResult<Vec<String>> {
    if !integrator::is_dynamics(ir.e_i) {
        return match interval {
            Some(_) => Err(invalid("Can not set nstlist without dynamics")),
            None => Ok(Vec::new()),
        };
    }
    let mut messages = Vec::new();
    let density = effective_atom_density(x, b, ir.rcoulomb.max(ir.rvdw))?;
    if ir.verletbuf_tol > 0.0 && !keeps_energy(ir) {
        let temperature = reference_temperature(ir);
        let (steps, lifetime) = (ir.nstlist, ir.nstlist - 1);
        let safe = safe(clusters);
        let rlist = pair_list_cutoff(mtop, density, ir, steps, lifetime, temperature, safe)?;
        if rlist != ir.rlist {
            messages.push(format!(
                "Changing rlist from {} to {} for non-bonded {}x{} atom kernels",
                general(ir.rlist),
                general(rlist),
                safe.i,
                safe.j
            ));
            ir.rlist = rlist;
        }
    }
    if interval.is_some() && (ir.verletbuf_tol.is_nan() || ir.verletbuf_tol <= 0.0) {
        return Err(invalid("Can not set nstlist without verlet-buffer-tolerance"));
    }
    messages.extend(increase_interval(ir, mtop, b, density, interval, clusters)?);
    Ok(messages)
}

/// `increaseNstlist`: sets the interval that the user wants, or a longer one if the list for
/// it is not much larger.
///
/// # Errors
/// As [`tune_pair_list`].
pub fn increase_interval(
    ir: &mut InputRec,
    mtop: &Mtop,
    b: &Matrix3,
    density: f32,
    interval: Option<i32>,
    clusters: ClusterSizes,
) -> GmxResult<Option<String>> {
    let original = ir.nstlist;
    let candidates: &[i32] = match &interval {
        Some(steps) => std::slice::from_ref(steps),
        // Users have reasons for a search in each step.
        None if original <= 1 => {
            ir.nstlist = 1;
            return Ok(None);
        }
        None => &INTERVALS[INTERVALS.partition_point(|&steps| steps <= original)..],
    };
    if candidates.is_empty() {
        return Ok(None);
    }
    let gpu = clusters == GPU_CLUSTERS;
    let refused = |why: &str| {
        let hint = if gpu && interval.is_none() && original < INTERVALS[0] {
            format!(
                "For optimal performance with a GPU nstlist (now {original}) should be larger.\n\
                 The optimum depends on your CPU and GPU resources.\n\
                 You might want to try several nstlist values.\n"
            )
        } else {
            String::new()
        };
        Ok(Some(hint + why))
    };
    if keeps_energy(ir) {
        return refused(CONSTANT_ENERGY);
    }
    if ir.verletbuf_tol == 0.0 && gpu {
        return Err(invalid("a graphics card needs a run input with verlet-buffer-tolerance"));
    }
    if ir.verletbuf_tol < 0.0 {
        return refused(NO_TOLERANCE);
    }
    // An inner list, if there is one, gets the other half of the error.
    let mut settings = ir.clone();
    settings.verlet_buffer_pressure_tolerance *= 0.5;
    let temperature = reference_temperature(ir);
    let cutoff = |steps: i32| {
        let clusters = safe(clusters);
        pair_list_cutoff(mtop, density, &settings, steps, steps - 1, temperature, clusters)
    };
    let shortest = max_cutoff2(pbc_type(ir)?, b);
    let fits = |rlist: f32| rlist * rlist < shortest;
    let (mut steps, mut rlist) = (original, ir.rlist);
    if let Some(wanted) = interval {
        (steps, rlist) = (wanted, cutoff(wanted)?);
        if !fits(rlist) {
            return Err(invalid(BOX_TOO_SMALL));
        }
    } else {
        let reference = cutoff(REFERENCE_INTERVAL)?;
        let increase = radius_increase(clusters, density);
        let enlarged = |factor: f32| (reference + increase) * factor.cbrt() - increase;
        let factor = if gpu { SIZE_FACTOR_GPU } else { SIZE_FACTOR };
        let (enough, most) = (enlarged(factor), enlarged(factor + SIZE_FACTOR_MARGIN));
        for &longer in candidates {
            let larger = cutoff(longer)?;
            if !fits(larger) || larger > most {
                break;
            }
            (steps, rlist) = (longer, larger);
            if larger >= enough {
                break;
            }
        }
    }
    let message = (steps != original || rlist != ir.rlist).then(|| {
        format!(
            "Changing nstlist from {original} to {steps}, rlist from {} to {}",
            general(ir.rlist),
            general(rlist)
        )
    });
    (ir.nstlist, ir.rlist) = (steps, rlist);
    Ok(message)
}

/// The inner list of dynamic pruning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pruning {
    /// Steps between prunings.
    pub interval: i32,
    /// Radius of the inner list (nm).
    pub radius: f32,
}

/// Cost of a pair of clusters in the pruning relative to the kernel.
const PRUNE_COST: f32 = 0.3;
/// On a card, while the processor updates positions.
const PRUNE_COST_GPU: f32 = 0.15;
/// Intervals between prunings on a card are multiples of this.
const GPU_INTERVAL: i32 = 2;

fn cube(v: f32) -> f32 {
    v * v * v
}

/// The settings of a run that need an estimate of the buffer.
struct Buffer<'a> {
    ir: &'a InputRec,
    mtop: &'a Mtop,
    density: f32,
    temperature: f32,
}

impl Buffer<'_> {
    /// Unlike for the cut-off, a constant temperature of the ensemble goes before those of the
    /// groups, as upstream.
    fn pressure_error(&self, steps: (i32, i32), rlist: f32, sizes: ClusterSizes) -> GmxResult<f32> {
        const CONSTANT: i32 = 1;
        let temperature = match self.ir.ensemble_temperature_setting {
            CONSTANT => self.ir.ensemble_temperature,
            _ => self.temperature,
        };
        pressure_error(self.mtop, self.density, self.ir, steps, rlist, temperature, sizes)
    }

    fn cutoff(
        &self,
        tolerance: f32,
        steps: i32,
        lifetime: i32,
        sizes: ClusterSizes,
    ) -> GmxResult<f32> {
        let mut ir = self.ir.clone();
        ir.verlet_buffer_pressure_tolerance = tolerance;
        let t = self.temperature;
        pair_list_cutoff(self.mtop, self.density, &ir, steps, lifetime, t, sizes)
    }

    /// What the outer list leaves of the tolerance for the pressure.
    fn rest_of_tolerance(&self, rlist: f32, sizes: ClusterSizes) -> GmxResult<f32> {
        let tolerance = self.ir.verlet_buffer_pressure_tolerance;
        if tolerance.is_nan() || tolerance <= 0.0 {
            return Ok(-1.0);
        }
        Ok(tolerance - self.pressure_error((self.ir.nstlist, 0), rlist, sizes)?)
    }

    /// `setDynamicPairlistPruningParameters`: takes longer intervals between prunings as long
    /// as the estimate of the cost falls.
    fn pruning(&self, sizes: ClusterSizes) -> GmxResult<Option<Pruning>> {
        let (steps, rlist) = (self.ir.nstlist, self.ir.rlist);
        let tolerance = self.rest_of_tolerance(rlist, sizes)?;
        let increase = radius_increase(sizes, self.density);
        let gpu = sizes == GPU_CLUSTERS;
        let prune_cost = if gpu { PRUNE_COST_GPU } else { PRUNE_COST };
        let settings = |interval: i32| -> GmxResult<(Pruning, f32)> {
            let radius = self.cutoff(tolerance, interval, inner_lifetime(interval, gpu), sizes)?;
            let times = steps as f32 / interval as f32;
            let times = if gpu { times } else { times.ceil() };
            let cost = steps as f32 * cube(radius + increase)
                + times * prune_cost * cube(rlist + increase);
            Ok((Pruning { interval, radius }, cost))
        };
        // The next interval with fewer prunings.
        let rounds = |interval: i32| (steps + interval - 1) / interval;
        let longer = |interval: i32| {
            if gpu {
                return interval + GPU_INTERVAL;
            }
            (interval + 1..).find(|&i| rounds(i) != rounds(interval)).unwrap_or(steps)
        };
        let mut best = settings(if gpu { GPU_INTERVAL } else { 1 })?;
        while best.0.interval < steps {
            let next = settings(longer(best.0.interval))?;
            if next.1.is_nan() || next.1 > best.1 {
                break;
            }
            best = next;
        }
        let useful = f64::from(best.0.radius + increase) < 0.99 * f64::from(rlist + increase);
        Ok((useful && best.0.interval < steps - 1).then_some(best.0))
    }
}

/// For how many steps after a pruning a list is used. Upstream counts one more on a card,
/// where the positions of a pruning may be those of the step before.
fn inner_lifetime(interval: i32, gpu: bool) -> i32 {
    if gpu { interval } else { interval - 1 }
}

/// `formatListSetup`.
fn describe(name: &str, steps: i32, width: usize, rlist: f32, cutoff: f32) -> String {
    let name = if name.is_empty() { String::new() } else { format!("{name} list: ") };
    format!(
        "  {name}updated every {steps:width$} steps, buffer {:.3} nm, rlist {rlist:.3} nm\n",
        rlist - cutoff
    )
}

/// Chooses the inner list for a run that starts at `x` in the box `b`, and describes the lists
/// for the log (`setupDynamicPairlistPruning`, `printNbnxmPressureError`). Without `prune` there
/// is no inner list.
///
/// # Errors
/// As [`tune_pair_list`].
pub fn list_setup(
    ir: &InputRec,
    mtop: &Mtop,
    density: f32,
    clusters: ClusterSizes,
    prune: bool,
) -> GmxResult<(Option<Pruning>, String)> {
    let estimates = integrator::is_dynamics(ir.e_i) && !keeps_energy(ir) && ir.verletbuf_tol > 0.0;
    let buffer = Buffer { ir, mtop, density, temperature: reference_temperature(ir) };
    let pruning = if estimates && prune { buffer.pruning(clusters)? } else { None };
    let width = ir.nstlist.to_string().len();
    let cutoff = ir.rcoulomb.max(ir.rvdw);
    let lists = |outer: f32, inner: f32| match pruning {
        None => describe("", ir.nstlist, width, outer, cutoff),
        Some(p) => {
            describe("outer", ir.nstlist, width, outer, cutoff)
                + &describe("inner", p.interval, width, inner, cutoff)
        }
    };
    let ClusterSizes { i, j } = clusters;
    let gpu = clusters == GPU_CLUSTERS;
    let mut text = match pruning {
        Some(_) => {
            let j = if gpu { j / 2 } else { j };
            format!("Using a dual {i}x{j} pair-list setup updated with dynamic pruning:\n")
        }
        None => format!("Using a {i}x{j} pair-list setup:\n"),
    };
    text += &lists(ir.rlist, pruning.map_or(ir.rlist, |p| p.radius));
    if estimates {
        let single = ClusterSizes { i: 1, j: 1 };
        let tolerance = ir.verlet_buffer_pressure_tolerance;
        let outer = buffer.cutoff(tolerance, ir.nstlist, ir.nstlist - 1, single)?;
        let inner = match pruning {
            None => outer,
            Some(p) => {
                let rest = buffer.rest_of_tolerance(outer, single)?;
                buffer.cutoff(rest, p.interval, inner_lifetime(p.interval, gpu), single)?
            }
        };
        text += &format!(
            "At tolerance {} kJ/mol/ps per atom, equivalent classical 1x1 list would be:\n",
            general(ir.verletbuf_tol)
        );
        text += &lists(outer, inner);
    }
    if integrator::is_dynamics(ir.e_i) {
        let mut error = buffer.pressure_error((ir.nstlist, 0), ir.rlist, clusters)?;
        if let Some(p) = pruning {
            error += buffer.pressure_error((p.interval, i32::from(gpu)), p.radius, clusters)?;
        }
        text += &format!(
            "\nThe average pressure is off by at most {error:.2} bar due to missing LJ \
             interactions\n"
        );
    }
    Ok((pruning, text))
}
