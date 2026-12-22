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
//!
//! Not ported: lists for GPUs, multiple time steps, the inner list of dynamic pruning, which
//! the lists here do not have, and the environment variables
//! `GMX_VERLET_BUFFER_PRESSURE_TOLERANCE` and `GMX_VERLET_BUFFER_RES`.

use gmx_core::pbc::{PbcType, max_cutoff2};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::ctext::format_general;
use gmx_io::tpr::InputRec;
use gmx_nbnxm::constants::VdwType;
use gmx_nbnxm::kernel_simd::Level;
use gmx_topology::Mtop;

use crate::energy::integrator;
use crate::verlet_buffer::{ClusterSizes, effective_atom_density, pair_list_cutoff};

/// The clusters of the kernels without SIMD.
pub const PLAIN_CLUSTERS: ClusterSizes = ClusterSizes { i: 4, j: 4 };

/// Whether a run uses the kernel with vector instructions if it is `wanted`: not with
/// free-energy perturbation, nor with a Lorentz-Berthelot grid for Lennard-Jones PME.
#[must_use]
pub fn uses_vector_kernel(ir: &InputRec, wanted: bool) -> bool {
    let pme = VdwType::from_i32(ir.vdwtype).is_ok_and(|v| v == VdwType::Pme);
    let lorentz_berthelot_grid = pme && ir.ljpme_combination_rule == 1;
    wanted && ir.efep == 0 && !lorentz_berthelot_grid && matches!(Level::native().width(), 4 | 8)
}

/// The clusters of the kernel of a run (`verletbufGetListSetup`); see [`uses_vector_kernel`].
#[must_use]
pub fn clusters(ir: &InputRec, vector_kernel: bool) -> ClusterSizes {
    if uses_vector_kernel(ir, vector_kernel) {
        ClusterSizes { i: 4, j: Level::native().width() as _ }
    } else {
        PLAIN_CLUSTERS
    }
}

/// The smallest clusters of any kernel for CPUs, which need the largest buffer
/// (`verletbufGetSafeListSetup`).
const SAFE_CLUSTERS: ClusterSizes = PLAIN_CLUSTERS;

/// The interval that others are compared with.
const REFERENCE_INTERVAL: i32 = 10;
/// The intervals to try.
const INTERVALS: [i32; 6] = [20, 25, 40, 50, 80, 100];
/// How much larger than with the reference interval the list becomes.
const SIZE_FACTOR: f32 = 1.25;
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

/// `maxReferenceTemperature`, for dynamics that do not keep the energy.
fn reference_temperature(ir: &InputRec) -> f32 {
    let coupled = ir.opts.ref_t.iter().zip(&ir.opts.tau_t).filter(|(_, tau)| **tau >= 0.0);
    coupled.fold(0.0, |max, (&t, _)| if max < t { t } else { max })
}

/// The increase of the radius of a list with the volume of the pairs that clusters add to it
/// (`nbnxmPairlistVolumeRadiusIncrease`).
#[must_use]
pub fn radius_increase(clusters: ClusterSizes, density: f32) -> f32 {
    const OUTSIDE_FACTOR: f32 = 0.6;
    let volume = |size: usize| (size as f32 - 1.0) / density;
    OUTSIDE_FACTOR * (volume(clusters.i) + volume(clusters.j)).cbrt()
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
        let rlist =
            pair_list_cutoff(mtop, density, ir, steps, lifetime, temperature, SAFE_CLUSTERS)?;
        if rlist != ir.rlist {
            messages.push(format!(
                "Changing rlist from {} to {} for non-bonded {}x{} atom kernels",
                general(ir.rlist),
                general(rlist),
                SAFE_CLUSTERS.i,
                SAFE_CLUSTERS.j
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
    if keeps_energy(ir) {
        return Ok(Some(CONSTANT_ENERGY.to_owned()));
    }
    if ir.verletbuf_tol < 0.0 {
        return Ok(Some(NO_TOLERANCE.to_owned()));
    }
    // An inner list, if there is one, gets the other half of the error.
    let mut settings = ir.clone();
    settings.verlet_buffer_pressure_tolerance *= 0.5;
    let temperature = reference_temperature(ir);
    let cutoff = |steps: i32| {
        pair_list_cutoff(mtop, density, &settings, steps, steps - 1, temperature, SAFE_CLUSTERS)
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
        let (enough, most) = (enlarged(SIZE_FACTOR), enlarged(SIZE_FACTOR + SIZE_FACTOR_MARGIN));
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
