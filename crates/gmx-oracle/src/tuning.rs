// SPDX-License-Identifier: LGPL-2.1-or-later
//! Wrapper over `increaseNstlist` of the pinned GROMACS and what `mdrun` does before it
//! (`shim/gmxo_tuning.cpp`).

use core::ffi::{c_char, c_int};
use std::path::Path;

use gmx_core::GmxResult;

use crate::oracle::{api, serial};
use crate::text::c_path;

const LOG: usize = 512;
const SETUP: usize = 1024;

/// Settings in place of those of a run input file, and the results.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Tuning {
    /// Steps between searches in the input.
    pub nstlist: c_int,
    /// `IntegrationAlgorithm`
    pub integrator: c_int,
    /// `TemperatureCoupling`
    pub etc: c_int,
    /// `FreeEnergyPerturbationType`
    pub efep: c_int,
    /// Steps between searches that the user wants, or 0.
    pub wanted: c_int,
    /// 1 for pair lists for GPUs, whose results stand in the first place of those with two.
    pub gpu: c_int,
    /// `verletbuf_tol`
    pub tolerance: f32,
    /// `verletBufferPressureTolerance`
    pub pressure_tolerance: f32,
    /// The cut-off of the pair list in the input.
    pub rlist: f32,
    /// Factor on the box of the file.
    pub box_factor: f32,
    /// The constant temperature of the ensemble, or negative for none.
    pub ensemble_temperature: f32,
    /// Result: the effective density.
    pub density: f32,
    /// Result: the cut-off for `nstlist`.
    pub rlist_first: f32,
    /// Result: the cut-off that a run uses.
    pub rlist_last: f32,
    /// Result: the increase of the radius for clusters at a density of 1.
    pub increase: f32,
    /// Result: the steps between searches that a run uses.
    pub nstlist_last: c_int,
    /// Result: the clusters of the safe list setup.
    pub cluster_i: c_int,
    /// Result: the clusters of the safe list setup.
    pub cluster_j: c_int,
    /// Result: 1 if GROMACS ended with a fatal error.
    pub error: c_int,
    #[doc(hidden)]
    pub log: [u8; LOG],
    /// Result: steps between prunings, or -1, with 4x4 clusters and with those of SIMD.
    pub nstlist_prune: [c_int; 2],
    /// Result: radius of the inner list.
    pub rlist_inner: [f32; 2],
    /// Result: size of the j-clusters, or 0 if there is no such kernel.
    pub size_j: [c_int; 2],
    #[doc(hidden)]
    pub setup: [[u8; SETUP]; 2],
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            nstlist: 0,
            integrator: 0,
            etc: 0,
            efep: 0,
            wanted: 0,
            gpu: 0,
            tolerance: 0.0,
            pressure_tolerance: 0.0,
            rlist: 0.0,
            box_factor: 1.0,
            ensemble_temperature: -1.0,
            density: 0.0,
            rlist_first: 0.0,
            rlist_last: 0.0,
            increase: 0.0,
            nstlist_last: 0,
            cluster_i: 0,
            cluster_j: 0,
            error: 0,
            log: [0; LOG],
            nstlist_prune: [0; 2],
            rlist_inner: [0.0; 2],
            size_j: [0; 2],
            setup: [[0; SETUP]; 2],
        }
    }
}

impl Tuning {
    /// What `increaseNstlist` wrote to the log.
    #[must_use]
    pub fn message(&self) -> String {
        text(&self.log)
    }

    /// What `setupDynamicPairlistPruning` and `printNbnxmPressureError` wrote to the log.
    #[must_use]
    pub fn setup_text(&self, kernel: usize) -> String {
        text(&self.setup[kernel])
    }
}

fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&c| c == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

unsafe extern "C" {
    fn gmxo_tune_pair_list(tpr: *const c_char, num_cases: c_int, cases: *mut Tuning) -> c_int;
}

/// Fills in the results of all cases with the system of a run input file.
///
/// # Safety
/// The caller makes sure that no case fails an assertion of GROMACS, which ends the program:
/// `tolerance` is not zero, integrators have dynamics, and the reference temperatures and the
/// box fit to the file.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws.
pub unsafe fn tune_pair_list(tpr: &Path, cases: &mut [Tuning]) -> GmxResult<()> {
    let tpr = c_path(tpr)?;
    let _guard = serial();
    // SAFETY: the path is NUL-terminated and `Tuning` has the layout of `gmxo_tuning`; the
    // caller vouches for the values.
    let result =
        unsafe { gmxo_tune_pair_list(tpr.as_ptr(), cases.len() as c_int, cases.as_mut_ptr()) };
    if result == 0 { Ok(()) } else { Err(api("GROMACS failed to tune the pair list")) }
}
