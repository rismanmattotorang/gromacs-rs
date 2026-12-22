// SPDX-License-Identifier: LGPL-2.1-or-later
//! Wrapper over `expandedEnsembleUpdateLambdaState` and `PrintFreeEnergyInfoToFile` of the
//! pinned GROMACS (`shim/gmxo_expanded.cpp`).

use core::ffi::{c_char, c_int};

use gmx_core::GmxResult;

use crate::oracle::{api, serial};

/// The settings and the state of the step.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
#[allow(missing_docs)]
pub struct ExpandedSettings {
    pub num_states: c_int,
    pub weights: c_int,
    pub move_: c_int,
    pub equilibrium: c_int,
    pub repeats: c_int,
    pub gibbs_range: c_int,
    pub forced_start: c_int,
    pub seed: c_int,
    pub min_variance_min: c_int,
    pub c_range: c_int,
    pub one_over_t: c_int,
    pub equilibrium_steps: c_int,
    pub equilibrium_samples: c_int,
    pub equilibrium_state_samples: c_int,
    pub transition_interval: c_int,
    pub symmetrized: c_int,
    pub perturbed: c_int,
    pub tempering: c_int,
    pub log_interval: c_int,
    pub state: c_int,
    pub separate: [c_int; 7],
    pub mc_temperature: f32,
    pub scale: f32,
    pub ratio: f32,
    pub initial_delta: f32,
    pub equilibrium_delta: f32,
    pub equilibrium_ratio: f32,
    pub potential: f32,
    pub min_variance_constant: f32,
    pub step: i64,
}

unsafe extern "C" {
    fn gmxo_expanded_update(
        settings: *mut ExpandedSettings,
        lambdas: *const f64,
        delta_h: *const f64,
        temperatures: *const f32,
        samples: *mut c_int,
        reals: *mut f32,
        log: *mut c_char,
        log_size: c_int,
    ) -> c_int;
}

/// Updates the history and returns the next state and the log, or `None` for a fatal error.
///
/// `samples` has those for statistics, those for equilibration and whether that is reached.
/// `reals` has the histogram, weights, free energies, corrections and deviations, then the four
/// sums of acceptance and the two transition matrices, and the step of Wang-Landau.
///
/// # Safety
/// The caller makes sure that the state exists, that `2 c_range + 1` is at most the number of
/// states, that the intervals are not zero, and that no assertion of GROMACS fails.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws or the lengths do not fit.
pub unsafe fn update(
    settings: &mut ExpandedSettings,
    lambdas: &[f64],
    delta_h: &[f64],
    temperatures: &[f32],
    samples: &mut [c_int],
    reals: &mut [f32],
) -> GmxResult<Option<(i32, String)>> {
    let n = settings.num_states as usize;
    let fits = lambdas.len() == 7 * n
        && delta_h.len() == n
        && temperatures.len() == n
        && samples.len() == 2 * n + 1
        && reals.len() == 5 * n + 6 * n * n + 1;
    if !fits {
        return Err(api("expanded ensemble: the lengths do not fit"));
    }
    let mut log = vec![0u8; 1 << 16];
    let _guard = serial();
    // SAFETY: the lengths were checked above, `ExpandedSettings` has the layout of
    // `gmxo_expanded`, and the caller vouches for the values.
    let result = unsafe {
        gmxo_expanded_update(
            settings,
            lambdas.as_ptr(),
            delta_h.as_ptr(),
            temperatures.as_ptr(),
            samples.as_mut_ptr(),
            reals.as_mut_ptr(),
            log.as_mut_ptr().cast(),
            log.len() as c_int,
        )
    };
    match result {
        -1 => Ok(None),
        -2 => Err(api("GROMACS failed to update the expanded ensemble")),
        state => {
            log.truncate(log.iter().position(|&c| c == 0).unwrap_or(0));
            let log = String::from_utf8(log).map_err(|_| api("the log is not text"))?;
            Ok(Some((state, log)))
        }
    }
}
