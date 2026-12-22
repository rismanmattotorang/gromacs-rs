// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_energy.cpp`: `EnergyOutput` and the sums of
//! `gmx_enerdata_t`. Every wrapper holds the process-wide oracle lock.

use std::ffi::{c_char, c_int};
use std::path::Path;

use gmx_core::GmxResult;

use crate::oracle::{api, serial};
use crate::text::{c_path, text};

/// Changes to the parameters of the run input file, with the numbers of the enumerations
/// upstream, and the options of `EnergyOutput`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
#[allow(missing_docs)]
pub struct EnergySettings {
    pub integrator: c_int,
    pub etc: c_int,
    pub epc: c_int,
    pub print_nh_chains: c_int,
    pub nh_chain_length: c_int,
    pub coulomb_type: c_int,
    pub vdw_type: c_int,
    pub ewald_geometry: c_int,
    pub dispersion_correction: c_int,
    pub efep: c_int,
    pub separate_dhdl_file: c_int,
    pub dh_hist_size: c_int,
    pub dhdl_print_energy: c_int,
    pub dhdl_derivatives: c_int,
    pub init_fep_state: c_int,
    pub nstenergy: c_int,
    pub nstcalcenergy: c_int,
    pub rerun: c_int,
    pub shared_state: c_int,
    pub xvg_format: c_int,
    /// Temperatures of 300 K and 12.5 K more for each state.
    pub simulated_tempering: c_int,
    /// The foreign λ that are written: the first, and the one after the last.
    pub lambda_start: c_int,
    pub lambda_stop: c_int,
    /// A bit for each component of λ that has a derivative of its own.
    pub separate_mask: c_int,
    pub epsilon_surface: f32,
    pub cos_accel: f32,
    pub ref_p: [f32; 9],
    pub compress: [f32; 9],
    pub deform: [f32; 9],
    pub init_lambda: f64,
    pub delta_lambda: f64,
    pub dh_hist_spacing: f64,
}

/// What [`energy_run`] does in a step; the values are bits of [`EnergyStep::what`].
#[allow(missing_docs)]
pub mod what {
    pub const ENERGIES: i32 = 1;
    pub const SUM: i32 = 2;
    pub const DHDL: i32 = 4;
    pub const FRAME: i32 = 8;
    pub const FRAME_ENERGIES: i32 = 16;
    pub const LOG: i32 = 32;
    pub const HISTORY: i32 = 64;
    pub const RESTART: i32 = 128;
}

/// One step of [`energy_run`].
#[derive(Debug, Clone, Default)]
#[allow(missing_docs)]
pub struct EnergyStep {
    pub what: i32,
    pub fep_state: i32,
    pub total_mass: f32,
    pub vcos: f32,
    pub box_: [f32; 9],
    pub boxv: [f32; 9],
    pub virial: [f32; 9],
    pub pressure: [f32; 9],
    pub dipole: [f32; 3],
    pub time: f64,
    pub step: i64,
    /// 95 energies.
    pub term: Vec<f32>,
    /// For five kinds of energies a square of the energy groups.
    pub pairs: Vec<f32>,
    /// For each temperature group.
    pub temperatures: Vec<f32>,
    /// For each temperature group.
    pub scaling: Vec<f32>,
    /// Two lists of the same length.
    pub distances: Vec<f32>,
    /// The current λ, then the foreign ones.
    pub foreign: Vec<f64>,
    /// Chains of the temperature groups.
    pub xi: Vec<f64>,
    /// Chains of the temperature groups.
    pub vxi: Vec<f64>,
}

#[repr(C)]
struct RawStep {
    what: c_int,
    fep_state: c_int,
    num_disre: c_int,
    total_mass: f32,
    vcos: f32,
    box_: [f32; 9],
    boxv: [f32; 9],
    virial: [f32; 9],
    pressure: [f32; 9],
    dipole: [f32; 3],
    time: f64,
    step: i64,
    term: *const f32,
    pairs: *const f32,
    temperatures: *const f32,
    scaling: *const f32,
    disre: *const f32,
    foreign: *const f64,
    xi: *const f64,
    vxi: *const f64,
}

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gmxo_energy_run(
        tpr: *const c_char,
        settings: *const EnergySettings,
        steps: *const RawStep,
        num_steps: c_int,
        edr: *const c_char,
        dhdl: *const c_char,
        log: *const c_char,
        out: *mut u8,
        cap: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn gmxo_current_lambdas(
        step: i64,
        delta_lambda: f64,
        init_fep_state: c_int,
        init_lambda: f64,
        state: c_int,
        num_lambda: c_int,
        all_lambda: *const f64,
        out: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn gmxo_enerdata_sums(
        num_groups: c_int,
        num_lambda: c_int,
        all_lambda: *const f64,
        separate: *const c_int,
        lambda: *const f32,
        term: *const f32,
        pairs: *const f32,
        dvdl: *const f64,
        nonlinear: *const f64,
        out: *mut u8,
        cap: c_int,
    ) -> c_int;
}

/// Runs `EnergyOutput` for the run input file `tpr` over `steps`. Writes the energy file, the
/// log and, when wanted, `dhdl.xvg`; returns the energy histories as text.
///
/// # Safety
/// `tpr` must be a file GROMACS can read, without pulling and AWH. The steps must have as
/// many groups, foreign λ and chain members as the file and the settings tell. Numbers of
/// enumerations must be valid. No more steps with [`what::DHDL`] may come between two
/// frames than there is room for.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws.
pub unsafe fn energy_run(
    tpr: &Path,
    settings: &EnergySettings,
    steps: &[EnergyStep],
    edr: &Path,
    dhdl: Option<&Path>,
    log: &Path,
) -> GmxResult<String> {
    let raw: Vec<_> = steps
        .iter()
        .map(|s| RawStep {
            what: s.what,
            fep_state: s.fep_state,
            num_disre: (s.distances.len() / 2) as c_int,
            total_mass: s.total_mass,
            vcos: s.vcos,
            box_: s.box_,
            boxv: s.boxv,
            virial: s.virial,
            pressure: s.pressure,
            dipole: s.dipole,
            time: s.time,
            step: s.step,
            term: s.term.as_ptr(),
            pairs: s.pairs.as_ptr(),
            temperatures: s.temperatures.as_ptr(),
            scaling: s.scaling.as_ptr(),
            disre: s.distances.as_ptr(),
            foreign: s.foreign.as_ptr(),
            xi: s.xi.as_ptr(),
            vxi: s.vxi.as_ptr(),
        })
        .collect();
    if steps.iter().any(|s| s.what & what::ENERGIES != 0 && s.term.len() != 95) {
        return Err(api("a step has 95 energies"));
    }
    // The start of a histogram is an integer upstream, whatever the values are (F-73).
    let fits = |v: f64| (v.abs() / settings.dh_hist_spacing) < 9e18;
    let small = |s: &EnergyStep| {
        s.foreign.iter().all(|v| fits(2.0 * v)) && s.term.iter().all(|v| fits(2.0 * f64::from(*v)))
    };
    if settings.dh_hist_size > 0 && !steps.iter().all(small) {
        return Err(api("free-energy values that a histogram cannot hold"));
    }
    let (tpr, edr, log) = (c_path(tpr)?, c_path(edr)?, c_path(log)?);
    let dhdl = dhdl.map(c_path).transpose()?;
    let dhdl = dhdl.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
    let _guard = serial();
    text(|out, cap| {
        // SAFETY: the strings are NUL-terminated, `out` has `cap` bytes, the steps point to
        // lists that outlive the call, and the caller vouches for their lengths.
        unsafe {
            gmxo_energy_run(
                tpr.as_ptr(),
                settings,
                raw.as_ptr(),
                raw.len() as c_int,
                edr.as_ptr(),
                dhdl,
                log.as_ptr(),
                out,
                cap,
            )
        }
    })
}

/// Input of [`enerdata_sums`]: the energies of a step before they are summed.
#[derive(Debug, Clone)]
pub struct EnerdataInput {
    /// Number of energy groups.
    pub num_groups: usize,
    /// λ of all states, for each of the seven components.
    pub all_lambda: Vec<Vec<f64>>,
    /// Components with a derivative of their own.
    pub separate: [bool; 7],
    /// The current λ.
    pub lambda: [f32; 7],
    /// 95 energies.
    pub term: Vec<f32>,
    /// For five kinds of energies a square of the energy groups.
    pub pairs: Vec<f32>,
    /// Derivatives of what is linear in λ, then of the rest.
    pub dvdl: [f64; 14],
    /// For the current and each foreign λ an energy and seven derivatives.
    pub nonlinear: Vec<[f64; 8]>,
}

/// `accumulatePotentialEnergies`, then `accumulateKineticLambdaComponents`, then
/// `reset_enerdata`: the terms after each, and `getTerms` after the first two, as text.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if the lists do not have the right length or GROMACS throws.
pub fn enerdata_sums(input: &EnerdataInput) -> GmxResult<String> {
    let n = input.all_lambda.first().map_or(0, Vec::len);
    if input.all_lambda.len() != 7
        || input.all_lambda.iter().any(|l| l.len() != n)
        || input.term.len() != 95
        || input.pairs.len() != 5 * input.num_groups * input.num_groups
        || input.nonlinear.len() != n + 1
    {
        return Err(api("lists of the wrong length"));
    }
    let all_lambda = input.all_lambda.concat();
    let separate = input.separate.map(c_int::from);
    let _guard = serial();
    text(|out, cap| {
        // SAFETY: the lists have the lengths checked above, `out` has `cap` bytes.
        unsafe {
            gmxo_enerdata_sums(
                input.num_groups as c_int,
                n as c_int,
                all_lambda.as_ptr(),
                separate.as_ptr(),
                input.lambda.as_ptr(),
                input.term.as_ptr(),
                input.pairs.as_ptr(),
                input.dvdl.as_ptr(),
                input.nonlinear.as_flattened().as_ptr(),
                out,
                cap,
            )
        }
    })
}

/// What `currentLambdas` takes from the input of a run.
#[derive(Debug, Clone, Default)]
#[allow(missing_docs)]
pub struct LambdaPath {
    pub delta_lambda: f64,
    /// The λ state at the start, or -1.
    pub init_fep_state: i32,
    /// λ at the start, or -1.
    pub init_lambda: f64,
    /// λ of the states for each of the 7 components.
    pub all_lambda: Vec<Vec<f64>>,
}

/// `currentLambdas`: λ of each component in a step, with `state` the current λ state or -1.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if the lists do not have the right length, there is no such
/// state, or GROMACS throws.
pub fn current_lambdas(step: i64, path: &LambdaPath, state: i32) -> GmxResult<[f32; 7]> {
    let n = path.all_lambda.first().map_or(0, Vec::len);
    let missing = |state: i32| usize::try_from(state).is_ok_and(|state| state >= n);
    if path.all_lambda.len() != 7
        || path.all_lambda.iter().any(|l| l.len() != n)
        || missing(state)
        || missing(path.init_fep_state)
    {
        return Err(api("lists of the wrong length"));
    }
    let all_lambda = path.all_lambda.concat();
    let mut out = [0.0; 7];
    let _guard = serial();
    // SAFETY: `all_lambda` has 7 times `n` values and `out` has 7.
    let status = unsafe {
        gmxo_current_lambdas(
            step,
            path.delta_lambda,
            path.init_fep_state,
            path.init_lambda,
            state,
            n as c_int,
            all_lambda.as_ptr(),
            out.as_mut_ptr(),
        )
    };
    if status == 0 { Ok(out) } else { Err(api("currentLambdas failed")) }
}
