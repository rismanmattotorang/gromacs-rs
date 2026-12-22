// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrapper over `shim/gmxo_constr.cpp`: the constraints of a whole system, compiled
//! without SIMD. Holds the process-wide oracle lock.

use std::ffi::{c_char, c_int};
use std::path::Path;

use gmx_core::{GmxResult, Matrix3, RVec};

use crate::oracle::{api, serial};
use crate::text::c_path;

/// Changes to the parameters of the run input file, with the numbers of the enumerations
/// upstream.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
#[allow(missing_docs)]
pub struct ConstrSettings {
    pub algorithm: c_int,
    pub integrator: c_int,
    pub pbc_type: c_int,
    pub lincs_iter: c_int,
    pub lincs_order: c_int,
    pub shake_sor: c_int,
    pub fep: c_int,
    /// Any number of warnings is allowed, and none is printed. Needed for SHAKE (F-75).
    pub no_warnings: c_int,
    pub shake_tol: f32,
    pub warn_angle: f32,
    pub fc_stepsize: f32,
    pub delta_t: f64,
    pub delta_lambda: f64,
}

/// Properties of the system that the run input file does not have.
#[derive(Debug, Clone, Default)]
pub struct ConstrSystem {
    /// Frozen dimensions of the freeze groups; none for no groups.
    pub freeze: Vec<[bool; 3]>,
    /// The group of each atom.
    pub freeze_group: Vec<u16>,
    /// For each type of interaction, the factor on the length of a constraint at λ = 1;
    /// zero makes it flexible.
    pub length_b: Vec<f32>,
    /// For each atom of a molecule, the factor on its mass at λ = 1, except in rigid water.
    pub mass_b: Vec<f32>,
    /// λ of the masses.
    pub lambda: f32,
}

/// One call, with its input before and its output after [`constraints`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConstrCall {
    /// A `ConstraintVariable`, or -1 for `do_constrain_first`.
    pub what: i32,
    /// Compute the deviation of the lengths.
    pub compute_rmsd: bool,
    /// The step relative to that of λ.
    pub delta_step: i32,
    /// Compute the virial.
    pub compute_virial: bool,
    /// Correct the velocities with the positions.
    pub with_v: bool,
    /// Scaling of the time step.
    pub step_scaling: f32,
    /// λ of bonded interactions.
    pub lambda: f32,
    /// Positions.
    pub x: Vec<RVec>,
    /// Positions after the update, or the derivative.
    pub prime: Vec<RVec>,
    /// Velocities.
    pub v: Vec<RVec>,
    /// dH/dλ, added to.
    pub dhdl: f32,
    /// The virial.
    pub virial: Matrix3,
    /// The deviation of the lengths.
    pub rmsd: f32,
    /// The constraints are fulfilled.
    pub ok: bool,
}

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gmxo_constraints(
        tpr: *const c_char,
        natoms: c_int,
        ntypes: c_int,
        settings: *const ConstrSettings,
        num_freeze: c_int,
        freeze: *const c_int,
        freeze_group: *const u16,
        length_b: *const f32,
        mass_b: *const f32,
        num_calls: c_int,
        calls: *const c_int,
        scaling: *const f32,
        lambda: *const f32,
        set_lambda: f32,
        x: *mut f32,
        p: *mut f32,
        v: *mut f32,
        vir: *mut f32,
        dhdl: *mut f32,
        rmsd: *mut f32,
        ok: *mut c_int,
    ) -> c_int;
}

/// Applies the calls one after the other to the system in a run input file with `natoms`
/// atoms and `ntypes` types of interactions. `false` if it has no constraints.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if arrays do not have the right length, the file has other numbers
/// of atoms or types, or GROMACS throws.
pub fn constraints(
    tpr: &Path,
    natoms: usize,
    ntypes: usize,
    settings: &ConstrSettings,
    system: &ConstrSystem,
    calls: &mut [ConstrCall],
) -> GmxResult<bool> {
    let groups = system.freeze.len();
    if settings.algorithm == 1 && settings.no_warnings == 0 {
        return Err(api("SHAKE can only be called without warnings"));
    }
    if settings.algorithm == 1 && calls.iter().any(|c| c.what > 1) {
        return Err(api("SHAKE constrains positions and velocities only"));
    }
    let short = |c: &ConstrCall| [&c.x, &c.prime, &c.v].iter().any(|a| a.len() != natoms);
    if system.length_b.len() != ntypes
        || system.mass_b.len() < natoms
        || (groups > 0 && system.freeze_group.len() != natoms)
        || system.freeze_group.iter().any(|&g| groups > 0 && usize::from(g) >= groups)
        || calls.iter().any(short)
    {
        return Err(api("arrays of the constraints have the wrong length"));
    }
    let freeze: Vec<c_int> = system.freeze.iter().flatten().map(|&f| c_int::from(f)).collect();
    let flags: Vec<c_int> = calls
        .iter()
        .flat_map(|c| {
            let [rmsd, virial, v] = [c.compute_rmsd, c.compute_virial, c.with_v].map(c_int::from);
            [c.what, rmsd, c.delta_step, virial, v]
        })
        .collect();
    let gather = |f: fn(&ConstrCall) -> &[RVec]| -> Vec<f32> {
        calls.iter().flat_map(f).flatten().copied().collect()
    };
    let (mut x, mut p, mut v) = (gather(|c| &c.x), gather(|c| &c.prime), gather(|c| &c.v));
    let scaling: Vec<f32> = calls.iter().map(|c| c.step_scaling).collect();
    let lambda: Vec<f32> = calls.iter().map(|c| c.lambda).collect();
    let mut dhdl: Vec<f32> = calls.iter().map(|c| c.dhdl).collect();
    let mut virial = vec![0.0_f32; 9 * calls.len()];
    let mut rmsd = vec![0.0_f32; calls.len()];
    let mut ok = vec![1; calls.len()];
    let tpr = c_path(tpr)?;
    let _guard = serial();
    // SAFETY: the path is NUL-terminated and every array has the length that the shim
    // expects for `natoms`, `ntypes` and the numbers of groups and calls (checked above);
    // the shim compares `natoms` and `ntypes` with the file before it uses them.
    let result = unsafe {
        gmxo_constraints(
            tpr.as_ptr(),
            natoms as c_int,
            ntypes as c_int,
            settings,
            groups as c_int,
            freeze.as_ptr(),
            system.freeze_group.as_ptr(),
            system.length_b.as_ptr(),
            system.mass_b.as_ptr(),
            calls.len() as c_int,
            flags.as_ptr(),
            scaling.as_ptr(),
            lambda.as_ptr(),
            system.lambda,
            x.as_mut_ptr(),
            p.as_mut_ptr(),
            v.as_mut_ptr(),
            virial.as_mut_ptr(),
            dhdl.as_mut_ptr(),
            rmsd.as_mut_ptr(),
            ok.as_mut_ptr(),
        )
    };
    if result < 0 {
        return Err(api("GROMACS failed in the constraints"));
    }
    for (i, c) in calls.iter_mut().enumerate() {
        let part = |a: &[f32]| a.as_chunks().0[i * natoms..(i + 1) * natoms].to_vec();
        (c.x, c.prime, c.v) = (part(&x), part(&p), part(&v));
        for (d, row) in c.virial.iter_mut().enumerate() {
            row.copy_from_slice(&virial[9 * i + 3 * d..][..3]);
        }
        (c.dhdl, c.rmsd, c.ok) = (dhdl[i], rmsd[i], ok[i] != 0);
    }
    Ok(result == 1)
}
