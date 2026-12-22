// SPDX-License-Identifier: LGPL-2.1-or-later
//! Wrapper over `do_walls` of the pinned GROMACS (`shim/gmxo_walls.cpp`).

use core::ffi::c_int;

use gmx_core::{GmxResult, Matrix3, RVec};

use crate::oracle::{api, serial};

/// The settings.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct WallSettings {
    /// `WallType`
    pub wall_type: c_int,
    /// Number of walls, 1 or 2.
    pub num_walls: c_int,
    /// Number of energy groups with those of the walls.
    pub num_groups: c_int,
    /// Number of types of atoms.
    pub num_types: c_int,
    /// Number of atoms.
    pub num_atoms: c_int,
    /// Number of perturbed atoms.
    pub num_perturbed: c_int,
    /// Type of the atoms of each wall.
    pub atom_type: [c_int; 2],
    /// Density of each wall.
    pub density: [f32; 2],
    /// `wall_r_linpot`
    pub linear_below: f32,
    /// λ of the Lennard-Jones interactions.
    pub lambda: f32,
    /// Position of the second wall.
    pub box_height: f32,
}

/// The results.
#[derive(Debug, Clone, Default)]
pub struct WallResult {
    /// Lennard-Jones energies of all pairs of groups.
    pub energies: Vec<f32>,
    /// The forces.
    pub f: Vec<RVec>,
    /// The virial.
    pub virial: Matrix3,
    /// dV/dλ
    pub dvdl: f32,
}

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gmxo_do_walls(
        settings: *const WallSettings,
        nbfp: *const f32,
        table_points: *const c_int,
        table_scales: *const f32,
        table_data: *const f32,
        x: *const f32,
        type_a: *const c_int,
        type_b: *const c_int,
        group: *const u16,
        energies: *mut f32,
        f: *mut f32,
        virial: *mut f32,
        dvdl: *mut f32,
    ) -> c_int;
}

/// Computes the interactions with walls; `None` for a fatal error. `tables` has the scale and
/// eight numbers per point for each wall and energy group of atoms.
///
/// # Safety
/// The caller makes sure that types and groups of atoms and walls are in range, and that no
/// distance is NaN.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws or the lengths do not fit.
pub unsafe fn do_walls(
    settings: &WallSettings,
    nbfp: &[f32],
    tables: &[(f32, &[f32])],
    x: &[RVec],
    types: [&[c_int]; 2],
    group: &[u16],
) -> GmxResult<Option<WallResult>> {
    let s = settings;
    let n = x.len();
    let num_types = s.num_types as usize;
    let wanted = if s.wall_type == 2 { s.num_walls * (s.num_groups - s.num_walls) } else { 0 };
    let fits = s.num_atoms as usize == n
        && types.iter().all(|t| t.len() == n)
        && group.len() == n
        && nbfp.len() == 2 * num_types * num_types
        && tables.len() == wanted as usize;
    if !fits {
        return Err(api("walls: the lengths do not fit"));
    }
    let points: Vec<c_int> = tables.iter().map(|t| (t.1.len() / 8) as c_int).collect();
    let scales: Vec<f32> = tables.iter().map(|t| t.0).collect();
    let data: Vec<f32> = tables.iter().flat_map(|t| t.1).copied().collect();
    let mut out = WallResult {
        energies: vec![0.0; (s.num_groups * s.num_groups) as usize],
        f: vec![[0.0; 3]; n],
        ..WallResult::default()
    };
    let _guard = serial();
    // SAFETY: the lengths were checked above, `WallSettings` has the layout of `gmxo_walls`, and
    // the caller vouches for the indices.
    let result = unsafe {
        gmxo_do_walls(
            s,
            nbfp.as_ptr(),
            points.as_ptr(),
            scales.as_ptr(),
            data.as_ptr(),
            x.as_ptr().cast(),
            types[0].as_ptr(),
            types[1].as_ptr(),
            group.as_ptr(),
            out.energies.as_mut_ptr(),
            out.f.as_mut_ptr().cast(),
            out.virial.as_mut_ptr().cast(),
            &mut out.dvdl,
        )
    };
    match result {
        0 => Ok(Some(out)),
        1 => Ok(None),
        _ => Err(api("GROMACS failed to compute walls")),
    }
}
