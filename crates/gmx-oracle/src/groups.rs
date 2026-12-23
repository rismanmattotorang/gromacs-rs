// SPDX-License-Identifier: LGPL-2.1-or-later
//! Wrapper over the update groups of the pinned GROMACS (`shim/gmxo_groups.cpp`).

use core::ffi::{c_char, c_int};
use std::path::Path;

use gmx_core::GmxResult;

use crate::oracle::{api, serial};
use crate::text::c_path;

unsafe extern "C" {
    fn gmxo_update_groups(
        tpr: *const c_char,
        max_types: c_int,
        counts: *mut c_int,
        max_groups: c_int,
        sizes: *mut c_int,
        num_temperatures: c_int,
        temperatures: *const f32,
        radii: *mut f32,
        constraints_or_vsites: *mut c_int,
        max_reference: *mut f32,
        reason_size: c_int,
        reason: *mut c_char,
    ) -> c_int;
    fn gmxo_constraint_range(tpr: *const c_char, range: *mut f32) -> c_int;
    fn gmxo_bonded_distances(
        tpr: *const c_char,
        check_all: c_int,
        two_body: *mut f32,
        multi_body: *mut f32,
        text_size: c_int,
        text: *mut c_char,
    ) -> c_int;
    fn gmxo_min_cell_displacement(
        tpr: *const c_char,
        use_groups: c_int,
        chance: f32,
        per_atom: c_int,
        cell: *mut f32,
    ) -> c_int;
}

/// What upstream makes of the system of a run input file.
#[derive(Debug, Clone, PartialEq)]
pub struct UpdateGroups {
    /// For each molecule type the numbers of atoms of its groups, or why there are none.
    pub groups: Result<Vec<Vec<usize>>, String>,
    /// The largest radius of a group for each temperature; empty without groups.
    pub radii: Vec<f32>,
    /// `systemHasConstraintsOrVsites`
    pub constraints_or_vsites: bool,
    /// `maxReferenceTemperature` of the run parameters.
    pub max_reference_temperature: f32,
}

/// The update groups of the system of a run input file, and their largest radius at the
/// given temperatures (`makeUpdateGroupingsPerMoleculeType`, `computeMaxUpdateGroupRadius`).
///
/// # Errors
/// [`gmx_core::GmxError::Api`] if GROMACS throws or the system has more than 4096 molecule
/// types or a million groups in them.
pub fn update_groups(tpr: &Path, temperatures: &[f32]) -> GmxResult<UpdateGroups> {
    let tpr = c_path(tpr)?;
    let _guard = serial();
    let (mut counts, mut sizes) = (vec![0 as c_int; 4096], vec![0 as c_int; 1 << 20]);
    let mut radii = vec![0.0_f32; temperatures.len()];
    let mut reason = vec![0_u8; 256];
    let (mut any, mut reference) = (0 as c_int, 0.0_f32);
    // SAFETY: the path is NUL-terminated and every array has the length that is passed.
    let n = unsafe {
        gmxo_update_groups(
            tpr.as_ptr(),
            counts.len() as c_int,
            counts.as_mut_ptr(),
            sizes.len() as c_int,
            sizes.as_mut_ptr(),
            temperatures.len() as c_int,
            temperatures.as_ptr(),
            radii.as_mut_ptr(),
            &raw mut any,
            &raw mut reference,
            reason.len() as c_int,
            reason.as_mut_ptr().cast(),
        )
    };
    let groups = match n {
        0 => {
            let end = reason.iter().position(|&c| c == 0).unwrap_or(reason.len());
            radii.clear();
            Err(String::from_utf8_lossy(&reason[..end]).into_owned())
        }
        n if n > 0 => {
            let mut rest = &sizes[..];
            let mut all = Vec::new();
            for &count in &counts[..n as usize] {
                let (these, more) = rest.split_at(count as usize);
                all.push(these.iter().map(|&s| s as usize).collect());
                rest = more;
            }
            Ok(all)
        }
        _ => return Err(api("GROMACS failed to make update groups")),
    };
    Ok(UpdateGroups {
        groups,
        radii,
        constraints_or_vsites: any != 0,
        max_reference_temperature: reference,
    })
}

/// The smallest cell of a domain decomposition for the displacement of the atoms of a run
/// input file, or of its update groups with `use_groups`
/// (`minCellSizeForAtomDisplacement`). `None` if groups are asked for and the system cannot
/// have them.
///
/// # Errors
/// The file cannot be read, or upstream fails.
pub fn min_cell_for_displacement(
    tpr: &Path,
    use_groups: bool,
    chance: f32,
    per_atom: bool,
) -> GmxResult<Option<f32>> {
    let tpr = c_path(tpr)?;
    let _guard = serial();
    let mut cell = 0.0_f32;
    // SAFETY: the path is NUL-terminated and `cell` is one number.
    let status = unsafe {
        gmxo_min_cell_displacement(
            tpr.as_ptr(),
            c_int::from(use_groups),
            chance,
            c_int::from(per_atom),
            &raw mut cell,
        )
    };
    match status {
        0 => Ok(Some(cell)),
        1 => Ok(None),
        _ => Err(api("GROMACS failed to find the smallest cell")),
    }
}

/// The range of the constraints of a run input file for P-LINCS (`constr_r_max`).
///
/// # Errors
/// The file cannot be read, or upstream fails.
pub fn constraint_range(tpr: &Path) -> GmxResult<f32> {
    let tpr = c_path(tpr)?;
    let _guard = serial();
    let mut range = 0.0_f32;
    // SAFETY: the path is NUL-terminated and `range` is one number.
    let status = unsafe { gmxo_constraint_range(tpr.as_ptr(), &raw mut range) };
    if status == 0 {
        Ok(range)
    } else {
        Err(api("GROMACS failed to find the range of constraints"))
    }
}

/// The longest distances in bonded interactions of two and of more atoms for the positions
/// of a run input file, and what the log says about them (`dd_bonded_cg_distance`); `None`
/// where upstream ends with an error.
///
/// # Errors
/// The path is not one for C.
pub fn bonded_distances(tpr: &Path, check_all: bool) -> GmxResult<Option<(f32, f32, String)>> {
    let tpr = c_path(tpr)?;
    let _guard = serial();
    let (mut two, mut multi) = (0.0_f32, 0.0_f32);
    let mut text = vec![0_u8; 1024];
    // SAFETY: the path is NUL-terminated, the results are one number each, and the text has
    // the length that is passed.
    let status = unsafe {
        gmxo_bonded_distances(
            tpr.as_ptr(),
            c_int::from(check_all),
            &raw mut two,
            &raw mut multi,
            text.len() as c_int,
            text.as_mut_ptr().cast(),
        )
    };
    let end = text.iter().position(|&c| c == 0).unwrap_or(text.len());
    let text = String::from_utf8_lossy(&text[..end]).into_owned();
    Ok((status == 0).then_some((two, multi, text)))
}
