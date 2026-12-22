// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_nonbonded.cpp`: non-bonded constants, parameters and
//! Ewald correction tables. Every wrapper holds the process-wide oracle lock.

use std::ffi::c_int;

use gmx_core::GmxResult;

use crate::oracle::{api, serial};

mod sys {
    use std::ffi::c_int;
    unsafe extern "C" {
        pub(super) fn gmxo_erf(complementary: c_int, x: *const f64, y: *mut f64, n: c_int);
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_interaction_constants(
            types4: *const c_int,
            in9: *const f32,
            fep: c_int,
            out18: *mut f32,
            table_q: *mut f32,
            table_lj: *mut f32,
            cap: c_int,
            scale2: *mut f32,
            num_points2: *mut c_int,
        ) -> c_int;
        pub(super) fn gmxo_ewald_table(
            dispersion: c_int,
            n: c_int,
            scale: f64,
            beta: f32,
            out: *mut f32,
        ) -> c_int;
        pub(super) fn gmxo_nonbonded_parameters(
            rule: c_int,
            num_types: c_int,
            filler: c_int,
            iparam_cells: *const u32,
            out: *mut f32,
        ) -> c_int;
    }
}

fn int(v: usize) -> GmxResult<c_int> {
    c_int::try_from(v).map_err(|_| api("too many entries"))
}

/// `std::erf`, or `std::erfc` when `complementary`, of the C library GROMACS uses.
///
/// # Errors
/// `Api` for more than `i32::MAX` values.
pub fn erf(complementary: bool, x: &[f64]) -> GmxResult<Vec<f64>> {
    let _serial = serial();
    let mut y = vec![0.0; x.len()];
    // SAFETY: both buffers hold the number of values passed.
    unsafe {
        sys::gmxo_erf(c_int::from(complementary), x.as_ptr(), y.as_mut_ptr(), int(x.len())?);
    }
    Ok(y)
}

/// An `EwaldCorrectionTables`.
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct Table {
    pub scale: f32,
    pub f: Vec<f32>,
    pub v: Vec<f32>,
    pub fdv0: Vec<f32>,
}

impl Table {
    fn split(scale: f32, mut data: Vec<f32>, n: usize) -> Self {
        data.truncate(6 * n);
        let fdv0 = data.split_off(2 * n);
        let v = data.split_off(n);
        Self { scale, f: data, v, fdv0 }
    }
}

/// Output of [`interaction_constants`].
#[derive(Debug, Clone, PartialEq)]
pub struct Constants {
    /// Van der Waals: cut-off; c2, c3, cpot of the dispersion and of the repulsion shift;
    /// c3, c4, c5 of the switch; Ewald coefficient and shift. Coulomb: cut-off, epsfac,
    /// `k_rf`, `c_rf`, Ewald coefficient and shift.
    pub values: [f32; 18],
    /// Coulomb table, empty without Ewald summation.
    pub coulomb: Table,
    /// Dispersion table, empty without Lennard-Jones PME.
    pub vdw: Table,
}

/// `init_interaction_const` and `init_interaction_const_tables`.
///
/// `types`: coulombtype, `coulomb_modifier`, vdwtype, `vdw_modifier` as in a run input
/// file. `reals`: rcoulomb, `epsilon_r`, `epsilon_rf`, `ewald_rtol`, rvdw, `rvdw_switch`,
/// `ewald_rtol_lj`, rlist, tabext.
///
/// # Errors
/// `Api` for input on which GROMACS exits or does not return, or when it threw.
pub fn interaction_constants(types: [i32; 4], reals: [f32; 9], fep: bool) -> GmxResult<Constants> {
    let _serial = serial();
    let [rc, _, _, rtol, rvdw, _, rtol_lj, ..] = reals;
    let sane = |r: f32| (1e-3..1e3).contains(&r);
    let modifier_ok = |m: i32| (1..=5).contains(&m);
    if !modifier_ok(types[1])
        || !modifier_ok(types[3])
        || ![0, 1, 3, 4, 5, 16].contains(&types[0])
        || ![0, 5].contains(&types[2])
        || ((3..=5).contains(&types[0]) && !(rtol > 1e-12 && rtol < 1.0))
        || (types[2] == 5 && !(sane(rvdw) && rtol_lj > 1e-12))
        // With tables, their length is the Coulomb cut-off whatever the method is.
        || (((3..=5).contains(&types[0]) || types[2] == 5) && !sane(rc))
    {
        return Err(api("unsupported interaction parameters"));
    }
    let cap = 6 * 200_000;
    let mut values = [0.0f32; 18];
    let (mut q, mut lj) = (vec![0.0f32; cap], vec![0.0f32; cap]);
    let (mut scale, mut n) = ([0.0f32; 2], [0; 2]);
    // SAFETY: the arrays have the lengths the shim documents; the tables hold `cap` values
    // and the shim writes nothing to one that is too small.
    let rc = unsafe {
        sys::gmxo_interaction_constants(
            types.as_ptr(),
            reals.as_ptr(),
            c_int::from(fep),
            values.as_mut_ptr(),
            q.as_mut_ptr(),
            lj.as_mut_ptr(),
            int(cap)?,
            scale.as_mut_ptr(),
            n.as_mut_ptr(),
        )
    };
    let n = n.map(|n| usize::try_from(n).unwrap_or(usize::MAX));
    if rc != 0 || n.iter().any(|&n| n > cap / 6) {
        return Err(api("init_interaction_const failed in GROMACS"));
    }
    Ok(Constants {
        values,
        coulomb: Table::split(scale[0], q, n[0]),
        vdw: Table::split(scale[1], lj, n[1]),
    })
}

/// `generateEwaldCorrectionTables` for Coulomb or for the dispersion.
///
/// # Errors
/// `Api` for fewer than two points or when GROMACS threw.
pub fn ewald_table(dispersion: bool, n: usize, scale: f64, beta: f32) -> GmxResult<Table> {
    let _serial = serial();
    if n < 2 {
        return Err(api("a table needs two points"));
    }
    let mut out = vec![0.0f32; 6 * n];
    // SAFETY: `out` holds the 6 n values the shim writes.
    let rc = unsafe {
        sys::gmxo_ewald_table(c_int::from(dispersion), int(n)?, scale, beta, out.as_mut_ptr())
    };
    if rc != 0 {
        return Err(api("generateEwaldCorrectionTables failed in GROMACS"));
    }
    Ok(Table::split(scale as f32, out, n))
}

/// `makeNonBondedParameterLists` (`rule` `None`), or `makeLJPmeC6GridCorrectionParameters`
/// with the geometric (`Some(false)`) or Lorentz-Berthelot (`Some(true)`) rule.
///
/// # Errors
/// `Api` when `iparam_cells` does not hold `num_types` squared entries.
pub fn nonbonded_parameters(
    rule: Option<bool>,
    num_types: usize,
    filler: bool,
    iparam_cells: &[[u32; 12]],
) -> GmxResult<Vec<f32>> {
    let _serial = serial();
    if iparam_cells.len() != num_types * num_types {
        return Err(api("inconsistent array lengths"));
    }
    let n = num_types + usize::from(filler);
    let mut out = vec![0.0f32; 2 * n * n];
    // SAFETY: the input was checked to hold num_types^2 entries; `out` has the size of the
    // matrix GROMACS makes.
    let rc = unsafe {
        sys::gmxo_nonbonded_parameters(
            rule.map_or(-1, c_int::from),
            int(num_types)?,
            c_int::from(filler),
            iparam_cells.as_ptr().cast(),
            out.as_mut_ptr(),
        )
    };
    if rc == 0 { Ok(out) } else { Err(api("the parameter matrix failed in GROMACS")) }
}
