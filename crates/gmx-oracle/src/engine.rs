// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_engine.cpp`: force and engine code (Phase 3 units). One
//! call processes a whole batch; every wrapper checks the inputs on which GROMACS would
//! exit or read out of bounds and holds the process-wide oracle lock.

use std::ffi::c_int;

use gmx_core::pbc::{NUM_SHIFT_VECTORS, PbcType};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

use crate::oracle::{BondedOut, api, serial, set_pbc};

mod sys {
    use std::ffi::c_int;
    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_bonded_tables(
            ftype: c_int,
            nbonds: c_int,
            iatoms: *const c_int,
            iparam_cells: *const u32,
            ntypes: c_int,
            ntab: c_int,
            n: c_int,
            scale: f32,
            table_data: *const f32,
            x: *const f32,
            f: *mut f32,
            natoms: c_int,
            fshift: *mut f32,
            pbc_type: c_int,
            box9: *const f32,
            lambda: f32,
            dvdl: *mut f32,
            flavor: c_int,
            energy: *mut f32,
        ) -> c_int;
        pub(super) fn gmxo_pair_table(
            range: f32,
            out: *mut f32,
            cap: c_int,
            scale: *mut f32,
            interaction_range: *mut f32,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_pairs(
            ftype: c_int,
            nbonds: c_int,
            iatoms: *const c_int,
            iparam_cells: *const u32,
            ntypes: c_int,
            range: f32,
            epsfac: f32,
            fudge_qq: f32,
            charge_a: *const f32,
            charge_b: *const f32,
            perturbed: *const u8,
            cener: *const u16,
            ngroups: c_int,
            fep: c_int,
            gapsys: c_int,
            lambda_power: c_int,
            sc9: *const f32,
            lambda2: *const f32,
            list_perturbed: c_int,
            x: *const f32,
            f: *mut f32,
            natoms: c_int,
            fshift: *mut f32,
            pbc_type: c_int,
            box9: *const f32,
            mode: c_int,
            energies: *mut f32,
            dvdl2: *mut f32,
        ) -> c_int;
    }
}

fn int(v: usize) -> GmxResult<c_int> {
    c_int::try_from(v).map_err(|_| api("too many entries"))
}

fn check_list(iatoms: &[i32], stride: usize, ntypes: usize, natoms: usize) -> GmxResult<()> {
    if !iatoms.len().is_multiple_of(stride) {
        return Err(api("list length is not a multiple of the stride"));
    }
    for e in iatoms.chunks_exact(stride) {
        if e[0] < 0 || e[0] as usize >= ntypes {
            return Err(api("interaction type out of range"));
        }
        if e[1..].iter().any(|&a| a < 0 || a as usize >= natoms) {
            return Err(api("atom index out of range"));
        }
    }
    Ok(())
}

/// The numeric `PbcType` (−1: null `t_pbc`) and the box, after the checks of `set_pbc`.
fn pbc_args(pbc: Option<(PbcType, &Matrix3)>) -> GmxResult<(c_int, Matrix3)> {
    match pbc {
        Some((t, b)) => {
            set_pbc(t, None, false, b)?;
            Ok((t as c_int, *b))
        }
        None => Ok((-1, [[0.0; 3]; 3])),
    }
}

/// Tables of [`bonded_tables`]: CMAP grids (`n × n` points) or bonded spline tables
/// (`n + 1` points), four numbers per point, one after the other.
#[derive(Debug, Clone, Copy)]
pub struct Tables<'a> {
    /// Number of grids or tables.
    pub count: usize,
    /// Grid extent, or number of table intervals.
    pub n: usize,
    /// Points per unit length or radian; unused for CMAP.
    pub scale: f32,
    /// The numbers.
    pub data: &'a [f32],
}

/// `cmap_dihs` (function 27) or `calculateSimpleBond` for tabulated bonds (7, 8), angles
/// (18) and dihedrals (26).
///
/// # Safety
/// The caller guarantees that no angle is undefined and that every coordinate falls inside
/// its table or grid: GROMACS exits or reads out of bounds otherwise.
///
/// # Errors
/// [`GmxError::Api`] for inconsistent arrays; [`GmxError::InvalidInput`] when a shift force
/// landed outside the shift vectors.
#[allow(clippy::too_many_arguments)]
pub unsafe fn bonded_tables(
    ftype: i32,
    iatoms: &[i32],
    iparam_cells: &[[u32; 12]],
    tables: Tables,
    x: &[RVec],
    f0: &[RVec],
    pbc: Option<(PbcType, &Matrix3)>,
    lambda: f32,
    dvdl0: f32,
    flavor: i32,
) -> GmxResult<BondedOut> {
    let _serial = serial();
    let (nral, per_table) = match ftype {
        7 | 8 => (2, 4 * (tables.n + 1)),
        18 => (3, 4 * (tables.n + 1)),
        26 => (4, 4 * (tables.n + 1)),
        27 => (5, 4 * tables.n * tables.n),
        _ => return Err(api("not a tabulated function type")),
    };
    check_list(iatoms, nral + 1, iparam_cells.len(), x.len())?;
    if tables.data.len() != tables.count * per_table || x.len() != f0.len() || tables.n == 0 {
        return Err(api("inconsistent array lengths"));
    }
    if iparam_cells.iter().any(|c| c[0] as usize >= tables.count)
        || (ftype == 27 && iparam_cells.iter().any(|c| c[1] as usize >= tables.count))
        || !(1..=3).contains(&flavor)
    {
        return Err(api("table number or flavour out of range"));
    }
    let (pbc_type, b) = pbc_args(pbc)?;
    let mut f = f0.to_vec();
    let mut fshift = vec![[0.0f32; 3]; NUM_SHIFT_VECTORS];
    let mut dvdl = dvdl0;
    let mut energy = 0.0f32;
    // SAFETY: every pointer refers to a live buffer of the length passed with it; types,
    // atoms and table numbers were checked above; the caller guarantees that every table
    // look-up is inside its table.
    let rc = unsafe {
        sys::gmxo_bonded_tables(
            ftype,
            int(iatoms.len())?,
            iatoms.as_ptr(),
            iparam_cells.as_ptr().cast(),
            int(iparam_cells.len())?,
            int(tables.count)?,
            int(tables.n)?,
            tables.scale,
            tables.data.as_ptr(),
            x.as_ptr().cast(),
            f.as_mut_ptr().cast(),
            int(x.len())?,
            fshift.as_mut_ptr().cast(),
            pbc_type,
            b.as_ptr().cast(),
            lambda,
            &raw mut dvdl,
            flavor,
            &raw mut energy,
        )
    };
    match rc {
        0 => Ok(BondedOut { energy, dvdl, f, fshift }),
        -4 => Err(GmxError::InvalidInput("shift force written outside the shift vectors".into())),
        _ => Err(api("the bonded kernel failed in GROMACS")),
    }
}

/// The 1-4 pair table of `make_tables` for LJ and Coulomb: (scale, interaction range,
/// data as allocated, which is longer than the table).
///
/// # Errors
/// [`GmxError::Api`] for a range outside 0.1 to 20 nm or when GROMACS threw.
pub fn pair_table(range: f32) -> GmxResult<(f32, f32, Vec<f32>)> {
    let _serial = serial();
    if !(0.1..=20.0).contains(&range) {
        return Err(api("table range"));
    }
    let mut out = vec![0.0f32; 12 * 4 * 10_002];
    let (mut scale, mut ir) = (0.0f32, 0.0f32);
    // SAFETY: `out` has the capacity passed; the shim writes nothing when it is too small.
    let n = unsafe {
        sys::gmxo_pair_table(range, out.as_mut_ptr(), int(out.len())?, &raw mut scale, &raw mut ir)
    };
    match usize::try_from(n) {
        Ok(n) if n <= out.len() => {
            out.truncate(n);
            Ok((scale, ir, out))
        }
        _ => Err(api("make_tables failed in GROMACS")),
    }
}

/// Input of [`pairs`].
#[derive(Debug, Clone)]
#[allow(missing_docs)]
pub struct PairsIn<'a> {
    pub ftype: i32,
    pub iatoms: &'a [i32],
    pub iparam_cells: &'a [[u32; 12]],
    pub table_range: f32,
    pub epsfac: f32,
    pub fudge_qq: f32,
    pub charge_a: &'a [f32],
    pub charge_b: &'a [f32],
    pub perturbed: Option<&'a [bool]>,
    pub energy_group: &'a [u16],
    pub num_energy_groups: usize,
    pub fep: bool,
    pub gapsys: bool,
    pub lambda_power: i32,
    /// alphaVdw, alphaCoulomb, sigma6WithInvalidSigma, sigma6Minimum,
    /// gapsysScaleLinpointVdW, gapsysScaleLinpointCoul, gapsysSigma6VdW, Coulomb cut-off.
    pub soft_core: [f32; 8],
    /// λ of the Coulomb and Van der Waals components.
    pub lambda: [f32; 2],
    pub list_perturbed: bool,
    pub x: &'a [RVec],
    pub f0: &'a [RVec],
    pub pbc: Option<(PbcType, &'a Matrix3)>,
    /// 0 forces, 2 virial and energy, 3 energy.
    pub mode: i32,
}

/// Output of [`pairs`].
#[derive(Debug, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct PairsOut {
    pub coulomb: Vec<f32>,
    pub vdw: Vec<f32>,
    pub dvdl: [f32; 2],
    pub f: Vec<RVec>,
    pub fshift: Vec<RVec>,
}

/// `do_pairs` for one list.
///
/// # Safety
/// The caller guarantees non-zero distances and that every soft-core distance stays inside
/// the table: GROMACS reads outside the table otherwise.
///
/// # Errors
/// [`GmxError::Api`] for inconsistent arrays; [`GmxError::InvalidInput`] when a shift force
/// landed outside the shift vectors.
pub unsafe fn pairs(p: &PairsIn) -> GmxResult<PairsOut> {
    let _serial = serial();
    if !(33..=36).contains(&p.ftype) || p.ftype == 34 {
        return Err(api("not a pair interaction"));
    }
    check_list(p.iatoms, 3, p.iparam_cells.len(), p.x.len())?;
    let n = p.x.len();
    if [p.charge_a.len(), p.charge_b.len(), p.energy_group.len(), p.f0.len()] != [n; 4]
        || p.perturbed.is_some_and(|v| v.len() != n)
        || p.energy_group.iter().any(|&g| usize::from(g) >= p.num_energy_groups)
        || !(0.1..=20.0).contains(&p.table_range)
        || ![0, 2, 3].contains(&p.mode)
    {
        return Err(api("inconsistent pair input"));
    }
    let (pbc_type, b) = pbc_args(p.pbc)?;
    let ng2 = p.num_energy_groups * p.num_energy_groups;
    let mut energies = vec![0.0f32; 2 * ng2];
    let mut dvdl = [0.0f32; 2];
    let mut f = p.f0.to_vec();
    let mut fshift = vec![[0.0f32; 3]; NUM_SHIFT_VECTORS];
    let perturbed: Option<Vec<u8>> = p.perturbed.map(|v| v.iter().map(|&b| u8::from(b)).collect());
    let perturbed_ptr = perturbed.as_ref().map_or(std::ptr::null(), Vec::as_ptr);
    // SAFETY: every pointer refers to a live buffer of the length passed with it (all per
    // atom arrays were checked to have `n` entries); indices were checked; the caller
    // guarantees that table look-ups stay inside the table.
    let rc = unsafe {
        sys::gmxo_pairs(
            p.ftype,
            int(p.iatoms.len())?,
            p.iatoms.as_ptr(),
            p.iparam_cells.as_ptr().cast(),
            int(p.iparam_cells.len())?,
            p.table_range,
            p.epsfac,
            p.fudge_qq,
            p.charge_a.as_ptr(),
            p.charge_b.as_ptr(),
            perturbed_ptr,
            p.energy_group.as_ptr(),
            int(p.num_energy_groups)?,
            c_int::from(p.fep),
            c_int::from(p.gapsys),
            p.lambda_power,
            p.soft_core.as_ptr(),
            p.lambda.as_ptr(),
            c_int::from(p.list_perturbed),
            p.x.as_ptr().cast(),
            f.as_mut_ptr().cast(),
            int(n)?,
            fshift.as_mut_ptr().cast(),
            pbc_type,
            b.as_ptr().cast(),
            p.mode,
            energies.as_mut_ptr(),
            dvdl.as_mut_ptr(),
        )
    };
    match rc {
        0 => {
            let vdw = energies.split_off(ng2);
            Ok(PairsOut { coulomb: energies, vdw, dvdl, f, fshift })
        }
        -4 => Err(GmxError::InvalidInput("shift force written outside the shift vectors".into())),
        _ => Err(api("do_pairs failed in GROMACS")),
    }
}
