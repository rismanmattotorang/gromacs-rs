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
        pub(super) fn gmxo_dispersion_correction(
            path: *const std::ffi::c_char,
            in6: *const c_int,
            cutoffs3: *const f32,
            box9: *const f32,
            lambda: f32,
            out4: *mut f32,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_nb_free_energy_kernel(
            types4: *const c_int,
            in9: *const f32,
            sc9: *const f32,
            sizes6: *const c_int,
            work3: *const c_int,
            lambda2: *const f32,
            nbfp: *const f32,
            nbfp_grid: *const f32,
            x: *const f32,
            q_a: *const f32,
            q_b: *const f32,
            type_a: *const c_int,
            type_b: *const c_int,
            i_list: *const c_int,
            j_list: *const c_int,
            shift_vec: *const f32,
            f: *mut f32,
            fshift: *mut f32,
            energies: *mut f32,
            dvdl2: *mut f32,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_nbnxm_kernel_ref(
            types4: *const c_int,
            in9: *const f32,
            sizes7: *const c_int,
            energy: c_int,
            nbfp: *const f32,
            x: *const f32,
            q: *const f32,
            type_: *const c_int,
            group: *const c_int,
            ci: *const c_int,
            cj: *const u32,
            shift_vec: *const f32,
            f: *mut f32,
            fshift: *mut f32,
            comb: *mut f32,
            energies: *mut f32,
            kernel2: *mut c_int,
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

pub(crate) fn check_parameters(types: [i32; 4], reals: [f32; 9]) -> GmxResult<()> {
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
    Ok(())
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
    check_parameters(types, reals)?;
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

/// Input of [`kernel_ref`].
#[derive(Debug, Clone, Copy)]
pub struct KernelIn<'a> {
    /// As for [`interaction_constants`].
    pub types: [i32; 4],
    /// As for [`interaction_constants`].
    pub reals: [f32; 9],
    /// Atoms per cluster, 1 or 4.
    pub cluster_size: usize,
    /// Lorentz-Berthelot instead of the geometric rule for the Lennard-Jones PME grid.
    pub lorentz_berthelot: bool,
    /// Number of atom types without the filler type, which the shim adds.
    pub num_types: usize,
    /// `6 C6`, `12 C12` for every pair of types.
    pub nbfp: &'a [f32],
    /// Positions, a whole number of clusters.
    pub x: &'a [[f32; 3]],
    /// Charges.
    pub charge: &'a [f32],
    /// Atom types; `num_types` is the filler.
    pub atom_type: &'a [i32],
    /// Energy groups.
    pub energy_group: &'a [i32],
    /// Number of energy groups.
    pub num_groups: usize,
    /// `nbnxm_ci_t`: cluster, shift with flags, start and end.
    pub ci: &'a [[i32; 4]],
    /// `nbnxm_cj_t`: cluster and interaction bits.
    pub cj: &'a [[u32; 2]],
    /// Shift vectors.
    pub shift_vectors: &'a [[f32; 3]; 45],
    /// Also compute energies.
    pub energy: bool,
}

/// Output of [`kernel_ref`].
#[derive(Debug, Clone, PartialEq)]
pub struct KernelOut {
    /// Forces.
    pub f: Vec<[f32; 3]>,
    /// Shift forces.
    pub fshift: Vec<[f32; 3]>,
    /// `nbfp_comb`, only filled with Lennard-Jones PME.
    pub comb: Vec<f32>,
    /// Coulomb energies per pair of groups.
    pub coulomb: Vec<f32>,
    /// Lennard-Jones energies per pair of groups.
    pub vdw: Vec<f32>,
    /// `CoulombKernelType` and the `vdwkt` constant of the kernel that ran.
    pub kernel: [i32; 2],
}

/// Runs one plain reference kernel, chosen as `nbnxm_kernel_cpu` chooses it.
///
/// # Errors
/// `Api` for sizes or indices that do not fit together, and when GROMACS threw.
pub fn kernel_ref(k: &KernelIn<'_>) -> GmxResult<KernelOut> {
    let _serial = serial();
    check_parameters(k.types, k.reals)?;
    let n = k.x.len();
    let below = |v: i32, max: usize| usize::try_from(v).is_ok_and(|v| v < max);
    let clusters = n / k.cluster_size.max(1);
    let ok = matches!(k.cluster_size, 1 | 4)
        && n.is_multiple_of(k.cluster_size)
        && n > 0
        && k.num_types > 0
        && k.nbfp.len() == 2 * k.num_types * k.num_types
        && k.charge.len() == n
        && k.atom_type.len() == n
        && k.energy_group.len() == n
        && (1..=64).contains(&k.num_groups)
        && k.atom_type.iter().all(|&t| below(t, k.num_types + 1))
        && k.energy_group.iter().all(|&g| below(g, k.num_groups))
        && k.cj.iter().all(|j| (j[0] as usize) < clusters)
        && k.ci.iter().all(|e| {
            below(e[0], clusters)
                && below(e[1] & 127, 45)
                && e[1] >= 0
                && below(e[2], k.cj.len())
                && below(e[3], k.cj.len() + 1)
        })
        && k.x.iter().flatten().all(|v| v.is_finite());
    // The kernels have no check for these cut-offs.
    let twin_ok =
        k.reals[0] == k.reals[4] || ((3..=5).contains(&k.types[0]) && k.reals[4] < k.reals[0]);
    if !ok || !twin_ok {
        return Err(api("inconsistent kernel input"));
    }
    let mut sizes = [0; 7];
    let given = [k.cluster_size, n, k.num_types, k.ci.len(), k.cj.len(), k.num_groups];
    for (to, from) in sizes.iter_mut().zip(given) {
        *to = int(from)?;
    }
    sizes[6] = c_int::from(k.lorentz_berthelot);
    let pairs = k.num_groups * k.num_groups;
    let mut out = KernelOut {
        f: vec![[0.0; 3]; n],
        fshift: vec![[0.0; 3]; 45],
        comb: vec![0.0; 2 * (k.num_types + 1)],
        coulomb: Vec::new(),
        vdw: Vec::new(),
        kernel: [0; 2],
    };
    let mut energies = vec![0.0f32; 2 * pairs];
    // SAFETY: all lengths and indices were checked above against what the shim and the
    // kernel read and write; the output buffers have the sizes the shim documents.
    let rc = unsafe {
        sys::gmxo_nbnxm_kernel_ref(
            k.types.as_ptr(),
            k.reals.as_ptr(),
            sizes.as_ptr(),
            c_int::from(k.energy),
            k.nbfp.as_ptr(),
            k.x.as_ptr().cast(),
            k.charge.as_ptr(),
            k.atom_type.as_ptr(),
            k.energy_group.as_ptr(),
            k.ci.as_ptr().cast(),
            k.cj.as_ptr().cast(),
            k.shift_vectors.as_ptr().cast(),
            out.f.as_mut_ptr().cast(),
            out.fshift.as_mut_ptr().cast(),
            out.comb.as_mut_ptr(),
            energies.as_mut_ptr(),
            out.kernel.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(api("the reference kernel failed in GROMACS"));
    }
    out.vdw = energies.split_off(pairs);
    out.coulomb = energies;
    Ok(out)
}

/// Input of [`perturbed_kernel`].
#[derive(Debug, Clone, Copy)]
pub struct PerturbedIn<'a> {
    /// As for [`interaction_constants`].
    pub types: [i32; 4],
    /// As for [`interaction_constants`].
    pub reals: [f32; 9],
    /// The members of `SoftCoreParameters` in their order.
    pub soft_core: [f32; 9],
    /// Number of atom types.
    pub num_types: usize,
    /// `6 C6`, `12 C12` for every pair of types.
    pub nbfp: &'a [f32],
    /// The same for the Lennard-Jones PME grid.
    pub nbfp_grid: &'a [f32],
    /// Positions.
    pub x: &'a [[f32; 3]],
    /// Charges in states A and B.
    pub charge: [&'a [f32]; 2],
    /// Atom types in states A and B.
    pub atom_type: [&'a [i32]; 2],
    /// Atom, shift, place of the energies and number of j-atoms.
    pub i: &'a [[i32; 4]],
    /// The j-atoms of all i-atoms one after the other, and whether the pair interacts.
    pub j: &'a [[i32; 2]],
    /// Shift vectors.
    pub shift_vectors: &'a [[f32; 3]; 45],
    /// Number of places for energies.
    pub num_energies: usize,
    /// λ for Coulomb and for Van der Waals.
    pub lambda: [f32; 2],
    /// Forces, shift forces, energies; `None` computes as for another λ, without forces.
    pub work: Option<[bool; 3]>,
    /// The SIMD kernel instead of the scalar one.
    pub simd: bool,
}

/// Output of [`perturbed_kernel`].
#[derive(Debug, Clone, PartialEq)]
pub struct PerturbedOut {
    /// Forces.
    pub f: Vec<[f32; 3]>,
    /// Shift forces.
    pub fshift: Vec<[f32; 3]>,
    /// Coulomb energies.
    pub coulomb: Vec<f32>,
    /// Lennard-Jones energies.
    pub vdw: Vec<f32>,
    /// dV/dλ, Coulomb and Van der Waals.
    pub dvdl: [f32; 2],
    /// GROMACS refused an excluded pair beyond the cut-off, after computing all of this.
    pub refused: bool,
}

/// `gmx_nb_free_energy_kernel`.
///
/// # Errors
/// `Api` for sizes or indices that do not fit together, and when GROMACS threw.
pub fn perturbed_kernel(k: &PerturbedIn<'_>) -> GmxResult<PerturbedOut> {
    let _serial = serial();
    check_parameters(k.types, k.reals)?;
    let n = k.x.len();
    let below = |v: i32, max: usize| usize::try_from(v).is_ok_and(|v| v < max);
    let matrix = 2 * k.num_types * k.num_types;
    let count =
        k.i.iter().try_fold(0_i32, |sum, e| if e[3] < 0 { None } else { sum.checked_add(e[3]) });
    let ok = n > 0
        && !k.i.is_empty()
        && k.nbfp.len() == matrix
        && k.nbfp_grid.len() == matrix
        && k.charge.iter().all(|q| q.len() == n)
        && k.atom_type.iter().all(|t| t.len() == n && t.iter().all(|&t| below(t, k.num_types)))
        && k.i.iter().all(|e| below(e[0], n) && below(e[1], 45) && below(e[2], k.num_energies))
        && k.j.iter().all(|j| below(j[0], n))
        && count.and_then(|c| usize::try_from(c).ok()) == Some(k.j.len())
        && matches!(k.soft_core[5], 0.0 | 1.0)
        // An assertion in GROMACS stops the process otherwise.
        && k.types[1] != 3
        && k.types[3] != 4
        && (k.types[2] != 5 || matches!(k.types[3], 1 | 2));
    if !ok {
        return Err(api("inconsistent kernel input"));
    }
    let sizes = [
        int(n)?,
        int(k.num_types)?,
        int(k.i.len())?,
        int(k.num_energies)?,
        c_int::from(k.simd),
        c_int::from(k.work.is_none()),
    ];
    let work = k.work.unwrap_or_default().map(c_int::from);
    let mut out = PerturbedOut {
        f: vec![[0.0; 3]; n],
        fshift: vec![[0.0; 3]; 45],
        coulomb: Vec::new(),
        vdw: Vec::new(),
        dvdl: [0.0; 2],
        refused: false,
    };
    let mut energies = vec![0.0f32; 2 * k.num_energies];
    // SAFETY: all lengths and indices were checked above against what the shim and the
    // kernel read and write; the output buffers have the sizes the shim documents.
    let rc = unsafe {
        sys::gmxo_nb_free_energy_kernel(
            k.types.as_ptr(),
            k.reals.as_ptr(),
            k.soft_core.as_ptr(),
            sizes.as_ptr(),
            work.as_ptr(),
            k.lambda.as_ptr(),
            k.nbfp.as_ptr(),
            k.nbfp_grid.as_ptr(),
            k.x.as_ptr().cast(),
            k.charge[0].as_ptr(),
            k.charge[1].as_ptr(),
            k.atom_type[0].as_ptr(),
            k.atom_type[1].as_ptr(),
            k.i.as_ptr().cast(),
            k.j.as_ptr().cast(),
            k.shift_vectors.as_ptr().cast(),
            out.f.as_mut_ptr().cast(),
            out.fshift.as_mut_ptr().cast(),
            energies.as_mut_ptr(),
            out.dvdl.as_mut_ptr(),
        )
    };
    if !(0..=1).contains(&rc) {
        return Err(api("the perturbed kernel failed in GROMACS"));
    }
    out.refused = rc == 1;
    out.vdw = energies.split_off(k.num_energies);
    out.coulomb = energies;
    Ok(out)
}

/// `DispersionCorrection` for the topology of a run input file: virial, pressure, energy and
/// dH/dλ. `settings` are the kind of correction, van der Waals type, modifier, combination
/// rule of the grid, perturbed and test particle, as in the file; `cutoffs` the cut-off, the
/// switching distance, the tolerance of Lennard-Jones PME and the power of the repulsion.
/// GROMACS stops the process for a test particle in a system of one molecule.
///
/// # Errors
/// `Api` when the settings would make GROMACS stop or it threw.
///
/// # Safety
/// The file must be one that GROMACS has written: upstream trusts its contents.
pub unsafe fn dispersion_correction(
    path: &std::path::Path,
    settings: [i32; 6],
    cutoffs: [f32; 4],
    box_: &gmx_core::Matrix3,
    lambda: f32,
) -> GmxResult<[f32; 4]> {
    let _serial = serial();
    let [kind, vdw, modifier, rule, _, _] = settings;
    let [rc, switch, tolerance, power] = cutoffs;
    let known = (0..5).contains(&kind) && (0..2).contains(&rule) && (1..=5).contains(&modifier);
    let switched = matches!(modifier, 3 | 5);
    let usable = matches!(vdw, 0 | 5)
        && !(vdw == 5 && modifier > 2)
        && !(switched && !(switch > 0.0 && switch < rc))
        && (1e-10..0.5).contains(&tolerance)
        && (7.0..=20.0).contains(&power);
    if !known || !usable || !(0.1..100.0).contains(&rc) {
        return Err(api("settings GROMACS stops at"));
    }
    let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| api("path with a NUL"))?;
    let mut out = [0.0; 4];
    // SAFETY: arrays of the sizes the shim documents; the caller vouches for the file.
    let rc = unsafe {
        sys::gmxo_dispersion_correction(
            path.as_ptr(),
            settings.as_ptr(),
            cutoffs.as_ptr(),
            box_.as_ptr().cast(),
            lambda,
            out.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(api("the dispersion correction failed in GROMACS"));
    }
    Ok(out)
}
