// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_pme.cpp`: PME, the plain Ewald sum and the corrections to
//! them. Every wrapper holds the process-wide oracle lock.

use std::ffi::c_int;

use gmx_core::{GmxResult, Matrix3, RVec};

use crate::oracle::{api, serial};

mod sys {
    use std::ffi::c_int;
    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_pme_stages(
            sizes: *const c_int,
            box9: *const f32,
            beta: f32,
            epsilon_r: f32,
            x3: *const f32,
            q: *const f32,
            index3: *mut c_int,
            theta: *mut f32,
            dtheta: *mut f32,
            charge_grid: *mut f32,
            before: *mut f32,
            after: *mut f32,
            energy_virial: *mut f32,
            potential_grid: *mut f32,
            f3: *mut f32,
        ) -> c_int;
        pub(super) fn gmxo_p3m_moduli(n3: *const c_int, order: c_int, moduli: *mut f32) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_pme_do(
            sizes: *const c_int,
            box9: *const f32,
            beta: f32,
            epsilon_r: f32,
            x3: *const f32,
            c: *const f32,
            sigma: *const f32,
            energy_virial: *mut f32,
            f3: *mut f32,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_ewald(
            k3: *const c_int,
            n: c_int,
            box9: *const f32,
            beta: f32,
            epsilon_r: f32,
            qsum: f64,
            x3: *const f32,
            q: *const f32,
            energy_virial: *mut f32,
            f3: *mut f32,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_ewald_dipole(
            slab: c_int,
            n: c_int,
            box9: *const f32,
            epsilon_r: f32,
            epsilon_surface: f32,
            wall_scale: f32,
            qsum: f64,
            mu3: *const f32,
            x3: *const f32,
            q: *const f32,
            energy_virial: *mut f32,
            f3: *mut f32,
        ) -> c_int;
        pub(super) fn gmxo_ewald_perturbed(
            k3: *const c_int,
            slab: c_int,
            n: c_int,
            box9: *const f32,
            beta: f32,
            epsilon_r: f32,
            epsilon_surface: f32,
            wall_scale: f32,
            lambda: f32,
            qsum2: *const f64,
            mu6: *const f32,
            x3: *const f32,
            q_a: *const f32,
            q_b: *const f32,
            results: *mut f32,
            f3: *mut f32,
            dipole_f3: *mut f32,
        ) -> c_int;
    }
}

/// What a PME calculation is made for.
#[derive(Debug, Clone, Copy)]
pub struct PmeInput<'a> {
    /// Grid points per dimension.
    pub grid: [usize; 3],
    /// Interpolation order.
    pub order: usize,
    /// The box.
    pub box_: Matrix3,
    /// Ewald coefficient (nm⁻¹).
    pub beta: f32,
    /// Relative permittivity.
    pub epsilon_r: f32,
    /// Positions.
    pub x: &'a [RVec],
    /// Charges, or roots of C6.
    pub coefficient: &'a [f32],
}

impl PmeInput<'_> {
    fn sizes(&self, kind: c_int) -> GmxResult<[c_int; 6]> {
        let least = 2 * self.order.saturating_sub(1);
        // Upstream looks up fractional coordinates from -2 to 3 in tables without a check.
        // The exact bounds are kept clear of rounding.
        let b = &self.box_;
        let near = self.x.iter().all(|p| {
            let z = p[2] / b[2][2];
            let y = (p[1] - z * b[2][1]) / b[1][1];
            let x = (p[0] - z * b[2][0] - y * b[1][0]) / b[0][0];
            [x, y, z].iter().all(|s| (-1.99..2.99).contains(s))
        });
        let small = self.grid.iter().all(|&n| n >= least && n <= 256);
        if !(3..=12).contains(&self.order)
            || !small
            || !near
            || !box_ok(&self.box_)
            || self.x.len() != self.coefficient.len()
            || self.x.len() > 100_000
        {
            return Err(api("PME input outside what the shim accepts"));
        }
        let [nx, ny, nz] = self.grid.map(|n| n as c_int);
        Ok([nx, ny, nz, self.order as c_int, self.x.len() as c_int, kind])
    }
}

fn box_ok(b: &Matrix3) -> bool {
    (0..3).all(|d| b[d][d].is_finite() && b[d][d] > 0.1)
        && b[0][1] == 0.0
        && b[0][2] == 0.0
        && b[1][2] == 0.0
        && b[1][0].abs() <= 0.51 * b[0][0]
        && b[2][0].abs() <= 0.51 * b[0][0]
        && b[2][1].abs() <= 0.51 * b[1][1]
}

/// Energy, virial and forces.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MeshResult {
    /// Energy.
    pub energy: f32,
    /// Virial.
    pub virial: Matrix3,
    /// Forces.
    pub f: Vec<RVec>,
}

fn matrix(v: &[f32]) -> Matrix3 {
    std::array::from_fn(|i| std::array::from_fn(|j| v[3 * i + j]))
}

/// The intermediate results of [`pme_stages`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Stages {
    /// First grid point of each atom.
    pub index: Vec<[i32; 3]>,
    /// Spline values of all atoms, dimension after dimension.
    pub theta: Vec<f32>,
    /// Spline derivatives.
    pub dtheta: Vec<f32>,
    /// Charges on the grid `[x][y][z]`.
    pub charge_grid: Vec<f32>,
    /// Transformed grid `[y][z][x]`.
    pub before: Vec<[f32; 2]>,
    /// The same after the solver.
    pub after: Vec<[f32; 2]>,
    /// Potential on the grid.
    pub potential_grid: Vec<f32>,
    /// Energy, virial and forces.
    pub result: MeshResult,
}

/// Coulomb PME step by step.
///
/// # Errors
/// `Api` when the input is inconsistent or GROMACS threw.
pub fn pme_stages(input: &PmeInput<'_>) -> GmxResult<Stages> {
    let _serial = serial();
    let sizes = input.sizes(0)?;
    let n = input.x.len();
    let points: usize = input.grid.iter().product();
    let half = input.grid[0] * input.grid[1] * (input.grid[2] / 2 + 1);
    let mut s = Stages {
        index: vec![[0; 3]; n],
        theta: vec![0.0; 3 * n * input.order],
        dtheta: vec![0.0; 3 * n * input.order],
        charge_grid: vec![0.0; points],
        before: vec![[0.0; 2]; half],
        after: vec![[0.0; 2]; half],
        potential_grid: vec![0.0; points],
        result: MeshResult { f: vec![[0.0; 3]; n], ..MeshResult::default() },
    };
    let mut ev = [0.0_f32; 10];
    // SAFETY: the buffers have the sizes the shim documents for these grid and atom counts;
    // positions are close enough to the box for upstream's tables.
    let rc = unsafe {
        sys::gmxo_pme_stages(
            sizes.as_ptr(),
            input.box_.as_ptr().cast(),
            input.beta,
            input.epsilon_r,
            input.x.as_ptr().cast(),
            input.coefficient.as_ptr(),
            s.index.as_mut_ptr().cast(),
            s.theta.as_mut_ptr(),
            s.dtheta.as_mut_ptr(),
            s.charge_grid.as_mut_ptr(),
            s.before.as_mut_ptr().cast(),
            s.after.as_mut_ptr().cast(),
            ev.as_mut_ptr(),
            s.potential_grid.as_mut_ptr(),
            s.result.f.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return Err(api("PME failed in GROMACS"));
    }
    s.result.energy = ev[0];
    s.result.virial = matrix(&ev[1..]);
    Ok(s)
}

/// `make_p3m_bspline_moduli`.
///
/// # Errors
/// `Api` for a grid or an order the shim does not accept, or when GROMACS threw.
pub fn p3m_moduli(n: [usize; 3], order: usize) -> GmxResult<[Vec<f32>; 3]> {
    let _serial = serial();
    if n.iter().any(|n| !(1..=1024).contains(n)) || order > 12 {
        return Err(api("P3M input outside what the shim accepts"));
    }
    let mut all = vec![0.0; n.iter().sum()];
    let sizes = n.map(|n| n as c_int);
    // SAFETY: three sizes, and room for one value per grid line of each dimension.
    let rc = unsafe { sys::gmxo_p3m_moduli(sizes.as_ptr(), order as c_int, all.as_mut_ptr()) };
    if rc != 0 {
        return Err(api("P3M failed in GROMACS"));
    }
    let mut rest = all.into_iter();
    Ok(n.map(|n| rest.by_ref().take(n).collect()))
}

/// Which interaction [`pme_do`] computes.
#[derive(Debug, Clone, Copy)]
pub enum MeshKind<'a> {
    /// Coulomb.
    Coulomb,
    /// Coulomb with P3M.
    P3m,
    /// Lennard-Jones, geometric rule.
    Geometric,
    /// Lennard-Jones, Lorentz-Berthelot rule, with the sigma of each atom.
    LorentzBerthelot(&'a [f32]),
}

/// `gmx_pme_do`.
///
/// # Errors
/// `Api` when the input is inconsistent or GROMACS threw.
pub fn pme_do(input: &PmeInput<'_>, kind: MeshKind<'_>) -> GmxResult<MeshResult> {
    let _serial = serial();
    let n = input.x.len();
    let ones = vec![1.0; n];
    let (number, sigma) = match kind {
        MeshKind::Coulomb => (0, &ones[..]),
        MeshKind::P3m => (3, &ones[..]),
        MeshKind::Geometric => (1, &ones[..]),
        MeshKind::LorentzBerthelot(sigma) => (2, sigma),
    };
    if sigma.len() != n {
        return Err(api("sigma of another number of atoms"));
    }
    let sizes = input.sizes(number)?;
    let mut ev = [0.0_f32; 10];
    let mut f = vec![[0.0; 3]; n];
    // SAFETY: as in `pme_stages`; sigma has one value per atom.
    let rc = unsafe {
        sys::gmxo_pme_do(
            sizes.as_ptr(),
            input.box_.as_ptr().cast(),
            input.beta,
            input.epsilon_r,
            input.x.as_ptr().cast(),
            input.coefficient.as_ptr(),
            sigma.as_ptr(),
            ev.as_mut_ptr(),
            f.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return Err(api("gmx_pme_do failed in GROMACS"));
    }
    Ok(MeshResult { energy: ev[0], virial: matrix(&ev[1..]), f })
}

/// `do_ewald` with `input.grid` wave vectors, and energy and virial of the net charge
/// (`ewald_charge_correction`).
///
/// # Errors
/// `Api` when the input is inconsistent or GROMACS threw.
pub fn ewald(input: &PmeInput<'_>, qsum: f64) -> GmxResult<(MeshResult, [f32; 2])> {
    let _serial = serial();
    if !box_ok(&input.box_)
        || input.x.len() != input.coefficient.len()
        || input.grid.iter().any(|&k| k == 0 || k > 64)
    {
        return Err(api("inconsistent Ewald input"));
    }
    let n = c_int::try_from(input.x.len()).map_err(|_| api("too many atoms"))?;
    let k = input.grid.map(|k| k as c_int);
    let mut ev = [0.0_f32; 12];
    let mut f = vec![[0.0; 3]; input.x.len()];
    // SAFETY: arrays of n atoms, twelve results; the tables have at least two waves.
    let rc = unsafe {
        sys::gmxo_ewald(
            k.as_ptr(),
            n,
            input.box_.as_ptr().cast(),
            input.beta,
            input.epsilon_r,
            qsum,
            input.x.as_ptr().cast(),
            input.coefficient.as_ptr(),
            ev.as_mut_ptr(),
            f.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return Err(api("do_ewald failed in GROMACS"));
    }
    Ok((MeshResult { energy: ev[0], virial: matrix(&ev[1..10]), f }, [ev[10], ev[11]]))
}

/// `ewald_LRcorrection`: energy, diagonal of the virial, forces. Uses box, permittivity,
/// positions and charges of `input`.
///
/// # Errors
/// `Api` when the input is inconsistent or GROMACS threw.
pub fn ewald_dipole(
    input: &PmeInput<'_>,
    slab: bool,
    epsilon_surface: f32,
    wall_scale: Option<f32>,
    qsum: f64,
    dipole: RVec,
) -> GmxResult<(f32, RVec, Vec<RVec>)> {
    let _serial = serial();
    if !box_ok(&input.box_) || input.x.len() != input.coefficient.len() {
        return Err(api("inconsistent Ewald input"));
    }
    let n = c_int::try_from(input.x.len()).map_err(|_| api("too many atoms"))?;
    let mut ev = [0.0_f32; 4];
    let mut f = vec![[0.0; 3]; input.x.len()];
    // SAFETY: arrays of n atoms, four results.
    let rc = unsafe {
        sys::gmxo_ewald_dipole(
            c_int::from(slab),
            n,
            input.box_.as_ptr().cast(),
            input.epsilon_r,
            epsilon_surface,
            wall_scale.unwrap_or(0.0),
            qsum,
            dipole.as_ptr(),
            input.x.as_ptr().cast(),
            input.coefficient.as_ptr(),
            ev.as_mut_ptr(),
            f.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return Err(api("ewald_LRcorrection failed in GROMACS"));
    }
    Ok((ev[0], [ev[1], ev[2], ev[3]], f))
}

/// What [`ewald_perturbed`] needs besides [`PmeInput`], whose charges are those of state A.
#[derive(Debug, Clone, Copy)]
pub struct EwaldPerturbation<'a> {
    /// Charges in state B.
    pub charge_b: &'a [f32],
    /// The λ of the charges.
    pub lambda: f32,
    /// Net charges, for the corrections.
    pub qsum: [f64; 2],
    /// Dipoles (debye).
    pub dipole: [RVec; 2],
    /// The correction for the dipole is that of a slab.
    pub slab: bool,
    /// Permittivity at the surface.
    pub epsilon_surface: f32,
    /// Between two walls, how many times longer the cell of the Ewald sum is.
    pub wall_scale: Option<f32>,
}

/// Energy, dV/dλ and virial of the reciprocal sum, of the net charge and of the dipole, and
/// the forces of the first and the last (`do_ewald`, `ewald_charge_correction`,
/// `ewald_LRcorrection`).
///
/// # Errors
/// `Api` when the input is inconsistent or GROMACS threw.
#[allow(clippy::type_complexity)]
pub fn ewald_perturbed(
    input: &PmeInput<'_>,
    p: &EwaldPerturbation<'_>,
) -> GmxResult<([(f32, f32, Matrix3); 3], [Vec<RVec>; 2])> {
    let _serial = serial();
    let len = input.x.len();
    if !box_ok(&input.box_)
        || input.coefficient.len() != len
        || p.charge_b.len() != len
        || input.grid.iter().any(|&k| k == 0 || k > 64)
    {
        return Err(api("inconsistent Ewald input"));
    }
    let n = c_int::try_from(len).map_err(|_| api("too many atoms"))?;
    let k = input.grid.map(|k| k as c_int);
    let mut results = [0.0_f32; 33];
    let mut f = [vec![[0.0; 3]; len], vec![[0.0; 3]; len]];
    let [f_sum, f_dipole] = &mut f;
    // SAFETY: arrays of n atoms, two net charges, two dipoles, 3 x 11 results; the tables
    // have at least two waves.
    let rc = unsafe {
        sys::gmxo_ewald_perturbed(
            k.as_ptr(),
            c_int::from(p.slab),
            n,
            input.box_.as_ptr().cast(),
            input.beta,
            input.epsilon_r,
            p.epsilon_surface,
            p.wall_scale.unwrap_or(0.0),
            p.lambda,
            p.qsum.as_ptr(),
            p.dipole.as_ptr().cast(),
            input.x.as_ptr().cast(),
            input.coefficient.as_ptr(),
            p.charge_b.as_ptr(),
            results.as_mut_ptr(),
            f_sum.as_mut_ptr().cast(),
            f_dipole.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return Err(api("the perturbed Ewald sum failed in GROMACS"));
    }
    let part = |i: usize| {
        let r = &results[11 * i..11 * (i + 1)];
        (r[0], r[1], matrix(&r[2..]))
    };
    Ok(([part(0), part(1), part(2)], f))
}
