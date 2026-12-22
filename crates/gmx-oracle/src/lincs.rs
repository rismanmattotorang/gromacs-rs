// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_lincs.cpp`: LINCS as the oracle library has it (SIMD) and
//! the same source compiled without SIMD. Both hold the process-wide oracle lock.

use std::ffi::c_int;

use gmx_core::pbc::PbcType;
use gmx_core::{GmxResult, Matrix3, RVec};

use crate::oracle::{api, serial, set_pbc};

type LincsFn = unsafe extern "C" fn(
    ncon: c_int,
    num_coupled: c_int,
    num_flexible: c_int,
    iatoms: *const c_int,
    ntypes: c_int,
    d_a: *const f32,
    d_b: *const f32,
    natoms: c_int,
    set_masses: *const f32,
    set_lambda: f32,
    invmass: *const f32,
    mass_perturbed: c_int,
    n_iter: c_int,
    n_order: c_int,
    dynamics: c_int,
    fep: c_int,
    delta_t: f64,
    warn_angle: f32,
    maxwarn: c_int,
    pbc_type: c_int,
    box9: *const f32,
    x: *const f32,
    prime: *mut f32,
    proj: *mut f32,
    lambda: f32,
    dvdl: *mut f32,
    invdt: f32,
    v: *mut f32,
    vir9: *mut f32,
    econq: c_int,
    warncount: *mut c_int,
    rmsd: *mut f32,
) -> c_int;

mod sys {
    use std::ffi::c_int;
    macro_rules! lincs_functions {
        ($($name:ident),*) => {
            unsafe extern "C" {
                $(
                    #[allow(clippy::too_many_arguments)]
                    pub(super) fn $name(
                        ncon: c_int,
                        num_coupled: c_int,
                        num_flexible: c_int,
                        iatoms: *const c_int,
                        ntypes: c_int,
                        d_a: *const f32,
                        d_b: *const f32,
                        natoms: c_int,
                        set_masses: *const f32,
                        set_lambda: f32,
                        invmass: *const f32,
                        mass_perturbed: c_int,
                        n_iter: c_int,
                        n_order: c_int,
                        dynamics: c_int,
                        fep: c_int,
                        delta_t: f64,
                        warn_angle: f32,
                        maxwarn: c_int,
                        pbc_type: c_int,
                        box9: *const f32,
                        x: *const f32,
                        prime: *mut f32,
                        proj: *mut f32,
                        lambda: f32,
                        dvdl: *mut f32,
                        invdt: f32,
                        v: *mut f32,
                        vir9: *mut f32,
                        econq: c_int,
                        warncount: *mut c_int,
                        rmsd: *mut f32,
                    ) -> c_int;
                )*
            }
        };
    }
    lincs_functions!(gmxo_lincs, gmxo_lincs_plain);
}

/// What LINCS constrains; the discriminants are those of `ConstraintVariable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Variable {
    /// Positions.
    Positions = 0,
    /// Velocities.
    Velocities = 1,
    /// A derivative of the coordinates.
    Derivative = 2,
    /// A derivative, flexible constraints only.
    DerivFlexCon = 3,
    /// Forces.
    Force = 4,
    /// Forces, as displacements.
    ForceDispl = 5,
}

/// Input of [`lincs`]: one molecule and the run parameters.
#[derive(Debug, Clone, Copy)]
pub struct LincsIn<'a> {
    /// Constraints `type, i, j`.
    pub iatoms: &'a [i32],
    /// The entries after this many constraints are `ConstraintsNoCoupling` in the topology.
    pub num_coupled: usize,
    /// `nflexcon_global`.
    pub num_flexible: usize,
    /// Constraint lengths `(dA, dB)` per type.
    pub lengths: &'a [(f32, f32)],
    /// Inverse masses and λ given to `set_lincs`.
    pub set_masses: (&'a [f32], f32),
    /// Inverse masses given to `constrain_lincs`.
    pub invmass: &'a [f32],
    /// `hasMassPerturbedAtoms`.
    pub mass_perturbed: bool,
    /// `nLincsIter`.
    pub n_iter: i32,
    /// `nProjOrder`.
    pub n_order: i32,
    /// A dynamical integrator (flexible constraints are included).
    pub dynamics: bool,
    /// Free-energy perturbation on.
    pub fep: bool,
    /// `delta_t`.
    pub delta_t: f64,
    /// `LincsWarnAngle`.
    pub warn_angle: f32,
    /// `maxwarn`; the count of warnings must stay below it.
    pub max_warn: i32,
    /// Periodic boundary conditions, or none.
    pub pbc: Option<(PbcType, &'a Matrix3)>,
    /// λ of the step.
    pub lambda: f32,
    /// dH/dλ before the call; none passes a null pointer.
    pub dvdl: Option<f32>,
    /// 1/Δt.
    pub invdt: f32,
    /// What is constrained.
    pub variable: Variable,
}

/// What `constrain_lincs` produced.
#[derive(Debug, Clone, PartialEq)]
pub struct LincsOut {
    /// Whether LINCS succeeded.
    pub ok: bool,
    /// The constrained positions, or the corrected `projected` array.
    pub out: Vec<RVec>,
    /// Corrected velocities, when given.
    pub v: Option<Vec<RVec>>,
    /// The virial tensor after the call, when given.
    pub vir: Option<Matrix3>,
    /// dH/dλ after the call.
    pub dvdl: Option<f32>,
    /// Constraints that rotated too much.
    pub warn_count: i32,
    /// `lincs_rmsd`.
    pub rmsd: f32,
}

/// `init_lincs`, `set_lincs` and `constrain_lincs` of the reference, on one thread.
///
/// `plain` selects the version compiled without SIMD. `prime` holds the updated positions
/// or the vectors to project; `projected` is needed unless positions are constrained.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] for lists or arrays that do not fit together, coordinates
/// beyond 1000 nm, constraints between two atoms without inverse mass, or atoms with more
/// than 16 constraints: those can make GROMACS stop the process. Also when `max_warn` turns
/// warnings on and no length deviates: a warning then makes GROMACS read before the start of
/// an array (finding F-53).
pub fn lincs(
    plain: bool,
    p: &LincsIn<'_>,
    x: &[RVec],
    prime: &[RVec],
    projected: Option<&[RVec]>,
    v: Option<&[RVec]>,
    vir: Option<Matrix3>,
) -> GmxResult<LincsOut> {
    let n = x.len();
    let set_masses = p.set_masses.0;
    if prime.len() != n
        || p.invmass.len() != n
        || set_masses.len() != n
        || projected.is_some_and(|a| a.len() != n)
        || v.is_some_and(|v| v.len() != n)
        || !p.iatoms.len().is_multiple_of(3)
        || projected.is_some() == (p.variable == Variable::Positions)
    {
        return Err(api("inconsistent array lengths"));
    }
    if x.iter().chain(prime).flatten().any(|c| !c.is_finite() || c.abs() > 1000.0) {
        return Err(api("coordinates out of range"));
    }
    let mut degree = vec![0; n];
    for e in p.iatoms.chunks_exact(3) {
        if e[0] < 0
            || e[0] as usize >= p.lengths.len()
            || e[1..].iter().any(|&a| a < 0 || a as usize >= n)
            || e[1] == e[2]
        {
            return Err(api("constraint type or atom out of range"));
        }
        let (i, j) = (e[1] as usize, e[2] as usize);
        for m in [set_masses, p.invmass] {
            let sum = m[i] + m[j];
            if !sum.is_finite() || sum <= 0.0 {
                return Err(api("constraint between two frozen atoms"));
            }
        }
        degree[i] += 1;
        degree[j] += 1;
    }
    if degree.iter().any(|&d| d > 16) {
        return Err(api("too many constraints on one atom"));
    }
    if p.num_coupled > p.iatoms.len() / 3
        || p.max_warn < 1_000_000
        || p.lengths.iter().any(|l| !(l.0.abs() < 1000.0 && l.1.abs() < 1000.0))
    {
        return Err(api("constraint count, warnings or lengths out of range"));
    }
    if !(0..=16).contains(&p.n_iter) || !(0..=32).contains(&p.n_order) || p.delta_t <= 0.0 {
        return Err(api("LINCS parameters out of range"));
    }
    let (pbc_type, b) = match p.pbc {
        Some((t, b)) => {
            set_pbc(t, None, false, b)?;
            (t as c_int, *b)
        }
        None => (-1, [[0.0; 3]; 3]),
    };
    if p.max_warn < i32::MAX && p.variable == Variable::Positions {
        let quiet = LincsIn { max_warn: i32::MAX, ..*p };
        let rmsd = lincs(plain, &quiet, x, prime, projected, v, vir)?.rmsd;
        if p.iatoms.is_empty() || rmsd.is_nan() || rmsd <= 0.0 {
            return Err(api("no deviation"));
        }
    }
    let _serial = serial();
    let c = |v: usize| c_int::try_from(v).map_err(|_| api("too many entries"));
    let d_a: Vec<f32> = p.lengths.iter().map(|l| l.0).collect();
    let d_b: Vec<f32> = p.lengths.iter().map(|l| l.1).collect();
    let mut out_prime = prime.to_vec();
    let mut out_proj = projected.map(<[RVec]>::to_vec);
    let mut vv = v.map(<[RVec]>::to_vec);
    let mut tensor = vir;
    let mut dvdl = p.dvdl;
    let mut warn_count = 0;
    let mut rmsd = 0.0;
    let function: LincsFn = if plain { sys::gmxo_lincs_plain } else { sys::gmxo_lincs };
    // SAFETY: per-atom arrays hold `n` entries, the list whole entries with types below
    // `lengths.len()` and atoms below `n` (all checked above). Optional pointers are null
    // or point to `n` vectors, nine floats or one float. The checks above keep
    // `constrain_lincs` away from its fatal errors: lengths stay finite, the warning count
    // stays below the maximum and no constraint has more than 31 couplings.
    let rc = unsafe {
        function(
            c(p.iatoms.len() / 3)?,
            c(p.num_coupled)?,
            c(p.num_flexible)?,
            p.iatoms.as_ptr(),
            c(p.lengths.len())?,
            d_a.as_ptr(),
            d_b.as_ptr(),
            c(n)?,
            set_masses.as_ptr(),
            p.set_masses.1,
            p.invmass.as_ptr(),
            c_int::from(p.mass_perturbed),
            p.n_iter,
            p.n_order,
            c_int::from(p.dynamics),
            c_int::from(p.fep),
            p.delta_t,
            p.warn_angle,
            p.max_warn,
            pbc_type,
            b.as_ptr().cast(),
            x.as_ptr().cast(),
            out_prime.as_mut_ptr().cast(),
            out_proj.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr().cast()),
            p.lambda,
            dvdl.as_mut().map_or(std::ptr::null_mut(), std::ptr::from_mut),
            p.invdt,
            vv.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr().cast()),
            tensor.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr().cast()),
            p.variable as c_int,
            &mut warn_count,
            &mut rmsd,
        )
    };
    if rc < 0 {
        return Err(api("constrain_lincs failed in GROMACS"));
    }
    Ok(LincsOut {
        ok: rc == 1,
        out: out_proj.unwrap_or(out_prime),
        v: vv,
        vir: tensor,
        dvdl,
        warn_count,
        rmsd,
    })
}
