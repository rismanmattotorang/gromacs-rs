// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over `shim/gmxo_vsite.cpp`: construction and force spreading of virtual
//! sites. Every wrapper holds the process-wide oracle lock.

use std::ffi::c_int;

use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc, PbcType};
use gmx_core::{GmxResult, Matrix3, RVec};

use crate::oracle::{api, serial, set_pbc};

mod sys {
    use std::ffi::c_int;
    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_vsite(
            operation: c_int,
            sizes10: *const c_int,
            iatoms: *const c_int,
            ntypes: c_int,
            params4: *const f32,
            natoms: c_int,
            pbc_type: c_int,
            box9: *const f32,
            x: *mut f32,
            v: *mut f32,
            f: *mut f32,
            virial: c_int,
            fshift: *mut f32,
            vir9: *mut f32,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_vsite_counts(
            sizes10: *const c_int,
            iatoms: *const c_int,
            ntypes: c_int,
            params4: *const f32,
            natoms: c_int,
            nmol: c_int,
            ngroups: c_int,
            group_sizes: *const c_int,
            out3: *mut c_int,
        ) -> c_int;
    }
}

/// Virtual sites of one molecule.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VsiteLists {
    /// The lists in the order `VirtualSite1` to `VirtualSiteN`.
    pub lists: [Vec<i32>; 10],
    /// `[a, b, c, n]` of each parameter type; `n > 0` marks one of `VirtualSiteN`.
    pub params: Vec<[f32; 4]>,
}

/// List entries of one site of each kind; `VirtualSiteN` has three per atom.
const STRIDE: [usize; 10] = [3, 4, 4, 5, 5, 5, 5, 6, 6, 3];

impl VsiteLists {
    /// Checks indices and entry lengths.
    fn check(&self, natoms: usize) -> GmxResult<()> {
        for (k, list) in self.lists.iter().enumerate() {
            let mut rest: &[i32] = list;
            while !rest.is_empty() {
                let params = usize::try_from(rest[0]).ok().and_then(|t| self.params.get(t));
                let Some(params) = params else { return Err(api("parameter type out of range")) };
                let whole = params[3].fract() == 0.0 && params[3] < 1000.0;
                if (params[3] > 0.0) != (k == 9) || !whole {
                    return Err(api("parameters of the wrong kind"));
                }
                let len = if k == 9 { 3 * params[3] as usize } else { STRIDE[k] };
                if rest.len() < len {
                    return Err(api("list ends within a site"));
                }
                for part in rest[..len].chunks_exact(STRIDE[k]) {
                    let types = part[0] < 0 || part[0] as usize >= self.params.len();
                    if types || part[1..].iter().any(|&a| a < 0 || a as usize >= natoms) {
                        return Err(api("list entry out of range"));
                    }
                }
                rest = &rest[len..];
            }
        }
        Ok(())
    }

    fn flat(&self) -> (Vec<c_int>, Vec<c_int>) {
        (self.lists.iter().map(|l| l.len() as c_int).collect(), self.lists.concat())
    }
}

fn run(
    operation: c_int,
    sites: &VsiteLists,
    pbc: Option<(PbcType, &Matrix3)>,
    x: &mut [RVec],
    v: Option<&mut [RVec]>,
    f: Option<&mut [RVec]>,
    virial: (c_int, Option<&mut Vec<RVec>>, Option<&mut Matrix3>),
) -> GmxResult<()> {
    let n = x.len();
    sites.check(n)?;
    let ok = |a: &Option<&mut [RVec]>| a.as_ref().is_none_or(|a| a.len() == n);
    if !ok(&v) || !ok(&f) {
        return Err(api("inconsistent array lengths"));
    }
    if x.iter().flatten().any(|c| !c.is_finite() || c.abs() > 1000.0) {
        return Err(api("coordinates out of range"));
    }
    let (pbc_type, b) = match pbc {
        Some((t, b)) => {
            set_pbc(t, None, false, b)?;
            (t, *b)
        }
        None => (PbcType::No, [[0.0; 3]; 3]),
    };
    let _serial = serial();
    let (sizes, iatoms) = sites.flat();
    let null = std::ptr::null_mut;
    // SAFETY: the lists hold whole sites with types and atoms in range (checked above);
    // `x`, and `v`, `f` when not null, hold `n` vectors, `fshift` 45 vectors, the tensor
    // nine floats. The callers give `v` or `f` for the operations that need them.
    let rc = unsafe {
        sys::gmxo_vsite(
            operation,
            sizes.as_ptr(),
            iatoms.as_ptr(),
            c_int::try_from(sites.params.len()).map_err(|_| api("too many types"))?,
            sites.params.as_ptr().cast(),
            c_int::try_from(n).map_err(|_| api("too many atoms"))?,
            pbc_type as c_int,
            b.as_ptr().cast(),
            x.as_mut_ptr().cast(),
            v.map_or(null(), |a| a.as_mut_ptr().cast()),
            f.map_or(null(), |a| a.as_mut_ptr().cast()),
            virial.0,
            virial.1.map_or(null(), |a| a.as_mut_ptr().cast()),
            virial.2.map_or(null(), |a| a.as_mut_ptr().cast()),
        )
    };
    if rc == 0 { Ok(()) } else { Err(api("virtual sites failed in GROMACS")) }
}

/// `VirtualSitesHandler::construct`: positions when `v` is none, else both, or the
/// velocities only.
///
/// # Errors
/// [`gmx_core::GmxError::Api`] for lists or arrays that do not fit together, coordinates
/// beyond 1000 nm, or a topology GROMACS refuses.
pub fn construct(
    sites: &VsiteLists,
    pbc: Option<(PbcType, &Matrix3)>,
    x: &mut [RVec],
    v: Option<&mut [RVec]>,
    velocities_only: bool,
) -> GmxResult<()> {
    let operation = match (v.is_some(), velocities_only) {
        (false, false) => 0,
        (true, true) => 1,
        (true, false) => 2,
        (false, true) => return Err(api("no velocities")),
    };
    run(operation, sites, pbc, x, v, None, (0, None, None))
}

/// How the virial is handled when spreading.
#[derive(Debug, Clone, PartialEq)]
pub enum Virial {
    /// Not at all.
    None,
    /// Shift forces.
    Pbc(Vec<RVec>),
    /// The non-linear part.
    NonLinear(Matrix3),
}

/// `VirtualSitesHandler::spreadForces`.
///
/// # Errors
/// As [`construct`]; also for atoms so far apart that GROMACS would write outside the
/// shift forces. With [`Virial::Pbc`] the shift between any two atoms of a site must have a
/// shift vector.
pub fn spread_forces(
    sites: &VsiteLists,
    pbc: Option<(PbcType, &Matrix3)>,
    x: &[RVec],
    f: &mut [RVec],
    virial: &mut Virial,
) -> GmxResult<()> {
    let mut x = x.to_vec();
    match virial {
        Virial::None => run(3, sites, pbc, &mut x, None, Some(f), (0, None, None)),
        Virial::Pbc(fshift) => {
            if fshift.len() != NUM_SHIFT_VECTORS {
                return Err(api("wrong number of shift forces"));
            }
            if let Some((t, b)) = pbc {
                sites.check(x.len())?;
                let pbc = Pbc::new(t, b)?;
                let inside = |i: usize, j: usize| {
                    usize::try_from(pbc.dx_aiuc(x[i], x[j]).1).is_ok_and(|s| s < NUM_SHIFT_VECTORS)
                };
                for (k, list) in sites.lists.iter().enumerate() {
                    for entry in list.chunks_exact(STRIDE[k]) {
                        let atoms = || entry[1..].iter().map(|&a| a as usize);
                        if atoms().any(|i| atoms().any(|j| !inside(i, j))) {
                            return Err(api("atoms too far apart"));
                        }
                    }
                }
            }
            run(3, sites, pbc, &mut x, None, Some(f), (1, Some(fshift), None))
        }
        Virial::NonLinear(m) => run(3, sites, pbc, &mut x, None, Some(f), (2, None, Some(m))),
    }
}

/// `checkVsiteHierarchy` (accepted or not), `countNonlinearVsites` and
/// `countInterUpdategroupVsites` for `nmol` molecules of `natoms` atoms. `groups` has the
/// number of atoms of each update group, or is empty.
///
/// # Errors
/// As [`construct`]; also when the groups do not cover the molecule.
pub fn counts(
    sites: &VsiteLists,
    natoms: usize,
    nmol: i32,
    groups: &[i32],
) -> GmxResult<(bool, i32, i32)> {
    sites.check(natoms)?;
    let total: i64 = groups.iter().map(|&g| i64::from(g)).sum();
    if groups.iter().any(|&g| g < 1) || (!groups.is_empty() && total != natoms as i64) || nmol < 0 {
        return Err(api("bad groups"));
    }
    let _serial = serial();
    let (sizes, iatoms) = sites.flat();
    let mut out = [0; 3];
    // SAFETY: lists as in `run`; the group sizes are positive and add up to `natoms`;
    // `out` holds three integers.
    let rc = unsafe {
        sys::gmxo_vsite_counts(
            sizes.as_ptr(),
            iatoms.as_ptr(),
            sites.params.len() as c_int,
            sites.params.as_ptr().cast(),
            natoms as c_int,
            nmol,
            groups.len() as c_int,
            groups.as_ptr(),
            out.as_mut_ptr(),
        )
    };
    if rc == 0 { Ok((out[0] == 1, out[1], out[2])) } else { Err(api("counting failed")) }
}
