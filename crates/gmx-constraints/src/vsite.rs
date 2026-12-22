// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package.
//
// Copyright 1991- The GROMACS Authors
// and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
// Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
//
// GROMACS is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public License
// as published by the Free Software Foundation; either version 2.1
// of the License, or (at your option) any later version.
//
// GROMACS is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with GROMACS; if not, see
// https://www.gnu.org/licenses, or write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
//
// If you want to redistribute modifications to GROMACS, please
// consider that scientific software is very special. Version
// control is crucial - bugs must be traceable. We will be happy to
// consider code for inclusion in the official distribution, but
// derived work must not be called official GROMACS. Details are found
// in the README & COPYING files - if they are missing, get the
// official version at https://www.gromacs.org.
//
// Ported from: src/gromacs/mdlib/vsite.cpp @ ee69e670

//! Virtual sites (`vsite.cpp`): particles without mass whose position follows from other
//! atoms, and whose force is passed on to them.
//!
//! [`VirtualSites`] holds the sites of a system in the order in which they must be
//! constructed. [`VirtualSites::construct_positions`] and its companions place them;
//! [`VirtualSites::spread_forces`] moves their forces to the constructing atoms, in the
//! reverse order.
//!
//! Upstream needs periodic boundary conditions only for sites whose atoms are in different
//! update groups ([`count_inter_update_group_sites`]); give `pbc` in that case and none
//! otherwise, as the result depends on it in the last bits. This is the path for one
//! thread without domain decomposition. All arithmetic is single precision, except the
//! sums of `VirtualSiteN`, as upstream.

use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, Pbc};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_topology::{IParams, InteractionFunction, InteractionLists, MolType, Mtop};

/// The kinds of virtual sites in the order of construction (`vSiteFunctionTypes`). A site
/// may be built from sites of an earlier kind.
pub const VSITE_FUNCTIONS: [InteractionFunction; 10] = [
    InteractionFunction::VirtualSite1,
    InteractionFunction::VirtualSite2,
    InteractionFunction::VirtualSite2FixedDistance,
    InteractionFunction::VirtualSite3,
    InteractionFunction::VirtualSite3FixedDistance,
    InteractionFunction::VirtualSite3FixedAngleDistance,
    InteractionFunction::VirtualSite3Outside,
    InteractionFunction::VirtualSite4FixedDistance,
    InteractionFunction::VirtualSite4FixedDistanceNormalization,
    InteractionFunction::VirtualSiteN,
];

/// What to do about the virial when spreading forces (`VirialHandling`).
#[derive(Debug)]
pub enum VsiteVirial<'a> {
    /// Nothing.
    None,
    /// Correct the shift forces, for a virial computed from the spread forces.
    Pbc(&'a mut [RVec]),
    /// Add the part that sites with a non-linear construction contribute, for a virial
    /// that was computed before the forces were spread, such as that of the PME grid.
    NonLinear(&'a mut Matrix3),
}

/// How one site is built from its atoms, with the parameters a, b, c.
#[derive(Debug, Clone, PartialEq)]
enum Site {
    One { i: usize },
    Two { at: [usize; 2], a: f32 },
    TwoFd { at: [usize; 2], a: f32 },
    Three { at: [usize; 3], a: f32, b: f32 },
    ThreeFd { at: [usize; 3], a: f32, b: f32 },
    ThreeFad { at: [usize; 3], a: f32, b: f32 },
    ThreeOut { at: [usize; 3], a: f32, b: f32, c: f32 },
    FourFd { at: [usize; 4], a: f32, b: f32, c: f32 },
    FourFdn { at: [usize; 4], a: f32, b: f32, c: f32 },
    N { at: Vec<(usize, f32)> },
}

/// The virtual sites of a system.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct VirtualSites {
    /// The particle of each site and its construction.
    sites: Vec<(usize, Site)>,
    /// One more than the highest atom index.
    num_atoms: usize,
}

fn bad(m: &str) -> GmxError {
    GmxError::InvalidInput(m.to_owned())
}

#[inline]
fn iprod(a: RVec, b: RVec) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cprod(a: RVec, b: RVec) -> RVec {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn sub(a: RVec, b: RVec) -> RVec {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `inverseNorm`.
#[inline]
fn inverse_norm(x: RVec) -> f32 {
    1.0_f32 / iprod(x, x).sqrt()
}

#[inline]
fn each(f: impl FnMut(usize) -> f32) -> RVec {
    std::array::from_fn(f)
}

/// `pbc_rvec_sub`: the vector `a - b` and its shift.
#[inline]
fn difference(pbc: Option<&Pbc>, a: RVec, b: RVec) -> (RVec, i32) {
    match pbc {
        Some(p) => p.dx_aiuc(a, b),
        None => (sub(a, b), CENTRAL_SHIFT_INDEX as i32),
    }
}

/// Number of list entries of the site that starts at `entries[0]`.
fn site_length(f: InteractionFunction, first: i32, iparams: &[IParams]) -> GmxResult<usize> {
    if f != InteractionFunction::VirtualSiteN {
        return Ok(1 + f.num_atoms());
    }
    let params = usize::try_from(first).ok().and_then(|t| iparams.get(t));
    match params {
        Some(&IParams::VirtualSiteN { n, .. }) if n > 0 => {
            (n as usize).checked_mul(3).ok_or_else(|| bad("virtual site with too many atoms"))
        }
        _ => Err(bad("virtual site refers to parameters that are not a virtual site's")),
    }
}

/// The entries of the sites of kind `f`, one slice per site.
fn split_sites<'a>(
    f: InteractionFunction,
    ilists: &'a InteractionLists,
    iparams: &[IParams],
) -> GmxResult<Vec<&'a [i32]>> {
    let mut rest: &[i32] = &ilists[f].iatoms;
    let mut sites = Vec::new();
    while let Some(&first) = rest.first() {
        let (site, tail) = rest
            .split_at_checked(site_length(f, first, iparams)?)
            .ok_or_else(|| bad("virtual site list ends within a site"))?;
        sites.push(site);
        rest = tail;
    }
    Ok(sites)
}

/// The constructing atoms of a site, given its list entries.
fn constructing(f: InteractionFunction, entries: &[i32]) -> impl Iterator<Item = i32> + '_ {
    let step = if f == InteractionFunction::VirtualSiteN { 3 } else { 1 };
    entries.iter().skip(2).step_by(step).copied()
}

/// Checks that the sites of every molecule type can be built in the order of their kinds
/// (`checkVsiteHierarchy`). As upstream, this overlooks a virtual site that is the first
/// atom of a `VirtualSiteN` (finding F-51); [`check_vsite_hierarchy_strict`] does not.
///
/// # Errors
/// `InvalidInput` when a site is built from one of the same or a later kind, when a
/// `VirtualSiteN` is built from any virtual site, or for lists that do not fit the topology.
pub fn check_vsite_hierarchy(mtop: &Mtop) -> GmxResult<()> {
    mtop.moltype.iter().try_for_each(|m| check_molecule(m, &mtop.ffparams.iparams, false))
}

/// As [`check_vsite_hierarchy`], but looks at all atoms of `VirtualSiteN`. Not in upstream.
///
/// # Errors
/// As [`check_vsite_hierarchy`].
pub fn check_vsite_hierarchy_strict(mtop: &Mtop) -> GmxResult<()> {
    mtop.moltype.iter().try_for_each(|m| check_molecule(m, &mtop.ffparams.iparams, true))
}

fn check_molecule(molt: &MolType, iparams: &[IParams], strict: bool) -> GmxResult<()> {
    let mut kind: Vec<Option<usize>> = vec![None; molt.atoms.atom.len()];
    let atom = |i: i32| {
        usize::try_from(i)
            .ok()
            .filter(|&i| i < molt.atoms.atom.len())
            .ok_or_else(|| bad("virtual site refers to an atom outside its molecule type"))
    };
    for (rank, &f) in VSITE_FUNCTIONS.iter().enumerate() {
        for site in split_sites(f, &molt.ilist, iparams)? {
            kind[atom(site[1])?] = Some(rank);
        }
    }
    for (rank, &f) in VSITE_FUNCTIONS.iter().enumerate() {
        for site in split_sites(f, &molt.ilist, iparams)? {
            for (place, i) in constructing(f, site).enumerate() {
                let from = kind[atom(i)?];
                if f == InteractionFunction::VirtualSiteN {
                    if from.is_none() || (place == 0 && !strict) {
                        continue;
                    }
                    return Err(bad(
                        "Constructing atoms for virtual site type VsiteN cannot be virtual sites",
                    ));
                }
                if from.is_some_and(|from| from >= rank) {
                    return Err(bad(
                        "Constructing atoms for virtual sites that are themselves virtual sites can only be from virtual sites with lower function types",
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Number of sites with a non-linear construction in the system, for which the virial
/// needs [`VsiteVirial::NonLinear`] (`countNonlinearVsites`).
#[must_use]
pub fn count_nonlinear_vsites(mtop: &Mtop) -> usize {
    let per_type = |molt: &MolType| -> usize {
        VSITE_FUNCTIONS
            .iter()
            .filter(|f| {
                !matches!(
                    f,
                    InteractionFunction::VirtualSite2
                        | InteractionFunction::VirtualSite3
                        | InteractionFunction::VirtualSiteN
                )
            })
            .map(|&f| molt.ilist[f].iatoms.len() / (1 + f.num_atoms()))
            .sum()
    };
    let block = |b: &gmx_topology::MolBlock| -> Option<usize> {
        let molt = mtop.moltype.get(usize::try_from(b.type_).ok()?)?;
        Some(usize::try_from(b.nmol).ok()? * per_type(molt))
    };
    mtop.molblock.iter().filter_map(block).sum()
}

/// Number of sites that are not in the same update group as their atoms; for
/// `VirtualSiteN` the number of such atoms (`countInterUpdategroupVsites`). Upstream applies
/// periodic boundary conditions to the sites when it is not zero.
///
/// `atom_to_group` has the update group of each atom for each molecule type; empty when
/// there are no update groups, and then all sites count. As upstream, this compares the
/// group of every site with the atoms of the first site of its kind in the molecule type
/// (finding F-50); [`count_inter_update_group_sites_exact`] looks at its own atoms.
///
/// # Errors
/// `InvalidInput` when lists, blocks and groups do not fit together.
pub fn count_inter_update_group_sites(
    mtop: &Mtop,
    atom_to_group: &[Vec<usize>],
) -> GmxResult<usize> {
    count_inter_group(mtop, atom_to_group, false)
}

/// As [`count_inter_update_group_sites`], but compares each site with its own atoms. Not
/// in upstream.
///
/// # Errors
/// As [`count_inter_update_group_sites`].
pub fn count_inter_update_group_sites_exact(
    mtop: &Mtop,
    atom_to_group: &[Vec<usize>],
) -> GmxResult<usize> {
    count_inter_group(mtop, atom_to_group, true)
}

fn count_inter_group(mtop: &Mtop, atom_to_group: &[Vec<usize>], exact: bool) -> GmxResult<usize> {
    let mut count = 0;
    for b in &mtop.molblock {
        let t = usize::try_from(b.type_).map_err(|_| bad("negative molecule type"))?;
        let nmol = usize::try_from(b.nmol).map_err(|_| bad("negative molecule count"))?;
        let molt = mtop
            .moltype
            .get(t)
            .ok_or_else(|| bad("molecule block refers to a missing molecule type"))?;
        let groups = if atom_to_group.is_empty() {
            None
        } else {
            Some(atom_to_group.get(t).ok_or_else(|| bad("no update groups for a molecule type"))?)
        };
        for f in VSITE_FUNCTIONS {
            let stride = 1 + f.num_atoms();
            let iatoms = &molt.ilist[f].iatoms;
            for entry in iatoms.chunks_exact(stride) {
                let inter = match groups {
                    None => true,
                    Some(groups) => {
                        let group = |i: i32| {
                            usize::try_from(i)
                                .ok()
                                .and_then(|i| groups.get(i))
                                .ok_or_else(|| bad("virtual site atom without an update group"))
                        };
                        let own = group(entry[1])?;
                        let mut inter = false;
                        let atoms = if exact { &entry[2..] } else { &iatoms[2..stride] };
                        for &i in atoms {
                            inter |= group(i)? != own;
                        }
                        inter
                    }
                };
                count += if inter { nmol } else { 0 };
            }
        }
    }
    Ok(count)
}

impl VirtualSites {
    /// The virtual sites of the given lists, for a system of `natoms` atoms. Check the
    /// topology with [`check_vsite_hierarchy`] first; the order of the sites within one
    /// kind is kept.
    ///
    /// # Errors
    /// `InvalidInput` for lists that refer to missing atoms or parameters, for a site
    /// that is its own constructing atom, or for one particle with two constructions.
    pub fn new(ilists: &InteractionLists, iparams: &[IParams], natoms: usize) -> GmxResult<Self> {
        let atom = |i: i32| {
            usize::try_from(i)
                .ok()
                .filter(|&i| i < natoms)
                .ok_or_else(|| bad("virtual site atom index out of range"))
        };
        let parameters = |t: i32| usize::try_from(t).ok().and_then(|t| iparams.get(t));
        let wrong = || bad("virtual site refers to parameters that are not a virtual site's");
        let mut out = Self::default();
        let mut seen = vec![false; natoms];
        for f in VSITE_FUNCTIONS {
            for e in split_sites(f, ilists, iparams)? {
                let av = atom(e[1])?;
                if std::mem::replace(&mut seen[av], true) {
                    return Err(bad("two constructions for one virtual site"));
                }
                if constructing(f, e).any(|i| i == e[1]) {
                    return Err(bad("virtual site constructed from itself"));
                }
                for i in constructing(f, e) {
                    out.num_atoms = out.num_atoms.max(atom(i)? + 1);
                }
                out.num_atoms = out.num_atoms.max(av + 1);
                if f == InteractionFunction::VirtualSiteN {
                    let mut at = Vec::with_capacity(e.len() / 3);
                    for part in e.chunks_exact(3) {
                        let Some(&IParams::VirtualSiteN { a, .. }) = parameters(part[0]) else {
                            return Err(wrong());
                        };
                        if part[1] != e[1] {
                            return Err(bad("parts of a virtual site name different particles"));
                        }
                        at.push((atom(part[2])?, a));
                    }
                    out.sites.push((av, Site::N { at }));
                    continue;
                }
                if f == InteractionFunction::VirtualSite1 {
                    // Has no parameters that matter.
                    out.sites.push((av, Site::One { i: atom(e[2])? }));
                    continue;
                }
                let Some(&IParams::VirtualSite { a, b, c, .. }) = parameters(e[0]) else {
                    return Err(wrong());
                };
                let two = || -> GmxResult<[usize; 2]> { Ok([atom(e[2])?, atom(e[3])?]) };
                let three =
                    || -> GmxResult<[usize; 3]> { Ok([atom(e[2])?, atom(e[3])?, atom(e[4])?]) };
                let four = || -> GmxResult<[usize; 4]> {
                    Ok([atom(e[2])?, atom(e[3])?, atom(e[4])?, atom(e[5])?])
                };
                let site = match f {
                    InteractionFunction::VirtualSite2 => Site::Two { at: two()?, a },
                    InteractionFunction::VirtualSite2FixedDistance => Site::TwoFd { at: two()?, a },
                    InteractionFunction::VirtualSite3 => Site::Three { at: three()?, a, b },
                    InteractionFunction::VirtualSite3FixedDistance => {
                        Site::ThreeFd { at: three()?, a, b }
                    }
                    InteractionFunction::VirtualSite3FixedAngleDistance => {
                        Site::ThreeFad { at: three()?, a, b }
                    }
                    InteractionFunction::VirtualSite3Outside => {
                        Site::ThreeOut { at: three()?, a, b, c }
                    }
                    InteractionFunction::VirtualSite4FixedDistance => {
                        Site::FourFd { at: four()?, a, b, c }
                    }
                    _ => Site::FourFdn { at: four()?, a, b, c },
                };
                out.sites.push((av, site));
            }
        }
        Ok(out)
    }

    /// Number of virtual sites.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    fn check(&self, lengths: &[usize]) -> GmxResult<()> {
        if lengths.iter().any(|&l| l < self.num_atoms) {
            return Err(bad("virtual sites: an array is shorter than the atoms they use"));
        }
        Ok(())
    }

    /// Sets the positions of the virtual sites. With `pbc` each site stays in the periodic
    /// image it was in.
    ///
    /// # Errors
    /// `InvalidInput` when `x` is too short.
    pub fn construct_positions(&self, x: &mut [RVec], pbc: Option<&Pbc>) -> GmxResult<()> {
        self.check(&[x.len()])?;
        for (av, site) in &self.sites {
            place(*av, site.position(x, pbc), x, pbc);
        }
        Ok(())
    }

    /// Sets the velocities of the virtual sites for the positions `x`.
    ///
    /// # Errors
    /// `InvalidInput` when an array is too short.
    pub fn construct_velocities(
        &self,
        x: &[RVec],
        v: &mut [RVec],
        pbc: Option<&Pbc>,
    ) -> GmxResult<()> {
        self.check(&[x.len(), v.len()])?;
        for (av, site) in &self.sites {
            v[*av] = site.velocity(x, v, pbc);
        }
        Ok(())
    }

    /// Sets positions and velocities of the virtual sites.
    ///
    /// # Errors
    /// `InvalidInput` when an array is too short.
    pub fn construct(&self, x: &mut [RVec], v: &mut [RVec], pbc: Option<&Pbc>) -> GmxResult<()> {
        self.check(&[x.len(), v.len()])?;
        for (av, site) in &self.sites {
            // A site is never one of its own atoms, so the order of the two is free.
            v[*av] = site.velocity(x, v, pbc);
            place(*av, site.position(x, pbc), x, pbc);
        }
        Ok(())
    }

    /// Moves the force on each virtual site to its constructing atoms and clears it
    /// (`spreadForces`).
    ///
    /// # Errors
    /// `InvalidInput` when an array is too short, `Range` when atoms are so far apart that
    /// their shift has no shift vector. The forces are partly spread in the latter case.
    pub fn spread_forces(
        &self,
        x: &[RVec],
        f: &mut [RVec],
        virial: VsiteVirial<'_>,
        pbc: Option<&Pbc>,
    ) -> GmxResult<()> {
        self.check(&[x.len(), f.len()])?;
        let mut dxdf = [[0.0_f32; 3]; 3];
        let mut out = match virial {
            VsiteVirial::None => Handling::None,
            VsiteVirial::Pbc(fshift) => {
                if fshift.len() < gmx_core::pbc::NUM_SHIFT_VECTORS {
                    return Err(bad("virtual sites: too few shift forces"));
                }
                Handling::Pbc(fshift)
            }
            VsiteVirial::NonLinear(virial) => {
                self.spread(x, f, &mut Handling::NonLinear(&mut dxdf), pbc)?;
                for i in 0..3 {
                    for j in 0..3 {
                        let part = -0.5_f64 * f64::from(dxdf[i][j]);
                        virial[i][j] = (f64::from(virial[i][j]) + part) as f32;
                    }
                }
                return Ok(());
            }
        };
        self.spread(x, f, &mut out, pbc)
    }

    /// Backwards, because sites of a higher kind can be built from those of a lower one.
    fn spread(
        &self,
        x: &[RVec],
        f: &mut [RVec],
        out: &mut Handling<'_>,
        pbc: Option<&Pbc>,
    ) -> GmxResult<()> {
        for rank in (0..VSITE_FUNCTIONS.len()).rev() {
            // Within one kind the order is that of the list.
            for (av, site) in self.sites.iter().filter(|(_, s)| s.rank() == rank) {
                site.spread(*av, x, f, out, pbc)?;
                f[*av] = [0.0; 3];
            }
        }
        Ok(())
    }
}

/// Stores a new position, in the same periodic image as the old one.
fn place(av: usize, new: RVec, x: &mut [RVec], pbc: Option<&Pbc>) {
    let old = x[av];
    x[av] = new;
    if let Some(pbc) = pbc {
        let (dx, shift) = pbc.dx_aiuc(new, old);
        if shift != CENTRAL_SHIFT_INDEX as i32 {
            x[av] = each(|d| old[d] + dx[d]);
        }
    }
}

enum Handling<'a> {
    None,
    Pbc(&'a mut [RVec]),
    NonLinear(&'a mut Matrix3),
}

impl Handling<'_> {
    /// Adds shift forces if any of the shifts is not the central one. `parts` has a shift
    /// index and the force that goes to it, in order.
    fn add_shift_forces<const N: usize>(&mut self, parts: [(i32, RVec); N]) -> GmxResult<()> {
        let Self::Pbc(fshift) = self else { return Ok(()) };
        if parts.iter().all(|&(s, _)| s == CENTRAL_SHIFT_INDEX as i32) {
            return Ok(());
        }
        for (shift, force) in parts {
            let to = usize::try_from(shift)
                .ok()
                .and_then(|s| fshift.get_mut(s))
                .ok_or_else(|| GmxError::Range("virtual site: shift without a vector".into()))?;
            for d in 0..3 {
                to[d] += force[d];
            }
        }
        Ok(())
    }
}

fn negative(a: RVec) -> RVec {
    each(|d| -a[d])
}

fn add_to(f: &mut RVec, a: RVec) {
    for d in 0..3 {
        f[d] += a[d];
    }
}

impl Site {
    /// Position in [`VSITE_FUNCTIONS`].
    fn rank(&self) -> usize {
        match self {
            Self::One { .. } => 0,
            Self::Two { .. } => 1,
            Self::TwoFd { .. } => 2,
            Self::Three { .. } => 3,
            Self::ThreeFd { .. } => 4,
            Self::ThreeFad { .. } => 5,
            Self::ThreeOut { .. } => 6,
            Self::FourFd { .. } => 7,
            Self::FourFdn { .. } => 8,
            Self::N { .. } => 9,
        }
    }

    /// The position (`constr_vsite*` with `VSiteCalculatePosition::Yes`).
    fn position(&self, x: &[RVec], pbc: Option<&Pbc>) -> RVec {
        let diff = |i: usize, j: usize| difference(pbc, x[i], x[j]).0;
        match *self {
            Self::One { i } => x[i],
            Self::Two { at: [i, j], a } => {
                if pbc.is_some() {
                    let dx = diff(j, i);
                    each(|d| x[i][d] + a * dx[d])
                } else {
                    let b = 1.0_f32 - a;
                    each(|d| b * x[i][d] + a * x[j][d])
                }
            }
            Self::TwoFd { at: [i, j], a } => {
                let xij = diff(j, i);
                let b = a * inverse_norm(xij);
                each(|d| x[i][d] + b * xij[d])
            }
            Self::Three { at: [i, j, k], a, b } => {
                if pbc.is_some() {
                    let (dxj, dxk) = (diff(j, i), diff(k, i));
                    each(|d| x[i][d] + a * dxj[d] + b * dxk[d])
                } else {
                    let c = 1.0_f32 - a - b;
                    each(|d| c * x[i][d] + a * x[j][d] + b * x[k][d])
                }
            }
            Self::ThreeFd { at: [i, j, k], a, b } => {
                let (xij, xjk) = (diff(j, i), diff(k, j));
                // From i to a point on the line jk.
                let temp = each(|d| xij[d] + a * xjk[d]);
                let c = b * inverse_norm(temp);
                each(|d| x[i][d] + c * temp[d])
            }
            Self::ThreeFad { at: [i, j, k], a, b } => {
                let (xij, xjk) = (diff(j, i), diff(k, j));
                let invdij = inverse_norm(xij);
                let c1 = invdij * invdij * iprod(xij, xjk);
                let xp = each(|d| xjk[d] - c1 * xij[d]);
                let a1 = a * invdij;
                let b1 = b * inverse_norm(xp);
                each(|d| x[i][d] + a1 * xij[d] + b1 * xp[d])
            }
            Self::ThreeOut { at: [i, j, k], a, b, c } => {
                let (xij, xik) = (diff(j, i), diff(k, i));
                let temp = cprod(xij, xik);
                each(|d| x[i][d] + a * xij[d] + b * xik[d] + c * temp[d])
            }
            Self::FourFd { at: [i, j, k, l], a, b, c } => {
                let (xij, xjk, xjl) = (diff(j, i), diff(k, j), diff(l, j));
                // From i to a point on the plane jkl.
                let temp = each(|m| xij[m] + a * xjk[m] + b * xjl[m]);
                let d = c * inverse_norm(temp);
                each(|m| x[i][m] + d * temp[m])
            }
            Self::FourFdn { at: [i, j, k, l], a, b, c } => {
                let (xij, xik, xil) = (diff(j, i), diff(k, i), diff(l, i));
                let rja = each(|m| a * xik[m] - xij[m]);
                let rjb = each(|m| b * xil[m] - xij[m]);
                let rm = cprod(rja, rjb);
                let d = c * inverse_norm(rm);
                each(|m| x[i][m] + d * rm[m])
            }
            Self::N { ref at } => {
                // The weight of the first atom is what the others leave of one.
                let x1 = x[at[0].0];
                let mut dsum = [0.0_f64; 3];
                for &(i, a) in &at[1..] {
                    let dx = difference(pbc, x[i], x1).0;
                    for d in 0..3 {
                        dsum[d] += f64::from(a * dx[d]);
                    }
                }
                each(|d| (f64::from(x1[d]) + dsum[d]) as f32)
            }
        }
    }

    /// The velocity (`constr_vsite*` with `VSiteCalculateVelocity::Yes`).
    fn velocity(&self, x: &[RVec], v: &[RVec], pbc: Option<&Pbc>) -> RVec {
        let diff = |i: usize, j: usize| difference(pbc, x[i], x[j]).0;
        let vdiff = |i: usize, j: usize| sub(v[i], v[j]);
        match *self {
            Self::One { i } => v[i],
            Self::Two { at: [i, j], a } => {
                let b = 1.0_f32 - a;
                each(|d| b * v[i][d] + a * v[j][d])
            }
            Self::TwoFd { at: [i, j], a } => {
                let xij = diff(j, i);
                let inv = inverse_norm(xij);
                let b = a * inv;
                let vij = vdiff(j, i);
                let dot = iprod(vij, xij);
                each(|d| v[i][d] + b * (vij[d] - xij[d] * dot * inv * inv))
            }
            Self::Three { at: [i, j, k], a, b } => {
                let c = 1.0_f32 - a - b;
                each(|d| c * v[i][d] + a * v[j][d] + b * v[k][d])
            }
            Self::ThreeFd { at: [i, j, k], a, b } => {
                let (xij, xjk) = (diff(j, i), diff(k, j));
                let temp = each(|d| xij[d] + a * xjk[d]);
                let inv = inverse_norm(temp);
                let c = b * inv;
                let (vij, vjk) = (vdiff(j, i), vdiff(k, j));
                let temp_v = each(|d| vij[d] + a * vjk[d]);
                let dot = iprod(temp, temp_v);
                each(|d| v[i][d] + c * (temp_v[d] - temp[d] * dot * inv * inv))
            }
            Self::ThreeFad { at: [i, j, k], a, b } => {
                let (xij, xjk) = (diff(j, i), diff(k, j));
                let invdij = inverse_norm(xij);
                let xij_xjk = iprod(xij, xjk);
                let c1 = invdij * invdij * xij_xjk;
                let xp = each(|d| xjk[d] - c1 * xij[d]);
                let a1 = a * invdij;
                let inv_xp = inverse_norm(xp);
                let b1 = b * inv_xp;
                let (vij, vjk) = (vdiff(j, i), vdiff(k, j));
                let mixed = iprod(vij, xjk) + iprod(xij, vjk);
                let xij_vij = iprod(xij, vij);
                let inv2 = invdij * invdij;
                let vp = each(|d| {
                    vjk[d]
                        - xij[d] * inv2 * (mixed - inv2 * xij_xjk * xij_vij * 2.0)
                        - vij[d] * xij_xjk * inv2
                });
                let xp_vp = iprod(xp, vp);
                each(|d| {
                    v[i][d]
                        + a1 * (vij[d] - xij[d] * xij_vij * invdij * invdij)
                        + b1 * (vp[d] - xp[d] * xp_vp * inv_xp * inv_xp)
                })
            }
            Self::ThreeOut { at: [i, j, k], a, b, c } => {
                let (xij, xik) = (diff(j, i), diff(k, i));
                let (vij, vik) = (vdiff(j, i), vdiff(k, i));
                let (temp1, temp2) = (cprod(vij, xik), cprod(xij, vik));
                each(|d| v[i][d] + a * vij[d] + b * vik[d] + c * (temp1[d] + temp2[d]))
            }
            Self::FourFd { at: [i, j, k, l], a, b, c } => {
                let (xij, xjk, xjl) = (diff(j, i), diff(k, j), diff(l, j));
                let temp = each(|m| xij[m] + a * xjk[m] + b * xjl[m]);
                let inv = inverse_norm(temp);
                let d = c * inv;
                let (vij, vjk, vjl) = (vdiff(j, i), vdiff(k, j), vdiff(l, j));
                let vm = each(|m| vij[m] + a * vjk[m] + b * vjl[m]);
                let dot = iprod(vm, temp);
                each(|m| v[i][m] + d * (vm[m] - temp[m] * dot * inv * inv))
            }
            Self::FourFdn { at: [i, j, k, l], a, b, c } => {
                let (xij, xik, xil) = (diff(j, i), diff(k, i), diff(l, i));
                let rja = each(|m| a * xik[m] - xij[m]);
                let rjb = each(|m| b * xil[m] - xij[m]);
                let rm = cprod(rja, rjb);
                let inv = inverse_norm(rm);
                let d = c * inv;
                let (vij, vik, vil) = (vdiff(j, i), vdiff(k, i), vdiff(l, i));
                let vja = each(|m| a * vik[m] - vij[m]);
                let vjb = each(|m| b * vil[m] - vij[m]);
                let (temp1, temp2) = (cprod(vja, rjb), cprod(rja, vjb));
                let vm = each(|m| temp1[m] + temp2[m]);
                let dot = iprod(rm, vm);
                each(|m| v[i][m] + d * (vm[m] - rm[m] * dot * inv * inv))
            }
            Self::N { ref at } => {
                let v1 = v[at[0].0];
                let mut dvsum = [0.0_f64; 3];
                for &(i, a) in &at[1..] {
                    let dv = sub(v[i], v1);
                    for d in 0..3 {
                        dvsum[d] += f64::from(a * dv[d]);
                    }
                }
                each(|d| (f64::from(v1[d]) + dvsum[d]) as f32)
            }
        }
    }

    /// Adds the force on the site to its atoms (`spread_vsite*`).
    fn spread(
        &self,
        av: usize,
        x: &[RVec],
        f: &mut [RVec],
        out: &mut Handling<'_>,
        pbc: Option<&Pbc>,
    ) -> GmxResult<()> {
        const CENTRAL: i32 = CENTRAL_SHIFT_INDEX as i32;
        let diff = |i: usize, j: usize| difference(pbc, x[i], x[j]);
        let fv = f[av];
        match *self {
            Self::One { i } => add_to(&mut f[i], fv),
            Self::Two { at: [i, j], a } => {
                let wi = 1.0_f32 - a;
                let fi = each(|d| wi * fv[d]);
                let fj = each(|d| a * fv[d]);
                add_to(&mut f[i], fi);
                add_to(&mut f[j], fj);
                if matches!(out, Handling::Pbc(_)) {
                    let (siv, sij) = (diff(i, av).1, diff(i, j).1);
                    out.add_shift_forces([
                        (siv, fv),
                        (CENTRAL, negative(fi)),
                        (sij, negative(fj)),
                    ])?;
                }
            }
            Self::TwoFd { at: [i, j], a } => {
                let (xij, sji) = diff(j, i);
                let inv = inverse_norm(xij);
                let b = a * inv;
                let fproj = iprod(xij, fv) * inv * inv;
                let fj = each(|d| b * (fv[d] - fproj * xij[d]));
                let fi = each(|d| fv[d] - fj[d]);
                add_to(&mut f[i], fi);
                add_to(&mut f[j], fj);
                if matches!(out, Handling::Pbc(_)) {
                    let svi = diff(av, i).1;
                    out.add_shift_forces([(svi, negative(fv)), (CENTRAL, fi), (sji, fj)])?;
                }
                if let Handling::NonLinear(dxdf) = out {
                    let xiv = diff(av, i).0;
                    for p in 0..3 {
                        for q in 0..3 {
                            dxdf[p][q] += -xiv[p] * fv[q] + xij[p] * fj[q];
                        }
                    }
                }
            }
            Self::Three { at: [i, j, k], a, b } => {
                let wi = 1.0_f32 - a - b;
                let fi = each(|d| wi * fv[d]);
                let fj = each(|d| a * fv[d]);
                let fk = each(|d| b * fv[d]);
                add_to(&mut f[i], fi);
                add_to(&mut f[j], fj);
                add_to(&mut f[k], fk);
                if matches!(out, Handling::Pbc(_)) {
                    let (siv, sij, sik) = (diff(i, av).1, diff(i, j).1, diff(i, k).1);
                    out.add_shift_forces([
                        (siv, fv),
                        (CENTRAL, negative(fi)),
                        (sij, negative(fj)),
                        (sik, negative(fk)),
                    ])?;
                }
            }
            Self::ThreeFd { at: [i, j, k], a, b } => {
                let ((xij, sji), (xjk, skj)) = (diff(j, i), diff(k, j));
                let xix = each(|d| xij[d] + a * xjk[d]);
                let inv = inverse_norm(xix);
                let c = b * inv;
                let fproj = iprod(xix, fv) * inv * inv;
                let temp = each(|d| c * (fv[d] - fproj * xix[d]));
                let a1 = 1.0_f32 - a;
                let fk = each(|d| a * temp[d]);
                add_to(&mut f[i], each(|d| fv[d] - temp[d]));
                add_to(&mut f[j], each(|d| a1 * temp[d]));
                add_to(&mut f[k], fk);
                if matches!(out, Handling::Pbc(_)) {
                    let svi = diff(av, i).1;
                    let rest = 1.0_f32 + a;
                    out.add_shift_forces([
                        (svi, negative(fv)),
                        (CENTRAL, each(|d| fv[d] - rest * temp[d])),
                        (sji, temp),
                        (skj, fk),
                    ])?;
                }
                if let Handling::NonLinear(dxdf) = out {
                    let xiv = diff(av, i).0;
                    for p in 0..3 {
                        for q in 0..3 {
                            dxdf[p][q] += -xiv[p] * fv[q] + xix[p] * temp[q];
                        }
                    }
                }
            }
            Self::ThreeFad { at: [i, j, k], a, b } => {
                let ((xij, sji), (xjk, skj)) = (diff(j, i), diff(k, j));
                let invdij = inverse_norm(xij);
                let invdij2 = invdij * invdij;
                let c1 = iprod(xij, xjk) * invdij2;
                // In the plane ijk, perpendicular to ij.
                let xperp = each(|d| xjk[d] - c1 * xij[d]);
                let invdp = inverse_norm(xperp);
                let a1 = a * invdij;
                let b1 = b * invdp;
                let fproj = iprod(xij, fv) * invdij2;
                let along_perp = iprod(xperp, fv) * invdp * invdp;
                let b1_fproj = b1 * fproj;
                let f3 = each(|d| b1_fproj * xperp[d]);
                let without_ij = each(|d| fv[d] - fproj * xij[d]);
                let f1 = each(|d| without_ij[d] * a1);
                let f2 = each(|d| (without_ij[d] - along_perp * xperp[d]) * b1);
                let c2 = 1.0_f32 + c1;
                add_to(&mut f[i], each(|d| fv[d] - f1[d] + c1 * f2[d] + f3[d]));
                add_to(&mut f[j], each(|d| f1[d] - c2 * f2[d] - f3[d]));
                add_to(&mut f[k], f2);
                if matches!(out, Handling::Pbc(_)) {
                    let svi = diff(av, i).1;
                    let rest = 1.0_f32 - c1;
                    out.add_shift_forces([
                        (svi, negative(fv)),
                        (CENTRAL, each(|d| fv[d] - f1[d] - rest * f2[d] + f3[d])),
                        (sji, each(|d| f1[d] - c1 * f2[d] - f3[d])),
                        (skj, f2),
                    ])?;
                }
                if let Handling::NonLinear(dxdf) = out {
                    let xiv = diff(av, i).0;
                    let rest = 1.0_f32 - c2;
                    for p in 0..3 {
                        for q in 0..3 {
                            // xik = xij + xjk, so xij times f2 is added.
                            dxdf[p][q] += -xiv[p] * fv[q]
                                + xij[p] * (f1[q] + rest * f2[q] - f3[q])
                                + xjk[p] * f2[q];
                        }
                    }
                }
            }
            Self::ThreeOut { at: [i, j, k], a, b, c } => {
                let ((xij, sji), (xik, ski)) = (diff(j, i), diff(k, i));
                let cf = each(|d| c * fv[d]);
                let fj = [
                    a * fv[0] - xik[2] * cf[1] + xik[1] * cf[2],
                    xik[2] * cf[0] + a * fv[1] - xik[0] * cf[2],
                    -xik[1] * cf[0] + xik[0] * cf[1] + a * fv[2],
                ];
                let fk = [
                    b * fv[0] + xij[2] * cf[1] - xij[1] * cf[2],
                    -xij[2] * cf[0] + b * fv[1] + xij[0] * cf[2],
                    xij[1] * cf[0] - xij[0] * cf[1] + b * fv[2],
                ];
                let fi = each(|d| fv[d] - fj[d] - fk[d]);
                add_to(&mut f[i], fi);
                add_to(&mut f[j], fj);
                add_to(&mut f[k], fk);
                if matches!(out, Handling::Pbc(_)) {
                    let svi = diff(av, i).1;
                    out.add_shift_forces([
                        (svi, negative(fv)),
                        (CENTRAL, fi),
                        (sji, fj),
                        (ski, fk),
                    ])?;
                }
                if let Handling::NonLinear(dxdf) = out {
                    let xiv = diff(av, i).0;
                    for p in 0..3 {
                        for q in 0..3 {
                            dxdf[p][q] += -xiv[p] * fv[q] + xij[p] * fj[q] + xik[p] * fk[q];
                        }
                    }
                }
            }
            Self::FourFd { at: [i, j, k, l], a, b, c } => {
                let ((xij, sji), (xjk, skj), (xjl, slj)) = (diff(j, i), diff(k, j), diff(l, j));
                let xix = each(|m| xij[m] + a * xjk[m] + b * xjl[m]);
                let inv = inverse_norm(xix);
                let d = c * inv;
                let fproj = iprod(xix, fv) * inv * inv;
                let temp = each(|m| d * (fv[m] - fproj * xix[m]));
                let a1 = 1.0_f32 - a - b;
                let fk = each(|m| a * temp[m]);
                let fl = each(|m| b * temp[m]);
                add_to(&mut f[i], each(|m| fv[m] - temp[m]));
                add_to(&mut f[j], each(|m| a1 * temp[m]));
                add_to(&mut f[k], fk);
                add_to(&mut f[l], fl);
                if matches!(out, Handling::Pbc(_)) {
                    let svi = diff(av, i).1;
                    let rest = 1.0_f32 + a + b;
                    out.add_shift_forces([
                        (svi, negative(fv)),
                        (CENTRAL, each(|m| fv[m] - rest * temp[m])),
                        (sji, temp),
                        (skj, fk),
                        (slj, fl),
                    ])?;
                }
                if let Handling::NonLinear(dxdf) = out {
                    let xiv = diff(av, i).0;
                    for p in 0..3 {
                        for q in 0..3 {
                            dxdf[p][q] += -xiv[p] * fv[q] + xix[p] * temp[q];
                        }
                    }
                }
            }
            Self::FourFdn { at: [i, j, k, l], a, b, c } => {
                let ((xij, sij), (xik, sik), (xil, sil)) = (diff(j, i), diff(k, i), diff(l, i));
                let ra = each(|m| a * xik[m]);
                let rb = each(|m| b * xil[m]);
                let (rja, rjb, rab) = (sub(ra, xij), sub(rb, xij), sub(rb, ra));
                let rm = cprod(rja, rjb);
                let invrm = inverse_norm(rm);
                let denom = invrm * invrm;
                let cf = each(|m| c * invrm * fv[m]);

                let rt = cprod(rm, rab);
                let rt = each(|m| rt[m] * denom);
                let fj = [
                    (-rm[0] * rt[0]) * cf[0]
                        + (rab[2] - rm[1] * rt[0]) * cf[1]
                        + (-rab[1] - rm[2] * rt[0]) * cf[2],
                    (-rab[2] - rm[0] * rt[1]) * cf[0]
                        + (-rm[1] * rt[1]) * cf[1]
                        + (rab[0] - rm[2] * rt[1]) * cf[2],
                    (rab[1] - rm[0] * rt[2]) * cf[0]
                        + (-rab[0] - rm[1] * rt[2]) * cf[1]
                        + (-rm[2] * rt[2]) * cf[2],
                ];

                let scale = denom * a;
                let rt = cprod(rjb, rm);
                let rt = each(|m| rt[m] * scale);
                let fk = [
                    (-rm[0] * rt[0]) * cf[0]
                        + (-a * rjb[2] - rm[1] * rt[0]) * cf[1]
                        + (a * rjb[1] - rm[2] * rt[0]) * cf[2],
                    (a * rjb[2] - rm[0] * rt[1]) * cf[0]
                        + (-rm[1] * rt[1]) * cf[1]
                        + (-a * rjb[0] - rm[2] * rt[1]) * cf[2],
                    (-a * rjb[1] - rm[0] * rt[2]) * cf[0]
                        + (a * rjb[0] - rm[1] * rt[2]) * cf[1]
                        + (-rm[2] * rt[2]) * cf[2],
                ];

                let scale = denom * b;
                let rt = cprod(rm, rja);
                let rt = each(|m| rt[m] * scale);
                let fl = [
                    (-rm[0] * rt[0]) * cf[0]
                        + (b * rja[2] - rm[1] * rt[0]) * cf[1]
                        + (-b * rja[1] - rm[2] * rt[0]) * cf[2],
                    (-b * rja[2] - rm[0] * rt[1]) * cf[0]
                        + (-rm[1] * rt[1]) * cf[1]
                        + (b * rja[0] - rm[2] * rt[1]) * cf[2],
                    (b * rja[1] - rm[0] * rt[2]) * cf[0]
                        + (-b * rja[0] - rm[1] * rt[2]) * cf[1]
                        + (-rm[2] * rt[2]) * cf[2],
                ];

                let fi = each(|m| fv[m] - fj[m] - fk[m] - fl[m]);
                add_to(&mut f[i], fi);
                add_to(&mut f[j], fj);
                add_to(&mut f[k], fk);
                add_to(&mut f[l], fl);
                if matches!(out, Handling::Pbc(_)) {
                    let svi = diff(av, i).1;
                    out.add_shift_forces([
                        (svi, negative(fv)),
                        (CENTRAL, fi),
                        (sij, fj),
                        (sik, fk),
                        (sil, fl),
                    ])?;
                }
                if let Handling::NonLinear(dxdf) = out {
                    let xiv = diff(av, i).0;
                    for p in 0..3 {
                        for q in 0..3 {
                            dxdf[p][q] +=
                                -xiv[p] * fv[q] + xij[p] * fj[q] + xik[p] * fk[q] + xil[p] * fl[q];
                        }
                    }
                }
            }
            Self::N { ref at } => {
                for &(i, a) in at {
                    let siv = diff(i, av).1;
                    let fi = each(|d| a * fv[d]);
                    add_to(&mut f[i], fi);
                    out.add_shift_forces([(siv, fi), (CENTRAL, negative(fi))])?;
                }
            }
        }
        Ok(())
    }
}
