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
// Ported from: src/gromacs/mdlib/lincs.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/constr.cpp @ ee69e670 (make_at2con)
// Ported from: src/gromacs/mdlib/constraintrange.cpp @ ee69e670

//! LINCS (`lincs.cpp`): distance constraints by expanding the inverse of the constraint
//! coupling matrix.
//!
//! [`Lincs`] is made once from the topology, [`Lincs::set_constraints`] fills it for a
//! list of constraints, [`Lincs::constrain_positions`] resets the lengths after a position
//! update and [`Lincs::project`] removes the components along the constraints from
//! velocities, derivatives or forces.
//!
//! This is the plain C++ path of upstream for one task (`ntask == 1`), without domain
//! decomposition. The arithmetic is single precision in the upstream order. Upstream's
//! SIMD path uses fused operations and an approximate reciprocal square root, so its
//! results differ from these in the last bits.
//!
//! Warnings are returned as data ([`LincsReport`]); upstream prints them.

use gmx_core::pbc::Pbc;
use gmx_core::units::{DEG2RAD, RAD2DEG};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_parallel::Team;
use gmx_topology::{IParams, InteractionFunction, MolBlock, MolType, Mtop};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// What [`Lincs::project`] constrains (`ConstraintVariable` without the positions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LincsVariable {
    /// A mass-weighted derivative of the coordinates, such as velocities.
    Derivative,
    /// As [`Self::Derivative`], but only the flexible constraints are applied.
    DerivativeFlexibleOnly,
    /// Forces: not mass-weighted.
    Force,
}

/// Run parameters LINCS reads from the input record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LincsOptions {
    /// Whether free-energy perturbation is on (`efep != No`).
    pub fep: bool,
    /// The time step `delta_t` (ps), for dH/dλ.
    pub delta_t: f64,
    /// `LincsWarnAngle`: rotation of a constraint (degrees) above which to warn.
    pub warn_angle: f32,
    /// `maxwarn`: more warnings than this in total are an error. `i32::MAX` turns the
    /// list of warnings off, but not the check that LINCS succeeded.
    pub max_warn: i32,
}

/// How well the constraints are satisfied (`LincsDeviations`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LincsDeviations {
    /// Largest relative deviation of a length.
    pub max_deviation: f32,
    /// Sum of the squared relative deviations.
    pub sum_squared_deviation: f32,
    /// Atoms of the constraint with the largest deviation; none when nothing deviates.
    pub max_atoms: Option<[usize; 2]>,
    /// Number of constraints.
    pub num_constraints: usize,
}

impl LincsDeviations {
    /// Root mean square relative deviation.
    #[must_use]
    pub fn rms(&self) -> f32 {
        (self.sum_squared_deviation / self.num_constraints as f32).sqrt()
    }
}

/// A constraint that rotated too much in one step (`lincs_warning`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LincsWarning {
    /// The two atoms.
    pub atoms: [usize; 2],
    /// Rotation angle in degrees.
    pub angle: f32,
    /// Length before the step.
    pub previous: f32,
    /// Length after LINCS.
    pub current: f32,
    /// Length it should have.
    pub constraint: f32,
}

/// What LINCS needs to know about constraints, in their order.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Matrix<'a> {
    pub(crate) atoms: &'a [[usize; 2]],
    pub(crate) lengths: &'a [f32],
    /// One over the root of the sum of the inverse masses.
    pub(crate) scale: &'a [f32],
    /// Where the couplings of each constraint start, and the end of the last.
    pub(crate) ranges: &'a [usize],
    pub(crate) coupled: &'a [usize],
    pub(crate) factors: &'a [f32],
    pub(crate) iterations: usize,
    pub(crate) order: usize,
}

/// Outcome of [`Lincs::constrain_positions`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LincsReport {
    /// Whether every length ended within half of its reference; false means that the
    /// caller must stop. Only checked when a constraint rotated too much.
    pub ok: bool,
    /// Whether any constraint rotated more than the warning angle.
    pub warn: bool,
    /// Deviations after constraining, when asked for or when `warn` is set.
    pub deviations: Option<LincsDeviations>,
    /// The constraints that rotated too much; empty when warnings are off.
    pub warnings: Vec<LincsWarning>,
}

/// Data of the LINCS algorithm (`Lincs`).
#[derive(Debug, Clone)]
pub struct Lincs {
    num_flexible: usize,
    num_in_triangles: usize,
    has_mass_perturbed_atoms: bool,
    n_iter: usize,
    n_order: usize,
    /// λ for which the masses in `blc` and `blmf` were set (`matlam`).
    matlam: f32,
    atoms: Vec<[usize; 2]>,
    bllen0: Vec<f32>,
    ddist: Vec<f32>,
    bllen: Vec<f32>,
    /// 1/sqrt(1/m1 + 1/m2) and the same with unit masses.
    blc: Vec<f32>,
    blc1: Vec<f32>,
    /// Ranges into `blbnb`, `blmf`: the constraints coupled to each constraint.
    blnr: Vec<usize>,
    blbnb: Vec<usize>,
    blmf: Vec<f32>,
    blmf1: Vec<f32>,
    /// Constraints in triangles, with the couplings that belong to a triangle as bits.
    triangle: Vec<usize>,
    tri_bits: Vec<u32>,
    /// Rows of constraints that share no atom or coupling with others, and whose atoms lie
    /// between those of the rows before and after.
    groups: Vec<Group>,
    team: Arc<Team>,
    work: Work,
    warn_count: i32,
    rms_deviation: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Default)]
struct Work {
    r: Vec<RVec>,
    blcc: Vec<f32>,
    rhs1: Vec<f32>,
    rhs2: Vec<f32>,
    sol: Vec<f32>,
    mlambda: Vec<f32>,
}

/// Constraints and the atoms between the first and the last of theirs.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Group {
    constraints: Range<usize>,
    atoms: Range<usize>,
}

/// Fewest constraints that are worth handing to another thread.
const MIN_GROUP: usize = 64;

/// Cuts the constraints into groups that can be solved one without the other. A molecule whose
/// constraints are all connected cannot be cut; with constraints for bonds to hydrogen only,
/// nearly every place will do.
fn independent_groups(atoms: &[[usize; 2]], blnr: &[usize], blbnb: &[usize]) -> Vec<Group> {
    // The first atom of all constraints from each one on.
    let mut first_atom = vec![usize::MAX; atoms.len() + 1];
    for (b, &[i, j]) in atoms.iter().enumerate().rev() {
        first_atom[b] = first_atom[b + 1].min(i).min(j);
    }
    let mut groups = Vec::new();
    let (mut start, mut last_coupled, mut end_atom) = (0, 0, 0);
    for (b, &[i, j]) in atoms.iter().enumerate() {
        // Couplings are sorted.
        last_coupled = blbnb[blnr[b]..blnr[b + 1]].last().copied().unwrap_or(0).max(last_coupled);
        end_atom = end_atom.max(i + 1).max(j + 1);
        let last = b + 1 == atoms.len();
        let cut = last_coupled <= b && end_atom <= first_atom[b + 1];
        if last || cut && b + 1 - start >= MIN_GROUP {
            let group = Group { constraints: start..b + 1, atoms: first_atom[start]..end_atom };
            groups.push(group);
            start = b + 1;
        }
    }
    groups
}

/// A group of constraints with its part of all arrays.
struct Part<'a> {
    n_order: usize,
    /// Index of the first constraint, and of the first atom of the arrays that change.
    first: usize,
    first_atom: usize,
    atoms: &'a [[usize; 2]],
    bllen: &'a [f32],
    blc: &'a [f32],
    /// One more than constraints; places in `blbnb`.
    blnr: &'a [usize],
    /// All couplings, and factors only for those of the group.
    blbnb: &'a [usize],
    blmf: &'a [f32],
    triangle: &'a [usize],
    tri_bits: &'a [u32],
    r: &'a mut [RVec],
    blcc: &'a mut [f32],
    rhs1: &'a mut [f32],
    rhs2: &'a mut [f32],
    sol: &'a mut [f32],
    mlambda: &'a mut [f32],
}

/// What all groups need to constrain positions.
struct PositionInput<'a> {
    n_iter: usize,
    invmass: &'a [f32],
    x: &'a [RVec],
    pbc: Option<&'a Pbc>,
    /// Square of the cosine of the angle above which to warn.
    wfac: f32,
    invdt: f32,
}

/// Takes the first `n` elements away from `slice`.
fn take<'a, T>(slice: &mut &'a mut [T], n: usize) -> &'a mut [T] {
    let (head, tail) = std::mem::take(slice).split_at_mut(n);
    *slice = tail;
    head
}

impl Part<'_> {
    /// `lincs_matrix_expand`: adds the matrix expansion applied to `rhs1` to `sol`.
    fn matrix_expand(&mut self) {
        let couplings = self.blnr[0];
        for _ in 0..self.n_order {
            for b in 0..self.atoms.len() {
                let range = self.blnr[b]..self.blnr[b + 1];
                let factors = &self.blcc[range.start - couplings..range.end - couplings];
                let mut mvb = 0.0_f32;
                for (c, &k) in factors.iter().zip(&self.blbnb[range]) {
                    mvb += c * self.rhs1[k - self.first];
                }
                self.rhs2[b] = mvb;
                self.sol[b] += mvb;
            }
            std::mem::swap(&mut self.rhs1, &mut self.rhs2);
        }
        if self.triangle.is_empty() {
            return;
        }
        // Extra recursions for the constraints in rigid triangles only, because these can
        // produce eigenvalues around 0.7, against about 0.4 for bond constraints.
        for _ in 0..self.n_order {
            for (&b, &bits) in self.triangle.iter().zip(self.tri_bits) {
                let b = b - self.first;
                let range = self.blnr[b]..self.blnr[b + 1];
                let mut mvb = 0.0_f32;
                for (i, n) in range.enumerate() {
                    if bits & (1 << i) != 0 {
                        mvb += self.blcc[n - couplings] * self.rhs1[self.blbnb[n] - self.first];
                    }
                }
                self.rhs2[b] = mvb;
                self.sol[b] += mvb;
            }
            std::mem::swap(&mut self.rhs1, &mut self.rhs2);
        }
    }

    /// The sparse LINCS matrix for the current directions.
    fn build_matrix(&mut self) {
        let couplings = self.blnr[0];
        for b in 0..self.atoms.len() {
            for n in self.blnr[b]..self.blnr[b + 1] {
                self.blcc[n - couplings] =
                    self.blmf[n - couplings] * iprod(self.r[b], self.r[self.blbnb[n] - self.first]);
            }
        }
    }

    /// `lincs_update_atoms`: moves the atoms along the constraint directions. `x` begins with
    /// the first atom of the group.
    fn update_atoms(&self, pre_factor: f32, fac: &[f32], invmass: Option<&[f32]>, x: &mut [RVec]) {
        for ((&[i, j], &fac), r) in self.atoms.iter().zip(fac).zip(&*self.r) {
            let mvb = pre_factor * fac;
            let (im1, im2) = invmass.map_or((1.0, 1.0), |m| (m[i], m[j]));
            let (i, j) = (i - self.first_atom, j - self.first_atom);
            for d in 0..3 {
                let tmp = r[d] * mvb;
                x[i][d] -= tmp * im1;
                x[j][d] += tmp * im2;
            }
        }
    }

    /// `do_lincs` without the virial. `xprime` and `v` begin with the first atom of the group.
    /// Returns whether a constraint rotated too much.
    fn constrain(
        &mut self,
        input: &PositionInput<'_>,
        xprime: &mut [RVec],
        v: Option<&mut [RVec]>,
    ) -> bool {
        let PositionInput { invmass, x, pbc, wfac, .. } = *input;
        for (b, &[i, j]) in self.atoms.iter().enumerate() {
            let dx = displacement(pbc, x[i], x[j]);
            let rlen = invsqrt(iprod(dx, dx));
            let r = [rlen * dx[0], rlen * dx[1], rlen * dx[2]];
            self.r[b] = r;
            let [i, j] = [i - self.first_atom, j - self.first_atom];
            let dxp = displacement(pbc, xprime[i], xprime[j]);
            let mvb = self.blc[b] * (iprod(r, dxp) - self.bllen[b]);
            self.rhs1[b] = mvb;
            self.sol[b] = mvb;
        }
        self.build_matrix();
        self.matrix_expand();
        for b in 0..self.atoms.len() {
            self.mlambda[b] = self.blc[b] * self.sol[b];
        }
        self.update_atoms(1.0, self.mlambda, Some(invmass), xprime);

        // Correction for centripetal effects.
        let mut warn = false;
        for _ in 0..input.n_iter {
            for (b, &[i, j]) in self.atoms.iter().enumerate() {
                let len = self.bllen[b];
                let [i, j] = [i - self.first_atom, j - self.first_atom];
                let dx = displacement(pbc, xprime[i], xprime[j]);
                let len2 = len * len;
                let dlen2 = 2.0_f32 * len2 - iprod(dx, dx);
                warn |= dlen2 < wfac * len2;
                let mvb = if dlen2 > 0.0 {
                    self.blc[b] * (len - dlen2 * invsqrt(dlen2))
                } else {
                    self.blc[b] * len
                };
                self.rhs1[b] = mvb;
                self.sol[b] = mvb;
            }
            self.matrix_expand();
            for b in 0..self.atoms.len() {
                let mvb = self.blc[b] * self.sol[b];
                self.sol[b] = mvb;
                self.mlambda[b] += mvb;
            }
            self.update_atoms(1.0, self.sol, Some(invmass), xprime);
        }
        if let Some(v) = v {
            self.update_atoms(input.invdt, self.mlambda, Some(invmass), v);
        }
        warn
    }
}

fn bad(m: &str) -> GmxError {
    GmxError::InvalidInput(m.to_owned())
}

#[inline]
fn invsqrt(x: f32) -> f32 {
    1.0_f32 / x.sqrt()
}

#[inline]
fn iprod(a: RVec, b: RVec) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn displacement(pbc: Option<&Pbc>, a: RVec, b: RVec) -> RVec {
    match pbc {
        Some(p) => p.dx_aiuc(a, b).0,
        None => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
    }
}

/// The atoms and lengths (states A and B) of each entry `type, i, j`.
fn read_constraints(
    iatoms: &[i32],
    iparams: &[IParams],
    natoms: usize,
) -> GmxResult<Vec<([usize; 2], f32, f32)>> {
    if !iatoms.len().is_multiple_of(3) {
        return Err(bad("constraint list length is not a multiple of three"));
    }
    iatoms
        .chunks_exact(3)
        .map(|e| {
            let atom = |i: i32| {
                usize::try_from(i)
                    .ok()
                    .filter(|&i| i < natoms)
                    .ok_or_else(|| bad("constraint atom index out of range"))
            };
            let params = usize::try_from(e[0]).ok().and_then(|t| iparams.get(t));
            let Some(&IParams::Constraint { d_a, d_b }) = params else {
                return Err(bad("constraint refers to parameters that are not a constraint's"));
            };
            let (i, j) = (atom(e[1])?, atom(e[2])?);
            if i == j {
                return Err(bad("constraint between an atom and itself"));
            }
            Ok(([i, j], d_a, d_b))
        })
        .collect()
}

fn is_flexible(&(_, d_a, d_b): &([usize; 2], f32, f32)) -> bool {
    d_a == 0.0 && d_b == 0.0
}

/// For each atom the constraints it takes part in (`make_at2con`). Flexible constraints
/// are left out unless `dynamics`.
fn atoms_to_constraints(
    constraints: &[([usize; 2], f32, f32)],
    natoms: usize,
    dynamics: bool,
) -> Vec<Vec<usize>> {
    let mut at2con = vec![Vec::new(); natoms];
    for (c, con) in constraints.iter().enumerate() {
        if dynamics || !is_flexible(con) {
            at2con[con.0[0]].push(c);
            at2con[con.0[1]].push(c);
        }
    }
    at2con
}

/// What of the run parameters the range of the constraints depends on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RangeSettings {
    /// The order of the expansion (`lincs-order`).
    pub order: i32,
    /// The integrator is one of dynamics (`EI_DYNAMICS`).
    pub dynamics: bool,
    /// The run has free-energy perturbation.
    pub perturbed: bool,
    /// λ at step zero without states, the change of λ in a step, and the first step and the
    /// number of steps of the run.
    pub init_lambda: f64,
    /// See `init_lambda`.
    pub delta_lambda: f64,
    /// See `init_lambda`.
    pub init_step: i64,
    /// See `init_lambda`.
    pub nsteps: i64,
}

/// What a walk along constraints carries (`constr_recur`).
struct RangeWalk<'a> {
    constraints: &'a [([usize; 2], f32, f32)],
    at2con: &'a [Vec<usize>],
    state_b: bool,
    links: usize,
    path: Vec<Option<usize>>,
    longest2: f32,
    count: usize,
}

impl RangeWalk<'_> {
    fn recur(&mut self, at: usize, depth: usize, r0: f32, r1: f32) {
        self.count += 1;
        let at2con = self.at2con;
        for &con in &at2con[at] {
            // Not over a constraint that the walk has used.
            if self.path[..depth].contains(&Some(con)) {
                continue;
            }
            let (atoms, d_a, d_b) = self.constraints[con];
            let length = if self.state_b { d_b } else { d_a };
            // Upstream means the directions of the bonds to alternate at angles of 120
            // degrees, but chooses by the number of links and not by the depth, so one of the
            // two sums stays zero and the range is that of a straight line (F-169).
            let (rn0, rn1) =
                if self.links.is_multiple_of(2) { (r0 + length, r1) } else { (r0, r1 + length) };
            if rn0 * rn0 + rn1 * rn1 + rn0 * rn1 > self.longest2 {
                self.longest2 = rn0 * rn0 + rn1 * rn1 + r0 * rn1;
            }
            // No more than 1000 steps for each link, so that the walk ends in time.
            if depth + 1 < self.links && self.count < 1000 * self.links {
                let next = if atoms[0] == at { atoms[1] } else { atoms[0] };
                self.path[depth] = Some(con);
                self.recur(next, depth + 1, rn0, rn1);
                self.path[depth] = None;
            }
        }
    }
}

/// The distance over which P-LINCS needs the positions of other atoms: that of
/// `1 + lincs-order` constraints in a row at angles of 120 degrees, the largest of all
/// molecule types (`constr_r_max`).
///
/// # Errors
/// `InvalidInput` for constraint lists that refer to missing atoms or parameters.
pub fn constraint_range(mtop: &Mtop, settings: &RangeSettings) -> GmxResult<f32> {
    let links = usize::try_from(settings.order).unwrap_or(0) + 1;
    let mut longest = 0.0f32;
    for molt in &mtop.moltype {
        let constraints = molecule_constraints(mtop, molt)?;
        if constraints.is_empty() {
            continue;
        }
        let natoms = molt.atoms.atom.len();
        let at2con = atoms_to_constraints(&constraints, natoms, settings.dynamics);
        let walk = |state_b: bool| {
            let mut walk = RangeWalk {
                constraints: &constraints,
                at2con: &at2con,
                state_b,
                links,
                path: vec![None; links],
                longest2: 0.0,
                count: 0,
            };
            for at in 0..natoms {
                walk.count = 0;
                walk.recur(at, 0, 0.0, 0.0);
            }
            walk.longest2.sqrt()
        };
        let a = walk(false);
        let range = if settings.perturbed {
            let b = walk(true);
            let mut lambda = settings.init_lambda as f32;
            if settings.dynamics {
                lambda =
                    (f64::from(lambda) + settings.init_step as f64 * settings.delta_lambda) as f32;
            }
            let mut range = (1.0 - lambda) * a + lambda * b;
            if settings.dynamics {
                let steps = settings.init_step.wrapping_add(settings.nsteps);
                let last = (settings.init_lambda + steps as f64 * settings.delta_lambda) as f32;
                // `std::max`, which keeps a first value that is not a number.
                let end = (1.0 - last) * a + last * b;
                if range < end {
                    range = end;
                }
            }
            range
        } else {
            a
        };
        if longest < range {
            longest = range;
        }
    }
    Ok(longest)
}

/// Number of constraints that are part of a triangle (`count_triangle_constraints`).
fn count_triangle_constraints(
    constraints: &[([usize; 2], f32, f32)],
    at2con: &[Vec<usize>],
) -> usize {
    let in_triangle = |c0: usize| {
        let [a00, a01] = constraints[c0].0;
        at2con[a01].iter().filter(|&&c1| c1 != c0).any(|&c1| {
            let [a10, a11] = constraints[c1].0;
            let ac1 = if a10 == a01 { a11 } else { a10 };
            at2con[ac1].iter().any(|&c2| c2 != c0 && c2 != c1 && constraints[c2].0.contains(&a00))
        })
    };
    (0..constraints.len()).filter(|&c| in_triangle(c)).count()
}

/// The molecule type and number of molecules of each block.
fn blocks(mtop: &Mtop) -> GmxResult<Vec<(&MolType, usize)>> {
    let block = |b: &MolBlock| {
        let molt = usize::try_from(b.type_)
            .ok()
            .and_then(|t| mtop.moltype.get(t))
            .ok_or_else(|| bad("molecule block refers to a missing molecule type"))?;
        let nmol = usize::try_from(b.nmol).map_err(|_| bad("negative molecule count"))?;
        Ok((molt, nmol))
    };
    mtop.molblock.iter().map(block).collect()
}

fn molecule_constraints(mtop: &Mtop, molt: &MolType) -> GmxResult<Vec<([usize; 2], f32, f32)>> {
    let mut constraints = Vec::new();
    for f in [InteractionFunction::Constraints, InteractionFunction::ConstraintsNoCoupling] {
        let iatoms = &molt.ilist[f].iatoms;
        let natoms = molt.atoms.atom.len();
        constraints.extend(read_constraints(iatoms, &mtop.ffparams.iparams, natoms)?);
    }
    Ok(constraints)
}

/// Number of flexible constraints in the system (`gmx_mtop_flexible_constraint_count`).
///
/// # Errors
/// As [`Lincs::from_mtop`].
pub fn count_flexible_constraints(mtop: &Mtop) -> GmxResult<usize> {
    let mut count = 0;
    for (molt, nmol) in blocks(mtop)? {
        count += nmol * molecule_constraints(mtop, molt)?.iter().filter(|c| is_flexible(c)).count();
    }
    Ok(count)
}

impl Lincs {
    /// LINCS for a topology (`init_lincs`): `n_iter` corrections for rotation
    /// (`lincs-iter`) and a matrix expansion of order `n_order` (`lincs-order`).
    /// `dynamics` says whether the integrator is a dynamical one; energy minimizers leave
    /// out flexible constraints.
    ///
    /// Flexible constraints have a length of zero in both states. With `num_flexible` above
    /// zero they keep the length they have at the start of each step. With zero they are
    /// constrained to a length of zero, which is what upstream does when the step size for
    /// flexible constraints (`fcstep`) is zero, although its log file promises to keep
    /// their lengths (finding F-52). [`count_flexible_constraints`] gives the number.
    ///
    /// # Errors
    /// `InvalidInput` for constraint lists that refer to missing atoms or parameters, or
    /// for molecule blocks without a molecule type.
    pub fn from_mtop(
        mtop: &Mtop,
        n_iter: usize,
        n_order: usize,
        dynamics: bool,
        num_flexible: usize,
    ) -> GmxResult<Self> {
        let mut num_in_triangles = 0;
        let mut has_mass_perturbed_atoms = false;
        for (molt, nmol) in blocks(mtop)? {
            let natoms = molt.atoms.atom.len();
            let constraints = molecule_constraints(mtop, molt)?;
            let at2con = atoms_to_constraints(&constraints, natoms, dynamics);
            num_in_triangles += nmol * count_triangle_constraints(&constraints, &at2con);
            has_mass_perturbed_atoms |= molt.atoms.atom.iter().any(|a| a.m != a.m_b);
        }
        Ok(Self {
            num_flexible,
            num_in_triangles,
            has_mass_perturbed_atoms,
            n_iter,
            n_order,
            matlam: 0.0,
            atoms: Vec::new(),
            bllen0: Vec::new(),
            ddist: Vec::new(),
            bllen: Vec::new(),
            blc: Vec::new(),
            blc1: Vec::new(),
            blnr: vec![0],
            blbnb: Vec::new(),
            blmf: Vec::new(),
            blmf1: Vec::new(),
            triangle: Vec::new(),
            tri_bits: Vec::new(),
            groups: Vec::new(),
            team: Arc::default(),
            work: Work::default(),
            warn_count: 0,
            rms_deviation: None,
        })
    }

    /// Number of constraints that are applied.
    #[must_use]
    pub fn num_constraints(&self) -> usize {
        self.atoms.len()
    }

    /// Number of constraints that are part of a triangle in the whole topology.
    #[must_use]
    pub fn num_triangle_constraints(&self) -> usize {
        self.num_in_triangles
    }

    /// The constraints and what they are coupled to, for a graphics card.
    pub(crate) fn matrix(&self) -> Matrix<'_> {
        Matrix {
            atoms: &self.atoms,
            lengths: &self.bllen0,
            scale: &self.blc,
            ranges: &self.blnr,
            coupled: &self.blbnb,
            factors: &self.blmf,
            iterations: self.n_iter,
            order: self.n_order,
        }
    }

    /// Constraints that rotated too much since the start (`warncount_lincs`).
    #[must_use]
    pub fn warn_count(&self) -> i32 {
        self.warn_count
    }

    /// Root mean square relative deviation of the lengths at the last call of
    /// [`Self::constrain_positions`] that asked for it; zero before (`lincs_rmsd`).
    #[must_use]
    pub fn rmsd(&self) -> f32 {
        self.rms_deviation.map_or(0.0, |d| d as f32)
    }

    /// Sets the constraints `type, i, j` of a system of `invmass.len()` atoms
    /// (`set_lincs`). The inverse masses are those of state `lambda`.
    ///
    /// # Errors
    /// `InvalidInput` for a list that does not fit the atoms or parameters, or for a
    /// constraint in a triangle that is coupled to more than 31 others (a fatal error
    /// upstream).
    pub fn set_constraints(
        &mut self,
        iatoms: &[i32],
        iparams: &[IParams],
        invmass: &[f32],
        lambda: f32,
        dynamics: bool,
    ) -> GmxResult<()> {
        let constraints = read_constraints(iatoms, iparams, invmass.len())?;
        let at2con = atoms_to_constraints(&constraints, invmass.len(), dynamics);

        self.atoms.clear();
        self.bllen0.clear();
        self.ddist.clear();
        self.blnr.clear();
        self.blnr.push(0);
        self.blbnb.clear();
        // The LINCS index of each constraint of the list.
        let mut con_index = vec![0; constraints.len()];
        for (c, con) in constraints.iter().enumerate() {
            // Skip the flexible constraints when not doing dynamics.
            if dynamics || !is_flexible(con) {
                con_index[c] = self.atoms.len();
                self.atoms.push(con.0);
                self.bllen0.push(con.1);
                self.ddist.push(con.2 - con.1);
            }
        }
        self.bllen.clone_from(&self.bllen0);
        for (b, &[a1, a2]) in self.atoms.iter().enumerate() {
            let start = self.blbnb.len();
            for &c in at2con[a1].iter().chain(&at2con[a2]) {
                if con_index[c] != b {
                    self.blbnb.push(con_index[c]);
                }
            }
            // Ordered to optimize memory access.
            self.blbnb[start..].sort_unstable();
            self.blnr.push(self.blbnb.len());
        }

        let (nc, ncc) = (self.atoms.len(), self.blbnb.len());
        self.blc = vec![0.0; nc];
        self.blc1 = vec![0.0; nc];
        self.blmf = vec![0.0; ncc];
        self.blmf1 = vec![0.0; ncc];
        self.work = Work {
            r: vec![[0.0; 3]; nc],
            blcc: vec![0.0; ncc],
            rhs1: vec![0.0; nc],
            rhs2: vec![0.0; nc],
            sol: vec![0.0; nc],
            mlambda: vec![0.0; nc],
        };
        self.groups = independent_groups(&self.atoms, &self.blnr, &self.blbnb);
        self.set_matrix(invmass, lambda)
    }

    /// `set_lincs_matrix`: the mass factors of the coupling matrix.
    fn set_matrix(&mut self, invmass: &[f32], lambda: f32) -> GmxResult<()> {
        for (b, &[a1, a2]) in self.atoms.iter().enumerate() {
            self.blc[b] = invsqrt(invmass[a1] + invmass[a2]);
            self.blc1[b] = std::f32::consts::FRAC_1_SQRT_2;
        }
        self.triangle.clear();
        self.tri_bits.clear();
        for (i, &[a1, a2]) in self.atoms.iter().enumerate() {
            let couplings = self.blnr[i]..self.blnr[i + 1];
            let mut bits = 0_u32;
            for n in couplings.clone() {
                let k = self.blbnb[n];
                let other = self.atoms[k];
                let sign = if a1 == other[0] || a2 == other[1] { -1.0_f32 } else { 1.0 };
                let (center, end) = if other.contains(&a1) { (a1, a2) } else { (a2, a1) };
                self.blmf[n] = sign * invmass[center] * self.blc[i] * self.blc[k];
                self.blmf1[n] = sign * 0.5;
                if self.num_in_triangles > 0 {
                    let closes = self.blbnb[self.blnr[k]..self.blnr[k + 1]]
                        .iter()
                        .any(|&kk| kk != i && kk != k && self.atoms[kk].contains(&end));
                    if closes {
                        if couplings.len() > 31 {
                            return Err(GmxError::InvalidInput(format!(
                                "A constraint is connected to {} constraints, this is more than the 31 allowed for constraints participating in triangles",
                                couplings.len()
                            )));
                        }
                        bits |= 1 << (n - couplings.start);
                    }
                }
            }
            if bits != 0 {
                self.triangle.push(i);
                self.tri_bits.push(bits);
            }
        }
        self.matlam = lambda;
        Ok(())
    }

    /// The groups with their parts of the arrays, with mass weighting or without.
    fn parts(&mut self, mass_weighted: bool, groups: &[Group]) -> Vec<Part<'_>> {
        let blc = if mass_weighted { &self.blc } else { &self.blc1 };
        let blmf = if mass_weighted { &self.blmf } else { &self.blmf1 };
        let Work { r, blcc, rhs1, rhs2, sol, mlambda } = &mut self.work;
        let (mut r, mut blcc, mut rhs1) = (&mut r[..], &mut blcc[..], &mut rhs1[..]);
        let (mut rhs2, mut sol, mut mlambda) = (&mut rhs2[..], &mut sol[..], &mut mlambda[..]);
        let mut parts = Vec::with_capacity(groups.len());
        for Group { constraints, atoms } in groups {
            let n = constraints.len();
            let couplings = self.blnr[constraints.start]..self.blnr[constraints.end];
            // They are sorted.
            let in_triangles = self.triangle.partition_point(|&b| b < constraints.start)
                ..self.triangle.partition_point(|&b| b < constraints.end);
            parts.push(Part {
                n_order: self.n_order,
                first: constraints.start,
                first_atom: atoms.start,
                atoms: &self.atoms[constraints.clone()],
                bllen: &self.bllen[constraints.clone()],
                blc: &blc[constraints.clone()],
                blnr: &self.blnr[constraints.start..=constraints.end],
                blbnb: &self.blbnb,
                blmf: &blmf[couplings.clone()],
                triangle: &self.triangle[in_triangles.clone()],
                tri_bits: &self.tri_bits[in_triangles],
                r: take(&mut r, n),
                blcc: take(&mut blcc, couplings.len()),
                rhs1: take(&mut rhs1, n),
                rhs2: take(&mut rhs2, n),
                sol: take(&mut sol, n),
                mlambda: take(&mut mlambda, n),
            });
        }
        parts
    }

    /// Shares the work on positions with the threads of `team`. That does not change a bit.
    pub fn set_team(&mut self, team: &Arc<Team>) {
        self.team = Arc::clone(team);
    }

    fn check_lengths(&self, lengths: &[usize]) -> GmxResult<()> {
        let needed = self.atoms.iter().flatten().max().map_or(0, |&m| m + 1);
        if lengths.iter().any(|&l| l < needed) {
            return Err(bad("LINCS: an array is shorter than the constrained atoms"));
        }
        Ok(())
    }

    /// `makeLincsDeviations`.
    fn deviations(&self, x: &[RVec], pbc: Option<&Pbc>) -> LincsDeviations {
        let mut result = LincsDeviations::default();
        for (&[i, j], &bllen) in self.atoms.iter().zip(&self.bllen) {
            let dx = displacement(pbc, x[i], x[j]);
            let r2 = iprod(dx, dx);
            let len = r2 * invsqrt(r2);
            let d = (len / bllen - 1.0_f32).abs();
            if d > result.max_deviation {
                result.max_deviation = d;
                result.max_atoms = Some([i, j]);
            }
            result.sum_squared_deviation += d * d;
            result.num_constraints += 1;
        }
        result
    }

    /// `lincs_warning`: the constraints that rotated more than the warning angle.
    fn rotated(
        &self,
        x: &[RVec],
        xprime: &[RVec],
        pbc: Option<&Pbc>,
        warn_angle: f32,
    ) -> GmxResult<Vec<LincsWarning>> {
        let wfac = (DEG2RAD * f64::from(warn_angle)).cos() as f32;
        let mut warnings = Vec::new();
        for (&[i, j], &constraint) in self.atoms.iter().zip(&self.bllen) {
            let v0 = displacement(pbc, x[i], x[j]);
            let v1 = displacement(pbc, xprime[i], xprime[j]);
            let previous = iprod(v0, v0).sqrt();
            let current = iprod(v1, v1).sqrt();
            let cosine = iprod(v0, v1) / (previous * current);
            if cosine < wfac {
                if !current.is_finite() {
                    return Err(GmxError::InconsistentInput("Bond length not finite.".into()));
                }
                let angle = (RAD2DEG * f64::from(cosine.acos())) as f32;
                warnings.push(LincsWarning { atoms: [i, j], angle, previous, current, constraint });
            }
        }
        Ok(warnings)
    }

    /// Resets the constrained distances in `xprime`, the positions after an update from
    /// `x` (`constrain_lincs` for positions).
    ///
    /// `invmass` must be the masses given to [`Self::set_constraints`], or those of the
    /// new `lambda`. The velocities `v`, when given, are corrected with the displacement
    /// times `invdt`. The virial contribution is added to `vir_r_m_dr` and dH/dλ, with
    /// free-energy perturbation, to `dvdlambda`. All coordinates must be within one box
    /// length of each other, as [`Pbc::dx_aiuc`] needs.
    ///
    /// # Errors
    /// `InvalidInput` when an array is too short; `InconsistentInput` when a rotated
    /// constraint has no finite length, or when more constraints rotated too much than
    /// `max_warn` allows (both fatal errors upstream). The positions are changed then.
    #[allow(clippy::too_many_arguments)]
    pub fn constrain_positions(
        &mut self,
        options: &LincsOptions,
        invmass: &[f32],
        x: &[RVec],
        xprime: &mut [RVec],
        pbc: Option<&Pbc>,
        lambda: f32,
        dvdlambda: Option<&mut f32>,
        invdt: f32,
        v: Option<&mut [RVec]>,
        vir_r_m_dr: Option<&mut Matrix3>,
        compute_rmsd: bool,
    ) -> GmxResult<LincsReport> {
        let v_len = v.as_ref().map_or(usize::MAX, |v| v.len());
        self.check_lengths(&[x.len(), xprime.len(), invmass.len(), v_len])?;
        let mut report = LincsReport { ok: true, ..LincsReport::default() };
        let nc = self.atoms.len();
        if nc == 0 {
            return Ok(report);
        }
        if options.fep {
            if self.has_mass_perturbed_atoms && self.matlam != lambda {
                self.set_matrix(invmass, lambda)?;
            }
            for b in 0..nc {
                self.bllen[b] = self.bllen0[b] + lambda * self.ddist[b];
            }
        }
        if self.num_flexible > 0 {
            // Set the flexible constraint lengths to the old lengths.
            for (bllen, &[i, j]) in self.bllen.iter_mut().zip(&self.atoms) {
                if *bllen == 0.0 {
                    let dx = displacement(pbc, x[i], x[j]);
                    *bllen = iprod(dx, dx).sqrt();
                }
            }
        }

        let wfac = (DEG2RAD * f64::from(options.warn_angle)).cos() as f32;
        let input =
            PositionInput { n_iter: self.n_iter, invmass, x, pbc, wfac: wfac * wfac, invdt };
        let (team, groups) = (Arc::clone(&self.team), std::mem::take(&mut self.groups));
        let warn = AtomicBool::new(false);
        let mut work = Vec::with_capacity(groups.len());
        let (mut xprime_left, mut v_left, mut atom) = (&mut *xprime, v, 0);
        for (part, group) in self.parts(true, &groups).into_iter().zip(&groups) {
            let (skip, n) = (group.atoms.start - atom, group.atoms.len());
            take(&mut xprime_left, skip);
            let xprime = take(&mut xprime_left, n);
            let v = v_left.as_mut().map(|left| {
                take(left, skip);
                take(left, n)
            });
            atom = group.atoms.end;
            work.push((part, xprime, v));
        }
        team.for_each(work, |(mut part, xprime, v)| {
            if part.constrain(&input, xprime, v) {
                warn.store(true, Relaxed);
            }
        });
        self.groups = groups;
        report.warn = warn.into_inner();

        if let Some(vir) = vir_r_m_dr {
            for b in 0..nc {
                let tmp0 = -self.bllen[b] * self.work.mlambda[b];
                let r = self.work.r[b];
                for i in 0..3 {
                    let tmp1 = tmp0 * r[i];
                    for j in 0..3 {
                        vir[i][j] -= tmp1 * r[j];
                    }
                }
            }
        }

        if compute_rmsd || report.warn {
            let deviations = self.deviations(xprime, pbc);
            report.deviations = Some(deviations);
            if compute_rmsd {
                self.rms_deviation = Some(f64::from(deviations.rms()));
            }
            if report.warn && options.max_warn < i32::MAX {
                report.warnings = self.rotated(x, xprime, pbc, options.warn_angle)?;
                let count = i32::try_from(report.warnings.len()).unwrap_or(i32::MAX);
                self.warn_count = self.warn_count.saturating_add(count);
                if self.warn_count > options.max_warn {
                    return Err(GmxError::InconsistentInput(format!(
                        "Too many LINCS warnings ({})",
                        self.warn_count
                    )));
                }
            }
            if report.warn {
                report.ok = deviations.max_deviation < 0.5;
            }
        }
        if self.num_flexible > 0 {
            for b in 0..nc {
                if self.bllen0[b] == 0.0 && self.ddist[b] == 0.0 {
                    self.bllen[b] = 0.0;
                }
            }
        }
        if let (true, Some(dvdlambda)) = (options.fep, dvdlambda) {
            let mut dhdl = 0.0_f32;
            for (l, d) in self.work.mlambda.iter().zip(&self.ddist) {
                // This is dH/dλ times the time step squared.
                dhdl -= l * d;
            }
            *dvdlambda += (f64::from(dhdl) / (options.delta_t * options.delta_t)) as f32;
        }
        Ok(report)
    }

    /// Removes the components of `f` along the constraints of `x` from `projected`
    /// (`constrain_lincs` for derivatives, `do_lincsp`). Give `projected` as a copy of `f`
    /// to project `f` itself.
    ///
    /// The change times the constraint vectors is added to `vir_r_m_dr`; the change along
    /// the constraints whose length depends on λ is added to `dvdlambda`.
    ///
    /// # Errors
    /// `InvalidInput` when an array is too short.
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &mut self,
        econq: LincsVariable,
        invmass: &[f32],
        x: &[RVec],
        f: &[RVec],
        projected: &mut [RVec],
        pbc: Option<&Pbc>,
        dvdlambda: Option<&mut f32>,
        vir_r_m_dr: Option<&mut Matrix3>,
    ) -> GmxResult<()> {
        self.check_lengths(&[x.len(), f.len(), projected.len(), invmass.len()])?;
        let nc = self.atoms.len();
        let mass_weighted = econq != LincsVariable::Force;
        let flexible = |(length, change): (&f32, &f32)| *length == 0.0 && *change == 0.0;
        let flexible: Vec<bool> = if econq == LincsVariable::DerivativeFlexibleOnly {
            self.bllen0.iter().zip(&self.ddist).map(flexible).collect()
        } else {
            vec![true; nc]
        };
        let all = [Group { constraints: 0..nc, atoms: 0..projected.len() }];
        for mut part in self.parts(mass_weighted, &all) {
            for (b, &[i, j]) in part.atoms.iter().enumerate() {
                let dx = displacement(pbc, x[i], x[j]);
                let rlen = invsqrt(iprod(dx, dx));
                let r = [rlen * dx[0], rlen * dx[1], rlen * dx[2]];
                part.r[b] = r;
                let df = [f[i][0] - f[j][0], f[i][1] - f[j][1], f[i][2] - f[j][2]];
                let mvb = part.blc[b] * iprod(r, df);
                part.rhs1[b] = mvb;
                part.sol[b] = mvb;
            }
            part.build_matrix();
            part.matrix_expand();
            for (b, &applied) in flexible.iter().enumerate() {
                if !applied {
                    part.sol[b] = 0.0;
                }
                part.sol[b] *= part.blc[b];
            }
            part.update_atoms(1.0, part.sol, mass_weighted.then_some(invmass), projected);
        }
        if let Some(dvdlambda) = dvdlambda {
            let mut dhdl = 0.0_f32;
            for (s, d) in self.work.sol.iter().zip(&self.ddist) {
                dhdl -= s * d;
            }
            *dvdlambda += dhdl;
        }
        if let Some(rmdf) = vir_r_m_dr {
            for b in 0..nc {
                let mvb = self.bllen[b] * self.work.sol[b];
                let r = self.work.r[b];
                for i in 0..3 {
                    let tmp1 = mvb * r[i];
                    for j in 0..3 {
                        rmdf[i][j] += tmp1 * r[j];
                    }
                }
            }
        }
        Ok(())
    }
}
