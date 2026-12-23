// SPDX-License-Identifier: LGPL-2.1-or-later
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
//
// Ported from: src/gromacs/mdrun/minimize.cpp @ ee69e670

//! Energy minimization by the limited-memory method of Broyden, Fletcher, Goldfarb and
//! Shanno (`LegacySimulator::do_lbfgs`).
//!
//! The direction of a step is the force, corrected by what the last `nbfgscorr` steps have
//! shown of the curvature: for each of them the displacement and the change of the force are
//! kept. Along the direction one trial is made, no atom moving further than `emstep`; if
//! it is not lower, a lower point is looked for between the start and the trial as with
//! conjugate gradients ([`super::cg`]). When none is found the memory is dropped and the
//! next step goes along the force; when that was so already, the search ends.
//!
//! Faithful to upstream:
//! - The end is told with a count of steps that upstream never advances: "in 0 steps", or
//!   "in -1 steps" when the search ended by the forces or by precision. The last energies
//!   and the last frame of the trajectory carry that number too, and whether the last
//!   positions are written to the trajectory depends on it and not on the last step: with
//!   an interval for positions they are written only after a search that has converged.
//!   Forces are written with the last frame also when no interval asks for them. The
//!   text that the number of steps was reached is told only for `nsteps = -2`.
//! - Only displacements along positive axes count for the limit `emstep`.
//! - After the memory is dropped the direction is the whole force, also in frozen
//!   dimensions, so that frozen atoms move in that step.
//! - The energies written with a step are those of the point that was computed last.
//! - Whether the energy of a point is that of the start is decided by a difference below
//!   1.2e-7 kJ/mol, which for energies above 2 kJ/mol means equal.
//! - Sums over all atoms for the corrections are in single precision.
//! - Between the start and the trial of a line the choice of the next point uses the
//!   slopes of those two for all points, not those of the ends as they close in.
//!
//! Constraints are refused, as upstream; `nbfgscorr` below 1, with which upstream writes
//! outside of its memory, is an error (docs/findings.md).

use gmx_core::timing::Counter;
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_io::ctext::{format_exp, pad_left};

use super::cg::{EPS, Line, Pass, Taken, is_lower, search_between, slope, smallest_step};
use super::{End, Minimization, Point, warning};
use crate::do_per_step;
use crate::dynamics::DynamicsOutput;
use crate::leapfrog::bad;

pub(super) const NAME: &str = "Low-Memory BFGS Minimizer";

pub(super) const NOTE: &str = "Note that activating L-BFGS energy minimization via the \
    integrator .mdp option and the command gmx mdrun may be available in a different form in a \
    future version of GROMACS, e.g. gmx minimize and an .mdp option.\n\n";

pub(super) const WITH_CONSTRAINTS: &str = "The combination of constraints and L-BFGS \
    minimization is not implemented. Either do not use constraints, or use another minimizer \
    (e.g. steepest descent).";

/// What a search keeps besides the points of [`Minimization`]: there `min` is the point of
/// the last step (`ems`).
#[derive(Debug)]
pub(super) struct Search {
    /// Whether the starting point is computed, which is left to the first step.
    started: bool,
    /// The ends of the line, the point between them, and the point of the last step while
    /// the line is searched (`sa`, `sc`, `sb`, `last`).
    a: Point,
    c: Point,
    b: Point,
    last: Point,
    /// For each step in the memory its displacement, or for the next step its direction,
    /// and the change of the force (`dx`, `dg`).
    dx: Vec<Vec<RVec>>,
    dg: Vec<Vec<RVec>>,
    rho: Vec<f32>,
    alpha: Vec<f32>,
    /// Where in the memory the next step goes, and how many steps are there.
    point: usize,
    ncorr: usize,
    stepsize: f64,
    evaluations: i32,
    converged: bool,
    /// Whether the last step wrote to the log and to the energy file.
    logged: bool,
    wrote_energies: bool,
}

impl Search {
    /// # Errors
    /// `InvalidInput` for a memory of no steps.
    pub(super) fn new(atoms: usize, corrections: i32) -> GmxResult<Self> {
        let corrections =
            usize::try_from(corrections).ok().filter(|&n| n > 0).ok_or_else(|| {
                bad(
                    "L-BFGS needs a memory of at least one step (nbfgscorr); for none use steepest \
                 descent",
                )
            })?;
        let zero = || vec![[0.0_f32; 3]; atoms];
        Ok(Self {
            started: false,
            a: Point::default(),
            c: Point::default(),
            b: Point::default(),
            last: Point::default(),
            dx: vec![zero(); corrections],
            dg: vec![zero(); corrections],
            rho: vec![0.0; corrections],
            alpha: vec![0.0; corrections],
            point: 0,
            ncorr: 0,
            stepsize: 0.0,
            evaluations: 0,
            converged: false,
            logged: true,
            wrote_energies: true,
        })
    }

    /// The last line of the log.
    pub(super) fn evaluations(&self) -> String {
        format!("\nPerformed {} energy evaluations in total.\n", self.evaluations)
    }
}

/// How the search of a line ends.
enum LineEnd {
    /// At a lower point, this far along the line.
    Taken(f32),
    /// No lower point was found.
    NoLower,
    /// The step is below what single precision resolves in the positions.
    TooSmall,
}

fn missing() -> GmxError {
    GmxError::Internal("no L-BFGS".into())
}

/// Whether an energy is that of the start: an absolute difference, as upstream has it.
fn same_energy(energy: f32, start: f32) -> bool {
    (energy - start).abs() < EPS
}

/// The trial at the step size, shortened by tenths until no atom moves further than `limit`
/// along a positive axis. Returns the place on the line and the step size.
fn limited(direction: &[RVec], mut stepsize: f64, limit: f32) -> (f32, f64) {
    loop {
        let c = (0.0 + stepsize) as f32;
        let mut most = 0.0_f32;
        for s in direction.iter().flatten() {
            let delta = c * s;
            if delta > most {
                most = delta;
            }
        }
        if most > limit {
            stepsize *= 0.1;
        } else {
            return (c, stepsize);
        }
    }
}

/// Positions at `place` along a direction from `from`.
fn along(from: &[RVec], direction: &[RVec], place: f32, to: &mut [RVec]) {
    for ((to, from), s) in to.iter_mut().zip(from).zip(direction) {
        for m in 0..3 {
            to[m] = from[m] + place * s[m];
        }
    }
}

/// A sum of products over all dimensions of all atoms, in single precision as upstream.
fn dot(a: &[RVec], b: &[RVec]) -> f32 {
    let mut sum = 0.0_f32;
    for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
        sum += a * b;
    }
    sum
}

/// The next direction from the force `f` and the `ncorr` steps in the memory, the newest
/// before `point` (the two loops of the method).
fn direction(
    f: &[RVec],
    dx: &[Vec<RVec>],
    dg: &[Vec<RVec>],
    rho: &[f32],
    alpha: &mut [f32],
    (point, ncorr): (usize, usize),
    diag: f32,
) -> Vec<RVec> {
    let mut p = f.to_vec();
    let mut cp = point;
    // Back over the memory.
    for _ in 0..ncorr {
        cp = if cp == 0 { ncorr - 1 } else { cp - 1 };
        alpha[cp] = rho[cp] * dot(&dx[cp], &p);
        for (p, dg) in p.iter_mut().flatten().zip(dg[cp].iter().flatten()) {
            *p -= alpha[cp] * dg;
        }
    }
    for p in p.iter_mut().flatten() {
        *p *= diag;
    }
    // And forward again.
    for _ in 0..ncorr {
        let beta = alpha[cp] - rho[cp] * dot(&p, &dg[cp]);
        for (p, dx) in p.iter_mut().flatten().zip(dx[cp].iter().flatten()) {
            *p += beta * dx;
        }
        cp += 1;
        if cp >= ncorr {
            cp = 0;
        }
    }
    p
}

/// The points of a line: computed into `b` of [`Search`] from its `last`, and copied to
/// an end.
struct Points<'m, 'a> {
    search: &'m mut Minimization<'a>,
    direction: &'m [RVec],
}

impl Line for Points<'_, '_> {
    fn compute(&mut self, b: f32) -> GmxResult<(f32, f64)> {
        let search = self.search.lbfgs.as_mut().ok_or_else(missing)?;
        let mut point = std::mem::take(&mut search.b);
        along(&search.last.x, self.direction, b, &mut point.x);
        let computed = self.search.lbfgs_evaluate(&mut point);
        let result = (point.epot, slope(self.direction, &point.f));
        self.search.lbfgs.as_mut().ok_or_else(missing)?.b = point;
        computed.map(|()| result)
    }

    fn keep(&mut self, far: bool) {
        let Some(search) = self.search.lbfgs.as_mut() else { return };
        if far {
            search.c.clone_from(&search.b);
        } else {
            search.a.clone_from(&search.b);
        }
    }
}

impl Minimization<'_> {
    fn memory(&mut self) -> GmxResult<&mut Search> {
        self.lbfgs.as_mut().ok_or_else(missing)
    }

    /// Energies and forces at a point, which keeps the number of its last search for pairs
    /// as upstream's states do.
    fn lbfgs_evaluate(&mut self, point: &mut Point) -> GmxResult<()> {
        self.memory()?.evaluations += 1;
        std::mem::swap(&mut self.trial, point);
        let team = self.run.team.clone();
        let count = self.count;
        let computed = team.enter(|| self.evaluate(false, count));
        std::mem::swap(&mut self.trial, point);
        computed
    }

    /// Energies and forces at the starting point, and what is told of them.
    fn lbfgs_start(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        let team = self.run.team.clone();
        {
            let _time = self.run.cycles.start(Counter::Run);
            team.enter(|| self.evaluate(true, -1))?;
        }
        std::mem::swap(&mut self.min, &mut self.trial);
        self.add_energies()?;
        self.cg_write(true, true, out)?;
        let number = |v: f64| pad_left(&format_exp(v, 5), 12);
        let text = format!(
            "Using {} BFGS correction steps.\n\n   F-max             = {} on atom {}\n   \
             F-Norm            = {}\n\n",
            self.memory()?.dx.len(),
            number(f64::from(self.min.fmax)),
            self.min.a_fmax.map_or(0, |a| a + 1),
            number(self.per_atom()),
        );
        out.message(&text)?;
        out.log(&text)?;
        let atoms = self.min.x.len();
        let frozen: Vec<[bool; 3]> = (0..atoms).map(|i| self.frozen(i)).collect();
        let start = self.min.clone();
        let search = self.lbfgs.as_mut().ok_or_else(missing)?;
        search.evaluations += 1;
        for ((dx, f), frozen) in search.dx[0].iter_mut().zip(&start.f).zip(&frozen) {
            for m in 0..3 {
                dx[m] = if frozen[m] { 0.0 } else { f[m] };
            }
        }
        search.stepsize = 1.0 / f64::from(start.fnorm);
        search.a.clone_from(&start);
        search.b.clone_from(&start);
        search.c = start;
        Ok(())
    }

    /// One pass of the loop over the steps. Returns `false` when the search has ended.
    pub(super) fn lbfgs_step(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<bool> {
        if !self.memory()?.started {
            self.memory()?.started = true;
            self.lbfgs_start(out)?;
        }
        let steps = self.run.ir.nsteps;
        let converged = self.memory()?.converged;
        if !(steps < 0 || self.count <= steps) || converged {
            return self.lbfgs_end(out);
        }
        let pass = {
            let _time = self.run.cycles.start(Counter::Run);
            self.lbfgs_pass(out)
        }?;
        match pass {
            Pass::Next => self.count += 1,
            Pass::Again => {}
            Pass::Stop => {
                self.memory()?.converged = true;
                return self.lbfgs_end(out);
            }
        }
        Ok(true)
    }

    fn lbfgs_pass(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<Pass> {
        let ir = self.run.ir;
        let step = self.count;
        let at = self.run.intervals;
        self.write_trajectory(do_per_step(step, at.x), do_per_step(step, at.f), out)?;

        let point = self.memory()?.point;
        // The direction of the line is taken out of the memory while the line is searched.
        let s = std::mem::take(&mut self.memory()?.dx[point]);
        let searched = self.lbfgs_line(&s);
        self.memory()?.dx[point] = s;
        let step_taken = match searched? {
            LineEnd::Taken(place) => place,
            LineEnd::TooSmall => return Ok(Pass::Stop),
            LineEnd::NoLower => {
                // The end if the memory was empty, otherwise once more along the force
                // without it. That is the whole force, also where atoms are frozen.
                let force = self.min.f.clone();
                let search = self.memory()?;
                if search.ncorr == 0 {
                    return Ok(Pass::Stop);
                }
                search.ncorr = 0;
                search.dx[point] = force;
                search.stepsize = 1.0 / f64::from(search.b.fnorm);
                return Ok(Pass::Next);
            }
        };

        // The memory of this step, and the next direction.
        let atoms = self.min.x.len();
        let frozen: Vec<[bool; 3]> = (0..atoms).map(|i| self.frozen(i)).collect();
        let force = &self.min.f;
        let search = self.lbfgs.as_mut().ok_or_else(missing)?;
        let memory = search.dx.len();
        if search.ncorr < memory {
            search.ncorr += 1;
        }
        for i in 0..atoms {
            for m in 0..3 {
                search.dg[point][i][m] = search.last.f[i][m] - force[i][m];
                let dx = &mut search.dx[point][i][m];
                *dx = (f64::from(*dx) * f64::from(step_taken)) as f32;
            }
        }
        let dgdg = dot(&search.dg[point], &search.dg[point]);
        let dgdx = dot(&search.dg[point], &search.dx[point]);
        let diag = dgdx / dgdg;
        search.rho[point] = (1.0 / f64::from(dgdx)) as f32;
        let next = if point + 1 >= memory { 0 } else { point + 1 };
        search.point = next;
        let p = direction(
            force,
            &search.dx,
            &search.dg,
            &search.rho,
            &mut search.alpha,
            (next, search.ncorr),
            diag,
        );
        for ((dx, p), frozen) in search.dx[next].iter_mut().zip(&p).zip(&frozen) {
            for m in 0..3 {
                dx[m] = if frozen[m] { 0.0 } else { p[m] };
            }
        }

        if self.verbose {
            let number = |v: f64, width, digits| pad_left(&format_exp(v, digits), width);
            out.message(&format!(
                "\rStep {step}, Epot={}, Fnorm={}, Fmax={} (atom {})\n",
                number(f64::from(self.min.epot), 12, 6),
                number(self.per_atom(), 9, 3),
                number(f64::from(self.min.fmax), 9, 3),
                self.min.a_fmax.map_or(0, |a| a + 1),
            ))?;
        }
        let (log, energies) = (do_per_step(step, at.log), do_per_step(step, at.energy));
        self.add_energies()?;
        self.cg_write(energies, log, out)?;
        let converged = self.min.fmax < ir.em_tol;
        let search = self.memory()?;
        (search.logged, search.wrote_energies) = (log, energies);
        search.stepsize = 1.0;
        search.converged = converged;
        Ok(Pass::Next)
    }

    /// Searches the line along `s` from the point of the last step, and moves to the lower
    /// point that it finds.
    fn lbfgs_line(&mut self, s: &[RVec]) -> GmxResult<LineEnd> {
        let ir = self.run.ir;
        let gpa = slope(s, &self.min.f);
        let minstep = smallest_step(&self.min.x, s);
        let start = self.min.clone();
        let search = self.memory()?;
        if search.stepsize < minstep {
            return Ok(LineEnd::TooSmall);
        }
        let epot0 = start.epot;
        search.a.clone_from(&start);
        search.last = start;
        let (c, stepsize) = limited(s, search.stepsize, ir.em_stepsize);
        search.stepsize = stepsize;
        let mut far = std::mem::take(&mut search.c);
        along(&search.last.x, s, c, &mut far.x);
        let computed = self.lbfgs_evaluate(&mut far);
        let (c_epot, gpc) = (far.epot, slope(s, &far.f));
        self.memory()?.c = far;
        computed?;

        let taken = if is_lower(c_epot, epot0, gpc) {
            (Taken::Far, c)
        } else {
            let mut line = Points { search: self, direction: s };
            match search_between(&mut line, (same_energy, false), epot0, gpa, c, c_epot, gpc)? {
                Some(taken) => taken,
                None => return Ok(LineEnd::NoLower),
            }
        };
        let search = self.lbfgs.as_ref().ok_or_else(missing)?;
        self.min.clone_from(match taken.0 {
            Taken::Far => &search.c,
            Taken::Near => &search.a,
        });
        Ok(LineEnd::Taken(taken.1))
    }

    /// What follows the loop over the steps, up to the last energies.
    fn lbfgs_end(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<bool> {
        let ir = self.run.ir;
        let search = self.memory()?;
        let (mut converged, logged, wrote) =
            (search.converged, search.logged, search.wrote_energies);
        // Upstream counts the steps of the loop in one variable and tells of another, which
        // is still 0.
        self.count = if converged { -1 } else { 0 };
        if self.min.fmax > ir.em_tol {
            let last = self.count - 1 == ir.nsteps;
            let text = warning(ir.em_tol, self.min.fmax, last, false);
            out.message(&text)?;
            out.log(&text)?;
            converged = false;
        }
        if !logged || !wrote {
            self.cg_write(!wrote, !logged, out)?;
        }
        self.end = Some(if converged { End::Converged } else { End::Steps });
        Ok(false)
    }

    /// The last point, where the number that upstream has for the last step asks for it.
    pub(super) fn lbfgs_finish(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        out.message("\nwriting lowest energy coordinates.\n")?;
        let at = self.run.intervals;
        let x = !do_per_step(self.count, at.x);
        let f = !do_per_step(self.count, at.f);
        self.write_trajectory(x, f, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trial_moves_no_atom_further_than_the_limit_along_a_positive_axis() {
        // Tenths of the step until the largest displacement is the limit.
        let (c, stepsize) = limited(&[[0.5, 1.0, 0.25]], 1.0, 0.01);
        assert_eq!(c, 0.01);
        assert!((stepsize - 0.01).abs() < 1e-17, "{stepsize}");
        let (c, stepsize) = limited(&[[0.5, 1.0, 0.25], [0.0, 3.0, 0.0]], 1.0, 0.01);
        assert_eq!(c, 0.001);
        assert!((stepsize - 0.001).abs() < 1e-18, "{stepsize}");
        // A step that is short enough stays.
        assert_eq!(limited(&[[0.5, 1.0, 0.25]], 0.25, 0.25), (0.25, 0.25));
        // Displacements against an axis do not count, as upstream has it.
        assert_eq!(limited(&[[-50.0, 0.0, -1.0]], 1.0, 0.01), (1.0, 1.0));
        assert_eq!(limited(&[], 2.0, 0.01), (2.0, 2.0));
    }

    #[test]
    fn positions_along_a_line() {
        let mut to = [[0.0; 3]; 2];
        along(
            &[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            &[[1.0, 0.0, -2.0], [0.0, 4.0, 8.0]],
            0.5,
            &mut to,
        );
        assert_eq!(to, [[1.5, 2.0, 2.0], [4.0, 7.0, 10.0]]);
    }

    #[test]
    fn energies_are_the_same_only_within_the_smallest_number() {
        assert!(same_energy(5.0, 5.0));
        assert!(!same_energy(5.0, 5.000_000_5));
        assert!(!same_energy(-5.000_000_5, -5.0));
        assert!(same_energy(1e-8, 5e-8));
        assert!(!same_energy(1e-8, 2e-7));
    }

    #[test]
    fn the_direction_is_the_force_by_the_inverse_curvature_in_the_memory() {
        // One step in the memory: half the curvature along x, the same scale elsewhere.
        let (dx, dg) = (vec![vec![[1.0, 0.0, 0.0]]], vec![vec![[2.0, 0.0, 0.0]]]);
        let mut alpha = [0.0];
        let p = direction(&[[4.0, 2.0, 0.0]], &dx, &dg, &[0.5], &mut alpha, (0, 1), 0.5);
        assert_eq!(p, [[2.0, 1.0, 0.0]]);
        assert_eq!(alpha, [2.0]);

        // Two steps, the newer one along y; the scale is that of the newer.
        let dx = vec![vec![[1.0, 0.0, 0.0]], vec![[0.0, 1.0, 0.0]], vec![[9.0; 3]]];
        let dg = vec![vec![[2.0, 0.0, 0.0]], vec![[0.0, 4.0, 0.0]], vec![[9.0; 3]]];
        let rho = [0.5, 0.25, 9.0];
        let mut alpha = [0.0; 3];
        let p = direction(&[[4.0, 8.0, 2.0]], &dx, &dg, &rho, &mut alpha, (2, 2), 0.25);
        assert_eq!(p, [[2.0, 2.0, 0.5]]);
        assert_eq!(alpha, [2.0, 2.0, 0.0]);

        // Steps that are not at right angles: the newer one is taken out of the force
        // before the older one sees it. Newest is the first here, as after the memory wrapped.
        let dx = vec![vec![[1.0, 1.0, 0.0]], vec![[1.0, 0.0, 0.0]]];
        let dg = vec![vec![[2.0, 2.0, 0.0]], vec![[4.0, 0.0, 0.0]]];
        let rho = [0.25, 0.25];
        let mut alpha = [0.0; 2];
        let p = direction(&[[8.0, 4.0, 2.0]], &dx, &dg, &rho, &mut alpha, (1, 2), 0.5);
        // Back: alpha0 = 0.25 * 12 = 3, p = (2, -2, 2); alpha1 = 0.25 * 2 = 0.5, p = (0, -2, 2).
        // Scaled: (0, -1, 1). Forward from the older: beta = 0.5 - 0 = 0.5, p = (0.5, -1, 1);
        // then beta = 3 - 0.25 * -1 = 3.25, p = (3.75, 2.25, 1).
        assert_eq!(alpha, [3.0, 0.5]);
        assert_eq!(p, [[3.75, 2.25, 1.0]]);

        // A memory that is not full is walked as if it began at its first step, wherever
        // its steps are (after the memory was emptied they are elsewhere: F-172).
        let dx = vec![vec![[1.0, 0.0, 0.0]], vec![[7.0; 3]], vec![[0.0, 1.0, 0.0]]];
        let dg = vec![vec![[2.0, 0.0, 0.0]], vec![[7.0; 3]], vec![[0.0, 4.0, 0.0]]];
        let mut alpha = [0.0; 3];
        let p = direction(&[[4.0, 8.0, 2.0]], &dx, &dg, &[0.5, 7.0, 0.25], &mut alpha, (0, 1), 1.0);
        assert_eq!(p, [[2.0, 8.0, 2.0]]);
        assert_eq!(alpha, [2.0, 0.0, 0.0]);

        // An empty memory leaves the force, scaled.
        let p = direction(&[[4.0, 8.0, 2.0]], &dx, &dg, &rho, &mut alpha, (0, 0), 0.5);
        assert_eq!(p, [[2.0, 4.0, 1.0]]);
    }

    #[test]
    fn a_memory_needs_room_for_a_step() {
        assert!(Search::new(3, 0).is_err());
        assert!(Search::new(3, -1).is_err());
        let search = Search::new(3, 2).unwrap();
        assert_eq!((search.dx.len(), search.dx[1].len(), search.dg.len()), (2, 3, 2));
        assert_eq!(search.evaluations(), "\nPerformed 0 energy evaluations in total.\n");
    }
}
