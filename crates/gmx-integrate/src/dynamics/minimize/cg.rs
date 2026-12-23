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

//! Energy minimization by conjugate gradients after Polak and Ribière
//! (`LegacySimulator::do_cg`).
//!
//! Every step goes along a direction that is the force plus β times the direction before.
//! One trial is made at the step size. If it lowers the energy, or raises it by less than
//! single precision resolves while the slope still goes down, it is taken; otherwise a point
//! between the start and the trial is looked for, by the slopes at both ends or by halving,
//! until one is no higher than both ends. The step size grows or shrinks by the golden
//! section. Every `nstcgsteep` steps, and when β is above 5, the direction is the force alone.
//!
//! The search ends when the largest force is below `emtol`, after `nsteps` steps, when the
//! step size is below what single precision resolves in the positions, or when no lower
//! energy is found along the force.
//!
//! Faithful to upstream: the energies that are written with a step are those of the point
//! that was computed last, which is the point that is taken except when two points have the
//! same energy; the energies of the start are written twice, before the first step and with
//! it; a search that ends by precision counts one step less than it made, so that one that
//! ends in its first step tells of -1 steps; a restart with the force alone because the
//! slope along the direction goes up counts no step, a restart because no lower point was
//! found counts one.
//!
//! Positions that cannot be constrained are an error, as upstream.

use gmx_core::timing::Counter;
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_io::ctext::{format_exp, pad_left};

use super::{End, Minimization, Point, force_norm_max, warning};
use crate::do_per_step;
use crate::dynamics::DynamicsOutput;
use crate::energy::{RestraintOutput, log_header};

pub(super) const NAME: &str = "Polak-Ribiere Conjugate Gradients";

pub(super) const NOTE: &str = "Note that activating conjugate gradient energy minimization via \
    the integrator .mdp option and the command gmx mdrun may be available in a different form \
    in a future version of GROMACS, e.g. gmx minimize and an .mdp option.\n\n";

/// `GMX_REAL_EPS` in single precision.
pub(super) const EPS: f32 = 1.192_092_9e-7;

/// What a search by conjugate gradients keeps besides the points of [`Minimization`]: there
/// `min` is the point of the last step and `trial` the far end of the line (`s_c`).
#[derive(Debug)]
pub(super) struct Search {
    /// The direction (`cg_p`).
    p: Vec<RVec>,
    /// The near end of the line, once it is not the point of the last step any more, and
    /// the point between the ends (`s_a`, `s_b`).
    a: Point,
    b: Point,
    beta: f32,
    /// Whether the starting point is computed. That is left to the first step, so that its
    /// energies are written after the head of the energy file.
    started: bool,
    evaluations: i32,
    converged: bool,
    /// Whether the last step wrote to the log and to the energy file.
    logged: bool,
    wrote_energies: bool,
}

impl Search {
    pub(super) fn new(atoms: usize) -> Self {
        let point = || Point {
            x: vec![[0.0; 3]; atoms],
            f: vec![[0.0; 3]; atoms],
            a_fmax: Some(0),
            ..Point::default()
        };
        Self {
            p: vec![[0.0; 3]; atoms],
            a: point(),
            b: point(),
            beta: 0.0,
            started: false,
            evaluations: 0,
            converged: false,
            logged: false,
            wrote_energies: false,
        }
    }

    /// The last line of the log.
    pub(super) fn evaluations(&self) -> String {
        format!("\nPerformed {} energy evaluations in total.\n", self.evaluations)
    }
}

/// How one pass of the loop over the steps ends.
pub(super) enum Pass {
    /// The step is done.
    Next,
    /// Once more with the force alone, without counting a step.
    Again,
    /// The search is over.
    Stop,
}

/// The slope of the energy along `p` where the forces are `f`, summed in double precision
/// from products in single precision.
pub(super) fn slope(p: &[RVec], f: &[RVec]) -> f64 {
    let mut g = 0.0_f64;
    for (p, f) in p.iter().zip(f) {
        for m in 0..3 {
            g -= f64::from(p[m] * f[m]);
        }
    }
    g
}

/// The smallest step along `p` that single precision resolves in the positions `x`, where
/// a position below 1 nm counts as 1 nm.
pub(super) fn smallest_step(x: &[RVec], p: &[RVec]) -> f64 {
    let mut sum = 0.0_f64;
    for (x, p) in x.iter().zip(p) {
        for m in 0..3 {
            let part = f64::from(p[m]) / f64::from(x[m].abs()).max(1.0);
            sum += part * part;
        }
    }
    f64::from(EPS) / (sum / (3 * x.len()) as f64).sqrt()
}

/// Whether a trial with the energy `trial` and the slope `slope` is taken after a point
/// with the energy `from`: if it is lower, or higher by less than single precision resolves
/// while the slope still goes down.
pub(super) fn is_lower(trial: f32, from: f32, slope: f64) -> bool {
    let rise = f64::from(EPS.sqrt() * from.abs());
    trial < from || (slope < 0.0 && f64::from(trial) < f64::from(from) + rise)
}

/// The point to try between the ends `a` and `c` of a line with the slopes `gpa` and `gpc`
/// there: where a straight line through the slopes is zero if they differ in sign, and the
/// middle otherwise or if rounding puts that point on an end.
fn between(a: f32, c: f32, gpa: f64, gpc: f64) -> f32 {
    let b = if gpa < 0.0 && gpc > 0.0 {
        (f64::from(a) + gpa * f64::from(a - c) / (gpc - gpa)) as f32
    } else {
        0.5 * (a + c)
    };
    if b <= a || b >= c { 0.5 * (a + c) } else { b }
}

/// Whether an energy is that of the start as far as single precision tells.
fn same_energy(energy: f32, start: f32) -> bool {
    (energy - start).abs() < start.abs() * EPS
}

/// The points of a line, for [`search_between`].
pub(super) trait Line {
    /// Energy and slope at `b` along the line.
    fn compute(&mut self, b: f32) -> GmxResult<(f32, f64)>;
    /// The point that was computed last takes the place of the far end, or of the near one.
    fn keep(&mut self, far: bool);
}

/// The end of a line that is taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Taken {
    Far,
    Near,
}

/// Looks for a point that is no higher than both ends, between the start of a line with the
/// energy `start` and the slope `gpa`, and the point `c` with `c_epot` and `gpc`. A point
/// where the energy goes up takes the place of the far end, any other that of the near end,
/// up to 20 times. With `slopes_follow` the slope of an end that is replaced is that of the
/// new point, as conjugate gradients of upstream have it; without, the slopes stay those of
/// the first two points for every later choice, as its L-BFGS has it (F-172). Returns the lower end and where it is on the line, or `None` if the
/// energy of the last point is the `same` as that of the start, or after 20 points.
pub(super) fn search_between(
    line: &mut dyn Line,
    (same, slopes_follow): (fn(f32, f32) -> bool, bool),
    start: f32,
    mut gpa: f64,
    mut c: f32,
    mut c_epot: f32,
    mut gpc: f64,
) -> GmxResult<Option<(Taken, f32)>> {
    let (mut a, mut a_epot, mut near_is_computed) = (0.0_f32, start, false);
    let mut tries = 0;
    let mut replaced;
    loop {
        let b = between(a, c, gpa, gpc);
        let (epot, gpb) = line.compute(b)?;
        replaced = epot;
        if gpb > 0.0 {
            line.keep(true);
            (c, c_epot) = (b, epot);
            if slopes_follow {
                gpc = gpb;
            }
        } else {
            line.keep(false);
            near_is_computed = true;
            (a, a_epot) = (b, epot);
            if slopes_follow {
                gpa = gpb;
            }
        }
        tries += 1;
        if !((replaced > a_epot || replaced > c_epot) && tries < 20) {
            break;
        }
    }
    if same(replaced, start) || tries >= 20 {
        return Ok(None);
    }
    if c_epot < a_epot {
        return Ok(Some((Taken::Far, c)));
    }
    // A near end that is the start has the energy that the check above has found no lower
    // one than: it is never taken.
    if !near_is_computed {
        return Err(GmxError::Internal("no point of the line is lower".into()));
    }
    Ok(Some((Taken::Near, a)))
}

/// The points of a search: the far end is its `trial`, the near end `a` and the point that
/// was computed last `b` of [`Search`].
struct Points<'m, 'a> {
    search: &'m mut Minimization<'a>,
    out: &'m mut dyn DynamicsOutput,
}

impl Line for Points<'_, '_> {
    fn compute(&mut self, b: f32) -> GmxResult<(f32, f64)> {
        // The point is computed where the far end is kept.
        let far = std::mem::take(&mut self.search.trial);
        self.search.trial = std::mem::take(&mut self.search.search()?.b);
        let computed = self.search.cg_trial(b, self.out);
        let middle = std::mem::replace(&mut self.search.trial, far);
        let result = computed.and_then(|()| Ok((middle.epot, self.search.slope_at(&middle)?)));
        self.search.search()?.b = middle;
        result
    }

    fn keep(&mut self, far: bool) {
        let Some(search) = self.search.cg.as_mut() else { return };
        if far {
            std::mem::swap(&mut self.search.trial, &mut search.b);
        } else {
            std::mem::swap(&mut search.a, &mut search.b);
        }
    }
}

fn missing() -> GmxError {
    GmxError::Internal("no conjugate gradients".into())
}

fn cannot_be_constrained() -> GmxError {
    GmxError::SimulationInstability(
        "The coordinates could not be constrained. Minimizer 'cg' can not handle constraint \
         failures, use minimizer 'steep' before using 'cg'."
            .into(),
    )
}

impl Minimization<'_> {
    fn search(&mut self) -> GmxResult<&mut Search> {
        self.cg.as_mut().ok_or_else(missing)
    }

    /// The slope of the energy along the direction at a point.
    fn slope_at(&self, point: &Point) -> GmxResult<f64> {
        let search = self.cg.as_ref().ok_or_else(missing)?;
        Ok(slope(&search.p, &point.f))
    }

    pub(super) fn frozen(&self, atom: usize) -> [bool; 3] {
        let atoms = &self.run.atoms;
        atoms.freeze_dims[atoms.freeze.get(atom).map_or(0, |&g| usize::from(g))]
    }

    /// Energies and forces at the starting point, and what is told of them.
    fn cg_start(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        let team = self.run.team.clone();
        {
            let _time = self.run.cycles.start(Counter::Run);
            team.enter(|| self.evaluate(true, -1))?;
        }
        std::mem::swap(&mut self.min, &mut self.trial);
        self.add_energies()?;
        self.cg_write(true, true, out)?;
        self.stepsize = self.run.ir.em_stepsize / self.min.fnorm;
        let number = |v: f64| pad_left(&format_exp(v, 5), 12);
        let text = format!(
            "   F-max             = {} on atom {}\n   F-Norm            = {}\n\n",
            number(f64::from(self.min.fmax)),
            self.min.a_fmax.map_or(0, |a| a + 1),
            number(self.per_atom()),
        );
        out.message(&text)?;
        out.log(&text)
    }

    pub(super) fn per_atom(&self) -> f64 {
        f64::from(self.min.fnorm) / (self.min.x.len() as f64).sqrt()
    }

    /// The energies that were added last: with `energies` to the energy file, with `log` to
    /// the log.
    pub(super) fn cg_write(
        &mut self,
        energies: bool,
        log: bool,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<()> {
        let (count, time) = (self.count, self.count as f64);
        if log {
            out.log(&log_header(count, time))?;
        }
        let none = RestraintOutput { distances: None, orientations: None };
        if let Some(frame) = self.run.output.frame(energies, &none, Vec::new(), count, time)? {
            out.energies(&frame)?;
        }
        if log {
            out.log(&self.run.output.log_energies()?)?;
        }
        Ok(())
    }

    /// Computes the point `trial` at `stepsize` along the direction from `min`.
    fn cg_trial(&mut self, stepsize: f32, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        let p = std::mem::take(&mut self.search()?.p);
        let valid = self.move_atoms(Some(&p), stepsize, -1, out);
        let search = self.search()?;
        search.p = p;
        search.evaluations += 1;
        if !valid? {
            return Err(cannot_be_constrained());
        }
        let team = self.run.team.clone();
        team.enter(|| self.evaluate(false, -1))
    }

    /// One pass of the loop over the steps. Returns `false` when the search has ended.
    pub(super) fn cg_step(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<bool> {
        if !self.search()?.started {
            self.search()?.started = true;
            self.cg_start(out)?;
        }
        let steps = self.run.ir.nsteps;
        let converged = self.search()?.converged;
        if !(steps < 0 || self.count <= steps) || converged {
            return self.cg_end(out);
        }
        let pass = {
            let _time = self.run.cycles.start(Counter::Run);
            self.cg_pass(out)
        }?;
        match pass {
            Pass::Next => self.count += 1,
            Pass::Again => {}
            Pass::Stop => {
                self.search()?.converged = true;
                return self.cg_end(out);
            }
        }
        Ok(true)
    }

    fn cg_pass(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<Pass> {
        let ir = self.run.ir;
        let step = self.count;
        let n = self.min.x.len();

        // The new direction, and the slope along it.
        let beta = self.search()?.beta;
        let mut p = std::mem::take(&mut self.search()?.p);
        let mut gpa = 0.0_f64;
        for i in 0..n {
            let frozen = self.frozen(i);
            let f = self.min.f[i];
            for m in 0..3 {
                if frozen[m] {
                    p[i][m] = 0.0;
                } else {
                    p[i][m] = f[m] + beta * p[i][m];
                    gpa -= f64::from(p[i][m] * f[m]);
                }
            }
        }
        let atoms = &self.run.atoms;
        let (pnorm, _, _) = force_norm_max(&p, &atoms.freeze, &atoms.freeze_dims);
        let minstep = smallest_step(&self.min.x, &p);
        self.search()?.p = p;
        if self.stepsize <= 0.0 {
            self.stepsize = ir.em_stepsize / pnorm;
        }
        // A slope that goes up comes from the direction before: once more without it.
        if gpa > 0.0 {
            self.search()?.beta = 0.0;
            return Ok(Pass::Again);
        }
        if f64::from(self.stepsize) < minstep {
            return Ok(Pass::Stop);
        }

        let at = self.run.intervals;
        self.write_trajectory(do_per_step(step, at.x), do_per_step(step, at.f), out)?;

        // The ends of the line: a is the point of the last step, c the trial.
        let a_epot = self.min.epot;
        let c = 0.0 + self.stepsize;
        self.cg_trial(c, out)?;
        let gpc = self.slope_at(&self.trial)?;
        let c_epot = self.trial.epot;
        let lower = is_lower(c_epot, a_epot, gpc);
        // The golden section, in double precision as the constants are upstream.
        #[allow(clippy::approx_constant, reason = "upstream has these digits")]
        let factor = if lower && gpc < 0.0 { 1.618_034 } else { 0.618_034 };
        self.stepsize = (f64::from(self.stepsize) * factor) as f32;

        if !lower {
            // There is a lower point between the ends.
            let mut line = Points { search: self, out };
            let taken =
                search_between(&mut line, (same_energy, true), a_epot, gpa, c, c_epot, gpc)?;
            match taken {
                Some((Taken::Far, _)) => {}
                Some((Taken::Near, _)) => {
                    let search = self.cg.as_mut().ok_or_else(missing)?;
                    std::mem::swap(&mut self.trial, &mut search.a);
                }
                None => {
                    // No lower energy: the end if the direction was the force alone,
                    // otherwise once more with the force alone.
                    let search = self.search()?;
                    if search.beta == 0.0 {
                        return Ok(Pass::Stop);
                    }
                    search.beta = 0.0;
                    return Ok(Pass::Next);
                }
            }
        }

        // The point that is taken is in `trial`. β for the next direction.
        let nstcg = i64::from(ir.nstcgsteep);
        let mut beta = if nstcg != 0 && step % nstcg == 0 {
            0.0
        } else {
            let mut sum = 0.0_f64;
            for i in 0..n {
                let frozen = self.frozen(i);
                let (fm, fb) = (self.min.f[i], self.trial.f[i]);
                for m in 0..3 {
                    if !frozen[m] {
                        sum += f64::from((fb[m] - fm[m]) * fb[m]);
                    }
                }
            }
            (sum / f64::from(self.min.fnorm * self.min.fnorm)) as f32
        };
        if beta.abs() > 5.0 {
            beta = 0.0;
        }
        std::mem::swap(&mut self.min, &mut self.trial);
        self.search()?.beta = beta;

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
        let search = self.search()?;
        (search.logged, search.wrote_energies) = (log, energies);
        search.converged = converged;
        Ok(Pass::Next)
    }

    /// What follows the loop over the steps, up to the last energies.
    fn cg_end(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<bool> {
        let ir = self.run.ir;
        let search = self.search()?;
        let (mut converged, logged, wrote) =
            (search.converged, search.logged, search.wrote_energies);
        if converged {
            // That last step was never made.
            self.count -= 1;
        }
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

    /// The last point, where the step has not written it already.
    pub(super) fn cg_finish(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        out.message("\nwriting lowest energy coordinates.\n")?;
        let at = self.run.intervals;
        let x = !do_per_step(self.count, at.x);
        let f = at.f > 0 && !do_per_step(self.count, at.f);
        self.write_trajectory(x, f, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A line whose energies and slopes are told in advance.
    struct Told {
        points: Vec<(f32, f64)>,
        asked: Vec<f32>,
        kept: Vec<bool>,
    }

    impl Line for Told {
        fn compute(&mut self, b: f32) -> GmxResult<(f32, f64)> {
            self.asked.push(b);
            Ok(self.points[self.asked.len() - 1])
        }

        fn keep(&mut self, far: bool) {
            self.kept.push(far);
        }
    }

    fn told(points: &[(f32, f64)]) -> Told {
        Told { points: points.to_vec(), asked: Vec::new(), kept: Vec::new() }
    }

    #[test]
    fn the_ends_of_a_line_close_in_on_a_lower_point() {
        // Two points where the energy goes up take the place of the far end; the second is
        // lower than the start.
        let mut line = told(&[(0.2, 1.0), (-0.1, 0.5)]);
        let taken =
            search_between(&mut line, (same_energy, true), -0.05, -1.0, 1.0, 5.0, 3.0).unwrap();
        assert_eq!(taken, Some((Taken::Far, 0.125)));
        assert_eq!(line.asked, [0.25, 0.125]);
        assert_eq!(line.kept, [true, true]);

        // A point where it goes down takes the place of the near end, and the search goes
        // on while it is higher than the far end.
        let mut line = told(&[(6.0, -2.0), (4.0, 0.0)]);
        let taken =
            search_between(&mut line, (same_energy, true), 7.0, -1.0, 1.0, 5.0, 3.0).unwrap();
        assert_eq!(taken, Some((Taken::Near, 0.55)));
        // The second from the slopes -2 at 0.25 and 3 at 1.
        assert_eq!(line.asked, [0.25, 0.55]);
        assert_eq!(line.kept, [false, false]);

        // Of ends with the same energy the near one is taken.
        let mut line = told(&[(5.0, -2.0)]);
        let taken =
            search_between(&mut line, (same_energy, true), 7.0, -1.0, 1.0, 5.0, 3.0).unwrap();
        assert_eq!(taken, Some((Taken::Near, 0.25)));
        let mut line = told(&[(5.5, -2.0), (4.0, 1.0)]);
        let taken =
            search_between(&mut line, (same_energy, true), 7.0, -1.0, 1.0, 5.0, 3.0).unwrap();
        assert_eq!((taken, &line.kept[..]), (Some((Taken::Far, 0.55)), &[false, true][..]));
    }

    #[test]
    fn the_slopes_stay_those_of_the_first_points_where_they_do_not_follow() {
        // With the slopes -1 and 3 of the ends the second point is at 0.25 + 0.75 / 4;
        // with the slope -2 of the first point it was at 0.55.
        let mut line = told(&[(5.5, -2.0), (4.0, 1.0)]);
        let taken =
            search_between(&mut line, (same_energy, false), 7.0, -1.0, 1.0, 5.0, 3.0).unwrap();
        assert_eq!(line.asked, [0.25, 0.4375]);
        assert_eq!(taken, Some((Taken::Far, 0.4375)));
        // And a far end that is replaced keeps the slope of the trial: 0.25 again.
        let mut line = told(&[(8.0, 9.0), (4.0, 1.0)]);
        let taken =
            search_between(&mut line, (same_energy, false), 7.0, -1.0, 1.0, 5.0, 3.0).unwrap();
        assert_eq!(line.asked, [0.25, 0.0625]);
        assert_eq!(taken, Some((Taken::Far, 0.0625)));
    }

    #[test]
    fn a_line_without_a_lower_point_is_given_up() {
        // The energy of the start, as far as single precision tells.
        let mut line = told(&[(-100.0, 1.0)]);
        assert_eq!(
            search_between(&mut line, (same_energy, true), -100.0, -1.0, 1.0, 5.0, 3.0).unwrap(),
            None
        );
        assert_eq!(line.asked.len(), 1);
        // Lower by one unit in the last place is the same, by two it is lower.
        let mut line = told(&[(-100.000_01, 1.0)]);
        assert_eq!(
            search_between(&mut line, (same_energy, true), -100.0, -1.0, 1.0, 5.0, 3.0).unwrap(),
            None
        );
        let mut line = told(&[(-100.000_02, 1.0)]);
        let taken =
            search_between(&mut line, (same_energy, true), -100.0, -1.0, 1.0, 5.0, 3.0).unwrap();
        assert_eq!(taken, Some((Taken::Far, 0.25)));

        // 20 points that are all higher than the start.
        let mut line = told(&[(1.0, 1.0); 25]);
        assert_eq!(
            search_between(&mut line, (same_energy, true), 0.5, -1.0, 1.0, 5.0, 3.0).unwrap(),
            None
        );
        assert_eq!(line.asked.len(), 20);
        // The far end comes closer each time.
        assert!(line.asked.windows(2).all(|w| w[1] < w[0]));
        // The 20th counts as none even if it is lower.
        let mut points = vec![(1.0, 1.0); 19];
        points.push((0.0, 1.0));
        let mut line = told(&points);
        assert_eq!(
            search_between(&mut line, (same_energy, true), 0.5, -1.0, 1.0, 5.0, 3.0).unwrap(),
            None
        );
        points[18] = (0.0, 1.0);
        let mut line = told(&points);
        let taken =
            search_between(&mut line, (same_energy, true), 0.5, -1.0, 1.0, 5.0, 3.0).unwrap();
        assert_eq!((taken.map(|t| t.0), line.asked.len()), (Some(Taken::Far), 19));
    }

    #[test]
    fn the_smallest_step_is_relative_to_positions_of_at_least_one() {
        // Each dimension moves by one part of its position, the first of 1 nm.
        let step = smallest_step(&[[0.5, 2.0, -4.0]], &[[1.0, 2.0, 4.0]]);
        assert_eq!(step, f64::from(EPS));
        // Two atoms, one of which does not move: the mean is over all dimensions.
        let step = smallest_step(&[[0.0; 3], [8.0; 3]], &[[0.0; 3], [16.0; 3]]);
        assert_eq!(step, f64::from(EPS) / 2.0_f64.sqrt());
    }

    #[test]
    fn a_trial_is_taken_if_it_is_lower_or_as_good_as_lower() {
        let from = -100.0_f32;
        // sqrt(eps) of 100 is 0.0345.
        assert!(is_lower(-100.001, from, 1.0));
        assert!(is_lower(-99.97, from, -1.0));
        assert!(!is_lower(-99.97, from, 1.0));
        assert!(!is_lower(-99.97, from, 0.0));
        assert!(!is_lower(-99.96, from, -1.0));
        assert!(!is_lower(from, from, 1.0));
        assert!(is_lower(from, from, -1.0));
        // The rise is relative to the size of the energy, whatever its sign.
        assert!(is_lower(100.03, 100.0, -1.0));
        assert!(!is_lower(100.04, 100.0, -1.0));
    }

    #[test]
    fn the_point_between_the_ends_is_where_the_slope_would_be_zero() {
        assert_eq!(between(0.0, 1.0, -1.0, 3.0), 0.25);
        assert_eq!(between(2.0, 4.0, -3.0, 1.0), 3.5);
        // Slopes of one sign, or none at an end: the middle.
        assert_eq!(between(2.0, 4.0, -3.0, -1.0), 3.0);
        assert_eq!(between(2.0, 4.0, 1.0, 3.0), 3.0);
        assert_eq!(between(2.0, 4.0, 0.0, 3.0), 3.0);
        assert_eq!(between(2.0, 4.0, -3.0, 0.0), 3.0);
        // Rounding puts the point on the far end, or on the near one.
        assert_eq!(between(2.0, 4.0, -1.0, 1e-30), 3.0);
        assert_eq!(between(2.0, 4.0, -1e-30, 1.0), 3.0);
    }
}
