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
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/mdrun/minimize.cpp @ ee69e670

//! Energy minimization by steepest descent (`LegacySimulator::do_steep`).
//!
//! Every step moves all atoms along the forces, the one with the largest force by the step
//! size. A step that lowers the potential energy is accepted and the step size grows by a
//! fifth; otherwise the step is tried again from the same point with half the size. The
//! search ends when the largest force is below `emtol`, after `nsteps` steps, or when the
//! step size is below what single precision resolves.
//!
//! Positions are constrained after each move, and the components of the forces along
//! constraints are taken out. A move that cannot be constrained counts as one with infinite
//! energy.
//!
//! [`Minimization::new`] prepares the search, [`Minimization::step`] tries one step,
//! [`Minimization::finish`] writes what is at the end and [`Minimization::report`] tells it. Texts for the user go to
//! [`DynamicsOutput::message`].
//!
//! Faithful to upstream: the time of a frame is the number of the step; the count of steps
//! in the last text is one more than the number of the last step; with a number of steps
//! below zero the text at the end says "did not converge" also when the step size ended
//! the search; the pair list is made again when an atom moved by more than half the
//! buffer since the last search, and after a search that put an atom into the box.
//!
//! Conjugate gradients are in [`cg`], L-BFGS in [`lbfgs`].
//!
//! Not here: graphics cards, pulling with constraints, and shells. One rank, as [`Dynamics`].

use gmx_constraints::all::{ConstraintStep, ConstraintVariable};
use gmx_core::{GmxResult, Matrix3, RVec};
use gmx_io::ctext::{format_exp, format_general, pad_left};
use gmx_io::edr::EnergyName;
use gmx_io::tpr::{InputRec, TprState};
use gmx_topology::whole::make_molecules_whole;
use gmx_topology::{InteractionFunction as F, Mtop};

use super::{
    BONDED, Dynamics, DynamicsOptions, DynamicsOutput, DynamicsState, TrajectoryFrame, ZERO,
    has_lambda, log_lambdas, sum, tell,
};
use crate::coupling::calc_pres;
use crate::do_per_step;
use crate::energy::data::LambdaComponent;
use crate::energy::{
    ExtendedOutput, OrientationOutput, RestraintOutput, StepOutput, integrator, log_header,
};
use crate::forces::{ForceStep, check_potential_energy, unsupported};
use crate::leapfrog::bad;
use crate::list_tuning::pbc_type;
use crate::pull::Pull;
use gmx_core::timing::{Counter, WallCycles};

mod cg;
mod lbfgs;

const FEP: usize = LambdaComponent::Fep as usize;
/// The name that upstream gives the method in its texts.
const STEEP: &str = "Steepest Descents";
/// A step below this size (nm) changes nothing in single precision.
const SMALLEST_STEP: f64 = 1e-6;
/// Width of the lines of a warning.
const LINE_WIDTH: usize = 78;

/// A point of the search (`em_state_t`).
#[derive(Debug, Clone, Default)]
struct Point {
    x: Vec<RVec>,
    /// Forces, without the components along constraints.
    f: Vec<RVec>,
    epot: f32,
    /// Norm of the force.
    fnorm: f32,
    /// The largest force on an atom, and that atom.
    fmax: f32,
    a_fmax: Option<usize>,
    /// The number of the search for pairs that the point has seen last (`ddp_count`).
    search: i64,
}

/// How a search ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    /// The largest force is below the tolerance.
    Converged,
    /// The last step of the run input is done.
    Steps,
    /// The step size is too small to go on.
    StepSize,
}

/// A search for a minimum of the potential energy by steepest descent.
pub struct Minimization<'a> {
    run: Dynamics<'a>,
    /// The point with the lowest energy so far, and the one that is tried.
    min: Point,
    trial: Point,
    /// The largest displacement of an atom in the next step (nm).
    ustep: f32,
    /// The displacement per force.
    stepsize: f32,
    count: i64,
    accepted: i64,
    end: Option<End>,
    verbose: bool,
    /// The number of searches for pairs so far, less one.
    searches: i64,
    /// Positions at the last search.
    searched_at: Vec<RVec>,
    virial: Matrix3,
    pressure: Matrix3,
    /// What conjugate gradients have more.
    cg: Option<cg::Search>,
    /// What L-BFGS has more.
    lbfgs: Option<lbfgs::Search>,
}

/// The norm of the forces and the largest of them with its atom (`get_f_norm_max`). Frozen
/// dimensions do not count. Of equal forces the first is named.
fn force_norm_max(f: &[RVec], freeze: &[u16], dims: &[[bool; 3]]) -> (f32, f32, Option<usize>) {
    let mut norm2 = 0.0_f64;
    let mut max2 = 0.0_f32;
    let mut at = None;
    for (i, f) in f.iter().enumerate() {
        let frozen = dims[freeze.get(i).map_or(0, |&g| usize::from(g))];
        let mut fam = 0.0_f32;
        for m in 0..3 {
            if !frozen[m] {
                fam += f[m] * f[m];
            }
        }
        norm2 += f64::from(fam);
        if fam > max2 {
            max2 = fam;
            at = Some(i);
        }
    }
    (norm2.sqrt() as f32, max2.sqrt(), at)
}

/// The largest distance between two sets of positions (`maxCoordinateDifference`).
fn largest_move(a: &[RVec], b: &[RVec]) -> f32 {
    let mut most = 0.0_f32;
    for (a, b) in a.iter().zip(b) {
        let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        most = most.max(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    }
    most.sqrt()
}

/// Breaks lines at spaces so that none is longer than `width`, but for words that are
/// (`wrap_lines` without indentation).
fn wrap_lines(text: &str, width: usize) -> String {
    let buf = text.as_bytes();
    let at = |i: usize| buf.get(i).copied().unwrap_or(0);
    let mut out: Vec<u8> = Vec::with_capacity(buf.len());
    let mut start = 0;
    loop {
        // The last space of this pass, in the text and in the result.
        let (mut space, mut space_out) = (0, None);
        let mut i = start;
        while (i - start < width || space_out.is_none()) && at(i) != 0 {
            out.push(buf[i]);
            if buf[i] == b' ' {
                (space, space_out) = (i, Some(out.len() - 1));
            }
            // A line break that is not the last character starts a line.
            if buf[i] == b'\n' && at(i + 1) != 0 {
                start = i + 1;
            }
            i += 1;
        }
        if at(i) == b'\n' && at(i + 1) == 0 {
            out.push(buf[i]);
            i += 1;
        }
        if at(i) == 0 {
            break;
        }
        // A word that is longer than a line stays on its line.
        let fits = i - start <= width;
        start = space + 1;
        if let Some(space_out) = space_out {
            out.truncate(space_out + 1);
            if fits {
                out[space_out] = b'\n';
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The head of the search for the log and the user (`sp_header`).
fn header(name: &str, tolerance: f32, steps: i64) -> String {
    format!(
        "\n{name}:\n   Tolerance (Fmax)   = {}\n   Number of steps    = {steps:>12}\n",
        pad_left(&format_exp(f64::from(tolerance), 5), 12)
    )
}

/// Why a search ended without the forces that were asked for (`warn_step`).
fn warning(tolerance: f32, fmax: f32, last_step: bool, constraints: bool) -> String {
    let tolerance = format_general(f64::from(tolerance), 6, false);
    let text = if !fmax.is_finite() {
        "\nEnergy minimization has stopped because the force on at least one atom is not \
         finite. This usually means atoms are overlapping. Modify the input coordinates to \
         remove atom overlap or use soft-core potentials with the free energy code to avoid \
         infinite forces.\nYou could also be lucky that switching to double precision is \
         sufficient to obtain finite forces.\n"
            .to_owned()
    } else if last_step {
        format!(
            "\nEnergy minimization reached the maximum number of steps before the forces \
             reached the requested precision Fmax < {tolerance}.\n"
        )
    } else {
        format!(
            "\nEnergy minimization has stopped, but the forces have not converged to the \
             requested precision Fmax < {tolerance} (which may not be possible for your \
             system). It stopped because the algorithm tried to make a new step whose size \
             was too small, or there was no change in the energy since last step. Either \
             way, we regard the minimization as converged to within the available machine \
             precision, given your starting configuration and EM parameters.\n\nDouble \
             precision normally gives you higher accuracy, but this is often not needed for \
             preparing to run molecular dynamics.\n{}",
            if constraints {
                "You might need to increase your constraint accuracy, or turn\noff \
                 constraints altogether (set constraints = none in mdp file)\n"
            } else {
                ""
            }
        )
    };
    wrap_lines(&text, LINE_WIDTH)
}

impl<'a> Minimization<'a> {
    /// Whether the run input asks for an energy minimization (`EI_ENERGY_MINIMIZATION`), which
    /// [`Dynamics`] does not do.
    #[must_use]
    pub fn is_wanted(ir: &InputRec) -> bool {
        integrator::is_energy_minimization(ir.e_i)
    }

    /// Prepares a search from the state in a run input file, up to the first step. With
    /// `verbose` every step is told to [`DynamicsOutput::message`].
    ///
    /// Unless the run is a continuation, molecules are made whole and the positions
    /// are constrained.
    ///
    /// # Errors
    /// `NotImplemented` for what the module description names and for what [`Dynamics`]
    /// refuses; `InvalidInput` for SHAKE, as upstream, and for parameters that make no sense.
    pub fn new(
        ir: &'a InputRec,
        mtop: &'a Mtop,
        start: &TprState,
        options: DynamicsOptions,
        verbose: bool,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<Self> {
        if options.gpu.is_some() {
            return Err(unsupported("an energy minimization on a graphics card"));
        }
        let run = Dynamics::prepare(ir, mtop, start, options, None, None, true)?;
        if run.forces.pull().is_some_and(Pull::has_constraint) {
            return Err(unsupported("an energy minimization with constraint pulling"));
        }
        // Upstream tells this for constraints that are coupled to others; with the rest it stops
        // in the first step, because SHAKE cannot take the constraints out of forces.
        let constraints = [F::Constraints, F::ConstraintsNoCoupling];
        if ir.e_constr_alg == 1 && constraints.iter().any(|&f| mtop.ftype_count(f) > 0) {
            return Err(bad("Can not do energy minimization with SHAKE, use LINCS"));
        }
        let n = run.state.x.len();
        let lbfgs = if ir.e_i == integrator::LBFGS {
            if run.constraints.is_some() {
                return Err(bad(lbfgs::WITH_CONSTRAINTS));
            }
            Some(lbfgs::Search::new(n, ir.nbfgscorr)?)
        } else {
            None
        };
        // A point that was never evaluated names the first atom, as upstream's does.
        let point = || Point {
            x: vec![[0.0; 3]; n],
            f: vec![[0.0; 3]; n],
            a_fmax: Some(0),
            ..Point::default()
        };
        let mut search = Self {
            run,
            min: point(),
            trial: point(),
            ustep: ir.em_stepsize,
            stepsize: 0.0,
            count: 0,
            accepted: 0,
            end: None,
            verbose,
            searches: -1,
            searched_at: Vec::new(),
            virial: ZERO,
            pressure: ZERO,
            cg: (ir.e_i == integrator::CG).then(|| cg::Search::new(n)),
            lbfgs,
        };
        search.start(out)?;
        Ok(search)
    }

    /// What `init_em` and the start of `do_steep` do.
    fn start(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        let name = self.name();
        let note = if self.cg.is_some() {
            Some(cg::NOTE)
        } else {
            self.lbfgs.as_ref().map(|_| lbfgs::NOTE)
        };
        if let Some(note) = note {
            let note = wrap_lines(note, LINE_WIDTH);
            out.message(&note)?;
            out.log(&note)?;
        }
        let run = &mut self.run;
        let (ir, mtop) = (run.ir, run.mtop);
        if let Some(pull) = run.forces.pull() {
            out.log(pull.description())?;
        }
        if has_lambda(ir) {
            run.set_lambda(ir.init_step)?;
            out.log(&log_lambdas(&run.state.lambda, true))?;
        }
        if !ir.continuation && !ir.periodic_mols {
            let b = &run.state.barostat.box_;
            make_molecules_whole(mtop, pbc_type(ir)?, b, &mut run.state.x, None)?;
            run.construct_virtual_sites(false)?;
        }
        out.log(&format!("Initiating {name}\n"))?;
        if let Some(c) = run.constraints.as_mut().filter(|_| !ir.continuation) {
            let state = &mut run.state;
            let step = ConstraintStep {
                compute_rmsd: true,
                delta_step: 0,
                step_scaling: 1.0,
                lambda: state.lambda[FEP],
            };
            let from = state.x.clone();
            let b = &state.barostat.box_;
            let report =
                c.apply_to_positions(mtop, step, b, &from, &mut state.x, None, None, None, None)?;
            tell(&report, -1, out);
        }
        std::mem::swap(&mut self.trial.x, &mut run.state.x);
        let text = header(name, ir.em_tol, ir.nsteps);
        out.message(&text)?;
        out.log(&text)
    }

    /// The name of the method as upstream prints it.
    fn name(&self) -> &'static str {
        if self.cg.is_some() {
            cg::NAME
        } else if self.lbfgs.is_some() {
            lbfgs::NAME
        } else {
            STEEP
        }
    }

    /// The number of threads in use.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.run.threads()
    }

    /// The description of the pair lists for the log file.
    #[must_use]
    pub fn pair_lists(&self) -> &str {
        self.run.pair_lists()
    }

    /// The time spent in the parts of the search.
    #[must_use]
    pub fn wall_cycles(&self) -> &WallCycles {
        self.run.wall_cycles()
    }

    /// The names of the energy terms, for the head of the energy file.
    #[must_use]
    pub fn energy_names(&self) -> &[EnergyName] {
        self.run.energy_names()
    }

    /// The number of steps that were tried.
    #[must_use]
    pub fn steps_done(&self) -> i64 {
        self.count
    }

    /// The lowest potential energy so far, the largest force there and its atom.
    #[must_use]
    pub fn lowest(&self) -> (f32, f32, Option<usize>) {
        (self.min.epot, self.min.fmax, self.min.a_fmax)
    }

    /// The positions with the lowest energy so far.
    #[must_use]
    pub fn positions(&self) -> &[RVec] {
        &self.min.x
    }

    /// Moves from the lowest point along `direction`, or along its forces, by `stepsize` for
    /// each unit of them (`do_em_step`). Returns whether the new positions could be
    /// constrained. `count` is the step that is told with a warning of the constraints.
    fn move_atoms(
        &mut self,
        direction: Option<&[RVec]>,
        stepsize: f32,
        count: i64,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<bool> {
        let run = &mut self.run;
        let (from, to) = (&self.min, &mut self.trial);
        let direction = direction.unwrap_or(&from.f);
        let atoms = &run.atoms;
        for (i, x) in to.x.iter_mut().enumerate() {
            let frozen = atoms.freeze_dims[atoms.freeze.get(i).map_or(0, |&g| usize::from(g))];
            for m in 0..3 {
                x[m] = if frozen[m] {
                    from.x[i][m]
                } else {
                    from.x[i][m] + stepsize * direction[i][m]
                };
            }
        }
        to.search = from.search;
        let Some(c) = &mut run.constraints else { return Ok(true) };
        let _time = run.cycles.start(Counter::Constraints);
        let step = ConstraintStep {
            compute_rmsd: true,
            delta_step: 0,
            step_scaling: 1.0,
            lambda: run.state.lambda[BONDED],
        };
        let b = &run.state.barostat.box_;
        let report =
            c.apply_to_positions(run.mtop, step, b, &from.x, &mut to.x, None, None, None, None)?;
        tell(&report, count, out);
        Ok(report.ok)
    }

    /// Energies and forces at the point that is tried (`EnergyEvaluator::run`).
    ///
    /// # Errors
    /// `Internal` for a potential energy that is not finite, told with `count` as the step.
    fn evaluate(&mut self, first: bool, count: i64) -> GmxResult<()> {
        let run = &mut self.run;
        let ir = run.ir;
        // The run has the point while it is worked on.
        std::mem::swap(&mut self.trial.x, &mut run.state.x);
        std::mem::swap(&mut self.trial.f, &mut run.step_forces.f);
        run.construct_virtual_sites(false)?;
        let buffer = ir.rlist - ir.rcoulomb.max(ir.rvdw);
        let search = if first || buffer <= 0.0 || self.trial.search != self.searches {
            true
        } else {
            2.0 * largest_move(&self.searched_at, &run.state.x) > buffer
        };
        if search {
            self.searches += 1;
            self.trial.search = self.searches;
            if buffer > 0.0 {
                self.searched_at.clone_from(&run.state.x);
            }
        }
        let what = ForceStep { search, virial: true, energy: true };
        let state = &mut run.state;
        let b = state.barostat.box_;
        let (energies, forces) = (&mut run.energies, &mut run.step_forces);
        // Upstream's minimizers do not ask for dV/dλ (no `GMX_FORCE_DHDL`).
        run.forces.set_lambda_derivatives(false);
        run.forces.calculate(what, ir.init_t, &b, &mut state.x, None, energies, forces)?;
        // As `do_force` of upstream does for every point. The point goes back first, so
        // that the run is whole when an error is told.
        let valid = check_potential_energy(count, false, &run.energies, ir);
        if valid.is_err() {
            std::mem::swap(&mut self.trial.x, &mut run.state.x);
            std::mem::swap(&mut self.trial.f, &mut run.step_forces.f);
            return valid;
        }
        self.trial.epot = run.energies.term[F::PotentialEnergy.index()];
        self.virial = run.step_forces.virial;
        if let Some(c) = &mut run.constraints {
            let _time = run.cycles.start(Counter::Constraints);
            let step = ConstraintStep {
                compute_rmsd: false,
                delta_step: 0,
                step_scaling: 1.0,
                lambda: state.lambda[BONDED],
            };
            let (mut dhdl, mut virial) = (0.0, ZERO);
            c.apply_to_derivative(
                run.mtop,
                ConstraintVariable::ForceDisplacement,
                step,
                &b,
                &state.x,
                &mut run.step_forces.f,
                Some(&mut dhdl),
                Some(&mut virial),
            )?;
            run.energies.term[F::DHdLambdaConstraint.index()] += dhdl;
            self.virial = sum(&run.step_forces.virial, &virial);
        }
        // There is no kinetic energy.
        let (pressure, scalar) = calc_pres(true, &b, &ZERO, &self.virial);
        self.pressure = pressure;
        run.energies.term[F::Pressure.index()] = scalar;
        run.sum_kinetic_lambda()?;
        let atoms = &run.atoms;
        let (fnorm, fmax, a_fmax) =
            force_norm_max(&run.step_forces.f, &atoms.freeze, &atoms.freeze_dims);
        std::mem::swap(&mut self.trial.x, &mut run.state.x);
        std::mem::swap(&mut self.trial.f, &mut run.step_forces.f);
        (self.trial.fnorm, self.trial.fmax, self.trial.a_fmax) = (fnorm, fmax, a_fmax);
        Ok(())
    }

    /// The energies of the point that was computed last, into the sums of the output
    /// (`addDataAtEnergyStep`).
    fn add_energies(&mut self) -> GmxResult<()> {
        let run = &mut self.run;
        let ir = run.ir;
        let time = self.count as f64;
        let data = StepOutput {
            time,
            total_mass: run.atoms.total_mass,
            energies: &run.energies,
            box_: &ZERO,
            extended: ExtendedOutput {
                box_velocity: ZERO,
                nose_hoover_xi: &[],
                nose_hoover_vxi: &[],
            },
            fep_state: 0,
            virial: &self.virial,
            pressure: &self.pressure,
            kinetic: None,
            dipole: run.step_forces.dipole,
            constraint_rmsd: run.constraints.as_ref().map_or(0.0, |c| c.rmsd()),
        };
        run.output.add_step(&data, ir, false, false)?;
        Ok(())
    }

    /// The energies of an accepted step, for the energy file and the log.
    fn write_energies(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        self.add_energies()?;
        let run = &mut self.run;
        let ir = run.ir;
        let (count, time) = (self.count, self.count as f64);
        let wanted = |every: i32| do_per_step(self.accepted, i64::from(every));
        let distances = run.forces.distance_restraints().filter(|_| wanted(ir.nstdisreout));
        let orientations = run.forces.orientation_restraints().filter(|_| wanted(ir.nstorireout));
        let tensors = orientations.map(|o| o.eigen_output()).transpose()?;
        let restraints = RestraintOutput {
            distances: distances.map(|d| d.distances()),
            orientations: orientations.map(|o| OrientationOutput {
                averages: o.orientations(),
                current: o.orientations_now(),
                tensors: tensors.as_deref().unwrap_or_default(),
            }),
        };
        if let Some(frame) = run.output.frame(true, &restraints, Vec::new(), count, time)? {
            out.energies(&frame)?;
        }
        out.log(&run.output.log_energies()?)
    }

    fn write_trajectory(&self, x: bool, f: bool, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        if !(x || f) {
            return Ok(());
        }
        let state = &self.run.state;
        out.trajectory(&TrajectoryFrame {
            step: self.count,
            time: self.count as f64,
            box_: &state.barostat.box_,
            x: x.then_some(&self.min.x[..]),
            v: None,
            f: f.then_some(&self.min.f[..]),
            lambda: state.lambda[0],
            x_compressed: None,
        })
    }

    /// Tries one step. Returns `false` when the search has ended, after which
    /// [`Self::finish`] is to be called.
    ///
    /// # Errors
    /// Errors of forces, constraints and output.
    pub fn step(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<bool> {
        if self.end.is_some() {
            return Ok(false);
        }
        if self.cg.is_some() {
            return self.cg_step(out);
        }
        if self.lbfgs.is_some() {
            return self.lbfgs_step(out);
        }
        let ir = self.run.ir;
        let team = self.run.team.clone();
        let _time = self.run.cycles.start(Counter::Run);
        let (count, steps) = (self.count, ir.nsteps);
        let first = count == 0;
        let mut end = (steps >= 0 && count == steps).then_some(End::Steps);
        let valid = first || self.move_atoms(None, self.stepsize, count, out)?;
        if valid {
            team.enter(|| self.evaluate(first, count))?;
        } else {
            // A move that cannot be constrained.
            self.trial.epot = f32::INFINITY;
        }
        out.log(&log_header(count, count as f64))?;
        if first {
            self.min.epot = self.trial.epot;
        }
        let accept = first || self.trial.epot < self.min.epot;
        if self.verbose {
            let number = |v: f32, width, digits| pad_left(&format_exp(f64::from(v), digits), width);
            out.message(&format!(
                "Step={count:>5}, Dmax= {} nm, Epot= {} Fmax= {}, atom= {}{}",
                number(self.ustep, 6, 1),
                number(self.trial.epot, 12, 5),
                number(self.trial.fmax, 11, 5),
                self.trial.a_fmax.map_or(0, |a| a + 1),
                if accept { '\n' } else { '\r' },
            ))?;
        }
        if accept {
            self.write_energies(out)?;
            self.accepted += 1;
            if self.trial.fmax < ir.em_tol {
                end = Some(End::Converged);
            }
            std::mem::swap(&mut self.min, &mut self.trial);
            if !first {
                // In double precision, as the constant is upstream.
                self.ustep = (f64::from(self.ustep) * 1.2) as f32;
            }
            let wanted = |every: i64| do_per_step(self.accepted, every);
            let at = self.run.intervals;
            self.write_trajectory(wanted(at.x), wanted(at.f), out)?;
        } else {
            self.ustep *= 0.5;
        }
        // With a tiny force after the last step the division could be one by zero.
        if end != Some(End::Converged) {
            self.stepsize = self.ustep / self.min.fmax;
        }
        // Also when the last step has converged: both texts are written then.
        if count == steps || f64::from(self.ustep) < SMALLEST_STEP {
            let last = count == steps;
            let constraints = self.run.constraints.is_some();
            let text = warning(ir.em_tol, self.min.fmax, last, constraints);
            out.message(&text)?;
            out.log(&text)?;
            if end != Some(End::Converged) {
                end = Some(if last { End::Steps } else { End::StepSize });
            }
        }
        self.count += 1;
        self.end = end;
        Ok(end.is_none())
    }

    /// Writes the point with the lowest energy to the trajectory and hands it to
    /// [`DynamicsOutput::last_state`], without velocities. [`Self::report`] follows.
    ///
    /// # Errors
    /// Errors of the output.
    pub fn finish(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        if self.cg.is_some() {
            self.cg_finish(out)?;
        } else if self.lbfgs.is_some() {
            self.lbfgs_finish(out)?;
        } else {
            out.message("\nwriting lowest energy coordinates.\n")?;
            self.write_trajectory(true, self.run.intervals.f != 0, out)?;
        }
        let state = DynamicsState {
            x: self.min.x.clone(),
            v: Vec::new(),
            barostat: self.run.state.barostat,
            ..DynamicsState::default()
        };
        out.last_state(self.count, self.count as f64, &state)
    }

    /// Tells how the search ended, with the lowest energy and the forces there.
    ///
    /// # Errors
    /// Errors of the output.
    pub fn report(&self, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        let text = self.summary();
        out.message(&text)?;
        out.log(&text)?;
        if let Some(cg) = &self.cg {
            out.log(&cg.evaluations())?;
        }
        if let Some(lbfgs) = &self.lbfgs {
            out.log(&lbfgs.evaluations())?;
        }
        Ok(())
    }

    /// How the search ended (`print_converged`).
    fn summary(&self) -> String {
        let ir = self.run.ir;
        let tolerance = format_general(f64::from(ir.em_tol), 6, false);
        let (count, name) = (self.count, self.name());
        let how = if self.end == Some(End::Converged) {
            format!("\n{name} converged to Fmax < {tolerance} in {count} steps\n")
        } else if count < ir.nsteps {
            format!(
                "\n{name} converged to machine precision in {count} steps,\nbut did not reach \
                 the requested Fmax < {tolerance}.\n"
            )
        } else {
            format!("\n{name} did not converge to Fmax < {tolerance} in {count} steps.\n")
        };
        let number = |v: f64| pad_left(&format_exp(v, 7), 14);
        let per_atom = f64::from(self.min.fnorm) / (self.min.x.len() as f64).sqrt();
        format!(
            "{how}Potential Energy  = {}\nMaximum force     = {} on atom {}\nNorm of force     \
             = {}\n",
            number(f64::from(self.min.epot)),
            number(f64::from(self.min.fmax)),
            self.min.a_fmax.map_or(0, |a| a + 1),
            number(per_atom),
        )
    }

    /// Tries steps until the search ends, and finishes it.
    ///
    /// # Errors
    /// As for [`Self::step`].
    pub fn run(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        while self.step(out)? {}
        self.finish(out)?;
        self.report(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_break_at_spaces() {
        // Worked out by hand from upstream's loop.
        assert_eq!(wrap_lines("aa bb cc", 5), "aa\nbb cc");
        assert_eq!(wrap_lines("aa bb cc", 4), "aa\nbb\ncc");
        assert_eq!(wrap_lines("aa bb cc", 8), "aa bb cc");
        assert_eq!(wrap_lines("aa bb cc", 7), "aa bb\ncc");
        // A word that is longer than a line is not cut off from the next one.
        assert_eq!(wrap_lines("aaaaaaa bb", 4), "aaaaaaa bb");
        assert_eq!(wrap_lines("aaaaaaa bb cc", 4), "aaaaaaa bb\ncc");
        // A line of exactly the width that a line break follows is broken too, the last
        // line break is not.
        assert_eq!(wrap_lines("\naa bb\ncc dd ee\n", 5), "\naa\nbb\ncc\ndd ee\n");
        assert_eq!(wrap_lines("aa bb\n", 5), "aa bb\n");
        assert_eq!(wrap_lines("", 5), "");
    }

    #[test]
    fn the_first_of_the_largest_forces_is_named() {
        let f = [[1.0, 0.0, 0.0], [0.0, 3.0, 4.0], [5.0, 0.0, 0.0], [0.0, 9.0, 0.0]];
        let dims = [[false; 3], [false, true, false]];
        let (norm, max, at) = force_norm_max(&f, &[0, 0, 0, 1], &dims);
        assert_eq!((max, at), (5.0, Some(1)));
        assert_eq!(norm, 51.0_f32.sqrt());
        assert_eq!(force_norm_max(&[[0.0; 3]], &[], &dims), (0.0, 0.0, None));
    }
}
