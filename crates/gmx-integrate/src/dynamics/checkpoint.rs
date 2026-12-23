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
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/mdrun/md.cpp, src/gromacs/mdlib/md_support.cpp,
//   src/gromacs/mdlib/update.cpp, src/gromacs/mdlib/trajectory_writing.cpp,
//   src/gromacs/fileio/checkpoint.cpp @ ee69e670

//! Checkpoints of a run, and how a run goes on from one.
//!
//! A checkpoint has the state in which a step starts, after the search for pairs and before
//! any output of that step. The run that goes on from it does this step once more, so that
//! all that the first run wrote from this step on is written again.

use gmx_bonded::distance_restraints::{DistanceHistory, DistanceRestraints};
use gmx_bonded::orientation_restraints::{OrientationHistory, OrientationRestraints};
use gmx_core::{GmxError, GmxResult, Matrix3};
use gmx_io::cpt::{Checkpoint, EkinState, Header, State};
use gmx_io::tpr::{InputRec, TprState};
use gmx_topology::Mtop;

use super::{Dynamics, DynamicsOptions, DynamicsOutput};
use crate::coupling::pressure::BarostatState;
use crate::coupling::trotter::NoseHooverState;
use crate::expanded::ExpandedEnsemble;
use crate::forces::unsupported;
use crate::leapfrog::{PressureCoupling, TemperatureCoupling};
use crate::list_tuning::tune_pair_list;
use crate::pull::Pull;
use crate::verlet_buffer::ClusterSizes;

fn mismatch(m: impl Into<String>) -> GmxError {
    GmxError::InconsistentInput(m.into())
}

/// What a run needs to go on from a checkpoint.
#[derive(Debug, Clone)]
pub struct Continuation<'a> {
    ir: InputRec,
    /// The λ state in the run input. The masses are those of this state in an expanded ensemble,
    /// also after moves to others, as upstream (F-141).
    first_state: i32,
    checkpoint: &'a Checkpoint,
    append: bool,
}

impl<'a> Continuation<'a> {
    /// Prepares to go on with the run of `ir` from `checkpoint` (`load_checkpoint`). With
    /// `append` the output goes on in the files of the run, else it starts new ones, and
    /// with them new averages.
    ///
    /// # Errors
    /// `InconsistentInput` if the checkpoint is behind the end of the run or of another
    /// integrator, `NotImplemented` if the modular simulator wrote it.
    pub fn new(ir: &InputRec, checkpoint: &'a Checkpoint, append: bool) -> GmxResult<Self> {
        let header = &checkpoint.header;
        if header.integrator != ir.e_i {
            return Err(mismatch("the checkpoint is of a run with another integrator"));
        }
        if header.modular_simulator {
            return Err(unsupported("checkpoints of the modular simulator"));
        }
        let first_state = ir.fepvals.init_fep_state;
        let mut ir = ir.clone();
        ir.continuation = true;
        if ir.nsteps >= 0 {
            let left = ir
                .nsteps
                .checked_add(ir.init_step)
                .and_then(|end| end.checked_sub(header.step))
                .filter(|&left| left >= 0);
            let Some(left) = left else {
                return Err(mismatch(format!(
                    "the input has {} steps from step {}, but the checkpoint is at step {}",
                    ir.nsteps, ir.init_step, header.step
                )));
            };
            ir.nsteps = left;
        }
        ir.init_step = header.step;
        if ir.efep != 0 || ir.sim_temp {
            ir.fepvals.init_fep_state =
                checkpoint.state.fep_state.unwrap_or(ir.fepvals.init_fep_state);
        }
        ir.simulation_part = header.simulation_part.saturating_add(1);
        Ok(Self { ir, first_state, checkpoint, append })
    }

    /// The parameters of the rest of the run.
    #[must_use]
    pub fn input(&self) -> &InputRec {
        &self.ir
    }

    /// Sets the interval between searches and the cut-off of the pair list for the state of
    /// the checkpoint, as [`tune_pair_list`] does. Returns what the log tells about it.
    ///
    /// # Errors
    /// `InconsistentInput` without positions and box in the checkpoint, and errors of
    /// [`tune_pair_list`].
    pub fn tune_pair_list(
        &mut self,
        mtop: &Mtop,
        interval: Option<i32>,
        clusters: ClusterSizes,
    ) -> GmxResult<Vec<String>> {
        let state = &self.checkpoint.state;
        let (Some(x), Some(b)) = (&state.x, &state.box_) else {
            return Err(mismatch("the checkpoint has no positions or no box"));
        };
        tune_pair_list(&mut self.ir, mtop, x, b, interval, clusters)
    }

    /// Sets the number of steps that are left; a negative number has no end.
    pub fn set_num_steps(&mut self, steps: i64) {
        self.ir.nsteps = steps;
    }
}

/// Which parts of the state a file has.
fn parts(s: &State) -> [(&'static str, bool); 21] {
    [
        ("lambda", s.lambda.is_some()),
        ("box", s.box_.is_some()),
        ("box shape", s.box_rel.is_some()),
        ("box velocity", s.box_velocity.is_some()),
        ("pressure", s.pressure_prev.is_some()),
        ("thermostat chains", s.nose_hoover_xi.is_some()),
        ("velocities of the thermostat chains", s.nose_hoover_vxi.is_some()),
        ("thermostat integral", s.thermostat_integral.is_some()),
        ("positions", s.x.is_some()),
        ("velocities", s.v.is_some()),
        ("distance restraints", s.disre_init.is_some() || s.disre_rm3tav.is_some()),
        ("orientation restraints", s.orire_init.is_some() || s.orire_dtav.is_some()),
        ("constraint virial", s.shake_virial_prev.is_some()),
        ("force virial", s.force_virial_prev.is_some()),
        ("barostat velocity", s.veta.is_some()),
        ("initial volume", s.vol0.is_some()),
        ("barostat chains", s.barostat_xi.is_some()),
        ("velocities of the barostat chains", s.barostat_vxi.is_some()),
        ("free-energy state", s.fep_state.is_some()),
        ("barostat integral", s.barostat_integral.is_some()),
        ("pull groups", s.pull_com_prev_step.is_some()),
    ]
}

fn fits<T, U>(ours: &[T], theirs: &[U], what: &str) -> GmxResult<()> {
    if ours.len() == theirs.len() {
        Ok(())
    } else {
        Err(mismatch(format!("the checkpoint is of a run with another number of {what}")))
    }
}

impl<'a> Dynamics<'a> {
    /// Goes on with a run. `start` is the state of the run input, which tells what the state
    /// must have.
    ///
    /// # Errors
    /// As [`Dynamics::new`], and `InconsistentInput` when the checkpoint does not fit to the
    /// input.
    pub fn resume(
        continuation: &'a Continuation<'_>,
        mtop: &'a Mtop,
        start: &TprState,
        options: DynamicsOptions,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<Self> {
        let state = &continuation.checkpoint.state;
        let now = state.x.as_deref().zip(state.box_.as_ref());
        let first = Some(continuation.first_state);
        let mut run = Self::prepare(&continuation.ir, mtop, start, options, now, first, false)?;
        run.resumed = true;
        run.restore(continuation)?;
        run.start(out)?;
        Ok(run)
    }

    fn restore(&mut self, continuation: &Continuation<'_>) -> GmxResult<()> {
        let Checkpoint { header, state, ekin, energy_history, .. } = continuation.checkpoint;
        if usize::try_from(header.num_atoms).ok() != Some(self.state.x.len()) {
            return Err(mismatch(format!(
                "the checkpoint is of {} atoms, the system has {}",
                header.num_atoms,
                self.state.x.len()
            )));
        }
        for ((what, ours), (_, theirs)) in parts(&self.stored_state()).iter().zip(parts(state)) {
            if *ours != theirs {
                return Err(mismatch(format!(
                    "the run {} {what} in its state, the checkpoint {}",
                    if *ours { "has" } else { "does not have" },
                    if theirs { "has" } else { "does not" },
                )));
            }
        }
        let to = &mut self.state;
        if let (Some(x), Some(v)) = (&state.x, &state.v) {
            fits(&to.x, x, "atoms")?;
            fits(&to.v, v, "atoms")?;
            to.x.clone_from(x);
            to.v.clone_from(v);
        }
        for (to, from) in [
            (&mut to.barostat.box_, &state.box_),
            (&mut to.barostat.box_rel, &state.box_rel),
            (&mut to.barostat.boxv, &state.box_velocity),
            (&mut to.pressure_previous, &state.pressure_prev),
            (&mut to.constraint_virial_previous, &state.shake_virial_prev),
            (&mut to.force_virial_previous, &state.force_virial_prev),
        ] {
            *to = from.unwrap_or(*to);
        }
        if let Some(deform) = &mut self.deform {
            deform.reference_box = to.barostat.box_;
        }
        to.barostat.baros_integral = state.barostat_integral.unwrap_or(0.0);
        let chains = &mut to.nose_hoover;
        for (to, from, what) in [
            (&mut to.therm_integral, &state.thermostat_integral, "temperature groups"),
            (&mut chains.xi, &state.nose_hoover_xi, "thermostat chains"),
            (&mut chains.vxi, &state.nose_hoover_vxi, "thermostat chains"),
            (&mut chains.barostat_xi, &state.barostat_xi, "barostat chains"),
            (&mut chains.barostat_vxi, &state.barostat_vxi, "barostat chains"),
        ] {
            if let Some(from) = from {
                fits(to, from, what)?;
                to.clone_from(from);
            }
        }
        chains.veta = state.veta.unwrap_or(0.0);
        chains.vol0 = state.vol0.unwrap_or(0.0);

        let distances = state.disre_init.zip(state.disre_rm3tav.clone());
        let orientations = state.orire_init.zip(state.orire_dtav.clone());
        self.forces.set_restraint_history(
            &self.state.x,
            distances.map(|(init_factor, rm3tav)| DistanceHistory { init_factor, rm3tav }),
            orientations.map(|(init_factor, tensors)| OrientationHistory { init_factor, tensors }),
        )?;

        if let (Some(pull), Some(centres)) = (self.forces.pull_mut(), &state.pull_com_prev_step) {
            pull.restore_previous_centres(centres)?;
        }
        if let Some(history) = &continuation.checkpoint.pull_history {
            self.pull_output.restore(history)?;
        }

        match (&mut self.expanded, &continuation.checkpoint.free_energy_history) {
            (Some(expanded), Some(history)) => expanded.restore(history)?,
            (None, None) => {}
            _ => return Err(mismatch("only one of run and checkpoint is of an expanded ensemble")),
        }

        if let Some(ekin) = ekin.as_ref().filter(|e| e.has_kinetic_energies) {
            fits(&self.groups, &ekin.half_step, "temperature groups")?;
            fits(&self.groups, &ekin.full_step, "temperature groups")?;
            for scale in [&ekin.scale_full_step, &ekin.scale_half_step, &ekin.velocity_scale] {
                fits(&self.groups, scale, "temperature groups")?;
            }
            for (i, g) in self.groups.iter_mut().enumerate() {
                g.ekinh = ekin.half_step[i];
                g.ekinf = ekin.full_step[i];
                g.ekinscalef_nhc = ekin.scale_full_step[i];
                g.ekinscaleh_nhc = ekin.scale_half_step[i];
                g.vscale_nhc = ekin.velocity_scale[i];
            }
            self.kinetic.dekindl = ekin.dekin_dlambda;
            self.kinetic.mvcos = ekin.mvcos;
            self.kinetic_energies_read = true;
        }
        if let Some(history) = energy_history.as_ref().filter(|_| continuation.append) {
            self.output.restore(history)?;
            self.history = history.clone();
        }
        Ok(())
    }

    /// What the state in a file has for this run (`set_state_entries`).
    fn stored_state(&self) -> State {
        let (options, s) = (&self.pressure_options, &self.state);
        let BarostatState { box_, box_rel, boxv, baros_integral } = &s.barostat;
        let NoseHooverState { xi, vxi, barostat_xi, barostat_vxi, veta, vol0, .. } = &s.nose_hoover;
        let matrix = |used: bool, m: &Matrix3| used.then_some(*m);
        let mttk = options.pcoupl == PressureCoupling::Mttk;
        let has_box_velocity = mttk || options.pcoupl == PressureCoupling::ParrinelloRahman;
        let chains = |used: bool, v: &[f64]| used.then(|| v.to_vec());
        let nose_hoover = self.tcoupl == TemperatureCoupling::NoseHoover;
        let heat =
            matches!(self.tcoupl, TemperatureCoupling::VRescale | TemperatureCoupling::Berendsen);
        let work =
            matches!(options.pcoupl, PressureCoupling::Berendsen | PressureCoupling::CRescale);
        let distances = self.forces.distance_restraints().and_then(DistanceRestraints::history);
        let orientations =
            self.forces.orientation_restraints().and_then(OrientationRestraints::history);
        let perturbed = self.ir.efep != 0 || self.ir.expanded;
        State {
            box_: Some(*box_),
            box_rel: matrix(options.preserves_shape(), box_rel),
            box_velocity: matrix(has_box_velocity, boxv),
            pressure_prev: matrix(has_box_velocity, &s.pressure_previous),
            nose_hoover_xi: chains(nose_hoover, xi),
            nose_hoover_vxi: chains(nose_hoover, vxi),
            thermostat_integral: chains(heat, &s.therm_integral),
            x: Some(s.x.clone()),
            v: Some(s.v.clone()),
            shake_virial_prev: matrix(mttk, &s.constraint_virial_previous),
            force_virial_prev: matrix(mttk, &s.force_virial_previous),
            veta: mttk.then_some(*veta),
            vol0: mttk.then_some(*vol0),
            barostat_xi: chains(mttk, barostat_xi),
            barostat_vxi: chains(mttk, barostat_vxi),
            barostat_integral: work.then_some(*baros_integral),
            disre_init: distances.map(|h| h.init_factor),
            disre_rm3tav: distances.map(|h| h.rm3tav.clone()),
            orire_init: orientations.map(|h| h.init_factor),
            orire_dtav: orientations.map(|h| h.tensors.clone()),
            lambda: perturbed.then_some(s.lambda),
            fep_state: perturbed.then_some(s.fep_state),
            pull_com_prev_step: self
                .forces
                .pull()
                .filter(|p| p.params().set_pbc_ref_to_prev_step_com)
                .map(Pull::previous_centres),
        }
    }

    /// The checkpoint of this step. Names, times and output files are left to the caller.
    pub(super) fn checkpoint(&mut self, step: i64, time: f64) -> GmxResult<Checkpoint> {
        self.output.fill_history(&mut self.history)?;
        let ir = self.ir;
        let groups = &self.groups;
        let count = |n: usize| {
            i32::try_from(n).map_err(|_| GmxError::InvalidInput("too many atoms or groups".into()))
        };
        Ok(Checkpoint {
            header: Header {
                double_precision: Some(false),
                num_atoms: count(self.state.x.len())?,
                num_temperature_groups: count(groups.len())?,
                nose_hoover_chain_length: ir.opts.nhchainlength,
                num_barostat_chains: i32::from(
                    self.pressure_options.pcoupl == PressureCoupling::Mttk,
                ),
                integrator: ir.e_i,
                simulation_part: ir.simulation_part,
                step,
                time,
                num_ranks: 1,
                dd_cells: [0; 3],
                num_lambda: if self.expanded.is_some() { ir.fepvals.n_lambda } else { 0 },
                ..Header::default()
            },
            state: self.stored_state(),
            ekin: Some(EkinState {
                num_tensors: count(groups.len())?,
                half_step: groups.iter().map(|g| g.ekinh).collect(),
                full_step: groups.iter().map(|g| g.ekinf).collect(),
                scale_full_step: groups.iter().map(|g| g.ekinscalef_nhc).collect(),
                scale_half_step: groups.iter().map(|g| g.ekinscaleh_nhc).collect(),
                velocity_scale: groups.iter().map(|g| g.vscale_nhc).collect(),
                dekin_dlambda: self.kinetic.dekindl,
                mvcos: self.kinetic.mvcos,
                has_kinetic_energies: true,
                ..EkinState::default()
            }),
            energy_history: Some(self.history.clone()),
            pull_history: self.pull_output.history().cloned(),
            free_energy_history: self.expanded.as_ref().map(ExpandedEnsemble::stored_history),
            ..Checkpoint::default()
        })
    }
}
