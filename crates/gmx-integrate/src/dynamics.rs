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
// Ported from: src/gromacs/mdrun/md.cpp, src/gromacs/mdlib/update_vv.cpp,
//   src/gromacs/mdlib/md_support.cpp, src/gromacs/mdtypes/mdatoms.cpp,
//   src/gromacs/mdlib/trajectory_writing.cpp @ ee69e670

//! The loop over the steps of molecular dynamics (`LegacySimulator::do_md`), for the
//! integrators `md`, `sd`, `bd`, `md-vv` and `md-vv-avek`.
//!
//! [`Dynamics::new`] prepares a run, [`Dynamics::step`] does one step and [`Dynamics::run`]
//! all of them. What a run writes goes to a [`DynamicsOutput`]; files are left to the caller.
//!
//! One rank computes everything, without domain decomposition: atoms stay in the order of
//! the topology. What [`ForceCalculator`] refuses is refused here too, as are
//! exchanging ions and interactive dynamics. Expanded ensembles and simulated tempering need
//! velocity Verlet, as in `grompp`.
//!
//! Pairs of atoms that come into the cut-off between two searches are not missed, see
//! [`crate::forces`].
//!
//! `mdrun` uses another implementation of `md-vv` where it can (the modular simulator).
//! This is the one that it uses with `GMX_DISABLE_MODULAR_SIMULATOR`.

use std::sync::Arc;

use gmx_accel::Device;
use gmx_bonded::BondedTables;
use gmx_bonded::distance_restraints::DistanceRestraints;
use gmx_bonded::orientation_restraints::OrientationRestraints;
use gmx_bonded::table_files::WallTable;
use gmx_constraints::all::{
    ConstraintAlgorithm, ConstraintReport, ConstraintSettings, ConstraintStep, ConstraintVariable,
    Constraints, OtherConstraints,
};
use gmx_core::pbc::{Pbc, PbcType, correct_box};
use gmx_core::timing::{Counter, WallCycles};
use gmx_core::{GmxResult, Matrix3, RVec};
use gmx_io::cpt::{Checkpoint, EnergyHistory};
use gmx_io::edr::{EdrFrame, EnergyName};
use gmx_io::tpr::{InputRec, TprState};
use gmx_parallel::Team;
use gmx_topology::mtop::AtomGroupType;
use gmx_topology::whole::make_molecules_whole;
use gmx_topology::{Atom, InteractionFunction as F, Mtop};

use crate::card::{self, CardStep, CardUpdate};
use crate::com::{ComRemoval, ComRemovalMode, ComWarning, com_dimensions};
use crate::coupling::pressure::{
    BarostatState, Freeze, ParrinelloRahman, PressureCouplingType, PressureOptions, PressureStep,
    init_parrinello_rahman, scales_coordinates, update_pcouple_after_coordinates,
    update_pcouple_before_coordinates,
};
use crate::coupling::temperature::{
    Annealing, TemperatureGroup, TemperatureOptions, ThermostatState, andersen_randomize,
    rescale_velocities, update_tcouple,
};
use crate::coupling::trotter::{
    ExtendedMass, Integrator, NoseHooverState, TrotterInput, TrotterSequences, init_npt_masses,
    init_npt_vars, trotter_update,
};
use crate::coupling::{CoupledState, calc_pres, npt_energy, trace};
use crate::deform::BoxDeformation;
use crate::energy::data::{EnergyData, LambdaComponent};
use crate::energy::{
    EnergyOutput, EnergyOutputOptions, ExtendedOutput, KineticOutput, OrientationOutput,
    RestraintOutput, StepOutput, has_conserved_energy, integrator, log_annealing, log_header,
    log_order_tensors, output_setting, pressure_coupling, temperature_coupling,
};
use crate::expanded::ExpandedEnsemble;
use crate::forces::{
    CardForces, ForceCalculator, ForceStep, StepForces, check_potential_energy, unsupported,
};
use crate::kinetic::{
    FlowProfile, KineticEnergy, KineticInput, PerturbedMasses, compute_kinetic_energy,
    correct_for_flow_momentum, sum_ekin,
};
use crate::lambda::{Lambdas, current_lambdas, initial_lambdas};
use crate::leapfrog::{CouplingSteps, bad};
use crate::list_tuning::{self, pbc_type};
use crate::pull::Pull;
use crate::pull::output::{PullFile, PullOutput};
use crate::update::{
    BdStep, BoxVelocity, SdStage, SdStep, UpdateAtoms, finish_update, have_partially_frozen_groups,
    sd_constants, update_bd, update_sd, update_vv_positions, update_vv_velocities,
};
use crate::verlet_buffer::effective_atom_density;
use crate::{
    Acceleration, LeapfrogStep, PressureCoupling, SimdUpdate, TemperatureCoupling, do_per_step,
    update_md,
};

mod checkpoint;
mod minimize;
pub use checkpoint::Continuation;
pub use minimize::Minimization;

const MASS: usize = LambdaComponent::Mass as usize;
const BONDED: usize = LambdaComponent::Bonded as usize;
const ZERO: Matrix3 = [[0.0; 3]; 3];
/// Inverse mass of atoms that are frozen in all dimensions, so that constraints do not
/// divide by zero (`ALMOST_ZERO`).
const ALMOST_ZERO: f32 = 1e-30;
/// Interval at which velocities of virtual sites are kept up to date.
const VSITE_VELOCITY_INTERVAL: i64 = 1000;

/// Positions, velocities or forces of a step, as far as they are to be written.
#[derive(Debug, Clone, Copy)]
pub struct TrajectoryFrame<'a> {
    /// The step number.
    pub step: i64,
    /// Time (ps).
    pub time: f64,
    /// The box.
    pub box_: &'a Matrix3,
    /// Positions for the full-precision trajectory.
    pub x: Option<&'a [RVec]>,
    /// Velocities.
    pub v: Option<&'a [RVec]>,
    /// Forces.
    pub f: Option<&'a [RVec]>,
    /// The general component of λ.
    pub lambda: f32,
    /// Positions of all atoms for the compressed trajectory.
    pub x_compressed: Option<&'a [RVec]>,
}

/// Something a run wants to tell its user.
#[derive(Debug, Clone, PartialEq)]
pub enum Notice {
    /// Constraints were not fulfilled, or LINCS rotated bonds by a large angle.
    Constraints(ConstraintReport),
    /// A group moved fast before its motion was removed.
    CenterOfMass(ComWarning),
    /// Pressure coupling changes the box by more than 1%.
    LargePressureScaling,
    /// The box was too skewed and is replaced by an equivalent one.
    BoxCorrected,
}

/// Receives the output of a run. All methods do nothing unless they are implemented.
#[allow(unused_variables)]
pub trait DynamicsOutput: Send {
    /// Positions, velocities and forces at an output step.
    ///
    /// # Errors
    /// Ends the run.
    fn trajectory(&mut self, frame: &TrajectoryFrame<'_>) -> GmxResult<()> {
        Ok(())
    }
    /// A frame of the energy file.
    ///
    /// # Errors
    /// Ends the run.
    fn energies(&mut self, frame: &EdrFrame) -> GmxResult<()> {
        Ok(())
    }
    /// A line of `dhdl.xvg`, if [`writes_dhdl_file`] says that the run has one.
    ///
    /// # Errors
    /// Ends the run.
    fn free_energy(&mut self, line: &str) -> GmxResult<()> {
        Ok(())
    }
    /// A line for the file of the coordinates or the forces of pulling
    /// ([`crate::pull::output::writes_file`]).
    ///
    /// # Errors
    /// Ends the run.
    fn pull(&mut self, file: PullFile, line: &str) -> GmxResult<()> {
        Ok(())
    }
    /// Text for the log file.
    ///
    /// # Errors
    /// Ends the run.
    fn log(&mut self, text: &str) -> GmxResult<()> {
        Ok(())
    }
    /// Whether to write a checkpoint in this step. This is asked in steps with a search for
    /// pairs, but for the first step, and in the `last` one.
    fn wants_checkpoint(&mut self, step: i64, last: bool) -> bool {
        false
    }
    /// A checkpoint, before any other output of its step. The names of program, version,
    /// host, the times and the output files are empty.
    ///
    /// # Errors
    /// Ends the run.
    fn checkpoint(&mut self, checkpoint: Checkpoint) -> GmxResult<()> {
        Ok(())
    }
    /// The state that the last step starts from, which is the final structure and what the
    /// checkpoint at the end has. [`Dynamics::state`] is one update further afterwards.
    ///
    /// # Errors
    /// Ends the run.
    fn last_state(&mut self, step: i64, time: f64, state: &DynamicsState) -> GmxResult<()> {
        Ok(())
    }
    /// Something unusual happened in `step`.
    fn notice(&mut self, step: i64, notice: Notice) {}
    /// Text that upstream prints for the user while it runs, as an energy minimization has it.
    ///
    /// # Errors
    /// Ends the run.
    fn message(&mut self, text: &str) -> GmxResult<()> {
        Ok(())
    }
}

/// Discards everything.
impl DynamicsOutput for () {}

/// The constraints of pulling in a step.
#[derive(Debug)]
struct PullConstraints<'a> {
    pull: &'a mut Pull,
    masses: &'a [f32],
    pbc_type: PbcType,
    dt: f64,
    init_t: f64,
    step: i64,
}

impl OtherConstraints for PullConstraints<'_> {
    fn apply(
        &mut self,
        delta_step: i32,
        b: &Matrix3,
        x: &[RVec],
        xprime: &mut [RVec],
        v: Option<&mut [RVec]>,
        virial: Option<&mut Matrix3>,
    ) -> GmxResult<()> {
        let pbc = Pbc::new(self.pbc_type, b)?;
        let t = self.init_t + (self.step + i64::from(delta_step)) as f64 * self.dt;
        self.pull.constrain(self.masses, &pbc, self.dt, t, x, xprime, v, virial)
    }
}

/// The constraints of pulling, if it has any.
fn pull_constraints<'a>(
    ir: &InputRec,
    forces: &'a mut ForceCalculator,
    masses: &'a [f32],
    step: i64,
) -> GmxResult<Option<PullConstraints<'a>>> {
    let Some(pull) = forces.pull_mut().filter(|p| p.has_constraint()) else { return Ok(None) };
    let (dt, init_t) = (ir.delta_t, ir.init_t);
    Ok(Some(PullConstraints { pull, masses, pbc_type: pbc_type(ir)?, dt, init_t, step }))
}

/// What changes in a run and is needed to continue it, but for the kinetic energies
/// (`t_state`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DynamicsState {
    /// Positions.
    pub x: Vec<RVec>,
    /// Velocities, half a step earlier than the positions with leap-frog.
    pub v: Vec<RVec>,
    /// The box and what changes it.
    pub barostat: BarostatState,
    /// Heat given to each temperature group, with sign reversed.
    pub therm_integral: Vec<f64>,
    /// Nosé-Hoover chains and the MTTK barostat.
    pub nose_hoover: NoseHooverState,
    /// Pressure at the last coupling step, for Parrinello-Rahman coupling (`pres_prev`).
    pub pressure_previous: Matrix3,
    /// Virial of the constraints in the last step, for MTTK coupling (`svir_prev`).
    pub constraint_virial_previous: Matrix3,
    /// Virial of the forces in the last step, for MTTK coupling (`fvir_prev`).
    pub force_virial_previous: Matrix3,
    /// The λ of each component; zeros without free-energy perturbation.
    pub lambda: Lambdas,
    /// The λ state, negative if the run has none.
    pub fep_state: i32,
}

/// Masses that depend on λ.
#[derive(Debug, Clone, Default)]
struct MassPerturbation {
    perturbed: Vec<bool>,
    /// Masses of the end states.
    masses: [Vec<f32>; 2],
    totals: [f32; 2],
}

/// Whether a run has λ states: free-energy perturbation or simulated tempering.
fn has_lambda(ir: &InputRec) -> bool {
    ir.efep != 0 || ir.sim_temp
}

/// Whether a run writes `dhdl.xvg` (`init_mdoutf`).
#[must_use]
pub fn writes_dhdl_file(ir: &InputRec) -> bool {
    const SEPARATE: i32 = 0;
    has_lambda(ir)
        && ir.fepvals.nstdhdl > 0
        && ir.fepvals.separate_dhdl_file == SEPARATE
        && integrator::is_dynamics(ir.e_i)
}

/// Properties of the atoms (`MDAtoms`).
#[derive(Debug, Clone, Default)]
struct Atoms {
    mass: Vec<f32>,
    inv_mass: Vec<f32>,
    inv_mass_per_dim: Vec<RVec>,
    /// Physical mass of the system.
    total_mass: f32,
    freeze_dims: Vec<[bool; 3]>,
    freeze: Vec<u16>,
    temperature: Vec<u16>,
    acceleration: Vec<u16>,
    com: Vec<u16>,
    accelerations: Vec<RVec>,
    /// Set when masses depend on λ.
    perturbation: Option<MassPerturbation>,
}

/// Group numbers of the atoms, or nothing when all are in the first.
fn groups_of(mtop: &Mtop, kind: AtomGroupType, n: usize) -> Vec<u16> {
    let groups: Vec<u16> = (0..n).map(|i| u16::from(mtop.groups.group_of(kind, i))).collect();
    if groups.iter().all(|&g| g == 0) { Vec::new() } else { groups }
}

/// The mass of the system, with the rounding of upstream.
fn total_mass(mtop: &Mtop, mass: fn(&Atom) -> f32) -> f32 {
    let mut total = 0.0_f64;
    for block in &mtop.molblock {
        let kind = usize::try_from(block.type_).ok().and_then(|t| mtop.moltype.get(t));
        for atom in kind.iter().flat_map(|k| &k.atoms.atom) {
            total += f64::from(block.nmol as f32 * mass(atom));
        }
    }
    total as f32
}

impl Atoms {
    fn new(ir: &InputRec, mtop: &Mtop) -> GmxResult<Self> {
        let physical: Vec<f32> = mtop.atoms().map(|a| a.atom.m).collect();
        let n = physical.len();
        let mut freeze_dims: Vec<[bool; 3]> =
            ir.opts.n_freeze.iter().map(|f| f.map(|d| d != 0)).collect();
        if freeze_dims.is_empty() {
            freeze_dims.push([false; 3]);
        }
        let mut accelerations = ir.opts.acceleration.clone();
        if accelerations.is_empty() {
            accelerations.push([0.0; 3]);
        }
        let mut atoms = Self {
            total_mass: total_mass(mtop, |a| a.m),
            freeze_dims,
            freeze: groups_of(mtop, AtomGroupType::Freeze, n),
            temperature: groups_of(mtop, AtomGroupType::TemperatureCoupling, n),
            acceleration: groups_of(mtop, AtomGroupType::Acceleration, n),
            com: groups_of(mtop, AtomGroupType::MassCenterVelocityRemoval, n),
            accelerations,
            ..Self::default()
        };
        let outside = |groups: &[u16], len: usize| groups.iter().any(|&g| usize::from(g) >= len);
        if outside(&atoms.freeze, atoms.freeze_dims.len())
            || outside(&atoms.temperature, ir.opts.tau_t.len())
            || outside(&atoms.acceleration, atoms.accelerations.len())
        {
            return Err(bad("an atom in a group without parameters"));
        }
        for (i, &m) in physical.iter().enumerate() {
            let mass = atoms.effective_mass(ir, i, m)?;
            let inverse = if mass == 0.0 { 0.0 } else { (1.0 / f64::from(mass)) as f32 };
            let frozen = atoms.freeze_dims[atoms.freeze.get(i).map_or(0, |&g| usize::from(g))];
            let all_frozen = mass != 0.0 && frozen == [true; 3];
            atoms.mass.push(mass);
            atoms.inv_mass.push(if all_frozen { ALMOST_ZERO } else { inverse });
            atoms.inv_mass_per_dim.push(frozen.map(|f| if f { 0.0 } else { inverse }));
        }
        let is_perturbed = |a: &Atom| a.m_b != a.m || a.q_b != a.q || a.type_b != a.type_;
        if ir.efep != 0 && mtop.atoms().any(|a| a.atom.m_b != a.atom.m) {
            let mass_b = mtop.atoms().enumerate();
            let mass_b = mass_b.map(|(i, a)| atoms.effective_mass(ir, i, a.atom.m_b));
            atoms.perturbation = Some(MassPerturbation {
                perturbed: mtop.atoms().map(|a| is_perturbed(a.atom)).collect(),
                masses: [atoms.mass.clone(), mass_b.collect::<GmxResult<_>>()?],
                totals: [atoms.total_mass, total_mass(mtop, |a| a.m_b)],
            });
        }
        Ok(atoms)
    }

    /// The mass that an atom of mass `m` has for the integrator.
    fn effective_mass(&self, ir: &InputRec, atom: usize, m: f32) -> GmxResult<f32> {
        if integrator::is_energy_minimization(ir.e_i) {
            // Displacements are proportional to forces; the masses are for the constraints.
            return Ok(1.0);
        }
        if ir.e_i != integrator::BD {
            return Ok(m);
        }
        if ir.bd_fric > 0.0 {
            // Velocities are displacements over a step; with this mass their kinetic
            // energy gives the temperature.
            return Ok((0.5 * f64::from(ir.bd_fric) * ir.delta_t) as f32);
        }
        let group = self.temperature.get(atom).map_or(0, |&g| usize::from(g));
        let tau = ir.opts.tau_t.get(group).ok_or_else(|| bad("no temperature group"))?;
        let factor = (ir.delta_t / f64::from(*tau)) as f32;
        Ok((0.5 * f64::from(m) * f64::from(factor)) as f32)
    }

    /// Sets the masses for the λ of the masses (`updateForMassLambda`). Returns whether any
    /// depend on it.
    fn set_mass_lambda(&mut self, lambda: f32) -> bool {
        let Some(p) = &self.perturbation else { return false };
        let weight = 1.0 - lambda;
        for (i, _) in p.perturbed.iter().enumerate().filter(|(_, p)| **p) {
            let mass = weight * p.masses[0][i] + lambda * p.masses[1][i];
            self.mass[i] = mass;
            let frozen = self.freeze_dims[self.freeze.get(i).map_or(0, |&g| usize::from(g))];
            // An atom without mass in state A stays without in all others, as upstream.
            if p.masses[0][i] == 0.0 || frozen == [true; 3] {
                continue;
            }
            let inverse = (1.0 / f64::from(mass)) as f32;
            self.inv_mass[i] = inverse;
            self.inv_mass_per_dim[i] = frozen.map(|f| if f { 0.0 } else { inverse });
        }
        self.total_mass = weight * p.totals[0] + lambda * p.totals[1];
        true
    }

    fn perturbed_masses(&self) -> Option<PerturbedMasses<'_>> {
        self.perturbation.as_ref().map(|p| PerturbedMasses {
            perturbed: &p.perturbed,
            mass_a: &p.masses[0],
            mass_b: &p.masses[1],
        })
    }

    fn freeze(&self) -> Freeze<'_> {
        Freeze { dims: &self.freeze_dims, groups: &self.freeze }
    }

    fn for_update(&self) -> UpdateAtoms<'_> {
        UpdateAtoms {
            inv_mass: &self.inv_mass,
            shells: &[],
            freeze: self.freeze(),
            tc_groups: &self.temperature,
            acceleration_groups: &self.acceleration,
            acceleration: &self.accelerations,
            global_index: &[],
        }
    }
}

/// Intervals of the output, in steps; zero for never.
#[derive(Debug, Clone, Copy)]
struct Intervals {
    x: i64,
    v: i64,
    f: i64,
    x_compressed: i64,
    energy: i64,
    log: i64,
    calc_energy: i64,
    /// `nstglobalcomm`: steps between those that need a kinetic energy at full step.
    global: i64,
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl Intervals {
    fn new(ir: &InputRec) -> GmxResult<Self> {
        let read = |key| -> GmxResult<i64> { Ok(i64::from(output_setting(ir, key)?)) };
        let calc_energy = read("nstcalcenergy")?;
        let nstcouple = |on: bool, n: i32| if on { i64::from(n) } else { 0 };
        Ok(Self {
            x: read("nstxout")?,
            v: read("nstvout")?,
            f: read("nstfout")?,
            x_compressed: read("nstxout-compressed")?,
            energy: read("nstenergy")?,
            log: read("nstlog")?,
            calc_energy,
            global: global_period(
                calc_energy,
                nstcouple(ir.etc != 0, ir.nsttcouple),
                nstcouple(ir.epc != 0, ir.nstpcouple),
            )?,
        })
    }
}

/// The masses that atoms have for the integrator at a λ of the masses (`MDAtoms`): their own,
/// one for energy minimization, or with Brownian dynamics what depends on the friction.
///
/// # Errors
/// `InvalidInput` for an atom in a group without parameters.
pub fn masses(ir: &InputRec, mtop: &Mtop, lambda: f32) -> GmxResult<Vec<f32>> {
    if integrator::is_energy_minimization(ir.e_i) {
        return Ok(mtop.atoms().map(|_| 1.0).collect());
    }
    let mut atoms = Atoms::new(ir, mtop)?;
    atoms.set_mass_lambda(lambda);
    Ok(atoms.mass)
}

/// How often energies are summed over all atoms, when they are calculated every `calc_energy`
/// steps (`computeGlobalCommunicationPeriod`).
///
/// # Errors
/// `InvalidInput` if nothing says how often.
pub fn global_communication_period(ir: &InputRec, calc_energy: i32) -> GmxResult<i64> {
    let coupled = |is_coupled: bool, n: i32| if is_coupled { i64::from(n) } else { 0 };
    let temperature = coupled(ir.etc != 0, ir.nsttcouple);
    global_period(i64::from(calc_energy), temperature, coupled(ir.epc != 0, ir.nstpcouple))
}

/// The same with the coupling periods, which are zero without coupling.
fn global_period(calc_energy: i64, temperature: i64, pressure: i64) -> GmxResult<i64> {
    const MAXIMUM: i64 = 200;
    if calc_energy == 0 && temperature == 0 && pressure != 0 {
        return Ok(MAXIMUM);
    }
    // The largest common divisor of those that are not zero (`lcd3`).
    let n = gcd(gcd(calc_energy.max(0), temperature.max(0)), pressure.max(0));
    match n {
        0 => Err(bad("nstcalcenergy is zero and nothing is coupled")),
        n if n > MAXIMUM => Ok(gcd(n, MAXIMUM)),
        n => Ok(n),
    }
}

/// What [`Dynamics::globals`] calculates (`CGLO_…`).
#[derive(Debug, Clone, Copy, Default)]
#[allow(clippy::struct_excessive_bools)]
struct Globals {
    /// Sums over ranks are complete.
    reduce: bool,
    energy: bool,
    temperature: bool,
    pressure: bool,
    stop_com: bool,
    /// The kinetic energy at full step includes the scaling by the thermostat.
    scaled: bool,
    /// The kinetic energies are there already (`CGLO_READEKIN`).
    known: bool,
}

/// What a step has to do.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct Plan {
    last: bool,
    log: bool,
    energy_output: bool,
    /// The energies count for the averages.
    calc_energy_step: bool,
    energy: bool,
    virial: bool,
    reduce: bool,
    stop_com: bool,
}

/// Choices that are not part of the run input.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicsOptions {
    /// Rounding of the leap-frog update, see [`SimdUpdate`].
    pub simd: SimdUpdate,
    /// Number of warnings of constraints after which a run stops; 999 upstream
    /// (`GMX_MAXCONSTRWARN`), negative for no limit.
    pub max_constraint_warnings: i32,
    /// Tables for bonded interactions.
    pub bonded_tables: BondedTables,
    /// Tables of the interaction with walls ([`crate::walls::read_wall_tables`]).
    pub wall_tables: Vec<Vec<WallTable>>,
    /// Short-range forces with vector instructions, where there is a kernel for them
    /// ([`ForceCalculator::use_vector_kernel`]).
    pub vector_kernel: bool,
    /// The number of the graphics card for short-range forces ([`ForceCalculator::use_gpu`]),
    /// if they are not to be computed by the processor.
    pub gpu: Option<usize>,
    /// Whether that card computes PME, too ([`ForceCalculator::use_gpu_for_pme`]).
    pub pme_on_gpu: bool,
    /// Whether that card computes bonded forces, too ([`ForceCalculator::use_gpu_for_bonded`]).
    pub bonded_on_gpu: bool,
    /// Whether that card does the update and the constraints, too. Positions and velocities
    /// then stay there between pair searches. Only for the integrator `md`, and not with
    /// everything it can do; the error says what is in the way.
    pub update_on_gpu: bool,
    /// Shorter pair lists between searches with these kernels ([`crate::list_tuning::list_setup`]).
    pub dynamic_pruning: bool,
    /// Number of threads, or 0 for as many as the processor has. It does not change results.
    pub threads: usize,
}

impl Default for DynamicsOptions {
    fn default() -> Self {
        Self {
            simd: SimdUpdate::Unfused,
            max_constraint_warnings: 999,
            bonded_tables: BondedTables::default(),
            wall_tables: Vec::new(),
            vector_kernel: false,
            gpu: None,
            pme_on_gpu: false,
            bonded_on_gpu: false,
            update_on_gpu: false,
            dynamic_pruning: true,
            threads: 1,
        }
    }
}

/// A run of molecular dynamics.
#[derive(Debug)]
pub struct Dynamics<'a> {
    cycles: Arc<WallCycles>,
    team: Arc<Team>,
    pair_lists: String,
    ir: &'a InputRec,
    mtop: &'a Mtop,
    options: DynamicsOptions,
    intervals: Intervals,
    tcoupl: TemperatureCoupling,
    pressure_options: PressureOptions,
    atoms: Atoms,
    forces: ForceCalculator,
    constraints: Option<Constraints>,
    /// The update on a card. The positions and velocities of the state may be old then, see
    /// [`Self::fetch`].
    card: Option<CardUpdate>,
    com: ComRemoval,
    com_mode: ComRemovalMode,
    output: EnergyOutput,
    deform: Option<BoxDeformation>,
    trotter: bool,
    sequences: TrotterSequences,
    mass: ExtendedMass,
    state: DynamicsState,
    groups: Vec<TemperatureGroup>,
    kinetic: KineticEnergy,
    /// `ekinh_old` of a deforming box still has the momentum of the flow in it.
    old_ekin_uncorrected: bool,
    /// Step of the last kinetic energy (`lastComputeGlobalsStep`).
    last_kinetic_step: i64,
    vcos: f32,
    energies: EnergyData,
    step_forces: StepForces,
    constraint_virial: Matrix3,
    total_virial: Matrix3,
    pressure: Matrix3,
    parrinello_rahman_m: Matrix3,
    mu: Matrix3,
    /// Of velocity Verlet, whose first half step ends the step before.
    conserved: f32,
    last_ekin: f32,
    xprime: Vec<RVec>,
    step: i64,
    steps_done: i64,
    /// The run goes on from a checkpoint.
    resumed: bool,
    /// The kinetic energies of the start are those of the checkpoint (`hasReadEkinState`).
    kinetic_energies_read: bool,
    history: EnergyHistory,
    /// The walk over λ states.
    expanded: Option<ExpandedEnsemble>,
    pull_output: PullOutput,
    /// dH/dλ of the constraints in this step.
    dhdl_constraint: f32,
}

fn com_mode(ir: &InputRec) -> GmxResult<ComRemovalMode> {
    if ir.nstcomm <= 0 {
        return Ok(ComRemovalMode::No);
    }
    Ok(match ir.comm_mode {
        0 => ComRemovalMode::Linear,
        1 => ComRemovalMode::Angular,
        2 => ComRemovalMode::No,
        3 => ComRemovalMode::LinearAccelerationCorrection,
        other => return Err(bad(&format!("removal of centre-of-mass motion of type {other}"))),
    })
}

/// The pressure coupling of a run.
///
/// # Errors
/// `InvalidInput` for an algorithm or geometry that is not known.
pub fn pressure_options(ir: &InputRec) -> GmxResult<PressureOptions> {
    Ok(PressureOptions {
        pcoupl: pressure_coupling(ir.epc)?,
        kind: match ir.epct {
            0 => PressureCouplingType::Isotropic,
            1 => PressureCouplingType::SemiIsotropic,
            2 => PressureCouplingType::Anisotropic,
            3 => PressureCouplingType::SurfaceTension,
            other => return Err(bad(&format!("pressure coupling geometry {other}"))),
        },
        nstpcouple: ir.nstpcouple,
        tau_p: ir.tau_p,
        ref_p: ir.ref_p,
        compress: ir.compress,
        deform: ir.deform,
    })
}

fn constraint_settings(
    ir: &InputRec,
    options: &DynamicsOptions,
    with_others: bool,
) -> GmxResult<ConstraintSettings> {
    let size = |n: i32| usize::try_from(n).map_err(|_| bad("a negative setting of LINCS"));
    Ok(ConstraintSettings {
        algorithm: match ir.e_constr_alg {
            0 => ConstraintAlgorithm::Lincs,
            1 => ConstraintAlgorithm::Shake,
            other => return Err(bad(&format!("constraint algorithm {other}"))),
        },
        dynamics: integrator::is_dynamics(ir.e_i),
        velocity_verlet: integrator::is_velocity_verlet(ir.e_i),
        state_velocity: ir.e_i != integrator::BD,
        average_kinetic: ir.e_i == integrator::VV_AVEK,
        mttk: ir.epc == PressureCoupling::Mttk as i32,
        delta_t: ir.delta_t,
        pbc_type: pbc_type(ir)?,
        lincs_iter: size(ir.n_lincs_iter)?,
        lincs_order: size(ir.n_proj_order)?,
        lincs_warn_angle: ir.lincs_warn_angle,
        shake_tol: ir.shake_tol,
        shake_sor: ir.shake_sor,
        flexible_step_size: ir.fc_stepsize,
        fep: ir.efep != 0,
        delta_lambda: ir.fepvals.delta_lambda,
        freeze: ir.opts.n_freeze.iter().map(|f| f.map(|d| d != 0)).collect(),
        max_warn: options.max_constraint_warnings,
        with_others,
    })
}

fn check_supported(ir: &InputRec, minimization: bool) -> GmxResult<()> {
    let known = if minimization {
        matches!(ir.e_i, integrator::STEEP | integrator::CG | integrator::LBFGS)
    } else {
        matches!(
            ir.e_i,
            integrator::MD | integrator::SD | integrator::BD | integrator::VV | integrator::VV_AVEK
        )
    };
    if !known {
        return Err(unsupported(if minimization {
            "an energy minimization of this kind"
        } else {
            "an integrator that is not one of dynamics"
        }));
    }
    for (used, what) in [
        // As in grompp: only velocity Verlet moves between the states.
        (
            (ir.expanded || ir.sim_temp) && !integrator::is_velocity_verlet(ir.e_i),
            "an expanded ensemble without velocity Verlet",
        ),
        (ir.e_swap_coords != 0, "swapping of ions and water"),
        (ir.imd, "interactive molecular dynamics"),
        // Upstream has it in the modular simulator only.
        (
            ir.e_i == integrator::VV && ir.epc == PressureCoupling::ParrinelloRahman as i32,
            "Parrinello-Rahman pressure coupling with md-vv",
        ),
    ] {
        if used {
            return Err(unsupported(what));
        }
    }
    Ok(())
}

impl<'a> Dynamics<'a> {
    /// Prepares a run from the state in a run input file, up to the first step.
    ///
    /// Unless the run is a continuation, this fulfils the constraints at the start and
    /// removes the motion of the centre of mass.
    ///
    /// # Errors
    /// `NotImplemented` for what the module description names; `InvalidInput` for
    /// parameters that make no sense; errors of the constraints.
    pub fn new(
        ir: &'a InputRec,
        mtop: &'a Mtop,
        start: &TprState,
        options: DynamicsOptions,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<Self> {
        let mut run = Self::prepare(ir, mtop, start, options, None, None, false)?;
        run.start(out)?;
        Ok(run)
    }

    /// The run before anything is computed. `now` has the positions and the box with which the
    /// run goes on, and `mass_state` is the λ state of the masses, if they are not those of the
    /// start.
    fn prepare(
        ir: &'a InputRec,
        mtop: &'a Mtop,
        start: &TprState,
        mut options: DynamicsOptions,
        now: Option<(&[RVec], &Matrix3)>,
        mass_state: Option<i32>,
        minimization: bool,
    ) -> GmxResult<Self> {
        check_supported(ir, minimization)?;
        let Some(x) = start.x.clone() else { return Err(bad("a run needs positions")) };
        let bonded_tables = std::mem::take(&mut options.bonded_tables);
        let wall_tables = std::mem::take(&mut options.wall_tables);
        let mut forces = ForceCalculator::with_tables(ir, mtop, &x, bonded_tables, wall_tables)?;
        let team = Arc::new(Team::new(options.threads)?);
        forces.set_team(&team);
        if options.update_on_gpu {
            let pulls = forces.pull().is_some_and(Pull::has_constraint);
            card::check(ir, mtop, options.gpu.is_some(), pulls)?;
        }
        let mut pair_lists = String::new();
        let mut card = None;
        let clusters = if let Some(id) = options.gpu {
            let device = Device::open(id)?;
            forces.use_gpu(&device)?;
            if options.pme_on_gpu {
                forces.use_gpu_for_pme(&device)?;
            }
            if options.bonded_on_gpu {
                forces.use_gpu_for_bonded(&device)?;
            }
            card = options.update_on_gpu.then_some(device);
            Some(list_tuning::GPU_CLUSTERS)
        } else {
            let there = forces.use_vector_kernel(options.vector_kernel)?;
            there.then(|| list_tuning::clusters(ir, true))
        };
        if let Some(clusters) = clusters {
            let (x, b) = now.unwrap_or((&x, &start.box_));
            let density = effective_atom_density(x, b, ir.rcoulomb.max(ir.rvdw))?;
            let prune = options.dynamic_pruning;
            let pruning;
            (pruning, pair_lists) = list_tuning::list_setup(ir, mtop, density, clusters, prune)?;
            forces.set_pruning(pruning)?;
        }
        let mut atoms = Atoms::new(ir, mtop)?;
        let has_lambda = has_lambda(ir);
        let lambda = if has_lambda { initial_lambdas(&ir.fepvals)? } else { Lambdas::default() };
        let mass_lambda = match mass_state {
            Some(state) if ir.expanded => current_lambdas(0, &ir.fepvals, state)?,
            _ => lambda,
        };
        atoms.set_mass_lambda(mass_lambda[MASS]);
        forces.set_masses(&atoms.mass);
        let n = atoms.mass.len();
        let v = start.v.clone().unwrap_or_else(|| vec![[0.0; 3]; n]);
        if x.len() != n || v.len() != n {
            return Err(bad("the state and the topology have different numbers of atoms"));
        }
        let tcoupl = temperature_coupling(ir.etc)?;
        let pressure_options = pressure_options(ir)?;
        let trotter = integrator::is_velocity_verlet(ir.e_i)
            && (tcoupl == TemperatureCoupling::NoseHoover
                || pressure_options.pcoupl == PressureCoupling::Mttk);
        // The mass of the barostat chain depends on it. Without a barostat it is not needed,
        // though upstream stops then too (F-78).
        if pressure_options.pcoupl == PressureCoupling::Mttk && ir.ensemble_temperature_setting != 1
        {
            return Err(bad("the MTTK barostat needs a constant ensemble temperature"));
        }
        let num_groups = ir.opts.tau_t.len();
        if ir.opts.nrdf.len() != num_groups || ir.opts.ref_t.len() != num_groups {
            return Err(bad("temperature groups without all parameters"));
        }
        let expanded = ExpandedEnsemble::new(ir)?;
        // With simulated tempering, all groups with coupling have the temperature of the state.
        let tempering = expanded.as_ref().and_then(|e| e.temperature(ir.fepvals.init_fep_state));
        let groups = (0..num_groups)
            .map(|i| TemperatureGroup {
                nrdf: ir.opts.nrdf[i],
                tau_t: ir.opts.tau_t[i],
                reference_temperature: match ir.opts.ref_t[i] {
                    t if t > 0.0 => tempering.unwrap_or(t),
                    t => t,
                },
                ..TemperatureGroup::default()
            })
            .collect();
        let chain = usize::try_from(ir.opts.nhchainlength).unwrap_or(0);
        let barostat_chain =
            if trotter && ir.epc == PressureCoupling::Mttk as i32 { chain } else { 0 };
        let state = DynamicsState {
            x,
            v,
            barostat: BarostatState {
                box_: start.box_,
                box_rel: start.box_rel,
                boxv: start.boxv,
                baros_integral: 0.0,
            },
            therm_integral: vec![0.0; num_groups],
            nose_hoover: NoseHooverState {
                chain_length: chain,
                xi: vec![0.0; chain * num_groups],
                vxi: vec![0.0; chain * num_groups],
                barostat_xi: vec![0.0; barostat_chain],
                barostat_vxi: vec![0.0; barostat_chain],
                ..NoseHooverState::default()
            },
            pressure_previous: ZERO,
            constraint_virial_previous: ZERO,
            force_virial_previous: ZERO,
            lambda,
            fep_state: if has_lambda { ir.fepvals.init_fep_state } else { 0 },
        };
        let pulls = forces.pull().is_some_and(Pull::has_constraint);
        let mut constraints = Constraints::new(mtop, constraint_settings(ir, &options, pulls)?)?;
        if let Some(c) = &mut constraints {
            c.set_team(&team);
            let (top, freeze) = (forces.topology(), &atoms.freeze);
            c.set_atoms(mtop, top, &atoms.mass, &atoms.inv_mass, lambda[BONDED], freeze)?;
        }
        if constraints.is_some() && tcoupl == TemperatureCoupling::Andersen {
            return Err(unsupported("the Andersen thermostat with constraints"));
        }
        let card = match card {
            Some(device) => {
                let (inv_mass, groups) = (&atoms.inv_mass, &atoms.temperature);
                let constraints = constraints.as_ref();
                Some(CardUpdate::new(&device, inv_mass, groups, num_groups, constraints)?)
            }
            None => None,
        };
        let com_mode = com_mode(ir)?;
        let com_kind = AtomGroupType::MassCenterVelocityRemoval;
        let com = ComRemoval::new(
            com_mode,
            com_dimensions(ir.nwall > 0, false),
            ir.nstcomm,
            ir.delta_t,
            mtop.groups.groups[com_kind as usize].len(),
            &(0..n).map(|i| u16::from(mtop.groups.group_of(com_kind, i))).collect::<Vec<_>>(),
        )?;
        let cycles = Arc::default();
        forces.count_in(&cycles);
        let output_options = EnergyOutputOptions {
            dhdl_file: writes_dhdl_file(ir),
            pull_has_potential: forces.pull().is_some_and(Pull::has_potential),
            ..Default::default()
        };
        let intervals = Intervals::new(ir)?;
        // Without energies there is nothing to choose a state by; upstream divides by zero (F-146).
        if expanded.is_some() && intervals.calc_energy == 0 {
            return Err(bad("an expanded ensemble needs nstcalcenergy > 0"));
        }
        if expanded.as_ref().is_some_and(|e| e.interval() % intervals.calc_energy != 0) {
            return Err(bad(
                "With expanded ensemble, nstexpanded should be a multiple of nstcalcenergy",
            ));
        }
        Ok(Self {
            team,
            ir,
            mtop,
            options,
            intervals,
            expanded,
            pull_output: forces.pull().map(PullOutput::new).unwrap_or_default(),
            tcoupl,
            pressure_options,
            com,
            com_mode,
            output: EnergyOutput::new(mtop, ir, &output_options)?,
            deform: (ir.deform != ZERO).then_some(BoxDeformation {
                dt: ir.delta_t,
                initial_step: ir.init_step,
                deform: ir.deform,
                reference_box: start.box_,
            }),
            trotter,
            sequences: TrotterSequences::default(),
            mass: ExtendedMass::default(),
            groups,
            kinetic: KineticEnergy::default(),
            old_ekin_uncorrected: false,
            last_kinetic_step: i64::MIN,
            vcos: 0.0,
            energies: EnergyData::new(forces.num_energy_groups(), forces.num_foreign_lambda()),
            step_forces: StepForces::default(),
            constraint_virial: ZERO,
            total_virial: ZERO,
            pressure: ZERO,
            parrinello_rahman_m: ZERO,
            mu: ZERO,
            conserved: 0.0,
            last_ekin: 0.0,
            xprime: state.x.clone(),
            step: ir.init_step,
            steps_done: 0,
            resumed: false,
            kinetic_energies_read: false,
            history: EnergyHistory::default(),
            dhdl_constraint: 0.0,
            state,
            atoms,
            forces,
            constraints,
            card,
            cycles,
            pair_lists,
        })
    }

    /// What is done before the first step.
    fn start(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        let ir = self.ir;
        if let Some(pull) = self.forces.pull() {
            out.log(pull.description())?;
        }
        if has_lambda(ir) {
            out.log(&log_lambdas(&self.state.lambda, true))?;
        }
        if !ir.continuation && !ir.periodic_mols {
            let state = &mut self.state;
            let deformation = self.deform.as_ref().map(|_| (&ir.deform, &mut state.v[..]));
            let b = &state.barostat.box_;
            make_molecules_whole(self.mtop, pbc_type(ir)?, b, &mut state.x, deformation)?;
            self.construct_virtual_sites(false)?;
        }
        self.anneal(ir.init_t as f32)?;
        if self.pressure_options.pcoupl == PressureCoupling::ParrinelloRahman {
            let dt = (ir.delta_t * f64::from(ir.nstpcouple)) as f32;
            let BarostatState { box_, box_rel, boxv, .. } = &mut self.state.barostat;
            let start = init_parrinello_rahman(&self.pressure_options, dt, box_, box_rel, boxv)?;
            self.set_parrinello_rahman(&start, out);
        }
        // The images of a run that goes on from a checkpoint are chosen by its centres.
        if let Some(pull) = self.forces.pull_mut().filter(|_| !self.resumed)
            && pull.params().set_pbc_ref_to_prev_step_com
        {
            let state = &self.state;
            let pbc = Pbc::new(pbc_type(ir)?, &state.barostat.box_)?;
            pull.start_from_reference_atoms(&self.atoms.mass, &pbc, &state.x)?;
        }
        if let Some(c) = self.constraints.as_mut().filter(|_| !ir.continuation) {
            let state = &mut self.state;
            let b = &state.barostat.box_;
            let lambda = state.lambda[BONDED];
            let mut pull = pull_constraints(ir, &mut self.forces, &self.atoms.mass, self.step)?;
            let pull = pull.as_mut().map(|p| p as &mut dyn OtherConstraints);
            let (x, v) = (&mut state.x, &mut state.v);
            for report in c.constrain_start(self.mtop, b, x, v, lambda, pull)? {
                tell(&report, self.step, out);
            }
        }
        let vv = self.is_velocity_verlet();
        let known = self.kinetic_energies_read;
        let globals =
            Globals { reduce: true, temperature: true, pressure: vv, known, ..Globals::default() };
        let b = self.state.barostat.box_;
        if self.com_mode != ComRemovalMode::No && !ir.continuation {
            let first = Globals { stop_com: true, temperature: false, ..globals };
            self.globals(first, self.step - 1, &b)?;
            self.stop_com(true, out)?;
        }
        self.globals(globals, self.step - 1, &b)?;
        if ir.e_i == integrator::VV_AVEK {
            self.globals(Globals { pressure: false, ..globals }, self.step, &b)?;
        }
        for g in &mut self.groups {
            g.ekinh_old = g.ekinh;
        }
        self.sequences = init_npt_vars(
            self.integrator(),
            &self.pressure_options,
            self.tcoupl,
            &self.groups,
            self.ensemble_temperature(),
            &b,
            &mut self.state.nose_hoover,
            &mut self.mass,
            self.trotter,
        )?;
        if !ir.continuation {
            if let Some(c) = self.constraints.as_ref().filter(|_| ir.e_constr_alg == 0) {
                let rmsd = gmx_io::ctext::format_exp(f64::from(c.rmsd()), 2);
                out.log(&format!(
                    "RMS relative constraint deviation after constraining: {rmsd}\n"
                ))?;
            }
            if ir.e_i != integrator::BD {
                // Only half of the average of two half steps is known, but with `md-vv`.
                let factor = if ir.e_i == integrator::VV { 1.0 } else { 2.0 };
                let t = factor * self.energies.term[F::Temperature.index()];
                let t = gmx_io::ctext::format_general(f64::from(t), 6, false);
                out.log(&format!("Initial temperature: {t} K\n"))?;
            }
        }
        out.log("\n")
    }

    fn is_velocity_verlet(&self) -> bool {
        integrator::is_velocity_verlet(self.ir.e_i)
    }

    fn integrator(&self) -> Integrator {
        match self.ir.e_i {
            integrator::VV => Integrator::VelocityVerlet,
            integrator::VV_AVEK => Integrator::VelocityVerletAveEkin,
            _ => Integrator::LeapFrog,
        }
    }

    /// `currentEnsembleTemperature`, zero if the system has none.
    fn ensemble_temperature(&self) -> f32 {
        const CONSTANT: i32 = 1;
        const VARIABLE: i32 = 2;
        match self.ir.ensemble_temperature_setting {
            CONSTANT => self.ir.ensemble_temperature,
            VARIABLE => self.groups.first().map_or(0.0, |g| g.reference_temperature),
            _ => 0.0,
        }
    }

    /// Sets the reference temperatures at time `t` (`update_annealing_target_temp`).
    fn anneal(&mut self, t: f32) -> GmxResult<()> {
        const PERIODIC: i32 = 2;
        let opts = &self.ir.opts;
        for (i, &kind) in opts.annealing.iter().enumerate().filter(|(_, k)| **k != 0) {
            let (Some(group), Some(time), Some(temperature)) =
                (self.groups.get_mut(i), opts.anneal_time.get(i), opts.anneal_temp.get(i))
            else {
                return Err(bad("annealing without temperatures"));
            };
            group.reference_temperature =
                Annealing { periodic: kind == PERIODIC, time, temperature }.temperature_at(t)?;
        }
        Ok(())
    }

    fn is_annealing(&self) -> bool {
        self.ir.opts.annealing.iter().any(|&a| a != 0)
    }

    /// The current reference temperatures for the log file; empty without annealing.
    fn log_annealing(&self) -> String {
        if !self.is_annealing() {
            return String::new();
        }
        let names = &self.mtop.groups;
        let numbers = &names.groups[AtomGroupType::TemperatureCoupling as usize];
        let groups = self.groups.iter().zip(numbers).zip(&self.ir.opts.annealing);
        log_annealing(groups.filter(|(_, a)| **a != 0).map(|((group, &number), _)| {
            let name = usize::try_from(number).ok().and_then(|n| names.group_names.get(n));
            (name.map_or("", String::as_str), group.reference_temperature)
        }))
    }

    fn set_parrinello_rahman(&mut self, p: &ParrinelloRahman, out: &mut dyn DynamicsOutput) {
        self.parrinello_rahman_m = p.m;
        self.mu = p.mu;
        if p.large_change {
            out.notice(self.step, Notice::LargePressureScaling);
        }
    }

    /// Kinetic energy, temperature, pressure and motion of the centre of mass
    /// (`compute_globals`). `last_box` is the box of the forces.
    fn globals(&mut self, what: Globals, step: i64, last_box: &Matrix3) -> GmxResult<()> {
        let _time = self.cycles.start(Counter::KineticEnergy);
        let ir = self.ir;
        // Else from velocities at half steps.
        let known = what.known;
        let full_step =
            ir.e_i == integrator::VV || (ir.e_i == integrator::VV_AVEK && what.pressure) || known;
        let leap_frog = matches!(ir.e_i, integrator::MD | integrator::SD);
        let state = &self.state;
        if what.temperature && !known {
            let flow = if ir.cos_accel != 0.0 {
                FlowProfile::Cosine { vcos: self.vcos }
            } else if self.deform.is_some() {
                FlowProfile::Deformation(&ir.deform)
            } else {
                FlowProfile::None
            };
            let input = KineticInput {
                mass: &self.atoms.mass,
                tc_groups: &self.atoms.temperature,
                perturbation: self.atoms.perturbed_masses(),
                flow,
                box_: &state.barostat.box_,
                x: &state.x,
                v: &state.v,
            };
            compute_kinetic_energy(&input, full_step, &mut self.groups, &mut self.kinetic)?;
        }
        if what.stop_com {
            self.com.accumulate(&self.atoms.mass, &self.atoms.com, &state.x, &state.v)?;
        }
        if what.reduce {
            if self.deform.is_some() && what.temperature && !known {
                let old = self.old_ekin_uncorrected;
                correct_for_flow_momentum(&mut self.groups, &self.kinetic, full_step, old)?;
            }
            self.old_ekin_uncorrected = false;
        } else {
            self.old_ekin_uncorrected = true;
        }
        if what.energy {
            self.vcos = self.kinetic.mvcos / self.atoms.total_mass;
        }
        if what.temperature {
            let have_old = leap_frog && self.last_kinetic_step.checked_add(1) == Some(step);
            if leap_frog && !have_old && step >= ir.init_step {
                // Only when a run is interrupted.
                self.groups.iter_mut().for_each(|g| g.ekinh_old = g.ekinh);
            }
            let (t, dekindl) =
                sum_ekin(&mut self.groups, &mut self.kinetic, full_step, what.scaled);
            self.energies.dvdl_linear[MASS] = f64::from(dekindl);
            self.energies.term[F::Temperature.index()] = t;
            self.energies.term[F::KineticEnergy.index()] = trace(&self.kinetic.ekin);
            self.last_kinetic_step = step;
        }
        if what.pressure {
            self.total_virial = sum(&self.step_forces.virial, &self.constraint_virial);
            let (tensor, scalar) =
                calc_pres(true, last_box, &self.kinetic.ekin, &self.total_virial);
            self.pressure = tensor;
            self.energies.term[F::Pressure.index()] = scalar;
        }
        Ok(())
    }

    /// `process_and_stopcm_grp`
    fn stop_com(&mut self, start: bool, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        for warning in self.com.process()? {
            // Those of random integrators rotate for other reasons.
            let random = matches!(self.ir.e_i, integrator::SD | integrator::BD);
            if warning.temperature.is_some() || !random {
                out.notice(self.step, Notice::CenterOfMass(warning));
            }
        }
        let state = &mut self.state;
        // The correction for acceleration must not move the positions at the start.
        let accelerated = self.com_mode == ComRemovalMode::LinearAccelerationCorrection;
        let x = (!(start && accelerated)).then_some(&mut state.x[..]);
        self.com.remove(&self.atoms.com, Some(&self.atoms.freeze()), x, &mut state.v)
    }

    /// The number of steps this run has done.
    #[must_use]
    pub fn steps_done(&self) -> i64 {
        self.steps_done
    }

    /// The number of threads.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.forces.threads()
    }

    /// What the log says about the pair lists of clusters of atoms; empty with the
    /// reference kernel.
    #[must_use]
    pub fn pair_lists(&self) -> &str {
        &self.pair_lists
    }

    /// The wall time of the activities so far.
    #[must_use]
    pub fn wall_cycles(&self) -> &WallCycles {
        &self.cycles
    }

    /// The step that [`Self::step`] does next.
    #[must_use]
    pub fn next_step(&self) -> i64 {
        self.step
    }

    /// The state before the next step.
    ///
    /// # Errors
    /// `Internal` when it is on a card that fails.
    pub fn state(&mut self) -> GmxResult<&DynamicsState> {
        self.fetch(true, true)?;
        Ok(&self.state)
    }

    /// Brings positions and velocities from the card if they are newer there.
    fn fetch(&mut self, x: bool, v: bool) -> GmxResult<()> {
        let Some(card) = &mut self.card else { return Ok(()) };
        let _time = self.cycles.start(Counter::WaitGpu);
        let state = &mut self.state;
        card.fetch(x.then_some(&mut state.x), v.then_some(&mut state.v))
    }

    /// Notes that the processor has changed positions or velocities.
    fn changed(&mut self, x: bool, v: bool) {
        if let Some(card) = &mut self.card {
            card.changed(x, v);
        }
    }

    /// Pulling, if the run has any.
    #[must_use]
    pub fn pull(&self) -> Option<&Pull> {
        self.forces.pull()
    }

    /// The energies of the last step.
    #[must_use]
    pub fn energies(&self) -> &EnergyData {
        &self.energies
    }

    /// The pressure at the last step that calculated it (bar).
    #[must_use]
    pub fn pressure(&self) -> &Matrix3 {
        &self.pressure
    }

    /// The temperature groups.
    #[must_use]
    pub fn temperature_groups(&self) -> &[TemperatureGroup] {
        &self.groups
    }

    /// Names and units of the terms of the energy file.
    #[must_use]
    pub fn energy_names(&self) -> &[EnergyName] {
        self.output.names()
    }

    /// Averages and conservation of energy for the end of the log file.
    ///
    /// # Errors
    /// Never for a run that was made by [`Self::new`].
    pub fn log_summary(&self) -> GmxResult<String> {
        if self.intervals.calc_energy <= 0 {
            return Ok(String::new());
        }
        let ir = self.ir;
        let uses_md = integrator::is_md(ir.e_i);
        Ok(self.output.log_energy_conservation(ir.simulation_part, uses_md)
            + &self.log_annealing()
            + &self.output.log_averages()?)
    }

    /// Does all steps that are left. A negative number of steps in the run input never ends.
    ///
    /// # Errors
    /// As for [`Self::step`].
    pub fn run(&mut self, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        while self.step(false, out)? {}
        out.log(&self.log_summary()?)
    }

    fn plan(&self, step: i64, stop: bool) -> Plan {
        let (ir, at) = (self.ir, &self.intervals);
        let first = self.steps_done == 0;
        let last = stop || self.steps_done == ir.nsteps;
        let log = do_per_step(step, at.log) || (first && !self.resumed) || last;
        let energy_output = do_per_step(step, at.energy) || last;
        let calc_energy_step = do_per_step(step, at.calc_energy);
        let energy = calc_energy_step || energy_output || log;
        let couples = |s| ir.epc != 0 && do_per_step(s, i64::from(ir.nstpcouple));
        let vv = self.is_velocity_verlet();
        let virial = energy || couples(step) || (vv && !first && couples(step - 1));
        let stop_com =
            self.com_mode != ComRemovalMode::No && do_per_step(step, i64::from(ir.nstcomm));
        let nose_hoover = vv && ir.epc != PressureCoupling::Mttk as i32 && ir.etc == 2;
        let reduce = virial
            || energy
            || stop_com
            || do_per_step(step, at.global)
            || (nose_hoover && do_per_step(step - 1, at.global));
        Plan { last, log, energy_output, calc_energy_step, energy, virial, reduce, stop_com }
    }

    /// Does one step, which is the last one if `stop` is set or the run input says so.
    /// Returns whether more steps are left.
    ///
    /// Afterwards positions are those of the next step, and energies and pressure those of
    /// this one.
    ///
    /// # Errors
    /// When the energy is not finite, constraints fail too often or a box is not usable,
    /// and those of `out`. The run cannot go on after that.
    pub fn step(&mut self, stop: bool, out: &mut dyn DynamicsOutput) -> GmxResult<bool> {
        let team = Arc::clone(&self.team);
        team.enter(|| self.step_with_team(stop, out))
    }

    fn step_with_team(&mut self, stop: bool, out: &mut dyn DynamicsOutput) -> GmxResult<bool> {
        let ir = self.ir;
        if ir.nsteps >= 0 && self.steps_done > ir.nsteps {
            return Ok(false);
        }
        let _time = self.cycles.start(Counter::Run);
        let step = self.step;
        let first = self.steps_done == 0;
        let t = ir.init_t + step as f64 * ir.delta_t;
        let plan = self.plan(step, stop);
        self.set_lambda(step)?;
        let search = first || (ir.nstlist > 0 && step % i64::from(ir.nstlist) == 0);
        if self.is_annealing() {
            self.anneal(t as f32)?;
        }
        self.construct_virtual_sites(do_per_step(step, VSITE_VELOCITY_INTERVAL))?;
        if search && !(first && ir.continuation) && self.has_dynamic_box() {
            let corrected = correct_box(&mut self.state.barostat.box_)?;
            if corrected {
                out.notice(step, Notice::BoxCorrected);
            }
        }
        if plan.log {
            out.log(&log_header(step, t))?;
        }

        // All forces are needed here for these, else those of the card stay there.
        let whole = plan.virial || do_per_step(step, self.intervals.f);
        if whole || search || self.forces.has_other_forces() {
            self.fetch(true, false)?;
        }
        let what = ForceStep { search, virial: plan.virial, energy: plan.energy };
        let state = &mut self.state;
        let there = CardForces {
            x: self.card.as_ref().filter(|_| !search).and_then(CardUpdate::positions),
            stay: self.card.is_some() && !whole,
        };
        self.forces.calculate_with_card(
            what,
            t,
            &state.barostat.box_,
            &mut state.x,
            Some(&mut state.v),
            there,
            &mut self.energies,
            &mut self.step_forces,
        )?;
        if let Some(card) = &mut self.card {
            if search {
                // Atoms are put into the box.
                card.changed(true, false);
            }
            let _time = self.cycles.start(Counter::LaunchGpu);
            if whole {
                card.set_forces(&self.step_forces.f)?;
            } else {
                card.add_forces(self.forces.forces_there()?, &self.step_forces.f)?;
            }
        }
        if plan.energy {
            check_potential_energy(step, first, &self.energies, ir)?;
        }
        if self.is_velocity_verlet() {
            self.verlet_first_half(step, first, &plan, out)?;
        }
        let may_stop_here = (search || ir.nstlist == 0) && !first || plan.last && !first;
        if may_stop_here && out.wants_checkpoint(step, plan.last) {
            self.fetch(true, true)?;
            out.checkpoint(self.checkpoint(step, t)?)?;
        }
        // After the checkpoint, so that a run that goes on makes the same move in its first step.
        // Upstream makes it before, and does not write checkpoints because of that (F-142).
        let next_state = match &self.expanded {
            Some(e) if (!first || self.resumed) && do_per_step(step, e.interval()) => {
                self.move_state(step, out)?
            }
            _ => None,
        };
        self.write_trajectory(step, t, out)?;
        if first && self.resumed && self.pressure_options.pcoupl == PressureCoupling::Mttk {
            // They come from the first half step, which is not done again. The coupling of
            // this step does not get their sum, though (F-79).
            self.constraint_virial = self.state.constraint_virial_previous;
            self.step_forces.virial = self.state.force_virial_previous;
        }
        if plan.last {
            self.fetch(true, true)?;
            out.last_state(step, t, &self.state)?;
        }

        if matches!(
            self.tcoupl,
            TemperatureCoupling::Andersen | TemperatureCoupling::AndersenMassive
        ) {
            self.andersen(step, &plan, out)?;
        }
        let last_box = self.state.barostat.box_;
        if self.trotter {
            self.trotter_part(step, 3)?;
        } else {
            self.couple_temperature(step)?;
            let previous = self.state.pressure_previous;
            let scaling = update_pcouple_before_coordinates(
                &self.pressure_options,
                step,
                ir.delta_t as f32,
                &previous,
                &mut self.state.barostat,
            )?;
            if let Some(scaling) = scaling {
                self.set_parrinello_rahman(&scaling, out);
            }
        }
        if self.is_velocity_verlet() {
            self.verlet_second_half(step, &plan, &last_box, out)?;
            if plan.reduce {
                // Only the sums of the constraints are left to do.
                self.total_virial = sum(&self.step_forces.virial, &self.constraint_virial);
                let (tensor, scalar) =
                    calc_pres(true, &last_box, &self.kinetic.ekin, &self.total_virial);
                self.pressure = tensor;
                self.energies.term[F::Pressure.index()] = scalar;
                self.old_ekin_uncorrected = false;
            }
        } else {
            self.update_positions(step, &plan, out)?;
            self.keep_pull_centres();
            self.add_constraint_dhdl(1.0);
            // The kinetic energy at full step is the average of two half steps.
            let half_step_needed =
                do_per_step(step + 1, self.intervals.global) || self.steps_done + 1 == ir.nsteps;
            if plan.reduce || half_step_needed {
                let what = Globals {
                    reduce: plan.reduce,
                    energy: plan.energy,
                    temperature: true,
                    pressure: plan.virial,
                    stop_com: plan.stop_com,
                    scaled: false,
                    known: false,
                };
                self.fetch(plan.stop_com, true)?;
                self.globals(what, step, &last_box)?;
                if plan.stop_com {
                    self.stop_com(false, out)?;
                    self.changed(true, true);
                }
            }
        }
        if !self.is_velocity_verlet() {
            self.sum_kinetic_lambda()?;
        }
        self.couple_pressure(step, out)?;
        if let Some(e) = self.expanded.as_ref().filter(|_| plan.log && next_state.is_some()) {
            out.log(&e.log(self.state.fep_state, self.intervals.log, step))?;
        }
        self.finish_energies(step, t, &plan, &last_box, out)?;
        // The output of this step is still that of the state before.
        self.state.fep_state = next_state.unwrap_or(self.state.fep_state);

        // Parrinello-Rahman coupling uses the pressure in the next step.
        if self.intervals.global == 1 || do_per_step(step, i64::from(ir.nstpcouple)) {
            self.state.pressure_previous = self.pressure;
        }
        self.step += 1;
        self.steps_done += 1;
        Ok(!plan.last)
    }

    /// Sets λ of a step and what depends on it.
    fn set_lambda(&mut self, step: i64) -> GmxResult<()> {
        const SLOW_GROWTH: i32 = 3;
        let ir = self.ir;
        if !has_lambda(ir) {
            return Ok(());
        }
        let state = &mut self.state;
        state.lambda = current_lambdas(step, &ir.fepvals, state.fep_state)?;
        self.forces.set_lambda(&state.lambda);
        if ir.efep == SLOW_GROWTH && self.atoms.set_mass_lambda(state.lambda[MASS]) {
            self.forces.set_masses(&self.atoms.mass);
            if let Some(c) = &mut self.constraints {
                c.set_inverse_masses(&self.atoms.inv_mass)?;
            }
        }
        Ok(())
    }

    /// Chooses the λ state for the next steps (`ExpandedEnsembleDynamics`). With simulated
    /// tempering the velocities already become those of the new temperature.
    fn move_state(&mut self, step: i64, out: &mut dyn DynamicsOutput) -> GmxResult<Option<i32>> {
        let Some(expanded) = &mut self.expanded else { return Ok(None) };
        let state = self.state.fep_state;
        let (next, text) = expanded.update(&self.energies, state, step)?;
        out.log(&text)?;
        let temperature = expanded.temperature(next).filter(|_| next != state);
        if let Some(temperature) = temperature {
            self.change_temperature(temperature)?;
        }
        Ok(Some(next))
    }

    /// `simulatedTemperingUpdateTemperature`
    fn change_temperature(&mut self, temperature: f32) -> GmxResult<()> {
        let scaling: Vec<f32> = self
            .groups
            .iter_mut()
            .map(|g| {
                let old = g.reference_temperature;
                if old > 0.0 {
                    g.reference_temperature = temperature;
                    (temperature / old).sqrt()
                } else {
                    // Atoms without coupling lose their velocities, as upstream (F-143).
                    0.0
                }
            })
            .collect();
        for (i, v) in self.state.v.iter_mut().enumerate() {
            let group = self.atoms.temperature.get(i).map_or(0, |&g| usize::from(g));
            let factor = scaling.get(group).ok_or_else(|| bad("no temperature group"))?;
            v.iter_mut().for_each(|v| *v *= factor);
        }
        if self.trotter {
            let ensemble_temperature = self.ensemble_temperature();
            let integrator = self.integrator();
            let state = &mut self.state;
            init_npt_masses(
                integrator,
                &self.pressure_options,
                &self.groups,
                ensemble_temperature,
                &state.barostat.box_,
                &mut state.nose_hoover,
                &mut self.mass,
            );
            let chains = &mut state.nose_hoover;
            // Upstream takes element `i + j` for link `j` of chain `i`, so that the chains
            // overlap and most links of the later ones are left alone (F-145). There is one
            // chain for the barostat, which gets the factor of the first group.
            let length = chains.chain_length;
            for (vxi, factors) in [
                (&mut chains.barostat_vxi, scaling.get(..1).unwrap_or_default()),
                (&mut chains.vxi, scaling.as_slice()),
            ] {
                for (i, factor) in factors.iter().enumerate() {
                    for vxi in vxi.iter_mut().skip(i).take(length) {
                        *vxi *= f64::from(*factor);
                    }
                }
            }
        }
        Ok(())
    }

    /// Adds dH/dλ of the constraints in this step, times `factor`, to the energies.
    fn add_constraint_dhdl(&mut self, factor: f32) {
        let dhdl = std::mem::take(&mut self.dhdl_constraint);
        self.energies.term[F::DHdLambdaConstraint.index()] += factor * dhdl;
    }

    /// Adds the kinetic part of dH/dλ and of the energies at other λ.
    fn sum_kinetic_lambda(&mut self) -> GmxResult<()> {
        if self.ir.efep == 0 {
            return Ok(());
        }
        self.energies.sum_kinetic_lambda(&self.state.lambda, &self.ir.fepvals)
    }

    fn has_dynamic_box(&self) -> bool {
        self.ir.epc != 0 || self.deform.is_some()
    }

    fn construct_virtual_sites(&mut self, velocities: bool) -> GmxResult<()> {
        let sites = self.forces.virtual_sites();
        if sites.is_empty() {
            return Ok(());
        }
        let _time = self.cycles.start(Counter::VsiteConstruct);
        let state = &mut self.state;
        let pbc = Pbc::new(pbc_type(self.ir)?, &state.barostat.box_)?;
        if velocities {
            sites.construct(&mut state.x, &mut state.v, Some(&pbc))
        } else {
            sites.construct_positions(&mut state.x, Some(&pbc))
        }
    }

    /// The part of `do_md_trajectory_writing` for trajectories.
    fn write_trajectory(
        &mut self,
        step: i64,
        t: f64,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<()> {
        let at = self.intervals;
        let [x, v, f, compressed] =
            [at.x, at.v, at.f, at.x_compressed].map(|n| do_per_step(step, n));
        if !(x || v || f || compressed) {
            return Ok(());
        }
        self.fetch(x || compressed, v)?;
        let _time = self.cycles.start(Counter::Trajectory);
        let state = &mut self.state;
        if v && !self.forces.virtual_sites().is_empty() {
            let pbc = Pbc::new(pbc_type(self.ir)?, &state.barostat.box_)?;
            let sites = self.forces.virtual_sites();
            sites.construct_velocities(&state.x, &mut state.v, Some(&pbc))?;
        }
        out.trajectory(&TrajectoryFrame {
            step,
            time: t,
            box_: &state.barostat.box_,
            x: x.then_some(&state.x[..]),
            v: v.then_some(&state.v[..]),
            f: f.then_some(&self.step_forces.f[..]),
            lambda: state.lambda[0],
            x_compressed: compressed.then_some(&state.x[..]),
        })
    }

    fn andersen(&mut self, step: i64, plan: &Plan, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        let ir = self.ir;
        let changed = andersen_randomize(
            &self.groups,
            &ir.opts.ref_t,
            self.tcoupl == TemperatureCoupling::AndersenMassive,
            ir.delta_t,
            ir.andersen_seed,
            step,
            &[],
            &self.atoms.temperature,
            &self.atoms.inv_mass,
            &mut self.state.v,
        )?;
        if changed { self.constrain_velocities(step, plan, false, out) } else { Ok(()) }
    }

    fn couple_temperature(&mut self, step: i64) -> GmxResult<()> {
        let ir = self.ir;
        let options = TemperatureOptions {
            tcoupl: self.tcoupl,
            nsttcouple: ir.nsttcouple,
            dt: ir.delta_t,
            velocity_verlet: self.is_velocity_verlet(),
            full_step: ir.e_i == integrator::VV,
            seed: ir.ld_seed,
        };
        let state = &mut self.state;
        let mut thermostat = ThermostatState {
            therm_integral: &mut state.therm_integral,
            xi: &mut state.nose_hoover.xi,
            vxi: &mut state.nose_hoover.vxi,
            qinv: &self.mass.qinv,
        };
        let coupled = update_tcouple(&options, step, &mut self.groups, &mut thermostat)?;
        if coupled && options.velocity_verlet {
            rescale_velocities(&self.groups, &self.atoms.temperature, &mut state.v)?;
        }
        Ok(())
    }

    fn trotter_part(&mut self, step: i64, place: usize) -> GmxResult<()> {
        let ir = self.ir;
        let ensemble_temperature = self.ensemble_temperature();
        let state = &mut self.state;
        let input = TrotterInput {
            sequences: &self.sequences,
            options: &self.pressure_options,
            mass: &self.mass,
            nsttcouple: ir.nsttcouple,
            dt: ir.delta_t,
            full_step: ir.e_i == integrator::VV,
            ensemble_temperature,
            // Upstream passes a wrong number of walls (F-134).
            has_volume: ir.nwall == 0
                || self.pressure_options.kind == PressureCouplingType::SemiIsotropic,
            ekin: &self.kinetic.ekin,
            vir: &self.total_virial,
            box_: &state.barostat.box_,
            tc_groups: &self.atoms.temperature,
        };
        trotter_update(&input, step, place, &mut self.groups, &mut state.nose_hoover, &mut state.v)
    }

    /// The centres of the groups to pull choose the images in the next step.
    fn keep_pull_centres(&mut self) {
        let previous = |p: &&mut Pull| p.params().set_pbc_ref_to_prev_step_com;
        if let Some(pull) = self.forces.pull_mut().filter(previous) {
            pull.end_step();
        }
    }

    /// `constrain_velocities`
    fn constrain_velocities(
        &mut self,
        step: i64,
        plan: &Plan,
        virial: bool,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<()> {
        let Some(c) = &mut self.constraints else { return Ok(()) };
        let _time = self.cycles.start(Counter::Constraints);
        let state = &mut self.state;
        let report = c.apply_to_derivative(
            self.mtop,
            ConstraintVariable::Velocities,
            constraint_step(plan, 1.0, state.lambda[BONDED]),
            &state.barostat.box_,
            &state.x,
            &mut state.v,
            None,
            virial.then_some(&mut self.constraint_virial),
        )?;
        tell(&report, step, out);
        Ok(())
    }

    /// `constrain_coordinates`, for a displacement over the part `scaling` of the step.
    fn constrain_positions(
        &mut self,
        step: i64,
        plan: &Plan,
        scaling: f32,
        virial: bool,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<()> {
        let Some(c) = &mut self.constraints else { return Ok(()) };
        let _time = self.cycles.start(Counter::Constraints);
        let state = &mut self.state;
        let mut dhdl = 0.0;
        let mut pull = pull_constraints(self.ir, &mut self.forces, &self.atoms.mass, step)?;
        let report = c.apply_to_positions(
            self.mtop,
            constraint_step(plan, scaling, state.lambda[BONDED]),
            &state.barostat.box_,
            &state.x,
            &mut self.xprime,
            Some(&mut state.v),
            Some(&mut dhdl),
            virial.then_some(&mut self.constraint_virial),
            pull.as_mut().map(|p| p as &mut dyn OtherConstraints),
        )?;
        self.dhdl_constraint += dhdl;
        tell(&report, step, out);
        Ok(())
    }

    /// Integrates with leap-frog, stochastic or Brownian dynamics.
    fn update_positions(
        &mut self,
        step: i64,
        plan: &Plan,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<()> {
        let time = self.cycles.start(Counter::Update);
        self.forces.update_restraint_history();
        if self.card.is_some() {
            drop(time);
            return self.update_on_card(step, plan);
        }
        let ir = self.ir;
        let sd = SdStep {
            dt: ir.delta_t as f32,
            step,
            seed: ir.ld_seed,
            constants: &sd_constants(ir.delta_t, &self.groups),
            pcoupl: self.pressure_options.pcoupl,
            nstpcouple: ir.nstpcouple,
            parrinello_rahman_m: &self.parrinello_rahman_m.clone(),
        };
        let atoms = self.atoms.for_update();
        let (state, xprime, f) = (&mut self.state, &mut self.xprime, &self.step_forces.f);
        match ir.e_i {
            integrator::SD => {
                let stage = match self.constraints {
                    Some(_) => SdStage::ForcesOnly,
                    None => SdStage::Combined,
                };
                update_sd(&sd, stage, &atoms, &state.x, xprime, &mut state.v, f)?;
            }
            integrator::BD => {
                let bd = BdStep {
                    dt: ir.delta_t,
                    step,
                    seed: ir.ld_seed,
                    friction: ir.bd_fric,
                    groups: &self.groups,
                };
                update_bd(&bd, &atoms, &state.x, xprime, &mut state.v, f)?;
            }
            _ => {
                let acceleration = if ir.use_constant_acceleration {
                    Acceleration::Group {
                        groups: &self.atoms.acceleration,
                        acceleration: &self.atoms.accelerations,
                    }
                } else if ir.cos_accel != 0.0 {
                    Acceleration::Cosine { vcos: self.vcos, cos_accel: ir.cos_accel }
                } else if self.deform.is_some() {
                    let momentum = self.kinetic.momentum_half;
                    Acceleration::Deformation { deform: &ir.deform, momentum }
                } else {
                    Acceleration::None
                };
                let lambda: Vec<f32> = self.groups.iter().map(|g| g.lambda).collect();
                let leapfrog = LeapfrogStep {
                    dt: ir.delta_t as f32,
                    step,
                    tcoupl: self.tcoupl,
                    pcoupl: self.pressure_options.pcoupl,
                    nsttcouple: ir.nsttcouple,
                    nstpcouple: ir.nstpcouple,
                    tc_groups: &self.atoms.temperature,
                    tc_lambda: &lambda,
                    nh_vxi: &state.nose_hoover.vxi,
                    acceleration,
                    inv_mass: &self.atoms.inv_mass,
                    inv_mass_per_dim: &self.atoms.inv_mass_per_dim,
                    box_: &state.barostat.box_,
                    parrinello_rahman_m: &self.parrinello_rahman_m,
                    have_partially_frozen_atoms: have_partially_frozen_groups(
                        &self.atoms.freeze_dims,
                    ),
                    simd: self.options.simd,
                };
                update_md(&leapfrog, &state.x, xprime, &mut state.v, f)?;
            }
        }
        drop(time);
        self.constrain_positions(step, plan, 1.0, plan.virial, out)?;
        if ir.e_i == integrator::SD && self.constraints.is_some() {
            let time = self.cycles.go_on(Counter::Update);
            let atoms = self.atoms.for_update();
            let state = &mut self.state;
            let stage = SdStage::FrictionAndNoiseOnly;
            let f = &self.step_forces.f;
            update_sd(&sd, stage, &atoms, &state.x, &mut self.xprime, &mut state.v, f)?;
            drop(time);
            // The displacement by friction and noise takes half a step. The velocities are
            // those of the constrained first half with friction and noise.
            self.constrain_positions(step, plan, 0.5, false, out)?;
        }
        let _time = self.cycles.go_on(Counter::Update);
        let constrained = self.constraints.is_some();
        finish_update(&self.atoms.freeze(), constrained, &self.xprime, &mut self.state.x)
    }

    /// The leap-frog step with constraints on the card.
    fn update_on_card(&mut self, step: i64, plan: &Plan) -> GmxResult<()> {
        let Some(card) = &mut self.card else { return Ok(()) };
        // With the virial it waits, too.
        let counter = if plan.virial { Counter::WaitGpu } else { Counter::LaunchGpu };
        let _time = self.cycles.start(counter);
        let ir = self.ir;
        let dt = ir.delta_t as f32;
        let couples = CouplingSteps {
            step,
            tcoupl: self.tcoupl,
            pcoupl: self.pressure_options.pcoupl,
            nsttcouple: ir.nsttcouple,
            nstpcouple: ir.nstpcouple,
        };
        let lambda: Vec<f32> = self.groups.iter().map(|g| g.lambda).collect();
        let parrinello_rahman = if couples.pressure() {
            let dt = ir.nstpcouple as f32 * dt;
            self.parrinello_rahman_m.map(|row| row.map(|m| dt * m))
        } else {
            ZERO
        };
        let state = &mut self.state;
        let input = CardStep {
            dt,
            b: &state.barostat.box_,
            lambda: couples.temperature().then_some(&lambda),
            parrinello_rahman,
            virial: plan.virial,
        };
        let virial = card.step(&input, &mut state.x, &mut state.v)?;
        if plan.virial && self.constraints.is_some() {
            self.constraint_virial = virial;
        }
        Ok(())
    }

    /// Velocities of velocity Verlet over half a step.
    fn verlet_velocities(&mut self) -> GmxResult<()> {
        let _time = self.cycles.start(Counter::Update);
        self.forces.update_restraint_history();
        let extended = self.box_velocity();
        let dt = self.ir.delta_t as f32;
        let atoms = self.atoms.for_update();
        update_vv_velocities(dt, extended, &atoms, &mut self.state.v, &self.step_forces.f)
    }

    fn box_velocity(&self) -> Option<BoxVelocity> {
        let extended = self.tcoupl == TemperatureCoupling::NoseHoover
            || matches!(
                self.pressure_options.pcoupl,
                PressureCoupling::ParrinelloRahman | PressureCoupling::Mttk
            );
        extended.then(|| BoxVelocity {
            veta: self.state.nose_hoover.veta,
            nrdf: self.groups.first().map_or(0.0, |g| g.nrdf),
        })
    }

    /// `integrateVVFirstStep`: ends the step before, and calculates the pressure.
    fn verlet_first_half(
        &mut self,
        step: i64,
        first: bool,
        plan: &Plan,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<()> {
        // A run that goes on from a checkpoint has done this half step already.
        if !(first && self.resumed) {
            self.verlet_first_update(step, first, plan, out)?;
        } else if self.expanded.is_some() {
            // Needed for the next move. Upstream loses it in other runs (F-128).
            self.energies.dvdl_linear[MASS] = f64::from(self.kinetic.dekindl);
        }
        self.conserved = self.coupling_energy()?;
        if self.ir.e_i != integrator::VV_AVEK {
            self.last_ekin = self.energies.term[F::KineticEnergy.index()];
        }
        // Only a correction of the pressure too is part of the potential of the system.
        if !matches!(self.ir.e_disp_corr, 1 | 3) {
            self.conserved -= self.energies.term[F::DispersionCorrection.index()];
        }
        self.sum_kinetic_lambda()
    }

    fn verlet_first_update(
        &mut self,
        step: i64,
        first: bool,
        plan: &Plan,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<()> {
        let average = self.ir.e_i == integrator::VV_AVEK;
        // The half step only gives the virial of the constraints at the start: the input
        // has the velocities of the first step already.
        let before = (first && !average).then(|| self.state.v.clone());
        if before.is_none() {
            self.trotter_part(step, 1)?;
        }
        self.verlet_velocities()?;
        self.constrain_velocities(step, plan, plan.virial, out)?;
        if plan.reduce || do_per_step(step - 1, self.intervals.global) {
            let what = Globals {
                reduce: plan.reduce,
                energy: plan.energy,
                temperature: !first || average,
                pressure: true,
                stop_com: plan.stop_com,
                scaled: true,
                known: false,
            };
            let b = self.state.barostat.box_;
            self.globals(what, step, &b)?;
            if plan.stop_com {
                self.stop_com(false, out)?;
            }
        }
        if !first && self.trotter {
            self.total_virial = sum(&self.step_forces.virial, &self.constraint_virial);
            self.trotter_part(step, 2)?;
            self.state.constraint_virial_previous = self.constraint_virial;
            self.state.force_virial_previous = self.step_forces.virial;
            if self.tcoupl == TemperatureCoupling::NoseHoover && !average {
                let (t, _) = sum_ekin(&mut self.groups, &mut self.kinetic, true, false);
                self.energies.term[F::Temperature.index()] = t;
                self.energies.term[F::KineticEnergy.index()] = trace(&self.kinetic.ekin);
            }
        }
        if let Some(v) = before {
            self.state.v = v;
        }
        Ok(())
    }

    /// `integrateVVSecondStep`
    fn verlet_second_half(
        &mut self,
        step: i64,
        plan: &Plan,
        last_box: &Matrix3,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<()> {
        self.verlet_velocities()?;
        let average = self.ir.e_i == integrator::VV_AVEK;
        let before = average.then(|| self.state.x.clone());
        self.keep_pull_centres();
        self.verlet_positions()?;
        self.constrain_positions(step, plan, 1.0, plan.virial, out)?;
        // Half of the force of the constraints acts on the velocities before.
        self.add_constraint_dhdl(2.0);
        let _time = self.cycles.go_on(Counter::Update);
        let constrained = self.constraints.is_some();
        finish_update(&self.atoms.freeze(), constrained, &self.xprime, &mut self.state.x)?;
        if let Some(x) = before {
            // With the kinetic energy at the half step the thermostat scales the
            // velocities, which moves the atoms from where they were once more.
            let what = Globals { reduce: plan.reduce, temperature: true, ..Globals::default() };
            self.globals(what, step, last_box)?;
            self.trotter_part(step, 4)?;
            self.state.x = x;
            self.verlet_positions()?;
            finish_update(&self.atoms.freeze(), false, &self.xprime, &mut self.state.x)?;
        }
        Ok(())
    }

    fn verlet_positions(&mut self) -> GmxResult<()> {
        let _time = self.cycles.start(Counter::Update);
        let extended = self.box_velocity();
        let dt = self.ir.delta_t as f32;
        let atoms = self.atoms.for_update();
        let state = &self.state;
        update_vv_positions(dt, extended, &atoms, &state.x, &mut self.xprime, &state.v)
    }

    fn couple_pressure(&mut self, step: i64, out: &mut dyn DynamicsOutput) -> GmxResult<()> {
        let ir = self.ir;
        if self.card.is_some() && scales_coordinates(&self.pressure_options, step) {
            self.fetch(true, true)?;
            self.changed(true, true);
        }
        let ensemble_temperature = self.ensemble_temperature();
        let state = &mut self.state;
        let input = PressureStep {
            step,
            dt: ir.delta_t as f32,
            seed: ir.ld_seed,
            ensemble_temperature,
            pres: &self.pressure,
            force_virial: &self.step_forces.virial,
            constraint_virial: &self.constraint_virial,
            veta: state.nose_hoover.veta,
        };
        let large = update_pcouple_after_coordinates(
            &self.pressure_options,
            &input,
            &self.atoms.freeze(),
            &mut self.mu,
            &mut state.barostat,
            &mut state.x,
            &mut state.v,
        )?;
        if large {
            out.notice(step, Notice::LargePressureScaling);
        }
        if let Some(deform) = &self.deform {
            deform.apply(&mut self.state.barostat.box_, step)?;
        }
        Ok(())
    }

    /// What coupling adds to the conserved energy.
    fn coupling_energy(&self) -> GmxResult<f32> {
        let state = &self.state;
        npt_energy(
            &self.pressure_options,
            self.tcoupl,
            &self.groups,
            self.trotter && self.tcoupl == TemperatureCoupling::NoseHoover,
            self.ensemble_temperature(),
            &CoupledState {
                box_: &state.barostat.box_,
                boxv: &state.barostat.boxv,
                therm_integral: &state.therm_integral,
                baros_integral: state.barostat.baros_integral,
                nose_hoover: &state.nose_hoover,
            },
            &self.mass,
        )
    }

    /// Total and conserved energy, averages, energy file and log.
    fn finish_energies(
        &mut self,
        step: i64,
        t: f64,
        plan: &Plan,
        last_box: &Matrix3,
        out: &mut dyn DynamicsOutput,
    ) -> GmxResult<()> {
        let ir = self.ir;
        if plan.energy {
            if self.trotter && ir.e_i == integrator::VV {
                self.energies.term[F::KineticEnergy.index()] = self.last_ekin;
            }
            let term = |e: &EnergyData, f: F| e.term[f.index()];
            let total =
                term(&self.energies, F::PotentialEnergy) + term(&self.energies, F::KineticEnergy);
            self.energies.term[F::TotalEnergy.index()] = total;
            if has_conserved_energy(ir) {
                let coupling = if self.is_velocity_verlet() {
                    self.conserved
                } else {
                    self.coupling_energy()?
                };
                self.energies.term[F::ConservedEnergy.index()] = total + coupling;
            }
            let temperatures: Vec<f32> = self.groups.iter().map(|g| g.temperature).collect();
            let scaling: Vec<f32> = self.groups.iter().map(|g| g.lambda).collect();
            let state = &self.state;
            let data = StepOutput {
                time: t,
                total_mass: self.atoms.total_mass,
                energies: &self.energies,
                box_: last_box,
                extended: ExtendedOutput {
                    box_velocity: state.barostat.boxv,
                    nose_hoover_xi: &state.nose_hoover.xi,
                    nose_hoover_vxi: &state.nose_hoover.vxi,
                },
                fep_state: state.fep_state,
                virial: &self.total_virial,
                pressure: &self.pressure,
                kinetic: Some(KineticOutput {
                    temperatures: &temperatures,
                    velocity_scaling: &scaling,
                    cosine: (ir.cos_accel != 0.0).then_some((ir.cos_accel, self.vcos)),
                }),
                dipole: self.step_forces.dipole,
                constraint_rmsd: self.constraints.as_ref().map_or(0.0, Constraints::rmsd),
            };
            let dhdl = has_lambda(ir) && do_per_step(step, i64::from(ir.fepvals.nstdhdl));
            let line = self.output.add_step(&data, ir, plan.calc_energy_step, dhdl)?;
            if let Some(line) = line {
                out.free_energy(&line)?;
            }
        } else {
            self.output.record_step_without_energies();
        }
        let write_distances = do_per_step(step, i64::from(ir.nstdisreout));
        let distances = self.forces.distance_restraints().filter(|_| write_distances);
        let write_orientations = do_per_step(step, i64::from(ir.nstorireout));
        let orientations = self.forces.orientation_restraints().filter(|_| write_orientations);
        let tensors = orientations.map(OrientationRestraints::eigen_output).transpose()?;
        if plan.log {
            out.log(&self.log_annealing())?;
            out.log(&log_order_tensors(tensors.as_deref().unwrap_or_default()))?;
            out.log(&self.output.log_energies()?)?;
        }
        if plan.energy_output || distances.is_some() || orientations.is_some() {
            let restraints = RestraintOutput {
                distances: distances.map(DistanceRestraints::distances),
                orientations: orientations.map(|o| OrientationOutput {
                    averages: o.orientations(),
                    current: o.orientations_now(),
                    tensors: tensors.as_deref().unwrap_or_default(),
                }),
            };
            let energies = plan.energy_output;
            let frame = self.output.frame(energies, &restraints, Vec::new(), step, t)?;
            if let Some(frame) = frame {
                out.energies(&frame)?;
            }
        }
        if plan.log && ir.fepvals.delta_lambda != 0.0 {
            out.log(&log_lambdas(&self.state.lambda, false))?;
        }
        if let Some(pull) = self.forces.pull() {
            let lines = self.pull_output.step(pull, step, t);
            for (file, line) in [PullFile::Coordinates, PullFile::Forces].into_iter().zip(lines) {
                if let Some(line) = line {
                    out.pull(file, &line)?;
                }
            }
        }
        Ok(())
    }
}

/// The λ of all components for the log (`printLambdaStateToLog`).
fn log_lambdas(lambda: &Lambdas, initial: bool) -> String {
    let when = if initial { "Initial" } else { "Current" };
    let values: String = lambda.iter().map(|l| format!("{l:10.4} ")).collect();
    let end = if initial { "" } else { "\n" };
    format!("{when} vector of lambda components:[ {values}]\n{end}")
}

fn sum(a: &Matrix3, b: &Matrix3) -> Matrix3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}

fn constraint_step(plan: &Plan, scaling: f32, lambda: f32) -> ConstraintStep {
    ConstraintStep {
        compute_rmsd: plan.log || plan.energy_output,
        delta_step: 1,
        step_scaling: scaling,
        lambda,
    }
}

fn tell(report: &ConstraintReport, step: i64, out: &mut dyn DynamicsOutput) {
    let rotated = report.lincs.as_ref().is_some_and(|l| l.warn);
    if !report.ok || rotated {
        out.notice(step, Notice::Constraints(report.clone()));
    }
}
