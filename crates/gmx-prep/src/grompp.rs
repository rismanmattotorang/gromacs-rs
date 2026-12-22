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
// Ported from: src/gromacs/gmxpreprocess/grompp.cpp @ ee69e670
// Ported from: src/gromacs/mdtypes/state.cpp @ ee69e670
//! Making a run input file from run parameters, a topology and a structure: what
//! `gmx grompp` does.
//!
//! # Differences from GROMACS
//! * AWH, enforced rotation, the integrator `mimic`, and the modules for density
//!   fitting, QM/MM, collective variables, neural network potentials and fast multipoles are
//!   not implemented: with one of them turned on, there is an error.
//! * How much of the work long-range interactions are depends on the processor that GROMACS
//!   was compiled for; here it is a setting ([`VectorUnits`]).

use std::path::{Path, PathBuf};

use gmx_constraints::vsite::count_nonlinear_vsites;
use gmx_core::math::norm2;
use gmx_core::pbc::{correct_box, max_cutoff2};
use gmx_core::units::BOLTZ;
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_integrate::coupling::pressure::{box_shape, preserve_box_shape};
use gmx_integrate::dynamics::{global_communication_period, pressure_options};
use gmx_integrate::energy::data::LambdaComponent;
use gmx_integrate::lambda::initial_lambdas;
use gmx_integrate::verlet_buffer::{ClusterSizes, effective_atom_density, pair_list_cutoff};
use gmx_io::ctext::{fmt_f, format_exp};
use gmx_io::gro::{self, GroAtom};
use gmx_io::index::{self, ResidueTypes};
use gmx_io::kvt::{KvtObject, KvtValue};
use gmx_io::tpr::{InputRec, Tpr, TprState, TpxHeader};
use gmx_topology::{InteractionFunction, MolType, Mtop};

use crate::correction_maps;
use crate::estimates::{VectorUnits, choose_grid, ewald_box, grid_load, minimal_grid, output_size};
use crate::groups::{all_atoms, assign_groups, balance_accelerations, count_degrees_of_freedom};
use crate::interaction_types;
use crate::mass_repartitioning::repartition;
use crate::mdp::general;
use crate::morse;
use crate::parameter_checks::{
    self, OutputControl, barostat, bounded_dimensions, com_mode, has_velocities, integrator,
    is_full_electrostatics, is_insertion, is_molecular_dynamics, is_pme, is_stochastic, pbc,
    thermostat, vdw,
};
use crate::pulling;
use crate::reference_positions;
use crate::run_parameters::{self, BAROSTATS, INTEGRATORS, RunParameters, is_dynamics};
use crate::structure::{self, Structure};
use crate::system_checks::{
    check_decoupled_modes, check_exclusions, check_groups, check_shells, check_start,
    check_time_step, check_topology, count_constraints, count_interactions, is_minimization,
    periodicity,
};
use crate::topology::{self, Topology};
use crate::types::Molecule;
use crate::velocities;
use crate::virtual_sites;
use crate::warnings::Warnings;

/// The files to read.
#[derive(Debug, Clone, Default)]
pub struct Files {
    /// Run parameters (`.mdp`).
    pub parameters: PathBuf,
    /// The structure to start from.
    pub structure: PathBuf,
    /// The topology.
    pub topology: PathBuf,
    /// Reference positions of position restraints.
    pub restraints: PathBuf,
    /// Those of state B, if they differ.
    pub restraints_b: Option<PathBuf>,
    /// Groups of atoms; without a file, there are groups by the kinds of residues.
    pub index: Option<PathBuf>,
    /// A trajectory or checkpoint to start from.
    pub trajectory: Option<PathBuf>,
    /// The energy file that goes with it.
    pub energies: Option<PathBuf>,
    /// Directories with force fields and tables.
    pub library: Vec<PathBuf>,
}

/// What does not depend on the system.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)] // options of the command line
pub struct Settings {
    /// Say more.
    pub verbose: bool,
    /// Start from the first frame at this time (ps) or later; -1 for the last.
    pub time: f32,
    /// Remove bonded interactions that virtual sites make constant.
    pub remove_constant: bool,
    /// How many warnings are allowed.
    pub max_warnings: usize,
    /// Bonded interactions without parameters are zero.
    pub zero_missing: bool,
    /// Make atom types with equal parameters one.
    pub renumber: bool,
    /// The value of the environment variable `GMX_MAXRESRENUM`.
    pub max_residue_renumber: Option<i32>,
    /// The processor that the run is meant for.
    pub vector_units: VectorUnits,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            verbose: false,
            time: -1.0,
            remove_constant: true,
            max_warnings: 0,
            zero_missing: false,
            renumber: true,
            max_residue_renumber: None,
            vector_units: VectorUnits::default(),
        }
    }
}

/// What there is to write. The log tells about the progress; messages about the input are in
/// the [`Warnings`].
#[derive(Debug, Clone, Default)]
pub struct Report {
    /// All run parameters, as a parameter file without its header.
    pub parameters: String,
    /// The topology without directives of the preprocessor.
    pub topology: Vec<u8>,
    /// The progress.
    pub log: Vec<String>,
}

/// A prepared run.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// The run input.
    pub input: Tpr,
    /// The structure of the group for interactive simulation, as a `.gro` file.
    pub interactive_group: Option<String>,
}

const REMOVED: &str = "unknown";
const NO_FREE_ENERGY: i32 = 0;
const SHAKE: i32 = 1;
/// `verlet_buffer_ratio_NVE_T0`
const BUFFER_FROM_REST: f32 = 0.10;
const FEP: usize = 0;

fn largest(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

fn has_mesh(ir: &InputRec) -> bool {
    is_full_electrostatics(ir.coulombtype) || ir.vdwtype == vdw::PME
}

/// Refuses modules that are not implemented.
fn check_modules(ir: &InputRec) -> GmxResult<()> {
    fn active(tree: &KvtObject) -> Option<&str> {
        tree.properties.iter().find_map(|(name, value)| match value {
            KvtValue::Object(o) if o.get("active") == Some(&KvtValue::Bool(true)) => Some(&**name),
            KvtValue::Object(o) => active(o),
            _ => None,
        })
    }
    if let Some(name) = active(&ir.params) {
        return Err(GmxError::NotImplemented(format!("The module '{name}'")));
    }
    if ir.e_i == integrator::MIMIC {
        return Err(GmxError::NotImplemented("The integrator 'mimic'".into()));
    }
    if ir.do_awh || ir.rot {
        return Err(GmxError::NotImplemented("AWH and enforced rotation".into()));
    }
    Ok(())
}

/// The state of the preparation.
struct Preparation<'a> {
    files: &'a Files,
    settings: &'a Settings,
    ir: InputRec,
    /// The copy that later changes do not reach the run input file from.
    output: OutputControl,
    mtop: Mtop,
    state: TprState,
    log: &'a mut Vec<String>,
    w: &'a mut Warnings,
}

/// Prepares a run (`gmx_grompp`). `random_seed` is asked where the parameters have no seed.
/// `report` and `w` are filled in as far as it goes.
///
/// # Errors
/// GROMACS stops, because of errors or too many warnings in `w` or something worse, or a
/// difference in the documentation of the module.
pub fn prepare(
    files: &Files,
    settings: &Settings,
    random_seed: &mut dyn FnMut() -> u64,
    report: &mut Report,
    w: &mut Warnings,
) -> GmxResult<Prepared> {
    w.set_position(&files.parameters, None);
    let text = structure::read_file(&files.parameters)?;
    let mut run = run_parameters::read(&text, &files.parameters, &mut *random_seed, w)?;
    report.parameters = std::mem::take(&mut run.text);
    report.log.append(&mut run.log);
    parameter_checks::check(&mut run, &files.parameters, w)?;
    check_modules(&run.input)?;
    let log = &mut report.log;
    if run.input.ld_seed == -1 {
        run.input.ld_seed = i64::from(random_seed() as i32);
        log.push(format!("Setting the LD random seed to {}", run.input.ld_seed));
    }
    if let Some(expanded) = run.input.expandedvals.as_mut().filter(|e| e.lmc_seed == -1) {
        expanded.lmc_seed = random_seed() as i32;
        log.push(format!("Setting the lambda MC random seed to {}", expanded.lmc_seed));
    }
    let generate = has_velocities(run.input.e_i) && run.options.generate_velocities;
    if generate && run.input.continuation {
        w.error(
            "Generating velocities is inconsistent with attempting to continue a previous run. \
             Choose only one of gen-vel = yes and continuation = yes.",
        );
    }

    let options = topology::Options {
        define: run.options.define.clone(),
        include: run.options.include.clone(),
        library: files.library.clone(),
        constraints: run.options.constraints,
        coupling: run.options.coupling.clone(),
        free_energy: run.input.efep != NO_FREE_ENERGY,
        zero_missing: settings.zero_missing,
        full_electrostatics: is_full_electrostatics(run.input.coulombtype),
        user_vdw: run.input.vdwtype == vdw::USER,
    };
    let mut topology = topology::read(&files.topology, &options, w)?;
    log.append(&mut topology.log);
    report.topology = std::mem::take(&mut topology.preprocessed);

    let output = OutputControl::of(&run.input.params)?;
    let ir = std::mem::take(&mut run.input);
    let mut p = Preparation {
        files,
        settings,
        ir,
        output,
        mtop: Mtop::default(),
        state: TprState::default(),
        log,
        w,
    };
    p.build_system(&run, &mut topology)?;
    p.start(&run, &topology, generate)?;
    p.complete_topology(&run, &mut topology)?;
    p.group(&run, &mut topology, generate)?;
    p.buffer(&run, generate)?;
    p.finish_state(&run, &topology, generate)?;
    p.choose_mesh()?;
    p.set_pulling(&run)?;
    p.estimate()?;
    p.finish()
}

impl Preparation<'_> {
    /// Joins equal blocks of molecules and leaves out what is not used (first half of
    /// `new_status`).
    fn build_system(&mut self, run: &RunParameters, topology: &mut Topology) -> GmxResult<()> {
        self.mtop.name.clone_from(&topology.name);
        let blocks = std::mem::take(&mut topology.blocks);
        let last = blocks.len().saturating_sub(1);
        let mut num_atoms = 0i64;
        for (i, block) in blocks.into_iter().enumerate() {
            let kind = usize::try_from(block.type_).ok().and_then(|t| topology.molecules.get(t));
            let kind = kind.ok_or_else(|| GmxError::Internal("no such molecule type".into()))?;
            num_atoms += i64::from(block.nmol) * kind.atoms.len() as i64;
            let system = &mut self.mtop.molblock;
            if is_insertion(self.ir.e_i) && i == last {
                if block.nmol != 1 {
                    return Err(GmxError::InvalidInput(
                        "With TPI the last molecule block should contain exactly 1 molecule".into(),
                    ));
                }
                system.push(block);
            } else if let Some(same) = system.last_mut().filter(|b| b.type_ == block.type_) {
                same.nmol = same.nmol.checked_add(block.nmol).ok_or_else(too_many_atoms)?;
            } else if block.nmol > 0 {
                system.push(block);
            }
        }
        self.mtop.natoms = i32::try_from(num_atoms).map_err(|_| too_many_atoms())?;
        if self.mtop.molblock.is_empty() {
            return Err(GmxError::InvalidInput("No molecules were defined in the system".into()));
        }

        // renumber_moltypes
        let mut order: Vec<i32> = Vec::new();
        for block in &mut self.mtop.molblock {
            let known = order.iter().position(|t| *t == block.type_);
            let position = known.unwrap_or_else(|| {
                order.push(block.type_);
                order.len() - 1
            });
            block.type_ = position as i32;
        }
        let mut all: Vec<Option<Molecule>> =
            std::mem::take(&mut topology.molecules).into_iter().map(Some).collect();
        let used = order.iter().filter_map(|t| all.get_mut(*t as usize)?.take());
        topology.molecules = used.collect();

        let molecules = &mut topology.molecules;
        if run.options.morse {
            let table = self.library_file("edissoc.dat")?;
            morse::convert(molecules, &topology.atom_types, &table, self.log)?;
        }
        let mut remove = |function| {
            let lists = molecules.iter_mut().map(|m| &mut m.interactions[function].list);
            lists.map(|l| std::mem::take(l).len()).sum::<usize>()
        };
        if self.ir.e_disre == 0 {
            let n = remove(InteractionFunction::DistanceRestraints);
            if n > 0 {
                self.w.set_position(Path::new(REMOVED), None);
                self.w.note(format!("disre = no, removed {n} distance restraints"));
            }
        }
        if !run.options.orientation_restraints {
            let n = remove(InteractionFunction::OrientationRestraints);
            if n > 0 {
                self.w.set_position(Path::new(REMOVED), None);
                self.w.warning(format!("orire = no, removed {n} orientation restraints"));
            }
        }
        self.mtop.moltype = molecules
            .iter()
            .map(|m| MolType {
                name: m.name.clone(),
                atoms: m.atoms.clone(),
                excls: m.exclusions.clone(),
                ..MolType::default()
            })
            .collect();
        self.mtop.finalize(self.settings.max_residue_renumber)?;

        let fixed_distance = InteractionFunction::VirtualSite3FixedDistance;
        if run.options.constraints == crate::BondConstraints::AllBonds
            && topology.made_for_h_bond_constraints
            && self.ir.delta_t < 0.0026
            && count_interactions(&self.mtop, molecules, fixed_distance) == 0
        {
            self.w.set_position(Path::new(REMOVED), None);
            self.w.note(
                "You are using constraints on all bonds, whereas the forcefield has been \
                 parametrized only with constraints involving hydrogen atoms. We suggest using \
                 constraints = h-bonds instead, this will also improve performance.",
            );
        }
        Ok(())
    }

    /// `set_box_rel`
    fn keep_box_shape(&mut self) -> GmxResult<()> {
        correct_box(&mut self.state.box_)?;
        self.state.box_rel = box_shape(&pressure_options(&self.ir)?, &self.state.box_);
        Ok(())
    }

    /// Takes positions and velocities from the structure (second half of `new_status`).
    fn start(&mut self, run: &RunParameters, topology: &Topology, generate: bool) -> GmxResult<()> {
        let file = &self.files.structure;
        let Structure { names, x, v, box_ } = structure::read(file)?;
        if i32::try_from(x.len()).ok() != Some(self.mtop.natoms) {
            return Err(GmxError::InvalidInput(format!(
                "number of coordinates in coordinate file ({}, {})\n             does not match \
                 topology ({}, {})",
                file.display(),
                x.len(),
                self.files.topology.display(),
                self.mtop.natoms
            )));
        }
        self.state.box_ = box_;
        self.state.x = Some(x);
        self.state.v = is_dynamics(self.ir.e_i).then_some(v);
        self.keep_box_shape()?;
        self.compare_names(&names);

        let count = |f| count_interactions(&self.mtop, &topology.molecules, f);
        let normal = count(InteractionFunction::Constraints)
            + count(InteractionFunction::ConstraintsNoCoupling)
            > 0;
        let any = normal || count(InteractionFunction::Settle) > 0;
        check_start(&mut self.ir, &self.state.box_, normal, any, self.w);

        if generate {
            let options = &run.options;
            if options.made_seed {
                self.log.push(format!("Setting gen_seed to {}", options.seed));
            }
            let (temperature, seed) = (options.temperature, options.seed);
            let mut v = velocities::generate(&self.mtop, temperature, seed, self.log)?;
            velocities::stop_center_of_mass(&self.mtop, &mut v);
            self.state.v = Some(v);
        } else if has_velocities(self.ir.e_i) {
            let mut all = self.state.v.iter().flatten();
            let at_rest = !all.any(|v| norm2(*v) > 0.0);
            self.log.push(format!(
                "Taking velocities from '{}'{}",
                file.display(),
                if at_rest { ", all velocities are zero" } else { "" }
            ));
        }
        Ok(())
    }

    /// Tells about atoms whose names differ between the files (`check_atom_names`).
    fn compare_names(&mut self, names: &[String]) {
        const MOST: usize = 20;
        let (topology, structure) = (&self.files.topology, &self.files.structure);
        let (topology, structure) = (topology.display(), structure.display());
        let mut count = 0;
        for (i, (atom, name)) in self.mtop.atoms().zip(names).enumerate() {
            if atom.name == name {
                continue;
            }
            if count < MOST {
                self.log.push(format!(
                    "atom name {} in {topology} and {structure} does not match ({} - {name})",
                    i + 1,
                    atom.name
                ));
            } else if count == MOST {
                self.log.push(format!("(more than {MOST} non-matching atom names)"));
            }
            count += 1;
        }
        if count > 0 {
            self.w.warning(format!(
                "{count} non-matching atom name{}\natom names from {topology} will be used\natom \
                 names from {structure} will be ignored\n",
                if count == 1 { "" } else { "s" }
            ));
        }
    }

    /// Gives all interactions their parameters, and checks the topology.
    fn complete_topology(&mut self, run: &RunParameters, topology: &mut Topology) -> GmxResult<()> {
        let molecules = &mut topology.molecules;
        let mut num_sites = 0;
        for molecule in molecules.iter_mut() {
            num_sites +=
                virtual_sites::set_parameters(molecule, &topology.atom_types, self.log, self.w)?;
        }
        if num_sites > 0 {
            for molecule in molecules.iter_mut() {
                let remove = self.settings.remove_constant;
                virtual_sites::clean_bonded(molecule, remove, self.log, self.w)?;
            }
        }
        self.check_constraints(molecules);
        if is_stochastic(self.ir.e_i) && self.ir.etc != thermostat::NO {
            self.w.note("Temperature coupling is ignored with SD integrators.");
        }
        self.w.check(usize::MAX)?;
        self.restrain_positions(molecules)?;

        let maps = &topology.parameters[InteractionFunction::DihedralEnergyCorrectionMap];
        let maps = correction_maps::grids(&maps.cmap_types)?;
        for (i, wall) in run.options.wall_atom_types.iter().enumerate() {
            match topology.atom_types.find(wall) {
                Some(t) => self.ir.wall_atomtype[i] = t as i32,
                None => self.w.error(format!("Specified wall atom type {wall} is not defined")),
            }
        }
        let nonbonded = topology.nonbonded;
        if self.settings.renumber {
            interaction_types::renumber_types(
                &mut topology.atom_types,
                nonbonded,
                &mut topology.parameters[nonbonded],
                &mut self.mtop,
                &mut self.ir.wall_atomtype,
            )?;
        }
        if self.ir.implicit_solvent {
            return Err(GmxError::InvalidInput("Implicit solvation is no longer supported".into()));
        }
        interaction_types::convert(
            topology.atom_types.all().len(),
            (nonbonded, &topology.parameters[nonbonded]),
            molecules,
            topology.intermolecular.as_ref(),
            topology.combination_rule,
            topology.repulsion_power,
            topology.fudge_qq,
            &mut self.mtop,
            self.w,
        )?;
        self.mtop.ffparams.cmap_grids = maps;
        for kind in &mut self.mtop.moltype {
            virtual_sites::set_particle_type(kind)?;
        }

        check_shells(&self.mtop, &mut self.output, self.w);
        check_topology(&self.mtop, &self.ir, self.settings.verbose, self.log, self.w)?;
        let factor = self.ir.mass_repartition_factor;
        if factor > 1.0 {
            let free_energy = self.ir.efep != NO_FREE_ENERGY;
            repartition(&mut self.mtop, free_energy, factor, self.log, self.w)?;
        } else if factor < 1.0 {
            self.w.error("The mass repartitioning factor should be >= 1");
        }
        if is_dynamics(self.ir.e_i) && self.ir.e_i != integrator::BD {
            check_time_step(&self.mtop, self.ir.delta_t, self.w)?;
        }
        check_decoupled_modes(&self.mtop, &self.ir, self.w)?;
        if is_minimization(self.ir.e_i) && self.ir.nsteps == 0 {
            self.w.note(
                "Zero-step energy minimization will alter the coordinates before calculating the \
                 energy. If you just want the energy of a single point, try zero-step MD (with \
                 unconstrained_start = yes). To do multiple single-point energy evaluations of \
                 different configurations of the same topology, use mdrun -rerun.",
            );
        }
        self.w.check(usize::MAX)
    }

    fn check_constraints(&mut self, molecules: &[Molecule]) {
        let count = count_constraints(&self.mtop, molecules, self.w);
        if count == 0 || self.ir.e_constr_alg != SHAKE {
            return;
        }
        if matches!(self.ir.e_i, integrator::CG | integrator::LBFGS) {
            let integrator = INTEGRATORS[self.ir.e_i as usize];
            self.w.error(format!("Can not do {integrator} with Shake, use Lincs"));
        }
        if self.ir.periodic_mols {
            self.w.error("Can not do periodic molecules with Shake, use Lincs");
        }
    }

    /// Reads the reference positions, if there are restraints.
    fn restrain_positions(&mut self, molecules: &[Molecule]) -> GmxResult<()> {
        use InteractionFunction::{FlatBottomedPositionRestraints, PositionRestraints};
        let count = [PositionRestraints, FlatBottomedPositionRestraints]
            .map(|f| count_interactions(&self.mtop, molecules, f));
        if count == [0, 0] {
            return Ok(());
        }
        if matches!(self.ir.epc, barostat::PARRINELLO_RAHMAN | barostat::MTTK) {
            self.w.note(format!(
                "You are combining position restraints with {} pressure coupling, which can lead to \
                 instabilities. If you really want to combine position restraints with pressure \
                 coupling, we suggest to use {} pressure coupling instead.",
                BAROSTATS[self.ir.epc as usize],
                BAROSTATS[barostat::C_RESCALE as usize]
            ));
        }
        let file_a = &self.files.restraints;
        let file_b = self.files.restraints_b.as_ref().unwrap_or(file_a);
        for (file, option, state) in [(file_a, "-r", ""), (file_b, "-rb", "B-state ")] {
            if !file.exists() {
                return Err(GmxError::InvalidInput(format!(
                    "Cannot find {state}position restraint file {} (option {option}).\nFrom \
                     GROMACS-2018, you need to specify the position restraint coordinate files \
                     explicitly to avoid mistakes, although you can still use the same file as you \
                     specify for the -c option.",
                    file.display()
                )));
            }
        }
        if self.settings.verbose {
            let and =
                if file_a == file_b { String::new() } else { format!(" and {}", file_b.display()) };
            let file = file_a.display();
            self.log.push(format!("Reading position restraint coords from {file}{and}"));
        }
        let how = (self.ir.refcoord_scaling, self.ir.pbc_type);
        for (file, state_b) in [(file_a, false), (file_b, true)] {
            let structure = structure::read(file)?;
            let mtop = &mut self.mtop;
            reference_positions::set(mtop, molecules, state_b, file, &structure, how, self.w)?;
        }
        Ok(())
    }

    /// The content of a file of the library, which the current directory can also have
    /// (`openLibraryFile`).
    fn library_file(&self, name: &str) -> GmxResult<Vec<u8>> {
        let here = std::iter::once(PathBuf::from(name));
        let found =
            here.chain(self.files.library.iter().map(|d| d.join(name))).find(|p| p.exists());
        let missing = || GmxError::FileIo(format!("Library file {name} not found"));
        structure::read_file(&found.ok_or_else(missing)?)
    }

    /// Assigns the atoms to groups, and counts their degrees of freedom.
    fn group(
        &mut self,
        run: &RunParameters,
        topology: &mut Topology,
        generate: bool,
    ) -> GmxResult<()> {
        let groups = match &self.files.index {
            Some(file) => index::read(&structure::read_file(file)?)?,
            None => {
                let types = ResidueTypes::parse(&self.library_file("residuetypes.dat")?)?;
                index::default_groups(&all_atoms(&self.mtop)?, &types)?
            }
        };
        let symbols = &mut topology.symbols;
        self.w.set_position(&self.files.parameters, None);
        let (mtop, ir) = (&mut self.mtop, &mut self.ir);
        assign_groups(&run.groups, &groups, mtop, symbols, ir, self.log, self.w)?;
        if let Some(v) = &mut self.state.v {
            velocities::clear_special(mtop, ir, generate, v);
        }
        let degrees = count_degrees_of_freedom(mtop, ir)?;
        if self.settings.verbose {
            let kind = gmx_topology::mtop::AtomGroupType::TemperatureCoupling as usize;
            for (group, n) in mtop.groups.groups[kind].iter().zip(&ir.opts.nrdf) {
                let name =
                    usize::try_from(*group).ok().and_then(|g| mtop.groups.group_names.get(g));
                self.log.push(format!(
                    "Number of degrees of freedom in T-Coupling group {} is {}",
                    name.map_or("", String::as_str),
                    fmt_f(f64::from(*n), 0, 2)
                ));
            }
            self.log.push(format!(
                "Number of degrees of freedom of the system is {}",
                fmt_f(degrees, 0, 2)
            ));
        }
        if has_mesh(ir) {
            let x = self.state.x.as_deref().unwrap_or_default();
            check_exclusions(mtop, ir, x, &self.state.box_, self.log, self.w)?;
        }
        Ok(())
    }

    /// Chooses the cut-off of the pair list.
    fn buffer(&mut self, run: &RunParameters, generate: bool) -> GmxResult<()> {
        let ir = &mut self.ir;
        let is_verlet = ir.cutoff_scheme == 0 && ir.verletbuf_tol > 0.0;
        if !(is_verlet && is_dynamics(ir.e_i) && bounded_dimensions(ir) == 3) {
            return Ok(());
        }
        let keeps_energy = is_molecular_dynamics(ir.e_i) && ir.etc == thermostat::NO;
        let temperature = if keeps_energy {
            let v = self.state.v.as_deref().unwrap_or_default();
            let temperature = if generate {
                run.options.temperature
            } else {
                velocities::temperature(&self.mtop, ir, v)
            };
            if temperature > 0.0 {
                self.w.note(format!(
                    "NVE simulation: will use the initial temperature of {} K for determining the \
                     Verlet buffer size",
                    fmt_f(f64::from(temperature), 0, 3)
                ));
            } else {
                self.w.note(
                    "NVE simulation with an initial temperature of zero: will use a Verlet buffer \
                     of 10%. Check your energy drift!",
                );
            }
            temperature
        } else {
            self.reference_temperature()
        };
        let ir = &mut self.ir;
        if keeps_energy && temperature == 0.0 {
            ir.rlist = (f64::from(ir.rlist) * (1.0 + f64::from(BUFFER_FROM_REST))) as f32;
            ir.verletbuf_tol = -1.0;
            return Ok(());
        }
        if keeps_energy && ir.nstlist > 1 && ir.nsteps > 0 {
            const TOLERANCE: f32 = 0.01;
            let time = ir.nsteps as f64 * ir.delta_t;
            // Two degrees of freedom for each atom, with constraints.
            let drift = (2.0 * BOLTZ * f64::from(temperature) / time) as f32;
            let limit = 1.1 * f64::from(TOLERANCE) * f64::from(drift);
            if f64::from(ir.verletbuf_tol) > limit {
                self.w.note(format!(
                    "You are using a Verlet buffer tolerance of {} kJ/mol/ps for an NVE simulation \
                     of length {} ps, which can give a final drift of {}%. For conserving energy to \
                     1% when using constraints, you might need to set verlet-buffer-tolerance to {}.",
                    general(f64::from(ir.verletbuf_tol)),
                    general(time),
                    (ir.verletbuf_tol / drift * 100.0).round_ties_even() as i32,
                    format_exp(f64::from(TOLERANCE * drift), 1)
                ));
            }
        }
        self.set_buffer(temperature)
    }

    /// `get_max_reference_temp`
    fn reference_temperature(&mut self) -> f32 {
        let mut highest = 0.0;
        let mut any_uncoupled = false;
        for (t, tau) in self.ir.opts.ref_t.iter().zip(&self.ir.opts.tau_t) {
            if *tau < 0.0 {
                any_uncoupled = true;
            } else {
                highest = largest(highest, *t);
            }
        }
        if any_uncoupled {
            self.w.warning(format!(
                "Some temperature coupling groups do not use temperature coupling. We will assume \
                 their temperature is not more than {} K. If their temperature is higher, the \
                 energy error and the Verlet buffer might be underestimated.",
                fmt_f(f64::from(highest), 0, 3)
            ));
        }
        highest
    }

    /// `set_verlet_buffer`
    fn set_buffer(&mut self, temperature: f32) -> GmxResult<()> {
        let ir = &mut self.ir;
        self.log.push(format!(
            "Determining Verlet buffer for a tolerance of {} kJ/mol/ps at {} K",
            general(f64::from(ir.verletbuf_tol)),
            general(f64::from(temperature))
        ));
        let x = self.state.x.as_deref().unwrap_or_default();
        let b = &self.state.box_;
        let cutoff = largest(ir.rcoulomb, ir.rvdw);
        let density = effective_atom_density(x, b, cutoff)?;
        let of_sizes = |i, j| {
            let lifetime = ir.nstlist - 1;
            let sizes = ClusterSizes { i, j };
            pair_list_cutoff(&self.mtop, density, ir, ir.nstlist, lifetime, temperature, sizes)
        };
        let (single, clusters) = (of_sizes(1, 1)?, of_sizes(4, 4)?);
        ir.rlist = clusters;
        let nonlinear = count_nonlinear_vsites(&self.mtop);
        if nonlinear > 0 {
            self.w.note(format!(
                "There are {nonlinear} non-linear virtual site constructions. Their contribution \
                 to the energy error is approximated. In most cases this does not affect the error \
                 significantly."
            ));
        }
        let sizes = |list: f32| {
            let buffer = fmt_f(f64::from(list - cutoff), 0, 3);
            [fmt_f(f64::from(list), 0, 3), buffer]
        };
        let [list, buffer] = sizes(single);
        self.log.push(format!(
            "Calculated rlist for 1x1 atom pair-list as {list} nm, buffer size {buffer} nm"
        ));
        let [list, buffer] = sizes(clusters);
        self.log.push(format!(
            "Set rlist, assuming 4x4 atom pair-list, to {list} nm, buffer size {buffer} nm"
        ));
        self.log.push(
            "Note that mdrun will redetermine rlist based on the actual pair-list setup".into(),
        );
        let most = max_cutoff2(periodicity(ir.pbc_type), b);
        if clusters * clusters >= most {
            return Err(GmxError::InvalidInput(format!(
                "The pair-list cut-off ({} nm) is longer than half the shortest box vector or \
                 longer than the smallest box diagonal element ({} nm). Increase the box size or \
                 decrease nstlist or increase verlet-buffer-tolerance.",
                general(f64::from(clusters)),
                general(f64::from(most.sqrt()))
            )));
        }
        Ok(())
    }

    /// Completes positions and velocities, after the last checks of the groups.
    fn finish_state(
        &mut self,
        run: &RunParameters,
        topology: &Topology,
        generate: bool,
    ) -> GmxResult<()> {
        use InteractionFunction::{FlatBottomedPositionRestraints, PositionRestraints};
        const CENTER_OF_MASS: i32 = 2;
        balance_accelerations(&self.mtop, &mut self.ir, self.log);
        if let (true, Some(v)) = (run.options.deform_init_flow, &mut self.state.v) {
            let x = self.state.x.as_deref().unwrap_or_default();
            velocities::add_flow(&self.ir.deform, &self.state.box_, x, v);
        }
        let count =
            [PositionRestraints, FlatBottomedPositionRestraints].map(|f| self.mtop.ftype_count(f));
        if count != [0, 0] && self.ir.refcoord_scaling == CENTER_OF_MASS {
            let mut centers = |state_b| {
                let (pbc_type, b) = (self.ir.pbc_type, &self.state.box_);
                let mtop = &mut self.mtop;
                reference_positions::subtract_centers(mtop, state_b, pbc_type, b, self.log)
            };
            let (a, b) = (centers(false)?, centers(true)?);
            self.ir.posres_com = a;
            self.ir.posres_com_b = b;
        }
        check_groups(&self.files.parameters, &self.ir, &self.mtop, self.log, self.w)?;
        self.mtop.symtab = topology.symbols.names().to_vec();
        if let Some(file) = &self.files.trajectory {
            self.go_on(file, generate)?;
        }
        if let Some(v) = &mut self.state.v {
            velocities::clear_special(&self.mtop, &self.ir, false, v);
        }
        if self.ir.pbc_type == pbc::XY && self.ir.nwall != 2 {
            self.state.box_[2] = [0.0; 3];
        }
        Ok(())
    }

    /// Takes the state from the end of another run (`cont_status`).
    fn go_on(&mut self, file: &Path, generate: bool) -> GmxResult<()> {
        let read_velocities = has_velocities(self.ir.e_i) && !generate;
        self.log.push(format!(
            "Reading Coordinates{} and Box size from old trajectory",
            if read_velocities { ", Velocities" } else { "" }
        ));
        self.log.push(if self.settings.time == -1.0 {
            "Will read whole trajectory".into()
        } else {
            format!("Will read till time {}", general(f64::from(self.settings.time)))
        });
        if generate {
            self.log.push("Velocities generated: ignoring velocities in input trajectory".into());
        }
        let start = structure::read_start(file, read_velocities, self.settings.time, self.log)?;
        if i32::try_from(start.x.len()).ok() != Some(self.mtop.natoms) {
            return Err(GmxError::InvalidInput(
                "Number of atoms in Topology is not the same as in Trajectory".into(),
            ));
        }
        if read_velocities {
            let at_rest: Vec<RVec> = vec![[0.0; 3]; start.x.len()];
            self.state.v = Some(start.v.unwrap_or(at_rest));
        }
        self.state.x = Some(start.x);
        if let Some(b) = start.box_ {
            self.state.box_ = b;
        }
        self.keep_box_shape()?;
        self.log.push(format!("Starting time for run is {} ps", general(self.ir.init_t)));
        let coupled = self.ir.epc != barostat::NO || self.ir.etc == thermostat::NOSE_HOOVER;
        if let (true, Some(energies)) = (coupled, &self.files.energies) {
            let groups = &self.mtop.groups;
            if let Some(v) = structure::box_velocities(energies, start.time, groups, &self.ir)? {
                self.state.boxv = v;
            }
            let options = pressure_options(&self.ir)?;
            preserve_box_shape(&options, &self.state.box_rel, &mut self.state.boxv);
        }
        Ok(())
    }

    /// Chooses the Fourier grid.
    fn choose_mesh(&mut self) -> GmxResult<()> {
        let ir = &mut self.ir;
        if has_mesh(ir) {
            let grid = [ir.nkx, ir.nky, ir.nkz];
            if grid.iter().all(|n| *n > 0) {
                ir.fourier_spacing = 0.0;
            } else if grid.iter().all(|n| *n != 0) {
                self.w.set_position(&self.files.parameters, None);
                self.w.error(
                    "Some of the Fourier grid sizes are set, but all of them need to be set.",
                );
            }
            let least = minimal_grid(ir.pme_order)?;
            let mut grid = grid;
            let b = ewald_box(ir, &self.state.box_);
            choose_grid(&b, ir.fourier_spacing, least, &mut grid, self.log)?;
            [ir.nkx, ir.nky, ir.nkz] = grid;
            if grid.iter().any(|n| *n < least) {
                self.w.error(
                    "The PME grid size should be >= 2*(pme-order - 1); either manually increase \
                     the grid size or decrease pme-order",
                );
            }
        }
        Ok(())
    }

    /// The reference values for pulling at the λ of the start.
    fn set_pulling(&mut self, run: &RunParameters) -> GmxResult<()> {
        let free_energy = self.ir.efep != NO_FREE_ENERGY;
        let lambdas = free_energy.then(|| initial_lambdas(&self.ir.fepvals)).transpose()?;
        let of_masses = lambdas.unwrap_or_default()[LambdaComponent::Mass as usize];
        let x = self.state.x.as_deref().unwrap_or_default();
        let start = (x, &self.state.box_);
        let atoms = &run.groups.pull.reference_atoms;
        let (ir, mtop) = (&mut self.ir, &self.mtop);
        pulling::set_references(ir, atoms, mtop, start, of_masses, self.log, self.w)
    }

    /// Estimates the work of the mesh and the size of the output.
    fn estimate(&mut self) -> GmxResult<()> {
        const OUTPUT_LIMIT: f64 = 20000.0;
        let ir = &mut self.ir;
        if is_pme(ir.coulombtype) {
            let units = self.settings.vector_units;
            let load = grid_load(&self.mtop, ir, &self.output, &self.state.box_, units);
            self.log.push(format!(
                "Estimate for the relative computational load of the PME mesh part: {}",
                fmt_f(f64::from(load), 0, 2)
            ));
            let perturbed = ir.efep != NO_FREE_ENERGY;
            if f64::from(load) > if perturbed { 2.0 / 3.0 } else { 0.5 } {
                self.w.note(
                    "The optimal PME mesh load for parallel simulations is below 0.5\nand for \
                     highly parallel simulations between 0.25 and 0.33,\nfor higher performance, \
                     increase the cut-off and the PME grid spacing.\n",
                );
                if perturbed {
                    self.w.note(
                        "For free energy simulations, the optimal load limit increases from 0.5 \
                         to 0.667\n",
                    );
                }
            }
        }
        let size = output_size(&self.mtop, ir, &self.output);
        let text = format!("This run will generate roughly {} Mb of data", fmt_f(size, 0, 0));
        if size > OUTPUT_LIMIT {
            self.w.set_position(&self.files.parameters, None);
            self.w.note(text);
        } else {
            self.log.push(text);
        }
        if ir.comm_mode != com_mode::NONE {
            let period = global_communication_period(ir, self.output.nstcalcenergy)?;
            if i64::from(ir.nstcomm) % period != 0 {
                self.w.note(format!(
                    "COM removal frequency is set to ({}).\nOther settings require a global \
                     communication frequency of {period}.\nNote that this will require additional \
                     global communication steps,\nwhich will reduce performance when using multiple \
                     ranks.\nConsider setting nstcomm to a multiple of {period}.",
                    ir.nstcomm
                ));
            }
        }
        Ok(())
    }

    /// Puts everything together.
    fn finish(self) -> GmxResult<Prepared> {
        self.w.check(self.settings.max_warnings)?;
        let Self { ir, mtop, state, .. } = self;
        let interactive_group =
            if ir.imd { Some(interactive_group(&ir, &mtop, &state)?) } else { None };
        let (mut fep_state, mut lambda) = (0, 0.0);
        if ir.efep != NO_FREE_ENERGY {
            let f = &ir.fepvals;
            fep_state = f.init_fep_state;
            lambda = f.init_lambda_without_states;
            if lambda < 0.0 || lambda.is_nan() {
                let of_state = usize::try_from(fep_state).ok();
                let of_state = of_state.and_then(|s| f.all_lambda[FEP].get(s)).copied();
                lambda = of_state
                    .ok_or_else(|| GmxError::Internal("no λ for the initial state".into()))?;
            }
        }
        let header = TpxHeader {
            version_string: String::new(),
            has_inputrec: true,
            has_topology: true,
            has_x: state.x.is_some(),
            has_v: state.v.is_some(),
            has_f: false,
            has_box: true,
            natoms: mtop.natoms,
            ngtc: ir.opts.ngtc,
            fep_state,
            lambda: lambda as f32,
            file_version: 0,
            file_generation: 0,
            file_tag: String::new(),
            is_double: false,
            body_size: 0,
        };
        let input = Tpr {
            header,
            state,
            pbc_type: ir.pbc_type,
            periodic_mols: ir.periodic_mols,
            mtop: Some(mtop),
            ir: Some(ir),
            unread_bytes: 0,
        };
        Ok(Prepared { input, interactive_group })
    }
}

fn too_many_atoms() -> GmxError {
    GmxError::Range("The system has too many atoms".into())
}

/// The structure of the atoms for interactive simulation (`write_IMDgroup_to_file`).
fn interactive_group(ir: &InputRec, mtop: &Mtop, state: &TprState) -> GmxResult<String> {
    let residues = mtop.residue_of_atoms();
    let names: Vec<&str> = mtop.atoms().map(|a| a.name).collect();
    let x = state.x.as_deref().unwrap_or_default();
    let mut out = (Vec::new(), Vec::new(), Vec::new());
    for a in &ir.imd_atoms {
        let i = usize::try_from(*a).ok().filter(|a| *a < names.len().min(x.len()));
        let i = i.ok_or_else(|| {
            GmxError::InvalidInput("The IMD group has an atom that does not exist".into())
        })?;
        let (resnr, resname) = residues[i];
        out.0.push(GroAtom { resnr, resname: resname.to_owned(), name: names[i].to_owned() });
        out.1.push(x[i]);
        if let Some(v) = state.v.as_ref().and_then(|v| v.get(i)) {
            out.2.push(*v);
        }
    }
    let mut text = String::new();
    let v = state.v.is_some().then_some(&out.2[..]);
    gro::write_conf(&mut text, "IMDgroup", &out.0, &out.1, v, &state.box_)?;
    Ok(text)
}
