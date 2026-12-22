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
// Ported from: src/gromacs/gmxpreprocess/readir.cpp @ ee69e670
//! The run parameters in an `.mdp` file: reading them all, with their defaults, into the
//! input record that the run input file has (`get_ir`).
//!
//! Whether the parameters go together is checked later, and so are the groups of atoms, whose
//! names are kept as [`GroupNames`]. `setupMtsLevels` comes from
//! `mdtypes/multipletimestepping.cpp`.
//!
//! # Differences from GROMACS
//! * AWH and enforced rotation are not implemented: turning one of them on is an error.
//! * After a λ value that is not a number (an error), GROMACS reads beyond the end of the
//!   list; here the values that are missing are 0.
//! * A negative number of types of ions to swap ends GROMACS with an allocation that fails, or
//!   lets it write outside its list; a very large one keeps it busy for hours. More than
//!   [`MAX_ION_TYPES`] or fewer than 0 are an error here.
//! * More than two walls end GROMACS with an assertion; here they are an error.

use std::path::Path;

use gmx_core::{GmxError, GmxResult};
use gmx_integrate::pull::PullType;
use gmx_io::kvt::KvtValue;
use gmx_io::tpr::modules::{SwapGroup, SwapParams};
use gmx_io::tpr::{ExpandedVals, FepVals, InputRec, MtsLevel, NUM_FEP_COMPONENTS, SimTempVals};

use crate::bonds_to_constraints::BondConstraints;
use crate::mdp::{FromWord, Mdp, general, words};
use crate::mdp_modules::{modules_text, read_modules};
use crate::molecule::{Coupled, Coupling};
use crate::pulling::{self, PullNames};
use crate::scan::Scan;
use crate::warnings::Warnings;

/// The largest number of types of ions for swapping.
pub const MAX_ION_TYPES: i32 = 1000;

pub(crate) const INTEGRATORS: [&str; 13] = [
    "md",
    "steep",
    "cg",
    "bd",
    "sd2 - removed",
    "nm",
    "l-bfgs",
    "tpi",
    "tpic",
    "sd",
    "md-vv",
    "md-vv-avek",
    "mimic",
];
const COM_MODES: [&str; 4] = ["Linear", "Angular", "None", "Linear-acceleration-correction"];
const COM_MODE_NONE: i32 = 2;
pub(crate) const PBC_TYPES: [&str; 5] = ["xyz", "no", "xy", "screw", "unset"];
pub(crate) const COULOMB_TYPES: [&str; 18] = [
    "Cut-off",
    "Reaction-Field",
    "Generalized-Reaction-Field (unused)",
    "PME",
    "Ewald",
    "P3M-AD",
    "Poisson",
    "Switch",
    "Shift",
    "User",
    "Generalized-Born (unused)",
    "Reaction-Field-nec (unsupported)",
    "Encad-shift (unused)",
    "PME-User",
    "PME-Switch",
    "PME-User-Switch",
    "Reaction-Field-zero",
    "FMM",
];
pub(crate) const MODIFIERS: [&str; 6] = [
    "Potential-shift-Verlet",
    "Potential-shift",
    "None",
    "Potential-switch",
    "Exact-cutoff",
    "Force-switch",
];
pub(crate) const VDW_TYPES: [&str; 6] =
    ["Cut-off", "Switch", "Shift", "User", "Encad-shift (unused)", "PME"];
const DISPERSION_CORRECTIONS: [&str; 5] = ["No", "EnerPres", "Ener", "AllEnerPres", "AllEner"];
const ENSEMBLE_TEMPERATURES: [&str; 4] = ["not available", "constant", "variable", "auto"];
pub(crate) const THERMOSTATS: [&str; 7] =
    ["No", "Berendsen", "Nose-Hoover", "yes", "Andersen", "Andersen-massive", "V-rescale"];
pub(crate) const BAROSTATS: [&str; 6] =
    ["No", "Berendsen", "Parrinello-Rahman", "Isotropic", "MTTK", "C-rescale"];
pub(crate) const PRESSURE_TYPES: [&str; 4] =
    ["Isotropic", "Semiisotropic", "Anisotropic", "Surface-Tension"];
const ANISOTROPIC: i32 = 2;
const FREE_ENERGIES: [&str; 5] = ["no", "yes", "static", "slow-growth", "expanded"];
const SLOW_GROWTH: i32 = 3;
pub(crate) const EXPANDED: i32 = 4;
pub(crate) const LAMBDAS: [&str; NUM_FEP_COMPONENTS] = [
    "fep-lambdas",
    "mass-lambdas",
    "coul-lambdas",
    "vdw-lambdas",
    "bonded-lambdas",
    "restraint-lambdas",
    "temperature-lambdas",
];
pub(crate) const TEMPERATURE: usize = 6;
/// `expm1(1.0)` to the last bit, as the C++ compiler computes it; the function of glibc differs.
const EXPM1_1: f64 = 1.718_281_828_459_045_3;
const PRINT_ENERGIES: [&str; 4] = ["no", "total", "potential", "yes"];
const MTS_FORCE_GROUPS: [&str; 7] =
    ["longrange-nonbonded", "nonbonded", "pair", "dihedral", "angle", "pull", "awh"];
const OBSOLETE: [&str; 36] = [
    "title",
    "cpp",
    "domain-decomposition",
    "andersen-seed",
    "dihre",
    "dihre-fc",
    "dihre-tau",
    "nstdihreout",
    "nstcheckpoint",
    "optimize-fft",
    "adress_type",
    "adress_const_wf",
    "adress_ex_width",
    "adress_hy_width",
    "adress_ex_forcecap",
    "adress_interface_correction",
    "adress_site",
    "adress_reference_coords",
    "adress_tf_grp_names",
    "adress_cg_grp_names",
    "adress_do_hybridpairs",
    "rlistlong",
    "nstcalclr",
    "pull-print-com2",
    "gb-algorithm",
    "nstgbradii",
    "rgbradii",
    "gb-epsilon-solvent",
    "gb-saltconc",
    "gb-obc-alpha",
    "gb-obc-beta",
    "gb-obc-gamma",
    "gb-dielectric-offset",
    "sa-algorithm",
    "sa-surface-tension",
    "ns-type",
];
const RENAMED: [(&str, &str); 7] = [
    ("unconstrained-start", "continuation"),
    ("foreign-lambda", "fep-lambdas"),
    ("verlet-buffer-drift", "verlet-buffer-tolerance"),
    ("nstxtcout", "nstxout-compressed"),
    ("xtc-grps", "compressed-x-grps"),
    ("xtc-precision", "compressed-x-precision"),
    ("pull-print-com1", "pull-print-com"),
];

/// Parameters that matter only for the preparation (`t_gromppopts`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PreparationOptions {
    /// `define`, options for reading the topology.
    pub define: String,
    /// `include`, options for reading the topology.
    pub include: String,
    /// `constraints`
    pub constraints: BondConstraints,
    /// Whether velocities are generated.
    pub generate_velocities: bool,
    /// Their temperature.
    pub temperature: f32,
    /// The seed for them.
    pub seed: i32,
    /// Whether the seed is one that was made here.
    pub made_seed: bool,
    /// Whether harmonic bonds become Morse potentials.
    pub morse: bool,
    /// Whether orientation restraints are used.
    pub orientation_restraints: bool,
    /// Atom types of the walls.
    pub wall_atom_types: Vec<String>,
    /// The molecule type coupled with λ.
    pub coupling: Option<Coupling>,
    /// Whether the velocities follow the deformation of the box from the start.
    pub deform_init_flow: bool,
}

/// Parameters that name groups of atoms, or have a value for each group, as text
/// (`inputrec_strings`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[allow(missing_docs)] // the parameters of these names
pub struct GroupNames {
    pub comm_grps: String,
    pub tc_grps: String,
    pub tau_t: String,
    pub ref_t: String,
    pub qmmm_grps: String,
    pub annealing: String,
    pub annealing_npoints: String,
    pub annealing_time: String,
    pub annealing_temp: String,
    pub energygrp_table: String,
    pub energygrp_excl: String,
    pub imd_group: String,
    pub orire_fitgrp: String,
    pub acc_grps: String,
    pub accelerate: String,
    pub freezegrps: String,
    pub freezedim: String,
    pub user1_grps: String,
    pub user2_grps: String,
    pub energy_grps: String,
    pub compressed_x_grps: String,
    pub pull: PullNames,
}

/// What a parameter file says.
#[derive(Debug, Clone, Default)]
pub struct RunParameters {
    /// The parameters of the run.
    pub input: InputRec,
    /// The parameters of the preparation.
    pub options: PreparationOptions,
    /// The groups of atoms.
    pub groups: GroupNames,
    /// All parameters with their comments, as a parameter file without its header.
    pub text: String,
    /// Which parameters were ignored or renamed.
    pub log: Vec<String>,
}

/// Texts that are looked at after all has been read.
#[derive(Debug, Default)]
struct Texts {
    compressibility: String,
    ref_p: String,
    wall_atomtype: String,
    wall_density: String,
    couple_moltype: String,
    couple: [i32; 2],
    couple_intramolecular: bool,
    lambdas: [String; NUM_FEP_COMPONENTS],
    init_lambda_weights: String,
    init_lambda_counts: String,
    init_wl_histogram_counts: String,
    deform: String,
    mts_levels: i32,
    mts_level2_forces: String,
    mts_level2_factor: i32,
}

/// The parameters while they are read.
struct Reader<'a> {
    mdp: Mdp,
    w: &'a mut Warnings,
    ir: InputRec,
    options: PreparationOptions,
    groups: GroupNames,
    texts: Texts,
    simulated_tempering: SimTempVals,
    expanded: ExpandedVals,
}

/// `EI_DYNAMICS`
pub(crate) fn is_dynamics(integrator: i32) -> bool {
    matches!(integrator, 0 | 3 | 9 | 10 | 11 | 12)
}

/// Reads all parameters from the text of an `.mdp` file. The seed for velocities comes from
/// `random_seed` if the file does not have one.
///
/// # Errors
/// GROMACS stops at once, or there are errors when the parameters are to be written, or one
/// of the cases in the documentation of the module. Other errors are only messages in `w`.
pub fn read(
    text: &[u8],
    file: &Path,
    random_seed: impl FnOnce() -> u64,
    w: &mut Warnings,
) -> GmxResult<RunParameters> {
    let mut mdp = Mdp::read(text, file, w)?;
    for name in OBSOLETE {
        mdp.ignore(name);
    }
    for (old, new) in RENAMED {
        mdp.rename(old, new, w)?;
    }
    let mut r = Reader {
        mdp,
        w,
        ir: InputRec::default(),
        options: PreparationOptions::default(),
        groups: GroupNames::default(),
        texts: Texts::default(),
        simulated_tempering: SimTempVals::default(),
        expanded: ExpandedVals::default(),
    };
    r.preprocessing_and_run_control();
    r.minimization_and_output();
    r.neighbor_searching();
    r.electrostatics_and_vdw();
    r.weak_coupling();
    r.annealing_and_velocities(random_seed);
    r.bonds_and_walls();
    r.pulling_and_rotation()?;
    r.restraints();
    r.free_energy();
    r.non_equilibrium_and_tempering();
    r.ir.params = read_modules(&mut r.mdp, r.w)?;
    let list = |name| match r.ir.params.get_path(&["output-control", name]) {
        Some(KvtValue::String(names)) => names.clone(),
        _ => String::new(),
    };
    r.groups.energy_grps = list("energy-groups");
    r.groups.compressed_x_grps = list("compressed-x-groups");
    r.swapping()?;
    r.user_defined();
    let text = r.mdp.text(r.w)? + &modules_text(&r.ir.params);

    r.pressure();
    r.process_free_energy()?;
    r.process_walls()?;
    if r.options.orientation_restraints && words(&r.groups.orire_fitgrp).len() != 1 {
        r.w.error("ERROR: Need one orientation restraint fit group\n");
    }
    r.deformation();
    r.check_swapping();
    r.multiple_time_steps();
    Ok(RunParameters {
        input: r.ir,
        options: r.options,
        groups: r.groups,
        text,
        log: r.mdp.log().to_vec(),
    })
}

impl Reader<'_> {
    fn choice(&mut self, name: &str, names: &[&str]) -> i32 {
        self.mdp.choice(name, names, 0, self.w)
    }

    fn yes(&mut self, name: &str) -> bool {
        self.mdp.yes(name, self.w)
    }

    fn int(&mut self, name: &str, default: i32) -> i32 {
        self.mdp.int(name, default, self.w)
    }

    fn real(&mut self, name: &str, default: f64) -> f32 {
        self.mdp.real(name, default, self.w)
    }

    fn float(&mut self, name: &str, default: f64) -> f64 {
        self.mdp.float(name, default, self.w)
    }

    fn text(&mut self, name: &str) -> String {
        self.mdp.text_value(name, "")
    }

    fn comments(&mut self, lines: &[&str]) {
        lines.iter().for_each(|line| self.mdp.comment(line));
    }

    fn preprocessing_and_run_control(&mut self) {
        self.mdp.section("VARIOUS PREPROCESSING OPTIONS");
        self.comments(&[
            "Preprocessor information: use cpp syntax.",
            "e.g.: -I/home/joe/doe -I/home/mary/roe",
        ]);
        self.options.include = self.text("include");
        self.comments(&[
            "e.g.: -DPOSRES -DFLEXIBLE (note these variable names are case sensitive)",
        ]);
        self.options.define = self.text("define");

        self.mdp.section("RUN CONTROL PARAMETERS");
        self.ir.e_i = self.choice("integrator", &INTEGRATORS);
        self.comments(&["Start time and timestep in ps"]);
        self.ir.init_t = self.float("tinit", 0.0);
        self.ir.delta_t = self.float("dt", 0.001);
        self.ir.nsteps = self.mdp.int64("nsteps", 0, self.w);
        self.comments(&["For exact run continuation or redoing part of a run"]);
        self.ir.init_step = self.mdp.int64("init-step", 0, self.w);
        self.comments(&[
            "Part index is updated automatically on checkpointing (keeps files separate)",
        ]);
        self.ir.simulation_part = self.int("simulation-part", 1);
        self.comments(&["Multiple time-stepping"]);
        self.ir.use_mts = self.yes("mts");
        if self.ir.use_mts {
            self.texts.mts_levels = self.int("mts-levels", 2);
            self.texts.mts_level2_forces =
                self.mdp.text_value("mts-level2-forces", "longrange-nonbonded");
            self.texts.mts_level2_factor = self.int("mts-level2-factor", 2);
            // The parameters may stay in the file when there is no dynamics.
            self.ir.use_mts = is_dynamics(self.ir.e_i);
        }
        self.comments(&["factor by which to increase the mass of the lightest atoms"]);
        self.ir.mass_repartition_factor = self.real("mass-repartition-factor", 1.0);
        self.comments(&["mode for center of mass motion removal"]);
        self.ir.comm_mode = self.choice("comm-mode", &COM_MODES);
        self.comments(&["number of steps for center of mass motion removal"]);
        self.ir.nstcomm = self.int("nstcomm", 100);
        self.comments(&["group(s) for center of mass motion removal"]);
        self.groups.comm_grps = self.text("comm-grps");
    }

    fn minimization_and_output(&mut self) {
        self.mdp.section("LANGEVIN DYNAMICS OPTIONS");
        self.comments(&["Friction coefficient (amu/ps) and random seed"]);
        self.ir.bd_fric = self.real("bd-fric", 0.0);
        self.ir.ld_seed = self.mdp.int64("ld-seed", -1, self.w);

        self.mdp.section("ENERGY MINIMIZATION OPTIONS");
        self.comments(&["Force tolerance and initial step-size"]);
        self.ir.em_tol = self.real("emtol", 10.0);
        self.ir.em_stepsize = self.real("emstep", 0.01);
        self.comments(&["Max number of iterations in relax-shells"]);
        self.ir.niter = self.int("niter", 20);
        self.comments(&["Step size (ps^2) for minimization of flexible constraints"]);
        self.ir.fc_stepsize = self.real("fcstep", 0.0);
        self.comments(&["Frequency of steepest descents steps when doing CG"]);
        self.ir.nstcgsteep = self.int("nstcgsteep", 1000);
        self.ir.nbfgscorr = self.int("nbfgscorr", 10);

        self.mdp.section("TEST PARTICLE INSERTION OPTIONS");
        self.ir.rtpi = self.real("rtpi", 0.05);

        // The module for output control reads these; here they only get their places.
        self.mdp.section("OUTPUT CONTROL OPTIONS");
        self.comments(&["Output frequency for coords (x), velocities (v) and forces (f)"]);
        self.mdp.place("nstxout", "0");
        self.mdp.place("nstvout", "0");
        self.mdp.place("nstfout", "0");
        self.comments(&["Output frequency for energies to log file and energy file"]);
        self.mdp.place("nstlog", "1000");
        self.mdp.place("nstcalcenergy", "100");
        self.mdp.place("nstenergy", "1000");
        self.comments(&["Output frequency and precision for .xtc file"]);
        self.mdp.place("nstxout-compressed", "0");
        self.mdp.place("compressed-x-precision", &general(1000.0));
        self.comments(&[
            "This selects the subset of atoms for the compressed",
            "trajectory file. You can select multiple groups. By",
            "default, all atoms will be written.",
        ]);
        self.mdp.place("compressed-x-grps", "");
        self.comments(&["Selection of energy groups"]);
        self.mdp.place("energygrps", "");
    }

    fn neighbor_searching(&mut self) {
        self.mdp.section("NEIGHBORSEARCHING PARAMETERS");
        self.comments(&["cut-off scheme (Verlet: particle based cut-offs)"]);
        self.ir.cutoff_scheme = self.choice("cutoff-scheme", &["Verlet", "Group"]);
        self.comments(&["nblist update frequency"]);
        self.ir.nstlist = self.int("nstlist", 10);
        self.comments(&["Periodic boundary conditions: xyz, no, xy"]);
        self.ir.pbc_type = self.choice("pbc", &PBC_TYPES);
        self.ir.periodic_mols = self.yes("periodic-molecules");
        self.comments(&[
            "Allowed energy drift due to the Verlet buffer in kJ/mol/ps per atom,",
            "a value of -1 means: use rlist",
        ]);
        self.ir.verletbuf_tol = self.real("verlet-buffer-tolerance", 0.005);
        self.comments(&[
            "Allowed error in the average pressure due to the Verlet buffer for LJ interactions",
        ]);
        self.ir.verlet_buffer_pressure_tolerance =
            self.real("verlet-buffer-pressure-tolerance", 0.5);
        self.comments(&["nblist cut-off"]);
        self.ir.rlist = self.real("rlist", 1.0);
        self.comments(&["long-range cut-off for switched potentials"]);
    }

    fn electrostatics_and_vdw(&mut self) {
        self.mdp.section("OPTIONS FOR ELECTROSTATICS AND VDW");
        self.comments(&["Method for doing electrostatics"]);
        self.ir.coulombtype = self.choice("coulombtype", &COULOMB_TYPES);
        self.ir.coulomb_modifier = self.choice("coulomb-modifier", &MODIFIERS);
        self.comments(&["cut-off lengths"]);
        self.ir.rcoulomb_switch = self.real("rcoulomb-switch", 0.0);
        self.ir.rcoulomb = self.real("rcoulomb", 1.0);
        self.comments(&["Relative dielectric constant for the medium and the reaction field"]);
        self.ir.epsilon_r = self.real("epsilon-r", 1.0);
        self.ir.epsilon_rf = self.real("epsilon-rf", 0.0);
        self.comments(&["Method for doing Van der Waals"]);
        self.ir.vdwtype = self.choice("vdw-type", &VDW_TYPES);
        self.ir.vdw_modifier = self.choice("vdw-modifier", &MODIFIERS);
        // This comment moves here from where it was above.
        self.comments(&["cut-off lengths"]);
        self.ir.rvdw_switch = self.real("rvdw-switch", 0.0);
        self.ir.rvdw = self.real("rvdw", 1.0);
        self.comments(&["Apply long range dispersion corrections for Energy and Pressure"]);
        self.ir.e_disp_corr = self.choice("DispCorr", &DISPERSION_CORRECTIONS);
        self.comments(&["Extension of the potential lookup tables beyond the cut-off"]);
        self.ir.tabext = self.real("table-extension", 1.0);
        self.comments(&["Separate tables between energy group pairs"]);
        self.groups.energygrp_table = self.text("energygrp-table");
        self.comments(&["Spacing for the PME/PPPM FFT grid"]);
        self.ir.fourier_spacing = self.real("fourierspacing", 0.12);
        self.comments(&["FFT grid size, when a value is 0 fourierspacing will be used"]);
        self.ir.nkx = self.int("fourier-nx", 0);
        self.ir.nky = self.int("fourier-ny", 0);
        self.ir.nkz = self.int("fourier-nz", 0);
        self.comments(&["EWALD/PME/PPPM parameters"]);
        self.ir.pme_order = self.int("pme-order", 4);
        self.ir.ewald_rtol = self.real("ewald-rtol", 0.00001);
        self.ir.ewald_rtol_lj = self.real("ewald-rtol-lj", 0.001);
        self.ir.ljpme_combination_rule =
            self.choice("lj-pme-comb-rule", &["Geometric", "Lorentz-Berthelot"]);
        self.ir.ewald_geometry = self.choice("ewald-geometry", &["3d", "3dc"]);
        self.ir.epsilon_surface = self.real("epsilon-surface", 0.0);
        // Only "no" is accepted, so that old files are refused.
        self.ir.implicit_solvent = self.choice("implicit-solvent", &["no"]) != 0;
    }

    fn weak_coupling(&mut self) {
        self.mdp.section("OPTIONS FOR WEAK COUPLING ALGORITHMS");
        self.ir.ensemble_temperature_setting =
            self.mdp.choice("ensemble-temperature-setting", &ENSEMBLE_TEMPERATURES, 3, self.w);
        self.ir.ensemble_temperature = self.real("ensemble-temperature", -1.0);
        self.comments(&["Temperature coupling"]);
        self.ir.etc = self.choice("tcoupl", &THERMOSTATS);
        self.ir.nsttcouple = self.int("nsttcouple", -1);
        self.ir.opts.nhchainlength = self.int("nh-chain-length", 10);
        self.ir.print_nh_chains = self.yes("print-nose-hoover-chain-variables");
        self.comments(&["Groups to couple separately"]);
        self.groups.tc_grps = self.text("tc-grps");
        self.comments(&["Time constant (ps) and reference temperature (K)"]);
        self.groups.tau_t = self.text("tau-t");
        self.groups.ref_t = self.text("ref-t");
        self.comments(&["pressure coupling"]);
        self.ir.epc = self.choice("pcoupl", &BAROSTATS);
        self.ir.epct = self.choice("pcoupltype", &PRESSURE_TYPES);
        self.ir.nstpcouple = self.int("nstpcouple", -1);
        self.comments(&["Time constant (ps), compressibility (1/bar) and reference P (bar)"]);
        self.ir.tau_p = self.real("tau-p", 5.0);
        self.texts.compressibility = self.text("compressibility");
        self.texts.ref_p = self.text("ref-p");
        self.comments(&["Scaling of reference coordinates, No, All or COM"]);
        self.ir.refcoord_scaling = self.choice("refcoord-scaling", &["No", "All", "COM"]);

        self.mdp.section("OPTIONS FOR QMMM calculations");
        self.ir.qmmm = self.yes("QMMM");
        self.comments(&["Groups treated with MiMiC"]);
        self.groups.qmmm_grps = self.text("QMMM-grps");
    }

    #[allow(clippy::cast_possible_truncation)] // as upstream
    fn annealing_and_velocities(&mut self, random_seed: impl FnOnce() -> u64) {
        self.mdp.section("SIMULATED ANNEALING");
        self.comments(&["Type of annealing for each temperature group (no/single/periodic)"]);
        self.groups.annealing = self.text("annealing");
        self.comments(&["Number of time points to use for specifying annealing in each group"]);
        self.groups.annealing_npoints = self.text("annealing-npoints");
        self.comments(&["List of times at the annealing points for each group"]);
        self.groups.annealing_time = self.text("annealing-time");
        self.comments(&["Temp. at each annealing point, for each group."]);
        self.groups.annealing_temp = self.text("annealing-temp");

        self.mdp.section("GENERATE VELOCITIES FOR STARTUP RUN");
        self.options.generate_velocities = self.yes("gen-vel");
        self.options.temperature = self.real("gen-temp", 300.0);
        self.options.seed = self.int("gen-seed", -1);
        if self.options.seed == -1 {
            self.options.seed = random_seed() as i32;
            self.options.made_seed = true;
            self.mdp.set("gen-seed", self.options.seed.to_string());
        }
    }

    fn bonds_and_walls(&mut self) {
        self.mdp.section("OPTIONS FOR BONDS");
        let names = ["none", "h-bonds", "all-bonds", "h-angles", "all-angles"];
        self.options.constraints = match self.choice("constraints", &names) {
            1 => BondConstraints::HBonds,
            2 => BondConstraints::AllBonds,
            3 => BondConstraints::HAngles,
            4 => BondConstraints::AllAngles,
            _ => BondConstraints::None,
        };
        self.comments(&["Type of constraint algorithm"]);
        self.ir.e_constr_alg = self.choice("constraint-algorithm", &["Lincs", "Shake"]);
        self.comments(&["Do not constrain the start configuration"]);
        self.ir.continuation = self.yes("continuation");
        self.comments(&["Use successive overrelaxation to reduce the number of shake iterations"]);
        self.ir.shake_sor = self.yes("Shake-SOR");
        self.comments(&["Relative tolerance of shake"]);
        self.ir.shake_tol = self.real("shake-tol", 0.0001);
        self.comments(&["Highest order in the expansion of the constraint coupling matrix"]);
        self.ir.n_proj_order = self.int("lincs-order", 4);
        self.comments(&[
            "Number of iterations in the final step of LINCS. 1 is fine for",
            "normal simulations, but use 2 to conserve energy in NVE runs.",
            "For energy minimization with constraints it should be 4 to 8.",
        ]);
        self.ir.n_lincs_iter = self.int("lincs-iter", 1);
        self.comments(&[
            "Lincs will write a warning to the stderr if in one step a bond",
            "rotates over more degrees than",
        ]);
        self.ir.lincs_warn_angle = self.real("lincs-warnangle", 30.0);
        self.comments(&["Convert harmonic bonds to morse potentials"]);
        self.options.morse = self.yes("morse");

        self.mdp.section("ENERGY GROUP EXCLUSIONS");
        self.comments(&[
            "Pairs of energy groups for which all non-bonded interactions are excluded",
        ]);
        self.groups.energygrp_excl = self.text("energygrp-excl");

        self.mdp.section("WALLS");
        self.comments(&[
            "Number of walls, type, atom types, densities and box-z scale factor for Ewald",
        ]);
        self.ir.nwall = self.int("nwall", 0);
        self.ir.wall_type = self.choice("wall-type", &["9-3", "10-4", "table", "12-6"]);
        self.ir.wall_r_linpot = self.real("wall-r-linpot", -1.0);
        self.texts.wall_atomtype = self.text("wall-atomtype");
        self.texts.wall_density = self.text("wall-density");
        self.ir.wall_ewald_zfac = self.real("wall-ewald-zfac", 3.0);
    }

    fn pulling_and_rotation(&mut self) -> GmxResult<()> {
        let missing = |what: &str| Err(GmxError::NotImplemented(format!("{what} is not ported")));
        self.mdp.section("COM PULLING");
        self.ir.pull = self.yes("pull");
        if self.ir.pull {
            let (params, names) = pulling::read(&mut self.mdp, self.w)?;
            let constraint = PullType::Constraint as i32;
            if self.ir.use_mts && params.coord.iter().any(|c| c.e_type == constraint) {
                self.w.error(
                    "Constraint COM pulling is not supported in combination with multiple time \
                     stepping",
                );
            }
            self.ir.pull_params = Some(params);
            self.groups.pull = names;
        }
        self.mdp.section("AWH biasing");
        self.ir.do_awh = self.yes("awh");
        if self.ir.do_awh {
            return missing("AWH biasing");
        }
        self.mdp.section("ENFORCED ROTATION");
        self.comments(&["Enforced rotation: No or Yes"]);
        self.ir.rot = self.yes("rotation");
        if self.ir.rot {
            return missing("enforced rotation");
        }
        Ok(())
    }

    fn restraints(&mut self) {
        self.mdp.section("Group to display and/or manipulate in interactive MD session");
        self.groups.imd_group = self.text("IMD-group");
        self.ir.imd = !self.groups.imd_group.is_empty();

        self.mdp.section("NMR refinement stuff");
        self.comments(&["Distance restraints type: No, Simple or Ensemble"]);
        self.ir.e_disre = self.choice("disre", &["No", "Simple", "Ensemble"]);
        self.comments(&[
            "Force weighting of pairs in one distance restraint: Conservative or Equal",
        ]);
        self.ir.e_disre_weighting = self.choice("disre-weighting", &["Conservative", "Equal"]);
        self.comments(&["Use sqrt of the time averaged times the instantaneous violation"]);
        self.ir.disre_mixed = self.yes("disre-mixed");
        self.ir.dr_fc = self.real("disre-fc", 1000.0);
        self.ir.dr_tau = self.real("disre-tau", 0.0);
        self.comments(&["Output frequency for pair distances to energy file"]);
        self.ir.nstdisreout = self.int("nstdisreout", 100);
        self.comments(&["Orientation restraints: No or Yes"]);
        self.options.orientation_restraints = self.yes("orire");
        self.comments(&["Orientation restraints force constant and tau for time averaging"]);
        self.ir.orires_fc = self.real("orire-fc", 0.0);
        self.ir.orires_tau = self.real("orire-tau", 0.0);
        self.groups.orire_fitgrp = self.text("orire-fitgrp");
        self.comments(&["Output frequency for trace(SD) and S to energy file"]);
        self.ir.nstorireout = self.int("nstorireout", 100);
    }

    fn free_energy(&mut self) {
        self.mdp.section("Free energy variables");
        self.ir.efep = self.choice("free-energy", &FREE_ENERGIES);
        self.texts.couple_moltype = self.text("couple-moltype");
        for (i, name) in ["couple-lambda0", "couple-lambda1"].into_iter().enumerate() {
            self.texts.couple[i] = self.choice(name, &["vdw-q", "vdw", "q", "none"]);
        }
        self.texts.couple_intramolecular = self.yes("couple-intramol");
        let mut fep = FepVals {
            // A negative value stands for one that is not given.
            init_lambda_without_states: self.float("init-lambda", -1.0),
            init_fep_state: self.int("init-lambda-state", -1),
            delta_lambda: self.float("delta-lambda", 0.0),
            nstdhdl: self.int("nstdhdl", 50),
            ..FepVals::default()
        };
        for (i, name) in LAMBDAS.into_iter().enumerate() {
            self.texts.lambdas[i] = self.text(name);
        }
        fep.lambda_neighbors = self.int("calc-lambda-neighbors", 1);
        self.texts.init_lambda_weights = self.text("init-lambda-weights");
        self.texts.init_lambda_counts = self.text("init-lambda-counts");
        self.texts.init_wl_histogram_counts = self.text("init-wl-histogram-counts");
        fep.dhdl_print_energy = self.choice("dhdl-print-energy", &PRINT_ENERGIES);
        fep.softcore_function = self.choice("sc-function", &["beutler", "gapsys"]);
        fep.sc_alpha = self.real("sc-alpha", 0.0);
        fep.sc_power = self.int("sc-power", 1);
        fep.sc_r_power = self.real("sc-r-power", 6.0);
        fep.sc_sigma = self.real("sc-sigma", 0.3);
        fep.sc_coul = self.yes("sc-coul");
        fep.sc_gapsys_scale_linpoint_lj = self.real("sc-gapsys-scale-linpoint-lj", 0.85);
        fep.sc_gapsys_scale_linpoint_q = self.real("sc-gapsys-scale-linpoint-q", 0.3);
        fep.sc_gapsys_sigma_lj = self.real("sc-gapsys-sigma-lj", 0.3);
        self.int("dh_hist_size", 0);
        self.float("dh_hist_spacing", 0.1);
        fep.separate_dhdl_file = self.choice("separate-dhdl-file", &["yes", "no"]);
        fep.dhdl_derivatives = self.choice("dhdl-derivatives", &["yes", "no"]);
        // Upstream reads these twice, which counts an error twice and decides their place.
        fep.dh_hist_size = self.int("dh_hist_size", 0);
        fep.dh_hist_spacing = self.float("dh_hist_spacing", 0.1);
        self.ir.fepvals = fep;
    }

    fn non_equilibrium_and_tempering(&mut self) {
        self.mdp.section("Non-equilibrium MD stuff");
        self.groups.acc_grps = self.text("acc-grps");
        self.groups.accelerate = self.text("accelerate");
        self.groups.freezegrps = self.text("freezegrps");
        self.groups.freezedim = self.text("freezedim");
        self.ir.cos_accel = self.real("cos-acceleration", 0.0);
        self.texts.deform = self.text("deform");
        self.options.deform_init_flow = self.yes("deform-init-flow");

        self.mdp.section("simulated tempering variables");
        self.ir.sim_temp = self.yes("simulated-tempering");
        self.simulated_tempering.scale =
            self.choice("simulated-tempering-scaling", &["geometric", "exponential", "linear"]);
        self.simulated_tempering.low = self.real("sim-temp-low", 300.0);
        self.simulated_tempering.high = self.real("sim-temp-high", 300.0);

        if self.ir.efep == EXPANDED || self.ir.sim_temp {
            self.expanded_ensemble();
        }
    }

    /// `read_expandedparams`
    fn expanded_ensemble(&mut self) {
        self.mdp.section("expanded ensemble variables");
        let mut e =
            ExpandedVals { nstexpanded: self.int("nstexpanded", -1), ..ExpandedVals::default() };
        e.elamstats = self.choice(
            "lmc-stats",
            &[
                "no",
                "metropolis-transition",
                "barker-transition",
                "minvar",
                "wang-landau",
                "weighted-wang-landau",
            ],
        );
        e.elmcmove =
            self.choice("lmc-move", &["no", "metropolis", "barker", "gibbs", "metropolized-gibbs"]);
        e.elmceq = self.choice(
            "lmc-weights-equil",
            &[
                "no",
                "yes",
                "wl-delta",
                "number-all-lambda",
                "number-steps",
                "number-samples",
                "count-ratio",
            ],
        );
        e.equil_n_at_lam = self.int("weight-equil-number-all-lambda", -1);
        e.equil_samples = self.int("weight-equil-number-samples", -1);
        e.equil_steps = self.int("weight-equil-number-steps", -1);
        e.equil_wl_delta = self.real("weight-equil-wl-delta", -1.0);
        e.equil_ratio = self.real("weight-equil-count-ratio", -1.0);
        self.mdp.section("Seed for Monte Carlo in lambda space");
        e.lmc_seed = self.int("lmc-seed", -1);
        e.mc_temp = self.real("mc-temperature", -1.0);
        e.lmc_repeats = self.int("lmc-repeats", 1);
        e.gibbsdeltalam = self.int("lmc-gibbsdelta", -1);
        e.lmc_forced_nstart = self.int("lmc-forced-nstart", 0);
        e.symmetrized_t_matrix = self.yes("symmetrized-transition-matrix");
        e.nst_tij = self.int("nst-transition-matrix", -1);
        e.minvarmin = self.int("mininum-var-min", 100);
        e.c_range = self.int("weight-c-range", 0);
        e.wl_scale = self.real("wl-scale", 0.8);
        e.wl_ratio = self.real("wl-ratio", 0.8);
        e.init_wl_delta = self.real("init-wl-delta", 1.0);
        e.wl_oneovert = self.yes("wl-oneovert");
        self.expanded = e;
    }

    fn swapping(&mut self) -> GmxResult<()> {
        self.mdp.section("Ion/water position swapping for computational electrophysiology setups");
        self.comments(&["Swap positions along direction: no, X, Y, Z"]);
        self.ir.e_swap_coords = self.choice("swapcoords", &["no", "X", "Y", "Z"]);
        if self.ir.e_swap_coords == 0 {
            return Ok(());
        }
        self.comments(&["Swap attempt frequency"]);
        let nstswap = self.int("swap-frequency", 1);
        self.comments(&["Number of ion types to be controlled"]);
        let ion_types = self.int("iontypes", 1);
        if ion_types < 1 {
            self.w.error("You need to provide at least one ion type for position exchanges.");
        }
        if !(0..=MAX_ION_TYPES).contains(&ion_types) {
            return Err(self.w.end(format!("{ion_types} types of ions cannot be exchanged")));
        }
        let mut swap = SwapParams { nstswap, ..SwapParams::default() };
        self.comments(&["Two index groups that contain the compartment-partitioning atoms"]);
        for name in ["split-group0", "split-group1"] {
            let molname = self.text(name);
            swap.groups.push(SwapGroup { molname, ..SwapGroup::default() });
        }
        self.comments(&[
            "Use center of mass of split groups (yes/no), otherwise center of geometry is used",
        ]);
        swap.massw_split = [self.yes("massw-split0"), self.yes("massw-split1")];
        self.comments(&["Name of solvent molecules"]);
        let molname = self.text("solvent-group");
        swap.groups.push(SwapGroup { molname, ..SwapGroup::default() });
        self.comments(&[
            "Split cylinder: radius, upper and lower extension (nm) (this will define the \
             channels)",
            "Note that the split cylinder settings do not have an influence on the swapping \
             protocol,",
            "however, if correctly defined, the permeation events are recorded per channel",
        ]);
        swap.cyl0r = self.real("cyl0-r", 2.0);
        swap.cyl0u = self.real("cyl0-up", 1.0);
        swap.cyl0l = self.real("cyl0-down", 1.0);
        swap.cyl1r = self.real("cyl1-r", 2.0);
        swap.cyl1u = self.real("cyl1-up", 1.0);
        swap.cyl1l = self.real("cyl1-down", 1.0);
        self.comments(&[
            "Average the number of ions per compartment over these many swap attempt steps",
        ]);
        swap.n_average = self.int("coupl-steps", 10);
        self.comments(&[
            "Names of the ion types that can be exchanged with solvent molecules,",
            "and the requested number of ions of this type in compartments A and B",
            "-1 means fix the numbers as found in step 0",
        ]);
        for i in 0..ion_types {
            swap.groups.push(SwapGroup {
                molname: self.text(&format!("iontype{i}-name")),
                nmol_req: [
                    self.int(&format!("iontype{i}-in-A"), -1),
                    self.int(&format!("iontype{i}-in-B"), -1),
                ],
                ..SwapGroup::default()
            });
        }
        self.comments(&[
            "By default (i.e. bulk offset = 0.0), ion/water exchanges happen between layers",
            "at maximum distance (= bulk concentration) to the split group layers. However,",
            "an offset b (-1.0 < b < +1.0) can be specified to offset the bulk layer from the \
             middle at 0.0",
            "towards one of the compartment-partitioning layers (at +/- 1.0).",
        ]);
        swap.bulk_offset = [self.real("bulk-offsetA", 0.0), self.real("bulk-offsetB", 0.0)];
        if !swap.bulk_offset.iter().all(|v| *v > -1.0 && *v < 1.0) {
            self.w.error("Bulk layer offsets must be > -1.0 and < 1.0 !");
        }
        self.comments(&[
            "Start to swap ions if threshold difference to requested count is reached",
        ]);
        swap.threshold = self.real("threshold", 1.0);
        self.ir.swap_params = Some(swap);
        Ok(())
    }

    fn user_defined(&mut self) {
        // Only "no" is accepted, so that old files are refused.
        self.ir.adress = self.choice("adress", &["no"]) != 0;
        self.mdp.section("User defined thingies");
        self.groups.user1_grps = self.text("user1-grps");
        self.groups.user2_grps = self.text("user2-grps");
        for i in 0..4 {
            self.ir.userint[i] = self.int(&format!("userint{}", i + 1), 0);
        }
        for i in 0..4 {
            self.ir.userreal[i] = self.real(&format!("userreal{}", i + 1), 0.0);
        }
    }

    /// The six numbers of a compressibility or a pressure.
    fn six_values(&mut self, text: &str) -> [f64; 6] {
        let mut v = [0.0; 6];
        if self.ir.epc == 0 {
            return v;
        }
        let expected = match self.ir.epct {
            0 => 1,
            ANISOTROPIC => 6,
            _ => 2,
        };
        let mut scan = Scan::new(text.as_bytes());
        scan.floats(&mut v[..expected]);
        if usize::try_from(scan.result()) != Ok(expected) {
            self.w.error(format!(
                "Pressure coupling incorrect number of values (I need exactly {expected})"
            ));
        }
        match expected {
            1 => (v[1], v[2]) = (v[0], v[0]),
            2 => (v[1], v[2]) = (v[0], v[1]),
            _ => {}
        }
        v
    }

    #[allow(clippy::cast_possible_truncation)] // to single precision, as upstream
    fn pressure(&mut self) {
        let compressibility = std::mem::take(&mut self.texts.compressibility);
        let reference = std::mem::take(&mut self.texts.ref_p);
        let anisotropic = self.ir.epct == ANISOTROPIC;
        let matrix = |v: [f64; 6]| {
            let v = v.map(|v| v as f32);
            let [xy, xz, yz] = if anisotropic { [v[3], v[4], v[5]] } else { [0.0; 3] };
            [[v[0], xy, xz], [xy, v[1], yz], [xz, yz, v[2]]]
        };
        self.ir.compress = matrix(self.six_values(&compressibility));
        self.ir.ref_p = matrix(self.six_values(&reference));
        let p = &self.ir.ref_p;
        if anisotropic && p[0][1] != 0.0 && p[0][2] != 0.0 && p[1][2] != 0.0 {
            self.w.warning(
                "All off-diagonal reference pressures are non-zero. Are you sure you want to \
                 apply a threefold shear stress?\n",
            );
        }
        if self.ir.comm_mode == COM_MODE_NONE {
            self.ir.nstcomm = 0;
        }
    }

    fn process_free_energy(&mut self) -> GmxResult<()> {
        let couple = self.texts.couple;
        let coupled = |state| match state {
            1 => Coupled::Vdw,
            2 => Coupled::Q,
            3 => Coupled::None,
            _ => Coupled::VdwQ,
        };
        if !self.texts.couple_moltype.is_empty() {
            if self.ir.efep == 0 {
                self.w.note(
                    "Free energy is turned off, so we will not decouple the molecule listed in \
                     your input.",
                );
            } else {
                self.options.coupling = Some(Coupling {
                    molecule: self.texts.couple_moltype.clone(),
                    state_a: coupled(couple[0]),
                    state_b: coupled(couple[1]),
                    intramolecular: self.texts.couple_intramolecular,
                });
                if couple[0] == couple[1] {
                    self.w.warning("The lambda=0 and lambda=1 states for coupling are identical");
                }
                let stochastic = INTEGRATORS[usize::try_from(self.ir.e_i).unwrap_or(0)];
                if !matches!(stochastic, "sd" | "bd") && couple.contains(&3) {
                    self.w.note(
                        "For proper sampling of the (nearly) decoupled state, stochastic \
                         dynamics should be used",
                    );
                }
            }
        }
        if self.ir.efep != 0 && self.ir.fepvals.delta_lambda != 0.0 {
            self.ir.efep = SLOW_GROWTH;
        }
        if self.ir.fepvals.dhdl_print_energy == 3 {
            self.ir.fepvals.dhdl_print_energy = 1;
            self.w.note("Old option for dhdl-print-energy given: changing \"yes\" to \"total\"\n");
        }
        if self.ir.sim_temp && self.ir.fepvals.dhdl_print_energy == 0 {
            // The analysis needs the total energy when the temperature changes.
            self.ir.fepvals.dhdl_print_energy = 1;
        }
        if self.ir.efep == 0 && !self.ir.sim_temp {
            return Ok(());
        }
        self.ir.expanded = self.ir.efep == EXPANDED || self.ir.sim_temp;
        self.lambdas()?;
        if self.ir.sim_temp {
            self.tempering_temperatures();
        }
        if self.ir.expanded {
            self.ir.expandedvals = Some(std::mem::take(&mut self.expanded));
        }
        // This looks only at the automatic coupling, not at a topology with two states.
        let fep = &self.ir.fepvals;
        if self.ir.efep != 0
            && fep.n_lambda == 0
            && fep.sc_alpha != 0.0
            && couple.iter().all(|c| matches!(c, 0 | 1))
        {
            self.w.warning(
                "You are using soft-core interactions while the Van der Waals interactions are \
                 not decoupled (note that the sc-coul option is only active when using lambda \
                 states). Although this will not lead to errors, you will need much more \
                 sampling than without soft-core interactions. Consider using sc-alpha=0.",
            );
        }
        Ok(())
    }

    /// `parse_n_real`: the numbers in a text, and how many words it has. Words that are not
    /// numbers are errors.
    fn numbers(&mut self, text: &str) -> (Vec<f32>, usize) {
        let words = words(text);
        let mut values = Vec::with_capacity(words.len());
        for word in &words {
            match f32::from_word(word) {
                Ok(v) => values.push(v),
                Err(_) => self.w.error(format!(
                    "Invalid value {word} in string in mdp file. Expected a real number."
                )),
            }
        }
        (values, words.len())
    }

    /// Values for each λ state, by default 0.
    fn state_values(&mut self, text: &str, what: &str, n_lambda: usize) -> GmxResult<Vec<f32>> {
        let (mut values, count) = self.numbers(text);
        if count != 0 && count != n_lambda {
            return Err(self.w.end(format!(
                "Number of {what} ({count}) is not equal to number of lambda values ({n_lambda})"
            )));
        }
        values.resize(n_lambda, 0.0);
        Ok(values)
    }

    /// `do_fep_params`
    #[allow(clippy::cast_precision_loss)]
    fn lambdas(&mut self) -> GmxResult<()> {
        let texts = std::mem::take(&mut self.texts);
        let mut given = Vec::with_capacity(NUM_FEP_COMPONENTS);
        for text in &texts.lambdas {
            given.push(self.numbers(text));
        }
        let n_lambda = given.iter().map(|(_, n)| *n).find(|n| *n > 0).unwrap_or(0);
        let fep = &mut self.ir.fepvals;
        for (i, (_, n)) in given.iter().enumerate() {
            if *n != 0 && *n != n_lambda {
                return Err(self.w.end(format!(
                    "Number of lambdas ({n}) for FEP type {} not equal to number of other types \
                     ({n_lambda})",
                    LAMBDAS[i]
                )));
            }
            // There is no derivative with respect to the temperature.
            fep.separate_dvdl[i] = *n != 0 && i != TEMPERATURE;
        }
        fep.n_lambda =
            i32::try_from(n_lambda).map_err(|_| self.w.end("There are too many lambda values"))?;
        if fep.init_lambda_without_states > 0.0 && n_lambda == 0 {
            fep.separate_dvdl[0] = true;
        }
        for (all, (values, n)) in fep.all_lambda.iter_mut().zip(&given) {
            *all = values.iter().map(|v| f64::from(*v)).collect();
            if *n > 0 {
                all.resize(n_lambda, 0.0);
            }
        }
        if given[0].1 == 0 {
            let value = if fep.init_lambda_without_states >= 0.0 {
                fep.init_lambda_without_states
            } else {
                0.0
            };
            fep.all_lambda[0] = vec![value; n_lambda];
        }
        // The components that are not given follow the first.
        for i in 1..NUM_FEP_COMPONENTS {
            if given[i].1 == 0 {
                fep.all_lambda[i] = fep.all_lambda[0].clone();
            }
        }
        // With only one component the Coulomb interactions become soft as well.
        if given[1..].iter().all(|(_, n)| *n == 0) && fep.sc_alpha > 0.0 {
            fep.sc_coul = true;
        }

        let weights = self.state_values(&texts.init_lambda_weights, "weights", n_lambda)?;
        let counts =
            self.state_values(&texts.init_lambda_counts, "counts at each lambda state", n_lambda)?;
        for (i, count) in counts.iter().enumerate() {
            let rounded = f64::from(count.round() as i64 as f32);
            let count = f64::from(*count);
            // `gmx_within_tol`, false for NaN
            let within = (rounded - count).abs()
                <= f64::from(f32::EPSILON) * 0.5 * (rounded.abs() + count.abs());
            if !within {
                return Err(self.w.end(format!(
                    "init-lambda-counts entry ({i}) is not an integer, instead is ({})",
                    general(count)
                )));
            }
        }
        let histogram = self.state_values(
            &texts.init_wl_histogram_counts,
            "counts in Wang-Landau equilibration histogram",
            n_lambda,
        )?;
        self.expanded.init_lambda_weights = weights;
        self.expanded.init_lambda_counts = counts;
        self.expanded.init_wl_histogram_counts = histogram;
        if self.expanded.nstexpanded < 0 && self.ir.efep != 0 {
            self.expanded.nstexpanded = self.ir.fepvals.nstdhdl;
        }
        self.texts = texts;
        Ok(())
    }

    /// `getSimTemps`
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn tempering_temperatures(&mut self) {
        let mut values = std::mem::take(&mut self.simulated_tempering);
        let lambdas = &self.ir.fepvals.all_lambda[TEMPERATURE];
        let (low, high) = (values.low, values.high);
        let intervals = f64::from(self.ir.fepvals.n_lambda - 1);
        let temperature = |(i, lambda): (usize, &f64)| match values.scale {
            0 => low * (high / low).powf((i as f64 / intervals) as f32),
            1 => (f64::from(low) + f64::from(high - low) * (lambda.exp_m1() / EXPM1_1)) as f32,
            _ => (f64::from(low) + f64::from(high - low) * lambda) as f32,
        };
        values.temperatures = lambdas.iter().enumerate().map(temperature).collect();
        self.ir.simtempvals = Some(values);
    }

    /// `do_wall_params`
    fn process_walls(&mut self) -> GmxResult<()> {
        self.ir.wall_atomtype = [-1; 2];
        let Some(nwall) = usize::try_from(self.ir.nwall).ok().filter(|n| *n > 0) else {
            return Ok(());
        };
        let types: Vec<String> =
            words(&self.texts.wall_atomtype).into_iter().map(str::to_owned).collect();
        if types.len() != nwall {
            return Err(self.w.end(format!(
                "Expected {nwall} elements for wall_atomtype, found {}",
                types.len()
            )));
        }
        if nwall > 2 {
            return Err(self.w.end("Invalid number of walls"));
        }
        self.options.wall_atom_types = types;
        if self.ir.wall_type > 1 {
            return Ok(());
        }
        let density = std::mem::take(&mut self.texts.wall_density);
        let density = words(&density);
        if density.len() != nwall {
            return Err(self.w.end(format!(
                "Expected {nwall} elements for wall-density, found {}",
                density.len()
            )));
        }
        for (i, word) in density.into_iter().enumerate() {
            match f32::from_word(word) {
                Ok(v) => self.ir.wall_density[i] = v,
                Err(_) => self.w.error(
                    "Invalid value for mdp option wall-density. wall-density should only \
                     consist of real numbers separated by spaces.",
                ),
            }
        }
        for (i, v) in self.ir.wall_density[..nwall].iter().enumerate() {
            if *v <= 0.0 {
                return Err(self.w.end(format!("wall-density[{i}] = {v:.6}\n")));
            }
        }
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation)] // to single precision, as upstream
    fn deformation(&mut self) {
        let text = std::mem::take(&mut self.texts.deform);
        let mut v = [0.0; 7];
        let mut scan = Scan::new(text.as_bytes());
        scan.floats(&mut v);
        if !text.is_empty() && scan.result() != 6 {
            self.w.error(format!(
                "Cannot parse exactly 6 box deformation velocities from string '{text}'"
            ));
        }
        let v = v.map(|v| v as f32);
        self.ir.deform = [[v[0], 0.0, 0.0], [v[3], v[1], 0.0], [v[4], v[5], v[2]]];
        if self.ir.epc == 0 {
            return;
        }
        let (deform, compress) = (&self.ir.deform, &self.ir.compress);
        for i in 0..3 {
            for j in 0..=i {
                if deform[i][j] != 0.0 && compress[i][j] != 0.0 {
                    self.w.error("A box element has deform set and compressibility > 0");
                }
            }
        }
        for i in 0..3 {
            for j in 0..i {
                if deform[i][j] == 0.0 {
                    continue;
                }
                for _ in compress[j..].iter().filter(|row| row[j] != 0.0) {
                    self.w.warning(
                        "An off-diagonal box element has deform set while compressibility > 0 \
                         for the same component of another box vector, this might lead to \
                         spurious periodicity effects.",
                    );
                }
            }
        }
    }

    fn check_swapping(&mut self) {
        let Some(swap) = &self.ir.swap_params else {
            return;
        };
        if swap.nstswap < 1 {
            self.w.error("swap_frequency must be 1 or larger when ion swapping is requested");
        }
        if swap.n_average < 1 {
            self.w.error("coupl_steps must be 1 or larger.\n");
        }
        if swap.threshold < 1.0 {
            self.w.error("Ion count threshold must be at least 1.\n");
        }
    }

    /// `setupMtsLevels`
    fn multiple_time_steps(&mut self) {
        if !self.ir.use_mts {
            return;
        }
        if self.texts.mts_levels != 2 {
            self.w.error("Only mts-levels = 2 is supported");
            return;
        }
        let mut slow = 0;
        for given in words(&self.texts.mts_level2_forces) {
            match MTS_FORCE_GROUPS.iter().position(|name| given.eq_ignore_ascii_case(name)) {
                Some(n) => slow |= 1 << n,
                None => self.w.error(format!("Unknown MTS force group '{given}'")),
            }
        }
        let all = (1 << MTS_FORCE_GROUPS.len()) - 1;
        let step_factor = self.texts.mts_level2_factor;
        self.ir.mts_levels = vec![
            MtsLevel { force_groups: all & !slow, step_factor: 1 },
            MtsLevel { force_groups: slow, step_factor },
        ];
        if step_factor <= 1 {
            self.w.error("mts-factor should be larger than 1");
        }
    }
}
