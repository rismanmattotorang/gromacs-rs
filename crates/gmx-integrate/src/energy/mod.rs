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
// To help us fund GROMACS development, we humbly ask that you cite
// the research papers on the package. Check out https://www.gromacs.org.
//
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/mdlib/energyoutput.cpp, src/gromacs/mdlib/energydrifttracker.cpp @ ee69e670

//! Energies: what a step has, their averages, and the energy file, the log file and
//! `dhdl.xvg` (`EnergyOutput`).
//!
//! * [`data`]: the energies of a step, with their dependence on λ;
//! * [`bins`]: terms with running sums;
//! * [`delta_h`]: free-energy samples in the energy file;
//! * [`dhdl`]: the head of `dhdl.xvg`.
//!
//! Text for the log file and frames for the energy file are returned; writing them is left
//! to the caller.

pub mod bins;
pub mod data;
pub mod delta_h;
pub mod dhdl;

use bins::{EnergyBins, TableValue};
use data::{EnergyData, PairEnergy};
use delta_h::{DeltaHCollection, DeltaHSample, separate, written_lambdas};
use gmx_core::units::{AMU, NANO, PICO, PRESFAC, names};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::cpt::EnergyHistory;
use gmx_io::ctext::{fmt_f, format_exp, format_general, pad_left};
use gmx_io::edr::{Block, EdrFrame, EnergyName, SubBlock, block_id};
use gmx_io::kvt::KvtValue;
use gmx_io::tpr::InputRec;
use gmx_topology::ifunc::{
    self, ALL_INTERACTION_FUNCTIONS, InteractionFunction, NUM_INTERACTION_FUNCTIONS,
};
use gmx_topology::mtop::{AtomGroupType, Mtop};

use crate::{PressureCoupling, TemperatureCoupling};

fn bad(m: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(m.into())
}

/// An interval of `outputControl` in the parameters.
pub(crate) fn output_setting(ir: &InputRec, key: &str) -> GmxResult<i32> {
    match ir.params.get_path(&["output-control", key]) {
        Some(KvtValue::Int(n)) => Ok(*n),
        _ => Err(bad(format!("the run parameters lack {key}"))),
    }
}

/// `haveFepLambdaMoves`.
fn has_lambda_moves(ir: &InputRec, awh_has_lambda_dimension: bool) -> bool {
    (ir.expanded && ir.expandedvals.as_ref().is_some_and(|e| e.elmcmove > 0))
        || (ir.efep != 0 && ir.do_awh && awh_has_lambda_dimension)
}

/// The integrators, by number (`IntegrationAlgorithm`).
pub(crate) mod integrator {
    pub(crate) const MD: i32 = 0;
    pub(crate) const STEEP: i32 = 1;
    pub(crate) const CG: i32 = 2;
    pub(crate) const BD: i32 = 3;
    pub(crate) const LBFGS: i32 = 6;
    pub(crate) const TPI: i32 = 7;
    pub(crate) const TPIC: i32 = 8;
    pub(crate) const SD: i32 = 9;
    pub(crate) const VV: i32 = 10;
    pub(crate) const VV_AVEK: i32 = 11;
    const MIMIC: i32 = 12;

    pub(crate) fn is_velocity_verlet(i: i32) -> bool {
        matches!(i, VV | VV_AVEK)
    }
    /// `EI_ENERGY_MINIMIZATION`.
    pub(crate) fn is_energy_minimization(i: i32) -> bool {
        matches!(i, 1 | 2 | 6)
    }
    /// `EI_MD`.
    pub(crate) fn is_md(i: i32) -> bool {
        i == MD || is_velocity_verlet(i) || i == MIMIC
    }
    /// `EI_DYNAMICS`: also stochastic and Brownian dynamics.
    pub(crate) fn is_dynamics(i: i32) -> bool {
        is_md(i) || matches!(i, SD | BD)
    }
}

pub(crate) fn temperature_coupling(i: i32) -> GmxResult<TemperatureCoupling> {
    use TemperatureCoupling as T;
    [T::No, T::Berendsen, T::NoseHoover, T::Yes, T::Andersen, T::AndersenMassive, T::VRescale]
        .get(usize::try_from(i).unwrap_or(usize::MAX))
        .copied()
        .ok_or_else(|| bad(format!("temperature coupling of type {i}")))
}

pub(crate) fn pressure_coupling(i: i32) -> GmxResult<PressureCoupling> {
    use PressureCoupling as P;
    [P::No, P::Berendsen, P::ParrinelloRahman, P::Isotropic, P::Mttk, P::CRescale]
        .get(usize::try_from(i).unwrap_or(usize::MAX))
        .copied()
        .ok_or_else(|| bad(format!("pressure coupling of type {i}")))
}

/// `TRICLINIC`.
fn is_triclinic(m: &Matrix3) -> bool {
    m[1][0] != 0.0 || m[2][0] != 0.0 || m[2][1] != 0.0
}

/// Whether the reference temperature or pressure adds a term to the conserved energy
/// (`integratorHasConservedEnergyQuantity`).
#[must_use]
pub fn has_conserved_energy(ir: &InputRec) -> bool {
    const PARRINELLO_RAHMAN: i32 = PressureCoupling::ParrinelloRahman as i32;
    const MTTK: i32 = PressureCoupling::Mttk as i32;
    if !integrator::is_md(ir.e_i) || (ir.etc == 0 && ir.epc == 0) {
        return false;
    }
    let andersen = matches!(ir.etc, 4 | 5);
    // Shear stress with Parrinello-Rahman is not supported.
    let shear = matches!(ir.epc, PARRINELLO_RAHMAN | MTTK) && is_triclinic(&ir.ref_p);
    !andersen && !shear
}

/// What the parameters of [`EnergyOutput::new`] do not tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct EnergyOutputOptions {
    /// Energies of a given trajectory: no kinetic energy, temperature and pressure.
    pub rerun: bool,
    /// Several simulations share the state, so that the energy of one is not conserved.
    pub simulations_share_state: bool,
    /// There is a `dhdl.xvg`; else free-energy values go to the energy file, if at all.
    pub dhdl_file: bool,
    /// AWH biases λ.
    pub awh_has_lambda_dimension: bool,
    /// Pulling has a potential (`pull_have_potential`).
    pub pull_has_potential: bool,
    /// Density fitting is in use.
    pub density_fitting: bool,
    /// A quantum-mechanical region is in use.
    pub qmmm: bool,
    /// A neural network potential is in use.
    pub nn_potential: bool,
}

/// Values of the coupling and the integrator for [`EnergyOutput::add_step`]
/// (`gmx_ekindata_t`).
#[derive(Debug, Clone, Copy, Default)]
pub struct KineticOutput<'a> {
    /// Temperature of each group.
    pub temperatures: &'a [f32],
    /// Scaling factor of the velocities of each group, for Berendsen and v-rescale coupling.
    pub velocity_scaling: &'a [f32],
    /// Amplitudes of the acceleration and of the velocity of a cosine profile.
    pub cosine: Option<(f32, f32)>,
}

/// Values of extended ensembles for [`EnergyOutput::add_step`] (`PTCouplingArrays`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ExtendedOutput<'a> {
    /// Velocity of the box.
    pub box_velocity: Matrix3,
    /// Positions of the Nosé-Hoover chains, for each group one after the other.
    pub nose_hoover_xi: &'a [f64],
    /// Their velocities.
    pub nose_hoover_vxi: &'a [f64],
}

/// What a step has for [`EnergyOutput::add_step`].
#[derive(Debug, Clone, Copy)]
pub struct StepOutput<'a> {
    /// Time (ps).
    pub time: f64,
    /// Total mass.
    pub total_mass: f32,
    /// The energies.
    pub energies: &'a EnergyData,
    /// The box that belongs to the positions of the step.
    pub box_: &'a Matrix3,
    /// Extended ensembles.
    pub extended: ExtendedOutput<'a>,
    /// The current λ state.
    pub fep_state: i32,
    /// The virial.
    pub virial: &'a Matrix3,
    /// The pressure.
    pub pressure: &'a Matrix3,
    /// Temperatures; `None` without dynamics.
    pub kinetic: Option<KineticOutput<'a>>,
    /// Dipole moment of the system.
    pub dipole: RVec,
    /// Relative deviation of the constraints.
    pub constraint_rmsd: f32,
}

/// Restraints for [`EnergyOutput::frame`].
#[derive(Debug, Clone, Copy, Default)]
pub struct RestraintOutput<'a> {
    /// Distance restraints: the instantaneous distances (`rt`) and the time averages of
    /// r⁻³ (`rm3tav`).
    pub distances: Option<(&'a [f32], &'a [f32])>,
    /// Orientation restraints.
    pub orientations: Option<OrientationOutput<'a>>,
}

/// Orientation restraints for [`RestraintOutput`].
#[derive(Debug, Clone, Copy)]
pub struct OrientationOutput<'a> {
    /// Averages over time and the ensemble.
    pub averages: &'a [f32],
    /// Instantaneous values, if they are not the same.
    pub current: Option<&'a [f32]>,
    /// Eigenvalues and vectors of the order tensors.
    pub tensors: &'a [f32],
}

/// The order tensors of orientation restraints for the log file (`print_orires_log`), from
/// [`OrientationOutput::tensors`].
#[must_use]
pub fn log_order_tensors(tensors: &[f32]) -> String {
    let mut log = String::new();
    for (i, v) in tensors.chunks_exact(12).enumerate() {
        let order = format_general(f64::from(v[0]), 6, false);
        log += &format!("  Orientation experiment {}:\n    order parameter: {order}\n", i + 1);
        for (value, vector) in v.iter().zip(v[3..].chunks_exact(3)) {
            let value = if v[0] == 0.0 { *value } else { value / v[0] };
            let [e, x, y, z] =
                [value, vector[0], vector[1], vector[2]].map(|v| fmt_f(f64::from(v), 6, 3));
            log += &format!("    eig: {e}   {x} {y} {z}\n");
        }
        log.push('\n');
    }
    log
}

/// `EnergyDriftTracker`: first and last value of the conserved energy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyDrift {
    num_atoms: i32,
    first: Option<(f64, f64)>,
    last: (f64, f64),
}

impl EnergyDrift {
    /// For a system of `num_atoms`.
    #[must_use]
    pub const fn new(num_atoms: i32) -> Self {
        Self { num_atoms, first: None, last: (0.0, 0.0) }
    }

    /// Adds the energy at a time.
    pub fn add(&mut self, time: f64, energy: f64) {
        self.first.get_or_insert((time, energy));
        self.last = (time, energy);
    }

    /// Time between the first and the last value.
    #[must_use]
    pub fn interval(&self) -> f64 {
        self.last.0 - self.first.unwrap_or_default().0
    }

    /// The drift, kJ/mol/ps per atom.
    #[must_use]
    pub fn drift(&self) -> f64 {
        if self.interval() > 0.0 {
            let first = self.first.unwrap_or_default().1;
            (self.last.1 - first) / (self.interval() * f64::from(self.num_atoms))
        } else {
            0.0
        }
    }

    /// The text for the log file (`energyDriftString`).
    #[must_use]
    pub fn text(&self, part_name: &str) -> String {
        let g = |v| format_general(v, 6, false);
        let (from, to) = (g(self.first.unwrap_or_default().0), g(self.last.0));
        if self.interval() > 0.0 {
            format!(
                "Energy conservation over {part_name} of length {} ps, time {from} to {to} ps\n  \
                 Conserved energy drift: {} kJ/mol/ps per atom\n",
                g(self.interval()),
                format_exp(self.drift(), 2)
            )
        } else {
            format!(
                "Time interval for measuring conserved energy has length 0, time {from} to {to} ps\n"
            )
        }
    }
}

/// Where the terms of a dynamic box are.
#[derive(Debug, Clone, PartialEq)]
struct BoxTerms {
    lengths: usize,
    volume: usize,
    density: usize,
    /// pV and enthalpy.
    enthalpy: Option<(usize, usize)>,
}

/// Where the virial, the pressure and the surface tension are.
#[derive(Debug, Clone, PartialEq)]
struct PressureTerms {
    virial: usize,
    pressure: usize,
    surface_tension: usize,
}

/// What stands after the temperatures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CouplingTerms {
    None,
    /// Position and velocity of each member of the chains.
    NoseHoover {
        terms: usize,
        chain_length: usize,
    },
    /// Scaling factors.
    Scaling(usize),
}

/// Averages of the energies, and what goes to the energy file, the log file and
/// `dhdl.xvg` (`EnergyOutput`).
#[derive(Debug, Clone, PartialEq)]
pub struct EnergyOutput {
    bins: EnergyBins,
    delta_t: f64,
    is_used: [bool; NUM_INTERACTION_FUNCTIONS],
    /// Number of terms before the box: the energies and the deviation of the constraints.
    num_main: usize,
    constraint_rmsd: Option<usize>,
    /// Boxes have six lengths instead of three.
    triclinic: bool,
    box_terms: Option<BoxTerms>,
    reference_pressure: f32,
    pressure_terms: Option<PressureTerms>,
    box_velocity: Option<usize>,
    dipole: Option<usize>,
    /// Velocity and inverse viscosity.
    cosine: Option<(usize, usize)>,
    pair_energies: Vec<PairEnergy>,
    group_names: Vec<String>,
    /// For each pair of energy groups; empty for one group.
    pairs: Vec<usize>,
    num_temperature_groups: usize,
    temperatures: usize,
    coupling: CouplingTerms,
    has_pressure_coupling: bool,
    has_conserved_energy: bool,
    lambda_moves: bool,
    dhdl_file: bool,
    delta_h: Option<DeltaHCollection>,
    tempering: Vec<f32>,
    drift: Option<EnergyDrift>,
}

const BOX: [&str; 3] = ["Box-X", "Box-Y", "Box-Z"];
const BOX_TRICLINIC: [&str; 6] = ["Box-XX", "Box-YY", "Box-ZZ", "Box-YX", "Box-ZX", "Box-ZY"];
const BOX_VELOCITY: [&str; 6] =
    ["Box-Vel-XX", "Box-Vel-YY", "Box-Vel-ZZ", "Box-Vel-YX", "Box-Vel-ZX", "Box-Vel-ZY"];
const TENSOR: [&str; 9] = ["XX", "XY", "XZ", "YX", "YY", "YZ", "ZX", "ZY", "ZZ"];

/// The elements of a box in the order of the energy file.
fn box_elements(m: &Matrix3, triclinic: bool) -> Vec<f32> {
    let all = [m[0][0], m[1][1], m[2][2], m[1][0], m[2][0], m[2][1]];
    all[..if triclinic { 6 } else { 3 }].to_vec()
}

/// Which interaction functions have a term in the energy file.
fn used_terms(
    mtop: &Mtop,
    ir: &InputRec,
    options: &EnergyOutputOptions,
) -> [bool; NUM_INTERACTION_FUNCTIONS] {
    use InteractionFunction as F;
    let count = |f: F| mtop.ftype_count(f);
    let mut used =
        ALL_INTERACTION_FUNCTIONS.map(|f| count(f) > 0 && !f.is(ifunc::category::VIRTUAL_SITE));
    let mut set = |f: F, value: bool| used[f.index()] = value;

    let dispersion = ir.e_disp_corr != 0;
    if !options.rerun {
        let dynamics = integrator::is_dynamics(ir.e_i);
        set(F::KineticEnergy, dynamics);
        set(F::TotalEnergy, dynamics);
        set(F::Temperature, dynamics);
        set(F::ConservedEnergy, has_conserved_energy(ir));
        set(F::PressureDispersionCorrection, dispersion);
        set(F::Pressure, true);
    }
    let buckingham = is_buckingham(mtop);
    set(F::LennardJonesShortRange, !buckingham);
    set(F::BuckinghamShortRange, buckingham);
    let reaction_field = matches!(ir.coulombtype, 1 | 2 | 11 | 16);
    set(F::ReactionFieldExclusion, reaction_field && ir.cutoff_scheme == 1);
    // PME and its variants, Ewald, Poisson and FMM.
    let full = matches!(ir.coulombtype, 3 | 4 | 5 | 6 | 13 | 14 | 15 | 17);
    set(F::CoulombReciprocalSpace, full);
    set(F::LennardJonesReciprocalSpace, ir.vdwtype == 5);
    let pairs = has_pairs(mtop);
    set(F::LennardJones14, pairs);
    set(F::Coulomb14, pairs);
    set(F::LennardJonesCoulomb14Q, false);
    set(F::LennardJonesCoulombNonBondedPairs, false);

    let separate = |component: data::LambdaComponent| {
        ir.efep != 0 && ir.fepvals.separate_dvdl[component as usize]
    };
    set(F::DVCoulombdLambda, separate(data::LambdaComponent::Coulomb));
    set(F::DVvanderWaalsdLambda, separate(data::LambdaComponent::VanDerWaals));
    set(F::DVbondeddLambda, separate(data::LambdaComponent::Bonded));
    set(F::DVrestraintdLambda, separate(data::LambdaComponent::Restraint));
    set(F::DEkineticdLambda, separate(data::LambdaComponent::Mass));
    set(F::DVremainingdLambda, separate(data::LambdaComponent::Fep));

    set(F::Constraints, false);
    set(F::ConstraintsNoCoupling, false);
    set(F::Settle, false);
    set(F::CoulombShortRange, true);
    set(F::PotentialEnergy, true);
    set(F::DispersionCorrection, dispersion);
    set(F::DistanceRestraintViolations, count(F::DistanceRestraints) > 0);
    set(F::OrientationRestraintDeviations, count(F::OrientationRestraints) > 0);
    set(F::CenterOfMassPullingEnergy, (ir.pull && options.pull_has_potential) || ir.rot);
    set(F::DensityFitting, options.density_fitting);
    set(F::QuantumMechanicalRegionEnergy, options.qmmm);
    set(F::NeuralNetworkPotentialEnergy, options.nn_potential);
    used
}

fn is_buckingham(mtop: &Mtop) -> bool {
    mtop.ffparams.functype.first() == Some(&InteractionFunction::BuckinghamShortRange)
}

fn has_pairs(mtop: &Mtop) -> bool {
    mtop.ftype_count(InteractionFunction::LennardJones14) > 0
        || mtop.ftype_count(InteractionFunction::LennardJonesCoulomb14Q) > 0
}

impl EnergyOutput {
    /// Chooses the terms for a run.
    ///
    /// # Errors
    /// If topology and parameters contradict each other.
    pub fn new(mtop: &Mtop, ir: &InputRec, options: &EnergyOutputOptions) -> GmxResult<Self> {
        let group_names = |kind: AtomGroupType| -> GmxResult<Vec<String>> {
            let names = &mtop.groups.group_names;
            let groups = mtop.groups.groups[kind as usize].iter();
            groups
                .map(|&g| {
                    let name = usize::try_from(g).ok().and_then(|g| names.get(g));
                    name.cloned().ok_or_else(|| bad(format!("atom group {g} has no name")))
                })
                .collect()
        };
        let rerun = options.rerun;
        let is_used = used_terms(mtop, ir, options);
        let mut bins = EnergyBins::default();
        let main: Vec<_> = ALL_INTERACTION_FUNCTIONS
            .iter()
            .filter(|f| is_used[f.index()])
            .map(|f| f.info().long_name)
            .collect();
        bins.add_terms(&main, None);
        let has_lincs = !rerun
            && mtop.ftype_count(InteractionFunction::Constraints) > 0
            && ir.e_constr_alg == 0;
        let constraint_rmsd = has_lincs.then(|| bins.add_terms(&["Constr. rmsd"], Some("")));
        let num_main = bins.names().len();

        let epc = if rerun { PressureCoupling::No } else { pressure_coupling(ir.epc)? };
        let etc = if rerun { TemperatureCoupling::No } else { temperature_coupling(ir.etc)? };
        let triclinic = is_triclinic(&ir.compress) || is_triclinic(&ir.deform);
        let deforms = ir.deform.iter().enumerate().any(|(i, row)| {
            // The upper triangle does not count.
            row[..=i].iter().any(|&v| v != 0.0)
        });
        let dynamic_box = ir.epc != 0 || ir.e_i == integrator::TPI || deforms;
        let box_terms = dynamic_box.then(|| BoxTerms {
            lengths: if triclinic {
                bins.add_terms(&BOX_TRICLINIC, Some(names::LENGTH))
            } else {
                bins.add_terms(&BOX, Some(names::LENGTH))
            },
            volume: bins.add_terms(&["Volume"], Some(names::VOLUME)),
            density: bins.add_terms(&["Density"], Some("kg/m^3")),
            enthalpy: (!is_triclinic(&ir.ref_p) && !rerun).then(|| {
                let unit = Some(names::ENERGY);
                (bins.add_terms(&["pV"], unit), bins.add_terms(&["Enthalpy"], unit))
            }),
        });
        let pressure_terms = (!rerun).then(|| PressureTerms {
            virial: bins.add_terms(&TENSOR.map(|e| format!("Vir-{e}")), Some(names::ENERGY)),
            pressure: bins.add_terms(&TENSOR.map(|e| format!("Pres-{e}")), Some(names::PRESSURE)),
            surface_tension: bins.add_terms(&["#Surf*SurfTen"], Some("bar nm")),
        });
        let extended_box =
            matches!(epc, PressureCoupling::ParrinelloRahman | PressureCoupling::Mttk);
        let box_velocity = extended_box.then(|| {
            let n = if triclinic { 6 } else { 3 };
            bins.add_terms(&BOX_VELOCITY[..n], Some(names::VELOCITY))
        });
        // Ewald and PME with a surface or a slab correction.
        let needs_dipole = matches!(ir.coulombtype, 3 | 4 | 5 | 13 | 14 | 15)
            && (ir.ewald_geometry == 1 || ir.epsilon_surface != 0.0);
        let dipole =
            needs_dipole.then(|| bins.add_terms(&["Mu-X", "Mu-Y", "Mu-Z"], Some(names::DIPOLE)));
        let cosine = (ir.cos_accel != 0.0).then(|| {
            let velocity = bins.add_terms(&["2CosZ*Vel-X"], Some(names::VELOCITY));
            (velocity, bins.add_terms(&["1/Viscosity"], Some("m s/kg")))
        });

        let buckingham = is_buckingham(mtop);
        let pairs_14 = has_pairs(mtop);
        let pair_energies: Vec<_> = PairEnergy::ALL
            .into_iter()
            .filter(|e| match e {
                PairEnergy::CoulombShortRange => true,
                PairEnergy::LennardJonesShortRange => !buckingham,
                PairEnergy::BuckinghamShortRange => buckingham,
                PairEnergy::Coulomb14 | PairEnergy::LennardJones14 => pairs_14,
            })
            .collect();
        let energy_groups = group_names(AtomGroupType::EnergyOutput)?;
        let mut pairs = Vec::new();
        if energy_groups.len() > 1 {
            for (i, a) in energy_groups.iter().enumerate() {
                for b in &energy_groups[i..] {
                    let names: Vec<_> =
                        pair_energies.iter().map(|e| format!("{}:{a}-{b}", e.name())).collect();
                    pairs.push(bins.add_terms(&names, Some(names::ENERGY)));
                }
            }
        }

        let tc_groups =
            if rerun { Vec::new() } else { group_names(AtomGroupType::TemperatureCoupling)? };
        let names_of = |prefix: &str| -> Vec<String> {
            tc_groups.iter().map(|g| format!("{prefix}-{g}")).collect()
        };
        let temperatures = bins.add_terms(&names_of("T"), Some(names::TEMPERATURE));
        let velocity_verlet = integrator::is_velocity_verlet(ir.e_i);
        let coupling = match etc {
            TemperatureCoupling::NoseHoover if ir.print_nh_chains => {
                // With the MTTK barostat upstream takes the chains for those of leap-frog,
                // with one member, and leaves out those of the barostat (finding F-71).
                let trotter = velocity_verlet && ir.epc != PressureCoupling::Mttk as i32;
                let chain_length =
                    if trotter { usize::try_from(ir.opts.nhchainlength).unwrap_or(0) } else { 1 };
                let mut names = Vec::new();
                for g in &tc_groups {
                    for j in 0..chain_length {
                        let j = if trotter { format!("{j}-") } else { String::new() };
                        names.extend([format!("Xi-{j}{g}"), format!("vXi-{j}{g}")]);
                    }
                }
                let terms = bins.add_terms(&names, Some(names::INV_TIME));
                CouplingTerms::NoseHoover { terms, chain_length }
            }
            TemperatureCoupling::Berendsen
            | TemperatureCoupling::Yes
            | TemperatureCoupling::VRescale => {
                CouplingTerms::Scaling(bins.add_terms(&names_of("Lamb"), Some("")))
            }
            _ => CouplingTerms::None,
        };

        let dynamics = integrator::is_dynamics(ir.e_i);
        let in_energy_file = ir.fepvals.separate_dhdl_file == 1;
        let ref_p = &ir.ref_p;
        Ok(Self {
            bins,
            delta_t: if dynamics { ir.delta_t } else { 0.0 },
            is_used,
            num_main,
            constraint_rmsd,
            triclinic,
            box_terms,
            reference_pressure: (ref_p[0][0] + ref_p[1][1] + ref_p[2][2]) / 3.0,
            pressure_terms,
            box_velocity,
            dipole,
            cosine,
            pair_energies,
            group_names: energy_groups,
            pairs,
            num_temperature_groups: tc_groups.len(),
            temperatures,
            coupling,
            has_pressure_coupling: epc != PressureCoupling::No,
            has_conserved_energy: is_used[InteractionFunction::ConservedEnergy.index()],
            lambda_moves: has_lambda_moves(ir, options.awh_has_lambda_dimension),
            dhdl_file: options.dhdl_file && !in_energy_file,
            delta_h: if in_energy_file && dynamics {
                Some(DeltaHCollection::new(ir)?)
            } else {
                None
            },
            tempering: match &ir.simtempvals {
                Some(s) if ir.sim_temp => s.temperatures.clone(),
                _ => Vec::new(),
            },
            drift: (integrator::is_md(ir.e_i) && !options.simulations_share_state)
                .then(|| EnergyDrift::new(mtop.natoms)),
        })
    }

    /// Names and units of the terms, for the start of the energy file
    /// (`gmx_io::edr::write_names`).
    #[must_use]
    pub fn names(&self) -> &[EnergyName] {
        self.bins.names()
    }

    /// The terms and their sums.
    #[must_use]
    pub fn bins(&self) -> &EnergyBins {
        &self.bins
    }

    /// The conserved energy so far, but if several simulations share the state.
    #[must_use]
    pub fn drift(&self) -> Option<&EnergyDrift> {
        self.drift.as_ref()
    }

    /// Adds the values of a step (`addDataAtEnergyStep`): to the averages with `sum`, to the
    /// free-energy output with `dhdl`. Returns the line for `dhdl.xvg`, if there is one.
    ///
    /// # Errors
    /// If `step` has not what the parameters tell.
    pub fn add_step(
        &mut self,
        step: &StepOutput<'_>,
        ir: &InputRec,
        sum: bool,
        dhdl: bool,
    ) -> GmxResult<Option<String>> {
        use InteractionFunction as F;
        let term = |f: F| step.energies.term[f.index()];
        self.bins.add_used_values(0, &self.is_used, &step.energies.term, sum)?;
        if let Some(i) = self.constraint_rmsd {
            self.bins.add_values(i, &[step.constraint_rmsd], false)?;
        }
        let b = step.box_;
        let volume = b[0][0] * b[1][1] * b[2][2];
        let density = f64::from(step.total_mass) * AMU / (f64::from(volume) * NANO * NANO * NANO);
        let density = density as f32;
        let mut pressure_volume = 0.0_f32;
        if let Some(at) = &self.box_terms {
            self.bins.add_values(at.lengths, &box_elements(b, self.triclinic), sum)?;
            self.bins.add_values(at.volume, &[volume], sum)?;
            self.bins.add_values(at.density, &[density], sum)?;
            if let Some((pv, enthalpy)) = at.enthalpy {
                // With the reference pressure, not the current one.
                pressure_volume = (f64::from(volume * self.reference_pressure) / PRESFAC) as f32;
                self.bins.add_values(pv, &[pressure_volume], sum)?;
                self.bins.add_values(enthalpy, &[pressure_volume + term(F::TotalEnergy)], sum)?;
            }
        }
        if let Some(at) = &self.pressure_terms {
            let p = step.pressure;
            self.bins.add_values(at.virial, step.virial.as_flattened(), sum)?;
            self.bins.add_values(at.pressure, p.as_flattened(), sum)?;
            let tension =
                (f64::from(p[2][2]) - f64::from(p[0][0] + p[1][1]) * 0.5) * f64::from(b[2][2]);
            self.bins.add_values(at.surface_tension, &[tension as f32], sum)?;
        }
        if let Some(at) = self.box_velocity {
            let v = box_elements(&step.extended.box_velocity, self.triclinic);
            self.bins.add_values(at, &v, sum)?;
        }
        if let Some(at) = self.dipole {
            self.bins.add_values(at, &step.dipole, sum)?;
        }
        if let (Some((acceleration, velocity)), Some((at_velocity, at_viscosity))) =
            (step.kinetic.and_then(|k| k.cosine), self.cosine)
            && acceleration != 0.0
        {
            self.bins.add_values(at_velocity, &[velocity], sum)?;
            // 1/viscosity, unit 1/(kg m^-1 s^-1)
            let length = f64::from(b[2][2]) * NANO / (2.0 * std::f64::consts::PI);
            let viscosity = f64::from(acceleration) / (f64::from(velocity) * PICO)
                * f64::from(density)
                * (length * length);
            self.bins.add_values(at_viscosity, &[(1.0 / viscosity) as f32], sum)?;
        }
        self.add_pairs(step.energies, sum)?;
        if let Some(kinetic) = &step.kinetic {
            self.add_coupling(kinetic, &step.extended, sum)?;
        }
        self.bins.count_step(sum);

        let line = if dhdl && (self.dhdl_file || self.delta_h.is_some()) {
            self.add_dhdl(step, ir, pressure_volume)?
        } else {
            None
        };
        if let Some(drift) = &mut self.drift {
            let conserved = self.has_conserved_energy;
            let f = if conserved { F::ConservedEnergy } else { F::TotalEnergy };
            drift.add(step.time, f64::from(term(f)));
        }
        Ok(line)
    }

    fn add_pairs(&mut self, energies: &EnergyData, sum: bool) -> GmxResult<()> {
        let n = self.group_names.len();
        if self.pairs.is_empty() {
            return Ok(());
        }
        if energies.num_groups != n || energies.group_pairs.iter().any(|e| e.len() != n * n) {
            return Err(bad(format!("energies between {} groups of {n}", energies.num_groups)));
        }
        let groups = (0..n).flat_map(|i| (i..n).map(move |j| i * n + j));
        for (&at, pair) in self.pairs.iter().zip(groups) {
            let terms = self.pair_energies.iter();
            let values: Vec<_> = terms.map(|&e| energies.group_pairs[e as usize][pair]).collect();
            self.bins.add_values(at, &values, sum)?;
        }
        Ok(())
    }

    fn add_coupling(
        &mut self,
        kinetic: &KineticOutput<'_>,
        extended: &ExtendedOutput<'_>,
        sum: bool,
    ) -> GmxResult<()> {
        let n = self.num_temperature_groups;
        let of_groups = |v: &[f32]| {
            v.get(..n).map(<[f32]>::to_vec).ok_or_else(|| bad("too few temperature groups"))
        };
        self.bins.add_values(self.temperatures, &of_groups(kinetic.temperatures)?, sum)?;
        match self.coupling {
            CouplingTerms::None => Ok(()),
            CouplingTerms::Scaling(at) => {
                self.bins.add_values(at, &of_groups(kinetic.velocity_scaling)?, sum)
            }
            CouplingTerms::NoseHoover { terms, chain_length } => {
                let n = n * chain_length;
                let (xi, vxi) = (extended.nose_hoover_xi, extended.nose_hoover_vxi);
                let (Some(xi), Some(vxi)) = (xi.get(..n), vxi.get(..n)) else {
                    return Err(bad("too few Nose-Hoover chains"));
                };
                let values: Vec<_> =
                    xi.iter().zip(vxi).flat_map(|(&xi, &vxi)| [xi as f32, vxi as f32]).collect();
                self.bins.add_values(terms, &values, sum)
            }
        }
    }

    /// The free-energy part of `addDataAtEnergyStep`.
    fn add_dhdl(
        &mut self,
        step: &StepOutput<'_>,
        ir: &InputRec,
        pressure_volume: f32,
    ) -> GmxResult<Option<String>> {
        use InteractionFunction as F;
        let fep = &ir.fepvals;
        let term = |f: F| f64::from(step.energies.term[f.index()]);
        let foreign = &step.energies.foreign;
        let num_lambda = foreign.num_lambda();
        let mut delta_h: Vec<f64> = (0..num_lambda).map(|i| foreign.delta_h(i)).collect();
        if !self.tempering.is_empty() {
            // The kinetic energy at the other temperatures.
            let state = usize::try_from(step.fep_state).ok();
            let current = state.and_then(|state| self.tempering.get(state));
            let (Some(&current), true) = (current, self.tempering.len() >= num_lambda) else {
                return Err(bad("the states of simulated tempering"));
            };
            for (delta_h, t) in delta_h.iter_mut().zip(&self.tempering) {
                *delta_h += (f64::from(t / current) - 1.0) * term(F::KineticEnergy);
            }
        }
        // Zeros without foreign λ in `energies`.
        delta_h.resize(delta_h.len().max(usize::try_from(fep.n_lambda).unwrap_or(0)), 0.0);
        let written = delta_h
            .get(written_lambdas(fep)?)
            .ok_or_else(|| bad("too few energies at foreign lambda values"))?;
        // The terms from the first on are in the order of the components.
        let dhdl: Vec<_> = separate(fep)
            .map(|i| f64::from(step.energies.term[F::DVremainingdLambda.index() + i]))
            .collect();

        if let Some(collection) = &mut self.delta_h {
            collection.add(&DeltaHSample {
                fep_state: step.fep_state,
                energy: step.energies.term[F::TotalEnergy.index()],
                pressure_volume,
                dhdl: &dhdl,
                delta_h: written,
                time: step.time,
            })?;
        }
        if !self.dhdl_file {
            return Ok(None);
        }
        let mut line = format!("{:.4}", step.time);
        if self.lambda_moves {
            line += &format!(" {:4}", step.fep_state);
        }
        let mut add = |v: f64| {
            line.push(' ');
            line += &format_general(v, 8, true);
        };
        match fep.dhdl_print_energy {
            0 => {}
            2 => add(term(F::PotentialEnergy)),
            _ => add(term(F::TotalEnergy)),
        }
        if fep.dhdl_derivatives == 0 {
            dhdl.iter().for_each(|&v| add(v));
        }
        written.iter().for_each(|&v| add(v));
        // For the reduced potential of other states, but not in old-style files.
        if self.box_terms.as_ref().is_some_and(|b| b.enthalpy.is_some())
            && self.has_pressure_coupling
            && num_lambda > 0
            && fep.init_lambda_without_states < 0.0
        {
            add(f64::from(pressure_volume));
        }
        line.push('\n');
        Ok(Some(line))
    }

    /// Counts a step without energies (`recordNonEnergyStep`).
    pub fn record_step_without_energies(&mut self) {
        self.bins.count_step(false);
    }

    /// The frame for the energy file (`printStepToEnergyFile`), or `None` if there is
    /// nothing to write. With `energies` the sums start again. `more_blocks` go to the end,
    /// for example those of AWH.
    ///
    /// # Errors
    /// If the lists of distance restraints differ in length.
    pub fn frame(
        &mut self,
        energies: bool,
        restraints: &RestraintOutput<'_>,
        more_blocks: Vec<Block>,
        step: i64,
        time: f64,
    ) -> GmxResult<Option<EdrFrame>> {
        let distances = restraints.distances.filter(|(rt, _)| !rt.is_empty());
        let orientations = restraints.orientations.as_ref();
        let has_orientations = orientations
            .is_some_and(|o| !o.averages.is_empty() || o.current.is_some_and(|c| !c.is_empty()));
        let energies = energies && !self.bins.names().is_empty();
        if !energies && distances.is_none() && !has_orientations {
            return Ok(None);
        }
        let reals = |id: i32, v: &[f32]| Block { id, sub: vec![SubBlock::Float(v.to_vec())] };
        let mut blocks = Vec::new();
        if let Some(o) = orientations {
            blocks = vec![
                reals(block_id::ORIENTATION_RESTRAINTS, o.averages),
                reals(block_id::ORIENTATION_RESTRAINTS_INSTANT, o.current.unwrap_or_default()),
                reals(block_id::ORIENTATION_TENSOR, o.tensors),
            ];
            // Blocks without values stay before those that have some.
            let is_empty = |b: &Block| b.sub.iter().all(SubBlock::is_empty);
            while blocks.last().is_some_and(is_empty) {
                blocks.pop();
            }
        }
        if let Some((rt, rm3tav)) = distances {
            if rt.len() != rm3tav.len() {
                return Err(bad("the lists of distance restraints differ in length"));
            }
            let sub = vec![SubBlock::Float(rt.to_vec()), SubBlock::Float(rm3tav.to_vec())];
            blocks.push(Block { id: block_id::DISTANCE_RESTRAINTS, sub });
        }
        if let Some(collection) = &mut self.delta_h {
            blocks.extend(collection.take_blocks()?);
        }
        blocks.extend(more_blocks);
        let frame = EdrFrame {
            t: time,
            step,
            nsteps: self.bins.num_steps(),
            dt: self.delta_t,
            nsum: self.bins.num_sum() as i32,
            energies: if energies { self.bins.energies().to_vec() } else { Vec::new() },
            blocks,
        };
        if energies {
            self.bins.reset_sums();
        }
        Ok(Some(frame))
    }

    /// The energies of the last step for the log file.
    ///
    /// # Errors
    /// Never for a value of [`Self::new`].
    pub fn log_energies(&self) -> GmxResult<String> {
        let table = self.bins.table(0, self.num_main, 5, TableValue::Current, true)?;
        Ok(format!("   Energies ({})\n{table}\n", names::ENERGY))
    }

    /// The averages over the simulation for the log file (`printAverages`).
    ///
    /// # Errors
    /// Never for a value of [`Self::new`].
    pub fn log_averages(&self) -> GmxResult<String> {
        let bins = &self.bins;
        if bins.num_sum_simulation() <= 0 {
            return Ok("Not enough data recorded to report energy averages\n".into());
        }
        let average = |start: usize, n: usize, per_line: usize, with_names: bool| {
            bins.table(start, n, per_line, TableValue::Average, with_names)
        };
        let energy = names::ENERGY;
        let mut s = format!(
            "\t<======  ###############  ==>\n\t<====  A V E R A G E S  ====>\n\
             \t<==  ###############  ======>\n\n\
             \tStatistics over {} steps using {} frames\n\n   Energies ({energy})\n{}\n",
            bins.num_steps_simulation(),
            bins.num_sum_simulation(),
            average(0, self.num_main, 5, true)?
        );
        if let Some(at) = &self.box_terms {
            s += &average(at.lengths, if self.triclinic { 6 } else { 3 }, 5, true)?;
            s.push('\n');
        }
        if let Some(at) = &self.pressure_terms {
            s += &format!("   Total Virial ({energy})\n{}\n", average(at.virial, 9, 3, false)?);
            let table = average(at.pressure, 9, 3, false)?;
            s += &format!("   Pressure ({})\n{table}\n", names::PRESSURE);
        }
        if let Some(at) = self.dipole {
            let table = average(at, 3, 3, false)?;
            s += &format!("   Total Dipole ({})\n{table}\n", names::DIPOLE);
        }
        if !self.pairs.is_empty() {
            s += &format!("  Epot ({energy})   ");
            for e in &self.pair_energies {
                s += &pad_left(e.name(), 12);
                s += "   ";
            }
            s.push('\n');
            let groups = &self.group_names;
            let pairs = groups
                .iter()
                .enumerate()
                .flat_map(|(i, a)| groups[i..].iter().map(move |b| format!("{a}-{b}")));
            for (&at, name) in self.pairs.iter().zip(pairs) {
                // printf takes a negative width for alignment to the left: names that are
                // too long are indented as well.
                let indent = 15_usize.abs_diff(name.len());
                s += &" ".repeat(indent);
                s += &name;
                s += &average(at, self.pair_energies.len(), self.pair_energies.len(), false)?;
            }
            s.push('\n');
        }
        if self.num_temperature_groups > 1 {
            s += &average(self.temperatures, self.num_temperature_groups, 4, true)?;
            s.push('\n');
        }
        Ok(s)
    }

    /// The drift of the conserved energy for the log file (`printEnergyConservation`).
    #[must_use]
    pub fn log_energy_conservation(&self, simulation_part: i32, uses_md: bool) -> String {
        match &self.drift {
            Some(drift) => {
                format!("\n{}\n", drift.text(&format!("simulation part #{simulation_part}")))
            }
            None if uses_md => "\nCannot report drift of the conserved energy quantity because \
                                simulations share state\n\n"
                .into(),
            None => String::new(),
        }
    }

    /// The running averages for a checkpoint (`fillEnergyHistory`). What `history` has is
    /// kept where upstream keeps it, see [`DeltaHCollection::fill_history`].
    ///
    /// # Errors
    /// If `history` is that of another run.
    pub fn fill_history(&self, history: &mut EnergyHistory) -> GmxResult<()> {
        self.bins.fill_history(history);
        self.delta_h.as_ref().map_or(Ok(()), |d| d.fill_history(history))
    }

    /// Continues the averages of a checkpoint (`restoreFromEnergyHistory`).
    ///
    /// # Errors
    /// If the checkpoint has other terms.
    pub fn restore(&mut self, history: &EnergyHistory) -> GmxResult<()> {
        self.bins.restore(history)?;
        self.delta_h.as_mut().map_or(Ok(()), |d| d.restore(history.delta_h.as_ref()))
    }
}

/// Step and time for the log file (`printHeader`).
#[must_use]
pub fn log_header(step: i64, time: f64) -> String {
    format!("   {:>12}   {:>12}\n   {step:>12}   {}\n\n", "Step", "Time", fmt_f(time, 12, 5))
}

/// The reference temperatures of groups with annealing for the log file
/// (`printAnnealingTemperatures`): name and temperature of each group that has it.
#[must_use]
pub fn log_annealing<'a>(groups: impl IntoIterator<Item = (&'a str, f32)>) -> String {
    let lines = groups
        .into_iter()
        .map(|(name, t)| format!("Current ref_t for group {name}: {}\n", fmt_f(f64::from(t), 8, 1)))
        .collect::<String>();
    lines + "\n"
}
