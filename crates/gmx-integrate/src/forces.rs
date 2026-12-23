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
// Ported from: src/gromacs/mdlib/sim_util.cpp, src/gromacs/mdlib/force.cpp,
//   src/gromacs/mdlib/forcerec.cpp, src/gromacs/mdlib/calcmu.cpp,
//   src/gromacs/applied_forces/electricfield.cpp @ ee69e670

//! All forces of a step, with the energies and the virial (`do_force`).
//!
//! The order is that of upstream on one rank without a GPU: short-range non-bonded, walls, listed,
//! long-range, dispersion correction, applied field. Forces whose virial is not that of
//! pairs (the grid, position restraints, the field) are kept apart in a step that needs the
//! virial. Then the forces on virtual sites are spread, the virial is put together and the
//! energies are summed.
//!
//! The pair list of upstream holds clusters of atoms, so it reaches further than `rlist`, and
//! atoms that move further than the buffer between two searches are mostly still in it. The
//! list here holds only the pairs within `rlist`. It is therefore renewed between searches as
//! soon as two atoms may have come into the cut-off, which makes the short-range forces those
//! of all pairs within the cut-off in every step. Positions and energies written to files keep
//! their steps: the renewal does not move atoms into the box.
//!
//! [`ForceCalculator::use_vector_kernel`] chooses the lists of clusters and the kernels with
//! vector instructions instead, and [`ForceCalculator::use_gpu`] a graphics card. Those lists
//! are renewed at searches only, as upstream.
//!
//! With free-energy perturbation dV/dλ and the energies at foreign λ are computed together
//! with the energies.
//!
//! Between two walls the box is periodic in x and y only, and long-range interactions are
//! computed in a box that `wall_ewald_zfac` makes longer. `grompp` refuses other boxes that are
//! not periodic in all dimensions.
//!
//! Not ported, and refused by [`ForceCalculator::new`]: multiple time steps, AWH,
//! enforced rotation, a finite permittivity at the surface (it needs whole molecules),
//! boxes that are not periodic in all dimensions without two walls, shells, test-particle
//! insertion, density-guided simulation, QM/MM, Colvars and neural network potentials.
//! Essential dynamics and interactive MD are options of `mdrun`.

use std::sync::Arc;

use gmx_accel::Device;
use gmx_bonded::distance_restraints::{
    DistanceHistory, DistanceRestraintSettings, DistanceRestraints,
};
use gmx_bonded::listed::{ListedOutput, ListedSetup};
use gmx_bonded::orientation_restraints::{
    OrientationHistory, OrientationRestraintSettings, OrientationRestraints,
};
use gmx_bonded::pairs::PairTable;
use gmx_bonded::posres::{RefCoordScaling, RestraintFrame};
use gmx_bonded::table_files::WallTable;
use gmx_bonded::{BondedTables, Flavor};
use gmx_constraints::vsite::{VirtualSites, VsiteVirial};
use gmx_core::pbc::{Pbc, PbcType, calc_shifts, ivec_to_shift_index, put_atoms_in_box};
use gmx_core::timing::{Counter, WallCycles};
use gmx_core::units::{BOLTZ, ENM2DEBYE, FIELDFAC};
use gmx_core::{GmxError, GmxResult, IVec, Matrix3, RVec};
use gmx_io::kvt::{KvtObject, KvtValue};
use gmx_io::tpr::InputRec;
use gmx_nbnxm::cluster_list::{ClusterPairList, cluster_pair_lists};
use gmx_nbnxm::constants::{
    CoulombType, LjPmeCombination, Modifier, NonbondedSettings, VdwType, nonbonded_parameters,
};
use gmx_nbnxm::dispersion::{DispersionCorrection, DispersionCorrectionType, DispersionSettings};
use gmx_nbnxm::grid::ClusterGrid;
use gmx_nbnxm::kernel_ref::{KernelAtoms, KernelOutput, LjParameters, PairList, ReferenceKernel};
use gmx_nbnxm::kernel_simd::{ClusterAtoms, KernelBuffers, Level, VectorKernel};
use gmx_nbnxm::pairlist::{SearchAtoms, atom_pair_list};
use gmx_nbnxm::perturbed::PerturbedList;
use gmx_nbnxm::{EwaldTables, InteractionConstants};
use gmx_parallel::Team;
use gmx_pme::ewald::{
    DipoleSettings, Geometry, charge_correction_perturbed, dipole_correction,
    dipole_correction_perturbed, ewald_reciprocal, ewald_reciprocal_perturbed,
};
use gmx_pme::gpu::Running as RunningPme;
use gmx_pme::pme::{Pme, lj_coefficients};
use gmx_pme::solve::MeshOutput;
use gmx_topology::mtop::AtomGroupType;
use gmx_topology::whole::MoleculeGraph;
use gmx_topology::{
    FfParams, IParams, InteractionFunction as F, LocalTopology, Mtop, ParticleType, category,
};

use crate::card::ForcesThere;
use crate::energy::data::{EnergyData, LambdaComponent, PairEnergy};
use crate::energy::integrator;
use crate::lambda::{Lambdas, initial_lambdas};
use crate::leapfrog::bad;
use crate::list_tuning::Pruning;
use crate::pull::Pull;
use crate::virial::calc_vir;

/// `coulombtype` of P3M.
const P3M: i32 = 5;
use crate::walls::{WallOutput, Walls};

mod free_energy;
mod gpu;
use free_energy::Perturbation;
pub(crate) use gpu::CardForces;
use gpu::{Charges, GpuPath};

const COULOMB: usize = LambdaComponent::Coulomb as usize;
const VDW: usize = LambdaComponent::VanDerWaals as usize;
const RESTRAINT: usize = LambdaComponent::Restraint as usize;

/// What a step needs besides the forces (`StepWorkload`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ForceStep {
    /// Put the atoms into the box and make a new pair list first.
    pub search: bool,
    /// Compute the virial.
    pub virial: bool,
    /// Compute the energies, and with free-energy perturbation what depends on λ.
    pub energy: bool,
}

/// The results of a step other than the energies.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StepForces {
    /// Forces, none left on virtual sites.
    pub f: Vec<RVec>,
    /// The virial of the forces; zero when it was not asked for.
    pub virial: Matrix3,
    /// Dipole of the box (debye), of the positions as they are.
    pub dipole: RVec,
}

/// One component of an applied electric field (`ElectricFieldDimension`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct FieldComponent {
    amplitude: f32,
    omega: f32,
    t0: f32,
    sigma: f32,
}

impl FieldComponent {
    fn at(&self, t: f32) -> f32 {
        let Self { amplitude, omega, t0, sigma } = *self;
        if sigma > 0.0 {
            let (dt, two_variances) = (t - t0, 2.0 * f64::from(sigma * sigma));
            let envelope = (f64::from(-(dt * dt)) / two_variances).exp();
            (f64::from(amplitude) * (f64::from((omega * dt).cos()) * envelope)) as f32
        } else {
            amplitude * (omega * t).cos()
        }
    }
}

/// How the long-range part is computed.
#[derive(Debug, Clone)]
enum LongRange {
    Pme(Box<Pme>),
    Ewald([usize; 3]),
}

/// The short-range forces with vector instructions.
#[derive(Debug, Clone)]
struct VectorPath {
    kernel: VectorKernel,
    /// None before the first search.
    pairs: Option<SearchedClusters>,
    /// The inner list of dynamic pruning.
    pruning: Option<Pruning>,
}

/// Clusters of atoms, and the list of their pairs.
#[derive(Debug, Clone)]
struct SearchedClusters {
    grid: ClusterGrid,
    list: Vec<ClusterPairList>,
    /// The part of the list that is in range, and how many steps the list has been used for.
    inner: Vec<ClusterPairList>,
    buffers: KernelBuffers,
    age: i32,
    atoms: ClusterAtoms,
}

/// A pair list, and what tells how long it holds.
#[derive(Debug, Clone)]
struct SearchedPairs {
    list: PairList,
    /// The pairs with a perturbed atom, which are not in `list`.
    perturbed: PerturbedList,
    /// The positions and the box of the search.
    x: Vec<RVec>,
    b: Matrix3,
    /// Box vectors between the positions and those of the search, if there are any.
    shifts: Vec<IVec>,
}

impl SearchedPairs {
    /// The positions of the short-range forces.
    fn positions(&self, b: &Matrix3, x: &[RVec]) -> Option<Vec<RVec>> {
        let vectors = calc_shifts(b);
        (!self.shifts.is_empty()).then(|| {
            x.iter()
                .zip(&self.shifts)
                .map(|(x, s)| {
                    let v = &vectors[ivec_to_shift_index(*s) as usize];
                    std::array::from_fn(|d| x[d] + v[d])
                })
                .collect()
        })
    }

    /// Whether atoms or images may have come closer by more than `buffer`.
    fn is_outdated(&self, b: &Matrix3, x: &[RVec], buffer: f32) -> bool {
        let norm =
            |a: &RVec, b: &RVec| (0..3).map(|d| (a[d] - b[d]) * (a[d] - b[d])).sum::<f32>().sqrt();
        let mut furthest = [0.0_f32; 2];
        for (x, old) in x.iter().zip(&self.x) {
            let moved = norm(x, old);
            if moved > furthest[0] {
                furthest = [moved, furthest[0]];
            } else if moved > furthest[1] {
                furthest[1] = moved;
            }
        }
        // Shifts have up to two vectors along x and one along y and z.
        let images: f32 =
            b.iter().zip(&self.b).zip([2.0, 1.0, 1.0]).map(|((b, old), n)| n * norm(b, old)).sum();
        furthest[0] + furthest[1] + images > buffer
    }
}

/// Where PME is computed.
enum MeshForces<'a> {
    Here,
    /// On the card.
    Coming(Box<RunningPme<'a>>),
    /// On the card, where the forces stay.
    Stay,
}

/// Everything about a system that its forces depend on, but for positions and box
/// (`t_forcerec`).
#[derive(Debug)]
pub struct ForceCalculator {
    cycles: Arc<WallCycles>,
    team: Arc<Team>,
    pbc_type: PbcType,
    /// Velocities of the box vectors.
    deform: Matrix3,
    top: LocalTopology,
    ffparams: FfParams,
    charge: Vec<f32>,
    atom_type: Vec<u32>,
    energy_group: Vec<u16>,
    num_energy_groups: usize,
    has_lj: Vec<bool>,
    has_charge: Vec<bool>,
    constants: InteractionConstants,
    tables: EwaldTables,
    lj: LjParameters,
    rlist: f32,
    pair_table: PairTable,
    bonded_tables: BondedTables,
    long_range: Option<LongRange>,
    /// Root of C6 and sigma of each atom, for Lennard-Jones PME.
    lj_grid: (Vec<f32>, Vec<f32>),
    lj_rule: LjPmeCombination,
    charge_sum: f64,
    epsilon_r: f32,
    surface: Option<DipoleSettings>,
    dispersion: Option<DispersionCorrection>,
    walls: Option<Walls>,
    /// How much longer the box is for long-range interactions.
    ewald_box_scale: Option<f32>,
    vsites: VirtualSites,
    refcoord_scaling: RefCoordScaling,
    restraint_com: [Vec<RVec>; 2],
    field: Option<[FieldComponent; 3]>,
    /// Some forces have a virial of their own (`haveDirectVirialContributions`).
    separate_virial: bool,
    pairs: Option<SearchedPairs>,
    /// Used instead of `pairs` when it is there.
    vector: Option<VectorPath>,
    /// Used instead of both, if there.
    gpu: Option<GpuPath>,
    /// Listed interactions that the card computes.
    listed_on_card: Vec<F>,
    listed: ListedOutput,
    distance_restraints: Option<DistanceRestraints>,
    orientation_restraints: Option<OrientationRestraints>,
    /// The bonds of all molecules, to make them whole for orientation restraints, and the
    /// shifts that do so, which stay the same from one pair search to the next.
    graph: Option<MoleculeGraph>,
    whole_shifts: Vec<IVec>,
    perturbation: Option<Perturbation>,
    /// The number of states of simulated tempering, all without a perturbation.
    num_tempering_states: usize,
    /// Zeros without a perturbation.
    lambda: Lambdas,
    pull: Option<Pull>,
    /// The masses of the integrator, for pulling.
    masses: Vec<f32>,
}

pub(crate) fn unsupported(what: &str) -> GmxError {
    GmxError::NotImplemented(format!("{what} is not implemented"))
}

fn is_active(params: &KvtObject, module: &str) -> bool {
    matches!(params.get_path(&["applied-forces", module, "active"]), Some(KvtValue::Bool(true)))
}

/// The masses at the start; with energy minimization the displacements do not depend on them.
fn masses(ir: &InputRec, mtop: &Mtop) -> Vec<f32> {
    let minimizes = integrator::is_energy_minimization(ir.e_i);
    mtop.atoms().map(|a| if minimizes { 1.0 } else { a.atom.m }).collect()
}

fn check_list_radius(rlist: f32, constants: &InteractionConstants) -> GmxResult<()> {
    if rlist >= constants.coulomb.cutoff.max(constants.vdw.cutoff) {
        return Ok(());
    }
    Err(bad("the radius of the pair list is shorter than a cut-off"))
}

/// Periodic in all dimensions, or between two walls (`inputrecPbcXY2Walls`).
fn has_supported_box(ir: &InputRec) -> bool {
    match ir.nwall {
        0 => ir.pbc_type == PbcType::Xyz as i32,
        2 => ir.pbc_type == PbcType::XY as i32,
        _ => false,
    }
}

/// Refuses what the module does not have.
fn check_supported(ir: &InputRec, mtop: &Mtop) -> GmxResult<()> {
    let params = &ir.params;
    for (used, what) in [
        (ir.use_mts, "a multiple time step"),
        (ir.do_awh, "AWH"),
        (ir.rot, "enforced rotation"),
        (ir.opts.egp_flags.iter().any(|&f| f != 0), "an energy-group exclusion"),
        (ir.implicit_solvent, "implicit solvent"),
        (is_active(params, "density-guided-simulation"), "density-guided simulation"),
        (is_active(params, "qmmm-cp2k") || ir.qmmm, "QM/MM"),
        (is_active(params, "colvars"), "Colvars"),
        (is_active(params, "nnpot"), "a neural network potential"),
        (matches!(ir.e_i, integrator::TPI | integrator::TPIC), "test-particle insertion"),
        (mtop.atoms().any(|a| a.atom.ptype == ParticleType::Shell), "a shell particle"),
        ((mtop.ffparams.reppow - 12.0).abs() > 1e-10, "a repulsion power other than 12"),
        // `grompp` refuses these.
        (!has_supported_box(ir), "a box that is not periodic, without two walls,"),
        (mtop.ffparams.functype.first() == Some(&F::BuckinghamShortRange), "Buckingham"),
    ] {
        if used {
            return Err(unsupported(what));
        }
    }
    Ok(())
}

/// Checks that there is a table for each tabulated interaction.
fn check_tables(mtop: &Mtop, tables: &BondedTables) -> GmxResult<()> {
    let lists = mtop.moltype.iter().map(|m| &m.ilist).chain(&mtop.intermolecular_ilist);
    for list in lists {
        for (ftype, tables) in [
            (F::TabulatedBonds, &tables.bond),
            (F::TabulatedBondsNoCoupling, &tables.bond),
            (F::TabulatedAngles, &tables.angle),
            (F::TabulatedDihedrals, &tables.dihedral),
        ] {
            for i in list[ftype].iatoms.chunks(1 + ftype.num_atoms()) {
                let Some(IParams::Tabulated { table, .. }) =
                    usize::try_from(i[0]).ok().and_then(|t| mtop.ffparams.iparams.get(t))
                else {
                    return Err(bad("a tabulated interaction without a table"));
                };
                if usize::try_from(*table).ok().and_then(|t| tables.get(t)).is_none_or(|t| t.n == 0)
                {
                    return Err(GmxError::InvalidInput(format!(
                        "{}: there is no table with number {table}",
                        ftype.info().long_name
                    )));
                }
            }
        }
    }
    Ok(())
}

fn electric_field(params: &KvtObject) -> Option<[FieldComponent; 3]> {
    let value = |dim: &str, key: &str| match params.get_path(&[
        "applied-forces",
        "electric-field",
        dim,
        key,
    ]) {
        Some(KvtValue::Float(v)) => *v,
        Some(KvtValue::Double(v)) => *v as f32,
        _ => 0.0,
    };
    let field = ["x", "y", "z"].map(|dim| FieldComponent {
        amplitude: value(dim, "E0"),
        omega: value(dim, "omega"),
        t0: value(dim, "t0"),
        sigma: value(dim, "sigma"),
    });
    field.iter().any(|c| c.amplitude != 0.0).then_some(field)
}

/// Root of C6, and sigma of each atom, for Lennard-Jones PME.
fn lj_grid(atom_type: &[u32], mtop: &Mtop) -> GmxResult<(Vec<f32>, Vec<f32>)> {
    let num_types = usize::try_from(mtop.ffparams.atnr).unwrap_or(0);
    let mut out = (Vec::new(), Vec::new());
    for &t in atom_type {
        let own = mtop.ffparams.iparams.get(t as usize * (num_types + 1));
        let Some(IParams::Lj { c6, c12 }) = own else {
            return Err(bad("an atom type without Lennard-Jones parameters"));
        };
        let (c6, sigma) = lj_coefficients(*c6, *c12);
        out.0.push(c6);
        out.1.push(sigma);
    }
    Ok(out)
}

fn add(to: &mut [RVec], from: &[RVec]) {
    for (to, from) in to.iter_mut().zip(from) {
        for d in 0..3 {
            to[d] += from[d];
        }
    }
}

fn distance_restraints(ir: &InputRec, mtop: &Mtop) -> GmxResult<Option<DistanceRestraints>> {
    let settings = DistanceRestraintSettings {
        ensemble: ir.e_disre == 2,
        conservative: ir.e_disre_weighting == 0,
        mixed: ir.disre_mixed,
        force_constant: ir.dr_fc,
        tau: if integrator::is_dynamics(ir.e_i) { ir.dr_tau } else { 0.0 },
        delta_t: ir.delta_t,
    };
    DistanceRestraints::new(mtop, settings)
}

impl ForceCalculator {
    /// Prepares the forces of a system (`init_forcerec` and what goes with it). `x` are the
    /// positions at the start, the reference of orientation restraints.
    ///
    /// # Errors
    /// `NotImplemented` for what the module description names; `InvalidInput` or
    /// `InconsistentInput` for settings and topologies that make no sense, and for tabulated
    /// interactions, which [`ForceCalculator::with_tables`] is for.
    pub fn new(ir: &InputRec, mtop: &Mtop, x: &[RVec]) -> GmxResult<Self> {
        Self::with_tables(ir, mtop, x, BondedTables::default(), Vec::new())
    }

    /// As [`ForceCalculator::new`], with tables for bonded interactions
    /// ([`gmx_bonded::table_files::read_bonded_tables`]) and for walls ([`crate::walls::read_wall_tables`]).
    ///
    /// # Errors
    /// As [`ForceCalculator::new`], and `InvalidInput` when a table is missing.
    pub fn with_tables(
        ir: &InputRec,
        mtop: &Mtop,
        x: &[RVec],
        bonded_tables: BondedTables,
        wall_tables: Vec<Vec<WallTable>>,
    ) -> GmxResult<Self> {
        check_supported(ir, mtop)?;
        check_tables(mtop, &bonded_tables)?;
        let has_perturbation = ir.efep != 0;
        let top = LocalTopology::generate(mtop, has_perturbation)?;
        let orientation_restraints = OrientationRestraints::new(
            mtop,
            OrientationRestraintSettings {
                force_constant: ir.orires_fc,
                tau: ir.orires_tau,
                delta_t: ir.delta_t,
            },
            ir.periodic_mols,
            x,
        )?;
        let n = usize::try_from(mtop.natoms).map_err(|_| bad("a negative number of atoms"))?;
        let charge: Vec<f32> = mtop.atoms().map(|a| a.atom.q).collect();
        let atom_type: Vec<u32> = mtop.atoms().map(|a| u32::from(a.atom.type_)).collect();
        if charge.len() != n || top.excls.len() != n {
            return Err(bad("the numbers of atoms in the topology contradict each other"));
        }
        let needs_graph = orientation_restraints.is_some();
        let graph = needs_graph.then(|| MoleculeGraph::new(&top.il, n)).transpose()?;
        let energy_group = (0..n)
            .map(|i| u16::from(mtop.groups.group_of(AtomGroupType::EnergyOutput, i)))
            .collect();
        let num_energy_groups = mtop.groups.groups[AtomGroupType::EnergyOutput as usize].len();

        let constants = InteractionConstants::new(&NonbondedSettings {
            coulomb_type: CoulombType::from_i32(ir.coulombtype)?,
            coulomb_modifier: Modifier::from_i32(ir.coulomb_modifier)?,
            rcoulomb: ir.rcoulomb,
            epsilon_r: ir.epsilon_r,
            epsilon_rf: ir.epsilon_rf,
            ewald_rtol: ir.ewald_rtol,
            vdw_type: VdwType::from_i32(ir.vdwtype)?,
            vdw_modifier: Modifier::from_i32(ir.vdw_modifier)?,
            rvdw: ir.rvdw,
            rvdw_switch: ir.rvdw_switch,
            ewald_rtol_lj: ir.ewald_rtol_lj,
        })?;
        if constants.coulomb.cutoff < constants.vdw.cutoff {
            return Err(unsupported("a Lennard-Jones cut-off beyond the one for Coulomb"));
        }
        check_list_radius(ir.rlist, &constants)?;
        let ewald = constants.coulomb.type_ == CoulombType::Ewald;
        let lj_pme = constants.vdw.type_ == VdwType::Pme;
        let num_types = usize::try_from(mtop.ffparams.atnr)
            .map_err(|_| bad("a negative number of atom types"))?;
        if atom_type.iter().any(|&t| t as usize >= num_types) {
            return Err(bad("an atom type without parameters"));
        }
        let nbfp = nonbonded_parameters(num_types, false, &mtop.ffparams.iparams)?;
        let walls = Walls::new(ir, &nbfp, num_types, num_energy_groups, wall_tables)?;
        let has_lj = atom_type
            .iter()
            .map(|&t| nbfp[2 * num_types * t as usize..][..2 * num_types].iter().any(|&c| c != 0.0))
            .collect();
        let lj_rule = if ir.ljpme_combination_rule == 1 {
            LjPmeCombination::LorentzBerthelot
        } else {
            LjPmeCombination::Geometric
        };
        let lj_grid = if lj_pme { lj_grid(&atom_type, mtop)? } else { Default::default() };
        let perturbation = Perturbation::new(ir, mtop, &top, &constants, lj_rule, ewald || lj_pme)?;
        let grid = [ir.nkx, ir.nky, ir.nkz].map(|n| usize::try_from(n).unwrap_or(0));
        let long_range = if ir.coulombtype == 4 {
            if lj_pme {
                return Err(unsupported("Lennard-Jones PME with plain Ewald summation"));
            }
            Some(LongRange::Ewald(grid))
        } else if ewald || lj_pme {
            let order = usize::try_from(ir.pme_order).unwrap_or(0);
            let pme = if ir.coulombtype == P3M { Pme::p3m } else { Pme::new };
            Some(LongRange::Pme(Box::new(pme(grid, order)?)))
        } else {
            None
        };
        let geometry = match ir.ewald_geometry {
            0 => Geometry::ThreeD,
            1 => Geometry::ThreeDC,
            other => return Err(bad(&format!("Ewald geometry {other}"))),
        };
        if ewald && ir.epsilon_surface != 0.0 {
            return Err(unsupported("a finite permittivity at the surface"));
        }
        let surface = (ewald && geometry == Geometry::ThreeDC).then_some(DipoleSettings {
            geometry,
            epsilon_r: ir.epsilon_r,
            epsilon_surface: ir.epsilon_surface,
            wall_scale: walls.as_ref().map(|_| ir.wall_ewald_zfac),
        });
        let kind = DispersionCorrectionType::from_i32(ir.e_disp_corr)?;
        let dispersion = if kind == DispersionCorrectionType::No {
            None
        } else {
            let settings = DispersionSettings {
                kind,
                pme_rule: lj_rule,
                perturbed: has_perturbation,
                test_particle: false,
            };
            Some(DispersionCorrection::new(mtop, &settings, &constants.vdw)?)
        };
        let field = electric_field(&ir.params);
        let restraints = mtop.ftype_count(F::PositionRestraints)
            + mtop.ftype_count(F::FlatBottomedPositionRestraints);
        Ok(Self {
            pbc_type: if walls.is_some() { PbcType::XY } else { PbcType::Xyz },
            ewald_box_scale: walls.as_ref().map(|_| ir.wall_ewald_zfac),
            deform: ir.deform,
            energy_group,
            num_energy_groups,
            has_lj,
            has_charge: charge.iter().map(|&q| q != 0.0).collect(),
            tables: EwaldTables::new(&constants, ir.rlist, ir.tabext, has_perturbation)?,
            lj: LjParameters::new(nbfp, lj_pme.then_some(lj_rule))?,
            constants,
            rlist: ir.rlist,
            pair_table: PairTable::plain(ir.rlist + ir.tabext, mtop.ffparams.reppow)?,
            bonded_tables,
            separate_virial: long_range.is_some()
                || restraints > 0
                || field.is_some()
                || walls.is_some()
                || ir.pull,
            long_range,
            lj_grid,
            lj_rule,
            charge_sum: charge.iter().map(|&q| f64::from(q)).sum(),
            epsilon_r: ir.epsilon_r,
            surface,
            dispersion,
            walls,
            vsites: VirtualSites::new(&top.il, &mtop.ffparams.iparams, n)?,
            refcoord_scaling: RefCoordScaling::from_i32(ir.refcoord_scaling)
                .ok_or_else(|| bad("the scaling of reference coordinates is unknown"))?,
            restraint_com: [ir.posres_com.clone(), ir.posres_com_b.clone()],
            field,
            pairs: None,
            vector: None,
            gpu: None,
            listed_on_card: Vec::new(),
            listed: ListedOutput::new(n, num_energy_groups),
            distance_restraints: distance_restraints(ir, mtop)?,
            orientation_restraints,
            graph,
            whole_shifts: Vec::new(),
            perturbation,
            num_tempering_states: if ir.sim_temp {
                usize::try_from(ir.fepvals.n_lambda).unwrap_or(0)
            } else {
                0
            },
            lambda: if has_perturbation {
                initial_lambdas(&ir.fepvals)?
            } else {
                Lambdas::default()
            },
            pull: Pull::new(ir, mtop, ir.fepvals.init_lambda_without_states as f32)?,
            masses: masses(ir, mtop),
            top,
            ffparams: mtop.ffparams.clone(),
            charge,
            atom_type,
            cycles: Arc::default(),
            team: Arc::default(),
        })
    }

    /// The topology of all molecules with global atom numbers.
    #[must_use]
    pub fn topology(&self) -> &LocalTopology {
        &self.top
    }

    /// Pulling, if there is any.
    #[must_use]
    pub fn pull(&self) -> Option<&Pull> {
        self.pull.as_ref()
    }

    /// The same, for its constraints and its state from one step to the next.
    pub(crate) fn pull_mut(&mut self) -> Option<&mut Pull> {
        self.pull.as_mut()
    }

    /// Sets the masses that pulling weights the atoms with: those of the integrator.
    pub(crate) fn set_masses(&mut self, masses: &[f32]) {
        self.masses.clear();
        self.masses.extend_from_slice(masses);
    }

    /// The virtual sites of the system.
    #[must_use]
    pub fn virtual_sites(&self) -> &VirtualSites {
        &self.vsites
    }

    /// The distance restraints, if there are any.
    #[must_use]
    pub fn distance_restraints(&self) -> Option<&DistanceRestraints> {
        self.distance_restraints.as_ref()
    }

    /// The orientation restraints, if there are any.
    #[must_use]
    pub fn orientation_restraints(&self) -> Option<&OrientationRestraints> {
        self.orientation_restraints.as_ref()
    }

    /// Keeps the averages over time that the last step has made for restraints.
    pub fn update_restraint_history(&mut self) {
        if let Some(restraints) = &mut self.distance_restraints {
            restraints.update_history();
        }
        if let Some(restraints) = &mut self.orientation_restraints {
            restraints.update_history();
        }
    }

    /// Goes on with the averages over time of restraints from a checkpoint. As in GROMACS its
    /// positions `x` are the new reference of orientation restraints, though the averages
    /// belong to the old one (F-123).
    ///
    /// # Errors
    /// `InvalidInput` if they do not fit to the restraints.
    pub fn set_restraint_history(
        &mut self,
        x: &[RVec],
        distances: Option<DistanceHistory>,
        orientations: Option<OrientationHistory>,
    ) -> GmxResult<()> {
        if let (Some(to), Some(from)) = (&mut self.distance_restraints, distances) {
            to.set_history(from)?;
        }
        if let Some(restraints) = &mut self.orientation_restraints {
            restraints.set_reference(x)?;
            if let Some(from) = orientations {
                restraints.set_history(from)?;
            }
        }
        Ok(())
    }

    /// Number of foreign λ, for [`EnergyData::new`].
    #[must_use]
    pub fn num_foreign_lambda(&self) -> usize {
        self.perturbation.as_ref().map_or(self.num_tempering_states, Perturbation::num_foreign)
    }

    /// Whether steps with energies compute all of dV/dλ and the energies at other λ (the
    /// default), or as upstream's minimizers, which do not set `GMX_FORCE_DHDL`, only the parts
    /// that are not summed over threads there: the mesh, walls, pulling, the dispersion
    /// correction and the constraints. The pairs, the listed interactions and the position
    /// restraints then add nothing, and nothing is added for other λ.
    pub fn set_lambda_derivatives(&mut self, all: bool) {
        if let Some(p) = &mut self.perturbation {
            p.derivatives = all;
        }
    }

    /// Sets λ for the next steps; at the start they are those of the run input. Without
    /// free-energy perturbation they have no effect.
    pub fn set_lambda(&mut self, lambda: &Lambdas) {
        if self.perturbation.is_some() {
            self.lambda = *lambda;
        }
    }

    /// Number of energy groups.
    #[must_use]
    pub fn num_energy_groups(&self) -> usize {
        self.num_energy_groups
    }

    /// The radius of the pair list.
    #[must_use]
    pub fn list_radius(&self) -> f32 {
        self.rlist
    }

    /// Sets the radius of the pair list, for another interval between searches.
    ///
    /// # Errors
    /// `InvalidInput` for a radius shorter than a cut-off.
    pub fn set_list_radius(&mut self, rlist: f32) -> GmxResult<()> {
        check_list_radius(rlist, &self.constants)?;
        self.rlist = rlist;
        self.pairs = None;
        if let Some(vector) = &mut self.vector {
            vector.pairs = None;
        }
        if let Some(gpu) = &mut self.gpu {
            gpu.forget();
        }
        Ok(())
    }

    /// Uses the kernel with vector instructions and lists of pairs of clusters from the next
    /// search on, or the reference kernel. Returns whether there is such a kernel: not with
    /// perturbed interactions, and not for every form of the others or every processor.
    ///
    /// # Errors
    /// Those of the reference kernel for settings that no kernel has.
    pub fn use_vector_kernel(&mut self, wanted: bool) -> GmxResult<bool> {
        self.pairs = None;
        self.vector = None;
        self.gpu = None;
        self.listed_on_card.clear();
        if wanted && self.perturbation.is_none() {
            let reference = ReferenceKernel::new(&self.constants, &self.tables, &self.lj)?;
            let kinds = (reference.coulomb_kernel(), reference.vdw_kernel());
            self.vector = VectorKernel::new(Level::widest(), &self.constants, kinds, &self.lj)
                .map(|kernel| VectorPath { kernel, pairs: None, pruning: None });
        }
        Ok(self.vector.is_some())
    }

    /// Computes short-range forces on a graphics card from the next search on.
    ///
    /// # Errors
    /// `NotImplemented` with perturbed interactions; `InconsistentInput` with several energy
    /// groups; those of [`GpuKernel::new`](gmx_nbnxm::gpu::GpuKernel::new).
    pub fn use_gpu(&mut self, device: &Device) -> GmxResult<()> {
        if self.perturbation.is_some() {
            return Err(unsupported("free-energy perturbation with short-range forces on a card"));
        }
        if self.num_atom_groups() > 1 {
            return Err(GmxError::InconsistentInput(
                "there are no kernels with energy groups for graphics cards".to_owned(),
            ));
        }
        let gpu = GpuPath::new(device, &self.constants, &self.lj)?;
        (self.pairs, self.vector, self.gpu) = (None, None, Some(gpu));
        self.listed_on_card.clear();
        Ok(())
    }

    /// Computes the grid part of PME for charges on the graphics card, too, after
    /// [`Self::use_gpu`].
    ///
    /// # Errors
    /// `InconsistentInput` without short-range forces on the card, without PME for charges, or
    /// with PME for Lennard-Jones interactions; those of [`GpuPme::new`](gmx_pme::gpu::GpuPme::new).
    pub fn use_gpu_for_pme(&mut self, device: &Device) -> GmxResult<()> {
        let refused = |why: &str| Err(GmxError::InconsistentInput(format!("PME on a card: {why}")));
        let Some(gpu) = &mut self.gpu else {
            return refused("short-range forces must be computed there, too");
        };
        let Some(LongRange::Pme(pme)) = &self.long_range else {
            return refused("the system has no PME");
        };
        if self.constants.vdw.type_ == VdwType::Pme
            || self.constants.coulomb.type_ != CoulombType::Ewald
        {
            return refused("Lennard-Jones interactions on a grid are not possible");
        }
        gpu.use_pme(device, pme)
    }

    /// Computes bonds, angles, dihedrals and 1-4 pairs on the graphics card, too, after
    /// [`Self::use_gpu`]. The processor computes the rest of the listed interactions.
    ///
    /// # Errors
    /// `InconsistentInput` without short-range forces on the card, and without such
    /// interactions; those of [`GpuListed::new`](gmx_bonded::gpu::GpuListed::new).
    pub fn use_gpu_for_bonded(&mut self, device: &Device) -> GmxResult<()> {
        let refused = |why: &str| Err(GmxError::InconsistentInput(why.to_owned()));
        let Some(gpu) = &mut self.gpu else {
            return refused(
                "bonded interactions on a card: short-range forces must be computed there, too",
            );
        };
        let functions = gmx_bonded::gpu::functions(&self.top);
        if functions.is_empty() {
            return refused(
                "bonded interactions can not be computed on a card: none of the bonded types \
                 are implemented there",
            );
        }
        let epsfac = self.constants.coulomb.epsfac;
        gpu.use_listed(device, &self.ffparams, epsfac, functions.clone())?;
        self.listed_on_card = functions;
        Ok(())
    }

    /// Uses a shorter list for some steps at a time, which is taken out of that of the search
    /// (dynamic pruning), or not. The reference kernel does not do it.
    ///
    /// # Errors
    /// `InvalidInput` for an interval below one step or a radius below the cut-offs.
    pub fn set_pruning(&mut self, pruning: Option<Pruning>) -> GmxResult<()> {
        if let Some(p) = pruning {
            check_list_radius(p.radius, &self.constants)?;
            if p.interval < 1 {
                return Err(GmxError::InvalidInput("pruning of a pair list needs steps".into()));
            }
        }
        if let Some(vector) = &mut self.vector {
            vector.pruning = pruning;
            vector.pairs = None;
        }
        if let Some(gpu) = &mut self.gpu {
            gpu.pruning = pruning;
            gpu.forget();
        }
        Ok(())
    }

    /// Makes a new pair list when atoms may have come into the cut-off since the last search.
    ///
    /// Positions stay where they are: the list is made for a copy with all atoms in the box.
    fn renew_pairs(&mut self, b: &Matrix3, x: &[RVec]) -> GmxResult<()> {
        let cutoff = self.constants.coulomb.cutoff.max(self.constants.vdw.cutoff);
        let buffer = self.rlist - cutoff;
        let outdated = self.pairs.as_ref().is_some_and(|pairs| {
            let moved = pairs.positions(b, x);
            pairs.is_outdated(b, moved.as_deref().unwrap_or(x), buffer)
        });
        if !outdated {
            return Ok(());
        }
        let mut inside = x.to_vec();
        put_atoms_in_box(self.pbc_type, b, &mut inside, None)?;
        // How often each box vector was added; the last component has only the last vector.
        let shifts = x
            .iter()
            .zip(&inside)
            .map(|(x, inside)| {
                let mut shift = [0; 3];
                let mut dx: RVec = std::array::from_fn(|d| inside[d] - x[d]);
                for m in (0..3).rev() {
                    let n = (dx[m] / b[m][m]).round();
                    shift[m] = n as i32;
                    (0..=m).for_each(|d| dx[d] -= n * b[m][d]);
                }
                shift
            })
            .collect::<Vec<IVec>>();
        if shifts.iter().any(|s| s[0].abs() > 2 || s[1].abs() > 1 || s[2].abs() > 1) {
            return Err(GmxError::SimulationInstability(
                "an atom moved further than a box length since the last pair search".to_owned(),
            ));
        }
        self.search_in_box(b, inside, shifts)
    }

    /// Computes the forces at time `t`, and what `step` asks for (`do_force`).
    ///
    /// With a search the atoms are put into the box first, and in a box that deforms their
    /// velocities `v` corrected; `x` and `v` are not changed otherwise. Check the energy with
    /// [`check_potential_energy`].
    /// `energies` is reset. Without energies its potential terms stay zero, but for those
    /// that come with the forces.
    ///
    /// # Errors
    /// `InconsistentInput` when no search was done before or the numbers of atoms differ,
    /// and those of the parts.
    #[allow(clippy::too_many_arguments)]
    pub fn calculate(
        &mut self,
        step: ForceStep,
        t: f64,
        b: &Matrix3,
        x: &mut [RVec],
        v: Option<&mut [RVec]>,
        energies: &mut EnergyData,
        out: &mut StepForces,
    ) -> GmxResult<()> {
        self.calculate_with_card(step, t, b, x, v, CardForces::default(), energies, out)
    }

    /// Whether the processor computes forces besides those of a card, for which it needs
    /// positions in every step.
    pub(crate) fn has_other_forces(&self) -> bool {
        const NOT_LISTED: u32 = category::CONSTRAINT | category::VIRTUAL_SITE;
        let there = &self.listed_on_card;
        let mut lists = self.top.il.iter().filter(|(f, l)| !l.is_empty() && !there.contains(f));
        let listed = lists.any(|(f, _)| !f.is(NOT_LISTED));
        let mesh = self.long_range.is_some() && self.gpu.as_ref().is_none_or(|g| g.pme.is_none());
        self.gpu.is_none()
            || listed
            || mesh
            || self.surface.is_some()
            || self.walls.is_some()
            || self.field.is_some()
            || self.pull.is_some()
            || !self.vsites.is_empty()
    }

    /// The forces that the last step left on the card.
    pub(crate) fn forces_there(&self) -> GmxResult<ForcesThere<'_>> {
        match &self.gpu {
            Some(gpu) => gpu.forces(),
            None => Err(GmxError::InconsistentInput("there are no forces on a card".to_owned())),
        }
    }

    /// As [`Self::calculate`], with positions that may be on the card and forces that may stay
    /// there. Then `x` is not read unless [`Self::has_other_forces`], and `out.f` has only
    /// the forces of the processor, or nothing without any.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn calculate_with_card(
        &mut self,
        step: ForceStep,
        t: f64,
        b: &Matrix3,
        x: &mut [RVec],
        v: Option<&mut [RVec]>,
        card: CardForces<'_>,
        energies: &mut EnergyData,
        out: &mut StepForces,
    ) -> GmxResult<()> {
        let n = self.charge.len();
        if x.len() != n || energies.num_groups != self.num_energy_groups {
            return Err(bad("forces: another number of atoms or energy groups"));
        }
        if energies.foreign.num_lambda() != self.num_foreign_lambda() {
            return Err(bad("forces: another number of foreign lambda"));
        }
        energies.reset();
        if let Some(pull) = self.pull.as_mut().filter(|p| p.has_constraint()) {
            pull.clear_forces();
        }
        let time = self.cycles.start(Counter::PairSearch);
        if step.search {
            self.search(b, x, v)?;
        } else if self.vector.is_none() && self.gpu.is_none() {
            self.renew_pairs(b, x)?;
        }
        drop(time);
        let others = self.has_other_forces();
        let mut gpu = self.gpu.take();
        let alone = card.stay && !others;
        let result = if let (Some(gpu), true) = (&mut gpu, alone) {
            let _time = self.cycles.start(Counter::LaunchGpu);
            out.f.clear();
            gpu.start(x, card, (self.pbc_type, b), false, &self.charges(b)).map(drop)
        } else {
            self.calculate_after_search(step, t, b, x, gpu.as_mut(), card, energies, out)
        };
        self.gpu = gpu;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn calculate_after_search(
        &mut self,
        step: ForceStep,
        t: f64,
        b: &Matrix3,
        x: &[RVec],
        gpu: Option<&mut GpuPath>,
        card: CardForces<'_>,
        energies: &mut EnergyData,
        out: &mut StepForces,
    ) -> GmxResult<()> {
        let n = self.charge.len();
        let has_card = gpu.is_some();
        let (on_card, pme) = {
            let _time = gpu.as_ref().map(|_| self.cycles.start(Counter::LaunchGpu));
            let sums = step.energy || step.virial;
            match gpu {
                Some(gpu) => {
                    let mesh_there = gpu.pme.is_some();
                    let (pairs, pme) =
                        gpu.start(x, card, (self.pbc_type, b), sums, &self.charges(b))?;
                    let pme = match pme {
                        Some(pme) => MeshForces::Coming(Box::new(pme)),
                        None if mesh_there => MeshForces::Stay,
                        None => MeshForces::Here,
                    };
                    (pairs, pme)
                }
                None => (None, MeshForces::Here),
            }
        };
        let time = self.cycles.start(Counter::Force);
        out.virial = [[0.0; 3]; 3];
        let whole = self.graph.as_ref().map(|g| g.shifted(&self.whole_shifts, b, x));
        let whole = whole.as_deref().unwrap_or(x);
        let dipoles = self.dipoles(whole);
        out.dipole = self.mixed_dipole(&dipoles);
        let pbc = Pbc::new(self.pbc_type, b)?;
        if let Some(restraints) = &mut self.orientation_restraints {
            let iparams = &self.ffparams.iparams;
            energies.term[F::OrientationRestraintDeviations.index()] =
                restraints.prepare(&self.top, iparams, whole, x, Some(&pbc))?;
        }
        if let Some(restraints) = &mut self.distance_restraints {
            restraints.prepare(&self.top, x, Some(&pbc))?;
        }
        // The forces whose virial comes from the shift forces, and the others. One thread does the
        // listed ones, all others and it afterwards the pairs.
        let (mut vector, mut listed) =
            (self.vector.take(), std::mem::replace(&mut self.listed, ListedOutput::new(0, 0)));
        let (of_clusters, listed_result) = self.team.join(
            || match &mut vector {
                Some(vector) => self.short_range_of_clusters(vector, step, b, x).map(Some),
                None => Ok(None),
            },
            || self.listed_forces(step, b, x, &pbc, &mut listed),
        );
        (self.vector, self.listed) = (vector, listed);
        let mut nonbonded = match of_clusters? {
            Some(of_clusters) => of_clusters,
            None if has_card => KernelOutput::new(n, 1),
            None => self.short_range(step, b, x, energies)?,
        };
        let mut fshift = nonbonded.fshift;
        out.f = std::mem::take(&mut nonbonded.f);
        if !has_card {
            add_group_energies(energies, PairEnergy::CoulombShortRange, &nonbonded.coulomb);
            add_group_energies(energies, PairEnergy::LennardJonesShortRange, &nonbonded.vdw);
        }

        let apart = step.virial && self.separate_virial;
        let mut direct = if apart { vec![[0.0; 3]; n] } else { Vec::new() };
        let mut direct_virial = [[0.0; 3]; 3];
        if let Some(walls) = &self.walls {
            let to = WallOutput {
                energies: &mut energies.group_pairs[PairEnergy::LennardJonesShortRange as usize],
                num_groups: self.num_energy_groups,
                f: if apart { &mut direct } else { &mut out.f },
            };
            let types = (&self.atom_type[..], self.perturbation.as_ref().and_then(|p| p.types_b()));
            let (virial, dvdl) =
                walls.calculate(b, x, types, self.lambda[VDW], &self.energy_group, to)?;
            if step.virial {
                direct_virial[2][2] += virial;
            }
            energies.dvdl_linear[VDW] += f64::from(dvdl);
        }

        listed_result?;
        let derivatives = self.perturbation.as_ref().is_none_or(|p| p.derivatives);
        if let Some(p) = self.perturbation.as_ref().filter(|_| step.energy && derivatives) {
            self.listed_at_points(p, b, x, &pbc, energies)?;
        }
        add(&mut out.f, &self.listed.f);
        add(&mut fshift, &self.listed.fshift);
        add_listed_energies(energies, &self.listed);
        if step.energy && derivatives {
            for (sum, dvdl) in energies.dvdl_nonlinear.iter_mut().zip(&self.listed.dvdl) {
                *sum += f64::from(*dvdl);
            }
            if step.virial {
                // Upstream loses it in steps without a virial (F-36).
                energies.dvdl_nonlinear[RESTRAINT] +=
                    f64::from(self.listed.dvdl_position_restraints);
            }
        }

        if apart {
            add(&mut direct, &self.listed.f_restraints);
        }
        if step.virial {
            for d in 0..3 {
                direct_virial[d][d] += self.listed.restraint_virial[d];
            }
        }
        {
            let f = if apart { &mut direct } else { &mut out.f };
            self.long_range_forces(step, b, x, &dipoles, pme, f, &mut direct_virial, energies)?;
            drop(time);
            self.apply_field(t, f);
            if let Some(pull) = self.pull.as_mut().filter(|p| p.has_potential()) {
                let _time = self.cycles.start(Counter::Pull);
                let (masses, lambda) = (&self.masses, self.lambda[RESTRAINT]);
                let mut dvdl = 0.0;
                let energy = pull.potential(masses, &pbc, t, lambda, x, &mut dvdl)?;
                energies.term[F::CenterOfMassPullingEnergy.index()] += energy;
                energies.dvdl_linear[RESTRAINT] += f64::from(dvdl);
                add(&mut direct_virial, &pull.apply_forces(masses, f)?);
            }
        }
        if let Some(dispersion) = self.dispersion.as_ref().filter(|_| step.energy || step.virial) {
            let correction = dispersion.calculate(b, self.lambda[VDW])?;
            if step.energy {
                energies.term[F::DispersionCorrection.index()] = correction.energy;
                energies.term[F::DVvanderWaalsdLambda.index()] += correction.dvdl;
                energies.dvdl_linear[VDW] += f64::from(correction.dvdl);
            }
            if step.virial {
                for d in 0..3 {
                    out.virial[d][d] += correction.virial;
                }
                let pressure = F::PressureDispersionCorrection.index();
                energies.term[pressure] = correction.pressure;
            }
        }

        if let Some(on_card) = on_card {
            let _time = self.cycles.start(Counter::WaitGpu);
            nonbonded.f = std::mem::take(&mut out.f);
            nonbonded.fshift = fshift;
            let mut listed = ListedOutput::new(0, self.num_energy_groups);
            on_card.finish(&mut nonbonded, &mut listed)?;
            out.f = std::mem::take(&mut nonbonded.f);
            fshift = nonbonded.fshift;
            add(&mut fshift, &listed.fshift);
            add_listed_energies(energies, &listed);
            add_group_energies(energies, PairEnergy::CoulombShortRange, &nonbonded.coulomb);
            add_group_energies(energies, PairEnergy::LennardJonesShortRange, &nonbonded.vdw);
        }

        if !self.vsites.is_empty() {
            let _time = self.cycles.start(Counter::VsiteSpread);
            let virial =
                if step.virial { VsiteVirial::Pbc(&mut fshift) } else { VsiteVirial::None };
            self.vsites.spread_forces(x, &mut out.f, virial, Some(&pbc))?;
            if apart {
                let virial = VsiteVirial::NonLinear(&mut direct_virial);
                self.vsites.spread_forces(x, &mut direct, virial, Some(&pbc))?;
            }
        }
        if step.virial {
            calc_vir(&calc_shifts(b), &fshift, None, &mut out.virial)?;
            calc_vir(x, &out.f, None, &mut out.virial)?;
            add(&mut out.virial, &direct_virial);
            add(&mut out.f, &direct);
        }
        if step.energy {
            energies.sum_potential(&self.lambda, self.perturbation.as_ref().map(|p| &p.fep))?;
        }
        Ok(())
    }

    /// `doPairSearch`.
    fn search(&mut self, b: &Matrix3, x: &mut [RVec], v: Option<&mut [RVec]>) -> GmxResult<()> {
        let deforms = self.deform != [[0.0; 3]; 3];
        put_atoms_in_box(self.pbc_type, b, x, v.filter(|_| deforms).map(|v| (&self.deform, v)))?;
        if let Some(graph) = &self.graph {
            self.whole_shifts = graph.shifts(self.pbc_type, b, x)?.0;
        }
        self.search_in_box(b, x.to_vec(), Vec::new())
    }

    /// The number of energy groups of pairs of atoms. If there is only one next to those of the
    /// walls, energies are summed as without groups; otherwise those of the walls stay in the
    /// matrix, without atoms.
    fn num_atom_groups(&self) -> usize {
        let of_walls = if self.walls.is_some() { 2 } else { 0 };
        if self.num_energy_groups - of_walls == 1 { 1 } else { self.num_energy_groups }
    }

    /// Makes the pair list for positions in the box.
    fn search_in_box(&mut self, b: &Matrix3, x: Vec<RVec>, shifts: Vec<IVec>) -> GmxResult<()> {
        let num_atom_groups = self.num_atom_groups();
        let atoms = SearchAtoms {
            has_lj: &self.has_lj,
            has_charge: &self.has_charge,
            exclusions: &self.top.excls,
        };
        if let Some(gpu) = &mut self.gpu {
            let _time = self.cycles.start(Counter::SearchLocal);
            let of = (self.pbc_type, b, self.rlist);
            let atoms = (&self.charge[..], &self.atom_type[..]);
            return gpu.search(&x, of, atoms, &self.top, &self.team);
        }
        if let Some(vector) = &mut self.vector {
            let size = vector.kernel.j_cluster_size();
            let time = self.cycles.start(Counter::GridLocal);
            let grid = ClusterGrid::new(&x, b, size, &self.has_lj, &self.has_charge)?;
            let groups = if num_atom_groups > 1 { &self.energy_group[..] } else { &[] };
            let sorted = vector.kernel.atoms(&grid, &self.charge, &self.atom_type, groups)?;
            drop(time);
            let _time = self.cycles.start(Counter::SearchLocal);
            let old = vector.pairs.take();
            let (mut list, inner, buffers) =
                old.map(|p| (p.list, p.inner, p.buffers)).unwrap_or_default();
            let excls = &self.top.excls;
            let (pbc_type, radius) = (self.pbc_type, self.rlist);
            cluster_pair_lists(&grid, pbc_type, b, radius, excls, &self.team, &mut list)?;
            let atoms = sorted;
            vector.pairs = Some(SearchedClusters { grid, list, inner, buffers, age: 0, atoms });
            return Ok(());
        }
        let _time = self.cycles.start(Counter::SearchLocal);
        let mut list = atom_pair_list(&x, self.pbc_type, b, self.rlist, &atoms)?;
        let perturbed = match &self.perturbation {
            Some(p) => p.take_pairs(
                &mut list,
                &x,
                self.pbc_type,
                b,
                self.rlist,
                &self.top.excls,
                &self.energy_group,
                self.num_atom_groups(),
            )?,
            None => PerturbedList::default(),
        };
        self.pairs = Some(SearchedPairs { list, perturbed, x, b: *b, shifts });
        Ok(())
    }

    pub(crate) fn threads(&self) -> usize {
        self.team.threads()
    }

    /// Uses these threads from now on, for pairs of clusters and PME. Their number does not
    /// change results.
    pub fn set_team(&mut self, team: &Arc<Team>) {
        self.team = Arc::clone(team);
        if let Some(LongRange::Pme(pme)) = &mut self.long_range {
            pme.set_team(team);
        }
    }

    /// Counts times in `cycles` from now on.
    pub fn count_in(&mut self, cycles: &Arc<WallCycles>) {
        self.cycles = Arc::clone(cycles);
        if let Some(LongRange::Pme(pme)) = &mut self.long_range {
            pme.count_in(Arc::clone(cycles));
        }
    }

    /// The dipoles of both states (`calc_mu`).
    fn dipoles(&self, x: &[RVec]) -> [RVec; 2] {
        let of = |charge: &[f32]| {
            let mut mu = [0.0_f64; 3];
            for (x, q) in x.iter().zip(charge) {
                for d in 0..3 {
                    mu[d] += f64::from(q * x[d]);
                }
            }
            mu.map(|m| (m * ENM2DEBYE) as f32)
        };
        let a = of(&self.charge);
        [a, self.perturbation.as_ref().filter(|p| p.charges).map_or(a, |p| of(&p.charge))]
    }

    /// The dipole at the current λ (`reduceAndUpdateMuTot`).
    fn mixed_dipole(&self, [a, b]: &[RVec; 2]) -> RVec {
        if self.perturbation.is_none() {
            return *a;
        }
        let lambda = f64::from(self.lambda[COULOMB]);
        let b_part = |d: usize| f64::from(self.lambda[COULOMB] * b[d]);
        std::array::from_fn(|d| ((1.0 - lambda) * f64::from(a[d]) + b_part(d)) as f32)
    }

    /// The short-range forces of the vector kernel.
    fn short_range_of_clusters(
        &self,
        vector: &mut VectorPath,
        step: ForceStep,
        b: &Matrix3,
        x: &[RVec],
    ) -> GmxResult<KernelOutput> {
        let groups = self.num_atom_groups();
        let pairs = vector.pairs.as_mut().ok_or_else(|| {
            GmxError::InconsistentInput("the first step needs a pair search".to_owned())
        })?;
        {
            let _time = self.cycles.start(Counter::BufferOps);
            pairs.grid.set_positions(x)?;
        }
        let mut out = KernelOutput::new(x.len(), groups);
        let shifts = calc_shifts(b);
        let SearchedClusters { grid, list, inner, buffers, age, atoms } = pairs;
        let team = &*self.team;
        if let Some(pruning) = vector.pruning {
            if *age % pruning.interval == 0 {
                let _time = self.cycles.start(Counter::NonbondedPruning);
                vector.kernel.prune(list, grid, &shifts, pruning.radius, team, inner)?;
            }
            *age += 1;
        }
        let list = if vector.pruning.is_some() { inner } else { list };
        let _time = self.cycles.start(Counter::NonbondedKernel);
        let energy = step.energy || step.virial;
        vector.kernel.run(list, grid, atoms, &shifts, energy, team, buffers, &mut out)?;
        Ok(out)
    }

    fn short_range(
        &self,
        step: ForceStep,
        b: &Matrix3,
        x: &[RVec],
        energies: &mut EnergyData,
    ) -> GmxResult<KernelOutput> {
        let pairs = self.pairs.as_ref().ok_or_else(|| {
            GmxError::InconsistentInput("the first step needs a pair search".to_owned())
        })?;
        let shifted = pairs.positions(b, x);
        let mut out = KernelOutput::new(x.len(), self.num_atom_groups());
        let atoms = KernelAtoms {
            x: shifted.as_deref().unwrap_or(x),
            charge: &self.charge,
            atom_type: &self.atom_type,
            energy_group: &self.energy_group,
        };
        let time = self.cycles.start(Counter::NonbondedKernel);
        ReferenceKernel::new(&self.constants, &self.tables, &self.lj)?.run(
            &pairs.list,
            &atoms,
            &calc_shifts(b),
            step.energy || step.virial,
            &mut out,
        )?;
        drop(time);
        if let Some(p) = &self.perturbation {
            let _time = self.cycles.start(Counter::NonbondedFep);
            p.short_range(
                &pairs.perturbed,
                &self.constants,
                &self.lj,
                atoms.x,
                &self.charge,
                &self.atom_type,
                &calc_shifts(b),
                &self.lambda,
                step,
                &mut out,
                energies,
            )?;
        }
        // The virial of the forces is taken at the positions without shifts.
        for (f, s) in out.f.iter().zip(&pairs.shifts) {
            let to = &mut out.fshift[ivec_to_shift_index(*s) as usize];
            (0..3).for_each(|d| to[d] += f[d]);
        }
        Ok(out)
    }

    fn listed_forces(
        &self,
        step: ForceStep,
        b: &Matrix3,
        x: &[RVec],
        pbc: &Pbc,
        listed: &mut ListedOutput,
    ) -> GmxResult<()> {
        let flavor = match step {
            ForceStep { virial: true, .. } => Flavor::ForcesAndVirialAndEnergy,
            ForceStep { energy: true, .. } => Flavor::ForcesAndEnergy,
            _ => Flavor::Forces,
        };
        let _time = self.cycles.start(Counter::Listed);
        let frame = self.restraint_frame(b, pbc);
        self.listed_setup().calculate(x, Some(pbc), Some(&frame), &self.lambda, flavor, listed)
    }

    /// The energies of listed interactions at other λ.
    fn listed_at_points(
        &self,
        perturbation: &Perturbation,
        b: &Matrix3,
        x: &[RVec],
        pbc: &Pbc,
        energies: &mut EnergyData,
    ) -> GmxResult<()> {
        let _time = self.cycles.go_on(Counter::Listed);
        let (setup, frame) = (self.listed_setup(), self.restraint_frame(b, pbc));
        perturbation.listed_at_points(&setup, x, pbc, &frame, &self.lambda, energies)
    }

    fn restraint_frame<'a>(&'a self, b: &'a Matrix3, pbc: &'a Pbc) -> RestraintFrame<'a> {
        RestraintFrame {
            pbc,
            pbc_type: self.pbc_type,
            box_: b,
            scaling: self.refcoord_scaling,
            com_a: &self.restraint_com[0],
            com_b: &self.restraint_com[1],
            com_group: &[],
        }
    }

    fn listed_setup(&self) -> ListedSetup<'_> {
        ListedSetup {
            ffparams: &self.ffparams,
            top: &self.top,
            charge: &self.charge,
            energy_group: &self.energy_group,
            num_energy_groups: self.num_energy_groups,
            pair_table: Some(&self.pair_table),
            tables: &self.bonded_tables,
            epsfac: self.constants.coulomb.epsfac,
            perturbation: self.perturbation.as_ref().map(Perturbation::listed),
            distance_restraints: self.distance_restraints.as_ref(),
            orientation_restraints: self.orientation_restraints.as_ref(),
            elsewhere: &self.listed_on_card,
        }
    }

    /// What PME on a card needs next to the positions.
    fn charges(&self, b: &Matrix3) -> Charges<'_> {
        Charges {
            q: &self.charge,
            b: self.long_range_box(b),
            beta: self.constants.coulomb.ewald_coeff,
            epsilon_r: self.epsilon_r,
        }
    }

    /// The box of long-range interactions, which walls make longer.
    fn long_range_box(&self, b: &Matrix3) -> Matrix3 {
        let mut long_box = *b;
        if let Some(scale) = self.ewald_box_scale {
            long_box[2].iter_mut().for_each(|c| *c *= scale);
        }
        long_box
    }

    /// `CpuPpLongRangeNonbondeds::calculate`. `on_card` are the forces of the grid for charges, if
    /// a card computes them.
    #[allow(clippy::too_many_arguments)]
    fn long_range_forces(
        &self,
        step: ForceStep,
        b: &Matrix3,
        x: &[RVec],
        dipoles: &[RVec; 2],
        on_card: MeshForces<'_>,
        f: &mut [RVec],
        virial: &mut Matrix3,
        energies: &mut EnergyData,
    ) -> GmxResult<()> {
        let Some(long_range) = &self.long_range else { return Ok(()) };
        let long_box = self.long_range_box(b);
        let (coulomb, vdw) = (&self.constants.coulomb, &self.constants.vdw);
        let wanted = step.energy || step.virial;
        let mut add_virial = |v: [[f64; 3]; 3]| {
            for (to, from) in virial.iter_mut().flatten().zip(v.iter().flatten()) {
                *to += *from as f32;
            }
        };
        let diagonal = |v: [f32; 3]| {
            let mut m = [[0.0; 3]; 3];
            (0..3).for_each(|d| m[d][d] = f64::from(v[d]));
            m
        };
        let (mut correction, mut mesh, mut mesh_lj) = (0.0_f32, 0.0_f32, 0.0_f32);
        let mut dvdl = [0.0_f32; 2];
        let state_b = self.perturbation.as_ref();
        let charge_b = state_b.map_or(&self.charge[..], |p| &p.charge);
        let charge_sums = [self.charge_sum, state_b.map_or(self.charge_sum, |p| p.charge_sum)];
        let (lambda_q, lambda_lj) = (self.lambda[COULOMB], self.lambda[VDW]);
        // Without perturbed charges there is one state for them, and the same for the types.
        let charges: &[&[f32]] = &[&self.charge, charge_b];
        let charges = &charges[..if state_b.is_some_and(|p| p.charges) { 2 } else { 1 }];
        if coulomb.type_ == CoulombType::Ewald {
            let _time = self.cycles.start(Counter::EwaldCorrection);
            if let Some(settings) = &self.surface {
                let (energy, slope, v) = if let [a, state_b] = charges {
                    let charge = [*a, *state_b];
                    dipole_correction_perturbed(
                        x,
                        charge,
                        charge_sums,
                        *dipoles,
                        lambda_q,
                        b,
                        settings,
                        f,
                    )?
                } else {
                    let sum = self.charge_sum;
                    let (energy, v) =
                        dipole_correction(x, &self.charge, sum, dipoles[0], b, settings, f)?;
                    (energy, 0.0, v)
                };
                correction += energy;
                dvdl[0] += slope;
                add_virial(diagonal(v));
            }
            let beta = coulomb.ewald_coeff;
            // As upstream with the box as it is (F-131).
            let (energy, slope, v) =
                charge_correction_perturbed(charge_sums, lambda_q, b, beta, self.epsilon_r)?;
            correction += energy;
            dvdl[0] += slope;
            add_virial(diagonal([v; 3]));
        }
        let _time = self.cycles.start(Counter::PmeMesh);
        match (long_range, on_card) {
            (LongRange::Ewald(kmax), _) => {
                let (b, beta, eps) = (&long_box, coulomb.ewald_coeff, self.epsilon_r);
                let (energy, slope, v) = if state_b.is_some() {
                    let charge = [&self.charge[..], charge_b];
                    ewald_reciprocal_perturbed(x, charge, lambda_q, b, *kmax, beta, eps, f)?
                } else {
                    let (energy, v) = ewald_reciprocal(x, &self.charge, b, *kmax, beta, eps, f)?;
                    (energy, 0.0, v)
                };
                mesh = energy;
                dvdl[0] += slope;
                add_virial(v.map(|row| row.map(f64::from)));
            }
            (LongRange::Pme(_), MeshForces::Stay) => {}
            (LongRange::Pme(_), MeshForces::Coming(on_card)) => {
                let mut states = MeshStates::new(1, lambda_q, wanted);
                states.next_state();
                states.add(on_card.finish(f)?);
                mesh = states.energy();
                add_virial(states.virial);
            }
            (LongRange::Pme(pme), MeshForces::Here) => {
                let atoms = pme.place(x, &long_box)?;
                if coulomb.type_ == CoulombType::Ewald {
                    let (beta, eps) = (coulomb.ewald_coeff, self.epsilon_r);
                    let mut states = MeshStates::new(charges.len(), lambda_q, wanted);
                    while let Some((state, scale)) = states.next_state() {
                        let q = charges[state];
                        states.add(pme.coulomb(&atoms, q, beta, eps, wanted, scale, f)?);
                    }
                    mesh = states.energy();
                    dvdl[0] += states.dvdl();
                    add_virial(states.virial);
                }
                if vdw.type_ == VdwType::Pme {
                    let beta = vdw.ewald_coeff;
                    let of_b = state_b.filter(|p| p.types).map(|p| &p.lj_grid);
                    let parameters = [Some(&self.lj_grid), of_b];
                    let num_states = parameters.iter().flatten().count();
                    let mut states = MeshStates::new(num_states, lambda_lj, wanted);
                    while let Some((state, scale)) = states.next_state() {
                        let Some((c6, sigma)) = parameters[state] else { break };
                        states.add(match self.lj_rule {
                            LjPmeCombination::Geometric => {
                                pme.lennard_jones_geometric(&atoms, c6, beta, wanted, scale, f)?
                            }
                            LjPmeCombination::LorentzBerthelot => pme
                                .lennard_jones_lorentz_berthelot(
                                    &atoms, c6, sigma, beta, wanted, scale, f,
                                )?,
                        });
                    }
                    mesh_lj = states.energy();
                    dvdl[1] += states.dvdl();
                    add_virial(states.virial);
                }
                pme.remove(atoms);
            }
        }
        energies.dvdl_linear[COULOMB] += f64::from(dvdl[0]);
        energies.dvdl_linear[VDW] += f64::from(dvdl[1]);
        energies.term[F::CoulombReciprocalSpace.index()] = mesh + correction;
        energies.term[F::LennardJonesReciprocalSpace.index()] = mesh_lj;
        Ok(())
    }

    /// `ElectricField::calculateForces`. The field has no virial.
    fn apply_field(&self, t: f64, f: &mut [RVec]) {
        let Some(field) = &self.field else { return };
        for (d, component) in field.iter().enumerate() {
            let strength = (FIELDFAC * f64::from(component.at(t as f32))) as f32;
            if strength != 0.0 {
                for (f, q) in f.iter_mut().zip(&self.charge) {
                    f[d] += q * strength;
                }
            }
        }
    }
}

/// The results of the grid for one or both states (`gmx_pme_do`).
struct MeshStates {
    scales: Vec<f32>,
    lambda: f32,
    wanted: bool,
    next: usize,
    energies: [f32; 2],
    /// At the current λ.
    virial: [[f64; 3]; 3],
}

impl MeshStates {
    fn new(num_states: usize, lambda: f32, wanted: bool) -> Self {
        let scales = if num_states > 1 { vec![1.0 - lambda, lambda] } else { vec![1.0] };
        Self { scales, lambda, wanted, next: 0, energies: [0.0; 2], virial: [[0.0; 3]; 3] }
    }

    /// The next state to compute, and the weight of its forces. One without weight is needed
    /// for dV/dλ only.
    fn next_state(&mut self) -> Option<(usize, f32)> {
        while let Some(&scale) = self.scales.get(self.next) {
            self.next += 1;
            if scale != 0.0 || self.wanted {
                return Some((self.next - 1, scale));
            }
        }
        None
    }

    /// Takes the results of the state that was returned last.
    fn add(&mut self, out: Option<MeshOutput>) {
        let Some(out) = out else { return };
        let state = self.next - 1;
        self.energies[state] = out.energy as f32;
        let scale = f64::from(self.scales[state]);
        for (sum, v) in self.virial.iter_mut().flatten().zip(out.virial.iter().flatten()) {
            *sum += scale * v;
        }
    }

    fn energy(&self) -> f32 {
        let [a, b] = self.energies;
        if self.scales.len() == 1 {
            return a;
        }
        let weight = 1.0 - f64::from(self.lambda);
        (weight * f64::from(a) + f64::from(self.lambda * b)) as f32
    }

    fn dvdl(&self) -> f32 {
        if self.scales.len() == 1 { 0.0 } else { self.energies[1] - self.energies[0] }
    }
}

/// Adds the energies of the listed interactions.
fn add_listed_energies(energies: &mut EnergyData, listed: &ListedOutput) {
    for (term, e) in energies.term.iter_mut().zip(&listed.term) {
        *term += e;
    }
    for (pair, e) in [
        (PairEnergy::Coulomb14, &listed.coulomb_14),
        (PairEnergy::LennardJones14, &listed.vdw_14),
        (PairEnergy::CoulombShortRange, &listed.coulomb_nb),
        (PairEnergy::LennardJonesShortRange, &listed.vdw_nb),
    ] {
        add_group_energies(energies, pair, e);
    }
}

/// Adds energies between groups; those of `i` and `j` may stand in either place. `e` can be
/// for fewer groups than there are, the first ones.
fn add_group_energies(energies: &mut EnergyData, pair: PairEnergy, e: &[f32]) {
    let (n, num_from) = (energies.num_groups, e.len().isqrt());
    let to = &mut energies.group_pairs[pair as usize];
    for i in 0..num_from {
        for j in 0..num_from {
            to[i.min(j) * n + i.max(j)] += e[i * num_from + j];
        }
    }
}

/// Refuses a potential energy that is not finite, or in the first step (`initial`) of dynamics more
/// than a million times the kinetic energy of the reference temperature
/// (`checkPotentialEnergyValidity`).
///
/// # Errors
/// `Internal`, with the energies.
pub fn check_potential_energy(
    step: i64,
    initial: bool,
    energies: &EnergyData,
    ir: &InputRec,
) -> GmxResult<()> {
    const FACTOR: f32 = 1e6;
    let term = |f: F| energies.term[f.index()];
    let potential = term(F::PotentialEnergy);
    let dynamics = initial && integrator::is_dynamics(ir.e_i);
    let kinetic = if dynamics { average_kinetic_energy(ir) } else { 0.0 };
    if potential.is_finite() && !(kinetic > 0.0 && potential > FACTOR * kinetic) {
        return Ok(());
    }
    let what = if potential.is_finite() { "extremely high" } else { "not finite" };
    Err(GmxError::Internal(format!(
        "Step {step}: The total potential energy is {potential}, which is {what}. The LJ and \
         electrostatic contributions to the energy are {} and {}, respectively. This can be \
         caused by overlapping interactions in bonded interactions or very large coordinate \
         values. Usually this is caused by a badly- or non-equilibrated initial configuration, \
         incorrect interactions or parameters in the topology.",
        term(F::LennardJonesShortRange),
        term(F::CoulombShortRange)
    )))
}

/// `averageKineticEnergyEstimate`.
fn average_kinetic_energy(ir: &InputRec) -> f32 {
    let (mut coupled, mut uncoupled, mut energy) = (0.0_f32, 0.0_f32, 0.0_f32);
    let opts = &ir.opts;
    for ((&nrdf, &tau), &t) in opts.nrdf.iter().zip(&opts.tau_t).zip(&opts.ref_t) {
        if tau >= 0.0 {
            coupled += nrdf;
            energy = (f64::from(energy) + f64::from(nrdf) * 0.5 * f64::from(t) * BOLTZ) as f32;
        } else {
            uncoupled += nrdf;
        }
    }
    if coupled > uncoupled { energy * (coupled + uncoupled) / coupled } else { 0.0 }
}
