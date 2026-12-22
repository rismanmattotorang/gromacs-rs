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
//! The order is that of upstream on one rank without a GPU: short-range non-bonded, listed,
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
//! Not ported, and refused by [`ForceCalculator::new`]: free-energy perturbation, multiple
//! time steps, walls, pulling, AWH, enforced rotation, P3M, a finite permittivity at the
//! surface (it needs whole molecules), boxes that are not periodic in all dimensions,
//! shells, test-particle insertion, density-guided simulation, QM/MM, Colvars and neural
//! network potentials. Essential dynamics and interactive MD are options of `mdrun`.

use gmx_bonded::distance_restraints::{
    DistanceHistory, DistanceRestraintSettings, DistanceRestraints,
};
use gmx_bonded::listed::{ListedOutput, ListedSetup, coupling};
use gmx_bonded::orientation_restraints::{
    OrientationHistory, OrientationRestraintSettings, OrientationRestraints,
};
use gmx_bonded::pairs::PairTable;
use gmx_bonded::posres::{RefCoordScaling, RestraintFrame};
use gmx_bonded::{BondedTables, Flavor};
use gmx_constraints::vsite::{VirtualSites, VsiteVirial};
use gmx_core::pbc::{Pbc, PbcType, calc_shifts, ivec_to_shift_index, put_atoms_in_box};
use gmx_core::units::{BOLTZ, ENM2DEBYE, FIELDFAC};
use gmx_core::{GmxError, GmxResult, IVec, Matrix3, RVec};
use gmx_io::kvt::{KvtObject, KvtValue};
use gmx_io::tpr::InputRec;
use gmx_nbnxm::constants::{
    CoulombType, LjPmeCombination, Modifier, NonbondedSettings, VdwType, nonbonded_parameters,
};
use gmx_nbnxm::dispersion::{DispersionCorrection, DispersionCorrectionType, DispersionSettings};
use gmx_nbnxm::kernel_ref::{KernelAtoms, KernelOutput, LjParameters, PairList, ReferenceKernel};
use gmx_nbnxm::pairlist::{SearchAtoms, atom_pair_list};
use gmx_nbnxm::{EwaldTables, InteractionConstants};
use gmx_pme::ewald::{
    DipoleSettings, Geometry, charge_correction, dipole_correction, ewald_reciprocal,
};
use gmx_pme::pme::{Pme, lj_coefficients};
use gmx_topology::mtop::AtomGroupType;
use gmx_topology::whole::{MoleculeGraph, shifted};
use gmx_topology::{
    FfParams, IParams, InteractionFunction as F, LocalTopology, Mtop, ParticleType,
};

use crate::energy::data::{EnergyData, PairEnergy};
use crate::energy::integrator;
use crate::leapfrog::bad;
use crate::virial::calc_vir;

/// What a step needs besides the forces (`StepWorkload`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ForceStep {
    /// Put the atoms into the box and make a new pair list first.
    pub search: bool,
    /// Compute the virial.
    pub virial: bool,
    /// Compute the energies.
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

/// A pair list, and what tells how long it holds.
#[derive(Debug, Clone)]
struct SearchedPairs {
    list: PairList,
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

/// Everything about a system that its forces depend on, but for positions and box
/// (`t_forcerec`).
#[derive(Debug, Clone)]
pub struct ForceCalculator {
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
    vsites: VirtualSites,
    refcoord_scaling: RefCoordScaling,
    restraint_com: [Vec<RVec>; 2],
    field: Option<[FieldComponent; 3]>,
    /// Some forces have a virial of their own (`haveDirectVirialContributions`).
    separate_virial: bool,
    pairs: Option<SearchedPairs>,
    listed: ListedOutput,
    distance_restraints: Option<DistanceRestraints>,
    orientation_restraints: Option<OrientationRestraints>,
    /// The bonds of all molecules, to make them whole for orientation restraints, and the
    /// shifts that do so, which stay the same from one pair search to the next.
    graph: Option<MoleculeGraph>,
    whole_shifts: Vec<IVec>,
}

pub(crate) fn unsupported(what: &str) -> GmxError {
    GmxError::NotImplemented(format!("{what} is not implemented"))
}

fn is_active(params: &KvtObject, module: &str) -> bool {
    matches!(params.get_path(&["applied-forces", module, "active"]), Some(KvtValue::Bool(true)))
}

fn check_list_radius(rlist: f32, constants: &InteractionConstants) -> GmxResult<()> {
    if rlist >= constants.coulomb.cutoff.max(constants.vdw.cutoff) {
        return Ok(());
    }
    Err(bad("the radius of the pair list is shorter than a cut-off"))
}

/// Refuses what the module does not have.
fn check_supported(ir: &InputRec, mtop: &Mtop) -> GmxResult<()> {
    let params = &ir.params;
    for (used, what) in [
        (ir.efep != 0, "free-energy perturbation of the forces"),
        (ir.use_mts, "a multiple time step"),
        (ir.nwall != 0, "an interaction with walls"),
        (ir.pull, "pulling"),
        (ir.do_awh, "AWH"),
        (ir.rot, "enforced rotation"),
        (ir.coulombtype == 5, "P3M"),
        (ir.opts.egp_flags.iter().any(|&f| f != 0), "an energy-group exclusion"),
        (ir.implicit_solvent, "implicit solvent"),
        (is_active(params, "density-guided-simulation"), "density-guided simulation"),
        (is_active(params, "qmmm-cp2k") || ir.qmmm, "QM/MM"),
        (is_active(params, "colvars"), "Colvars"),
        (is_active(params, "nnpot"), "a neural network potential"),
        (matches!(ir.e_i, integrator::TPI | integrator::TPIC), "test-particle insertion"),
        (mtop.atoms().any(|a| a.atom.ptype == ParticleType::Shell), "a shell particle"),
        ((mtop.ffparams.reppow - 12.0).abs() > 1e-10, "a repulsion power other than 12"),
        // `grompp` wants walls for the others.
        (ir.pbc_type != 0, "a box that is not periodic in all dimensions"),
        (mtop.ffparams.functype.first() == Some(&F::BuckinghamShortRange), "Buckingham"),
    ] {
        if used {
            return Err(unsupported(what));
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
    /// `NotImplemented` for what the module description names and for tabulated bonded
    /// interactions; `InvalidInput` or `InconsistentInput` for settings and topologies that
    /// make no sense.
    pub fn new(ir: &InputRec, mtop: &Mtop, x: &[RVec]) -> GmxResult<Self> {
        check_supported(ir, mtop)?;
        for (ftype, what) in [
            (F::TabulatedBonds, "a tabulated bonded interaction"),
            (F::TabulatedBondsNoCoupling, "a tabulated bonded interaction"),
            (F::TabulatedAngles, "a tabulated bonded interaction"),
            (F::TabulatedDihedrals, "a tabulated bonded interaction"),
        ] {
            if mtop.ftype_count(ftype) > 0 {
                return Err(unsupported(what));
            }
        }
        let top = LocalTopology::generate(mtop, false)?;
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
        let has_lj = atom_type
            .iter()
            .map(|&t| nbfp[2 * num_types * t as usize..][..2 * num_types].iter().any(|&c| c != 0.0))
            .collect();
        let lj_rule = if ir.ljpme_combination_rule == 1 {
            LjPmeCombination::LorentzBerthelot
        } else {
            LjPmeCombination::Geometric
        };
        let mut lj_grid = (Vec::new(), Vec::new());
        if lj_pme {
            for &t in &atom_type {
                let own = mtop.ffparams.iparams.get(t as usize * (num_types + 1));
                let Some(IParams::Lj { c6, c12 }) = own else {
                    return Err(bad("an atom type without Lennard-Jones parameters"));
                };
                let (c6, sigma) = lj_coefficients(*c6, *c12);
                lj_grid.0.push(c6);
                lj_grid.1.push(sigma);
            }
        }
        let grid = [ir.nkx, ir.nky, ir.nkz].map(|n| usize::try_from(n).unwrap_or(0));
        let long_range = if ir.coulombtype == 4 {
            if lj_pme {
                return Err(unsupported("Lennard-Jones PME with plain Ewald summation"));
            }
            Some(LongRange::Ewald(grid))
        } else if ewald || lj_pme {
            let order = usize::try_from(ir.pme_order).unwrap_or(0);
            Some(LongRange::Pme(Box::new(Pme::new(grid, order)?)))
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
        });
        let kind = DispersionCorrectionType::from_i32(ir.e_disp_corr)?;
        let dispersion = if kind == DispersionCorrectionType::No {
            None
        } else {
            let settings = DispersionSettings {
                kind,
                pme_rule: lj_rule,
                perturbed: false,
                test_particle: false,
            };
            Some(DispersionCorrection::new(mtop, &settings, &constants.vdw)?)
        };
        let field = electric_field(&ir.params);
        let restraints = mtop.ftype_count(F::PositionRestraints)
            + mtop.ftype_count(F::FlatBottomedPositionRestraints);
        Ok(Self {
            deform: ir.deform,
            energy_group,
            num_energy_groups,
            has_lj,
            has_charge: charge.iter().map(|&q| q != 0.0).collect(),
            tables: EwaldTables::new(&constants, ir.rlist, ir.tabext, false)?,
            lj: LjParameters::new(nbfp, lj_pme.then_some(lj_rule))?,
            constants,
            rlist: ir.rlist,
            pair_table: PairTable::plain(ir.rlist + ir.tabext, mtop.ffparams.reppow)?,
            bonded_tables: BondedTables::default(),
            separate_virial: long_range.is_some() || restraints > 0 || field.is_some(),
            long_range,
            lj_grid,
            lj_rule,
            charge_sum: charge.iter().map(|&q| f64::from(q)).sum(),
            epsilon_r: ir.epsilon_r,
            surface,
            dispersion,
            vsites: VirtualSites::new(&top.il, &mtop.ffparams.iparams, n)?,
            refcoord_scaling: RefCoordScaling::from_i32(ir.refcoord_scaling)
                .ok_or_else(|| bad("the scaling of reference coordinates is unknown"))?,
            restraint_com: [ir.posres_com.clone(), ir.posres_com_b.clone()],
            field,
            pairs: None,
            listed: ListedOutput::new(n, num_energy_groups),
            distance_restraints: distance_restraints(ir, mtop)?,
            orientation_restraints,
            graph,
            whole_shifts: Vec::new(),
            top,
            ffparams: mtop.ffparams.clone(),
            charge,
            atom_type,
        })
    }

    /// The topology of all molecules with global atom numbers.
    #[must_use]
    pub fn topology(&self) -> &LocalTopology {
        &self.top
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
        put_atoms_in_box(PbcType::Xyz, b, &mut inside, None)?;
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
        let n = self.charge.len();
        if x.len() != n || energies.num_groups != self.num_energy_groups {
            return Err(bad("forces: another number of atoms or energy groups"));
        }
        energies.reset();
        if step.search {
            self.search(b, x, v)?;
        } else {
            self.renew_pairs(b, x)?;
        }
        let x = &*x;
        out.virial = [[0.0; 3]; 3];
        let whole = self.graph.as_ref().map(|_| shifted(&self.whole_shifts, b, x));
        let whole = whole.as_deref().unwrap_or(x);
        out.dipole = self.dipole(whole);
        // The forces whose virial comes from the shift forces, and the others.
        let mut nonbonded = self.short_range(step, b, x)?;
        let mut fshift = nonbonded.fshift;
        out.f = std::mem::take(&mut nonbonded.f);
        add_group_energies(energies, PairEnergy::CoulombShortRange, &nonbonded.coulomb);
        add_group_energies(energies, PairEnergy::LennardJonesShortRange, &nonbonded.vdw);

        let pbc = Pbc::new(PbcType::Xyz, b)?;
        if let Some(restraints) = &mut self.orientation_restraints {
            let iparams = &self.ffparams.iparams;
            energies.term[F::OrientationRestraintDeviations.index()] =
                restraints.prepare(&self.top, iparams, whole, x, Some(&pbc))?;
        }
        if let Some(restraints) = &mut self.distance_restraints {
            restraints.prepare(&self.top, x, Some(&pbc))?;
        }
        self.listed_forces(step, b, x, &pbc)?;
        add(&mut out.f, &self.listed.f);
        add(&mut fshift, &self.listed.fshift);
        for (term, e) in energies.term.iter_mut().zip(&self.listed.term) {
            *term += e;
        }
        for (pair, e) in [
            (PairEnergy::Coulomb14, &self.listed.coulomb_14),
            (PairEnergy::LennardJones14, &self.listed.vdw_14),
            (PairEnergy::CoulombShortRange, &self.listed.coulomb_nb),
            (PairEnergy::LennardJonesShortRange, &self.listed.vdw_nb),
        ] {
            add_group_energies(energies, pair, e);
        }

        let apart = step.virial && self.separate_virial;
        let mut direct = if apart { self.listed.f_restraints.clone() } else { Vec::new() };
        let mut direct_virial = [[0.0; 3]; 3];
        if step.virial {
            for d in 0..3 {
                direct_virial[d][d] += self.listed.restraint_virial[d];
            }
        }
        {
            let f = if apart { &mut direct } else { &mut out.f };
            self.long_range_forces(step, b, x, out.dipole, f, &mut direct_virial, energies)?;
            self.apply_field(t, f);
        }
        if let Some(dispersion) = self.dispersion.as_ref().filter(|_| step.energy || step.virial) {
            let correction = dispersion.calculate(b, 0.0)?;
            if step.energy {
                energies.term[F::DispersionCorrection.index()] = correction.energy;
            }
            if step.virial {
                for d in 0..3 {
                    out.virial[d][d] += correction.virial;
                }
                let pressure = F::PressureDispersionCorrection.index();
                energies.term[pressure] = correction.pressure;
            }
        }

        if !self.vsites.is_empty() {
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
            energies.sum_potential(&[0.0; coupling::COUNT], None)?;
        }
        Ok(())
    }

    /// `doPairSearch`.
    fn search(&mut self, b: &Matrix3, x: &mut [RVec], v: Option<&mut [RVec]>) -> GmxResult<()> {
        let deforms = self.deform != [[0.0; 3]; 3];
        put_atoms_in_box(PbcType::Xyz, b, x, v.filter(|_| deforms).map(|v| (&self.deform, v)))?;
        if let Some(graph) = &self.graph {
            self.whole_shifts = graph.shifts(PbcType::Xyz, b, x)?.0;
        }
        self.search_in_box(b, x.to_vec(), Vec::new())
    }

    /// Makes the pair list for positions in the box.
    fn search_in_box(&mut self, b: &Matrix3, x: Vec<RVec>, shifts: Vec<IVec>) -> GmxResult<()> {
        let atoms = SearchAtoms {
            has_lj: &self.has_lj,
            has_charge: &self.has_charge,
            exclusions: &self.top.excls,
        };
        let list = atom_pair_list(&x, PbcType::Xyz, b, self.rlist, &atoms)?;
        self.pairs = Some(SearchedPairs { list, x, b: *b, shifts });
        Ok(())
    }

    /// `calc_mu`.
    fn dipole(&self, x: &[RVec]) -> RVec {
        let mut mu = [0.0_f64; 3];
        for (x, q) in x.iter().zip(&self.charge) {
            for d in 0..3 {
                mu[d] += f64::from(q * x[d]);
            }
        }
        mu.map(|m| (m * ENM2DEBYE) as f32)
    }

    fn short_range(&self, step: ForceStep, b: &Matrix3, x: &[RVec]) -> GmxResult<KernelOutput> {
        let pairs = self.pairs.as_ref().ok_or_else(|| {
            GmxError::InconsistentInput("the first step needs a pair search".to_owned())
        })?;
        let shifted = pairs.positions(b, x);
        let mut out = KernelOutput::new(x.len(), self.num_energy_groups);
        let atoms = KernelAtoms {
            x: shifted.as_deref().unwrap_or(x),
            charge: &self.charge,
            atom_type: &self.atom_type,
            energy_group: &self.energy_group,
        };
        ReferenceKernel::new(&self.constants, &self.tables, &self.lj)?.run(
            &pairs.list,
            &atoms,
            &calc_shifts(b),
            step.energy || step.virial,
            &mut out,
        )?;
        // The virial of the forces is taken at the positions without shifts.
        for (f, s) in out.f.iter().zip(&pairs.shifts) {
            let to = &mut out.fshift[ivec_to_shift_index(*s) as usize];
            (0..3).for_each(|d| to[d] += f[d]);
        }
        Ok(out)
    }

    fn listed_forces(
        &mut self,
        step: ForceStep,
        b: &Matrix3,
        x: &[RVec],
        pbc: &Pbc,
    ) -> GmxResult<()> {
        let flavor = match step {
            ForceStep { virial: true, .. } => Flavor::ForcesAndVirialAndEnergy,
            ForceStep { energy: true, .. } => Flavor::ForcesAndEnergy,
            _ => Flavor::Forces,
        };
        let frame = RestraintFrame {
            pbc,
            pbc_type: PbcType::Xyz,
            box_: b,
            scaling: self.refcoord_scaling,
            com_a: &self.restraint_com[0],
            com_b: &self.restraint_com[1],
            com_group: &[],
        };
        ListedSetup {
            ffparams: &self.ffparams,
            top: &self.top,
            charge: &self.charge,
            energy_group: &self.energy_group,
            num_energy_groups: self.num_energy_groups,
            pair_table: Some(&self.pair_table),
            tables: &self.bonded_tables,
            epsfac: self.constants.coulomb.epsfac,
            perturbation: None,
            distance_restraints: self.distance_restraints.as_ref(),
            orientation_restraints: self.orientation_restraints.as_ref(),
        }
        .calculate(
            x,
            Some(pbc),
            Some(&frame),
            &[0.0; coupling::COUNT],
            flavor,
            &mut self.listed,
        )
    }

    /// `CpuPpLongRangeNonbondeds::calculate`.
    #[allow(clippy::too_many_arguments)]
    fn long_range_forces(
        &self,
        step: ForceStep,
        b: &Matrix3,
        x: &[RVec],
        dipole: RVec,
        f: &mut [RVec],
        virial: &mut Matrix3,
        energies: &mut EnergyData,
    ) -> GmxResult<()> {
        let Some(long_range) = &self.long_range else { return Ok(()) };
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
        if coulomb.type_ == CoulombType::Ewald {
            if let Some(settings) = &self.surface {
                let (energy, v) = dipole_correction(
                    x,
                    &self.charge,
                    self.charge_sum,
                    dipole,
                    b,
                    settings,
                    1.0,
                    f,
                )?;
                correction += energy;
                add_virial(diagonal(v));
            }
            let (energy, v) =
                charge_correction(self.charge_sum, b, coulomb.ewald_coeff, self.epsilon_r)?;
            correction += energy;
            add_virial(diagonal([v; 3]));
        }
        match long_range {
            LongRange::Ewald(kmax) => {
                let beta = coulomb.ewald_coeff;
                let (energy, v) =
                    ewald_reciprocal(x, &self.charge, b, *kmax, beta, self.epsilon_r, f)?;
                mesh = energy;
                add_virial(v.map(|row| row.map(f64::from)));
            }
            LongRange::Pme(pme) => {
                let atoms = pme.place(x, b)?;
                if coulomb.type_ == CoulombType::Ewald {
                    let (beta, eps) = (coulomb.ewald_coeff, self.epsilon_r);
                    let out = pme.coulomb(&atoms, &self.charge, beta, eps, wanted, 1.0, f)?;
                    if let Some(out) = out {
                        mesh = out.energy as f32;
                        add_virial(out.virial);
                    }
                }
                if vdw.type_ == VdwType::Pme {
                    let ((c6, sigma), beta) = (&self.lj_grid, vdw.ewald_coeff);
                    let out = match self.lj_rule {
                        LjPmeCombination::Geometric => {
                            pme.lennard_jones_geometric(&atoms, c6, beta, wanted, 1.0, f)?
                        }
                        LjPmeCombination::LorentzBerthelot => pme.lennard_jones_lorentz_berthelot(
                            &atoms, c6, sigma, beta, wanted, 1.0, f,
                        )?,
                    };
                    if let Some(out) = out {
                        mesh_lj = out.energy as f32;
                        add_virial(out.virial);
                    }
                }
            }
        }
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

/// Adds energies between groups; those of `i` and `j` may stand in either place.
fn add_group_energies(energies: &mut EnergyData, pair: PairEnergy, e: &[f32]) {
    let n = energies.num_groups;
    let to = &mut energies.group_pairs[pair as usize];
    for i in 0..n {
        for j in 0..n {
            to[i.min(j) * n + i.max(j)] += e[i * n + j];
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
