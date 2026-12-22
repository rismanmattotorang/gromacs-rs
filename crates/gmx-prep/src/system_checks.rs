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
// Ported from: src/gromacs/gmxpreprocess/grompp.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/topio.cpp @ ee69e670
// Ported from: src/gromacs/topology/mtop_util.cpp @ ee69e670
//! Whether the topology, the coordinates and the run parameters go together.
//!
//! These checks come in groups, at different points of the preparation: [`check_start`]
//! (`double_check`) once there are coordinates, [`check_topology`] once the interactions have
//! their parameters, and [`check_groups`] (`triple_check`) once the atoms have their groups.
//!
//! # Differences from GROMACS
//! * The environment variable `GMX_LJCOMB_TOL` has no effect.

use std::path::Path;

use gmx_constraints::vsite::check_vsite_hierarchy;
use gmx_core::math::norm2;
use gmx_core::pbc::{Pbc, PbcType, check_box, max_cutoff2};
use gmx_core::units::BOLTZ;
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_integrate::pull::PullGeometry;
use gmx_io::ctext::{fmt_f, format_exp};
use gmx_io::tpr::InputRec;
use gmx_topology::ifunc::{ALL_INTERACTION_FUNCTIONS, category};
use gmx_topology::mtop::AtomGroupType;
use gmx_topology::{
    Atom, IParams, InteractionFunction, InteractionLists, MolType, Mtop, ParticleType,
};

use crate::groups::free_dimensions;
use crate::mdp::general;
use crate::parameter_checks::{
    OutputControl, barostat, com_mode, coulomb, deforms_box, integrator, is_andersen,
    is_full_electrostatics, is_molecular_dynamics, is_stochastic, pbc, thermostat, vdw,
};
use crate::pulling::geometry_name;
use crate::run_parameters::{
    BAROSTATS, COULOMB_TYPES, INTEGRATORS, LAMBDAS, THERMOSTATS, is_dynamics,
};
use crate::types::Molecule;
use crate::warnings::Warnings;

const LINCS: i32 = 0;
const SHAKE: i32 = 1;
const VERLET: i32 = 0;
const GAPSYS: i32 = 1;
const LORENTZ_BERTHELOT: i32 = 1;

/// The name of a choice.
fn name<'a>(names: &[&'a str], i: i32) -> &'a str {
    usize::try_from(i).ok().and_then(|i| names.get(i)).copied().unwrap_or("undefined")
}

fn missing(what: &str) -> GmxError {
    GmxError::InvalidInput(format!("The topology refers to {what} that does not exist"))
}

/// `EI_ENERGY_MINIMIZATION`
pub(crate) fn is_minimization(integrator: i32) -> bool {
    matches!(integrator, integrator::STEEP | integrator::CG | integrator::LBFGS)
}

/// The kind of periodicity that a number stands for.
pub(crate) fn periodicity(pbc_type: i32) -> PbcType {
    match pbc_type {
        pbc::XYZ => PbcType::Xyz,
        pbc::NO => PbcType::No,
        pbc::XY => PbcType::XY,
        pbc::SCREW => PbcType::Screw,
        _ => PbcType::Unset,
    }
}

/// Whether an atom differs between the states (`PERTURBED`).
fn is_perturbed(a: &Atom) -> bool {
    a.m_b != a.m || a.q_b != a.q || a.type_b != a.type_
}

/// The molecule types of the blocks, with the number of molecules.
fn blocks(mtop: &Mtop) -> impl Iterator<Item = (&MolType, i32)> {
    mtop.molblock.iter().filter_map(|b| {
        let kind = usize::try_from(b.type_).ok().and_then(|t| mtop.moltype.get(t))?;
        Some((kind, b.nmol))
    })
}

/// The number of interactions of a function in the whole system (`nint_ftype`).
pub(crate) fn count_interactions(
    mtop: &Mtop,
    molecules: &[Molecule],
    function: InteractionFunction,
) -> usize {
    let of_block = |b: &gmx_topology::MolBlock| {
        let kind = usize::try_from(b.type_).ok().and_then(|t| molecules.get(t));
        let n = kind.map_or(0, |m| m.interactions[function].list.len());
        n * usize::try_from(b.nmol).unwrap_or(0)
    };
    mtop.molblock.iter().map(of_block).sum()
}

/// Checks the box, and the parameters that matter only with constraints (`double_check`).
/// `normal` says whether there are constraints other than SETTLE, `any` whether there are any.
pub fn check_start(ir: &mut InputRec, b: &Matrix3, normal: bool, any: bool, w: &mut Warnings) {
    let pbc_type = periodicity(ir.pbc_type);
    if let Some(text) = check_box(pbc_type, b) {
        w.error(text);
    }
    if normal && ir.e_constr_alg == SHAKE && ir.shake_tol <= 0.0 {
        let tolerance = general(f64::from(ir.shake_tol));
        w.error(format!("ERROR: shake-tol must be > 0 instead of {tolerance}\n"));
    }
    if normal && ir.e_constr_alg == LINCS {
        if ir.e_i == integrator::MD && ir.etc == thermostat::NO && ir.n_lincs_iter == 1 {
            w.note("For energy conservation with LINCS, lincs_iter should be 2 or larger.\n");
        }
        if matches!(ir.e_i, integrator::CG | integrator::LBFGS) && ir.n_proj_order < 8 {
            w.note(format!(
                "For accurate {} with LINCS constraints, lincs-order should be 8 or more.",
                name(&INTEGRATORS, ir.e_i)
            ));
        }
        if ir.epc == barostat::MTTK {
            w.error("MTTK not compatible with lincs -- use shake instead.");
        }
    }
    if any && ir.epc == barostat::MTTK {
        w.error("Constraints are not implemented with MTTK pressure control.");
    }
    if ir.lincs_warn_angle > 90.0 {
        w.warning("lincs-warnangle can not be larger than 90 degrees, setting it to 90.\n");
        ir.lincs_warn_angle = 90.0;
    }
    if ir.pbc_type != pbc::NO {
        if ir.nstlist == 0 {
            w.warning(
                "With nstlist=0 atoms are only put into the box at step 0, therefore drifting \
                 atoms might cause the simulation to crash.",
            );
        }
        if ir.rlist * ir.rlist >= max_cutoff2(pbc_type, b) {
            w.error(
                "ERROR: The cut-off length is longer than half the shortest box vector or longer \
                 than the smallest box diagonal element. Increase the box size or decrease \
                 rlist.\n",
            );
        }
    }
}

/// The number of internal degrees of freedom of a molecule (`nrdf_internal`).
fn internal_degrees_of_freedom(atoms: &[Atom]) -> usize {
    // Virtual sites may not be known as such yet, but they have no mass.
    let has_mass =
        |a: &&Atom| matches!(a.ptype, ParticleType::Atom | ParticleType::Nucleus) && a.m > 0.0;
    match atoms.iter().filter(has_mass).count() {
        0 | 1 => 0,
        2 => 1,
        n => 3 * n - 6,
    }
}

/// The number of constraints in the system; warns if a molecule has more of them than it has
/// degrees of freedom (`count_constraints`).
pub(crate) fn count_constraints(mtop: &Mtop, molecules: &[Molecule], w: &mut Warnings) -> usize {
    let mut count = 0;
    for block in &mtop.molblock {
        let kind = usize::try_from(block.type_).ok().and_then(|t| molecules.get(t));
        let Some(molecule) = kind else { continue };
        let of_function = |f: &InteractionFunction| {
            let n = molecule.interactions[*f].list.len();
            match f {
                InteractionFunction::Settle => 3 * n,
                f if f.is(category::CONSTRAINT) => n,
                _ => 0,
            }
        };
        let in_molecule: usize = ALL_INTERACTION_FUNCTIONS.iter().map(of_function).sum();
        let degrees = internal_degrees_of_freedom(&molecule.atoms.atom);
        if in_molecule > degrees {
            w.warning(format!(
                "Molecule type '{}' has {in_molecule} constraints.\nFor stability and efficiency \
                 there should not be more constraints than internal number of degrees of freedom: \
                 {degrees}.\n",
                molecule.name
            ));
        }
        count += in_molecule * usize::try_from(block.nmol).unwrap_or(0);
    }
    count
}

/// With shells, energies are needed at every step (`check_shells_inputrec`).
pub(crate) fn check_shells(mtop: &Mtop, output: &mut OutputControl, w: &mut Warnings) {
    let is_shell = |a: &&Atom| matches!(a.ptype, ParticleType::Shell | ParticleType::Bond);
    let of_block = |(kind, n): (&MolType, i32)| {
        kind.atoms.atom.iter().filter(is_shell).count() * usize::try_from(n).unwrap_or(0)
    };
    let shells: usize = blocks(mtop).map(of_block).sum();
    if shells > 0 && output.nstcalcenergy != 1 {
        w.set_position(Path::new("unknown"), None);
        w.warning(format!(
            "There are {shells} shells, changing nstcalcenergy from {} to 1",
            output.nstcalcenergy
        ));
        output.nstcalcenergy = 1;
    }
}

/// Atoms must have a mass, virtual sites must not (`check_mol`).
fn check_masses(mtop: &Mtop, w: &mut Warnings) -> GmxResult<()> {
    for (kind, _) in blocks(mtop) {
        for (i, a) in kind.atoms.atom.iter().enumerate() {
            let is_atom = matches!(a.ptype, ParticleType::Atom | ParticleType::Nucleus);
            let without_mass = is_atom && (a.m <= 0.0 || a.m_b <= 0.0);
            let massive_site = a.ptype == ParticleType::VSite && (a.m != 0.0 || a.m_b != 0.0);
            if !(without_mass || massive_site) {
                continue;
            }
            let residue = usize::try_from(a.resind).ok().and_then(|r| kind.atoms.resinfo.get(r));
            let residue = residue.ok_or_else(|| missing("a residue"))?;
            let (what, has, more) = if without_mass {
                ("atom", "has mass", "")
            } else {
                ("virtual site", "has non-zero mass", "     Check your topology.\n")
            };
            w.error(format!(
                "{what} {} (Res {}-{}) {has} {} (state A) / {} (state B)\n{more}",
                kind.atoms.atomname.get(i).map_or("", String::as_str),
                residue.name,
                residue.nr,
                general(f64::from(a.m)),
                general(f64::from(a.m_b)),
            ));
        }
    }
    Ok(())
}

/// The coefficients of a dihedral of type 3 normally have the sum zero (`checkRBDihedralSum`).
fn check_dihedral_sums(mtop: &Mtop, ir: &InputRec, w: &mut Warnings) {
    use InteractionFunction::RyckaertBellemansDihedrals;
    const TOLERANCE: f32 = 0.01;
    let sum = |c: &[f32]| c.iter().fold(0.0, |s, c| s + f64::from(*c)) as f32;
    // The number of types, and the first.
    let mut not_zero = (0, None);
    let mut different = (0, None);
    for (i, parameters) in mtop.ffparams.iparams.iter().enumerate() {
        let IParams::RyckaertBellemans { rbc_a, rbc_b } = parameters else { continue };
        if mtop.ffparams.functype.get(i) != Some(&RyckaertBellemansDihedrals) {
            continue;
        }
        let (a, b) = (sum(rbc_a), sum(rbc_b));
        if (a - b).abs() > TOLERANCE {
            different = (different.0 + 1, different.1.or(Some(i)));
        }
        if a.abs() > TOLERANCE || b.abs() > TOLERANCE {
            not_zero = (not_zero.0 + 1, not_zero.1.or(Some(i)));
        }
    }
    let text = |(count, first): (i32, Option<usize>), what: &str| {
        let first = first.and_then(|f| i32::try_from(f).ok());
        let found = mtop.moltype.iter().find_map(|kind| {
            let mut entries = kind.ilist[RyckaertBellemansDihedrals].entries(4);
            let (_, atoms) = entries.find(|(t, _)| Some(*t) == first)?;
            // The numbers count from zero here, unlike everywhere else.
            Some(format!(
                "First such dihedral in molecule {}, involving atoms {} {} {} {}",
                kind.name, atoms[0], atoms[1], atoms[2], atoms[3]
            ))
        });
        format!(
            "{count} dihedrals with function type 3 (Ryckaert-Bellemans or Fourier) have \
             coefficients {what}\n{}",
            found.unwrap_or_default()
        )
    };
    if not_zero.0 > 0 {
        w.note(text(
            not_zero,
            "that do not sum to zero. This does not affect the simulation and can be ignored, \
             unless you are comparing potential energy values with other force field ports and/or \
             MD software.",
        ));
    }
    if different.0 > 0 && ir.efep != 0 {
        w.warning(text(
            different,
            "whose sums do not match in state A and B. This could introduce an undesired offset \
             in dHdl values.",
        ));
    }
}

/// `haveFepPerturbedMassesInSettles`
fn settles_change_mass(mtop: &Mtop) -> GmxResult<bool> {
    for kind in &mtop.moltype {
        for (_, atoms) in kind.ilist[InteractionFunction::Settle].entries(3) {
            for a in atoms {
                let a = usize::try_from(*a).ok().and_then(|a| kind.atoms.atom.get(a));
                let a = a.ok_or_else(|| missing("an atom"))?;
                if a.m != a.m_b {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Notes atoms that nothing binds to the rest of their molecule (`checkForUnboundAtoms`).
fn check_unbound(mtop: &Mtop, verbose: bool, log: &mut Vec<String>, w: &mut Warnings) {
    let binds = |f: InteractionFunction| {
        let pair = f.is(category::BONDED_FORCE) && f.num_atoms() == 2;
        (pair && f != InteractionFunction::ConnectBonds) || f.is(category::CONSTRAINT)
    };
    for kind in mtop.moltype.iter().filter(|k| k.atoms.len() != 1) {
        let mut bound = vec![false; kind.atoms.len()];
        for (function, list) in kind.ilist.iter().filter(|(f, _)| binds(*f)) {
            for a in list.entries(function.num_atoms()).flat_map(|(_, atoms)| atoms) {
                if let Some(b) = usize::try_from(*a).ok().and_then(|a| bound.get_mut(a)) {
                    *b = true;
                }
            }
        }
        let mut count = 0;
        for (i, a) in kind.atoms.atom.iter().enumerate() {
            if a.ptype == ParticleType::VSite || bound[i] {
                continue;
            }
            if verbose {
                log.push(format!(
                    "Atom {} '{}' in moleculetype '{}' is not bound by a potential or constraint \
                     to any other atom in the same moleculetype.",
                    i + 1,
                    kind.atoms.atomname.get(i).map_or("", String::as_str),
                    kind.name
                ));
            }
            count += 1;
        }
        if count > 0 {
            w.note(format!(
                "In moleculetype '{}' {count} atoms are not bound by a potential or constraint to \
                 any other atom in the same moleculetype. Although technically this might not \
                 cause issues in a simulation, this often means that the user forgot to add a \
                 bond/potential/constraint or put multiple molecules in the same moleculetype \
                 definition by mistake. Run with -v to get information for each atom.",
                kind.name
            ));
        }
    }
}

/// Checks the topology with the parameters of all interactions (`check_mol`,
/// `checkRBDihedralSum`, `haveFepPerturbedMassesInSettles`, `checkForUnboundAtoms`).
///
/// # Errors
/// The topology refers to something that does not exist.
pub fn check_topology(
    mtop: &Mtop,
    ir: &InputRec,
    verbose: bool,
    log: &mut Vec<String>,
    w: &mut Warnings,
) -> GmxResult<()> {
    check_masses(mtop, w)?;
    check_dihedral_sums(mtop, ir, w);
    if settles_change_mass(mtop)? {
        w.error(
            "SETTLE is not implemented for atoms whose mass is perturbed. You might instead use \
             normal constraints.",
        );
    }
    check_unbound(mtop, verbose, log, w);
    Ok(())
}

/// The fastest oscillation of a bond in the system that is not constrained.
struct FastBond<'a> {
    kind: &'a MolType,
    atoms: [usize; 2],
    period2: f32,
}

/// Compares the time step with the periods of the bonds (`check_bonds_timestep`).
///
/// # Errors
/// The topology refers to something that does not exist.
pub(crate) fn check_time_step(mtop: &Mtop, dt: f64, w: &mut Warnings) -> GmxResult<()> {
    use InteractionFunction::{Bonds, Constraints, Gromos96Bonds, HarmonicPotential, Settle};
    const STEPS_WARNING: i32 = 5;
    const STEPS_NOTE: i32 = 10;
    let two_pi = 2.0 * std::f64::consts::PI;
    let two_pi2 = (two_pi * two_pi) as f32;
    let limit = f64::from(STEPS_NOTE) * dt;
    let limit2 = (limit * limit) as f32;

    let mut worst: Option<FastBond> = None;
    for kind in &mtop.moltype {
        let atoms = &kind.atoms.atom;
        // Bonds that are constrained do not oscillate.
        let is_constrained = |a: i32, b: i32| {
            let same = |c: &[i32]| c == [a, b] || c == [b, a];
            kind.ilist[Constraints].entries(2).any(|(_, c)| same(c))
                || kind.ilist[Settle].entries(3).any(|(_, s)| s.contains(&a) && s.contains(&b))
        };
        // These are in the order of the functions.
        for function in [Bonds, Gromos96Bonds, HarmonicPotential] {
            for (parameters, pair) in kind.ilist[function].entries(2) {
                let known = usize::try_from(parameters).ok();
                let known = known.and_then(|p| mtop.ffparams.iparams.get(p));
                let Some(IParams::Harmonic { r_a, kr_a, .. }) = known else {
                    return Err(missing("parameters of a bond"));
                };
                let force = if function == Gromos96Bonds { 2.0 * *kr_a * *r_a } else { *kr_a };
                let index = |a: i32| {
                    let a = usize::try_from(a).ok().filter(|a| *a < atoms.len());
                    a.ok_or_else(|| missing("an atom"))
                };
                let (i, j) = (index(pair[0])?, index(pair[1])?);
                let (m1, m2) = (atoms[i].m, atoms[j].m);
                let period2 = if force > 0.0 && m1 > 0.0 && m2 > 0.0 {
                    two_pi2 * m1 * m2 / ((m1 + m2) * force)
                } else {
                    f32::MAX
                };
                let is_faster = worst.as_ref().is_none_or(|b| period2 < b.period2);
                if period2 < limit2 && is_faster && !is_constrained(pair[0], pair[1]) {
                    worst = Some(FastBond { kind, atoms: [i, j], period2 });
                }
            }
        }
    }
    let Some(FastBond { kind, atoms: [i, j], period2 }) = worst else { return Ok(()) };
    let limit = f64::from(STEPS_WARNING) * dt;
    let is_warning = f64::from(period2) < limit * limit;
    let names = &kind.atoms.atomname;
    // Most models of water look like this.
    let is_water = names[0].starts_with('O') && names.len() <= 5;
    let text = format!(
        "The bond in molecule-type {} between atoms {} {} and {} {} has an estimated oscillational \
         period of {} ps, which is less than {} times the time step of {} ps.\n{}",
        kind.name,
        i + 1,
        names[i],
        j + 1,
        names[j],
        format_exp(f64::from(period2.sqrt()), 1),
        if is_warning { STEPS_WARNING } else { STEPS_NOTE },
        format_exp(dt, 1),
        if is_water {
            "Maybe you asked for fexible water."
        } else {
            "Maybe you forgot to change the constraints mdp option."
        }
    );
    if is_warning {
        w.warning(text);
    } else {
        w.note(text);
    }
    Ok(())
}

/// The constraints of each atom, but for flexible ones (`make_at2con`).
fn constraints_of_atoms(kind: &MolType, parameters: &[IParams]) -> GmxResult<Vec<Vec<usize>>> {
    let mut out = vec![Vec::new(); kind.atoms.len()];
    let lists = [InteractionFunction::Constraints, InteractionFunction::ConstraintsNoCoupling]
        .map(|f| &kind.ilist[f]);
    for (i, (p, atoms)) in lists.iter().flat_map(|l| l.entries(2)).enumerate() {
        let known = usize::try_from(p).ok().and_then(|p| parameters.get(p));
        let known = known.ok_or_else(|| missing("a constraint"))?;
        if matches!(known, IParams::Constraint { d_a, d_b } if *d_a == 0.0 && *d_b == 0.0) {
            continue;
        }
        for a in atoms {
            let list = usize::try_from(*a).ok().and_then(|a| out.get_mut(a));
            list.ok_or_else(|| missing("an atom"))?.push(i);
        }
    }
    Ok(out)
}

const MASS_RATIO: f32 = 13.0;

/// Whether there is an angle between two constraints with atoms of very different mass at its
/// ends (`haveDecoupledModeInMol`).
fn has_decoupled_mode(kind: &MolType, parameters: &[IParams]) -> GmxResult<bool> {
    let constraints = constraints_of_atoms(kind, parameters)?;
    let atoms = &kind.atoms.atom;
    for (function, list) in kind.ilist.with_category(category::ANGLE) {
        for (_, angle) in list.entries(function.num_atoms()) {
            let index = |i: usize| {
                let a = usize::try_from(angle[i]).ok().filter(|a| *a < atoms.len());
                a.ok_or_else(|| missing("an atom"))
            };
            let [a, center, b] = [index(0)?, index(1)?, index(2)?];
            let (m_a, m_b) = (atoms[a].m, atoms[b].m);
            let differ = m_a > m_b * MASS_RATIO || m_b > m_a * MASS_RATIO;
            if let ([first], [second], [_, _, _, ..]) =
                (&constraints[a][..], &constraints[b][..], &constraints[center][..])
                && differ
                && constraints[center].contains(first)
                && constraints[center].contains(second)
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Some motions exchange little energy with others, and need higher accuracy
/// (`checkDecoupledModeAccuracy`).
///
/// # Errors
/// The topology refers to something that does not exist.
pub(crate) fn check_decoupled_modes(mtop: &Mtop, ir: &InputRec, w: &mut Warnings) -> GmxResult<()> {
    const BUFFER_TOLERANCE: f32 = 1e-4;
    const LINCS_ITERATIONS: i32 = 2;
    const LINCS_ORDER: i32 = 4;
    if !is_molecular_dynamics(ir.e_i) {
        return Ok(());
    }
    let shake_tolerance = (0.005 * ir.delta_t) as f32;
    let is_within = |v: f32, limit: f32| f64::from(v) <= 1.1 * f64::from(limit);
    let lincs = ir.e_constr_alg == LINCS
        && ir.n_lincs_iter >= LINCS_ITERATIONS
        && ir.n_proj_order >= LINCS_ORDER;
    let shake = ir.e_constr_alg == SHAKE && is_within(ir.shake_tol, shake_tolerance);
    let is_verlet = ir.cutoff_scheme == VERLET;
    if is_verlet && is_within(ir.verletbuf_tol, BUFFER_TOLERANCE) && (lincs || shake) {
        return Ok(());
    }
    let mut found = false;
    for kind in &mtop.moltype {
        found |= has_decoupled_mode(kind, &mtop.ffparams.iparams)?;
    }
    if !found {
        return Ok(());
    }
    let advice = if is_verlet {
        format!(
            "To ensure good equipartitioning, you need to either not use constraints on all bonds \
             (but, if possible, only on bonds involving hydrogens) or use integrator = {} or \
             decrease one or more tolerances: verlet-buffer-tolerance <= {}, LINCS iterations >= \
             {LINCS_ITERATIONS}, LINCS order >= {LINCS_ORDER} or SHAKE tolerance <= {}",
            name(&INTEGRATORS, integrator::SD),
            general(f64::from(BUFFER_TOLERANCE)),
            general(f64::from(shake_tolerance))
        )
    } else {
        "To ensure good equipartitioning, we suggest to switch to the Verlet cutoff-scheme, since \
         that allows for better control over the Verlet buffer size and thus over the energy drift."
            .to_owned()
    };
    w.warning(format!(
        "There are atoms at both ends of an angle, connected by constraints and with masses that \
         differ by more than a factor of {}. This means that there are likely dynamic modes that \
         are only very weakly coupled. {advice}",
        general(f64::from(MASS_RATIO))
    ));
    Ok(())
}

/// Excluded atoms must be closer than the cut-off for the correction of long-range
/// interactions (`checkExclusionDistances`).
///
/// # Errors
/// The topology refers to atoms that do not exist, or the box cannot be used.
pub(crate) fn check_exclusions(
    mtop: &Mtop,
    ir: &InputRec,
    x: &[RVec],
    b: &Matrix3,
    log: &mut Vec<String>,
    w: &mut Warnings,
) -> GmxResult<()> {
    let pbc = Pbc::new(periodicity(ir.pbc_type), b)?;
    let is_free_energy = ir.efep != 0;
    let is_left_out = |a: &Atom| is_free_energy && is_perturbed(a);
    let (mut longest2, mut pair) = (0.0f32, [-1i64; 2]);
    let mut offset = 0;
    for (kind, count) in blocks(mtop) {
        let atoms = &kind.atoms.atom;
        if kind.excls.len() != atoms.len() {
            return Err(GmxError::Internal("There should be one exclusion list per atom".into()));
        }
        for _ in 0..count {
            for (i, atom) in atoms.iter().enumerate().filter(|(_, a)| !is_left_out(a)) {
                for j in kind.excls.list(i) {
                    let j = usize::try_from(*j).ok().filter(|j| *j < atoms.len());
                    let j = j.ok_or_else(|| missing("an excluded atom"))?;
                    if j == i || is_left_out(&atoms[j]) {
                        continue;
                    }
                    debug_assert!(!is_left_out(atom));
                    let (Some(x1), Some(x2)) = (x.get(offset + i), x.get(offset + j)) else {
                        return Err(missing("an atom without coordinates"));
                    };
                    let distance2 = norm2(pbc.dx(*x1, *x2));
                    if distance2 > longest2 {
                        longest2 = distance2;
                        pair = [i, j].map(|a| (offset + a) as i64);
                    }
                }
            }
            offset += atoms.len();
        }
    }
    let longest = longest2.sqrt();
    let found = format!(
        "The largest distance between{} excluded atoms is {} nm between atom {} and {}",
        if is_free_energy { " non-perturbed" } else { "" },
        fmt_f(f64::from(longest), 0, 3),
        pair[0] + 1,
        pair[1] + 1
    );
    log.push(found.clone());
    let cutoff = if ir.rvdw < ir.rcoulomb { ir.rcoulomb } else { ir.rvdw };
    if longest >= cutoff {
        let text = format!(
            "{found}, which is larger than the cut-off distance. This will lead to missing \
             long-range corrections in the forces and energies."
        );
        if is_minimization(ir.e_i) {
            w.warning(
                text + " If you expect that minimization will bring such distances within the \
                        cut-off, you can ignore this warning.",
            );
        } else {
            w.error(text);
        }
    } else if longest > 0.9 * cutoff {
        let text = format!(
            "{found}, which is larger than 90% of the cut-off distance. When excluded pairs go \
             beyond the cut-off distance, this leads to missing long-range corrections in the \
             forces and energies."
        );
        if is_dynamics(ir.e_i) {
            w.warning(text);
        } else {
            w.note(text);
        }
    }
    Ok(())
}

/// Along which dimensions the system cannot move freely, because of walls, the periodicity or
/// frozen atoms (`haveAbsoluteReference`).
fn absolute_reference(ir: &InputRec) -> [bool; 3] {
    let free = free_dimensions(ir);
    std::array::from_fn(|d| d >= free || ir.opts.n_freeze.iter().any(|f| f[d] != 0))
}

/// Along which dimensions there are position restraints (`havePositionRestraints`).
fn restrained_dimensions(mtop: &Mtop) -> GmxResult<[bool; 3]> {
    use InteractionFunction::{FlatBottomedPositionRestraints, PositionRestraints};
    let mut found = [false; 3];
    let parameters = |i: i32| {
        let known = usize::try_from(i).ok().and_then(|i| mtop.ffparams.iparams.get(i));
        known.ok_or_else(|| missing("parameters of a position restraint"))
    };
    let of_blocks = blocks(mtop).filter(|(_, n)| *n > 0).map(|(kind, _)| &kind.ilist);
    let lists: Vec<&InteractionLists> = of_blocks.chain(&mtop.intermolecular_ilist).collect();
    for list in lists {
        for (p, _) in list[PositionRestraints].entries(1) {
            if let IParams::PositionRestraint { fc_a, .. } = parameters(p)? {
                (0..3).for_each(|d| found[d] |= fc_a[d] != 0.0);
            }
        }
        for (p, _) in list[FlatBottomedPositionRestraints].entries(1) {
            let IParams::FlatBottomPositionRestraint { k, geom, .. } = parameters(p)? else {
                continue;
            };
            if *k == 0.0 {
                continue;
            }
            let dimensions = match geom {
                1 => [true, true, true],
                2 | 8 => [true, true, false],
                3 => [true, false, false],
                4 => [false, true, false],
                5 => [false, false, true],
                6 => [false, true, true],
                7 => [true, false, true],
                _ => {
                    return Err(GmxError::InvalidInput(format!(
                        "Invalid geometry for flat-bottom position restraint.\nExpected nr \
                         between 1 and 8. Found {geom}\n"
                    )));
                }
            };
            (0..3).for_each(|d| found[d] |= dimensions[d]);
        }
    }
    Ok(found)
}

/// `gmx_within_tol`
fn is_close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * 0.5 * (a.abs() + b.abs())
}

/// Whether the dispersion parameters follow the geometric rule, and whether they follow that of
/// Lorentz and Berthelot (`check_combination_rule_differences`).
fn combination_rules(mtop: &Mtop) -> GmxResult<[bool; 2]> {
    let tolerance = f64::from(1e-5f32);
    let n = usize::try_from(mtop.ffparams.atnr).unwrap_or(0);
    let parameters = |i: usize, j: usize| {
        let known = mtop.ffparams.iparams.get(n * i + j);
        let [c6, c12, ..] = known.ok_or_else(|| missing("an atom type"))?.union_cells();
        GmxResult::Ok([c6, c12].map(|c| f64::from(f32::from_bits(c))))
    };
    let sixth_root = |v: f64| v.cbrt().sqrt();
    let (mut geometric, mut lorentz_berthelot, mut possible) = (true, true, true);
    let mut follows = true;
    for i in 0..n {
        let [c6_i, c12_i] = parameters(i, i)?;
        for j in i..n {
            let [c6_j, c12_j] = parameters(j, j)?;
            let c6 = parameters(i, j)?[0];
            let c6_geometric = (c6_i * c6_j).sqrt();
            if c6_geometric != 0.0 {
                let c6_lb = if c12_i != 0.0 && c12_j != 0.0 {
                    let sigma = 0.5 * (sixth_root(c12_i / c6_i) + sixth_root(c12_j / c6_j));
                    let epsilon = c6_i * c6_i / (4.0 * c12_i) * (c6_j * c6_j / (4.0 * c12_j));
                    let sigma2 = sigma * sigma;
                    4.0 * epsilon.sqrt() * (sigma2 * sigma2 * sigma2)
                } else {
                    possible = false;
                    c6_geometric
                };
                follows = is_close(c6_lb, c6, tolerance);
            }
            lorentz_berthelot &= follows;
            geometric &= is_close(c6_geometric, c6, tolerance);
        }
    }
    Ok([geometric, lorentz_berthelot && possible])
}

/// The rule for dispersion on the grid should be that of the force field
/// (`check_combination_rules`).
fn check_combination_rules(ir: &InputRec, mtop: &Mtop, w: &mut Warnings) -> GmxResult<()> {
    let [geometric, lorentz_berthelot] = combination_rules(mtop)?;
    if ir.ljpme_combination_rule == LORENTZ_BERTHELOT {
        if !lorentz_berthelot {
            w.warning(
                "You are using arithmetic-geometric combination rules in LJ-PME, but your \
                 non-bonded C6 parameters do not follow these rules.",
            );
        }
    } else if !geometric {
        let correction = if ir.e_disp_corr != 0 {
            "Dispersion correction will correct total energy and/or pressure for isotropic \
             systems, but not forces or surface tensions."
        } else {
            "If your system is homogeneous, consider using dispersion correction for the total \
             energy and pressure."
        };
        w.note(format!(
            "You are using geometric combination rules in LJ-PME, but your non-bonded C6 \
             parameters do not follow these rules. This will introduce very small errors in the \
             forces and energies in your simulations. {correction}"
        ));
    }
    Ok(())
}

/// A fixed point needs a system that stays in place, and pulling over more than half the box
/// needs a box of constant size.
fn check_pulling(ir: &InputRec, restrained: [bool; 3], w: &mut Warnings) -> GmxResult<()> {
    let Some(pull) = &ir.pull_params else { return Ok(()) };
    let fixed = absolute_reference(ir);
    let moves = |d: usize| !(fixed[d] || restrained[d]);
    let from_fixed_point = pull.coord.iter().filter(|c| c.group.iter().take(2).any(|g| *g == 0));
    if from_fixed_point.into_iter().any(|c| (0..3).any(|d| c.dim[d] != 0 && moves(d))) {
        w.warning(
            "You are using an absolute reference for pulling, but the rest of the system does not \
             have an absolute reference. This will lead to artifacts.",
        );
    }
    for i in 0..3 {
        for (m, axis) in ['x', 'y', 'z'].into_iter().enumerate().take(i + 1) {
            let scales = ir.epc != barostat::NO && ir.compress[i][m] != 0.0;
            let periodic = PullGeometry::DirectionPeriodic;
            if (scales || ir.deform[i][m] != 0.0)
                && pull.coord.iter().any(|c| c.e_geom == periodic as i32 && c.vec[m] != 0.0)
            {
                return Err(w.end(format!(
                    "Can not have dynamic box while using pull geometry '{}' (dim {axis})",
                    geometry_name(periodic)
                )));
            }
        }
    }
    Ok(())
}

/// λ above 1 is allowed only without soft-core interactions, and rarely meant
/// (`checksForFepLambaLargerOne`).
fn check_large_lambda(ir: &InputRec, mtop: &Mtop, w: &mut Warnings) {
    const FEP: usize = 0;
    const COUL: usize = 2;
    const VDW: usize = 3;
    const RESTRAINT: usize = 5;
    const TEMPERATURE: usize = 6;
    let mut atoms = mtop.moltype.iter().flat_map(|k| &k.atoms.atom);
    if !atoms.any(is_perturbed) {
        return;
    }
    let f = &ir.fepvals;
    let is_soft = f.sc_alpha > 0.0 || f.softcore_function == GAPSYS;
    let without_states = f.n_lambda <= 0 && !is_soft;
    let start = f.init_lambda_without_states;
    if f.delta_lambda < 0.0 && start > 1.0 && without_states {
        w.warning(
            "You set init-lambda greater than 1 such that all lambdas will (initially) be greater \
             than 1. Please only use this if you are aware of what you are doing.\n",
        );
    }
    if f.delta_lambda > 0.0 && start >= 0.0 {
        let step = (1.0 - start) / f.delta_lambda;
        let step = if step < 0.0 { 0.0 } else { step }.round() as i64;
        if (ir.nsteps < 0 || step < ir.nsteps) && without_states {
            w.warning(format!(
                "With init-lambda = {} and delta_lambda = {} and no lambda vector given, all \
                 lambdas will be greater than 1 after step {step} of in total {} steps. Please \
                 only use this if you are aware of what you are doing.\n",
                general(start),
                general(f.delta_lambda),
                ir.nsteps
            ));
        }
    }
    for (j, lambdas) in f.all_lambda.iter().enumerate() {
        let is_soft = matches!(j, COUL | VDW) && is_soft;
        if is_soft || matches!(j, FEP | RESTRAINT | TEMPERATURE) {
            continue;
        }
        let count = usize::try_from(f.n_lambda).unwrap_or(0);
        if lambdas.iter().take(count).any(|l| *l > 1.0) {
            w.warning(format!(
                "One or more entries for {} are greater than 1. Please only use this if you are \
                 aware of what you are doing.",
                LAMBDAS[j]
            ));
        }
    }
}

/// Every index of a distance restraint must have one set of parameters (`check_disre`).
fn check_distance_restraints(mtop: &Mtop, log: &mut Vec<String>) -> GmxResult<()> {
    if mtop.ftype_count(InteractionFunction::DistanceRestraints) == 0 {
        return Ok(());
    }
    let (mut twice, mut last) = (0, -1);
    for parameters in &mtop.ffparams.iparams {
        if let IParams::DistanceRestraint { label, .. } = parameters {
            if *label == last {
                log.push(format!("Distance restraint index {label} occurs twice"));
                twice += 1;
            }
            last = *label;
        }
    }
    if twice > 0 {
        return Err(GmxError::InvalidInput(format!(
            "Found {twice} double distance restraint indices,\nprobably the parameters for \
             multiple pairs in one restraint are not identical\n"
        )));
    }
    Ok(())
}

/// The largest value in a list, or 0.
fn largest(list: &[f32]) -> f32 {
    list.iter().fold(0.0, |a, b| if a < *b { *b } else { a })
}

/// Checks the thermostat and its interplay with other parameters.
fn check_thermostat(ir: &InputRec, w: &mut Warnings) -> GmxResult<()> {
    const V_RESCALE: i32 = 6;
    let integrates = is_molecular_dynamics(ir.e_i) || is_stochastic(ir.e_i);
    if ir.cutoff_scheme == VERLET
        && ir.verletbuf_tol > 0.0
        && ir.nstlist > 1
        && integrates
        && matches!(ir.etc, V_RESCALE | thermostat::BERENDSEN)
    {
        const ERROR_WARNING: f32 = 0.002;
        const ERROR_SUGGESTED: f32 = 0.001;
        const DEGREES_PER_ATOM: f32 = 2.0;
        let (temperature, tau) = (largest(&ir.opts.ref_t), largest(&ir.opts.tau_t));
        if temperature > 0.0 {
            let error = (0.5 * f64::from(tau) * f64::from(ir.verletbuf_tol)
                / (f64::from(DEGREES_PER_ATOM) * BOLTZ * f64::from(temperature)))
                as f32;
            if error > ERROR_WARNING {
                w.warning(format!(
                    "With a verlet-buffer-tolerance of {} kJ/mol/ps, a reference temperature of {} \
                     and a tau_t of {}, your temperature might be off by up to {}%. To ensure the \
                     error is below {}%, decrease verlet-buffer-tolerance to {} or decrease tau_t.",
                    general(f64::from(ir.verletbuf_tol)),
                    general(f64::from(temperature)),
                    general(f64::from(tau)),
                    fmt_f(f64::from(100.0 * error), 0, 1),
                    fmt_f(f64::from(100.0 * ERROR_SUGGESTED), 0, 1),
                    format_exp(f64::from(ir.verletbuf_tol * ERROR_SUGGESTED / error), 0)
                ));
            }
        }
    }
    if !is_andersen(ir.etc) {
        return Ok(());
    }
    for (i, tau) in ir.opts.tau_t.iter().enumerate() {
        if ir.opts.tau_t[0] != *tau {
            w.error(format!(
                "all tau_t must currently be equal using Andersen temperature control, violated \
                 for group {i}"
            ));
        }
        if *tau < 0.0 {
            w.error(format!(
                "all tau_t must be positive using Andersen temperature control, tau_t[{i}]={}",
                fmt_f(f64::from(*tau), 10, 6)
            ));
        }
    }
    if ir.etc == thermostat::ANDERSEN_MASSIVE && ir.comm_mode != com_mode::NONE {
        for (i, tau) in ir.opts.tau_t.iter().enumerate() {
            let steps = (f64::from(*tau) / ir.delta_t).round_ties_even() as i32;
            let rest = steps.checked_rem(ir.nstcomm);
            if rest.ok_or_else(|| GmxError::InvalidInput("nstcomm is 0".into()))? != 0 {
                w.error(format!(
                    "tau_t/delta_t for group {i} for temperature control method {} must be a \
                     multiple of nstcomm ({}), as velocities of atoms in coupled groups are \
                     randomized every time step. The input tau_t ({}) leads to {steps} steps per \
                     randomization",
                    name(&THERMOSTATS, ir.etc),
                    ir.nstcomm,
                    fmt_f(f64::from(*tau), 8, 3)
                ));
            }
        }
    }
    Ok(())
}

/// Checks the barostat and its interplay with other parameters.
fn check_barostat(ir: &InputRec, restrained: [bool; 3], w: &mut Warnings) {
    const CONSTANT: i32 = 1;
    const VARIABLE: i32 = 2;
    let has_temperature = matches!(ir.ensemble_temperature_setting, CONSTANT | VARIABLE);
    let barostat = name(&BAROSTATS, ir.epc);
    if ir.epc == barostat::C_RESCALE && !has_temperature {
        w.error(format!(
            "Can not use the {barostat} barostat without an ensemble temperature for the system"
        ));
    }
    if ir.epc == barostat::PARRINELLO_RAHMAN && ir.etc == thermostat::NOSE_HOOVER {
        let tau_t = largest(&ir.opts.tau_t);
        if f64::from(ir.tau_p) < 1.9 * f64::from(tau_t) {
            w.warning(format!(
                "With {} T-coupling and {barostat} p-coupling, tau-p ({}) should be at least twice \
                 as large as tau-t ({}) to avoid resonances",
                name(&THERMOSTATS, ir.etc),
                general(f64::from(ir.tau_p)),
                general(f64::from(tau_t))
            ));
        }
    }
    if ir.epc != barostat::NO
        && ir.refcoord_scaling == 0
        && (0..3).any(|d| restrained[d] && norm2(ir.compress[d]) > 0.0)
    {
        w.warning(
            "You are using pressure coupling with absolute position restraints, this will give \
             artifacts. Use the refcoord_scaling option.",
        );
    }
    if ir.epc == barostat::MTTK && ir.ensemble_temperature_setting != CONSTANT {
        w.error(format!(
            "The {barostat} barostat requires a constant ensemble temperature for the system"
        ));
    }
}

/// Checks the electrostatics (and dispersion on a grid) against the charges of the atoms.
fn check_electrostatics(ir: &InputRec, mtop: &Mtop, w: &mut Warnings) -> GmxResult<()> {
    let mut atoms = blocks(mtop).flat_map(|(k, _)| &k.atoms.atom);
    let has_charges = atoms.any(|a| a.q != 0.0 || a.q_b != 0.0);
    let cut = name(&COULOMB_TYPES, coulomb::CUT);
    if !has_charges {
        if is_full_electrostatics(ir.coulombtype) {
            w.warning(format!(
                "You are using full electrostatics treatment {} for a system without charges.\n\
                 This costs a lot of performance for just processing zeros, consider using {cut} \
                 instead.\n",
                name(&COULOMB_TYPES, ir.coulombtype)
            ));
        }
    } else if ir.coulombtype == coulomb::CUT && ir.rcoulomb > 0.0 {
        w.note(format!(
            "You are using a plain Coulomb cut-off, which might produce artifacts.\nYou might want \
             to consider using {} electrostatics.\n",
            name(&COULOMB_TYPES, coulomb::PME)
        ));
    }
    if ir.vdwtype == vdw::PME {
        check_combination_rules(ir, mtop, w)?;
    }
    if ir.coulombtype == coulomb::GRF {
        w.error(
            "Generalized reaction-field electrostatics is no longer supported. You can use normal \
             reaction-field instead and compute the reaction-field constant by hand.",
        );
    }
    Ok(())
}

/// The last checks, when all groups are known (`triple_check`). `file` is that of the
/// parameters.
///
/// # Errors
/// What ends GROMACS at once.
pub fn check_groups(
    file: &Path,
    ir: &InputRec,
    mtop: &Mtop,
    log: &mut Vec<String>,
    w: &mut Warnings,
) -> GmxResult<()> {
    w.set_position(file, None);
    let restrained = restrained_dimensions(mtop)?;
    let is_restrained = restrained == [true; 3];
    if ir.comm_mode != com_mode::NONE && is_restrained {
        w.note(
            "Removing center of mass motion in the presence of position restraints might cause \
             artifacts. When you are using position restraints to equilibrate a macro-molecule, \
             the artifacts are usually negligible.",
        );
    }
    check_thermostat(ir, w)?;
    if is_dynamics(ir.e_i)
        && !is_stochastic(ir.e_i)
        && ir.e_i != integrator::BD
        && ir.comm_mode == com_mode::NONE
        && !(absolute_reference(ir) == [true; 3] || is_restrained || ir.nsteps <= 10)
        && !is_andersen(ir.etc)
    {
        w.warning(
            "You are not using center of mass motion removal (mdp option comm-mode), numerical \
             rounding errors can lead to build up of kinetic energy of the center of mass",
        );
    }
    check_barostat(ir, restrained, w);
    check_electrostatics(ir, mtop, w)?;
    if ir.efep != 0 {
        if ir.fepvals.sc_alpha != 0.0 && !is_close(mtop.ffparams.reppow, 12.0, 10.0 * f64::EPSILON)
        {
            return Err(GmxError::InvalidInput(
                "Soft-core interactions are only supported with VdW repulsion power 12".into(),
            ));
        }
        check_large_lambda(ir, mtop, w);
    }
    check_pulling(ir, restrained, w)?;
    if deforms_box(ir) {
        if is_dynamics(ir.e_i)
            && ir.e_i != integrator::MD
            && (is_stochastic(ir.e_i) || ir.etc != thermostat::NO)
        {
            w.note(format!(
                "With all integrators except for {}, the whole velocity including the flow driven \
                 by the deform option is scaled by the thermostat (note that the reported kinetic \
                 energies and temperature are always computed excluding the flow profile)",
                name(&INTEGRATORS, integrator::MD)
            ));
        }
        if ir.opts.ngtc != 1 {
            w.error("With box deformation, a single temperature coupling group is required");
        }
    }
    let accelerations = [ir.use_constant_acceleration, ir.cos_accel != 0.0, deforms_box(ir)];
    if accelerations.iter().filter(|a| **a).count() > 1 {
        w.error(
            "Only one of the following three non-equilibrium methods is supported at a time: \
             constant acceleration groups, cosine acceleration, box deformation",
        );
    }
    if let Err(e) = check_vsite_hierarchy(mtop) {
        w.error(e.message());
    }
    check_distance_restraints(mtop, log)
}

/// The group of an atom for freezing.
pub(crate) fn frozen<'a>(ir: &'a InputRec, mtop: &Mtop, atom: usize) -> Option<&'a [i32; 3]> {
    let group = mtop.groups.group_of(AtomGroupType::Freeze, atom);
    ir.opts.n_freeze.get(usize::from(group))
}
