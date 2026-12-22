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
//! The groups of atoms that the run parameters name (`do_index`), what depends on them, and
//! the degrees of freedom (`countDegreesOfFreedomAfterMdModules`).
//!
//! `ir_optimal_nsttcouple` comes from `mdtypes/inputrec.cpp`.
//!
//! # Differences from GROMACS
//! * A negative number of annealing points ends GROMACS with an allocation that fails, and a
//!   group that is annealed without points reads in front of a list; both are an error here.
//! * Group numbers are stored in a byte with 255 for "none". With more groups of one kind
//!   GROMACS mixes them up; here that is an error.
//! * The groups for enforced rotation are not ported, like their parameters.

use gmx_core::{GmxError, GmxResult};
use gmx_integrate::pull::PullType;
use gmx_io::index::IndexGroup;
use gmx_io::tpr::InputRec;
use gmx_topology::{
    AtomGroupType, Atoms, InteractionFunction, Mtop, ParticleType, SimulationGroups,
};

use crate::mdp::{FromWord, general, words};
use crate::parameter_checks::{
    COUPLING_INTERVAL, barostat, com_mode, coulomb, has_reference_temperature, integrator,
    is_andersen, is_full_electrostatics, is_velocity_verlet, nice_interval, pbc, thermostat, vdw,
};
use crate::pulling;
use crate::run_parameters::{GroupNames, INTEGRATORS, THERMOSTATS};
use crate::types::SymbolTable;
use crate::warnings::Warnings;

/// `TemperatureCoupling::VRescale`
const V_RESCALE: i32 = 6;
/// `NOGID`
const NO_GROUP: u8 = 255;
/// `EnsembleTemperatureSetting`
const NOT_AVAILABLE: i32 = 0;
const CONSTANT: i32 = 1;
const VARIABLE: i32 = 2;
const AUTO: i32 = 3;
/// `SimulatedAnnealing`
const SINGLE: i32 = 1;
const PERIODIC: i32 = 2;
/// `EGP_EXCL` and `EGP_TABLE`
const EXCLUDED: i32 = 1;
const TABLE: i32 = 2;
const KINDS: [&str; 10] = [
    "T-Coupling",
    "Energy Mon.",
    "Acc. not used",
    "Freeze",
    "User1",
    "User2",
    "VCM",
    "Compressed X",
    "Or. Res. Fit",
    "QMMM",
];

/// What happens with atoms that are in none of the groups (`GroupCoverage`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Coverage {
    /// There must not be any.
    All,
    /// They are in a group "rest".
    GenerateRest,
    /// They have a number of their own, but no group.
    Partial,
    /// They are in a group "rest", and all others in the first group.
    One,
}

/// All atoms of the system with their residues (`gmx_mtop_global_atoms`), but with the
/// numbers that the residues have in the molecule types.
///
/// # Errors
/// There are too many residues.
pub fn all_atoms(mtop: &Mtop) -> GmxResult<Atoms> {
    let mut all = Atoms::default();
    for block in &mtop.molblock {
        let kind = usize::try_from(block.type_).ok().and_then(|t| mtop.moltype.get(t));
        let atoms = &kind.ok_or_else(|| error("a molecule type that does not exist"))?.atoms;
        for _ in 0..block.nmol {
            let first = i32::try_from(all.resinfo.len()).map_err(|_| error("too many residues"))?;
            all.atom.extend(atoms.atom.iter().cloned().map(|mut a| {
                a.resind += first;
                a
            }));
            all.atomname.extend_from_slice(&atoms.atomname);
            all.resinfo.extend_from_slice(&atoms.resinfo);
        }
    }
    Ok(all)
}

fn error(text: &str) -> GmxError {
    GmxError::InvalidInput(text.to_owned())
}

/// `getGroupIndex`
fn find(name: &str, index: &[IndexGroup], w: &Warnings) -> GmxResult<usize> {
    index.iter().position(|g| g.name.eq_ignore_ascii_case(name)).ok_or_else(|| {
        w.end(format!(
            "Group {name} referenced in the .mdp file was not found in the list of index \
             groups.\nGroup names must match either [moleculetype] names or custom index \
             group\nnames, in which case you must supply an index file to the '-n' option\nof \
             grompp."
        ))
    })
}

/// `convertReals`: words that are no numbers leave a 0.
fn reals(list: &[&str], name: &str, w: &mut Warnings) -> Vec<f32> {
    let convert = |word: &&str| {
        f32::from_word(word).unwrap_or_else(|_| {
            w.error(format!(
                "Invalid value for mdp option {name}. {name} should only consist of real numbers \
                 separated by spaces."
            ));
            0.0
        })
    };
    list.iter().map(convert).collect()
}

/// Whether the word begins with this letter, in either case.
fn begins(word: &str, letter: u8) -> bool {
    word.as_bytes().first().is_some_and(|c| c.eq_ignore_ascii_case(&letter))
}

struct Assigner<'a> {
    groups: &'a mut SimulationGroups,
    index: &'a [IndexGroup],
    num_atoms: usize,
    /// The number of the group "rest" among the names.
    rest: i32,
}

impl Assigner<'_> {
    /// `do_numbering`: puts the atoms into the groups with these names. Gives whether all
    /// atoms are in one of them.
    fn assign(
        &mut self,
        names: &[&str],
        kind: AtomGroupType,
        coverage: Coverage,
        w: &mut Warnings,
    ) -> GmxResult<bool> {
        let title = KINDS[kind as usize];
        let mut numbers = vec![NO_GROUP; self.num_atoms];
        let groups = &mut self.groups.groups[kind as usize];
        if names.len() > usize::from(NO_GROUP) {
            return Err(w.end(format!("There are too many {title} groups")));
        }
        let mut assigned = 0;
        for (i, name) in names.iter().enumerate() {
            let number = find(name, self.index, w)?;
            if coverage != Coverage::One || i == 0 {
                groups.push(number as i32);
            }
            let atoms = &self.index[number].atoms;
            let valid = |a: i32| usize::try_from(a).ok().filter(|a| *a < numbers.len());
            if let Some(bad) = atoms.iter().find(|a| valid(**a).is_none()) {
                return Err(
                    w.end(format!("Invalid atom number {} in indexfile", bad.wrapping_add(1)))
                );
            }
            for a in atoms.iter().map(|a| *a as usize) {
                if numbers[a] != NO_GROUP {
                    return Err(w.end(format!(
                        "Atom {} in multiple {title} groups ({} and {})",
                        a + 1,
                        numbers[a] + 1,
                        i + 1
                    )));
                }
                numbers[a] = if coverage == Coverage::One { 0 } else { i as u8 };
                assigned += 1;
            }
        }
        let missing = self.num_atoms - assigned;
        if missing > 0 {
            let text = format!("{missing} atoms are not part of any of the {title} groups");
            match coverage {
                Coverage::All => return Err(w.end(text)),
                Coverage::Partial => w.note(text),
                Coverage::GenerateRest | Coverage::One => {}
            }
            let rest = groups.len() as u8;
            numbers.iter_mut().filter(|n| **n == NO_GROUP).for_each(|n| *n = rest);
            if coverage != Coverage::Partial {
                groups.push(self.rest);
            }
        }
        // No numbers are needed for a single group.
        if groups.len() == 1 && (assigned == 0 || missing == 0) {
            numbers.clear();
        }
        self.groups.group_numbers[kind as usize] = numbers;
        Ok(missing == 0)
    }
}

/// `processConstantAcceleration`: with removal of the motion of the center of mass, the
/// acceleration of the whole system is subtracted.
pub(crate) fn balance_accelerations(mtop: &Mtop, ir: &mut InputRec, log: &mut Vec<String>) {
    let values = &mut ir.opts.acceleration;
    let square = |a: &[f32; 3]| a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    ir.use_constant_acceleration = values.iter().any(|a| square(a) != 0.0);
    if !ir.use_constant_acceleration {
        return;
    }
    let mut masses = vec![0f32; values.len()];
    for (i, a) in mtop.atoms().enumerate() {
        let group = usize::from(mtop.groups.group_of(AtomGroupType::Acceleration, i));
        if let Some(mass) = masses.get_mut(group) {
            *mass += a.atom.m;
        }
    }
    let mut net = [0f32; 3];
    let mut total = 0f64;
    for (a, mass) in values.iter().zip(&masses) {
        for (net, a) in net.iter_mut().zip(a) {
            *net += a * mass;
        }
        total += f64::from(*mass);
    }
    let corrected = ir.comm_mode != com_mode::NONE;
    let free = free_dimensions_of(ir.pbc_type, ir.nwall);
    for (d, net) in net.into_iter().enumerate() {
        if f64::from(net.abs()) <= 1e-6 {
            continue;
        }
        log.push(format!(
            "Net Acceleration in {} direction, {} be corrected",
            ["X", "Y", "Z"][d],
            if corrected { "will" } else { "will not" }
        ));
        if corrected && d < free {
            let net = (f64::from(net) / total) as f32;
            values.iter_mut().for_each(|a| a[d] -= net);
        }
    }
}

/// Assigns the atoms to all groups, and sets what the parameters say for each group. `index`
/// has the groups that names can refer to: those of an index file, or
/// [`gmx_io::index::default_groups`] of [`all_atoms`].
///
/// # Errors
/// What ends GROMACS at once. Other errors are only messages in `w`.
pub fn assign_groups(
    names: &GroupNames,
    index: &[IndexGroup],
    mtop: &mut Mtop,
    symbols: &mut SymbolTable,
    ir: &mut InputRec,
    log: &mut Vec<String>,
    w: &mut Warnings,
) -> GmxResult<()> {
    let groups = &mut mtop.groups;
    for name in index.iter().map(|g| g.name.as_str()).chain(["rest"]) {
        groups.group_names.push(symbols.put(name)?);
    }
    let num_atoms = usize::try_from(mtop.natoms).unwrap_or(0);
    let rest = index.len() as i32;
    let mut a = Assigner { groups, index, num_atoms, rest };

    let all_coupled = temperature_coupling(names, &mut a, ir, log, w)?;
    annealing(names, ir, w)?;
    if let Some(pull) = &mut ir.pull_params {
        let find = |name: &str| find(name, index, w);
        pulling::assign_atoms(pull, &names.pull, index, num_atoms, find, log, w)?;
    }
    if ir.e_swap_coords != 0 {
        swap_groups(ir, index, w)?;
    }
    if ir.imd {
        ir.imd_atoms.clone_from(&index[find(&names.imd_group, index, w)?].atoms);
    }

    let accelerations = words(&names.accelerate);
    let accelerated = words(&names.acc_grps);
    if accelerated.len() * 3 != accelerations.len() {
        return Err(w.end(format!(
            "Invalid Acceleration input: {} groups and {} acc. values",
            accelerated.len(),
            accelerations.len()
        )));
    }
    a.assign(&accelerated, AtomGroupType::Acceleration, Coverage::GenerateRest, w)?;
    let num_groups = a.groups.groups[AtomGroupType::Acceleration as usize].len();
    let mut values: Vec<_> =
        reals(&accelerations, "accelerations", w).chunks(3).map(|v| [v[0], v[1], v[2]]).collect();
    if values.len() + 1 != num_groups {
        return Err(w.end("Input size must match output size (including rest group)"));
    }
    values.push([0.0; 3]);
    ir.opts.acceleration = values;
    freezing(names, &mut a, ir, w)?;

    a.assign(&words(&names.energy_grps), AtomGroupType::EnergyOutput, Coverage::GenerateRest, w)?;
    for wall in 0..ir.nwall {
        a.groups.group_names.push(symbols.put(&format!("wall{wall}"))?);
        let number = a.groups.group_names.len() as i32 - 1;
        a.groups.groups[AtomGroupType::EnergyOutput as usize].push(number);
    }
    ir.opts.ngener = a.groups.groups[AtomGroupType::EnergyOutput as usize].len() as i32;

    let vcm = words(&names.comm_grps);
    let coverage = if vcm.is_empty() { Coverage::GenerateRest } else { Coverage::Partial };
    a.assign(&vcm, AtomGroupType::MassCenterVelocityRemoval, coverage, w)?;
    if ir.comm_mode != com_mode::NONE {
        frozen_center_of_mass(a.groups, num_atoms, ir, w);
    }

    let with_rest = Coverage::GenerateRest;
    a.assign(&words(&names.user1_grps), AtomGroupType::User1, with_rest, w)?;
    a.assign(&words(&names.user2_grps), AtomGroupType::User2, with_rest, w)?;
    let compressed = words(&names.compressed_x_grps);
    a.assign(&compressed, AtomGroupType::CompressedPositionOutput, Coverage::One, w)?;
    let fit = words(&names.orire_fitgrp);
    a.assign(&fit, AtomGroupType::OrientationRestraintsFit, with_rest, w)?;
    let qm = words(&names.qmmm_grps);
    if qm.len() > 1 {
        return Err(w.end("Currently, having more than one QM group in MiMiC is not supported"));
    }
    a.assign(&qm, AtomGroupType::QuantumMechanics, with_rest, w)?;
    ir.opts.ng_qm = qm.len() as i32;

    energy_group_pairs(names, a.groups, ir, w)?;
    if let (true, Some(expanded)) = (ir.sim_temp, &mut ir.expandedvals)
        && expanded.nstexpanded < 0
    {
        let tau = ir.opts.tau_t.first().copied().unwrap_or(0.0);
        expanded.nstexpanded = 2i32.wrapping_mul((f64::from(tau) / ir.delta_t) as i32);
        w.warning(format!(
            "the value for nstexpanded was not specified for  expanded ensemble simulated \
             tempering. It is set to 2*tau_t ({}) by default, but it is recommended to set it to \
             an explicit value!",
            expanded.nstexpanded
        ));
    }
    ensemble_temperature(ir, all_coupled, log, w);
    Ok(())
}

/// `tcouple_min_integration_steps`
fn thermostat_steps(thermostat: i32) -> i32 {
    match thermostat {
        thermostat::BERENDSEN | thermostat::YES | V_RESCALE => 5,
        thermostat::NOSE_HOOVER => 100,
        thermostat::ANDERSEN | thermostat::ANDERSEN_MASSIVE => 1,
        _ => 0,
    }
}

/// `ir_optimal_nsttcouple`
fn temperature_coupling_interval(ir: &InputRec) -> i32 {
    let steps = thermostat_steps(ir.etc);
    let mut tau_min = 1e20_f32;
    if ir.etc != thermostat::NO {
        for tau in ir.opts.tau_t.iter().filter(|tau| **tau > 0.0) {
            tau_min = tau_min.min(*tau);
        }
    }
    if steps == 0 || ir.delta_t * f64::from(COUPLING_INTERVAL) <= f64::from(tau_min / steps as f32)
    {
        COUPLING_INTERVAL
    } else {
        nice_interval((f64::from(tau_min) / (ir.delta_t * f64::from(steps)) + 0.001) as i32)
    }
}

/// The groups for temperature coupling. Gives whether all atoms are coupled.
fn temperature_coupling(
    names: &GroupNames,
    a: &mut Assigner<'_>,
    ir: &mut InputRec,
    log: &mut Vec<String>,
    w: &mut Warnings,
) -> GmxResult<bool> {
    let (taus, temperatures) = (words(&names.tau_t), words(&names.ref_t));
    let coupled = words(&names.tc_grps);
    if taus.len() != coupled.len() || temperatures.len() != coupled.len() {
        return Err(w.end(format!(
            "Invalid T coupling input: {} groups, {} ref-t values and {} tau-t values",
            coupled.len(),
            temperatures.len(),
            taus.len()
        )));
    }
    let with_temperature = has_reference_temperature(ir);
    let coverage = if with_temperature { Coverage::All } else { Coverage::GenerateRest };
    let all = a.assign(&coupled, AtomGroupType::TemperatureCoupling, coverage, w)?;
    let n = a.groups.groups[AtomGroupType::TemperatureCoupling as usize].len();
    ir.opts.ngtc = n as i32;
    ir.opts.nrdf = vec![0.0; n];
    ir.opts.tau_t = vec![0.0; n];
    ir.opts.ref_t = vec![0.0; n];
    if ir.e_i == integrator::BD && ir.bd_fric == 0.0 {
        log.push("bd-fric=0, so tau-t will be used as the inverse friction constant(s)".to_owned());
    }
    if !with_temperature {
        return Ok(all);
    }
    if n != temperatures.len() {
        return Err(w.end("Not enough ref-t and tau-t values!"));
    }
    ir.opts.tau_t = reals(&taus, "tau-t", w);
    let mut tau_min = 1e20_f32;
    for tau in &ir.opts.tau_t {
        if ir.e_i == integrator::BD && *tau <= 0.0 {
            w.error(format!(
                "With integrator {} tau-t should be larger than 0",
                INTEGRATORS[integrator::BD as usize]
            ));
        }
        if ir.etc != V_RESCALE && *tau == 0.0 {
            w.note(
                "tau-t = -1 is the value to signal that a group should not have temperature \
                 coupling. Treating your use of tau-t = 0 as if you used -1.",
            );
        }
        if *tau >= 0.0 && *tau < tau_min {
            tau_min = *tau;
        }
    }
    coupling_intervals(tau_min, ir, w)?;
    ir.opts.ref_t = reals(&temperatures, "ref-t", w);
    if let Some(i) = ir.opts.ref_t.iter().position(|t| *t < 0.0) {
        return Err(w.end(format!("ref-t for group {i} negative")));
    }
    if let (Some(expanded), Some(first)) = (&mut ir.expandedvals, ir.opts.ref_t.first())
        && expanded.mc_temp < 0.0
    {
        expanded.mc_temp = *first;
    }
    Ok(all)
}

fn coupling_intervals(tau_min: f32, ir: &mut InputRec, w: &mut Warnings) -> GmxResult<()> {
    if ir.etc != thermostat::NO && ir.nsttcouple == -1 {
        ir.nsttcouple = temperature_coupling_interval(ir);
    }
    if is_velocity_verlet(ir.e_i) {
        if ir.etc == thermostat::NOSE_HOOVER && ir.epc == barostat::BERENDSEN {
            return Err(w.end(
                "Cannot do Nose-Hoover temperature with Berendsen pressure control with md-vv; \
                 use either vrescale temperature with berendsen pressure or Nose-Hoover \
                 temperature with MTTK pressure",
            ));
        }
        if ir.epc == barostat::MTTK {
            w.note("MTTK coupling is deprecated and will soon be removed");
            if ir.etc != thermostat::NOSE_HOOVER {
                return Err(w.end(
                    "Cannot do MTTK pressure coupling without Nose-Hoover temperature control",
                ));
            }
            if ir.nstpcouple != ir.nsttcouple {
                let smallest = ir.nstpcouple.min(ir.nsttcouple);
                ir.nstpcouple = smallest;
                ir.nsttcouple = smallest;
                w.note(format!(
                    "for current Trotter decomposition methods with vv, nsttcouple and nstpcouple \
                     must be equal.  Both have been reset to min(nsttcouple,nstpcouple) = \
                     {smallest}"
                ));
            }
        }
    }
    if is_andersen(ir.etc) && ir.nsttcouple != 1 {
        ir.nsttcouple = 1;
        w.note(
            "Andersen temperature control methods assume nsttcouple = 1; there is no need for \
             larger nsttcouple > 1, since no global parameters are computed. nsttcouple has been \
             reset to 1",
        );
    }
    let steps = thermostat_steps(ir.etc);
    let interval = f64::from(ir.nsttcouple) * ir.delta_t;
    if steps > 1
        && ir.etc != V_RESCALE
        && f64::from(tau_min) / (ir.delta_t * f64::from(ir.nsttcouple))
            < f64::from(steps as f32 - 10.0 * f32::EPSILON)
    {
        w.warning(format!(
            "For proper integration of the {} thermostat, tau-t ({}) should be at least {steps} \
             times larger than nsttcouple*dt ({})",
            THERMOSTATS[usize::try_from(ir.etc).unwrap_or(0)],
            general(f64::from(tau_min)),
            general(interval)
        ));
    }
    Ok(())
}

/// Simulated annealing for each group for temperature coupling.
fn annealing(names: &GroupNames, ir: &mut InputRec, w: &mut Warnings) -> GmxResult<()> {
    let n = ir.opts.tau_t.len();
    let kinds = words(&names.annealing);
    let opts = &mut ir.opts;
    opts.annealing = vec![0; n];
    opts.anneal_npoints = vec![0; n];
    opts.anneal_time = vec![Vec::new(); n];
    opts.anneal_temp = vec![Vec::new(); n];
    if kinds.is_empty() || (kinds.len() == 1 && begins(kinds[0], b'N')) {
        return Ok(());
    }
    if kinds.len() != n {
        return Err(
            w.end(format!("Wrong number of annealing values: {} (for {n} groups)\n", kinds.len()))
        );
    }
    for (kind, word) in opts.annealing.iter_mut().zip(&kinds) {
        if begins(word, b'S') {
            *kind = SINGLE;
        } else if begins(word, b'P') {
            *kind = PERIODIC;
        }
    }
    if opts.annealing.iter().all(|k| *k == 0) {
        return Ok(());
    }
    let points = words(&names.annealing_npoints);
    if points.len() != n {
        return Err(
            w.end(format!("Found {} annealing-npoints values for {n} groups\n", points.len()))
        );
    }
    for (number, word) in opts.anneal_npoints.iter_mut().zip(points) {
        match i32::from_word(word) {
            Ok(v) => *number = v,
            Err(_) => w.error(
                "Invalid value for mdp option annealing points. annealing points should only \
                 consist of integers separated by spaces.",
            ),
        }
    }
    let mut total = 0usize;
    for number in &opts.anneal_npoints {
        if *number == 1 {
            return Err(w.end("Please specify at least a start and an end point for annealing\n"));
        }
        total += usize::try_from(*number)
            .map_err(|_| w.end("The number of annealing points can not be negative"))?;
    }
    let (times, temperatures) = (words(&names.annealing_time), words(&names.annealing_temp));
    for (list, what) in [(&times, "annealing-time"), (&temperatures, "annealing-temp")] {
        if list.len() != total {
            return Err(w.end(format!("Found {} {what} values, wanted {total}\n", list.len())));
        }
    }
    let times = reals(&times, "anneal-time", w);
    let temperatures = reals(&temperatures, "anneal-temp", w);
    let mut first = 0;
    for i in 0..n {
        let range = first..first + opts.anneal_npoints[i] as usize;
        first = range.end;
        let (times, temperatures) = (&times[range.clone()], &temperatures[range]);
        for (j, (time, temperature)) in times.iter().zip(temperatures).enumerate() {
            if j == 0 {
                if f64::from(*time) > ir.init_t + f64::from(f32::EPSILON) {
                    return Err(w.end("First time point for annealing > init_t.\n"));
                }
            } else if *time < times[j - 1] {
                return Err(w.end(format!(
                    "Annealing timepoints out of order: t={time:.6} comes after t={:.6}\n",
                    times[j - 1]
                )));
            }
            if *temperature < 0.0 {
                return Err(
                    w.end(format!("Found negative temperature in annealing: {temperature:.6}\n"))
                );
            }
        }
        opts.anneal_time[i] = times.to_vec();
        opts.anneal_temp[i] = temperatures.to_vec();
    }
    for (kind, temperatures) in opts.annealing.iter().zip(&opts.anneal_temp) {
        if *kind == 0 {
            continue;
        }
        let (Some(first), Some(last)) = (temperatures.first(), temperatures.last()) else {
            return Err(w.end("A group with annealing needs annealing points"));
        };
        if *kind == PERIODIC && (last - first).abs() > f32::EPSILON {
            w.note("There is a temperature jump when your annealing loops back.\n");
        }
    }
    Ok(())
}

/// `make_swap_groups`
fn swap_groups(ir: &mut InputRec, index: &[IndexGroup], w: &Warnings) -> GmxResult<()> {
    let Some(swap) = &mut ir.swap_params else { return Ok(()) };
    if let [first, second, ..] = swap.groups.as_slice()
        && first.molname == second.molname
    {
        return Err(w.end(format!("The split groups can not both be '{}'.", first.molname)));
    }
    for group in &mut swap.groups {
        let atoms = &index[find(&group.molname, index, w)?].atoms;
        if atoms.is_empty() {
            return Err(w.end(format!("Swap group {} does not contain any atoms.", group.molname)));
        }
        group.ind.clone_from(atoms);
    }
    Ok(())
}

fn freezing(
    names: &GroupNames,
    a: &mut Assigner<'_>,
    ir: &mut InputRec,
    w: &mut Warnings,
) -> GmxResult<()> {
    let dimensions = words(&names.freezedim);
    let frozen = words(&names.freezegrps);
    if dimensions.len() != 3 * frozen.len() {
        return Err(w.end(format!(
            "Invalid Freezing input: {} groups and {} freeze values",
            frozen.len(),
            dimensions.len()
        )));
    }
    a.assign(&frozen, AtomGroupType::Freeze, Coverage::GenerateRest, w)?;
    let n = a.groups.groups[AtomGroupType::Freeze as usize].len();
    ir.opts.ngfrz = n as i32;
    ir.opts.n_freeze = vec![[0; 3]; n];
    for (group, dimensions) in ir.opts.n_freeze.iter_mut().zip(dimensions.chunks(3)) {
        for (freeze, word) in group.iter_mut().zip(dimensions) {
            if begins(word, b'Y') {
                *freeze = 1;
            } else if !begins(word, b'N') {
                w.warning(format!("Please use Y(ES) or N(O) for freezedim only (not {word})"));
            }
        }
    }
    Ok(())
}

/// The number of dimensions in which an atom is frozen.
fn frozen_dimensions(groups: &SimulationGroups, ir: &InputRec, atom: usize) -> i32 {
    let group = usize::from(groups.group_of(AtomGroupType::Freeze, atom));
    ir.opts.n_freeze.get(group).map_or(0, |f| f.iter().sum())
}

/// `checkAndUpdateVcmFreezeGroupConsistency`: frozen atoms are taken out of the groups for
/// the removal of the motion of the center of mass.
fn frozen_center_of_mass(
    groups: &mut SimulationGroups,
    num_atoms: usize,
    ir: &InputRec,
    w: &mut Warnings,
) {
    let kind = AtomGroupType::MassCenterVelocityRemoval;
    let rest = groups.groups[kind as usize].len().max(1) as u8;
    let (mut fully, mut partially, mut outside) = (0, 0, 0);
    for atom in 0..num_atoms {
        let frozen = frozen_dimensions(groups, ir, atom);
        if groups.group_of(kind, atom) < rest {
            if frozen == 3 {
                let numbers = &mut groups.group_numbers[kind as usize];
                if numbers.is_empty() {
                    numbers.resize(num_atoms, 0);
                }
                numbers[atom] = rest;
                fully += 1;
            } else if frozen > 0 {
                partially += 1;
            }
        } else if frozen < 3 {
            outside += 1;
        }
    }
    if fully > 0 {
        w.note(format!(
            "There are {fully} atoms that are fully frozen and part of COMM removal group(s), \
             removing these atoms from the COMM removal group(s)"
        ));
    }
    if partially > 0 && partially < num_atoms {
        w.warning(format!(
            "There are {partially} atoms that are frozen along less then 3 dimensions and part of \
             COMM removal group(s), due to limitations in the code these still contribute to the \
             mass of the COM along frozen dimensions and therefore the COMM correction will be \
             too small."
        ));
    }
    if outside > 0 {
        w.warning(format!(
            "{outside} atoms are not part of any center of mass motion removal group.\nThis may \
             lead to artifacts.\nIn most cases one should use one group for the whole system."
        ));
    }
}

/// `do_egp_flag` for exclusions and for tables.
fn energy_group_pairs(
    names: &GroupNames,
    groups: &SimulationGroups,
    ir: &mut InputRec,
    w: &mut Warnings,
) -> GmxResult<()> {
    let energy = &groups.groups[AtomGroupType::EnergyOutput as usize];
    let n = energy.len();
    ir.opts.egp_flags = vec![0; n * n];
    let flags = &mut ir.opts.egp_flags;
    let mut set = |option: &str, value: &str, flag: i32, w: &Warnings| -> GmxResult<bool> {
        let pairs = words(value);
        if !pairs.len().is_multiple_of(2) {
            return Err(w.end(format!("The number of groups for {option} is odd")));
        }
        let number = |name: &str| {
            let named = |g: &i32| {
                let group = usize::try_from(*g).ok().and_then(|g| groups.group_names.get(g));
                group.is_some_and(|g| g.eq_ignore_ascii_case(name))
            };
            energy
                .iter()
                .position(named)
                .ok_or_else(|| w.end(format!("{name} in {option} is not an energy group\n")))
        };
        for pair in pairs.chunks(2) {
            let (j, k) = (number(pair[0])?, number(pair[1])?);
            flags[n * j + k] |= flag;
            flags[n * k + j] |= flag;
        }
        Ok(!pairs.is_empty())
    };
    if set("energygrp-excl", &names.energygrp_excl, EXCLUDED, w)? {
        w.error("Energy group exclusions are currently not supported");
        if is_full_electrostatics(ir.coulombtype) {
            w.warning("Can not exclude the lattice Coulomb energy between energy groups");
        }
    }
    let user_coulomb =
        matches!(ir.coulombtype, coulomb::USER | coulomb::PME_USER | coulomb::PME_USER_SWITCH);
    let user = ir.vdwtype == vdw::USER || user_coulomb;
    if set("energygrp-table", &names.energygrp_table, TABLE, w)? && !user {
        return Err(w.end(
            "Can only have energy group pair tables in combination with user tables for VdW \
             and/or Coulomb",
        ));
    }
    Ok(())
}

/// `processEnsembleTemperature`
fn ensemble_temperature(
    ir: &mut InputRec,
    all_coupled: bool,
    log: &mut Vec<String>,
    w: &mut Warnings,
) {
    let first = ir.opts.ref_t.first().copied().unwrap_or(0.0);
    let equal = ir.opts.ref_t.iter().all(|t| *t == first);
    let coupled = has_reference_temperature(ir);
    match ir.ensemble_temperature_setting {
        NOT_AVAILABLE => ir.ensemble_temperature = -1.0,
        CONSTANT => {
            if ir.ensemble_temperature < 0.0 {
                w.error("ensemble-temperature can not be negative");
            } else if coupled && equal && ir.ensemble_temperature != first {
                w.warning(
                    "The ensemble temperature of the system does not match the reference \
                     temperature(s) of the T-coupling group(s)",
                );
            }
        }
        AUTO => {
            let annealed = ir.opts.annealing.iter().any(|a| *a != 0);
            let mut unavailable = |reason: &str| {
                if !reason.is_empty() {
                    log.push(reason.to_owned());
                }
                (NOT_AVAILABLE, -1.0)
            };
            (ir.ensemble_temperature_setting, ir.ensemble_temperature) = if !coupled {
                unavailable(
                    "The integrator does not provide a ensemble temperature, there is no system \
                     ensemble temperature",
                )
            } else if !all_coupled {
                unavailable(
                    "Not all atoms are temperature coupled: there is no ensemble temperature \
                     available",
                )
            } else if annealed && ir.opts.ngtc > 1 {
                unavailable(
                    "Simulated tempering is used with multiple T-coupling groups: setting the \
                     ensemble temperature to not available",
                )
            } else if annealed || ir.sim_temp {
                (VARIABLE, ir.ensemble_temperature)
            } else if equal {
                (CONSTANT, first)
            } else {
                unavailable("")
            };
        }
        _ => {}
    }
}

/// `ndof_com`: the dimensions in which the center of mass is free to move.
pub(crate) fn free_dimensions(ir: &InputRec) -> usize {
    free_dimensions_of(ir.pbc_type, ir.nwall)
}

fn free_dimensions_of(pbc_type: i32, nwall: i32) -> usize {
    match pbc_type {
        pbc::XY if nwall != 0 => 2,
        pbc::SCREW => 1,
        _ => 3,
    }
}

/// `countDegreesOfFreedomAfterMdModules`: sets the degrees of freedom of each group for
/// temperature coupling, and gives those of the system.
///
/// # Errors
/// The topology has interactions of atoms that do not exist.
pub fn count_degrees_of_freedom(mtop: &Mtop, ir: &mut InputRec) -> GmxResult<f64> {
    use InteractionFunction::{Constraints, ConstraintsNoCoupling, Settle};
    let groups = &mtop.groups;
    let coupling = |a| usize::from(groups.group_of(AtomGroupType::TemperatureCoupling, a));
    let center = |a| usize::from(groups.group_of(AtomGroupType::MassCenterVelocityRemoval, a));
    let num_coupling = groups.groups[AtomGroupType::TemperatureCoupling as usize].len();
    let num_center = groups.groups[AtomGroupType::MassCenterVelocityRemoval as usize].len();
    let largest = |kind: AtomGroupType| {
        groups.group_numbers[kind as usize].iter().map(|n| usize::from(*n) + 1).max().unwrap_or(0)
    };
    // One more for the rest.
    let mut of_coupling =
        vec![0f64; (num_coupling + 1).max(largest(AtomGroupType::TemperatureCoupling))];
    let mut of_center =
        vec![0f64; (num_center + 1).max(largest(AtomGroupType::MassCenterVelocityRemoval))];
    let mut center_dimensions = vec![[false; 3]; of_center.len()];
    let is_atom = |kind| matches!(kind, ParticleType::Atom | ParticleType::Nucleus);

    // Twice the number for each atom.
    let mut left = Vec::with_capacity(usize::try_from(mtop.natoms).unwrap_or(0));
    for (i, a) in mtop.atoms().enumerate() {
        let mut free = 0;
        if is_atom(a.atom.ptype) {
            let group = usize::from(groups.group_of(AtomGroupType::Freeze, i));
            let frozen = ir.opts.n_freeze.get(group).copied().unwrap_or_default();
            for (d, frozen) in frozen.iter().enumerate() {
                if *frozen == 0 {
                    free += 2;
                    center_dimensions[center(i)][d] = true;
                }
            }
            of_coupling[coupling(i)] += 0.5 * f64::from(free);
            of_center[center(i)] += 0.5 * f64::from(free);
        }
        left.push(free);
    }

    let mut start = 0;
    let bad = || error("an interaction of an atom that does not exist");
    for block in &mtop.molblock {
        let kind = &mtop.moltype[block.type_ as usize];
        let checked =
            |a: i32| usize::try_from(a).ok().filter(|a| *a < kind.atoms.len()).ok_or_else(bad);
        for _ in 0..block.nmol {
            let mut take = |a: usize, n: i32| {
                let n = n.min(left[start + a]);
                left[start + a] -= n;
                of_coupling[coupling(start + a)] -= 0.5 * f64::from(n);
                of_center[center(start + a)] -= 0.5 * f64::from(n);
                left[start + a]
            };
            for function in [Constraints, ConstraintsNoCoupling] {
                for (_, atoms) in kind.ilist[function].entries(2) {
                    let (i, j) = (checked(atoms[0])?, checked(atoms[1])?);
                    // A constraint of a virtual site or a shell takes nothing.
                    if is_atom(kind.atoms.atom[i].ptype) && is_atom(kind.atoms.atom[j].ptype) {
                        // An atom takes the share of one that has no freedom left.
                        let (of_i, of_j) = (take(i, 0), take(j, 0));
                        take(i, if of_j > 0 { 1 } else { 2 });
                        take(j, if of_i > 0 { 1 } else { 2 });
                    }
                }
            }
            for (_, atoms) in kind.ilist[Settle].entries(3) {
                for a in atoms {
                    take(checked(*a)?, 2);
                }
            }
            start += kind.atoms.len();
        }
    }

    // Each group that a constraint keeps in place takes a half, by its first atom, and a fixed
    // point leaves its half to the other.
    let coordinates = ir.pull_params.iter().flat_map(|p| p.coord.iter().map(move |c| (p, c)));
    for (pull, c) in coordinates.filter(|(_, c)| c.e_type == PullType::Constraint as i32) {
        let mut taken = 0.5;
        for group in c.group.iter().take(2) {
            let group = usize::try_from(*group).ok().and_then(|g| pull.group.get(g));
            let first = group.and_then(|g| g.ind.first()).copied();
            let Some(atom) = first.and_then(|a| usize::try_from(a).ok()) else {
                taken += 0.5;
                continue;
            };
            of_coupling[coupling(atom)] -= taken;
            of_center[center(atom)] -= taken;
            if of_coupling[coupling(atom)] < 0.0 {
                let kind = &groups.groups[AtomGroupType::TemperatureCoupling as usize];
                let name = kind.get(coupling(atom)).and_then(|n| usize::try_from(*n).ok());
                let name = name.and_then(|n| groups.group_names.get(n));
                return Err(error(&format!(
                    "Center of mass pulling constraints caused the number of degrees of freedom \
                     for temperature coupling group {} to be negative",
                    name.map_or("", String::as_str)
                )));
            }
        }
    }

    let mut removed = vec![0f64; of_center.len()];
    if ir.nstcomm != 0 {
        for (removed, free) in removed[..num_center].iter_mut().zip(&center_dimensions) {
            *removed = if ir.comm_mode == com_mode::ANGULAR {
                6.0
            } else {
                free[..free_dimensions(ir)].iter().map(|f| f64::from(u8::from(*f))).sum()
            };
        }
        for (i, freedom) in of_coupling[..num_coupling].iter_mut().enumerate() {
            // The atoms that can move, for every group of the center of mass.
            let mut atoms = vec![0u32; of_center.len()];
            let mut total = 0u32;
            for a in 0..left.len() {
                if coupling(a) == i && frozen_dimensions(groups, ir, a) < 3 {
                    atoms[center(a)] += 1;
                    total += 1;
                }
            }
            let all = std::mem::take(freedom);
            for ((atoms, of_center), removed) in atoms.iter().zip(&of_center).zip(&removed) {
                if *atoms > 0 && of_center > removed {
                    *freedom +=
                        all * (f64::from(*atoms) / f64::from(total)) * (of_center - removed)
                            / of_center;
                }
            }
        }
    }
    for (nrdf, value) in ir.opts.nrdf.iter_mut().zip(&of_coupling) {
        *nrdf = *value as f32;
        if *nrdf < 0.0 {
            *nrdf = 0.0;
        }
    }
    Ok(of_center.iter().zip(&removed).map(|(n, r)| (n - r).max(0.0)).sum())
}
