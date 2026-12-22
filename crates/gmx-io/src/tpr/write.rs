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
//
// Ported from: src/gromacs/fileio/tpxio.cpp @ ee69e670

//! Writing the body of a run input file, always in the current version.
//!
//! Values that the format still has room for but nobody uses are written as upstream does.

use std::collections::HashMap;

use gmx_core::{GmxError, GmxResult, Matrix3};
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;
use gmx_topology::{
    Atoms, FfParams, IParams, InteractionFunction as F, InteractionLists, MolType, Mtop,
};

use super::modules::{do_awh, do_pull, do_rot, do_swap};
use super::version::TPX_VERSION;
use super::{ExpandedVals, FepVals, GroupOptions, InputRec, Tpr};
use crate::kvt::write_object;
use crate::serializer::Encoder;

fn bad(msg: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(msg.into())
}

/// Lists without a length of their own must have the one the reader will expect.
fn check_len(len: usize, expected: usize, what: &str) -> GmxResult<()> {
    if len == expected {
        return Ok(());
    }
    Err(bad(format!("{len} {what} instead of {expected}")))
}

fn matrix(e: &mut Encoder, m: &Matrix3) {
    e.rvecs(m);
}

/// The strings of a topology with their numbers (`t_symtab`).
struct Symbols<'a> {
    strings: Vec<&'a str>,
    numbers: HashMap<&'a str, i32>,
}

impl<'a> Symbols<'a> {
    fn new(mtop: &'a Mtop) -> GmxResult<Self> {
        let mut out = Self { strings: Vec::new(), numbers: HashMap::new() };
        // The table of the topology keeps its order, also strings nothing uses.
        for s in &mtop.symtab {
            let number = out.next()?;
            out.strings.push(s);
            out.numbers.entry(s).or_insert(number);
        }
        out.add(&mtop.name)?;
        for m in &mtop.moltype {
            out.add(&m.name)?;
            let a = &m.atoms;
            for s in a.atomname.iter().chain(&a.atomtype).chain(&a.atomtype_b) {
                out.add(s)?;
            }
            a.resinfo.iter().try_for_each(|r| out.add(&r.name))?;
        }
        mtop.groups.group_names.iter().try_for_each(|s| out.add(s))?;
        Ok(out)
    }

    fn next(&self) -> GmxResult<i32> {
        i32::try_from(self.strings.len()).map_err(|_| bad("too many strings in the topology"))
    }

    fn add(&mut self, s: &'a str) -> GmxResult<()> {
        if !self.numbers.contains_key(s) {
            let number = self.next()?;
            self.strings.push(s);
            self.numbers.insert(s, number);
        }
        Ok(())
    }

    fn write(&self, e: &mut Encoder, s: &str) -> GmxResult<()> {
        let number = self.numbers.get(s);
        e.int(*number.ok_or_else(|| GmxError::Internal(format!("no symbol {s:?}")))?);
        Ok(())
    }

    fn write_all(&self, e: &mut Encoder, list: &[String]) -> GmxResult<()> {
        list.iter().try_for_each(|s| self.write(e, s))
    }
}

/// `do_iparams`, writing.
#[allow(clippy::too_many_lines)]
fn do_iparams(e: &mut Encoder, ftype: F, p: &IParams) -> GmxResult<()> {
    match *p {
        IParams::None => {}
        IParams::Harmonic { r_a, kr_a, r_b, kr_b } => e.reals(&[r_a, kr_a, r_b, kr_b]),
        IParams::LinearAngle { klin_a, a_a, klin_b, a_b } => e.reals(&[klin_a, a_a, klin_b, a_b]),
        IParams::Fene { bm, kb } => e.reals(&[bm, kb]),
        IParams::Restraint { low_a, up1_a, up2_a, k_a, low_b, up1_b, up2_b, k_b } => {
            e.reals(&[low_a, up1_a, up2_a, k_a, low_b, up1_b, up2_b, k_b]);
        }
        IParams::Tabulated { table, k_a, k_b } => {
            e.real(k_a);
            e.int(table);
            e.real(k_b);
        }
        IParams::CrossBondBond { r1e, r2e, krr } => e.reals(&[r1e, r2e, krr]),
        IParams::CrossBondAngle { r1e, r2e, r3e, krt } => e.reals(&[r1e, r2e, r3e, krt]),
        IParams::UreyBradley {
            theta_a,
            ktheta_a,
            r13_a,
            k_ub_a,
            theta_b,
            ktheta_b,
            r13_b,
            k_ub_b,
        } => e.reals(&[theta_a, ktheta_a, r13_a, k_ub_a, theta_b, ktheta_b, r13_b, k_ub_b]),
        IParams::QuarticAngle { theta, c } => {
            e.real(theta);
            e.reals(&c);
        }
        IParams::Buckingham { a, b, c } => e.reals(&[a, b, c]),
        IParams::Morse { b0_a, cb_a, beta_a, b0_b, cb_b, beta_b } => {
            e.reals(&[b0_a, cb_a, beta_a, b0_b, cb_b, beta_b]);
        }
        IParams::Cubic { b0, kb, kcub } => e.reals(&[b0, kb, kcub]),
        IParams::Polarize { alpha } => e.real(alpha),
        IParams::AnharmonicPolarize { alpha, drcut, khyp } => e.reals(&[alpha, drcut, khyp]),
        IParams::WaterPolarize { al_x, al_y, al_z, r_oh, r_hh, r_od } => {
            e.reals(&[al_x, al_y, al_z, r_oh, r_hh, r_od]);
        }
        IParams::Thole { a, alpha1, alpha2 } => e.reals(&[a, alpha1, alpha2]),
        IParams::Lj { c6, c12 } => e.reals(&[c6, c12]),
        IParams::Lj14 { c6_a, c12_a, c6_b, c12_b } => e.reals(&[c6_a, c12_a, c6_b, c12_b]),
        IParams::LjCoulomb14 { fqq, qi, qj, c6, c12 } => e.reals(&[fqq, qi, qj, c6, c12]),
        IParams::LjCoulombNonBonded { qi, qj, c6, c12 } => e.reals(&[qi, qj, c6, c12]),
        IParams::ProperDihedral { phi_a, cp_a, mult, phi_b, cp_b } => {
            e.reals(&[phi_a, cp_a, phi_b, cp_b]);
            if ftype != F::RestrictedTorsionPotential {
                e.int(mult);
            }
        }
        // The number of pairs is counted again by the reader.
        IParams::DistanceRestraint { low, up1, up2, kfac, type_, label, npair: _ } => {
            e.ints(&[label, type_]);
            e.reals(&[low, up1, up2, kfac]);
        }
        IParams::OrientationRestraint { ex, power, label, c, obs, kfac } => {
            e.ints(&[ex, label, power]);
            e.reals(&[c, obs, kfac]);
        }
        IParams::DihedralRestraint { phi_a, dphi_a, kfac_a, phi_b, dphi_b, kfac_b } => {
            e.reals(&[phi_a, dphi_a, kfac_a, phi_b, dphi_b, kfac_b]);
        }
        IParams::PositionRestraint { pos0_a, fc_a, pos0_b, fc_b } => {
            e.rvecs(&[pos0_a, fc_a, pos0_b, fc_b]);
        }
        IParams::FlatBottomPositionRestraint { pos0, r, k, geom } => {
            e.int(geom);
            e.rvecs(&[pos0]);
            e.reals(&[r, k]);
        }
        IParams::CombinedBendingTorsion { cbtc_a, cbtc_b } => {
            e.reals(&cbtc_a);
            e.reals(&cbtc_b);
        }
        IParams::RyckaertBellemans { rbc_a, rbc_b } => {
            e.reals(&rbc_a);
            e.reals(&rbc_b);
        }
        IParams::Constraint { d_a, d_b } => e.reals(&[d_a, d_b]),
        IParams::Settle { doh, dhh } => e.reals(&[doh, dhh]),
        IParams::VirtualSite { a, b, c, .. } => {
            let n = match ftype {
                F::VirtualSite1 => 0,
                F::VirtualSite2 | F::VirtualSite2FixedDistance => 1,
                F::VirtualSite3
                | F::VirtualSite3FixedDistance
                | F::VirtualSite3FixedAngleDistance => 2,
                _ => 3,
            };
            e.reals(&[a, b, c][..n]);
        }
        IParams::VirtualSiteN { n, a } => {
            e.int(n);
            e.real(a);
        }
        IParams::Cmap { cmap_a, cmap_b } => e.ints(&[cmap_a, cmap_b]),
    }
    Ok(())
}

/// `do_ffparams`, writing.
fn do_ffparams(e: &mut Encoder, ff: &FfParams) -> GmxResult<()> {
    e.int(ff.atnr);
    e.count(ff.functype.len())?;
    check_len(ff.iparams.len(), ff.functype.len(), "sets of interaction parameters")?;
    ff.functype.iter().for_each(|f| e.int(f.index() as i32));
    e.double(ff.reppow);
    e.real(ff.fudge_qq);
    for (f, p) in ff.functype.iter().zip(&ff.iparams) {
        do_iparams(e, *f, p)?;
    }
    Ok(())
}

fn do_ilists(e: &mut Encoder, lists: &InteractionLists) -> GmxResult<()> {
    for ftype in ALL_INTERACTION_FUNCTIONS {
        let atoms = &lists[ftype].iatoms;
        e.count(atoms.len())?;
        e.ints(atoms);
    }
    Ok(())
}

/// `do_atoms`, writing.
fn do_atoms(e: &mut Encoder, a: &Atoms, symbols: &Symbols<'_>) -> GmxResult<()> {
    e.count(a.atom.len())?;
    e.count(a.resinfo.len())?;
    for at in &a.atom {
        e.reals(&[at.m, at.q, at.m_b, at.q_b]);
        e.ushort(at.type_);
        e.ushort(at.type_b);
        e.ints(&[at.ptype as i32, at.resind, at.atomnumber]);
    }
    for names in [&a.atomname, &a.atomtype, &a.atomtype_b] {
        check_len(names.len(), a.atom.len(), "names of atoms")?;
        symbols.write_all(e, names)?;
    }
    for r in &a.resinfo {
        symbols.write(e, &r.name)?;
        e.int(r.nr);
        e.uchar(r.ic);
    }
    Ok(())
}

/// `do_moltype`, writing.
fn do_moltype(e: &mut Encoder, m: &MolType, symbols: &Symbols<'_>) -> GmxResult<()> {
    symbols.write(e, &m.name)?;
    do_atoms(e, &m.atoms, symbols)?;
    do_ilists(e, &m.ilist)?;
    // The charge groups that every atom used to have: one atom each.
    let natoms = m.atoms.atom.len();
    e.count(natoms)?;
    (0..=natoms).try_for_each(|i| e.count(i))?;
    // doListOfLists
    e.count(m.excls.ranges.len().saturating_sub(1))?;
    e.count(m.excls.elements.len())?;
    e.ints(&m.excls.ranges);
    e.ints(&m.excls.elements);
    Ok(())
}

/// `do_mtop`, writing.
fn do_mtop(e: &mut Encoder, m: &Mtop) -> GmxResult<()> {
    let symbols = Symbols::new(m)?;
    e.count(symbols.strings.len())?;
    symbols.strings.iter().try_for_each(|s| e.string(s))?;
    symbols.write(e, &m.name)?;
    do_ffparams(e, &m.ffparams)?;
    e.count(m.moltype.len())?;
    m.moltype.iter().try_for_each(|t| do_moltype(e, t, &symbols))?;
    e.count(m.molblock.len())?;
    for b in &m.molblock {
        let kind = usize::try_from(b.type_).ok().and_then(|t| m.moltype.get(t));
        let kind = kind.ok_or_else(|| bad(format!("no molecule type {}", b.type_)))?;
        e.ints(&[b.type_, b.nmol]);
        e.count(kind.atoms.atom.len())?;
        for x in [&b.posres_xa, &b.posres_xb] {
            e.count(x.len())?;
            e.rvecs(x);
        }
    }
    e.int(m.natoms);
    e.bool(m.intermolecular_ilist.is_some());
    if let Some(lists) = &m.intermolecular_ilist {
        do_ilists(e, lists)?;
    }
    // do_cmap
    let grids = &m.ffparams.cmap_grids;
    let extent = grids.first().map_or(0, |g| g.extent);
    e.count(grids.len())?;
    e.count(extent)?;
    for g in grids {
        check_len(g.points.len(), extent * extent, "points of a CMAP grid")?;
        g.points.iter().for_each(|p| e.reals(p));
    }
    // do_groups
    for g in &m.groups.groups {
        e.count(g.len())?;
        e.ints(g);
    }
    e.count(m.groups.group_names.len())?;
    symbols.write_all(e, &m.groups.group_names)?;
    for numbers in &m.groups.group_numbers {
        e.count(numbers.len())?;
        numbers.iter().for_each(|&n| e.uchar(n));
    }
    e.int64(m.intermolecular_exclusion_group.len() as i64);
    e.ints(&m.intermolecular_exclusion_group);
    Ok(())
}

/// `do_fepvals`, writing. Also returns the number of lambda states.
fn do_fepvals(e: &mut Encoder, f: &FepVals) -> GmxResult<usize> {
    let n = usize::try_from(f.n_lambda)
        .map_err(|_| bad(format!("negative number of lambda states ({})", f.n_lambda)))?;
    e.int(f.init_fep_state);
    e.double(f.init_lambda_without_states);
    e.double(f.delta_lambda);
    e.int(f.n_lambda);
    if n > 0 {
        for lambdas in &f.all_lambda {
            check_len(lambdas.len(), n, "lambda states")?;
            e.doubles(lambdas);
            f.separate_dvdl.iter().for_each(|&v| e.bool(v));
        }
    }
    if f.sc_r_power != 6.0 {
        return Err(bad(format!("only sc-r-power = 6 is supported, not {}", f.sc_r_power)));
    }
    e.real(f.sc_alpha);
    e.int(f.sc_power);
    e.reals(&[f.sc_r_power, f.sc_sigma]);
    e.bool(f.sc_coul);
    e.ints(&[f.nstdhdl, f.separate_dhdl_file, f.dhdl_derivatives, f.dh_hist_size]);
    e.double(f.dh_hist_spacing);
    e.ints(&[f.dhdl_print_energy, f.softcore_function]);
    e.reals(&[f.sc_gapsys_scale_linpoint_lj, f.sc_gapsys_scale_linpoint_q, f.sc_gapsys_sigma_lj]);
    e.int(f.lambda_neighbors);
    Ok(n)
}

/// `do_expandedvals`, writing.
fn do_expandedvals(e: &mut Encoder, v: &ExpandedVals, n: usize) -> GmxResult<()> {
    for list in [&v.init_lambda_weights, &v.init_lambda_counts, &v.init_wl_histogram_counts] {
        check_len(list.len(), n, "values for the lambda states")?;
    }
    e.reals(&v.init_lambda_weights);
    e.ints(&[v.nstexpanded, v.elmcmove, v.elamstats, v.lmc_repeats, v.gibbsdeltalam]);
    e.ints(&[v.lmc_forced_nstart, v.lmc_seed]);
    e.real(v.mc_temp);
    e.bool(v.symmetrized_t_matrix);
    e.ints(&[v.nst_tij, v.minvarmin, v.c_range]);
    e.reals(&[v.wl_scale, v.wl_ratio, v.init_wl_delta]);
    e.bool(v.wl_oneovert);
    e.ints(&[v.elmceq, v.equil_steps, v.equil_samples, v.equil_n_at_lam]);
    e.reals(&[v.equil_wl_delta, v.equil_ratio]);
    e.reals(&v.init_lambda_counts);
    e.reals(&v.init_wl_histogram_counts);
    Ok(())
}

/// The options of the groups.
fn do_group_options(e: &mut Encoder, o: &GroupOptions) -> GmxResult<()> {
    let number = |n: i32| usize::try_from(n).map_err(|_| bad(format!("{n} groups")));
    let (ngtc, ngener) = (number(o.ngtc)?, number(o.ngener)?);
    e.ints(&[o.ngtc, o.nhchainlength]);
    e.count(o.acceleration.len())?;
    e.ints(&[o.ngfrz, o.ngener]);
    for list in [&o.nrdf, &o.ref_t, &o.tau_t] {
        check_len(list.len(), ngtc, "values for the temperature coupling groups")?;
        e.reals(list);
    }
    check_len(o.n_freeze.len(), number(o.ngfrz)?, "freeze groups")?;
    e.ints(o.n_freeze.as_flattened());
    e.rvecs(&o.acceleration);
    check_len(o.egp_flags.len(), ngener * ngener, "pairs of energy groups")?;
    e.ints(&o.egp_flags);
    for list in [&o.annealing, &o.anneal_npoints] {
        check_len(list.len(), ngtc, "values for simulated annealing")?;
        e.ints(list);
    }
    for list in [&o.anneal_time, &o.anneal_temp] {
        check_len(list.len(), ngtc, "groups with annealing points")?;
    }
    for ((&n, time), temp) in o.anneal_npoints.iter().zip(&o.anneal_time).zip(&o.anneal_temp) {
        for list in [time, temp] {
            check_len(list.len(), number(n)?, "annealing points")?;
            e.reals(list);
        }
    }
    Ok(())
}

/// The parameters of a module that is on.
fn module<T: Clone>(on: bool, params: Option<&T>, what: &str) -> GmxResult<Option<T>> {
    match (on, params) {
        (true, None) => Err(bad(format!("{what} is on, but has no parameters"))),
        (true, Some(p)) => Ok(Some(p.clone())),
        (false, _) => Ok(None),
    }
}

/// `do_inputrec`, writing.
#[allow(clippy::too_many_lines)]
fn do_inputrec(e: &mut Encoder, ir: &InputRec) -> GmxResult<()> {
    e.int(ir.e_i);
    e.int64(ir.nsteps);
    e.int64(ir.init_step);
    e.int(ir.simulation_part);
    e.bool(ir.use_mts);
    if ir.use_mts {
        e.count(ir.mts_levels.len())?;
        ir.mts_levels.iter().for_each(|l| e.ints(&[l.force_groups, l.step_factor]));
    }
    e.real(ir.mass_repartition_factor);
    e.int(ir.ensemble_temperature_setting);
    e.real(ir.ensemble_temperature);
    // The zeros were ns_type and ndelta.
    e.ints(&[ir.cutoff_scheme, 0, ir.nstlist, 0]);
    e.real(ir.rtpi);
    e.ints(&[ir.nstcomm, ir.comm_mode, ir.nstcgsteep, ir.nbfgscorr]);
    e.doubles(&[ir.init_t, ir.delta_t]);
    e.reals(&[ir.verletbuf_tol, ir.verlet_buffer_pressure_tolerance, ir.rlist]);
    // nstcalclr
    e.int(-1);
    e.ints(&[ir.coulombtype, ir.coulomb_modifier]);
    e.reals(&[ir.rcoulomb_switch, ir.rcoulomb]);
    e.ints(&[ir.vdwtype, ir.vdw_modifier]);
    e.reals(&[ir.rvdw_switch, ir.rvdw]);
    e.int(ir.e_disp_corr);
    e.reals(&[ir.epsilon_r, ir.epsilon_rf, ir.tabext, ir.fourier_spacing]);
    e.ints(&[ir.nkx, ir.nky, ir.nkz, ir.pme_order]);
    e.reals(&[ir.ewald_rtol, ir.ewald_rtol_lj]);
    e.int(ir.ewald_geometry);
    e.real(ir.epsilon_surface);
    e.int(ir.ljpme_combination_rule);
    e.bool(ir.continuation);
    e.int(ir.etc);
    e.bool(ir.print_nh_chains);
    e.ints(&[ir.nsttcouple, ir.epc, ir.epct, ir.nstpcouple]);
    e.real(ir.tau_p);
    matrix(e, &ir.ref_p);
    matrix(e, &ir.compress);
    e.int(ir.refcoord_scaling);
    e.count(ir.posres_com.len())?;
    check_len(ir.posres_com_b.len(), ir.posres_com.len(), "centres of position restraints")?;
    e.rvecs(&ir.posres_com);
    e.rvecs(&ir.posres_com_b);
    e.real(ir.shake_tol);
    e.int(ir.efep);
    let n_lambda = do_fepvals(e, &ir.fepvals)?;
    e.bool(ir.sim_temp);
    if let Some(s) = module(ir.sim_temp, ir.simtempvals.as_ref(), "simulated tempering")? {
        e.int(s.scale);
        e.reals(&[s.high, s.low]);
        check_len(s.temperatures.len(), n_lambda, "temperatures of simulated tempering")?;
        e.reals(&s.temperatures);
    }
    e.bool(ir.expanded);
    if let Some(v) = module(ir.expanded, ir.expandedvals.as_ref(), "the expanded ensemble")? {
        do_expandedvals(e, &v, n_lambda)?;
    }
    e.ints(&[ir.e_disre, ir.e_disre_weighting]);
    e.bool(ir.disre_mixed);
    e.reals(&[ir.dr_fc, ir.dr_tau]);
    e.int(ir.nstdisreout);
    e.reals(&[ir.orires_fc, ir.orires_tau]);
    e.int(ir.nstorireout);
    e.reals(&[ir.em_stepsize, ir.em_tol]);
    e.bool(ir.shake_sor);
    e.int(ir.niter);
    e.real(ir.fc_stepsize);
    e.ints(&[ir.e_constr_alg, ir.n_proj_order]);
    e.real(ir.lincs_warn_angle);
    e.int(ir.n_lincs_iter);
    e.real(ir.bd_fric);
    e.int64(ir.ld_seed);
    matrix(e, &ir.deform);
    e.real(ir.cos_accel);
    e.ints(&ir.userint);
    e.reals(&ir.userreal);
    e.bool(ir.pull);
    if let Some(mut p) = module(ir.pull, ir.pull_params.as_ref(), "pulling")? {
        do_pull(e, &mut p, TPX_VERSION)?;
    }
    e.bool(ir.do_awh);
    if let Some(mut p) = module(ir.do_awh, ir.awh_params.as_ref(), "AWH")? {
        do_awh(e, &mut p, TPX_VERSION)?;
    }
    e.bool(ir.rot);
    if let Some(mut p) = module(ir.rot, ir.rot_params.as_ref(), "enforced rotation")? {
        for g in &p.grp {
            check_len(g.x_ref.len(), g.ind.len(), "reference positions of a rotation group")?;
        }
        do_rot(e, &mut p)?;
    }
    e.bool(ir.imd);
    if ir.imd {
        e.count(ir.imd_atoms.len())?;
        e.ints(&ir.imd_atoms);
    }
    do_group_options(e, &ir.opts)?;
    e.ints(&[ir.nwall, ir.wall_type]);
    e.real(ir.wall_r_linpot);
    e.ints(&ir.wall_atomtype);
    e.reals(&ir.wall_density);
    e.real(ir.wall_ewald_zfac);
    e.int(ir.e_swap_coords);
    let swap = module(ir.e_swap_coords != 0, ir.swap_params.as_ref(), "swapping")?;
    if let Some(mut p) = swap {
        do_swap(e, &mut p, TPX_VERSION)?;
    }
    // QM/MM: a scheme, a factor, and for each group what is no longer used.
    e.bool(ir.qmmm);
    e.int(-1);
    e.real(-1.0);
    e.int(ir.opts.ng_qm);
    if ir.qmmm {
        for _ in 0..ir.opts.ng_qm {
            e.ints(&[0; 4]);
        }
        for _ in 0..ir.opts.ng_qm {
            e.bool(false);
        }
        for _ in 0..ir.opts.ng_qm {
            e.ints(&[0; 7]);
        }
    }
    write_object(e, &ir.params, 0)?;
    write_object(e, &ir.internal_parameters, 0)
}

/// `do_tpx_body`, writing.
pub(super) fn do_body(e: &mut Encoder, tpr: &Tpr) -> GmxResult<()> {
    let state = &tpr.state;
    for m in [&state.box_, &state.box_rel, &state.boxv] {
        matrix(e, m);
    }
    // Used to be variables of the Berendsen thermostat.
    for _ in 0..tpr.header.ngtc {
        e.real(0.0);
    }
    let mtop = tpr.mtop.as_ref().ok_or_else(|| bad("a run input file needs a topology"))?;
    do_mtop(e, mtop)?;
    let natoms = usize::try_from(tpr.header.natoms).map_err(|_| bad("negative number of atoms"))?;
    for v in [&state.x, &state.v].into_iter().flatten() {
        check_len(v.len(), natoms, "positions or velocities")?;
        e.rvecs(v);
    }
    if let Some(ir) = &tpr.ir {
        e.int(ir.pbc_type);
        e.bool(ir.periodic_mols);
        do_inputrec(e, ir)?;
    }
    Ok(())
}
