// SPDX-License-Identifier: LGPL-2.1-or-later

//! Differential test: the smallest cell of a domain decomposition for the displacement of
//! atoms or update groups is that of GROMACS (`minCellSizeForAtomDisplacement`).
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_constraints::update_groups::groupings;
use gmx_constraints::{RangeSettings, VirtualSites, constraint_range};
use gmx_domdec::bonded_distance::bonded_distances;
use gmx_integrate::verlet_buffer::min_cell_size_for_atom_displacement;
use gmx_io::tpr;
use gmx_oracle::groups::{
    bonded_distances as their_bonded_distances, constraint_range as their_constraint_range,
    min_cell_for_displacement,
};
use gmx_testkit::{Gen, refdata};
use gmx_topology::{IParams, InteractionFunction as F};

/// The run inputs of the reference data with other integrators, thermostats, temperatures,
/// intervals between searches and time steps, and with bonds as constraints so that there
/// are update groups of several kinds.
#[test]
fn cells_for_displacement_are_those_of_upstream() {
    let dir = std::env::temp_dir().join(format!("gmx-cell-size-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("changed.tpr");
    let mut g = Gen::new(0x6203);
    let (mut cases, mut with_groups, mut buffer, mut zero) = (0, 0, 0, 0);
    let mut cells = Vec::new();
    for name in [
        "tpr/alanine-posres",
        "tpr/alanine-vsite",
        "tpr/glycine-nocons",
        "tpr/villin-pme",
        "tpr/spc-methanol",
        "tpr/tip5p",
        "tpr/spc216-rf-nh",
        "tpr/spc216-pme-npt",
        "tpr/argon12-md",
        "tpr/nonanol-fep",
        "ranks/lysozyme",
        "runs/em-steep-solute",
    ] {
        let base = tpr::read_file(refdata::path(&format!("{name}.tpr"))).unwrap();
        for round in 0..30 {
            let mut input = base.clone();
            let ir = input.ir.as_mut().unwrap();
            // md, sd, bd, md-vv, steep.
            ir.e_i = g.pick(&[0, 0, 3, 3, 9, 9, 10, 1]);
            ir.etc = g.pick(&[0, 1, 2, 5]);
            ir.nstlist = g.pick(&[1, 5, 10, 20, 40, 100]);
            ir.delta_t = g.pick(&[0.0005, 0.001, 0.002, 0.004]);
            ir.bd_fric = g.pick(&[0.0, 0.0, 500.0]);
            ir.efep = if g.chance(0.2) { 1 } else { ir.efep };
            // Without an estimate the cell is the buffer beyond the longer cut-off.
            if g.chance(0.5) {
                if g.chance(0.5) { ir.rvdw *= 0.8 } else { ir.rcoulomb *= 0.8 }
            }
            for (t, tau) in ir.opts.ref_t.iter_mut().zip(&mut ir.opts.tau_t) {
                *t = g.pick(&[0.0, 1.0, 100.0, 300.0, 300.0, 450.0, 2000.0]);
                *tau = g.pick(&[-1.0, 0.1, 1.0, 2.0]);
            }
            let mtop = input.mtop.as_mut().unwrap();
            let params = &mut mtop.ffparams;
            let mut kinds = Vec::new();
            for _ in 0..2 {
                let d = g.f32(0.09, 0.16);
                params.functype.push(F::Constraints);
                params.iparams.push(IParams::Constraint { d_a: d, d_b: d });
                kinds.push(params.iparams.len() as i32 - 1);
            }
            let share = g.pick(&[0.0, 0.5, 1.0]);
            let hydrogens_only = g.chance(0.6);
            for molecule in &mut mtop.moltype {
                let light: Vec<bool> = molecule.atoms.atom.iter().map(|a| a.m < 1.5).collect();
                let all = std::mem::take(&mut molecule.ilist[F::Bonds].iatoms);
                for bond in all.chunks(3) {
                    let with_h = light[bond[1] as usize] || light[bond[2] as usize];
                    if (with_h || !hydrogens_only) && g.chance(share) {
                        let kind = if with_h { kinds[0] } else { g.pick(&kinds) };
                        molecule.ilist[F::Constraints].iatoms.extend([kind, bond[1], bond[2]]);
                    } else {
                        molecule.ilist[F::Bonds].iatoms.extend(bond);
                    }
                }
            }
            tpr::write_file(&path, &input, "test").unwrap();
            let (ir, mtop) = (input.ir.as_ref().unwrap(), input.mtop.as_ref().unwrap());
            let groups = groupings(mtop).unwrap().ok();
            for (use_groups, chance, per_atom) in
                [(false, 1e-12_f32, false), (false, 1e-8, true), (true, 1e-12, false)]
            {
                let what = format!("{name}, round {round}, groups {use_groups}, {chance}");
                let theirs = min_cell_for_displacement(&path, use_groups, chance, per_atom);
                let theirs = theirs.expect(&what);
                let no_groups = Vec::new();
                let ours = match (use_groups, &groups) {
                    (true, None) => {
                        assert_eq!(theirs, None, "{what}");
                        continue;
                    }
                    (true, Some(groups)) => groups,
                    (false, _) => &no_groups,
                };
                let ours = min_cell_size_for_atom_displacement(mtop, ir, ours, chance, per_atom);
                let (ours, theirs) = (ours.expect(&what), theirs.expect(&what));
                assert_eq!(ours.to_bits(), theirs.to_bits(), "{what}: {ours} {theirs}");
                cases += 1;
                with_groups += usize::from(use_groups);
                let (dynamics, md) = (matches!(ir.e_i, 0 | 3 | 9 | 10), matches!(ir.e_i, 0 | 10));
                let no_estimate = !dynamics || (md && ir.etc == 0);
                buffer += usize::from(no_estimate);
                zero += usize::from(!no_estimate && ours == 0.0);
                if !no_estimate && ours > 0.0 {
                    cells.push(ours);
                }
            }
        }
    }
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    cells.sort_by(f32::total_cmp);
    let (least, most) = (cells[0], cells[cells.len() - 1]);
    eprintln!("{cases} cases, {with_groups} with groups, {buffer} from the buffer, {zero} zero");
    eprintln!("{} estimates from {least} to {most}", cells.len());
    assert!(cases > 700 && with_groups > 100 && cells.len() > 300, "{cases} {with_groups}");
    assert!(least < 0.05 && most > 0.5, "{least} {most}");
}

/// The range of constraints for P-LINCS, with constraints of random lengths in both states in
/// place of bonds, for several orders, integrators and paths of λ.
#[test]
fn ranges_of_constraints_are_those_of_upstream() {
    let dir = std::env::temp_dir().join(format!("gmx-constraint-range-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("changed.tpr");
    let mut g = Gen::new(0x6204);
    let mut ranges = Vec::new();
    let (mut perturbed, mut cut_short, mut densely) = (0, 0, 0);
    for name in [
        "tpr/alanine-posres",
        "tpr/alanine-vsite",
        "tpr/glycine-nocons",
        "tpr/villin-pme",
        "tpr/spc-methanol",
        "tpr/nonanol-fep",
        "tpr/spc216-pme-npt",
        "ranks/lysozyme",
    ] {
        let base = tpr::read_file(refdata::path(&format!("{name}.tpr"))).unwrap();
        for round in 0..25 {
            let mut input = base.clone();
            let ir = input.ir.as_mut().unwrap();
            ir.e_i = g.pick(&[0, 0, 9, 1]);
            ir.n_proj_order = g.pick(&[1, 2, 4, 4, 6, 8, 12]);
            ir.efep = g.pick(&[0, 0, 1]);
            ir.fepvals.init_lambda_without_states = g.pick(&[0.0, 0.25, 1.0, -1.0]);
            ir.fepvals.delta_lambda = g.pick(&[0.0, 1e-5, -1e-5]);
            ir.init_step = g.pick(&[0, 1000]);
            ir.nsteps = g.pick(&[0, 50_000, -1]);
            let mtop = input.mtop.as_mut().unwrap();
            let params = &mut mtop.ffparams;
            let mut kinds = Vec::new();
            for _ in 0..4 {
                let d_a = if g.chance(0.25) { 0.0 } else { g.f32(0.09, 0.2) };
                let d_b = if g.chance(0.5) { d_a } else { g.f32(0.0, 0.25) };
                params.functype.push(g.pick(&[F::Constraints, F::ConstraintsNoCoupling]));
                params.iparams.push(IParams::Constraint { d_a, d_b });
                kinds.push(params.iparams.len() - 1);
            }
            let share = g.pick(&[0.0, 0.3, 1.0]);
            let functype = params.functype.clone();
            for molecule in &mut mtop.moltype {
                let all = std::mem::take(&mut molecule.ilist[F::Bonds].iatoms);
                for bond in all.chunks(3) {
                    if g.chance(share) {
                        let kind = g.pick(&kinds);
                        molecule.ilist[functype[kind]].iatoms.extend([
                            kind as i32,
                            bond[1],
                            bond[2],
                        ]);
                    } else {
                        molecule.ilist[F::Bonds].iatoms.extend(bond);
                    }
                }
            }
            // Water with constraints, so that the last molecule type is not the one with the
            // longest range, and a molecule in which every atom of nine is constrained to
            // every other, so that the walk is cut short.
            let (water, dense) = (g.chance(0.5), g.chance(0.2));
            for molecule in &mut mtop.moltype {
                let all = std::mem::take(&mut molecule.ilist[F::Settle].iatoms);
                if water {
                    for s in all.chunks(4) {
                        let kind = g.pick(&kinds);
                        let pairs = [kind as i32, s[1], s[2], kind as i32, s[1], s[3]];
                        molecule.ilist[functype[kind]].iatoms.extend(pairs);
                    }
                } else {
                    molecule.ilist[F::Settle].iatoms = all;
                }
                if dense && molecule.atoms.len() >= 9 {
                    for i in 0..9 {
                        for j in i + 1..9 {
                            let kind = g.pick(&kinds);
                            molecule.ilist[functype[kind]].iatoms.extend([kind as i32, i, j]);
                        }
                    }
                    densely += 1;
                }
            }
            tpr::write_file(&path, &input, "test").unwrap();
            let (ir, mtop) = (input.ir.as_ref().unwrap(), input.mtop.as_ref().unwrap());
            let settings = RangeSettings {
                order: ir.n_proj_order,
                dynamics: matches!(ir.e_i, 0 | 3 | 9 | 10),
                perturbed: ir.efep != 0,
                init_lambda: ir.fepvals.init_lambda_without_states,
                delta_lambda: ir.fepvals.delta_lambda,
                init_step: ir.init_step,
                nsteps: ir.nsteps,
            };
            let what = format!("{name}, round {round}, {settings:?}");
            let ours = constraint_range(mtop, &settings).expect(&what);
            let theirs = their_constraint_range(&path).expect(&what);
            assert_eq!(ours.to_bits(), theirs.to_bits(), "{what}: {ours} {theirs}");
            ranges.push(ours);
            perturbed += usize::from(settings.perturbed && ours > 0.0);
            cut_short += usize::from(ir.n_proj_order >= 8 && ours > 0.0);
        }
    }
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    ranges.sort_by(f32::total_cmp);
    let positive = ranges.iter().filter(|r| **r > 0.0).count();
    let most = ranges[ranges.len() - 1];
    eprintln!(
        "{} cases, {positive} with a range up to {most}, {perturbed} perturbed",
        ranges.len()
    );
    assert!(positive > 100 && perturbed > 30 && cut_short > 20 && most > 1.0, "{positive} {most}");
    assert!(densely > 10, "{densely}");
}

/// The longest distances in bonded interactions for all run inputs of the reference data, as
/// they are and with atoms moved by box vectors, without periodicity, with periodic
/// molecules, and with electrostatics for which exclusions bring no forces.
#[test]
fn bonded_distances_are_those_of_upstream() {
    let dir = std::env::temp_dir().join(format!("gmx-bonded-distance-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let changed = dir.join("changed.tpr");
    let mut g = Gen::new(0x6205);
    let (mut cases, mut refused, mut multi, mut exclusion, mut texts) = (0, 0, 0, 0, 0);
    for folder in ["tpr", "ranks", "runs"] {
        let mut paths: Vec<_> = std::fs::read_dir(refdata::path(folder))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "tpr"))
            .collect();
        paths.sort();
        for original in paths {
            let Ok(base) = tpr::read_file(&original) else { continue };
            if base.mtop.is_none() || base.state.x.is_none() || base.ir.is_none() {
                continue;
            }
            for round in 0..6 {
                let mut input = base.clone();
                let path = if round == 0 {
                    &original
                } else {
                    let ir = input.ir.as_mut().unwrap();
                    match round {
                        2 => ir.periodic_mols = true,
                        3 if ir.pbc_type == 0 => ir.pbc_type = 1,
                        4 => ir.coulombtype = g.pick(&[0, 1, 3, 7]),
                        _ => {}
                    }
                    // Atoms in other periodic images, most of them near their molecule.
                    if ir.pbc_type != 1 {
                        let b = input.state.box_;
                        for x in input.state.x.as_mut().unwrap() {
                            if g.chance(0.3) {
                                for v in b {
                                    let k = g.pick(&[-1.0_f32, 0.0, 0.0, 1.0]);
                                    for d in 0..3 {
                                        x[d] += k * v[d];
                                    }
                                }
                            }
                        }
                    }
                    tpr::write_file(&changed, &input, "test").unwrap();
                    &changed
                };
                let (ir, mtop) = (input.ir.as_ref().unwrap(), input.mtop.as_ref().unwrap());
                let x = input.state.x.as_ref().unwrap();
                for check_all in [true, false] {
                    let what = format!("{}, round {round}, all {check_all}", original.display());
                    let mut sites = |kind: usize, x: &mut [gmx_core::RVec]| {
                        let molt = &mtop.moltype[kind];
                        VirtualSites::new(&molt.ilist, &mtop.ffparams.iparams, x.len())?
                            .construct_positions(x, None)
                    };
                    let ours =
                        bonded_distances(mtop, ir, x, &input.state.box_, check_all, &mut sites);
                    let theirs = their_bonded_distances(path, check_all).expect(&what);
                    match (ours, theirs) {
                        (Ok(ours), Some((two, many, text))) => {
                            assert_eq!(ours.log(), text, "{what}");
                            let (r2, rm) = ours.radii();
                            assert_eq!(r2.to_bits(), two.to_bits(), "{what}: {r2} {two}");
                            assert_eq!(rm.to_bits(), many.to_bits(), "{what}: {rm} {many}");
                            cases += 1;
                            multi += usize::from(rm > 0.0);
                            exclusion += usize::from(
                                ours.two_body.is_some_and(|d| d.function.is_none() && d.r > 0.0),
                            );
                            texts += usize::from(ours.log().lines().count() == 3);
                        }
                        (Err(_), None) => refused += 1,
                        (ours, theirs) => panic!("{what}: {ours:?} {theirs:?}"),
                    }
                }
            }
        }
    }
    let _ = std::fs::remove_file(&changed);
    std::fs::remove_dir(&dir).unwrap();
    eprintln!("{cases} cases, {refused} refused, {multi} multi, {exclusion} by exclusions");
    assert!(cases > 1000 && multi > 500 && exclusion > 50 && texts > 500, "{cases} {multi}");
}
