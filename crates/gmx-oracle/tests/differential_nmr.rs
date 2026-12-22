// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 test of distance and orientation restraints against `disre.cpp` and `orires.cpp`:
//! random restraints between atoms of real systems, over a few steps with averages.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_bonded::Flavor;
use gmx_bonded::distance_restraints::{DistanceRestraintSettings, DistanceRestraints};
use gmx_bonded::orientation_restraints::{OrientationRestraintSettings, OrientationRestraints};
use gmx_core::RVec;
use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc, PbcType};
use gmx_io::tpr::{self, Tpr};
use gmx_testkit::{Gen, refdata};
use gmx_topology::whole::MoleculeGraph;
use gmx_topology::{IParams, InteractionFunction as F, LocalTopology};

/// Two atoms of the first molecule that are less than half a box apart, so that the molecule
/// can be made whole.
fn pair(g: &mut Gen, x: &[RVec], n: usize, box_size: f32) -> [i32; 2] {
    loop {
        let [a, b] = [(); 2].map(|()| g.below(n as u64) as usize);
        let far = (0..3).any(|d| (x[a][d] - x[b][d]).abs() > 0.5 * box_size - 0.1);
        if a != b && !far {
            return [a as i32, b as i32];
        }
    }
}

fn add_distances(g: &mut Gen, tpr: &mut Tpr, x: &[RVec]) {
    let box_size = tpr.state.box_[2][2];
    let mtop = tpr.mtop.as_mut().unwrap();
    let n = mtop.moltype[0].atoms.atom.len();
    for label in 0..g.int(1, 12) as i32 {
        let type_ = mtop.ffparams.iparams.len() as i32;
        let low = g.f32(0.0, 0.8);
        let up1 = low + g.f32(0.0, 0.3);
        mtop.ffparams.functype.push(F::DistanceRestraints);
        mtop.ffparams.iparams.push(IParams::DistanceRestraint {
            low,
            up1,
            up2: up1 + g.pick(&[0.0, 0.05, 0.5, -0.1]),
            kfac: g.pick(&[1.0, 0.0, 2.5]),
            type_: g.int(1, 2) as i32,
            label,
            npair: 0,
        });
        for _ in 0..g.int(1, 4) {
            mtop.moltype[0].ilist[F::DistanceRestraints].push(type_, &pair(g, x, n, box_size));
        }
    }
    let ir = tpr.ir.as_mut().unwrap();
    ir.e_disre_weighting = g.int(0, 1) as i32;
    ir.disre_mixed = g.chance(0.5);
    ir.dr_fc = if g.chance(0.1) { 0.0 } else { g.f32(100.0, 2000.0) };
    ir.dr_tau = g.pick(&[0.0, 0.01, 1.0, 50.0, -0.5]);
}

fn add_orientations(g: &mut Gen, tpr: &mut Tpr, x: &[RVec]) {
    let box_size = tpr.state.box_[2][2];
    let mtop = tpr.mtop.as_mut().unwrap();
    let n = mtop.moltype[0].atoms.atom.len();
    let num_experiments = g.int(1, 3) as i32;
    for label in 0..g.int(6, 40) as i32 {
        let type_ = mtop.ffparams.iparams.len() as i32;
        mtop.ffparams.functype.push(F::OrientationRestraints);
        mtop.ffparams.iparams.push(IParams::OrientationRestraint {
            ex: label % num_experiments,
            power: g.int(0, 3) as i32,
            label,
            c: g.f32(-6.0, 6.0),
            obs: g.f32(-5.0, 5.0),
            kfac: if g.chance(0.1) { 0.0 } else { g.f32(0.1, 2.0) },
        });
        mtop.moltype[0].ilist[F::OrientationRestraints].push(type_, &pair(g, x, n, box_size));
    }
    let ir = tpr.ir.as_mut().unwrap();
    ir.orires_fc = if g.chance(0.1) { 0.0 } else { g.f32(0.1, 100.0) };
    ir.orires_tau = g.pick(&[0.0, 0.01, 1.0, 50.0]);
}

/// The values in the order of the shim.
fn ours(tpr: &Tpr, steps: &[Vec<RVec>], mol_pbc: bool, virial: bool) -> Vec<f32> {
    let (ir, mtop) = (tpr.ir.as_ref().unwrap(), tpr.mtop.as_ref().unwrap());
    let top = LocalTopology::generate(mtop, false).unwrap();
    let iparams = &mtop.ffparams.iparams;
    let graph = MoleculeGraph::new(&top.il, steps[0].len()).unwrap();
    let mut distances = DistanceRestraints::new(
        mtop,
        DistanceRestraintSettings {
            ensemble: ir.e_disre == 2,
            conservative: ir.e_disre_weighting == 0,
            mixed: ir.disre_mixed,
            force_constant: ir.dr_fc,
            tau: ir.dr_tau,
            delta_t: ir.delta_t,
        },
    )
    .unwrap();
    let settings = OrientationRestraintSettings {
        force_constant: ir.orires_fc,
        tau: ir.orires_tau,
        delta_t: ir.delta_t,
    };
    let x = tpr.state.x.as_ref().unwrap();
    let mut orientations = OrientationRestraints::new(mtop, settings, false, x).unwrap();
    let pbc = Pbc::new(PbcType::Xyz, &tpr.state.box_).unwrap();
    let pbc = mol_pbc.then_some(&pbc);
    let flavor = if virial { Flavor::ForcesAndVirialAndEnergy } else { Flavor::ForcesAndEnergy };

    let mut out = Vec::new();
    for x in steps {
        let mut f = vec![[0.0; 3]; x.len()];
        let mut fshift = vec![[0.0; 3]; NUM_SHIFT_VECTORS];
        if let Some(o) = &mut orientations {
            let shifts = graph.shifts(PbcType::Xyz, &tpr.state.box_, x).unwrap().0;
            let whole = graph.shifted(&shifts, &tpr.state.box_, x);
            out.push(o.prepare(&top, iparams, &whole, x, pbc).unwrap());
        }
        if let Some(d) = &mut distances {
            d.prepare(&top, x, pbc).unwrap();
            let (energy, violation) =
                d.forces(&top, iparams, x, &mut f, &mut fshift, pbc, flavor).unwrap();
            out.extend([energy, violation]);
            out.extend(d.distances().0);
            out.extend(d.distances().1);
            d.update_history();
        }
        if let Some(o) = &mut orientations {
            out.push(o.forces(&top, iparams, x, &mut f, &mut fshift, pbc, flavor).unwrap());
            out.extend(o.orientations());
            out.extend(o.orientations_now().unwrap_or(o.orientations()));
            out.extend(o.eigen_output().unwrap());
            o.update_history();
        }
        out.extend(f.iter().flatten());
        out.extend(fshift.iter().flatten());
    }
    out
}

#[test]
fn restraints_match_upstream() {
    let mut g = Gen::new(0x4e4d);
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join("nmr.tpr");
    let (mut num_values, mut num_forces) = (0, 0);
    for case in 0..300 {
        // A protein in water, a peptide, and copies of a molecule, whose restraints are one.
        let name = ["runs/md-solute", "mdrun/alanine-field", "mdrun/spc216-rf"][case % 3];
        let mut tpr = tpr::read_file(refdata::path(&format!("{name}.tpr"))).unwrap();
        let start = {
            let (mtop, x) = (tpr.mtop.as_ref().unwrap(), tpr.state.x.as_ref().unwrap());
            let top = LocalTopology::generate(mtop, false).unwrap();
            let graph = MoleculeGraph::new(&top.il, x.len()).unwrap();
            graph.shifted(
                &graph.shifts(PbcType::Xyz, &tpr.state.box_, x).unwrap().0,
                &tpr.state.box_,
                x,
            )
        };
        let copies = tpr.mtop.as_ref().unwrap().molblock[0].nmol > 1;
        tpr.ir.as_mut().unwrap().e_disre = if copies { 2 } else { g.int(1, 2) as i32 };
        let kinds = if copies { 1 } else { g.int(1, 3) };
        if kinds & 1 != 0 {
            add_distances(&mut g, &mut tpr, &start);
        }
        if kinds & 2 != 0 {
            add_orientations(&mut g, &mut tpr, &start);
        }
        tpr::write_file(&path, &tpr, "test").unwrap();
        // The numbers of pairs are set when the file is read.
        let tpr = tpr::read_file(&path).unwrap();
        let b = tpr.state.box_;
        // With other periodic images of some atoms.
        let step = |g: &mut Gen| {
            let mut x = start.clone();
            for x in &mut x {
                let image = if case % 4 == 0 { g.int(0, 1) as f32 } else { 0.0 };
                for d in 0..3 {
                    x[d] += g.f32(-0.04, 0.04) + image * b[2][d];
                }
            }
            x
        };
        let steps: Vec<Vec<RVec>> = (0..3).map(|_| step(&mut g)).collect();
        let (mol_pbc, virial) = (case % 4 == 0 || g.chance(0.5), g.chance(0.5));
        let a = ours(&tpr, &steps, mol_pbc, virial);
        // SAFETY: the file was read by the port, and its restraints are of the kinds that
        // GROMACS takes.
        let b = unsafe { gmx_oracle::nmr::restraints(&path, &steps, mol_pbc, virial) }.unwrap();
        assert_eq!(a.len(), b.len(), "case {case}, {name}");
        for (i, (a, b)) in a.iter().zip(&b).enumerate() {
            let same = a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
            assert!(same, "case {case}, {name}, value {i}: {a} {b}");
        }
        num_values += a.len();
        num_forces += a.iter().rev().take(steps[0].len()).filter(|v| **v != 0.0).count();
    }
    assert!(num_values > 100_000 && num_forces > 500, "{num_values} {num_forces}");
}
