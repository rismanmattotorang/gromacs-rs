// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties of distance and orientation restraints, and what they refuse. The numbers are
//! compared in `gmx-oracle/tests/differential_nmr.rs` and `gmx-integrate/tests/runs.rs`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_bonded::Flavor;
use gmx_bonded::distance_restraints::{
    DistanceHistory, DistanceRestraintSettings, DistanceRestraints,
};
use gmx_bonded::orientation_restraints::{
    OrientationHistory, OrientationRestraintSettings, OrientationRestraints,
};
use gmx_core::RVec;
use gmx_core::pbc::NUM_SHIFT_VECTORS;
use gmx_testkit::Gen;
use gmx_topology::mtop::{MolBlock, MolType};
use gmx_topology::{Atom, IParams, InteractionFunction as F, ListOfLists, LocalTopology, Mtop};

const N: usize = 12;

const DISTANCES: DistanceRestraintSettings = DistanceRestraintSettings {
    ensemble: false,
    conservative: true,
    mixed: false,
    force_constant: 1000.0,
    tau: 0.0,
    delta_t: 0.002,
};
const ORIENTATIONS: OrientationRestraintSettings =
    OrientationRestraintSettings { force_constant: 1.0, tau: 0.0, delta_t: 0.002 };

/// `copies` of a molecule of atoms of mass 1 with these interactions.
fn system(kind: F, list: &[(i32, [i32; 2])], iparams: Vec<IParams>, copies: i32) -> Mtop {
    let mut molecule = MolType::default();
    molecule.atoms.atom = vec![Atom { m: 1.0, ..Default::default() }; N];
    molecule.excls = ListOfLists::new(vec![0; N + 1], vec![]).unwrap();
    molecule.atoms.atomname = vec!["C".into(); N];
    for (type_, atoms) in list {
        molecule.ilist[kind].push(*type_, atoms);
    }
    let mut mtop = Mtop { natoms: N as i32 * copies, ..Default::default() };
    mtop.ffparams.functype = vec![kind; iparams.len()];
    mtop.ffparams.iparams = iparams;
    mtop.moltype = vec![molecule];
    mtop.molblock = vec![MolBlock { type_: 0, nmol: copies, ..Default::default() }];
    mtop
}

fn distance(type_: i32, label: i32, npair: i32) -> IParams {
    IParams::DistanceRestraint { low: 0.1, up1: 0.2, up2: 0.5, kfac: 1.0, type_, label, npair }
}

/// One restraint of two pairs, and one of a single pair.
fn distances(copies: i32) -> Mtop {
    let list = [(0, [0, 1]), (0, [2, 3]), (1, [4, 5])];
    system(F::DistanceRestraints, &list, vec![distance(1, 0, 2), distance(2, 1, 1)], copies)
}

fn orientations(n: i32, copies: i32) -> Mtop {
    let mut g = Gen::new(8);
    let list: Vec<_> = (0..n).map(|i| (i, [i % 11, i % 11 + 1])).collect();
    let params = (0..n)
        .map(|label| IParams::OrientationRestraint {
            ex: 0,
            power: 3,
            label,
            c: 0.001,
            obs: g.f32(-1.0, 1.0),
            kfac: 1.0,
        })
        .collect();
    system(F::OrientationRestraints, &list, params, copies)
}

fn positions(seed: u64) -> Vec<RVec> {
    let mut g = Gen::new(seed);
    (0..N).map(|_| std::array::from_fn(|_| g.f32(0.0, 1.0))).collect()
}

fn topology(mtop: &Mtop) -> LocalTopology {
    LocalTopology::generate(mtop, false).unwrap()
}

/// Energy, violations or deviation, and forces.
fn distance_forces(mtop: &Mtop, r: &mut DistanceRestraints, x: &[RVec]) -> (f32, f32, Vec<RVec>) {
    let (top, mut f) = (topology(mtop), vec![[0.0; 3]; x.len()]);
    let mut fshift = vec![[0.0; 3]; NUM_SHIFT_VECTORS];
    r.prepare(&top, x, None).unwrap();
    let iparams = &mtop.ffparams.iparams;
    let flavor = Flavor::ForcesAndEnergy;
    let (e, v) = r.forces(&top, iparams, x, &mut f, &mut fshift, None, flavor).unwrap();
    (e, v, f)
}

fn orientation_forces(
    mtop: &Mtop,
    r: &mut OrientationRestraints,
    x: &[RVec],
) -> (f32, f32, Vec<RVec>) {
    let (top, mut f) = (topology(mtop), vec![[0.0; 3]; x.len()]);
    let mut fshift = vec![[0.0; 3]; NUM_SHIFT_VECTORS];
    let iparams = &mtop.ffparams.iparams;
    let deviation = r.prepare(&top, iparams, x, x, None).unwrap();
    let flavor = Flavor::ForcesAndEnergy;
    let e = r.forces(&top, iparams, x, &mut f, &mut fshift, None, flavor).unwrap();
    (e, deviation, f)
}

/// Compares forces with differences of the energy.
fn assert_gradient(x: &[RVec], mut energy: impl FnMut(&[RVec]) -> (f32, f32, Vec<RVec>)) {
    let h = 1e-3;
    let f = energy(x).2;
    let largest = f.iter().flatten().fold(0.0_f32, |m, f| m.max(f.abs()));
    assert!(largest > 0.0);
    for i in 0..N {
        for d in 0..3 {
            let mut at = |by: f32| {
                let mut x = x.to_vec();
                x[i][d] += by;
                f64::from(energy(&x).0)
            };
            let want = -(at(h) - at(-h)) / (2.0 * f64::from(h));
            let got = f64::from(f[i][d]);
            assert!((got - want).abs() < 0.01 * f64::from(largest), "{i} {d}: {got} {want}");
        }
    }
}

#[test]
fn conservative_distance_forces_are_the_gradient() {
    let mtop = distances(1);
    for seed in 0..20 {
        let mut r = DistanceRestraints::new(&mtop, DISTANCES).unwrap().unwrap();
        assert_gradient(&positions(seed), |x| distance_forces(&mtop, &mut r, x));
    }
}

/// The tensor is the best one, so that the energy does not change with it to first order.
#[test]
fn orientation_forces_are_the_gradient() {
    let mtop = orientations(9, 1);
    for seed in 0..20 {
        // Pairs at bonding distances, where the potential is not too steep.
        let mut g = Gen::new(seed);
        let mut x: Vec<RVec> = vec![[0.0; 3]; N];
        for i in 1..N {
            let step = g.point(-1.0, 1.0);
            let scale = 0.15 / step.iter().map(|v| v * v).sum::<f32>().sqrt();
            x[i] = std::array::from_fn(|d| x[i - 1][d] + scale * step[d]);
        }
        let mut r = OrientationRestraints::new(&mtop, ORIENTATIONS, false, &x).unwrap().unwrap();
        assert_gradient(&x, |x| orientation_forces(&mtop, &mut r, x));
    }
}

#[test]
fn orientations_do_not_change_with_the_frame() {
    let mtop = orientations(9, 1);
    let x = positions(3);
    let mut r = OrientationRestraints::new(&mtop, ORIENTATIONS, false, &x).unwrap().unwrap();
    let (e, deviation, _) = orientation_forces(&mtop, &mut r, &x);
    let eigen = r.eigen_output().unwrap();
    assert!((eigen[0] + eigen[1] + eigen[2]).abs() < 1e-3 * eigen[0].abs());
    // A quarter turn about z, and a shift.
    let turned: Vec<RVec> = x.iter().map(|v| [-v[1] + 2.0, v[0] - 1.0, v[2] + 0.5]).collect();
    let (e2, deviation2, _) = orientation_forces(&mtop, &mut r, &turned);
    assert!((e - e2).abs() < 1e-3 * e && (deviation - deviation2).abs() < 1e-3 * deviation);
    // The tensors are given in the frame of the reference.
    for (a, b) in eigen.iter().zip(r.eigen_output().unwrap()) {
        assert!((a - b).abs() < 1e-2 * eigen[0].abs().max(1.0), "{a} {b}");
    }
}

/// In a structure that does not move the averages are what they are averages of.
#[test]
fn averages_of_what_is_constant() {
    let x = positions(5);
    let mtop = distances(1);
    let settings = DistanceRestraintSettings { tau: 0.01, ..DISTANCES };
    let mut r = DistanceRestraints::new(&mtop, settings).unwrap().unwrap();
    for _ in 0..30 {
        r.prepare(&topology(&mtop), &x, None).unwrap();
        for (r, rm3) in r.distances().0.iter().zip(r.distances().1) {
            assert!((r.powi(-3) - rm3).abs() < 1e-4 * rm3);
        }
        r.update_history();
    }
    assert!(r.history().unwrap().init_factor < 0.01);

    let mtop = orientations(9, 1);
    let settings = OrientationRestraintSettings { tau: 0.01, ..ORIENTATIONS };
    let mut r = OrientationRestraints::new(&mtop, settings, false, &x).unwrap().unwrap();
    for _ in 0..30 {
        orientation_forces(&mtop, &mut r, &x);
        let largest = r.orientations().iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        for (a, b) in r.orientations().iter().zip(r.orientations_now().unwrap()) {
            assert!((a - b).abs() < 1e-4 * largest, "{a} {b}");
        }
        r.update_history();
    }
    // It should be near 0 (F-124).
    assert_eq!(r.history().unwrap().init_factor, 1.0);
}

#[test]
fn restraints_that_make_no_sense_are_refused() {
    let none = Mtop::default();
    assert!(DistanceRestraints::new(&none, DISTANCES).unwrap().is_none());
    assert!(OrientationRestraints::new(&none, ORIENTATIONS, false, &[]).unwrap().is_none());

    let error = |mtop: &Mtop, s| DistanceRestraints::new(mtop, s).unwrap_err().to_string();
    assert!(error(&distances(2), DISTANCES).contains("ensemble averaging"));
    let ensemble = DistanceRestraintSettings { ensemble: true, ..DISTANCES };
    assert!(DistanceRestraints::new(&distances(2), ensemble).unwrap().is_some());
    let one = |types: [i32; 2], npair| {
        let list = types.map(|t| (t, [0, 1]));
        system(F::DistanceRestraints, &list, vec![distance(1, 0, npair); 3], 1)
    };
    assert!(error(&one([0, 2], 1), DISTANCES).contains("consecutive"));
    // In any order.
    assert!(DistanceRestraints::new(&one([1, 0], 1), DISTANCES).unwrap().is_some());
    assert!(error(&one([0, 0], 3), DISTANCES).contains("number of pairs"));

    let x = positions(1);
    let refused = |mtop: &Mtop, s, periodic, x: &[RVec]| {
        OrientationRestraints::new(mtop, s, periodic, x).unwrap_err().to_string()
    };
    assert!(refused(&orientations(5, 1), ORIENTATIONS, false, &x).contains("at least 6"));
    assert!(OrientationRestraints::new(&orientations(6, 1), ORIENTATIONS, false, &x).is_ok());
    assert!(refused(&orientations(6, 2), ORIENTATIONS, false, &x).contains("2 copies"));
    assert!(refused(&orientations(6, 1), ORIENTATIONS, true, &x).contains("periodic"));
    assert!(refused(&orientations(6, 1), ORIENTATIONS, false, &x[1..]).contains("position"));
    for tau in [-1.0, 1e-6, f32::NAN] {
        let settings = OrientationRestraintSettings { tau, ..ORIENTATIONS };
        assert!(refused(&orientations(6, 1), settings, false, &x).contains("averaged"));
    }
    let mut far = orientations(6, 1);
    if let IParams::OrientationRestraint { ex, .. } = &mut far.ffparams.iparams[0] {
        *ex = 6;
    }
    assert!(refused(&far, ORIENTATIONS, false, &x).contains("experiment"));
}

#[test]
fn what_does_not_fit_is_refused() {
    let x = positions(1);
    let (d, o) = (distances(1), orientations(6, 1));
    let (d_top, o_top) = (topology(&d), topology(&o));
    let settings = DistanceRestraintSettings { tau: 1.0, ..DISTANCES };
    let mut plain = DistanceRestraints::new(&d, DISTANCES).unwrap().unwrap();
    let mut averaged = DistanceRestraints::new(&d, settings).unwrap().unwrap();
    let history = |n| DistanceHistory { init_factor: 0.5, rm3tav: vec![1.0; n] };
    assert!(plain.set_history(history(3)).is_err() && averaged.set_history(history(4)).is_err());
    averaged.set_history(history(3)).unwrap();
    assert_eq!(averaged.history(), Some(&history(3)));
    assert!(plain.prepare(&o_top, &x, None).is_err());
    assert!(plain.prepare(&d_top, &x[..5], None).is_err());

    let settings = OrientationRestraintSettings { tau: 1.0, ..ORIENTATIONS };
    let mut plain = OrientationRestraints::new(&o, ORIENTATIONS, false, &x).unwrap().unwrap();
    let mut averaged = OrientationRestraints::new(&o, settings, false, &x).unwrap().unwrap();
    let history = |n| OrientationHistory { init_factor: 0.5, tensors: vec![1.0; n] };
    assert!(plain.set_history(history(30)).is_err() && averaged.set_history(history(6)).is_err());
    averaged.set_history(history(30)).unwrap();
    assert_eq!(averaged.history(), Some(&history(30)));
    let iparams = &o.ffparams.iparams;
    assert!(plain.prepare(&d_top, iparams, &x, &x, None).is_err());
    assert!(plain.prepare(&o_top, iparams, &x, &x[..3], None).is_err());
    assert!(plain.prepare(&o_top, iparams, &x[..3], &x, None).is_err());
    let nan = vec![[f32::NAN; 3]; N];
    assert!(plain.prepare(&o_top, iparams, &nan, &nan, None).is_err());
}
