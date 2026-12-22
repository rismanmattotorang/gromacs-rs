// SPDX-License-Identifier: LGPL-2.1-or-later
//! Stochastic and Brownian dynamics, velocity Verlet, kinetic energy, removal of
//! centre-of-mass motion, box deformation and virial: upstream's reference data, physics
//! and refused input.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::units::BOLTZ;
use gmx_core::{Matrix3, RVec};
use gmx_integrate::PressureCoupling;
use gmx_integrate::com::{ComRemoval, ComRemovalMode};
use gmx_integrate::coupling::pressure::Freeze;
use gmx_integrate::coupling::temperature::TemperatureGroup;
use gmx_integrate::deform::BoxDeformation;
use gmx_integrate::kinetic::{
    FlowProfile, KineticEnergy, KineticInput, compute_kinetic_energy, correct_for_flow_momentum,
    sum_ekin,
};
use gmx_integrate::update::{
    BdStep, SdConstants, SdStage, SdStep, UpdateAtoms, finish_update, sd_constants, update_bd,
    update_sd, update_vv_positions, update_vv_velocities,
};
use gmx_integrate::virial::calc_vir;
use gmx_testkit::{Gen, refdata};

const ZERO: Matrix3 = [[0.0; 3]; 3];
const MOBILE: Freeze<'static> = Freeze { dims: &[[false; 3]], groups: &[] };

fn atoms(inv_mass: &[f32]) -> UpdateAtoms<'_> {
    UpdateAtoms {
        inv_mass,
        shells: &[],
        freeze: MOBILE,
        tc_groups: &[],
        acceleration_groups: &[],
        acceleration: &[[0.0; 3]],
        global_index: &[],
    }
}

fn bath(temperature: f32, tau_t: f32) -> TemperatureGroup {
    TemperatureGroup { reference_temperature: temperature, tau_t, ..Default::default() }
}

fn sd_step(dt: f32, step: i64, seed: i64, constants: &[SdConstants]) -> SdStep<'_> {
    SdStep {
        dt,
        step,
        seed,
        constants,
        pcoupl: PressureCoupling::No,
        nstpcouple: 1,
        parrinello_rahman_m: &ZERO,
    }
}

#[test]
fn stochastic_dynamics_reference_data() {
    // Atoms, time step, steps, groups, temperature, tau_t, seed (`sc_langevinConfigs`).
    const CASES: [(usize, f64, i64, usize, f32, f32, i64); 17] = [
        (1, 0.001, 1, 1, 0.0, 2.0, 123),
        (1, 0.001, 1, 1, 0.0, 2.0, 12345),
        (1, 0.001, 1, 1, 100.0, 2.0, 123),
        (1, 0.001, 1, 1, 100.0, 0.0, 123),
        (1, 0.0005, 1, 1, 100.0, 2.0, 123),
        (1, 0.0005, 2, 1, 100.0, 2.0, 123),
        (1, 0.0025, 3, 1, 100.0, 2.0, 123),
        (1, 0.0025, 3, 1, 100.0, 2.0, 12345),
        (1, 0.0025, 3, 1, 500.0, 2.0, 123),
        (1, 0.0025, 20, 1, 0.0, 2.0, 123),
        (1, 0.0025, 20, 1, 100.0, 2.0, 123),
        (1, 0.0025, 20, 1, 100.0, 2.0, 12345),
        (10, 0.0025, 1, 1, 100.0, 2.0, 123),
        (10, 0.0025, 1, 2, 100.0, 2.0, 123),
        (10, 0.0025, 1, 2, 100.0, 2.0, 12345),
        (10, 0.0025, 1, 2, 100.0, 0.5, 123),
        (10, 0.0025, 1, 5, 100.0, 2.0, 12345),
    ];
    for (n, dt, steps, ngtc, t, tau, seed) in CASES {
        let file = format!(
            "mdlib/AllHardware_StochasticDynamicsTest_SimpleIntegration_{n}atoms_dt{}_{steps}steps_tcg{ngtc}_T{t}_tauT{}_seed{seed}.xml",
            dt * 1.0e6,
            tau * 1000.0
        );
        let expected = refdata::reals(&file).unwrap();
        assert_eq!(expected.len(), 6 * n, "{file}");
        let mut x: Vec<RVec> =
            (0..n).map(|i| [(i % 21) as f32, 6.5 - (i % 13) as f32, 0.0]).collect();
        let mut v = vec![[1.0, -2.0, 3.0]; n];
        let f = vec![[-3.0, 2.0, -1.0]; n];
        let inv_mass: Vec<f32> = (0..n).map(|i| 1.0 / (1.0 + i as f32)).collect();
        let groups: Vec<u16> = (0..n).map(|i| (i % ngtc) as u16).collect();
        let constants = sd_constants(dt, &vec![bath(t, tau); ngtc]);
        let a = UpdateAtoms { tc_groups: &groups, ..atoms(&inv_mass) };
        let mut xprime = vec![[0.0; 3]; n];
        for step in 0..steps {
            let p = sd_step(dt as f32, step, seed, &constants);
            update_sd(&p, SdStage::Combined, &a, &x, &mut xprime, &mut v, &f).unwrap();
            finish_update(&MOBILE, false, &xprime, &mut x).unwrap();
        }
        // The tolerance of upstream's test.
        let tolerance = steps as f64 * 5.0e-6;
        for (got, e) in x.iter().chain(&v).flatten().zip(&expected) {
            assert!((f64::from(*got) - e).abs() <= tolerance, "{file}: {got} vs {e}");
        }
    }
}

#[test]
fn virial_reference_data() {
    let x = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [1.0, 5.0, 9.0]];
    let f = [[0.9, 0.1, 0.3], [0.4, 0.7, 0.2], [0.5, 1.0, 0.6], [0.9, 0.7, 0.6]];
    let cases = [
        ("AllAtomsInBox", None),
        ("AllAtomsInBoxScrew", Some([10.0, 12.0, 14.0])),
        ("AtomsOutOfBoxScrewX", Some([5.0, 10.0, 12.0])),
        ("AtomsOutOfBoxScrewY", Some([10.0, 5.0, 12.0])),
        ("AtomsOutOfBoxScrewZ", Some([10.0, 12.0, 5.0])),
        ("AtomsOutOfBoxScrewXYZ", Some([4.0, 5.0, 6.0])),
    ];
    for (name, diagonal) in cases {
        let b = diagonal.map(|d: RVec| [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]]);
        let mut vir = ZERO;
        calc_vir(&x, &f, b.as_ref(), &mut vir).unwrap();
        let file = format!("mdlib/CalcvirTest_CanCalculateVirial{name}.xml");
        let expected = refdata::reals(&file).unwrap();
        assert_eq!(expected.len(), 9);
        for (got, e) in vir.as_flattened().iter().zip(&expected) {
            assert!((f64::from(*got) - e).abs() <= 1.0e-6 * e.abs(), "{name}: {got} vs {e}");
        }
    }
    assert!(calc_vir(&x, &f[..3], None, &mut ZERO.clone()).is_err());
}

#[test]
fn noise_belongs_to_the_atom_not_to_its_place() {
    let mut g = Gen::new(0x6e6f_6973);
    let n = 40;
    let inv_mass: Vec<f32> = (0..n).map(|_| 1.0 / g.f32(1.0, 40.0)).collect();
    let x: Vec<RVec> = (0..n).map(|_| g.point(0.0, 5.0)).collect();
    let v: Vec<RVec> = (0..n).map(|_| g.point(-1.0, 1.0)).collect();
    let f: Vec<RVec> = (0..n).map(|_| g.point(-900.0, 900.0)).collect();
    // The reversed order, with the global numbers.
    let back = |a: &[RVec]| a.iter().rev().copied().collect::<Vec<_>>();
    let global: Vec<i32> = (0..n).rev().collect();
    let inv_mass_back: Vec<f32> = inv_mass.iter().rev().copied().collect();
    let there = atoms(&inv_mass);
    let reversed = UpdateAtoms { global_index: &global, ..atoms(&inv_mass_back) };
    let groups = [bath(300.0, 1.0)];
    let constants = sd_constants(0.002, &groups);
    let run = |a: &UpdateAtoms<'_>, x: &[RVec], v: &[RVec], f: &[RVec], brownian: bool| {
        let (mut v, mut xp) = (v.to_vec(), vec![[0.0; 3]; x.len()]);
        if brownian {
            let p = BdStep { dt: 0.002, step: 7, seed: 5, friction: 500.0, groups: &groups };
            update_bd(&p, a, x, &mut xp, &mut v, f).unwrap();
        } else {
            let p = sd_step(0.002, 7, 5, &constants);
            update_sd(&p, SdStage::Combined, a, x, &mut xp, &mut v, f).unwrap();
        }
        (xp, v)
    };
    for brownian in [false, true] {
        let (x1, v1) = run(&there, &x, &v, &f, brownian);
        let (x2, v2) = run(&reversed, &back(&x), &back(&v), &back(&f), brownian);
        assert_eq!((x1, v1), (back(&x2), back(&v2)));
    }
}

#[test]
fn stochastic_dynamics_reaches_the_temperature_of_the_bath() {
    let n = 4000;
    let inv_mass: Vec<f32> = (0..n).map(|i| 1.0 / (1.0 + (i % 20) as f32)).collect();
    let mut x = vec![[0.0; 3]; n];
    let mut v = vec![[0.0; 3]; n];
    let f = vec![[0.0; 3]; n];
    let constants = sd_constants(0.002, &[bath(300.0, 0.02)]);
    for step in 0..200 {
        let mut xp = x.clone();
        let p = sd_step(0.002, step, 1993, &constants);
        update_sd(&p, SdStage::Combined, &atoms(&inv_mass), &x, &mut xp, &mut v, &f).unwrap();
        x = xp;
    }
    let sum: f64 = v
        .iter()
        .zip(&inv_mass)
        .map(|(v, m)| v.iter().map(|c| f64::from(c * c)).sum::<f64>() / f64::from(*m))
        .sum();
    let t = sum / (3.0 * n as f64 * BOLTZ);
    // The standard error of the temperature is 300 K · sqrt(2 / 12000) = 3.9 K.
    assert!((t - 300.0).abs() < 16.0, "{t}");
}

#[test]
fn brownian_particles_diffuse_as_einstein_says() {
    let n = 20_000;
    let inv_mass = vec![1.0; n];
    let x = vec![[0.0; 3]; n];
    let (mut v, mut xp) = (x.clone(), x.clone());
    let groups = [bath(300.0, 0.0)];
    let p = BdStep { dt: 0.01, step: 3, seed: 42, friction: 800.0, groups: &groups };
    update_bd(&p, &atoms(&inv_mass), &x, &mut xp, &mut v, &vec![[80.0, 0.0, 0.0]; n]).unwrap();
    let mean = xp.iter().map(|x| f64::from(x[0])).sum::<f64>() / n as f64;
    let square = xp.iter().map(|x| f64::from(x[1] * x[1])).sum::<f64>() / n as f64;
    let expected = 2.0 * BOLTZ * 300.0 / 800.0 * 0.01;
    assert!((square / expected - 1.0).abs() < 0.05, "{square} vs {expected}");
    // The drift is force over friction; its error is 4 standard errors of the mean.
    assert!((mean - 80.0 / 800.0 * 0.01).abs() < 4.0 * (expected / n as f64).sqrt());
}

#[test]
fn velocity_verlet_is_reversible_and_keeps_the_energy() {
    let inv_mass = [0.5, 0.1];
    let a = atoms(&inv_mass);
    let start = vec![[0.1, 0.0, -0.05], [0.0, 0.2, 0.0]];
    let (mut x, mut v) = (start.clone(), vec![[0.0, 0.3, 0.0], [0.0; 3]]);
    let force = |x: &[RVec]| x.iter().map(|x| x.map(|c| -1000.0 * c)).collect::<Vec<_>>();
    let energy = |x: &[RVec], v: &[RVec]| -> f64 {
        x.iter()
            .zip(v)
            .zip(inv_mass)
            .map(|((x, v), im)| {
                (0..3).map(|d| f64::from(500.0 * x[d] * x[d] + 0.5 * v[d] * v[d] / im)).sum::<f64>()
            })
            .sum()
    };
    let e0 = energy(&x, &v);
    let mut run = |v: &mut Vec<RVec>, steps: i32| {
        for _ in 0..steps {
            let f = force(&x);
            update_vv_velocities(0.001, None, &a, v, &f).unwrap();
            let mut xp = x.clone();
            update_vv_positions(0.001, None, &a, &x, &mut xp, v).unwrap();
            x = xp;
            let f = force(&x);
            update_vv_velocities(0.001, None, &a, v, &f).unwrap();
        }
        x.clone()
    };
    let after = run(&mut v, 500);
    let e = energy(&after, &v);
    assert!((e / e0 - 1.0).abs() < 2.0e-3, "{e0} {e}");
    v.iter_mut().flatten().for_each(|c| *c = -*c);
    let back = run(&mut v, 500);
    for (a, b) in back.iter().flatten().zip(start.iter().flatten()) {
        assert!((a - b).abs() < 2.0e-5, "{a} {b}");
    }
}

#[test]
fn removal_leaves_no_momentum() {
    let mut g = Gen::new(0x636d_6d31);
    let n = 60;
    let mass: Vec<f32> = (0..n).map(|_| g.f32(1.0, 40.0)).collect();
    let index: Vec<u16> = (0..n).map(|i| (i % 3) as u16).collect();
    let mut x: Vec<RVec> = (0..n).map(|_| g.point(0.0, 4.0)).collect();
    let mut v: Vec<RVec> = x.iter().map(|x| [1.0 - x[1], 0.5 + x[0], g.f32(-0.5, 0.5)]).collect();
    let rest_before: Vec<RVec> = v.iter().skip(2).step_by(3).copied().collect();
    let mut com = ComRemoval::new(ComRemovalMode::Angular, 3, 10, 0.002, 2, &index).unwrap();
    com.accumulate(&mass, &index, &x, &v).unwrap();
    let warnings = com.process().unwrap();
    assert_eq!(warnings.len(), 2);
    assert!(warnings.iter().all(|w| w.temperature.is_some() && w.rotation.is_some()));
    com.remove(&index, None, Some(&mut x), &mut v).unwrap();
    com.accumulate(&mass, &index, &x, &v).unwrap();
    assert!(com.process().unwrap().is_empty());
    for group in &com.groups()[..2] {
        assert!(group.v.iter().chain(&group.w).all(|c| c.abs() < 1.0e-5), "{group:?}");
    }
    // Group 2 is the rest group, which keeps its motion.
    let rest_after: Vec<RVec> = v.iter().skip(2).step_by(3).copied().collect();
    assert_eq!(rest_before, rest_after);
}

#[test]
fn constraints_do_not_move_atoms_along_frozen_dimensions() {
    let old = [[1.0; 3]; 3];
    let new = [[2.0; 3]; 3];
    let dims = [[false; 3], [true, false, false], [true; 3]];
    let freeze = Freeze { dims: &dims, groups: &[0, 1, 2] };
    let mut x = old;
    finish_update(&freeze, true, &new, &mut x).unwrap();
    assert_eq!(x, [[2.0; 3], [1.0, 2.0, 2.0], [1.0; 3]]);
    // Without constraints the update itself has left frozen dimensions alone.
    let mut x = old;
    finish_update(&freeze, false, &new, &mut x).unwrap();
    assert_eq!(x, new);
}

#[test]
fn a_group_that_loses_its_mass_keeps_its_velocity() {
    let mut com = ComRemoval::new(ComRemovalMode::Linear, 3, 1, 0.002, 1, &[0]).unwrap();
    com.accumulate(&[2.0], &[], &[], &[[3.0, 0.0, 0.0]]).unwrap();
    com.process().unwrap();
    com.accumulate(&[0.0], &[], &[], &[[5.0, 0.0, 0.0]]).unwrap();
    com.process().unwrap();
    assert_eq!(com.groups()[0].v, [3.0, 0.0, 0.0]);
}

#[test]
fn removal_refuses_what_upstream_aborts_on() {
    use ComRemovalMode::{Angular, Linear};
    assert!(ComRemoval::new(Angular, 2, 1, 0.002, 1, &[]).is_err());
    assert!(ComRemoval::new(Linear, 0, 1, 0.002, 1, &[]).is_err());
    assert!(ComRemoval::new(Linear, 3, 1, 0.002, 1, &[2]).is_err());
    // Without period there is nothing to do, whatever the mode.
    assert!(ComRemoval::new(Angular, 2, 0, 0.002, 1, &[]).is_ok());
    // One atom has no inertia; a line of atoms has none around itself.
    let mut com = ComRemoval::new(Angular, 3, 1, 0.002, 1, &[0]).unwrap();
    com.accumulate(&[1.0], &[], &[[0.0; 3]], &[[1.0, 0.0, 0.0]]).unwrap();
    assert!(com.process().is_err());
    let line = [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
    com.accumulate(&[1.0, 1.0], &[], &line, &[[1.0, 0.0, 0.0]; 2]).unwrap();
    assert!(com.process().is_err());
    assert!(com.remove(&[], None, None, &mut [[0.0; 3]]).is_err());
}

#[test]
fn kinetic_energy_is_that_of_the_atoms() {
    let mass = [2.0, 4.0];
    let v = [[1.0, 2.0, 0.0], [0.0, -1.0, 3.0]];
    let mut groups = [TemperatureGroup {
        nrdf: 6.0,
        ekinscaleh_nhc: 1.0,
        ekinscalef_nhc: 1.0,
        ..Default::default()
    }];
    let mut total = KineticEnergy::default();
    let input = KineticInput {
        mass: &mass,
        tc_groups: &[],
        perturbation: None,
        flow: FlowProfile::None,
        box_: &ZERO,
        x: &[],
        v: &v,
    };
    compute_kinetic_energy(&input, true, &mut groups, &mut total).unwrap();
    let (t, _) = sum_ekin(&mut groups, &mut total, true, false);
    // ½ · 2 · 5 + ½ · 4 · 10
    assert_eq!(total.ekin[0][0] + total.ekin[1][1] + total.ekin[2][2], 25.0);
    assert!((f64::from(t) - 2.0 * 25.0 / (6.0 * BOLTZ)).abs() < 1.0e-3);
    // Half steps: the average of zero before the start and this one.
    compute_kinetic_energy(&input, false, &mut groups, &mut total).unwrap();
    sum_ekin(&mut groups, &mut total, false, false);
    assert_eq!(total.ekin[0][0] + total.ekin[1][1] + total.ekin[2][2], 12.5);

    let cosine = KineticInput { flow: FlowProfile::Cosine { vcos: 0.1 }, x: &v, ..input };
    assert!(compute_kinetic_energy(&cosine, true, &mut groups, &mut total).is_err());
    let deform = KineticInput { flow: FlowProfile::Deformation(&ZERO), x: &v, ..input };
    let mut two = [groups[0]; 2];
    assert!(compute_kinetic_energy(&deform, false, &mut two, &mut total).is_err());
    assert!(correct_for_flow_momentum(&mut groups, &total, false, false).is_err());
}

#[test]
fn the_flow_of_a_deforming_box_has_no_temperature() {
    // Atoms that move exactly with the flow, plus a common velocity.
    let mut g = Gen::new(0x666c_6f77);
    let b = [[4.0, 0.0, 0.0], [0.5, 4.0, 0.0], [0.0, 0.0, 5.0]];
    let deform = [[0.0; 3], [0.4, 0.0, 0.0], [0.0; 3]];
    let x: Vec<RVec> = (0..50).map(|_| g.point(0.0, 4.0)).collect();
    let v: Vec<RVec> = x.iter().map(|x| [0.1 * x[1] + 0.7, -0.2, 0.3]).collect();
    let mass = vec![12.0; 50];
    let mut groups = [TemperatureGroup { nrdf: 147.0, ..Default::default() }];
    let mut total = KineticEnergy::default();
    let input = KineticInput {
        mass: &mass,
        tc_groups: &[],
        perturbation: None,
        flow: FlowProfile::Deformation(&deform),
        box_: &b,
        x: &x,
        v: &v,
    };
    compute_kinetic_energy(&input, false, &mut groups, &mut total).unwrap();
    correct_for_flow_momentum(&mut groups, &total, false, false).unwrap();
    assert!(groups[0].ekinh.as_flattened().iter().all(|e| e.abs() < 1.0e-3), "{groups:?}");
}

#[test]
fn a_box_that_cannot_exist_is_refused() {
    let b = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
    let mut deform = ZERO;
    deform[0][0] = -1.0;
    let p = BoxDeformation { dt: 0.002, initial_step: 0, deform, reference_box: b };
    let mut new = b;
    p.apply(&mut new, 499).unwrap();
    assert_eq!(new[0][0], 1.0);
    assert!(p.apply(&mut new, 999).is_err());
    // Half a box length within rounding: this does not go back and forth.
    let skewed = [[4.999_999_5, 0.0, 0.0], [27.5, 5.0, 0.0], [0.0, 0.0, 5.0]];
    let mut deform = ZERO;
    deform[1][0] = 2.5;
    let half = BoxDeformation { dt: 1.0, initial_step: 0, deform, reference_box: skewed };
    let mut new = skewed;
    half.apply(&mut new, 0).unwrap();
    assert_eq!(new[1][0], 30.0);
    // A shear that single precision cannot reduce by box vectors.
    let mut deform = ZERO;
    deform[1][0] = 1.0e12;
    let p = BoxDeformation { deform, ..p };
    let mut new = b;
    assert!(p.apply(&mut new, 999).is_err());
    assert_eq!(new, b);
}

#[test]
fn updates_refuse_arrays_that_do_not_match() {
    let inv_mass = [1.0, 1.0];
    let a = atoms(&inv_mass);
    let x = [[0.0; 3]; 2];
    let (mut v, mut xp) = (x, x);
    let constants = sd_constants(0.002, &[bath(300.0, 1.0)]);
    let p = sd_step(0.002, 0, 1, &constants);
    assert!(update_sd(&p, SdStage::Combined, &a, &x, &mut xp, &mut v, &x[..1]).is_err());
    let bad = UpdateAtoms { tc_groups: &[0, 1], ..a };
    assert!(update_sd(&p, SdStage::Combined, &bad, &x, &mut xp, &mut v, &x).is_err());
    let bad = UpdateAtoms { acceleration: &[], ..a };
    assert!(update_vv_velocities(0.002, None, &bad, &mut v, &x).is_err());
    let bad = UpdateAtoms { shells: &[true], ..a };
    assert!(update_vv_positions(0.002, None, &bad, &x, &mut xp, &v).is_err());
    let bad = UpdateAtoms { freeze: Freeze { dims: &[], groups: &[] }, ..a };
    assert!(update_vv_positions(0.002, None, &bad, &x, &mut xp, &v).is_err());
    assert!(finish_update(&MOBILE, true, &x, &mut v[..1]).is_err());
}
