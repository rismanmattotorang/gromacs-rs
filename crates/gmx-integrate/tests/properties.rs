// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties of the leap-frog update that hold without the reference implementation.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::{Matrix3, RVec};
use gmx_integrate::energy::data::EnergyData;
use gmx_integrate::expanded::ExpandedEnsemble;
use gmx_integrate::{
    Acceleration, LeapfrogStep, PressureCoupling, SimdUpdate, TemperatureCoupling, do_per_step,
    update_md,
};
use gmx_io::tpr::{ExpandedVals, FepVals, InputRec};
use gmx_testkit::Gen;

const ZERO: Matrix3 = [[0.0; 3]; 3];
const BOX: Matrix3 = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]];

fn plain<'a>(
    dt: f32,
    inv_mass: &'a [f32],
    per_dim: &'a [RVec],
    simd: SimdUpdate,
) -> LeapfrogStep<'a> {
    LeapfrogStep {
        dt,
        step: 0,
        tcoupl: TemperatureCoupling::No,
        pcoupl: PressureCoupling::No,
        nsttcouple: 10,
        nstpcouple: 10,
        tc_groups: &[],
        tc_lambda: &[1.0],
        nh_vxi: &[0.0],
        acceleration: Acceleration::None,
        inv_mass,
        inv_mass_per_dim: per_dim,
        box_: &BOX,
        parrinello_rahman_m: &ZERO,
        have_partially_frozen_atoms: false,
        simd,
    }
}

#[test]
fn a_step_is_a_kick_then_a_drift() {
    let mut g = Gen::new(0x6b69_636b);
    let n = 50;
    let inv_mass: Vec<f32> = (0..n).map(|_| 1.0 / g.f32(1.0, 20.0)).collect();
    let per_dim: Vec<RVec> = inv_mass.iter().map(|&m| [m; 3]).collect();
    let x: Vec<RVec> = (0..n).map(|_| g.point(0.0, 3.0)).collect();
    let v0: Vec<RVec> = (0..n).map(|_| g.point(-1.0, 1.0)).collect();
    let f: Vec<RVec> = (0..n).map(|_| g.point(-500.0, 500.0)).collect();
    let dt = 0.002f32;
    let mut results = vec![];
    for simd in [SimdUpdate::None, SimdUpdate::Unfused, SimdUpdate::Fused] {
        let mut v = v0.clone();
        let mut xp = vec![[0.0; 3]; n];
        update_md(&plain(dt, &inv_mass, &per_dim, simd), &x, &mut xp, &mut v, &f).unwrap();
        for a in 0..n {
            for d in 0..3 {
                let kick = f64::from(v0[a][d])
                    + f64::from(f[a][d]) * f64::from(inv_mass[a]) * f64::from(dt);
                assert!((f64::from(v[a][d]) - kick).abs() < 1e-5 * (1.0 + kick.abs()));
                let drift = f64::from(x[a][d]) + f64::from(v[a][d]) * f64::from(dt);
                assert!((f64::from(xp[a][d]) - drift).abs() < 1e-6);
            }
        }
        results.push((v, xp));
    }
    // Without a fused operation the SIMD kernel and the simple kernel are the same sums.
    assert_eq!(results[0], results[1]);
    // The fused kernel rounds differently somewhere in 150 components.
    assert_ne!(results[0], results[2]);
}

#[test]
fn a_force_free_step_back_and_forth_returns() {
    let inv_mass = [0.5f32; 4];
    let per_dim = [[0.5f32; 3]; 4];
    let x = [[1.0f32, 2.0, 0.5]; 4];
    let f = [[0.0f32; 3]; 4];
    let mut v = [[0.25f32, -0.5, 1.0]; 4];
    let mut xp = [[0.0f32; 3]; 4];
    update_md(&plain(0.5, &inv_mass, &per_dim, SimdUpdate::Fused), &x, &mut xp, &mut v, &f)
        .unwrap();
    assert_eq!(xp[0], [1.125, 1.75, 1.0]);
    let mut back = [[0.0f32; 3]; 4];
    update_md(&plain(-0.5, &inv_mass, &per_dim, SimdUpdate::Fused), &xp, &mut back, &mut v, &f)
        .unwrap();
    assert_eq!(back, x);
}

#[test]
fn frozen_dimensions_do_not_accelerate_and_coupling_follows_its_period() {
    let inv_mass = [1.0f32];
    let per_dim = [[1.0f32, 0.0, 1.0]];
    let (x, f) = ([[0.0f32; 3]], [[10.0f32; 3]]);
    let mut p = plain(0.1, &inv_mass, &per_dim, SimdUpdate::Fused);
    p.have_partially_frozen_atoms = true;
    let mut v = [[0.0f32; 3]];
    let mut xp = [[0.0f32; 3]];
    update_md(&p, &x, &mut xp, &mut v, &f).unwrap();
    assert_eq!(v[0], [1.0, 0.0, 1.0]);

    // Berendsen scaling applies on steps where step + nsttcouple - 1 is a multiple.
    let lambda = [0.5f32];
    let per_dim = [[1.0f32; 3]];
    let mut p = plain(0.1, &inv_mass, &per_dim, SimdUpdate::Fused);
    p.tcoupl = TemperatureCoupling::Berendsen;
    p.tc_lambda = &lambda;
    let zero_f = [[0.0f32; 3]];
    for (step, scaled) in [(0i64, false), (1, true), (2, false), (11, true)] {
        p.step = step;
        let mut v = [[2.0f32; 3]];
        update_md(&p, &x, &mut xp, &mut v, &zero_f).unwrap();
        assert_eq!(v[0][0], if scaled { 1.0 } else { 2.0 }, "step {step}");
    }
    assert!(do_per_step(20, 10) && !do_per_step(21, 10) && !do_per_step(5, 0));
}

#[test]
fn bad_input_is_an_error() {
    let inv_mass = [1.0f32; 2];
    let per_dim = [[1.0f32; 3]; 2];
    let x = [[0.0f32; 3]; 2];
    let mut v = [[0.0f32; 3]; 2];
    let mut xp = [[0.0f32; 3]; 2];
    let p = plain(0.1, &inv_mass, &per_dim, SimdUpdate::Fused);
    assert!(update_md(&p, &x, &mut xp[..1], &mut v, &x).is_err());
    assert!(update_md(&p, &x[..1], &mut xp, &mut v, &x).is_err());
    let mut q = p;
    q.tc_lambda = &[];
    assert!(update_md(&q, &x, &mut xp, &mut v, &x).is_err());
    let mut q = p;
    q.tc_groups = &[0, 3];
    assert!(update_md(&q, &x, &mut xp, &mut v, &x).is_err());
    let mut q = p;
    q.acceleration = Acceleration::Group { groups: &[0, 1], acceleration: &[[1.0, 0.0, 0.0]] };
    assert!(update_md(&q, &x, &mut xp, &mut v, &x).is_err());
    let mut q = p;
    q.acceleration = Acceleration::Group { groups: &[], acceleration: &[] };
    assert!(update_md(&q, &x, &mut xp, &mut v, &x).is_err());
    // Several coupling groups but no group indices, on a coupling step.
    let mut q = p;
    q.tcoupl = TemperatureCoupling::Berendsen;
    q.step = 1;
    q.tc_lambda = &[1.0, 1.0];
    assert!(update_md(&q, &x, &mut xp, &mut v, &x).is_err());
    // Nose-Hoover without its velocities.
    let mut q = p;
    q.tcoupl = TemperatureCoupling::NoseHoover;
    q.step = 1;
    q.nh_vxi = &[];
    assert!(update_md(&q, &x, &mut xp, &mut v, &x).is_err());
}

/// Walks over three states with fixed weights, for each kind of move.
fn walk_settings(elmcmove: i32) -> InputRec {
    let n = 3;
    InputRec {
        efep: 4,
        expanded: true,
        fepvals: FepVals {
            n_lambda: n,
            all_lambda: std::array::from_fn(|_| vec![0.0, 0.5, 1.0]),
            ..FepVals::default()
        },
        expandedvals: Some(ExpandedVals {
            nstexpanded: 1,
            elmcmove,
            lmc_repeats: 1,
            gibbsdeltalam: -1,
            lmc_seed: 1993,
            mc_temp: 300.0,
            init_lambda_weights: vec![0.0, 1.5, 0.4],
            init_lambda_counts: vec![0.0; 3],
            init_wl_histogram_counts: vec![0.0; 3],
            ..ExpandedVals::default()
        }),
        ..InputRec::default()
    }
}

/// The states are visited as often as their weights and energies say, whatever the moves are.
#[test]
fn expanded_ensembles_sample_the_weighted_distribution() {
    const MOVES: i64 = 200_000;
    // In kJ/mol, relative to the first state.
    let energy = [0.0, 2.0, 1.0];
    let kt = gmx_core::units::BOLTZ * 300.0;
    let expected = [0.0, 1.5, 0.4];
    let expected: Vec<f64> =
        expected.iter().zip(energy).map(|(w, e)| f64::exp(w - e / kt)).collect();
    let sum: f64 = expected.iter().sum();
    for elmcmove in 1..=4 {
        let mut walk = ExpandedEnsemble::new(&walk_settings(elmcmove)).unwrap().unwrap();
        let (mut state, mut visits) = (0, [0; 3]);
        for step in 1..=MOVES {
            let mut energies = EnergyData::new(1, 3);
            for (i, e) in energy.iter().enumerate() {
                energies.foreign.accumulate(1 + i, e - energy[state as usize], &[0.0; 7]);
            }
            (state, _) = walk.update(&energies, state, step).unwrap();
            visits[state as usize] += 1;
        }
        for (visits, expected) in visits.iter().zip(&expected) {
            let (found, expected) = (f64::from(*visits) / MOVES as f64, expected / sum);
            assert!((found - expected).abs() < 0.006, "move {elmcmove}: {found}, {expected}");
        }
        // Each row of the transition matrix sums up to the samples of its state.
        let h = &walk.history;
        for (row, &samples) in h.transitions.chunks(3).zip(&h.samples) {
            let sum: f32 = row.iter().sum();
            assert!((sum - samples as f32).abs() < 1e-3 * samples as f32, "{sum} {samples}");
        }
    }
}

#[test]
fn expanded_ensembles_refuse_what_upstream_cannot_do() {
    let mut ir = walk_settings(4);
    let settings = ir.expandedvals.as_mut().unwrap();
    // Three guesses for three states are fine, five are not.
    (settings.elamstats, settings.c_range) = (2, 1);
    assert!(ExpandedEnsemble::new(&ir).unwrap().is_some());
    ir.expandedvals.as_mut().unwrap().c_range = 2;
    let error = ExpandedEnsemble::new(&ir).unwrap_err();
    assert!(error.to_string().contains("weight-c-range"), "{error}");

    let mut walk = ExpandedEnsemble::new(&walk_settings(4)).unwrap().unwrap();
    let energies = EnergyData::new(1, 3);
    assert!(walk.update(&energies, 3, 1).is_err());
    assert!(walk.update(&energies, -1, 1).is_err());
    assert_eq!(walk.log(0, 0, 10), "");
    assert_eq!(walk.log(0, 3, 10), "");
    assert!(walk.log(0, 5, 10).contains("MC-lambda"));
    let mut stored = walk.stored_history();
    walk.restore(&stored).unwrap();
    stored.weights = Some(vec![0.0; 2]);
    assert!(walk.restore(&stored).is_err());
    assert!(ExpandedEnsemble::new(&InputRec::default()).unwrap().is_none());
}
