// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties of SHAKE and RATTLE that hold without the reference implementation.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_constraints::{ShakeData, ShakeOptions, ShakeVariable, constrain_shake, cshake};
use gmx_core::RVec;
use gmx_testkit::Gen;
use gmx_topology::IParams;

const OPT: ShakeOptions =
    ShakeOptions { shake_tol: 1.0e-6, fep: false, delta_t: 0.002, shake_sor: false };

fn dist(a: RVec, b: RVec) -> f32 {
    (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f32>().sqrt()
}

/// A chain of `n` atoms with bonds of 0.1 nm along a zigzag.
fn chain(n: usize) -> (Vec<RVec>, Vec<i32>, Vec<f32>) {
    let x: Vec<RVec> =
        (0..n).map(|i| [0.08 * i as f32, if i % 2 == 0 { 0.0 } else { 0.06 }, 0.0]).collect();
    let iatoms = (1..n).flat_map(|i| [0, i as i32 - 1, i as i32]).collect();
    let invmass = (0..n).map(|i| if i % 2 == 0 { 1.0 / 12.0 } else { 1.0 }).collect();
    (x, iatoms, invmass)
}

#[test]
fn shake_restores_the_bond_lengths_and_keeps_the_centre_of_mass() {
    let mut g = Gen::new(0x5348_414b);
    let (x, iatoms, invmass) = chain(8);
    let ip = [IParams::Constraint { d_a: 0.1, d_b: 0.1 }];
    let mut prime: Vec<RVec> = x
        .iter()
        .map(|p| {
            let d = g.point(-0.005, 0.005);
            [p[0] + d[0], p[1] + d[1], p[2] + d[2]]
        })
        .collect();
    let before = prime.clone();
    let v0: Vec<RVec> = (0..8).map(|_| g.point(-1.0, 1.0)).collect();
    let mut v = v0.clone();
    let mut vir = [[0.0f32; 3]; 3];
    let mut dvdl = 0.0;
    let mut sd = ShakeData::with_blocks(vec![0, 7]);
    let ok = constrain_shake(
        &mut sd,
        &invmass,
        &iatoms,
        &ip,
        &OPT,
        &x,
        &mut prime,
        None,
        0.0,
        &mut dvdl,
        500.0,
        Some(&mut v),
        Some(&mut vir),
        ShakeVariable::Positions,
    )
    .unwrap();
    assert!(ok);
    for e in iatoms.chunks_exact(3) {
        let d = dist(prime[e[1] as usize], prime[e[2] as usize]);
        assert!((d - 0.1).abs() < 2e-7 + 0.1 * 1.0e-6, "bond length {d}");
    }
    for d in 0..3 {
        let shift: f32 = (0..8).map(|i| (prime[i][d] - before[i][d]) / invmass[i]).sum();
        assert!(shift.abs() < 1e-5, "centre of mass moved by {shift}");
        let dp: f32 = (0..8).map(|i| (v[i][d] - v0[i][d]) / invmass[i]).sum();
        assert!(dp.abs() < 1e-2, "momentum changed by {dp}");
    }
    for a in 0..3 {
        for c in 0..a {
            assert!((vir[a][c] - vir[c][a]).abs() < 1e-6, "virial not symmetric: {vir:?}");
        }
    }
    assert_eq!(dvdl, 0.0);
    assert_eq!(sd.scaled_lagrange_multiplier.len(), 7);
}

#[test]
fn rattle_removes_the_velocity_along_the_bonds() {
    let mut g = Gen::new(0x5241_5454);
    let (x, iatoms, invmass) = chain(6);
    let ip = [IParams::Constraint { d_a: 0.1, d_b: 0.1 }];
    let mut vel: Vec<RVec> = (0..6).map(|_| g.point(-1.0, 1.0)).collect();
    let mut dvdl = 0.0;
    let mut sd = ShakeData::with_blocks(vec![0, 5]);
    let ok = constrain_shake(
        &mut sd,
        &invmass,
        &iatoms,
        &ip,
        &OPT,
        &x,
        &mut vel,
        None,
        0.0,
        &mut dvdl,
        500.0,
        None,
        None,
        ShakeVariable::Velocities,
    )
    .unwrap();
    assert!(ok);
    for e in iatoms.chunks_exact(3) {
        let (i, j) = (e[1] as usize, e[2] as usize);
        let rate: f32 = (0..3).map(|d| (vel[i][d] - vel[j][d]) * (x[i][d] - x[j][d])).sum();
        assert!(rate.abs() < 1e-4, "bond still changes at rate {rate}");
    }
}

#[test]
fn an_impossible_constraint_fails_and_bad_input_is_an_error() {
    let (x, iatoms, invmass) = chain(3);
    let ip = [IParams::Constraint { d_a: 0.1, d_b: 0.1 }];
    // The new bond vector points the other way: no solution along the old one.
    let mut prime = x.clone();
    prime.swap(0, 1);
    let mut dvdl = 0.0;
    let mut sd = ShakeData::with_blocks(vec![0, 2]);
    let mut run = |sd: &mut ShakeData, iatoms: &[i32], ip: &[IParams], prime: &mut [RVec]| {
        constrain_shake(
            sd,
            &invmass,
            iatoms,
            ip,
            &OPT,
            &x,
            prime,
            None,
            0.0,
            &mut dvdl,
            500.0,
            None,
            None,
            ShakeVariable::Positions,
        )
    };
    assert!(!run(&mut sd, &iatoms, &ip, &mut prime).unwrap());

    let mut prime = x.clone();
    assert!(run(&mut sd, &iatoms[..5], &ip, &mut prime).is_err());
    assert!(run(&mut sd, &[0, 0, 9, 0, 1, 2], &ip, &mut prime).is_err());
    assert!(run(&mut sd, &[1, 0, 1, 0, 1, 2], &ip, &mut prime).is_err());
    assert!(run(&mut sd, &iatoms, &[IParams::None], &mut prime).is_err());
    assert!(run(&mut ShakeData::with_blocks(vec![0, 5]), &iatoms, &ip, &mut prime).is_err());
    assert!(run(&mut ShakeData::with_blocks(vec![1, 2]), &iatoms, &ip, &mut prime).is_err());
    // No blocks: nothing to do.
    assert!(run(&mut ShakeData::default(), &iatoms, &ip, &mut prime).unwrap());
    // The kernel checks its arrays too.
    let mut lam = [0.0f32; 1];
    assert!(
        cshake(
            &iatoms,
            10,
            &[0.01],
            &mut prime,
            None,
            &[[0.1, 0.0, 0.0]],
            &[0.5],
            1.0,
            &invmass,
            &[1.0],
            &mut lam
        )
        .is_err()
    );
}
