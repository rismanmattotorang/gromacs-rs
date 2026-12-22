// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of SETTLE against `csettle` (scalar path) and `settle_proj` of
//! the pinned GROMACS: parameters, positions, velocities and virial, bit for bit.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use gmx_constraints::{SettleData, SettleParameters, csettle, settle_proj};
use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::{Matrix3, RVec};
use gmx_oracle::oracle;
use gmx_parallel::Team;
use gmx_testkit::{Gen, boxes, cmp};

fn flat_params(p: &SettleParameters) -> Vec<f32> {
    let mut v = vec![
        p.m_o, p.m_h, p.wh, p.d_oh, p.d_hh, p.ra, p.rb, p.rc, p.irc2, p.im_o, p.im_h, p.inv_d_oh,
        p.inv_d_hh,
    ];
    v.extend(p.invmat.iter().flatten());
    v
}

/// Flattens and gives every NaN one representation: the sign of a NaN that comes out of a
/// distorted molecule depends on how the compiler orders operands and carries no meaning.
fn canon(v: &[RVec]) -> Vec<f32> {
    v.iter().flatten().map(|&c| if c.is_nan() { f32::NAN } else { c }).collect()
}

/// Water models: (dOH, dHH, mO, mH).
const MODELS: [(f32, f32, f32, f32); 5] = [
    (0.1, 0.163_30, 15.9994, 1.008),      // SPC
    (0.095_72, 0.151_39, 15.9994, 1.008), // TIP3P
    (0.095_72, 0.151_39, 9.951_4, 4.032), // heavy hydrogens
    (0.1, 0.163_30, 1.0, 1.0),
    (0.09, 0.12, 16.0, 2.0),
];

struct System {
    iatoms: Vec<i32>,
    masses: Vec<f32>,
    invmasses: Vec<f32>,
    x: Vec<RVec>,
    xprime: Vec<RVec>,
    v: Vec<RVec>,
    pbc: Option<(PbcType, Matrix3)>,
}

fn rotate(g: &mut Gen, p: RVec) -> impl Fn(RVec) -> RVec + use<> {
    // A random rotation from two angles and a twist, good enough to orient molecules.
    let (a, b, c) = (
        g.f32(0.0, std::f32::consts::TAU),
        g.f32(0.0, std::f32::consts::TAU),
        g.f32(0.0, std::f32::consts::TAU),
    );
    let (sa, ca, sb, cb, sc, cc) = (a.sin(), a.cos(), b.sin(), b.cos(), c.sin(), c.cos());
    move |q: RVec| {
        let q1 = [ca * q[0] - sa * q[1], sa * q[0] + ca * q[1], q[2]];
        let q2 = [cb * q1[0] + sb * q1[2], q1[1], -sb * q1[0] + cb * q1[2]];
        let q3 = [q2[0], cc * q2[1] - sc * q2[2], sc * q2[1] + cc * q2[2]];
        [p[0] + q3[0], p[1] + q3[1], p[2] + q3[2]]
    }
}

/// `nwater` waters in their constrained geometry, then moved by a free step of size
/// `step`; some extra unconstrained atoms in between.
fn system(
    g: &mut Gen,
    model: (f32, f32, f32, f32),
    nwater: usize,
    pbc: Option<(PbcType, Matrix3)>,
    step: f32,
) -> System {
    let (d_oh, d_hh, m_o, m_h) = model;
    let h = (d_oh * d_oh - 0.25 * d_hh * d_hh).sqrt();
    let mut s = System {
        iatoms: vec![],
        masses: vec![],
        invmasses: vec![],
        x: vec![],
        xprime: vec![],
        v: vec![],
        pbc,
    };
    for _ in 0..nwater {
        if g.chance(0.2) {
            // An atom that is not part of any water.
            let p = g.point(-2.0, 6.0);
            s.x.push(p);
            s.xprime.push(p);
            s.v.push(g.point(-1.0, 1.0));
            s.masses.push(12.0);
            s.invmasses.push(1.0 / 12.0);
        }
        let first = s.x.len() as i32;
        let origin = g.point(-2.0, 6.0);
        let place = rotate(g, origin);
        for (k, q) in
            [[0.0, 0.0, 0.0], [0.5 * d_hh, h, 0.0], [-0.5 * d_hh, h, 0.0]].into_iter().enumerate()
        {
            let p = place(q);
            let dv = g.point(-step, step);
            s.x.push(p);
            s.xprime.push([p[0] + dv[0], p[1] + dv[1], p[2] + dv[2]]);
            s.v.push(g.point(-1.5, 1.5));
            let m = if k == 0 { m_o } else { m_h };
            s.masses.push(m);
            s.invmasses.push(1.0 / m);
        }
        s.iatoms.extend_from_slice(&[0, first, first + 1, first + 2]);
    }
    // Molecules broken over a periodic boundary: some atoms sit one box vector away, in
    // the reference and in the updated positions alike.
    if let Some((pbc_type, b)) = s.pbc {
        let vec =
            if pbc_type == PbcType::XY { b[g.below(2) as usize] } else { b[g.below(3) as usize] };
        for i in 0..s.x.len() {
            if g.chance(0.3) {
                for d in 0..3 {
                    s.x[i][d] += vec[d];
                    s.xprime[i][d] += vec[d];
                }
            }
        }
    }
    s
}

/// The fixed water models and some with random masses and distances.
fn models(g: &mut Gen) -> Vec<(f32, f32, f32, f32)> {
    let mut v = MODELS.to_vec();
    for _ in 0..12 {
        let d_oh = g.f32(0.08, 0.12);
        v.push((d_oh, d_oh * g.f32(1.2, 1.8), g.f32(8.0, 20.0), g.f32(0.9, 4.5)));
    }
    v
}

fn pbc_cases() -> Vec<Option<(PbcType, Matrix3)>> {
    let mut v = vec![None];
    for b in boxes::supported() {
        v.push(Some((PbcType::Xyz, b.matrix)));
    }
    v.push(Some((PbcType::XY, boxes::rectangular(3.0, 4.0, 5.0))));
    v
}

#[test]
fn settle_equals_the_reference_bit_for_bit() {
    let mut g = Gen::new(0x0073_6574_746c);
    let (mut waters, mut calls, mut flagged) = (0, 0, 0);
    let teams = [1, 2].map(|n| Arc::new(Team::new(n).unwrap()));
    for model in models(&mut g) {
        for pbc in pbc_cases() {
            for step in [1.0e-4, 3.0e-3, 2.0e-2, 0.2] {
                for with_v in [true, false] {
                    for with_vir in [true, false] {
                        let nwater = g.int(1, 24) as usize;
                        let s = system(&mut g, model, nwater, pbc, step);
                        let natoms = s.x.len();
                        let num_home = if g.chance(0.3) { natoms / 2 } else { natoms };
                        let invdt = g.pick(&[500.0f32, 1000.0, 250.0]);
                        let vir0 = [[1.0, -2.0, 3.0], [0.5, 0.25, -0.125], [7.0, 8.0, 9.0]];
                        let pbc_ref = s.pbc.as_ref().map(|(t, b)| (*t, b));
                        let want = oracle::settle(
                            model.0,
                            model.1,
                            &s.iatoms,
                            &s.masses,
                            &s.invmasses,
                            num_home,
                            pbc_ref,
                            &s.x,
                            &s.xprime,
                            invdt,
                            with_v.then_some(&s.v[..]),
                            with_vir.then_some(vir0),
                        )
                        .unwrap();

                        let mut settled = SettleData::new(model.0, model.1).unwrap();
                        settled.set_team(&teams[calls % 2]);
                        settled
                            .set_constraints(&s.iatoms, num_home, &s.masses, &s.invmasses)
                            .unwrap();
                        let case = format!(
                            "model {model:?} pbc {:?} step {step} v {with_v} vir {with_vir} n {nwater}",
                            s.pbc.map(|p| p.0)
                        );
                        cmp::assert_bits_eq(
                            &flat_params(settled.parameters_mass_weighted().unwrap()),
                            &want.params_mass_weighted,
                            &format!("mass-weighted parameters, {case}"),
                        );
                        cmp::assert_bits_eq(
                            &flat_params(settled.parameters_all_masses1()),
                            &want.params_all_masses1,
                            &format!("unit-mass parameters, {case}"),
                        );
                        let pbc_ours = s.pbc.as_ref().map(|(t, b)| Pbc::new(*t, b).unwrap());
                        let mut xprime = s.xprime.clone();
                        let mut v = s.v.clone();
                        let mut vir = vir0;
                        let error = csettle(
                            &settled,
                            pbc_ours.as_ref(),
                            &s.x,
                            &mut xprime,
                            invdt,
                            with_v.then_some(&mut v[..]),
                            with_vir.then_some(&mut vir),
                        )
                        .unwrap();
                        assert_eq!(error, want.error, "error flag, {case}");
                        cmp::assert_bits_eq(
                            &canon(&xprime),
                            &canon(&want.xprime),
                            &format!("positions, {case}"),
                        );
                        if let Some(wv) = &want.v {
                            cmp::assert_bits_eq(
                                &canon(&v),
                                &canon(wv),
                                &format!("velocities, {case}"),
                            );
                        }
                        if with_vir {
                            cmp::assert_bits_eq(
                                &canon(&vir),
                                &canon(&want.vir),
                                &format!("virial, {case}"),
                            );
                        } else {
                            assert_eq!(vir, vir0, "virial untouched, {case}");
                        }
                        waters += nwater;
                        calls += 1;
                        flagged += usize::from(error);
                    }
                }
            }
        }
    }
    assert!(flagged > 0, "no case reached the distorted-molecule flag");
    println!(
        "settle: {calls} calls, {waters} waters, {flagged} calls flagged as distorted: parameters, positions, velocities and virial identical"
    );
}

#[test]
fn settle_projection_equals_the_reference_bit_for_bit() {
    let mut g = Gen::new(0x7072_6f6a);
    let mut calls = 0;
    for model in models(&mut g) {
        for pbc in pbc_cases() {
            for for_force in [true, false] {
                for _ in 0..4 {
                    let nwater = g.int(1, 20) as usize;
                    let s = system(&mut g, model, nwater, pbc, 0.0);
                    let natoms = s.x.len();
                    let der: Vec<RVec> = (0..natoms).map(|_| g.point(-300.0, 300.0)).collect();
                    // The corrected array is the derivative itself, or another array.
                    let derp0: Vec<RVec> = if g.chance(0.5) {
                        der.clone()
                    } else {
                        (0..natoms).map(|_| g.point(-5.0, 5.0)).collect()
                    };
                    let end = if g.chance(0.3) { natoms / 2 } else { natoms };
                    let vir0 = [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]];
                    let (want, want_vir) = oracle::settle_proj(
                        model.0,
                        model.1,
                        &s.iatoms,
                        &s.masses,
                        &s.invmasses,
                        for_force,
                        s.pbc.as_ref().map(|(t, b)| (*t, b)),
                        &s.x,
                        &der,
                        &derp0,
                        end,
                        vir0,
                    )
                    .unwrap();
                    let mut settled = SettleData::new(model.0, model.1).unwrap();
                    settled.set_constraints(&s.iatoms, natoms, &s.masses, &s.invmasses).unwrap();
                    let pbc_ours = s.pbc.as_ref().map(|(t, b)| Pbc::new(*t, b).unwrap());
                    let mut derp = derp0.clone();
                    let mut vir = vir0;
                    settle_proj(
                        &settled,
                        for_force,
                        &s.iatoms,
                        pbc_ours.as_ref(),
                        &s.x,
                        &der,
                        &mut derp,
                        end,
                        Some(&mut vir),
                    )
                    .unwrap();
                    let case =
                        format!("model {model:?} pbc {:?} force {for_force}", s.pbc.map(|p| p.0));
                    cmp::assert_bits_eq(
                        &cmp::flat(&derp),
                        &cmp::flat(&want),
                        &format!("projection, {case}"),
                    );
                    cmp::assert_bits_eq(
                        &cmp::flat(&vir),
                        &cmp::flat(&want_vir),
                        &format!("virial, {case}"),
                    );
                    calls += 1;
                }
            }
        }
    }
    println!("settle_proj: {calls} calls identical");
}
