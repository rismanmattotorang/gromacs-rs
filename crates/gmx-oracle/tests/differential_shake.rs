// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential test of SHAKE and RATTLE against `constrain_shake` of the pinned
//! GROMACS: constrained positions or velocities, corrected velocities, virial, dH/dλ,
//! Lagrange multipliers, over-relaxation state and the success flag, bit for bit.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_constraints::{ShakeData, ShakeOptions, ShakeVariable, constrain_shake};
use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::{Matrix3, RVec};
use gmx_oracle::oracle::{self, ShakeIn};
use gmx_testkit::{Gen, boxes, cmp};
use gmx_topology::IParams;

fn canon(v: &[RVec]) -> Vec<f32> {
    v.iter().flatten().map(|&c| if c.is_nan() { f32::NAN } else { c }).collect()
}

#[test]
fn shake_equals_the_reference_bit_for_bit() {
    let mut g = Gen::new(0x0073_6861_6b65);
    let (mut calls, mut failed, mut constraints) = (0, 0, 0);
    let pbcs: Vec<Option<(PbcType, Matrix3)>> = vec![
        None,
        Some((PbcType::Xyz, boxes::rectangular(3.0, 4.0, 5.0))),
        Some((PbcType::XY, boxes::rectangular(3.0, 4.0, 5.0))),
        Some((PbcType::Xyz, [[3.0, 0.0, 0.0], [0.5, 3.0, 0.0], [-0.7, 0.9, 3.0]])),
    ];
    for pbc in &pbcs {
        for velocities in [false, true] {
            for fep in [false, true] {
                for sor in [false, true] {
                    for round in 0..40 {
                        // Chains of bonded atoms: each chain is one block.
                        let ntypes = 4;
                        let lengths: Vec<(f32, f32)> = (0..ntypes)
                            .map(|_| {
                                let d = g.f32(0.09, 0.16);
                                (d, d + g.f32(-0.01, 0.01))
                            })
                            .collect();
                        let lambda = g.pick(&[0.0f32, 0.3, 1.0]);
                        let (mut x, mut iatoms, mut sblock) =
                            (Vec::<RVec>::new(), Vec::<i32>::new(), vec![0i32]);
                        for _ in 0..g.int(1, 6) {
                            let first = x.len() as i32;
                            let len = g.int(2, 7) as usize;
                            let mut p = g.point(0.0, 3.0);
                            for k in 0..len {
                                if k > 0 {
                                    let t = g.below(ntypes as u64) as usize;
                                    let d = if fep {
                                        (1.0 - lambda) * lengths[t].0 + lambda * lengths[t].1
                                    } else {
                                        lengths[t].0
                                    };
                                    let dir = g.point(-1.0, 1.0);
                                    let norm =
                                        (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
                                            .sqrt()
                                            .max(1e-3);
                                    for c in 0..3 {
                                        p[c] += d * dir[c] / norm;
                                    }
                                    iatoms.extend_from_slice(&[
                                        t as i32,
                                        x.len() as i32 - 1,
                                        x.len() as i32,
                                    ]);
                                }
                                x.push(p);
                            }
                            // Some rings, which rarely close, and some empty blocks.
                            if len > 2 && g.chance(0.15) {
                                let t = g.below(ntypes as u64) as i32;
                                iatoms.extend_from_slice(&[t, x.len() as i32 - 1, first]);
                            }
                            sblock.push((iatoms.len() / 3) as i32);
                            if g.chance(0.1) {
                                sblock.push((iatoms.len() / 3) as i32);
                            }
                        }
                        let n = x.len();
                        // Rounds 0..30: a normal step; later rounds: displacements large
                        // enough that some blocks fail or need many iterations.
                        let step = if round < 30 {
                            g.pick(&[1.0e-4f32, 2.0e-3, 1.0e-2])
                        } else {
                            g.pick(&[0.08f32, 0.3])
                        };
                        let prime: Vec<RVec> = if velocities {
                            (0..n).map(|_| g.point(-2.0, 2.0)).collect()
                        } else {
                            x.iter()
                                .map(|p| {
                                    let dv = g.point(-step, step);
                                    [p[0] + dv[0], p[1] + dv[1], p[2] + dv[2]]
                                })
                                .collect()
                        };
                        let v: Vec<RVec> = (0..n).map(|_| g.point(-1.0, 1.0)).collect();
                        let with_v = g.chance(0.6);
                        let with_vir = g.chance(0.6);
                        // Frozen atoms have no inverse mass.
                        let invmass: Vec<f32> = (0..n)
                            .map(|_| if g.chance(0.04) { 0.0 } else { 1.0 / g.f32(1.0, 16.0) })
                            .collect();
                        let shake_tol = g.pick(&[1.0e-4f32, 1.0e-5, 1.0e-6]);
                        let delta_t = g.pick(&[0.002f64, 0.001]);
                        let invdt = (1.0 / delta_t) as f32;
                        let sor_state = if sor {
                            [g.f32(0.9, 1.2), g.pick(&[0.1f32, -0.05]), g.pick(&[1.0e6f32, 3.0])]
                        } else {
                            [1.0, 0.1, 1.0e6]
                        };
                        let vir0 = [[1.0, 2.0, 3.0], [-4.0, 5.0, 6.0], [7.0, -8.0, 9.0]];
                        let dvdl0 = g.pick(&[0.0f32, 12.5]);

                        let want = oracle::shake(
                            &ShakeIn {
                                iatoms: &iatoms,
                                lengths: &lengths,
                                sblock: &sblock,
                                invmass: &invmass,
                                shake_tol,
                                fep,
                                delta_t,
                                sor,
                                sor_state,
                                pbc: pbc.as_ref().map(|(t, b)| (*t, b)),
                                lambda,
                                dvdl: dvdl0,
                                invdt,
                                velocities,
                            },
                            &x,
                            &prime,
                            with_v.then_some(&v[..]),
                            with_vir.then_some(vir0),
                        )
                        .unwrap();

                        let iparams: Vec<IParams> = lengths
                            .iter()
                            .map(|&(d_a, d_b)| IParams::Constraint { d_a, d_b })
                            .collect();
                        let mut shaked =
                            ShakeData::with_blocks(sblock.iter().map(|&b| b as usize).collect());
                        shaked.omega = sor_state[0];
                        shaked.delta = sor_state[1];
                        shaked.gamma = sor_state[2];
                        let pbc_ours = pbc.as_ref().map(|(t, b)| Pbc::new(*t, b).unwrap());
                        let mut out = prime.clone();
                        let mut vv = v.clone();
                        let mut vir = vir0;
                        let mut dvdl = dvdl0;
                        let ok = constrain_shake(
                            &mut shaked,
                            &invmass,
                            &iatoms,
                            &iparams,
                            &ShakeOptions { shake_tol, fep, delta_t, shake_sor: sor },
                            &x,
                            &mut out,
                            pbc_ours.as_ref(),
                            lambda,
                            &mut dvdl,
                            invdt,
                            with_v.then_some(&mut vv[..]),
                            with_vir.then_some(&mut vir),
                            if velocities {
                                ShakeVariable::Velocities
                            } else {
                                ShakeVariable::Positions
                            },
                        )
                        .unwrap();
                        let case = format!(
                            "pbc {:?} velocities {velocities} fep {fep} sor {sor} round {round} ncon {} v {with_v} vir {with_vir}",
                            pbc.map(|p| p.0),
                            iatoms.len() / 3
                        );
                        assert_eq!(ok, want.ok, "success flag, {case}");
                        cmp::assert_bits_eq(
                            &canon(&out),
                            &canon(&want.prime),
                            &format!("constrained array, {case}"),
                        );
                        if let Some(wv) = &want.v {
                            cmp::assert_bits_eq(
                                &canon(&vv),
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
                        let nan1 = |v: f32| if v.is_nan() { f32::NAN } else { v };
                        cmp::assert_bits_eq(
                            &[nan1(dvdl)],
                            &[nan1(want.dvdl)],
                            &format!("dvdl, {case}"),
                        );
                        let lam: Vec<f32> =
                            shaked.scaled_lagrange_multiplier.iter().map(|&v| nan1(v)).collect();
                        let wlam: Vec<f32> = want.lagr.iter().map(|&v| nan1(v)).collect();
                        cmp::assert_bits_eq(&lam, &wlam, &format!("multipliers, {case}"));
                        cmp::assert_bits_eq(
                            &[shaked.omega, shaked.delta, shaked.gamma],
                            &want.sor_state,
                            &format!("SOR state, {case}"),
                        );
                        calls += 1;
                        failed += usize::from(!ok);
                        constraints += iatoms.len() / 3;
                    }
                }
            }
        }
    }
    assert!(failed > 10 && failed < calls / 2, "{failed} of {calls} calls failed");
    println!(
        "shake: {calls} calls, {constraints} constraints, {failed} calls where SHAKE failed on both sides: everything identical"
    );
}
