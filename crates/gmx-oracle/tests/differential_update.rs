// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential test of the leap-frog update against `Update::update_coords` of the
//! pinned GROMACS: new positions and velocities bit for bit, on every kernel the
//! reference build selects.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::{Matrix3, RVec};
use gmx_integrate::{
    Acceleration, LeapfrogStep, PressureCoupling, SimdUpdate, TemperatureCoupling, update_md,
};
use gmx_oracle::oracle::{self, UpdateMdIn};
use gmx_testkit::{Gen, cmp};

const TC: [TemperatureCoupling; 7] = [
    TemperatureCoupling::No,
    TemperatureCoupling::Berendsen,
    TemperatureCoupling::NoseHoover,
    TemperatureCoupling::Yes,
    TemperatureCoupling::Andersen,
    TemperatureCoupling::AndersenMassive,
    TemperatureCoupling::VRescale,
];
const PC: [PressureCoupling; 6] = [
    PressureCoupling::No,
    PressureCoupling::Berendsen,
    PressureCoupling::ParrinelloRahman,
    PressureCoupling::Isotropic,
    PressureCoupling::Mttk,
    PressureCoupling::CRescale,
];

#[test]
fn leapfrog_equals_the_reference_bit_for_bit() {
    let mut g = Gen::new(0x6c65_6170_6672);
    let mut calls = 0usize;
    let mut atoms = 0usize;
    let simd = match oracle::simd_update_kind() {
        0 => SimdUpdate::None,
        1 => SimdUpdate::Fused,
        _ => SimdUpdate::Unfused,
    };
    for etc in 0..7usize {
        for epc in 0..6usize {
            for accel in 0..3 {
                for frozen in [false, true] {
                    for _ in 0..12 {
                        let n = g.int(1, 70) as usize;
                        let ngtc = g.pick(&[1usize, 1, 2, 4]);
                        let dt = g.pick(&[0.002f32, 0.001, 0.0005, 0.004]);
                        let nsttcouple = g.pick(&[1, 10, 0]);
                        let nstpcouple = g.pick(&[1, 10, 0]);
                        // Steps on and off the coupling period.
                        let step = g.pick(&[0i64, 1, 10, 11, 20, 991, 123_456_789_012]);
                        let lambda: Vec<f32> = (0..ngtc).map(|_| g.f32(0.9, 1.1)).collect();
                        let nh_vxi: Vec<f64> =
                            (0..ngtc).map(|_| f64::from(g.f32(-0.5, 0.5)) * 1.000_000_1).collect();
                        let tc_groups: Vec<u16> = if ngtc > 1 || g.chance(0.5) {
                            (0..n).map(|_| g.below(ngtc as u64) as u16).collect()
                        } else {
                            vec![]
                        };
                        let ngacc = g.int(1, 3) as usize;
                        let acc: Vec<RVec> = (0..ngacc).map(|_| g.point(-5.0, 5.0)).collect();
                        let acc_groups: Vec<u16> = if ngacc > 1 || g.chance(0.5) {
                            (0..n).map(|_| g.below(ngacc as u64) as u16).collect()
                        } else {
                            vec![]
                        };
                        let cosine = (g.f32(0.05, 2.0), g.f32(-0.3, 0.3));
                        let b: Matrix3 =
                            [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.5, -0.25, g.f32(2.0, 6.0)]];
                        let mut m: Matrix3 = [
                            [g.f32(-0.2, 0.2), 0.0, 0.0],
                            [0.0, g.f32(-0.2, 0.2), 0.0],
                            [0.0, 0.0, g.f32(-0.2, 0.2)],
                        ];
                        // Each off-diagonal element alone makes the matrix anisotropic.
                        for (i, j) in [(1, 0), (2, 0), (2, 1)] {
                            if g.chance(0.25) {
                                m[i][j] = g.f32(-0.1, 0.1);
                            }
                        }
                        let inv_mass: Vec<f32> = (0..n).map(|_| 1.0 / g.f32(1.0, 40.0)).collect();
                        let inv_mass_per_dim: Vec<RVec> = inv_mass
                            .iter()
                            .map(|&im| {
                                // With partially frozen atoms some dimensions have no inverse mass.
                                let mut r = [im; 3];
                                if frozen && g.chance(0.3) {
                                    r[1] = 0.0;
                                }
                                r
                            })
                            .collect();
                        let x: Vec<RVec> = (0..n).map(|_| g.point(-3.0, 6.0)).collect();
                        let v: Vec<RVec> = (0..n).map(|_| g.point(-2.0, 2.0)).collect();
                        let f: Vec<RVec> = (0..n).map(|_| g.point(-3000.0, 3000.0)).collect();

                        let want = oracle::update_md(
                            &UpdateMdIn {
                                dt,
                                step,
                                etc: etc as i32,
                                epc: epc as i32,
                                nsttcouple,
                                nstpcouple,
                                lambda: &lambda,
                                nh_vxi: &nh_vxi,
                                tc_groups: &tc_groups,
                                acceleration: (accel == 1).then_some((&acc[..], &acc_groups[..])),
                                cosine: (accel == 2).then_some(cosine),
                                partially_frozen: frozen,
                                box_: &b,
                                pr_m: &m,
                                inv_mass: &inv_mass,
                                inv_mass_per_dim: &inv_mass_per_dim,
                            },
                            &x,
                            &v,
                            &f,
                        )
                        .unwrap();

                        let p = LeapfrogStep {
                            dt,
                            step,
                            tcoupl: TC[etc],
                            pcoupl: PC[epc],
                            nsttcouple,
                            nstpcouple,
                            tc_groups: &tc_groups,
                            tc_lambda: &lambda,
                            nh_vxi: &nh_vxi,
                            acceleration: match accel {
                                1 => {
                                    Acceleration::Group { groups: &acc_groups, acceleration: &acc }
                                }
                                2 => Acceleration::Cosine { vcos: cosine.1, cos_accel: cosine.0 },
                                _ => Acceleration::None,
                            },
                            inv_mass: &inv_mass,
                            inv_mass_per_dim: &inv_mass_per_dim,
                            box_: &b,
                            parrinello_rahman_m: &m,
                            have_partially_frozen_atoms: frozen,
                            // The kernel choice of this machine's reference build.
                            simd,
                        };
                        let mut vv = v.clone();
                        let mut xp = vec![[0.0f32; 3]; n];
                        update_md(&p, &x, &mut xp, &mut vv, &f).unwrap();
                        let case = format!(
                            "tcoupl {:?} pcoupl {:?} accel {accel} frozen {frozen} n {n} ngtc {ngtc} step {step} nsttcouple {nsttcouple} nstpcouple {nstpcouple}",
                            TC[etc], PC[epc]
                        );
                        cmp::assert_bits_eq(
                            &cmp::flat(&vv),
                            &cmp::flat(&want.1),
                            &format!("velocities, {case}"),
                        );
                        cmp::assert_bits_eq(
                            &cmp::flat(&xp),
                            &cmp::flat(&want.0),
                            &format!("positions, {case}"),
                        );
                        calls += 1;
                        atoms += n;
                    }
                }
            }
        }
    }
    println!(
        "leap-frog: {calls} calls, {atoms} atoms, reference SIMD update {simd:?}: positions and velocities identical"
    );
}
