// SPDX-License-Identifier: LGPL-2.1-or-later
//! Differential tests of the non-bonded constants, parameters and Ewald tables against the
//! pinned GROMACS.
//!
//! Everything is compared bit for bit except what goes through `erf` or `erfc`: there the
//! port has its own implementation and GROMACS the C library's (F-33). Those quantities
//! have the bounds of SPECS §6.5, and the table generator is also run with the C library's
//! `erf`, bit for bit.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::special::{erf, erfc};
use gmx_nbnxm::constants::{
    CoulombType, InteractionConstants, LjPmeCombination, Modifier, NonbondedSettings, VdwType,
    lj_pme_grid_parameters, nonbonded_parameters,
};
use gmx_nbnxm::tables::{EwaldCorrectionTable, EwaldTables, correction_table, v_lj_ewald_lr};
use gmx_oracle::nonbonded::{self, Table};
use gmx_testkit::{Gen, cmp};
use gmx_topology::IParams;

fn ulps32(a: f32, b: f32) -> u32 {
    assert!(a.is_finite() && b.is_finite() && (a == b || a.signum() == b.signum()), "{a} {b}");
    a.to_bits().abs_diff(b.to_bits())
}

#[test]
fn error_functions_are_close_to_the_c_library() {
    let mut g = Gen::new(0x3601);
    let mut x: Vec<f64> = (0..200_000).map(|i| f64::from(i) * 3e-5).collect();
    x.extend((0..200_000).map(|_| g.f64(-7.0, 27.0)));
    x.extend((0..1000).map(|_| 10.0_f64.powf(g.f64(-300.0, 0.0))));
    x.extend([0.0, 0.25, 0.843_75, 1.25, 1.0 / 0.35, 6.0, -0.25, -0.843_75, -1.25]);
    // The exact values are tested in gmx-core, on every platform. The bounds here are those
    // measured against glibc 2.39. Other C libraries are further from the exact value
    // (Apple's up to 4 ulp for erf and 6 for erfc, F-33): the difference is only printed.
    let glibc = cfg!(all(target_os = "linux", target_env = "gnu"));
    for (name, bound, ours, theirs) in [
        ("erf", 1, erf as fn(f64) -> f64, nonbonded::erf(false, &x).unwrap()),
        ("erfc", 4, erfc, nonbonded::erf(true, &x).unwrap()),
    ] {
        let mut worst = (0, 0.0);
        let mut different = 0;
        for (&x, &t) in x.iter().zip(&theirs) {
            let u = cmp::ulp_distance(ours(x), t);
            different += usize::from(u > 0);
            worst = worst.max_by_ulp(u, x);
        }
        println!(
            "{name}: {different} of {} differ, at most {} ulp at {}",
            x.len(),
            worst.0,
            worst.1
        );
        assert!(!glibc || worst.0 <= bound, "{name}({}) is {} ulp off", worst.1, worst.0);
    }
}

trait MaxByUlp {
    fn max_by_ulp(self, u: u64, x: f64) -> Self;
}

impl MaxByUlp for (u64, f64) {
    fn max_by_ulp(self, u: u64, x: f64) -> Self {
        if u > self.0 { (u, x) } else { self }
    }
}

/// `beta_ulps` is the difference of the Ewald coefficients: the largest potential is
/// proportional to the coefficient and the largest force to its square.
fn check_table(
    ours: Option<&EwaldCorrectionTable>,
    theirs: &Table,
    beta_ulps: u32,
    worst: &mut [u32; 2],
) -> usize {
    let Some(t) = ours else {
        assert!(theirs.f.is_empty());
        return 0;
    };
    let n = theirs.f.len();
    assert_eq!((t.f.len(), t.v.len(), t.fdv0.len()), (n, n, 4 * n));
    worst[0] = worst[0].max(ulps32(t.scale, theirs.scale));
    // Close to the cut-off the force is a difference of larger numbers, so the scale of
    // the comparison is the largest value of the table.
    let mut close = |a: &[f32], b: &[f32]| {
        let scale = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (a, b) in a.iter().zip(b) {
            worst[1] = worst[1].max(
                (((a - b).abs() / (scale * f32::EPSILON)).ceil() as u32)
                    .saturating_sub(2 * beta_ulps),
            );
        }
    };
    close(&t.f, &theirs.f);
    close(&t.v, &theirs.v);
    // FDV0 is derived from the other two.
    for i in 0..n {
        let next = t.f.get(i + 1).map_or(-t.f[i], |x| x - t.f[i]);
        cmp::assert_bits_eq(&t.fdv0[4 * i..4 * i + 4], &[t.f[i], next, t.v[i], 0.0], &i);
    }
    n
}

#[test]
fn interaction_constants_match() {
    let mut g = Gen::new(0x3602);
    let (mut cases, mut points, mut identical, mut shifted) = (0, 0, 0, 0);
    let mut worst_erf = 0;
    let mut worst = [0u32; 2];
    for coulomb in [0, 1, 3, 4, 5, 16] {
        for vdw in [0, 5] {
            for coulomb_modifier in 1..=5 {
                for vdw_modifier in 1..=5 {
                    for _ in 0..4 {
                        let rvdw = g.f32(0.6, 1.6);
                        let s = NonbondedSettings {
                            coulomb_type: CoulombType::from_i32(coulomb).unwrap(),
                            coulomb_modifier: Modifier::from_i32(coulomb_modifier).unwrap(),
                            rcoulomb: if coulomb < 2 && vdw == 0 && g.chance(0.2) {
                                0.0
                            } else if g.chance(0.1) {
                                // So short that the energy, not the force, sets the spacing.
                                g.f32(0.002, 0.05)
                            } else {
                                g.f32(0.6, 1.6)
                            },
                            epsilon_r: if g.chance(0.2) { 0.0 } else { g.f32(1.0, 4.0) },
                            epsilon_rf: if g.chance(0.3) { 0.0 } else { g.f32(0.3, 3.0).powi(4) },
                            ewald_rtol: 10.0_f32.powf(g.f32(-7.0, -2.0)),
                            vdw_type: VdwType::from_i32(vdw).unwrap(),
                            vdw_modifier: Modifier::from_i32(vdw_modifier).unwrap(),
                            rvdw: if vdw == 0 && g.chance(0.1) { 0.0 } else { rvdw },
                            rvdw_switch: rvdw * g.f32(0.5, 0.95),
                            ewald_rtol_lj: 10.0_f32.powf(g.f32(-5.0, -2.0)),
                        };
                        let fep = g.chance(0.5);
                        let (rlist, tabext) = (g.f32(0.8, 1.8), g.pick(&[0.0, 1.0, 2.0, -3.0]));
                        let theirs = nonbonded::interaction_constants(
                            [coulomb, coulomb_modifier, vdw, vdw_modifier],
                            [
                                s.rcoulomb,
                                s.epsilon_r,
                                s.epsilon_rf,
                                s.ewald_rtol,
                                s.rvdw,
                                s.rvdw_switch,
                                s.ewald_rtol_lj,
                                rlist,
                                tabext,
                            ],
                            fep,
                        )
                        .unwrap();
                        let ours = InteractionConstants::new(&s).unwrap();
                        let (v, c) = (&ours.vdw, &ours.coulomb);
                        let (d, r) = (v.dispersion_shift, v.repulsion_shift);
                        cmp::assert_bits_eq(
                            &[
                                v.cutoff,
                                d.c2,
                                d.c3,
                                d.cpot,
                                r.c2,
                                r.c3,
                                r.cpot,
                                v.switch.c3,
                                v.switch.c4,
                                v.switch.c5,
                                v.ewald_coeff,
                                v.ewald_shift,
                                c.cutoff,
                                c.epsfac,
                                c.rf_coefficient,
                                c.rf_shift,
                            ],
                            &theirs.values[..16],
                            &s,
                        );
                        let beta_ulps = ulps32(c.ewald_coeff, theirs.values[16]);
                        // One ulp of its argument x changes erfc(x) by about 2 x^2 ulp.
                        let x = c.ewald_coeff * c.cutoff;
                        let x_ulps = ulps32(x, theirs.values[16] * c.cutoff);
                        let explained = x_ulps * (2.0 * x * x).ceil() as u32;
                        let shift_ulps = ulps32(c.ewald_shift, theirs.values[17]);
                        worst_erf =
                            worst_erf.max(beta_ulps).max(shift_ulps.saturating_sub(explained));
                        let tables = EwaldTables::new(&ours, rlist, tabext, fep).unwrap();
                        points += check_table(
                            tables.coulomb.as_ref(),
                            &theirs.coulomb,
                            beta_ulps,
                            &mut worst,
                        );
                        if let Some(t) = &tables.vdw {
                            // Close to r = 0 this table is rounding noise divided by r^6, so
                            // it is only comparable when the points are exactly the same.
                            assert_eq!(t.f.len(), theirs.vdw.f.len());
                            if t.scale.to_bits() == theirs.vdw.scale.to_bits() {
                                cmp::assert_bits_eq(&t.f, &theirs.vdw.f, &s);
                                cmp::assert_bits_eq(&t.v, &theirs.vdw.v, &s);
                                cmp::assert_bits_eq(&t.fdv0, &theirs.vdw.fdv0, &s);
                                identical += 1;
                            } else {
                                worst[0] = worst[0].max(ulps32(t.scale, theirs.vdw.scale));
                                shifted += 1;
                            }
                        }
                        cases += 1;
                    }
                }
            }
        }
    }
    println!(
        "{cases} parameter sets; {identical} dispersion tables identical, {shifted} with another \
         scale; {points} points of Coulomb tables; Ewald coefficient, and shift beyond what its argument explains, within \
         {worst_erf} ulp, table scale {} ulp, Coulomb tables {} epsilon of their largest \
         value beyond what the coefficient explains",
        worst[0], worst[1]
    );
    assert!(worst_erf <= 2, "Ewald coefficient or shift {worst_erf} ulp off");
    assert!(worst[0] <= 2 && worst[1] <= 1, "{worst:?}");
}

#[test]
fn tables_with_the_c_library_erf_are_identical() {
    let mut g = Gen::new(0x3603);
    let mut points = 0;
    for case in 0..60 {
        let n = if case < 3 { 2 + case } else { g.int(5, 1500) as usize };
        let scale = g.f64(100.0, 3000.0);
        // A large coefficient makes the r^-6 of the dispersion table overflow-prone near 0.
        let beta = if g.chance(0.2) { g.f32(50.0, 3e6) } else { g.f32(1.0, 6.0) };
        let q = correction_table(n, scale, beta, |beta, r| {
            if r == 0.0 {
                beta * 2.0 / std::f64::consts::PI.sqrt()
            } else {
                nonbonded::erf(false, &[beta * r]).unwrap()[0] / r
            }
        })
        .unwrap();
        let lj = correction_table(n, scale, beta, v_lj_ewald_lr).unwrap();
        for (ours, dispersion) in [(q, false), (lj, true)] {
            let theirs = nonbonded::ewald_table(dispersion, n, scale, beta).unwrap();
            let label = (n, scale, beta, dispersion);
            cmp::assert_bits_eq(&ours.f, &theirs.f, &label);
            cmp::assert_bits_eq(&ours.v, &theirs.v, &label);
            cmp::assert_bits_eq(&ours.fdv0, &theirs.fdv0, &label);
            points += n;
        }
    }
    println!("{points} table points identical");
}

#[test]
fn parameter_matrices_match() {
    let mut g = Gen::new(0x3604);
    let mut values = 0;
    for case in 0..200 {
        let n = 1 + case % 12;
        let iparams: Vec<IParams> = (0..n * n)
            .map(|_| {
                let zero = g.chance(0.15);
                IParams::Lj {
                    c6: if zero { 0.0 } else { g.f32(1e-5, 5e-2) },
                    c12: if g.chance(0.15) { 0.0 } else { g.f32(1e-9, 5e-5) },
                }
            })
            .collect();
        let cells: Vec<[u32; 12]> = iparams.iter().map(IParams::union_cells).collect();
        for filler in [false, true] {
            let ours = [
                nonbonded_parameters(n, filler, &iparams).unwrap(),
                lj_pme_grid_parameters(n, filler, &iparams, LjPmeCombination::Geometric).unwrap(),
                lj_pme_grid_parameters(n, filler, &iparams, LjPmeCombination::LorentzBerthelot)
                    .unwrap(),
            ];
            for (ours, rule) in ours.iter().zip([None, Some(false), Some(true)]) {
                let theirs = nonbonded::nonbonded_parameters(rule, n, filler, &cells).unwrap();
                cmp::assert_bits_eq(ours, &theirs, &(case, filler, rule));
                values += ours.len();
            }
        }
    }
    println!("{values} parameters identical");
}
