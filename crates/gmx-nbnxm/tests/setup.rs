// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties of the non-bonded constants and Ewald tables, without the oracle.
#![allow(clippy::unwrap_used)]

use gmx_core::special::erfc;
use gmx_nbnxm::constants::{
    CUTOFF_INF, CoulombType, LjPmeCombination, Modifier, VdwType, ewald_coeff_lj, ewald_coeff_q,
    lj_pme_grid_parameters, nonbonded_parameters, reaction_field,
};
use gmx_nbnxm::tables::{correction_table, v_lj_ewald_lr, v_q_ewald_lr};
use gmx_nbnxm::{EwaldTables, InteractionConstants, NonbondedSettings};
use gmx_topology::IParams;

fn settings() -> NonbondedSettings {
    NonbondedSettings {
        coulomb_type: CoulombType::Ewald,
        coulomb_modifier: Modifier::PotentialShift,
        rcoulomb: 1.0,
        epsilon_r: 1.0,
        epsilon_rf: 0.0,
        ewald_rtol: 1e-5,
        vdw_type: VdwType::Cut,
        vdw_modifier: Modifier::PotentialShift,
        rvdw: 1.0,
        rvdw_switch: 0.8,
        ewald_rtol_lj: 1e-3,
    }
}

#[test]
fn ewald_coefficients_meet_their_tolerance() {
    // The value every GROMACS log prints for the defaults: a width of 0.320163 nm.
    assert!((1.0 / ewald_coeff_q(1.0, 1e-5).unwrap() - 0.320_163).abs() < 1e-6);
    for (rc, rtol) in [(0.9, 1e-5), (1.2, 1e-4), (1.0, 1e-3), (1.4, 0.01)] {
        let b = ewald_coeff_q(rc, rtol).unwrap();
        assert!((erfc(f64::from(b * rc)) / f64::from(rtol) - 1.0).abs() < 1e-5);
        let b = f64::from(ewald_coeff_lj(rc, rtol).unwrap() * rc).powi(2);
        let left = (-b).exp() * (1.0 + b + b * b / 2.0);
        assert!((left / f64::from(rtol) - 1.0).abs() < 1e-5);
    }
    for (rc, rtol) in [(0.0, 1e-5), (-1.0, 1e-5), (1.0, -1.0), (f32::NAN, 1e-5), (1.0, f32::NAN)] {
        assert!(ewald_coeff_q(rc, rtol).is_err() && ewald_coeff_lj(rc, rtol).is_err());
    }
}

#[test]
fn reaction_field_makes_the_potential_zero_at_the_cutoff() {
    for (eps_r, eps_rf, rc) in [(1.0, 78.0, 1.2), (1.0, 0.0, 0.9), (2.0, 2.0, 1.0)] {
        let (k, c) = reaction_field(eps_r, eps_rf, rc);
        assert!((1.0 / rc + k * rc * rc - c).abs() < 1e-6);
        // With a conductor the force is zero there too; with the same medium outside and
        // inside there is no reaction field.
        if eps_rf == 0.0 {
            assert!((1.0 / (rc * rc) - 2.0 * k * rc).abs() < 1e-6);
        }
        if eps_rf == eps_r {
            assert_eq!(k, 0.0);
        }
    }
}

#[test]
fn modifiers_do_what_they_say_at_the_cutoff() {
    let (rs, rc) = (0.8_f64, 1.0_f64);
    let mut s = settings();
    s.vdw_modifier = Modifier::ForceSwitch;
    let ic = InteractionConstants::new(&s).unwrap();
    for (p, c) in [(6.0, ic.vdw.dispersion_shift), (12.0, ic.vdw.repulsion_shift)] {
        let (c2, c3, cpot) = (f64::from(c.c2), f64::from(c.c3), f64::from(c.cpot));
        let d = rc - rs;
        let force = rc.powf(-(p + 1.0)) + c2 * d * d + c3 * d.powi(3);
        let potential = rc.powf(-p) - p * c2 / 3.0 * d.powi(3) - p * c3 / 4.0 * d.powi(4) + cpot;
        assert!(force.abs() < 1e-5, "force {force}");
        assert!(potential.abs() < 1e-5, "potential {potential}");
    }
    s.vdw_modifier = Modifier::PotentialSwitch;
    let w = InteractionConstants::new(&s).unwrap().vdw.switch;
    let (c3, c4, c5) = (f64::from(w.c3), f64::from(w.c4), f64::from(w.c5));
    let d = rc - rs;
    assert!((1.0 + c3 * d.powi(3) + c4 * d.powi(4) + c5 * d.powi(5)).abs() < 1e-5);
    assert!((3.0 * c3 * d.powi(2) + 4.0 * c4 * d.powi(3) + 5.0 * c5 * d.powi(4)).abs() < 1e-3);
    s.rvdw_switch = 1.0;
    assert!(InteractionConstants::new(&s).is_err());
}

#[test]
fn no_cutoff_and_infinite_permittivity() {
    let mut s = settings();
    (s.coulomb_type, s.rcoulomb, s.rvdw, s.epsilon_r) = (CoulombType::Cut, 0.0, 0.0, 0.0);
    let ic = InteractionConstants::new(&s).unwrap();
    assert_eq!((ic.coulomb.cutoff, ic.vdw.cutoff), (CUTOFF_INF, CUTOFF_INF));
    assert_eq!(ic.coulomb.epsfac, 0.0);
    assert_eq!(EwaldTables::new(&ic, 1.0, 1.0, false).unwrap(), EwaldTables::default());
}

#[test]
fn tables_interpolate_the_force_to_single_precision() {
    let mut s = settings();
    s.vdw_type = VdwType::Pme;
    let ic = InteractionConstants::new(&s).unwrap();
    let tables = EwaldTables::new(&ic, 1.1, 1.0, false).unwrap();
    let longer = EwaldTables::new(&ic, 1.1, 1.0, true).unwrap();
    let (q, lj) = (tables.coulomb.unwrap(), tables.vdw.unwrap());
    assert!(longer.coulomb.unwrap().f.len() > 2 * q.f.len());
    for (t, v_lr, beta, from) in [
        (&q, v_q_ewald_lr as fn(f64, f64) -> f64, ic.coulomb.ewald_coeff, 0.01),
        (&lj, v_lj_ewald_lr, ic.vdw.ewald_coeff, 0.3),
    ] {
        let beta = f64::from(beta);
        let largest =
            t.f.iter().skip((from * t.scale) as usize).fold(0.0f32, |m, f| m.max(f.abs()));
        let mut r = f64::from(from);
        while r < 0.999 {
            let x = r * f64::from(t.scale);
            let i = x as usize;
            let eps = x - i as f64;
            let f = f64::from(t.f[i]) + eps * f64::from(t.f[i + 1] - t.f[i]);
            let h = 1e-4;
            let exact = -(v_lr(beta, r + h) - v_lr(beta, r - h)) / (2.0 * h);
            assert!((f - exact).abs() < 2e-6 * f64::from(largest), "r {r}: {f} {exact}");
            r += 0.001_37;
        }
    }
    assert!(correction_table(1, 100.0, 3.0, v_q_ewald_lr).is_err());
    assert!(correction_table(10, 0.0, 3.0, v_q_ewald_lr).is_err());
}

#[test]
fn parameter_matrices() {
    let lj = |c6, c12| IParams::Lj { c6, c12 };
    let types = [lj(1.0, 1.0), lj(2.0, 3.0), lj(2.0, 3.0), lj(64.0, 64.0)];
    let m = nonbonded_parameters(2, true, &types).unwrap();
    assert_eq!(m.len(), 18);
    assert_eq!((m[0], m[1], m[2], m[3]), (6.0, 12.0, 12.0, 36.0));
    assert!(m[4..6].iter().chain(&m[12..]).all(|&v| v == 0.0), "filler particles");
    let g = lj_pme_grid_parameters(2, false, &types, LjPmeCombination::Geometric).unwrap();
    assert_eq!(g, [6.0, 0.0, 48.0, 0.0, 48.0, 0.0, 384.0, 0.0]);
    assert!(nonbonded_parameters(3, false, &types).is_err());
    assert!(nonbonded_parameters(1, false, &[IParams::None]).is_err());
    assert!(CoulombType::from_i32(2).is_err() && VdwType::from_i32(1).is_err());
    assert!(Modifier::from_i32(0).is_err());
}

#[test]
fn extreme_input_is_an_error_or_a_value_but_always_ends() {
    // x^4 overflows, so that the function of the dispersion becomes NaN: the values are
    // those of the upstream loop.
    for (rc, want) in [(1e9, 4.07e-9), (1e18, 4.3e-18), (1e-40, f32::INFINITY)] {
        let b = ewald_coeff_lj(rc, 1e-5).unwrap();
        assert!(b == want || (b / want - 1.0).abs() < 0.01, "{rc}: {b:e}");
    }
    assert!(ewald_coeff_lj(f32::INFINITY, 1e-5).is_ok());
    let mut s = settings();
    (s.vdw_type, s.rvdw) = (VdwType::Pme, 1e9);
    assert!(InteractionConstants::new(&s).is_ok());
    s.rvdw = 0.0;
    assert!(InteractionConstants::new(&s).is_err(), "no Ewald coefficient without a cut-off");
    s.vdw_type = VdwType::Cut;
    let good = InteractionConstants::new(&s).unwrap();
    for coeff in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let mut ic = good;
        ic.coulomb.ewald_coeff = coeff;
        assert!(EwaldTables::new(&ic, 1.0, 1.0, false).is_err(), "{coeff}");
    }
    let mut ic = good;
    ic.coulomb.cutoff = CUTOFF_INF;
    assert!(EwaldTables::new(&ic, 1.0, 1.0, false).is_err());
    // A long table, of 60,000 points and more, is fine.
    ic.coulomb.cutoff = 60.0;
    assert!(EwaldTables::new(&ic, 1.0, 1.0, false).unwrap().coulomb.unwrap().f.len() > 60_000);
    assert!(correction_table(usize::MAX, 100.0, 3.0, v_q_ewald_lr).is_err());
    for n in [1 << 22, usize::MAX] {
        assert!(nonbonded_parameters(n, true, &[]).is_err());
        assert!(lj_pme_grid_parameters(n, true, &[], LjPmeCombination::Geometric).is_err());
    }
}
