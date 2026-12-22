// SPDX-License-Identifier: LGPL-2.1-or-later
//! Temperature and pressure coupling without the reference implementation: the
//! distributions and conservation laws they must obey, and upstream's reference data.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::Matrix3;
use gmx_core::units::{BOLTZ, PRESFAC};
use gmx_integrate::coupling::pressure::{
    BarostatState, Freeze, PressureCouplingType, PressureOptions, PressureStep, box_shape,
    parrinello_rahman_pcoupl, scaling_matrix, update_pcouple_after_coordinates,
    update_pcouple_before_coordinates,
};
use gmx_integrate::coupling::temperature::{
    Annealing, TemperatureGroup, TemperatureOptions, ThermostatState, andersen_randomize,
    berendsen_tcoupl, update_tcouple, vrescale_resamplekin, vrescale_tcoupl,
};
use gmx_integrate::coupling::trotter::{
    ExtendedMass, Integrator, NoseHooverState, TrotterInput, init_npt_vars, trotter_update,
};
use gmx_integrate::coupling::{CoupledState, calc_pres, calc_temp, npt_energy};
use gmx_integrate::{PressureCoupling, TemperatureCoupling};
use gmx_testkit::refdata;

const ZERO: Matrix3 = [[0.0; 3]; 3];

fn diagonal(a: f32, b: f32, c: f32) -> Matrix3 {
    [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]
}

fn options(pcoupl: PressureCoupling, kind: PressureCouplingType) -> PressureOptions {
    PressureOptions {
        pcoupl,
        kind,
        nstpcouple: 1,
        tau_p: 1.0,
        ref_p: diagonal(1.0, 1.0, 1.0),
        compress: diagonal(4.5e-5, 4.5e-5, 4.5e-5),
        deform: ZERO,
    }
}

fn group(nrdf: f32, ekin: f32) -> TemperatureGroup {
    let t = calc_temp(ekin, nrdf);
    let tensor = diagonal(ekin / 3.0, ekin / 3.0, ekin / 3.0);
    TemperatureGroup {
        nrdf,
        tau_t: 0.1,
        reference_temperature: 300.0,
        ekinh: tensor,
        ekinh_old: [[0.0; 3]; 3],
        ekinf: tensor,
        temperature_half: t,
        temperature: t,
        lambda: 1.0,
        ekinscalef_nhc: 1.0,
        ekinscaleh_nhc: 1.0,
        vscale_nhc: 1.0,
    }
}

#[test]
fn parrinello_rahman_agrees_with_the_reference_data() {
    let s = 2.5_f64;
    let shape = |s: f64| -> [(&'static str, [f64; 6]); 6] {
        let (r2, r3, r6) = (2f64.sqrt(), 3f64.sqrt(), 6f64.sqrt());
        [
            ("Cubic_|cubic", [s, 0.0, s, 0.0, 0.0, s]),
            ("Rectilinear_|rect", [s, 0.0, s / 2.0, 0.0, 0.0, 3.0 * s]),
            ("RhombDodecXYSquare_|rds", [s, 0.0, s, s / 2.0, s / 2.0, s * r2 / 2.0]),
            (
                "RhombDodecXYHex_|rdh",
                [s, s / 2.0, s * r3 / 2.0, s / 2.0, s * r3 / 6.0, s * r6 / 3.0],
            ),
            (
                "TruncOct_|to",
                [s, s / 3.0, s * r2 * 2.0 / 3.0, -s / 3.0, s * r2 / 3.0, s * r6 / 3.0],
            ),
            ("Other_|other", [s, s / 2.0, 1.1 * s, -s / 2.0, 1.2 * s, 0.9 * s]),
        ]
    };
    let lower = |m: [f64; 6]| -> Matrix3 {
        let m = m.map(|c| c as f32);
        [[m[0], 0.0, 0.0], [m[1], m[2], 0.0], [m[3], m[4], m[5]]]
    };
    let pressures: [(&str, Matrix3); 4] = [
        ("unif_diag", diagonal(-2.1, -2.1, -2.1)),
        ("part_unif_diag", diagonal(-2.1, -2.1, 3.4)),
        ("diagonal", diagonal(-2.1, -1.7, 3.4)),
        ("general", [[-2.1, 1.3, -1.1], [1.4, -1.7, 2.3], [-1.0, 2.2, 3.4]]),
    ];
    for kind in [PressureCouplingType::Isotropic, PressureCouplingType::Anisotropic] {
        for (pressure, pres) in &pressures {
            for ((name, box_), (_, boxv)) in shape(s).into_iter().zip(shape(1.0)) {
                let (prefix, short) = name.split_once('|').unwrap();
                let file = format!(
                    "mdlib/{prefix}ParrRahmTest_Works_{kind:?}_pmt_{pressure}_shape_{short}_box_2_5_boxv_1.xml"
                );
                let expected = refdata::reals(&file).unwrap();
                assert_eq!(expected.len(), 9, "{file}");
                let o = options(PressureCoupling::ParrinelloRahman, kind);
                let (b, mut boxv) = (lower(box_), lower(boxv));
                let rel = box_shape(&o, &b);
                let out = parrinello_rahman_pcoupl(&o, 0.02, pres, &b, &rel, &mut boxv).unwrap();
                assert!(!out.large_change || short == "other", "{file}");
                for (got, e) in boxv.as_flattened().iter().zip(&expected) {
                    // Upstream allows 20 ulp in single precision.
                    let tolerance = 20.0 * f64::from(f32::EPSILON) * e.abs();
                    assert!((f64::from(*got) - e).abs() <= tolerance, "{file}: {got} vs {e}");
                }
            }
        }
    }
}

#[test]
fn v_rescale_samples_the_canonical_distribution() {
    // The kinetic energy of n degrees of freedom has mean n/2 kT and variance n/2 (kT)².
    for ndeg in [2.0_f32, 3.0, 30.0, 401.5] {
        let sigma = (0.5 * f64::from(ndeg) * 300.0 * BOLTZ) as f32;
        let mut kk = 3.0 * sigma;
        let (mut s1, mut s2) = (0.0, 0.0);
        let n = 60_000;
        for step in 0..n + 100 {
            kk = vrescale_resamplekin(kk, sigma, ndeg, 0.5, step, 2027).unwrap();
            if step >= 100 {
                s1 += f64::from(kk);
                s2 += f64::from(kk).powi(2);
            }
        }
        let (mean, n) = (s1 / n as f64, n as f64);
        let variance = s2 / n - mean * mean;
        let kt = 300.0 * BOLTZ;
        let half = 0.5 * f64::from(ndeg);
        // Correlation exp(-2) between steps; five standard errors.
        let error = 5.0 * (1.31 * half / n).sqrt() * kt;
        assert!((mean - half * kt).abs() < error, "{ndeg}: {mean} vs {}", half * kt);
        let expected = half * kt * kt;
        let error = 5.0 * (1.04 * (2.0 + 6.0 / half) / n).sqrt();
        assert!((variance / expected - 1.0).abs() < error, "{ndeg}: {variance} vs {expected}");
    }
}

#[test]
fn the_energy_a_thermostat_adds_is_accounted_for() {
    let mut g = [group(300.0, 200.0), group(50.0, 90.0)];
    let before: f64 = g.iter().map(|g| 3.0 * f64::from(g.ekinh[0][0])).sum();
    for vrescale in [false, true] {
        let mut integral = [0.0; 2];
        if vrescale {
            vrescale_tcoupl(&mut g, false, 7, 0.02, 1, &mut integral).unwrap();
        } else {
            berendsen_tcoupl(&mut g, false, 0.02, &mut integral).unwrap();
        }
        let after: f64 =
            g.iter().map(|g| 3.0 * f64::from(g.ekinh[0][0]) * f64::from(g.lambda).powi(2)).sum();
        let given = after - before;
        assert!(given.abs() > 0.1);
        assert!((given + integral.iter().sum::<f64>()).abs() < 1e-4 * before, "{given}");
        // Cold and hot groups move towards 300 K.
        if !vrescale {
            assert!(g[0].lambda > 1.0 && g[1].lambda < 1.0);
        }
    }
}

/// Chains without forces exchange energy with the atoms only: kinetic plus chain energy
/// is constant.
#[test]
fn nose_hoover_chains_conserve_energy() {
    let nrdf = 60.0;
    for nh in [1, 5] {
        let mut groups = [group(nrdf, 0.5 * nrdf * 200.0 * BOLTZ as f32)];
        let mut state = NoseHooverState {
            chain_length: nh,
            xi: vec![0.0; nh],
            vxi: vec![0.0; nh],
            ..Default::default()
        };
        let mut mass = ExtendedMass::default();
        let o = options(PressureCoupling::No, PressureCouplingType::Isotropic);
        let b = diagonal(3.0, 3.0, 3.0);
        let sequences = init_npt_vars(
            Integrator::VelocityVerlet,
            &o,
            TemperatureCoupling::NoseHoover,
            &groups,
            300.0,
            &b,
            &mut state,
            &mut mass,
            true,
        )
        .unwrap();
        let kinetic = |g: &TemperatureGroup, v: f32| {
            let start = f64::from(g.ekinf[0][0]) * 3.0;
            assert!((g.ekinscalef_nhc.sqrt() - f64::from(v)).abs() < 1e-4);
            start * g.ekinscalef_nhc
        };
        let mut v = [[1.0_f32; 3]];
        let mut energies = vec![];
        for step in 0..400 {
            let coupled = CoupledState {
                box_: &b,
                boxv: &ZERO,
                therm_integral: &[],
                baros_integral: 0.0,
                nose_hoover: &state,
            };
            let chain = npt_energy(
                &o,
                TemperatureCoupling::NoseHoover,
                &groups,
                true,
                300.0,
                &coupled,
                &mass,
            )
            .unwrap();
            energies.push(f64::from(chain) + kinetic(&groups[0], v[0][0]));
            let input = TrotterInput {
                sequences: &sequences,
                options: &o,
                mass: &mass,
                nsttcouple: 1,
                dt: 0.002,
                full_step: true,
                ensemble_temperature: 300.0,
                has_volume: true,
                ekin: &ZERO,
                vir: &ZERO,
                box_: &b,
                tc_groups: &[],
            };
            trotter_update(&input, step, 2, &mut groups, &mut state, &mut v).unwrap();
        }
        let (min, max) =
            energies.iter().fold((f64::MAX, f64::MIN), |(a, b), &e| (a.min(e), b.max(e)));
        let swing = (kinetic(&groups[0], v[0][0]) - 0.5 * f64::from(nrdf) * 200.0 * BOLTZ).abs();
        assert!(swing > 1.0, "{swing}");
        assert!(max - min < 2e-3, "chain of {nh}: {min} to {max}");
    }
}

fn step<'a>(pres: &'a Matrix3, dt: f32) -> PressureStep<'a> {
    PressureStep {
        step: 0,
        dt,
        seed: 1,
        ensemble_temperature: 0.0,
        pres,
        force_virial: &ZERO,
        constraint_virial: &ZERO,
        veta: 0.0,
    }
}

#[test]
fn scaling_goes_the_right_way_and_keeps_the_shape() {
    let b = [[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [-1.0, 2.0, 6.0]];
    let high = diagonal(1000.0, 1000.0, 1000.0);
    for pcoupl in [
        PressureCoupling::Berendsen,
        PressureCoupling::CRescale,
        PressureCoupling::ParrinelloRahman,
    ] {
        let o = options(pcoupl, PressureCouplingType::Isotropic);
        let mut state =
            BarostatState { box_: b, box_rel: box_shape(&o, &b), boxv: ZERO, baros_integral: 0.0 };
        // An atom at the corner of the box stays there.
        let corner = |b: &Matrix3| [0, 1, 2].map(|d| b[0][d] + b[1][d] + b[2][d]);
        let (mut x, mut v) = ([corner(&b)], [[1.0; 3]]);
        let mut mu = ZERO;
        for _ in 0..20 {
            if let Some(d) =
                update_pcouple_before_coordinates(&o, 0, 0.02, &high, &mut state).unwrap()
            {
                mu = d.mu;
            }
            let freeze = Freeze { dims: &[[false; 3]], groups: &[] };
            update_pcouple_after_coordinates(
                &o,
                &step(&high, 0.02),
                &freeze,
                &mut mu,
                &mut state,
                &mut x,
                &mut v,
            )
            .unwrap();
        }
        let growth = state.box_[0][0] / b[0][0];
        assert!(growth > 1.0001, "{pcoupl:?} {growth}");
        for d in 0..3 {
            assert!((x[0][d] - corner(&state.box_)[d]).abs() < 1e-4, "{pcoupl:?}");
            for n in 0..=d {
                let ratio = state.box_[d][n] / b[d][n];
                assert!((ratio / growth - 1.0).abs() < 1e-5, "{pcoupl:?} {d}{n}");
            }
        }
        // C-rescale scales the velocities the other way.
        let expected = if pcoupl == PressureCoupling::CRescale { 1.0 / growth } else { 1.0 };
        assert!((v[0][2] - expected).abs() < 1e-5, "{pcoupl:?} {}", v[0][2]);
    }
}

#[test]
fn only_the_compressible_directions_change() {
    let pres = diagonal(500.0, 300.0, 700.0);
    let b = diagonal(4.0, 5.0, 6.0);
    let mut o = options(PressureCoupling::Berendsen, PressureCouplingType::SemiIsotropic);
    o.compress[2][2] = 0.0;
    let (mu, large) = scaling_matrix(&o, &step(&pres, 0.1), &b, &mut 0.0).unwrap();
    assert!(!large && mu[2][2] == 1.0 && mu[0][0] == mu[1][1]);
    // 1 - β Δt/τ (P_ref - P_xy)/3
    let expected = 1.0 + 4.5e-5 * 0.1 * 399.0 / 3.0;
    assert!((f64::from(mu[0][0]) - expected).abs() < 1.5e-7, "{}", mu[0][0]);
}

#[test]
fn ideal_gas_pressure() {
    // P V = N k T for 3 N degrees of freedom.
    let ekin = 1.5 * 100.0 * BOLTZ * 300.0;
    let part = (ekin / 3.0) as f32;
    let (p, scalar) = calc_pres(true, &diagonal(2.0, 3.0, 4.0), &diagonal(part, part, part), &ZERO);
    let expected = 100.0 * BOLTZ * 300.0 / 24.0 * PRESFAC;
    assert!((f64::from(scalar) / expected - 1.0).abs() < 1e-6);
    assert_eq!(p[0][1], 0.0);
    assert!((calc_temp(ekin as f32, 300.0) - 300.0).abs() < 1e-3);
    assert_eq!(calc_pres(false, &ZERO, &p, &ZERO), (ZERO, 0.0));
}

#[test]
fn andersen_gives_maxwell_boltzmann_velocities() {
    let mut g = [group(3.0, 1.0)];
    g[0].tau_t = 0.002 * 4.0;
    let n = 40_000;
    let inv_mass = vec![1.0 / 18.0; n];
    let mut v = vec![[9.0_f32; 3]; n];
    andersen_randomize(&g, &[300.0], false, 0.002, 5, 3, &[], &[], &inv_mass, &mut v).unwrap();
    let changed: Vec<_> = v.iter().filter(|v| v[0] != 9.0).collect();
    // One in four, within five standard deviations.
    assert!((changed.len() as f64 - 1.0e4).abs() < 5.0 * (n as f64 * 0.1875).sqrt());
    let square: f64 = changed.iter().flat_map(|v| v.iter()).map(|&c| f64::from(c).powi(2)).sum();
    let t = 18.0 * square / (3.0 * changed.len() as f64) / BOLTZ;
    assert!((t / 300.0 - 1.0).abs() < 5.0 * (2.0 / (3.0 * 1.0e4_f64)).sqrt(), "{t}");
    // The same atoms in another order get the same velocities.
    let order: Vec<i32> = (0..100).rev().collect();
    let mut w = vec![[9.0_f32; 3]; 100];
    andersen_randomize(&g, &[300.0], false, 0.002, 5, 3, &order, &[], &inv_mass, &mut w).unwrap();
    assert!((0..100).all(|i| w[i] == v[99 - i]));
}

#[test]
fn annealing_interpolates_and_repeats() {
    let a = Annealing {
        periodic: false,
        time: &[0.0, 10.0, 10.0, 20.0],
        temperature: &[0.0, 100.0, 300.0, 400.0],
    };
    for (time, expected) in [(0.0, 0.0), (5.0, 50.0), (15.0, 350.0), (20.0, 400.0), (35.0, 400.0)] {
        assert_eq!(a.temperature_at(time).unwrap(), expected, "{time}");
    }
    let a = Annealing { periodic: true, ..a };
    assert_eq!(a.temperature_at(35.0).unwrap(), 350.0);
    assert_eq!(a.temperature_at(40.0).unwrap(), 0.0);
}

#[test]
fn bad_input_is_an_error() {
    let o = options(PressureCoupling::CRescale, PressureCouplingType::Anisotropic);
    let b = diagonal(3.0, 3.0, 3.0);
    assert!(scaling_matrix(&o, &step(&ZERO, 0.1), &b, &mut 0.0).is_err());
    let o = options(PressureCoupling::ParrinelloRahman, PressureCouplingType::Isotropic);
    let mut boxv = ZERO;
    assert!(parrinello_rahman_pcoupl(&o, 0.1, &ZERO, &ZERO, &ZERO, &mut boxv).is_err());
    let upper = [[3.0, 1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
    assert!(parrinello_rahman_pcoupl(&o, 0.1, &ZERO, &upper, &ZERO, &mut boxv).is_err());
    assert!(vrescale_resamplekin(1.0, 1.0, 1.0, 1.0, 0, 0).is_err());
    assert!(vrescale_resamplekin(1.0, 1.0, 2.5, 1.0, 0, 0).is_err());
    let empty = Annealing { periodic: false, time: &[], temperature: &[] };
    assert!(empty.temperature_at(1.0).is_err());
    let zero = Annealing { periodic: true, time: &[0.0], temperature: &[3.0] };
    assert!(zero.temperature_at(1.0).is_err());
    assert!(berendsen_tcoupl(&mut [group(3.0, 1.0)], false, 0.1, &mut []).is_err());
    let v = &mut [[0.0; 3]; 2];
    let groups = [group(3.0, 1.0)];
    assert!(
        andersen_randomize(&groups, &[300.0], true, 0.1, 1, 0, &[], &[0, 1], &[1.0; 2], v).is_err()
    );
    assert!(andersen_randomize(&[], &[], true, 0.1, 1, 0, &[], &[], &[1.0; 2], v).is_err());
    let options = TemperatureOptions {
        tcoupl: TemperatureCoupling::NoseHoover,
        nsttcouple: 1,
        dt: 0.1,
        velocity_verlet: false,
        full_step: false,
        seed: 1,
    };
    let mut state =
        ThermostatState { therm_integral: &mut [], xi: &mut [], vxi: &mut [], qinv: &[] };
    assert!(update_tcouple(&options, 0, &mut [group(3.0, 1.0)], &mut state).is_err());
}
