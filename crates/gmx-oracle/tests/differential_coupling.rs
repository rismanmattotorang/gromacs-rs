// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of temperature and pressure coupling against the pinned GROMACS.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::{Matrix3, RVec};
use gmx_integrate::coupling::pressure::{
    BarostatState, Freeze, PressureCouplingType, PressureOptions, PressureStep, box_shape,
    init_parrinello_rahman, update_pcouple_after_coordinates, update_pcouple_before_coordinates,
};
use gmx_integrate::coupling::temperature::{
    Annealing, TemperatureGroup, TemperatureOptions, ThermostatState, andersen_randomize,
    rescale_velocities, update_tcouple,
};
use gmx_integrate::coupling::trotter::{
    ExtendedMass, Integrator, NoseHooverState, TrotterInput, TrotterPart, init_npt_vars,
    trotter_update,
};
use gmx_integrate::coupling::{CoupledState, calc_pres, calc_temp, npt_energy};
use gmx_integrate::{PressureCoupling, TemperatureCoupling};
use gmx_oracle::coupling as oracle;
use gmx_testkit::Gen;

const TC: [(i32, TemperatureCoupling); 6] = [
    (0, TemperatureCoupling::No),
    (1, TemperatureCoupling::Berendsen),
    (2, TemperatureCoupling::NoseHoover),
    (4, TemperatureCoupling::Andersen),
    (5, TemperatureCoupling::AndersenMassive),
    (6, TemperatureCoupling::VRescale),
];
const PC: [(i32, PressureCoupling); 5] = [
    (0, PressureCoupling::No),
    (1, PressureCoupling::Berendsen),
    (2, PressureCoupling::ParrinelloRahman),
    (4, PressureCoupling::Mttk),
    (5, PressureCoupling::CRescale),
];
const KINDS: [PressureCouplingType; 4] = [
    PressureCouplingType::Isotropic,
    PressureCouplingType::SemiIsotropic,
    PressureCouplingType::Anisotropic,
    PressureCouplingType::SurfaceTension,
];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|c| c.to_bits()).collect()
}
fn bits64(v: &[f64]) -> Vec<u64> {
    v.iter().map(|c| c.to_bits()).collect()
}
fn mat(m: &Matrix3) -> Vec<u32> {
    bits(m.as_flattened())
}

/// A symmetric tensor near `diagonal`.
fn tensor(g: &mut Gen, diagonal: f32, spread: f32) -> Matrix3 {
    let mut m = [[0.0; 3]; 3];
    for d in 0..3 {
        m[d][d] = diagonal + g.f32(-spread, spread);
        for n in 0..d {
            m[d][n] = g.f32(-spread, spread);
            m[n][d] = m[d][n];
        }
    }
    m
}

fn random_groups(g: &mut Gen) -> (Vec<TemperatureGroup>, Vec<oracle::GroupValues>) {
    let n = g.pick(&[1usize, 1, 2, 5]);
    let ours: Vec<TemperatureGroup> = (0..n)
        .map(|_| {
            let nrdf = g.pick(&[0.0f32, 2.0, 3.0, 4.0, 5.5, 97.3, 3000.0, 250_000.0]);
            let (cold, warm) = (g.f32(1.0, 20.0), g.f32(250.0, 350.0));
            let t = g.pick(&[cold, warm, 300.0]);
            // Temperatures and energies agree, except for a zero or an odd value.
            let half = g.f32(0.5, 1.6) * t;
            let ek = nrdf * half * 0.008_314 / 6.0;
            TemperatureGroup {
                nrdf,
                tau_t: g.pick(&[0.1, 0.5, 2.0, 0.0, -1.0, 0.004]),
                reference_temperature: g.pick(&[t, t, t, 0.0, -1.0]),
                ekinh: tensor(g, ek, 0.05 * ek),
                ekinh_old: [[0.0; 3]; 3],
                ekinf: tensor(g, ek, 0.05 * ek),
                temperature_half: g.pick(&[half, half, half, 0.0]),
                temperature: g.pick(&[half, half, 0.0]),
                lambda: 0.5,
                ekinscalef_nhc: g.f64(0.9, 1.1),
                ekinscaleh_nhc: g.f64(0.9, 1.1),
                vscale_nhc: 1.0,
            }
        })
        .collect();
    let theirs = ours
        .iter()
        .map(|t| {
            let mut v = [0.0f32; 24];
            v[..6].copy_from_slice(&[
                t.nrdf,
                t.tau_t,
                t.reference_temperature,
                t.temperature_half,
                t.temperature,
                t.lambda,
            ]);
            v[6..15].copy_from_slice(t.ekinh.as_flattened());
            v[15..].copy_from_slice(t.ekinf.as_flattened());
            v
        })
        .collect();
    (ours, theirs)
}

fn atoms(g: &mut Gen, ngroups: usize) -> (Vec<u16>, Vec<f32>, Vec<RVec>) {
    let n = g.int(0, 30) as usize;
    let index = if ngroups > 1 || g.chance(0.5) {
        (0..n).map(|_| g.below(ngroups as u64) as u16).collect()
    } else {
        vec![]
    };
    let inv_mass = (0..n).map(|_| 1.0 / g.f32(1.0, 40.0)).collect();
    (index, inv_mass, (0..n).map(|_| g.point(-1.5, 1.5)).collect())
}

#[test]
fn pressure_and_temperature_are_identical() {
    let mut g = Gen::new(0x6370_0001);
    for _ in 0..2000 {
        let b = [
            [g.f32(1.0, 9.0), 0.0, 0.0],
            [g.f32(-1.0, 1.0), g.f32(1.0, 9.0), 0.0],
            [g.f32(-1.0, 1.0), g.f32(-1.0, 1.0), g.f32(1.0, 9.0)],
        ];
        let (ekin, vir) = (tensor(&mut g, 500.0, 90.0), tensor(&mut g, 400.0, 300.0));
        // PbcType: Xyz, No, XY, Screw, Unset.
        let (pbc, nwall) = (g.int(0, 3) as i32, g.int(0, 3) as i32);
        let has_volume = !(pbc == 1 || pbc == 2 && nwall != 2);
        let (p, s) = calc_pres(has_volume, &b, &ekin, &vir);
        let (rp, rs) = oracle::calc_pres(pbc, nwall, &b, &ekin, &vir).unwrap();
        assert_eq!((mat(&p), s.to_bits()), (mat(&rp), rs.to_bits()), "{pbc} {nwall}");
        let (e, n) = (g.f32(0.0, 1.0e5), g.pick(&[0.0f32, -1.0, 3.0, 12_345.7]));
        assert_eq!(calc_temp(e, n).to_bits(), oracle::calc_temp(e, n).to_bits());
    }
}

#[test]
fn temperature_coupling_is_identical() {
    let mut g = Gen::new(0x6370_0002);
    let (mut coupled, mut scaled, mut refused) = (0, 0, 0);
    for case in 0..12_000 {
        let (mut ours, mut theirs) = random_groups(&mut g);
        let n = ours.len();
        let (etc, tcoupl) = TC[case % TC.len()];
        let e_i = g.pick(&[0, 10, 11]);
        let nst = g.pick(&[1, 10, 10, 0]);
        let step = g.pick(&[0i64, 1, 9, 10, 11, 20, 123_456_789_011]);
        let (dt, seed) = (g.pick(&[0.002, 0.004, 0.0005]), g.u64() as i64);
        let (index, _, v) = atoms(&mut g, n);
        let fill = |g: &mut Gen| (0..n).map(|_| g.f64(-3.0, 3.0)).collect::<Vec<f64>>();
        let (therm, xi, vxi) = (fill(&mut g), fill(&mut g), fill(&mut g));
        let qinv: Vec<f64> = (0..n).map(|_| g.f64(0.0, 0.5)).collect();

        let mut reference = (therm.clone(), xi.clone(), vxi.clone(), v.clone());
        let p = oracle::TcoupleIn {
            etc,
            e_i,
            nsttcouple: nst,
            dt,
            seed,
            step,
            qinv: &qinv,
            c_tc: &index,
        };
        let expected = oracle::update_tcouple(
            &p,
            &mut theirs,
            &mut reference.0,
            &mut reference.1,
            &mut reference.2,
            &mut reference.3,
        );

        let (mut therm, mut xi, mut vxi, mut v) = (therm, xi, vxi, v);
        let options = TemperatureOptions {
            tcoupl,
            nsttcouple: nst,
            dt,
            velocity_verlet: e_i != 0,
            full_step: e_i == 10,
            seed,
        };
        let mut state =
            ThermostatState { therm_integral: &mut therm, xi: &mut xi, vxi: &mut vxi, qinv: &qinv };
        let result = update_tcouple(&options, step, &mut ours, &mut state);
        assert_eq!(result.is_err(), expected.is_err(), "case {case}: {result:?} {expected:?}");
        let Ok(done) = result else {
            refused += 1;
            continue;
        };
        if done && options.velocity_verlet {
            rescale_velocities(&ours, &index, &mut v).unwrap();
        }
        coupled += usize::from(done);
        scaled += ours.iter().filter(|g| g.lambda != 1.0).count();
        let lambda: Vec<f32> = ours.iter().map(|g| g.lambda).collect();
        let expected: Vec<f32> = theirs.iter().map(|g| g[5]).collect();
        assert_eq!(bits(&lambda), bits(&expected), "case {case} {tcoupl:?} {ours:?}");
        assert_eq!(bits64(&therm), bits64(&reference.0), "case {case} {tcoupl:?}");
        assert_eq!(bits64(&xi), bits64(&reference.1), "case {case}");
        assert_eq!(bits64(&vxi), bits64(&reference.2), "case {case}");
        assert_eq!(bits(v.as_flattened()), bits(reference.3.as_flattened()), "case {case}");
    }
    println!("{coupled} couplings, {scaled} groups scaled, {refused} refused by both");
    assert!(coupled > 3000 && scaled > 2000);
}

#[test]
fn a_single_degree_of_freedom_is_refused_by_both() {
    // Finding F-54.
    let mut g = Gen::new(0x6370_0003);
    let (mut ours, mut theirs) = random_groups(&mut g);
    ours.truncate(1);
    theirs.truncate(1);
    ours[0] = TemperatureGroup {
        nrdf: 1.0,
        tau_t: 0.1,
        reference_temperature: 300.0,
        ekinh: [[1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]],
        ekinh_old: [[0.0; 3]; 3],
        ..ours[0]
    };
    theirs[0][..3].copy_from_slice(&[1.0, 0.1, 300.0]);
    theirs[0][6..15].copy_from_slice(ours[0].ekinh.as_flattened());
    let p = oracle::TcoupleIn {
        etc: 6,
        e_i: 0,
        nsttcouple: 1,
        dt: 0.002,
        seed: 1,
        step: 5,
        qinv: &[0.0],
        c_tc: &[],
    };
    let (mut a, mut b, mut c) = ([0.0], [0.0], [0.0]);
    assert!(oracle::update_tcouple(&p, &mut theirs, &mut a, &mut b, &mut c, &mut []).is_err());
    let options = TemperatureOptions {
        tcoupl: TemperatureCoupling::VRescale,
        nsttcouple: 1,
        dt: 0.002,
        velocity_verlet: false,
        full_step: false,
        seed: 1,
    };
    let mut state =
        ThermostatState { therm_integral: &mut a, xi: &mut b, vxi: &mut c, qinv: &[0.0] };
    assert!(update_tcouple(&options, 5, &mut ours, &mut state).is_err());
}

#[test]
fn andersen_is_identical() {
    let mut g = Gen::new(0x6370_0004);
    let (mut calls, mut changed) = (0, 0);
    for case in 0..4000 {
        let (mut ours, theirs) = random_groups(&mut g);
        let input: Vec<f32> = ours.iter().map(|t| t.reference_temperature).collect();
        // Annealing changes the current temperature; the shim does the same.
        ours.iter_mut().for_each(|t| t.reference_temperature *= 1.5);
        let (index, inv_mass, v) = atoms(&mut g, ours.len());
        let massive = case % 2 == 0;
        let dt = g.pick(&[0.002, 0.004]);
        let seed = g.u64() as i32;
        let step = g.pick(&[0i64, 1, 25, 50, 250, 500, 1000]);
        let (mut a, mut b) = (v.clone(), v.clone());
        let done = andersen_randomize(
            &ours,
            &input,
            massive,
            dt,
            seed,
            step,
            &[],
            &index,
            &inv_mass,
            &mut a,
        )
        .unwrap();
        let expected =
            oracle::andersen(&theirs, massive, dt, seed, step, &index, &inv_mass, &mut b).unwrap();
        assert_eq!(done, expected, "case {case} {ours:?}");
        assert_eq!(bits(a.as_flattened()), bits(b.as_flattened()), "case {case}");
        calls += usize::from(done);
        changed += a.iter().zip(&v).filter(|(a, v)| a != v).count();
    }
    println!("{calls} calls, {changed} new velocities");
    assert!(changed > 3000);
}

#[test]
fn annealing_is_identical() {
    let mut g = Gen::new(0x6370_0005);
    for case in 0..20_000 {
        let n = g.int(1, 6) as usize;
        let mut t = if g.chance(0.8) { 0.0 } else { g.f32(0.0, 3.0) };
        let mut time = vec![t];
        for _ in 1..n {
            // Zero-length intervals are jumps.
            t += g.pick(&[0.0f32, 5.0, 1.0e-6, 12.5, 100.0]);
            time.push(t);
        }
        let temperature: Vec<f32> = (0..n).map(|_| g.f32(0.0, 400.0)).collect();
        let periodic = g.chance(0.5) && t > 1.0;
        // Also exactly on a point and on the end of a period.
        let (near, point, far) = (g.f32(0.0, 1.5 * t + 1.0), g.pick(&time), g.f32(0.0, 1.0e4));
        let now = g.pick(&[near, point, 7.0 * t, far]);
        let ours = Annealing { periodic, time: &time, temperature: &temperature };
        let expected = oracle::annealing(periodic, &time, &temperature, now).unwrap();
        let got = ours.temperature_at(now).unwrap();
        assert_eq!(got.to_bits(), expected.to_bits(), "case {case}: {ours:?} at {now}");
    }
}

fn random_pressure(g: &mut Gen, k: usize) -> (i32, i32, PressureOptions, oracle::PressureValues) {
    let (epc, pcoupl) = PC[k % PC.len()];
    let mut epct = g.below(4) as usize;
    if epc == 5 && epct == 2 {
        epct = 3;
    }
    let mut compress = [[0.0f32; 3]; 3];
    let c = g.pick(&[4.5e-5f32, 4.5e-5, 1.0e-3]);
    for (d, row) in compress.iter_mut().enumerate() {
        row[d] = if g.chance(0.15) { 0.0 } else { c };
    }
    if epct == 2 && g.chance(0.6) {
        for (d, n) in [(1, 0), (2, 0), (2, 1)] {
            compress[d][n] = c;
            compress[n][d] = c;
        }
    }
    let mut deform = [[0.0f32; 3]; 3];
    for (d, n) in [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)] {
        if g.chance(0.08) {
            deform[d][n] = 1.0e-3;
        }
    }
    let ref_p = if epct == 3 {
        [[g.f32(0.0, 600.0), 0.0, 0.0], [0.0, g.f32(0.0, 600.0), 0.0], [0.0, 0.0, 1.0]]
    } else {
        tensor(g, 1.0, 0.5)
    };
    let options = PressureOptions {
        pcoupl,
        kind: KINDS[epct],
        nstpcouple: g.pick(&[1, 10, 0]),
        tau_p: g.pick(&[0.5f32, 2.0, 5.0]),
        ref_p,
        compress,
        deform,
    };
    let mut values = [0.0f32; 28];
    values[0] = options.tau_p;
    for (part, m) in values[1..].chunks_mut(9).zip([ref_p, compress, deform]) {
        part.copy_from_slice(m.as_flattened());
    }
    (epc, epct as i32, options, values)
}

fn random_box(g: &mut Gen) -> Matrix3 {
    let mut b = [[g.f32(2.0, 9.0), 0.0, 0.0], [0.0, g.f32(2.0, 9.0), 0.0], [0.0; 3]];
    b[2][2] = g.f32(2.0, 9.0);
    if g.chance(0.6) {
        b[1][0] = g.f32(-0.5, 0.5) * b[0][0];
        b[2][0] = g.f32(-0.5, 0.5) * b[0][0];
        b[2][1] = g.f32(-0.5, 0.5) * b[1][1];
    }
    b
}

#[test]
fn pressure_coupling_is_identical() {
    let mut g = Gen::new(0x6370_0006);
    let (mut acted, mut warned) = (0, 0);
    for case in 0..20_000 {
        let (epc, epct, options, values) = random_pressure(&mut g, case);
        let b = random_box(&mut g);
        let spread = g.pick(&[50.0f32, 800.0, 800.0, 2.0e4]);
        let pres = tensor(&mut g, 1.0, spread);
        let (fvir, cvir) = (tensor(&mut g, 400.0, 300.0), tensor(&mut g, -90.0, 40.0));
        let mut boxv = [[0.0f32; 3]; 3];
        for d in 0..3 {
            for n in 0..=d {
                boxv[d][n] = g.f32(-0.02, 0.02);
            }
        }
        let n = g.int(0, 20) as usize;
        let dims: Vec<[bool; 3]> =
            (0..g.int(1, 3)).map(|_| [g.chance(0.2), g.chance(0.2), g.chance(0.2)]).collect();
        let groups: Vec<u16> = if g.chance(0.5) {
            (0..n).map(|_| g.below(dims.len() as u64) as u16).collect()
        } else {
            vec![]
        };
        let step = g.pick(&[0i64, 1, 10, 11, 77_777_777_780]);
        let dt = g.pick(&[0.002f32, 0.004]);
        let seed = g.u64() as i64;
        let t = g.pick(&[300.0f32, 10.0, 0.0, -1.0]);

        let mut theirs = oracle::PcoupleState {
            box_: b,
            boxv,
            veta: g.f32(-0.05, 0.05),
            baros: g.f64(-9.0, 9.0),
            x: (0..n).map(|_| g.point(-2.0, 9.0)).collect(),
            v: (0..n).map(|_| g.point(-1.0, 1.0)).collect(),
            ..Default::default()
        };
        let p = oracle::PcoupleIn {
            epc,
            epct,
            nstpcouple: options.nstpcouple,
            options: &values,
            step,
            dt,
            seed,
            ensemble_temperature: t,
            pres: &pres,
            force_virial: &fvir,
            constraint_virial: &cvir,
            n_freeze: &dims,
            c_freeze: &groups,
        };
        oracle::pcouple(oracle::PcoupleOperation::BoxShape, &p, &mut theirs).unwrap();
        // GROMACS has corrected the box.
        let mut ours = BarostatState {
            box_: theirs.box_,
            box_rel: box_shape(&options, &theirs.box_),
            boxv,
            baros_integral: theirs.baros,
        };
        assert_eq!(mat(&ours.box_rel), mat(&theirs.box_rel), "case {case} {options:?}");
        let (mut x, mut v) = (theirs.x.clone(), theirs.v.clone());

        // Two steps, so that the second starts from a changed state.
        oracle::pcouple(oracle::PcoupleOperation::Init, &p, &mut theirs).unwrap();
        let mut pr =
            init_parrinello_rahman(&options, dt, &ours.box_, &ours.box_rel, &mut ours.boxv)
                .unwrap();
        let mut mu = pr.mu;
        for step in [step, step + 9] {
            let p = oracle::PcoupleIn { step, ..p };
            let warn = oracle::pcouple(oracle::PcoupleOperation::Before, &p, &mut theirs).unwrap();
            let done =
                update_pcouple_before_coordinates(&options, step, dt, &pres, &mut ours).unwrap();
            assert_eq!(done.is_some_and(|d| d.large_change), warn, "case {case}");
            if let Some(d) = done {
                (pr, mu) = (d, d.mu);
                acted += 1;
            }
            assert_eq!(mat(&pr.m), mat(&theirs.m), "case {case} {options:?}");
            assert_eq!(mat(&mu), mat(&theirs.mu), "case {case} {options:?}");
            assert_eq!(mat(&ours.boxv), mat(&theirs.boxv), "case {case} {options:?}");

            let before = ours.box_;
            let warn2 = oracle::pcouple(oracle::PcoupleOperation::After, &p, &mut theirs).unwrap();
            let input = PressureStep {
                step,
                dt,
                seed,
                ensemble_temperature: t,
                pres: &pres,
                force_virial: &fvir,
                constraint_virial: &cvir,
                veta: theirs.veta,
            };
            let freeze = Freeze { dims: &dims, groups: &groups };
            let large = update_pcouple_after_coordinates(
                &options, &input, &freeze, &mut mu, &mut ours, &mut x, &mut v,
            )
            .unwrap();
            assert_eq!(large, warn2, "case {case} {options:?} {mu:?}");
            assert_eq!(mat(&mu), mat(&theirs.mu), "case {case} {options:?}");
            assert_eq!(mat(&ours.box_), mat(&theirs.box_), "case {case} {options:?}");
            assert_eq!(mat(&ours.boxv), mat(&theirs.boxv), "case {case} {options:?}");
            assert_eq!(ours.baros_integral.to_bits(), theirs.baros.to_bits(), "case {case}");
            assert_eq!(bits(x.as_flattened()), bits(theirs.x.as_flattened()), "case {case}");
            assert_eq!(bits(v.as_flattened()), bits(theirs.v.as_flattened()), "case {case}");
            acted += usize::from(ours.box_ != before);
            warned += usize::from(warn || warn2);
        }
    }
    println!("{acted} couplings, {warned} with a warning");
    assert!(acted > 10_000 && warned > 500);
}

#[test]
fn chains_and_conserved_energy_are_identical() {
    let mut g = Gen::new(0x6370_0007);
    let mut operations = 0;
    for case in 0..12_000 {
        let e_i = g.pick(&[0, 10, 10, 11]);
        let integrator = match e_i {
            0 => Integrator::LeapFrog,
            10 => Integrator::VelocityVerlet,
            _ => Integrator::VelocityVerletAveEkin,
        };
        // MTTK only with chains; Trotter integration only with Nosé-Hoover coupling.
        let (epc, epct, options, values) = {
            let mut k = g.below(5) as usize;
            if e_i == 0 && k == 3 {
                k = 2;
            }
            random_pressure(&mut g, k)
        };
        let (etc, tcoupl) =
            if epc == 4 { TC[2] } else { g.pick(&[TC[0], TC[1], TC[2], TC[2], TC[5]]) };
        let trotter = e_i != 0;
        let (mut ours, mut theirs) = random_groups(&mut g);
        if epc == 4 && ours[0].nrdf == 0.0 {
            ours[0].nrdf = 30.0;
            theirs[0][0] = 30.0;
        }
        // Without a coupling time the energy is a division by zero upstream, too, but
        // whether that is infinite or not a number can depend on the sign of zero.
        for (a, b) in ours.iter_mut().zip(&mut theirs) {
            if etc == 2
                && !trotter
                && a.nrdf > 0.0
                && (a.tau_t <= 0.0 || a.reference_temperature <= 0.0)
            {
                (a.tau_t, a.reference_temperature) = (0.5, 300.0);
                (b[1], b[2]) = (0.5, 300.0);
            }
        }
        let n = ours.len();
        let nh = if trotter { g.pick(&[1usize, 3, 10]) } else { 1 };
        let np = if epc == 4 { g.int(1, 2) } else { g.int(0, 2) } as usize;
        let small = |g: &mut Gen, n: usize| (0..n).map(|_| g.f64(-2.0, 2.0)).collect::<Vec<_>>();
        let (index, inv_mass, mut v) = atoms(&mut g, n);
        let mut state = NoseHooverState {
            chain_length: nh,
            xi: small(&mut g, n * nh),
            vxi: small(&mut g, n * nh),
            barostat_xi: small(&mut g, np * nh),
            barostat_vxi: small(&mut g, np * nh),
            veta: g.f32(-0.05, 0.05),
            vol0: g.pick(&[0.0f32, 27.5]),
        };
        let b = random_box(&mut g);
        let (ekin, vir) = (tensor(&mut g, 500.0, 90.0), tensor(&mut g, 400.0, 300.0));
        let boxv = random_box(&mut g).map(|r| r.map(|c| c * 1.0e-3));
        let therm = small(&mut g, n);
        let (baros, t) = (g.f64(-9.0, 9.0), g.pick(&[300.0f32, 10.0, 0.0]));
        let nst = g.pick(&[1, 10]);
        let (dt, step) = (g.pick(&[0.002, 0.004]), g.pick(&[0i64, 1, 10, 11]));
        let place = if trotter { Some(g.below(5) as usize) } else { None };

        let mut reference = oracle::TrotterState {
            nhc: ours.iter().map(|g| [g.ekinscalef_nhc, g.ekinscaleh_nhc, g.vscale_nhc]).collect(),
            chain_length: nh,
            xi: state.xi.clone(),
            vxi: state.vxi.clone(),
            pxi: state.barostat_xi.clone(),
            pvxi: state.barostat_vxi.clone(),
            veta_vol0: [state.veta, state.vol0],
            v: v.clone(),
            ..Default::default()
        };
        let p = oracle::TrotterIn {
            e_i,
            etc,
            epc,
            epct,
            options: &values,
            nsttcouple: nst,
            dt,
            step,
            place,
            ensemble_temperature: t,
            groups: &theirs,
            ekin: &ekin,
            vir: &vir,
            box_: &b,
            boxv: &boxv,
            therm: &therm,
            baros,
            c_tc: &index,
            inv_mass: &inv_mass,
        };
        let energy = oracle::trotter(&p, &mut reference).unwrap();

        let mut mass = ExtendedMass::default();
        let sequences = init_npt_vars(
            integrator, &options, tcoupl, &ours, t, &b, &mut state, &mut mass, trotter,
        )
        .unwrap();
        for (ours, theirs) in sequences.iter().zip(reference.sequences.chunks(3)) {
            let codes: Vec<i32> = ours
                .iter()
                .map(|p| match p {
                    TrotterPart::Chains => 1,
                    TrotterPart::Barostat => 2,
                    TrotterPart::BarostatChains => 3,
                })
                .collect();
            let theirs: Vec<i32> = theirs.iter().copied().filter(|&c| c != 0 && c != 10).collect();
            assert_eq!(codes, theirs, "case {case}");
        }
        if let Some(place) = place {
            let input = TrotterInput {
                sequences: &sequences,
                options: &options,
                mass: &mass,
                nsttcouple: nst,
                dt,
                full_step: e_i == 10,
                ensemble_temperature: t,
                has_volume: true,
                ekin: &ekin,
                vir: &vir,
                box_: &b,
                tc_groups: &index,
            };
            let before = state.clone();
            trotter_update(&input, step, place, &mut ours, &mut state, &mut v).unwrap();
            operations += usize::from(state != before);
        }
        let what = format!("case {case} {integrator:?} {tcoupl:?} {options:?} {place:?} {nh}");
        assert_eq!(bits64(&state.xi), bits64(&reference.xi), "{what}");
        assert_eq!(bits64(&state.vxi), bits64(&reference.vxi), "{what}");
        assert_eq!(bits64(&state.barostat_xi), bits64(&reference.pxi), "{what}");
        assert_eq!(bits64(&state.barostat_vxi), bits64(&reference.pvxi), "{what}");
        assert_eq!(bits(&[state.veta, state.vol0]), bits(&reference.veta_vol0), "{what}");
        assert_eq!(bits(v.as_flattened()), bits(reference.v.as_flattened()), "{what}");
        for (g, r) in ours.iter().zip(&reference.nhc) {
            assert_eq!(
                bits64(&[g.ekinscalef_nhc, g.ekinscaleh_nhc, g.vscale_nhc]),
                bits64(r),
                "{what}"
            );
        }
        mass.qinv.resize(n * nh, 0.0);
        mass.qpinv.resize(np * nh, 0.0);
        let masses = [&mass.qinv[..], &mass.qpinv, &[mass.winv]].concat();
        assert_eq!(bits64(&masses), bits64(&reference.masses), "{what}");

        let coupled = CoupledState {
            box_: &b,
            boxv: &boxv,
            therm_integral: &therm,
            baros_integral: baros,
            nose_hoover: &state,
        };
        let ours = npt_energy(&options, tcoupl, &ours, trotter, t, &coupled, &mass).unwrap();
        if energy.is_nan() {
            assert!(ours.is_nan(), "{what}: {ours}");
        } else {
            assert_eq!(ours.to_bits(), energy.to_bits(), "{what}: {ours} {energy}");
        }
    }
    println!("{operations} updates of extended variables");
    assert!(operations > 1500);
}
