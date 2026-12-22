// SPDX-License-Identifier: LGPL-2.1-or-later
//! Tests of the constraints of a whole system, on two bonds of a chain and one water.
#![allow(clippy::unwrap_used, clippy::panic, clippy::float_cmp)]

use gmx_constraints::all::{
    ConstraintAlgorithm, ConstraintSettings, ConstraintStep, ConstraintVariable, Constraints,
};
use gmx_core::RVec;
use gmx_core::pbc::PbcType;
use gmx_testkit::Gen;
use gmx_topology::{
    Atom, FfParams, IParams, InteractionFunction as F, ListOfLists, LocalTopology, MolBlock,
    MolType, Mtop,
};

const BOX: [RVec; 3] = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
const STEP: ConstraintStep =
    ConstraintStep { compute_rmsd: true, delta_step: 1, step_scaling: 1.0, lambda: 0.0 };
const MASSES: [f32; 6] = [12.0, 1.0, 14.0, 16.0, 1.0, 1.0];
/// Constrained pairs and their lengths.
const PAIRS: [(usize, usize, f32); 5] =
    [(0, 1, 0.11), (0, 2, 0.15), (3, 4, 0.1), (3, 5, 0.1), (4, 5, 0.163_3)];

fn settings(algorithm: ConstraintAlgorithm) -> ConstraintSettings {
    ConstraintSettings {
        algorithm,
        dynamics: true,
        velocity_verlet: false,
        state_velocity: true,
        average_kinetic: false,
        mttk: false,
        delta_t: 0.002,
        pbc_type: PbcType::Xyz,
        lincs_iter: 4,
        lincs_order: 8,
        lincs_warn_angle: 30.0,
        shake_tol: 4e-6,
        shake_sor: false,
        flexible_step_size: 0.0,
        fep: false,
        delta_lambda: 0.0,
        freeze: Vec::new(),
        max_warn: 0,
        with_others: false,
    }
}

/// Atoms 0 to 2 are a molecule with two constraints, 3 to 5 a water.
fn system() -> Mtop {
    let molecule = |masses: &[f32]| {
        let excls = ListOfLists::new(vec![0; masses.len() + 1], Vec::new()).unwrap();
        let mut molt = MolType { excls, ..MolType::default() };
        molt.atoms.atom = masses.iter().map(|&m| Atom { m, m_b: m, ..Atom::default() }).collect();
        molt
    };
    let (mut chain, mut water) = (molecule(&MASSES[..3]), molecule(&MASSES[3..]));
    chain.ilist[F::Constraints].iatoms = vec![1, 0, 2, 0, 0, 1];
    water.ilist[F::Settle].iatoms = vec![2, 0, 1, 2];
    let block = |type_| MolBlock { type_, nmol: 1, ..MolBlock::default() };
    Mtop {
        ffparams: FfParams {
            iparams: vec![
                IParams::Constraint { d_a: 0.11, d_b: 0.11 },
                IParams::Constraint { d_a: 0.15, d_b: 0.15 },
                IParams::Settle { doh: 0.1, dhh: 0.163_3 },
            ],
            functype: vec![F::Constraints, F::Constraints, F::Settle],
            ..FfParams::default()
        },
        moltype: vec![chain, water],
        molblock: vec![block(0), block(1)],
        natoms: 6,
        ..Mtop::default()
    }
}

fn start() -> Vec<RVec> {
    let half = 0.163_3_f32 / 2.0;
    let h = (0.01 - half * half).sqrt();
    vec![
        [2.95, 1.0, 1.0],
        [2.95, 1.11, 1.0],
        [3.1, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0 + half, 1.0 + h, 1.0],
        [1.0 - half, 1.0 + h, 1.0],
    ]
}

fn ready(mtop: &Mtop, settings: ConstraintSettings, groups: &[u16]) -> Constraints {
    let mut c = Constraints::new(mtop, settings).unwrap().unwrap();
    let top = LocalTopology::generate(mtop, false).unwrap();
    c.set_atoms(mtop, &top, &MASSES, &MASSES.map(|m| 1.0 / m), 0.0, groups).unwrap();
    c
}

fn moved(g: &mut Gen, x: &[RVec], by: f32) -> Vec<RVec> {
    x.iter().map(|x| x.map(|x| x + g.f32(-by, by))).collect()
}

fn difference(a: RVec, b: RVec) -> [f64; 3] {
    std::array::from_fn(|d| f64::from(a[d]) - f64::from(b[d]))
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(&b).map(|(a, b)| a * b).sum()
}

#[test]
fn a_step_restores_lengths_and_keeps_momentum() {
    let (mtop, x) = (system(), start());
    let mut g = Gen::new(1);
    for algorithm in [ConstraintAlgorithm::Lincs, ConstraintAlgorithm::Shake] {
        let mut c = ready(&mtop, settings(algorithm), &[]);
        assert_eq!((c.num_constraints(), c.num_flexible()), (2, 0));
        for _ in 0..50 {
            let free = moved(&mut g, &x, 0.005);
            let (mut prime, mut v) = (free.clone(), vec![[0.0; 3]; 6]);
            let mut virial = [[1.0; 3]; 3];
            let (v_out, w) = (Some(&mut v[..]), Some(&mut virial));
            let r = c
                .apply_to_positions(&mtop, STEP, &BOX, &x, &mut prime, v_out, None, w, None)
                .unwrap();
            assert!(r.ok, "{r:?}");
            for (i, j, length) in PAIRS {
                let d = difference(prime[i], prime[j]);
                assert!((dot(d, d).sqrt() - f64::from(length)).abs() < 2e-6, "{i} {j}");
            }
            // The velocities get what the positions got, and the virial is that of the
            // forces that do this: -1/2 Σ x m Δx/Δt².
            let mut expected = [[0.0_f64; 3]; 3];
            let mut momentum = [0.0_f64; 3];
            for i in 0..6 {
                let dx = difference(prime[i], free[i]);
                for a in 0..3 {
                    assert!((f64::from(v[i][a]) - dx[a] / 0.002).abs() < 1e-3);
                    momentum[a] += f64::from(MASSES[i]) * dx[a];
                    for b in 0..3 {
                        expected[a][b] -=
                            0.5 * f64::from(x[i][a]) * f64::from(MASSES[i]) * dx[b] / 4e-6;
                    }
                }
            }
            assert!(momentum.iter().all(|p| p.abs() < 1e-5), "{momentum:?}");
            for a in 0..3 {
                for b in 0..3 {
                    let got = f64::from(virial[a][b]);
                    assert!((got - expected[a][b]).abs() < 5.0, "{got} {}", expected[a][b]);
                }
            }
        }
    }
}

#[test]
fn velocities_lose_the_part_along_the_constraints() {
    let (mtop, x) = (system(), start());
    let mut g = Gen::new(2);
    for algorithm in [ConstraintAlgorithm::Lincs, ConstraintAlgorithm::Shake] {
        let mut c = ready(&mtop, settings(algorithm), &[]);
        let mut v = moved(&mut g, &[[0.0; 3]; 6], 1.0);
        let variable = ConstraintVariable::Velocities;
        c.apply_to_derivative(&mtop, variable, STEP, &BOX, &x, &mut v, None, None).unwrap();
        for (i, j, _) in PAIRS {
            let along = dot(difference(x[i], x[j]), difference(v[i], v[j]));
            assert!(along.abs() < 1e-5, "{i} {j}: {along}");
        }
    }
}

#[test]
fn frozen_dimensions_have_no_velocity() {
    let (mtop, x) = (system(), start());
    let frozen = [false, true, false];
    let set = ConstraintSettings {
        freeze: vec![[false; 3], frozen],
        ..settings(ConstraintAlgorithm::Lincs)
    };
    let mut c = ready(&mtop, set, &[0, 0, 1, 0, 1, 0]);
    let zero = |v: &[RVec]| v.iter().map(|v| v[1] == 0.0).collect::<Vec<_>>();
    let expected = [false, false, true, false, true, false];
    let mut v = vec![[1.0, 2.0, 3.0]; 6];
    let (mut prime, v_out) = (x.clone(), Some(&mut v[..]));
    c.apply_to_positions(&mtop, STEP, &BOX, &x, &mut prime, v_out, None, None, None).unwrap();
    assert_eq!(zero(&v), expected);
    let mut v = vec![[1.0, 2.0, 3.0]; 6];
    let mut derivative = v.clone();
    for (variable, v) in [
        (ConstraintVariable::Velocities, &mut v),
        (ConstraintVariable::Derivative, &mut derivative),
    ] {
        c.apply_to_derivative(&mtop, variable, STEP, &BOX, &x, v, None, None).unwrap();
    }
    assert_eq!(zero(&v), expected);
    assert_eq!(zero(&derivative), [false; 6]);
}

/// Whatever the integrator, a run starts from the right lengths, and the velocities agree
/// with them.
#[test]
fn a_run_starts_with_constrained_positions_and_velocities() {
    let mtop = system();
    let mut g = Gen::new(3);
    for (velocity_verlet, average_kinetic) in [(false, false), (true, false), (true, true)] {
        let set = ConstraintSettings {
            velocity_verlet,
            average_kinetic,
            ..settings(ConstraintAlgorithm::Lincs)
        };
        let mut c = ready(&mtop, set, &[]);
        let mut x = moved(&mut g, &start(), 0.002);
        let mut v = moved(&mut g, &[[0.0; 3]; 6], 0.5);
        let reports = c.constrain_start(&mtop, &BOX, &mut x, &mut v, 0.0, None).unwrap();
        assert_eq!(reports.len(), if average_kinetic { 3 } else { 2 });
        assert!(reports.iter().all(|r| r.ok));
        for (i, j, length) in PAIRS {
            let d = difference(x[i], x[j]);
            assert!((dot(d, d).sqrt() - f64::from(length)).abs() < 2e-6);
            let dv = difference(v[i], v[j]);
            if !velocity_verlet || average_kinetic {
                // The positions a step earlier have the right lengths as well.
                let before: [f64; 3] = std::array::from_fn(|a| d[a] - 0.002 * dv[a]);
                assert!((dot(before, before).sqrt() - f64::from(length)).abs() < 2e-6);
            } else {
                assert!(dot(d, dv).abs() < 1e-5);
            }
        }
    }
    // Velocities that are no part of the state stay as they are.
    let set = ConstraintSettings { state_velocity: false, ..settings(ConstraintAlgorithm::Lincs) };
    let mut v = [[1.0, 2.0, 3.0]; 6];
    let mut c = ready(&mtop, set, &[]);
    assert_eq!(c.constrain_start(&mtop, &BOX, &mut start(), &mut v, 0.0, None).unwrap().len(), 1);
    assert_eq!(v, [[1.0, 2.0, 3.0]; 6]);
}

/// A start far from the constraints is reported, not refused, whatever number of warnings
/// a run may have.
#[test]
fn a_bad_start_is_reported() {
    let mtop = system();
    let mut c = ready(&mtop, settings(ConstraintAlgorithm::Lincs), &[]);
    let mut g = Gen::new(4);
    let mut warned = 0;
    for _ in 0..200 {
        let mut x = moved(&mut g, &start(), 0.15);
        x[3..].copy_from_slice(&start()[3..]);
        let reports =
            c.constrain_start(&mtop, &BOX, &mut x, &mut [[0.0; 3]; 6], 0.0, None).unwrap();
        let first = reports[0].lincs.as_ref().unwrap();
        assert!(first.warnings.is_empty());
        warned += usize::from(first.warn && !reports[0].ok);
    }
    assert!(warned > 0);
}

#[test]
fn what_upstream_refuses_is_an_error() {
    use ConstraintAlgorithm::{Lincs, Shake};
    let mtop = system();
    let new = |mtop: &Mtop, s| Constraints::new(mtop, s);
    assert!(new(&Mtop::default(), settings(Lincs)).unwrap().is_none());
    assert!(new(&mtop, ConstraintSettings { mttk: true, ..settings(Lincs) }).is_err());

    let mut flexible = mtop.clone();
    flexible.ffparams.iparams[0] = IParams::Constraint { d_a: 0.0, d_b: 0.0 };
    let step = |a, flexible_step_size| ConstraintSettings { flexible_step_size, ..settings(a) };
    assert!(new(&flexible, step(Shake, 0.1)).is_err());
    assert!(new(&flexible, step(Shake, 0.0)).is_ok());
    assert_eq!(new(&flexible, step(Lincs, 0.1)).unwrap().unwrap().num_flexible(), 1);

    let mut perturbed = mtop.clone();
    perturbed.moltype[1].atoms.atom[0].m_b = 2.0;
    assert!(new(&perturbed, settings(Lincs)).is_err());
    // Masses may change where SETTLE is not used.
    let mut perturbed = mtop;
    perturbed.moltype[0].atoms.atom[2].m_b = 2.0;
    assert!(new(&perturbed, settings(Lincs)).is_ok());
}

#[test]
fn wrong_input_is_refused() {
    use ConstraintAlgorithm::{Lincs, Shake};
    use ConstraintVariable as V;
    let (mtop, x) = (system(), start());
    let top = LocalTopology::generate(&mtop, false).unwrap();
    let inverse = MASSES.map(|m| 1.0 / m);

    let mut c = Constraints::new(&mtop, settings(Lincs)).unwrap().unwrap();
    let mut out = x.clone();
    assert!(c.apply_to_positions(&mtop, STEP, &BOX, &x, &mut out, None, None, None, None).is_err());
    assert!(c.set_atoms(&mtop, &top, &MASSES[1..], &inverse, 0.0, &[]).is_err());
    assert!(c.set_atoms(&mtop, &top, &MASSES, &inverse, 0.0, &[0; 5]).is_err());
    assert!(c.set_atoms(&mtop, &top, &MASSES, &inverse, 0.0, &[0; 6]).is_err());

    let half = ConstraintStep { step_scaling: 0.5, ..STEP };
    for algorithm in [Lincs, Shake] {
        let mut c = ready(&mtop, settings(algorithm), &[]);
        let mut w = [[0.0; 3]; 3];
        let mut positions = |step, x: &[RVec], out: &mut [RVec], v, virial: bool| {
            let mut w = [[0.0; 3]; 3];
            let w = virial.then_some(&mut w);
            c.apply_to_positions(&mtop, step, &BOX, x, out, v, None, w, None).is_ok()
        };
        assert!(positions(STEP, &x, &mut out, None, true));
        assert!(!positions(half, &x, &mut out, None, true));
        assert!(positions(half, &x, &mut out, None, false));
        assert!(!positions(STEP, &x[1..], &mut out, None, false));
        assert!(!positions(STEP, &x, &mut out[1..], None, false));
        assert!(!positions(STEP, &x, &mut out, Some(&mut [[0.0; 3]; 5]), false));
        for (variable, step, virial, expected) in [
            (V::Positions, STEP, false, false),
            (V::Velocities, STEP, true, true),
            (V::Velocities, half, true, false),
            (V::Force, STEP, true, algorithm == Lincs),
            (V::Derivative, STEP, false, algorithm == Lincs),
            (V::Derivative, STEP, true, false),
            (V::DerivativeFlexibleOnly, STEP, true, false),
        ] {
            let mut v = vec![[0.1, 0.2, 0.3]; 6];
            let w = virial.then_some(&mut w);
            let r = c.apply_to_derivative(&mtop, variable, step, &BOX, &x, &mut v, None, w);
            assert_eq!(r.is_ok(), expected, "{algorithm:?} {variable:?}");
        }
    }
}

/// Failures are reported; SETTLE ends the run when there are too many.
#[test]
fn failures_are_reported() {
    let (mtop, x) = (system(), start());
    let mut far = x.clone();
    far[4] = [1.0, 1.0, 1.4];
    for (max_warn, calls) in [(0, 0), (2, 2)] {
        let set = ConstraintSettings { max_warn, ..settings(ConstraintAlgorithm::Shake) };
        let mut c = ready(&mtop, set, &[]);
        for call in 0..=calls {
            let mut out = far.clone();
            let r = c.apply_to_positions(&mtop, STEP, &BOX, &x, &mut out, None, None, None, None);
            if call < calls {
                let r = r.unwrap();
                assert!(!r.ok && r.settle_failed && !r.shake_failed);
            } else {
                assert!(r.is_err());
            }
        }
    }
    let mut c = ready(&mtop, settings(ConstraintAlgorithm::Shake), &[]);
    let mut out = x.clone();
    out[1] = [2.95, 0.5, 1.7];
    let r = c.apply_to_positions(&mtop, STEP, &BOX, &x, &mut out, None, None, None, None).unwrap();
    assert!(!r.ok && r.shake_failed && !r.settle_failed);

    // SHAKE cannot get velocities like these below the tolerance, and gives up (F-75).
    let mut g = Gen::new(5);
    let failures = (0..100).filter(|_| {
        let turned = moved(&mut g, &x, 0.05);
        let mut v = moved(&mut g, &[[0.0; 3]; 6], 1e20);
        let variable = ConstraintVariable::Velocities;
        let r = c.apply_to_derivative(&mtop, variable, STEP, &BOX, &turned, &mut v, None, None);
        let r = r.unwrap();
        assert_eq!(r.ok, !r.shake_failed);
        r.shake_failed
    });
    assert!(failures.count() > 0);
    // Upstream does not come back from distances like this one.
    let mut out = x.clone();
    out[1] = [1e30, 0.0, 0.0];
    let r = c.apply_to_positions(&mtop, STEP, &BOX, &x, &mut out, None, None, None, None).unwrap();
    assert!(!r.ok && r.shake_failed);
}
