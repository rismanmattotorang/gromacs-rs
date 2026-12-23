// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential test of the constraints of whole systems against `Constraints::apply`
//! and `do_constrain_first` of the pinned GROMACS, compiled without SIMD: positions,
//! velocities, virial, dH/dλ and deviations, bit for bit.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::panic, clippy::float_cmp)]

use gmx_constraints::all::{
    ConstraintAlgorithm, ConstraintSettings, ConstraintStep, ConstraintVariable, Constraints,
};
use gmx_core::RVec;
use gmx_core::pbc::PbcType;
use gmx_io::tpr::{self, Tpr};
use gmx_oracle::constraints::{ConstrCall, ConstrSettings, ConstrSystem, constraints};
use gmx_testkit::{Gen, refdata};
use gmx_topology::{IParams, InteractionFunction as F, LocalTopology};

const VARIABLES: [ConstraintVariable; 6] = [
    ConstraintVariable::Positions,
    ConstraintVariable::Velocities,
    ConstraintVariable::Derivative,
    ConstraintVariable::DerivativeFlexibleOnly,
    ConstraintVariable::Force,
    ConstraintVariable::ForceDisplacement,
];

fn moved(g: &mut Gen, x: &[RVec], by: f32) -> Vec<RVec> {
    x.iter().map(|x| x.map(|x| x + g.f32(-by, by))).collect()
}

fn settings(g: &mut Gen, tpr: &Tpr) -> ConstrSettings {
    let ir = tpr.ir.as_ref().unwrap();
    let algorithm = g.below(2) as i32;
    ConstrSettings {
        algorithm,
        no_warnings: algorithm.max(g.below(2) as i32),
        integrator: g.pick(&[0, 9, 3, 10, 11, 1]),
        pbc_type: ir.pbc_type,
        lincs_iter: g.int(1, 3) as i32,
        lincs_order: g.int(2, 6) as i32,
        shake_sor: g.below(2) as i32,
        fep: g.below(2) as i32,
        shake_tol: g.pick(&[1e-3, 1e-5]),
        warn_angle: 30.0,
        fc_stepsize: g.pick(&[0.0, 0.0, 0.1]),
        delta_t: g.pick(&[0.001, 0.002, 0.005]),
        delta_lambda: g.pick(&[0.0, 1e-3]),
    }
}

fn system(g: &mut Gen, tpr: &Tpr, s: &ConstrSettings) -> ConstrSystem {
    let fep = s.fep != 0;
    let mtop = tpr.mtop.as_ref().unwrap();
    let n = mtop.natoms as usize;
    let freeze: Vec<[bool; 3]> = match g.below(3) {
        0 => Vec::new(),
        groups => (0..groups).map(|_| [0; 3].map(|_| g.chance(0.4))).collect(),
    };
    let perturbed = |g: &mut Gen| if fep && g.chance(0.3) { g.f32(0.9, 1.1) } else { 1.0 };
    // Lengths of state B must not matter without free-energy perturbation.
    let mut length_b: Vec<f32> = (0..mtop.ffparams.iparams.len())
        .map(|_| if g.chance(0.2) { g.f32(0.9, 1.1) } else { 1.0 })
        .collect();
    if s.algorithm == 0 && g.chance(0.3) {
        length_b.iter_mut().filter(|_| g.chance(0.3)).for_each(|l| *l = 0.0);
    }
    ConstrSystem {
        freeze_group: (0..n).map(|_| g.below(freeze.len().max(1) as u64) as u16).collect(),
        freeze,
        length_b,
        mass_b: (0..n).map(|_| perturbed(g)).collect(),
        lambda: if fep { g.f32(0.0, 1.0) } else { 0.0 },
    }
}

fn calls(g: &mut Gen, s: &ConstrSettings, start: &[RVec], lambda: f32) -> Vec<ConstrCall> {
    let n = start.len();
    let dynamics = s.integrator != 1;
    (0..6)
        .map(|i| {
            // The first makes the lengths right; the derivatives of SHAKE are velocities.
            let what = match i {
                0 if dynamics => -1,
                _ if s.algorithm == 1 => g.pick(&[0, 0, 1]),
                // Forces as displacements, in an energy minimization only.
                _ if !dynamics => g.pick(&[0, 0, 1, 2, 3, 4, 5, 5, 5]),
                _ => g.pick(&[0, 0, 1, 2, 3, 4]),
            };
            let step = g.pick(&[1e-4, 1e-3, 4e-3]);
            let step_scaling = g.pick(&[1.0, 1.0, 0.5]);
            ConstrCall {
                what,
                compute_rmsd: g.chance(0.5),
                delta_step: g.pick(&[1, 1, 0, -1]),
                // The virial is that of a whole step.
                compute_virial: step_scaling == 1.0
                    && matches!(what, 0 | 1 | 4 | 5)
                    && g.chance(0.6),
                with_v: g.chance(0.6),
                step_scaling,
                lambda,
                x: start.to_vec(),
                prime: if what > 0 {
                    moved(g, &vec![[0.0; 3]; n], 1.0)
                } else {
                    moved(g, start, step)
                },
                v: moved(g, &vec![[0.0; 3]; n], 0.5),
                dhdl: g.f32(-1.0, 1.0),
                ..ConstrCall::default()
            }
        })
        .collect()
}

/// The same with the port.
fn ours(tpr: &Tpr, s: &ConstrSettings, system: &ConstrSystem, calls: &mut [ConstrCall]) -> bool {
    let mut mtop = tpr.mtop.clone().unwrap();
    for (p, f) in mtop.ffparams.iparams.iter_mut().zip(&system.length_b) {
        if let IParams::Constraint { d_a, d_b } = p {
            *d_b *= f;
            if *f == 0.0 {
                *d_a = 0.0;
            }
        }
    }
    for molt in mtop.moltype.iter_mut().filter(|m| m.ilist[F::Settle].iatoms.is_empty()) {
        molt.atoms.atom.iter_mut().zip(&system.mass_b).for_each(|(a, f)| a.m_b *= f);
    }
    let l = system.lambda;
    let masses: Vec<f32> = mtop.atoms().map(|a| (1.0 - l) * a.atom.m + l * a.atom.m_b).collect();
    let inverse: Vec<f32> = masses.iter().map(|&m| if m == 0.0 { 0.0 } else { 1.0 / m }).collect();
    let constraints = Constraints::new(
        &mtop,
        ConstraintSettings {
            algorithm: [ConstraintAlgorithm::Lincs, ConstraintAlgorithm::Shake]
                [s.algorithm as usize],
            dynamics: s.integrator != 1,
            velocity_verlet: matches!(s.integrator, 10 | 11),
            state_velocity: matches!(s.integrator, 0 | 9 | 10 | 11),
            average_kinetic: s.integrator == 11,
            mttk: false,
            delta_t: s.delta_t,
            pbc_type: [PbcType::Xyz, PbcType::No, PbcType::XY][s.pbc_type as usize],
            lincs_iter: s.lincs_iter as usize,
            lincs_order: s.lincs_order as usize,
            lincs_warn_angle: s.warn_angle,
            shake_tol: s.shake_tol,
            shake_sor: s.shake_sor != 0,
            flexible_step_size: s.fc_stepsize,
            fep: s.fep != 0,
            delta_lambda: s.delta_lambda,
            freeze: system.freeze.clone(),
            max_warn: if s.no_warnings != 0 { i32::MAX } else { 999 },
            with_others: false,
        },
    );
    let Some(mut constraints) = constraints.unwrap() else { return false };
    let top = LocalTopology::generate(&mtop, s.fep != 0).unwrap();
    let groups = if system.freeze.is_empty() { &[][..] } else { &system.freeze_group };
    constraints.set_atoms(&mtop, &top, &masses, &inverse, l, groups).unwrap();
    for c in calls {
        let step = ConstraintStep {
            compute_rmsd: c.compute_rmsd,
            delta_step: c.delta_step,
            step_scaling: c.step_scaling,
            lambda: c.lambda,
        };
        let b = &tpr.state.box_;
        let virial = c.compute_virial.then_some(&mut c.virial);
        let report = match c.what {
            -1 => {
                constraints.constrain_start(&mtop, b, &mut c.x, &mut c.v, c.lambda, None).unwrap();
                None
            }
            0 => {
                let v = c.with_v.then_some(&mut c.v[..]);
                let (x, dhdl) = (&c.x, Some(&mut c.dhdl));
                let r = constraints.apply_to_positions(
                    &mtop,
                    step,
                    b,
                    x,
                    &mut c.prime,
                    v,
                    dhdl,
                    virial,
                    None,
                );
                Some(r.unwrap())
            }
            what => {
                let (x, dhdl) = (&c.x, Some(&mut c.dhdl));
                let variable = VARIABLES[what as usize];
                let r = constraints.apply_to_derivative(
                    &mtop,
                    variable,
                    step,
                    b,
                    x,
                    &mut c.prime,
                    dhdl,
                    virial,
                );
                Some(r.unwrap())
            }
        };
        c.ok = report.is_none_or(|r| r.ok);
        c.rmsd = constraints.rmsd();
    }
    true
}

/// The bits, with one representation of NaN.
fn bits(v: impl IntoIterator<Item = f32>) -> Vec<u32> {
    v.into_iter().map(|v| if v.is_nan() { f32::NAN.to_bits() } else { v.to_bits() }).collect()
}

fn compare(name: &str, cases: usize, seed: u64) {
    let path = refdata::path(&format!("tpr/{name}.tpr"));
    let tpr = tpr::read_file(&path).unwrap();
    let mtop = tpr.mtop.as_ref().unwrap();
    let start = tpr.state.x.clone().unwrap();
    let mut g = Gen::new(seed);
    let (mut num_ok, mut diverged) = (0, 0);
    for case in 0..cases {
        let s = settings(&mut g, &tpr);
        let system = system(&mut g, &tpr, &s);
        let input = calls(&mut g, &s, &start, system.lambda);
        let (mut a, mut b) = (input.clone(), input);
        let ntypes = mtop.ffparams.iparams.len();
        let ours_has = ours(&tpr, &s, &system, &mut a);
        // Where SHAKE diverges, distances get so large that upstream's `pbc_dx` does not end.
        let far = |v: &[RVec], by: f32| v.iter().flatten().any(|v| v.is_nan() || v.abs() >= by);
        if s.algorithm == 1
            && a.iter().any(|c| far(&c.x, 1e3) || far(&c.prime, 1e3) || far(&c.v, 1e6))
        {
            diverged += 1;
            continue;
        }
        let has = constraints(&path, start.len(), ntypes, &s, &system, &mut b).unwrap();
        assert_eq!(ours_has, has, "{name}");
        if !has {
            continue;
        }
        for (i, (a, b)) in a.iter().zip(&b).enumerate() {
            let what = format!("{name}, case {case}, call {i} ({}), {s:?}", a.what);
            for (field, a, b) in [
                ("x", &a.x, &b.x),
                ("x'", &a.prime, &b.prime),
                ("v", &a.v, &b.v),
                ("virial", &a.virial.to_vec(), &b.virial.to_vec()),
            ] {
                let (a, b) = (bits(a.iter().flatten().copied()), bits(b.iter().flatten().copied()));
                let first = a.iter().zip(&b).position(|(a, b)| a != b);
                assert_eq!(first, None, "{field}, {what}");
            }
            let numbers = |c: &ConstrCall| (bits([c.dhdl, c.rmsd]), c.ok);
            assert_eq!(numbers(a), numbers(b), "dH/dλ, deviation or result, {what}");
            num_ok += usize::from(a.ok);
        }
    }
    assert!(name == "glycine-vacuo" || num_ok > 4 * cases, "{name}: only {num_ok} calls succeeded");
    assert!(10 * diverged < cases, "{name}: {diverged} of {cases} cases diverged");
}

#[test]
fn proteins_in_water() {
    for (i, name) in ["alanine-vsite", "alanine-posres", "orires"].iter().enumerate() {
        compare(name, 40, 0x636f_6e00 + i as u64);
    }
}

#[test]
fn small_molecules() {
    for (i, name) in ["alanine-vacuo", "glycine-vacuo", "nonanol-fep"].iter().enumerate() {
        compare(name, 200, 0x636f_6e10 + i as u64);
    }
}

#[test]
fn water() {
    for (i, name) in ["spc2-md", "spc216-pme-npt", "spc-methanol"].iter().enumerate() {
        compare(name, 60, 0x636f_6e20 + i as u64);
    }
}
