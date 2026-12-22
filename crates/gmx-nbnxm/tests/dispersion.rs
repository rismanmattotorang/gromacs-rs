// SPDX-License-Identifier: LGPL-2.1-or-later
//! The dispersion correction without the oracle: against the integral it stands for, energy
//! against pressure, and refused input.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use gmx_core::units::PRESFAC;
use gmx_nbnxm::constants::{
    CoulombType, InteractionConstants, LjPmeCombination, Modifier, NonbondedSettings, VdwConstants,
    VdwType,
};
use gmx_nbnxm::dispersion::{DispersionCorrection, DispersionCorrectionType, DispersionSettings};
use gmx_testkit::boxes;
use gmx_topology::atoms::Atom;
use gmx_topology::mtop::ListOfLists;
use gmx_topology::{Atoms, IParams, Mtop};

const C6: f64 = 6.2e-3;
const C12: f64 = 9.7e-6;
const N: i32 = 2000;

/// Two atoms per molecule that exclude each other; only the first interacts.
fn system() -> Mtop {
    let lj = |c6: f64, c12: f64| IParams::Lj { c6: c6 as f32, c12: c12 as f32 };
    let mut m = Mtop::default();
    m.ffparams.atnr = 2;
    m.ffparams.reppow = 12.0;
    m.ffparams.iparams = vec![lj(C6, C12), lj(0.0, 0.0), lj(0.0, 0.0), lj(0.0, 0.0)];
    let atom = |type_: u16| Atom { type_, type_b: 0, ..Atom::default() };
    m.moltype = vec![gmx_topology::mtop::MolType {
        atoms: Atoms { atom: vec![atom(0), atom(1)], ..Atoms::default() },
        excls: ListOfLists::new(vec![0, 2, 4], vec![0, 1, 0, 1]).unwrap(),
        ..Default::default()
    }];
    m.molblock = vec![gmx_topology::mtop::MolBlock { type_: 0, nmol: N / 2, ..Default::default() }];
    m.natoms = N;
    m
}

fn vdw(vdw_type: VdwType, vdw_modifier: Modifier, rvdw: f32, rvdw_switch: f32) -> VdwConstants {
    InteractionConstants::new(&NonbondedSettings {
        coulomb_type: CoulombType::Cut,
        coulomb_modifier: Modifier::None,
        rcoulomb: 1.0,
        epsilon_r: 1.0,
        epsilon_rf: 0.0,
        ewald_rtol: 1e-5,
        vdw_type,
        vdw_modifier,
        rvdw,
        rvdw_switch,
        ewald_rtol_lj: 1e-3,
    })
    .unwrap()
    .vdw
}

fn settings(kind: DispersionCorrectionType) -> DispersionSettings {
    DispersionSettings {
        kind,
        pme_rule: LjPmeCombination::Geometric,
        perturbed: false,
        test_particle: false,
    }
}

/// Factor of the potential and what it is shifted by, from the definition of the modifier.
fn modified(m: Modifier, p: f64, r: f64, r1: f64, rc: f64) -> f64 {
    let plain = r.powf(-p);
    if r >= rc {
        return 0.0;
    }
    match m {
        Modifier::None | Modifier::ExactCutoff => plain,
        Modifier::PotentialShift => plain - rc.powf(-p),
        Modifier::PotentialSwitch if r <= r1 => plain,
        Modifier::PotentialSwitch => {
            let t = (r - r1) / (rc - r1);
            plain * (1.0 - 10.0 * t.powi(3) + 15.0 * t.powi(4) - 6.0 * t.powi(5))
        }
        Modifier::ForceSwitch => {
            // Potential of the force p r^-(p+1) + a s^2 + b s^3, zero at the cut-off.
            let d = rc - r1;
            let a = -p * ((p + 4.0) * rc - (p + 1.0) * r1) / (rc.powf(p + 2.0) * d * d);
            let b = p * ((p + 3.0) * rc - (p + 1.0) * r1) / (rc.powf(p + 2.0) * d.powi(3));
            let c = rc.powf(-p) - a / 3.0 * d.powi(3) - b / 4.0 * d.powi(4);
            let s = (r - r1).max(0.0);
            plain - a / 3.0 * s.powi(3) - b / 4.0 * s.powi(4) - c
        }
    }
}

#[test]
fn energy_is_the_missing_integral() {
    let b = boxes::rectangular(3.0, 3.5, 4.0);
    let volume = 42.0;
    // Pairs that are not excluded, and the average over them.
    let n = f64::from(N);
    let pairs = n * (n - 1.0) / 2.0 - n / 2.0;
    let first = n / 2.0;
    let share = first * (first - 1.0) / 2.0 / pairs;
    for m in [
        Modifier::None,
        Modifier::PotentialShift,
        Modifier::PotentialSwitch,
        Modifier::ForceSwitch,
        Modifier::ExactCutoff,
    ] {
        let (r1, rc) = (0.8, 1.1);
        let c = vdw(VdwType::Cut, m, rc as f32, r1 as f32);
        let kind = DispersionCorrectionType::AllEnergyPressure;
        let correction = DispersionCorrection::new(&system(), &settings(kind), &c).unwrap();
        let [c6, c12] = correction.averages()[0].map(f64::from);
        assert!((c6 / (share * C6) - 1.0).abs() < 1e-6 && (c12 / (share * C12) - 1.0).abs() < 1e-6);
        // 4 pi r^2 times plain minus modified potential; the difference is constant for
        // small distances. Beyond 60 nm nothing is left.
        let missing = |p: f64| {
            let steps = 600_000;
            let h = 60.0 / f64::from(steps);
            // Up to 0.1 nm the difference is a constant and rounding would swamp it.
            let constant = 0.1_f64.powf(-p) - modified(m, p, 0.1, r1, rc);
            (0..steps)
                .map(|i| {
                    let r = (f64::from(i) + 0.5) * h;
                    let d = if r < 0.1 { constant } else { r.powf(-p) - modified(m, p, r, r1, rc) };
                    4.0 * PI * r * r * d * h
                })
                .sum::<f64>()
        };
        // Not the interaction of an atom with itself, which the integral counts.
        let own = |p: f64| 0.3_f64.powf(-p) - modified(m, p, 0.3, r1, rc);
        let half = n / 2.0;
        let want = half * (n / volume * (-c6 * missing(6.0) + c12 * missing(12.0)))
            - half * (-c6 * own(6.0) + c12 * own(12.0));
        let got = correction.calculate(&b, 0.0).unwrap();
        let off = (f64::from(got.energy) / want - 1.0).abs();
        println!("{m:?}: {} {want}", got.energy);
        assert!(off < 2e-3, "{m:?}: {} {want}", got.energy);
        // Without shifts the pressure follows from the energy.
        if matches!(m, Modifier::None | Modifier::ExactCutoff) {
            let six = settings(DispersionCorrectionType::EnergyPressure);
            let only = DispersionCorrection::new(&system(), &six, &c).unwrap();
            let got = only.calculate(&b, 0.0).unwrap();
            // It counts the force beyond the cut-off, not the step at it: r F = 6 V for
            // r^-6, so P = 2 E / V where -dE/dV would give half of that.
            let pressure = 2.0 * f64::from(got.energy) / volume * PRESFAC;
            assert!((f64::from(got.pressure) / pressure - 1.0).abs() < 1e-5);
            assert!((f64::from(got.virial) / -f64::from(got.energy) - 1.0).abs() < 1e-5);
        }
    }
}

#[test]
fn kinds_and_states() {
    let b = boxes::rectangular(3.0, 3.5, 4.0);
    let c = vdw(VdwType::Cut, Modifier::PotentialShift, 1.0, 0.0);
    let run = |s: DispersionSettings, lambda: f32| {
        DispersionCorrection::new(&system(), &s, &c).unwrap().calculate(&b, lambda).unwrap()
    };
    use DispersionCorrectionType as K;
    assert_eq!(run(settings(K::No), 0.0), Default::default());
    let (some, all) = (run(settings(K::EnergyPressure), 0.0), run(settings(K::AllEnergy), 0.0));
    assert!(some.pressure < 0.0 && some.energy < 0.0 && all.pressure == 0.0 && all.virial == 0.0);
    assert_eq!(run(settings(K::Energy), 0.0).energy, some.energy);
    assert!(all.energy > some.energy);
    // State B has twice as many atoms that interact.
    let s = DispersionSettings { perturbed: true, ..settings(K::Energy) };
    let (a, half, z) = (run(s, 0.0), run(s, 0.5), run(s, 1.0));
    assert_eq!(a.energy, some.energy);
    assert!((z.energy / a.energy - 4.0).abs() < 0.01);
    assert!((half.dvdl - (z.energy - a.energy)).abs() < 1e-4 * z.energy.abs());
    // One molecule in the field of the others.
    let s = DispersionSettings { test_particle: true, ..settings(K::Energy) };
    assert!(
        (f64::from(run(s, 0.0).energy) / (4.0 * f64::from(some.energy) / f64::from(N)) - 1.0).abs()
            < 0.01
    );
}

#[test]
fn new_parameters_replace_the_old_ones() {
    let kind = settings(DispersionCorrectionType::EnergyPressure);
    let short = vdw(VdwType::Cut, Modifier::PotentialShift, 0.9, 0.0);
    let long = vdw(VdwType::Cut, Modifier::ForceSwitch, 1.3, 1.0);
    let b = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
    let mut c = DispersionCorrection::new(&system(), &kind, &short).unwrap();
    let old = c.calculate(&b, 0.0).unwrap();
    c.set_parameters(&long, 12.0).unwrap();
    let new = DispersionCorrection::new(&system(), &kind, &long).unwrap();
    assert_eq!(c.calculate(&b, 0.0).unwrap(), new.calculate(&b, 0.0).unwrap());
    assert_ne!(c.calculate(&b, 0.0).unwrap(), old);
}

#[test]
fn bad_input_is_refused() {
    let kind = settings(DispersionCorrectionType::Energy);
    let new = |m: &Mtop, c: &VdwConstants| DispersionCorrection::new(m, &kind, c).is_err();
    let good = vdw(VdwType::Cut, Modifier::None, 1.0, 0.0);
    assert!(!new(&system(), &good));
    for (r1, rc) in [(0.0, 1.0), (1.0, 1.0), (0.001, 0.01), (f32::NAN, 1.0)] {
        let c = VdwConstants {
            modifier: Modifier::ForceSwitch,
            cutoff: rc,
            switch_distance: r1,
            ..good
        };
        assert!(new(&system(), &c), "{r1} {rc}");
    }
    for cutoff in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(new(&system(), &VdwConstants { cutoff, ..good }), "{cutoff}");
    }
    let c = VdwConstants { type_: VdwType::Pme, modifier: Modifier::PotentialSwitch, ..good };
    assert!(new(&system(), &c));
    let mut m = system();
    m.moltype[0].atoms.atom[1].type_ = 2;
    assert!(new(&m, &good));
    let mut m = system();
    m.molblock[0].type_ = 1;
    assert!(new(&m, &good));
    let mut m = system();
    m.moltype[0].excls = ListOfLists::new(vec![0, 1, 1], vec![2]).unwrap();
    assert!(new(&m, &good));
    let mut m = system();
    m.molblock[0].nmol = 1;
    let s = DispersionSettings { test_particle: true, ..kind };
    assert!(DispersionCorrection::new(&m, &s, &good).is_err());
    let c = DispersionCorrection::new(&system(), &kind, &good).unwrap();
    assert!(c.calculate(&[[0.0; 3]; 3], 0.0).is_err());
    assert!(DispersionCorrectionType::from_i32(5).is_err());
}
