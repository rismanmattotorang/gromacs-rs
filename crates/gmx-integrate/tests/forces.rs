// SPDX-License-Identifier: LGPL-2.1-or-later
//! Tests of the forces of a step on whole systems. The comparison with GROMACS is in
//! `crates/gmx-oracle/tests/whole_systems.rs`.
#![allow(clippy::unwrap_used, clippy::panic, clippy::float_cmp)]

use gmx_core::{GmxError, Matrix3, RVec};
use gmx_integrate::energy::data::EnergyData;
use gmx_integrate::forces::{ForceCalculator, ForceStep, StepForces, check_potential_energy};
use gmx_io::kvt::{KvtObject, KvtValue};
use gmx_io::tpr::{self, InputRec};
use gmx_testkit::refdata;
use gmx_topology::{InteractionFunction as F, Mtop};

const ALL: ForceStep = ForceStep { search: true, virial: true, energy: true };

struct System {
    ir: InputRec,
    mtop: Mtop,
    b: Matrix3,
    x: Vec<RVec>,
}

fn system(name: &str) -> System {
    let tpr = tpr::read_file(refdata::path(&format!("mdrun/{name}.tpr"))).unwrap();
    System {
        ir: tpr.ir.unwrap(),
        mtop: tpr.mtop.unwrap(),
        b: tpr.state.box_,
        x: tpr.state.x.unwrap(),
    }
}

/// Potential energy and the rest, at time `t`.
fn first_step(s: &System, t: f64) -> (f64, StepForces) {
    let mut c = ForceCalculator::new(&s.ir, &s.mtop).unwrap();
    let (mut e, mut out) = (EnergyData::new(c.num_energy_groups(), 0), StepForces::default());
    c.calculate(ALL, t, &s.b, &mut s.x.clone(), &mut e, &mut out).unwrap();
    let sum = |i: usize| f64::from(e.term[i]);
    ((0..F::PotentialEnergy.index()).map(sum).sum(), out)
}

/// When positions and box grow by a factor, the energy changes by twice the trace of the
/// virial.
#[test]
fn the_virial_is_the_response_to_scaling() {
    for name in ["spc216-pme", "spc216-ljpme", "spc216-ewald"] {
        let s = system(name);
        let virial = first_step(&s, 0.0).1.virial;
        let trace: f64 = (0..3).map(|d| f64::from(virial[d][d])).sum();
        let h = 2e-4_f32;
        let energy = |factor: f32| {
            let mut s = system(name);
            s.x.iter_mut().flatten().for_each(|x| *x *= factor);
            s.b.iter_mut().flatten().for_each(|x| *x *= factor);
            first_step(&s, 0.0).0
        };
        let slope = (energy(1.0 + h) - energy(1.0 - h)) / (2.0 * f64::from(h));
        assert!((slope - 2.0 * trace).abs() < 5e-3 * slope.abs() + 20.0, "{name}: {slope} {trace}");
    }
}

#[test]
fn an_applied_field_pulls_at_the_charges() {
    let mut s = system("alanine-field");
    let with = first_step(&s, 0.5).1.f;
    s.ir.params.properties.clear();
    let without = first_step(&s, 0.5).1.f;
    // 2 V/nm along x; along z a pulse, 2σ after its centre at 0.1 ps.
    let z = 1.5 * (3.0_f64 * 0.4).cos() * (-0.5 * 2.0_f64 * 2.0).exp();
    // An atom of the last water, no virtual site is built from it.
    let i = s.x.len() - 1;
    let q = f64::from(s.mtop.atoms().last().unwrap().atom.q);
    for (d, field) in [2.0, 0.0, z].into_iter().enumerate() {
        let change = f64::from(with[i][d]) - f64::from(without[i][d]);
        assert!((change - q * 96.485_332 * field).abs() < 2e-3, "{d}: {change}");
    }
}

#[test]
fn a_search_must_come_first_and_arrays_must_fit() {
    let s = system("spc216-rf");
    let mut c = ForceCalculator::new(&s.ir, &s.mtop).unwrap();
    let (mut e, mut out) = (EnergyData::new(1, 0), StepForces::default());
    let later = ForceStep { search: false, ..ALL };
    let mut x = s.x.clone();
    let r = c.calculate(later, 0.0, &s.b, &mut x, &mut e, &mut out);
    assert!(matches!(r, Err(GmxError::InconsistentInput(_))));
    // The search puts the atoms into the box.
    x[5][0] += 2.0 * s.b[0][0];
    c.calculate(ALL, 0.0, &s.b, &mut x, &mut e, &mut out).unwrap();
    assert!((x[5][0] - s.x[5][0]).abs() < 1e-5);
    c.calculate(later, 0.0, &s.b, &mut x, &mut e, &mut out).unwrap();
    let mut two = EnergyData::new(2, 0);
    assert!(c.calculate(later, 0.0, &s.b, &mut x, &mut two, &mut out).is_err());
    assert!(c.calculate(later, 0.0, &s.b, &mut x[1..], &mut e, &mut out).is_err());
    // Another radius needs another search.
    c.set_list_radius(0.9);
    assert_eq!(c.list_radius(), 0.9);
    assert!(c.calculate(later, 0.0, &s.b, &mut x, &mut e, &mut out).is_err());
}

#[test]
fn what_is_not_ported_is_refused() {
    fn activate(ir: &mut InputRec, module: &str) {
        let active = KvtObject { properties: vec![("active".into(), KvtValue::Bool(true))] };
        let module = KvtObject { properties: vec![(module.into(), KvtValue::Object(active))] };
        ir.params.properties = vec![("applied-forces".into(), KvtValue::Object(module))];
    }
    let changes: [fn(&mut InputRec); 16] = [
        |ir| ir.efep = 1,
        |ir| ir.use_mts = true,
        |ir| ir.nwall = 1,
        |ir| ir.pull = true,
        |ir| ir.do_awh = true,
        |ir| ir.rot = true,
        |ir| ir.coulombtype = 5,
        |ir| ir.epsilon_surface = 80.0,
        |ir| ir.opts.egp_flags = vec![1],
        |ir| ir.implicit_solvent = true,
        |ir| ir.qmmm = true,
        |ir| ir.pbc_type = 3,
        |ir| activate(ir, "density-guided-simulation"),
        |ir| activate(ir, "qmmm-cp2k"),
        |ir| activate(ir, "colvars"),
        |ir| activate(ir, "nnpot"),
    ];
    for (i, change) in changes.into_iter().enumerate() {
        let mut s = system("spc216-pme");
        assert!(ForceCalculator::new(&s.ir, &s.mtop).is_ok());
        change(&mut s.ir);
        let r = ForceCalculator::new(&s.ir, &s.mtop);
        assert!(matches!(r, Err(GmxError::NotImplemented(_))), "change {i}: {r:?}");
    }
}

#[test]
fn a_potential_energy_out_of_bounds_ends_the_run() {
    let mut ir = system("spc216-rf").ir;
    // The reference temperature gives 0.5 * 100 * 300 K * k = 125 kJ/mol.
    (ir.opts.nrdf, ir.opts.ref_t, ir.opts.tau_t) = (vec![100.0], vec![300.0], vec![0.1]);
    let mut e = EnergyData::new(1, 0);
    let mut check = |potential: f32, initial: bool, ir: &InputRec| {
        e.term[F::PotentialEnergy.index()] = potential;
        check_potential_energy(0, initial, &e, ir).is_ok()
    };
    assert!(check(1.2e8, true, &ir) && !check(1.3e8, true, &ir));
    assert!(check(1.3e8, false, &ir) && check(-1.3e8, true, &ir));
    assert!(!check(f32::NAN, false, &ir) && !check(f32::INFINITY, false, &ir));
    // Without coupling there is no temperature to compare with.
    ir.opts.tau_t = vec![-1.0];
    assert!(check(1.3e8, true, &ir));
}
