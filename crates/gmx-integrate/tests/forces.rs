// SPDX-License-Identifier: LGPL-2.1-or-later
//! Tests of the forces of a step on whole systems. The comparison with GROMACS is in
//! `crates/gmx-oracle/tests/whole_systems.rs`.
#![allow(clippy::unwrap_used, clippy::panic, clippy::float_cmp)]

use std::sync::Arc;

use gmx_bonded::{BondedTable, BondedTables};
use gmx_core::timing::Counter;
use gmx_core::{GmxError, Matrix3, RVec};
use gmx_integrate::energy::data::EnergyData;
use gmx_integrate::forces::{ForceCalculator, ForceStep, StepForces, check_potential_energy};
use gmx_integrate::list_tuning::Pruning;
use gmx_io::kvt::{KvtObject, KvtValue};
use gmx_io::tpr::modules::{PullCoord, PullGroup, PullParams};
use gmx_io::tpr::{self, InputRec};
use gmx_testkit::{Gen, refdata};
use gmx_topology::{IParams, InteractionFunction as F, InteractionLists, Mtop, ParticleType};

const ALL: ForceStep = ForceStep { search: true, virial: true, energy: true };

struct System {
    ir: InputRec,
    mtop: Mtop,
    b: Matrix3,
    x: Vec<RVec>,
}

fn system(name: &str) -> System {
    let folder = if name.contains('/') { "" } else { "mdrun/" };
    let tpr = tpr::read_file(refdata::path(&format!("{folder}{name}.tpr"))).unwrap();
    System {
        ir: tpr.ir.unwrap(),
        mtop: tpr.mtop.unwrap(),
        b: tpr.state.box_,
        x: tpr.state.x.unwrap(),
    }
}

/// Potential energy and the rest, at time `t`.
fn first_step(s: &System, t: f64) -> (f64, StepForces) {
    let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
    let (mut e, mut out) = (EnergyData::new(c.num_energy_groups(), 0), StepForces::default());
    c.calculate(ALL, t, &s.b, &mut s.x.clone(), None, &mut e, &mut out).unwrap();
    let sum = |i: usize| f64::from(e.term[i]);
    ((0..F::PotentialEnergy.index()).map(sum).sum(), out)
}

/// Lists of clusters and the kernel with vector instructions give what the reference kernel
/// gives (T1), at the search and after atoms have moved.
#[test]
fn the_vector_kernel_gives_the_same_forces() {
    let mut used = 0;
    for name in [
        "spc216-pme",
        "spc216-rf",
        "spc216-ljpme",
        "spc216-ewald",
        "alanine-field",
        "runs/md-shake",
        "runs/bd-friction",
        "runs/md-walls-ewald",
        "runs/md-groups",
        "runs/md-tilted",
        "villin-pme",
        "villin-rf",
        "methanol-pme",
    ] {
        let s = system(name);
        let run = |vector: bool| {
            let mut g = Gen::new(0x4301);
            let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
            let there = c.use_vector_kernel(vector).unwrap();
            let (mut e, mut out) =
                (EnergyData::new(c.num_energy_groups(), 0), StepForces::default());
            let mut x = s.x.clone();
            let mut steps = Vec::new();
            for step in [ALL, ForceStep { search: false, ..ALL }] {
                c.calculate(step, 0.0, &s.b, &mut x, None, &mut e, &mut out).unwrap();
                steps.push((out.clone(), e.term));
                // Whole systems move, so that no molecule is torn.
                let by: RVec = std::array::from_fn(|_| g.f32(-0.3, 0.3));
                x.iter_mut().for_each(|x| (0..3).for_each(|d| x[d] += by[d] * f32::from(d != 2)));
            }
            (there, steps)
        };
        let (there, got) = run(true);
        let (_, want) = run(false);
        used += usize::from(there);
        for ((got, e), (want, e_ref)) in got.iter().zip(&want) {
            // Villin is at a minimum: its short-range forces, and their virial, are balanced by
            // the others.
            let largest = want.f.iter().flatten().fold(500.0_f32, |m, v| m.max(v.abs()));
            for (a, b) in got.f.iter().flatten().zip(want.f.iter().flatten()) {
                assert!((a - b).abs() < 2e-5 * largest, "{name}: {a} {b} of {largest}");
            }
            let size = want.virial.iter().flatten().fold(500.0_f32, |m, v| m.max(v.abs()));
            for (a, b) in got.virial.iter().flatten().zip(want.virial.iter().flatten()) {
                assert!((a - b).abs() < 1e-4 * size, "{name}: virial {a} {b} of {size}");
            }
            // The sums hold the self energy of the charges, which is 370 kJ/mol for methanol.
            let size = e_ref.iter().fold(100.0_f32, |m, v| m.max(v.abs()));
            for (i, (a, b)) in e.iter().zip(e_ref).enumerate() {
                assert!((a - b).abs() < 2e-5 * size, "{name}: energy {i}: {a} {b} of {size}");
            }
        }
    }
    assert_eq!(used, 13, "this test needs vectors of 4, 8 or 16 numbers");
    // There is none for these.
    for name in ["spc216-ljpme-lb", "runs/fep-coul"] {
        let s = system(name);
        let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
        assert!(!c.use_vector_kernel(true).unwrap(), "{name}");
    }
}

/// The inner list of dynamic pruning leaves out pairs beyond the cut-off only, so that nothing
/// changes, not even the last bit.
#[test]
fn pruning_changes_nothing() {
    for name in ["spc216-pme", "spc216-rf", "spc216-ljpme", "runs/md-groups", "runs/md-tilted"] {
        let s = system(name);
        let run = |pruning: Option<Pruning>| {
            let mut g = Gen::new(0x4302);
            let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
            assert!(c.use_vector_kernel(true).unwrap());
            c.set_pruning(pruning).unwrap();
            let cycles = Arc::default();
            c.count_in(&cycles);
            let (mut e, mut out) =
                (EnergyData::new(c.num_energy_groups(), 0), StepForces::default());
            let mut x = s.x.clone();
            let mut steps = Vec::new();
            for step in 0..8 {
                let step = ForceStep { search: step == 0, energy: step % 2 == 0, ..ALL };
                c.calculate(step, 0.0, &s.b, &mut x, None, &mut e, &mut out).unwrap();
                steps.push((out.clone(), e.term));
                x.iter_mut().flatten().for_each(|x| *x += g.f32(-0.0005, 0.0005));
            }
            // At the search and every so many steps after it.
            let wanted = pruning.map_or(0, |p| 8_u64.div_ceil(p.interval as u64));
            assert_eq!(cycles.count(Counter::NonbondedPruning), wanted, "{name}");
            steps
        };
        let radius = s.ir.rcoulomb.max(s.ir.rvdw) + 0.005;
        let want = run(None);
        for interval in [1, 3, 4] {
            assert!(run(Some(Pruning { interval, radius })) == want, "{name} {interval}");
        }
        let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
        c.use_vector_kernel(true).unwrap();
        assert!(c.set_pruning(Some(Pruning { interval: 0, radius })).is_err());
        assert!(c.set_pruning(Some(Pruning { interval: 1, radius: 0.5 * radius })).is_err());
    }
}

/// When positions and box grow by a factor, the energy changes by twice the trace of the
/// virial.
#[test]
fn the_virial_is_the_response_to_scaling() {
    // With a net charge there is a background.
    type Change = fn(&mut System);
    let charge: Change = |s| s.mtop.moltype[0].atoms.atom[0].q += 0.02;
    let changes: [(&str, Change); 4] = [
        ("spc216-pme", |_| ()),
        ("spc216-ljpme", |_| ()),
        ("spc216-ewald", |_| ()),
        ("spc216-ewald", charge),
    ];
    for (name, change) in changes {
        let changed = || {
            let mut s = system(name);
            change(&mut s);
            s
        };
        let s = changed();
        let virial = first_step(&s, 0.0).1.virial;
        let trace: f64 = (0..3).map(|d| f64::from(virial[d][d])).sum();
        let h = 2e-4_f32;
        let energy = |factor: f32| {
            let mut s = changed();
            s.x.iter_mut().flatten().for_each(|x| *x *= factor);
            s.b.iter_mut().flatten().for_each(|x| *x *= factor);
            first_step(&s, 0.0).0
        };
        let slope = (energy(1.0 + h) - energy(1.0 - h)) / (2.0 * f64::from(h));
        assert!((slope - 2.0 * trace).abs() < 5e-3 * slope.abs() + 20.0, "{name}: {slope} {trace}");
    }
}

/// The correction for slabs has a virial, though upstream divides it by the volume (F-47).
#[test]
fn the_slab_correction_has_a_virial() {
    let mut s = system("spc216-ewald");
    let before = first_step(&s, 0.0);
    s.ir.ewald_geometry = 1;
    let with = first_step(&s, 0.0);
    let size = (with.0 - before.0) as f32 / (s.b[0][0] * s.b[1][1] * s.b[2][2]);
    assert!(size > 1.0);
    for (d, want) in [-size, -size, size].into_iter().enumerate() {
        let change = with.1.virial[d][d] - before.1.virial[d][d];
        assert!((change - want).abs() < 0.01, "{d}: {change} {want}");
    }
}

/// The virial does not depend on where the boundary of the box is, also when it goes through
/// a molecule with virtual sites.
#[test]
fn the_virial_does_not_depend_on_the_origin() {
    for name in ["runs/md-shake", "runs/bd-friction"] {
        let mut s = system(name);
        let want = first_step(&s, 0.0).1.virial;
        let scale = want.iter().flatten().fold(0.0_f32, |m, v| m.max(v.abs()));
        // The centre of the solute goes to the corner of the box.
        let corner = s.x[8];
        s.x.iter_mut().for_each(|x| (0..3).for_each(|d| x[d] -= corner[d]));
        let virial = first_step(&s, 0.0).1.virial;
        for (a, b) in virial.iter().flatten().zip(want.iter().flatten()) {
            assert!((a - b).abs() < 1e-3 * scale, "{name}: {a} {b}, {scale}");
        }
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
    let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
    let (mut e, mut out) = (EnergyData::new(1, 0), StepForces::default());
    let later = ForceStep { search: false, ..ALL };
    let mut x = s.x.clone();
    let r = c.calculate(later, 0.0, &s.b, &mut x, None, &mut e, &mut out);
    assert!(matches!(r, Err(GmxError::InconsistentInput(_))));
    // The search puts the atoms into the box.
    x[5][0] += 2.0 * s.b[0][0];
    c.calculate(ALL, 0.0, &s.b, &mut x, None, &mut e, &mut out).unwrap();
    assert!((x[5][0] - s.x[5][0]).abs() < 1e-5);
    c.calculate(later, 0.0, &s.b, &mut x, None, &mut e, &mut out).unwrap();
    let mut two = EnergyData::new(2, 0);
    assert!(c.calculate(later, 0.0, &s.b, &mut x, None, &mut two, &mut out).is_err());
    assert!(c.calculate(later, 0.0, &s.b, &mut x[1..], None, &mut e, &mut out).is_err());
    // Another radius needs another search.
    assert!(c.set_list_radius(0.8).is_err());
    c.set_list_radius(0.9).unwrap();
    assert_eq!(c.list_radius(), 0.9);
    assert!(c.calculate(later, 0.0, &s.b, &mut x, None, &mut e, &mut out).is_err());
}

#[test]
fn tabulated_interactions_need_their_table() {
    let mut s = system("spc216-rf");
    let table = BondedTable { n: 2, scale: 1.0, data: vec![0.0; 8] };
    let tables = BondedTables { bond: vec![BondedTable::default(), table], ..Default::default() };
    let first = s.mtop.ffparams.iparams.len() as i32;
    for table in [0, 1, 2] {
        s.mtop.ffparams.functype.push(F::TabulatedBondsNoCoupling);
        s.mtop.ffparams.iparams.push(IParams::Tabulated { table, k_a: 1.0, k_b: 1.0 });
    }
    // Between molecules, for which upstream reads no table.
    for (i, there) in [false, true, false].into_iter().enumerate() {
        let mut between = InteractionLists::default();
        between[F::TabulatedBondsNoCoupling].iatoms = vec![first + i as i32, 0, 3];
        s.mtop.intermolecular_ilist = Some(between);
        let with = ForceCalculator::with_tables(&s.ir, &s.mtop, &s.x, tables.clone(), Vec::new());
        assert_eq!(with.is_ok(), there, "{:?}", with.err());
        assert!(ForceCalculator::new(&s.ir, &s.mtop, &s.x).is_err());
    }
}

/// Atoms can move between two searches, in and out of the box, and the box can change: forces,
/// energies and virial are those after a new search, while the positions stay.
#[test]
fn pairs_are_not_missed_between_searches() {
    for (name, drifts) in [("spc216-rf", true), ("spc216-pme", true), ("spc216-rf", false)] {
        let mut s = system(name);
        s.ir.rlist = if drifts { s.ir.rlist } else { s.ir.rcoulomb + 0.01 };
        let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
        let (mut e, mut out) = (EnergyData::new(1, 0), StepForces::default());
        c.calculate(ALL, 0.0, &s.b, &mut s.x.clone(), None, &mut e, &mut out).unwrap();
        let mut g = Gen::new(0x9a15);
        let mut moved = s;
        for step in 1..=4 {
            // All molecules drift, and the lattice shrinks a little with them. Or only the
            // lattice shrinks.
            let factor = if drifts { 1.0 - 1e-3 * step as f32 } else { 0.99 };
            moved.b.iter_mut().flatten().for_each(|b| *b *= factor);
            for molecule in moved.x.chunks_mut(if drifts { 3 } else { usize::MAX }) {
                if !drifts {
                    break;
                }
                let drift: RVec =
                    [0, 1, 2].map(|d| (factor - 1.0) * molecule[0][d] + g.f32(0.26, 0.28));
                molecule.iter_mut().for_each(|x| (0..3).for_each(|d| x[d] += drift[d]));
            }
            let before = moved.x.clone();
            let later = ForceStep { search: false, ..ALL };
            c.calculate(later, 0.0, &moved.b, &mut moved.x, None, &mut e, &mut out).unwrap();
            assert_eq!(moved.x, before);
            let energy: f64 =
                e.term[..F::PotentialEnergy.index()].iter().map(|&t| f64::from(t)).sum();
            let (want, fresh) = first_step(&moved, 0.0);
            assert!((energy - want).abs() < 1e-4 * want.abs(), "{name}, {step}: {energy} {want}");
            let largest = fresh.f.iter().flatten().fold(0.0_f32, |m, f| m.max(f.abs()));
            for (a, b) in out.f.iter().flatten().zip(fresh.f.iter().flatten()) {
                assert!((a - b).abs() < 1e-4 * largest, "{name}, {step}: {a} {b}");
            }
            let scale = fresh.virial.iter().flatten().fold(0.0_f32, |m, v| m.max(v.abs()));
            for (a, b) in out.virial.iter().flatten().zip(fresh.virial.iter().flatten()) {
                assert!((a - b).abs() < 1e-3 * scale, "{name}, {step}: {a} {b}");
            }
        }
    }
}

#[test]
fn what_is_not_ported_is_refused() {
    fn activate(ir: &mut InputRec, module: &str) {
        let active = KvtObject { properties: vec![("active".into(), KvtValue::Bool(true))] };
        let module = KvtObject { properties: vec![(module.into(), KvtValue::Object(active))] };
        ir.params.properties = vec![("applied-forces".into(), KvtValue::Object(module))];
    }
    fn external_potential() -> PullParams {
        const EXTERNAL: i32 = 5;
        let coordinate = PullCoord { e_type: EXTERNAL, group: vec![0, 1], ..Default::default() };
        let atom = PullGroup { ind: vec![0], ..Default::default() };
        PullParams {
            group: vec![PullGroup::default(), atom],
            coord: vec![coordinate],
            ..Default::default()
        }
    }
    let changes: [fn(&mut InputRec); 16] = [
        |ir| ir.use_mts = true,
        |ir| ir.nwall = 1,
        |ir| {
            ir.pull = true;
            ir.pull_params = Some(external_potential());
        },
        |ir| ir.do_awh = true,
        |ir| ir.rot = true,
        |ir| ir.epsilon_surface = 80.0,
        |ir| ir.opts.egp_flags = vec![1],
        |ir| ir.implicit_solvent = true,
        |ir| ir.qmmm = true,
        |ir| ir.pbc_type = 1,
        |ir| ir.e_i = 7,
        |ir| ir.rvdw = 1.0,
        |ir| activate(ir, "density-guided-simulation"),
        |ir| activate(ir, "qmmm-cp2k"),
        |ir| activate(ir, "colvars"),
        |ir| activate(ir, "nnpot"),
    ];
    for (i, change) in changes.into_iter().enumerate() {
        let mut s = system("spc216-pme");
        assert!(ForceCalculator::new(&s.ir, &s.mtop, &s.x).is_ok());
        change(&mut s.ir);
        let r = ForceCalculator::new(&s.ir, &s.mtop, &s.x);
        assert!(matches!(r, Err(GmxError::NotImplemented(_))), "change {i}: {:?}", r.err());
    }
}

#[test]
fn topologies_that_need_more_are_refused() {
    let s = system("spc216-pme");
    let new = |mtop: &Mtop, ir: &InputRec| ForceCalculator::new(ir, mtop, &s.x);
    let mut shell = s.mtop.clone();
    shell.moltype[0].atoms.atom[1].ptype = ParticleType::Shell;
    assert!(matches!(new(&shell, &s.ir), Err(GmxError::NotImplemented(_))));
    let mut power = s.mtop.clone();
    power.ffparams.reppow = 9.0;
    assert!(matches!(new(&power, &s.ir), Err(GmxError::NotImplemented(_))));
    let mut ir = s.ir;
    ir.rlist = 0.8;
    assert!(matches!(new(&s.mtop, &ir), Err(GmxError::InvalidInput(_))));
}

/// In a box that is sheared, an atom that is put back gets the velocity of the image.
#[test]
fn a_search_in_a_deforming_box_corrects_velocities() {
    let mut s = system("spc216-rf");
    s.ir.deform[1][0] = 0.5;
    let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
    let (mut e, mut out) = (EnergyData::new(1, 0), StepForces::default());
    let mut v = vec![[0.0; 3]; s.x.len()];
    let inside = (0..s.x.len()).find(|&i| (0.1..1.5).contains(&s.x[i][1])).unwrap();
    s.x[inside][1] += s.b[1][1];
    c.calculate(ALL, 0.0, &s.b, &mut s.x, Some(&mut v), &mut e, &mut out).unwrap();
    assert_eq!(v[inside], [-0.5, 0.0, 0.0]);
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
    // Nor is it known for a minimisation.
    let steep = InputRec { e_i: 1, ..ir.clone() };
    assert!(check(1.3e8, true, &steep));
    // Without coupling there is no temperature to compare with.
    ir.opts.tau_t = vec![-1.0];
    assert!(check(1.3e8, true, &ir));
}

fn distance2(a: RVec, b: RVec) -> f64 {
    (0..3).map(|d| f64::from(a[d] - b[d]).powi(2)).sum()
}

/// Restraints of copies of a molecule need `disre = ensemble`, and then act together.
#[test]
fn distance_restraints_of_copies_are_one() {
    let mut s = system("spc216-rf");
    let n = s.mtop.ffparams.iparams.len() as i32;
    s.mtop.ffparams.functype.push(F::DistanceRestraints);
    s.mtop.ffparams.iparams.push(IParams::DistanceRestraint {
        low: 0.2,
        up1: 0.3,
        up2: 0.4,
        kfac: 1.0,
        type_: 1,
        label: 0,
        npair: 1,
    });
    s.mtop.moltype[0].ilist[F::DistanceRestraints].push(n, &[0, 1]);
    s.ir.dr_fc = 1000.0;
    s.ir.e_disre = 1;
    let refused = ForceCalculator::new(&s.ir, &s.mtop, &s.x);
    assert!(refused.unwrap_err().to_string().contains("ensemble averaging"));
    s.ir.e_disre = 2;
    let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
    let (mut e, mut out) = (EnergyData::new(c.num_energy_groups(), 0), StepForces::default());
    c.calculate(ALL, 0.0, &s.b, &mut s.x.clone(), None, &mut e, &mut out).unwrap();
    // The average of 216 distances is the root of a sum, and shorter than each of them. The
    // energy of the restraint counts once for each copy (F-125).
    let sum: f64 = s.x.chunks_exact(3).map(|m| distance2(m[0], m[1]).powi(-3)).sum();
    let short = 0.2 - sum.powf(-1.0 / 6.0);
    let (energy, want) = (e.term[F::DistanceRestraints.index()], 216.0 * 500.0 * short * short);
    assert!((f64::from(energy) - want).abs() < 1e-4 * want, "{energy} {want}");
}

/// Short-range forces of a graphics card give what the vector kernel gives, for whole steps
/// with searches, pruning and everything that the processor adds. Without a card nothing is
/// tested, unless `GMX_ACCEL_REQUIRED` is set.
#[test]
fn a_card_gives_the_same_forces() {
    let Some(card) =
        gmx_accel::devices_for_tests().first().map(|d| gmx_accel::Device::open(d.id).unwrap())
    else {
        assert!(std::env::var_os("GMX_ACCEL_REQUIRED").is_none(), "there is no card");
        return;
    };
    let bonded = std::cell::Cell::new(0);
    for name in [
        "spc216-pme",
        "spc216-rf",
        "alanine-field",
        "spc216-ljpme",
        "spc216-ljpme-lb",
        "runs/md-shake",
        "runs/md-walls",
        "runs/md-tilted",
        "runs/md-vsite-step",
        "villin-pme",
    ] {
        let s = system(name);
        let with_pme = ["spc216-pme", "alanine-field", "runs/md-walls"].contains(&name);
        let run = |card: Option<&gmx_accel::Device>, pruning: Option<Pruning>| {
            let mut g = Gen::new(0x5701);
            let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
            match card {
                Some(card) => c.use_gpu(card).unwrap_or_else(|e| panic!("{name}: {e}")),
                None => assert!(c.use_vector_kernel(true).unwrap() || name == "spc216-ljpme-lb"),
            }
            if let Some(card) = card.filter(|_| with_pme && pruning.is_some()) {
                c.use_gpu_for_pme(card).unwrap();
            }
            // Not all of them have interactions that a card computes.
            if let Some(card) = card.filter(|_| pruning.is_some()) {
                bonded.set(bonded.get() + usize::from(c.use_gpu_for_bonded(card).is_ok()));
            }
            c.set_pruning(pruning).unwrap();
            let (mut e, mut out) =
                (EnergyData::new(c.num_energy_groups(), 0), StepForces::default());
            let mut x = s.x.clone();
            let mut steps = Vec::new();
            for step in 0..6 {
                let search = step % 4 == 0;
                let step = ForceStep { search, energy: step % 2 == 0, virial: step % 3 == 0 };
                c.calculate(step, 0.0, &s.b, &mut x, None, &mut e, &mut out).unwrap();
                steps.push((step, out.clone(), e.term));
                x.iter_mut().flatten().for_each(|x| *x += g.f32(-0.0005, 0.0005));
            }
            steps
        };
        let radius = s.ir.rcoulomb.max(s.ir.rvdw) + 0.005;
        let want = run(None, None);
        for pruning in [None, Some(Pruning { interval: 2, radius })] {
            for ((step, got, e), (_, want, e_ref)) in run(Some(&card), pruning).iter().zip(&want) {
                let largest = want.f.iter().flatten().fold(500.0_f32, |m, v| m.max(v.abs()));
                for (a, b) in got.f.iter().flatten().zip(want.f.iter().flatten()) {
                    assert!((a - b).abs() < 2e-5 * largest, "{name}: {a} {b} of {largest}");
                }
                if step.virial {
                    let of = want.virial.iter().flatten();
                    let size = of.clone().fold(500.0_f32, |m, v| m.max(v.abs()));
                    for (a, b) in got.virial.iter().flatten().zip(of) {
                        assert!((a - b).abs() < 1e-4 * size, "{name}: virial {a} {b} of {size}");
                    }
                }
                if step.energy {
                    let size = e_ref.iter().fold(100.0_f32, |m, v| m.max(v.abs()));
                    for (i, (a, b)) in e.iter().zip(e_ref).enumerate() {
                        assert!((a - b).abs() < 2e-5 * size, "{name}: energy {i}: {a} {b}");
                    }
                }
            }
        }
    }
    assert_eq!(bonded.get(), 4, "systems with bonded forces on the card");
    // What a card cannot do is refused, and so is a step before the first search.
    let refused = |name: &str| {
        let s = system(name);
        ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap().use_gpu(&card).unwrap_err()
    };
    assert!(matches!(refused("runs/fep-coul"), GmxError::NotImplemented(_)));
    assert!(matches!(refused("runs/md-groups"), GmxError::InconsistentInput(_)));
    for name in ["spc216-rf", "spc216-ljpme"] {
        let s = system(name);
        let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
        c.use_gpu(&card).unwrap();
        assert!(matches!(c.use_gpu_for_pme(&card), Err(GmxError::InconsistentInput(_))));
    }
    let s = system("spc216-pme");
    let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
    assert!(matches!(c.use_gpu_for_pme(&card), Err(GmxError::InconsistentInput(_))));
    c.use_gpu(&card).unwrap();
    let (mut e, mut out) = (EnergyData::new(c.num_energy_groups(), 0), StepForces::default());
    let step = ForceStep { search: false, ..ALL };
    let without = c.calculate(step, 0.0, &s.b, &mut s.x.clone(), None, &mut e, &mut out);
    assert!(matches!(without, Err(GmxError::InconsistentInput(_))));
    c.calculate(ALL, 0.0, &s.b, &mut s.x.clone(), None, &mut e, &mut out).unwrap();
}

/// The inner list is made again when its interval is over: atoms that have come nearer since
/// the last time interact.
#[test]
fn a_card_prunes_again_after_each_interval() {
    let Some(card) =
        gmx_accel::devices_for_tests().first().map(|d| gmx_accel::Device::open(d.id).unwrap())
    else {
        assert!(std::env::var_os("GMX_ACCEL_REQUIRED").is_none(), "there is no card");
        return;
    };
    let s = system("spc216-rf");
    let cutoff = s.ir.rcoulomb.max(s.ir.rvdw);
    let run = |on_card: bool| {
        let mut g = Gen::new(0x5702);
        let mut c = ForceCalculator::new(&s.ir, &s.mtop, &s.x).unwrap();
        if on_card {
            c.use_gpu(&card).unwrap();
        }
        c.set_list_radius(cutoff + 0.05).unwrap();
        c.set_pruning(on_card.then_some(Pruning { interval: 2, radius: cutoff + 0.001 })).unwrap();
        let (mut e, mut out) = (EnergyData::new(c.num_energy_groups(), 0), StepForces::default());
        let mut x = s.x.clone();
        let mut all = Vec::new();
        for step in 0..5 {
            if step > 0 && step % 2 == 0 {
                x.iter_mut().flatten().for_each(|x| *x += g.f32(-0.006, 0.006));
            }
            let step = ForceStep { search: step == 0, ..ALL };
            c.calculate(step, 0.0, &s.b, &mut x, None, &mut e, &mut out).unwrap();
            all.push(out.f.clone());
        }
        all
    };
    for (step, (got, want)) in run(true).iter().zip(&run(false)).enumerate() {
        let largest = want.iter().flatten().fold(500.0_f32, |m, v| m.max(v.abs()));
        for (a, b) in got.iter().flatten().zip(want.iter().flatten()) {
            assert!((a - b).abs() < 2e-5 * largest, "step {step}: {a} {b} of {largest}");
        }
    }
}
