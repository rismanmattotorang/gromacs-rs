// SPDX-License-Identifier: LGPL-2.1-or-later
//! LINCS and SETTLE on every card of the machine against those of the processor. Without a card
//! the tests pass and say so, unless `GMX_ACCEL_REQUIRED` is set.
#![allow(clippy::unwrap_used, clippy::panic, clippy::print_stderr)]

use gmx_accel::{Buffer, Device, devices_for_tests};
use gmx_constraints::gpu::{CoupledConstraints, GROUP, GpuConstraints, coupled_constraints};
use gmx_constraints::{ConstraintAlgorithm, ConstraintSettings, ConstraintStep, Constraints};
use gmx_core::pbc::PbcType;
use gmx_core::{GmxError, Matrix3, RVec};
use gmx_testkit::Gen;
use gmx_topology::{
    Atom, IParams, InteractionFunction as F, ListOfLists, LocalTopology, MolBlock, MolType, Mtop,
};

fn on_all(test: impl Fn(&Device)) {
    let all = devices_for_tests();
    if all.is_empty() {
        assert!(std::env::var_os("GMX_ACCEL_REQUIRED").is_none(), "there is no device");
        eprintln!("there is no device: nothing was tested");
    }
    for info in all {
        test(&Device::open(info.id).unwrap());
    }
}

const STEP: ConstraintStep =
    ConstraintStep { compute_rmsd: false, delta_step: 1, step_scaling: 1.0, lambda: 0.0 };

fn settings(pbc_type: PbcType) -> ConstraintSettings {
    ConstraintSettings {
        algorithm: ConstraintAlgorithm::Lincs,
        dynamics: true,
        velocity_verlet: false,
        state_velocity: true,
        average_kinetic: false,
        mttk: false,
        delta_t: 0.002,
        pbc_type,
        lincs_iter: 2,
        lincs_order: 6,
        lincs_warn_angle: 30.0,
        shake_tol: 1e-4,
        shake_sor: false,
        flexible_step_size: 0.0,
        fep: false,
        delta_lambda: 0.0,
        freeze: Vec::new(),
        max_warn: 0,
        with_others: false,
    }
}

/// A kind of molecule: masses, positions, and pairs with constraints.
struct Kind {
    masses: Vec<f32>,
    x: Vec<RVec>,
    bonds: Vec<[usize; 2]>,
    water: bool,
}

fn distance(a: RVec, b: RVec) -> f32 {
    (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f32>().sqrt()
}

/// A zigzag of `n` heavy atoms, each with a hydrogen.
fn branched(n: usize) -> Kind {
    let mut kind = Kind { masses: vec![], x: vec![], bonds: vec![], water: false };
    for i in 0..n {
        let up = if i % 2 == 0 { 0.0 } else { 0.08 };
        kind.x.extend([[0.12 * i as f32, up, 0.0], [0.12 * i as f32, up, 0.1]]);
        kind.masses.extend([12.011 + (i % 3) as f32, 1.008]);
        if i > 0 {
            // In both directions, which matters for the signs in the matrix.
            let (a, b) = (2 * i - 2, 2 * i);
            kind.bonds.push(if i % 3 == 0 { [b, a] } else { [a, b] });
        }
        kind.bonds.push([2 * i, 2 * i + 1]);
    }
    kind
}

fn water() -> Kind {
    let half = 0.075_7_f32;
    Kind {
        masses: vec![15.999, 1.008, 1.008],
        x: vec![[0.0; 3], [half, 0.058_6, 0.0], [-half, 0.058_6, 0.0]],
        bonds: vec![],
        water: true,
    }
}

/// So many molecules of each kind, one after the other, at random places in the box.
struct System {
    mtop: Mtop,
    x: Vec<RVec>,
    /// The image of the box in which each atom is.
    images: Vec<[f32; 3]>,
    masses: Vec<f32>,
}

fn system(g: &mut Gen, kinds: &[(Kind, usize)], b: &Matrix3, images: bool) -> System {
    let mut mtop = Mtop::default();
    let (mut x, mut places, mut masses) = (Vec::new(), Vec::new(), Vec::new());
    for (type_, (kind, count)) in kinds.iter().enumerate() {
        let n = kind.masses.len();
        let excls = ListOfLists::new(vec![0; n + 1], Vec::new()).unwrap();
        let mut molt = MolType { excls, ..MolType::default() };
        molt.atoms.atom =
            kind.masses.iter().map(|&m| Atom { m, m_b: m, ..Atom::default() }).collect();
        let mut add = |params, function| {
            mtop.ffparams.iparams.push(params);
            mtop.ffparams.functype.push(function);
            mtop.ffparams.iparams.len() as i32 - 1
        };
        if kind.water {
            let doh = distance(kind.x[0], kind.x[1]);
            let dhh = distance(kind.x[1], kind.x[2]);
            let i = add(IParams::Settle { doh, dhh }, F::Settle);
            molt.ilist[F::Settle].iatoms = vec![i, 0, 1, 2];
        }
        for &[i, j] in &kind.bonds {
            let d = distance(kind.x[i], kind.x[j]);
            let p = add(IParams::Constraint { d_a: d, d_b: d }, F::Constraints);
            molt.ilist[F::Constraints].iatoms.extend([p, i as i32, j as i32]);
        }
        mtop.moltype.push(molt);
        mtop.molblock.push(MolBlock {
            type_: type_ as i32,
            nmol: *count as i32,
            ..MolBlock::default()
        });
        mtop.natoms += (n * count) as i32;
        for _ in 0..*count {
            let at = [g.f32(0.0, b[0][0]), g.f32(0.0, b[1][1]), g.f32(0.0, b[2][2])];
            for (m, p) in kind.masses.iter().zip(&kind.x) {
                masses.push(*m);
                x.push(std::array::from_fn(|d| p[d] + at[d]));
                let image = [0; 3].map(|_| g.below(2) as f32);
                places.push(if images { image } else { [0.0; 3] });
            }
        }
    }
    System { mtop, x, images: places, masses }
}

impl System {
    fn constraints(&self, pbc_type: PbcType) -> Constraints {
        let mut c = Constraints::new(&self.mtop, settings(pbc_type)).unwrap().unwrap();
        let top = LocalTopology::generate(&self.mtop, false).unwrap();
        let inverse: Vec<f32> = self.masses.iter().map(|m| 1.0 / m).collect();
        c.set_atoms(&self.mtop, &top, &self.masses, &inverse, 0.0, &[]).unwrap();
        c
    }
}

fn sent(device: &Device, data: &[RVec]) -> Buffer<RVec> {
    let buffer = device.buffer("test", data.len()).unwrap();
    device.upload(&buffer, data).unwrap();
    buffer
}

#[test]
fn coupled_constraints_are_counted() {
    let mut g = Gen::new(0x4c36);
    let mut two = branched(4);
    // The bond in the middle, between atoms 2 and 4, is left out: 3 and 3 constraints.
    two.bonds.retain(|b| *b != [2, 4]);
    let mut triangle = branched(3);
    triangle.bonds.push([1, 2]);
    for (kinds, most, triangles) in [
        (vec![], 0, false),
        (vec![(water(), 3)], 0, false),
        (vec![(two, 5)], 3, false),
        (vec![(branched(9), 1), (branched(1), 2)], 17, false),
        (vec![(branched(1), 2), (triangle, 1)], 6, true),
    ] {
        let mtop = system(&mut g, &kinds, &RECTANGULAR, false).mtop;
        assert_eq!(coupled_constraints(&mtop).unwrap(), CoupledConstraints { most, triangles });
    }
}

/// The largest difference of two components, and the largest component.
fn largest(a: &[RVec], b: &[RVec]) -> (f32, f32) {
    let pairs = a.iter().flatten().zip(b.iter().flatten());
    pairs.fold((0.0, 0.0), |(off, all), (a, b)| (off.max((a - b).abs()), all.max(a.abs())))
}

/// Compares a few steps in a row, so that everything that changes from one to the next does.
fn compare(device: &Device, g: &mut Gen, s: &System, b: Matrix3, pbc_type: PbcType, native: bool) {
    let mut host = s.constraints(pbc_type);
    let mut card = GpuConstraints::with_additions(device, &host, native).unwrap();
    for step in 0..3 {
        // The box of a run with pressure coupling changes a little.
        let b = b.map(|v| v.map(|v| v * (1.0 + 0.001 * step as f32)));
        let there = |(x, k): (&RVec, &[f32; 3])| -> RVec {
            std::array::from_fn(|d| x[d] + (0..3).map(|e| k[e] * b[e][d]).sum::<f32>())
        };
        let old: Vec<RVec> = s.x.iter().zip(&s.images).map(there).collect();
        let shaken: Vec<RVec> = old.iter().map(|x| x.map(|x| x + g.f32(-0.004, 0.004))).collect();
        let v: Vec<RVec> = old.iter().map(|_| g.point(-1.0, 1.0)).collect();
        let (mut want_x, mut want_v, mut want) = (shaken.clone(), v.clone(), [[0.0; 3]; 3]);
        let (mv, w) = (Some(&mut want_v[..]), Some(&mut want));
        host.apply_to_positions(&s.mtop, STEP, &b, &old, &mut want_x, mv, None, w, None).unwrap();

        let (x, xprime, v) = (sent(device, &old), sent(device, &shaken), sent(device, &v));
        let mut stream = device.stream();
        let virial = step != 1;
        card.run(&mut stream, &b, &x, &xprime, &v, virial).unwrap();
        let (got_x, got_v) = (stream.read(&xprime).unwrap(), stream.read(&v).unwrap());
        let got = card.read_virial(&mut stream).unwrap();
        let event = stream.submit().unwrap();
        let (got_x, got_v) = (got_x.wait(&event).unwrap(), got_v.wait(&event).unwrap());
        let (off, _) = largest(&got_x, &want_x);
        assert!(off < 3e-6, "positions: {off}");
        // They have the displacement over the time step.
        let (off, _) = largest(&got_v, &want_v);
        assert!(off < 1.5e-3, "velocities: {off}");
        if virial {
            let (off, all) = largest(&got.wait(&event).unwrap(), &want);
            // Rounding of positions, up to 2e-7 nm, counts times mass and length over the
            // squared time step: about 0.04 for each heavy atom.
            let rounding = 3e-3 * (s.x.len() as f32).sqrt();
            assert!(off < 2e-4 * all + rounding, "virial: {off} of {all}");
        }
    }
}

const RECTANGULAR: Matrix3 = [[3.0, 0.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, 4.0]];
const TRICLINIC: Matrix3 = [[3.5, 0.0, 0.0], [1.5, 3.4, 0.0], [-1.6, 1.2, 3.3]];

#[test]
fn the_result_is_that_of_the_processor() {
    on_all(|device| {
        let mut g = Gen::new(0x4c33);
        for native in [false, device.adds_floats()] {
            for (b, pbc_type) in [
                (RECTANGULAR, PbcType::Xyz),
                (TRICLINIC, PbcType::Xyz),
                (RECTANGULAR, PbcType::XY),
                (RECTANGULAR, PbcType::No),
            ] {
                let kinds =
                    [(branched(1), 70), (branched(5), 90), (water(), 300), (branched(40), 9)];
                let s = system(&mut g, &kinds, &b, pbc_type == PbcType::Xyz);
                compare(device, &mut g, &s, b, pbc_type, native);
            }
            // Only one of the two.
            for kinds in [[(branched(3), 4)], [(water(), 5)], [(water(), 256)]] {
                let s = system(&mut g, &kinds, &TRICLINIC, true);
                compare(device, &mut g, &s, TRICLINIC, PbcType::Xyz, native);
            }
        }
    });
}

/// Workgroups come in rows on cards that have too few in one; the last row is not full.
#[test]
fn more_groups_than_a_row_has() {
    on_all(|device| {
        let mut g = Gen::new(0x4c36);
        for (kind, count, most) in [(branched(20), 45, 4), (water(), 600, 2)] {
            let s = system(&mut g, &[(kind, count)], &TRICLINIC, true);
            let device = device.clone().with_most_groups(most);
            compare(&device, &mut g, &s, TRICLINIC, PbcType::Xyz, false);
        }
        let s = system(&mut g, &[(water(), 600)], &TRICLINIC, true);
        let refused =
            GpuConstraints::new(&device.clone().with_most_groups(1), &s.constraints(PbcType::Xyz));
        assert!(matches!(refused, Err(GmxError::InvalidInput(m)) if m.contains("too many")));
    });
}

#[test]
fn as_many_coupled_constraints_as_a_group_has_invocations() {
    on_all(|device| {
        let mut g = Gen::new(0x4c34);
        // A chain of n heavy atoms has 2 n - 1 constraints. The last bond is left out once.
        let mut full = branched(GROUP / 2 + 1);
        full.bonds.pop();
        let s = system(&mut g, &[(full, 2)], &RECTANGULAR, true);
        compare(device, &mut g, &s, RECTANGULAR, PbcType::Xyz, false);

        let s = system(&mut g, &[(branched(GROUP / 2 + 1), 1)], &RECTANGULAR, true);
        let refused = GpuConstraints::new(device, &s.constraints(PbcType::Xyz));
        assert!(matches!(refused, Err(GmxError::InvalidInput(m)) if m.contains("coupled")));
    });
}

#[test]
fn what_a_card_cannot_do_is_an_error() {
    on_all(|device| {
        let mut g = Gen::new(0x4c35);
        let mut triangle = branched(2);
        triangle.bonds.push([1, 2]);
        let s = system(&mut g, &[(triangle, 1)], &RECTANGULAR, false);
        let refused = GpuConstraints::new(device, &s.constraints(PbcType::Xyz));
        assert!(matches!(refused, Err(GmxError::InvalidInput(m)) if m.contains("triangles")));

        let s = system(&mut g, &[(branched(2), 1)], &RECTANGULAR, false);
        let shake =
            ConstraintSettings { algorithm: ConstraintAlgorithm::Shake, ..settings(PbcType::Xyz) };
        let shake = Constraints::new(&s.mtop, shake).unwrap().unwrap();
        let refused = GpuConstraints::new(device, &shake);
        assert!(matches!(refused, Err(GmxError::InvalidInput(m)) if m.contains("SHAKE")));
    });
}
