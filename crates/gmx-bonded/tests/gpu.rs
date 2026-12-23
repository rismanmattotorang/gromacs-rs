// SPDX-License-Identifier: LGPL-2.1-or-later
//! Listed interactions on every card of the machine against those of the processor. Without a
//! card the tests pass and say so, unless `GMX_ACCEL_REQUIRED` is set.
#![allow(clippy::unwrap_used, clippy::panic, clippy::print_stderr)]

use gmx_accel::{Device, devices_for_tests};
use gmx_bonded::gpu::{GpuListed, functions, has_interactions};
use gmx_bonded::listed::{ListedOutput, ListedSetup};
use gmx_bonded::{BondedTables, Flavor, calculate_simple_bond};
use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc, PbcType};
use gmx_core::{GmxError, Matrix3, RVec};
use gmx_testkit::Gen;
use gmx_topology::{FfParams, IParams, InteractionFunction as F, LocalTopology, Mtop};

const EPSFAC: f32 = 138.935_46;
const ALL: [F; 9] = [
    F::Bonds,
    F::Angles,
    F::Gromos96Angles,
    F::UreyBradleyPotential,
    F::ProperDihedrals,
    F::RyckaertBellemansDihedrals,
    F::ImproperDihedrals,
    F::PeriodicImproperDihedrals,
    F::LennardJones14,
];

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

fn below(g: &mut Gen, n: usize) -> usize {
    g.below(n as u64) as usize
}

fn harmonic(r_a: f32, kr_a: f32) -> IParams {
    // State B must not matter.
    IParams::Harmonic { r_a, kr_a, r_b: 2.0 * r_a, kr_b: 3.0 * kr_a }
}

fn parameters(g: &mut Gen, f: F) -> IParams {
    match f {
        F::Bonds => harmonic(g.f32(0.1, 0.2), g.f32(1e3, 4e5)),
        F::Angles => harmonic(g.f32(60.0, 180.0), g.f32(50.0, 800.0)),
        F::Gromos96Angles => harmonic(g.f32(-1.0, 0.5), g.f32(50.0, 800.0)),
        F::ImproperDihedrals => harmonic(g.f32(-180.0, 180.0), g.f32(50.0, 800.0)),
        F::UreyBradleyPotential => IParams::UreyBradley {
            theta_a: g.f32(80.0, 130.0),
            ktheta_a: g.f32(50.0, 800.0),
            r13_a: g.f32(0.15, 0.3),
            k_ub_a: g.f32(1e3, 1e4),
            theta_b: 1.0,
            ktheta_b: 1.0,
            r13_b: 1.0,
            k_ub_b: 1.0,
        },
        F::RyckaertBellemansDihedrals => IParams::RyckaertBellemans {
            rbc_a: std::array::from_fn(|_| g.f32(-10.0, 10.0)),
            rbc_b: [1.0; 6],
        },
        F::LennardJones14 => {
            let (c6, c12) = (g.f32(1e-4, 5e-3), g.f32(1e-7, 5e-6));
            IParams::Lj14 { c6_a: c6, c12_a: c12, c6_b: 1.0, c12_b: 1.0 }
        }
        _ => IParams::ProperDihedral {
            phi_a: g.f32(-180.0, 180.0),
            cp_a: g.f32(-20.0, 20.0),
            mult: g.int(0, 6) as i32,
            phi_b: 1.0,
            cp_b: 1.0,
        },
    }
}

/// Chains of atoms with every interaction in them.
struct System {
    ffparams: FfParams,
    top: LocalTopology,
    x: Vec<RVec>,
    charge: Vec<f32>,
    /// Where each atom is on the card, and the number of places.
    places: Vec<u32>,
    num_places: usize,
}

/// `count` interactions of each of `functions`, each with atoms of its own or of others.
fn system(g: &mut Gen, functions: &[F], count: usize, b: &Matrix3, moved: bool) -> System {
    let mut ffparams = FfParams { fudge_qq: 0.833_3, ..FfParams::default() };
    let mut top = LocalTopology::default();
    let n = (count * 2).max(8);
    let mut x: Vec<RVec> = vec![[0.0; 3]; n];
    for a in 0..n {
        x[a] = if a % 6 == 0 {
            [g.f32(0.0, b[0][0]), g.f32(0.0, b[1][1]), g.f32(0.0, b[2][2])]
        } else {
            // Not too close to the last ones.
            loop {
                let r = g.point(-1.0, 1.0);
                let length = r.iter().map(|r| r * r).sum::<f32>().sqrt();
                let new: RVec = std::array::from_fn(|d| x[a - 1][d] + 0.15 * r[d] / length);
                let far = |o: &RVec| (0..3).map(|d| (o[d] - new[d]).powi(2)).sum::<f32>() > 0.01;
                if x[a - a % 6..a].iter().all(far) {
                    break new;
                }
            }
        };
    }
    for &f in functions {
        for _ in 0..count {
            ffparams.iparams.push(parameters(g, f));
            ffparams.functype.push(f);
            let nral = f.num_atoms();
            let chain = 6 * below(g, n / 6);
            let first = chain + below(g, 7 - nral);
            let list = &mut top.il[f].iatoms;
            list.push(ffparams.iparams.len() as i32 - 1);
            if below(g, 2) == 0 {
                list.extend((first..first + nral).map(|a| a as i32));
            } else {
                list.extend((first..first + nral).rev().map(|a| a as i32));
            }
        }
    }
    if moved {
        // Images of single atoms; the processor finds the next one only.
        for x in &mut x {
            let by = [below(g, 2) as f32, below(g, 2) as f32, below(g, 2) as f32];
            for d in 0..3 {
                x[d] += by[0] * b[0][d] + by[1] * b[1][d] + by[2] * b[2][d];
            }
        }
    }
    let num_places = n + 5;
    let mut free: Vec<u32> = (0..num_places as u32).collect();
    let places = (0..n).map(|_| free.swap_remove(below(g, free.len()))).collect();
    let charge = (0..n).map(|_| g.f32(-1.0, 1.0)).collect();
    System { ffparams, top, x, charge, places, num_places }
}

fn on_card(
    device: &Device,
    s: &System,
    (pbc, b): (PbcType, &Matrix3),
    sums: bool,
    native: bool,
) -> ListedOutput {
    let mut card = GpuListed::with_additions(device, &s.ffparams, EPSFAC, native).unwrap();
    card.set_lists(&s.top, &functions(&s.top), &s.places, s.num_places).unwrap();
    let mut xq = vec![[f32::NAN; 4]; s.num_places];
    for ((x, q), &place) in s.x.iter().zip(&s.charge).zip(&s.places) {
        xq[place as usize] = [x[0], x[1], x[2], *q];
    }
    let positions = device.buffer("positions", s.num_places).unwrap();
    device.upload(&positions, &xq).unwrap();
    // There are forces already.
    let f = device.buffer("forces", s.num_places).unwrap();
    device.upload(&f, &vec![[1.0_f32, 2.0, 3.0]; s.num_places]).unwrap();
    let mut stream = device.stream();
    card.run(&mut stream, (pbc, b), &positions, &f, sums).unwrap();
    let forces = stream.read(&f).unwrap();
    let on_way = if sums { Some(card.read_sums(&mut stream).unwrap()) } else { None };
    let event = stream.submit().unwrap();
    let mut out = ListedOutput::new(s.x.len(), 1);
    if let Some(on_way) = on_way {
        on_way.wait(&event, &mut out).unwrap();
    }
    let forces = forces.wait(&event).unwrap();
    for (f, &place) in out.f.iter_mut().zip(&s.places) {
        *f = std::array::from_fn(|d| forces[place as usize][d] - (d + 1) as f32);
    }
    let empty = (0..s.num_places).filter(|p| !s.places.contains(&(*p as u32)));
    empty.for_each(|p| assert_eq!(forces[p], [1.0, 2.0, 3.0]));
    out
}

fn on_processor(s: &System, (pbc_type, b): (PbcType, &Matrix3)) -> ListedOutput {
    let pbc = Pbc::new(pbc_type, b).unwrap();
    let tables = BondedTables::default();
    let mut out = ListedOutput::new(s.x.len(), 1);
    // All but the pairs, whose table is one of splines there.
    ListedSetup {
        ffparams: &s.ffparams,
        top: &s.top,
        charge: &s.charge,
        energy_group: &vec![0; s.x.len()],
        num_energy_groups: 1,
        pair_table: None,
        tables: &tables,
        epsfac: EPSFAC,
        perturbation: None,
        distance_restraints: None,
        orientation_restraints: None,
        elsewhere: &[F::LennardJones14],
    }
    .calculate(&s.x, Some(&pbc), None, &[0.0; 7], Flavor::ForcesAndVirialAndEnergy, &mut out)
    .unwrap();
    let ef = f64::from(EPSFAC) * f64::from(s.ffparams.fudge_qq);
    let mut energy = [0.0_f64; 2];
    for entry in s.top.il[F::LennardJones14].iatoms.chunks_exact(3) {
        let [t, i, j] = [0, 1, 2].map(|n| entry[n] as usize);
        let IParams::Lj14 { c6_a, c12_a, .. } = s.ffparams.iparams[t] else { panic!() };
        let (dx, image) = pbc.dx_aiuc(s.x[i], s.x[j]);
        let r2: f64 = dx.iter().map(|&d| f64::from(d).powi(2)).sum();
        let r6 = r2.powi(-3);
        let coulomb = ef * f64::from(s.charge[i]) * f64::from(s.charge[j]) / r2.sqrt();
        let (c6, c12) = (f64::from(c6_a), f64::from(c12_a));
        energy[0] += (c12 * r6 - c6) * r6;
        energy[1] += coulomb;
        let fr = ((12.0 * c12 * r6 - 6.0 * c6) * r6 + coulomb) / r2;
        for d in 0..3 {
            let f = (fr * f64::from(dx[d])) as f32;
            out.f[i][d] += f;
            out.f[j][d] -= f;
            out.fshift[image as usize][d] += f;
            out.fshift[NUM_SHIFT_VECTORS / 2][d] -= f;
        }
    }
    out.vdw_14[0] = energy[0] as f32;
    out.coulomb_14[0] = energy[1] as f32;
    out
}

fn rms(a: &[RVec]) -> f64 {
    (a.iter().flatten().map(|&v| f64::from(v).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

fn off(a: &[RVec], b: &[RVec]) -> f64 {
    let d: Vec<RVec> = a.iter().zip(b).map(|(a, b)| std::array::from_fn(|d| a[d] - b[d])).collect();
    rms(&d)
}

const BOXES: [(PbcType, Matrix3); 3] = [
    (PbcType::Xyz, [[2.5, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 2.8]]),
    (PbcType::Xyz, [[3.0, 0.0, 0.0], [1.0, 2.8, 0.0], [-0.9, 1.1, 2.6]]),
    (PbcType::XY, [[3.0, 0.0, 0.0], [0.7, 2.8, 0.0], [0.0, 0.0, 2.6]]),
];

/// Each function alone and all together, in different boxes, with atoms in other images.
#[test]
fn forces_energies_and_forces_on_images_are_those_of_the_processor() {
    on_all(|device| {
        let mut g = Gen::new(0x6c69_7374);
        let mut worst = [0.0_f64; 3];
        for round in 0..3 {
            for which in 0..=ALL.len() {
                let functions = if which < ALL.len() { &ALL[which..=which] } else { &ALL[..] };
                let (pbc, b) = &BOXES[(round + which) % 3];
                let count = [1, 64, 700][round];
                // An image in z would not be one in the last box.
                let s = system(&mut g, functions, count, b, *pbc == PbcType::Xyz);
                let want = on_processor(&s, (*pbc, b));
                for native in [false, true] {
                    if native && !device.adds_floats() {
                        continue;
                    }
                    let what = format!("{functions:?} {count} {pbc:?} {native}");
                    let got = on_card(device, &s, (*pbc, b), true, native);
                    // Rounding of the positions counts, too: strong bonds make much of it.
                    let forces = off(&want.f, &got.f) / rms(&want.f).max(1e-3);
                    // Those on images are sums of them.
                    let all = |f: &[RVec]| rms(f) * (f.len() as f64).sqrt();
                    let images =
                        off(&want.fshift, &got.fshift) * 45.0_f64.sqrt() / all(&want.f).max(1e-3);
                    assert!(forces < 5e-6, "{what}: forces {forces}");
                    assert!(images < 5e-6, "{what}: images {images}");
                    worst = [worst[0].max(forces), worst[1].max(images), worst[2]];
                    let scale: f32 = want.term.iter().map(|e| e.abs()).sum::<f32>()
                        + want.vdw_14[0].abs()
                        + want.coulomb_14[0].abs();
                    let pairs = [(&want.vdw_14, &got.vdw_14), (&want.coulomb_14, &got.coulomb_14)];
                    for (a, b) in want
                        .term
                        .iter()
                        .zip(&got.term)
                        .chain(pairs.iter().flat_map(|(a, b)| a.iter().zip(b.iter())))
                    {
                        let e = f64::from((a - b).abs() / scale);
                        assert!(e < 3e-6, "{what}: energy {a} {b}");
                        worst[2] = worst[2].max(e);
                    }
                    if count == 700 {
                        // In rows of four groups the last one is not full.
                        let small = device.clone().with_most_groups(4);
                        let rows = on_card(&small, &s, (*pbc, b), true, native);
                        assert_eq!(rows.term, got.term, "{what}");
                        assert_eq!(rows.coulomb_14, got.coulomb_14, "{what}");
                        assert_eq!(rows.fshift, got.fshift, "{what}");
                    }
                    // Without sums the forces are the same.
                    let plain = on_card(device, &s, (*pbc, b), false, native);
                    assert!(off(&plain.f, &got.f) <= 1e-6 * rms(&got.f), "{what}");
                    assert!(plain.term.iter().all(|&e| e == 0.0));
                }
            }
        }
        eprintln!("largest deviations: {worst:?}");
    });
}

/// Straight and right angles, planar dihedrals, atoms on top of each other: nothing explodes
/// that does not on the processor.
#[test]
fn special_geometries_are_those_of_the_processor() {
    on_all(|device| {
        let b = BOXES[0].1;
        let of_angles: [[RVec; 3]; 4] = [
            [[1.0, 1.0, 1.0], [1.125, 1.0, 1.0], [1.25, 1.0, 1.0]],
            [[1.0, 1.0, 1.0], [1.125, 1.0, 1.0], [1.0, 1.0, 1.0]],
            [[1.0, 1.0, 1.0], [1.125, 1.0, 1.0], [1.125, 1.125, 1.0]],
            [[1.0, 1.0, 1.0], [1.125, 1.0, 1.0], [1.375, 1.0, 1.0]],
        ];
        let of_dihedrals: [[RVec; 4]; 4] = [
            // Trans, cis, a right angle, and all in a line.
            [[1.0, 1.125, 1.0], [1.0, 1.0, 1.0], [1.125, 1.0, 1.0], [1.125, 0.875, 1.0]],
            [[1.0, 1.125, 1.0], [1.0, 1.0, 1.0], [1.125, 1.0, 1.0], [1.125, 1.125, 1.0]],
            [[1.0, 1.125, 1.0], [1.0, 1.0, 1.0], [1.125, 1.0, 1.0], [1.125, 1.0, 1.125]],
            [[1.0, 1.0, 1.0], [1.125, 1.0, 1.0], [1.25, 1.0, 1.0], [1.375, 1.0, 1.0]],
        ];
        let mut g = Gen::new(9);
        for f in ALL.into_iter().filter(|&f| f != F::LennardJones14) {
            let places: Vec<Vec<RVec>> = match f.num_atoms() {
                2 => vec![vec![[1.0; 3]; 2], vec![[1.0; 3], [1.125, 1.0, 1.0]]],
                3 => of_angles.iter().map(|x| x.to_vec()).collect(),
                _ => of_dihedrals.iter().map(|x| x.to_vec()).collect(),
            };
            for x in places {
                let n = x.len();
                let mut top = LocalTopology::default();
                top.il[f].iatoms = (0..=n as i32).map(|i| (i - 1).max(0)).collect();
                let mut ffparams = FfParams::default();
                ffparams.iparams.push(parameters(&mut g, f));
                ffparams.functype.push(f);
                let s = System {
                    ffparams,
                    top,
                    charge: vec![0.0; n],
                    places: (0..n as u32).collect(),
                    num_places: n,
                    x,
                };
                let mut want = vec![[0.0; 3]; n];
                let energy = calculate_simple_bond(
                    f,
                    &s.top.il[f].iatoms,
                    &s.ffparams.iparams,
                    &s.x,
                    &s.charge,
                    &mut want,
                    &mut [[0.0; 3]; NUM_SHIFT_VECTORS],
                    Some(&Pbc::new(PbcType::Xyz, &b).unwrap()),
                    0.0,
                    &mut 0.0,
                    Flavor::ForcesAndVirialAndEnergy,
                )
                .unwrap();
                let got = on_card(device, &s, (PbcType::Xyz, &b), true, false);
                let what = format!("{f:?} {:?} {:?}", s.x, s.ffparams.iparams);
                let mut energy = energy;
                if let (F::Bonds, IParams::Harmonic { r_a, kr_a, .. }, true) =
                    (f, s.ffparams.iparams[0], s.x[0] == s.x[1])
                {
                    // Upstream leaves it out on processors only (F-162).
                    assert_eq!(energy, 0.0);
                    energy = 0.5 * kr_a * r_a * r_a;
                }
                let all = rms(&want);
                assert!(off(&want, &got.f) <= 5e-6 * all + 6e-5, "{what}: {want:?} {:?}", got.f);
                let e = got.term[f.index()];
                assert!((e - energy).abs() <= 3e-6 * energy.abs() + 1e-5, "{what}: {energy} {e}");
            }
        }
    });
}

#[test]
fn what_cannot_be_computed_is_refused() {
    let mut mtop = Mtop::default();
    assert!(!has_interactions(&mtop));
    let mut il = gmx_topology::InteractionLists::default();
    il[F::MorsePotential].iatoms = vec![0, 0, 1];
    mtop.intermolecular_ilist = Some(il.clone());
    assert!(!has_interactions(&mtop));
    il[F::LennardJones14].iatoms = vec![0, 0, 1];
    mtop.intermolecular_ilist = Some(il);
    assert!(has_interactions(&mtop));
    on_all(|device| {
        let mut g = Gen::new(3);
        let b = BOXES[0].1;
        let s = system(&mut g, &[F::Bonds, F::Angles], 3, &b, false);
        let mut card = GpuListed::new(device, &s.ffparams, EPSFAC).unwrap();
        let mut set = |top: &LocalTopology, functions: &[F], places: &[u32], n| {
            card.set_lists(top, functions, places, n)
        };
        set(&s.top, &[F::Bonds, F::Angles], &s.places, s.num_places).unwrap();
        let refused = |r| assert!(matches!(r, Err(GmxError::InvalidInput(_))), "{r:?}");
        refused(set(&s.top, &[F::MorsePotential], &s.places, s.num_places));
        refused(set(&s.top, &[F::Bonds], &s.places, s.num_places - 6));
        refused(set(&s.top, &[F::Bonds], &s.places[..1], s.num_places));
        for change in [
            |l: &mut Vec<i32>| l[0] = -1,
            |l: &mut Vec<i32>| l[0] = 99,
            // The parameters of an angle fit, those of nothing else.
            |l: &mut Vec<i32>| l[2] = -1,
            |l: &mut Vec<i32>| l.truncate(8),
        ] {
            let mut top = s.top.clone();
            change(&mut top.il[F::Bonds].iatoms);
            refused(set(&top, &[F::Bonds], &s.places, s.num_places));
        }
        let mut top = s.top.clone();
        top.il[F::ProperDihedrals].iatoms = vec![0, 0, 1, 2, 3];
        refused(set(&top, &[F::ProperDihedrals], &s.places, s.num_places));
        // Nothing is left after an error.
        let buffers = (device.buffer("x", 40).unwrap(), device.buffer("f", 40).unwrap());
        let mut stream = device.stream();
        let r = card.run(&mut stream, (PbcType::Xyz, &b), &buffers.0, &buffers.1, false);
        refused(r);
    });
}
