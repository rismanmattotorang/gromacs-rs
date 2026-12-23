// SPDX-License-Identifier: LGPL-2.1-or-later
//! The kernel with vector instructions against the reference kernel (T1), which has the list of
//! pairs of atoms.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::Matrix3;
use gmx_core::RVec;
use gmx_core::pbc::{PbcType, calc_shifts, max_cutoff2, put_atoms_in_box};
use gmx_nbnxm::cluster_list::{ClusterPairList, cluster_pair_list, cluster_pair_lists};
use gmx_nbnxm::constants::{
    CoulombType, InteractionConstants, LjPmeCombination, Modifier, NonbondedSettings, VdwType,
};
use gmx_nbnxm::grid::ClusterGrid;
use gmx_nbnxm::kernel_ref::{
    CoulombKernel, KernelAtoms, KernelOutput, LjParameters, ReferenceKernel, VdwKernel,
};
use gmx_nbnxm::kernel_simd::{CombinationRule, KernelBuffers, VectorKernel};
use gmx_nbnxm::pairlist::{SearchAtoms, atom_pair_list};
use gmx_nbnxm::tables::EwaldTables;
use gmx_parallel::Team;
use gmx_simd::Level;
use gmx_testkit::{Gen, boxes};
use gmx_topology::ListOfLists;

/// `6 C6`, `12 C12` of all pairs for a rule; three types, one without interactions.
fn matrix(g: &mut Gen, rule: CombinationRule) -> Vec<f32> {
    let sigma = [g.f32(0.25, 0.32), g.f32(0.28, 0.33), 0.3];
    let epsilon = [g.f32(0.2, 0.9), g.f32(0.1, 0.4), 0.0];
    let c = |sigma: f32, epsilon: f32| {
        let s6 = sigma.powi(6);
        (4.0 * epsilon * s6, 4.0 * epsilon * s6 * s6)
    };
    let mut out = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            let depth = (epsilon[i] * epsilon[j]).sqrt();
            let (c6, c12) = match rule {
                CombinationRule::LorentzBerthelot => c(0.5 * (sigma[i] + sigma[j]), depth),
                _ => {
                    let ((a6, a12), (b6, b12)) = (c(sigma[i], epsilon[i]), c(sigma[j], epsilon[j]));
                    // Not a rule when pairs of different types are stronger.
                    let more = if rule == CombinationRule::None && i != j { 1.2 } else { 1.0 };
                    (more * (a6 * b6).sqrt(), (a12 * b12).sqrt())
                }
            };
            out.extend([6.0 * c6, 12.0 * c12]);
        }
    }
    out
}

/// Molecules of three atoms on a jittered lattice, with their exclusions.
fn liquid(g: &mut Gen, b: &Matrix3, side: usize) -> (Vec<RVec>, ListOfLists) {
    let (mut x, mut ranges, mut elements) = (Vec::new(), vec![0], Vec::new());
    for m in 0..side.pow(3) {
        let c = [m % side, m / side % side, m / side / side];
        let cell = |d: usize| (c[d] as f32 + g.f32(0.35, 0.65)) / side as f32;
        let s: RVec = std::array::from_fn(cell);
        let o: RVec = std::array::from_fn(|d| (0..3).map(|k| s[k] * b[k][d]).sum());
        x.push(o);
        // The grid part of Lennard-Jones PME is the difference of large numbers at distances
        // much below that of a bond.
        for k in 0..2 {
            let bond = |d: usize| if d == (m + k) % 3 { 0.1 } else { g.f32(-0.04, 0.04) };
            let v: RVec = std::array::from_fn(bond);
            x.push(std::array::from_fn(|d| o[d] + v[d]));
        }
        for _ in 0..3 {
            elements.extend((0..3).map(|k| 3 * m as i32 + k));
            ranges.push(elements.len() as i32);
        }
    }
    (x, ListOfLists::new(ranges, elements).unwrap())
}

fn largest(f: &[RVec]) -> f32 {
    f.iter().flatten().fold(0.0, |m, v| m.max(v.abs()))
}

fn assert_close(
    got: &KernelOutput,
    want: &KernelOutput,
    shifts: &[RVec],
    charge: &[f32],
    energy: bool,
    what: &str,
) {
    let scale = largest(&want.f);
    for (i, (a, b)) in got.f.iter().zip(&want.f).enumerate() {
        for d in 0..3 {
            assert!((a[d] - b[d]).abs() <= 3e-5 * scale, "{what}: atom {i}: {a:?} {b:?} {scale}");
        }
    }
    // A pair can come with the opposite image, but its part of the virial is the same.
    let virial = |o: &KernelOutput, d: usize, e: usize| -> (f64, f64) {
        let parts = o.fshift.iter().zip(shifts).map(|(f, s)| f64::from(f[d]) * f64::from(s[e]));
        parts.fold((0.0, 0.0), |(sum, size), v| (sum + v, size + v.abs()))
    };
    for (d, e) in (0..9).map(|k| (k / 3, k % 3)) {
        let ((a, _), (b, size)) = (virial(got, d, e), virial(want, d, e));
        assert!((a - b).abs() <= 1e-4 * size.max(1.0), "{what}: virial {d} {e}: {a} {b} {size}");
    }
    if !energy {
        assert!(got.coulomb.iter().chain(&got.vdw).all(|v| *v == 0.0));
        return;
    }
    let n = got.num_energy_groups;
    // Coulomb energies are small differences of large sums: each charge has an energy of its
    // own, with the background or the surroundings.
    // The image is added to one atom or the other, which moves it by the last bit of its
    // position: energies differ by that times the force.
    let overlap = 100.0_f32.max(0.05 * scale);
    let own = 0.5 * 139.0 * charge.iter().map(|q| q * q).sum::<f32>();
    for (name, a, b, scale) in
        [("Coulomb", &got.coulomb, &want.coulomb, own), ("LJ", &got.vdw, &want.vdw, overlap)]
    {
        let scale = scale.max(b.iter().map(|v| v.abs()).sum());
        for i in 0..n {
            for j in i..n {
                // Pairs of two groups are in either place.
                let of =
                    |v: &[f32]| if i == j { v[i * n + j] } else { v[i * n + j] + v[j * n + i] };
                let (a, b) = (of(a), of(b));
                assert!((a - b).abs() <= 2e-5 * scale, "{what}: {name} {i} {j}: {a} {b} {scale}");
            }
        }
    }
}

#[test]
fn forces_and_energies_are_those_of_the_reference_kernel() {
    let mut g = Gen::new(0x4201);
    let mut rules = [0; 3];
    let mut half = 0;
    for round in 0..32 {
        let level = [Level::native(), Level::widest(), Level::widest(), Level::FOUR][round % 4];
        let b = match round % 3 {
            0 => boxes::rectangular(2.4, 2.6, 2.3),
            1 => boxes::rhombic_dodecahedron(2.6),
            _ => boxes::truncated_octahedron(2.7),
        };
        let (mut x, exclusions) = liquid(&mut g, &b, 6);
        let n = x.len();
        put_atoms_in_box(PbcType::Xyz, &b, &mut x, None).unwrap();
        let shifts = calc_shifts(&b);
        let wanted = g.pick(&[
            CombinationRule::Geometric,
            CombinationRule::LorentzBerthelot,
            CombinationRule::None,
        ]);
        let nbfp = matrix(&mut g, wanted);
        // Oxygen and hydrogen, all atoms, or anything.
        let mode = g.below(3);
        let atom_type: Vec<u32> = (0..n)
            .map(|i| match mode {
                0 => {
                    if i % 3 == 0 {
                        0
                    } else {
                        2
                    }
                }
                1 => (i % 2) as u32,
                _ => g.below(3) as u32,
            })
            .collect();
        let charge: Vec<f32> = (0..n)
            .map(|i| match (i % 3, mode) {
                (_, 2) if i % 5 < 3 => 0.0,
                (0, _) => -0.8,
                _ => 0.4,
            })
            .collect();
        let group: Vec<u16> = (0..n).map(|_| g.below(3) as u16).collect();
        let has_lj: Vec<bool> = atom_type.iter().map(|&t| t != 2).collect();
        let has_charge: Vec<bool> = charge.iter().map(|&q| q != 0.0).collect();
        let radius = max_cutoff2(PbcType::Xyz, &b).sqrt().min(1.12);

        let search =
            SearchAtoms { has_lj: &has_lj, has_charge: &has_charge, exclusions: &exclusions };
        let pairs = atom_pair_list(&x, PbcType::Xyz, &b, radius, &search).unwrap();
        for (coulomb_type, rcoulomb) in [
            (CoulombType::ReactionField, 0.9),
            (CoulombType::Ewald, 0.9),
            (CoulombType::Ewald, 1.05),
        ] {
            for (vdw_type, vdw_modifier) in [
                (VdwType::Cut, Modifier::None),
                (VdwType::Cut, Modifier::PotentialShift),
                (VdwType::Cut, Modifier::ForceSwitch),
                (VdwType::Cut, Modifier::PotentialSwitch),
                (VdwType::Pme, Modifier::PotentialShift),
            ] {
                let ic = InteractionConstants::new(&NonbondedSettings {
                    coulomb_type,
                    coulomb_modifier: Modifier::PotentialShift,
                    rcoulomb,
                    epsilon_r: 1.0,
                    epsilon_rf: 78.0,
                    // With the larger one the shift of excluded pairs is seen.
                    ewald_rtol: if round / 4 % 2 == 0 { 1e-5 } else { 1e-3 },
                    vdw_type,
                    vdw_modifier,
                    rvdw: 0.9,
                    rvdw_switch: 0.75,
                    ewald_rtol_lj: 1e-3,
                })
                .unwrap();
                let tables = EwaldTables::new(&ic, radius, 0.0, false).unwrap();
                let pme = (vdw_type == VdwType::Pme).then_some(LjPmeCombination::Geometric);
                let lj = LjParameters::new(nbfp.clone(), pme).unwrap();
                let reference = ReferenceKernel::new(&ic, &tables, &lj).unwrap();
                let kinds = (reference.coulomb_kernel(), reference.vdw_kernel());
                let kernel = VectorKernel::new(level, &ic, kinds, &lj)
                    .expect("this test needs vectors of 4, 8 or 16 numbers");
                if vdw_type == VdwType::Cut
                    && matches!(vdw_modifier, Modifier::None | Modifier::PotentialShift)
                {
                    assert_eq!(kernel.combination_rule(), wanted);
                    rules[wanted as usize] += 1;
                } else {
                    assert_eq!(kernel.combination_rule(), CombinationRule::None);
                }
                let size = kernel.j_cluster_size();
                let grid = ClusterGrid::new(&x, &b, size, &has_lj, &has_charge).unwrap();
                let mut list = Vec::new();
                cluster_pair_lists(
                    &grid,
                    PbcType::Xyz,
                    &b,
                    radius,
                    &exclusions,
                    &Team::default(),
                    &mut list,
                )
                .unwrap();
                half += list.iter().flat_map(ClusterPairList::i).filter(|e| e.half_lj).count();
                let atoms = kernel.atoms(&grid, &charge, &atom_type, &group).unwrap();
                for (energy, groups) in [(false, 1), (true, 1), (true, 3)] {
                    let mut want = KernelOutput::new(n, groups);
                    let of_atoms = KernelAtoms {
                        x: &x,
                        charge: &charge,
                        atom_type: &atom_type,
                        energy_group: &group,
                    };
                    reference.run(&pairs, &of_atoms, &shifts, energy, &mut want).unwrap();
                    let mut got = KernelOutput::new(n, groups);
                    let atoms = if groups == 1 {
                        kernel.atoms(&grid, &charge, &atom_type, &[]).unwrap()
                    } else {
                        atoms.clone()
                    };
                    kernel
                        .run(
                            &list,
                            &grid,
                            &atoms,
                            &shifts,
                            energy,
                            &Team::default(),
                            &mut KernelBuffers::default(),
                            &mut got,
                        )
                        .unwrap();
                    let what = format!(
                        "round {round}, {level:?}, {coulomb_type:?} {rcoulomb}, {vdw_type:?} \
                         {vdw_modifier:?}, {wanted:?}, atoms {mode}, energy {energy} {groups}"
                    );
                    assert_close(&got, &want, &shifts, &charge, energy, &what);
                }
            }
        }
    }
    assert!(rules.iter().all(|&r| r > 15) && half > 1000, "{rules:?} {half}");
}

#[test]
fn kernels_that_do_not_exist_are_not_made() {
    let mut g = Gen::new(0x4202);
    let ic = InteractionConstants::new(&NonbondedSettings {
        coulomb_type: CoulombType::ReactionField,
        coulomb_modifier: Modifier::PotentialShift,
        rcoulomb: 0.9,
        epsilon_r: 1.0,
        epsilon_rf: 0.0,
        ewald_rtol: 1e-5,
        vdw_type: VdwType::Cut,
        vdw_modifier: Modifier::PotentialShift,
        rvdw: 0.9,
        rvdw_switch: 0.0,
        ewald_rtol_lj: 1e-3,
    })
    .unwrap();
    let lj = LjParameters::new(matrix(&mut g, CombinationRule::Geometric), None).unwrap();
    let new = |level, vdw| VectorKernel::new(level, &ic, (CoulombKernel::ReactionField, vdw), &lj);
    assert!(new(Level::SCALAR, VdwKernel::Cut).is_none());
    assert!(new(Level::native(), VdwKernel::EwaldLorentzBerthelot).is_none());

    // Lists, clusters and atoms of another system.
    let kernel = new(Level::native(), VdwKernel::Cut).unwrap();
    let b = boxes::rectangular(3.0, 3.0, 3.0);
    let system = |n: usize| {
        let mut g = Gen::new(7);
        let x: Vec<RVec> = (0..n).map(|_| g.point(0.0, 3.0)).collect();
        let yes = vec![true; n];
        let grid = ClusterGrid::new(&x, &b, kernel.j_cluster_size(), &yes, &yes).unwrap();
        let none = ListOfLists::new(vec![0; n + 1], vec![]).unwrap();
        let mut list = Vec::new();
        cluster_pair_lists(&grid, PbcType::Xyz, &b, 1.0, &none, &Team::default(), &mut list)
            .unwrap();
        let atoms = kernel.atoms(&grid, &vec![0.1; n], &vec![0; n], &[]).unwrap();
        (grid, list, atoms)
    };
    let (one, other) = (system(100), system(300));
    let shifts = calc_shifts(&b);
    // A kernel with fewer types.
    let few = LjParameters::new(vec![0.01, 1e-5], None).unwrap();
    let kinds = (CoulombKernel::ReactionField, VdwKernel::Cut);
    let few = VectorKernel::new(Level::native(), &ic, kinds, &few).unwrap();
    let mut out = KernelOutput::new(100, 1);
    assert!(
        few.run(
            &one.1,
            &one.0,
            &one.2,
            &shifts,
            true,
            &Team::default(),
            &mut KernelBuffers::default(),
            &mut out
        )
        .is_err()
    );
    let run = |grid, list: &Vec<_>, atoms, n| {
        let mut buffers = KernelBuffers::default();
        let mut out = KernelOutput::new(n, 1);
        kernel.run(list, grid, atoms, &shifts, true, &Team::default(), &mut buffers, &mut out)
    };
    assert!(run(&one.0, &one.1, &one.2, 100).is_ok());
    assert!(run(&one.0, &other.1, &one.2, 100).is_err());
    assert!(run(&one.0, &one.1, &other.2, 100).is_err());
    assert!(run(&one.0, &one.1, &one.2, 99).is_err());
    assert!(kernel.atoms(&one.0, &[0.1; 100], &[3; 100], &[]).is_err());
    assert!(kernel.atoms(&one.0, &[0.1; 99], &[0; 100], &[]).is_err());
    assert!(kernel.atoms(&one.0, &[0.1; 100], &[0; 100], &[0; 3]).is_err());
}

/// One pair of types that repel each other with both parameters is no reason to take a rule
/// that has the square of them right (F-157).
#[test]
fn negative_parameters_keep_their_sign() {
    let b = boxes::rectangular(3.0, 3.0, 3.0);
    let x = [[1.0, 1.0, 1.0], [1.35, 1.0, 1.0]];
    let shifts = calc_shifts(&b);
    let settings = NonbondedSettings {
        coulomb_type: CoulombType::Ewald,
        coulomb_modifier: Modifier::PotentialShift,
        rcoulomb: 0.9,
        epsilon_r: 1.0,
        epsilon_rf: 0.0,
        ewald_rtol: 1e-5,
        vdw_type: VdwType::Cut,
        vdw_modifier: Modifier::PotentialShift,
        rvdw: 0.9,
        rvdw_switch: 0.0,
        ewald_rtol_lj: 1e-3,
    };
    let ic = InteractionConstants::new(&settings).unwrap();
    let tables = EwaldTables::new(&ic, 1.0, 0.0, false).unwrap();
    let (c6, c12) = (6.0 * 6.2e-3, 12.0 * 9.7e-6);
    for (own, cross) in [(c6, -c6), (-c6, c6), (-c6, -c6)] {
        let nbfp = vec![own, c12, cross, c12, cross, c12, c6, c12];
        let lj = LjParameters::new(nbfp, None).unwrap();
        let reference = ReferenceKernel::new(&ic, &tables, &lj).unwrap();
        let kinds = (reference.coulomb_kernel(), reference.vdw_kernel());
        let none = ListOfLists::new(vec![0; 3], vec![]).unwrap();
        let search = SearchAtoms { has_lj: &[true; 2], has_charge: &[false; 2], exclusions: &none };
        let pairs = atom_pair_list(&x, PbcType::Xyz, &b, 1.0, &search).unwrap();
        let atoms =
            KernelAtoms { x: &x, charge: &[0.0; 2], atom_type: &[0, 1], energy_group: &[0; 2] };
        let mut want = KernelOutput::new(2, 1);
        reference.run(&pairs, &atoms, &shifts, true, &mut want).unwrap();

        for level in [Level::native(), Level::widest(), Level::FOUR] {
            let kernel = VectorKernel::new(level, &ic, kinds, &lj).unwrap();
            assert_eq!(kernel.combination_rule(), CombinationRule::None);
            let grid =
                ClusterGrid::new(&x, &b, kernel.j_cluster_size(), &[true; 2], &[false; 2]).unwrap();
            let mut list = Vec::new();
            cluster_pair_lists(&grid, PbcType::Xyz, &b, 1.0, &none, &Team::default(), &mut list)
                .unwrap();
            let atoms = kernel.atoms(&grid, &[0.0; 2], &[0, 1], &[]).unwrap();
            let mut got = KernelOutput::new(2, 1);
            kernel
                .run(
                    &list,
                    &grid,
                    &atoms,
                    &shifts,
                    true,
                    &Team::default(),
                    &mut KernelBuffers::default(),
                    &mut got,
                )
                .unwrap();
            assert!((got.f[0][0] - want.f[0][0]).abs() < 1e-5 * want.f[0][0].abs());
            assert!((got.vdw[0] - want.vdw[0]).abs() < 1e-5 * want.vdw[0].abs());
            // The repulsive pair: more than 100 kJ/mol/nm, away from the other atom.
            assert_eq!(cross < 0.0, want.f[0][0] < -100.0);
        }
    }
}

/// The parts of a list are the list, and no bit of what comes out of them depends on the number
/// of threads (C6).
#[test]
fn threads_change_nothing() {
    let mut g = Gen::new(0x4401);
    let ic = InteractionConstants::new(&NonbondedSettings {
        coulomb_type: CoulombType::Ewald,
        coulomb_modifier: Modifier::PotentialShift,
        rcoulomb: 0.9,
        epsilon_r: 1.0,
        epsilon_rf: 0.0,
        ewald_rtol: 1e-5,
        vdw_type: VdwType::Cut,
        vdw_modifier: Modifier::PotentialShift,
        rvdw: 0.9,
        rvdw_switch: 0.0,
        ewald_rtol_lj: 1e-3,
    })
    .unwrap();
    let lj = LjParameters::new(matrix(&mut g, CombinationRule::Geometric), None).unwrap();
    let kinds = (CoulombKernel::Table, VdwKernel::Cut);
    let teams = [1, 2, 3, 7].map(|n| Team::new(n).unwrap());
    // The same buffers for all, so that something left in them would be seen.
    let mut buffers = KernelBuffers::default();
    for (level, n) in [
        (Level::native(), 6000),
        (Level::widest(), 5000),
        (Level::FOUR, 3000),
        (Level::widest(), 700),
    ] {
        let b = boxes::rectangular(4.0, 3.0, 5.0);
        let x: Vec<RVec> =
            (0..n).map(|_| [g.f32(0.0, 4.0), g.f32(0.0, 3.0), g.f32(0.0, 5.0)]).collect();
        let shifts = calc_shifts(&b);
        let yes = vec![true; n];
        let kernel = VectorKernel::new(level, &ic, kinds, &lj).unwrap();
        let grid = ClusterGrid::new(&x, &b, kernel.j_cluster_size(), &yes, &yes).unwrap();
        let ranges = (0..=n as i32).map(|i| i.min(n as i32)).collect();
        let none = ListOfLists::new(ranges, (0..n as i32).collect()).unwrap();
        let mut whole = ClusterPairList::default();
        cluster_pair_list(&grid, PbcType::Xyz, &b, 1.1, &none, &mut whole).unwrap();
        let charge: Vec<f32> = (0..n).map(|_| g.f32(-0.8, 0.8)).collect();
        let types: Vec<u32> = (0..n).map(|_| g.below(3) as u32).collect();
        let group: Vec<u16> = (0..n).map(|_| g.below(2) as u16).collect();
        for groups in [1, 2] {
            let group = if groups == 1 { &[] } else { &group[..] };
            let atoms = kernel.atoms(&grid, &charge, &types, group).unwrap();
            let mut outputs = Vec::new();
            for team in &teams {
                let (mut lists, mut inner) = (Vec::new(), Vec::new());
                cluster_pair_lists(&grid, PbcType::Xyz, &b, 1.1, &none, team, &mut lists).unwrap();
                assert_eq!(lists.len(), (grid.boxes().len() / 256).max(1), "{n} atoms");
                let mut j = Vec::new();
                let mut i = Vec::new();
                for list in &lists {
                    let start = j.len() as u32;
                    j.extend_from_slice(list.j());
                    i.extend(list.i().iter().map(|e| {
                        let mut e = *e;
                        e.j_start += start;
                        e.j_end += start;
                        e
                    }));
                }
                assert!(i == whole.i() && j == whole.j(), "{n} atoms");
                kernel.prune(&lists, &grid, &shifts, 0.95, team, &mut inner).unwrap();
                let mut out = KernelOutput::new(n, groups);
                for list in [&lists, &inner] {
                    kernel
                        .run(list, &grid, &atoms, &shifts, true, team, &mut buffers, &mut out)
                        .unwrap();
                }
                outputs.push(out);
            }
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            for out in &outputs[1..] {
                let first = &outputs[0];
                assert_eq!(bits(out.f.as_flattened()), bits(first.f.as_flattened()));
                assert_eq!(bits(out.fshift.as_flattened()), bits(first.fshift.as_flattened()));
                assert_eq!(bits(&out.coulomb), bits(&first.coulomb));
                assert_eq!(bits(&out.vdw), bits(&first.vdw));
            }
            // Against the list in one part.
            let mut one = KernelOutput::new(n, groups);
            for _ in 0..2 {
                kernel
                    .run(
                        std::slice::from_ref(&whole),
                        &grid,
                        &atoms,
                        &shifts,
                        true,
                        &teams[1],
                        &mut buffers,
                        &mut one,
                    )
                    .unwrap();
            }
            for (a, b) in one.f.as_flattened().iter().zip(outputs[0].f.as_flattened()) {
                assert!((a - b).abs() <= 1e-5 * a.abs() + 0.5, "{a} {b}");
            }
            for (a, b) in one.coulomb.iter().zip(&outputs[0].coulomb) {
                assert!((a - b).abs() <= 1e-6 * a.abs(), "{a} {b}");
            }
        }
    }
}
