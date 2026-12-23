// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties of the list of pairs for graphics cards and its plain kernel, without the oracle.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, PbcType, calc_shifts, max_cutoff2, put_atoms_in_box};
use gmx_core::{GmxError, RVec};
use gmx_nbnxm::constants::{
    CoulombType, InteractionConstants, Modifier, NonbondedSettings, VdwType,
};
use gmx_nbnxm::grid::FILLER;
use gmx_nbnxm::kernel_gpu_ref::GpuReferenceKernel;
use gmx_nbnxm::kernel_ref::{KernelAtoms, KernelOutput, LjParameters, ReferenceKernel};
use gmx_nbnxm::super_grid::{BIN, CLUSTER, CLUSTERS_PER_BIN, SuperClusterGrid};
use gmx_nbnxm::super_list::{GROUP, HALF, SuperClusterPairList, super_cluster_pair_list};
use gmx_nbnxm::{EwaldTables, SearchAtoms, atom_pair_list};
use gmx_parallel::Team;
use gmx_testkit::{Gen, boxes};
use gmx_topology::ListOfLists;

/// Molecules of three atoms, which exclude each other.
fn molecules(n: usize) -> ListOfLists {
    let (mut ranges, mut elements) = (vec![0], Vec::new());
    for i in 0..n {
        elements.extend((i / 3 * 3..(i / 3 * 3 + 3).min(n)).map(|j| j as i32));
        ranges.push(elements.len() as i32);
    }
    ListOfLists::new(ranges, elements).unwrap()
}

/// Pairs of atoms with the shift of the first one, and whether they interact.
fn atom_pairs(
    grid: &SuperClusterGrid,
    list: &SuperClusterPairList,
) -> Vec<((u32, u32, u32), bool)> {
    let mut out = Vec::new();
    for e in list.bins() {
        for group in &list.groups()[e.start as usize..e.end as usize] {
            assert_eq!(group.halves[0].pairs, group.halves[1].pairs);
            for bit in (0..GROUP * CLUSTERS_PER_BIN).filter(|b| group.halves[0].pairs >> b & 1 == 1)
            {
                let ci = e.bin as usize * CLUSTERS_PER_BIN + bit % CLUSTERS_PER_BIN;
                let cj = group.clusters[bit / CLUSTERS_PER_BIN] as usize;
                for (i, j) in (0..CLUSTER).flat_map(|i| (0..CLUSTER).map(move |j| (i, j))) {
                    let half = group.halves[j / HALF].exclusions as usize;
                    let bits = list.exclusions()[half].0[j % HALF * CLUSTER + i];
                    let (pi, pj) = (ci * CLUSTER + i, cj * CLUSTER + j);
                    let own = e.shift as usize == CENTRAL_SHIFT_INDEX && pi >= pj;
                    let (a, b) = (grid.atoms()[pi], grid.atoms()[pj]);
                    if own {
                        assert!(ci != cj || bits >> bit & 1 == 0, "a pair is there twice");
                    }
                    if a != FILLER && b != FILLER && !(own && ci == cj) {
                        out.push(((a, b, e.shift), bits >> bit & 1 == 1));
                    }
                }
            }
        }
    }
    out
}

#[test]
fn every_pair_inside_the_radius_is_there_once() {
    let mut g = Gen::new(0x5201);
    let (mut inside, mut excluded) = (0, 0);
    for round in 0..200 {
        let b = match g.below(3) {
            0 => boxes::random(&mut g, 0.5),
            1 => boxes::truncated_octahedron(g.f32(1.5, 4.0)),
            _ => boxes::rectangular(g.f32(1.0, 4.0), g.f32(1.0, 4.0), g.f32(1.0, 4.0)),
        };
        let n = g.int(1, 400) as usize;
        let mut x = g.points_around(&b, n);
        put_atoms_in_box(PbcType::Xyz, &b, &mut x, None).unwrap();
        let radius = max_cutoff2(PbcType::Xyz, &b).sqrt() * g.pick(&[0.3, 0.7, 0.99]);
        let exclusions = molecules(n);
        let grid = SuperClusterGrid::new(&x, &vec![0.0; n], &b).unwrap();
        for (atom, &place) in grid.places().iter().enumerate() {
            assert_eq!(grid.atoms()[place as usize] as usize, atom);
        }
        let mut list = SuperClusterPairList::default();
        let cut = (g.pick(&[1, 2, 5]), g.pick(&[0, 300]));
        let team = Team::default();
        super_cluster_pair_list(
            &grid,
            PbcType::Xyz,
            &b,
            radius,
            &exclusions,
            cut,
            &team,
            &mut list,
        )
        .unwrap();

        // The pair of a list without clusters, whichever atom is shifted.
        let key = |i: u32, j: u32, shift: u32| {
            let back = 2 * CENTRAL_SHIFT_INDEX as u32 - shift;
            if i < j { (i, j, shift) } else { (j, i, back) }
        };
        let mut found = BTreeMap::new();
        for ((i, j, shift), interacts) in atom_pairs(&grid, &list) {
            if i != j {
                let again = found.insert(key(i, j, shift), interacts);
                assert_eq!(again, None, "round {round}: {i} {j} {shift} is there twice");
            }
        }
        let yes = vec![true; n];
        let atoms = SearchAtoms { has_lj: &yes, has_charge: &yes, exclusions: &exclusions };
        let want = atom_pair_list(&x, PbcType::Xyz, &b, radius, &atoms).unwrap();
        for e in &want.i {
            for j in &want.j[e.j_start as usize..e.j_end as usize] {
                if e.cluster == j.cluster {
                    continue;
                }
                let got = found.get(&key(e.cluster, j.cluster, e.shift));
                assert_eq!(got, Some(&(j.interacts != 0)), "round {round}: {e:?} {j:?}");
                inside += 1;
                excluded += usize::from(j.interacts == 0);
            }
        }
    }
    assert!(inside > 50_000 && excluded > 1000, "{inside} {excluded}");
}

fn settings(coulomb_type: CoulombType, rc: f32) -> NonbondedSettings {
    NonbondedSettings {
        coulomb_type,
        coulomb_modifier: Modifier::PotentialShift,
        rcoulomb: rc,
        epsilon_r: 1.0,
        epsilon_rf: 0.0,
        ewald_rtol: 1e-5,
        vdw_type: VdwType::Cut,
        vdw_modifier: Modifier::PotentialShift,
        rvdw: rc,
        rvdw_switch: 0.0,
        ewald_rtol_lj: 1e-3,
    }
}

/// The kernel for processors with a list of atoms gives the same forces and energies.
#[test]
fn the_kernel_agrees_with_the_one_for_atoms() {
    let mut g = Gen::new(0x5202);
    let b = boxes::rectangular(2.6, 2.7, 2.8);
    let shifts = calc_shifts(&b);
    for round in 0..40 {
        // Three atoms near each point of a lattice, so that no two molecules are too close.
        let mut x: Vec<RVec> = Vec::new();
        for k in 0..216 {
            let p = [k / 36, k / 6 % 6, k % 6].map(|v| v as f32 * 0.43 + 0.1);
            for _ in 0..3 {
                x.push(p.map(|v| v + g.f32(-0.06, 0.06)));
            }
        }
        let n = x.len();
        let kind = [CoulombType::ReactionField, CoulombType::Ewald][round % 2];
        let ic = InteractionConstants::new(&settings(kind, 0.9)).unwrap();
        let tables = EwaldTables::new(&ic, 1.0, 0.0, false).unwrap();
        // One type, and that of places without an atom.
        let mut nbfp = vec![0.0; 8];
        nbfp[..2].copy_from_slice(&[0.0157, 3.16e-5]);
        let lj = LjParameters::new(nbfp, None).unwrap();
        let charge: Vec<f32> = (0..n).map(|i| [-0.8, 0.4, 0.4][i % 3]).collect();
        let types = vec![0_u32; n];
        let exclusions = molecules(n);

        let grid = SuperClusterGrid::new(&x, &charge, &b).unwrap();
        let mut list = SuperClusterPairList::default();
        let team = Team::default();
        super_cluster_pair_list(
            &grid,
            PbcType::Xyz,
            &b,
            1.0,
            &exclusions,
            (3, 500),
            &team,
            &mut list,
        )
        .unwrap();
        let mut out = KernelOutput::new(grid.atoms().len(), 1);
        let kernel = GpuReferenceKernel::new(&ic, &tables, &lj).unwrap();
        kernel.run(&list, &grid, &grid.sorted(&types, 1), &shifts, true, &mut out).unwrap();

        let yes = vec![true; n];
        let atoms = SearchAtoms { has_lj: &yes, has_charge: &yes, exclusions: &exclusions };
        let pairs = atom_pair_list(&x, PbcType::Xyz, &b, 1.0, &atoms).unwrap();
        let mut want = KernelOutput::new(n, 1);
        let atoms = KernelAtoms { x: &x, charge: &charge, atom_type: &types, energy_group: &[] };
        let reference = ReferenceKernel::new(&ic, &tables, &lj).unwrap();
        reference.run(&pairs, &atoms, &shifts, true, &mut want).unwrap();

        let scale = want.f.iter().flatten().fold(0.0_f32, |m, v| m.max(v.abs()));
        for (atom, want) in want.f.iter().enumerate() {
            let got = out.f[grid.places()[atom] as usize];
            for d in 0..3 {
                assert!((got[d] - want[d]).abs() < 3e-6 * scale, "round {round}: atom {atom}");
            }
        }
        assert!((out.vdw[0] - want.vdw[0]).abs() < 2e-5 * want.vdw[0].abs().max(1000.0));
        let self_energy = 216.0 * 0.96 * 138.9 * 1.2;
        assert!(
            (out.coulomb[0] - want.coulomb[0]).abs() < 1e-5 * self_energy,
            "round {round}: {} {}",
            out.coulomb[0],
            want.coulomb[0]
        );
    }
}

/// Two atoms at exactly the cut-off do not interact, as in the kernels for processors.
#[test]
fn the_cut_off_does_not_belong_to_the_range() {
    let b = boxes::rectangular(2.6, 2.7, 2.8);
    // The force of a reaction field may end at the cut-off anyway, that of Ewald does not.
    let ic = InteractionConstants::new(&settings(CoulombType::Ewald, 0.75)).unwrap();
    let tables = EwaldTables::new(&ic, 1.0, 0.0, false).unwrap();
    let mut nbfp = vec![0.0; 8];
    nbfp[..2].copy_from_slice(&[0.0157, 3.16e-5]);
    let lj = LjParameters::new(nbfp, None).unwrap();
    let forces = |second: f32| {
        let (x, charge) = ([[0.5, 1.0, 1.0], [second, 1.0, 1.0]], [0.4, -0.4]);
        let exclusions = ListOfLists::new(vec![0, 1, 2], vec![0, 1]).unwrap();
        let grid = SuperClusterGrid::new(&x, &charge, &b).unwrap();
        let mut list = SuperClusterPairList::default();
        let (size, team) = ((1, 0), Team::default());
        super_cluster_pair_list(&grid, PbcType::Xyz, &b, 1.0, &exclusions, size, &team, &mut list)
            .unwrap();
        let mut out = KernelOutput::new(grid.atoms().len(), 1);
        let kernel = GpuReferenceKernel::new(&ic, &tables, &lj).unwrap();
        let types = grid.sorted(&[0, 0], 1);
        kernel.run(&list, &grid, &types, &calc_shifts(&b), true, &mut out).unwrap();
        out.f[grid.places()[0] as usize][0]
    };
    assert_eq!(forces(1.25), 0.0);
    assert!(forces(1.249).abs() > 0.1);
}

#[test]
fn the_list_does_not_depend_on_the_threads() {
    let mut g = Gen::new(0x5203);
    let b = boxes::rectangular(4.0, 5.0, 6.0);
    let mut x = g.points_around(&b, 6000);
    put_atoms_in_box(PbcType::Xyz, &b, &mut x, None).unwrap();
    let grid = SuperClusterGrid::new(&x, &vec![0.0; 6000], &b).unwrap();
    let make = |threads: usize, parts: usize| {
        let mut list = SuperClusterPairList::default();
        let team = Team::new(threads).unwrap();
        let of = molecules(6000);
        super_cluster_pair_list(&grid, PbcType::Xyz, &b, 1.1, &of, (parts, 1000), &team, &mut list)
            .unwrap();
        list
    };
    let one = make(1, 6);
    assert_eq!(one, make(2, 6));
    assert_eq!(one, make(4, 6));
    // Other parts have the same pairs in another order.
    assert_eq!(one.num_pairs(), make(1, 1).num_pairs());
    assert!(one.bins().len() > grid.num_bins());
    let sizes: Vec<u32> = one.bins().iter().map(|e| e.end - e.start).collect();
    let average = (one.groups().len() / one.bins().len()) as u32;
    assert!(sizes.windows(2).all(|w| w[0] >= w[1] || w[0] >= 2 * average));
}

#[test]
fn input_without_a_meaning_is_refused() {
    let b = boxes::rectangular(3.0, 3.0, 3.0);
    let x = vec![[1.0, 1.0, 1.0]; 2];
    let invalid = |r: Result<(), GmxError>| assert!(matches!(r, Err(GmxError::InvalidInput(_))));
    invalid(SuperClusterGrid::new(&x, &[0.0], &b).map(drop));
    invalid(SuperClusterGrid::new(&[[f32::NAN; 3]], &[0.0], &b).map(drop));
    invalid(SuperClusterGrid::new(&x, &[0.0; 2], &[[f32::INFINITY; 3]; 3]).map(drop));
    let grid = SuperClusterGrid::new(&x, &[0.0; 2], &b).unwrap();
    assert_eq!((grid.num_bins(), grid.atoms().len()), (1, BIN));
    let team = Team::default();
    let mut list = SuperClusterPairList::default();
    let mut make = |pbc: PbcType, radius: f32, n: usize, parts: usize| {
        let of = molecules(n);
        super_cluster_pair_list(&grid, pbc, &b, radius, &of, (parts, 0), &team, &mut list)
    };
    invalid(make(PbcType::Xyz, 0.0, 2, 1));
    invalid(make(PbcType::Xyz, f32::NAN, 2, 1));
    invalid(make(PbcType::Xyz, 1.6, 2, 1));
    invalid(make(PbcType::Xyz, 1.0, 3, 1));
    invalid(make(PbcType::Xyz, 1.0, 2, 0));
    assert!(matches!(make(PbcType::Screw, 1.0, 2, 1), Err(GmxError::NotImplemented(_))));
    make(PbcType::Xyz, 1.0, 2, 1).unwrap();

    let empty = SuperClusterGrid::new(&[], &[], &b).unwrap();
    let mut none = SuperClusterPairList::default();
    super_cluster_pair_list(
        &empty,
        PbcType::Xyz,
        &b,
        1.0,
        &molecules(0),
        (4, 10),
        &team,
        &mut none,
    )
    .unwrap();
    assert!(none.bins().is_empty() && none.groups().is_empty());

    // The kernel.
    let mut s = settings(CoulombType::Ewald, 0.9);
    let ic = InteractionConstants::new(&s).unwrap();
    let tables = EwaldTables::new(&ic, 1.0, 0.0, false).unwrap();
    let lj = LjParameters::new(vec![0.0; 8], None).unwrap();
    invalid(GpuReferenceKernel::new(&ic, &EwaldTables::default(), &lj).map(drop));
    let kernel = GpuReferenceKernel::new(&ic, &tables, &lj).unwrap();
    let mut out = KernelOutput::new(BIN, 1);
    let shifts = calc_shifts(&b);
    kernel.run(&list, &grid, &[1; BIN], &shifts, false, &mut out).unwrap();
    invalid(kernel.run(&list, &grid, &[2; BIN], &shifts, false, &mut out));
    invalid(kernel.run(&list, &grid, &[1; 3], &shifts, false, &mut out));
    invalid(kernel.run(&list, &empty, &[], &shifts, false, &mut KernelOutput::new(0, 1)));
    s.vdw_modifier = Modifier::ForceSwitch;
    s.rvdw_switch = 0.8;
    let switched = InteractionConstants::new(&s).unwrap();
    let refused = GpuReferenceKernel::new(&switched, &tables, &lj);
    assert!(matches!(refused, Err(GmxError::NotImplemented(_))));
}
