// SPDX-License-Identifier: LGPL-2.1-or-later
//! Clusters of atoms and the list of their pairs against upstream (T0).
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::pbc::{PbcType, calc_shifts, max_cutoff2, put_atoms_in_box};
use gmx_nbnxm::cluster_list::{ClusterPairList, cluster_pair_list};
use gmx_nbnxm::constants::{
    CoulombType, InteractionConstants, Modifier, NonbondedSettings, VdwType,
};
use gmx_nbnxm::grid::{ClusterGrid, FILLER};
use gmx_nbnxm::kernel_ref::{CoulombKernel, INTERACTION_MASK_ALL, LjParameters, VdwKernel};
use gmx_nbnxm::kernel_simd::{Level, VectorKernel};
use gmx_oracle::clusters::{self, Kernel};
use gmx_parallel::Team;
use gmx_testkit::{Gen, boxes};
use gmx_topology::ListOfLists;

/// Symmetric exclusions, near in index as in molecules or anywhere.
fn random_exclusions(g: &mut Gen, n: usize) -> ListOfLists {
    let mut lists: Vec<Vec<i32>> = (0..n).map(|i| vec![i as i32]).collect();
    for i in 0..n {
        for _ in 0..g.below(4) {
            let j = if g.chance(0.7) {
                (i + g.below(5) as usize) % n
            } else {
                g.below(n as u64) as usize
            };
            lists[i].push(j as i32);
            lists[j].push(i as i32);
        }
    }
    let (mut ranges, mut elements) = (vec![0], Vec::new());
    for mut list in lists {
        list.sort_unstable();
        list.dedup();
        elements.extend(list);
        ranges.push(elements.len() as i32);
    }
    ListOfLists::new(ranges, elements).unwrap()
}

type Entries = (Vec<[i32; 4]>, Vec<[u32; 2]>);

/// The list as upstream has it.
fn entries(list: &ClusterPairList) -> Entries {
    let i = list.i().iter().map(|e| {
        let flags =
            i32::from(e.do_lj) << 7 | i32::from(e.half_lj) << 8 | i32::from(e.do_coulomb) << 9;
        [e.cluster as i32, e.shift as i32 | flags, e.j_start as i32, e.j_end as i32]
    });
    (i.collect(), list.j().iter().map(|e| [e.cluster, e.interacts]).collect())
}

/// Dynamic pruning: the part of a list that is in range after atoms have moved.
#[test]
fn pruned_lists_are_those_of_upstream() {
    let mut g = Gen::new(0x4102);
    let (mut lists, mut before, mut after, mut empty) = (0, 0, 0, 0);
    for round in 0..600 {
        let b = match g.below(3) {
            0 => boxes::random(&mut g, 0.5),
            1 => boxes::truncated_octahedron(g.f32(1.0, 4.0)),
            _ => boxes::rectangular(g.f32(1.0, 5.0), g.f32(1.0, 5.0), g.f32(1.0, 5.0)),
        };
        let n = g.pick(&[1, 7, 40, 200, 700]) + g.below(20) as usize;
        let mut x = g.points_around(&b, n);
        put_atoms_in_box(PbcType::Xyz, &b, &mut x, None).unwrap();
        let radius = max_cutoff2(PbcType::Xyz, &b).sqrt().min(2.0) * g.pick(&[0.3, 0.6, 0.99]);
        let inner = radius * g.pick(&[0.05, 0.7, 0.9, 1.0]);
        let exclusions = random_exclusions(&mut g, n);
        let yes = vec![true; n];
        let step = g.pick(&[0.0, 0.02, 0.2]);
        let mut moved = x.clone();
        moved.iter_mut().flatten().for_each(|v| *v += g.f32(-step, step));

        for level in [Level::native(), Level::widest(), Level::FOUR] {
            // The layout of upstream's kernels depends on the vectors it was built for:
            // the one that has j-clusters of this level's size is asked for.
            let size = level.width().min(8);
            let excl = (&exclusions.ranges[..], &exclusions.elements[..]);
            let pruning = Some((inner, &moved[..]));
            let kernels = if size == 8 {
                vec![Kernel::Simd2xNN, Kernel::Simd4xN]
            } else {
                vec![Kernel::Plain]
            };
            let mut want = None;
            for kernel in kernels {
                let flags = vec![3; n];
                want = clusters::pairs(kernel, 0, &b, &x, &flags, excl, radius, pruning)
                    .unwrap()
                    .filter(|w| w.j_size == size);
                if want.is_some() {
                    break;
                }
            }
            let Some(want) = want else { continue };
            let vector = kernel_of(level);
            let mut grid = ClusterGrid::new(&x, &b, want.j_size, &yes, &yes).unwrap();
            let mut outer = [ClusterPairList::default()];
            let list = &mut outer[0];
            cluster_pair_list(&grid, PbcType::Xyz, &b, radius, &exclusions, list).unwrap();
            grid.set_positions(&moved).unwrap();
            // What is in the list before does not matter.
            let mut got = outer.to_vec();
            let team = Team::default();
            vector.prune(&outer, &grid, &calc_shifts(&b), inner, &team, &mut got).unwrap();
            let ([outer], [got]) = (outer, <[_; 1]>::try_from(got).unwrap());
            assert_eq!(entries(&got), (want.i, want.j), "round {round}, {level:?}, {n} atoms");
            lists += 1;
            before += outer.j().len();
            after += got.j().len();
            empty += usize::from(got.i().len() < outer.i().len());
        }
    }
    eprintln!("{lists} lists, {before} pairs before and {after} after pruning");
    assert!(lists >= 600 && after > 10_000 && 2 * after < 3 * before && empty > 100);
}

/// A kernel, of which only the pruning is used.
fn kernel_of(level: Level) -> VectorKernel {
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
    let lj = LjParameters::new(vec![0.01, 1e-5], None).unwrap();
    let kinds = (CoulombKernel::ReactionField, VdwKernel::Cut);
    VectorKernel::new(level, &ic, kinds, &lj).unwrap()
}

#[test]
fn clusters_and_pairs_are_those_of_upstream() {
    let mut g = Gen::new(0x4101);
    let (mut lists, mut pairs, mut masked, mut half, mut wide, mut second_grid) =
        (0, 0, 0, 0, 0, 0);
    for round in 0..1500 {
        let mut b = match g.below(4) {
            0 => boxes::random(&mut g, 0.5),
            1 => boxes::rhombic_dodecahedron(g.f32(1.0, 5.0)),
            2 => boxes::truncated_octahedron(g.f32(1.0, 5.0)),
            _ => boxes::rectangular(g.f32(1.0, 6.0), g.f32(1.0, 6.0), g.f32(1.0, 6.0)),
        };
        let mut pbc_type = g.pick(&[PbcType::Xyz, PbcType::Xyz, PbcType::XY, PbcType::No]);
        if pbc_type == PbcType::XY && (b[2][0] != 0.0 || b[2][1] != 0.0) {
            pbc_type = PbcType::Xyz;
        }
        let n = g.pick(&[1, 7, 40, 200, 700]) + g.below(20) as usize;
        let mut x = g.points_around(&b, n);
        let part = g.pick(&[1.0, 1.0, 0.5, 0.1]);
        if part < 1.0 {
            x.iter_mut().flatten().for_each(|v| *v = (v.abs() * part).min(part));
            second_grid += 1;
        }
        if pbc_type == PbcType::No {
            for d in 0..3 {
                b[d] = std::array::from_fn(|k| if k == d { b[d][d] } else { 0.0 });
            }
        }
        if g.chance(0.1) {
            // Equal coordinates, zeros of both signs.
            for x in &mut x {
                if g.chance(0.5) {
                    x[2] = g.pick(&[0.0, -0.0, 0.5]);
                }
            }
        }
        // In every direction: upstream counts atoms outside of the box in memory that is not
        // theirs.
        put_atoms_in_box(PbcType::Xyz, &b, &mut x, None).unwrap();
        let longest = max_cutoff2(pbc_type, &b).sqrt().min(3.0);
        let radius = longest * g.pick(&[0.05, 0.3, 0.6, 0.9, 0.999]);
        let exclusions = random_exclusions(&mut g, n);
        let share = g.pick(&[0.0, 0.33, 1.0]);
        let has_lj: Vec<bool> = (0..n).map(|_| g.chance(share)).collect();
        let share = g.pick(&[0.0, 0.33, 1.0]);
        let has_charge: Vec<bool> = (0..n).map(|_| g.chance(share)).collect();
        let flags: Vec<i32> = has_lj
            .iter()
            .zip(&has_charge)
            .map(|(&l, &q)| i32::from(l) + 2 * i32::from(q))
            .collect();

        for kernel in [Kernel::Plain, Kernel::Simd4xN, Kernel::Simd2xNN] {
            let excl = (&exclusions.ranges[..], &exclusions.elements[..]);
            let pbc = pbc_type as i32;
            let Some(want) =
                clusters::pairs(kernel, pbc, &b, &x, &flags, excl, radius, None).unwrap()
            else {
                continue;
            };
            if want.j_size != 4 && want.j_size != 8 {
                continue;
            }
            let what = format!("round {round}, {kernel:?}, {n} atoms, {pbc_type:?}");
            let grid = ClusterGrid::new(&x, &b, want.j_size, &has_lj, &has_charge).unwrap();
            let atoms: Vec<i32> =
                grid.atoms().iter().map(|&a| if a == FILLER { -1 } else { a as i32 }).collect();
            assert_eq!(atoms, want.atoms, "{what}");
            for (c, (b, want)) in grid.boxes().iter().zip(&want.boxes).enumerate() {
                if grid.atoms()[4 * c] != FILLER {
                    assert_eq!([b.lower, b.upper].concat(), want, "{what}: cluster {c}");
                }
            }
            let mut got = ClusterPairList::default();
            cluster_pair_list(&grid, pbc_type, &b, radius, &exclusions, &mut got).unwrap();
            let (i, j) = entries(&got);
            if (&i, &j) != (&want.i, &want.j) {
                eprintln!(
                    "{what} box {b:?} r {radius} dims {:?} n {} {}",
                    grid.dimensions(),
                    i.len(),
                    want.i.len()
                );
                let k = i.iter().zip(&want.i).position(|(a, b)| a != b).unwrap_or(0);
                let w = want.i[k];
                eprintln!("got {:?} want {w:?}", i[k]);
                let sh = gmx_core::pbc::calc_shifts(&b)[(w[1] & 127) as usize];
                eprintln!("shift {} {sh:?} box {:?}", w[1] & 127, grid.boxes()[w[0] as usize]);
                for e in &want.j[w[2] as usize..w[3] as usize] {
                    let bb = grid.j_boxes()[e[0] as usize];
                    eprintln!(
                        "  {e:?} {bb:?} {}",
                        grid.boxes()[w[0] as usize].shifted(sh).distance2(&bb).sqrt()
                    );
                }
                panic!();
            }
            lists += 1;
            pairs += got.j().len();
            masked += got.j().iter().filter(|e| e.interacts != INTERACTION_MASK_ALL).count();
            half += got.i().iter().filter(|e| e.half_lj).count();
            wide += usize::from(want.j_size == 8);
        }
    }
    assert!(lists >= 1500 && pairs > 100_000 && masked > 10_000 && half > 1000, "{lists} {pairs}");
    assert!(second_grid > 300);
    eprintln!("{lists} lists, {wide} with j-clusters of 8 atoms, {pairs} pairs, {masked} masked");
}
