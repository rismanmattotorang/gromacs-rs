// SPDX-License-Identifier: LGPL-2.1-or-later
//! The list of pairs for graphics cards and its plain kernel against upstream (T0).
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::pbc::{PbcType, calc_shifts, max_cutoff2, put_atoms_in_box};
use gmx_core::{Matrix3, RVec};
use gmx_nbnxm::grid::FILLER;
use gmx_nbnxm::kernel_gpu_ref::GpuReferenceKernel;
use gmx_nbnxm::kernel_ref::{KernelOutput, LjParameters};
use gmx_nbnxm::super_grid::SuperClusterGrid;
use gmx_nbnxm::super_list::{SuperClusterPairList, super_cluster_pair_list};
use gmx_nbnxm::tables::EwaldTables;
use gmx_oracle::nonbonded;
use gmx_oracle::super_clusters::{self, KernelIn, Out, SearchIn};
use gmx_parallel::Team;
use gmx_testkit::{Gen, boxes};
use gmx_topology::ListOfLists;
use interactions::{constants, table};

mod interactions;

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

/// Atoms in a box, in a part of it, or with equal coordinates.
fn system(g: &mut Gen) -> (PbcType, Matrix3, Vec<RVec>) {
    let mut b = match g.below(4) {
        0 => boxes::random(g, 0.5),
        1 => boxes::rhombic_dodecahedron(g.f32(1.0, 5.0)),
        2 => boxes::truncated_octahedron(g.f32(1.0, 5.0)),
        _ => boxes::rectangular(g.f32(1.0, 6.0), g.f32(1.0, 6.0), g.f32(1.0, 6.0)),
    };
    let mut pbc_type = g.pick(&[PbcType::Xyz, PbcType::Xyz, PbcType::XY, PbcType::No]);
    if pbc_type == PbcType::XY && (b[2][0] != 0.0 || b[2][1] != 0.0) {
        pbc_type = PbcType::Xyz;
    }
    let n = g.pick(&[1, 7, 60, 300, 1500]) + g.below(20) as usize;
    let mut x = g.points_around(&b, n);
    let part = g.pick(&[1.0, 1.0, 0.5, 0.1]);
    if part < 1.0 {
        x.iter_mut().flatten().for_each(|v| *v = (v.abs() * part).min(part));
    }
    if pbc_type == PbcType::No {
        for d in 0..3 {
            b[d] = std::array::from_fn(|k| if k == d { b[d][d] } else { 0.0 });
        }
    }
    if g.chance(0.15) {
        // Equal coordinates, zeros of both signs.
        let d = g.below(3) as usize;
        for x in &mut x {
            if g.chance(0.5) {
                x[d] = g.pick(&[0.0, -0.0, 0.5]);
            }
        }
    }
    put_atoms_in_box(PbcType::Xyz, &b, &mut x, None).unwrap();
    (pbc_type, b, x)
}

fn assert_same(grid: &SuperClusterGrid, list: &SuperClusterPairList, want: &Out, what: &str) {
    let atoms: Vec<i32> =
        grid.atoms().iter().map(|&a| if a == FILLER { -1 } else { a as i32 }).collect();
    assert_eq!(atoms, want.atoms, "{what}: atoms");
    let entries: Vec<[i32; 4]> =
        list.bins().iter().map(|e| [e.bin, e.shift, e.start, e.end].map(|v| v as i32)).collect();
    assert_eq!(entries, want.entries, "{what}: entries");
    let groups: Vec<[u32; 8]> = list
        .groups()
        .iter()
        .map(|g| {
            let ([a, b, c, d], [h, k]) = (g.clusters, g.halves);
            [a, b, c, d, h.pairs, h.exclusions, k.pairs, k.exclusions]
        })
        .collect();
    assert_eq!(groups, want.groups, "{what}: groups");
    let exclusions: Vec<[u32; 32]> = list.exclusions().iter().map(|e| e.0).collect();
    assert_eq!(exclusions, want.exclusions, "{what}: exclusions");
    assert_eq!(list.num_pairs(), want.num_pairs, "{what}: number of pairs");
}

#[test]
fn lists_for_graphics_cards_are_those_of_upstream() {
    let mut g = Gen::new(0x5101);
    let (mut pairs, mut masks, mut cut, mut in_parts) = (0, 0, 0, 0);
    for round in 0..1200 {
        let (pbc_type, b, x) = system(&mut g);
        let n = x.len();
        let longest = max_cutoff2(pbc_type, &b).sqrt().min(3.0);
        let radius = longest * g.pick(&[0.05, 0.3, 0.6, 0.9, 0.999]);
        let exclusions = random_exclusions(&mut g, n);
        let threads = g.pick(&[1, 1, 2, 3, 4, 7]);
        let min_entries = g.pick(&[0, 0, 5, 40, 400, 4000]);
        let search = SearchIn {
            pbc_type: pbc_type as i32,
            b: &b,
            x: &x,
            exclusions: (&exclusions.ranges, &exclusions.elements),
            radius,
            threads,
            min_entries,
        };
        let want = super_clusters::pairs(&search, None).unwrap();
        let what = format!(
            "round {round}, {n} atoms, {pbc_type:?}, radius {radius}, {threads} threads, \
             {min_entries} entries"
        );
        let grid = SuperClusterGrid::new(&x, &vec![0.0; n], &b).unwrap();
        let mut list = SuperClusterPairList::default();
        for team in [Team::default(), Team::new(3).unwrap()] {
            super_cluster_pair_list(
                &grid,
                pbc_type,
                &b,
                radius,
                &exclusions,
                (threads, min_entries),
                &team,
                &mut list,
            )
            .unwrap();
            assert_same(&grid, &list, &want, &what);
        }
        pairs += list.num_pairs();
        masks += list.exclusions().len() - threads;
        in_parts += usize::from(threads > 1 && list.bins().len() > 1);
        let mut of: Vec<_> = list.bins().iter().map(|e| (e.bin, e.shift)).collect();
        of.sort_unstable();
        cut += of.windows(2).filter(|w| w[0] == w[1]).count();
    }
    eprintln!("{pairs} pairs, {masks} exclusions, {cut} cuts, {in_parts} lists in parts");
    assert!(pairs > 500_000 && masks > 20_000 && cut > 5_000 && in_parts > 300);
}

#[test]
fn the_plain_kernel_for_graphics_cards_is_that_of_upstream() {
    let mut g = Gen::new(0x5102);
    let mut largest = 0.0_f64;
    let (mut twin, mut close) = (0, 0);
    for round in 0..500 {
        let (pbc_type, b, mut x) = system(&mut g);
        let n = x.len();
        if n > 1 && g.chance(0.1) {
            // Atoms on top of each other: the smallest distance applies.
            x[n - 1] = x[0];
            close += 1;
        }
        let longest = max_cutoff2(pbc_type, &b).sqrt().min(1.3);
        let radius = longest * g.pick(&[0.6, 0.9, 0.999]);
        let rc = radius * g.f32(0.8, 1.0);
        let coulomb = g.pick(&[0, 1, 3]);
        let rvdw = if g.chance(0.4) { rc * g.f32(0.7, 0.98) } else { rc };
        twin += usize::from(rvdw < rc);
        let types = [coulomb, g.pick(&[1, 2]), 0, g.pick(&[1, 2])];
        let reals =
            [rc, g.f32(1.0, 3.0), g.pick(&[0.0, 1.0, 78.0]), 1e-5, rvdw, 0.0, 1e-3, rc, 0.0];
        let theirs = nonbonded::interaction_constants(types, reals, false).unwrap();
        let ic = constants(types, &theirs.values);
        let tables = EwaldTables { coulomb: table(&theirs.coulomb), vdw: None };

        let num_types = g.int(1, 4) as usize;
        let n1 = num_types + 1;
        let mut nbfp = vec![0.0_f32; 2 * num_types * num_types];
        // With the type of places without an atom.
        let mut filled = vec![0.0_f32; 2 * n1 * n1];
        for i in 0..num_types {
            for j in 0..num_types {
                // Not symmetric, to see which atom comes first.
                let c = [g.f32(1e-4, 0.06), g.f32(1e-7, 1e-4)];
                nbfp[2 * (i * num_types + j)..][..2].copy_from_slice(&c);
                filled[2 * (i * n1 + j)..][..2].copy_from_slice(&c);
            }
        }
        let lj = LjParameters::new(filled, None).unwrap();
        let charge: Vec<f32> =
            (0..n).map(|_| if g.chance(0.2) { 0.0 } else { g.f32(-1.0, 1.0) }).collect();
        let atom_type: Vec<u32> = (0..n).map(|_| g.below(num_types as u64) as u32).collect();
        let exclusions = random_exclusions(&mut g, n);
        let grid = SuperClusterGrid::new(&x, &charge, &b).unwrap();
        let mut list = SuperClusterPairList::default();
        let team = Team::default();
        super_cluster_pair_list(&grid, pbc_type, &b, radius, &exclusions, (1, 0), &team, &mut list)
            .unwrap();
        let kernel = GpuReferenceKernel::new(&ic, &tables, &lj).unwrap();
        assert_eq!(kernel.energies_are_whole(), rvdw == rc);
        for energy in [false, true] {
            let what = format!("round {round}, {n} atoms, {types:?}, energy {energy}");
            let want = super_clusters::pairs(
                &SearchIn {
                    pbc_type: pbc_type as i32,
                    b: &b,
                    x: &x,
                    exclusions: (&exclusions.ranges, &exclusions.elements),
                    radius,
                    threads: 1,
                    min_entries: 0,
                },
                Some(&KernelIn {
                    types,
                    reals,
                    nbfp: &nbfp,
                    num_types,
                    charge: &charge,
                    atom_type: &atom_type.iter().map(|&t| t as i32).collect::<Vec<_>>(),
                    energy,
                }),
            )
            .unwrap();
            assert_same(&grid, &list, &want, &what);
            let mut out = KernelOutput::new(grid.atoms().len(), 1);
            let of_place = grid.sorted(&atom_type, num_types as u32);
            kernel.run(&list, &grid, &of_place, &calc_shifts(&b), energy, &mut out).unwrap();
            let bits = |f: &[RVec]| -> Vec<u32> {
                f.iter().flatten().map(|v| (v + 0.0).to_bits()).collect()
            };
            assert_eq!(bits(&out.f), bits(&want.f), "{what}: forces");
            assert_eq!(bits(&out.fshift), bits(&want.fshift), "{what}: shift forces");
            assert_eq!(out.vdw[0].to_bits(), want.energies[1].to_bits(), "{what}: Lennard-Jones");
            if coulomb == 3 {
                // The error function of the C library in single precision.
                let scale: f64 = charge.iter().map(|q| f64::from(q * q)).sum::<f64>() * 1389.4;
                let off = f64::from(out.coulomb[0] - want.energies[0]).abs() / scale.max(1.0);
                largest = largest.max(off);
            } else {
                assert_eq!(out.coulomb[0].to_bits(), want.energies[0].to_bits(), "{what}");
            }
        }
    }
    eprintln!("Ewald energies differ by {largest:.1e} at most; {twin} with two cut-offs");
    assert!(largest < 1e-6 && twin > 150 && close > 30, "{largest:e} {twin} {close}");
}
