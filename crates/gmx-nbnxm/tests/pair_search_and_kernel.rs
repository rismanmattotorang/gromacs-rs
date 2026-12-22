// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties of the pair search and of the reference kernel that need no C++.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use gmx_core::pbc::{
    CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS, PbcType, calc_shifts, max_cutoff2, put_atoms_in_box,
    xyz_to_shift_index,
};
use gmx_core::{GmxError, Matrix3, RVec};
use gmx_nbnxm::constants::{
    CoulombType, InteractionConstants, LjPmeCombination, Modifier, NonbondedSettings, VdwType,
};
use gmx_nbnxm::kernel_ref::{
    IEntry, INTERACTION_MASK_ALL, JEntry, KernelAtoms, KernelOutput, LjParameters, PairList,
    ReferenceKernel,
};
use gmx_nbnxm::pairlist::{SearchAtoms, atom_pair_list};
use gmx_nbnxm::tables::EwaldTables;
use gmx_testkit::{Gen, boxes};
use gmx_topology::ListOfLists;

/// Random exclusions, symmetric, as lists.
fn random_exclusions(g: &mut Gen, n: usize) -> (Vec<Vec<bool>>, ListOfLists) {
    let mut m = vec![vec![false; n]; n];
    for i in 0..n {
        m[i][i] = true;
        for _ in 0..g.below(4) {
            let j = g.below(n as u64) as usize;
            m[i][j] = true;
            m[j][i] = true;
        }
    }
    let (mut ranges, mut elements) = (vec![0], Vec::new());
    for row in &m {
        elements.extend((0..n).filter(|&j| row[j]).map(|j| j as i32));
        ranges.push(elements.len() as i32);
    }
    (m, ListOfLists::new(ranges, elements).unwrap())
}

/// All pairs closer than the radius with their interaction flag. Distances are computed as
/// in the kernel. Images without a shift index are looked at too: none may be close.
fn brute_force(
    x: &[RVec],
    pbc_type: PbcType,
    b: &Matrix3,
    radius: f32,
    excluded: &[Vec<bool>],
) -> BTreeMap<(u32, u32, u32), bool> {
    let shifts = calc_shifts(b);
    let mut found = BTreeMap::new();
    // One image more on every side than the shift indices cover.
    let (nx, ny, nz): (i32, i32, i32) = match pbc_type {
        PbcType::No => (0, 0, 0),
        PbcType::XY => (3, 2, 0),
        _ => (3, 2, 2),
    };
    let (mut indexed, mut beyond) = (Vec::new(), Vec::new());
    for tz in -nz..=nz {
        for ty in -ny..=ny {
            for tx in -nx..=nx {
                if tx.abs() <= 2 && ty.abs() <= 1 && tz.abs() <= 1 {
                    let s = xyz_to_shift_index(tx, ty, tz) as u32;
                    indexed.push((s, shifts[s as usize]));
                } else {
                    let t = [tx, ty, tz].map(f64::from);
                    beyond.push(std::array::from_fn::<f64, 3, _>(|d| {
                        (0..3).map(|k| t[k] * f64::from(b[k][d])).sum()
                    }));
                }
            }
        }
    }
    let limit = (f64::from(radius) * (1.0 - 1e-6)).powi(2);
    for i in 0..x.len() {
        for j in i + 1..x.len() {
            let (p, q) = (x[i], x[j]);
            for (s, v) in &indexed {
                let (dx, dy, dz) = (p[0] + v[0] - q[0], p[1] + v[1] - q[1], p[2] + v[2] - q[2]);
                if dx * dx + dy * dy + dz * dz < radius * radius {
                    found.insert((i as u32, j as u32, *s), !excluded[i][j]);
                }
            }
            let (p, q) = (p.map(f64::from), q.map(f64::from));
            for v in &beyond {
                let (dx, dy, dz) = (p[0] + v[0] - q[0], p[1] + v[1] - q[1], p[2] + v[2] - q[2]);
                assert!(
                    dx * dx + dy * dy + dz * dz > limit,
                    "a close pair has no shift index: {v:?} in {b:?}"
                );
            }
        }
    }
    found
}

#[test]
fn the_list_has_exactly_the_pairs_inside_the_radius() {
    let mut g = Gen::new(0x3701);
    let (mut pairs, mut shifted, mut excluded_pairs, mut empty) = (0, 0, 0, 0);
    for round in 0..600 {
        let b = match g.below(4) {
            0 => boxes::random(&mut g, 0.5),
            1 => boxes::rhombic_dodecahedron(g.f32(1.0, 5.0)),
            2 => boxes::truncated_octahedron(g.f32(1.0, 5.0)),
            _ => boxes::rectangular(g.f32(1.0, 6.0), g.f32(1.0, 6.0), g.f32(1.0, 6.0)),
        };
        let mut pbc_type = g.pick(&[PbcType::Xyz, PbcType::Xyz, PbcType::XY, PbcType::No]);
        if pbc_type == PbcType::XY && (b[2][0] != 0.0 || b[2][1] != 0.0) {
            pbc_type = PbcType::Xyz;
        }
        let mut b = b;
        if pbc_type == PbcType::XY && g.chance(0.5) {
            // A slab without a third box vector.
            b[2] = [0.0; 3];
        }
        let n = g.int(1, 70) as usize;
        let mut x = g.points_around(&b, n);
        if g.chance(0.2) {
            // All in a small part of the box.
            x.iter_mut().flatten().for_each(|v| *v *= 0.1);
        }
        if pbc_type != PbcType::No {
            put_atoms_in_box(pbc_type, &b, &mut x, None).unwrap();
        }
        let longest = max_cutoff2(pbc_type, &b).sqrt().min(20.0);
        let radius = longest * g.pick(&[0.05, 0.3, 0.6, 0.9, 0.9999]);
        let (matrix, exclusions) = random_exclusions(&mut g, n);
        let has_lj: Vec<bool> = (0..n).map(|_| g.chance(0.5)).collect();
        let has_charge: Vec<bool> = (0..n).map(|_| g.chance(0.5)).collect();
        let atoms =
            SearchAtoms { has_lj: &has_lj, has_charge: &has_charge, exclusions: &exclusions };
        let list = atom_pair_list(&x, pbc_type, &b, radius, &atoms).unwrap();

        let mut found = BTreeMap::new();
        let mut selves = 0;
        for e in &list.i {
            let (i, central) = (e.cluster as usize, e.shift as usize == CENTRAL_SHIFT_INDEX);
            assert_eq!((e.do_lj, e.do_coulomb), (has_lj[i], has_charge[i]));
            let js = &list.j[e.j_start as usize..e.j_end as usize];
            assert!(!js.is_empty());
            for (k, j) in js.iter().enumerate() {
                if j.cluster == e.cluster {
                    assert!(central && k == 0 && j.interacts == 0);
                    selves += 1;
                    continue;
                }
                let interacts = j.interacts == INTERACTION_MASK_ALL;
                assert!(interacts || j.interacts == 0);
                let before = found.insert((e.cluster, j.cluster, e.shift), interacts);
                assert_eq!(before, None, "a pair is twice in the list");
            }
        }
        assert_eq!(selves, n);
        let want = brute_force(&x, pbc_type, &b, radius, &matrix);
        assert_eq!(found, want, "round {round}: {pbc_type:?} {b:?} radius {radius}");
        pairs += found.len();
        shifted += found.keys().filter(|k| k.2 as usize != CENTRAL_SHIFT_INDEX).count();
        excluded_pairs += found.values().filter(|&&v| !v).count();
        empty += usize::from(found.is_empty());
    }
    println!(
        "pair search: {pairs} pairs, {shifted} across the boundary, {excluded_pairs} excluded, \
         {empty} systems without a pair"
    );
    assert!(shifted > 1000 && excluded_pairs > 1000 && empty > 0);
}

#[test]
fn bad_searches_are_refused() {
    let b = boxes::rectangular(3.0, 3.0, 3.0);
    let none = ListOfLists::new(vec![0, 0, 0], vec![]).unwrap();
    let flags = [true, true];
    let atoms = SearchAtoms { has_lj: &flags, has_charge: &flags, exclusions: &none };
    let ok = [[0.1; 3], [0.2; 3]];
    let run = |x: &[RVec], t, r, a: &SearchAtoms<'_>| atom_pair_list(x, t, &b, r, a);
    assert!(run(&ok, PbcType::Xyz, 1.0, &atoms).is_ok());
    let invalid = |r: Result<PairList, GmxError>| matches!(r, Err(GmxError::InvalidInput(_)));
    for radius in [0.0, -1.0, f32::NAN, 1.5, 2.0] {
        assert!(invalid(run(&ok, PbcType::Xyz, radius, &atoms)), "{radius}");
    }
    // A pair exactly at the radius is outside.
    let at = |r| run(&[[0.0; 3], [0.0, 0.75, 0.0]], PbcType::Xyz, r, &atoms).unwrap().j.len();
    assert_eq!((at(0.75), at(0.750_001)), (2, 3));
    // Without periodic images there is no longest radius.
    assert_eq!(run(&ok, PbcType::No, f32::INFINITY, &atoms).unwrap().j.len(), 3);
    for bad in [f32::NAN, f32::INFINITY, 3.1, -0.1] {
        assert!(invalid(run(&[[0.1; 3], [0.2, bad, 0.2]], PbcType::Xyz, 1.0, &atoms)), "{bad}");
    }
    assert!(run(&[[0.1; 3], [0.2, 0.2, 3.1]], PbcType::XY, 1.0, &atoms).is_ok());
    assert!(run(&[[0.1; 3], [0.2, 5.0, 3.1]], PbcType::No, 1.0, &atoms).is_ok());
    assert!(invalid(run(&ok[..1], PbcType::Xyz, 1.0, &atoms)));
    for element in [-1, 2] {
        let exclusions = ListOfLists::new(vec![0, 1, 1], vec![element]).unwrap();
        let atoms = SearchAtoms { exclusions: &exclusions, ..atoms };
        assert!(invalid(run(&ok, PbcType::Xyz, 1.0, &atoms)));
    }
    assert!(matches!(run(&ok, PbcType::Screw, 1.0, &atoms), Err(GmxError::NotImplemented(_))));
    let nothing = ListOfLists::default();
    let atoms = SearchAtoms { has_lj: &[], has_charge: &[], exclusions: &nothing };
    assert_eq!(run(&[], PbcType::Xyz, 1.0, &atoms).unwrap().i.len(), 0);
}

#[test]
fn boxes_the_shifts_do_not_cover_are_refused() {
    let none = ListOfLists::new(vec![0, 0, 0], vec![]).unwrap();
    let flags = [true, true];
    let atoms = SearchAtoms { has_lj: &flags, has_charge: &flags, exclusions: &none };
    let ok = [[1.0; 3], [1.2, 1.0, 1.0]];
    for (t, b) in [
        (PbcType::Xyz, [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 10.0, 4.0]]),
        (PbcType::Xyz, [[4.0, 0.0, 0.0], [16.0, 4.0, 0.0], [0.0, 0.0, 4.0]]),
        (PbcType::XY, [[4.0, 0.0, 0.0], [16.0, 4.0, 0.0], [0.0, 0.0, 4.0]]),
        (PbcType::Xyz, [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]]),
        (PbcType::Xyz, [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [f32::NAN, 0.0, 4.0]]),
        (PbcType::Xyz, [[f32::INFINITY, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]),
    ] {
        let r = atom_pair_list(&ok, t, &b, 1.0, &atoms);
        assert!(matches!(r, Err(GmxError::InvalidInput(_))), "{t:?} {b:?}");
    }
    // Atoms a little outside: the image that is close has no shift index.
    let b = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 2.0, 4.0]];
    let x = [[1.0, -0.0039, 3.99], [1.0, 4.0039, 0.01]];
    let r = atom_pair_list(&x, PbcType::Xyz, &b, 1.9995, &atoms);
    assert!(matches!(r, Err(GmxError::InvalidInput(_))));
}

#[test]
fn one_atom_far_away_does_not_slow_the_search() {
    let mut g = Gen::new(0x3703);
    let mut x: Vec<RVec> = (0..20_000).map(|_| g.point(0.0, 6.0)).collect();
    let flags = vec![true; x.len()];
    let none = ListOfLists::new(vec![0; x.len() + 1], vec![]).unwrap();
    let atoms = SearchAtoms { has_lj: &flags, has_charge: &flags, exclusions: &none };
    let b = Matrix3::default();
    let mut time = |last: RVec| {
        x[19_999] = last;
        let start = std::time::Instant::now();
        let list = atom_pair_list(&x, PbcType::No, &b, 0.5, &atoms).unwrap();
        (list.j.len(), start.elapsed().as_secs_f64())
    };
    let (near, far) = (time([-0.6; 3]), time([1e4; 3]));
    assert_eq!(near.0, far.0);
    // All pairs would take more than twenty times as long.
    assert!(far.1 < 5.0 * near.1 + 0.2, "{near:?} {far:?}");
}

struct Setup {
    ic: InteractionConstants,
    tables: EwaldTables,
    lj: LjParameters,
}

fn setups() -> Vec<Setup> {
    let nbfp = vec![0.015, 3.0e-5, 0.008, 1.0e-5, 0.008, 1.0e-5, 0.004, 0.4e-5];
    let mut out = Vec::new();
    for (coulomb_type, rcoulomb) in
        [(CoulombType::ReactionField, 0.9), (CoulombType::Ewald, 0.9), (CoulombType::Ewald, 1.1)]
    {
        for (vdw_type, vdw_modifier, rule) in [
            (VdwType::Cut, Modifier::PotentialShift, LjPmeCombination::Geometric),
            (VdwType::Cut, Modifier::ForceSwitch, LjPmeCombination::Geometric),
            (VdwType::Cut, Modifier::PotentialSwitch, LjPmeCombination::Geometric),
            (VdwType::Pme, Modifier::PotentialShift, LjPmeCombination::Geometric),
            (VdwType::Pme, Modifier::PotentialShift, LjPmeCombination::LorentzBerthelot),
        ] {
            let ic = InteractionConstants::new(&NonbondedSettings {
                coulomb_type,
                coulomb_modifier: Modifier::PotentialShift,
                rcoulomb,
                epsilon_r: 1.0,
                epsilon_rf: 78.0,
                ewald_rtol: 1e-5,
                vdw_type,
                vdw_modifier,
                rvdw: 0.9,
                rvdw_switch: 0.7,
                ewald_rtol_lj: 1e-3,
            })
            .unwrap();
            let tables = EwaldTables::new(&ic, rcoulomb, 0.0, false).unwrap();
            let lj = LjParameters::new(nbfp.clone(), (vdw_type == VdwType::Pme).then_some(rule))
                .unwrap();
            out.push(Setup { ic, tables, lj });
        }
    }
    out
}

fn two_atoms(interacts: u32) -> PairList {
    let j = vec![
        JEntry { cluster: 0, interacts: 0 },
        JEntry { cluster: 1, interacts },
        JEntry { cluster: 1, interacts: 0 },
    ];
    let entry = |cluster, j_start, j_end| IEntry {
        cluster,
        shift: CENTRAL_SHIFT_INDEX as u32,
        do_lj: true,
        half_lj: false,
        do_coulomb: true,
        j_start,
        j_end,
    };
    PairList { cluster_size: 1, i: vec![entry(0, 0, 2), entry(1, 2, 3)], j }
}

#[test]
fn forces_are_minus_the_slope_of_the_energy() {
    let shifts = [[0.0; 3]; NUM_SHIFT_VECTORS];
    for (k, s) in setups().iter().enumerate() {
        let kernel = ReferenceKernel::new(&s.ic, &s.tables, &s.lj).unwrap();
        for interacts in [INTERACTION_MASK_ALL, 0] {
            let list = two_atoms(interacts);
            let run = |r: f32| {
                let x = [[0.0; 3], [r, 0.0, 0.0]];
                let atoms = KernelAtoms {
                    x: &x,
                    charge: &[0.4, -0.3],
                    atom_type: &[0, 1],
                    energy_group: &[],
                };
                let mut out = KernelOutput::new(2, 1);
                kernel.run(&list, &atoms, &shifts, true, &mut out).unwrap();
                assert_eq!(out.f[0], out.f[1].map(|v| -v));
                (f64::from(out.coulomb[0]) + f64::from(out.vdw[0]), f64::from(out.f[1][0]))
            };
            // The energy at the cut-off is zero apart from the self-energy, which does not
            // depend on the distance; for an excluded pair it jumps there.
            for r in [0.3_f32, 0.45, 0.6, 0.75, 0.85] {
                let h = 0.004_f32;
                let slope = (run(r + h).0 - run(r - h).0) / f64::from(r + h - (r - h));
                let force = (run(r + h).1 + 4.0 * run(r).1 + run(r - h).1) / 6.0;
                assert!(
                    (slope + force).abs() < 0.01 + 2e-3 * force.abs(),
                    "setup {k}, interacts {interacts:x}, r {r}: slope {slope}, force {force}"
                );
            }
            if interacts != 0 {
                let far = run(1.2).0;
                let cutoff = s.ic.coulomb.cutoff;
                let inside = run(cutoff * 0.99999).0;
                assert!((inside - far).abs() < 2e-2, "setup {k}: {inside} {far}");
            }
        }
    }
}

/// Atoms on a jittered lattice.
fn liquid(g: &mut Gen, b: &Matrix3, side: usize) -> Vec<RVec> {
    let mut x = Vec::new();
    for i in 0..side.pow(3) {
        let c = [i % side, i / side % side, i / side / side];
        x.push(std::array::from_fn(|d| (c[d] as f32 + g.f32(0.3, 0.7)) * b[d][d] / side as f32));
    }
    x
}

#[test]
fn clusters_of_one_and_four_give_the_same_forces() {
    let mut g = Gen::new(0x3802);
    let b = boxes::rectangular(2.5, 2.5, 2.5);
    let shifts = calc_shifts(&b);
    let x = liquid(&mut g, &b, 8);
    let n = x.len();
    let (_, exclusions) = random_exclusions(&mut g, n);
    let charge: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 0.4 } else { -0.4 }).collect();
    let atom_type: Vec<u32> = (0..n).map(|_| g.below(2) as u32).collect();
    let group: Vec<u16> = (0..n).map(|_| g.below(3) as u16).collect();
    let yes = vec![true; n];
    let atoms = SearchAtoms { has_lj: &yes, has_charge: &yes, exclusions: &exclusions };
    let list = atom_pair_list(&x, PbcType::Xyz, &b, 1.15, &atoms).unwrap();

    // The same pairs in clusters: one i-entry per shift, bits gathered over the pairs, and
    // all others in the cluster pair marked as they are in the list. Cluster pairs hold
    // pairs outside the radius too, which the cut-off removes.
    let mut clusters: BTreeMap<(u32, u32), BTreeMap<u32, u32>> = BTreeMap::new();
    let mut excluded = std::collections::BTreeSet::new();
    for i in 0..n {
        for &j in exclusions.list(i) {
            excluded.insert((i as u32, j as u32));
        }
    }
    let opposite = |s: u32| NUM_SHIFT_VECTORS as u32 - 1 - s;
    for e in &list.i {
        for j in &list.j[e.j_start as usize..e.j_end as usize] {
            let (mut ci, mut cj, mut s) = (e.cluster / 4, j.cluster / 4, e.shift);
            if ci > cj || (ci == cj && s > opposite(s)) {
                (ci, cj, s) = (cj, ci, opposite(s));
            }
            let mut bits = 0_u32;
            for a in 0..4 {
                for c in 0..4 {
                    let itself = ci == cj && s as usize == CENTRAL_SHIFT_INDEX;
                    let out = excluded.contains(&(4 * ci + a, 4 * cj + c)) || (itself && c <= a);
                    bits |= u32::from(!out) << (4 * a + c);
                }
            }
            clusters.entry((ci, s)).or_default().insert(cj, bits);
        }
    }
    let mut four = PairList { cluster_size: 4, i: Vec::new(), j: Vec::new() };
    for ((ci, shift), js) in clusters {
        let j_start = four.j.len() as u32;
        four.j.extend(js.iter().map(|(&cluster, &interacts)| JEntry { cluster, interacts }));
        four.i.push(IEntry {
            cluster: ci,
            shift,
            do_lj: true,
            half_lj: false,
            do_coulomb: true,
            j_start,
            j_end: four.j.len() as u32,
        });
    }

    for (k, s) in setups().iter().enumerate() {
        let kernel = ReferenceKernel::new(&s.ic, &s.tables, &s.lj).unwrap();
        let atoms =
            KernelAtoms { x: &x, charge: &charge, atom_type: &atom_type, energy_group: &group };
        let run = |list: &PairList, energy, groups| {
            let mut out = KernelOutput::new(n, groups);
            kernel.run(list, &atoms, &shifts, energy, &mut out).unwrap();
            out
        };
        let one = run(&list, true, 1);
        let largest = one.f.iter().flatten().fold(0.0_f32, |m, v| m.max(v.abs()));
        let close = |a: f32, b: f32, scale: f32| (a - b).abs() <= 3e-5 * scale;
        for other in [run(&four, true, 1), run(&list, true, 3), run(&list, false, 1)] {
            for (a, b) in one.f.iter().flatten().zip(other.f.iter().flatten()) {
                assert!(close(*a, *b, largest), "setup {k}: {a} {b} of {largest}");
            }
        }
        let clustered = run(&four, true, 1);
        let grouped = run(&list, true, 3);
        for (a, others) in [
            (one.coulomb[0], [clustered.coulomb[0], grouped.coulomb.iter().sum()]),
            (one.vdw[0], [clustered.vdw[0], grouped.vdw.iter().sum()]),
        ] {
            for b in others {
                assert!(close(a, b, 10.0 * a.abs().max(100.0)), "setup {k}: {a} {b}");
            }
        }
        for d in 0..3 {
            let sum: f64 = one.f.iter().map(|f| f64::from(f[d])).sum();
            assert!(sum.abs() < f64::from(largest) * 1e-3, "setup {k}: net force {sum}");
        }
    }
}

#[test]
fn bad_kernel_input_is_refused() {
    let setups = setups();
    let s = &setups[5];
    assert!(ReferenceKernel::new(&s.ic, &EwaldTables::default(), &s.lj).is_err());
    let mut short = s.tables.clone();
    short.coulomb.as_mut().unwrap().fdv0.truncate(400);
    assert!(ReferenceKernel::new(&s.ic, &short, &s.lj).is_err());
    assert!(LjParameters::new(vec![0.0; 6], None).is_err());
    // Lennard-Jones PME without parameters per type.
    assert!(ReferenceKernel::new(&setups[3].ic, &s.tables, &s.lj).is_err());
    let mut ic = s.ic;
    ic.vdw.cutoff = 1.0;
    assert!(ReferenceKernel::new(&ic, &s.tables, &s.lj).is_err());
    let mut ic = setups[0].ic;
    ic.vdw.cutoff = 0.8;
    assert!(ReferenceKernel::new(&ic, &s.tables, &s.lj).is_err());
    let mut ic = s.ic;
    ic.vdw.modifier = Modifier::ExactCutoff;
    assert!(ReferenceKernel::new(&ic, &s.tables, &s.lj).is_err());

    let kernel = ReferenceKernel::new(&s.ic, &s.tables, &s.lj).unwrap();
    let shifts = [[0.0; 3]; NUM_SHIFT_VECTORS];
    let good = two_atoms(INTERACTION_MASK_ALL);
    let x = [[0.0; 3], [0.5, 0.0, 0.0]];
    let atoms =
        KernelAtoms { x: &x, charge: &[0.4, -0.3], atom_type: &[0, 1], energy_group: &[0, 1] };
    let run = |list: &PairList, atoms: &KernelAtoms<'_>, mut out: KernelOutput| {
        kernel.run(list, atoms, &shifts, true, &mut out)
    };
    let out = || KernelOutput::new(2, 2);
    run(&good, &atoms, out()).unwrap();
    assert!(run(&good, &KernelAtoms { charge: &[0.0], ..atoms }, out()).is_err());
    assert!(run(&good, &KernelAtoms { atom_type: &[0, 2], ..atoms }, out()).is_err());
    assert!(run(&good, &KernelAtoms { energy_group: &[0, 2], ..atoms }, out()).is_err());
    assert!(run(&good, &KernelAtoms { energy_group: &[], ..atoms }, out()).is_err());
    assert!(run(&good, &atoms, KernelOutput::new(1, 2)).is_err());
    assert!(run(&good, &atoms, KernelOutput::new(2, 0)).is_err());
    let with = |change: &dyn Fn(&mut PairList)| {
        let mut list = good.clone();
        change(&mut list);
        run(&list, &atoms, out())
    };
    assert!(with(&|l| l.cluster_size = 2).is_err());
    assert!(with(&|l| l.cluster_size = 4).is_err());
    assert!(with(&|l| l.i[0].cluster = 2).is_err());
    assert!(with(&|l| l.i[0].shift = 45).is_err());
    assert!(with(&|l| l.i[1].j_end = 4).is_err());
    assert!(with(&|l| l.i[1].j_start = 4).is_err());
    assert!(with(&|l| l.j[1].cluster = 2).is_err());
}
