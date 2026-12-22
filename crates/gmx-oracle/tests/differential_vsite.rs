// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential test of virtual sites against the pinned GROMACS: positions,
//! velocities, spread forces, shift forces and the non-linear virial, bit for bit.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_constraints::vsite::VSITE_FUNCTIONS;
use gmx_constraints::{
    VirtualSites, VsiteVirial, check_vsite_hierarchy, check_vsite_hierarchy_strict,
    count_inter_update_group_sites, count_inter_update_group_sites_exact, count_nonlinear_vsites,
};
use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc, PbcType};
use gmx_core::{Matrix3, RVec};
use gmx_oracle::vsite::{self as reference, Virial, VsiteLists};
use gmx_testkit::{Gen, boxes, cmp};
use gmx_topology::{Atom, FfParams, IParams, MolBlock, MolType, Mtop};

const NUM_CONSTRUCTING: [usize; 9] = [1, 2, 2, 3, 3, 3, 3, 4, 4];

/// Clusters of atoms with sites of all kinds, some built from sites of an earlier kind.
fn system(g: &mut Gen, box_: Option<&Matrix3>) -> (VsiteLists, Vec<RVec>) {
    let mut sites = VsiteLists::default();
    let mut x = Vec::new();
    for _ in 0..g.int(1, 6) {
        let centre = g.point(0.0, 3.0);
        let first = x.len();
        // Four atoms, then up to six sites; sites get a position near their atoms.
        let near = |g: &mut Gen| -> RVec {
            let d = g.point(-0.15, 0.15);
            [centre[0] + d[0], centre[1] + d[1], centre[2] + d[2]]
        };
        for _ in 0..5 {
            x.push(near(g));
        }
        let mut kinds: Vec<usize> = (0..g.int(1, 6)).map(|_| g.below(10) as usize).collect();
        kinds.sort_unstable();
        let mut usable: Vec<(usize, usize)> = (first..first + 5).map(|i| (i, 0)).collect();
        for k in kinds {
            let av = x.len();
            x.push(near(g));
            let mut atoms: Vec<usize> = usable
                .iter()
                .filter(|&&(_, below)| if k == 9 { below == 0 } else { below <= k })
                .map(|u| u.0)
                .collect();
            for i in (1..atoms.len()).rev() {
                atoms.swap(i, g.below(i as u64 + 1) as usize);
            }
            let t = sites.params.len() as i32;
            if k == 9 {
                let n = g.int(1, 5) as usize;
                for (j, &i) in atoms.iter().take(n).enumerate() {
                    sites.params.push([g.f32(0.0, 0.5), 0.0, 0.0, n as f32]);
                    sites.lists[9].extend_from_slice(&[t + j as i32, av as i32, i as i32]);
                }
            } else {
                // Large enough at times to put the site into another periodic image.
                let s = g.pick(&[0.2f32, 0.2, 5.0]);
                sites.params.push([g.f32(-s, s), g.f32(-s, s), g.f32(-s, s), 0.0]);
                sites.lists[k].extend_from_slice(&[t, av as i32]);
                sites.lists[k].extend(atoms.iter().take(NUM_CONSTRUCTING[k]).map(|&i| i as i32));
                usable.push((av, k + 1));
            }
        }
    }
    if let Some(b) = box_ {
        // Break molecules over the periodic boundary.
        for p in &mut x {
            for d in 0..3 {
                if g.chance(0.2) {
                    let sign = if p[d] > 1.5 { -1.0 } else { 1.0 };
                    for c in 0..3 {
                        p[c] += sign * b[d][c];
                    }
                }
            }
        }
    }
    (sites, x)
}

fn topology(sites: &VsiteLists, natoms: usize, nmol: i32) -> Mtop {
    let mut molt = MolType::default();
    molt.atoms.atom = vec![Atom::default(); natoms];
    for (f, list) in VSITE_FUNCTIONS.iter().zip(&sites.lists) {
        molt.ilist[*f].iatoms.clone_from(list);
    }
    let iparams = sites
        .params
        .iter()
        .map(|&[a, b, c, n]| {
            if n > 0.0 {
                IParams::VirtualSiteN { n: n as i32, a }
            } else {
                IParams::VirtualSite { a, b, c, d: 0.0, e: 0.0, f: 0.0 }
            }
        })
        .collect();
    Mtop {
        ffparams: FfParams { iparams, ..FfParams::default() },
        moltype: vec![molt],
        molblock: vec![MolBlock { type_: 0, nmol, ..MolBlock::default() }],
        ..Mtop::default()
    }
}

fn canon(v: &[RVec]) -> Vec<f32> {
    v.iter().flatten().map(|&c| if c.is_nan() { f32::NAN } else { c }).collect()
}

#[test]
fn virtual_sites_equal_the_reference_bit_for_bit() {
    let mut g = Gen::new(0x7673_6974);
    let pbcs: Vec<Option<(PbcType, Matrix3)>> = vec![
        None,
        Some((PbcType::Xyz, boxes::rectangular(3.0, 3.2, 3.5))),
        Some((PbcType::XY, boxes::rectangular(3.0, 3.2, 3.5))),
        Some((PbcType::Xyz, [[3.0, 0.0, 0.0], [0.5, 3.0, 0.0], [-0.7, 0.9, 3.0]])),
        Some((PbcType::Xyz, [[3.0, 0.0, 0.0], [0.5, 3.0, 0.0], [-0.7, -0.9, 3.0]])),
    ];
    let (mut count, mut by_kind, mut shifted, mut far) = (0, [0usize; 10], 0, 0);
    for round in 0..8000 {
        let pbc = g.pick(&pbcs);
        let whole = g.chance(0.3);
        let (sites, x) =
            system(&mut g, pbc.as_ref().filter(|p| !whole && p.0 == PbcType::Xyz).map(|p| &p.1));
        let n = x.len();
        let mtop = topology(&sites, n, 1);
        check_vsite_hierarchy(&mtop).unwrap();
        let ours = VirtualSites::new(&mtop.moltype[0].ilist, &mtop.ffparams.iparams, n).unwrap();
        let ours_pbc = pbc.as_ref().map(|(t, b)| Pbc::new(*t, b).unwrap());
        let their_pbc = pbc.as_ref().map(|(t, b)| (*t, b));
        let case = format!("round {round} pbc {:?} atoms {n}", pbc.map(|p| p.0));

        let v: Vec<RVec> = (0..n).map(|_| g.point(-1.0, 1.0)).collect();
        let (mut x1, mut x2) = (x.clone(), x.clone());
        ours.construct_positions(&mut x1, ours_pbc.as_ref()).unwrap();
        reference::construct(&sites, their_pbc, &mut x2, None, false).unwrap();
        cmp::assert_bits_eq(&canon(&x1), &canon(&x2), &format!("positions, {case}"));
        // Sites built from sites can end up far away; the wrapper refuses those.
        if x1.iter().flatten().any(|c| !c.is_finite() || c.abs() > 1000.0) {
            far += 1;
            continue;
        }

        let (mut v1, mut v2) = (v.clone(), v.clone());
        ours.construct_velocities(&x1, &mut v1, ours_pbc.as_ref()).unwrap();
        reference::construct(&sites, their_pbc, &mut x2, Some(&mut v2), true).unwrap();
        cmp::assert_bits_eq(&canon(&v1), &canon(&v2), &format!("velocities, {case}"));
        cmp::assert_bits_eq(&canon(&x1), &canon(&x2), &format!("positions kept, {case}"));

        let (mut x3, mut x4, mut v3, mut v4) = (x.clone(), x.clone(), v.clone(), v.clone());
        ours.construct(&mut x3, &mut v3, ours_pbc.as_ref()).unwrap();
        reference::construct(&sites, their_pbc, &mut x4, Some(&mut v4), false).unwrap();
        cmp::assert_bits_eq(&canon(&x3), &canon(&x4), &format!("positions of both, {case}"));
        cmp::assert_bits_eq(&canon(&v3), &canon(&v4), &format!("velocities of both, {case}"));

        let forces: Vec<RVec> = (0..n).map(|_| g.point(-500.0, 500.0)).collect();
        let (mut f1, mut f2) = (forces.clone(), forces.clone());
        ours.spread_forces(&x1, &mut f1, VsiteVirial::None, ours_pbc.as_ref()).unwrap();
        reference::spread_forces(&sites, their_pbc, &x2, &mut f2, &mut Virial::None).unwrap();
        cmp::assert_bits_eq(&canon(&f1), &canon(&f2), &format!("forces, {case}"));

        let start = [[1.0f32, 2.0, 3.0], [-4.0, 5.0, 6.0], [7.0, -8.0, 9.0]];
        let (mut f1, mut f2, mut virial) = (forces.clone(), forces.clone(), start);
        let mut want = Virial::NonLinear(start);
        ours.spread_forces(&x1, &mut f1, VsiteVirial::NonLinear(&mut virial), ours_pbc.as_ref())
            .unwrap();
        reference::spread_forces(&sites, their_pbc, &x2, &mut f2, &mut want).unwrap();
        cmp::assert_bits_eq(&canon(&f1), &canon(&f2), &format!("forces with virial, {case}"));
        let Virial::NonLinear(want) = want else { unreachable!() };
        cmp::assert_bits_eq(&canon(&virial), &canon(&want), &format!("virial, {case}"));

        let shifts: Vec<RVec> = (0..NUM_SHIFT_VECTORS).map(|_| g.point(-1.0, 1.0)).collect();
        let (mut f1, mut f2, mut fshift) = (forces.clone(), forces.clone(), shifts.clone());
        let mut want = Virial::Pbc(shifts.clone());
        if reference::spread_forces(&sites, their_pbc, &x2, &mut f2, &mut want).is_ok() {
            ours.spread_forces(&x1, &mut f1, VsiteVirial::Pbc(&mut fshift), ours_pbc.as_ref())
                .unwrap();
            cmp::assert_bits_eq(&canon(&f1), &canon(&f2), &format!("forces with shifts, {case}"));
            let Virial::Pbc(want) = want else { unreachable!() };
            cmp::assert_bits_eq(&canon(&fshift), &canon(&want), &format!("shift forces, {case}"));
            shifted += usize::from(want != shifts);
        }
        count += ours.len();
        for (k, list) in sites.lists.iter().enumerate() {
            by_kind[k] += usize::from(!list.is_empty());
        }
    }
    assert!(
        by_kind.iter().all(|&k| k > 1000) && shifted > 800 && far < 600,
        "{by_kind:?} {shifted} {far}"
    );
    println!(
        "vsite: 8000 systems, {count} sites of ten kinds in the {} others, {shifted} with shift forces: identical ({far} systems with positions only)",
        8000 - far
    );
}

#[test]
fn hierarchy_and_counts() {
    let mut g = Gen::new(0x0063_6f75_6e74);
    let mut refused = 0;
    for _ in 0..2000 {
        let (mut sites, x) = system(&mut g, None);
        let n = x.len();
        // Point some entry at a random atom: this often breaks the hierarchy.
        if g.chance(0.5) {
            let k = g.below(9) as usize;
            if !sites.lists[k].is_empty() {
                let stride = NUM_CONSTRUCTING[k] + 2;
                let site = g.below((sites.lists[k].len() / stride) as u64) as usize;
                let atom = 2 + g.below(NUM_CONSTRUCTING[k] as u64) as usize;
                sites.lists[k][site * stride + atom] = g.below(n as u64) as i32;
            }
        }
        let mtop = topology(&sites, n, 7);
        let (ok, nonlinear, _) = reference::counts(&sites, n, 7, &[]).unwrap();
        assert_eq!(check_vsite_hierarchy(&mtop).is_ok(), ok);
        assert_eq!(count_nonlinear_vsites(&mtop) as i32, nonlinear);
        refused += usize::from(!ok);
        let inter = |groups: &[i32]| {
            let map: Vec<usize> = groups
                .iter()
                .enumerate()
                .flat_map(|(g, &s)| std::iter::repeat_n(g, s as usize))
                .collect();
            let map = if groups.is_empty() { vec![] } else { vec![map] };
            let ours = count_inter_update_group_sites(&mtop, &map).unwrap() as i32;
            (ours, reference::counts(&sites, n, 7, groups).unwrap().2)
        };
        let (ours, theirs) = inter(&[]);
        assert_eq!(ours, theirs);
        let half = n as i32 / 2;
        let (ours, theirs) = inter(&[half, n as i32 - half]);
        assert_eq!(ours, theirs);
        let mut groups = vec![6; n / 6];
        if n % 6 > 0 {
            groups.push(n as i32 % 6);
        }
        let (ours, theirs) = inter(&groups);
        assert_eq!(ours, theirs);
    }
    assert!(refused > 100, "{refused}");
}

/// F-50: two molecules' worth of atoms in one molecule type, each with a site inside its
/// own update group. No site crosses groups, but upstream counts the second one.
#[test]
fn upstream_compares_with_the_atoms_of_the_first_site() {
    let mut sites = VsiteLists { params: vec![[0.5, 0.0, 0.0, 0.0]], ..VsiteLists::default() };
    sites.lists[1] = vec![0, 2, 0, 1, 0, 5, 3, 4];
    let mtop = topology(&sites, 6, 1);
    assert_eq!(count_inter_update_group_sites_exact(&mtop, &[vec![0, 0, 0, 1, 1, 1]]).unwrap(), 0);
    assert_eq!(reference::counts(&sites, 6, 1, &[3, 3]).unwrap().2, 1);
    // The reverse: the second site does cross groups and upstream misses it.
    sites.lists[1] = vec![0, 2, 0, 1, 0, 3, 0, 5];
    let mtop = topology(&sites, 6, 1);
    assert_eq!(count_inter_update_group_sites_exact(&mtop, &[vec![0, 0, 0, 0, 1, 1]]).unwrap(), 1);
    assert_eq!(reference::counts(&sites, 6, 1, &[4, 2]).unwrap().2, 0);
}

/// F-51: upstream does not look at the first atom of a `VirtualSiteN`.
#[test]
fn first_atom_of_a_site_n() {
    let mut sites = VsiteLists {
        params: vec![[0.5, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 2.0]],
        ..VsiteLists::default()
    };
    sites.lists[1] = vec![0, 2, 0, 1];
    for (list, accepted) in [([1, 3, 2, 1, 3, 1], true), ([1, 3, 1, 1, 3, 2], false)] {
        sites.lists[9] = list.to_vec();
        assert_eq!(reference::counts(&sites, 4, 1, &[]).unwrap().0, accepted);
        assert_eq!(check_vsite_hierarchy(&topology(&sites, 4, 1)).is_ok(), accepted);
        assert!(check_vsite_hierarchy_strict(&topology(&sites, 4, 1)).is_err());
    }
}
