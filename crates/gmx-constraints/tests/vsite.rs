// SPDX-License-Identifier: LGPL-2.1-or-later
//! Physics of virtual sites: geometry, conservation laws and derivatives, without the
//! reference implementation.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_constraints::vsite::VSITE_FUNCTIONS;
use gmx_constraints::{
    VirtualSites, VsiteVirial, check_vsite_hierarchy, check_vsite_hierarchy_strict,
    count_inter_update_group_sites, count_inter_update_group_sites_exact, count_nonlinear_vsites,
};
use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc, PbcType, calc_shifts};
use gmx_core::{GmxError, RVec};
use gmx_testkit::Gen;
use gmx_topology::{
    Atom, FfParams, IParams, InteractionFunction, InteractionLists, MolBlock, MolType, Mtop,
};

const X: [RVec; 4] = [[1.0, 1.0, 1.0], [1.1, 1.02, 0.97], [0.98, 1.12, 1.03], [1.05, 0.95, 1.12]];

/// One site of kind `k`, atom 4, built from atoms 0 to 3.
fn one(k: usize) -> (InteractionLists, Vec<IParams>) {
    let mut lists = InteractionLists::default();
    let mut params =
        vec![IParams::VirtualSite { a: 0.12, b: 0.11, c: 0.3, d: 0.0, e: 0.0, f: 0.0 }];
    let f = VSITE_FUNCTIONS[k];
    if f == InteractionFunction::VirtualSiteN {
        params = [0.2, 0.5, 0.3].map(|a| IParams::VirtualSiteN { n: 3, a }).to_vec();
        lists[f].iatoms = vec![0, 4, 0, 1, 4, 1, 2, 4, 2];
    } else {
        lists[f].iatoms = vec![0, 4];
        lists[f].iatoms.extend(0..f.num_atoms() as i32 - 1);
    }
    (lists, params)
}

fn build(k: usize) -> VirtualSites {
    let (lists, params) = one(k);
    VirtualSites::new(&lists, &params, 5).unwrap()
}

fn with_site(x: [RVec; 4]) -> Vec<RVec> {
    let mut x = x.to_vec();
    x.push([1.0; 3]);
    x
}

fn dist(a: RVec, b: RVec) -> f32 {
    (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f32>().sqrt()
}

#[test]
fn geometry_of_the_fixed_distance_kinds() {
    let place = |k: usize| {
        let mut x = with_site(X);
        build(k).construct_positions(&mut x, None).unwrap();
        x[4]
    };
    assert_eq!(place(0), X[0]);
    assert!((dist(place(2), X[0]) - 0.12).abs() < 1e-6);
    assert!((dist(place(4), X[0]) - 0.11).abs() < 1e-6);
    // a = d cos(theta), b = d sin(theta).
    assert!((dist(place(5), X[0]) - 0.12f32.hypot(0.11)).abs() < 1e-6);
    assert!((dist(place(7), X[0]) - 0.3).abs() < 1e-6);
    assert!((dist(place(8), X[0]) - 0.3).abs() < 1e-6);
    for d in 0..3 {
        let two = X[0][d] * 0.88 + X[1][d] * 0.12;
        let n = 0.2 * X[0][d] + 0.5 * X[1][d] + 0.3 * X[2][d];
        assert!((place(1)[d] - two).abs() < 1e-6);
        assert!((place(9)[d] - n).abs() < 1e-6);
    }
}

#[test]
fn velocity_is_the_time_derivative_of_the_position() {
    let mut g = Gen::new(1);
    for k in 0..10 {
        let sites = build(k);
        let v: Vec<RVec> = (0..5).map(|_| g.point(-1.0, 1.0)).collect();
        let at = |t: f32| {
            let mut x = with_site(X);
            for (p, v) in x.iter_mut().zip(&v).take(4) {
                for d in 0..3 {
                    p[d] += t * v[d];
                }
            }
            sites.construct_positions(&mut x, None).unwrap();
            x
        };
        let mut vv = v.clone();
        sites.construct_velocities(&at(0.0), &mut vv, None).unwrap();
        let (lo, hi) = (at(-2e-3), at(2e-3));
        for d in 0..3 {
            let slope = (hi[4][d] - lo[4][d]) / 4e-3;
            assert!((slope - vv[4][d]).abs() < 5e-3, "kind {k}: {slope} {}", vv[4][d]);
        }
        assert_eq!(vv[..4], v[..4]);
        let (mut x2, mut v2) = (with_site(X), v.clone());
        sites.construct(&mut x2, &mut v2, None).unwrap();
        assert_eq!((x2, v2), (at(0.0), vv));
    }
}

#[test]
fn spreading_keeps_force_torque_and_power() {
    let mut g = Gen::new(2);
    for k in 0..10 {
        let sites = build(k);
        let mut x = with_site(X);
        let mut v: Vec<RVec> = (0..5).map(|_| g.point(-1.0, 1.0)).collect();
        sites.construct(&mut x, &mut v, None).unwrap();
        let mut f = vec![[0.0; 3]; 5];
        f[4] = g.point(-100.0, 100.0);
        let before = f.clone();
        let mut virial = [[0.0; 3]; 3];
        sites.spread_forces(&x, &mut f, VsiteVirial::NonLinear(&mut virial), None).unwrap();
        assert_eq!(f[4], [0.0; 3]);
        let total = |f: &[RVec], d: usize| f.iter().map(|f| f[d]).sum::<f32>();
        let torque = |f: &[RVec], d: usize| -> f32 {
            let (a, b) = ((d + 1) % 3, (d + 2) % 3);
            x.iter().zip(f).map(|(x, f)| x[a] * f[b] - x[b] * f[a]).sum()
        };
        for d in 0..3 {
            assert!((total(&f, d) - total(&before, d)).abs() < 1e-3, "kind {k}");
            assert!((torque(&f, d) - torque(&before, d)).abs() < 2e-3, "kind {k}");
        }
        let power = |f: &[RVec]| -> f32 {
            (0..5).map(|i| (0..3).map(|d| f[i][d] * v[i][d]).sum::<f32>()).sum()
        };
        assert!((power(&f) - power(&before)).abs() < 5e-3, "kind {k}: force is not the gradient");
        // The correction is the change of -1/2 sum x f; it vanishes for linear sites.
        let half = |f: &[RVec], p: usize, q: usize| -> f32 {
            x.iter().zip(f).map(|(x, f)| -0.5 * (x[p] - X[0][p]) * f[q]).sum()
        };
        for p in 0..3 {
            for q in 0..3 {
                let want = half(&f, p, q) - half(&before, p, q);
                assert!((virial[p][q] - want).abs() < 1e-4, "kind {k}: {} {want}", virial[p][q]);
                if [0, 1, 3, 9].contains(&k) {
                    assert!(want.abs() < 1e-4);
                }
            }
        }
    }
}

#[test]
fn shift_forces_give_the_same_virial_for_a_broken_molecule() {
    let b = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
    let pbc = Pbc::new(PbcType::Xyz, &b).unwrap();
    let shifts = calc_shifts(&b);
    let mut g = Gen::new(3);
    for k in 1..10 {
        let sites = build(k);
        let force = g.point(-100.0, 100.0);
        let virial = |x: &mut Vec<RVec>| {
            sites.construct_positions(x, Some(&pbc)).unwrap();
            let mut f = vec![[0.0; 3]; 5];
            f[4] = force;
            let mut fshift = vec![[0.0; 3]; NUM_SHIFT_VECTORS];
            sites.spread_forces(x, &mut f, VsiteVirial::Pbc(&mut fshift), Some(&pbc)).unwrap();
            // sum x f + sum shift fshift, per dimension of position and force.
            let mut out = [[0.0f32; 3]; 3];
            for (x, f) in x.iter().zip(&f).chain(shifts.iter().zip(&fshift)) {
                for p in 0..3 {
                    for q in 0..3 {
                        out[p][q] += x[p] * f[q];
                    }
                }
            }
            (out, f)
        };
        let mut whole = with_site(X);
        let (_, forces) = virial(&mut whole);
        for moved in 0..5 {
            // Broken over all three boundaries.
            let mut x = with_site(X);
            for d in 0..3 {
                x[moved][d] -= 2.0;
            }
            let mut before = [[0.0f32; 3]; 3];
            let (after, f) = virial(&mut x);
            for (a, b) in f.iter().flatten().zip(forces.iter().flatten()) {
                assert!((a - b).abs() < 1e-3, "kind {k} atom {moved}");
            }
            // With shift forces the force on the site itself has moved to its atoms
            // without a change, except for the non-linear part, which is that of the
            // whole molecule.
            let mut linear = [[0.0f32; 3]; 3];
            sites
                .spread_forces(
                    &whole,
                    &mut {
                        let mut f = vec![[0.0; 3]; 5];
                        f[4] = force;
                        f
                    },
                    VsiteVirial::NonLinear(&mut linear),
                    None,
                )
                .unwrap();
            for p in 0..3 {
                for q in 0..3 {
                    before[p][q] = x[4][p] * force[q] - 2.0 * linear[p][q];
                    assert!(
                        (after[p][q] - before[p][q]).abs() < 2e-3,
                        "kind {k} atom {moved}: {} {}",
                        after[p][q],
                        before[p][q]
                    );
                }
            }
        }
    }
}

#[test]
fn sites_of_sites_and_periodic_images() {
    // Atom 3 is halfway between 0 and 1, atom 2 halfway between 0 and 3.
    let mut lists = InteractionLists::default();
    let params =
        [0.5, 0.0].map(|a| IParams::VirtualSite { a, b: 0.25, c: 0.0, d: 0.0, e: 0.0, f: 0.0 });
    lists[InteractionFunction::VirtualSite2].iatoms = vec![0, 3, 0, 1];
    lists[InteractionFunction::VirtualSite3].iatoms = vec![1, 2, 0, 1, 3];
    let sites = VirtualSites::new(&lists, &params, 4).unwrap();
    assert_eq!((sites.len(), sites.is_empty()), (2, false));
    let mut x = vec![[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [9.0; 3], [9.0; 3]];
    sites.construct_positions(&mut x, None).unwrap();
    assert!((x[3][0] - 0.2).abs() < 1e-6 && (x[2][0] - 0.05).abs() < 1e-6);
    let mut f = vec![[0.0; 3], [0.0; 3], [1.0, 0.0, 0.0], [0.0; 3]];
    sites.spread_forces(&x, &mut f, VsiteVirial::None, None).unwrap();
    assert!((f[0][0] - 0.875).abs() < 1e-6 && (f[1][0] - 0.125).abs() < 1e-6);
    // The site stays in the image where it was.
    let pbc = Pbc::new(PbcType::Xyz, &[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]).unwrap();
    let mut x = vec![[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0; 3], [2.1, 0.0, 0.0]];
    sites.construct_positions(&mut x, Some(&pbc)).unwrap();
    assert!((x[3][0] - 2.2).abs() < 1e-6, "{:?}", x[3]);
}

fn topology(edit: impl Fn(&mut InteractionLists)) -> Mtop {
    let mut molt = MolType::default();
    molt.atoms.atom = vec![Atom::default(); 3];
    edit(&mut molt.ilist);
    let iparams = vec![
        IParams::VirtualSite { a: 0.5, b: 0.0, c: 0.0, d: 0.0, e: 0.0, f: 0.0 },
        IParams::VirtualSiteN { n: 2, a: 0.5 },
    ];
    Mtop {
        ffparams: FfParams { iparams, ..FfParams::default() },
        moltype: vec![molt],
        molblock: vec![MolBlock { type_: 0, nmol: 4, ..MolBlock::default() }],
        ..Mtop::default()
    }
}

/// The three cases of upstream's `mdlib/tests/vsite.cpp`, and counts.
#[test]
fn hierarchy() {
    use InteractionFunction as F;
    let lower = topology(|l| {
        l[F::VirtualSite1].iatoms = vec![0, 1, 0];
        l[F::VirtualSite2].iatoms = vec![0, 2, 0, 1];
    });
    check_vsite_hierarchy(&lower).unwrap();
    assert_eq!(count_nonlinear_vsites(&lower), 4);
    assert_eq!(count_inter_update_group_sites(&lower, &[]).unwrap(), 8);
    assert_eq!(count_inter_update_group_sites(&lower, &[vec![0, 0, 1]]).unwrap(), 4);
    assert_eq!(count_inter_update_group_sites_exact(&lower, &[vec![0, 0, 1]]).unwrap(), 4);
    assert!(count_inter_update_group_sites(&lower, &[vec![0, 0]]).is_err());
    let higher = topology(|l| {
        l[F::VirtualSite2].iatoms = vec![0, 2, 0, 1];
        l[F::VirtualSite1].iatoms = vec![0, 1, 2];
    });
    let equal = topology(|l| l[F::VirtualSite1].iatoms = vec![0, 1, 0, 0, 2, 1]);
    let first_of_n = topology(|l| {
        l[F::VirtualSite1].iatoms = vec![0, 1, 0];
        l[F::VirtualSiteN].iatoms = vec![1, 2, 1, 1, 2, 0];
    });
    check_vsite_hierarchy(&first_of_n).unwrap();
    check_vsite_hierarchy_strict(&lower).unwrap();
    for t in [&higher, &equal] {
        assert!(matches!(check_vsite_hierarchy(t), Err(GmxError::InvalidInput(_))));
    }
    for t in [&higher, &equal, &first_of_n] {
        assert!(matches!(check_vsite_hierarchy_strict(t), Err(GmxError::InvalidInput(_))));
    }
}

#[test]
fn bad_input_is_an_error() {
    let refused = |k: usize, list: &[i32]| {
        let (mut lists, params) = one(k);
        lists[VSITE_FUNCTIONS[k]].iatoms = list.to_vec();
        assert!(
            matches!(VirtualSites::new(&lists, &params, 5), Err(GmxError::InvalidInput(_))),
            "{k} {list:?}"
        );
    };
    refused(1, &[0, 4, 0]);
    refused(1, &[0, 4, 0, 5]);
    refused(1, &[0, -1, 0, 1]);
    refused(1, &[1, 4, 0, 1]);
    refused(1, &[0, 4, 0, 4]);
    refused(1, &[0, 4, 0, 1, 0, 4, 1, 2]);
    refused(9, &[0, 4, 0]);
    refused(9, &[-1, 4, 0, 1, 4, 1, 2, 4, 2]);
    refused(9, &[0, 4, 0, 1, 3, 1, 2, 4, 2]);
    let sites = build(1);
    let x = with_site(X);
    let mut short = vec![[0.0; 3]; 4];
    assert!(sites.construct_positions(&mut short, None).is_err());
    assert!(sites.construct_velocities(&x, &mut short, None).is_err());
    assert!(sites.spread_forces(&x, &mut short, VsiteVirial::None, None).is_err());
    let mut fshift = vec![[0.0; 3]; 3];
    let mut f = x.clone();
    assert!(sites.spread_forces(&x, &mut f, VsiteVirial::Pbc(&mut fshift), None).is_err());
}
