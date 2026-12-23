// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties of LINCS that hold without the reference implementation.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_constraints::{Lincs, LincsOptions, LincsVariable, count_flexible_constraints};
use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::{GmxError, RVec};
use gmx_testkit::Gen;
use gmx_topology::{Atom, FfParams, IParams, InteractionFunction, MolBlock, MolType, Mtop};

const OPT: LincsOptions =
    LincsOptions { fep: false, delta_t: 0.002, warn_angle: 30.0, max_warn: 0 };

fn dist(a: RVec, b: RVec) -> f32 {
    (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f32>().sqrt()
}

/// A chain of `n` atoms with bonds of 0.1 nm along a zigzag.
fn chain(n: usize) -> (Vec<RVec>, Vec<i32>, Vec<f32>) {
    let x: Vec<RVec> =
        (0..n).map(|i| [0.08 * i as f32, if i % 2 == 0 { 0.0 } else { 0.06 }, 0.0]).collect();
    let iatoms = (1..n).flat_map(|i| [0, i as i32 - 1, i as i32]).collect();
    let invmass = (0..n).map(|i| if i % 2 == 0 { 1.0 / 12.0 } else { 1.0 }).collect();
    (x, iatoms, invmass)
}

fn mtop(natoms: usize, iatoms: &[i32], iparams: &[IParams], nmol: i32) -> Mtop {
    let mut molt = MolType::default();
    molt.atoms.atom = vec![Atom { m: 1.0, m_b: 1.0, ..Atom::default() }; natoms];
    molt.ilist[InteractionFunction::Constraints].iatoms = iatoms.to_vec();
    Mtop {
        ffparams: FfParams { iparams: iparams.to_vec(), ..FfParams::default() },
        moltype: vec![molt],
        molblock: vec![MolBlock { type_: 0, nmol, ..MolBlock::default() }],
        ..Mtop::default()
    }
}

fn length(d: f32) -> IParams {
    IParams::Constraint { d_a: d, d_b: d }
}

fn lincs(iatoms: &[i32], ip: &[IParams], invmass: &[f32], n_iter: usize, n_order: usize) -> Lincs {
    let top = mtop(invmass.len(), iatoms, ip, 1);
    let mut li = Lincs::from_mtop(&top, n_iter, n_order, true, 0).unwrap();
    li.set_constraints(iatoms, ip, invmass, 0.0, true).unwrap();
    li
}

fn shaken(g: &mut Gen, x: &[RVec], step: f32) -> Vec<RVec> {
    x.iter()
        .map(|p| {
            let d = g.point(-step, step);
            [p[0] + d[0], p[1] + d[1], p[2] + d[2]]
        })
        .collect()
}

#[test]
fn lincs_restores_lengths_and_conserves_momentum() {
    let mut g = Gen::new(0x4c49_4e43);
    let (x, iatoms, invmass) = chain(10);
    let ip = [length(0.1)];
    let mut li = lincs(&iatoms, &ip, &invmass, 2, 8);
    let before = shaken(&mut g, &x, 0.003);
    let mut after = before.clone();
    let v0: Vec<RVec> = (0..10).map(|_| g.point(-1.0, 1.0)).collect();
    let mut v = v0.clone();
    let mut vir = [[0.0f32; 3]; 3];
    let report = li
        .constrain_positions(
            &OPT,
            &invmass,
            &x,
            &mut after,
            None,
            0.0,
            None,
            500.0,
            Some(&mut v),
            Some(&mut vir),
            true,
        )
        .unwrap();
    assert!(report.ok && !report.warn && report.warnings.is_empty());
    for e in iatoms.chunks_exact(3) {
        let d = dist(after[e[1] as usize], after[e[2] as usize]);
        assert!((d - 0.1).abs() < 1e-6, "length {d}");
    }
    assert!(li.rmsd() < 1e-5 && li.rmsd() > 0.0, "{}", li.rmsd());
    // No net momentum, and the velocities change by the displacement over the time step.
    for d in 0..3 {
        let p: f32 = (0..10).map(|i| (after[i][d] - before[i][d]) / invmass[i]).sum();
        assert!(p.abs() < 1e-5, "momentum {p}");
        for i in 0..10 {
            let dv = (after[i][d] - before[i][d]) * 500.0;
            assert!((v[i][d] - v0[i][d] - dv).abs() < 1e-3);
        }
    }
    // The tensor is minus the sum of position times mass-weighted displacement.
    for a in 0..3 {
        for b in 0..3 {
            let want: f64 = (0..10)
                .map(|i| {
                    f64::from(x[i][a]) * f64::from(after[i][b] - before[i][b])
                        / f64::from(invmass[i])
                })
                .sum();
            let got = -f64::from(vir[a][b]);
            assert!((got - want).abs() < 1e-5, "virial {a}{b}: {got} and {want}");
        }
    }
}

#[test]
fn higher_order_and_more_iterations_are_more_accurate() {
    let mut g = Gen::new(0x4c49_4e44);
    let (x, iatoms, invmass) = chain(30);
    let prime = shaken(&mut g, &x, 0.003);
    let rmsd = |n_iter, n_order| {
        let mut li = lincs(&iatoms, &[length(0.1)], &invmass, n_iter, n_order);
        let mut out = prime.clone();
        li.constrain_positions(
            &OPT, &invmass, &x, &mut out, None, 0.0, None, 0.0, None, None, true,
        )
        .unwrap();
        li.rmsd()
    };
    let by_order: Vec<f32> = [0, 1, 2, 3].iter().map(|&o| rmsd(3, o)).collect();
    assert!(by_order.windows(2).all(|w| w[1] < w[0]), "{by_order:?}");
    let by_iter: Vec<f32> = [0, 1, 2].iter().map(|&i| rmsd(i, 8)).collect();
    assert!(by_iter.windows(2).all(|w| w[1] < w[0]), "{by_iter:?}");
}

#[test]
fn triangles_get_extra_recursions() {
    // A rigid water: three constraints, all in one triangle.
    let x: Vec<RVec> = vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [-0.0333, 0.0943, 0.0]];
    let ip = [length(0.1), length(dist(x[1], x[2]))];
    let iatoms = [0, 0, 1, 0, 0, 2, 1, 1, 2];
    let invmass = [1.0f32 / 16.0, 1.0, 1.0];
    let top = mtop(3, &iatoms, &ip, 5);
    let li = Lincs::from_mtop(&top, 1, 4, true, 0).unwrap();
    assert_eq!(li.num_triangle_constraints(), 15);
    assert_eq!(li.num_constraints(), 0);
    let mut g = Gen::new(3);
    let prime = shaken(&mut g, &x, 0.002);
    let mut with = lincs(&iatoms, &ip, &invmass, 1, 4);
    let mut out = prime.clone();
    with.constrain_positions(&OPT, &invmass, &x, &mut out, None, 0.0, None, 0.0, None, None, true)
        .unwrap();
    // The same constraints, set up as if the topology had no triangles.
    let chain_top = mtop(3, &iatoms[..6], &ip, 1);
    let mut without = Lincs::from_mtop(&chain_top, 1, 4, true, 0).unwrap();
    assert_eq!(without.num_triangle_constraints(), 0);
    without.set_constraints(&iatoms, &ip, &invmass, 0.0, true).unwrap();
    let mut out = prime.clone();
    without
        .constrain_positions(&OPT, &invmass, &x, &mut out, None, 0.0, None, 0.0, None, None, true)
        .unwrap();
    assert!(with.rmsd() < 0.5 * without.rmsd(), "{} {}", with.rmsd(), without.rmsd());
}

#[test]
fn projection_removes_velocities_along_the_constraints_only() {
    let mut g = Gen::new(0x4c49_4e45);
    let (x, iatoms, invmass) = chain(8);
    for econq in [LincsVariable::Derivative, LincsVariable::Force] {
        let mut li = lincs(&iatoms, &[length(0.1)], &invmass, 1, 40);
        let f: Vec<RVec> = (0..8).map(|_| g.point(-1.0, 1.0)).collect();
        let mut out = f.clone();
        li.project(econq, &invmass, &x, &f, &mut out, None, None, None).unwrap();
        for e in iatoms.chunks_exact(3) {
            let (i, j) = (e[1] as usize, e[2] as usize);
            let along: f32 =
                (0..3).map(|d| (x[i][d] - x[j][d]) * (out[i][d] - out[j][d]) / 0.1).sum();
            assert!(along.abs() < 1e-3, "{econq:?}: {along}");
        }
        // Projecting again changes nothing.
        let mut again = out.clone();
        li.project(econq, &invmass, &x, &out, &mut again, None, None, None).unwrap();
        for (a, b) in out.iter().flatten().zip(again.iter().flatten()) {
            assert!((a - b).abs() < 1e-3);
        }
    }
}

#[test]
fn dhdl_is_the_derivative_of_the_constrained_length() {
    // Two unit masses on a line, one constraint: the multiplier is known exactly.
    let x = [[0.0f32, 0.0, 0.0], [0.1, 0.0, 0.0]];
    let ip = [IParams::Constraint { d_a: 0.1, d_b: 0.12 }];
    let invmass = [1.0f32, 1.0];
    let mut li = lincs(&[0, 0, 1], &ip, &invmass, 1, 4);
    let opt = LincsOptions { fep: true, ..OPT };
    let mut out = x;
    let mut dvdl = 0.0;
    li.constrain_positions(
        &opt,
        &invmass,
        &x,
        &mut out,
        None,
        0.5,
        Some(&mut dvdl),
        0.0,
        None,
        None,
        false,
    )
    .unwrap();
    assert!((dist(out[0], out[1]) - 0.11).abs() < 1e-7);
    // Force = reduced mass times the missing length over dt^2, times the change of length.
    let want = 0.5 * 0.01 / (0.002f32 * 0.002) * 0.02;
    assert!((dvdl - want).abs() < 1e-3 * want, "{dvdl} {want}");
    assert_eq!(li.rmsd(), 0.0);
}

#[test]
fn flexible_constraints_keep_their_length_and_are_left_out_of_minimization() {
    let (x, _, invmass) = chain(3);
    let ip = [length(0.1), length(0.0)];
    let iatoms = [0, 0, 1, 1, 1, 2];
    let top = mtop(3, &iatoms, &ip, 1);
    assert_eq!(count_flexible_constraints(&top).unwrap(), 1);
    let mut li = Lincs::from_mtop(&top, 2, 8, true, 1).unwrap();
    li.set_constraints(&iatoms, &ip, &invmass, 0.0, true).unwrap();
    assert_eq!(li.num_constraints(), 2);
    let start = vec![x[0], x[1], [x[2][0] + 0.02, x[2][1], x[2][2]]];
    let mut out = shaken(&mut Gen::new(5), &start, 0.002);
    li.constrain_positions(
        &OPT, &invmass, &start, &mut out, None, 0.0, None, 0.0, None, None, false,
    )
    .unwrap();
    assert!((dist(out[1], out[2]) - dist(start[1], start[2])).abs() < 1e-6);
    // The next step takes the length of its own start.
    let start = out.clone();
    let start = vec![start[0], start[1], [start[2][0] + 0.01, start[2][1], start[2][2]]];
    let mut out = shaken(&mut Gen::new(6), &start, 0.002);
    li.constrain_positions(
        &OPT, &invmass, &start, &mut out, None, 0.0, None, 0.0, None, None, false,
    )
    .unwrap();
    assert!((dist(out[1], out[2]) - dist(start[1], start[2])).abs() < 1e-6);
    li.set_constraints(&iatoms, &ip, &invmass, 0.0, false).unwrap();
    assert_eq!(li.num_constraints(), 1);
    // A length of zero in one state only is not flexible.
    let ip = [length(0.1), IParams::Constraint { d_a: 0.0, d_b: 0.1 }];
    assert_eq!(count_flexible_constraints(&mtop(3, &iatoms, &ip, 1)).unwrap(), 0);
}

#[test]
fn bonds_across_the_box_edge_are_whole() {
    let pbc = Pbc::new(PbcType::Xyz, &[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]).unwrap();
    let x = [[0.02f32, 1.0, 1.0], [1.92, 1.0, 1.0]];
    let mut out = [[0.025f32, 1.001, 1.0], [1.915, 1.0, 1.0]];
    let invmass = [1.0f32, 1.0];
    let mut li = lincs(&[0, 0, 1], &[length(0.1)], &invmass, 1, 4);
    li.constrain_positions(
        &OPT,
        &invmass,
        &x,
        &mut out,
        Some(&pbc),
        0.0,
        None,
        0.0,
        None,
        None,
        true,
    )
    .unwrap();
    let dx = pbc.dx_aiuc(out[0], out[1]).0;
    assert!((dist(dx, [0.0; 3]) - 0.1).abs() < 1e-6);
    assert!(dx[0] > 0.0);
}

#[test]
fn large_rotations_are_reported_and_too_many_are_an_error() {
    let x = [[0.0f32, 0.0, 0.0], [0.1, 0.0, 0.0]];
    let prime = [[0.0f32, 0.0, 0.0], [0.05, 0.09, 0.0]];
    let invmass = [1.0f32, 1.0];
    let run = |max_warn: i32| {
        let mut li = lincs(&[0, 0, 1], &[length(0.1)], &invmass, 1, 4);
        let mut out = prime;
        let opt = LincsOptions { max_warn, ..OPT };
        let r = li.constrain_positions(
            &opt, &invmass, &x, &mut out, None, 0.0, None, 0.0, None, None, false,
        );
        (r, li.warn_count())
    };
    let (report, count) = run(10);
    let report = report.unwrap();
    assert!(report.warn && count == 1);
    let w = report.warnings[0];
    assert_eq!(w.atoms, [0, 1]);
    assert!(w.angle > 30.0 && w.angle < 90.0, "{w:?}");
    assert!((w.previous - 0.1).abs() < 1e-6 && w.constraint == 0.1);
    assert_eq!(report.deviations.unwrap().num_constraints, 1);
    assert!(matches!(run(0).0, Err(GmxError::InconsistentInput(_))));
    // Warnings turned off: a failure is still a failure.
    let mut li = lincs(&[0, 0, 1], &[length(0.1)], &invmass, 1, 4);
    let mut out = [[0.0f32, 0.0, 0.0], [0.05, 0.9, 0.0]];
    let opt = LincsOptions { max_warn: i32::MAX, ..OPT };
    let report = li
        .constrain_positions(&opt, &invmass, &x, &mut out, None, 0.0, None, 0.0, None, None, false)
        .unwrap();
    assert!(report.warn && !report.ok);
    // No list and no count.
    let (report, count) = run(i32::MAX);
    let report = report.unwrap();
    assert!(report.warn && report.ok && report.warnings.is_empty() && count == 0);
}

#[test]
fn bad_input_is_an_error() {
    let ip = [length(0.1), IParams::None];
    let top = mtop(3, &[0, 0, 1], &ip, 1);
    let mut li = Lincs::from_mtop(&top, 1, 4, true, 0).unwrap();
    let m = [1.0f32; 3];
    for list in
        [&[0, 0][..], &[0, 0, 3], &[0, -1, 1], &[1, 0, 1], &[2, 0, 1], &[-1, 0, 1], &[0, 1, 1]]
    {
        let r = li.set_constraints(list, &ip, &m, 0.0, true);
        assert!(matches!(r, Err(GmxError::InvalidInput(_))), "{list:?}");
    }
    assert!(Lincs::from_mtop(&mtop(2, &[0, 0, 2], &ip, 1), 1, 4, true, 0).is_err());
    assert!(Lincs::from_mtop(&mtop(2, &[0, 0, 1], &ip, -1), 1, 4, true, 0).is_err());
    li.set_constraints(&[0, 0, 2], &ip, &m, 0.0, true).unwrap();
    let x = [[0.0f32; 3]; 3];
    let mut short = [[0.0f32; 3]; 2];
    let r =
        li.constrain_positions(&OPT, &m, &x, &mut short, None, 0.0, None, 0.0, None, None, false);
    assert!(matches!(r, Err(GmxError::InvalidInput(_))));
    assert!(
        li.project(LincsVariable::Force, &m, &x[..1], &x, &mut x.clone(), None, None, None)
            .is_err()
    );

    // A triangle with one constraint coupled to more than 31 others.
    let n = 36;
    let mut list = vec![0, 0, 1, 0, 0, 2, 0, 1, 2];
    list.extend((3..n).flat_map(|i| [0, 0, i]));
    let m = vec![1.0f32; n as usize];
    let mut li = Lincs::from_mtop(&mtop(n as usize, &list, &ip, 1), 1, 4, true, 0).unwrap();
    assert!(matches!(
        li.set_constraints(&list, &ip, &m, 0.0, true),
        Err(GmxError::InvalidInput(_))
    ));
}

/// Work that is shared by threads gives the same bits as each molecule alone, whether the
/// constraints of molecules lie one after the other or are mixed.
#[test]
fn many_molecules_are_like_each_alone() {
    let mut g = Gen::new(0x4c49_4e45);
    let ip = [length(0.1), length(0.12)];
    let pbc = Pbc::new(PbcType::Xyz, &[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]).unwrap();
    for mixed in [false, true] {
        // Chains of 1 to 12 atoms, triangles, and one long chain that cannot be cut.
        let (mut x, mut invmass) = (Vec::new(), Vec::new());
        let mut molecules: Vec<(std::ops::Range<usize>, Vec<[i32; 3]>)> = Vec::new();
        for m in 0..400 {
            let n = if m == 200 { 150 } else { g.int(1, 12) as usize };
            let (at, iatoms, masses) = chain(n);
            let (origin, first) = (g.point(-1.0, 6.0), x.len());
            x.extend(at.iter().map(|a| [a[0] + origin[0], a[1] + origin[1], a[2] + origin[2]]));
            invmass.extend(masses);
            let mut bonds: Vec<[i32; 3]> =
                iatoms.chunks_exact(3).map(|e| [0, e[1], e[2]]).collect();
            if n == 3 {
                bonds.push([1, 0, 2]);
            }
            molecules.push((first..first + n, bonds));
        }
        let iatoms_of = |m: &(std::ops::Range<usize>, Vec<[i32; 3]>)| -> Vec<[i32; 3]> {
            m.1.iter().map(|e| [e[0], e[1] + m.0.start as i32, e[2] + m.0.start as i32]).collect()
        };
        let mut all: Vec<[i32; 3]> = molecules.iter().flat_map(iatoms_of).collect();
        if mixed {
            // Two halves in turn, as when some constraints exclude non-bonded pairs.
            let (even, odd): (Vec<_>, Vec<_>) =
                all.iter().enumerate().partition(|(i, _)| i % 2 == 0);
            all = even.into_iter().chain(odd).map(|(_, e)| *e).collect();
        }
        let prime = shaken(&mut g, &x, 0.004);
        let v0 = shaken(&mut g, &x, 1.0);

        let solve = |iatoms: &[i32], range: std::ops::Range<usize>, threads: usize| {
            let invmass = &invmass[range.clone()];
            let mut li = lincs(iatoms, &ip, invmass, 2, 4);
            li.set_team(&std::sync::Arc::new(gmx_parallel::Team::new(threads).unwrap()));
            let (mut out, mut v) = (prime[range.clone()].to_vec(), v0[range.clone()].to_vec());
            let mut vir = [[0.0; 3]; 3];
            let report = li
                .constrain_positions(
                    &OPT,
                    invmass,
                    &x[range],
                    &mut out,
                    Some(&pbc),
                    0.0,
                    None,
                    500.0,
                    Some(&mut v),
                    Some(&mut vir),
                    true,
                )
                .unwrap();
            (out, v, vir, report)
        };
        let whole = solve(all.as_flattened(), 0..x.len(), 1);
        assert!(whole.3.ok && !whole.3.warn);
        for threads in [2, 5] {
            assert_eq!(solve(all.as_flattened(), 0..x.len(), threads), whole);
        }
        // Mixing changes the order of the sums within a molecule.
        if !mixed {
            for (range, bonds) in &molecules {
                let alone = solve(bonds.as_flattened(), range.clone(), 1);
                assert_eq!(whole.0[range.clone()], alone.0);
                assert_eq!(whole.1[range.clone()], alone.1);
            }
        }
    }
}

/// A constraint that rotates too far is found in any group.
#[test]
fn a_warning_from_any_molecule() {
    let ip = [length(0.1)];
    let n = 1000;
    let x: Vec<RVec> = (0..2 * n).map(|i| [0.1 * (i % 2) as f32, (i / 2) as f32, 0.0]).collect();
    let iatoms: Vec<i32> = (0..n).flat_map(|m| [0, 2 * m, 2 * m + 1]).collect();
    let invmass = vec![1.0; x.len()];
    let options = LincsOptions { max_warn: 10, ..OPT };
    for bad in [None, Some(0), Some(517), Some(n - 1)] {
        let mut out = x.clone();
        if let Some(m) = bad {
            out[2 * m as usize + 1] = [0.0, m as f32 + 0.1, 0.0];
        }
        let mut li = lincs(&iatoms, &ip, &invmass, 1, 4);
        li.set_team(&std::sync::Arc::new(gmx_parallel::Team::new(3).unwrap()));
        let report = li
            .constrain_positions(
                &options, &invmass, &x, &mut out, None, 0.0, None, 0.0, None, None, false,
            )
            .unwrap();
        assert_eq!(report.warn, bad.is_some());
        let atoms: Vec<[usize; 2]> = report.warnings.iter().map(|w| w.atoms).collect();
        let wanted = bad.map(|m| [2 * m as usize, 2 * m as usize + 1]);
        assert_eq!(atoms, wanted.into_iter().collect::<Vec<_>>());
    }
}
