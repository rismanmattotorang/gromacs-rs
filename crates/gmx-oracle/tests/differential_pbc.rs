// SPDX-License-Identifier: LGPL-2.1-or-later
//! Differential tests: `gmx_core::pbc` against the C++ oracle. Tolerance class T0.
//!
//! GROMACS prints warnings to stderr for the unsupported boxes exercised here.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::pbc::{self, BoxCenter, Pbc, PbcDx, PbcType};
use gmx_core::{DVec, IVec, Matrix3, RVec};
use gmx_oracle::oracle::{self, OraclePbc};
use gmx_testkit::cmp::{assert_bits_eq, flat};
use gmx_testkit::{Gen, boxes};

const ALL_TYPES: [PbcType; 5] =
    [PbcType::Xyz, PbcType::No, PbcType::XY, PbcType::Screw, PbcType::Unset];
const CENTERS: [BoxCenter; 3] = [BoxCenter::Tric, BoxCenter::Rect, BoxCenter::Zero];

/// Catalogue boxes plus random ones: supported, at the limit, and beyond it.
fn all_boxes(seed: u64, random: usize) -> Vec<Matrix3> {
    let mut g = Gen::new(seed);
    let mut out: Vec<Matrix3> =
        boxes::supported().iter().chain(boxes::unusual().iter()).map(|b| b.matrix).collect();
    for i in 0..random {
        let skew = [0.0, 0.6, 1.0, 1.0, 1.003, 1.3][i % 6];
        out.push(boxes::random(&mut g, skew));
        if i % 3 == 0 {
            out.push(boxes::random_lattice(&mut g));
        }
    }
    out.extend(boxes::limits(&mut g));
    out
}

fn assert_pbc_eq(ours: &Pbc, theirs: &OraclePbc, case: &dyn std::fmt::Debug) {
    assert_eq!(ours.pbc_type() as i32, theirs.pbc_type, "pbcType {case:?}");
    assert_eq!(ours.ndim_epbc(), theirs.ndim_epbc, "ndim_ePBC {case:?}");
    assert_eq!(ours.dx_kind() as i32, theirs.dx_kind, "pbcTypeDX {case:?}");
    if ours.pbc_type() == PbcType::No {
        return; // GROMACS leaves the remaining fields unset.
    }
    assert_eq!(ours.dim(), theirs.dim, "dim {case:?}");
    assert_bits_eq(&flat(&ours.box_()), &flat(&theirs.box_), case);
    assert_bits_eq(&ours.fbox_diag(), &theirs.fbox_diag, case);
    assert_bits_eq(&ours.hbox_diag(), &theirs.hbox_diag, case);
    assert_bits_eq(&ours.mhbox_diag(), &theirs.mhbox_diag, case);
    assert_bits_eq(&[ours.max_cutoff2()], &[theirs.max_cutoff2], case);
    assert_eq!(ours.ntric_vec(), theirs.tric_vec.len(), "ntric_vec {case:?}");
    assert_eq!(
        &ours.tric_shift()[..ours.ntric_vec()],
        &theirs.tric_shift[..],
        "tric_shift {case:?}"
    );
    assert_bits_eq(&flat(&ours.tric_vec()[..ours.ntric_vec()]), &flat(&theirs.tric_vec), case);
    assert_eq!(ours.box_problem().is_some(), ours.dx_kind() == PbcDx::Unsupported);
}

#[test]
fn set_pbc_matches_for_every_box_and_type() {
    let mut triclinic_with_vectors = 0;
    let all = all_boxes(0x9bc0_0001, 600);
    for b in &all {
        for t in ALL_TYPES {
            let ours = Pbc::new(t, b).unwrap();
            let theirs = oracle::set_pbc(t, None, false, b).unwrap().unwrap();
            assert_pbc_eq(&ours, &theirs, &(t, b));
            if ours.ntric_vec() > 0 {
                triclinic_with_vectors += 1;
            }
            assert_eq!(
                pbc::check_box(t, b).map(str::to_owned),
                oracle::check_box(t, b),
                "{t:?} {b:?}"
            );
            assert_bits_eq(&[pbc::max_cutoff2(t, b)], &[oracle::max_cutoff2(t, b)], &(t, b));
        }
        assert_eq!(pbc::guess_pbc_type(b) as i32, oracle::guess_pbc_type(b), "{b:?}");
    }
    println!(
        "set_pbc: {} boxes x 5 types, {triclinic_with_vectors} with correction vectors",
        all.len()
    );
    assert!(triclinic_with_vectors > 100, "the generator must exercise triclinic corrections");
}

/// Numbers of cells of a domain decomposition. A screw needs more than one along x.
fn cells(g: &mut Gen, t: PbcType) -> IVec {
    let first = if t == PbcType::Screw { 2 } else { 1 };
    [g.int(first, 4) as i32, g.int(1, 4) as i32, g.int(1, 4) as i32]
}

#[test]
fn set_pbc_dd_matches() {
    let mut g = Gen::new(0x9bc0_0002);
    let mut kinds = std::collections::BTreeSet::new();
    for b in all_boxes(0x9bc0_0003, 300) {
        for t in [PbcType::Xyz, PbcType::XY, PbcType::No, PbcType::Screw] {
            for _ in 0..6 {
                let cells = cells(&mut g, t);
                let single = g.chance(0.5);
                let ours = Pbc::new_dd(t, Some(cells), single, &b).unwrap();
                let theirs = oracle::set_pbc(t, Some(cells), single, &b).unwrap();
                assert_eq!(ours.is_some(), theirs.is_some(), "{t:?} {cells:?} {single} {b:?}");
                if let (Some(o), Some(th)) = (&ours, &theirs) {
                    assert_pbc_eq(o, th, &(t, cells, single, b));
                    kinds.insert(o.dx_kind() as i32);
                }
            }
        }
    }
    // Rectangular, triclinic, both 2-D and both 1-D algorithms must have been selected.
    for k in 1..=6 {
        assert!(kinds.contains(&k), "dx kind {k} not exercised: {kinds:?}");
    }
    // Screw with one cell in x is an internal error on both sides (GROMACS: gmx_incons).
    assert!(
        Pbc::new_dd(PbcType::Screw, Some([1, 1, 1]), false, &boxes::rectangular(3.0, 3.0, 3.0))
            .is_err()
    );
}

/// Boxes and types for which GROMACS' reduction loops terminate.
fn dx_cases(seed: u64, random: usize) -> Vec<(PbcType, Matrix3)> {
    let mut out = Vec::new();
    for b in all_boxes(seed, random) {
        for t in ALL_TYPES {
            // The oracle wrapper applies the termination guard; keep what it accepts.
            if oracle::pbc_dx(t, &b, &[[0.0; 3]], &[[0.0; 3]]).is_ok() {
                out.push((t, b));
            }
        }
    }
    out
}

#[test]
fn pbc_dx_is_bit_identical() {
    let mut g = Gen::new(0x9bc0_0004);
    let cases = dx_cases(0x9bc0_0005, 240);
    let mut pairs = 0usize;
    let mut kinds = std::collections::BTreeMap::<i32, usize>::new();
    for (t, b) in &cases {
        let n = 400;
        let x1 = g.points_around(b, n);
        let x2 = g.points_around(b, n);
        let p = Pbc::new(*t, b).unwrap();
        let ours: Vec<RVec> = x1.iter().zip(&x2).map(|(a, c)| p.dx(*a, *c)).collect();
        let theirs = oracle::pbc_dx(*t, b, &x1, &x2).unwrap();
        assert_bits_eq(&flat(&ours), &flat(&theirs), &(t, b));
        pairs += n;
        *kinds.entry(p.dx_kind() as i32).or_default() += n;
    }
    println!("pbc_dx: {pairs} pairs over {} setups, by algorithm {kinds:?}", cases.len());
    for k in [1, 2, 3, 4, 7] {
        assert!(
            kinds.get(&k).copied().unwrap_or(0) > 1000,
            "algorithm {k} under-tested: {kinds:?}"
        );
    }
}

#[test]
fn pbc_dx_double_is_bit_identical() {
    let mut g = Gen::new(0x9bc0_0006);
    let mut pairs = 0usize;
    for (t, b) in dx_cases(0x9bc0_0007, 120) {
        let n = 300;
        // Not far away from very small boxes.
        let l = f64::from(b[0][0]).min(1.0);
        let widen = |v: Vec<RVec>, g: &mut Gen| -> Vec<DVec> {
            v.iter()
                .map(|p| {
                    [
                        f64::from(p[0]) + l * g.f64(-1e-7, 1e-7),
                        f64::from(p[1]),
                        f64::from(p[2]) + l * g.f64(-1e-9, 1e-9),
                    ]
                })
                .collect()
        };
        let x1 = g.points_around(&b, n);
        let x1 = widen(x1, &mut g);
        let x2 = g.points_around(&b, n);
        let x2 = widen(x2, &mut g);
        let p = Pbc::new(t, &b).unwrap();
        let ours: Vec<DVec> = x1.iter().zip(&x2).map(|(a, c)| p.dx_f64(*a, *c)).collect();
        let theirs = oracle::pbc_dx_d(t, &b, &x1, &x2).unwrap();
        assert_bits_eq(&flat(&ours), &flat(&theirs), &(t, b));
        pairs += n;
    }
    println!("pbc_dx_d: {pairs} pairs");
}

#[test]
fn pbc_dx_with_cells_is_bit_identical() {
    let mut g = Gen::new(0x9bc0_0010);
    let mut pairs = 0usize;
    let mut kinds = std::collections::BTreeMap::<i32, usize>::new();
    for b in all_boxes(0x9bc0_0011, 200) {
        for t in [PbcType::Xyz, PbcType::XY, PbcType::Screw] {
            for _ in 0..4 {
                let (cells, single) = (cells(&mut g, t), g.chance(0.5));
                let n = 100;
                let (x1, x2) = (g.points_around(&b, n), g.points_around(&b, n));
                // Refused where GROMACS ends the program: one periodic dimension.
                let Ok(theirs) = oracle::pbc_dx_dd(t, Some(cells), single, &b, &x1, &x2) else {
                    continue;
                };
                let case = (t, cells, single, b);
                let p = Pbc::new_dd(t, Some(cells), single, &b).unwrap().unwrap();
                let ours: Vec<RVec> = x1.iter().zip(&x2).map(|(a, c)| p.dx(*a, *c)).collect();
                assert_bits_eq(&flat(&ours), &flat(&theirs), &case);

                let mut widen = |x: &[RVec]| -> Vec<DVec> {
                    x.iter().map(|p| p.map(|v| f64::from(v) * g.f64(1.0, 1.0 + 1e-8))).collect()
                };
                let (x1, x2) = (widen(&x1), widen(&x2));
                let ours: Vec<DVec> = x1.iter().zip(&x2).map(|(a, c)| p.dx_f64(*a, *c)).collect();
                let theirs = oracle::pbc_dx_d_dd(t, Some(cells), single, &b, &x1, &x2).unwrap();
                assert_bits_eq(&flat(&ours), &flat(&theirs), &case);
                pairs += 2 * n;
                *kinds.entry(p.dx_kind() as i32).or_default() += n;
            }
        }
    }
    println!("pbc_dx and pbc_dx_d with cells: {pairs} pairs, by algorithm {kinds:?}");
    for k in 1..=4 {
        assert!(kinds.get(&k).copied().unwrap_or(0) > 1000, "algorithm {k}: {kinds:?}");
    }
}

#[test]
fn pbc_dx_aiuc_is_bit_identical() {
    let mut g = Gen::new(0x9bc0_0008);
    let mut pairs = 0usize;
    let mut kinds = std::collections::BTreeMap::<i32, usize>::new();
    for b in all_boxes(0x9bc0_0009, 240) {
        for t in ALL_TYPES {
            // Without cells; then with a decomposition where GROMACS allows it.
            let mut setups: Vec<(Option<IVec>, bool)> = vec![(None, false)];
            if t != PbcType::Unset {
                for _ in 0..3 {
                    setups.push((Some(cells(&mut g, t)), g.chance(0.5)));
                }
            }
            for (cells, single) in setups {
                let n = 120;
                let x1 = g.points_around(&b, n);
                let x2 = g.points_around(&b, n);
                let p = match cells {
                    None => Some(Pbc::new(t, &b).unwrap()),
                    Some(c) => Pbc::new_dd(t, Some(c), single, &b).unwrap(),
                };
                let (dx_o, is_o) = oracle::pbc_dx_aiuc(t, cells, single, &b, &x1, &x2).unwrap();
                let Some(p) = p else {
                    continue; // set_pbc_dd returned null: no PBC treatment at all
                };
                let (dx, is): (Vec<RVec>, Vec<i32>) =
                    x1.iter().zip(&x2).map(|(a, c)| p.dx_aiuc(*a, *c)).unzip();
                assert_bits_eq(&flat(&dx), &flat(&dx_o), &(t, cells, single, b));
                assert_eq!(is, is_o, "shift indices {t:?} {cells:?} {single} {b:?}");
                pairs += n;
                *kinds.entry(p.dx_kind() as i32).or_default() += n;
            }
        }
    }
    println!("pbc_dx_aiuc: {pairs} pairs, by algorithm {kinds:?}");
    for k in 1..=7 {
        assert!(kinds.get(&k).copied().unwrap_or(0) > 500, "algorithm {k} under-tested: {kinds:?}");
    }
}

#[test]
fn box_geometry_helpers_are_bit_identical() {
    let all = all_boxes(0x9bc0_000a, 300);
    for b in &all {
        assert_bits_eq(&flat(&pbc::calc_shifts(b)), &flat(&oracle::calc_shifts(b)), b);
        assert_bits_eq(
            &flat(&pbc::calc_triclinic_images(b)),
            &flat(&oracle::calc_triclinic_images(b)),
            b,
        );
        for c in CENTERS {
            assert_bits_eq(&pbc::calc_box_center(c, b), &oracle::calc_box_center(c, b), &(c, b));
            assert_bits_eq(
                &flat(&pbc::calc_compact_unitcell_vertices(c, b)),
                &flat(&oracle::calc_compact_unitcell_vertices(c, b)),
                &(c, b),
            );
        }
    }
    let edges: Vec<i32> = pbc::compact_unitcell_edges().iter().map(|&e| e as i32).collect();
    assert_eq!(edges, oracle::compact_unitcell_edges());
    for t in [PbcType::Xyz, PbcType::No, PbcType::XY, PbcType::Screw] {
        assert_eq!(pbc::num_pbc_dimensions(t).unwrap(), oracle::num_pbc_dimensions(t).unwrap());
    }
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -2..=2 {
                let is = pbc::xyz_to_shift_index(x, y, z);
                assert_eq!(is, oracle::xyz_to_shift_index(x, y, z));
                assert_eq!(pbc::shift_index_to_xyz(is), oracle::shift_index_to_xyz(is));
                assert_eq!(pbc::shift_index_to_x_dim(is), oracle::shift_index_to_x_dim(is));
            }
        }
    }
}

#[test]
fn correct_box_matches() {
    let mut g = Gen::new(0x9bc0_000b);
    let mut corrected = 0;
    for _ in 0..3000 {
        let skew = g.pick(&[0.5, 1.0, 2.0, 6.0, 14.0]);
        let mut b = boxes::random(&mut g, skew);
        if g.chance(0.05) {
            b[2][2] = 0.0;
        }
        let Ok((theirs, changed_o)) = oracle::correct_box(&b) else {
            // Would need ten or more shifts: GROMACS aborts; ours must report an error
            // or finish, never hang.
            let mut ours = b;
            let _ = pbc::correct_box(&mut ours);
            continue;
        };
        let mut ours = b;
        let changed = pbc::correct_box(&mut ours).unwrap();
        assert_eq!(changed, changed_o, "{b:?}");
        assert_bits_eq(&flat(&ours), &flat(&theirs), &b);
        corrected += usize::from(changed);
    }
    println!("correct_box: {corrected} boxes needed correction");
    assert!(corrected > 300);
    // Ten shifts is a fatal error upstream and an error here.
    let mut bad = [[1.0, 0.0, 0.0], [20.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(pbc::correct_box(&mut bad).is_err());
}

#[test]
fn putting_atoms_in_the_box_is_bit_identical() {
    let mut g = Gen::new(0x9bc0_000c);
    let mut atoms = 0usize;
    for b in all_boxes(0x9bc0_000d, 240) {
        let n = 300;
        let x0 = g.points_around(&b, n);
        for t in [PbcType::Xyz, PbcType::XY, PbcType::No, PbcType::Unset] {
            let mut ours = x0.clone();
            let mut theirs = x0.clone();
            pbc::put_atoms_in_box(t, &b, &mut ours, None).unwrap();
            oracle::put_atoms_in_box(t, &b, &mut theirs).unwrap();
            assert_bits_eq(&flat(&ours), &flat(&theirs), &(t, b));

            let deform = boxes::random(&mut g, 1.0);
            let v0 = g.points_around(&boxes::rectangular(1.0, 1.0, 1.0), n);
            let (mut ours, mut ours_v) = (x0.clone(), v0.clone());
            let (mut theirs, mut theirs_v) = (x0.clone(), v0.clone());
            pbc::put_atoms_in_box(t, &b, &mut ours, Some((&deform, &mut ours_v))).unwrap();
            oracle::put_atoms_in_box_deform(t, &b, &deform, &mut theirs, &mut theirs_v).unwrap();
            assert_bits_eq(&flat(&ours), &flat(&theirs), &(t, b));
            assert_bits_eq(&flat(&ours_v), &flat(&theirs_v), &(t, b, deform));
            atoms += 2 * n;
        }
        for c in CENTERS {
            let mut theirs = x0.clone();
            if oracle::put_atoms_in_triclinic_unitcell(c, &b, &mut theirs).is_ok() {
                let mut ours = x0.clone();
                pbc::put_atoms_in_triclinic_unitcell(c, &b, &mut ours);
                assert_bits_eq(&flat(&ours), &flat(&theirs), &(c, b));
                atoms += n;
            }
            for t in ALL_TYPES {
                let mut theirs = x0.clone();
                if oracle::put_atoms_in_compact_unitcell(t, c, &b, &mut theirs).is_ok() {
                    let mut ours = x0.clone();
                    pbc::put_atoms_in_compact_unitcell(t, c, &b, &mut ours).unwrap();
                    assert_bits_eq(&flat(&ours), &flat(&theirs), &(t, c, b));
                    atoms += n;
                }
            }
        }
    }
    println!("put_atoms_*: {atoms} atom placements");
    assert!(
        pbc::put_atoms_in_box(PbcType::Screw, &boxes::rectangular(3.0, 3.0, 3.0), &mut [], None)
            .is_err()
    );
}

#[test]
fn infinite_coordinates_do_not_hang_put_atoms_in_box() {
    // Upstream test PbcTest.PutAtomsInBoxHandlesInf.
    let b = boxes::rectangular(3.5, 3.5, 3.5);
    let mut ours = [[f32::INFINITY; 3]];
    let mut theirs = ours;
    pbc::put_atoms_in_box(PbcType::Xyz, &b, &mut ours, None).unwrap();
    oracle::put_atoms_in_box(PbcType::Xyz, &b, &mut theirs).unwrap();
    assert!(ours[0].iter().zip(theirs[0]).all(|(a, c)| a.is_nan() == c.is_nan()));
}

#[test]
fn box_construction_and_deformation_helpers_match() {
    let mut g = Gen::new(0x9bc0_000e);
    for _ in 0..2000 {
        let lengths = g.point(0.5, 12.0);
        let angles = if g.chance(0.2) { [90.0, 90.0, 90.0] } else { g.point(55.0, 125.0) };
        let ours = pbc::box_from_lengths_and_angles(lengths, angles);
        let theirs = oracle::matrix_convert(lengths, angles);
        assert_bits_eq(&flat(&ours), &flat(&theirs), &(lengths, angles));

        let b = boxes::random(&mut g, 1.0);
        let mut deform = boxes::random(&mut g, 1.0);
        deform[0][1] = g.f32(-1.0, 1.0); // upper triangle must be ignored
        let rate = pbc::box_deformation_rate(&deform, &b);
        assert_bits_eq(
            &flat(&rate),
            &flat(&oracle::box_deformation_rate(&deform, &b)),
            &(deform, b),
        );
        let (v, d) = (g.point(-3.0, 3.0), g.point(-5.0, 5.0));
        for invert in [false, true] {
            let mut ours = v;
            pbc::correct_velocity_for_displacement(invert, &rate, &mut ours, d);
            assert_bits_eq(
                &ours,
                &oracle::correct_velocity_for_displacement(invert, &rate, v, d),
                &(v, d),
            );
        }
    }
    let zero_diag = boxes::rectangular(0.0, 2.0, 0.0);
    let d = boxes::rectangular(1.0, 1.0, 1.0);
    assert_bits_eq(
        &flat(&pbc::box_deformation_rate(&d, &zero_diag)),
        &flat(&oracle::box_deformation_rate(&d, &zero_diag)),
        &zero_diag,
    );
}

#[test]
fn triclinic_unit_cell_with_nan_coordinates_and_tiny_boxes_is_bit_identical() {
    // Review finding: a NaN coordinate ends the upstream loops, and the other
    // components are still wrapped; a box so small that the product of two diagonals
    // underflows makes the shear terms NaN, and y and z are still wrapped.
    let mut g = Gen::new(0x9bc0_0031);
    let mut atoms = 0usize;
    for (i, b0) in all_boxes(0x9bc0_0032, 120).into_iter().enumerate() {
        let scale = [1.0f32, 1e-12, 1e-24, 1e-30, 1e-36][i % 5];
        let mut b = b0;
        for v in b.iter_mut().flatten() {
            *v *= scale;
        }
        let mut x0 = g.points_around(&b0, 200);
        for x in &mut x0 {
            for c in x.iter_mut() {
                *c *= scale;
            }
            if g.chance(0.3) {
                x[g.below(3) as usize] = f32::NAN;
            }
        }
        for c in CENTERS {
            let mut theirs = x0.clone();
            if oracle::put_atoms_in_triclinic_unitcell(c, &b, &mut theirs).is_ok() {
                let mut ours = x0.clone();
                pbc::put_atoms_in_triclinic_unitcell(c, &b, &mut ours);
                assert_bits_eq(&flat(&ours), &flat(&theirs), &(c, b));
                atoms += x0.len();
            }
        }
    }
    println!("triclinic unit cell, NaN and tiny boxes: {atoms} atoms");
    assert!(atoms > 50_000, "{atoms}");
}
