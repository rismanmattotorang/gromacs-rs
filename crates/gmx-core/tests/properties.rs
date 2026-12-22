// SPDX-License-Identifier: LGPL-2.1-or-later
//! Property tests for `gmx-core`: invariants that must hold for every input, checked on
//! deterministic pseudo-random inputs (seeds are in the test bodies).
//!
//! These complement the differential tests: they need no oracle and state *why* the
//! behaviour is right (periodicity, minimum image, layout invariance), not only that it
//! equals the C++ code.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::needless_range_loop)]

use gmx_core::math::{add, norm2, sub};
use gmx_core::pbc::{self, BoxCenter, Pbc, PbcDx, PbcType};
use gmx_core::random::{DefaultRandomEngine, RandomDomain, ThreeFry2x64, UniformRealDistribution};
use gmx_core::{Matrix3, RVec};
use gmx_testkit::{Gen, boxes};

fn supported_boxes(seed: u64, random: usize) -> Vec<Matrix3> {
    let mut g = Gen::new(seed);
    let mut out: Vec<Matrix3> = boxes::supported().iter().map(|b| b.matrix).collect();
    for i in 0..random {
        out.push(if i % 4 == 0 {
            boxes::random_lattice(&mut g)
        } else {
            boxes::random(&mut g, 1.0)
        });
    }
    out
}

/// Solve `v = a*box[0] + b*box[1] + c*box[2]` for a lower-triangular box, in f64.
fn lattice_coordinates(b: &Matrix3, v: [f64; 3]) -> [f64; 3] {
    let m = |i: usize, j: usize| f64::from(b[i][j]);
    let c = v[2] / m(2, 2);
    let bb = (v[1] - c * m(2, 1)) / m(1, 1);
    let a = (v[0] - bb * m(1, 0) - c * m(2, 0)) / m(0, 0);
    [a, bb, c]
}

fn is_lattice_vector(b: &Matrix3, v: [f64; 3], tol: f64) -> bool {
    lattice_coordinates(b, v).iter().all(|k| (k - k.round()).abs() < tol)
}

fn diff64(a: RVec, b: RVec) -> [f64; 3] {
    [
        f64::from(a[0]) - f64::from(b[0]),
        f64::from(a[1]) - f64::from(b[1]),
        f64::from(a[2]) - f64::from(b[2]),
    ]
}

/// Shortest image of `d` by brute force over 7^3 lattice translations, in f64.
fn brute_force_min_norm2(b: &Matrix3, d: RVec) -> f64 {
    let mut best = f64::INFINITY;
    for i in -3..=3 {
        for j in -3..=3 {
            for k in -3..=3 {
                let mut n2 = 0.0;
                for c in 0..3 {
                    let t = f64::from(d[c])
                        + f64::from(i) * f64::from(b[0][c])
                        + f64::from(j) * f64::from(b[1][c])
                        + f64::from(k) * f64::from(b[2][c]);
                    n2 += t * t;
                }
                best = best.min(n2);
            }
        }
    }
    best
}

#[test]
fn dx_differs_from_the_plain_difference_by_a_lattice_vector() {
    let mut g = Gen::new(0xa11c_0001);
    for b in supported_boxes(0xa11c_0002, 120) {
        let p = Pbc::new(PbcType::Xyz, &b).unwrap();
        assert_eq!(p.box_problem(), None, "{b:?}");
        let l = f64::from(b[0][0].max(b[1][1]).max(b[2][2]));
        for _ in 0..200 {
            let (x1, x2) = (g.point(-12.0, 12.0), g.point(-12.0, 12.0));
            let dx = p.dx(x1, x2);
            let plain = diff64(x1, x2);
            let shift = [
                f64::from(dx[0]) - plain[0],
                f64::from(dx[1]) - plain[1],
                f64::from(dx[2]) - plain[2],
            ];
            assert!(
                is_lattice_vector(&b, shift, 1e-4 * (1.0 + 24.0 / l)),
                "{b:?} {x1:?} {x2:?} -> {dx:?}"
            );
        }
    }
}

#[test]
fn rectangular_dx_lies_in_the_half_open_box() {
    let mut g = Gen::new(0xa11c_0003);
    for _ in 0..200 {
        let b = boxes::random(&mut g, 0.0);
        let p = Pbc::new(PbcType::Xyz, &b).unwrap();
        assert_eq!(p.dx_kind(), PbcDx::Rectangular);
        for _ in 0..200 {
            let dx = p.dx(g.point(-50.0, 50.0), g.point(-50.0, 50.0));
            for d in 0..3 {
                assert!(dx[d] > -0.5 * b[d][d] && dx[d] <= 0.5 * b[d][d], "{dx:?} in {b:?}");
            }
        }
    }
}

/// Boxes for which the minimum-image property below is asserted: rectangular boxes and
/// the standard space-filling cells.
fn standard_cells(seed: u64, random_rectangular: usize) -> Vec<Matrix3> {
    let mut g = Gen::new(seed);
    let mut out: Vec<Matrix3> =
        boxes::supported().iter().filter(|b| b.name != "negative skew").map(|b| b.matrix).collect();
    for _ in 0..random_rectangular {
        out.push(boxes::random(&mut g, 0.0));
    }
    out
}

#[test]
fn dx_is_the_minimum_image_below_the_cutoff_for_standard_cells() {
    // For rectangular boxes and the standard cells: if the result is shorter than
    // sqrt(max_cutoff2), no periodic image is shorter. (This does not hold for every
    // box GROMACS accepts; see the next test.)
    let mut g = Gen::new(0xa11c_0004);
    let mut checked = 0;
    for b in standard_cells(0xa11c_0005, 100) {
        let p = Pbc::new(PbcType::Xyz, &b).unwrap();
        for _ in 0..300 {
            let (x1, x2) = (g.point(-6.0, 6.0), g.point(-6.0, 6.0));
            let dx = p.dx(x1, x2);
            let n2 = f64::from(norm2(dx));
            if n2 <= f64::from(p.max_cutoff2()) {
                let best = brute_force_min_norm2(&b, dx);
                assert!(
                    n2 <= best * (1.0 + 1e-5) + 1e-9,
                    "{b:?}: |dx|^2 {n2} but an image has {best}"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 5000, "only {checked} distances were below the cut-off");
}

/// Finding F-1 (docs/findings.md): `max_cutoff2` bounds the cut-off by half the length
/// of the shortest *box vector*, but the shortest *lattice* vector can be a combination
/// of box vectors. For such a box `pbc_dx` returns a vector that is shorter than
/// sqrt(max_cutoff2) and still not the minimum image. The port reproduces this bit for
/// bit; this test pins the behaviour so that a change is noticed, and records the
/// analytic counter-example.
#[test]
fn upstream_minimum_image_gap_is_preserved() {
    // Accepted by check_box: |yx| <= xx/2, |zx| <= xx/2, |zy| <= yy/2.
    let b: Matrix3 = [[5.0, 0.0, 0.0], [-2.4, 4.0, 0.0], [2.2, -1.9, 3.0]];
    assert_eq!(pbc::check_box(PbcType::Xyz, &b), None);
    let p = Pbc::new(PbcType::Xyz, &b).unwrap();
    // b + c = (-0.2, 2.1, 3.0) is shorter than every box vector.
    let l: RVec = add(b[1], b[2]);
    assert!(norm2(l) < norm2(b[0]).min(norm2(b[1])).min(norm2(b[2])));
    assert!(f64::from(p.max_cutoff2()) > 0.25 * f64::from(norm2(l)));

    let d: RVec = [0.1, -1.4, -1.45];
    let dx = p.dx(d, [0.0; 3]);
    assert_eq!(dx, d, "inside the brick and below max_cutoff2: returned unchanged");
    let image = add(d, l);
    // |dx| = 2.018 nm, |image| = 1.704 nm, sqrt(max_cutoff2) = 2.089 nm.
    assert!(norm2(dx) <= p.max_cutoff2());
    assert!(norm2(image) < 0.72 * norm2(dx));
    // The image is the unique minimum image: shorter than half the shortest lattice vector.
    assert!(norm2(image) < 0.25 * norm2(l));
    assert!((brute_force_min_norm2(&b, d) - f64::from(norm2(image))).abs() < 1e-5);
}

#[test]
fn dx_is_invariant_under_periodic_images_and_translation() {
    // Away from the wrap boundaries, moving a point by a box vector or both points by
    // the same vector does not change the distance vector beyond rounding.
    let mut g = Gen::new(0xa11c_0006);
    for b in supported_boxes(0xa11c_0007, 80) {
        let p = Pbc::new(PbcType::Xyz, &b).unwrap();
        let cutoff2 = f64::from(p.max_cutoff2());
        for _ in 0..200 {
            let (x1, x2) = (g.point(-5.0, 5.0), g.point(-5.0, 5.0));
            let dx = p.dx(x1, x2);
            let n2 = f64::from(norm2(dx));
            if n2 > 0.8 * cutoff2 {
                continue; // near the edge of the Wigner-Seitz cell the image may change
            }
            let image = add(x1, b[g.below(3) as usize]);
            let t = g.point(-3.0, 3.0);
            for alt in [p.dx(image, x2), p.dx(add(x1, t), add(x2, t))] {
                let m2 = f64::from(norm2(alt));
                assert!((m2.sqrt() - n2.sqrt()).abs() < 2e-4, "{b:?}: {dx:?} vs {alt:?}");
            }
        }
    }
}

#[test]
fn dx_aiuc_shift_index_reconstructs_dx() {
    // Contract (pbc.h): atoms are in the unit cell, and "if 0 <= ishift <
    // c_numShiftVectors then x1 - x2 + shift_vec[ishift] = dx". Strongly skewed boxes
    // can produce an index outside the range for distant pairs, upstream as here.
    let mut g = Gen::new(0xa11c_0008);
    let (mut in_range, mut total) = (0usize, 0usize);
    for b in supported_boxes(0xa11c_0009, 120) {
        let p = Pbc::new(PbcType::Xyz, &b).unwrap();
        let shifts = pbc::calc_shifts(&b);
        let mut inside = vec![[0.0f32; 3]; 300];
        for x in &mut inside {
            *x = g.point(-20.0, 20.0);
        }
        pbc::put_atoms_in_box(PbcType::Xyz, &b, &mut inside, None).unwrap();
        for pair in inside.chunks(2) {
            let (x1, x2) = (pair[0], pair[1]);
            let (dx, is) = p.dx_aiuc(x1, x2);
            total += 1;
            if p.dx_kind() == PbcDx::Rectangular {
                // One image per dimension suffices inside the cell: always in range,
                // and identical to the general routine.
                assert!((0..pbc::NUM_SHIFT_VECTORS as i32).contains(&is));
                assert_eq!(dx, p.dx(x1, x2), "{b:?} {x1:?} {x2:?}");
            }
            // The applied shift is always a lattice vector.
            let plain = diff64(x1, x2);
            let shift = [
                f64::from(dx[0]) - plain[0],
                f64::from(dx[1]) - plain[1],
                f64::from(dx[2]) - plain[2],
            ];
            let k = lattice_coordinates(&b, shift);
            assert!(
                k.iter().all(|c| (c - c.round()).abs() < 2e-3),
                "{b:?} {x1:?} {x2:?} -> {dx:?}"
            );
            // The index encodes it whenever the shift fits the index range (|kx| <= 2,
            // |ky| <= 1, |kz| <= 1). A box with a short second vector can need two
            // y-shifts; the index then aliases, upstream as here (finding F-2).
            let fits =
                k[0].round().abs() <= 2.0 && k[1].round().abs() <= 1.0 && k[2].round().abs() <= 1.0;
            if fits {
                in_range += 1;
                assert!((0..pbc::NUM_SHIFT_VECTORS as i32).contains(&is), "{b:?}: index {is}");
                let recon = sub(add(x1, shifts[is as usize]), x2);
                for d in 0..3 {
                    assert!(
                        (recon[d] - dx[d]).abs() < 1e-4,
                        "{b:?} {x1:?} {x2:?}: {dx:?} vs {recon:?}"
                    );
                }
            }
        }
    }
    assert!(in_range * 10 > total * 9, "{in_range} of {total} shift indices in range");
}

#[test]
fn put_atoms_in_box_is_a_lattice_translation_into_the_cell() {
    let mut g = Gen::new(0xa11c_000a);
    for b in supported_boxes(0xa11c_000b, 120) {
        let x0: Vec<RVec> = (0..200).map(|_| g.point(-30.0, 30.0)).collect();
        let mut x = x0.clone();
        pbc::put_atoms_in_box(PbcType::Xyz, &b, &mut x, None).unwrap();
        for (new, old) in x.iter().zip(&x0) {
            assert!(is_lattice_vector(&b, diff64(*new, *old), 2e-3), "{b:?} {old:?} -> {new:?}");
            // The cell of put_atoms_in_box is the brick 0 <= x_d < box_dd in Cartesian
            // components (not the parallelepiped); closed above because of rounding.
            for d in 0..3 {
                assert!(new[d] >= 0.0 && new[d] <= b[d][d], "{b:?} {old:?} -> {new:?}");
            }
        }
        // Idempotent up to rounding at the upper face.
        let mut again = x.clone();
        pbc::put_atoms_in_box(PbcType::Xyz, &b, &mut again, None).unwrap();
        for (a, c) in again.iter().zip(&x) {
            let d = diff64(*a, *c);
            assert!(is_lattice_vector(&b, d, 2e-3));
        }
    }
}

fn p_max_cutoff2(b: &Matrix3) -> f32 {
    pbc::max_cutoff2(PbcType::Xyz, b)
}

#[test]
fn unit_cell_placements_are_lattice_translations() {
    let mut g = Gen::new(0xa11c_000c);
    for b in supported_boxes(0xa11c_000d, 60) {
        // The compact cell relies on the minimum image (see finding F-1), so the
        // closeness claim is made for boxes where the shortest lattice vector is a box
        // vector; the lattice-translation claim is made for all.
        let lmin = {
            let mut m = f64::INFINITY;
            for i in -2..=2 {
                for j in -2..=2 {
                    for k in -2..=2 {
                        if (i, j, k) != (0, 0, 0) {
                            let v: Vec<f64> = (0..3)
                                .map(|c| {
                                    f64::from(i) * f64::from(b[0][c])
                                        + f64::from(j) * f64::from(b[1][c])
                                        + f64::from(k) * f64::from(b[2][c])
                                })
                                .collect();
                            m = m.min(v.iter().map(|t| t * t).sum());
                        }
                    }
                }
            }
            m
        };
        let reduced = lmin >= f64::from(norm2(b[0]).min(norm2(b[1])).min(norm2(b[2]))) * 0.9999;
        let x0: Vec<RVec> = (0..100).map(|_| g.point(-15.0, 15.0)).collect();
        for center in [BoxCenter::Tric, BoxCenter::Rect, BoxCenter::Zero] {
            let mut tric = x0.clone();
            pbc::put_atoms_in_triclinic_unitcell(center, &b, &mut tric);
            let mut compact = x0.clone();
            pbc::put_atoms_in_compact_unitcell(PbcType::Xyz, center, &b, &mut compact).unwrap();
            let c = pbc::calc_box_center(center, &b);
            for i in 0..x0.len() {
                assert!(is_lattice_vector(&b, diff64(tric[i], x0[i]), 2e-3), "{b:?} {center:?}");
                assert!(is_lattice_vector(&b, diff64(compact[i], x0[i]), 2e-3), "{b:?} {center:?}");
                // The compact cell holds the image closest to the centre: never farther
                // than the triclinic-cell image.
                let (dc, dt) = (norm2(sub(compact[i], c)), norm2(sub(tric[i], c)));
                if reduced && dc <= p_max_cutoff2(&b) {
                    assert!(
                        dc <= dt * 1.0001 + 1e-5,
                        "{b:?} {center:?}: compact {dc} > triclinic {dt}"
                    );
                }
            }
        }
    }
}

#[test]
fn shift_indices_round_trip() {
    let mut seen = [false; pbc::NUM_SHIFT_VECTORS];
    for z in -pbc::D_BOX_Z..=pbc::D_BOX_Z {
        for y in -pbc::D_BOX_Y..=pbc::D_BOX_Y {
            for x in -pbc::D_BOX_X..=pbc::D_BOX_X {
                let is = pbc::xyz_to_shift_index(x, y, z);
                assert_eq!(pbc::shift_index_to_xyz(is), [x, y, z]);
                assert_eq!(pbc::shift_index_to_x_dim(is), x);
                assert_eq!(pbc::ivec_to_shift_index([x, y, z]), is);
                assert!(!seen[is as usize]);
                seen[is as usize] = true;
            }
        }
    }
    assert!(seen.iter().all(|&s| s));
    assert_eq!(pbc::xyz_to_shift_index(0, 0, 0) as usize, pbc::CENTRAL_SHIFT_INDEX);
    assert_eq!(pbc::NUM_SHIFT_VECTORS, 45);
}

#[test]
fn shift_vectors_are_antisymmetric_and_linear() {
    let mut g = Gen::new(0xa11c_000e);
    for _ in 0..100 {
        let b = boxes::random(&mut g, 1.0);
        let s = pbc::calc_shifts(&b);
        for i in 0..pbc::NUM_SHIFT_VECTORS {
            let j = pbc::NUM_SHIFT_VECTORS - 1 - i;
            for d in 0..3 {
                assert_eq!(s[i][d], -s[j][d], "shift {i} is not minus shift {j}");
            }
        }
        assert_eq!(s[pbc::xyz_to_shift_index(1, 0, 0) as usize], b[0]);
        assert_eq!(s[pbc::xyz_to_shift_index(0, 1, 0) as usize], b[1]);
        assert_eq!(s[pbc::xyz_to_shift_index(0, 0, 1) as usize], b[2]);
    }
}

#[test]
fn compact_unit_cell_is_a_closed_polyhedron() {
    // 24 vertices, 36 edges, every vertex on exactly three edges (truncated octahedron
    // topology), and the images come in opposite pairs.
    let edges = pbc::compact_unitcell_edges();
    let mut degree = [0; pbc::NCUCVERT];
    for pair in edges.chunks(2) {
        assert_ne!(pair[0], pair[1]);
        degree[pair[0]] += 1;
        degree[pair[1]] += 1;
    }
    assert!(degree.iter().all(|&d| d == 3), "{degree:?}");

    let b = boxes::truncated_octahedron(6.2);
    let img = pbc::calc_triclinic_images(&b);
    for v in img {
        assert!(
            img.iter().any(|w| (0..3).all(|d| (w[d] + v[d]).abs() < 1e-5)),
            "no opposite image of {v:?}"
        );
    }
    // For the truncated octahedron the 14 images are the 8 hexagon and 6 square
    // neighbours; all edges of the cell have the same length.
    let vert = pbc::calc_compact_unitcell_vertices(BoxCenter::Zero, &b);
    let lens: Vec<f32> =
        edges.chunks(2).map(|e| norm2(sub(vert[e[0]], vert[e[1]])).sqrt()).collect();
    let (min, max) = lens.iter().fold((f32::MAX, 0.0f32), |(lo, hi), &l| (lo.min(l), hi.max(l)));
    assert!(max - min < 1e-4 * max, "edge lengths {min}..{max}");
}

#[test]
fn correct_box_keeps_the_lattice_and_restores_support() {
    let mut g = Gen::new(0xa11c_000f);
    for _ in 0..500 {
        let b0 = boxes::random(&mut g, 5.0);
        let mut b = b0;
        let changed = pbc::correct_box(&mut b).unwrap();
        // The diagonal, hence the volume, is untouched; rows change by lattice vectors.
        for d in 0..3 {
            assert_eq!(b[d][d], b0[d][d]);
        }
        for r in 0..3 {
            assert!(is_lattice_vector(&b0, diff64(b[r], b0[r]), 1e-3), "{b0:?} -> {b:?}");
        }
        assert_eq!(pbc::check_box(PbcType::Xyz, &b), None, "{b0:?} -> {b:?}");
        assert_eq!(changed, b != b0);
        let mut again = b;
        assert!(!pbc::correct_box(&mut again).unwrap());
    }
}

#[test]
fn non_terminating_upstream_inputs_return() {
    // Inputs for which the C++ loops never end must return here (see module docs).
    let p = Pbc::new(PbcType::Xyz, &boxes::rectangular(3.0, 3.0, 3.0)).unwrap();
    let dx = p.dx([f32::INFINITY, 0.0, 0.0], [0.0; 3]);
    assert!(dx[0].is_infinite());
    assert!(p.dx([f32::NAN, 1.0, 10.0], [0.0; 3])[0].is_nan());
    assert!(p.dx_f64([f64::NEG_INFINITY, 0.0, 0.0], [0.0; 3])[0].is_infinite());

    // A negative z diagonal passes check_box; upstream then loops forever in z.
    let neg = Pbc::new(PbcType::Xyz, &boxes::rectangular(3.0, 3.0, -3.0)).unwrap();
    assert_eq!(neg.box_problem(), None);
    assert_eq!(neg.dx([10.0, 10.0, 10.0], [0.0; 3]), [1.0, 1.0, 10.0]);

    // Large finite coordinates: adding the box no longer changes the value.
    let unit = Pbc::new(PbcType::Xyz, &boxes::rectangular(1.0, 1.0, 1.0)).unwrap();
    assert_eq!(unit.dx([1e9, 0.25, 0.0], [0.0; 3]), [1e9, 0.25, 0.0]);
    assert_eq!(unit.dx_f64([1e17, 0.25, 0.0], [0.0; 3]), [1e17, 0.25, 0.0]);
    let tric = Pbc::new(PbcType::Xyz, &boxes::rhombic_dodecahedron(3.5)).unwrap();
    assert!(tric.dx([0.0, 0.0, 1e9], [0.0; 3])[2] >= 9e8);
    let screw = Pbc::new(PbcType::Screw, &boxes::rectangular(10.0, 1e-7, 10.0)).unwrap();
    assert_eq!(screw.dx([-6.0, 0.0, 0.0], [0.0; 3])[0], -6.0);

    let cube = boxes::rectangular(3.0, 3.0, 3.0);
    let mut far = [[1e9, 7.0, 8.0], [f32::INFINITY, 7.0, 8.0]];
    pbc::put_atoms_in_triclinic_unitcell(BoxCenter::Tric, &cube, &mut far);
    assert_eq!(far, [[1e9, 1.0, 2.0], [f32::INFINITY, 1.0, 2.0]]);
    let mut far = [[1e9, 7.0, 8.0]];
    pbc::put_atoms_in_compact_unitcell(PbcType::Xyz, BoxCenter::Tric, &cube, &mut far).unwrap();
    assert!(far[0][0] >= 9e8);

    // A NaN coordinate ends the upstream loops; the other components are still wrapped.
    let mut x = [[f32::NAN, -1.9035206, 5.809883], [-2.6432378, f32::NAN, 8.759248]];
    pbc::put_atoms_in_triclinic_unitcell(
        BoxCenter::Tric,
        &boxes::rectangular(3.5, 3.5, 3.5),
        &mut x,
    );
    assert!(x[0][0].is_nan() && x[0][1] == 1.5964794 && x[0][2] == 2.309883, "{:?}", x[0]);
    assert!(x[1][0] == -2.6432378 && x[1][1].is_nan() && x[1][2] == 1.7592478, "{:?}", x[1]);
    // A zero diagonal: that dimension is skipped (upstream loops forever), z is wrapped,
    // and x is left alone because its shear term is 0/0.
    let mut y = [[7.0, 8.0, 9.0]];
    pbc::put_atoms_in_triclinic_unitcell(
        BoxCenter::Tric,
        &boxes::rectangular(3.0, 0.0, 3.0),
        &mut y,
    );
    assert_eq!(y[0], [7.0, 8.0, 0.0]);
}

#[test]
fn unsupported_boxes_are_reported_not_printed() {
    for nb in boxes::unusual() {
        let p = Pbc::new(PbcType::Xyz, &nb.matrix).unwrap();
        assert_eq!(p.box_problem().is_some(), p.dx_kind() == PbcDx::Unsupported, "{}", nb.name);
        assert_eq!(
            p.box_problem().is_some(),
            pbc::check_box(PbcType::Xyz, &nb.matrix).is_some(),
            "{}",
            nb.name
        );
        if p.dx_kind() == PbcDx::Unsupported {
            // Distances degrade to plain differences.
            assert_eq!(p.dx([5.0, 6.0, 7.0], [1.0, 1.0, 1.0]), [4.0, 5.0, 6.0], "{}", nb.name);
        }
    }
    assert_eq!(pbc::guess_pbc_type(&boxes::rectangular(4.0, 5.0, 0.0)), PbcType::XY);
    assert_eq!(pbc::guess_pbc_type(&[[0.0; 3]; 3]), PbcType::No);
    assert_eq!(pbc::guess_pbc_type(&boxes::rectangular(4.0, 0.0, 4.0)), PbcType::No);
    assert!(pbc::num_pbc_dimensions(PbcType::Unset).is_err());
}

/// Design rule R7 / paper Prop. 7: a random number keyed by (seed, domain, step, global
/// atom index) does not depend on how atoms are distributed over ranks or threads.
#[test]
fn per_atom_random_numbers_are_layout_invariant() {
    const NATOMS: u64 = 5000;
    let seed = 0x5eed_2027;
    let step = 123_456_u64;
    // As the upstream integrators: a narrow internal counter leaves both counter words
    // (minus eight bits) to the caller, who restarts the stream at (step, atom).
    type AtomRng = ThreeFry2x64<8>;
    let draw = |atom: u64| -> [f32; 3] {
        let mut rng = AtomRng::new(seed, RandomDomain::UpdateCoordinates);
        rng.restart(step, atom).unwrap();
        let mut dist = UniformRealDistribution::<f32>::standard();
        [
            dist.sample(&mut rng).unwrap(),
            dist.sample(&mut rng).unwrap(),
            dist.sample(&mut rng).unwrap(),
        ]
    };
    // Reference: one rank, atoms in global order.
    let reference: Vec<[f32; 3]> = (0..NATOMS).map(draw).collect();

    // Several "decompositions": atoms shuffled over 1..=7 ranks, each rank visiting its
    // atoms in its own local order.
    let mut g = Gen::new(0xa11c_0010);
    for ranks in 1..=7u64 {
        let mut owner: Vec<Vec<u64>> = vec![Vec::new(); ranks as usize];
        for atom in 0..NATOMS {
            owner[g.below(ranks) as usize].push(atom);
        }
        let mut result = vec![[f32::NAN; 3]; NATOMS as usize];
        for local in &mut owner {
            // Local order differs from global order.
            for i in (1..local.len()).rev() {
                local.swap(i, g.below(i as u64 + 1) as usize);
            }
            for &atom in local.iter() {
                result[atom as usize] = draw(atom);
            }
        }
        for (a, (r, e)) in result.iter().zip(&reference).enumerate() {
            assert_eq!(r.map(f32::to_bits), e.map(f32::to_bits), "atom {a} with {ranks} ranks");
        }
    }
    // Different steps and different domains give different numbers.
    let first = |domain: RandomDomain, step: u64| {
        let mut rng = AtomRng::new(seed, domain);
        rng.restart(step, 0).unwrap();
        rng.next_u64().unwrap()
    };
    let v = first(RandomDomain::UpdateCoordinates, step);
    assert_ne!(v, first(RandomDomain::UpdateCoordinates, step + 1));
    assert_ne!(v, first(RandomDomain::Thermostat, step));
}

#[test]
fn uniform_reals_are_uniform() {
    // Chi-square test on 64 bins, 256k samples: 63 degrees of freedom; the 99.99 %
    // quantile is 115. A fixed seed makes this deterministic.
    let mut rng = DefaultRandomEngine::new(20_270_001, RandomDomain::Other);
    let mut dist = UniformRealDistribution::<f32>::standard();
    let mut bins = [0u32; 64];
    let n = 256_000;
    for _ in 0..n {
        let x = dist.sample(&mut rng).unwrap();
        assert!((0.0..1.0).contains(&x));
        bins[(x * 64.0) as usize] += 1;
    }
    let expected = f64::from(n) / 64.0;
    let chi2: f64 = bins.iter().map(|&c| (f64::from(c) - expected).powi(2) / expected).sum();
    assert!(chi2 < 115.0, "chi-square {chi2}");
}
