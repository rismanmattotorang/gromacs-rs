// SPDX-License-Identifier: LGPL-2.1-or-later
//! The unit cell of the decomposition: the thickness of slabs of cells in a triclinic box,
//! and the size where the box does not bound the system.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::{GmxError, Matrix3, RVec};
use gmx_domdec::unit_cell::UnitCell;
use gmx_io::tpr;
use gmx_testkit::{Gen, refdata};

fn cross(a: RVec, b: RVec) -> [f64; 3] {
    let (a, b) = (a.map(f64::from), b.map(f64::from));
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn length(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[test]
fn a_slab_is_as_thick_as_the_planes_of_the_box_are_apart() {
    let mut ir = tpr::read_file(refdata::path("ranks/water.tpr")).unwrap().ir.unwrap();
    let mut rng = Gen::new(62);
    for round in 0..300 {
        let mut b: Matrix3 = [[0.0; 3]; 3];
        for d in 0..3 {
            b[d][d] = rng.f32(2.0, 6.0);
        }
        // Tilted in some of the three ways, as far as a box may be.
        for (j, d) in [(1, 0), (2, 0), (2, 1)] {
            if rng.chance(0.6) {
                b[j][d] = rng.f32(-0.5, 0.5) * b[d][d];
            }
        }
        ir.pbc_type = 0;
        let cell = UnitCell::new(&ir, &b, None, &[]).unwrap();
        assert_eq!((cell.npbcdim, cell.nboundeddim), (3, 3));
        let volume = f64::from(b[0][0]) * f64::from(b[1][1]) * f64::from(b[2][2]);
        for d in 0..3 {
            assert_eq!(cell.box_size[d], b[d][d]);
            assert_eq!(cell.tric_dir[d], (d + 1..3).any(|j| b[j][d] != 0.0), "{round}");
            // The planes that bound the box along d are spanned by the other two vectors.
            let (j, k) = ((d + 1) % 3, (d + 2) % 3);
            let face = cross(b[j], b[k]);
            let apart = volume / length(face);
            let skew = f64::from(cell.skew_fac[d]);
            assert!((skew * f64::from(b[d][d]) - apart).abs() < 2e-6 * apart, "{round} {d}");
            assert!(skew <= 1.0 && (skew == 1.0 || cell.tric_dir[d]), "{round} {d}");
            // The normal has the direction of the planes' normal and the length of the factor.
            let n = cell.normal[d].map(f64::from);
            assert!((length(n) - skew).abs() < 2e-6, "{round} {d}");
            let along = (n[0] * face[0] + n[1] * face[1] + n[2] * face[2]) / length(face);
            assert!((along.abs() - skew).abs() < 4e-6, "{round} {d}: {along} {skew}");
        }
    }
}

#[test]
fn cells_must_fit_a_tilted_box() {
    let ir = tpr::read_file(refdata::path("ranks/water.tpr")).unwrap().ir.unwrap();
    let b: Matrix3 = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [1.0, 0.0, 3.0]];
    // The third box vector has a component along x: cells along z need cells along x.
    UnitCell::new(&ir, &b, Some([2, 1, 2]), &[]).unwrap();
    UnitCell::new(&ir, &b, Some([2, 2, 1]), &[]).unwrap();
    match UnitCell::new(&ir, &b, Some([1, 2, 2]), &[]) {
        Err(GmxError::InvalidInput(text)) => assert_eq!(
            text,
            "Domain decomposition has not been implemented for box vectors that have non-zero \
             components in directions that do not use domain decomposition: ncells = 1 2 2, \
             box vector[3] = 1.000000 0.000000 3.000000"
        ),
        other => panic!("{other:?}"),
    }
}

#[test]
fn without_bounds_the_positions_give_the_size() {
    let mut ir = tpr::read_file(refdata::path("ranks/water.tpr")).unwrap().ir.unwrap();
    let b: Matrix3 = [[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]];
    // Atoms that fill a block evenly: the size is that of the block.
    let mut x: Vec<RVec> = Vec::new();
    for i in 0..20 {
        for j in 0..20 {
            for k in 0..20 {
                x.push([0.1 * i as f32, 1.0 + 0.2 * j as f32, -2.0 + 0.3 * k as f32]);
            }
        }
    }
    // Periodic in x and y without walls: z is not bounded.
    (ir.pbc_type, ir.nwall) = (2, 0);
    let cell = UnitCell::new(&ir, &b, None, &x).unwrap();
    assert_eq!((cell.npbcdim, cell.nboundeddim), (2, 2));
    assert_eq!((cell.box_size[0], cell.box_size[1]), (4.0, 5.0));
    // The middle is at 0.85; the block is 5.7 long and half a spacing more at each end.
    assert!((cell.box0[2] + 2.146).abs() < 0.01 && (cell.box_size[2] - 6.0).abs() < 0.02);
    // With two walls it is.
    ir.nwall = 2;
    let cell = UnitCell::new(&ir, &b, None, &x).unwrap();
    assert_eq!((cell.npbcdim, cell.nboundeddim, cell.box_size[2]), (2, 3, 6.0));
    // Without periodicity nothing is.
    (ir.pbc_type, ir.nwall) = (1, 0);
    let cell = UnitCell::new(&ir, &b, None, &x).unwrap();
    assert_eq!((cell.npbcdim, cell.nboundeddim), (0, 0));
    for (d, size) in [2.0_f32, 4.0, 6.0].into_iter().enumerate() {
        assert!((cell.box_size[d] - size).abs() < 0.02, "{d}: {:?}", cell.box_size);
    }
    assert_eq!(cell.skew_fac, [1.0; 3]);
    ir.pbc_type = 9;
    assert!(UnitCell::new(&ir, &b, None, &x).is_err());
}
