// SPDX-License-Identifier: LGPL-2.1-or-later
//! The tests of GROMACS for the size of the pair list (`mdlib/tests/calc_verletbuf.cpp`).
#![allow(clippy::unwrap_used)]

use gmx_core::RVec;
use gmx_integrate::verlet_buffer::{ClusterSizes, effective_atom_density, pair_list_cutoff};
use gmx_io::tpr;
use gmx_testkit::{boxes, refdata};

fn assert_float_eq(a: f32, b: f32) {
    assert!((a - b).abs() <= 4.0 * f32::EPSILON * b.abs(), "{a} {b}");
}

fn corners(each: usize) -> Vec<RVec> {
    let at = |i: usize| if i == 0 { 1.0 } else { 3.0 };
    (0..8 * each).map(|i| i / each).map(|i| [at(i & 2), at(i & 1), at(i & 4)]).collect()
}

#[test]
fn density_does_not_depend_on_the_volume() {
    for b in [boxes::rectangular(4.0, 4.0, 4.0), boxes::rectangular(40.0, 40.0, 4.0)] {
        assert_float_eq(effective_atom_density(&corners(2), &b, 2.0).unwrap(), 16.0 / 64.0);
    }
}

#[test]
fn density_is_weighted_by_the_atoms() {
    let mut x = corners(1);
    x.extend([[1.0; 3]; 2]);
    let density = effective_atom_density(&x, &boxes::rectangular(4.0, 4.0, 4.0), 2.0).unwrap();
    assert_float_eq(density, (3.0 * 3.0 + 7.0) / (10.0 * 8.0));
}

#[test]
fn density_of_atoms_far_outside_of_the_box() {
    let b = boxes::rectangular(6.2, 6.2, 6.2);
    let density = effective_atom_density(&[[13.132, -8.229, -2.7]], &b, 1.0).unwrap();
    assert_float_eq(density, 1.0 / (6.2f32 / 6.0).powi(3));
    for (x, b, cutoff) in [
        (&[][..], b, 1.0),
        (&[[0.0; 3]][..], b, 0.0),
        (&[[0.0; 3]][..], b, 6.2),
        (&[[0.0; 3]][..], b, f32::NAN),
    ] {
        assert!(effective_atom_density(x, &b, cutoff).is_err());
    }
}

#[test]
fn clusters_of_more_than_four_atoms_change_nothing() {
    let input = tpr::read_file(refdata::path("tpr/spc216-pme-npt.tpr")).unwrap();
    let (mtop, mut ir) = (input.mtop.unwrap(), input.ir.unwrap());
    // With 0.005 the clusters of four need no buffer at all.
    ir.verletbuf_tol = 0.0005;
    let x = input.state.x.unwrap();
    let density = effective_atom_density(&x, &input.state.box_, ir.rcoulomb).unwrap();
    let of_size = |n, nstlist, temperature| {
        let sizes = ClusterSizes { i: n, j: n };
        pair_list_cutoff(&mtop, density, &ir, nstlist, nstlist - 1, temperature, sizes).unwrap()
    };
    let four = of_size(4, 10, 298.15);
    assert_float_eq(of_size(8, 10, 298.15), four);
    // Faster atoms and longer intervals need more, larger clusters less.
    assert!(four > ir.rcoulomb && of_size(1, 10, 298.15) > four);
    assert!(of_size(4, 20, 298.15) > four && of_size(4, 10, 400.0) > four);
}
