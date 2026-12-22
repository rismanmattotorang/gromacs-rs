// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties of pulling that hold without the reference implementation.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;

use gmx_core::RVec;
use gmx_core::pbc::Pbc;
use gmx_integrate::dynamics::masses;
use gmx_integrate::list_tuning::pbc_type;
use gmx_integrate::pull::Pull;
use gmx_io::tpr::{self, Tpr};

fn read(name: &str) -> Tpr {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/refdata/runs");
    tpr::read(&std::fs::read(dir.join(name).with_extension("tpr")).unwrap()).unwrap()
}

/// The energy and the forces at these positions.
fn evaluate(input: &Tpr, x: &[RVec]) -> (f32, Vec<RVec>) {
    let (ir, mtop) = (input.ir.as_ref().unwrap(), input.mtop.as_ref().unwrap());
    let mut pull = Pull::new(ir, mtop, 0.0).unwrap().unwrap();
    let masses = masses(ir, mtop, 0.0).unwrap();
    let pbc = Pbc::new(pbc_type(ir).unwrap(), &input.state.box_).unwrap();
    if ir.pull_params.as_ref().unwrap().set_pbc_ref_to_prev_step_com {
        pull.start_from_reference_atoms(&masses, &pbc, x).unwrap();
    }
    let energy = pull.potential(&masses, &pbc, 0.0, 0.0, x, &mut 0.0).unwrap();
    let mut f = vec![[0.0; 3]; x.len()];
    pull.apply_forces(&masses, &mut f).unwrap();
    (energy, f)
}

/// Compares the forces with differences of the energy, for the first atoms of the groups of
/// each coordinate alone, so that energies are not lost in the sum with others.
fn check(name: &str, change: impl Fn(&mut Tpr)) {
    const H: f32 = 1.0 / 128.0;
    let mut input = read(name);
    change(&mut input);
    let coordinates = input.ir.as_ref().unwrap().pull_params.as_ref().unwrap().coord.clone();
    for (i, coordinate) in coordinates.iter().enumerate() {
        let params = input.ir.as_mut().unwrap().pull_params.as_mut().unwrap();
        params.coord = vec![coordinate.clone()];
        if coordinate.start {
            // Away from where the reference value is that of the structure.
            params.coord[0].init += 0.1;
        }
        let mut atoms: Vec<usize> = Vec::new();
        for &g in &coordinate.group {
            atoms.extend(params.group[g as usize].ind.iter().take(6).map(|&a| a as usize));
        }
        let x = input.state.x.clone().unwrap();
        let (_, f) = evaluate(&input, &x);
        let largest = f.iter().flatten().fold(0.0_f32, |m, f| m.max(f.abs()));
        let inactive = [3, 4].contains(&coordinate.e_type);
        assert!(largest > 0.0 || inactive, "{name} {i}: no force");
        for a in atoms {
            for d in 0..3 {
                let at = |shift: f32| {
                    let mut x = x.clone();
                    x[a][d] += shift;
                    let moved = f64::from(x[a][d]);
                    (f64::from(evaluate(&input, &x).0), moved)
                };
                let ((above, high), (below, low)) = (at(H), at(-H));
                let slope = -(above - below) / (high - low);
                let bound = 0.02 * f64::from(largest) + 1e-6 * above.abs() / f64::from(H);
                let error = (slope - f64::from(f[a][d])).abs();
                assert!(
                    error <= bound,
                    "{name} {i}: atom {a} {d}: {slope} is not {} ({bound})",
                    f[a][d]
                );
            }
        }
    }
}

#[test]
fn forces_are_the_slope_of_the_energy() {
    // Not for a group with cosine weights, whose forces have a wrong factor upstream (F-155).
    for name in ["pull-distances", "pull-angles", "pull-absolute", "pull-peptide"] {
        check(name, |_| ());
    }
}

/// The two groups that give the direction turn it, and get the forces of that. (Upstream adds
/// numbers that are not set, finding F-148.)
#[test]
fn a_direction_between_two_groups_has_forces_too() {
    check("pull-angles", |input| {
        let params = input.ir.as_mut().unwrap().pull_params.as_mut().unwrap();
        let mut c = params.coord[0].clone();
        (c.e_geom, c.group) = (4, vec![1, 2, 3, 4]);
        (c.init, c.rate) = (0.1, 0.0);
        params.coord = vec![c];
    });
}

/// With the direction of the cylinder along a box axis, the weights of the atoms give the
/// forces across it. (With most others, also the opposite one, they are wrong upstream,
/// finding F-151.)
#[test]
fn a_cylinder_has_the_forces_of_its_weights() {
    check("pull-cylinder", |input| {
        let params = input.ir.as_mut().unwrap().pull_params.as_mut().unwrap();
        params.coord.truncate(1);
        params.coord[0].init = 0.3;
        params.coord[0].rate = 0.0;
    });
}

/// Cosine weights need a dimension to pull along, but only for a group that is used.
#[test]
fn cosine_weights_need_a_dimension() {
    let mut input = read("pull-distances");
    let build = |input: &Tpr| {
        let (ir, mtop) = (input.ir.as_ref().unwrap(), input.mtop.as_ref().unwrap());
        Pull::new(ir, mtop, 0.0).map(|_| ())
    };
    let unused = input.ir.as_mut().unwrap().pull_params.as_mut().unwrap();
    assert!(unused.coord.iter().all(|c| !c.group.contains(&7)));
    unused.group[7].pbcatom = -1;
    build(&input).unwrap();
    // Two walls leave the third dimension without images.
    let ir = input.ir.as_mut().unwrap();
    ir.pbc_type = 2;
    let used = ir.pull_params.as_mut().unwrap();
    used.coord.truncate(1);
    (used.coord[0].group, used.coord[0].dim) = (vec![7, 1], [0, 0, 1]);
    assert!(build(&input).is_err());
}
