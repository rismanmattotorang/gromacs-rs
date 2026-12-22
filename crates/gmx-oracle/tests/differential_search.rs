// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of the search for neighbouring positions: the same pairs in the same
//! order, and distances equal to the last bit.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::neighborhood::{Neighborhood, Next};
use gmx_core::pbc::{Pbc, PbcType, check_box};
use gmx_core::{Matrix3, RVec};
use gmx_oracle::prep::neighborhood_pairs;
use gmx_testkit::Gen;

fn random_box(g: &mut Gen, pbc: PbcType) -> Matrix3 {
    loop {
        let side = |g: &mut Gen| if g.chance(0.2) { g.f32(0.5, 1.5) } else { g.f32(2.0, 8.0) };
        let mut b = [[side(g), 0.0, 0.0], [0.0, side(g), 0.0], [0.0, 0.0, side(g)]];
        if g.chance(0.5) {
            b[1][0] = g.f32(-0.5, 0.5) * b[0][0];
            if pbc == PbcType::Xyz {
                b[2][0] = g.f32(-0.5, 0.5) * b[0][0];
                b[2][1] = g.f32(-0.5, 0.5) * b[1][1];
            }
        }
        if check_box(pbc, &b).is_none() {
            return b;
        }
    }
}

#[test]
fn pairs_are_found_in_the_same_order() {
    let mut g = Gen::new(12);
    let mut total = 0;
    for case in 0..600 {
        let pbc_type = g.pick(&[PbcType::Xyz, PbcType::Xyz, PbcType::XY, PbcType::No]);
        let mut b = random_box(&mut g, pbc_type);
        if pbc_type != PbcType::Xyz && g.chance(0.4) {
            // About as thin as a cell of the grid.
            b[2][2] = g.f32(0.1, 0.8);
        }
        let point = |g: &mut Gen, margin: f32| -> RVec {
            [0, 1, 2].map(|i| g.f32(-margin, 1.0 + margin) * b[i][i])
        };
        let n = g.pick(&[1, 2, 30, 45, 200, 1500]);
        let margin = g.pick(&[0.0, 0.0, 0.3, 1.5]);
        let mut reference: Vec<RVec> = (0..n).map(|_| point(&mut g, margin)).collect();
        if g.chance(0.15) {
            // All in one plane, or on a line.
            let dims = g.int(1, 2) as usize;
            reference.iter_mut().for_each(|x| x[..dims].fill(0.25));
        }
        let mut positions: Vec<RVec> = (0..60).map(|_| point(&mut g, margin)).collect();
        // Beyond the last position GROMACS reads outside of its grid without periodicity.
        for i in 0..3 {
            if pbc_type == PbcType::No || pbc_type == PbcType::XY && i == 2 {
                let last = reference.iter().map(|x| x[i]).fold(f32::MIN, f32::max);
                positions.iter_mut().for_each(|x| x[i] = x[i].min(last));
            }
        }
        positions.extend_from_slice(&reference[..n.min(20)]);
        let cutoff = g.pick(&[0.1, 0.3, 0.6, 1.0, 0.0]) * g.f32(0.8, 1.2);
        let every = g.pick(&[0, 0, 1, 3]);

        // SAFETY: the positions are finite, and not beyond the last one.
        let theirs =
            unsafe { neighborhood_pairs(cutoff, pbc_type, &b, &reference, &positions, every) }
                .unwrap();
        let pbc = Pbc::new(pbc_type, &b).unwrap();
        let near = Neighborhood::new(cutoff, &pbc, &reference).unwrap();
        let mut ours = Vec::new();
        near.search(&positions, |i, pair| {
            ours.push((i, pair.reference, pair.distance2.to_bits()));
            let skip = every > 0 && ours.len() % every == 0;
            if skip { Next::Position } else { Next::Pair }
        })
        .unwrap();
        let theirs: Vec<_> = theirs.into_iter().map(|(i, j, d)| (i, j, d.to_bits())).collect();
        assert!(ours == theirs, "case {case}: {pbc_type:?} {b:?} {cutoff} {n} {every}");
        total += ours.len();
    }
    println!("{total} pairs");
    assert!(total > 100_000);
}
