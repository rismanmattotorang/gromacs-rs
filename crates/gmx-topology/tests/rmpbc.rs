// SPDX-License-Identifier: LGPL-2.1-or-later
//! Whole molecules in frames; compared with GROMACS in `gmx-oracle/tests/differential_whole.rs`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::pbc::PbcType;
use gmx_core::{GmxError, Matrix3};
use gmx_topology::rmpbc::PbcRemover;
use gmx_topology::{InteractionFunction as F, InteractionLists};

const BOX: Matrix3 = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];

#[test]
fn frames_with_the_first_atoms_are_made_whole() {
    let mut lists = InteractionLists::default();
    lists[F::Bonds].push(0, &[0, 1]);
    lists[F::Angles].push(1, &[2, 3, 4]);
    lists[F::PositionRestraints].push(2, &[4]);
    let x = [[0.1, 0.0, 0.0], [1.9, 0.0, 0.0], [1.9, 1.9, 1.0], [0.1, 1.9, 1.0], [0.1, 0.1, 1.0]];
    let mut remover = PbcRemover::new(&lists, PbcType::Unset, 5);
    let (all, errors) = remover.whole(&BOX, &x).unwrap();
    assert_eq!(errors, 0);
    for (a, b) in [(0, 1), (2, 3), (3, 4)] {
        assert!((0..3).all(|d| (all[a][d] - all[b][d]).abs() < 0.21), "{all:?}");
    }
    assert_eq!(remover.whole(&BOX, &x[..2]).unwrap().0, all[..2]);
    // Atom 2 has no bond then.
    assert_eq!(remover.whole(&BOX, &x[..0]).unwrap().0, [[0.0_f32; 3]; 0]);
    let part = |n: usize| matches!(PbcRemover::new(&lists, PbcType::Xyz, 5).whole(&BOX, &x[..n]), Err(GmxError::InconsistentInput(m)) if m.contains("below and above"));
    assert!(part(1) && !part(2) && part(3) && part(4) && !part(5));
    let more = PbcRemover::new(&lists, PbcType::Xyz, 4).whole(&BOX, &x).unwrap_err();
    assert!(more.to_string().contains("more atoms (5) than the topology (4)"));
    // Without a box nothing is done, nor checked.
    for (pbc_type, b) in [(PbcType::No, BOX), (PbcType::Unset, [[0.0; 3]; 3])] {
        assert_eq!(PbcRemover::new(&lists, pbc_type, 4).whole(&b, &x).unwrap().0, x);
    }
}
