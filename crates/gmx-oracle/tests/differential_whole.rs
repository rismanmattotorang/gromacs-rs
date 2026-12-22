// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 test of making molecules whole against `do_pbc_first_mtop` and `gmx_rmpbc`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::pbc::PbcType;
use gmx_core::{Matrix3, RVec};
use gmx_io::tpr;
use gmx_oracle::whole::{do_pbc_first_mtop, rmpbc};
use gmx_testkit::{Gen, refdata};
use gmx_topology::LocalTopology;
use gmx_topology::rmpbc::PbcRemover;
use gmx_topology::whole::make_molecules_whole;

fn bits(x: &[RVec]) -> Vec<u32> {
    x.iter().flatten().map(|v| v.to_bits()).collect()
}

#[test]
fn whole_molecules_match_upstream() {
    let mut g = Gen::new(0x3a11);
    let (mut same, mut refused, mut inconsistent) = (0, 0, 0);
    for name in ["runs/md-nve", "runs/md-solute", "runs/md-groups", "mdrun/villin-pme"] {
        let path = refdata::path(&format!("{name}.tpr"));
        let tpr = tpr::read_file(&path).unwrap();
        let (mtop, state) = (tpr.mtop.unwrap(), tpr.state);
        let start = state.x.unwrap();
        for case in 0..40 {
            let mut b: Matrix3 = state.box_;
            if case % 2 == 1 {
                b[1][0] = g.f32(-0.5, 0.5) * b[0][0];
                b[2][0] = g.f32(-0.5, 0.5) * b[0][0];
                b[2][1] = g.f32(-0.5, 0.5) * b[1][1];
            }
            // In small boxes some bonds are longer than a quarter of the box.
            if case % 5 == 4 {
                let by = g.f32(0.1, 0.6);
                b.iter_mut().flatten().for_each(|v| *v *= by);
            }
            let pbc_type = if case % 7 == 6 { PbcType::XY } else { PbcType::Xyz };
            let mut x = start.clone();
            for x in &mut x {
                for v in b {
                    if pbc_type == PbcType::XY && v == b[2] {
                        continue;
                    }
                    let k = [-1.0, 0.0, 0.0, 1.0][g.below(4) as usize];
                    (0..3).for_each(|d| x[d] += k * v[d]);
                }
            }
            let v: Vec<RVec> = x.iter().map(|_| [0, 1, 2].map(|_| g.f32(-1.0, 1.0))).collect();
            let mut deform = [[0.0; 3]; 3];
            (0..3).for_each(|i| (0..=i).for_each(|j| deform[i][j] = g.f32(-1.0, 1.0)));
            let deform = (case % 3 == 0).then_some(deform);

            let (mut x1, mut v1) = (x.clone(), v.clone());
            let ours = make_molecules_whole(
                &mtop,
                pbc_type,
                &b,
                &mut x1,
                deform.as_ref().map(|d| (d, &mut v1[..])),
            );
            // GROMACS ends the program there.
            let Ok(errors) = ours else {
                refused += 1;
                continue;
            };
            inconsistent += usize::from(errors > 0);
            let (mut x2, mut v2) = (x, v);
            do_pbc_first_mtop(&path, pbc_type, &b, deform.as_ref(), &mut x2, &mut v2).unwrap();
            assert_eq!(bits(&x1), bits(&x2), "{name}, case {case}");
            assert_eq!(bits(&v1), bits(&v2), "{name}, case {case}");
            same += 1;
        }
    }
    println!("{same} the same, {inconsistent} with inconsistent shifts, {refused} refused");
    assert!(same > 100);
}

#[test]
fn frames_match_upstream() {
    let mut g = Gen::new(0x3a12);
    let (mut same, mut short, mut refused) = (0, 0, 0);
    for name in ["runs/md-nve", "runs/md-solute", "runs/md-groups", "mdrun/villin-pme"] {
        let path = refdata::path(&format!("{name}.tpr"));
        let tpr = tpr::read_file(&path).unwrap();
        let (mtop, state) = (tpr.mtop.unwrap(), tpr.state);
        let start = state.x.unwrap();
        let top = LocalTopology::generate(&mtop, false).unwrap();
        for case in 0..40 {
            let pbc_type =
                [PbcType::Xyz, PbcType::Unset, PbcType::XY, PbcType::No, PbcType::Unset][case % 5];
            let mut remover = PbcRemover::new(&top.il, pbc_type, start.len());
            let (mut frames, mut whole) = (Vec::new(), Vec::new());
            for _ in 0..4 {
                let mut b: Matrix3 = state.box_;
                if g.chance(0.5) {
                    b[1][0] = g.f32(-0.5, 0.5) * b[0][0];
                    b[2][0] = g.f32(-0.5, 0.5) * b[0][0];
                    b[2][1] = g.f32(-0.5, 0.5) * b[1][1];
                }
                if case % 5 == 4 {
                    // A slab, or no box at all.
                    b[2] = [0.0; 3];
                    b[0][0] *= g.int(0, 3).min(1) as f32;
                }
                let n = if g.chance(0.5) {
                    g.below(start.len() as u64 + 1) as usize
                } else {
                    start.len()
                };
                let mut x = start[..n].to_vec();
                for x in &mut x {
                    let k = [-1.0, 0.0, 0.0, 1.0][g.below(4) as usize];
                    (0..3).for_each(|d| x[d] += k * b[0][d]);
                }
                // GROMACS ends the program there.
                let Ok((ours, _)) = remover.whole(&b, &x) else {
                    refused += 1;
                    continue;
                };
                short += usize::from(n < start.len());
                whole.push(ours);
                frames.push((b, x));
            }
            // SAFETY: the port refuses frames that GROMACS does not take.
            unsafe { rmpbc(&path, pbc_type, &mut frames, (case % 3) as i32) }.unwrap();
            for (ours, (_, theirs)) in whole.iter().zip(&frames) {
                assert_eq!(bits(ours), bits(theirs), "{name}, case {case}");
                same += 1;
            }
        }
    }
    println!("{same} the same, {short} with fewer atoms, {refused} refused");
    assert!(same > 300 && short > 50 && refused > 20);
}
