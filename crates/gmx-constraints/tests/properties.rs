// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties of SETTLE that hold without the reference implementation.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use gmx_constraints::{SettleData, csettle, settle_proj};
use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::{GmxError, RVec};
use gmx_parallel::Team;
use gmx_testkit::Gen;
use gmx_topology::{Atom, IParams, InteractionFunction, MolBlock, MolType, Mtop};

const D_OH: f32 = 0.1;
const D_HH: f32 = 0.1633;
const M_O: f32 = 15.9994;
const M_H: f32 = 1.008;

fn dist(a: RVec, b: RVec) -> f32 {
    (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f32>().sqrt()
}

/// `n` waters on a grid in their reference geometry.
fn waters(n: usize) -> (Vec<RVec>, Vec<i32>, Vec<f32>, Vec<f32>) {
    let h = (D_OH * D_OH - 0.25 * D_HH * D_HH).sqrt();
    let (mut x, mut il, mut m, mut im) = (vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let o = [0.4 * (i % 5) as f32 + 0.2, 0.4 * (i / 5) as f32 + 0.2, 0.3];
        let first = x.len() as i32;
        x.push(o);
        x.push([o[0] + 0.5 * D_HH, o[1] + h, o[2]]);
        x.push([o[0] - 0.5 * D_HH, o[1] + h, o[2]]);
        il.extend_from_slice(&[0, first, first + 1, first + 2]);
        for mass in [M_O, M_H, M_H] {
            m.push(mass);
            im.push(1.0 / mass);
        }
    }
    (x, il, m, im)
}

fn settled(il: &[i32], m: &[f32], im: &[f32]) -> SettleData {
    let mut s = SettleData::new(D_OH, D_HH).unwrap();
    s.set_constraints(il, m.len(), m, im).unwrap();
    s
}

#[test]
fn constrained_waters_have_their_reference_geometry() {
    let mut g = Gen::new(0x005e_771e);
    let (x, il, m, im) = waters(20);
    let s = settled(&il, &m, &im);
    let b = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
    let pbc = Pbc::new(PbcType::Xyz, &b).unwrap();
    for pbc in [None, Some(&pbc)] {
        let mut xprime: Vec<RVec> = x
            .iter()
            .map(|p| {
                let dv = g.point(-0.01, 0.01);
                [p[0] + dv[0], p[1] + dv[1], p[2] + dv[2]]
            })
            .collect();
        let before = xprime.clone();
        let v0: Vec<RVec> = (0..x.len()).map(|_| g.point(-1.0, 1.0)).collect();
        let mut v = v0.clone();
        let invdt = 500.0;
        let mut vir = [[0.0f32; 3]; 3];
        let error = csettle(&s, pbc, &x, &mut xprime, invdt, Some(&mut v), Some(&mut vir)).unwrap();
        assert!(!error);
        for w in il.chunks_exact(4) {
            let (o, h1, h2) = (w[1] as usize, w[2] as usize, w[3] as usize);
            assert!((dist(xprime[o], xprime[h1]) - D_OH).abs() < 2e-6);
            assert!((dist(xprime[o], xprime[h2]) - D_OH).abs() < 2e-6);
            assert!((dist(xprime[h1], xprime[h2]) - D_HH).abs() < 2e-6);
            // Constraint forces are internal: the centre of mass does not move.
            for d in 0..3 {
                let shift = M_O * (xprime[o][d] - before[o][d])
                    + M_H * (xprime[h1][d] - before[h1][d])
                    + M_H * (xprime[h2][d] - before[h2][d]);
                assert!(shift.abs() < 2e-6, "centre of mass moved by {shift}");
            }
        }
        // The velocity correction is the position correction over the time step.
        for i in 0..x.len() {
            for d in 0..3 {
                let expect = v0[i][d] + (xprime[i][d] - before[i][d]) * invdt;
                assert!((v[i][d] - expect).abs() < 2e-3, "{} vs {expect}", v[i][d]);
            }
        }
        // The constraint virial of internal forces is symmetric.
        for a in 0..3 {
            for c in 0..a {
                assert!((vir[a][c] - vir[c][a]).abs() < 2e-3 * (1.0 + vir[a][c].abs()), "{vir:?}");
            }
        }
    }
}

#[test]
fn a_distorted_molecule_is_reported() {
    let (x, il, m, im) = waters(2);
    let s = settled(&il, &m, &im);
    let mut xprime = x.clone();
    // The second water is squashed flat onto its oxygen.
    xprime[4] = xprime[3];
    xprime[5] = xprime[3];
    xprime[3][2] += 0.4;
    assert!(csettle(&s, None, &x, &mut xprime, 500.0, None, None).unwrap());
}

#[test]
fn projection_removes_velocity_along_the_bonds() {
    let mut g = Gen::new(0x7072_6f6a);
    let (x, il, m, im) = waters(12);
    let s = settled(&il, &m, &im);
    let v: Vec<RVec> = (0..x.len()).map(|_| g.point(-2.0, 2.0)).collect();
    let mut vp = v.clone();
    settle_proj(&s, false, &il, None, &x, &v, &mut vp, x.len(), None).unwrap();
    for w in il.chunks_exact(4) {
        let (o, h1, h2) = (w[1] as usize, w[2] as usize, w[3] as usize);
        for (a, b) in [(o, h1), (o, h2), (h1, h2)] {
            let rate: f32 = (0..3).map(|d| (vp[a][d] - vp[b][d]) * (x[a][d] - x[b][d])).sum();
            assert!(rate.abs() < 2e-5, "bond length still changes at rate {rate}");
        }
        // Momentum is kept.
        for d in 0..3 {
            let p = M_O * (vp[o][d] - v[o][d])
                + M_H * (vp[h1][d] - v[h1][d])
                + M_H * (vp[h2][d] - v[h2][d]);
            assert!(p.abs() < 2e-4, "momentum changed by {p}");
        }
    }
}

fn water_mtop(masses: [f32; 3], settle: IParams) -> Mtop {
    let mut mt = MolType::default();
    for m in masses {
        mt.atoms.atom.push(Atom { m, m_b: m, ..Atom::default() });
    }
    mt.ilist[InteractionFunction::Settle].iatoms = vec![0, 0, 1, 2];
    let mut mtop = Mtop::default();
    mtop.ffparams.iparams.push(settle);
    mtop.moltype.push(mt);
    mtop.molblock.push(MolBlock { type_: 0, nmol: 3, ..MolBlock::default() });
    mtop
}

#[test]
fn parameters_come_from_the_topology_and_bad_input_is_an_error() {
    let good = water_mtop([M_O, M_H, M_H], IParams::Settle { doh: D_OH, dhh: D_HH });
    let s = SettleData::from_mtop(&good).unwrap();
    assert_eq!(s.parameters_all_masses1().d_oh, D_OH);
    assert_eq!(s.parameters_all_masses1().d_hh, D_HH);
    assert!(s.parameters_mass_weighted().is_none());
    assert_eq!(s.num_settles(), 0);

    let invalid = |r: Result<SettleData, GmxError>| matches!(r, Err(GmxError::InvalidInput(_)));
    assert!(invalid(SettleData::from_mtop(&water_mtop(
        [M_O, M_H, 2.0],
        IParams::Settle { doh: D_OH, dhh: D_HH }
    ))));
    assert!(invalid(SettleData::from_mtop(&water_mtop([M_O, M_H, M_H], IParams::None))));
    let mut two = good.clone();
    let mut other = two.moltype[0].clone();
    other.atoms.atom[0].m = 18.0;
    two.moltype.push(other);
    assert!(invalid(SettleData::from_mtop(&two)));
    let mut none = good.clone();
    none.moltype[0].ilist[InteractionFunction::Settle].iatoms.clear();
    assert!(matches!(SettleData::from_mtop(&none), Err(GmxError::InconsistentInput(_))));

    let (x, il, m, im) = waters(2);
    let mut s = SettleData::new(D_OH, D_HH).unwrap();
    let mut xp = x.clone();
    // No constraints set: nothing to do.
    assert!(!csettle(&s, None, &x, &mut xp, 1.0, None, None).unwrap());
    assert!(s.set_constraints(&il[..7], 6, &m, &im).is_err());
    assert!(s.set_constraints(&[0, 0, 1, 99], 6, &m, &im).is_err());
    assert!(s.set_constraints(&[0, 0, -1, 2], 6, &m, &im).is_err());
    s.set_constraints(&il, 6, &m, &im).unwrap();
    // Arrays shorter than the constrained atoms.
    assert!(s.clone().set_constraints(&[0, 0, 1, 2, 0, 1, 3, 4], m.len(), &m, &im).is_err());
    assert!(csettle(&s, None, &x[..5], &mut xp, 1.0, None, None).is_err());
    assert!(csettle(&s, None, &x, &mut xp[..5], 1.0, None, None).is_err());
    let mut short_v = vec![[0.0f32; 3]; 5];
    assert!(csettle(&s, None, &x, &mut xp, 1.0, Some(&mut short_v), None).is_err());
    let mut derp = x.clone();
    assert!(settle_proj(&s, false, &[0, 0, 1, 7], None, &x, &x, &mut derp, 6, None).is_err());
    // Zero distances give a NaN coupling matrix, which upstream's determinant test lets
    // through: not an error there, so not here.
    assert!(SettleData::new(0.0, 0.0).unwrap().parameters_all_masses1().invmat[0][0].is_nan());
}

#[test]
fn threads_change_nothing() {
    let mut g = Gen::new(0x4403);
    let (x, il, m, im) = waters(1500);
    let xprime: Vec<RVec> = x
        .iter()
        .map(|p| {
            let dv = g.point(-0.01, 0.01);
            [p[0] + dv[0], p[1] + dv[1], p[2] + dv[2]]
        })
        .collect();
    let v: Vec<RVec> = (0..x.len()).map(|_| g.point(-1.0, 1.0)).collect();
    let results = [1, 2, 5].map(|threads| {
        let mut s = settled(&il, &m, &im);
        s.set_team(&Arc::new(Team::new(threads).unwrap()));
        let (mut xprime, mut v, mut vir) = (xprime.clone(), v.clone(), [[0.0; 3]; 3]);
        // Twice, so that memory of the first call is used again.
        for _ in 0..2 {
            assert!(
                !csettle(&s, None, &x, &mut xprime, 500.0, Some(&mut v), Some(&mut vir)).unwrap()
            );
        }
        (xprime, v, vir)
    });
    assert!(results[0] == results[1] && results[0] == results[2]);
    assert!(results[0].0 != xprime);
}
