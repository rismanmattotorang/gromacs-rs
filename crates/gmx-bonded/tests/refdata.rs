// SPDX-License-Identifier: LGPL-2.1-or-later
//! The reference data of upstream's own tests of the listed pairs
//! (`listed_forces/tests/pairs.cpp`) and the position restraints
//! (`position_restraints.cpp`). The files were written in double precision; the tolerance
//! is upstream's, relative to 1.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_bonded::Flavor;
use gmx_bonded::pairs::{
    PairOutput, PairPerturbation, PairSettings, PairTable, SoftCoreParameters, SoftcoreType,
    calculate_pairs,
};
use gmx_bonded::posres::{RefCoordScaling, RestraintFrame, position_restraints};
use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS, Pbc, PbcType};
use gmx_testkit::refdata;
use gmx_topology::{IParams, InteractionFunction as F};

const PBC: [PbcType; 3] = [PbcType::No, PbcType::XY, PbcType::Xyz];

/// `FloatingPointTolerance::isWithin` with an absolute tolerance of `rel` (magnitude 1)
/// and the same relative one.
fn check(ours: &[f32], want: &[f64], rel: f64, case: &str) {
    assert_eq!(ours.len(), want.len(), "{case}");
    for (i, (a, b)) in ours.iter().zip(want).enumerate() {
        let d = (f64::from(*a) - b).abs();
        assert!(d <= rel * b.abs().max(1.0), "{case}: value {i} is {a}, expected {b}");
    }
}

#[test]
fn listed_pairs_match_upstream_reference_data() {
    let (c6, c12) = (0.001_458_f32, 1.006_288_2e-6_f32);
    let inputs = [
        (F::LennardJones14, IParams::Lj14 { c6_a: c6, c12_a: c12, c6_b: 0.0, c12_b: 0.0 }),
        (F::LennardJones14, IParams::Lj14 { c6_a: c6, c12_a: c12, c6_b: c6, c12_b: c12 }),
        (F::LennardJonesCoulomb14Q, IParams::LjCoulomb14 { fqq: 0.5, qi: 1.0, qj: -1.0, c6, c12 }),
        (
            F::LennardJonesCoulombNonBondedPairs,
            IParams::LjCoulombNonBonded { qi: 1.0, qj: -1.0, c6, c12 },
        ),
    ];
    let x = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.1, 1.2, 1.3]];
    let box_ = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let table = PairTable::plain(2.9, 12.0).unwrap();
    let p6 = |v: f32| v.powi(6);
    let mut file = 0;
    for (ftype, ip) in inputs {
        let fep = matches!(ip, IParams::Lj14 { c6_a, c6_b, .. } if c6_a != c6_b);
        for t in PBC {
            let name =
                format!("listed_forces/14Interaction_ListedForcesPairsTest_Ifunc_{file}.xml");
            let want = refdata::reals(&name).unwrap();
            let pbc = Pbc::new(t, &box_).unwrap();
            let runs: Vec<(f32, SoftcoreType)> = if fep {
                [0.0f32, 0.5, 1.0]
                    .iter()
                    .flat_map(|&l| [(l, SoftcoreType::Beutler), (l, SoftcoreType::Gapsys)])
                    .collect()
            } else {
                vec![(0.0, SoftcoreType::Beutler)]
            };
            let mut ours = Vec::new();
            for (lambda, softcore_type) in runs {
                let sc = SoftCoreParameters {
                    alpha_vdw: 0.3,
                    alpha_coulomb: 0.3,
                    lambda_power: 1,
                    sigma6_with_invalid_sigma: p6(0.3),
                    sigma6_minimum: p6(0.3),
                    softcore_type,
                    gapsys_scale_linpoint_vdw: 0.85,
                    gapsys_scale_linpoint_coul: 0.3,
                    gapsys_sigma6_vdw: p6(0.3),
                };
                let settings = PairSettings {
                    table: &table,
                    epsfac: 1.0,
                    fudge_qq: 0.5,
                    charge: &[1.0, -0.5, -0.5],
                    energy_group: &[0; 3],
                    num_energy_groups: 1,
                    perturbation: fep.then_some(PairPerturbation {
                        charge_b: &[0.0; 3],
                        atom_is_perturbed: &[true; 3],
                        lambda_coul: lambda,
                        lambda_vdw: lambda,
                        soft_core: &sc,
                        coulomb_cutoff: 1.0,
                    }),
                };
                let mut out = PairOutput::new(1);
                let mut f = [[0.0f32; 3]; 3];
                let mut fshift = [[0.0f32; 3]; NUM_SHIFT_VECTORS];
                calculate_pairs(
                    ftype,
                    &[0, 1, 2, 0, 0, 2],
                    &[ip],
                    &x,
                    &mut f,
                    &mut fshift,
                    Some(&pbc),
                    &settings,
                    fep,
                    &mut out,
                    Flavor::ForcesAndVirialAndEnergy,
                )
                .unwrap();
                ours.extend([out.coulomb[0], out.vdw[0], out.dvdl_coul, out.dvdl_vdw]);
                ours.extend(f.iter().flatten());
                ours.extend(fshift[CENTRAL_SHIFT_INDEX]);
            }
            check(&ours, &want, 1e-5, &name);
            file += 1;
        }
    }
    assert_eq!(file, 12);
}

#[test]
fn position_restraints_match_upstream_reference_data() {
    let x = [[0.0, 0.0, 0.0], [0.4, 0.5, 0.6]];
    let params = |pos0_a, fc_a| IParams::PositionRestraint {
        pos0_a,
        fc_a,
        pos0_b: [0.0; 3],
        fc_b: [0.0; 3],
    };
    let ip = [
        params([0.0, 0.0, 0.0], [1000.0, 500.0, 250.0]),
        params([0.5, 0.6, 0.0], [0.0, 200.0, 400.0]),
    ];
    let box_ = [[0.9, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.1]];
    let mut file = 0;
    for scaling in [RefCoordScaling::No, RefCoordScaling::Com, RefCoordScaling::All] {
        for t in PBC {
            let name = format!(
                "listed_forces/PosResBasicTest_PositionRestraintsTest_BasicPosResNoFreeEnergy_{file}.xml"
            );
            let want = refdata::reals(&name).unwrap();
            let pbc = Pbc::new(t, &box_).unwrap();
            let frame = RestraintFrame {
                pbc: &pbc,
                pbc_type: t,
                box_: &box_,
                scaling,
                com_a: &[[0.0, 0.5, 0.0]],
                com_b: &[[0.0, 0.5, 0.0]],
                com_group: &[],
            };
            let mut f = [[0.0f32; 3]; 2];
            let mut vir = [0.0f32; 3];
            let mut dvdl = 0.0;
            let v = position_restraints(
                &[0, 0, 1, 1],
                &ip,
                &x,
                Some((&mut f, &mut vir)),
                &frame,
                0.0,
                &mut dvdl,
            )
            .unwrap();
            let mut ours: Vec<f32> = f.iter().flatten().copied().collect();
            for d in 0..3 {
                let mut row = [0.0f32; 3];
                row[d] = vir[d];
                ours.extend(row);
            }
            ours.push(v);
            check(&ours, &want, 1e-5, &name);
            file += 1;
        }
    }
    assert_eq!(file, 9);
}
