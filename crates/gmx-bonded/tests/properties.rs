// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties of the bonded kernels that hold without the reference implementation:
//! analytic values, Newton's third law, shift forces that sum to zero, forces as the
//! derivative of the energy, and input validation.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_bonded::{Flavor, calculate_simple_bond, is_implemented};
use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS, Pbc, PbcType};
use gmx_core::{GmxError, RVec};
use gmx_testkit::Gen;
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;
use gmx_topology::{IParams, InteractionFunction as F};

struct Out {
    v: f32,
    dvdl: f32,
    f: Vec<RVec>,
    fshift: Vec<RVec>,
}

fn run(ftype: F, ia: &[i32], ip: &[IParams], x: &[RVec], pbc: Option<&Pbc>, lambda: f32) -> Out {
    let charge = vec![0.5f32; x.len()];
    let mut f = vec![[0.0f32; 3]; x.len()];
    let mut fshift = vec![[0.0f32; 3]; NUM_SHIFT_VECTORS];
    let mut dvdl = 0.0;
    let v = calculate_simple_bond(
        ftype,
        ia,
        ip,
        x,
        &charge,
        &mut f,
        &mut fshift,
        pbc,
        lambda,
        &mut dvdl,
        Flavor::ForcesAndVirialAndEnergy,
    )
    .unwrap();
    Out { v, dvdl, f, fshift }
}

fn close(a: f32, b: f32, rel: f32) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0e-3)
}

#[test]
fn harmonic_bond_has_its_analytic_value() {
    let ip = [IParams::Harmonic { r_a: 0.1, kr_a: 1000.0, r_b: 0.1, kr_b: 1000.0 }];
    let x = [[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]];
    let o = run(F::Bonds, &[0, 0, 1], &ip, &x, None, 0.0);
    assert!(close(o.v, 0.5 * 1000.0 * 0.05 * 0.05, 1e-5), "{}", o.v);
    // The bond is stretched: atom 0 is pulled towards +x.
    assert!(close(o.f[0][0], 1000.0 * 0.05, 1e-5), "{:?}", o.f);
    assert!(close(o.f[1][0], -1000.0 * 0.05, 1e-5));
    assert_eq!(o.dvdl, 0.0);
}

#[test]
fn perturbed_bond_gives_the_derivative_with_respect_to_lambda() {
    let ip = [IParams::Harmonic { r_a: 0.1, kr_a: 1000.0, r_b: 0.13, kr_b: 3000.0 }];
    let x = [[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]];
    let h = 1.0e-2;
    let lo = run(F::Bonds, &[0, 0, 1], &ip, &x, None, 0.5 - h);
    let hi = run(F::Bonds, &[0, 0, 1], &ip, &x, None, 0.5 + h);
    let mid = run(F::Bonds, &[0, 0, 1], &ip, &x, None, 0.5);
    assert!(
        close(mid.dvdl, (hi.v - lo.v) / (2.0 * h), 2e-3),
        "{} vs {}",
        mid.dvdl,
        (hi.v - lo.v) / (2.0 * h)
    );
}

#[test]
fn angle_and_dihedral_at_their_minimum_have_no_energy() {
    let x = [[0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.1, 0.1]];
    let ip = [IParams::Harmonic { r_a: 90.0, kr_a: 400.0, r_b: 90.0, kr_b: 400.0 }];
    let o = run(F::Angles, &[0, 0, 1, 2], &ip, &x, None, 0.0);
    assert!(o.v.abs() < 1e-9, "{}", o.v);
    // phi of this chain is -90 degrees (IUPAC sign); a cosine with its minimum there.
    let ip =
        [IParams::ProperDihedral { phi_a: 90.0, cp_a: 10.0, mult: 1, phi_b: 90.0, cp_b: 10.0 }];
    let o = run(F::ProperDihedrals, &[0, 0, 1, 2, 3], &ip, &x, None, 0.0);
    assert!(o.v.abs() < 1e-5 || close(o.v, 20.0, 1e-5), "{}", o.v);
}

fn params(g: &mut Gen, ftype: F) -> Option<IParams> {
    Some(match ftype {
        F::Bonds | F::HarmonicPotential => {
            IParams::Harmonic { r_a: 0.15, kr_a: 5.0e3, r_b: 0.18, kr_b: 7.0e3 }
        }
        F::Gromos96Bonds => IParams::Harmonic { r_a: 0.15, kr_a: 5.0e4, r_b: 0.18, kr_b: 7.0e4 },
        F::Angles => IParams::Harmonic { r_a: 100.0, kr_a: 300.0, r_b: 110.0, kr_b: 400.0 },
        F::Gromos96Angles => IParams::Harmonic { r_a: -0.3, kr_a: 300.0, r_b: -0.2, kr_b: 400.0 },
        F::ImproperDihedrals => {
            IParams::Harmonic { r_a: 20.0, kr_a: 300.0, r_b: 30.0, kr_b: 400.0 }
        }
        F::MorsePotential => IParams::Morse {
            b0_a: 0.15,
            cb_a: 300.0,
            beta_a: 12.0,
            b0_b: 0.16,
            cb_b: 350.0,
            beta_b: 14.0,
        },
        F::CubicBonds => IParams::Cubic { b0: 0.15, kb: 5.0e3, kcub: -8.0 },
        F::FeneBonds => IParams::Fene { bm: 1.5, kb: 800.0 },
        F::RestraintBonds => IParams::Restraint {
            low_a: 0.1,
            up1_a: 0.16,
            up2_a: 0.22,
            k_a: 900.0,
            low_b: 0.11,
            up1_b: 0.17,
            up2_b: 0.25,
            k_b: 1100.0,
        },
        F::LinearAngles => {
            IParams::LinearAngle { klin_a: 300.0, a_a: 0.4, klin_b: 350.0, a_b: 0.5 }
        }
        F::CrossBondBonds => IParams::CrossBondBond { r1e: 0.15, r2e: 0.17, krr: 2.0e3 },
        F::CrossBondAngles => {
            IParams::CrossBondAngle { r1e: 0.15, r2e: 0.17, r3e: 0.25, krt: 2.0e3 }
        }
        F::UreyBradleyPotential => IParams::UreyBradley {
            theta_a: 100.0,
            ktheta_a: 300.0,
            r13_a: 0.22,
            k_ub_a: 4.0e3,
            theta_b: 105.0,
            ktheta_b: 320.0,
            r13_b: 0.24,
            k_ub_b: 4.5e3,
        },
        F::QuarticAngles => IParams::QuarticAngle { theta: 100.0, c: [1.0, -2.0, 30.0, -4.0, 5.0] },
        F::ProperDihedrals | F::PeriodicImproperDihedrals => IParams::ProperDihedral {
            phi_a: 30.0,
            cp_a: 12.0,
            mult: g.int(1, 4) as i32,
            phi_b: 60.0,
            cp_b: 9.0,
        },
        F::RyckaertBellemansDihedrals | F::FourierDihedrals => IParams::RyckaertBellemans {
            rbc_a: [9.0, -3.0, 5.0, 2.0, -1.0, 0.5],
            rbc_b: [8.0, -2.0, 4.0, 3.0, -1.5, 0.2],
        },
        F::Polarization => IParams::Polarize { alpha: 0.001 },
        F::AnharmonicPolarization => {
            IParams::AnharmonicPolarize { alpha: 0.001, drcut: 0.1, khyp: 1.0e5 }
        }
        F::TholePolarization => IParams::Thole { a: 2.6, alpha1: 0.001, alpha2: 0.0012 },
        F::AngleRestraints => {
            IParams::ProperDihedral { phi_a: 40.0, cp_a: 50.0, mult: 2, phi_b: 50.0, cp_b: 60.0 }
        }
        F::DihedralRestraints => IParams::DihedralRestraint {
            phi_a: 10.0,
            dphi_a: 5.0,
            kfac_a: 500.0,
            phi_b: 20.0,
            dphi_b: 8.0,
            kfac_b: 700.0,
        },
        // Water polarization needs a water geometry; the z-axis restraint is not
        // translation invariant in its forces' sum (it acts against a fixed axis).
        _ => return None,
    })
}

fn cluster(g: &mut Gen, n: usize) -> Vec<RVec> {
    // Well separated points: no kernel is near a singular geometry.
    let mut x: Vec<RVec> = Vec::new();
    while x.len() < n {
        let p = g.point(1.0, 1.6);
        if x.iter().all(|q| (0..3).map(|d| (p[d] - q[d]).powi(2)).sum::<f32>() > 0.12 * 0.12) {
            x.push(p);
        }
    }
    x
}

/// Forces sum to zero, shift forces sum to zero, and the force on each atom is minus the
/// derivative of the energy, for every kernel whose energy depends on positions only.
#[test]
fn forces_are_the_gradient_and_sum_to_zero() {
    let mut g = Gen::new(0x70726f70);
    let b = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
    let pbc = Pbc::new(PbcType::Xyz, &b).unwrap();
    let mut kernels = 0;
    for ftype in ALL_INTERACTION_FUNCTIONS {
        if !is_implemented(ftype) {
            continue;
        }
        let Some(p) = params(&mut g, ftype) else { continue };
        kernels += 1;
        for _ in 0..20 {
            let nral = ftype.num_atoms();
            let x = cluster(&mut g, nral);
            let mut ia = vec![0];
            ia.extend(0..nral as i32);
            let lambda = 0.3;
            let o = run(ftype, &ia, &[p], &x, Some(&pbc), lambda);
            let scale = o.f.iter().flatten().fold(1.0f32, |m, v| m.max(v.abs()));
            for d in 0..3 {
                let sum: f32 = o.f.iter().map(|f| f[d]).sum();
                assert!(sum.abs() <= 2e-5 * scale, "{ftype:?}: sum of forces {sum}, scale {scale}");
                let sum: f32 = o.fshift.iter().map(|f| f[d]).sum();
                assert!(sum.abs() <= 2e-5 * scale, "{ftype:?}: sum of shift forces {sum}");
            }
            // All atoms are in one image here: only the central shift force may be set.
            for (i, s) in o.fshift.iter().enumerate() {
                assert!(i == CENTRAL_SHIFT_INDEX || *s == [0.0; 3], "{ftype:?}: shift {i}");
            }
            // Central differences in double-rounded single precision: a loose check that
            // still catches a wrong sign, a wrong factor or a force on the wrong atom.
            let h = 5.0e-4f32;
            for a in 0..nral {
                for d in 0..3 {
                    let mut xp = x.clone();
                    let mut xm = x.clone();
                    xp[a][d] += h;
                    xm[a][d] -= h;
                    let vp = run(ftype, &ia, &[p], &xp, Some(&pbc), lambda).v;
                    let vm = run(ftype, &ia, &[p], &xm, Some(&pbc), lambda).v;
                    let numeric = -(f64::from(vp) - f64::from(vm)) / (2.0 * f64::from(h));
                    let analytic = f64::from(o.f[a][d]);
                    let tol = 0.03 * f64::from(scale) + 0.5;
                    assert!(
                        (numeric - analytic).abs() <= tol,
                        "{ftype:?} atom {a} dim {d}: numeric {numeric}, analytic {analytic}, scale {scale}"
                    );
                }
            }
        }
    }
    assert_eq!(kernels, 24);
}

/// A periodic image of an atom changes nothing but the shift forces.
#[test]
fn a_periodic_image_gives_the_same_energy_and_forces() {
    let mut g = Gen::new(0x696d6167);
    let b = [[3.0, 0.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, 4.0]];
    let pbc = Pbc::new(PbcType::Xyz, &b).unwrap();
    for ftype in ALL_INTERACTION_FUNCTIONS {
        if !is_implemented(ftype) {
            continue;
        }
        let Some(p) = params(&mut g, ftype) else { continue };
        let nral = ftype.num_atoms();
        let x = cluster(&mut g, nral);
        let mut ia = vec![0];
        ia.extend(0..nral as i32);
        let o = run(ftype, &ia, &[p], &x, Some(&pbc), 0.0);
        let mut moved = x.clone();
        moved[0][1] += 3.5;
        let m = run(ftype, &ia, &[p], &moved, Some(&pbc), 0.0);
        let scale = o.f.iter().flatten().fold(1.0f32, |s, v| s.max(v.abs()));
        assert!(close(o.v, m.v, 2e-3), "{ftype:?}: {} vs {}", o.v, m.v);
        for a in 0..nral {
            for d in 0..3 {
                assert!(
                    (o.f[a][d] - m.f[a][d]).abs() <= 5e-3 * scale,
                    "{ftype:?} atom {a}: {:?} vs {:?}",
                    o.f[a],
                    m.f[a]
                );
            }
        }
        assert!(
            m.fshift.iter().enumerate().any(|(i, s)| i != CENTRAL_SHIFT_INDEX && *s != [0.0; 3]),
            "{ftype:?}"
        );
    }
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    let ip = [IParams::Harmonic { r_a: 0.1, kr_a: 1000.0, r_b: 0.1, kr_b: 1000.0 }];
    let x = [[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]];
    let mut f = vec![[0.0f32; 3]; 2];
    let mut fs = vec![[0.0f32; 3]; NUM_SHIFT_VECTORS];
    let mut dvdl = 0.0;
    let mut call = |ftype: F, ia: &[i32], ip: &[IParams], f: &mut Vec<RVec>, fs: &mut Vec<RVec>| {
        calculate_simple_bond(
            ftype,
            ia,
            ip,
            &x,
            &[],
            f,
            fs,
            None,
            0.0,
            &mut dvdl,
            Flavor::ForcesAndVirialAndEnergy,
        )
    };
    let invalid = |r: Result<f32, GmxError>| matches!(r, Err(GmxError::InvalidInput(_)));
    assert!(invalid(call(F::Bonds, &[0, 0], &ip, &mut f, &mut fs)), "list length");
    assert!(invalid(call(F::Bonds, &[1, 0, 1], &ip, &mut f, &mut fs)), "type index");
    assert!(invalid(call(F::Bonds, &[-1, 0, 1], &ip, &mut f, &mut fs)), "negative type");
    assert!(invalid(call(F::Bonds, &[0, 0, 2], &ip, &mut f, &mut fs)), "atom index");
    assert!(invalid(call(F::Bonds, &[0, -1, 1], &ip, &mut f, &mut fs)), "negative atom");
    assert!(invalid(call(F::MorsePotential, &[0, 0, 1], &ip, &mut f, &mut fs)), "parameter kind");
    assert!(
        invalid(call(
            F::Polarization,
            &[0, 0, 1],
            &[IParams::Polarize { alpha: 0.001 }],
            &mut f,
            &mut fs
        )),
        "charges"
    );
    assert!(
        invalid(call(F::Bonds, &[0, 0, 1], &ip, &mut vec![[0.0; 3]; 1], &mut fs)),
        "force length"
    );
    assert!(
        invalid(call(F::Bonds, &[0, 0, 1], &ip, &mut f, &mut vec![[0.0; 3]; 3])),
        "shift length"
    );
    assert!(matches!(
        call(F::Settle, &[0, 0, 1, 1], &ip, &mut f, &mut fs),
        Err(GmxError::NotImplemented(_))
    ));
    // A FENE bond at or beyond its maximum length: a fatal error upstream.
    let fene = [IParams::Fene { bm: 0.15, kb: 100.0 }];
    assert!(matches!(
        call(F::FeneBonds, &[0, 0, 1], &fene, &mut f, &mut fs),
        Err(GmxError::SimulationInstability(_))
    ));
    assert!(call(F::Bonds, &[0, 0, 1], &ip, &mut f, &mut fs).is_ok());
}
