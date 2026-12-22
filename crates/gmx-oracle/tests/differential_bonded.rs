// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of the scalar bonded kernels against `calculateSimpleBond`
//! of the pinned GROMACS: energy, dV/dλ, forces and shift forces, bit for bit.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_bonded::{Flavor, calculate_simple_bond, is_implemented};
use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc, PbcType};
use gmx_core::{Matrix3, RVec};
use gmx_oracle::oracle;
use gmx_testkit::{Gen, boxes, cmp};
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;
use gmx_topology::{IParams, InteractionFunction as F};

const NATOMS: usize = 28;

fn params(g: &mut Gen, ftype: F, perturbed: bool) -> IParams {
    // A B-state value: equal to A when the case is unperturbed.
    let b = |g: &mut Gen, a: f32, lo: f32, hi: f32| if perturbed { g.f32(lo, hi) } else { a };
    match ftype {
        F::Bonds | F::HarmonicPotential => {
            let (r, k) = (g.f32(0.08, 0.3), g.f32(1.0e3, 5.0e5));
            IParams::Harmonic {
                r_a: r,
                kr_a: k,
                r_b: b(g, r, 0.08, 0.3),
                kr_b: b(g, k, 1.0e3, 5.0e5),
            }
        }
        F::Gromos96Bonds => {
            let (r, k) = (g.f32(0.08, 0.3), g.f32(1.0e5, 2.0e7));
            IParams::Harmonic {
                r_a: r,
                kr_a: k,
                r_b: b(g, r, 0.08, 0.3),
                kr_b: b(g, k, 1.0e5, 2.0e7),
            }
        }
        F::Angles => {
            let (r, k) = (g.f32(60.0, 180.0), g.f32(50.0, 900.0));
            IParams::Harmonic {
                r_a: r,
                kr_a: k,
                r_b: b(g, r, 60.0, 180.0),
                kr_b: b(g, k, 50.0, 900.0),
            }
        }
        F::RestrictedBendingPotential => {
            let (r, k) = (g.f32(60.0, 180.0), g.f32(5.0, 200.0));
            IParams::Harmonic { r_a: r, kr_a: k, r_b: r, kr_b: k }
        }
        F::RestrictedTorsionPotential => {
            let (p, c) = (g.f32(-180.0, 180.0), g.f32(-40.0, 40.0));
            IParams::ProperDihedral { phi_a: p, cp_a: c, mult: 1, phi_b: p, cp_b: c }
        }
        F::CombinedBendingTorsionPotential => {
            let a = core::array::from_fn(|_| g.f32(-20.0, 20.0));
            IParams::CombinedBendingTorsion { cbtc_a: a, cbtc_b: a }
        }
        F::Gromos96Angles => {
            let (r, k) = (g.f32(-0.9, 0.9), g.f32(50.0, 900.0));
            IParams::Harmonic {
                r_a: r,
                kr_a: k,
                r_b: b(g, r, -0.9, 0.9),
                kr_b: b(g, k, 50.0, 900.0),
            }
        }
        F::ImproperDihedrals => {
            let (r, k) = (g.f32(-180.0, 180.0), g.f32(10.0, 900.0));
            IParams::Harmonic {
                r_a: r,
                kr_a: k,
                r_b: b(g, r, -180.0, 180.0),
                kr_b: b(g, k, 10.0, 900.0),
            }
        }
        F::MorsePotential => {
            let (b0, cb, be) = (g.f32(0.08, 0.3), g.f32(100.0, 600.0), g.f32(5.0, 30.0));
            IParams::Morse {
                b0_a: b0,
                cb_a: cb,
                beta_a: be,
                b0_b: b(g, b0, 0.08, 0.3),
                cb_b: b(g, cb, 100.0, 600.0),
                beta_b: b(g, be, 5.0, 30.0),
            }
        }
        F::CubicBonds => IParams::Cubic {
            b0: g.f32(0.08, 0.3),
            kb: g.f32(1.0e3, 1.0e5),
            kcub: g.f32(-30.0, 30.0),
        },
        F::FeneBonds => IParams::Fene { bm: g.f32(1.0, 2.0), kb: g.f32(100.0, 5000.0) },
        F::RestraintBonds => {
            let one = |g: &mut Gen| {
                let low = g.f32(0.05, 0.2);
                let up1 = low + g.f32(0.0, 0.15);
                let up2 = up1 + g.f32(0.0, 0.15);
                (low, up1, up2, g.f32(100.0, 5000.0))
            };
            let a = one(g);
            let bb = if perturbed { one(g) } else { a };
            IParams::Restraint {
                low_a: a.0,
                up1_a: a.1,
                up2_a: a.2,
                k_a: a.3,
                low_b: bb.0,
                up1_b: bb.1,
                up2_b: bb.2,
                k_b: bb.3,
            }
        }
        F::LinearAngles => {
            let (k, a) = (g.f32(50.0, 900.0), g.f32(0.2, 0.8));
            IParams::LinearAngle {
                klin_a: k,
                a_a: a,
                klin_b: b(g, k, 50.0, 900.0),
                a_b: b(g, a, 0.2, 0.8),
            }
        }
        F::CrossBondBonds => IParams::CrossBondBond {
            r1e: g.f32(0.08, 0.3),
            r2e: g.f32(0.08, 0.3),
            krr: g.f32(-5.0e4, 5.0e4),
        },
        F::CrossBondAngles => IParams::CrossBondAngle {
            r1e: g.f32(0.08, 0.3),
            r2e: g.f32(0.08, 0.3),
            r3e: g.f32(0.1, 0.4),
            krt: g.f32(-5.0e4, 5.0e4),
        },
        F::UreyBradleyPotential => {
            let (t, kt, r, ku) =
                (g.f32(60.0, 180.0), g.f32(50.0, 900.0), g.f32(0.1, 0.4), g.f32(1.0e3, 1.0e5));
            IParams::UreyBradley {
                theta_a: t,
                ktheta_a: kt,
                r13_a: r,
                k_ub_a: ku,
                theta_b: b(g, t, 60.0, 180.0),
                ktheta_b: b(g, kt, 50.0, 900.0),
                r13_b: b(g, r, 0.1, 0.4),
                k_ub_b: b(g, ku, 1.0e3, 1.0e5),
            }
        }
        F::QuarticAngles => IParams::QuarticAngle {
            theta: g.f32(60.0, 180.0),
            c: [
                g.f32(-50.0, 50.0),
                g.f32(-50.0, 50.0),
                g.f32(-50.0, 50.0),
                g.f32(-50.0, 50.0),
                g.f32(-50.0, 50.0),
            ],
        },
        F::ProperDihedrals | F::PeriodicImproperDihedrals => {
            let (p, c) = (g.f32(-180.0, 180.0), g.f32(-40.0, 40.0));
            IParams::ProperDihedral {
                phi_a: p,
                cp_a: c,
                mult: g.int(0, 6) as i32,
                phi_b: b(g, p, -180.0, 180.0),
                cp_b: b(g, c, -40.0, 40.0),
            }
        }
        F::RyckaertBellemansDihedrals | F::FourierDihedrals => {
            let mut a = [0.0f32; 6];
            let mut bb = [0.0f32; 6];
            for j in 0..6 {
                a[j] = g.f32(-30.0, 30.0);
                bb[j] = b(g, a[j], -30.0, 30.0);
            }
            IParams::RyckaertBellemans { rbc_a: a, rbc_b: bb }
        }
        F::Polarization => IParams::Polarize { alpha: g.f32(0.0005, 0.002) },
        F::AnharmonicPolarization => IParams::AnharmonicPolarize {
            alpha: g.f32(0.0005, 0.002),
            drcut: g.f32(0.05, 0.3),
            khyp: g.f32(1.0e4, 1.0e6),
        },
        F::WaterPolarization => IParams::WaterPolarize {
            al_x: g.f32(0.0005, 0.002),
            al_y: g.f32(0.0005, 0.002),
            al_z: g.f32(0.0005, 0.002),
            r_oh: g.f32(0.09, 0.11),
            r_hh: g.f32(0.14, 0.17),
            r_od: g.f32(0.01, 0.03),
        },
        F::TholePolarization => IParams::Thole {
            a: g.f32(1.0, 3.0),
            alpha1: g.f32(0.0005, 0.002),
            alpha2: g.f32(0.0005, 0.002),
        },
        F::AngleRestraints | F::AngleZAxisRestraints => {
            let (p, c) = (g.f32(0.0, 180.0), g.f32(1.0, 400.0));
            IParams::ProperDihedral {
                phi_a: p,
                cp_a: c,
                mult: g.int(1, 4) as i32,
                phi_b: b(g, p, 0.0, 180.0),
                cp_b: b(g, c, 1.0, 400.0),
            }
        }
        F::DihedralRestraints => {
            let (p, dp, k) = (g.f32(-180.0, 180.0), g.f32(0.0, 40.0), g.f32(10.0, 2000.0));
            IParams::DihedralRestraint {
                phi_a: p,
                dphi_a: dp,
                kfac_a: k,
                phi_b: b(g, p, -180.0, 180.0),
                dphi_b: b(g, dp, 0.0, 40.0),
                kfac_b: b(g, k, 10.0, 2000.0),
            }
        }
        other => panic!("no parameter generator for {other:?}"),
    }
}

/// A compact cluster of atoms somewhere around the box; with `image` some atoms are moved
/// by one box vector so that minimum-image shifts are not all central.
fn coordinates(g: &mut Gen, b: Option<(PbcType, &Matrix3)>) -> Vec<RVec> {
    let centre = g.point(-3.0, 3.0);
    let mut x: Vec<RVec> = (0..NATOMS)
        .map(|_| {
            let p = g.point(-0.16, 0.16);
            [centre[0] + p[0], centre[1] + p[1], centre[2] + p[2]]
        })
        .collect();
    if let Some((pbc_type, b)) = b {
        // Only along a periodic direction; with screw boundaries x also rotates.
        let v = match pbc_type {
            PbcType::XY => b[g.below(2) as usize],
            PbcType::Screw => b[1 + g.below(2) as usize],
            _ => b[g.below(3) as usize],
        };
        let sign = if g.chance(0.5) { 1.0 } else { -1.0 };
        for p in &mut x {
            if g.chance(0.4) {
                for d in 0..3 {
                    p[d] += sign * v[d];
                }
            }
        }
    }
    x
}

fn distinct(g: &mut Gen, n: usize) -> Vec<i32> {
    let mut v: Vec<i32> = Vec::with_capacity(n);
    while v.len() < n {
        let a = g.below(NATOMS as u64) as i32;
        if !v.contains(&a) {
            v.push(a);
        }
    }
    v
}

struct Case {
    ftype: F,
    iatoms: Vec<i32>,
    iparams: Vec<IParams>,
    x: Vec<RVec>,
    charge: Vec<f32>,
    f0: Vec<RVec>,
    pbc: Option<(PbcType, Matrix3)>,
    lambda: f32,
    dvdl0: f32,
    flavor: Flavor,
}

fn flavor_code(f: Flavor) -> i32 {
    match f {
        Flavor::Forces => 1,
        Flavor::ForcesAndVirialAndEnergy => 2,
        Flavor::ForcesAndEnergy => 3,
    }
}

/// Runs both sides and compares everything bit for bit. Returns the number of interactions.
fn compare(c: &Case, what: &str) -> usize {
    let cells: Vec<[u32; 12]> = c.iparams.iter().map(IParams::union_cells).collect();
    let reference = oracle::bonded(
        c.ftype.index() as i32,
        &c.iatoms,
        &cells,
        &c.x,
        &c.charge,
        &c.f0,
        c.pbc.as_ref().map(|(t, b)| (*t, b)),
        c.lambda,
        c.dvdl0,
        flavor_code(c.flavor),
    );

    let pbc = c.pbc.as_ref().map(|(t, b)| Pbc::new(*t, b).unwrap());
    let mut f = c.f0.clone();
    let mut fshift = vec![[0.0f32; 3]; NUM_SHIFT_VECTORS];
    let mut dvdl = c.dvdl0;
    let ours = calculate_simple_bond(
        c.ftype,
        &c.iatoms,
        &c.iparams,
        &c.x,
        &c.charge,
        &mut f,
        &mut fshift,
        pbc.as_ref(),
        c.lambda,
        &mut dvdl,
        c.flavor,
    );
    // The one input the reference exits on: both sides must refuse it.
    let (want, v) = match (reference, ours) {
        (Ok(want), Ok(v)) => (want, v),
        (
            Err(gmx_core::GmxError::SimulationInstability(_)),
            Err(gmx_core::GmxError::SimulationInstability(_)),
        ) => {
            return 0;
        }
        // A shift without a shift vector: undefined upstream (caught by the shim's guard
        // vectors), an error here.
        (Err(gmx_core::GmxError::InvalidInput(_)), Err(gmx_core::GmxError::InvalidInput(_))) => {
            return 0;
        }
        (r, o) => panic!("{what}: {:?}: reference {r:?}, ours {o:?}", c.ftype),
    };

    let case = format!(
        "{what}: {:?} {:?} pbc {:?} lambda {} n {}",
        c.ftype,
        c.flavor,
        c.pbc.as_ref().map(|p| p.0),
        c.lambda,
        c.iatoms.len()
    );
    cmp::assert_bits_eq(&[v], &[want.energy], &format!("energy, {case}"));
    cmp::assert_bits_eq(&[dvdl], &[want.dvdl], &format!("dvdl, {case}"));
    cmp::assert_bits_eq(&cmp::flat(&f), &cmp::flat(&want.f), &format!("forces, {case}"));
    cmp::assert_bits_eq(
        &cmp::flat(&fshift),
        &cmp::flat(&want.fshift),
        &format!("shift forces, {case}"),
    );
    c.iatoms.len() / (c.ftype.num_atoms() + 1)
}

fn pbc_cases() -> Vec<Option<(PbcType, Matrix3)>> {
    let mut v = vec![None];
    for b in boxes::supported() {
        v.push(Some((PbcType::Xyz, b.matrix)));
    }
    v.push(Some((PbcType::XY, boxes::rectangular(3.0, 4.0, 5.0))));
    v.push(Some((PbcType::Screw, boxes::rectangular(3.0, 4.0, 5.0))));
    v.push(Some((PbcType::No, boxes::rectangular(3.0, 4.0, 5.0))));
    v
}

fn implemented() -> Vec<F> {
    ALL_INTERACTION_FUNCTIONS.into_iter().filter(|&f| is_implemented(f)).collect()
}

fn random_case(g: &mut Gen, ftype: F, pbc: Option<(PbcType, Matrix3)>, flavor: Flavor) -> Case {
    let perturbed = g.chance(0.6);
    let ntypes = 5;
    let iparams: Vec<IParams> = (0..ntypes).map(|_| params(g, ftype, perturbed)).collect();
    let periodic = pbc.as_ref().filter(|p| p.0 != PbcType::No).map(|p| (p.0, &p.1));
    let x = coordinates(g, periodic);
    let nral = ftype.num_atoms();
    let mut iatoms = Vec::new();
    for _ in 0..g.int(1, 40) {
        let atoms = distinct(g, nral);
        // Proper dihedrals: several terms on the same atoms are summed before the forces.
        let repeat = if matches!(ftype, F::ProperDihedrals | F::PeriodicImproperDihedrals)
            && g.chance(0.4)
        {
            g.int(2, 4)
        } else {
            1
        };
        for _ in 0..repeat {
            // Water polarization takes its constants from the first type and exits on another.
            iatoms.push(if ftype == F::WaterPolarization { 0 } else { g.below(ntypes) as i32 });
            iatoms.extend_from_slice(&atoms);
        }
    }
    let f0 = if g.chance(0.5) {
        (0..NATOMS).map(|_| g.point(-500.0, 500.0)).collect()
    } else {
        vec![[0.0; 3]; NATOMS]
    };
    let lambda = if perturbed {
        g.pick(&[0.0, 0.25, 0.5, 1.0, 0.123_456_7])
    } else {
        g.pick(&[0.0, 0.3, 1.0])
    };
    let charge = (0..NATOMS).map(|_| g.f32(-2.0, 2.0)).collect();
    Case {
        ftype,
        iatoms,
        iparams,
        x,
        charge,
        f0,
        pbc,
        lambda,
        dvdl0: g.pick(&[0.0, -7.25, 1234.5]),
        flavor,
    }
}

#[test]
fn every_kernel_equals_the_reference_bit_for_bit() {
    let mut g = Gen::new(0x626f_6e64_6564);
    let flavors = [Flavor::Forces, Flavor::ForcesAndVirialAndEnergy, Flavor::ForcesAndEnergy];
    let mut interactions = 0usize;
    let mut cases = 0usize;
    let kinds = implemented();
    assert_eq!(kinds.len(), 29, "function types with a kernel");
    for &ftype in &kinds {
        for pbc in pbc_cases() {
            for flavor in flavors {
                for _ in 0..6 {
                    let c = random_case(&mut g, ftype, pbc, flavor);
                    interactions += compare(&c, "random");
                    cases += 1;
                }
            }
        }
    }
    println!(
        "bonded: {} function types, {cases} lists, {interactions} interactions: energy, dV/dlambda, forces and shift forces identical",
        kinds.len()
    );
}

/// Geometries where the kernels branch: coincident atoms, collinear angles, planar and
/// degenerate dihedrals.
#[test]
fn degenerate_geometries_equal_the_reference() {
    let mut g = Gen::new(0x0064_6567_656e);
    let mut n = 0;
    for ftype in implemented() {
        // Morse bonds and the cross terms divide by the distance without a guard: both
        // sides give NaN there; the comparison of NaN payloads is not meaningful.
        let allows_zero_distance = !matches!(
            ftype,
            F::MorsePotential
                | F::CrossBondBonds
                | F::CrossBondAngles
                | F::Gromos96Angles
                | F::RestraintBonds
                | F::WaterPolarization
                | F::TholePolarization
                | F::RestrictedBendingPotential
                | F::RestrictedTorsionPotential
                | F::CombinedBendingTorsionPotential
        );
        for pbc in [None, Some((PbcType::Xyz, boxes::rectangular(3.0, 4.0, 5.0)))] {
            for flavor in [Flavor::ForcesAndVirialAndEnergy, Flavor::Forces] {
                for kind in 0..4 {
                    let mut c = random_case(&mut g, ftype, pbc, flavor);
                    let nral = ftype.num_atoms();
                    let stride = nral + 1;
                    // Reshape the atoms of every interaction in turn; later ones win.
                    for e in c.iatoms.clone().chunks_exact(stride) {
                        let a: Vec<usize> = e[1..].iter().map(|&i| i as usize).collect();
                        match (kind, nral) {
                            (0, _) if allows_zero_distance => c.x[a[1]] = c.x[a[0]],
                            (1, 3) => {
                                // i, j, k on a line: cos = -1
                                let (i, j) = (c.x[a[0]], c.x[a[1]]);
                                c.x[a[2]] =
                                    [2.0 * j[0] - i[0], 2.0 * j[1] - i[1], 2.0 * j[2] - i[2]];
                            }
                            (2, 3) => {
                                // k on top of i: cos = 1
                                c.x[a[2]] = c.x[a[0]];
                            }
                            (1, 4) => {
                                // i, j, k on a line: m = 0
                                let (i, j) = (c.x[a[0]], c.x[a[1]]);
                                c.x[a[2]] =
                                    [2.0 * j[0] - i[0], 2.0 * j[1] - i[1], 2.0 * j[2] - i[2]];
                            }
                            (2, 4) => {
                                // planar cis/trans: all four in the plane z = const
                                let z = c.x[a[0]][2];
                                for &q in &a {
                                    c.x[q][2] = z;
                                }
                            }
                            (3, 4) => c.x[a[3]] = c.x[a[1]],
                            _ => {}
                        }
                    }
                    if !allows_zero_distance && (kind == 2 || kind == 0) {
                        continue;
                    }
                    compare(&c, &format!("degenerate kind {kind}"));
                    n += 1;
                }
            }
        }
    }
    println!("bonded: {n} lists with degenerate geometry identical");
}

/// Distances that sit exactly on a branch: a Morse bond at its reference length (the
/// kernel then treats it as constrained) and a restraint bond exactly on each bound.
#[test]
fn exact_branch_points_equal_the_reference() {
    // 0.125 and its square are exact in single precision, and so is the square root.
    let x = vec![[0.0, 0.0, 0.0], [0.125, 0.0, 0.0], [0.5, 0.5, 0.5]];
    let base = |ftype: F, p: IParams, lambda: f32| Case {
        ftype,
        iatoms: vec![0, 0, 1, 0, 1, 2, 0, 0, 1],
        iparams: vec![p],
        x: x.clone(),
        charge: vec![0.0; 3],
        f0: vec![[1.0, -2.0, 3.0]; 3],
        pbc: None,
        lambda,
        dvdl0: 0.5,
        flavor: Flavor::ForcesAndVirialAndEnergy,
    };
    let morse = IParams::Morse {
        b0_a: 0.125,
        cb_a: 300.0,
        beta_a: 12.0,
        b0_b: 0.125,
        cb_b: 410.0,
        beta_b: 9.0,
    };
    for lambda in [0.0, 1.0] {
        compare(&base(F::MorsePotential, morse, lambda), "Morse bond at its reference length");
    }
    for (low, up1, up2) in [(0.125, 0.25, 0.5), (0.0625, 0.125, 0.5), (0.03125, 0.0625, 0.125)] {
        let p = IParams::Restraint {
            low_a: low,
            up1_a: up1,
            up2_a: up2,
            k_a: 900.0,
            low_b: low,
            up1_b: up1,
            up2_b: up2,
            k_b: 1300.0,
        };
        compare(&base(F::RestraintBonds, p, 0.0), "restraint bond on a bound");
    }
}

/// FENE bonds at and beyond their maximum length: both sides refuse the same lists, and
/// coincident atoms are skipped before the length test.
#[test]
fn fene_refusals_agree_with_the_reference() {
    let mut g = Gen::new(0x0066_656e_6521);
    let (mut refused, mut accepted) = (0, 0);
    for pbc in [None, Some((PbcType::Xyz, boxes::rectangular(3.0, 4.0, 5.0)))] {
        for flavor in [Flavor::ForcesAndVirialAndEnergy, Flavor::Forces] {
            for _ in 0..60 {
                let mut c = random_case(&mut g, F::FeneBonds, pbc, flavor);
                for p in &mut c.iparams {
                    *p = IParams::Fene { bm: g.f32(0.05, 0.5), kb: g.f32(100.0, 5000.0) };
                }
                c.iatoms.truncate(3 * g.int(1, 3) as usize);
                if compare(&c, "fene") == 0 {
                    refused += 1;
                } else {
                    accepted += 1;
                }
            }
        }
    }
    assert!(refused > 20 && accepted > 20, "refused {refused}, accepted {accepted}");

    // Exactly at the maximum (dr2 == bm2, refused) and coincident atoms with bm = 0
    // (skipped, not refused).
    let mut c = random_case(&mut g, F::FeneBonds, None, Flavor::ForcesAndVirialAndEnergy);
    c.iatoms = vec![0, 0, 1];
    c.x[0] = [0.0, 0.0, 0.0];
    c.x[1] = [0.5, 0.0, 0.0];
    c.iparams[0] = IParams::Fene { bm: 0.5, kb: 300.0 };
    assert_eq!(compare(&c, "fene at bm"), 0, "a bond of exactly bm is refused");
    c.x[1] = [0.499_999_97, 0.0, 0.0];
    assert_eq!(compare(&c, "fene just inside bm"), 1);
    c.x[1] = c.x[0];
    c.iparams[0] = IParams::Fene { bm: 0.0, kb: 300.0 };
    assert_eq!(compare(&c, "fene coincident"), 1);
    println!("fene: {refused} lists refused by both, {accepted} accepted and identical");
}

/// In a triclinic box atoms several images apart get a shift that has no shift vector.
/// With the virial flavour upstream writes outside `fshift`; here it is an error. The
/// other flavours do not use the shift and must agree.
#[test]
fn a_shift_without_a_shift_vector_is_refused() {
    let mut g = Gen::new(0x0073_6869_6674);
    let b: Matrix3 = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [1.4, 0.0, 3.0]];
    for flavor in [Flavor::ForcesAndVirialAndEnergy, Flavor::Forces, Flavor::ForcesAndEnergy] {
        let mut c = random_case(&mut g, F::Bonds, Some((PbcType::Xyz, b)), flavor);
        c.iatoms = vec![0, 0, 1];
        c.x[0] = [0.0, 0.0, 0.0];
        c.x[1] = [0.0, 0.0, 7.0];
        let n = compare(&c, "far apart");
        assert_eq!(n, usize::from(flavor != Flavor::ForcesAndVirialAndEnergy), "{flavor:?}");
    }
}

/// Inputs the random generator does not produce: the same atom several times in one
/// interaction, lambda outside [0, 1], empty lists.
#[test]
fn unusual_lists_equal_the_reference() {
    let mut g = Gen::new(0x756e_7573_7561);
    let mut n = 0;
    for ftype in implemented() {
        // Kernels without a guard for coincident atoms give NaN on both sides.
        let nan_on_repeat = matches!(
            ftype,
            F::MorsePotential
                | F::CrossBondBonds
                | F::CrossBondAngles
                | F::Gromos96Angles
                | F::RestraintBonds
                | F::WaterPolarization
                | F::TholePolarization
                | F::RestrictedBendingPotential
                | F::RestrictedTorsionPotential
                | F::CombinedBendingTorsionPotential
        );
        for pbc in [None, Some((PbcType::Xyz, boxes::rectangular(3.0, 4.0, 5.0)))] {
            for flavor in [Flavor::ForcesAndVirialAndEnergy, Flavor::Forces] {
                let stride = ftype.num_atoms() + 1;
                // lambda outside [0, 1]
                for lambda in [-0.5, 1.75] {
                    let mut c = random_case(&mut g, ftype, pbc, flavor);
                    c.lambda = lambda;
                    n += compare(&c, "lambda outside");
                }
                // empty list
                let mut c = random_case(&mut g, ftype, pbc, flavor);
                c.iatoms.clear();
                assert_eq!(compare(&c, "empty"), 0);
                // repeated atoms: the last atom is also the first one
                if !nan_on_repeat && stride > 3 {
                    let mut c = random_case(&mut g, ftype, pbc, flavor);
                    for e in c.iatoms.chunks_exact_mut(stride) {
                        e[stride - 1] = e[1];
                    }
                    n += compare(&c, "repeated atom");
                }
            }
        }
    }
    println!("unusual lists: {n} interactions identical");
}
