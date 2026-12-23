// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties of the listed pairs, CMAP, the tabulated interactions, the position
//! restraints and the driver that hold without the reference implementation.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_bonded::listed::{ListedOutput, ListedPerturbation, ListedSetup, coupling};
use gmx_bonded::pairs::{
    PairOutput, PairSettings, PairTable, SoftCoreParameters, SoftcoreType, pairs_general,
};
use gmx_bonded::posres::{RefCoordScaling, RestraintFrame};
use gmx_bonded::{BondedTable, BondedTables, Flavor, calculate_cmap, calculate_tabulated};
use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::{GmxError, RVec};
use gmx_testkit::Gen;
use gmx_topology::{
    CmapGrid, FfParams, IParams, InteractionFunction as F, LocalTopology,
    localtop::PerturbedSorting,
};

const N: usize = 5;
const FULL: Flavor = Flavor::ForcesAndVirialAndEnergy;

/// A five-atom molecule with one interaction of every kind tested here.
struct Molecule {
    ffparams: FfParams,
    top: LocalTopology,
    tables: BondedTables,
    table: PairTable,
    soft_core: SoftCoreParameters,
    perturbed: bool,
}

/// A table of `k * (1 - cos(r / l))`-like values with its exact derivative.
fn smooth_table(n: usize, scale: f32) -> BondedTable {
    let h = 1.0 / f64::from(scale);
    let v = |x: f64| 1.5 * (0.7 * x).sin() + 0.2 * x;
    let d = |x: f64| 1.05 * (0.7 * x).cos() + 0.2;
    let mut data = Vec::new();
    for i in 0..=n {
        let (x0, x1) = (i as f64 * h, (i + 1) as f64 * h);
        let (y, f) = (v(x0), d(x0) * h);
        // Cubic Hermite interpolation: y, f, g, h of the point.
        let g = 3.0 * (v(x1) - y) - 2.0 * f - d(x1) * h;
        let hh = -2.0 * (v(x1) - y) + f + d(x1) * h;
        data.extend([y as f32, f as f32, g as f32, hh as f32]);
    }
    BondedTable { n, scale, data }
}

/// A periodic map with consistent derivatives in the units of the kernel (degrees of
/// grid spacing), so that the bicubic interpolation is smooth.
fn smooth_grid(n: usize) -> CmapGrid {
    let step = core::f64::consts::TAU / n as f64;
    let deg = core::f64::consts::PI / 180.0;
    let points = (0..n * n)
        .map(|k| {
            let (a, b) = ((k / n) as f64 * step, (k % n) as f64 * step);
            [
                (3.0 * a.sin() * b.cos()) as f32,
                (3.0 * a.cos() * b.cos() * deg) as f32,
                (-3.0 * a.sin() * b.sin() * deg) as f32,
                (-3.0 * a.cos() * b.sin() * deg * deg) as f32,
            ]
        })
        .collect();
    CmapGrid { extent: n, points }
}

fn molecule(softcore_type: SoftcoreType, perturbed: bool) -> Molecule {
    let entries = [
        (
            F::LennardJones14,
            vec![0, 4],
            IParams::Lj14 { c6_a: 2.0e-3, c12_a: 2.0e-6, c6_b: 1.0e-3, c12_b: 3.0e-6 },
        ),
        (
            F::LennardJonesCoulomb14Q,
            vec![1, 4],
            IParams::LjCoulomb14 { fqq: 0.5, qi: 0.4, qj: -0.3, c6: 1.0e-3, c12: 1.0e-6 },
        ),
        (F::TabulatedBonds, vec![0, 1], IParams::Tabulated { table: 0, k_a: 80.0, k_b: 120.0 }),
        (F::TabulatedAngles, vec![0, 1, 2], IParams::Tabulated { table: 0, k_a: 9.0, k_b: 5.0 }),
        (
            F::TabulatedDihedrals,
            vec![0, 1, 2, 3],
            IParams::Tabulated { table: 1, k_a: 4.0, k_b: 7.0 },
        ),
        (
            F::DihedralEnergyCorrectionMap,
            vec![0, 1, 2, 3, 4],
            IParams::Cmap { cmap_a: 0, cmap_b: 0 },
        ),
        (
            F::RestrictedBendingPotential,
            vec![1, 2, 3],
            IParams::Harmonic { r_a: 100.0, kr_a: 25.0, r_b: 100.0, kr_b: 25.0 },
        ),
        (
            F::RestrictedTorsionPotential,
            vec![1, 2, 3, 4],
            IParams::ProperDihedral { phi_a: 30.0, cp_a: 6.0, mult: 1, phi_b: 30.0, cp_b: 6.0 },
        ),
        (F::CombinedBendingTorsionPotential, vec![0, 1, 2, 3], {
            let c = [1.0, -0.6, 0.4, 0.0, 0.0, 0.0];
            IParams::CombinedBendingTorsion { cbtc_a: c, cbtc_b: c }
        }),
    ];
    let mut ffparams = FfParams { fudge_qq: 0.5, ..Default::default() };
    ffparams.cmap_grids = vec![smooth_grid(24)];
    let mut top = LocalTopology::default();
    for (ftype, atoms, ip) in entries {
        top.il[ftype].push(ffparams.iparams.len() as i32, &atoms);
        ffparams.functype.push(ftype);
        ffparams.iparams.push(ip);
    }
    if perturbed {
        top.perturbed = Some(PerturbedSorting { num_nonperturbed: [0; 95], any: true });
    }
    // The dihedral table must be periodic: a cosine over [-pi, pi], stored from -180.
    let dihedral = {
        let (n, scale) = (400usize, 400.0 / core::f32::consts::TAU);
        let h = f64::from(1.0 / scale);
        let v = |i: usize| (i as f64 * h).cos();
        let d = |i: usize| -(i as f64 * h).sin() * h;
        let data = (0..=n)
            .flat_map(|i| {
                let g = 3.0 * (v(i + 1) - v(i)) - 2.0 * d(i) - d(i + 1);
                let q = -2.0 * (v(i + 1) - v(i)) + d(i) + d(i + 1);
                [v(i) as f32, d(i) as f32, g as f32, q as f32]
            })
            .collect();
        BondedTable { n, scale, data }
    };
    let smooth = smooth_table(700, 200.0);
    Molecule {
        ffparams,
        top,
        tables: BondedTables {
            bond: vec![smooth.clone()],
            angle: vec![smooth.clone()],
            dihedral: vec![smooth, dihedral],
        },
        table: PairTable::plain(2.0, 12.0).unwrap(),
        soft_core: SoftCoreParameters {
            alpha_vdw: 0.5,
            alpha_coulomb: 0.5,
            lambda_power: 1,
            sigma6_with_invalid_sigma: 0.3f32.powi(6),
            sigma6_minimum: 0.3f32.powi(6),
            softcore_type,
            gapsys_scale_linpoint_vdw: 0.85,
            gapsys_scale_linpoint_coul: 0.3,
            gapsys_sigma6_vdw: 0.3f32.powi(6),
        },
        perturbed,
    }
}

impl Molecule {
    fn run(&self, x: &[RVec], pbc: Option<&Pbc>, lambda: f32) -> ListedOutput {
        let setup = ListedSetup {
            ffparams: &self.ffparams,
            top: &self.top,
            charge: &[0.4, -0.2, 0.1, -0.3, 0.5],
            energy_group: &[0; N],
            num_energy_groups: 1,
            pair_table: Some(&self.table),
            tables: &self.tables,
            epsfac: 138.935_46,
            perturbation: self.perturbed.then_some(ListedPerturbation {
                charge_b: &[0.0, 0.1, 0.1, 0.0, -0.2],
                atom_is_perturbed: &[true; N],
                soft_core: &self.soft_core,
                coulomb_cutoff: 1.0,
            }),
            distance_restraints: None,
            orientation_restraints: None,
            elsewhere: &[],
        };
        let mut out = ListedOutput::new(N, 1);
        setup.calculate(x, pbc, None, &[lambda; coupling::COUNT], FULL, &mut out).unwrap();
        out
    }
}

fn energy(o: &ListedOutput) -> f64 {
    let groups = o.coulomb_14[0] + o.vdw_14[0] + o.coulomb_nb[0] + o.vdw_nb[0];
    o.term.iter().map(|&v| f64::from(v)).sum::<f64>() + f64::from(groups)
}

/// A bent chain, every atom moved a little, away from all special angles.
fn chain(g: &mut Gen) -> Vec<RVec> {
    [[0.0, 0.0, 0.0], [0.15, 0.02, 0.0], [0.2, 0.16, 0.03], [0.34, 0.18, 0.12], [0.37, 0.31, 0.2]]
        .iter()
        .map(|p: &RVec| p.map(|v| v + g.f32(-0.012, 0.012)))
        .collect()
}

fn cases() -> impl Iterator<Item = (SoftcoreType, bool)> {
    [(SoftcoreType::Beutler, false), (SoftcoreType::Beutler, true), (SoftcoreType::Gapsys, true)]
        .into_iter()
}

#[test]
fn forces_are_the_gradient_of_the_energy_and_sum_to_zero() {
    let mut g = Gen::new(0x6772_6164);
    for (sc, perturbed) in cases() {
        let m = molecule(sc, perturbed);
        for _ in 0..40 {
            let x = chain(&mut g);
            let lambda = if perturbed { g.f32(0.1, 0.9) } else { 0.0 };
            let o = m.run(&x, None, lambda);
            let scale = o.f.iter().flatten().fold(1.0f32, |a, b| a.max(b.abs()));
            for d in 0..3 {
                let sum: f32 = o.f.iter().map(|f| f[d]).sum();
                assert!(sum.abs() < 2e-5 * scale, "sum {sum} of forces up to {scale}");
                let sum: f32 = o.fshift.iter().map(|f| f[d]).sum();
                assert!(sum.abs() < 2e-5 * scale, "shift forces sum to {sum}");
            }
            for a in 0..N {
                for d in 0..3 {
                    let h = 1.0e-3f32;
                    let e = |s: f32| {
                        let mut y = x.clone();
                        y[a][d] += s;
                        energy(&m.run(&y, None, lambda))
                    };
                    let fd = -(e(h) - e(-h)) / f64::from(2.0 * h);
                    let f = f64::from(o.f[a][d]);
                    assert!(
                        (fd - f).abs() < 0.02 * f64::from(scale),
                        "{sc:?} {perturbed} atom {a} dim {d}: {f} vs {fd} (max {scale})"
                    );
                }
            }
        }
    }
}

#[test]
fn dvdl_is_the_derivative_with_respect_to_lambda() {
    let mut g = Gen::new(0x6476_646c);
    for (sc, _) in cases().filter(|c| c.1) {
        let m = molecule(sc, true);
        for _ in 0..60 {
            let x = chain(&mut g);
            let l = g.f32(0.1, 0.9);
            let h = 5.0e-3;
            let fd = (energy(&m.run(&x, None, l + h)) - energy(&m.run(&x, None, l - h)))
                / f64::from(2.0 * h);
            let dvdl: f64 = m.run(&x, None, l).dvdl.iter().map(|&v| f64::from(v)).sum();
            assert!((fd - dvdl).abs() < 5e-3 * dvdl.abs().max(20.0), "{sc:?}: {dvdl} vs {fd}");
        }
    }
}

#[test]
fn a_broken_molecule_gives_the_same_energy_and_forces() {
    let mut g = Gen::new(0x6272_6f6b);
    let box_ = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
    let pbc = Pbc::new(PbcType::Xyz, &box_).unwrap();
    for (sc, perturbed) in cases() {
        let m = molecule(sc, perturbed);
        for _ in 0..30 {
            let x = chain(&mut g);
            let whole = m.run(&x, Some(&pbc), 0.4);
            let mut y = x.clone();
            let (a, d) = (g.below(N as u64) as usize, g.below(3) as usize);
            y[a][d] += 2.0;
            let broken = m.run(&y, Some(&pbc), 0.4);
            assert!((energy(&whole) - energy(&broken)).abs() < 1e-2);
            for (p, q) in whole.f.iter().flatten().zip(broken.f.iter().flatten()) {
                assert!((p - q).abs() < 0.5, "{p} vs {q}");
            }
        }
    }
}

#[test]
fn only_perturbed_interactions_enter_the_foreign_energies() {
    let mut m = molecule(SoftcoreType::Beutler, true);
    let x = chain(&mut Gen::new(3));
    let all = m.run(&x, None, 0.4);
    // Mark everything but the 1-4 pair as unperturbed.
    let mut num = [0usize; 95];
    for (f, l) in m.top.il.iter() {
        num[f.index()] = if f == F::LennardJones14 { 0 } else { l.len() };
    }
    m.top.perturbed = Some(PerturbedSorting { num_nonperturbed: num, any: true });
    let setup = ListedSetup {
        ffparams: &m.ffparams,
        top: &m.top,
        charge: &[0.4, -0.2, 0.1, -0.3, 0.5],
        energy_group: &[0; N],
        num_energy_groups: 1,
        pair_table: Some(&m.table),
        tables: &m.tables,
        epsfac: 138.935_46,
        perturbation: Some(ListedPerturbation {
            charge_b: &[0.0, 0.1, 0.1, 0.0, -0.2],
            atom_is_perturbed: &[true; N],
            soft_core: &m.soft_core,
            coulomb_cutoff: 1.0,
        }),
        distance_restraints: None,
        orientation_restraints: None,
        elsewhere: &[],
    };
    let mut out = ListedOutput::new(N, 1);
    setup.calculate_perturbed(&x, None, &[0.4; coupling::COUNT], &mut out).unwrap();
    assert!(out.term.iter().all(|&v| v == 0.0));
    assert!(out.vdw_14[0] != 0.0 && out.vdw_14[0] != all.vdw_14[0]);
    // Missing inputs are errors.
    let mut bare = setup;
    bare.pair_table = None;
    let r = bare.calculate(&x, None, None, &[0.0; 7], FULL, &mut out);
    assert!(matches!(r, Err(GmxError::InvalidInput(_))));
    let mut top = LocalTopology::default();
    let mut ffparams = FfParams::default();
    ffparams.iparams.push(IParams::None);
    top.il[F::PositionRestraints].push(0, &[1]);
    let r = ListedSetup { top: &top, ..setup }.calculate(&x, None, None, &[0.0; 7], FULL, &mut out);
    assert!(matches!(r, Err(GmxError::InvalidInput(_))));
    let mut top = LocalTopology::default();
    top.il[F::OrientationRestraints].push(0, &[1, 2]);
    let r = ListedSetup { top: &top, ..setup }.calculate(&x, None, None, &[0.0; 7], FULL, &mut out);
    assert!(matches!(r, Err(GmxError::InvalidInput(_))), "{r:?}");
    let r = ListedSetup { top: &top, ..setup }.calculate_perturbed(&x, None, &[0.0; 7], &mut out);
    assert!(matches!(r, Err(GmxError::InvalidInput(_))));
}

#[test]
fn a_scaled_reference_moves_with_the_box() {
    let ip = [IParams::PositionRestraint {
        pos0_a: [0.5, 0.25, 0.5],
        fc_a: [100.0; 3],
        pos0_b: [0.5, 0.25, 0.5],
        fc_b: [100.0; 3],
    }];
    let mut top = LocalTopology { iparams_posres: ip.to_vec(), ..Default::default() };
    top.il[F::PositionRestraints].push(0, &[0]);
    let setup = ListedSetup {
        ffparams: &FfParams::default(),
        top: &top,
        charge: &[0.0],
        energy_group: &[0],
        num_energy_groups: 1,
        pair_table: None,
        tables: &BondedTables::default(),
        epsfac: 1.0,
        perturbation: None,
        distance_restraints: None,
        orientation_restraints: None,
        elsewhere: &[],
    };
    let mut out = ListedOutput::new(1, 1);
    for size in [2.0f32, 3.0, 4.0] {
        let box_ = [[size, 0.0, 0.0], [0.0, size, 0.0], [0.0, 0.0, size]];
        let pbc = Pbc::new(PbcType::Xyz, &box_).unwrap();
        let frame = RestraintFrame {
            pbc: &pbc,
            pbc_type: PbcType::Xyz,
            box_: &box_,
            scaling: RefCoordScaling::All,
            com_a: &[],
            com_b: &[],
            com_group: &[],
        };
        let x = [[0.5 * size + 0.1, 0.25 * size, 0.5 * size]];
        for flavor in [FULL, Flavor::ForcesAndEnergy] {
            setup.calculate(&x, None, Some(&frame), &[0.0; 7], flavor, &mut out).unwrap();
            let v = out.term[F::PositionRestraints.index()];
            assert!((v - 0.5).abs() < 1e-4, "{v}");
            let (used, unused) = if flavor == FULL {
                (&out.f_restraints, &out.f)
            } else {
                (&out.f, &out.f_restraints)
            };
            assert!((used[0][0] + 10.0).abs() < 1e-3 && unused[0] == [0.0; 3]);
        }
    }
}

/// The dV/dλ of a restraint goes to the restraint component, that of a bond to the bonded
/// one.
#[test]
fn dvdl_goes_to_the_component_of_the_interaction() {
    let mut m = molecule(SoftcoreType::Beutler, false);
    m.top.il = Default::default();
    let (bond, restraint) = (m.ffparams.iparams.len() as i32, m.ffparams.iparams.len() as i32 + 1);
    m.ffparams.functype.extend([F::Bonds, F::RestraintBonds]);
    m.ffparams.iparams.extend([
        IParams::Harmonic { r_a: 0.1, kr_a: 10.0, r_b: 0.2, kr_b: 900.0 },
        IParams::Restraint {
            low_a: 0.0,
            up1_a: 0.05,
            up2_a: 0.5,
            k_a: 10.0,
            low_b: 0.0,
            up1_b: 0.06,
            up2_b: 0.5,
            k_b: 700.0,
        },
    ]);
    let x = chain(&mut Gen::new(5));
    m.top.il[F::Bonds].push(bond, &[0, 1]);
    let bonded = m.run(&x, None, 0.3).dvdl;
    m.top.il[F::Bonds].iatoms.clear();
    m.top.il[F::RestraintBonds].push(restraint, &[0, 1]);
    let restrained = m.run(&x, None, 0.3).dvdl;
    for c in 0..coupling::COUNT {
        assert_eq!(bonded[c] != 0.0, c == coupling::BONDED, "bond, component {c}");
        assert_eq!(restrained[c] != 0.0, c == coupling::RESTRAINT, "restraint, component {c}");
    }
}

fn run_cmap(x: &[RVec], n: usize) -> gmx_core::GmxResult<(f32, Vec<RVec>)> {
    let mut f = vec![[0.0; 3]; N];
    calculate_cmap(
        &[0, 0, 1, 2, 3, 4],
        &[IParams::Cmap { cmap_a: 0, cmap_b: 0 }],
        &[smooth_grid(n)],
        x,
        &mut f,
        &mut [],
        None,
        0.0,
        &mut 0.0,
        Flavor::ForcesAndEnergy,
    )
    .map(|e| (e, f))
}

/// Trans chains twisted by a tiny angle either way: the energy must not jump where the
/// torsion wraps, also for the extents at which the grid index can reach the extent (F-34).
#[test]
fn cmap_is_continuous_where_the_torsion_wraps() {
    let mut g = Gen::new(17);
    for n in [9, 24, 36] {
        let flat: [RVec; N] =
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.2, 0.1, 0.0], [0.2, 0.2, 0.0]];
        let reference = run_cmap(&flat, n).unwrap().0;
        for _ in 0..4000 {
            let eps = 10.0_f32.powf(g.f32(-9.0, -6.0));
            let x = flat.map(|p| p.map(|c| c + eps * g.f32(-1.0, 1.0)));
            let e = run_cmap(&x, n).unwrap().0;
            assert!((e - reference).abs() < 2e-3, "extent {n}: {e} and {reference}");
        }
    }
}

#[test]
fn undefined_geometries_and_tables() {
    // Three atoms on a line have no torsion angle.
    let line = [0.0, 0.1, 0.2, 0.3, 0.4].map(|v| [v, 0.0, 0.0]);
    assert!(matches!(run_cmap(&line, 24), Err(GmxError::InvalidInput(_))));
    let grid = CmapGrid { extent: usize::MAX / 2 + 2, points: vec![] };
    let r = calculate_cmap(
        &[0, 0, 1, 2, 3, 4],
        &[IParams::Cmap { cmap_a: 0, cmap_b: 0 }],
        &[grid],
        &line,
        &mut [[0.0; 3]; N],
        &mut [],
        None,
        0.0,
        &mut 0.0,
        Flavor::Forces,
    );
    assert!(matches!(r, Err(GmxError::InvalidInput(_))));

    // Tabulated: coincident atoms of a bond are skipped, beyond the table is an error.
    let run = |r: f32, n: usize| {
        let mut table = smooth_table(100, 100.0);
        table.n = n;
        let tables = BondedTables { bond: vec![table], ..Default::default() };
        let (mut f, mut dvdl) = ([[0.0; 3]; 2], 0.0);
        calculate_tabulated(
            F::TabulatedBonds,
            &[0, 0, 1],
            &[IParams::Tabulated { table: 0, k_a: 1.0, k_b: 3.0 }],
            &tables,
            &[[0.1; 3], [0.1 + r, 0.1, 0.1]],
            &mut f,
            &mut [],
            None,
            0.5,
            &mut dvdl,
            Flavor::ForcesAndEnergy,
        )
        .map(|e| (e, dvdl, f))
    };
    assert_eq!(run(0.0, 100).unwrap(), (0.0, 0.0, [[0.0; 3]; 2]));
    assert!(run(0.5, 100).is_ok());
    assert!(matches!(run(1.01, 100), Err(GmxError::Range(_))));
    assert!(matches!(run(0.5, usize::MAX), Err(GmxError::InvalidInput(_))));

    // Pairs: atoms at the same point are refused when the table is needed.
    let m = molecule(SoftcoreType::Beutler, false);
    let mut x = chain(&mut Gen::new(3));
    x[4] = x[0];
    let setup = PairSettings {
        table: &m.table,
        epsfac: 138.0,
        fudge_qq: 0.5,
        charge: &[0.1; N],
        energy_group: &[0; N],
        num_energy_groups: 1,
        perturbation: None,
    };
    let r = pairs_general(
        F::LennardJones14,
        &[0, 0, 4],
        &m.ffparams.iparams[..1],
        &x,
        &mut [[0.0; 3]; N],
        &mut [],
        None,
        &setup,
        &mut PairOutput::new(1),
        Flavor::ForcesAndEnergy,
    );
    assert!(matches!(r, Err(GmxError::Range(_))), "{r:?}");
    assert!(PairTable::plain(1.0, f64::NAN).is_err() && PairTable::plain(1.0, 400.0).is_err());

    // A sorting made for other lists.
    let mut m = molecule(SoftcoreType::Beutler, true);
    m.top.perturbed = Some(PerturbedSorting { num_nonperturbed: [999; 95], any: true });
    let setup = ListedSetup {
        ffparams: &m.ffparams,
        top: &m.top,
        charge: &[0.0; N],
        energy_group: &[0; N],
        num_energy_groups: 1,
        pair_table: Some(&m.table),
        tables: &m.tables,
        epsfac: 1.0,
        perturbation: None,
        distance_restraints: None,
        orientation_restraints: None,
        elsewhere: &[],
    };
    let mut out = ListedOutput::new(N, 1);
    let r = setup.calculate_perturbed(&chain(&mut Gen::new(3)), None, &[0.0; 7], &mut out);
    assert!(matches!(r, Err(GmxError::InvalidInput(_))));
}
