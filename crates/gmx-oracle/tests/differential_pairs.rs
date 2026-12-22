// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of the listed pairs (`do_pairs`), the pair table, CMAP and the
//! tabulated bonded interactions against the pinned GROMACS.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_bonded::pairs::{
    PAIR_TABLE_STRIDE, PairOutput, PairPerturbation, PairSettings, PairTable, SoftCoreParameters,
    SoftcoreType, calculate_pairs,
};
use gmx_bonded::{BondedTable, BondedTables, Flavor, calculate_cmap, calculate_tabulated};
use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc, PbcType};
use gmx_core::{Matrix3, RVec};
use gmx_oracle::engine::{self, PairsIn, Tables};
use gmx_testkit::{Gen, boxes, cmp};
use gmx_topology::{CmapGrid, IParams, InteractionFunction as F};

const NATOMS: usize = 24;

type Periodic = Option<(PbcType, Matrix3)>;

fn pbc_cases() -> Vec<Periodic> {
    let mut v = vec![None];
    v.extend(boxes::supported().iter().map(|b| Some((PbcType::Xyz, b.matrix))));
    v.push(Some((PbcType::XY, boxes::rectangular(3.0, 4.0, 5.0))));
    v.push(Some((PbcType::Screw, boxes::rectangular(3.0, 4.0, 5.0))));
    v
}

/// Atoms at least `min` apart in a cluster of half-width `w`, some moved by a box vector.
fn cluster(g: &mut Gen, pbc: &Periodic, w: f32, min: f32) -> Vec<RVec> {
    let c = g.point(-2.0, 2.0);
    let mut x: Vec<RVec> = Vec::new();
    while x.len() < NATOMS {
        let p = g.point(-w, w);
        let p = [c[0] + p[0], c[1] + p[1], c[2] + p[2]];
        if x.iter().all(|q| (0..3).map(|d| (p[d] - q[d]).powi(2)).sum::<f32>() > min * min) {
            x.push(p);
        }
    }
    if let Some((t, b)) = pbc {
        let v = match t {
            PbcType::XY => b[g.below(2) as usize],
            PbcType::Screw => b[1 + g.below(2) as usize],
            _ => b[g.below(3) as usize],
        };
        for p in &mut x {
            if g.chance(0.4) {
                for d in 0..3 {
                    p[d] += v[d];
                }
            }
        }
    }
    x
}

fn list(g: &mut Gen, nral: usize, ntypes: u64) -> Vec<i32> {
    let mut out = Vec::new();
    for _ in 0..g.int(1, 30) {
        out.push(g.below(ntypes) as i32);
        let start = out.len();
        while out.len() < start + nral {
            let a = g.below(NATOMS as u64) as i32;
            if !out[start..].contains(&a) {
                out.push(a);
            }
        }
    }
    out
}

fn forces0(g: &mut Gen) -> Vec<RVec> {
    if g.chance(0.5) {
        (0..NATOMS).map(|_| g.point(-300.0, 300.0)).collect()
    } else {
        vec![[0.0; 3]; NATOMS]
    }
}

#[test]
fn the_pair_table_is_identical() {
    let mut points = 0;
    for range in [0.1_f32, 0.3, 0.999, 1.0, 1.9, 2.0, 2.2, 2.9, 7.31] {
        let (scale, ir, data) = engine::pair_table(range).unwrap();
        let ours = PairTable::plain(range, 12.0).unwrap();
        cmp::assert_bits_eq(&[ours.scale, ours.interaction_range], &[scale, ir], &"header");
        // Upstream allocates more than it fills.
        assert!(data[ours.data.len()..].iter().all(|&v| v == 0.0));
        cmp::assert_bits_eq(&ours.data, &data[..ours.data.len()], &format!("table {range}"));
        // What `PairTable::row` relies on (F-39).
        assert_eq!(data.len(), 4 * ours.data.len());
        assert!(data[ours.data.len()..].iter().all(|v| v.to_bits() == 0));
        points += ours.data.len() / PAIR_TABLE_STRIDE;
    }
    println!("pair table: 9 tables, {points} points identical");
}

#[test]
fn listed_pairs_equal_the_reference_bit_for_bit() {
    let mut g = Gen::new(0x7061_6972_7331);
    let (mut lists, mut n, mut perturbed_lists, mut skipped) = (0, 0, 0, 0);
    let mut by_softcore = [0usize; 3];
    for ftype in
        [F::LennardJones14, F::LennardJonesCoulomb14Q, F::LennardJonesCoulombNonBondedPairs]
    {
        for pbc in pbc_cases() {
            for flavor in
                [Flavor::Forces, Flavor::ForcesAndVirialAndEnergy, Flavor::ForcesAndEnergy]
            {
                for rep in 0..24 {
                    let fep = rep % 3 != 0;
                    let lj = |g: &mut Gen| -> (f32, f32) {
                        match g.below(5) {
                            0 => (0.0, 0.0),
                            1 => (0.0, g.f32(1e-7, 1e-5)),
                            _ => (g.f32(1e-4, 5e-3), g.f32(1e-7, 1e-5)),
                        }
                    };
                    let iparams: Vec<IParams> = (0..6)
                        .map(|_| {
                            let (a, b) = (lj(&mut g), lj(&mut g));
                            let same = g.chance(0.4);
                            let b = if same { a } else { b };
                            match ftype {
                                F::LennardJones14 => {
                                    IParams::Lj14 { c6_a: a.0, c12_a: a.1, c6_b: b.0, c12_b: b.1 }
                                }
                                F::LennardJonesCoulomb14Q => IParams::LjCoulomb14 {
                                    fqq: g.f32(0.3, 1.0),
                                    qi: g.f32(-1.0, 1.0),
                                    qj: g.f32(-1.0, 1.0),
                                    c6: a.0,
                                    c12: a.1,
                                },
                                _ => IParams::LjCoulombNonBonded {
                                    qi: g.f32(-1.0, 1.0),
                                    qj: g.f32(-1.0, 1.0),
                                    c6: a.0,
                                    c12: a.1,
                                },
                            }
                        })
                        .collect();
                    let iatoms = list(&mut g, 2, 6);
                    let x = cluster(&mut g, &pbc, 0.35, 0.06);
                    let q = |g: &mut Gen| -> Vec<f32> {
                        (0..NATOMS)
                            .map(|_| if g.chance(0.2) { 0.0 } else { g.f32(-1.2, 1.2) })
                            .collect()
                    };
                    let (qa, qb) = (q(&mut g), q(&mut g));
                    let pert: Vec<bool> = (0..NATOMS).map(|_| g.chance(0.4)).collect();
                    let use_pert = g.chance(0.7);
                    let ngroups = g.int(1, 3) as usize;
                    let groups: Vec<u16> =
                        (0..NATOMS).map(|_| g.below(ngroups as u64) as u16).collect();
                    let kind = g.below(3);
                    by_softcore[kind as usize] += usize::from(fep);
                    let gapsys = kind == 2 || (kind == 0 && g.chance(0.5));
                    let on = |v: f32| if kind == 0 { 0.0 } else { v };
                    let sc = SoftCoreParameters {
                        alpha_vdw: on(g.f32(0.2, 1.0)),
                        alpha_coulomb: on(if g.chance(0.3) { 0.0 } else { g.f32(0.2, 1.0) }),
                        lambda_power: g.int(1, 2) as i32,
                        sigma6_with_invalid_sigma: 0.3f32.powi(6),
                        sigma6_minimum: if g.chance(0.5) { 0.0 } else { 0.3f32.powi(6) },
                        softcore_type: if gapsys {
                            SoftcoreType::Gapsys
                        } else {
                            SoftcoreType::Beutler
                        },
                        gapsys_scale_linpoint_vdw: on(0.85),
                        gapsys_scale_linpoint_coul: on(g.f32(0.1, 0.9)),
                        gapsys_sigma6_vdw: 0.3f32.powi(6),
                    };
                    let lam = |g: &mut Gen| g.pick(&[0.0_f32, 0.2, 0.5, 0.71, 1.0]);
                    let (lc, lv) = (lam(&mut g), lam(&mut g));
                    // A short table in some cases, so that pairs beyond it are skipped.
                    // With soft-core, distances up to four times the range are defined.
                    let range = if g.chance(0.2) { 0.3 } else { 2.9 };
                    let table = PairTable::plain(range, 12.0).unwrap();
                    let cutoff = g.pick(&[0.2_f32, 1.0]);
                    let list_perturbed = fep && (ftype != F::LennardJones14 || g.chance(0.8));
                    let f0 = forces0(&mut g);
                    let cells: Vec<[u32; 12]> = iparams.iter().map(IParams::union_cells).collect();
                    let input = PairsIn {
                        ftype: ftype.index() as i32,
                        iatoms: &iatoms,
                        iparam_cells: &cells,
                        table_range: range,
                        epsfac: 138.935_46,
                        fudge_qq: 0.5,
                        charge_a: &qa,
                        charge_b: &qb,
                        perturbed: use_pert.then_some(&pert[..]),
                        energy_group: &groups,
                        num_energy_groups: ngroups,
                        fep,
                        gapsys,
                        lambda_power: sc.lambda_power,
                        soft_core: [
                            sc.alpha_vdw,
                            sc.alpha_coulomb,
                            sc.sigma6_with_invalid_sigma,
                            sc.sigma6_minimum,
                            sc.gapsys_scale_linpoint_vdw,
                            sc.gapsys_scale_linpoint_coul,
                            sc.gapsys_sigma6_vdw,
                            cutoff,
                        ],
                        lambda: [lc, lv],
                        list_perturbed,
                        x: &x,
                        f0: &f0,
                        pbc: pbc.as_ref().map(|(t, b)| (*t, b)),
                        mode: match flavor {
                            Flavor::Forces => 0,
                            Flavor::ForcesAndVirialAndEnergy => 2,
                            Flavor::ForcesAndEnergy => 3,
                        },
                    };
                    // SAFETY: atoms are at least 0.06 nm apart unless one was moved by a box
                    // vector, which the minimum image undoes; soft-core distances grow by
                    // at most (alpha * sigma^6)^(1/6) < 0.5 nm: with pairs inside a range of 0.3 nm
                    // that is below the 1.2 nm of zeros, F-39.
                    let want = unsafe { engine::pairs(&input) }.unwrap();

                    let settings = PairSettings {
                        table: &table,
                        epsfac: input.epsfac,
                        fudge_qq: input.fudge_qq,
                        charge: &qa,
                        energy_group: &groups,
                        num_energy_groups: ngroups,
                        perturbation: fep.then_some(PairPerturbation {
                            charge_b: &qb,
                            atom_is_perturbed: if use_pert { &pert } else { &[] },
                            lambda_coul: lc,
                            lambda_vdw: lv,
                            soft_core: &sc,
                            coulomb_cutoff: cutoff,
                        }),
                    };
                    let p = pbc.as_ref().map(|(t, b)| Pbc::new(*t, b).unwrap());
                    let mut f = f0.clone();
                    let mut fshift = vec![[0.0f32; 3]; NUM_SHIFT_VECTORS];
                    let mut out = PairOutput::new(ngroups);
                    calculate_pairs(
                        ftype,
                        &iatoms,
                        &iparams,
                        &x,
                        &mut f,
                        &mut fshift,
                        p.as_ref(),
                        &settings,
                        list_perturbed,
                        &mut out,
                        flavor,
                    )
                    .unwrap();
                    let case = format!("{ftype:?} {flavor:?} fep {fep} kind {kind} rep {rep}");
                    cmp::assert_bits_eq(&out.coulomb, &want.coulomb, &format!("coulomb {case}"));
                    cmp::assert_bits_eq(&out.vdw, &want.vdw, &format!("vdw {case}"));
                    cmp::assert_bits_eq(
                        &[out.dvdl_coul, out.dvdl_vdw],
                        &want.dvdl,
                        &format!("dvdl {case}"),
                    );
                    cmp::assert_bits_eq(
                        &cmp::flat(&f),
                        &cmp::flat(&want.f),
                        &format!("forces {case}"),
                    );
                    cmp::assert_bits_eq(
                        &cmp::flat(&fshift),
                        &cmp::flat(&want.fshift),
                        &format!("shift forces {case}"),
                    );
                    lists += 1;
                    n += iatoms.len() / 3;
                    perturbed_lists += usize::from(fep);
                    skipped += out.num_beyond_table;
                }
            }
        }
    }
    assert!(skipped > 100 && by_softcore.iter().all(|&k| k > 100));
    println!(
        "pairs: {lists} lists ({perturbed_lists} with free energy; none/Beutler/Gapsys {by_softcore:?}), {n} pairs, {skipped} beyond the table: identical"
    );
}

/// A smooth random periodic map with consistent derivatives is not needed: the kernel only
/// interpolates, so any numbers will do.
fn random_grid(g: &mut Gen, n: usize) -> CmapGrid {
    CmapGrid {
        extent: n,
        points: (0..n * n)
            .map(|_| [g.f32(-9.0, 9.0), g.f32(-0.3, 0.3), g.f32(-0.3, 0.3), g.f32(-0.02, 0.02)])
            .collect(),
    }
}

#[test]
fn cmap_equals_the_reference_bit_for_bit() {
    let mut g = Gen::new(0x636d_6170);
    let (mut lists, mut n) = (0, 0);
    for pbc in pbc_cases() {
        for flavor in [Flavor::Forces, Flavor::ForcesAndVirialAndEnergy, Flavor::ForcesAndEnergy] {
            for _ in 0..12 {
                let extent = g.pick(&[4usize, 23, 24]);
                let grids: Vec<CmapGrid> = (0..3).map(|_| random_grid(&mut g, extent)).collect();
                let iparams: Vec<IParams> = (0..5)
                    .map(|_| {
                        let a = g.below(3) as i32;
                        let b = if g.chance(0.5) { a } else { g.below(3) as i32 };
                        IParams::Cmap { cmap_a: a, cmap_b: b }
                    })
                    .collect();
                let iatoms = list(&mut g, 5, 5);
                let x = cluster(&mut g, &pbc, 0.35, 0.06);
                let f0 = forces0(&mut g);
                let lambda = g.pick(&[0.0_f32, 0.3, 1.0]);
                let cells: Vec<[u32; 12]> = iparams.iter().map(IParams::union_cells).collect();
                let data: Vec<f32> = grids.iter().flat_map(|q| cmp::flat(&q.points)).collect();
                // SAFETY: random atoms at least 0.06 nm apart are not collinear, so the
                // torsion angles are defined; all grids have the same extent.
                let want = unsafe {
                    engine::bonded_tables(
                        27,
                        &iatoms,
                        &cells,
                        Tables { count: 3, n: extent, scale: 0.0, data: &data },
                        &x,
                        &f0,
                        pbc.as_ref().map(|(t, b)| (*t, b)),
                        lambda,
                        2.5,
                        code(flavor),
                    )
                }
                .unwrap();
                let p = pbc.as_ref().map(|(t, b)| Pbc::new(*t, b).unwrap());
                let mut f = f0.clone();
                let mut fshift = vec![[0.0f32; 3]; NUM_SHIFT_VECTORS];
                let mut dvdl = 2.5;
                let e = calculate_cmap(
                    &iatoms,
                    &iparams,
                    &grids,
                    &x,
                    &mut f,
                    &mut fshift,
                    p.as_ref(),
                    lambda,
                    &mut dvdl,
                    flavor,
                )
                .unwrap();
                let case = format!("cmap {flavor:?} extent {extent}");
                cmp::assert_bits_eq(&[e, dvdl], &[want.energy, want.dvdl], &case);
                cmp::assert_bits_eq(&cmp::flat(&f), &cmp::flat(&want.f), &case);
                cmp::assert_bits_eq(&cmp::flat(&fshift), &cmp::flat(&want.fshift), &case);
                lists += 1;
                n += iatoms.len() / 6;
            }
        }
    }
    println!("cmap: {lists} lists, {n} corrections identical");
}

fn code(f: Flavor) -> i32 {
    match f {
        Flavor::Forces => 1,
        Flavor::ForcesAndVirialAndEnergy => 2,
        Flavor::ForcesAndEnergy => 3,
    }
}

#[test]
fn tabulated_interactions_equal_the_reference_bit_for_bit() {
    let mut g = Gen::new(0x7461_6275);
    let (mut lists, mut n) = (0, 0);
    let kinds =
        [F::TabulatedBonds, F::TabulatedBondsNoCoupling, F::TabulatedAngles, F::TabulatedDihedrals];
    for ftype in kinds {
        for pbc in pbc_cases() {
            for flavor in
                [Flavor::Forces, Flavor::ForcesAndVirialAndEnergy, Flavor::ForcesAndEnergy]
            {
                for _ in 0..5 {
                    // Long enough for every distance in the cluster and for 2 pi.
                    let points = 700;
                    let scale = 100.0_f32;
                    let tables: Vec<BondedTable> = (0..3)
                        .map(|_| BondedTable {
                            n: points,
                            scale,
                            data: (0..4 * (points + 1)).map(|_| g.f32(-20.0, 20.0)).collect(),
                        })
                        .collect();
                    let iparams: Vec<IParams> = (0..5)
                        .map(|_| {
                            let k = g.f32(1.0, 500.0);
                            let kb = if g.chance(0.5) { k } else { g.f32(1.0, 500.0) };
                            IParams::Tabulated { table: g.below(3) as i32, k_a: k, k_b: kb }
                        })
                        .collect();
                    let nral = ftype.num_atoms();
                    let iatoms = list(&mut g, nral, 5);
                    let x = cluster(&mut g, &pbc, 0.35, 0.06);
                    let f0 = forces0(&mut g);
                    let lambda = g.pick(&[0.0_f32, 0.3, 1.0]);
                    let cells: Vec<[u32; 12]> = iparams.iter().map(IParams::union_cells).collect();
                    let data: Vec<f32> = tables.iter().flat_map(|t| t.data.clone()).collect();
                    // SAFETY: distances are below 1.3 nm and angles below 2 pi, the tables
                    // reach 7.0.
                    let want = unsafe {
                        engine::bonded_tables(
                            ftype.index() as i32,
                            &iatoms,
                            &cells,
                            Tables { count: 3, n: points, scale, data: &data },
                            &x,
                            &f0,
                            pbc.as_ref().map(|(t, b)| (*t, b)),
                            lambda,
                            -1.5,
                            code(flavor),
                        )
                    }
                    .unwrap();
                    let all = BondedTables {
                        bond: tables.clone(),
                        angle: tables.clone(),
                        dihedral: tables,
                    };
                    let p = pbc.as_ref().map(|(t, b)| Pbc::new(*t, b).unwrap());
                    let mut f = f0.clone();
                    let mut fshift = vec![[0.0f32; 3]; NUM_SHIFT_VECTORS];
                    let mut dvdl = -1.5;
                    let e = calculate_tabulated(
                        ftype,
                        &iatoms,
                        &iparams,
                        &all,
                        &x,
                        &mut f,
                        &mut fshift,
                        p.as_ref(),
                        lambda,
                        &mut dvdl,
                        flavor,
                    )
                    .unwrap();
                    let case = format!("{ftype:?} {flavor:?}");
                    cmp::assert_bits_eq(&[e, dvdl], &[want.energy, want.dvdl], &case);
                    cmp::assert_bits_eq(&cmp::flat(&f), &cmp::flat(&want.f), &case);
                    cmp::assert_bits_eq(&cmp::flat(&fshift), &cmp::flat(&want.fshift), &case);
                    lists += 1;
                    n += iatoms.len() / (nral + 1);
                }
            }
        }
    }
    println!("tabulated: 4 function types, {lists} lists, {n} interactions identical");
}

/// Chains whose torsions are within rounding of 0 and 180 degrees, where the grid index is
/// at its ends. Upstream reads past the last cell for some extents (F-34), not for these.
#[test]
fn cmap_of_planar_chains_equals_the_reference_bit_for_bit() {
    let mut g = Gen::new(0x706c_616e);
    let trans =
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.2, 0.1, 0.0], [0.2, 0.2, 0.0]];
    let cis = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.0, 0.1, 0.0], [0.0, 0.2, 0.0]];
    let iatoms = [0, 0, 1, 2, 3, 4];
    let iparams = [IParams::Cmap { cmap_a: 0, cmap_b: 0 }];
    for i in 0..3000 {
        let extent = [4, 23, 24][i % 3];
        let grid = random_grid(&mut g, extent);
        let eps = if i < 6 { 0.0 } else { 10.0_f32.powf(g.f32(-9.0, -3.0)) };
        let x: Vec<RVec> = if i % 2 == 0 { trans } else { cis }
            .iter()
            .map(|p| p.map(|c| c + eps * g.f32(-1.0, 1.0)))
            .collect();
        // SAFETY: no three neighbours are on a line, and with these extents no angle below
        // 2 pi divides to the extent.
        let want = unsafe {
            engine::bonded_tables(
                27,
                &iatoms,
                &[iparams[0].union_cells()],
                Tables { count: 1, n: extent, scale: 0.0, data: &cmp::flat(&grid.points) },
                &x,
                &[[0.0; 3]; 5],
                None,
                0.0,
                0.0,
                2,
            )
        }
        .unwrap();
        let (mut f, mut fshift) = ([[0.0; 3]; 5], [[0.0; 3]; NUM_SHIFT_VECTORS]);
        let flavor = Flavor::ForcesAndVirialAndEnergy;
        let e = calculate_cmap(
            &iatoms,
            &iparams,
            &[grid],
            &x,
            &mut f,
            &mut fshift,
            None,
            0.0,
            &mut 0.0,
            flavor,
        )
        .unwrap();
        cmp::assert_bits_eq(&[e], &[want.energy], &(i, extent));
        cmp::assert_bits_eq(&cmp::flat(&f), &cmp::flat(&want.f), &(i, extent));
    }
}
