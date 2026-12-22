// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of the local topology, the position restraints and the
//! listed-forces driver against the pinned GROMACS, on run input files.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use gmx_bonded::listed::{ListedOutput, ListedPerturbation, ListedSetup, coupling};
use gmx_bonded::pairs::{PairTable, SoftCoreParameters, SoftcoreType};
use gmx_bonded::posres::{
    RefCoordScaling, RestraintFrame, flat_bottomed_position_restraints, position_restraints,
};
use gmx_bonded::{BondedTables, Flavor};
use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc, PbcType};
use gmx_core::{GmxError, RVec};
use gmx_io::tpr::{self, Tpr};
use gmx_oracle::listed::{self as oracle, RestraintsIn};
use gmx_testkit::{Gen, boxes, cmp};
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;
use gmx_topology::mtop::AtomGroupType;
use gmx_topology::{IParams, InteractionFunction as F, LocalTopology, Mtop, category};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tpr_files() -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(repo().join("tests/refdata/tpr"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "tpr"))
        .collect();
    for rel in [
        "energyanalysis/tests/dhdl.tpr",
        "trajectoryanalysis/tests/freevolume.tpr",
        "trajectoryanalysis/tests/trpcage.tpr",
        "trajectoryanalysis/tests/clustsize.tpr",
    ] {
        files.push(repo().join("vendors/gromacs/src/gromacs").join(rel));
    }
    files.sort();
    files
}

fn pbc_type(v: i32) -> PbcType {
    [PbcType::Xyz, PbcType::No, PbcType::XY, PbcType::Screw][v as usize]
}

/// The stream the shim writes for a local topology.
fn topology_cells(top: &LocalTopology) -> Vec<u32> {
    let mut out = Vec::new();
    let int = |v: usize| v as u32;
    for f in ALL_INTERACTION_FUNCTIONS {
        out.push(int(top.il[f].len()));
        out.extend(top.il[f].iatoms.iter().map(|&v| v as u32));
        let bonded = f.is(category::BONDED_FORCE);
        out.push(match &top.perturbed {
            Some(p) if bonded => int(p.num_nonperturbed[f.index()]),
            _ => 0,
        });
    }
    out.push(u32::from(top.perturbed.as_ref().is_some_and(|p| p.any)));
    for table in [&top.iparams_posres, &top.iparams_fbposres] {
        out.push(int(table.len()));
        out.extend(table.iter().flat_map(IParams::union_cells));
    }
    out.push(int(top.excls.len()));
    for i in 0..top.excls.len() {
        out.push(int(top.excls.list(i).len()));
        out.extend(top.excls.list(i).iter().map(|&v| v as u32));
    }
    out
}

#[test]
fn local_topologies_are_identical() {
    let (mut files, mut cells, mut perturbed) = (0, 0, 0);
    for path in tpr_files() {
        let tpr = tpr::read(&std::fs::read(&path).unwrap()).unwrap();
        let mtop = tpr.mtop.unwrap();
        let has_posres = mtop.ftype_count(F::PositionRestraints) > 0;
        let group = [0, 1, mtop.natoms / 2, mtop.natoms - 1];
        for (sort, group) in [(false, &[][..]), (true, &[][..]), (false, &group[..])] {
            if sort && has_posres {
                // Upstream looks the sorted restraints up in the wrong table (F-32).
                continue;
            }
            if group.windows(2).any(|w| w[0] >= w[1]) {
                continue;
            }
            let mut mtop = mtop.clone();
            if !group.is_empty() {
                mtop.intermolecular_exclusion_group = group.to_vec();
            }
            // SAFETY: files written by GROMACS and an increasing list of atoms.
            let want = unsafe { oracle::local_top(&path, sort, group) }.unwrap();
            let top = LocalTopology::generate(&mtop, sort).unwrap();
            let ours = topology_cells(&top);
            let at = ours.iter().zip(&want).position(|(a, b)| a != b);
            assert!(
                ours == want,
                "{} sort {sort}: {} vs {} cells, first difference at {at:?}",
                path.display(),
                ours.len(),
                want.len()
            );
            cells += ours.len();
            perturbed += usize::from(top.perturbed.is_some_and(|p| p.any));
        }
        files += 1;
    }
    assert!(perturbed >= 3);
    println!(
        "local topology: {files} files, {cells} values identical, {perturbed} with perturbed interactions"
    );
}

struct System {
    tpr: Tpr,
    mtop: Mtop,
    top: LocalTopology,
    charge: Vec<f32>,
    charge_b: Vec<f32>,
    perturbed: Vec<bool>,
    group: Vec<u16>,
    num_groups: usize,
    table: PairTable,
    soft_core: SoftCoreParameters,
}

fn system(path: &Path) -> System {
    let tpr = tpr::read(&std::fs::read(path).unwrap()).unwrap();
    let mtop = tpr.mtop.clone().unwrap();
    let ir = tpr.ir.as_ref().unwrap();
    let fep = ir.efep != 0;
    let top = LocalTopology::generate(&mtop, fep).unwrap();
    let atoms: Vec<_> = mtop.atoms().map(|a| a.atom).collect();
    let groups = &mtop.groups;
    let v = &ir.fepvals;
    let p6 = |v: f32| {
        let p2 = v * v;
        p2 * p2 * p2
    };
    System {
        charge: atoms.iter().map(|a| a.q).collect(),
        charge_b: atoms.iter().map(|a| a.q_b).collect(),
        perturbed: atoms
            .iter()
            .map(|a| a.m_b != a.m || a.q_b != a.q || a.type_b != a.type_)
            .collect(),
        group: (0..atoms.len())
            .map(|i| u16::from(groups.group_of(AtomGroupType::EnergyOutput, i)))
            .collect(),
        num_groups: groups.groups[AtomGroupType::EnergyOutput as usize].len(),
        table: PairTable::plain(ir.rlist + ir.tabext, 12.0).unwrap(),
        soft_core: SoftCoreParameters {
            alpha_vdw: v.sc_alpha,
            alpha_coulomb: if v.sc_coul { v.sc_alpha } else { 0.0 },
            lambda_power: v.sc_power,
            sigma6_with_invalid_sigma: p6(v.sc_sigma),
            sigma6_minimum: if v.sc_coul { p6(v.sc_sigma_min) } else { 0.0 },
            softcore_type: if v.softcore_function == 1 {
                SoftcoreType::Gapsys
            } else {
                SoftcoreType::Beutler
            },
            gapsys_scale_linpoint_vdw: v.sc_gapsys_scale_linpoint_lj,
            gapsys_scale_linpoint_coul: v.sc_gapsys_scale_linpoint_q,
            gapsys_sigma6_vdw: p6(v.sc_gapsys_sigma_lj),
        },
        top,
        mtop: mtop.clone(),
        tpr,
    }
}

/// The stream the shim writes for the driver's results.
fn output_cells(o: &ListedOutput) -> Vec<f32> {
    let mut v = cmp::flat(&o.f);
    v.extend(cmp::flat(&o.f_restraints));
    v.extend(cmp::flat(&o.fshift));
    v.extend(o.restraint_virial);
    v.extend(o.term);
    for g in [&o.coulomb_14, &o.vdw_14, &o.coulomb_nb, &o.vdw_nb] {
        v.extend(g);
    }
    v.extend(o.dvdl);
    v
}

#[test]
fn listed_forces_of_whole_systems_are_identical() {
    let mut g = Gen::new(0x6c69_7374);
    let (mut files, mut runs, mut with_restraints, mut refused) = (0, 0, 0, 0);
    let mut functions = std::collections::BTreeSet::new();
    for path in tpr_files() {
        let s = system(&path);
        let ir = s.tpr.ir.as_ref().unwrap();
        let x0 = s.tpr.state.x.as_ref().unwrap();
        let t = pbc_type(ir.pbc_type);
        let box_ = s.tpr.state.box_;
        let pbc = Pbc::new(t, &box_).unwrap();
        let scaling = RefCoordScaling::from_i32(ir.refcoord_scaling).unwrap();
        let frame = RestraintFrame {
            pbc: &pbc,
            pbc_type: t,
            box_: &box_,
            scaling,
            com_a: &ir.posres_com,
            com_b: &ir.posres_com_b,
            com_group: &[],
        };
        let setup = ListedSetup {
            ffparams: &s.mtop.ffparams,
            top: &s.top,
            charge: &s.charge,
            energy_group: &s.group,
            num_energy_groups: s.num_groups,
            pair_table: Some(&s.table),
            tables: &BondedTables::default(),
            epsfac: (gmx_core::units::ONE_4PI_EPS0 / f64::from(ir.epsilon_r)) as f32,
            perturbation: (ir.efep != 0).then_some(ListedPerturbation {
                charge_b: &s.charge_b,
                atom_is_perturbed: &s.perturbed,
                soft_core: &s.soft_core,
                coulomb_cutoff: ir.rcoulomb,
            }),
        };
        let mut out = ListedOutput::new(x0.len(), s.num_groups);
        let nmr = s.mtop.ftype_count(F::DistanceRestraints)
            + s.mtop.ftype_count(F::OrientationRestraints);
        let tabulated = s.mtop.ftype_count(F::TabulatedBonds);
        if nmr + tabulated > 0 {
            let r = setup.calculate(
                x0,
                Some(&pbc),
                Some(&frame),
                &[0.0; coupling::COUNT],
                Flavor::ForcesAndEnergy,
                &mut out,
            );
            // No tables are given, so tabulated bonds are refused as well.
            assert!(
                matches!(r, Err(GmxError::NotImplemented(_)))
                    || (tabulated > 0 && matches!(r, Err(GmxError::InvalidInput(_)))),
                "{r:?}"
            );
            refused += 1;
            continue;
        }
        for displaced in [false, true] {
            let x: Vec<RVec> = x0
                .iter()
                .map(|p| if displaced { p.map(|v| v + g.f32(-0.01, 0.01)) } else { *p })
                .collect();
            for (mode, flavor) in [
                (0, Flavor::Forces),
                (2, Flavor::ForcesAndVirialAndEnergy),
                (3, Flavor::ForcesAndEnergy),
            ] {
                let lambda = if ir.efep == 0 && !displaced {
                    [0.0; coupling::COUNT]
                } else {
                    [0.0, 0.1, 0.3, 0.45, 0.6, 0.8, 0.0]
                };
                // SAFETY: files written by GROMACS with their own coordinates, moved by
                // at most 0.01 nm; molecules broken over the boundary are made whole by
                // the minimum image.
                let want = unsafe { oracle::listed(&path, &x, mode, true, &lambda) }.unwrap();
                let mut want: Vec<f32> = want.into_iter().map(f32::from_bits).collect();
                if flavor != Flavor::ForcesAndVirialAndEnergy {
                    // CMAP adds to the shift forces upstream even when nobody asked for a
                    // virial and nobody reads them; the port does not.
                    want[6 * x.len()..6 * x.len() + 3 * NUM_SHIFT_VECTORS].fill(0.0);
                }
                setup.calculate(&x, Some(&pbc), Some(&frame), &lambda, flavor, &mut out).unwrap();
                if flavor == Flavor::ForcesAndVirialAndEnergy {
                    // Upstream adds the restraints' dV/dlambda in this case only.
                    out.dvdl[coupling::RESTRAINT] = (f64::from(out.dvdl_position_restraints)
                        + f64::from(out.dvdl[coupling::RESTRAINT]))
                        as f32;
                } else {
                    // The shim reports the virial that upstream hands on, nothing here.
                    out.restraint_virial = [0.0; 3];
                }
                let name = path.file_name().unwrap().to_string_lossy();
                cmp::assert_bits_eq(
                    &output_cells(&out),
                    &want,
                    &format!("{name} mode {mode} displaced {displaced}, {} atoms", x.len()),
                );
                runs += 1;
            }
        }
        files += 1;
        with_restraints += usize::from(!s.top.iparams_posres.is_empty());
        functions.extend(
            ALL_INTERACTION_FUNCTIONS
                .into_iter()
                .filter(|&f| f.is(category::BONDED_FORCE) && !s.top.il[f].is_empty())
                .map(|f| f.info().name),
        );
    }
    println!(
        "listed forces: {files} systems ({with_restraints} with position restraints), {runs} evaluations identical; {refused} refused (NMR restraints or missing tables); functions {functions:?}"
    );
    assert!(files >= 18 && with_restraints >= 1 && functions.len() >= 8);
}

#[test]
fn position_restraints_equal_the_reference_bit_for_bit() {
    let mut g = Gen::new(0x706f_7372);
    let mut cases: Vec<_> = boxes::supported().iter().map(|b| (PbcType::Xyz, b.matrix)).collect();
    cases.push((PbcType::XY, boxes::rectangular(3.0, 4.0, 5.0)));
    cases.push((PbcType::No, boxes::rectangular(3.0, 4.0, 5.0)));
    let (mut lists, mut n, mut acting) = (0, 0, 0);
    for flat in [false, true] {
        for (t, b) in &cases {
            for scaling in 0..3 {
                for _ in 0..12 {
                    let natoms = 20;
                    let near = |g: &mut Gen| -> RVec {
                        if scaling == 1 { g.point(-0.2, 1.2) } else { g.point(-1.0, 6.0) }
                    };
                    let mut iparams = Vec::new();
                    let mut iatoms = Vec::new();
                    let mut x: Vec<RVec> = (0..natoms).map(|_| near(&mut g)).collect();
                    for i in 0..30 {
                        let a = g.below(natoms as u64) as usize;
                        let pos0 = near(&mut g);
                        iparams.push(if flat {
                            if g.chance(0.5) {
                                // Close to the reference or exactly at it.
                                let h = g.pick(&[0.0f32, 0.3]);
                                x[a] = pos0.map(|v| v + g.f32(-1.0, 1.0) * h);
                            }
                            IParams::FlatBottomPositionRestraint {
                                pos0,
                                r: g.pick(&[-0.4f32, -0.1, 0.0, 0.1, 0.4]),
                                k: g.f32(100.0, 2000.0),
                                geom: g.int(0, 9) as i32,
                            }
                        } else {
                            let fc_a = g.point(0.0, 2000.0);
                            let same = g.chance(0.4);
                            IParams::PositionRestraint {
                                pos0_a: pos0,
                                fc_a,
                                pos0_b: if same { pos0 } else { near(&mut g) },
                                fc_b: if same { fc_a } else { g.point(0.0, 2000.0) },
                            }
                        });
                        iatoms.extend([i, a as i32]);
                    }
                    let cells: Vec<_> = iparams.iter().map(IParams::union_cells).collect();
                    let com: Vec<RVec> = (0..6).map(|_| g.point(0.0, 1.0)).collect();
                    let groups: Vec<u16> = (0..natoms).map(|_| g.below(3) as u16).collect();
                    let use_groups = g.chance(0.5);
                    let f0: Vec<RVec> = (0..natoms).map(|_| g.point(-100.0, 100.0)).collect();
                    let lambda = g.pick(&[0.0f32, 0.3, 1.0]);
                    let input = RestraintsIn {
                        flat,
                        iatoms: &iatoms,
                        iparam_cells: &cells,
                        x: &x,
                        f0: &f0,
                        virial0: [1.0, -2.0, 3.0],
                        pbc_type: *t,
                        box_: b,
                        scaling,
                        com: &com,
                        com_group: use_groups.then_some(&groups[..]),
                        lambda,
                        dvdl0: 0.25,
                    };
                    let want = oracle::position_restraints(&input).unwrap();
                    let pbc = Pbc::new(*t, b).unwrap();
                    let frame = RestraintFrame {
                        pbc: &pbc,
                        pbc_type: *t,
                        box_: b,
                        scaling: RefCoordScaling::from_i32(scaling).unwrap(),
                        com_a: &com[..3],
                        com_b: &com[3..],
                        com_group: if use_groups { &groups } else { &[] },
                    };
                    let (mut f, mut virial, mut dvdl) = (f0.clone(), input.virial0, 0.25f32);
                    let e = if flat {
                        flat_bottomed_position_restraints(
                            &iatoms,
                            &iparams,
                            &x,
                            &mut f,
                            &mut virial,
                            &frame,
                        )
                    } else {
                        position_restraints(
                            &iatoms,
                            &iparams,
                            &x,
                            Some((&mut f, &mut virial)),
                            &frame,
                            lambda,
                            &mut dvdl,
                        )
                    }
                    .unwrap();
                    let case = format!("flat {flat} {t:?} scaling {scaling}");
                    cmp::assert_bits_eq(&[e, dvdl], &[want.energy, want.dvdl], &case);
                    cmp::assert_bits_eq(&virial, &want.virial, &case);
                    cmp::assert_bits_eq(&cmp::flat(&f), &cmp::flat(&want.f), &case);
                    lists += 1;
                    n += iparams.len();
                    acting += usize::from(e != 0.0);
                }
            }
        }
    }
    assert!(acting * 10 > lists * 9);
    println!("position restraints: {lists} lists, {n} restraints identical");
}
