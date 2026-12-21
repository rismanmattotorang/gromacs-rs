// SPDX-License-Identifier: LGPL-2.1-or-later
//! Reference and robustness tests of the run input file reader (`gmx_io::tpr`); no
//! oracle needed. The files in `tests/refdata/tpr` were written by the pinned GROMACS
//! from the inputs named in `generate.sh`; the expectations below come from those
//! inputs, not from the reader.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::GmxError;
use gmx_io::tpr::{self, KvtValue, Tpr};
use gmx_testkit::{Gen, refdata};
use gmx_topology::{AtomGroupType, IParams, InteractionFunction as F, ParticleType};

fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(refdata::path(&format!("tpr/{name}.tpr"))).unwrap()
}

fn load(name: &str) -> Tpr {
    tpr::read(&bytes(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

const ALL: [&str; 20] = [
    "alanine-posres",
    "alanine-vacuo",
    "alanine-vsite",
    "argon12-md",
    "argon5832-ljpme",
    "efield-mts",
    "glycine-nocons",
    "glycine-vacuo",
    "nonanol-expanded",
    "nonanol-fep",
    "orires",
    "spc-methanol",
    "spc2-md",
    "spc2-sd-pme",
    "spc216-pme-npt",
    "spc216-rf-nh",
    "sw-dimer",
    "tip5p",
    "villin-pme",
    "vsite-test",
];

#[test]
fn every_file_is_read_to_its_last_byte() {
    for name in ALL {
        let t = load(name);
        assert_eq!(t.unread_bytes, 0, "{name}");
        assert_eq!((t.header.file_version, t.header.file_generation), (140, 29), "{name}");
        assert_eq!(t.header.file_tag, "release");
        assert!(!t.header.is_double && t.header.has_box && t.header.has_x);
        let top = t.mtop.as_ref().unwrap();
        // Consistency of what was read.
        assert_eq!(top.natoms, t.header.natoms, "{name}");
        assert_eq!(top.atoms().count(), t.header.natoms as usize, "{name}");
        assert_eq!(t.state.x.as_ref().unwrap().len(), t.header.natoms as usize);
        assert_eq!(top.molecule_block_indices.last().unwrap().global_atom_end, top.natoms);
        for mt in &top.moltype {
            assert_eq!(mt.excls.len(), mt.atoms.len(), "{name}");
            for (f, list) in mt.ilist.iter() {
                assert_eq!(list.len() % (f.num_atoms() + 1), 0, "{name} {f:?}");
                for (ptype, atoms) in list.entries(f.num_atoms()) {
                    assert_eq!(top.ffparams.functype[ptype as usize], f, "{name}");
                    assert!(atoms.iter().all(|&a| (a as usize) < mt.atoms.len()), "{name} {f:?}");
                }
            }
        }
        // Skipping the parameters changes nothing else.
        let short = tpr::read_without_inputrec(&bytes(name)).unwrap();
        assert!(short.ir.is_none() && short.unread_bytes > 0);
        assert_eq!((&short.state, &short.mtop, short.pbc_type), (&t.state, &t.mtop, t.pbc_type));
        assert_eq!(tpr::read_header(&bytes(name)).unwrap(), t.header);
    }
}

#[test]
fn water_box_with_pme_and_pressure_coupling() {
    let t = load("spc216-pme-npt");
    let top = t.mtop.as_ref().unwrap();
    assert_eq!(t.header.natoms, 648);
    assert_eq!((top.moltype.len(), top.molblock[0].nmol), (1, 216));
    let sol = &top.moltype[0];
    assert_eq!(sol.name, "SOL");
    assert_eq!(sol.atoms.atomname, ["OW", "HW1", "HW2"]);
    let q: Vec<f32> = sol.atoms.atom.iter().map(|a| a.q).collect();
    assert_eq!(q, [-0.834, 0.417, 0.417]); // TIP3P
    assert_eq!(sol.atoms.atom[0].m, 15.9994);
    assert_eq!(sol.atoms.atom[1].m, 1.008);
    assert_eq!(sol.atoms.atom[0].ptype, ParticleType::Atom);
    assert_eq!(sol.atoms.resinfo[0].name, "SOL");
    // Rigid water: one SETTLE of the oxygen and its two hydrogens, with the TIP3P geometry.
    let settle: Vec<_> = sol.ilist[F::Settle].entries(3).collect();
    assert_eq!(settle.len(), 1);
    assert_eq!(settle[0].1, [0, 1, 2]);
    assert_eq!(
        top.ffparams.iparams[settle[0].0 as usize],
        IParams::Settle { doh: 0.09572, dhh: 0.15139 }
    );
    assert_eq!(top.ftype_count(F::Settle), 216);
    assert_eq!(sol.excls.list(0), [0, 1, 2]);
    let ir = t.ir.as_ref().unwrap();
    assert_eq!((ir.e_i, ir.nsteps, ir.coulombtype), (0, 50, 3));
    assert_eq!((ir.rcoulomb, ir.rvdw, ir.fourier_spacing), (0.9, 0.9, 0.12));
    assert_eq!(ir.opts.ref_t, [300.0]);
    assert_eq!(ir.opts.tau_t, [0.5]);
    assert_eq!(ir.tau_p, 2.0);
    assert_eq!(ir.compress[0][0], 4.5e-5);
    assert_eq!(ir.ref_p[2][2], 1.0);
    assert_eq!(ir.opts.nrdf, [1293.0]); // 3 * 648 - 3 * 216 constraints - 3
    assert!(ir.nkx > 0 && ir.pme_order == 4);
    assert_eq!(t.pbc_type, 0);
    assert_eq!(ir.tpx_file_version, 140);
    assert_eq!(top.groups.group_of(AtomGroupType::TemperatureCoupling, 5), 0);
}

#[test]
fn parameters_of_special_runs() {
    let ir = load("efield-mts").ir.unwrap();
    assert!(ir.use_mts);
    assert_eq!(ir.mts_levels.len(), 2);
    assert_eq!(ir.mts_levels[1].step_factor, 2);
    let e0 = ir.params.get_path(&["applied-forces", "electric-field", "x", "E0"]);
    assert_eq!(e0, Some(&KvtValue::Float(1.0)));
    assert_eq!(ir.params.get_path(&["output-control", "nstfout"]), Some(&KvtValue::Int(2)));

    let ir = load("nonanol-fep").ir.unwrap();
    assert_eq!((ir.efep != 0, ir.fepvals.n_lambda, ir.fepvals.init_fep_state), (true, 3, 1));
    assert_eq!(ir.fepvals.all_lambda[0], [0.0, 0.5, 1.0]);
    assert_eq!(ir.fepvals.all_lambda[2], [0.0, 0.25, 1.0]);
    assert_eq!((ir.fepvals.sc_alpha, ir.fepvals.sc_power, ir.fepvals.nstdhdl), (0.5, 1, 2));
    assert_eq!((ir.fepvals.lambda_start_n, ir.fepvals.lambda_stop_n), (0, 3));
    assert_eq!(ir.ld_seed, 11);
    assert!(!ir.expanded && ir.expandedvals.is_none());

    let ir = load("nonanol-expanded").ir.unwrap();
    let e = ir.expandedvals.as_ref().unwrap();
    assert_eq!((e.nstexpanded, e.lmc_seed), (2, 5));
    assert_eq!(e.init_lambda_weights, [0.0, 1.0, 2.0]);

    let ir = load("spc-methanol").ir.unwrap();
    assert_eq!(ir.opts.ngtc, 2);
    assert_eq!(ir.opts.ref_t, [298.0, 310.0]);
    assert_eq!(ir.opts.tau_t, [0.1, 0.2]);
    assert_eq!(ir.opts.annealing, [1, 0]);
    assert_eq!(ir.opts.anneal_npoints, [2, 0]);
    assert_eq!(ir.opts.anneal_time[0], [0.0, 1.0]);
    assert_eq!(ir.opts.anneal_temp[0], [298.0, 320.0]);
    assert!(ir.opts.anneal_temp[1].is_empty());
    assert_eq!(ir.opts.egp_flags.len(), (ir.opts.ngener * ir.opts.ngener) as usize);

    let t = load("vsite-test");
    assert_eq!(t.ir.as_ref().unwrap().opts.n_freeze, [[1, 0, 1]]);
    let top = t.mtop.unwrap();
    assert!(top.moltype[0].atoms.atom.iter().any(|a| a.ptype == ParticleType::VSite));

    // Position restraints on the water oxygens, scaled with the centre of mass.
    let t = load("alanine-posres");
    let ir = t.ir.as_ref().unwrap();
    assert_eq!(ir.refcoord_scaling, 2);
    assert_eq!((ir.posres_com.len(), ir.posres_com_b.len()), (1, 1));
    let top = t.mtop.as_ref().unwrap();
    let water =
        top.molblock.iter().position(|b| top.moltype[b.type_ as usize].name == "SOL").unwrap();
    let nwater = top.molblock[water].nmol;
    assert!(nwater > 100);
    assert_eq!(top.ftype_count(F::PositionRestraints), i64::from(nwater));
    // One reference position per atom of the block, for both states.
    assert_eq!(top.molblock[water].posres_xa.len(), 3 * nwater as usize);
    assert_eq!(top.molblock[water].posres_xb, top.molblock[water].posres_xa);
    assert!(top.molblock.iter().enumerate().all(|(i, b)| i == water || b.posres_xa.is_empty()));
    let sol = &top.moltype[top.molblock[water].type_ as usize];
    let (ptype, atoms) = sol.ilist[F::PositionRestraints].entries(1).next().unwrap();
    assert_eq!(atoms, [0]);
    assert!(matches!(
        top.ffparams.iparams[ptype as usize],
        IParams::PositionRestraint {
            fc_a: [1000.0, 1000.0, 1000.0],
            fc_b: [1000.0, 1000.0, 1000.0],
            ..
        }
    ));
    // Without position restraints nothing is stored for them.
    let t = load("villin-pme");
    assert!(t.ir.as_ref().unwrap().posres_com.is_empty());
    assert_eq!(t.mtop.as_ref().unwrap().ftype_count(F::PositionRestraints), 0);
    // CHARMM27: dihedral correction maps of 24 x 24 points, used by the backbone.
    let top = t.mtop.as_ref().unwrap();
    assert!(!top.ffparams.cmap_grids.is_empty());
    assert!(top.ffparams.cmap_grids.iter().all(|g| g.extent == 24 && g.points.len() == 576));
    assert!(top.ftype_count(F::DihedralEnergyCorrectionMap) > 10);

    let ir = load("glycine-vacuo").ir.unwrap();
    assert_eq!((ir.userint[0], ir.userreal[2], ir.epsilon_surface), (7, 2.5, 1.0));
    let ir = load("alanine-vacuo").ir.unwrap();
    assert_eq!((ir.e_i, ir.bd_fric, ir.ld_seed, ir.shake_tol), (3, 1000.0, 3, 1e-5));
    let ir = load("orires").ir.unwrap();
    assert_eq!((ir.orires_fc, ir.nstorireout), (1.0, 1));
}

#[test]
fn damaged_headers_are_errors() {
    let good = bytes("spc2-md");
    assert!(tpr::read(&good).is_ok());
    for cut in [0, 3, 11, 40, 100, good.len() - 1] {
        assert!(tpr::read(&good[..cut]).is_err(), "cut at {cut}");
    }
    assert!(matches!(
        tpr::read(b"not a run input file at all"),
        Err(GmxError::InvalidInput(_) | GmxError::FileIo(_))
    ));
    // The version is the int after the precision; find it and change it.
    let at = good.windows(8).position(|w| w == [0, 0, 0, 4, 0, 0, 0, 140]).unwrap() + 4;
    let with_version = |v: i32| {
        let mut b = good.clone();
        b[at..at + 4].copy_from_slice(&v.to_be_bytes());
        b
    };
    for v in [57, 0, -1] {
        let err = tpr::read(&with_version(v)).unwrap_err();
        assert!(
            matches!(&err, GmxError::InvalidInput(m) if m.contains("reading tpx file version")),
            "{err:?}"
        );
    }
    // Version 80 was used by two development branches: it has no tag and is refused.
    let err = tpr::read(&with_version(80)).unwrap_err();
    assert!(
        matches!(&err, GmxError::InvalidInput(m) if m.contains("tag/version mismatch")),
        "{err:?}"
    );
    // The header says there is no topology (the flag after natoms, ngtc, the lambda state,
    // lambda and the parameter flag): fatal upstream.
    let mut no_top = good.clone();
    assert_eq!(no_top[at + 44..at + 48], [0, 0, 0, 1]);
    no_top[at + 47] = 0;
    let err = tpr::read(&no_top).unwrap_err();
    assert!(matches!(&err, GmxError::InvalidInput(m) if m.contains("No mtop")), "{err:?}");
    // A newer file is refused with parameters; upstream reads its topology on request.
    assert!(tpr::read(&with_version(141)).is_err());
    let mut precision = good.clone();
    precision[at - 1] = 5;
    assert!(
        matches!(tpr::read(&precision), Err(GmxError::InvalidInput(m)) if m.contains("precision"))
    );
}

#[test]
fn random_damage_never_panics() {
    let mut g = Gen::new(0x7_9001);
    for name in ["spc2-md", "nonanol-expanded", "spc-methanol", "tip5p"] {
        let good = bytes(name);
        let mut errors = 0;
        for _ in 0..4000 {
            let mut bad = good.clone();
            for _ in 0..1 + g.below(3) {
                let at = g.below(bad.len() as u64) as usize;
                bad[at] = match g.below(4) {
                    0 => 0xff,
                    1 => 0x7f,
                    2 => 0,
                    _ => g.below(256) as u8,
                };
            }
            if g.below(8) == 0 {
                bad.truncate(g.below(bad.len() as u64) as usize);
            }
            errors += usize::from(tpr::read(&bad).is_err());
            let _ = tpr::read_without_inputrec(&bad);
        }
        assert!(errors > 100, "{name}: only {errors} damaged files were rejected");
    }
}
