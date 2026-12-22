// SPDX-License-Identifier: LGPL-2.1-or-later
//! Differential tests of the dispersion correction, T0.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_io::tpr;
use gmx_nbnxm::constants::{
    CoulombType, InteractionConstants, LjPmeCombination, Modifier, NonbondedSettings, VdwType,
};
use gmx_nbnxm::dispersion::{DispersionCorrection, DispersionCorrectionType, DispersionSettings};
use gmx_oracle::nonbonded;
use gmx_testkit::{Gen, boxes, refdata};

#[test]
fn corrections_of_all_topologies_are_identical() {
    let mut files: Vec<_> = std::fs::read_dir(refdata::path("tpr"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "tpr"))
        .collect();
    files.sort();
    let mut g = Gen::new(0x3a01);
    let (mut cases, mut nonzero, mut perturbed_cases) = (0, 0, 0);
    for path in &files {
        let mut mtop = tpr::read(&std::fs::read(path).unwrap()).unwrap().mtop.unwrap();
        for _ in 0..100 {
            let vdw = g.pick(&[0, 0, 5]);
            let modifier = if vdw == 5 { g.pick(&[1, 2]) } else { g.int(1, 5) as i32 };
            let any = g.f32(0.5, 2.0);
            let rc = g.pick(&[0.9, 1.0, 1.2, any]);
            let switch = rc * g.f32(0.3, 0.99);
            let kind = g.int(0, 4) as i32;
            let rule = g.int(0, 1) as i32;
            let perturbed = g.chance(0.5);
            let blocks = mtop.molblock.len();
            let test_particle = g.chance(0.3) && (blocks > 1 || mtop.molblock[0].nmol > 1);
            let b = boxes::random(&mut g, 0.5);
            let power = g.pick(&[12.0f32, 12.0, 9.0, 11.5]);
            mtop.ffparams.reppow = f64::from(power);
            let any = g.f32(0.0, 1.0);
            let lambda = g.pick(&[0.0, 1.0, any]);
            let settings =
                [kind, vdw, modifier, rule, i32::from(perturbed), i32::from(test_particle)];
            // SAFETY: files GROMACS has written.
            let theirs = unsafe {
                nonbonded::dispersion_correction(
                    path,
                    settings,
                    [rc, switch, 1e-3, power],
                    &b,
                    lambda,
                )
            }
            .unwrap();
            let ic = InteractionConstants::new(&NonbondedSettings {
                coulomb_type: CoulombType::Cut,
                coulomb_modifier: Modifier::None,
                rcoulomb: 1.0,
                epsilon_r: 1.0,
                epsilon_rf: 0.0,
                ewald_rtol: 1e-5,
                vdw_type: VdwType::from_i32(vdw).unwrap(),
                vdw_modifier: Modifier::from_i32(modifier).unwrap(),
                rvdw: rc,
                rvdw_switch: switch,
                ewald_rtol_lj: 1e-3,
            })
            .unwrap();
            let correction = DispersionCorrection::new(
                &mtop,
                &DispersionSettings {
                    kind: DispersionCorrectionType::from_i32(kind).unwrap(),
                    pme_rule: [LjPmeCombination::Geometric, LjPmeCombination::LorentzBerthelot]
                        [rule as usize],
                    perturbed,
                    test_particle,
                },
                &ic.vdw,
            )
            .unwrap();
            let c = correction.calculate(&b, lambda).unwrap();
            let ours = [c.virial, c.pressure, c.energy, c.dvdl];
            assert_eq!(
                ours.map(f32::to_bits),
                theirs.map(f32::to_bits),
                "{} {settings:?} {rc} {switch}: {ours:?} {theirs:?}",
                path.display()
            );
            cases += 1;
            nonzero += ours.iter().filter(|v| **v != 0.0).count();
            perturbed_cases += usize::from(c.dvdl != 0.0);
        }
    }
    println!(
        "dispersion correction: {cases} cases of {} topologies identical, {nonzero} values not \
         zero, {perturbed_cases} with dH/dl",
        files.len()
    );
    assert!(files.len() >= 20 && nonzero > 2000 && perturbed_cases > 10);
}

#[test]
fn energy_and_pressure_match_mdrun() {
    for name in ["spc216-disp", "villin-disp"] {
        let data = std::fs::read(refdata::path(&format!("mdrun/{name}.tpr"))).unwrap();
        let tpr = tpr::read(&data).unwrap();
        let (ir, mtop) = (tpr.ir.unwrap(), tpr.mtop.unwrap());
        let ic = InteractionConstants::new(&NonbondedSettings {
            coulomb_type: CoulombType::Cut,
            coulomb_modifier: Modifier::None,
            rcoulomb: 1.0,
            epsilon_r: 1.0,
            epsilon_rf: 0.0,
            ewald_rtol: 1e-5,
            vdw_type: VdwType::from_i32(ir.vdwtype).unwrap(),
            vdw_modifier: Modifier::from_i32(ir.vdw_modifier).unwrap(),
            rvdw: ir.rvdw,
            rvdw_switch: ir.rvdw_switch,
            ewald_rtol_lj: ir.ewald_rtol_lj,
        })
        .unwrap();
        let settings = DispersionSettings {
            kind: DispersionCorrectionType::from_i32(ir.e_disp_corr).unwrap(),
            pme_rule: LjPmeCombination::Geometric,
            perturbed: false,
            test_particle: false,
        };
        let c = DispersionCorrection::new(&mtop, &settings, &ic.vdw)
            .unwrap()
            .calculate(&tpr.state.box_, 0.0)
            .unwrap();
        let text = std::fs::read_to_string(refdata::path(&format!("mdrun/{name}.energies")));
        for (term, ours) in [("Disper. corr.", c.energy), ("Pres. DC", c.pressure)] {
            let line = text.as_ref().unwrap().lines().find(|l| l.contains(term)).unwrap();
            let theirs: f32 = line.split_whitespace().last().unwrap().parse().unwrap();
            println!("{name} {term}: {ours} {theirs}");
            assert!((ours - theirs).abs() <= 6e-6 * theirs.abs(), "{name} {term}");
        }
    }
}
