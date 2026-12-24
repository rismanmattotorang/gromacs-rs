// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 test of making molecules whole against `do_pbc_first_mtop` and `gmx_rmpbc`.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use gmx_core::pbc::PbcType;
use gmx_core::{GmxError, Matrix3, RVec};
use gmx_io::tpr;
use gmx_oracle::whole::{do_pbc_first_mtop, rmpbc};
use gmx_testkit::{Gen, refdata};
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;
use gmx_topology::rmpbc::PbcRemover;
use gmx_topology::whole::make_molecules_whole;
use gmx_topology::{IParams, InteractionFunction, InteractionLists, LocalTopology, Mtop};

fn bits(x: &[RVec]) -> Vec<u32> {
    x.iter().flatten().map(|v| v.to_bits()).collect()
}

/// The message of an error without its kind.
fn text(error: &GmxError) -> String {
    match error {
        GmxError::InconsistentInput(m) | GmxError::SimulationInstability(m) => m.clone(),
        other => panic!("{other:?}"),
    }
}

struct System {
    name: String,
    path: PathBuf,
    /// The file was written for the test and is removed after it.
    written: bool,
    mtop: Mtop,
    b: Matrix3,
    x: Vec<RVec>,
}

impl Drop for System {
    fn drop(&mut self) {
        if self.written {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Run input files, and changes of one with a small peptide in water: a restraint between
/// molecules, and atoms without any interaction first, last, and at both ends.
/// `test` keeps the files of tests that run at the same time apart.
fn systems(test: &str) -> Vec<System> {
    let mut out = Vec::new();
    for name in ["runs/md-nve", "runs/md-solute", "runs/md-groups", "mdrun/villin-pme"] {
        let path = refdata::path(&format!("{name}.tpr"));
        let tpr = tpr::read_file(&path).unwrap();
        let (b, x) = (tpr.state.box_, tpr.state.x.unwrap());
        out.push(System { name: name.into(), path, written: false, mtop: tpr.mtop.unwrap(), b, x });
    }
    let original = tpr::read_file(refdata::path("runs/md-solute.tpr")).unwrap();
    let solute = original.mtop.as_ref().unwrap().moltype[0].atoms.atom.len();
    let mut change = |name: &str, change: &dyn Fn(&mut Mtop, &mut Vec<RVec>)| {
        let mut tpr = original.clone();
        let (mtop, x) = (tpr.mtop.as_mut().unwrap(), tpr.state.x.as_mut().unwrap());
        change(mtop, x);
        let path =
            std::env::temp_dir().join(format!("whole-{test}-{name}-{}.tpr", std::process::id()));
        tpr::write_file(&path, &tpr, "test").unwrap();
        // As others read it.
        let tpr = tpr::read_file(&path).unwrap();
        let (b, x) = (tpr.state.box_, tpr.state.x.unwrap());
        out.push(System { name: name.into(), path, written: true, mtop: tpr.mtop.unwrap(), b, x });
    };
    let water_first = |mtop: &mut Mtop, x: &mut Vec<RVec>| {
        assert_eq!(mtop.molblock.len(), 2);
        mtop.molblock.swap(0, 1);
        x.rotate_left(solute);
    };
    change("restraint", &|mtop, _| {
        let kind = InteractionFunction::HarmonicPotential;
        let index = mtop.ffparams.functype.len() as i32;
        mtop.ffparams.functype.push(kind);
        mtop.ffparams.iparams.push(IParams::Harmonic { r_a: 0.3, kr_a: 9.0, r_b: 0.3, kr_b: 9.0 });
        let mut lists = InteractionLists::default();
        lists[kind].push(index, &[0, solute as i32]);
        mtop.intermolecular_ilist = Some(lists);
    });
    change("free-first", &|mtop, _| mtop.moltype[0].ilist = InteractionLists::default());
    change("free-last", &|mtop, _| mtop.moltype[1].ilist = InteractionLists::default());
    change("water-first", &|mtop, x| water_first(mtop, x));
    change("free-water-first", &|mtop, x| {
        water_first(mtop, x);
        mtop.moltype[1].ilist = InteractionLists::default();
    });
    // The first atoms of the molecule itself are free.
    change("free-in-molecule", &|mtop, _| {
        let mut lists = InteractionLists::default();
        for kind in ALL_INTERACTION_FUNCTIONS {
            for entry in mtop.moltype[0].ilist[kind].iatoms.chunks(kind.num_atoms().max(1) + 1) {
                if entry[1..].iter().all(|&a| a >= 5) {
                    lists[kind].iatoms.extend(entry);
                }
            }
        }
        mtop.moltype[0].ilist = lists;
    });
    out
}

#[test]
fn whole_molecules_match_upstream() {
    let mut g = Gen::new(0x3a11);
    let (mut same, mut refused, mut inconsistent) = (0, 0, 0);
    for System { name, path, mtop, b: box_, x: start, .. } in &systems("mtop") {
        for case in 0..40 {
            let mut b: Matrix3 = *box_;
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
                mtop,
                pbc_type,
                &b,
                &mut x1,
                deform.as_ref().map(|d| (d, &mut v1[..])),
            );
            let (mut x2, mut v2) = (x, v);
            let theirs = do_pbc_first_mtop(path, pbc_type, &b, deform.as_ref(), &mut x2, &mut v2);
            let errors = match (ours, theirs) {
                (Ok(errors), Ok(())) => errors,
                (Err(ours), Err(GmxError::Api(theirs))) => {
                    assert_eq!(text(&ours), theirs, "{name}, case {case}");
                    refused += 1;
                    continue;
                }
                (ours, theirs) => panic!("{name}, case {case}: {ours:?} {theirs:?}"),
            };
            inconsistent += usize::from(errors > 0);
            assert_eq!(bits(&x1), bits(&x2), "{name}, case {case}");
            assert_eq!(bits(&v1), bits(&v2), "{name}, case {case}");
            same += 1;
        }
    }
    println!("{same} the same, {inconsistent} with inconsistent shifts, {refused} refused");
    assert!(same > 250 && inconsistent > 5 && refused > 30);
}

#[test]
fn frames_match_upstream() {
    let mut g = Gen::new(0x3a12);
    let (mut same, mut short, mut partial, mut inconsistent) = (0, 0, 0, 0);
    for System { name, path, mtop, b: box_, x: start, .. } in &systems("frames") {
        let top = LocalTopology::generate(mtop, false).unwrap();
        for case in 0..40 {
            let pbc_type =
                [PbcType::Xyz, PbcType::Unset, PbcType::XY, PbcType::No, PbcType::Unset][case % 5];
            let mut remover = PbcRemover::new(&top.il, pbc_type, start.len());
            let (mut frames, mut whole) = (Vec::new(), Vec::new());
            for _ in 0..4 {
                let mut b: Matrix3 = *box_;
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
                if case % 5 != 4 && g.chance(0.2) {
                    let by = g.f32(0.1, 0.6);
                    b.iter_mut().flatten().for_each(|v| *v *= by);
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
                if n > 0 {
                    // A shift of 0 changes the sign of -0, if the atom is shifted at all.
                    x[0][0] = -0.0;
                    x[n - 1][2] = -0.0;
                }
                whole.push(remover.whole(&b, &x));
                frames.push((b, x));
            }
            // SAFETY: the interactions of these systems have their atoms in order.
            let errors = unsafe { rmpbc(path, pbc_type, &mut frames, (case % 3) as i32) }.unwrap();
            for ((ours, (_, theirs)), error) in whole.iter().zip(&frames).zip(errors) {
                match (ours, error) {
                    (Ok((ours, _)), None) => {
                        assert_eq!(bits(ours), bits(theirs), "{name}, case {case}");
                        same += 1;
                        short += usize::from(ours.len() < start.len());
                    }
                    (Err(ours), Some(theirs)) => {
                        assert_eq!(text(ours), theirs, "{name}, case {case}");
                        partial += usize::from(theirs.contains("below and above"));
                        inconsistent += usize::from(theirs.contains("inconsistent shifts"));
                    }
                    (ours, error) => panic!("{name}, case {case}: {ours:?} {error:?}"),
                }
            }
        }
    }
    println!(
        "{same} the same, {short} with fewer atoms; refused: {partial} with a part of a molecule, {inconsistent} with inconsistent shifts"
    );
    assert!(same > 600 && short > 200 && partial > 100 && inconsistent > 50);
}
