// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of gromacs-rs. See the LICENSE file for details.

//! The reference runs of upstream on several ranks (`tests/refdata/ranks`, made by its
//! `generate.sh`): how far GROMACS on N ranks is from GROMACS on one, which is the tolerance
//! for the port on ranks, and that the port on one rank is as close to them as to any run.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::{GmxResult, RVec};
use gmx_integrate::dynamics::{Dynamics, DynamicsOptions, DynamicsOutput, TrajectoryFrame};
use gmx_io::edr::{EdrFile, EdrFrame};
use gmx_io::{tpr, trr};
use gmx_testkit::refdata;

const SYSTEMS: [&str; 5] = ["water", "water-flex", "water-npt", "argon", "lysozyme"];
const RANKS: [usize; 4] = [2, 3, 4, 8];

fn energies(name: &str, ranks: usize) -> EdrFile {
    EdrFile::read(&refdata::path(&format!("ranks/{name}-{ranks}.edr"))).unwrap()
}

/// The values of one term in all frames.
fn term(file: &EdrFile, name: &str) -> Vec<f64> {
    let at = file.names.iter().position(|n| n.name == name).unwrap();
    file.frames.iter().map(|f| f.energies[at].e).collect()
}

/// The largest difference of two series, relative to `scale`.
fn apart(a: &[f64], b: &[f64], scale: f64) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs())) / scale
}

/// The sum of the sizes of the terms that make up the potential energy in the first frame:
/// what the rounding of a sum in single precision is relative to.
fn scale(file: &EdrFile) -> f64 {
    let potential = file.names.iter().position(|n| n.name == "Potential").unwrap();
    file.frames[0].energies[..potential].iter().map(|e| e.e.abs()).sum()
}

/// GROMACS on several ranks against GROMACS on one. Each rank adds up its energies in single
/// precision, so that the sums differ: by up to 6e-5 of the terms for water, where a million
/// pairs with charges cancel each other, and far less without charges. Kinetic energies, which
/// follow from the forces, agree to 3e-6 after 20 steps.
#[test]
fn gromacs_on_ranks_differs_from_itself_by_rounding() {
    for name in SYSTEMS {
        let one = energies(name, 1);
        assert_eq!(one.frames.len(), 21, "{name}");
        let size = scale(&one);
        let mut worst = [0.0_f64; 2];
        for ranks in RANKS {
            let many = energies(name, ranks);
            assert_eq!(many.names, one.names, "{name} {ranks}");
            let steps = |f: &EdrFile| f.frames.iter().map(|f| f.step).collect::<Vec<_>>();
            assert_eq!(steps(&many), steps(&one), "{name} {ranks}");
            for (n, what) in ["Potential", "Kinetic En."].into_iter().enumerate() {
                worst[n] = worst[n].max(apart(&term(&many, what), &term(&one, what), size));
            }
        }
        println!(
            "{name}: potential {:.1e}, kinetic {:.1e} of {size:.0} kJ/mol",
            worst[0], worst[1]
        );
        let charged = name.starts_with("water");
        assert!(worst[0] < if charged { 6e-5 } else { 5e-6 }, "{name}: {worst:?}");
        // The sums of charged pairs are not only noise: they differ by more than the rest.
        assert!(!charged || worst[0] > 1e-5, "{name}: {worst:?}");
        assert!(worst[1] < 3e-6, "{name}: {worst:?}");
    }
}

/// What the log says about the cells is kept for each number of ranks.
#[test]
fn the_grids_of_the_reference_runs() {
    let grid = |name: &str, ranks: usize| -> String {
        let text = std::fs::read_to_string(refdata::path(&format!("ranks/{name}-{ranks}.dd.txt")))
            .unwrap();
        assert!(text.starts_with(&format!("Initializing Domain Decomposition on {ranks} ranks\n")));
        assert!(text.contains("Dynamic load balancing: off\n"), "{name} {ranks}");
        let line = text.lines().find(|l| l.starts_with("Domain decomposition grid ")).unwrap();
        line.trim_start_matches("Domain decomposition grid ").to_owned()
    };
    for name in SYSTEMS {
        for ranks in RANKS {
            let grid = grid(name, ranks);
            let (cells, rest) = grid.split_once(", ").unwrap();
            assert_eq!(rest, "separate PME ranks 0", "{name}");
            let cells: Vec<usize> = cells.split(" x ").map(|n| n.parse().unwrap()).collect();
            assert_eq!(cells.iter().product::<usize>(), ranks, "{name}: {grid}");
        }
    }
    // With PME the cells are slabs; without, the cut surface counts; the flat box of the
    // peptide is cut along its longest side first.
    for (name, ranks, cells) in [
        ("water", 8, "8 x 1 x 1"),
        ("water", 3, "3 x 1 x 1"),
        ("argon", 8, "4 x 2 x 1"),
        ("lysozyme", 4, "1 x 4 x 1"),
        ("lysozyme", 8, "2 x 2 x 2"),
    ] {
        assert_eq!(grid(name, ranks), format!("{cells}, separate PME ranks 0"), "{name}");
    }
}

#[derive(Default)]
struct Record {
    frames: Vec<EdrFrame>,
    last: Option<(Vec<RVec>, Vec<RVec>)>,
}

impl DynamicsOutput for Record {
    fn trajectory(&mut self, frame: &TrajectoryFrame<'_>) -> GmxResult<()> {
        if let (Some(x), Some(v)) = (frame.x, frame.v) {
            self.last = Some((x.to_vec(), v.to_vec()));
        }
        Ok(())
    }
    fn energies(&mut self, frame: &EdrFrame) -> GmxResult<()> {
        self.frames.push(frame.clone());
        Ok(())
    }
}

/// The port on one rank goes the way of GROMACS on one rank for these systems, which are
/// larger than those of the other tests: the start of the work on ranks.
#[test]
fn one_rank_of_the_port_is_one_rank_of_gromacs() {
    for name in SYSTEMS {
        let run = tpr::read(&std::fs::read(refdata::path(&format!("ranks/{name}.tpr"))).unwrap());
        let run = run.unwrap();
        let (ir, mtop) = (run.ir.unwrap(), run.mtop.unwrap());
        let mut out = Record::default();
        let mut dynamics =
            Dynamics::new(&ir, &mtop, &run.state, DynamicsOptions::default(), &mut out).unwrap();
        dynamics.run(&mut out).unwrap();
        let names = dynamics.energy_names().to_vec();
        drop(dynamics);

        let theirs = energies(name, 1);
        assert_eq!(names, theirs.names, "{name}");
        let ours = EdrFile { names, frames: out.frames, double: false };
        let size = scale(&theirs);
        for what in ["Potential", "Kinetic En."] {
            let apart = apart(&term(&ours, what), &term(&theirs, what), size);
            println!("{name}: {what} {apart:.1e} of {size:.0} kJ/mol");
            // The port adds up in another order than GROMACS, in single precision as well.
            assert!(apart < 1e-5, "{name} {what}: {apart}");
        }

        let frames = trr::read_file(&refdata::path(&format!("ranks/{name}-1.trr"))).unwrap();
        let end = frames.last().unwrap();
        assert_eq!(end.step, 20, "{name}");
        let (x, v) = out.last.unwrap();
        let b = run.state.box_;
        let mut worst = [0.0_f32; 2];
        let theirs = [end.x.as_ref().unwrap().to_f32(), end.v.as_ref().unwrap().to_f32()];
        for (n, (a, b_)) in [(&x, &theirs[0]), (&v, &theirs[1])].into_iter().enumerate() {
            assert_eq!(a.len(), b_.len());
            for (a, b_) in a.iter().zip(b_) {
                for d in 0..3 {
                    let mut apart = a[d] - b_[d];
                    if n == 0 {
                        // Atoms are put into the box at another time.
                        apart -= b[d][d] * (apart / b[d][d]).round();
                    }
                    worst[n] = worst[n].max(apart.abs());
                }
            }
        }
        println!("{name}: positions {:.1e} nm, velocities {:.1e} nm/ps", worst[0], worst[1]);
        // As far as GROMACS on several ranks is from itself (`differences.txt`).
        assert!(worst[0] < 3e-6 && worst[1] < 5e-4, "{name}: {worst:?}");
    }
}
