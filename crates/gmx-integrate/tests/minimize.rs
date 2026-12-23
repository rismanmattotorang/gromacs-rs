// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of gromacs-rs. See the LICENSE file for details.

//! Energy minimization as a library: what holds for every search, whatever upstream does.
//! The comparison with upstream is in `gmx-cli` (`tests/mdrun.rs`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::{GmxError, GmxResult, RVec};
use gmx_integrate::dynamics::{
    Dynamics, DynamicsOptions, DynamicsOutput, DynamicsState, Minimization, TrajectoryFrame,
};
use gmx_io::edr::EdrFrame;
use gmx_io::tpr;
use gmx_io::tpr::{InputRec, TprState};
use gmx_testkit::refdata;
use gmx_topology::Mtop;

/// Step, positions and forces of a frame of the trajectory.
type Frame = (i64, Option<Vec<RVec>>, Option<Vec<RVec>>);

#[derive(Default)]
struct Record {
    frames: Vec<EdrFrame>,
    trajectory: Vec<Frame>,
    log: String,
    messages: String,
    last: Option<(i64, DynamicsState)>,
}

impl DynamicsOutput for Record {
    fn trajectory(&mut self, frame: &TrajectoryFrame<'_>) -> GmxResult<()> {
        assert!(frame.v.is_none() && frame.x_compressed.is_none());
        assert_eq!(frame.time, frame.step as f64);
        let copy = |v: Option<&[RVec]>| v.map(<[RVec]>::to_vec);
        self.trajectory.push((frame.step, copy(frame.x), copy(frame.f)));
        Ok(())
    }
    fn energies(&mut self, frame: &EdrFrame) -> GmxResult<()> {
        self.frames.push(frame.clone());
        Ok(())
    }
    fn log(&mut self, text: &str) -> GmxResult<()> {
        self.log += text;
        Ok(())
    }
    fn message(&mut self, text: &str) -> GmxResult<()> {
        self.messages += text;
        Ok(())
    }
    fn last_state(&mut self, step: i64, _: f64, state: &DynamicsState) -> GmxResult<()> {
        self.last = Some((step, state.clone()));
        Ok(())
    }
}

fn load(name: &str) -> (InputRec, Mtop, TprState) {
    let path = refdata::path(&format!("runs/{name}.tpr"));
    let run = tpr::read(&std::fs::read(path).unwrap()).unwrap();
    (run.ir.unwrap(), run.mtop.unwrap(), run.state)
}

fn search(ir: &InputRec, mtop: &Mtop, state: &TprState, threads: usize) -> Record {
    let mut out = Record::default();
    let options = DynamicsOptions { threads, ..DynamicsOptions::default() };
    let mut run = Minimization::new(ir, mtop, state, options, true, &mut out).unwrap();
    run.run(&mut out).unwrap();
    assert!(!run.step(&mut out).unwrap());
    let (epot, fmax, atom) = run.lowest();
    assert!(epot.is_finite() && fmax > 0.0 && atom.is_some());
    assert_eq!(run.positions(), &out.last.as_ref().unwrap().1.x[..]);
    assert_eq!(run.steps_done(), out.last.as_ref().unwrap().0);
    out
}

/// The potential energy of a frame of the energy file.
fn potential(run: &Minimization<'_>, frame: &EdrFrame) -> f64 {
    let at = run.energy_names().iter().position(|n| n.name == "Potential").unwrap();
    frame.energies[at].e
}

const ALL: [&str; 6] = [
    "em-steep",
    "em-steep-settle",
    "em-steep-solute",
    "em-steep-frozen",
    "em-steep-done",
    "em-steep-small",
];

/// Every accepted step has a lower energy than the one before, the step size grows by a
/// fifth after it and halves otherwise, and what is written at the end is the lowest point.
#[test]
fn energies_only_go_down() {
    for name in ALL {
        let (ir, mtop, state) = load(name);
        let out = search(&ir, &mtop, &state, 1);
        let probe =
            Minimization::new(&ir, &mtop, &state, DynamicsOptions::default(), false, &mut ());
        let probe = probe.unwrap();
        let energies: Vec<f64> = out.frames.iter().map(|f| potential(&probe, f)).collect();
        // The last of them starts where no step lowers the energy.
        assert!(energies.len() > usize::from(name != "em-steep-small"), "{name}");
        assert!(energies.windows(2).all(|w| w[1] < w[0]), "{name}: {energies:?}");
        let steps: Vec<i64> = out.frames.iter().map(|f| f.step).collect();
        assert!(steps.windows(2).all(|w| w[1] > w[0]) && steps[0] == 0, "{name}");
        assert!(out.frames.iter().all(|f| f.t == f.step as f64 && f.nsum == 0), "{name}");

        // One line for each step, and a header in the log for each.
        let lines: Vec<&str> =
            out.messages.split(['\n', '\r']).filter(|l| l.starts_with("Step=")).collect();
        let (count, state) = out.last.as_ref().unwrap();
        assert_eq!(lines.len() as i64, *count, "{name}");
        assert_eq!(out.log.matches("           Step           Time\n").count() as i64, *count);
        assert_eq!(out.log.matches("   Energies (kJ/mol)\n").count(), steps.len(), "{name}");
        let size = |line: &str| -> f64 {
            let (_, rest) = line.split_once("Dmax= ").unwrap();
            rest.split_once(" nm").unwrap().0.parse().unwrap()
        };
        for (n, pair) in lines.windows(2).enumerate() {
            let accepted = steps.contains(&(n as i64));
            let factor = if n == 0 {
                1.0
            } else if accepted {
                1.2
            } else {
                0.5
            };
            let (before, after) = (size(pair[0]), size(pair[1]));
            // Two digits are printed, each half a unit of the last off.
            assert!((after - factor * before).abs() <= 0.12 * before, "{name} {n}: {pair:?}");
        }

        // The last frame of the trajectory is the lowest point, as the structure is.
        let (step, x, f) = out.trajectory.last().unwrap();
        assert_eq!(step, count, "{name}");
        assert_eq!(x.as_ref().unwrap(), &state.x, "{name}");
        // Forces are written with the last point unless the run input has none at all.
        let without_forces = ["em-steep-frozen", "em-steep-small"].contains(&name);
        assert_eq!(f.is_some(), !without_forces, "{name}");
        assert!(state.v.is_empty(), "{name}");
        let shown = format!("Potential Energy  = {:>14.7e}", energies.last().unwrap());
        let (mantissa, _) = shown.split_once('e').unwrap();
        assert!(out.messages.contains(mantissa), "{name}: {shown}\n{}", out.messages);
        assert!(out.messages.contains("\nwriting lowest energy coordinates.\n"), "{name}");
        assert!(out.log.ends_with(out.messages.rsplit("\n\n").next().unwrap()), "{name}");
    }
}

/// Frozen dimensions do not move, and water stays rigid.
#[test]
fn constraints_and_frozen_dimensions_are_kept() {
    // All atoms of water without constraints, frozen in one dimension. Rigid water would
    // move there: SETTLE does not know about frozen dimensions, as upstream.
    let (mut ir, mtop, state) = load("em-steep");
    ir.opts.n_freeze = vec![[0, 1, 0]];
    let out = search(&ir, &mtop, &state, 1);
    let start = state.x.as_ref().unwrap();
    let end = &out.last.as_ref().unwrap().1.x;
    let height = state.box_[1][1];
    let mut moved = 0;
    for (a, b) in start.iter().zip(end) {
        // Atoms are put into the box.
        let images = (a[1] - b[1]) / height;
        assert!((images - images.round()).abs() < 1e-6 && images.abs() < 1.5, "{a:?} {b:?}");
        moved += usize::from(a[0] != b[0] && a[2] != b[2]);
    }
    assert!(moved > start.len() / 2);
    assert!(out.messages.contains("did not converge"));

    let (ir, mtop, state) = load("em-steep-settle");
    let out = search(&ir, &mtop, &state, 1);
    let distance = |a: RVec, b: RVec| -> f64 {
        (0..3).map(|d| f64::from(a[d] - b[d]).powi(2)).sum::<f64>().sqrt()
    };
    let pairs = [(0, 1), (0, 2), (1, 2)];
    let first = out.trajectory[0].1.as_ref().unwrap();
    let of = |water: &[RVec]| pairs.map(|(a, b)| distance(water[a], water[b]));
    let lengths = first.chunks_exact(3).map(of).find(|l| l.iter().all(|&l| l < 0.5)).unwrap();
    assert!((lengths[0] - lengths[1]).abs() < 2e-6 && lengths[0] > 0.09 && lengths[2] > 0.15);
    assert!(out.trajectory.len() > 3);
    for (_, x, _) in &out.trajectory {
        for water in x.as_ref().unwrap().chunks_exact(3) {
            for ((a, b), length) in pairs.iter().zip(lengths) {
                // Molecules can be in two parts after their atoms were put into the box.
                let now = distance(water[*a], water[*b]);
                assert!((now - length).abs() < 2e-6 || now > 1.0, "{now} {length}");
            }
        }
    }
}

/// The number of threads does not change a bit (C6).
#[test]
fn threads_do_not_change_a_search() {
    for name in ["em-steep", "em-steep-solute"] {
        let (ir, mtop, state) = load(name);
        let one = search(&ir, &mtop, &state, 1);
        let three = search(&ir, &mtop, &state, 3);
        assert_eq!(one.messages, three.messages, "{name}");
        assert_eq!(one.frames, three.frames, "{name}");
        assert_eq!(one.trajectory, three.trajectory, "{name}");
    }
}

/// The ways a search ends.
#[test]
fn a_search_ends_by_forces_steps_or_step_size() {
    let (mut ir, mtop, state) = load("em-steep");
    let said = |ir: &InputRec| search(ir, &mtop, &state, 1).messages;

    ir.nsteps = 0;
    let text = said(&ir);
    assert!(text.contains("reached the maximum number of steps before the forces"), "{text}");
    assert!(text.contains("Steepest Descents did not converge to Fmax < 10 in 1 steps."));
    assert_eq!(text.matches("Step=").count(), 1);

    ir.nsteps = 3;
    assert!(said(&ir).contains("did not converge to Fmax < 10 in 4 steps."));

    // The forces of the start are small enough.
    ir.em_tol = 1e6;
    let text = said(&ir);
    assert!(text.contains("Steepest Descents converged to Fmax < 1e+06 in 1 steps\n"), "{text}");
    assert!(!text.contains("Energy minimization"), "{text}");

    // A first step that is too small to go on from; upstream calls that no convergence
    // when the number of steps has no limit.
    ir.em_tol = 10.0;
    ir.em_stepsize = 0.9e-6;
    for (steps, how) in [
        (-1, "did not converge to Fmax < 10 in 1 steps."),
        (50, "converged to machine precision in 1 steps,\nbut did not reach the requested Fmax"),
    ] {
        ir.nsteps = steps;
        let text = said(&ir);
        assert!(text.contains("tried to make a new step whose size was too\nsmall"), "{text}");
        assert!(text.contains(how), "{text}");
        assert!(!text.contains("constraint accuracy"), "{text}");
    }

    // With constraints there is one more hint.
    let (mut ir, mtop, state) = load("em-steep-settle");
    ir.em_stepsize = 0.9e-6;
    let text = search(&ir, &mtop, &state, 1).messages;
    assert!(text.contains("You might need to increase your constraint accuracy, or turn\noff"));
}

/// What a search cannot do is refused before it starts.
#[test]
fn what_is_refused() {
    let (ir, mtop, state) = load("em-steep-solute");
    let refused = |ir: &InputRec, options: DynamicsOptions| -> GmxError {
        match Minimization::new(ir, &mtop, &state, options, false, &mut ()) {
            Ok(_) => panic!("not refused"),
            Err(e) => e,
        }
    };
    let plain = DynamicsOptions::default;
    assert!(Minimization::is_wanted(&ir));
    let error = Dynamics::new(&ir, &mtop, &state, plain(), &mut ()).err().unwrap();
    assert!(matches!(error, GmxError::NotImplemented(_)), "{error:?}");

    let mut shake = ir.clone();
    shake.e_constr_alg = 1;
    let error = refused(&shake, plain());
    assert!(
        matches!(&error, GmxError::InvalidInput(m) if m.contains("Can not do energy minimization with SHAKE, use LINCS")),
        "{error:?}"
    );
    // L-BFGS with constraints, as upstream, and normal modes.
    let mut other = ir.clone();
    other.e_i = 6;
    assert!(Minimization::is_wanted(&other));
    let error = refused(&other, plain());
    assert!(
        matches!(&error, GmxError::InvalidInput(m) if m.starts_with(
            "The combination of constraints and L-BFGS minimization is not implemented. Either"
        )),
        "{error:?}"
    );
    other.e_i = 5;
    assert!(!Minimization::is_wanted(&other));
    assert!(matches!(refused(&other, plain()), GmxError::NotImplemented(_)));
    let card = DynamicsOptions { gpu: Some(0), ..plain() };
    assert!(matches!(refused(&ir, card), GmxError::NotImplemented(_)));

    let (dynamics, mtop, state) = load("md-nve");
    assert!(!Minimization::is_wanted(&dynamics));
    let error = Minimization::new(&dynamics, &mtop, &state, plain(), false, &mut ()).err().unwrap();
    assert!(matches!(error, GmxError::NotImplemented(_)), "{error:?}");
}

/// Conjugate gradients end with upstream's error when a trial cannot be constrained: the
/// first trial of rigid water with a step that upstream's `em-cg-settle` had to be made
/// smaller for.
#[test]
fn conjugate_gradients_stop_at_a_trial_that_cannot_be_constrained() {
    let (mut ir, mtop, state) = load("em-cg-settle");
    ir.em_stepsize = 1.0;
    let mut out = Record::default();
    let mut run =
        Minimization::new(&ir, &mtop, &state, DynamicsOptions::default(), true, &mut out).unwrap();
    let error = run.run(&mut out).unwrap_err();
    assert!(
        matches!(&error, GmxError::SimulationInstability(m) if m.starts_with(
            "The coordinates could not be constrained. Minimizer 'cg' can not handle \
             constraint failures, use minimizer 'steep' before using 'cg'."
        )),
        "{error:?}"
    );
    // The head and the forces of the start were told before.
    assert!(out.messages.contains("Polak-Ribiere Conjugate Gradients:\n"), "{}", out.messages);
    assert!(out.messages.contains("   F-Norm            = "), "{}", out.messages);
}

/// L-BFGS without a memory, with which upstream writes outside of its own, is refused.
#[test]
fn l_bfgs_needs_a_memory() {
    let (mut ir, mtop, state) = load("em-lbfgs");
    for corrections in [0, -3] {
        ir.nbfgscorr = corrections;
        let error =
            Minimization::new(&ir, &mtop, &state, DynamicsOptions::default(), false, &mut ())
                .err()
                .unwrap();
        assert!(
            matches!(&error, GmxError::InvalidInput(m) if m.contains("nbfgscorr")),
            "{error:?}"
        );
    }
    // Any number of threads gives the same search.
    ir.nbfgscorr = 2;
    ir.nsteps = 6;
    let one = search(&ir, &mtop, &state, 1);
    let three = search(&ir, &mtop, &state, 3);
    assert_eq!(one.messages, three.messages);
    assert!(one.messages.contains("Using 2 BFGS correction steps.\n\n"), "{}", one.messages);
    assert!(one.messages.contains("\rStep 6, Epot="), "{}", one.messages);
    assert!(!one.messages.contains("\rStep 7, Epot="), "{}", one.messages);
}

/// A point whose energy is not a number ends a search along lines with upstream's error,
/// at the step that upstream names, and not as a search that has converged (two atoms of
/// argon at one place).
#[test]
fn an_energy_that_is_not_finite_is_an_error() {
    for (name, text) in [("em-cg-overlap", "Step -1:"), ("em-lbfgs-overlap", "Step 0:")] {
        let (ir, mtop, state) = load(name);
        let mut out = Record::default();
        let options = DynamicsOptions::default();
        let error = Minimization::new(&ir, &mtop, &state, options, true, &mut out)
            .and_then(|mut run| run.run(&mut out))
            .err();
        assert!(
            matches!(&error, Some(GmxError::Internal(m)) if m.starts_with(text)
                && m.contains("The total potential energy is")
                && m.contains("which is not finite.")),
            "{name}: {error:?}"
        );
    }
}
