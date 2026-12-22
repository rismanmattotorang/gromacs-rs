// SPDX-License-Identifier: LGPL-2.1-or-later
//! Short runs against those of `gmx mdrun` (`tests/refdata/runs`): energies of all steps,
//! and positions and velocities at the end.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::{GmxError, GmxResult, RVec};
use gmx_integrate::SimdUpdate;
use gmx_integrate::dynamics::{Dynamics, DynamicsOptions, DynamicsOutput, Notice, TrajectoryFrame};
use gmx_io::edr::EdrFrame;
use gmx_io::tpr::{InputRec, TprState};
use gmx_io::{edr, tpr, trr};
use gmx_testkit::refdata;
use gmx_topology::Mtop;

#[derive(Default)]
struct Record {
    frames: Vec<EdrFrame>,
    x: Vec<Vec<RVec>>,
    v: Vec<Vec<RVec>>,
    log: String,
    notices: Vec<(i64, Notice)>,
}

impl DynamicsOutput for Record {
    fn trajectory(&mut self, frame: &TrajectoryFrame<'_>) -> GmxResult<()> {
        self.x.extend(frame.x.map(<[RVec]>::to_vec));
        self.v.extend(frame.v.map(<[RVec]>::to_vec));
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
    fn notice(&mut self, step: i64, notice: Notice) {
        self.notices.push((step, notice));
    }
}

fn rms(a: &[RVec], b: &[RVec]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: f64 =
        a.iter().flatten().zip(b.iter().flatten()).map(|(a, b)| f64::from(a - b).powi(2)).sum();
    (sum / a.len() as f64).sqrt()
}

fn load(name: &str) -> (InputRec, Mtop, TprState) {
    let path = refdata::path(&format!("runs/{name}.tpr"));
    let run = tpr::read(&std::fs::read(path).unwrap()).unwrap();
    (run.ir.unwrap(), run.mtop.unwrap(), run.state)
}

/// The build of GROMACS that wrote the files uses fused multiply-add.
fn options() -> DynamicsOptions {
    DynamicsOptions { simd: SimdUpdate::Fused, ..DynamicsOptions::default() }
}

/// Both programs sum forces in another order, so that they differ by rounding from the
/// first step on. `energy` is the largest difference of energies and virials allowed,
/// relative to the largest of them; the pressure follows from it. `position` (nm) and
/// `velocity` (nm/ps) bound the root mean square differences at the last step.
fn compare(name: &str, energy: f64, position: f64, velocity: f64) -> Record {
    let (ir, mtop, state) = load(name);
    let mut out = Record::default();
    let mut dynamics = Dynamics::new(&ir, &mtop, &state, options(), &mut out).unwrap();
    let names = dynamics.energy_names().to_vec();
    dynamics.run(&mut out).unwrap();
    let path = |ext: &str| refdata::path(&format!("runs/{name}.{ext}"));
    let want = edr::EdrFile::read(&path("edr")).unwrap();
    assert_eq!(names, want.names, "{name}");
    assert_eq!(out.frames.len(), want.frames.len(), "{name}");

    let kinds = |unit: &'static str| names.iter().enumerate().filter(move |(_, n)| n.unit == unit);
    let largest = kinds("kJ/mol")
        .flat_map(|(i, _)| want.frames.iter().map(move |f| f.energies[i].e.abs()))
        .fold(0.0, f64::max);
    let b = state.box_;
    let volume = f64::from(b[0][0] * b[1][1] * b[2][2]);
    // From kJ/mol to bar.
    let to_pressure = 2.0 * 16.6054 / volume;
    for (i, term) in names.iter().enumerate() {
        for (a, b) in out.frames.iter().zip(&want.frames) {
            // Sums over one step are not in the file.
            let nsum = if a.nsum == 1 { 0 } else { a.nsum };
            assert_eq!((a.step, nsum, a.nsteps, a.t), (b.step, b.nsum, b.nsteps, b.t));
            let (ours, theirs) = (a.energies[i].e, b.energies[i].e);
            let bound = match term.unit.as_str() {
                "kJ/mol" => energy * largest,
                "bar" => energy * largest * to_pressure,
                "bar nm" => 2.0 * energy * largest * to_pressure * f64::from(state.box_[2][2]),
                // Temperatures of small groups, for one.
                _ => 5.0 * energy * theirs.abs() + 1e-7,
            };
            let step = a.step;
            assert!(
                (ours - theirs).abs() <= bound,
                "{name}, step {step}, {}: {ours} instead of {theirs}, bound {bound:.1e}",
                term.name
            );
        }
    }
    let theirs = trr::read_file(&path("trr")).unwrap();
    assert_eq!((out.x.len(), out.v.len()), (theirs.len(), theirs.len()));
    for (frame, (x, v)) in theirs.iter().zip(out.x.iter().zip(&out.v)) {
        let x = rms(x, &frame.x.as_ref().unwrap().to_f32());
        let v = rms(v, &frame.v.as_ref().unwrap().to_f32());
        println!("{name}, step {}: positions {x:.1e}, velocities {v:.1e}", frame.step);
        assert!(x < position && v < velocity, "{name}: {x} {v}");
    }
    out
}

macro_rules! runs {
    ($($test:ident: $name:literal,)*) => {
        $(
            #[test]
            fn $test() {
                compare($name, 2e-5, 1e-6, 1.5e-4);
            }
        )*
    };
}

runs! {
    avek_mttk: "avek-mttk",
    avek_nosehoover: "avek-nosehoover",
    avek_nve: "avek-nve",
    bd: "bd",
    bd_friction: "bd-friction",
    md_annealing: "md-annealing",
    md_berendsen: "md-berendsen",
    md_cosine: "md-cosine",
    md_deform: "md-deform",
    md_nosehoover: "md-nosehoover",
    md_nve: "md-nve",
    md_pr_each_step: "md-pr-each-step",
    md_solute: "md-solute",
    md_vrescale: "md-vrescale",
    sd: "sd",
    sd_flexible: "sd-flexible",
    vv_andersen: "vv-andersen",
    vv_mttk: "vv-mttk",
    vv_nosehoover: "vv-nosehoover",
    vv_nve: "vv-nve",
    vv_vrescale: "vv-vrescale",
}

/// SHAKE stops at a tolerance, sometimes one iteration earlier or later.
#[test]
fn md_shake() {
    compare("md-shake", 2e-4, 5e-6, 5e-4);
}

/// A few molecules, whose energies are sums of larger terms that cancel.
#[test]
fn md_groups() {
    compare("md-groups", 2e-4, 1e-6, 1.5e-4);
}

#[test]
fn md_angular() {
    let out = compare("md-angular", 2e-5, 1e-6, 1.5e-4);
    // Water starts to rotate as a whole, which is reported once.
    assert!(matches!(out.notices[..], [(0, Notice::CenterOfMass(_))]), "{:?}", out.notices);
    assert!(out.log.contains("Initial temperature: "));
    assert!(out.log.contains("A V E R A G E S"));
}

/// The run ends where the input says, or earlier when it is told to.
#[test]
fn a_run_ends() {
    let (ir, mtop, state) = load("md-vrescale");
    let mut run = Dynamics::new(&ir, &mtop, &state, options(), &mut ()).unwrap();
    assert_eq!(run.next_step(), 0);
    for step in 1..=20 {
        assert!(run.step(false, &mut ()).unwrap());
        assert_eq!(run.next_step(), step);
    }
    assert!(!run.step(false, &mut ()).unwrap());
    let end = run.state().clone();
    assert!(!run.step(false, &mut ()).unwrap());
    assert_eq!((run.next_step(), run.state()), (21, &end));

    let mut run = Dynamics::new(&ir, &mtop, &state, options(), &mut ()).unwrap();
    let mut out = Record::default();
    for _ in 0..3 {
        assert!(run.step(false, &mut out).unwrap());
    }
    // The last step writes energies, whatever the interval.
    assert!(!run.step(true, &mut out).unwrap());
    assert_eq!(out.frames.iter().map(|f| f.step).collect::<Vec<_>>(), [0, 3]);
}

#[test]
fn what_is_missing_is_refused() {
    let (ir, mtop, state) = load("md-nve");
    let new = |ir: &InputRec, mtop: &Mtop, state: &TprState| {
        Dynamics::new(ir, mtop, state, options(), &mut ()).map(|_| ())
    };
    new(&ir, &mtop, &state).unwrap();
    let changes: [fn(&mut InputRec); 4] = [
        // Steepest descent.
        |ir| ir.e_i = 1,
        |ir| ir.sim_temp = true,
        |ir| ir.e_swap_coords = 1,
        |ir| ir.imd = true,
    ];
    for change in changes {
        let mut ir = ir.clone();
        change(&mut ir);
        assert!(matches!(new(&ir, &mtop, &state), Err(GmxError::NotImplemented(_))));
    }
    let changes: [fn(&mut InputRec); 4] =
        [|ir| ir.etc = 9, |ir| ir.epct = 9, |ir| ir.comm_mode = 9, |ir| ir.opts.nrdf.clear()];
    for change in changes {
        let mut ir = ir.clone();
        change(&mut ir);
        assert!(matches!(new(&ir, &mtop, &state), Err(GmxError::InvalidInput(_))));
    }
    let short = TprState { x: Some(vec![[0.0; 3]; 3]), ..state.clone() };
    assert!(new(&ir, &mtop, &short).is_err());
    assert!(new(&ir, &mtop, &TprState { x: None, ..state }).is_err());
}

/// The energy of water with rigid molecules is conserved over 4 ps. The
/// pair list has little buffer; `gmx mdrun` drifts by 7.07e-4 kJ/mol/ps per atom.
#[test]
#[ignore = "takes minutes without optimisation"]
fn energy_is_conserved() {
    let (mut ir, mtop, state) = load("md-nve");
    ir.nsteps = 2000;
    let mut out = Record::default();
    let mut run = Dynamics::new(&ir, &mtop, &state, options(), &mut out).unwrap();
    run.run(&mut out).unwrap();
    let line = out.log.lines().find(|l| l.contains("energy drift")).unwrap();
    println!("{line}");
    let drift: f64 = line.split_whitespace().nth(3).unwrap().parse().unwrap();
    assert!((drift - 7.07e-4).abs() < 1.5e-4, "{drift}");
}
