// SPDX-License-Identifier: LGPL-2.1-or-later
//! Short runs against those of `gmx mdrun` (`tests/refdata/runs`): energies of all steps,
//! and the box, positions, velocities and forces at the start and the end.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_integrate::SimdUpdate;
use gmx_integrate::dynamics::{
    Continuation, Dynamics, DynamicsOptions, DynamicsOutput, DynamicsState, Notice, TrajectoryFrame,
};
use gmx_io::cpt::Checkpoint;
use gmx_io::edr::{Block, EdrFrame, SubBlock};
use gmx_io::tpr::{InputRec, TprState};
use gmx_io::{edr, tpr, trr};
use gmx_testkit::refdata;
use gmx_topology::Mtop;

#[derive(Default)]
struct Record {
    frames: Vec<EdrFrame>,
    x: Vec<Vec<RVec>>,
    v: Vec<Vec<RVec>>,
    f: Vec<Vec<RVec>>,
    boxes: Vec<Matrix3>,
    log: String,
    notices: Vec<(i64, Notice)>,
    /// Steps in which a checkpoint is wanted, and what came.
    at: Vec<i64>,
    checkpoints: Vec<Checkpoint>,
}

impl DynamicsOutput for Record {
    fn trajectory(&mut self, frame: &TrajectoryFrame<'_>) -> GmxResult<()> {
        self.boxes.push(*frame.box_);
        self.f.extend(frame.f.map(<[RVec]>::to_vec));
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
    fn wants_checkpoint(&mut self, step: i64, _: bool) -> bool {
        self.at.contains(&step)
    }
    fn checkpoint(&mut self, checkpoint: Checkpoint) -> GmxResult<()> {
        self.checkpoints.push(checkpoint);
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
    let dynamics = Dynamics::new(&ir, &mtop, &state, options(), &mut out).unwrap();
    compare_run(dynamics, out, name, &state.box_, [energy, position, velocity])
}

/// The blocks about distance and orientation restraints.
fn compare_blocks(ours: &[Block], theirs: &[Block], what: &str) {
    assert_eq!(ours.len(), theirs.len(), "{what}");
    for (a, b) in ours.iter().zip(theirs) {
        assert_eq!((a.id, a.sub.len()), (b.id, b.sub.len()), "{what}");
        for (a, b) in a.sub.iter().zip(&b.sub) {
            let (SubBlock::Float(a), SubBlock::Float(b)) = (a, b) else {
                panic!("{what}: {a:?} {b:?}")
            };
            let d = difference(a, b);
            println!("{what}: block {d:.1e}");
            assert!(d < 1e-4, "{what}: {a:?} {b:?}");
        }
    }
}

fn compare_run(
    mut dynamics: Dynamics<'_>,
    mut out: Record,
    name: &str,
    b: &Matrix3,
    [energy, position, velocity]: [f64; 3],
) -> Record {
    let names = dynamics.energy_names().to_vec();
    dynamics.run(&mut out).unwrap();
    let path = |ext: &str| refdata::path(&format!("runs/{name}.{ext}"));
    let want = edr::EdrFile::read(&path("edr")).unwrap();
    assert_eq!(names, want.names, "{name}");
    assert_eq!(out.frames.len(), want.frames.len(), "{name}");

    let kinds = |unit: &'static str| names.iter().enumerate().filter(move |(_, n)| n.unit == unit);
    let largest = kinds("kJ/mol")
        .flat_map(|(i, _)| want.frames.iter().filter_map(move |f| Some(f.energies.get(i)?.e.abs())))
        .fold(0.0, f64::max);
    let volume = f64::from(b[0][0] * b[1][1] * b[2][2]);
    // From kJ/mol to bar.
    let to_pressure = 2.0 * 16.6054 / volume;
    let bound = |unit: &str, value: f64| match unit {
        "kJ/mol" => energy * largest,
        "bar" => energy * largest * to_pressure,
        "bar nm" => 2.0 * energy * largest * to_pressure * f64::from(b[2][2]),
        // Temperatures of small groups, for one.
        _ => 5.0 * energy * value.abs() + 1e-7,
    };
    for (i, term) in names.iter().enumerate() {
        for (a, b) in out.frames.iter().zip(&want.frames) {
            // Sums over one step are not in the file.
            let nsum = if a.nsum == 1 { 0 } else { a.nsum };
            assert_eq!((a.step, nsum, a.nsteps, a.t), (b.step, b.nsum, b.nsteps, b.t));
            assert_eq!(a.energies.len(), b.energies.len());
            if a.energies.is_empty() {
                continue;
            }
            let (ours, theirs) = (a.energies[i].e, b.energies[i].e);
            // In these small systems with boxes of 4 nm, what is left of the constraints is the
            // rounding of the positions, 2e-7 nm, relative to a bond of 0.1 nm.
            let limit = if term.name == "Constr. rmsd" && name.contains("nmr") {
                bound(&term.unit, theirs).max(5e-7)
            } else {
                bound(&term.unit, theirs)
            };
            assert!(
                (ours - theirs).abs() <= limit,
                "{name}, step {}, {}: {ours} instead of {theirs}, bound {limit:.1e}",
                a.step,
                term.name
            );
            if nsum > 0 {
                let sums = (a.energies[i].esum, b.energies[i].esum);
                let limit = f64::from(nsum) * bound(&term.unit, sums.1 / f64::from(nsum));
                assert!(
                    (sums.0 - sums.1).abs() <= limit,
                    "{name}, step {}, sum of {}: {sums:?}, bound {limit:.1e}",
                    a.step,
                    term.name
                );
            }
        }
    }
    for (a, b) in out.frames.iter().zip(&want.frames) {
        compare_blocks(&a.blocks, &b.blocks, &format!("{name}, step {}", a.step));
    }
    let theirs = trr::read_file(&path("trr")).unwrap();
    assert_eq!((out.x.len(), out.v.len()), (theirs.len(), theirs.len()));
    for (frame, (x, v)) in theirs.iter().zip(out.x.iter().zip(&out.v)) {
        let x = rms(x, &frame.x.as_ref().unwrap().to_f32());
        let v = rms(v, &frame.v.as_ref().unwrap().to_f32());
        println!("{name}, step {}: positions {x:.1e}, velocities {v:.1e}", frame.step);
        assert!(x < position && v < velocity, "{name}: {x} {v}");
    }
    let forces: Vec<_> = theirs.iter().filter_map(|f| f.f.as_ref()).collect();
    assert_eq!(out.f.len(), forces.len(), "{name}");
    for (ours, theirs) in out.f.iter().zip(forces) {
        let theirs = theirs.to_f32();
        let size = rms(&theirs, &vec![[0.0; 3]; theirs.len()]);
        let f = rms(ours, &theirs) / size;
        println!("{name}: forces {f:.1e}");
        assert!(f < 20.0 * energy, "{name}: forces {f}");
    }
    for (ours, frame) in out.boxes.iter().zip(&theirs) {
        for (a, b) in ours.iter().flatten().zip(frame.box_.unwrap().iter().flatten()) {
            assert!((f64::from(*a) - b).abs() < position, "{name}: {ours:?} {:?}", frame.box_);
        }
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
    md_angular_solute: "md-angular-solute",
    md_annealing: "md-annealing",
    md_berendsen: "md-berendsen",
    md_broken: "md-broken",
    md_com_groups: "md-com-groups",
    md_continuation: "md-continuation",
    md_cosine: "md-cosine",
    md_deform: "md-deform",
    md_init_step: "md-init-step",
    md_intervals: "md-intervals",
    md_intervals_pr: "md-intervals-pr",
    md_nmr: "md-nmr",
    md_no_energies: "md-no-energies",
    md_nosehoover: "md-nosehoover",
    md_nve: "md-nve",
    md_pr_each_step: "md-pr-each-step",
    md_short: "md-short",
    md_solute: "md-solute",
    md_tilted: "md-tilted",
    md_vrescale: "md-vrescale",
    md_vsite_step: "md-vsite-step",
    sd: "sd",
    sd_flexible: "sd-flexible",
    vv_andersen: "vv-andersen",
    vv_continuation: "vv-continuation",
    vv_init_step: "vv-init-step",
    vv_mttk: "vv-mttk",
    vv_mttk_intervals: "vv-mttk-intervals",
    vv_nmr: "vv-nmr",
    vv_nosehoover: "vv-nosehoover",
    vv_nve: "vv-nve",
    vv_vrescale: "vv-vrescale",
}

/// Largest difference of two lists of numbers relative to the largest of them.
fn difference<'a, T: Copy + Into<f64> + 'a>(
    a: impl IntoIterator<Item = &'a T>,
    b: impl IntoIterator<Item = &'a T>,
) -> f64 {
    let (a, b): (Vec<f64>, Vec<f64>) =
        (a.into_iter().map(|&v| v.into()).collect(), b.into_iter().map(|&v| v.into()).collect());
    assert_eq!(a.len(), b.len());
    let largest = b.iter().fold(1e-30, |m: f64, v| m.max(v.abs()));
    a.iter().zip(&b).fold(0.0, |m: f64, (a, b)| m.max((a - b).abs())) / largest
}

/// A checkpoint of the port has what that of `mdrun` has, both go on in the same way, and a
/// run that goes on is the run without interruption, but for `bound` (nm) in the positions.
fn go_on(name: &str, bound: f64) {
    let (ir, mtop, state) = load(name);
    let file = refdata::path(&format!("runs/{name}.cpt"));
    let theirs = Checkpoint::read(&file).unwrap();
    assert_eq!(theirs.header.step, 10);

    let mut whole = Record { at: vec![10], ..Record::default() };
    let mut run = Dynamics::new(&ir, &mtop, &state, options(), &mut whole).unwrap();
    run.run(&mut whole).unwrap();
    let end = run.state().clone();
    let [ours] = &whole.checkpoints[..] else { panic!("{name}: no checkpoint") };
    // What the port leaves to its caller.
    let mut header = ours.header.clone();
    for (to, from) in [
        (&mut header.version, &theirs.header.version),
        (&mut header.program, &theirs.header.program),
        (&mut header.time_stamp, &theirs.header.time_stamp),
        (&mut header.host, &theirs.header.host),
    ] {
        to.clone_from(from);
    }
    header.build.clone_from(&theirs.header.build);
    header.file_version = theirs.header.file_version;
    assert_eq!(header, theirs.header, "{name}");
    let (a, b) = (&ours.state, &theirs.state);
    let matrix = |a: Option<Matrix3>, b: Option<Matrix3>, bound: f64, what: &str| {
        assert_eq!(a.is_some(), b.is_some(), "{name}: {what}");
        let d = difference(a.iter().flatten().flatten(), b.iter().flatten().flatten());
        assert!(d < bound, "{name}: {what} {a:?} {b:?}");
    };
    matrix(a.box_, b.box_, 1e-6, "box");
    matrix(a.box_rel, b.box_rel, 1e-6, "box shape");
    matrix(a.box_velocity, b.box_velocity, 1e-4, "box velocity");
    matrix(a.pressure_prev, b.pressure_prev, 1e-3, "pressure");
    matrix(a.shake_virial_prev, b.shake_virial_prev, 1e-3, "constraint virial");
    matrix(a.force_virial_prev, b.force_virial_prev, 1e-3, "force virial");
    let list = |a: &Option<Vec<f64>>, b: &Option<Vec<f64>>, what: &str| {
        assert_eq!(a.is_some(), b.is_some(), "{name}: {what}");
        assert!(difference(a.iter().flatten(), b.iter().flatten()) < 3e-4, "{what} {a:?} {b:?}");
    };
    list(&a.nose_hoover_xi, &b.nose_hoover_xi, "xi");
    list(&a.nose_hoover_vxi, &b.nose_hoover_vxi, "vxi");
    list(&a.thermostat_integral, &b.thermostat_integral, "heat");
    list(&a.barostat_xi, &b.barostat_xi, "barostat xi");
    list(&a.barostat_vxi, &b.barostat_vxi, "barostat vxi");
    list(&a.barostat_integral.map(|v| vec![v]), &b.barostat_integral.map(|v| vec![v]), "work");
    let single = |v: Option<f32>| v.map(|v| vec![f64::from(v)]);
    list(&single(a.veta), &single(b.veta), "veta");
    list(&single(a.vol0), &single(b.vol0), "volume");
    list(&single(a.disre_init), &single(b.disre_init), "start of averaged distances");
    list(&single(a.orire_init), &single(b.orire_init), "start of averaged orientations");
    let many = |v: &Option<Vec<f32>>| v.as_ref().map(|v| v.iter().map(|&v| v.into()).collect());
    list(&many(&a.disre_rm3tav), &many(&b.disre_rm3tav), "averaged distances");
    list(&many(&a.orire_dtav), &many(&b.orire_dtav), "averaged orientations");
    assert!(rms(a.x.as_ref().unwrap(), b.x.as_ref().unwrap()) < 5e-7, "{name}");
    assert!(rms(a.v.as_ref().unwrap(), b.v.as_ref().unwrap()) < 1e-4, "{name}");
    let (a, b) = (ours.ekin.as_ref().unwrap(), theirs.ekin.as_ref().unwrap());
    let tensors = |a: &[Matrix3], b: &[Matrix3]| {
        difference(a.iter().flatten().flatten(), b.iter().flatten().flatten())
    };
    assert!(tensors(&a.half_step, &b.half_step) < 1e-5, "{name}: {a:?} {b:?}");
    assert!(tensors(&a.full_step, &b.full_step) < 1e-5, "{name}: {a:?} {b:?}");
    assert!(difference(&a.scale_full_step, &b.scale_full_step) < 1e-6, "{name}");
    assert!(difference(&a.scale_half_step, &b.scale_half_step) < 1e-6, "{name}");
    assert!(difference(&a.velocity_scale, &b.velocity_scale) < 1e-6, "{name}");
    assert!((a.mvcos - b.mvcos).abs() < 1e-2, "{name}: {} {}", a.mvcos, b.mvcos);
    let (a, b) = (ours.energy_history.as_ref().unwrap(), theirs.energy_history.as_ref().unwrap());
    assert_eq!(
        (a.num_steps, a.num_sum, a.num_steps_sim, a.num_sum_sim),
        (b.num_steps, b.num_sum, b.num_steps_sim, b.num_sum_sim),
        "{name}"
    );
    assert!(difference(&a.sum_sim, &b.sum_sim) < 1e-4, "{name}");

    // Go on from the checkpoint of `mdrun`, in new files.
    let goes_on = Continuation::new(&ir, &theirs, false).unwrap();
    let input = goes_on.input();
    assert_eq!((input.init_step, input.nsteps, input.simulation_part), (10, 10, 2));
    let mut out = Record::default();
    let run = Dynamics::resume(&goes_on, &mtop, &state, options(), &mut out).unwrap();
    compare_run(run, out, name, &state.box_, [2e-5, 1e-6, 1.5e-4]);

    // Go on from that of the port, read from a file, in the same files.
    let ours = Checkpoint::from_bytes(&ours.to_bytes().unwrap()).unwrap();
    let goes_on = Continuation::new(&ir, &ours, true).unwrap();
    let mut out = Record::default();
    let mut run = Dynamics::resume(&goes_on, &mtop, &state, options(), &mut out).unwrap();
    run.run(&mut out).unwrap();
    let moved = rms(&run.state().x, &end.x);
    assert!(moved <= bound && 100.0 * moved >= bound, "{name}: {moved}");
    if bound > 0.0 {
        return;
    }
    assert!(run.state() == &end, "{name}");
    let rest: Vec<_> = whole.frames.iter().filter(|f| f.step >= 10).collect();
    assert_eq!(out.frames.iter().collect::<Vec<_>>(), rest, "{name}");
    let summary = |log: &str| log[log.find("A V E R A G E S").unwrap()..].to_owned();
    assert_eq!(summary(&out.log), summary(&whole.log), "{name}");
}

macro_rules! continued {
    ($($test:ident: $name:literal, $bound:literal;)*) => {
        $(
            #[test]
            fn $test() {
                go_on($name, $bound);
            }
        )*
    };
}

// MTTK coupling loses a virial (F-79), the cosine profile its velocity (F-80), and the
// deformation of the box starts anew from the box of the checkpoint, which rounds it. The
// averages of orientation restraints lose their scale and reference (F-123, F-124).
continued! {
    cpt_avek: "cpt-avek", 0.0;
    cpt_avek_mttk: "cpt-avek-mttk", 2e-3;
    cpt_bd: "cpt-bd", 0.0;
    cpt_cosine: "cpt-cosine", 1e-6;
    cpt_deform: "cpt-deform", 1e-7;
    cpt_md: "cpt-md", 0.0;
    cpt_nmr: "cpt-nmr", 1e-3;
    cpt_sd: "cpt-sd", 0.0;
    cpt_solute: "cpt-solute", 0.0;
    cpt_vv: "cpt-vv", 0.0;
    cpt_vv_nmr: "cpt-vv-nmr", 1e-3;
    cpt_vv_mttk: "cpt-vv-mttk", 2e-3;
    cpt_vv_vrescale: "cpt-vv-vrescale", 0.0;
}

/// The energies of this protein are small. Rounding of positions (2e-7 nm) in the 110 constraint
/// forces, which are 2.5e5 kJ/mol/nm² times that for hydrogens, gives about 0.04 kJ/mol in the
/// virial, near the bound of the other runs.
#[test]
fn md_nmr_averages() {
    compare("md-nmr-averages", 5e-5, 1e-6, 1.5e-4);
}

/// The shifts that make molecules whole are those of the last pair search, also when an atom has
/// passed half a box length since. There are frames with restraints and without energies.
#[test]
fn md_nmr_linked() {
    let out = compare("md-nmr-linked", 5e-5, 1e-6, 1.5e-4);
    assert_eq!(out.frames.len(), 21);
    assert_eq!(out.frames.iter().filter(|f| f.energies.is_empty()).count(), 16);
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

/// The state at the start of the last step is that in the trajectory.
#[test]
fn the_last_state_is_given() {
    struct Last(Vec<(i64, DynamicsState)>);
    impl DynamicsOutput for Last {
        fn last_state(&mut self, step: i64, _: f64, state: &DynamicsState) -> GmxResult<()> {
            self.0.push((step, state.clone()));
            Ok(())
        }
    }
    let (ir, mtop, state) = load("md-short");
    let (mut last, mut record) = (Last(Vec::new()), Record::default());
    Dynamics::new(&ir, &mtop, &state, options(), &mut ()).unwrap().run(&mut last).unwrap();
    Dynamics::new(&ir, &mtop, &state, options(), &mut ()).unwrap().run(&mut record).unwrap();
    let [(7, state)] = &last.0[..] else { panic!("{:?}", last.0.len()) };
    assert_eq!((&state.x, &state.v), (record.x.last().unwrap(), record.v.last().unwrap()));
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
    let changes: [fn(&mut InputRec); 5] = [
        // Steepest descent.
        |ir| ir.e_i = 1,
        // Velocity Verlet with the Parrinello-Rahman barostat.
        |ir| (ir.e_i, ir.epc) = (10, 2),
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
    // Andersen coupling of single atoms does not know constraints, and only a barostat with
    // chains needs an ensemble temperature.
    let refused = |name: &str, change: fn(&mut InputRec)| {
        let (mut ir, mtop, state) = load(name);
        change(&mut ir);
        new(&ir, &mtop, &state).is_err()
    };
    assert!(refused("vv-andersen", |ir| ir.etc = 4));
    assert!(refused("vv-mttk", |ir| ir.ensemble_temperature_setting = 2));
    assert!(!refused("vv-nosehoover", |ir| ir.ensemble_temperature_setting = 2));
    let short = TprState { x: Some(vec![[0.0; 3]; 3]), ..state.clone() };
    assert!(new(&ir, &mtop, &short).is_err());
    assert!(new(&ir, &mtop, &TprState { x: None, ..state }).is_err());
}

#[test]
fn checkpoints_that_do_not_fit_are_refused() {
    let (ir, mtop, state) = load("cpt-md");
    let good = Checkpoint::read(&refdata::path("runs/cpt-md.cpt")).unwrap();
    let resume = |cpt: &Checkpoint| {
        let goes_on = Continuation::new(&ir, cpt, true)?;
        Dynamics::resume(&goes_on, &mtop, &state, options(), &mut ()).map(|_| ())
    };
    resume(&good).unwrap();
    let changes: [fn(&mut Checkpoint); 12] = [
        |c| c.header.integrator = 3,
        |c| c.header.step = 21,
        |c| c.header.step = i64::MIN,
        |c| c.header.modular_simulator = true,
        |c| c.header.num_atoms = 1,
        |c| c.state.nose_hoover_xi = Some(vec![0.0]),
        |c| c.state.thermostat_integral = None,
        |c| c.state.thermostat_integral = Some(vec![0.0; 2]),
        |c| c.state.x = Some(vec![[0.0; 3]; 3]),
        |c| c.ekin.as_mut().unwrap().half_step.clear(),
        |c| c.ekin.as_mut().unwrap().velocity_scale.push(1.0),
        |c| c.energy_history.as_mut().unwrap().sum_sim.clear(),
    ];
    for (i, change) in changes.into_iter().enumerate() {
        let mut bad = good.clone();
        change(&mut bad);
        assert!(resume(&bad).is_err(), "change {i}");
    }
    // At the last step there is still that one to do; without kinetic energies they are
    // computed.
    let mut last = good.clone();
    last.header.step = 20;
    last.ekin = None;
    let goes_on = Continuation::new(&ir, &last, false).unwrap();
    let mut run = Dynamics::resume(&goes_on, &mtop, &state, options(), &mut ()).unwrap();
    assert!(!run.step(false, &mut ()).unwrap());
    // A run without end has none after a checkpoint either.
    let endless = InputRec { nsteps: -1, ..ir.clone() };
    assert_eq!(Continuation::new(&endless, &good, false).unwrap().input().nsteps, -1);
}

/// The energy of water with rigid molecules is conserved over 4 ps. With the same list, which
/// has little buffer, `gmx mdrun` misses some pairs and drifts by 7.07e-4 kJ/mol/ps per atom.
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
    assert!(drift.abs() < 5e-5, "{drift}");
}
