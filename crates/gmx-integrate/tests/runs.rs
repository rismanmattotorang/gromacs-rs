// SPDX-License-Identifier: LGPL-2.1-or-later
//! Short runs against those of `gmx mdrun` (`tests/refdata/runs`): energies of all steps,
//! and the box, positions, velocities and forces at the start and the end.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;

use gmx_bonded::BondedTables;
use gmx_bonded::table_files::read_bonded_tables;
use gmx_core::{DVec, GmxError, GmxResult, Matrix3, RVec};
use gmx_integrate::SimdUpdate;
use gmx_integrate::dynamics::{
    Continuation, Dynamics, DynamicsOptions, DynamicsOutput, DynamicsState, Notice, TrajectoryFrame,
};
use gmx_integrate::pull::output::{PullFile, header};
use gmx_integrate::walls::read_wall_tables;
use gmx_io::cpt::{Checkpoint, PullHistory};
use gmx_io::edr::{Block, EdrFrame, SubBlock, block_id};
use gmx_io::kvt::KvtValue;
use gmx_io::tpr::{InputRec, TprState};
use gmx_io::xvg::XvgFormat;
use gmx_io::{edr, tpr, trr, xvg};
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
    /// The lines of `dhdl.xvg`.
    free_energy: String,
    /// The lines of `pullx.xvg` and `pullf.xvg`.
    pull: [String; 2],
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
    fn free_energy(&mut self, line: &str) -> GmxResult<()> {
        self.free_energy += line;
        Ok(())
    }
    fn pull(&mut self, file: PullFile, line: &str) -> GmxResult<()> {
        self.pull[usize::from(file == PullFile::Forces)] += line;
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
/// The tables for bonded interactions that a system needs, if any.
fn tables(mtop: &Mtop) -> BondedTables {
    let files = ["d0", "b2", "b0", "a1"].map(|t| format!("runs/table_{t}.xvg"));
    let read = |file: &str| xvg::read(&std::fs::read(refdata::path(file)).unwrap());
    read_bonded_tables(mtop, &files, read).unwrap().0
}

fn compare(name: &str, energy: f64, position: f64, velocity: f64) -> Record {
    let (ir, mtop, state) = load(name);
    let mut out = Record::default();
    let read = |file: &str| xvg::read(&std::fs::read(file).unwrap());
    let walls = refdata::path("runs/table.xvg");
    let (wall_tables, _) = read_wall_tables(&ir, &mtop, walls.to_str().unwrap(), read).unwrap();
    let options = DynamicsOptions { bonded_tables: tables(&mtop), wall_tables, ..options() };
    let dynamics = Dynamics::new(&ir, &mtop, &state, options, &mut out).unwrap();
    compare_run(dynamics, out, name, &state.box_, [energy, position, velocity])
}

/// The blocks about distance and orientation restraints, and those with differences and
/// derivatives of the energy to λ, which are differences of energies up to `energy`.
fn compare_blocks(ours: &[Block], theirs: &[Block], energy: f64, what: &str) {
    let close = |a: &[f64], b: &[f64]| {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= energy)
    };
    assert_eq!(ours.len(), theirs.len(), "{what}");
    for (a, b) in ours.iter().zip(theirs) {
        assert_eq!((a.id, a.sub.len()), (b.id, b.sub.len()), "{what}");
        let id = a.id;
        for (a, b) in a.sub.iter().zip(&b.sub) {
            let (a, b) = match (a, b) {
                (SubBlock::Float(a), SubBlock::Float(b)) if id == block_id::DH_RAW => {
                    let [a, b] = [a, b].map(|v| v.iter().map(|&v| v.into()).collect::<Vec<_>>());
                    assert!(close(&a, &b), "{what}: {a:?} {b:?}");
                    continue;
                }
                (SubBlock::Float(a), SubBlock::Float(b)) => (a, b),
                (SubBlock::Double(a), SubBlock::Double(b)) => {
                    assert!(close(a, b), "{what}: {a:?} {b:?}");
                    continue;
                }
                _ => {
                    assert_eq!(a, b, "{what}");
                    continue;
                }
            };
            let d = difference(a, b);
            println!("{what}: block {d:.1e}");
            assert!(d < 1e-4, "{what}: {a:?} {b:?}");
        }
    }
}

/// Coordinates have six digits, of which the last can differ by one; forces of constraints follow from the rounding of positions.
fn compare_pull(ours: &str, theirs: &str, forces: bool, file: &Path) {
    let head = |text: &str| {
        text.lines().filter(|l| l.starts_with('@')).map(str::to_owned).collect::<Vec<_>>()
    };
    assert_eq!(head(ours), head(theirs), "{file:?}");
    let rows = |text: &str| -> Vec<Vec<f64>> {
        let lines = text.lines().filter(|l| !l.starts_with('@'));
        lines.map(|l| l.split('\t').map(|v| v.parse().unwrap()).collect()).collect()
    };
    let (ours, theirs) = (rows(ours), rows(theirs));
    assert_eq!(ours.len(), theirs.len(), "{file:?}");
    let largest = theirs.iter().flat_map(|r| &r[1..]).fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut worst = 0.0_f64;
    for (a, b) in ours.iter().zip(&theirs) {
        assert_eq!((a.len(), a[0]), (b.len(), b[0]), "{file:?}");
        for (a, b) in a[1..].iter().zip(&b[1..]) {
            worst = worst.max((a - b).abs() / if forces { largest } else { b.abs().max(1.0) });
        }
    }
    println!("{}: {worst:.1e} of {largest}", file.display());
    // Between two builds of GROMACS it is up to 3e-3.
    let constraint = ["constraint", "mttk", "sd", "vv", "cpt"]
        .iter()
        .any(|n| file.file_name().is_some_and(|f| f.to_string_lossy().contains(n)));
    let bound = match (forces, constraint) {
        (false, _) => 1.1e-5,
        (true, false) => 1e-5,
        (true, true) => 5e-3,
    };
    assert!(worst <= bound, "{file:?}: {worst}");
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
    let small = name.contains("nmr") || name.contains("fep");
    // The dipole is a sum that can cancel: of 0.8 e times the rounding of positions, 2e-7 nm.
    let dipole = 48.0 * 0.8 * 2e-7 * (3.0 * out.x[0].len() as f64).sqrt();
    let bound = |unit: &str, value: f64| match unit {
        "D" => (5.0 * energy * value.abs()).max(dipole),
        "kJ/mol" => energy * largest,
        "bar" => energy * largest * to_pressure,
        "bar nm" => 2.0 * energy * largest * to_pressure * f64::from(b[2][2]),
        // Temperatures of small groups, for one.
        _ => 5.0 * energy * value.abs() + 1e-7,
    };
    // The perturbed systems have 60 molecules, so that the largest energy is small. Rounding of
    // the positions, 2e-7 nm, is a force of m * 0.2 nm/ps² in a constraint of 0.1 nm, which is
    // 0.01 kJ/mol in the virial for a mass of 1 u. All atoms of state B have 10 u. With velocity
    // Verlet and the light atoms of `fep-expanded-minvar` it reaches 0.24 kJ/mol after 20 steps.
    // In `fep-tempering-chains` two builds of GROMACS differ by 0.39 kJ/mol from each other.
    let virial_factor = |term: &str| {
        let virial = ["Vir", "Pres", "#Surf"].iter().any(|start| term.starts_with(start));
        match name {
            // The pressure drives the box.
            _ if term.starts_with("Box-Vel") => 2.0,
            _ if !virial => 1.0,
            "fep-a-to-b" | "fep-sd" | "fep-vv" | "fep-expanded-minvar" | "fep-tempering-chains" => {
                15.0
            }
            // The virial of a constrained group has the rounding of its positions times its mass
            // over the square of the time step, 0.3 kJ/mol for 1.2e-7 nm; the next step makes up
            // for it. Two builds of GROMACS differ by up to 0.3 kJ/mol from each other in these
            // runs, and by 1.8 with the short step of the last.
            "pull-constraint" | "pull-mttk" | "pull-sd" | "pull-vv" | "cpt-pull"
            | "cpt-vv-pull" => 7.5,
            "pull-only-constraint" => 25.0,
            _ if name.contains("fep-lengths") => 15.0,
            // Noise in the last bit of the PME solver changes these by up to 0.3 kJ/mol, and
            // two builds of GROMACS differ by as much.
            _ if name.contains("fep") => 10.0,
            _ => 1.0,
        }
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
            // In these small systems with boxes of 3 or 4 nm, what is left of the constraints is
            // the rounding of the positions, 2e-7 nm, relative to a bond of 0.1 nm: in the
            // perturbed ones there are only five.
            let limit = if term.name == "Constr. rmsd" && small {
                bound(&term.unit, theirs).max(if name.contains("fep") { 2.5e-6 } else { 5e-7 })
            } else {
                bound(&term.unit, theirs)
            };
            let limit = limit * virial_factor(&term.name);
            assert!(
                (ours - theirs).abs() <= limit,
                "{name}, step {}, {}: {ours} instead of {theirs}, bound {limit:.1e}",
                a.step,
                term.name
            );
            if nsum > 0 {
                let sums = (a.energies[i].esum, b.energies[i].esum);
                let limit = f64::from(nsum)
                    * bound(&term.unit, sums.1 / f64::from(nsum))
                    * virial_factor(&term.name);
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
        compare_blocks(&a.blocks, &b.blocks, energy * largest, &format!("{name}, step {}", a.step));
    }
    if path("xvg").exists() {
        let text = std::fs::read_to_string(path("xvg")).unwrap();
        let theirs = text.lines().filter(|l| !l.starts_with('@'));
        assert_eq!(out.free_energy.lines().count(), theirs.clone().count(), "{name}");
        for (a, b) in out.free_energy.lines().zip(theirs) {
            let (a, b): (Vec<_>, Vec<_>) =
                (a.split_whitespace().collect(), b.split_whitespace().collect());
            assert_eq!((a.len(), a[0]), (b.len(), b[0]), "{name}");
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                let d = a.parse::<f64>().unwrap() - b.parse::<f64>().unwrap();
                assert!(d.abs() <= energy * largest, "{name}: column {i}, {a} instead of {b}");
            }
        }
    } else {
        assert!(out.free_energy.is_empty(), "{name}");
    }
    let start = dynamics.pull().map_or([String::new(), String::new()], |pull| {
        [PullFile::Coordinates, PullFile::Forces]
            .map(|file| header(pull, file, "", XvgFormat::Xmgrace).unwrap())
    });
    for (i, name) in ["pullx.xvg", "pullf.xvg"].into_iter().enumerate() {
        let text = std::fs::read_to_string(path(name)).unwrap_or_default();
        compare_pull(&(start[i].clone() + &out.pull[i]), &text, i == 1, &path(name));
    }
    let theirs = trr::read_file(&path("trr")).unwrap();
    assert_eq!((out.x.len(), out.v.len()), (theirs.len(), theirs.len()));
    for (frame, (x, v)) in theirs.iter().zip(out.x.iter().zip(&out.v)) {
        let x = rms(x, &frame.x.as_ref().unwrap().to_f32());
        let v = rms(v, &frame.v.as_ref().unwrap().to_f32());
        // The same rounding, over a step of 0.001 ps.
        let velocity = if name.starts_with("fep") { 2.0 * velocity } else { velocity };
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
    fep_a_to_b: "fep-a-to-b",
    fep_cmap: "fep-cmap",
    fep_coul: "fep-coul",
    fep_counter_charge: "fep-counter-charge",
    fep_expanded: "fep-expanded",
    fep_expanded_bar: "fep-expanded-bar",
    fep_expanded_minvar: "fep-expanded-minvar",
    fep_expanded_wwl: "fep-expanded-wwl",
    fep_frozen: "fep-frozen",
    fep_gapsys: "fep-gapsys",
    fep_intramol: "fep-intramol",
    fep_lengths_md: "fep-lengths-md",
    fep_lengths_shake: "fep-lengths-shake",
    fep_lengths_vv: "fep-lengths-vv",
    fep_linear: "fep-linear",
    fep_ljpme: "fep-ljpme",
    fep_long: "fep-long",
    fep_net_charge: "fep-net-charge",
    fep_posres: "fep-posres",
    fep_relative: "fep-relative",
    fep_restraints: "fep-restraints",
    fep_sd: "fep-sd",
    fep_slab: "fep-slab",
    fep_slow_lincs: "fep-slow-lincs",
    fep_tempering: "fep-tempering",
    fep_tempering_both: "fep-tempering-both",
    fep_tempering_chains: "fep-tempering-chains",
    fep_tempering_mttk: "fep-tempering-mttk",
    fep_together: "fep-together",
    fep_vdw: "fep-vdw",
    fep_vdw_alone: "fep-vdw-alone",
    fep_vv: "fep-vv",
    fep_walls: "fep-walls",
    fep_vv_mttk: "fep-vv-mttk",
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
    md_nmr_tables: "md-nmr-tables",
    md_no_energies: "md-no-energies",
    md_nosehoover: "md-nosehoover",
    md_nve: "md-nve",
    md_p3m: "md-p3m",
    pull_absolute: "pull-absolute",
    pull_angles: "pull-angles",
    pull_bd: "pull-bd",
    pull_constraint: "pull-constraint",
    pull_cosine: "pull-cosine",
    pull_cylinder: "pull-cylinder",
    pull_distances: "pull-distances",
    pull_fep: "pull-fep",
    pull_mttk: "pull-mttk",
    pull_only_constraint: "pull-only-constraint",
    pull_peptide: "pull-peptide",
    pull_sd: "pull-sd",
    pull_vv: "pull-vv",
    md_p3m_ljpme: "md-p3m-ljpme",
    md_pr_each_step: "md-pr-each-step",
    md_short: "md-short",
    md_solute: "md-solute",
    md_tilted: "md-tilted",
    md_vrescale: "md-vrescale",
    md_vsite_step: "md-vsite-step",
    md_walls: "md-walls",
    md_walls_ewald: "md-walls-ewald",
    sd: "sd",
    sd_flexible: "sd-flexible",
    sd_walls_tables: "sd-walls-tables",
    vv_andersen: "vv-andersen",
    vv_continuation: "vv-continuation",
    vv_init_step: "vv-init-step",
    vv_mttk: "vv-mttk",
    vv_mttk_intervals: "vv-mttk-intervals",
    vv_nmr: "vv-nmr",
    vv_nosehoover: "vv-nosehoover",
    vv_nve: "vv-nve",
    vv_vrescale: "vv-vrescale",
    vv_walls: "vv-walls",
    vv_walls_mttk: "vv-walls-mttk",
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
    let end = run.state().unwrap().clone();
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
    let centres = |v: &Option<Vec<DVec>>| v.as_ref().map(|v| v.as_flattened().to_vec());
    list(&centres(&a.pull_com_prev_step), &centres(&b.pull_com_prev_step), "pull groups");
    match (&ours.pull_history, &theirs.pull_history) {
        (Some(a), Some(b)) => {
            let counts = |h: &PullHistory| [h.num_values_in_x_sum, h.num_values_in_f_sum];
            assert_eq!(counts(a), counts(b), "{name}");
            let sums = |h: &PullHistory| {
                let c = h.coordinates.iter();
                let c = c.flat_map(|c| [&[c.value, c.value_ref], c.dr.as_flattened()].concat());
                Some(c.chain(h.groups.as_flattened().iter().copied()).collect())
            };
            list(&sums(a), &sums(b), "sums of pull coordinates");
        }
        (a, b) => assert_eq!(a.is_some(), b.is_some(), "{name}"),
    }
    assert!(rms(a.x.as_ref().unwrap(), b.x.as_ref().unwrap()) < 5e-7, "{name}");
    assert!(rms(a.v.as_ref().unwrap(), b.v.as_ref().unwrap()) < 1e-4, "{name}");
    let (a, b) = (ours.ekin.as_ref().unwrap(), theirs.ekin.as_ref().unwrap());
    let tensors = |a: &[Matrix3], b: &[Matrix3]| {
        difference(a.iter().flatten().flatten(), b.iter().flatten().flatten())
    };
    // This system amplifies rounding more than the others: with noise in the last bit of the PME
    // solver it is 5e-6 or 1.1e-5 off, and builds of GROMACS with other instructions are up to
    // 2e-5 apart.
    let kinetic = if name == "cpt-fep" { 3e-5 } else { 1e-5 };
    assert!(tensors(&a.half_step, &b.half_step) < kinetic, "{name}: {a:?} {b:?}");
    assert!(tensors(&a.full_step, &b.full_step) < kinetic, "{name}: {a:?} {b:?}");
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
    let moved = rms(&run.state().unwrap().x, &end.x);
    assert!(moved <= bound && 100.0 * moved >= bound, "{name}: {moved}");
    if bound > 0.0 {
        return;
    }
    assert!(run.state().unwrap() == &end, "{name}");
    let rest: Vec<_> = whole.frames.iter().filter(|f| f.step >= 10).collect();
    if name == "cpt-fep-vv" {
        // The first step has no dH/dλ of the masses (F-128).
        assert!(out.frames.iter().ne(rest.iter().copied()), "{name}");
        return;
    }
    assert!(out.frames.iter().eq(rest.iter().copied()), "{name}");
    for (whole, rest) in whole.pull.iter().zip(&out.pull) {
        assert!(whole.ends_with(rest.as_str()), "{name}: {whole} {rest}");
    }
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
    cpt_fep: "cpt-fep", 0.0;
    cpt_fep_vv: "cpt-fep-vv", 0.0;
    cpt_md: "cpt-md", 0.0;
    cpt_nmr: "cpt-nmr", 1e-3;
    cpt_pull: "cpt-pull", 0.0;
    cpt_vv_pull: "cpt-vv-pull", 0.0;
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

/// A walk over the states of an expanded ensemble goes on from a checkpoint as if it had not
/// stopped. `mdrun` cannot do that with this simulator (F-142).
/// The masses depend on λ in two of them.
#[test]
fn expanded_ensembles_go_on() {
    for name in [
        "fep-expanded",
        "fep-expanded-bar",
        "fep-tempering",
        "fep-tempering-both",
        "fep-tempering-chains",
    ] {
        let (ir, mtop, state) = load(name);
        let mut whole = Record { at: vec![10], ..Record::default() };
        let mut run = Dynamics::new(&ir, &mtop, &state, options(), &mut whole).unwrap();
        run.run(&mut whole).unwrap();
        let end = run.state().unwrap().clone();
        let stored = whole.checkpoints[0].to_bytes().unwrap();
        let stored = Checkpoint::from_bytes(&stored).unwrap();
        assert!(stored.free_energy_history.is_some());
        let goes_on = Continuation::new(&ir, &stored, true).unwrap();
        let mut out = Record::default();
        let mut run = Dynamics::resume(&goes_on, &mtop, &state, options(), &mut out).unwrap();
        run.run(&mut out).unwrap();
        let table = |log: &str| {
            let table = &log[log.rfind("MC-lambda").unwrap()..];
            table[..table.find("\n\n").unwrap()].to_owned()
        };
        assert_eq!(table(&out.log), table(&whole.log), "{name}");
        assert!(out.frames.iter().eq(whole.frames.iter().filter(|f| f.step >= 10)), "{name}");
        assert!(run.state().unwrap() == &end, "{name}");
    }
}

/// λ grows with the steps, with the masses, and is in the log as `mdrun` writes it.
#[test]
fn fep_slow_growth() {
    let out = compare("fep-slow-growth", 2e-5, 1e-6, 1.5e-4);
    let line = |when: &str, lambda: &str| {
        format!("{when} vector of lambda components:[ {}]\n", format!("    {lambda} ").repeat(7))
    };
    assert!(out.log.contains(&line("Initial", "0.2500")), "{}", out.log);
    for lambda in ["0.2500", "0.6500"] {
        assert!(out.log.contains(&(line("Current", lambda) + "\n")), "{}", out.log);
    }
}

/// The forces of the constraints, with their rounding, are in dV/dλ when lengths change.
#[test]
fn fep_lengths_sd() {
    compare("fep-lengths-sd", 5e-5, 1e-6, 1.5e-4);
}

/// Velocities are displacements over a step of 0.00005 ps.
#[test]
fn fep_bd() {
    compare("fep-bd", 2e-5, 1e-6, 1.5e-3);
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
    let end = run.state().unwrap().clone();
    assert!(!run.step(false, &mut ()).unwrap());
    assert_eq!((run.next_step(), run.state().unwrap()), (21, &end));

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
    let changes: [fn(&mut InputRec); 6] = [
        // Steepest descent.
        |ir| ir.e_i = 1,
        // Velocity Verlet with the Parrinello-Rahman barostat.
        |ir| (ir.e_i, ir.epc) = (10, 2),
        |ir| ir.sim_temp = true,
        |ir| ir.expanded = true,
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
    let no_energies = |ir: &mut InputRec| {
        for (_, section) in &mut ir.params.properties {
            let KvtValue::Object(section) = section else { continue };
            for (name, value) in &mut section.properties {
                if name == "nstcalcenergy" {
                    *value = KvtValue::Int(0);
                }
            }
        }
    };
    assert!(!refused("fep-tempering", |_| ()));
    assert!(refused("fep-tempering", no_energies));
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

/// Settings with which a run makes a list for many steps and shorter ones from it.
fn allow_pruning(ir: &mut InputRec) -> bool {
    (ir.nstlist, ir.verletbuf_tol, ir.verlet_buffer_pressure_tolerance) = (20, 0.005, 0.5);
    ir.rlist = ir.rcoulomb.max(ir.rvdw) + 0.03;
    ir.e_i != 9
}

/// The inner list is that for the box of the checkpoint, not of the input.
#[test]
fn a_restart_prunes_for_its_own_density() {
    let (mut ir, mtop, state) = load("md-vrescale");
    assert!(allow_pruning(&mut ir));
    ir.nsteps = 60;
    let options = || DynamicsOptions { vector_kernel: true, ..options() };
    let mut out = Record { at: vec![20], ..Record::default() };
    let mut run = Dynamics::new(&ir, &mtop, &state, options(), &mut out).unwrap();
    (0..22).for_each(|_| assert!(run.step(false, &mut out).unwrap()));
    let continuation = Continuation::new(&ir, &out.checkpoints[0], true).unwrap();
    let mut before = state.clone();
    before.box_ = state.box_.map(|row| row.map(|v| 3.0 * v));
    let of = |start: &TprState| {
        let out = &mut Record::default();
        let run = Dynamics::resume(&continuation, &mtop, start, options(), out).unwrap();
        run.pair_lists().to_owned()
    };
    assert_eq!(of(&before), of(&state));
    let other = Dynamics::new(&ir, &mtop, &before, options(), &mut Record::default()).unwrap();
    assert_ne!(other.pair_lists(), of(&state));
}

/// Twice the system in each direction.
fn eight_times(
    (mut ir, mut mtop, mut state): (InputRec, Mtop, TprState),
) -> (InputRec, Mtop, TprState) {
    assert_eq!(mtop.molblock.len(), 1);
    mtop.molblock[0].nmol *= 8;
    mtop.natoms *= 8;
    let b = state.box_;
    let copies = |v: &[RVec], shift: bool| {
        let of_copy = |i: usize| {
            let along = [i & 1, i >> 1 & 1, i >> 2].map(|n| if shift { n as f32 } else { 0.0 });
            let shift: RVec = std::array::from_fn(|d| (0..3).map(|k| along[k] * b[k][d]).sum());
            v.iter().map(move |x| std::array::from_fn(|d| x[d] + shift[d]))
        };
        (0..8).flat_map(of_copy).collect::<Vec<RVec>>()
    };
    state.x = state.x.map(|x| copies(&x, true));
    state.v = state.v.map(|v| copies(&v, false));
    state.box_ = b.map(|row| row.map(|v| 2.0 * v));
    ir.nkx *= 2;
    ir.nky *= 2;
    ir.nkz *= 2;
    for g in &mut ir.opts.nrdf {
        *g *= 8.0;
    }
    (ir, mtop, state)
}

/// Not a bit of a run depends on the number of threads (C6).
#[test]
fn threads_change_nothing() {
    let names = [
        "md-vrescale",
        "md-groups",
        "md-tilted",
        "md-shake",
        "md-p3m-ljpme",
        "md-solute",
        "md-walls-ewald",
        "fep-coul",
        "vv-mttk",
        "sd",
        "pull-peptide",
    ];
    let mut systems: Vec<_> = names.map(|name| (name, load(name))).into();
    systems.push(("eight times", eight_times(load("md-vrescale"))));
    // With an inner list.
    for name in ["md-vrescale", "vv-mttk"] {
        let (mut ir, mtop, state) = load(name);
        assert!(allow_pruning(&mut ir) && ir.nstlist > 10);
        systems.push(("pruned", eight_times((ir, mtop, state))));
    }
    for (name, (ir, mtop, state)) in &systems {
        let run = |threads: usize| {
            let options = DynamicsOptions {
                bonded_tables: tables(mtop),
                vector_kernel: true,
                threads,
                ..options()
            };
            let mut out = Record::default();
            let mut dynamics = Dynamics::new(ir, mtop, state, options, &mut out).unwrap();
            assert_eq!(dynamics.threads(), threads);
            assert_eq!(*name == "pruned", dynamics.pair_lists().contains("inner list"));
            for _ in 0..12 {
                if !dynamics.step(false, &mut out).unwrap() {
                    break;
                }
            }
            let last = dynamics.state().unwrap().clone();
            (last.x, last.v, out.f, out.frames)
        };
        let one = run(1);
        for threads in [2, 3] {
            assert!(run(threads) == one, "{name} with {threads} threads");
        }
    }
}
