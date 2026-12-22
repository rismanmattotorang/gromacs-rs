// SPDX-License-Identifier: LGPL-2.1-or-later
//! Energy bookkeeping (`gmx_integrate::energy`) against `energyoutput.cpp`, `ebin.cpp`,
//! `mdebin_bar.cpp` and `enerdata_utils.cpp`: energy files, log text, `dhdl.xvg` and
//! histories of generated energies, for the systems of the reference run input files.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fmt::{Display, Write as _};
use std::path::PathBuf;
use std::sync::Mutex;

use gmx_core::Matrix3;
use gmx_integrate::energy::data::{EnergyData, ForeignLambdaTerms};
use gmx_integrate::energy::dhdl::dhdl_header;
use gmx_integrate::energy::{
    EnergyOutput, EnergyOutputOptions, ExtendedOutput, KineticOutput, RestraintOutput, StepOutput,
    log_header,
};
use gmx_integrate::lambda::current_lambdas;
use gmx_io::cpt::EnergyHistory;
use gmx_io::kvt::KvtValue;
use gmx_io::tpr::{FepVals, InputRec, SimTempVals, Tpr};
use gmx_io::xvg::XvgFormat;
use gmx_io::{XdrWriter, edr};
use gmx_oracle::energy::{
    self as oracle, EnerdataInput, EnergySettings, EnergyStep, LambdaPath, what,
};
use gmx_testkit::{Gen, refdata};

/// The tests share the files.
static LOCK: Mutex<()> = Mutex::new(());

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gmx-rs-energy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn matrix(m: &[f32; 9]) -> Matrix3 {
    m.as_chunks().0.to_vec().try_into().unwrap()
}

fn floats(g: &mut Gen, n: usize) -> Vec<f32> {
    (0..n).map(|_| if g.chance(0.02) { 0.0 } else { g.f32(-1e4, 1e4) }).collect()
}

fn doubles(g: &mut Gen, n: usize) -> Vec<f64> {
    (0..n).map(|_| g.f64(-1e3, 1e3)).collect()
}

fn array<const N: usize>(g: &mut Gen) -> [f32; N] {
    floats(g, N).try_into().unwrap()
}

/// Lower triangular matrices, with or without elements off the diagonal.
fn box_like(g: &mut Gen, triclinic: bool) -> [f32; 9] {
    let mut m = [0.0; 9];
    for i in [0, 4, 8] {
        m[i] = g.f32(2.0, 9.0);
    }
    if triclinic {
        for i in [3, 6, 7] {
            m[i] = g.f32(-1.0, 1.0);
        }
    }
    m
}

fn settings(g: &mut Gen, ir: &InputRec) -> EnergySettings {
    let mut pick = |own: i32, others: &[i32]| if g.chance(0.4) { own } else { g.pick(others) };
    let mut s = EnergySettings {
        integrator: pick(ir.e_i, &[0, 0, 1, 3, 7, 8, 9, 10, 11, 12]),
        etc: pick(ir.etc, &[0, 1, 2, 2, 3, 4, 5, 6]),
        epc: pick(ir.epc, &[0, 1, 2, 4, 4, 5]),
        print_nh_chains: pick(1, &[0, 1]),
        nh_chain_length: pick(1, &[1, 3]),
        coulomb_type: pick(ir.coulombtype, &[0, 1, 3, 4, 5, 6, 8, 13, 14, 15, 16, 17]),
        vdw_type: pick(ir.vdwtype, &[0, 5]),
        ewald_geometry: pick(ir.ewald_geometry, &[0, 1]),
        dispersion_correction: pick(ir.e_disp_corr, &[0, 1, 2]),
        efep: ir.efep,
        separate_dhdl_file: pick(ir.fepvals.separate_dhdl_file, &[0, 1]),
        dh_hist_size: pick(0, &[0, 1, 4, 50]),
        dhdl_print_energy: pick(ir.fepvals.dhdl_print_energy, &[0, 1, 2, 3]),
        dhdl_derivatives: pick(ir.fepvals.dhdl_derivatives, &[0, 1]),
        init_fep_state: ir.fepvals.init_fep_state,
        nstenergy: 12,
        nstcalcenergy: pick(1, &[1, 2]),
        rerun: pick(0, &[0, 0, 0, 1]),
        shared_state: pick(0, &[0, 0, 1]),
        xvg_format: pick(1, &[0, 1, 2]),
        simulated_tempering: pick(0, &[0, 0, 1]),
        lambda_start: ir.fepvals.lambda_start_n,
        lambda_stop: ir.fepvals.lambda_stop_n,
        separate_mask: (0..7).map(|i| i32::from(ir.fepvals.separate_dvdl[i]) << i).sum(),
        epsilon_surface: ir.epsilon_surface,
        cos_accel: ir.cos_accel,
        ref_p: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        compress: [0.0; 9],
        deform: [0.0; 9],
        init_lambda: ir.fepvals.init_lambda_without_states,
        delta_lambda: ir.fepvals.delta_lambda,
        dh_hist_spacing: 0.1,
    };
    let n_lambda = ir.fepvals.all_lambda[0].len() as i32;
    if g.chance(0.4) {
        s.lambda_start = g.int(0, i64::from(n_lambda)) as i32;
        s.lambda_stop = g.int(i64::from(s.lambda_start), i64::from(n_lambda)) as i32;
    }
    if n_lambda > 0 && g.chance(0.3) {
        s.separate_mask = g.pick(&[1, 2, 5, 18, 127]);
    }
    // Constraints cannot be set up for some combinations, but do not depend on these.
    if g.chance(0.2) {
        s.epsilon_surface = 1.5;
    }
    if g.chance(0.2) {
        s.cos_accel = g.f32(0.01, 0.2);
    }
    if g.chance(0.6) {
        s.ref_p = box_like(g, false);
    }
    let kind = g.below(8);
    match kind {
        0 => s.ref_p[g.pick(&[3, 6, 7])] = 0.5,
        1 => s.compress[g.pick(&[3, 6, 7])] = 0.5,
        2 => s.deform[g.pick(&[0, 3, 4, 6, 7, 8])] = 0.5,
        // Not in the lower triangle.
        3 => s.deform[g.pick(&[1, 2, 5])] = 0.5,
        _ => {}
    }
    s.dh_hist_spacing = g.pick(&[1e-7, 1e-6, 0.1, 10.0, 300.0]);
    // Old-style λ, as slow growth has it.
    if g.chance(0.3) {
        (s.init_lambda, s.delta_lambda) = (g.f64(0.0, 1.0), g.pick(&[0.0, 1e-3]));
    }
    s
}

/// The same changes to the parameters as the port has them.
fn apply(ir: &mut InputRec, s: &EnergySettings) {
    ir.e_i = s.integrator;
    ir.etc = s.etc;
    ir.epc = s.epc;
    ir.print_nh_chains = s.print_nh_chains != 0;
    ir.opts.nhchainlength = s.nh_chain_length;
    ir.coulombtype = s.coulomb_type;
    ir.vdwtype = s.vdw_type;
    ir.ewald_geometry = s.ewald_geometry;
    ir.e_disp_corr = s.dispersion_correction;
    ir.efep = s.efep;
    let f = &mut ir.fepvals;
    f.separate_dhdl_file = s.separate_dhdl_file;
    f.dh_hist_size = s.dh_hist_size;
    f.dh_hist_spacing = s.dh_hist_spacing;
    f.dhdl_print_energy = s.dhdl_print_energy;
    f.dhdl_derivatives = s.dhdl_derivatives;
    f.init_fep_state = s.init_fep_state;
    f.lambda_start_n = s.lambda_start;
    f.lambda_stop_n = s.lambda_stop;
    f.separate_dvdl = std::array::from_fn(|i| s.separate_mask & (1 << i) != 0);
    f.init_lambda_without_states = s.init_lambda;
    f.delta_lambda = s.delta_lambda;
    ir.epsilon_surface = s.epsilon_surface;
    ir.cos_accel = s.cos_accel;
    ir.ref_p = matrix(&s.ref_p);
    ir.compress = matrix(&s.compress);
    ir.deform = matrix(&s.deform);
    ir.sim_temp = s.simulated_tempering != 0;
    if ir.sim_temp {
        let temperatures = (0..ir.fepvals.n_lambda).map(|i| 300.0 + 12.5 * i as f32).collect();
        ir.simtempvals = Some(SimTempVals { temperatures, ..SimTempVals::default() });
    }
    for (key, value) in &mut ir.params.properties {
        let KvtValue::Object(o) = value else { continue };
        for (name, value) in o.properties.iter_mut().filter(|_| key == "output-control") {
            match name.as_str() {
                "nstenergy" => *value = KvtValue::Int(s.nstenergy),
                "nstcalcenergy" => *value = KvtValue::Int(s.nstcalcenergy),
                _ => {}
            }
        }
    }
}

/// Numbers of energy groups, temperature groups and λ states.
fn sizes(tpr: &Tpr) -> [usize; 3] {
    let groups = &tpr.mtop.as_ref().unwrap().groups.groups;
    let n_lambda = tpr.ir.as_ref().unwrap().fepvals.all_lambda[0].len();
    [groups[1].len(), groups[0].len(), n_lambda]
}

fn steps(g: &mut Gen, tpr: &Tpr, s: &EnergySettings) -> Vec<EnergyStep> {
    let [groups, tc, n_lambda] = sizes(tpr);
    let small = g.chance(0.5);
    let every = s.nstcalcenergy as usize;
    // Without any free-energy samples upstream reads past an empty list at a restart (F-72).
    let has_samples = s.lambda_stop > s.lambda_start
        || (s.dhdl_derivatives == 0 && s.separate_mask != 0)
        || (s.init_lambda < 0.0 && (s.dhdl_print_energy != 0 || s.epc != 0));
    let mut samples = 0;
    (0..40)
        .map(|i| {
            let mut step = EnergyStep {
                what: what::ENERGIES,
                fep_state: if n_lambda > 0 { g.below(n_lambda as u64) as i32 } else { 0 },
                total_mass: g.f32(10.0, 1e6),
                vcos: g.f32(-0.1, 0.1),
                box_: box_like(g, true),
                boxv: array(g),
                virial: array(g),
                pressure: array(g),
                dipole: array(g),
                time: 0.002 * i as f64,
                step: i as i64 + 5_000_000_000,
                term: floats(g, 95),
                pairs: floats(g, 5 * groups * groups),
                temperatures: floats(g, tc),
                scaling: floats(g, tc),
                distances: Vec::new(),
                foreign: doubles(g, 1 + n_lambda),
                xi: doubles(g, tc * s.nh_chain_length as usize),
                vxi: doubles(g, tc * s.nh_chain_length as usize),
            };
            if small {
                // Values that a histogram can hold.
                step.foreign.iter_mut().for_each(|v| *v *= 1e-3);
                step.term.iter_mut().for_each(|v| *v *= 1e-4);
            }
            if i % every != 0 {
                step.what = 0;
            }
            if step.what != 0 && g.chance(0.8) {
                step.what |= what::SUM;
            }
            if step.what != 0 && samples < 12 / every && g.chance(0.8) {
                step.what |= what::DHDL;
                samples += 1;
            }
            if i % 12 == 11 || g.chance(0.05) {
                step.what |= what::FRAME;
                if g.chance(0.8) {
                    step.what |= what::FRAME_ENERGIES;
                }
                if g.chance(0.3) {
                    let n = g.below(3) as usize;
                    step.distances = floats(g, 2 * n);
                }
                if g.chance(0.7) {
                    step.what |= what::LOG;
                }
                if step.what & what::FRAME_ENERGIES != 0 || !step.distances.is_empty() {
                    // Histograms need two values; one stays where it is.
                    samples = usize::from(samples == 1);
                }
            }
            if g.chance(0.1) {
                step.what |= what::HISTORY;
            }
            if g.chance(0.05) && (has_samples || s.separate_dhdl_file == 0) {
                step.what |= what::RESTART;
            }
            step
        })
        .collect()
}

fn put<T: Display>(s: &mut String, values: impl IntoIterator<Item = T>) {
    values.into_iter().for_each(|v| write!(s, " {v}").unwrap());
}

fn put_doubles(s: &mut String, values: &[f64]) {
    put(s, values.iter().map(|v| format!("{:016x}", v.to_bits())));
}

fn put_floats(s: &mut String, values: &[f32]) {
    put(s, values.iter().map(|v| format!("{:08x}", v.to_bits())));
}

fn history_text(s: &mut String, h: &EnergyHistory) {
    if !s.is_empty() {
        s.push('\n');
    }
    s.push_str("history");
    put(s, [h.num_steps, h.num_sum, h.num_steps_sim, h.num_sum_sim]);
    for (name, v) in [("sum_sq_dev", &h.sum_sq_dev), ("sum", &h.sum), ("sum_sim", &h.sum_sim)] {
        write!(s, "\n{name}").unwrap();
        put_doubles(s, v);
    }
    if let Some(d) = &h.delta_h {
        s.push_str("\ndelta_h");
        put_doubles(s, &[d.start_time, d.start_lambda]);
        for v in &d.delta_h {
            s.push_str("\ndh");
            put_floats(s, v);
        }
    }
}

#[derive(Debug, PartialEq, Default)]
struct Output {
    edr: Vec<u8>,
    log: String,
    dhdl: Option<String>,
    histories: String,
}

fn energy_data(step: &EnergyStep, groups: usize, n_lambda: usize) -> EnergyData {
    let mut data = EnergyData::new(groups, n_lambda);
    data.term.copy_from_slice(&step.term);
    for (i, pairs) in data.group_pairs.iter_mut().enumerate() {
        pairs.copy_from_slice(&step.pairs[i * groups * groups..][..groups * groups]);
    }
    data.foreign = ForeignLambdaTerms::new(n_lambda);
    for (i, &e) in step.foreign.iter().enumerate() {
        data.foreign.accumulate(i, e, &[0.0; 7]);
    }
    data
}

fn ours(tpr: &Tpr, s: &EnergySettings, steps: &[EnergyStep], dhdl_file: bool) -> Output {
    let [groups, _, n_lambda] = sizes(tpr);
    let mut ir = tpr.ir.clone().unwrap();
    apply(&mut ir, s);
    let mtop = tpr.mtop.as_ref().unwrap();
    let options = EnergyOutputOptions {
        rerun: s.rerun != 0,
        simulations_share_state: s.shared_state != 0,
        dhdl_file,
        ..EnergyOutputOptions::default()
    };
    let mut output = EnergyOutput::new(mtop, &ir, &options).unwrap();
    let format = [XvgFormat::Xmgrace, XvgFormat::Xmgr, XvgFormat::None][s.xvg_format as usize];
    let mut result = Output {
        dhdl: dhdl_file.then(|| dhdl_header(&ir, false, "", format).unwrap()),
        ..Output::default()
    };
    let mut w = XdrWriter::new();
    edr::write_names(&mut w, output.names()).unwrap();
    let mut history = EnergyHistory::default();
    for step in steps {
        let has = |bit: i32| step.what & bit != 0;
        if has(what::ENERGIES) {
            let data = energy_data(step, groups, n_lambda);
            let line = output
                .add_step(
                    &StepOutput {
                        time: step.time,
                        total_mass: step.total_mass,
                        energies: &data,
                        box_: &matrix(&step.box_),
                        extended: ExtendedOutput {
                            box_velocity: matrix(&step.boxv),
                            nose_hoover_xi: &step.xi,
                            nose_hoover_vxi: &step.vxi,
                        },
                        fep_state: step.fep_state,
                        virial: &matrix(&step.virial),
                        pressure: &matrix(&step.pressure),
                        kinetic: Some(KineticOutput {
                            temperatures: &step.temperatures,
                            velocity_scaling: &step.scaling,
                            cosine: Some((s.cos_accel, step.vcos)),
                        }),
                        dipole: step.dipole,
                        constraint_rmsd: 0.0,
                    },
                    &ir,
                    has(what::SUM),
                    has(what::DHDL),
                )
                .unwrap();
            assert!(line.is_none() || dhdl_file);
            result.dhdl.iter_mut().zip(line).for_each(|(file, line)| file.push_str(&line));
        } else {
            output.record_step_without_energies();
        }
        if has(what::FRAME) {
            let restraints = RestraintOutput {
                distances: Some(step.distances.split_at(step.distances.len() / 2)),
                orientations: None,
            };
            let energies = has(what::FRAME_ENERGIES);
            let frame =
                output.frame(energies, &restraints, Vec::new(), step.step, step.time).unwrap();
            if let Some(frame) = frame {
                edr::write_frame(&mut w, &frame, false).unwrap();
            }
            if has(what::LOG) {
                result.log += &log_header(step.step, step.time);
                result.log += &output.log_energies().unwrap();
            }
        }
        if has(what::HISTORY) {
            output.fill_history(&mut history).unwrap();
            history_text(&mut result.histories, &history);
        }
        if has(what::RESTART) {
            let mut restart = EnergyHistory::default();
            output.fill_history(&mut restart).unwrap();
            output = EnergyOutput::new(mtop, &ir, &options).unwrap();
            output.restore(&restart).unwrap();
        }
    }
    result.log += &output.log_averages().unwrap();
    let is_md = matches!(s.integrator, 0 | 10 | 11 | 12);
    result.log += &output.log_energy_conservation(3, is_md);
    result.edr = w.into_bytes();
    result
}

fn theirs(path: &std::path::Path, s: &EnergySettings, steps: &[EnergyStep], dhdl: bool) -> Output {
    let (edr, log, dhdl_file) = (scratch("e.edr"), scratch("e.log"), scratch("e.xvg"));
    for old in [&edr, &log, &dhdl_file] {
        let _ = std::fs::remove_file(old);
    }
    // SAFETY: the file is a reference run input file without pulling and AWH; the steps have
    // its sizes, and fewer samples than nstenergy / nstcalcenergy between two frames.
    let histories =
        unsafe { oracle::energy_run(path, s, steps, &edr, dhdl.then_some(&dhdl_file), &log) }
            .unwrap();
    let dhdl = dhdl.then(|| {
        let text = std::fs::read_to_string(&dhdl_file).unwrap();
        // The program, the time and a quotation.
        text.lines().filter(|l| !l.starts_with('#')).fold(String::new(), |s, l| s + l + "\n")
    });
    Output {
        edr: std::fs::read(&edr).unwrap(),
        log: std::fs::read_to_string(&log).unwrap(),
        dhdl,
        histories,
    }
}

fn assert_same_text(ours: &str, theirs: &str, what: &str) {
    for (i, (a, b)) in ours.lines().zip(theirs.lines()).enumerate() {
        assert!(a == b, "{what}, line {i}:\nours   {a:.300}\ntheirs {b:.300}");
    }
    assert!(ours == theirs, "{what}: {} and {} bytes", ours.len(), theirs.len());
}

fn compare(name: &str, cases: u64, seed: u64) {
    let _one = LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = refdata::path(&format!("tpr/{name}.tpr"));
    let tpr = gmx_io::tpr::read_file(&path).unwrap();
    let mut g = Gen::new(seed);
    for case in 0..cases {
        let s = settings(&mut g, tpr.ir.as_ref().unwrap());
        let steps = steps(&mut g, &tpr, &s);
        let dhdl = s.separate_dhdl_file == 0;
        let ours = ours(&tpr, &s, &steps, dhdl);
        let theirs = theirs(&path, &s, &steps, dhdl);
        let what = format!("{name}, case {case}, {s:?}");
        assert_same_text(&ours.histories, &theirs.histories, &format!("histories, {what}"));
        assert_same_text(&ours.log, &theirs.log, &format!("log, {what}"));
        let (a, b) = (ours.dhdl.unwrap_or_default(), theirs.dhdl.unwrap_or_default());
        assert_same_text(&a, &b, &format!("dhdl, {what}"));
        let differs = ours.edr.iter().zip(&theirs.edr).position(|(a, b)| a != b);
        assert_eq!((differs, ours.edr.len()), (None, theirs.edr.len()), "energy file, {what}");
    }
}

#[test]
fn free_energy_output_is_identical() {
    compare("nonanol-fep", 400, 0x656e_6501);
    compare("nonanol-expanded", 400, 0x656e_6502);
}

#[test]
fn energy_output_with_groups_is_identical() {
    compare("spc-methanol", 400, 0x656e_6503);
    compare("argon12-md", 100, 0x656e_6504);
}

#[test]
fn energy_output_of_all_systems_is_identical() {
    for (i, name) in [
        "alanine-vacuo",
        "alanine-vsite",
        "alanine-posres",
        "custom-restraints",
        "glycine-nocons",
        "glycine-vacuo",
        "orires",
        "spc2-md",
        "sw-dimer",
        "vsite-test",
    ]
    .iter()
    .enumerate()
    {
        compare(name, 40, 0x656e_6510 + i as u64);
    }
}

#[test]
fn sums_over_energies_are_identical() {
    let mut g = Gen::new(0x656e_6520);
    for case in 0..500 {
        let num_groups = g.int(1, 3) as usize;
        let n = g.below(6) as usize;
        let all_lambda: Vec<Vec<f64>> = (0..7)
            .map(|_| {
                let changes = g.chance(0.6);
                (0..n)
                    .map(|i| if changes { g.pick(&[0.0, 0.5, 1.0, 0.1 * i as f64]) } else { 0.5 })
                    .collect()
            })
            .collect();
        let input = EnerdataInput {
            num_groups,
            all_lambda,
            separate: [0; 7].map(|_| g.chance(0.5)),
            lambda: [0; 7].map(|_| g.f32(0.0, 1.0)),
            term: floats(&mut g, 95),
            pairs: floats(&mut g, 5 * num_groups * num_groups),
            dvdl: [0; 14].map(|_| g.f64(-1e3, 1e3)),
            nonlinear: (0..=n).map(|_| [0; 8].map(|_| f64::from(g.f32(-1e3, 1e3)))).collect(),
        };
        let mut data = EnergyData::new(num_groups, n);
        data.term.copy_from_slice(&input.term);
        let mut pairs = input.pairs.chunks(num_groups * num_groups);
        data.group_pairs.iter_mut().for_each(|p| p.copy_from_slice(pairs.next().unwrap()));
        data.dvdl_linear.copy_from_slice(&input.dvdl[..7]);
        data.dvdl_nonlinear.copy_from_slice(&input.dvdl[7..]);
        for (i, v) in input.nonlinear.iter().enumerate() {
            data.foreign.accumulate(i, v[0], &std::array::from_fn(|c| v[1 + c] as f32));
        }
        let fep = FepVals {
            n_lambda: n as i32,
            all_lambda: input.all_lambda.clone().try_into().unwrap(),
            separate_dvdl: input.separate,
            ..FepVals::default()
        };
        let mut text = String::new();
        let mut put = |name: &str, data: &EnergyData| {
            text.push_str(name);
            put_floats(&mut text, &data.term);
            if name != "reset" {
                let (delta_h, dhdl) = data.foreign.terms(&fep).unwrap();
                text.push_str("\ndelta_h");
                put_doubles(&mut text, &delta_h);
                text.push_str("\ndhdl");
                put_doubles(&mut text, &dhdl);
                text.push('\n');
            }
        };
        data.sum_potential(&input.lambda, Some(&fep)).unwrap();
        put("potential", &data);
        data.sum_kinetic_lambda(&input.lambda, &fep).unwrap();
        put("kinetic", &data);
        data.reset();
        put("reset", &data);
        assert_same_text(&text, &oracle::enerdata_sums(&input).unwrap(), &format!("case {case}"));
    }
}

/// λ of a step, with and without states and with slow growth past both ends.
#[test]
fn lambdas_of_a_step_are_identical() {
    let mut g = Gen::new(0x1a3b);
    let mut same = 0;
    for round in 0..20_000 {
        let n = g.pick(&[0, 1, 2, 5, 20]);
        let all_lambda: Vec<Vec<f64>> =
            (0..7).map(|_| (0..n).map(|_| g.pick(&[0.0, 0.1, 0.35, 0.8, 1.0])).collect()).collect();
        let some_state = |g: &mut Gen| if n > 0 { g.int(-1, n - 1) as i32 } else { -1 };
        let init_fep_state = some_state(&mut g);
        let init_lambda = if init_fep_state < 0 { g.pick(&[0.0, 0.3, 1.0]) } else { -1.0 };
        let delta_lambda = g.pick(&[0.0, 1e-5, 0.013, -0.02]);
        let state = some_state(&mut g);
        let step = g.pick(&[0, 1, 7, 49, 12_345, 1 << 40]);
        let fep = FepVals {
            init_fep_state,
            init_lambda_without_states: init_lambda,
            delta_lambda,
            n_lambda: n as i32,
            all_lambda: all_lambda.clone().try_into().unwrap(),
            ..FepVals::default()
        };
        let path = LambdaPath { delta_lambda, init_fep_state, init_lambda, all_lambda };
        let ours = current_lambdas(step, &fep, state).unwrap();
        let theirs = oracle::current_lambdas(step, &path, state).unwrap();
        assert_eq!(ours.map(f32::to_bits), theirs.map(f32::to_bits), "round {round}: {path:?}");
        same += 7;
    }
    println!("lambdas: {same} values identical");
}
