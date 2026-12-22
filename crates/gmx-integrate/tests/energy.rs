// SPDX-License-Identifier: LGPL-2.1-or-later
//! Energy bookkeeping: what the comparison with GROMACS does not reach.
#![allow(clippy::unwrap_used, clippy::float_cmp)]

use gmx_core::GmxResult;
use gmx_integrate::energy::bins::{EnergyBins, TableValue};
use gmx_integrate::energy::data::EnergyData;
use gmx_integrate::energy::dhdl::dhdl_header;
use gmx_integrate::energy::{
    EnergyDrift, EnergyOutput, EnergyOutputOptions, ExtendedOutput, KineticOutput,
    OrientationOutput, RestraintOutput, StepOutput, log_annealing, log_header, log_order_tensors,
};
use gmx_io::cpt::EnergyHistory;
use gmx_io::edr::{EdrFrame, SubBlock};
use gmx_io::tpr::{self, FepVals, InputRec, Tpr};
use gmx_io::xvg::XvgFormat;
use gmx_testkit::{Gen, refdata};
use gmx_topology::InteractionFunction;

const UNIT: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn read(name: &str) -> (Tpr, InputRec) {
    let tpr = tpr::read_file(refdata::path(&format!("tpr/{name}.tpr"))).unwrap();
    let ir = tpr.ir.clone().unwrap();
    (tpr, ir)
}

fn output(tpr: &Tpr, ir: &InputRec) -> EnergyOutput {
    EnergyOutput::new(tpr.mtop.as_ref().unwrap(), ir, &EnergyOutputOptions::default()).unwrap()
}

fn add(
    output: &mut EnergyOutput,
    ir: &InputRec,
    energies: &EnergyData,
) -> GmxResult<Option<String>> {
    let kinetic =
        KineticOutput { temperatures: &[300.0; 4], velocity_scaling: &[1.0; 4], cosine: None };
    let step = StepOutput {
        time: 1.0,
        total_mass: 18.0,
        energies,
        box_: &UNIT,
        extended: ExtendedOutput::default(),
        fep_state: 0,
        virial: &UNIT,
        pressure: &UNIT,
        kinetic: Some(kinetic),
        dipole: [0.0; 3],
        constraint_rmsd: 0.25,
    };
    output.add_step(&step, ir, true, true)
}

/// Average and squared deviation of the running sums are those of the values.
#[test]
fn sums_are_those_of_the_values() {
    let mut g = Gen::new(0x656e_6530);
    let values: Vec<f32> = (0..200).map(|_| g.f32(-5.0, 9.0)).collect();
    let mut bins = EnergyBins::default();
    assert_eq!(bins.add_terms(&["Potential", "Pressure"], None), 0);
    assert_eq!(bins.add_terms(&["Volume"], Some("nm^3")), 2);
    let units: Vec<_> = bins.names().iter().map(|n| n.unit.as_str()).collect();
    assert_eq!(units, ["kJ/mol", "bar", "nm^3"]);
    for (i, &v) in values.iter().enumerate() {
        bins.add_used_values(0, &[true, false, true], &[v, 9.0, -v], i % 2 == 0).unwrap();
        bins.add_values(2, &[2.0 * v], i % 2 == 0).unwrap();
        bins.count_step(i % 2 == 0);
    }
    assert_eq!((bins.num_steps(), bins.num_sum()), (200, 100));
    let used: Vec<f64> = values.iter().step_by(2).map(|&v| f64::from(v)).collect();
    let sum: f64 = used.iter().sum();
    let deviation: f64 = used.iter().map(|v| (v - sum / 100.0).powi(2)).sum();
    let e = bins.energies();
    for (e, factor) in e.iter().zip([1.0, -1.0, 2.0]) {
        assert!((e.esum - factor * sum).abs() < 1e-9, "{e:?}");
        assert!((e.sum_sq_dev - factor * factor * deviation).abs() < 1e-3 * deviation, "{e:?}");
        assert_eq!(e.e, factor * f64::from(values[199]));
    }
    bins.add_values(2, &[0.0; 2], true).unwrap_err();
    bins.add_used_values(0, &[true], &[1.0; 2], true).unwrap_err();
    bins.table(1, 3, 5, TableValue::Average, true).unwrap_err();
}

#[test]
fn averages_without_values_are_not_available() {
    let mut bins = EnergyBins::default();
    bins.add_terms(&["Potential", "Pres-XX"], None);
    bins.add_values(0, &[-1234.5, 1.0], false).unwrap();
    assert_eq!(
        bins.table(0, 2, 5, TableValue::Average, true).unwrap(),
        "      Potential  Pres-XX (bar)\n    N/A             N/A         \n"
    );
    assert_eq!(
        bins.table(0, 2, 1, TableValue::Current, false).unwrap(),
        "   -1.23450e+03\n    1.00000e+00\n"
    );
}

#[test]
fn drift_of_the_conserved_energy() {
    let mut drift = EnergyDrift::new(10);
    assert_eq!((drift.interval(), drift.drift()), (0.0, 0.0));
    drift.add(2.0, -100.0);
    assert!(drift.text("part").starts_with("Time interval for measuring"));
    drift.add(3.0, 1e9);
    drift.add(6.5, -55.0);
    assert_eq!(drift.drift(), 1.0);
    assert_eq!(
        drift.text("simulation part #2"),
        "Energy conservation over simulation part #2 of length 4.5 ps, time 2 to 6.5 ps\n  \
         Conserved energy drift: 1.00e+00 kJ/mol/ps per atom\n"
    );
}

#[test]
fn deviation_of_the_constraints_has_no_average() {
    let (tpr, ir) = read("spc216-pme-npt");
    // SETTLE has no such term, bonds with LINCS do.
    assert!(output(&tpr, &ir).names().iter().all(|n| n.name != "Constr. rmsd"));
    let (tpr, vsites) = read("alanine-vsite");
    let mut out = output(&tpr, &vsites);
    let at = out.names().iter().position(|n| n.name == "Constr. rmsd").unwrap();
    add(&mut out, &vsites, &EnergyData::new(1, 0)).unwrap();
    let e = out.bins().energies()[at];
    assert_eq!((e.e, e.esum), (0.25, 0.0));
}

#[test]
fn long_group_names_move_the_table() {
    let (mut tpr, ir) = read("spc-methanol");
    let mut line = |a: &str, b: &str| {
        let mtop = tpr.mtop.as_mut().unwrap();
        let groups = mtop.groups.groups[1].clone();
        mtop.groups.group_names[groups[0] as usize] = a.to_owned();
        mtop.groups.group_names[groups[1] as usize] = b.to_owned();
        let mut out = output(&tpr, &ir);
        add(&mut out, &ir, &EnergyData::new(2, 0)).unwrap();
        let log = out.log_averages().unwrap();
        let name = format!("{a}-{b}");
        log.lines().find(|l| l.contains(&name)).unwrap().split(&name).next().unwrap().len()
    };
    assert_eq!(line("A", "SOL"), 10);
    assert_eq!(line("Protein", "Solvent"), 0);
    // As printf does with a negative width.
    assert_eq!(line("Protein", "Membrane"), 1);
}

fn sizes(frame: &EdrFrame) -> Vec<(i32, Vec<usize>)> {
    frame.blocks.iter().map(|b| (b.id, b.sub.iter().map(SubBlock::len).collect())).collect()
}

#[test]
fn blocks_of_restraints() {
    let (tpr, ir) = read("spc2-md");
    let mut out = output(&tpr, &ir);
    let mut frame = |distances, orientations| {
        let restraints = RestraintOutput { distances, orientations };
        out.frame(false, &restraints, Vec::new(), 7, 0.5).unwrap()
    };
    assert!(frame(None, None).is_none());
    assert!(frame(Some((&[], &[])), None).is_none());
    let three = [1.0; 3];
    let same = OrientationOutput { averages: &three, current: None, tensors: &[] };
    assert_eq!(sizes(&frame(None, Some(same)).unwrap()), [(0, vec![3])]);
    let tensors = OrientationOutput { tensors: &[1.0; 12], ..same };
    let blocks = sizes(&frame(Some((&three, &three)), Some(tensors)).unwrap());
    assert_eq!(blocks, [(0, vec![3]), (1, vec![0]), (2, vec![12]), (3, vec![3, 3])]);
    let only_tensors = OrientationOutput { averages: &[], ..tensors };
    assert!(frame(None, Some(only_tensors)).is_none());
    let mut out = output(&tpr, &ir);
    let restraints = RestraintOutput { distances: Some((&three, &[])), orientations: None };
    out.frame(true, &restraints, Vec::new(), 7, 0.5).unwrap_err();
}

#[test]
fn contradictions_are_errors() {
    let (tpr, ir) = read("spc-methanol");
    let mut out = output(&tpr, &ir);
    // Two energy groups.
    add(&mut out, &ir, &EnergyData::new(1, 0)).unwrap_err();
    let other = EnergyHistory { num_sum: 1, sum: vec![0.0; 3], ..EnergyHistory::default() };
    out.restore(&other).unwrap_err();

    let (tpr, mut ir) = read("nonanol-fep");
    ir.fepvals.separate_dhdl_file = 1;
    let mut out = output(&tpr, &ir);
    // Too few foreign λ are zeros, as upstream; samples for more than one frame are not.
    let mut result = Ok(None);
    let mut steps = 0;
    while result.is_ok() {
        result = add(&mut out, &ir, &EnergyData::new(1, 3));
        steps += 1;
    }
    let intervals = |key: &str| match ir.params.get_path(&["output-control", key]) {
        Some(gmx_io::kvt::KvtValue::Int(n)) => *n,
        other => panic!("{other:?}"),
    };
    assert_eq!(steps, intervals("nstenergy") / intervals("nstcalcenergy") + 3);
    // Histories of another run, or without samples.
    out.restore(&EnergyHistory::default()).unwrap_err();
    let mut history = EnergyHistory::default();
    out.fill_history(&mut history).unwrap();
    out.restore(&history).unwrap();
    history.delta_h.as_mut().unwrap().delta_h.pop();
    out.restore(&history).unwrap_err();
    out.fill_history(&mut history).unwrap_err();
}

fn has_term(out: &EnergyOutput, name: &str) -> bool {
    out.names().iter().any(|n| n.name == name)
}

/// What the parameters do not tell, and the comparison with GROMACS leaves out.
#[test]
fn options_choose_terms() {
    let (mut tpr, mut ir) = read("spc-methanol");
    let terms = |tpr: &Tpr, ir: &InputRec, change: &dyn Fn(&mut EnergyOutputOptions)| {
        let mut options = EnergyOutputOptions::default();
        change(&mut options);
        EnergyOutput::new(tpr.mtop.as_ref().unwrap(), ir, &options).unwrap()
    };
    let plain = terms(&tpr, &ir, &|_| {});
    for name in ["Dens. fitting", "Quantum En.", "NN Potential"] {
        assert!(!has_term(&plain, name), "{name}");
        let out = terms(&tpr, &ir, &|o| match name {
            "Dens. fitting" => o.density_fitting = true,
            "Quantum En." => o.qmmm = true,
            _ => o.nn_potential = true,
        });
        assert!(has_term(&out, name), "{name}");
        assert_eq!(out.names().len(), plain.names().len() + 1);
    }
    let pull = "COM Pull En.";
    assert!(!has_term(&terms(&tpr, &ir, &|o| o.pull_has_potential = true), pull));
    ir.pull = true;
    assert!(!has_term(&terms(&tpr, &ir, &|_| {}), pull));
    assert!(has_term(&terms(&tpr, &ir, &|o| o.pull_has_potential = true), pull));
    (ir.pull, ir.rot) = (false, true);
    assert!(has_term(&terms(&tpr, &ir, &|_| {}), pull));

    assert!(has_term(&plain, "LJ (SR)") && has_term(&plain, "LJ-SR:Methanol-SOL"));
    tpr.mtop.as_mut().unwrap().ffparams.functype[0] = InteractionFunction::BuckinghamShortRange;
    let out = terms(&tpr, &ir, &|_| {});
    assert!(has_term(&out, "Buck.ham (SR)") && has_term(&out, "Buck-SR:Methanol-SOL"));
    assert!(!has_term(&out, "LJ (SR)") && !has_term(&out, "LJ-SR:Methanol-SOL"));
}

/// AWH that moves λ writes the state, as an expanded ensemble does.
#[test]
fn awh_over_lambda_writes_the_state() {
    let (_, mut ir) = read("nonanol-fep");
    ir.do_awh = true;
    let head = |ir: &InputRec, awh| dhdl_header(ir, awh, "", XvgFormat::Xmgrace).unwrap();
    assert!(!head(&ir, false).contains("Thermodynamic state"));
    assert!(head(&ir, true).contains("Thermodynamic state"));
    assert!(head(&ir, false).contains(" state 1: ") && !head(&ir, true).contains(" state 1: "));
}

#[test]
fn foreign_terms_need_sums_and_the_same_states() {
    let fep = |n: usize| FepVals {
        n_lambda: n as i32,
        all_lambda: std::array::from_fn(|_| (0..n).map(|i| i as f64 * 0.5).collect()),
        ..FepVals::default()
    };
    let mut data = EnergyData::new(1, 3);
    data.dvdl_linear[0] = 2.0;
    data.foreign.terms(&fep(3)).unwrap_err();
    data.sum_potential(&[0.0; 7], Some(&fep(3))).unwrap();
    let first = data.foreign.terms(&fep(3)).unwrap();
    data.foreign.terms(&fep(2)).unwrap_err();
    // Linear terms are added once.
    data.sum_potential(&[0.0; 7], Some(&fep(3))).unwrap();
    assert_eq!(data.foreign.terms(&fep(3)).unwrap(), first);
}

/// Samples go to `dhdl.xvg` or to the energy file, not to both.
#[test]
fn samples_have_one_place() {
    let (tpr, mut ir) = read("nonanol-fep");
    let options = EnergyOutputOptions { dhdl_file: true, ..EnergyOutputOptions::default() };
    for in_energy_file in [false, true] {
        ir.fepvals.separate_dhdl_file = i32::from(in_energy_file);
        let mut out = EnergyOutput::new(tpr.mtop.as_ref().unwrap(), &ir, &options).unwrap();
        let line = add(&mut out, &ir, &EnergyData::new(1, 3)).unwrap();
        assert_eq!(line.is_none(), in_energy_file);
    }
}

/// Upstream reads the first of no samples here (F-72).
#[test]
fn a_restart_without_samples() {
    let (tpr, mut ir) = read("spc2-md");
    ir.fepvals.separate_dhdl_file = 1;
    (ir.fepvals.dhdl_print_energy, ir.epc) = (0, 0);
    ir.fepvals.separate_dvdl = [false; 7];
    let mut out = output(&tpr, &ir);
    add(&mut out, &ir, &EnergyData::new(1, 0)).unwrap();
    let mut history = EnergyHistory::default();
    out.fill_history(&mut history).unwrap();
    assert!(history.delta_h.as_ref().unwrap().delta_h.is_empty());
    out.restore(&history).unwrap();
}

/// Only the bins that are written take memory, and far values have a defined start (F-73).
#[test]
fn extreme_histograms() {
    let (tpr, mut ir) = read("nonanol-fep");
    ir.fepvals.separate_dhdl_file = 1;
    (ir.fepvals.dh_hist_size, ir.fepvals.dh_hist_spacing) = (i32::MAX, 0.1);
    let mut out = output(&tpr, &ir);
    let starts = |out: &mut EnergyOutput, ir: &InputRec, energy: f64| -> Vec<i64> {
        let mut data = EnergyData::new(1, 3);
        for i in 1..4 {
            data.foreign.accumulate(i, energy, &[0.0; 7]);
        }
        add(out, ir, &data).unwrap();
        add(out, ir, &data).unwrap();
        let frame = out.frame(true, &RestraintOutput::default(), Vec::new(), 7, 0.5).unwrap();
        let mut starts = Vec::new();
        for block in &frame.unwrap().blocks[1..] {
            let SubBlock::Int64(v) = &block.sub[1] else { panic!() };
            // Values that fit take one bin and an empty one.
            assert!(block.sub[2].len() <= if energy < 1e9 { 2 } else { 4 });
            starts.push(v[2]);
        }
        starts
    };
    assert!(starts(&mut out, &ir, 5.05).contains(&50));
    ir.fepvals.dh_hist_size = 4;
    assert!(starts(&mut output(&tpr, &ir), &ir, 1e27).contains(&i64::MAX));
}

/// Upstream adds the pending samples to those of the last checkpoint (F-69); a restart from
/// a history of its own has them once.
#[test]
fn samples_of_an_earlier_checkpoint_stay() {
    let (tpr, mut ir) = read("nonanol-fep");
    ir.fepvals.separate_dhdl_file = 1;
    let mut out = output(&tpr, &ir);
    add(&mut out, &ir, &EnergyData::new(1, 3)).unwrap();
    let mut history = EnergyHistory::default();
    out.fill_history(&mut history).unwrap();
    out.fill_history(&mut history).unwrap();
    let mut fresh = EnergyHistory::default();
    out.fill_history(&mut fresh).unwrap();
    assert_eq!(history.delta_h.unwrap().delta_h[0].len(), 2);
    assert_eq!(fresh.delta_h.unwrap().delta_h[0].len(), 1);
}

#[test]
fn lines_of_the_log() {
    assert_eq!(
        log_header(20, 0.04),
        "           Step           Time\n             20        0.04000\n\n"
    );
    assert_eq!(
        log_annealing([("Protein", 301.25)]),
        "Current ref_t for group Protein:    301.2\n\n"
    );
}

/// As in a log of `gmx mdrun`.
#[test]
fn order_tensors_are_logged() {
    let tensors = [
        [3.836_83e-4, -3.229_1e-4, -6.077_3e-5, -0.173, 0.971, 0.168],
        [0.444, -0.075, 0.893, 0.879, 0.229, -0.418],
    ];
    let want = "  Orientation experiment 1:
    order parameter: 0.000383683
    eig:  1.000   -0.173  0.971  0.168
    eig: -0.842    0.444 -0.075  0.893
    eig: -0.158    0.879  0.229 -0.418

";
    assert_eq!(log_order_tensors(&tensors.concat()), want);
    let none = log_order_tensors(&[tensors.concat(), vec![0.0; 12]].concat());
    assert_eq!(none.len(), 2 * want.len() - "0.000383683".len() + 1);
    assert!(none.starts_with(want) && none.contains("experiment 2:\n    order parameter: 0\n"));
    assert_eq!(log_order_tensors(&[]), "");
}
