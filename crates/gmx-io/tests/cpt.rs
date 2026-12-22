// SPDX-License-Identifier: LGPL-2.1-or-later
//! Checkpoints: files written by `mdrun` (`tests/refdata/cpt`), old formats, damaged files.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::GmxResult;
use gmx_io::XdrWriter;
use gmx_io::cpt::{
    AwhBias, AwhHistory, Checkpoint, EkinState, EnergyHistory, EssentialDynamicsHistory,
    FreeEnergyHistory, Header, OutputFile, State, SwapHistory, SwapIonType,
};
use gmx_io::kvt::{KvtObject, KvtValue};
use gmx_testkit::{Gen, refdata};

fn file(name: &str) -> Vec<u8> {
    std::fs::read(refdata::path(&format!("cpt/{name}.cpt"))).unwrap()
}

fn read(name: &str) -> Checkpoint {
    Checkpoint::from_bytes(&file(name)).unwrap()
}

#[test]
fn a_file_of_the_leap_frog_integrator() {
    let c = read("leapfrog-npt");
    let h = &c.header;
    assert_eq!((h.file_version, h.num_atoms, h.step, h.simulation_part), (23, 6, 8, 1));
    assert_eq!((h.time, h.double_precision, h.modular_simulator), (0.008, Some(false), false));
    let s = &c.state;
    assert_eq!(s.box_.unwrap()[0], [3.01, 0.0, 0.0]);
    assert_eq!((s.x.as_ref().unwrap().len(), s.v.as_ref().unwrap().len()), (6, 6));
    assert!(s.box_velocity.is_some() && s.pressure_prev.is_some() && s.lambda.is_none());
    let ekin = c.ekin.unwrap();
    assert!(ekin.has_kinetic_energies && ekin.num_tensors == 1 && ekin.half_step.len() == 1);
    let names: Vec<_> = c.output_files.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["out.log", "out.edr"]);
    assert!(c.output_files.iter().all(|f| f.offset > 0));
    assert_eq!(Header::from_bytes(&file("leapfrog-npt")).unwrap(), c.header);
}

#[test]
fn files_of_methods_with_a_history() {
    let fe = read("free-energy");
    let dh = fe.energy_history.unwrap().delta_h.unwrap();
    assert!(!dh.delta_h.is_empty() && dh.delta_h.iter().all(|v| !v.is_empty()));
    assert_eq!(fe.state.lambda, Some([0.5; 7]));

    let pull = read("pull");
    let history = pull.pull_history.unwrap();
    assert_eq!((history.coordinates.len(), history.num_values_in_x_sum), (1, 7));
    // The first group is that of the absolute reference.
    assert_eq!((history.groups.len(), pull.state.pull_com_prev_step.unwrap().len()), (3, 3));

    let ed = read("ed").essential_dynamics;
    assert!(ed.len() == 1 && !ed[0].reference.is_empty());

    let awh = read("awh").awh.unwrap();
    let points = &awh.biases[0].points;
    let sum: f64 = points.iter().map(|p| p.target).sum();
    assert!((sum - 1.0).abs() < 1e-9, "the target distribution is normalized: {sum}");

    let orires = read("orires").state;
    assert!(orires.orire_init.is_some() && !orires.orire_dtav.unwrap().is_empty());

    let swap = read("swap").swap.unwrap();
    let requested: Vec<_> = swap.ion_types.iter().map(|i| i.requested).collect();
    assert_eq!((swap.swap_type, requested), (3, vec![[19, 0], [19, 0]]));
    assert_eq!(swap.ion_types[0].channel_label.len(), 19);

    let modular = read("expanded");
    assert!(modular.header.modular_simulator && modular.free_energy_history.is_none());
    let keys: Vec<_> = modular.modular_simulator.properties.iter().map(|p| p.0.as_str()).collect();
    assert!(!keys.is_empty());
    let is_object =
        |k: &&str| matches!(modular.modular_simulator.get(k), Some(KvtValue::Object(_)));
    assert!(keys.iter().all(is_object));
}

/// Version 3: one set of flags, with those of the energy history after the 17th.
#[test]
fn energy_history_of_version_3() {
    let mut w = XdrWriter::new();
    w.write_i32(171_817);
    (0..6).for_each(|_| w.write_string(b"s").unwrap());
    // Version, atoms, temperature groups, integrator, part, step.
    [3, 0, 1, 0, 2, 40].into_iter().for_each(|v| w.write_i32(v));
    w.write_f64(0.5);
    (0..5).for_each(|_| w.write_i32(1));
    w.write_i32(0b111 << 17 | 1 << 1);
    // The box in double precision.
    [9, 2].into_iter().for_each(|v| w.write_i32(v));
    (0..9).for_each(|i| w.write_f64(0.1 * f64::from(i)));
    // The number of terms, squared deviations, sums.
    [1, 0, 2].into_iter().for_each(|v| w.write_i32(v));
    for v in [[1.0f32, 2.0], [3.0, 4.0]] {
        [2, 1].into_iter().for_each(|v| w.write_i32(v));
        w.write_f32_slice(&v);
    }
    // No output files.
    [0, 171_819].into_iter().for_each(|v| w.write_i32(v));

    let c = Checkpoint::from_bytes(w.as_bytes()).unwrap();
    assert_eq!((c.header.step, c.header.simulation_part, c.header.time), (40, 2, 0.5));
    assert_eq!((c.header.nose_hoover_chain_length, c.header.double_precision), (1, None));
    assert_eq!(c.state.box_.unwrap()[1], [0.3f64 as f32, 0.4, 0.5]);
    assert_eq!(c.state, State { box_: c.state.box_, ..State::default() });
    let e = c.energy_history.unwrap();
    assert_eq!((e.sum_sq_dev, &e.sum), (vec![1.0, 2.0], &vec![3.0, 4.0]));
    // What the format did not have is taken from the rest.
    assert_eq!((e.sum_sim, e.num_steps, e.num_sum), (e.sum, 0, 0));
}

/// Positions without a type have the precision of the file.
#[test]
fn essential_dynamics_of_a_double_precision_file() {
    let x = vec![[1.0f32, 2.0, 3.0]; 2];
    let ed = EssentialDynamicsHistory { reference: x.clone(), average: Vec::new() };
    let c = Checkpoint { essential_dynamics: vec![ed], ..Checkpoint::default() };
    let single = c.to_bytes().unwrap();
    // Magic number, six empty strings and the version come before the precision.
    let mut double = single.clone();
    double[35] = 1;
    let positions = single.len() - 4 * 5 - 24;
    let mut w = XdrWriter::new();
    x.as_flattened().iter().for_each(|&v| w.write_f64(f64::from(v)));
    double.splice(positions..positions + 24, w.into_bytes());
    let read = Checkpoint::from_bytes(&double).unwrap();
    assert_eq!(read.header.double_precision, Some(true));
    assert_eq!(read.essential_dynamics, c.essential_dynamics);
}

#[test]
fn damaged_files_are_errors_or_read_without_a_panic() {
    let mut g = Gen::new(0x6370_7404);
    for name in ["leapfrog-npt", "vv-mttk", "free-energy", "pull", "ed", "expanded"] {
        let bytes = file(name);
        for end in (0..bytes.len()).step_by(3) {
            assert!(Checkpoint::from_bytes(&bytes[..end]).is_err(), "{name} cut at {end}");
        }
        for _ in 0..3000 {
            let mut damaged = bytes.clone();
            for _ in 0..g.int(1, 3) {
                let at = g.below(bytes.len() as u64) as usize;
                damaged[at] = g.pick(&[0, 1, 0x7f, 0x80, 0xff]);
            }
            if let Ok(c) = Checkpoint::from_bytes(&damaged) {
                // Whatever was read can be written unless it contradicts itself.
                if let Ok(again) = c.to_bytes() {
                    assert!(Checkpoint::from_bytes(&again).is_ok(), "{name}");
                }
            }
        }
    }
}

/// Counts of 2³¹ - 1 must not allocate anything.
#[test]
fn absurd_counts_are_refused() {
    for name in ["leapfrog-npt", "vv-mttk", "free-energy", "pull", "ed", "awh", "orires"] {
        let bytes = file(name);
        for at in (0..bytes.len().min(4000)).step_by(4) {
            let mut damaged = bytes.clone();
            damaged[at..at + 4].copy_from_slice(&i32::MAX.to_be_bytes());
            let _ = Checkpoint::from_bytes(&damaged);
        }
    }
}

#[test]
fn newer_and_foreign_files_are_refused() {
    let mut bytes = file("ed");
    assert!(Header::from_bytes(b"").is_err());
    assert!(Header::from_bytes(b"not a checkpoint").is_err());
    let version = bytes.windows(4).position(|w| w == [0, 0, 0, 23]).unwrap();
    bytes[version + 3] = 24;
    let error = Checkpoint::from_bytes(&bytes).unwrap_err().to_string();
    assert!(error.contains("version 24"), "{error}");
}

fn write(change: impl FnOnce(&mut Checkpoint)) -> GmxResult<Vec<u8>> {
    let mut c = Checkpoint::default();
    c.header.num_atoms = 1;
    c.header.num_lambda = 2;
    c.state.x = Some(vec![[0.0; 3]]);
    change(&mut c);
    c.to_bytes()
}

#[test]
fn contradictions_are_not_written() {
    write(|_| {}).unwrap();
    write(|c| c.state.v = Some(Vec::new())).unwrap_err();
    write(|c| c.header.version = "v".repeat(1024)).unwrap_err();
    write(|c| c.header.version = "v".repeat(1023)).unwrap();
    write(|c| c.header.host = "h".repeat(255)).unwrap_err();
    write(|c| c.output_files = vec![OutputFile { name: "a\0".into(), ..Default::default() }])
        .unwrap_err();
    write(|c| {
        let full_step = vec![[[0.0; 3]; 3]];
        c.ekin = Some(EkinState { num_tensors: 2, full_step, ..EkinState::default() });
    })
    .unwrap_err();
    write(|c| {
        let weights = Some(vec![0.0; 3]);
        c.free_energy_history = Some(FreeEnergyHistory { weights, ..Default::default() });
    })
    .unwrap_err();
    write(|c| {
        let transitions = Some(vec![0.0; 2]);
        c.free_energy_history = Some(FreeEnergyHistory { transitions, ..Default::default() });
    })
    .unwrap_err();
    write(|c| {
        let mut bias = AwhBias::default();
        bias.force_correlation.shape = [1, 1, 1];
        c.awh = Some(AwhHistory { biases: vec![bias], potential_offset: 0.0 });
    })
    .unwrap_err();
    let swap = SwapHistory { swap_type: 1, num_average: 1, ..SwapHistory::default() };
    write(|c| c.swap = Some(SwapHistory { swap_type: 0, ..swap.clone() })).unwrap_err();
    write(|c| c.swap = Some(swap.clone())).unwrap();
    let ion = SwapIonType { past: [vec![1], vec![2]], ..SwapIonType::default() };
    let with = |ion: SwapIonType| SwapHistory { ion_types: vec![ion], ..swap.clone() };
    write(|c| c.swap = Some(with(ion.clone()))).unwrap();
    write(|c| c.swap = Some(with(SwapIonType::default()))).unwrap_err();
    write(|c| c.swap = Some(with(SwapIonType { channel_label: vec![0], ..ion.clone() })))
        .unwrap_err();
}

/// As upstream, histories without a value are left out, and tensors that are missing are
/// written as zeros.
#[test]
fn empty_histories_are_not_written() {
    let bytes = write(|c| {
        c.energy_history = Some(EnergyHistory { num_steps: 5, ..EnergyHistory::default() });
        c.pull_history = Some(gmx_io::cpt::PullHistory::default());
        c.awh = Some(AwhHistory::default());
        c.ekin = Some(EkinState { num_tensors: 2, ..EkinState::default() });
    })
    .unwrap();
    let c = Checkpoint::from_bytes(&bytes).unwrap();
    assert!(c.energy_history.is_none() && c.pull_history.is_none() && c.awh.is_none());
    assert_eq!(c.ekin.unwrap().full_step, vec![[[0.0; 3]; 3]; 2]);
}

/// Counts that are small enough one by one, but not together.
#[test]
fn repeated_counts_do_not_exhaust_memory() {
    let bytes = Checkpoint::default().to_bytes().unwrap();
    // The end: flags of AWH, pulling and the modular simulator, output files, two trees, magic number.
    let start = bytes.len() - 7 * 4;
    let words = |v: &[i32]| v.iter().flat_map(|v| v.to_be_bytes()).collect::<Vec<u8>>();
    // Only the number of points of each of 4,000 biases.
    let mut awh = bytes[..start].to_vec();
    awh.extend(words(&[1 << 3, 0, 4000]));
    awh.extend(words(&[5; 4000]));
    let error = Checkpoint::from_bytes(&awh).unwrap_err().to_string();
    assert!(error.contains("without their values"), "{error}");

    let ion = |n: usize| SwapIonType {
        channel_label: vec![0; n],
        came_from: vec![0; n],
        ..SwapIonType::default()
    };
    let swap = |types: usize| {
        write(|c| {
            c.header.num_atoms = 10;
            c.state.x = Some(vec![[0.0; 3]; 10]);
            let ion_types = vec![ion(10); types];
            c.swap = Some(SwapHistory { swap_type: 1, ion_types, ..SwapHistory::default() });
        })
        .unwrap()
    };
    Checkpoint::from_bytes(&swap(16)).unwrap();
    Checkpoint::from_bytes(&swap(17)).unwrap_err();
}

#[test]
fn trees_that_cannot_be_read_are_not_written() {
    let tree = |properties: &[(&str, KvtValue)]| KvtObject {
        properties: properties.iter().map(|(k, v)| ((*k).to_string(), v.clone())).collect(),
    };
    let int = KvtValue::Int(1);
    write(|c| c.md_modules = tree(&[("a", int.clone()), ("b", int.clone())])).unwrap();
    write(|c| c.md_modules = tree(&[("a", int.clone()), ("a", int.clone())])).unwrap_err();
    write(|c| c.md_modules = tree(&[("a\0", int.clone())])).unwrap_err();
    write(|c| c.md_modules = tree(&[("a", KvtValue::String("b\0".into()))])).unwrap_err();
    let nested = |n: usize| (0..n).fold(int.clone(), |v, _| KvtValue::Array(vec![v]));
    let deepest = write(|c| c.md_modules = tree(&[("a", nested(64))])).unwrap();
    Checkpoint::from_bytes(&deepest).unwrap();
    write(|c| c.md_modules = tree(&[("a", nested(65))])).unwrap_err();
    // The header tells whether there is data of the modular simulator.
    write(|c| c.header.modular_simulator = true).unwrap_err();
    write(|c| c.modular_simulator = tree(&[("a", int.clone())])).unwrap_err();
    write(|c| {
        c.header.modular_simulator = true;
        c.modular_simulator = tree(&[("a", int.clone())]);
        c.free_energy_history = Some(FreeEnergyHistory::default());
    })
    .unwrap_err();

    // GROMACS stops on such a file.
    let mut bytes =
        write(|c| c.md_modules = tree(&[("aa", int.clone()), ("ab", int.clone())])).unwrap();
    let at = bytes.windows(2).position(|w| w == b"ab").unwrap();
    bytes[at + 1] = b'a';
    let error = Checkpoint::from_bytes(&bytes).unwrap_err().to_string();
    assert!(error.contains("duplicate key"), "{error}");
}

#[test]
fn old_swap_protocols_and_wrong_types_are_refused() {
    let swap = SwapHistory { swap_type: 1, flux_leak: 77, ..SwapHistory::default() };
    let bytes = write(|c| c.swap = Some(swap)).unwrap();
    let at = bytes.windows(4).rposition(|w| w == 77i32.to_be_bytes()).unwrap() - 12;
    assert_eq!(bytes[at + 3], 2);
    let mut old = bytes.clone();
    old[at + 3] = 1;
    let error = Checkpoint::from_bytes(&old).unwrap_err().to_string();
    assert!(error.contains("old version of the ion"), "{error}");

    // One integer: its count, its type and itself.
    let mut bytes = write(|c| c.state.fep_state = Some(0x1234)).unwrap();
    let at = bytes.windows(4).position(|w| w == 0x1234i32.to_be_bytes()).unwrap() - 1;
    assert_eq!(bytes[at], 0);
    for ty in [1, 2] {
        bytes[at] = ty;
        let error = Checkpoint::from_bytes(&bytes).unwrap_err().to_string();
        assert!(error.contains("has type"), "{error}");
    }
}
