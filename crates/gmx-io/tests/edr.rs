// SPDX-License-Identifier: LGPL-2.1-or-later
//! Reference and property tests of energy files (`gmx_io::edr`); no oracle needed.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::GmxError;
use gmx_io::XdrWriter;
use gmx_io::edr::{self, Block, EdrFile, EdrFrame, EdrReader, Energy, EnergyName, SubBlock};
use gmx_testkit::{Gen, refdata};

fn upstream(name: &str) -> Vec<u8> {
    std::fs::read(refdata::path(&format!("fileio/{name}"))).unwrap()
}

/// `gmx energy` prints the time and the chosen terms with six decimals.
#[test]
fn energies_are_those_of_gmx_energy() {
    let file = EdrFile::from_bytes(&upstream("ener.edr")).unwrap();
    for (reference, terms) in [
        ("EnergyTest_ExtractEnergy.xml", &["Potential", "Kinetic En.", "Total Energy"][..]),
        ("EnergyTest_ExtractEnergyMixed.xml", &["Total Energy", "Pressure", "Box-Z", "Volume"]),
    ] {
        let expected = refdata::reals(&format!("fileio/{reference}")).unwrap();
        let mut ours = Vec::new();
        for frame in &file.frames {
            ours.push(frame.t);
            ours.extend(terms.iter().map(|t| frame.energy(&file.names, t).unwrap().e));
        }
        assert!(expected.len() > 20);
        assert_eq!(ours.len(), expected.len(), "{reference}");
        for (a, b) in ours.iter().zip(&expected) {
            assert!((a - b).abs() <= 0.5e-6 * (1.0 + 1e-6), "{a} {b}");
        }
    }
    let unit = |n: &str| file.names.iter().find(|x| x.name == n).unwrap().unit.clone();
    assert_eq!([unit("Pressure"), unit("Box-Z"), unit("Volume")], ["bar", "nm", "nm^3"]);
    let missing = file.frames[0].energy(&file.names, "Barostat");
    assert!(matches!(missing, Err(GmxError::InconsistentInput(_))));
}

#[test]
fn files_are_reproduced_in_both_precisions() {
    let mut doubles = 0;
    for name in ["ener.edr", "ener_numberInName.edr", "orires.edr", "dhdl.edr"] {
        let bytes = upstream(name);
        let file = EdrFile::from_bytes(&bytes).unwrap();
        assert!(file.to_bytes().unwrap() == bytes, "{name}");
        doubles += usize::from(file.double);
    }
    assert_eq!(doubles, 1);
}

#[test]
fn blocks_are_found_by_id() {
    let file = EdrFile::from_bytes(&upstream("dhdl.edr")).unwrap();
    let frame = &file.frames[0];
    let (first, block) = frame.find_block(edr::block_id::FREE_ENERGY, 0).unwrap();
    assert!(!block.sub.is_empty());
    assert!(frame.find_block(edr::block_id::FREE_ENERGY, first + 1).is_none());
    let mut next = 0;
    let mut raw = 0;
    while let Some((i, _)) = frame.find_block(edr::block_id::DH_RAW, next) {
        (next, raw) = (i + 1, raw + 1);
    }
    assert_eq!(raw, frame.blocks.iter().filter(|b| b.id == 6).count());
    assert!(raw > 1);
}

fn sample(double: bool) -> EdrFile {
    let blocks = vec![
        Block {
            id: 1,
            sub: vec![SubBlock::String(vec!["a".into(), String::new(), "tail".into()])],
        },
        Block { id: 9, sub: vec![SubBlock::Char(vec![0, 255]), SubBlock::Int64(vec![i64::MIN])] },
        Block { id: 2, sub: vec![] },
    ];
    let energies = vec![Energy { e: 1.5, sum_sq_dev: 0.25, esum: 15.0 }, Energy::default()];
    let frame =
        EdrFrame { t: 0.1, step: 1 << 40, nsteps: 10, dt: 0.002, nsum: 10, energies, blocks };
    let name = |s: &str| EnergyName { name: s.into(), unit: "K".into() };
    EdrFile { names: vec![name("T"), name("Ω")], frames: vec![frame.clone(), frame], double }
}

#[test]
fn all_types_of_data_survive() {
    for double in [false, true] {
        let mut file = sample(double);
        assert_eq!(EdrFile::from_bytes(&file.to_bytes().unwrap()).unwrap(), file);
        // One step is no sum.
        file.frames[1].nsum = 1;
        let back = EdrFile::from_bytes(&file.to_bytes().unwrap()).unwrap();
        assert_eq!(back.frames[1].nsum, 0);
        assert_eq!(back.frames[1].energies[0], Energy { e: 1.5, ..Energy::default() });
    }
}

#[test]
fn a_file_cut_anywhere_gives_its_complete_frames() {
    for double in [false, true] {
        let bytes = sample(double).to_bytes().unwrap();
        let mut reader = EdrReader::new(&bytes).unwrap();
        reader.next_frame().unwrap().unwrap();
        let second = reader.position();
        for cut in 0..bytes.len() {
            let Ok(mut reader) = EdrReader::new(&bytes[..cut]) else {
                assert!(cut < second);
                continue;
            };
            let mut n = 0;
            while reader.next_frame().unwrap().is_some() {
                n += 1;
            }
            assert_eq!(n, usize::from(cut >= second), "{cut}");
            assert_eq!(reader.position() == second, n == 1);
            // Less than one number is the end of the file, not of a frame.
            let real = if double { 8 } else { 4 };
            assert_eq!(reader.is_incomplete(), n == 0 || cut >= second + real, "{cut}");
        }
    }
}

#[test]
fn damaged_files_do_not_panic() {
    let mut g = Gen::new(0x6564_7201);
    let files = [sample(false).to_bytes().unwrap(), sample(true).to_bytes().unwrap()];
    let mut errors = 0;
    for _ in 0..20_000 {
        let mut data = files[g.below(2) as usize].clone();
        for _ in 0..=g.below(3) {
            let at = g.below(data.len() as u64) as usize;
            let any = g.u64() as u8;
            data[at] = g.pick(&[0, 1, 0x7f, 0x80, 0xff, any]);
        }
        errors += usize::from(EdrFile::from_bytes(&data).is_err());
    }
    assert!(errors > 1000);
}

#[test]
fn what_is_not_an_energy_file_is_refused() {
    let error = |bytes: &[u8]| EdrFile::from_bytes(bytes).unwrap_err().to_string();
    assert!(error(&[]).contains("empty"));
    assert!(error(&(-1i32).to_be_bytes()).contains("magic"));
    let good = sample(false).to_bytes().unwrap();
    let mut newer = good.clone();
    newer[7] = 6;
    assert!(error(&newer).contains("version 6"));
    let mut w = XdrWriter::new();
    edr::write_names(&mut w, &sample(false).names).unwrap();
    let names = w.len();
    assert!(error(w.as_bytes()).contains("not recognized"));
    let mut magic = good;
    magic[names + 4] = 0;
    assert!(error(&magic).contains("magic"));
    let long = EnergyName { name: "x".repeat(4097), unit: String::new() };
    assert!(matches!(edr::write_names(&mut w, &[long]), Err(GmxError::Range(_))));
    assert_eq!(w.len(), names);
}

/// Files of version 1 have sums from the start of the run; the port gives those between
/// frames, from which averages and fluctuations of any part follow.
#[test]
fn sums_of_version_1_files_are_split_between_frames() {
    let mut g = Gen::new(0x6564_7202);
    let values: Vec<f64> = (0..101).map(|_| g.f64(-5.0, 20.0)).collect();
    let sums = |v: &[f64]| {
        let sum: f64 = v.iter().sum();
        let average = sum / v.len() as f64;
        (sum, v.iter().map(|x| (x - average).powi(2)).sum::<f64>())
    };
    let mut w = XdrWriter::new();
    w.write_i32(1);
    w.write_string(b"T").unwrap();
    for step in (0..=100).step_by(20) {
        w.write_f64(step as f64);
        for i in [step, 1, 0, 0, 32, 0, 0] {
            w.write_i32(i);
        }
        let (sum, dev) = sums(&values[..=step as usize]);
        for x in [values[step as usize], dev, sum, 0.0] {
            w.write_f64(x);
        }
    }
    let mut reader = EdrReader::new(w.as_bytes()).unwrap();
    assert!(reader.is_double());
    reader.next_frame().unwrap().unwrap();
    for i in 0..5 {
        let frame = reader.next_frame().unwrap().unwrap();
        assert_eq!((frame.nsum, frame.nsteps, frame.step), (20, 20, 20 * (i + 1)));
        let (sum, dev) = sums(&values[20 * i as usize + 1..=20 * (i as usize + 1)]);
        assert!((frame.energies[0].esum - sum).abs() < 1e-9);
        assert!((frame.energies[0].sum_sq_dev - dev).abs() < 1e-9 * dev, "{i}");
    }
    assert!(reader.next_frame().unwrap().is_none() && reader.sums_are_consistent());
}

#[test]
fn a_double_precision_file_can_start_before_zero() {
    let mut file = sample(true);
    file.frames[0].t = -5.0;
    assert_eq!(EdrFile::from_bytes(&file.to_bytes().unwrap()).unwrap(), file);
}

/// Steps of version 5 frames in a version 1 file can have any size.
#[test]
fn extreme_steps_do_not_panic() {
    let mut w = XdrWriter::new();
    w.write_i32(1);
    w.write_string(b"T").unwrap();
    let old = |w: &mut XdrWriter, step: i32| {
        w.write_f32(1.0);
        for i in [step, 1, 0, 0, 16, 0, 0] {
            w.write_i32(i);
        }
        (0..4).for_each(|_| w.write_f32(1.0));
    };
    old(&mut w, 0);
    for step in [i64::MIN, 3_000_000_000, i64::MAX] {
        let energies = vec![Energy::default()];
        edr::write_frame(&mut w, &EdrFrame { step, energies, ..EdrFrame::default() }, false)
            .unwrap();
        old(&mut w, 20);
    }
    let file = EdrFile::from_bytes(w.as_bytes()).unwrap();
    // The previous step has 32 bits.
    assert_eq!(file.frames[4].nsteps, 20 + 1_294_967_296);
}
