// SPDX-License-Identifier: LGPL-2.1-or-later
//! Energy files (`gmx_io::edr`) against `enxio.cpp`: files shipped with GROMACS, generated
//! files, all old format versions, both precisions, and files that end early.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fmt::Write as _;
use std::path::PathBuf;

use gmx_io::XdrWriter;
use gmx_io::edr::{Block, EdrFile, EdrFrame, EdrReader, Energy, EnergyName, SubBlock};
use gmx_oracle::text as oracle;
use gmx_testkit::{Gen, refdata};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gmx-rs-edr-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn values<T>(s: &mut String, v: &[T], f: impl Fn(&T) -> String) {
    v.iter().for_each(|x| write!(s, " {}", f(x)).unwrap());
}

/// The port's result as the shim writes it: energies as a mixed-precision GROMACS reads them.
fn text(file: &EdrFile) -> String {
    let mut s = String::from(if file.double { "double\n" } else { "single\n" });
    for n in &file.names {
        writeln!(s, "{}|{}", n.name, n.unit).unwrap();
    }
    for f in &file.frames {
        let (t, dt) = (f.t.to_bits(), f.dt.to_bits());
        writeln!(s, "frame {t:016x} {} {} {dt:016x} {}", f.step, f.nsteps, f.nsum).unwrap();
        for e in &f.energies {
            write!(s, "e {:08x}", (e.e as f32).to_bits()).unwrap();
            if f.nsum > 0 {
                let sums = if file.double {
                    [f64::from(e.sum_sq_dev as f32), f64::from(e.esum as f32)]
                } else {
                    [e.sum_sq_dev, e.esum]
                };
                values(&mut s, &sums, |x| format!("{:016x}", x.to_bits()));
            }
            s.push('\n');
        }
        for b in &f.blocks {
            writeln!(s, "block {}", b.id).unwrap();
            for sub in &b.sub {
                write!(s, "sub {}", sub.type_number()).unwrap();
                match sub {
                    SubBlock::Int(v) => values(&mut s, v, i32::to_string),
                    SubBlock::Float(v) => values(&mut s, v, |x| format!("{:08x}", x.to_bits())),
                    SubBlock::Double(v) => values(&mut s, v, |x| format!("{:016x}", x.to_bits())),
                    SubBlock::Int64(v) => values(&mut s, v, i64::to_string),
                    SubBlock::Char(v) => values(&mut s, v, u8::to_string),
                    SubBlock::String(_) => panic!("not comparable"),
                }
                s.push('\n');
            }
        }
    }
    s
}

/// Both read `bytes`. Returns the port's file and the file as GROMACS writes it again.
fn compare(bytes: &[u8], force_nsum: Option<u16>, what: &str) -> (EdrFile, Vec<u8>) {
    let ours = EdrFile::from_bytes(bytes).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (from, to) = (scratch("from.edr"), scratch("to.edr"));
    std::fs::write(&from, bytes).unwrap();
    // SAFETY: the port has read the file and refuses what GROMACS exits on; the callers cut
    // files only where it is defined and use no strings.
    let theirs = unsafe { oracle::edr_read(&from, Some(&to), force_nsum) }.unwrap();
    assert!(text(&ours) == theirs, "{what}: read differently");
    (ours, std::fs::read(&to).unwrap())
}

#[test]
fn upstream_files_are_identical() {
    let _one = LOCK.lock().unwrap();
    let mut frames = 0;
    for name in ["ener.edr", "ener_numberInName.edr", "orires.edr", "dhdl.edr"] {
        let bytes = std::fs::read(refdata::path(&format!("fileio/{name}"))).unwrap();
        let (mut file, rewritten) = compare(&bytes, None, name);
        assert!(file.to_bytes().unwrap() == bytes, "{name}");
        // One of the files is in double precision, which the oracle does not write.
        file.double = false;
        assert!(file.to_bytes().unwrap() == rewritten, "{name}");
        frames += file.frames.len();
    }
    println!("{frames} frames");
    assert!(frames > 50);
}

/// The scratch files have fixed names.
static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn energies(g: &mut Gen, n: usize) -> Vec<Energy> {
    (0..n)
        .map(|_| Energy {
            e: if g.chance(0.02) { f64::INFINITY } else { g.f64(-1e6, 1e6) },
            sum_sq_dev: g.f64(0.0, 1e5),
            esum: g.f64(-1e9, 1e9),
        })
        .collect()
}

fn block(g: &mut Gen) -> Block {
    let sub = (0..g.below(4))
        .map(|_| {
            let n = g.below(6);
            match g.below(5) {
                0 => SubBlock::Int((0..n).map(|_| g.u64() as i32).collect()),
                1 => SubBlock::Float((0..n).map(|_| g.f32(-1e5, 1e5)).collect()),
                2 => SubBlock::Double((0..n).map(|_| g.f64(-1e5, 1e5)).collect()),
                3 => SubBlock::Int64((0..n).map(|_| g.u64() as i64).collect()),
                _ => SubBlock::Char((0..n).map(|_| g.u64() as u8).collect()),
            }
        })
        .collect();
    Block { id: g.pick(&[0, 1, 3, 4, 6, 7, 99, -1]), sub }
}

fn names(g: &mut Gen, n: usize) -> Vec<EnergyName> {
    (0..n)
        .map(|i| EnergyName {
            name: format!("{} {i}", g.pick(&["Potential", "Pres. DC (bar)", "Box-X", "é", ""])),
            unit: g.pick(&["kJ/mol", "K", "", "nm^3"]).to_owned(),
        })
        .collect()
}

#[test]
fn generated_files_are_read_and_written_identically() {
    let _one = LOCK.lock().unwrap();
    let mut g = Gen::new(0x6564_0001);
    let (mut frames, mut doubles) = (0, 0);
    for case in 0..600 {
        let nre = 1 + g.below(40) as usize;
        let double = g.chance(0.3);
        let first_time = if double { 0.0 } else { -3.0 };
        let list: Vec<EdrFrame> = (0..1 + g.below(6))
            .map(|i| EdrFrame {
                t: g.f64(first_time, 1e5),
                step: g.pick(&[i as i64 * 100, 6_000_000_000 + i as i64, -5]),
                nsteps: g.below(1000) as i64,
                dt: g.f64(0.0, 0.01),
                nsum: g.pick(&[0, 1, 2, 100]),
                // Later frames can have only blocks.
                energies: if i > 0 && g.chance(0.2) { vec![] } else { energies(&mut g, nre) },
                blocks: (0..g.below(4)).map(|_| block(&mut g)).collect(),
            })
            .collect();
        let file = EdrFile { names: names(&mut g, nre), frames: list, double };
        let bytes = file.to_bytes().unwrap();
        // GROMACS writes 1 as 0, too.
        let force = g.pick(&[None, None, Some(0), Some(1), Some(2)]);
        let what = format!("case {case} double {double} force {force:?}");
        let (mut back, rewritten) = compare(&bytes, force, &what);
        assert_eq!(back.double, double, "{what}");
        if !double {
            assert_eq!(back.to_bytes().unwrap(), bytes, "{what}");
        }
        // Mixed-precision GROMACS writes single precision whatever it has read. Its sums of
        // frames without any are left over from earlier frames.
        back.double = false;
        if force != Some(2) || back.frames.iter().all(|f| f.nsum > 0) {
            if let Some(n) = force {
                back.frames.iter_mut().for_each(|f| f.nsum = i32::from(n));
            }
            assert!(back.to_bytes().unwrap() == rewritten, "{what}: written differently");
        }
        frames += back.frames.len();
        doubles += usize::from(double);
    }
    println!("{frames} frames, {doubles} files in double precision");
    assert!(frames > 1500 && doubles > 100);
}

/// A file of format `version`, which nothing writes any more.
fn old_file(g: &mut Gen, version: i32, double: bool, regular: bool) -> Vec<u8> {
    let mut w = XdrWriter::new();
    let real = |w: &mut XdrWriter, v: f64| {
        if double { w.write_f64(v) } else { w.write_f32(v as f32) }
    };
    let nre = 1 + g.below(12) as i32;
    // The bare format of version 1 has no version number anywhere.
    let bare = version == 1;
    if !bare {
        w.write_i32(-55555);
        w.write_i32(version);
    }
    w.write_i32(nre);
    for i in 0..nre {
        w.write_string(format!("term {i}").as_bytes()).unwrap();
        if version >= 2 {
            w.write_string(b"K").unwrap();
        }
    }
    let first = g.pick(&[0i32, 0, 700]);
    let mut step = first;
    let mut sums = vec![[0.0f64; 2]; nre as usize];
    for i in 0..1 + g.below(7) as i32 {
        let every = if regular { 10 } else { 1 + g.below(20) as i32 };
        // Joined files can go back in time, even to before the first step.
        if bare && !regular && step >= 300 && g.chance(0.2) {
            step -= 300;
        } else if i > 0 {
            step += every;
        }
        let nsum = if regular { 10 } else { g.pick(&[0, 1, 10]) };
        if bare {
            real(&mut w, f64::from(step) * 0.5);
            w.write_i32(step);
        } else {
            real(&mut w, -2e10);
            w.write_i32(-7_777_777);
            w.write_i32(version);
            w.write_f64(f64::from(step) * 0.002);
            w.write_i64(i64::from(step));
            w.write_i32(nsum);
            if version >= 3 {
                w.write_i64(i64::from(every));
            }
            if version >= 5 {
                w.write_f64(0.002);
            }
        }
        w.write_i32(nre);
        let ndisre = if version < 4 && !double && g.chance(0.4) { g.below(5) as i32 } else { 0 };
        // Reserved from version 4.
        w.write_i32(if version < 4 { ndisre } else { 17 });
        // GROMACS takes blocks of old files to be in its own precision (F-60).
        let blocks = if version < 4 && double { 0 } else { g.below(3) as i32 };
        w.write_i32(blocks);
        let sizes: Vec<i32> = (0..blocks).map(|_| g.below(5) as i32).collect();
        for (b, &n) in sizes.iter().enumerate() {
            if version >= 4 {
                w.write_i32(b as i32 + 2);
                w.write_i32(1);
                w.write_i32(1);
            }
            w.write_i32(n);
        }
        w.write_i32(nre * if double { 32 } else { 16 });
        w.write_i32(0);
        w.write_i32(0);
        let no_sums = bare && g.chance(0.1);
        for sum in &mut sums {
            real(&mut w, g.f64(-50.0, 50.0));
            if bare || nsum > 0 {
                sum[0] += g.f64(0.0, 9.0);
                sum[1] += g.f64(-90.0, 50.0);
                real(&mut w, sum[0]);
                real(&mut w, if no_sums { 0.0 } else { sum[1] });
                if bare {
                    real(&mut w, 3.25);
                }
            }
        }
        for _ in 0..2 * ndisre + sizes.iter().sum::<i32>() {
            w.write_f32(g.f32(-4.0, 4.0));
        }
    }
    w.into_bytes()
}

#[test]
fn old_versions_are_read_identically() {
    let _one = LOCK.lock().unwrap();
    let mut g = Gen::new(0x6564_0002);
    let (mut converted, mut restraints) = (0, 0);
    for case in 0..1500 {
        let version = 1 + g.below(5) as i32;
        // The sums of old double-precision files are converted from rounded values in a
        // mixed-precision GROMACS and from the values themselves in the port.
        let double = version > 1 && g.chance(0.3);
        let regular = g.chance(0.5);
        let bytes = old_file(&mut g, version, double, regular);
        let what = format!("case {case} version {version} double {double}");
        let (file, _) = compare(&bytes, None, &what);
        assert_eq!(file.double, double, "{what}");
        if version == 1 {
            converted += file.frames.iter().skip(1).filter(|f| f.nsum > 0).count();
            assert!(file.names.iter().all(|n| n.unit == "kJ/mol"));
        }
        restraints += file.frames.iter().filter(|f| f.find_block(3, 0).is_some()).count();
    }
    println!("{converted} frames with converted sums, {restraints} with restraint blocks");
    assert!(converted > 300 && restraints > 200);
}

#[test]
fn a_version_1_file_that_continues_in_a_new_version_is_identical() {
    let _one = LOCK.lock().unwrap();
    let mut g = Gen::new(0x6564_0003);
    for case in 0..100 {
        let mut bytes = old_file(&mut g, 1, false, true);
        let file = EdrFile::from_bytes(&bytes).unwrap();
        let mut w = XdrWriter::new();
        let mut step = file.frames.last().unwrap().step;
        let first = file.frames[0].step;
        for _ in 0..3 {
            step += 10;
            let frame = EdrFrame {
                t: 1e4,
                step,
                nsteps: 10,
                dt: 0.002,
                nsum: g.pick(&[10, 0, (step - first + 1) as i32]),
                energies: energies(&mut g, file.names.len()),
                blocks: vec![],
            };
            gmx_io::edr::write_frame(&mut w, &frame, false).unwrap();
        }
        bytes.extend_from_slice(w.as_bytes());
        compare(&bytes, None, &format!("case {case}"));
    }
}

/// Names with a version number and frames without one, and steps beyond 32 bits.
#[test]
fn mixed_versions_are_read_identically() {
    let _one = LOCK.lock().unwrap();
    let mut g = Gen::new(0x6564_0004);
    for case in 0..200 {
        let old = old_file(&mut g, 1, false, true);
        let file = EdrFile::from_bytes(&old).unwrap();
        let mut w = XdrWriter::new();
        let versioned = g.chance(0.5);
        let names_end = EdrReader::new(&old).unwrap().position();
        let mut bytes = if versioned {
            gmx_io::edr::write_names(&mut w, &file.names).unwrap();
            w.as_bytes().to_vec()
        } else {
            old[..names_end].to_vec()
        };
        bytes.extend_from_slice(&old[names_end..]);
        let mut w = XdrWriter::new();
        let step = g.pick(&[3_000_000_000, 40, i64::from(i32::MAX)]);
        let energies = energies(&mut g, file.names.len());
        let frame = EdrFrame { step, nsum: 5, energies, ..EdrFrame::default() };
        gmx_io::edr::write_frame(&mut w, &frame, false).unwrap();
        bytes.extend_from_slice(w.as_bytes());
        bytes.extend_from_slice(&old[names_end..]);
        compare(&bytes, None, &format!("case {case} versioned {versioned} step {step}"));
    }
}

#[test]
fn files_that_end_early_are_read_identically() {
    let _one = LOCK.lock().unwrap();
    let bytes = std::fs::read(refdata::path("fileio/orires.edr")).unwrap();
    let mut reader = EdrReader::new(&bytes).unwrap();
    let mut ends = vec![reader.position()];
    while reader.next_frame().unwrap().is_some() {
        ends.push(reader.position());
    }
    let mut cuts = 0;
    for pair in ends.windows(2) {
        // Behind the frame, inside the first number of the next one, and in the data. The
        // header is left out: GROMACS goes on with undefined numbers there.
        for cut in [pair[1], pair[1] - 1, pair[1] - 4, pair[1] - 100, pair[0] + 2] {
            if cut <= ends[1] - 200 {
                continue;
            }
            let (file, _) = compare(&bytes[..cut], None, &format!("cut at {cut}"));
            assert_eq!(file.frames.len(), ends.iter().filter(|&&e| e <= cut).count() - 1);
            cuts += 1;
        }
    }
    println!("{cuts} files");
    assert!(cuts >= 5);
}
