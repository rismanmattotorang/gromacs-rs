// SPDX-License-Identifier: LGPL-2.1-or-later
//! Differential tests: `gmx_io::xdr` and `gmx_io::xdr3d` against the C++ oracle.
//! Tolerance class T0 throughout: bytes written and floats read are compared bitwise.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::needless_range_loop)]

use gmx_core::RVec;
use gmx_io::xdr::{XdrReader, XdrWriter};
use gmx_io::xdr3d::{XtcMagic, read_compressed_coords, write_compressed_coords};
use gmx_oracle::oracle;
use gmx_testkit::Gen;
use gmx_testkit::cmp::{assert_bits_eq, flat};
use gmx_testkit::coords::{self, SHAPES, Shape};

const MAGICS: [XtcMagic; 2] = [XtcMagic::V1995, XtcMagic::V2023];

#[test]
fn primitives_are_byte_identical() {
    let mut g = Gen::new(0xd0c0_0001);
    for case in 0..2000 {
        let i = g.u64() as i32;
        let f = f32::from_bits(g.u64() as u32);
        let d = f64::from_bits(g.u64());
        let l = g.u64() as i64;
        let s: Vec<u8> = (0..g.below(40)).map(|_| g.int(1, 255) as u8).collect();
        let opaque: Vec<u8> = (0..g.below(40)).map(|_| g.u64() as u8).collect();
        let vec: Vec<f32> = (0..g.below(12)).map(|_| f32::from_bits(g.u64() as u32)).collect();

        let theirs = oracle::xdr_primitives(i, f, d, l, &s, &opaque, &vec).unwrap();
        let mut w = XdrWriter::new();
        w.write_i32(i);
        w.write_f32(f);
        w.write_f64(d);
        w.write_i64(l);
        w.write_string(&s).unwrap();
        w.write_opaque(&opaque);
        w.write_f32_slice(&vec);
        assert_eq!(w.as_bytes(), theirs.as_slice(), "case {case}");

        // And back, from the bytes GROMACS wrote.
        let mut r = XdrReader::new(&theirs);
        assert_eq!(r.read_i32().unwrap(), i);
        assert_eq!(r.read_f32().unwrap().to_bits(), f.to_bits());
        assert_eq!(r.read_f64().unwrap().to_bits(), d.to_bits());
        assert_eq!(r.read_i64().unwrap(), l);
        assert_eq!(r.read_string(64).unwrap(), s.as_slice());
        assert_eq!(r.read_opaque(opaque.len()).unwrap(), opaque.as_slice());
        let mut back = vec![0.0f32; vec.len()];
        r.read_f32_into(&mut back).unwrap();
        assert_bits_eq(&back, &vec, &case);
        assert!(r.is_at_end());
    }
}

/// Encode with both, compare the bytes; decode the bytes with both, compare the floats.
/// Returns false if the oracle wrapper refuses the input as undefined upstream.
fn check_frame(x: &[RVec], precision: f32, magic: XtcMagic, label: &dyn std::fmt::Debug) -> bool {
    let Ok((theirs, decoded)) = oracle::xdr3dfcoord_roundtrip(x, precision, magic.number()) else {
        return false;
    };
    let mut w = XdrWriter::new();
    write_compressed_coords(&mut w, x, precision, magic)
        .unwrap_or_else(|e| panic!("port refuses what GROMACS encodes: {e} for {label:?}"));
    if w.as_bytes() != theirs.as_slice() {
        let at = w.as_bytes().iter().zip(&theirs).position(|(a, b)| a != b);
        panic!(
            "T0 mismatch in encoded bytes: lengths {} vs {}, first difference at {at:?}\ncase: {label:?}",
            w.len(),
            theirs.len()
        );
    }
    assert_eq!(decoded.consumed, theirs.len(), "{label:?}");

    let mut r = XdrReader::new(&theirs);
    let (ours, ours_precision) = read_compressed_coords(&mut r, Some(x.len()), magic).unwrap();
    assert!(r.is_at_end(), "{label:?}");
    assert_bits_eq(&flat(&ours), &flat(&decoded.x), label);
    assert_bits_eq(&[ours_precision], &[decoded.precision], label);
    true
}

#[test]
fn compressed_coordinates_are_byte_identical() {
    let mut g = Gen::new(0xd0c0_0002);
    let sizes = [0usize, 1, 2, 9, 10, 11, 12, 15, 16, 17, 30, 64, 100, 257, 1000, 3000];
    let (mut frames, mut atoms, mut refused) = (0usize, 0usize, 0usize);
    for shape in SHAPES {
        for &n in &sizes {
            for rep in 0..24 {
                // 0.3 nm to 30 um: from sub-box to extents beyond 2^24 units, where the
                // three components are stored separately.
                let extent = g.pick(&[0.3f32, 3.0, 10.0, 80.0, 900.0, 20_000.0, 30_000.0]);
                let precision =
                    g.pick(&[1000.0f32, 1000.0, 100.0, 10.0, 10_000.0, 1.0, 333.3, 0.5]);
                let x = coords::frame(&mut g, shape, n, extent);
                let magic = MAGICS[rep % 2];
                let label = (shape, n, rep, extent, precision, magic);
                if check_frame(&x, precision, magic, &label) {
                    frames += 1;
                    atoms += n;
                } else {
                    refused += 1;
                }
            }
        }
    }
    println!(
        "xdr3dfcoord: {frames} frames, {atoms} atoms byte-identical ({refused} refused as undefined upstream)"
    );
    assert!(frames > 2000 && atoms > 500_000, "{frames} frames, {atoms} atoms");
    assert!(refused * 5 < frames, "{refused} refused");
}

#[test]
fn special_frames_are_byte_identical() {
    let mut g = Gen::new(0xd0c0_0003);
    let mut checked = 0;
    // Precisions that are zero, negative, tiny or huge; coordinates with signed zeros.
    for precision in [0.0f32, -1000.0, -0.0, 1e-30, 1e-3, 123_456.0, 1e6] {
        for shape in [Shape::Water, Shape::Chain, Shape::Clump] {
            let x = coords::frame(&mut g, shape, 40, 2.0);
            checked +=
                usize::from(check_frame(&x, precision, XtcMagic::V1995, &(precision, shape)));
        }
    }
    // Values exactly on rounding boundaries (k + 0.5 units) and around zero.
    let mut x: Vec<RVec> = (0..60)
        .map(|i| {
            let k = (i as f32 - 30.0) * 0.0005;
            [k, -k, if i % 2 == 0 { 0.0 } else { -0.0 }]
        })
        .collect();
    checked += usize::from(check_frame(&x, 1000.0, XtcMagic::V1995, &"half units"));
    // Identical atoms: every extent is one, every difference zero.
    x.fill([1.234, -5.678, 9.0]);
    checked += usize::from(check_frame(&x, 1000.0, XtcMagic::V2023, &"identical"));
    // Two alternating far-apart points: no small runs at all.
    for (i, xi) in x.iter_mut().enumerate() {
        *xi = if i % 2 == 0 { [-900.0, -900.0, -900.0] } else { [900.0, 900.0, 900.0] };
    }
    checked += usize::from(check_frame(&x, 1000.0, XtcMagic::V1995, &"alternating"));
    // Runs of exactly 8, 9 and 10 close atoms (the run length saturates at 8).
    for run in [1usize, 2, 7, 8, 9, 10, 17] {
        let mut x = Vec::new();
        while x.len() < 120 {
            let base = g.point(-50.0, 50.0);
            for k in 0..run {
                x.push([base[0] + 0.001 * k as f32, base[1], base[2] - 0.002 * k as f32]);
            }
        }
        checked += usize::from(check_frame(&x, 1000.0, XtcMagic::V1995, &("run", run)));
    }
    // Extents of exactly 2^k units beyond 2^24, where each component gets its own bit
    // field: the field must be k + 1 bits wide, as upstream.
    for k in [25u32, 26, 29] {
        let top = ((1u64 << k) - 2) as f32;
        let mut x: Vec<RVec> = (0..30).map(|i| [i as f32, 5.0, (i % 3) as f32]).collect();
        x[4] = [-1.0, top, 0.0];
        x[5] = [top, -1.0, 3.0];
        x[6] = [top, top, top];
        x[7] = [-1.0, -1.0, -1.0];
        let before = checked;
        checked += usize::from(check_frame(&x, 1.0, XtcMagic::V1995, &("power of two", k)));
        assert_eq!(checked, before + 1, "2^{k} must be inside the oracle's defined range");
    }
    println!("xdr3dfcoord special frames: {checked}");
    assert!(checked >= 31, "{checked}");
}

/// Every coordinate block of the trajectory files shipped with GROMACS: both decoders
/// agree bitwise, and both encoders reproduce the block.
#[test]
fn upstream_trajectory_files_decode_identically() {
    let files = [
        "spc2-traj.xtc",
        "lysozyme.xtc",
        "msd_traj.xtc",
        "msd_traj_rounding_fail.xtc",
        "trpcage.xtc",
        "freevolume.xtc",
        "alanine_vsite_solvated.xtc",
    ];
    let (mut frames, mut atoms) = (0usize, 0usize);
    for name in files {
        let bytes = std::fs::read(gmx_testkit::refdata::path(&format!("fileio/{name}"))).unwrap();
        let mut r = XdrReader::new(&bytes);
        while !r.is_at_end() {
            let magic = XtcMagic::from_number(r.read_i32().unwrap()).unwrap();
            let natoms = r.read_i32().unwrap() as usize;
            r.seek(r.position() + 4 + 4 + 36).unwrap(); // step, time, box
            let start = r.position();
            let (ours, precision) = read_compressed_coords(&mut r, Some(natoms), magic).unwrap();
            let block = &bytes[start..r.position()];
            // SAFETY: the block comes from a file GROMACS wrote and ships.
            let theirs =
                unsafe { oracle::xdr3dfcoord_decode(block, natoms, magic.number()) }.unwrap();
            assert_eq!(theirs.consumed, block.len(), "{name}");
            assert_bits_eq(&flat(&ours), &flat(&theirs.x), &name);
            assert_bits_eq(&[precision], &[theirs.precision], &name);
            let p = if precision < 0.0 { 1000.0 } else { precision };
            let again = oracle::xdr3dfcoord_encode(&ours, p, magic.number()).unwrap();
            assert_eq!(again.as_slice(), block, "{name}");
            frames += 1;
            atoms += natoms;
        }
    }
    println!("upstream files: {frames} frames, {atoms} atoms decode identically");
    assert!(frames >= 20, "{frames}");
}

/// Integer-valued frames (precision 1) whose neighbour differences sit exactly on the
/// comparison thresholds of the encoder: table entries, their halves, and one either
/// side. Random floats almost never produce these ties.
#[test]
fn threshold_ties_are_byte_identical() {
    const TABLE: [i32; 31] = [
        8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80, 101, 128, 161, 203, 256, 322, 406, 512, 645,
        812, 1024, 1290, 1625, 2048, 2580, 3250, 4096, 5060, 6501, 8192,
    ];
    let mut g = Gen::new(0xd0c0_0004);
    let (mut checked, mut refused) = (0usize, 0usize);
    for trial in 0..6000 {
        let n = 10 + g.below(60) as usize;
        let lo = g.below(TABLE.len() as u64 - 9) as usize;
        let random = |g: &mut Gen, r: i64| [0, 1, 2].map(|_| g.int(-r, r) as i32);
        let mut p = random(&mut g, 5000);
        let mut x: Vec<RVec> = Vec::with_capacity(n);
        for _ in 0..n {
            x.push(p.map(|c| c as f32));
            for c in &mut p {
                // A table entry near the frame's own range, whole or halved, off by -1..=1.
                let m = TABLE[lo + g.below(9) as usize];
                let base = g.pick(&[m, m / 2, m / 2, 0, 1]);
                let delta = base + g.int(-1, 1) as i32;
                *c += if g.chance(0.5) { delta } else { -delta };
            }
            if g.chance(0.1) {
                p = random(&mut g, 9000);
            }
        }
        if check_frame(&x, 1.0, MAGICS[trial % 2], &("ties", trial)) {
            checked += 1;
        } else {
            refused += 1;
        }
    }
    println!("xdr3dfcoord threshold ties: {checked} frames ({refused} refused)");
    assert!(checked > 5500, "{checked}");
}
