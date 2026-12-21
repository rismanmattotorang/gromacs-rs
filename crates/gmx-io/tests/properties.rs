// SPDX-License-Identifier: LGPL-2.1-or-later
//! Property tests of the XTC coordinate codec. These need no oracle and also cover
//! the inputs on which GROMACS is undefined (see the module docs of `xdr3d`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::needless_range_loop)]

use gmx_core::{GmxError, RVec};
use gmx_io::xdr::{XdrReader, XdrWriter};
use gmx_io::xdr3d::{
    MAX_UNCOMPRESSED_ATOMS, XtcMagic, read_compressed_coords, write_compressed_coords,
};
use gmx_testkit::Gen;
use gmx_testkit::coords::{self, SHAPES, Shape};

const MAGICS: [XtcMagic; 2] = [XtcMagic::V1995, XtcMagic::V2023];

fn encode(x: &[RVec], precision: f32, magic: XtcMagic) -> Vec<u8> {
    let mut w = XdrWriter::new();
    write_compressed_coords(&mut w, x, precision, magic).unwrap();
    w.into_bytes()
}

fn decode(bytes: &[u8], n: usize, magic: XtcMagic) -> (Vec<RVec>, f32) {
    let mut r = XdrReader::new(bytes);
    let out = read_compressed_coords(&mut r, Some(n), magic).unwrap();
    assert!(r.is_at_end());
    out
}

/// What the codec stores for a coordinate: the nearest multiple of 1/precision.
fn expected(x: f32, precision: f32) -> f32 {
    let half = if x >= 0.0 { 0.5 } else { -0.5 };
    let units = ((f64::from(x * precision) + half) as f32) as i32;
    units as f32 * (1.0 / f64::from(precision)) as f32
}

#[test]
fn round_trip_returns_every_atom_rounded_and_in_order() {
    let mut g = Gen::new(0x10_0001);
    let mut atoms = 0usize;
    for shape in SHAPES {
        for n in [10usize, 11, 13, 48, 200, 1500] {
            for rep in 0..10 {
                // Includes extents and neighbour distances for which GROMACS is undefined.
                let extent = g.pick(&[0.5f32, 5.0, 300.0, 20_000.0, 1.0e6]);
                let precision = g.pick(&[1000.0f32, 100.0, 10.0, 1.0, 2000.0]);
                let x = coords::frame(&mut g, shape, n, extent);
                let magic = MAGICS[rep % 2];
                let bytes = encode(&x, precision, magic);
                assert_eq!(bytes.len() % 4, 0);
                let (y, p) = decode(&bytes, n, magic);
                assert_eq!(p.to_bits(), precision.to_bits());
                for (i, (a, b)) in x.iter().zip(&y).enumerate() {
                    for d in 0..3 {
                        assert_eq!(
                            b[d].to_bits(),
                            expected(a[d], precision).to_bits(),
                            "{shape:?} n {n} atom {i} dim {d}: {} -> {}",
                            a[d],
                            b[d]
                        );
                        // Half a unit, plus the float rounding of the product and quotient.
                        let tol = 0.5 / precision + 4.0 * f32::EPSILON * a[d].abs();
                        assert!((a[d] - b[d]).abs() <= tol * 1.001, "{} vs {}", a[d], b[d]);
                    }
                }
                atoms += n;
            }
        }
    }
    assert!(atoms > 100_000);
}

#[test]
fn recompression_is_a_fixed_point() {
    let mut g = Gen::new(0x10_0002);
    for shape in SHAPES {
        for rep in 0..40 {
            let n = 10 + g.below(400) as usize;
            let precision = g.pick(&[1000.0f32, 100.0, 500.0]);
            let extent = g.pick(&[1.0f32, 8.0, 60.0]);
            let x = coords::frame(&mut g, shape, n, extent);
            let magic = MAGICS[rep % 2];
            let first = encode(&x, precision, magic);
            let (y, _) = decode(&first, n, magic);
            let second = encode(&y, precision, magic);
            assert_eq!(first, second, "{shape:?} n {n} precision {precision}");
        }
    }
}

#[test]
fn small_frames_are_stored_verbatim() {
    let mut g = Gen::new(0x10_0003);
    for n in 0..=MAX_UNCOMPRESSED_ATOMS {
        let mut x: Vec<RVec> = (0..n).map(|_| g.point(-1e30, 1e30)).collect();
        if n > 1 {
            x[0] = [f32::NAN, f32::INFINITY, -0.0];
        }
        let bytes = encode(&x, 1000.0, XtcMagic::V1995);
        assert_eq!(bytes.len(), 4 + 12 * n);
        let (y, p) = decode(&bytes, n, XtcMagic::V1995);
        assert_eq!(p, -1.0);
        for (a, b) in x.iter().flatten().zip(y.iter().flatten()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

#[test]
fn the_two_formats_differ_only_in_the_length_field() {
    let mut g = Gen::new(0x10_0004);
    let x = coords::frame(&mut g, Shape::Water, 300, 4.0);
    let old = encode(&x, 1000.0, XtcMagic::V1995);
    let new = encode(&x, 1000.0, XtcMagic::V2023);
    // count, precision, 6 bounds, smallidx: 9 words; then the length.
    assert_eq!(old[..36], new[..36]);
    assert_eq!(new[36..40], [0, 0, 0, 0]);
    assert_eq!(old[36..], new[40..]);
    // Reading with the wrong format must fail or give something else, never panic.
    let _ = read_compressed_coords(&mut XdrReader::new(&old), Some(300), XtcMagic::V2023);
    let _ = read_compressed_coords(&mut XdrReader::new(&new), Some(300), XtcMagic::V1995);
}

#[test]
fn unrepresentable_coordinates_are_refused_and_nothing_is_written() {
    let mut g = Gen::new(0x10_0005);
    let base = coords::frame(&mut g, Shape::Gas, 20, 3.0);
    let bad: [(f32, f32); 6] = [
        (f32::NAN, 1000.0),
        (f32::INFINITY, 1000.0),
        (f32::NEG_INFINITY, 1000.0),
        (3.0e6, 1000.0),  // 3e9 units
        (-2.2e6, 1000.0), // below -2^31 units
        (1.0, f32::NAN),
    ];
    for (value, precision) in bad {
        for at in [0usize, 7, 19] {
            let mut x = base.clone();
            x[at][at % 3] = value;
            let mut w = XdrWriter::new();
            w.write_i32(42);
            let err = write_compressed_coords(&mut w, &x, precision, XtcMagic::V1995).unwrap_err();
            assert!(matches!(err, GmxError::Range(_)), "{err:?}");
            assert_eq!(w.as_bytes(), &[0, 0, 0, 42]);
        }
    }
    // An extent of 2^31 units or more cannot be stored even if both ends can.
    let mut x = base.clone();
    x[3][0] = -2.0e6;
    x[4][0] = 2.0e6;
    let mut w = XdrWriter::new();
    assert!(matches!(
        write_compressed_coords(&mut w, &x, 1000.0, XtcMagic::V1995),
        Err(GmxError::Range(_))
    ));
    assert!(w.is_empty());
    // Just inside the limit it works, with each component stored on its own.
    x[3][0] = -1.0e6;
    x[4][0] = 1.0e6;
    let bytes = encode(&x, 1000.0, XtcMagic::V1995);
    let (y, _) = decode(&bytes, x.len(), XtcMagic::V1995);
    assert_eq!(y[3][0], expected(-1.0e6, 1000.0));
    assert_eq!(y[4][0], expected(1.0e6, 1000.0));
    assert!((y[4][0] - 1.0e6).abs() < 0.1);
}

#[test]
fn far_apart_atoms_use_the_last_table_entry() {
    // Neighbour distances beyond every table entry: GROMACS indexes out of range here.
    let x: Vec<RVec> = (0..40)
        .map(|i| {
            let s = if i % 2 == 0 { -1.0 } else { 1.0 };
            [s * 900_000.0, s * 800_000.0 + i as f32, -s * 700_000.0]
        })
        .collect();
    let bytes = encode(&x, 1000.0, XtcMagic::V1995);
    assert_eq!(bytes[32..36], [0, 0, 0, 72]);
    let (y, _) = decode(&bytes, x.len(), XtcMagic::V1995);
    for (a, b) in x.iter().flatten().zip(y.iter().flatten()) {
        assert_eq!(expected(*a, 1000.0).to_bits(), b.to_bits());
    }
}

#[test]
fn wrong_atom_count_and_truncation_are_errors() {
    let mut g = Gen::new(0x10_0006);
    let x = coords::frame(&mut g, Shape::Water, 60, 3.0);
    let bytes = encode(&x, 1000.0, XtcMagic::V1995);
    let mut r = XdrReader::new(&bytes);
    // A caller with room for fewer atoms is refused; one with room for more gets 60.
    let err = read_compressed_coords(&mut r, Some(59), XtcMagic::V1995).unwrap_err();
    assert!(matches!(err, GmxError::InconsistentInput(_)));
    assert_eq!(r.position(), 0);
    for max in [None, Some(60), Some(61), Some(usize::MAX)] {
        r.seek(0).unwrap();
        assert_eq!(read_compressed_coords(&mut r, max, XtcMagic::V1995).unwrap().0.len(), 60);
    }

    for cut in 0..bytes.len() {
        let mut r = XdrReader::new(&bytes[..cut]);
        let err = read_compressed_coords(&mut r, Some(60), XtcMagic::V1995).unwrap_err();
        assert!(matches!(err, GmxError::FileIo(_)), "cut {cut}: {err:?}");
        assert_eq!(r.position(), 0);
    }
    let small = encode(&x[..5], 1000.0, XtcMagic::V1995);
    for cut in 0..small.len() {
        assert!(
            read_compressed_coords(&mut XdrReader::new(&small[..cut]), None, XtcMagic::V1995)
                .is_err()
        );
    }
}

/// Corrupted input must give an error or some coordinates; never a panic, a hang or a
/// large allocation. (GROMACS reads and writes out of bounds on such input.)
#[test]
fn corrupted_input_never_panics() {
    let mut g = Gen::new(0x10_0007);
    let (mut errors, mut decoded) = (0usize, 0usize);
    for shape in SHAPES {
        for magic in MAGICS {
            let n = 12 + g.below(120) as usize;
            let extent = g.pick(&[1.0f32, 30.0, 20_000.0]);
            let x = coords::frame(&mut g, shape, n, extent);
            let good = encode(&x, 1000.0, magic);
            for trial in 0..3000 {
                let mut bad = good.clone();
                match trial % 4 {
                    // One flipped bit anywhere.
                    0 => {
                        let at = g.below(bad.len() as u64) as usize;
                        bad[at] ^= 1 << g.below(8);
                    }
                    // A random byte in the header (count, bounds, index, length).
                    1 => {
                        let at = g.below(44.min(bad.len() as u64)) as usize;
                        bad[at] = g.u64() as u8;
                    }
                    // A random word in the header.
                    2 => {
                        let at = 4 * g.below(11) as usize;
                        let v = g.pick(&[0u32, 1, 72, 73, 74, u32::MAX, 0x7fff_ffff, 0x8000_0000]);
                        bad[at..at + 4].copy_from_slice(&v.to_be_bytes());
                    }
                    // Random noise in the compressed part.
                    _ => {
                        for _ in 0..1 + g.below(8) {
                            let at = 40 + g.below((bad.len() - 40) as u64) as usize;
                            bad[at] = g.u64() as u8;
                        }
                    }
                }
                let mut r = XdrReader::new(&bad);
                match read_compressed_coords(&mut r, None, magic) {
                    Ok((y, _)) => {
                        // Exactly the number of atoms the header states, however the
                        // run lengths were damaged.
                        let stated = i32::from_be_bytes([bad[0], bad[1], bad[2], bad[3]]);
                        assert_eq!(y.len() as i64, i64::from(stated));
                        assert!(y.len() <= 8 * bad.len());
                        decoded += 1;
                    }
                    Err(e) => {
                        assert!(
                            matches!(e, GmxError::InvalidInput(_) | GmxError::FileIo(_)),
                            "{e:?}"
                        );
                        assert_eq!(r.position(), 0);
                        errors += 1;
                    }
                }
            }
        }
    }
    assert!(errors > 1000 && decoded > 1000, "{errors} errors, {decoded} decoded");
}

#[test]
fn absurd_headers_do_not_allocate() {
    // 2^31 - 1 atoms claimed, eight bytes of data.
    for magic in MAGICS {
        let mut w = XdrWriter::new();
        w.write_i32(i32::MAX);
        w.write_f32(1000.0);
        for v in [0, 0, 0, 100, 100, 100, 9] {
            w.write_i32(v);
        }
        match magic {
            XtcMagic::V1995 => w.write_i32(8),
            XtcMagic::V2023 => w.write_i64(8),
        }
        w.write_opaque(&[0xff; 8]);
        let r = read_compressed_coords(&mut XdrReader::new(w.as_bytes()), None, magic);
        assert!(r.is_err(), "{magic:?}");
    }
    // A negative atom count and a negative or enormous length.
    let mut w = XdrWriter::new();
    w.write_i32(-5);
    assert!(matches!(
        read_compressed_coords(&mut XdrReader::new(w.as_bytes()), None, XtcMagic::V1995),
        Err(GmxError::InvalidInput(_))
    ));
    for len in [-1i64, i64::MAX, i64::MIN] {
        let mut w = XdrWriter::new();
        w.write_i32(20);
        w.write_f32(1000.0);
        for v in [0, 0, 0, 100, 100, 100, 9] {
            w.write_i32(v);
        }
        w.write_i64(len);
        assert!(
            read_compressed_coords(&mut XdrReader::new(w.as_bytes()), None, XtcMagic::V2023)
                .is_err()
        );
    }
}
