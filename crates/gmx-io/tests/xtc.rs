// SPDX-License-Identifier: LGPL-2.1-or-later
//! Property and reference tests of XTC frames (`gmx_io::xtc`); no oracle needed.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::GmxError;
use gmx_io::xdr::{XdrReader, XdrWriter};
use gmx_io::xdr3d::XtcMagic;
use gmx_io::xtc::{self, XtcFrame};
use gmx_testkit::coords::{self, Shape};
use gmx_testkit::{Gen, boxes, refdata};

fn sample(g: &mut Gen, natoms: usize, nframes: usize) -> Vec<XtcFrame> {
    (0..nframes)
        .map(|f| XtcFrame {
            magic: if f % 2 == 0 { XtcMagic::V1995 } else { XtcMagic::V2023 },
            step: f as i32 * 500,
            time: f as f32 * 1.5,
            box_: boxes::rectangular(3.0, 3.5, 4.0),
            x: coords::frame(g, Shape::Water, natoms, 3.0),
            precision: 1000.0,
        })
        .collect()
}

fn bytes_of(frames: &[XtcFrame]) -> Vec<u8> {
    let mut w = XdrWriter::new();
    for f in frames {
        xtc::write_frame_as(&mut w, f.magic, i64::from(f.step), f.time, &f.box_, &f.x, f.precision)
            .unwrap();
    }
    w.into_bytes()
}

#[test]
fn upstream_files_round_trip_through_the_frame_api() {
    for name in ["spc2-traj.xtc", "lysozyme.xtc", "trpcage.xtc", "freevolume.xtc", "msd_traj.xtc"] {
        let bytes = std::fs::read(refdata::path(&format!("fileio/{name}"))).unwrap();
        let frames = xtc::read_frames(&bytes).unwrap();
        // An uncompressed frame reports precision -1; writing ignores it.
        assert_eq!(bytes_of(&frames), bytes, "{name}");
        let index = xtc::index_frames(&bytes).unwrap();
        assert_eq!(index.len(), frames.len());
        let mut r = XdrReader::new(&bytes);
        for (info, frame) in index.iter().zip(&frames) {
            r.seek(info.offset).unwrap();
            assert_eq!(xtc::read_frame(&mut r, None).unwrap().as_ref(), Some(frame));
            assert_eq!(r.position(), info.offset + info.len);
        }
    }
}

#[test]
fn steps_wrap_to_32_bits_and_time_seek_finds_the_first_frame() {
    let mut g = Gen::new(0x7c_1001);
    let mut w = XdrWriter::new();
    let x = coords::frame(&mut g, Shape::Gas, 12, 2.0);
    let b = boxes::rectangular(2.0, 2.0, 2.0);
    for (step, time) in [(0i64, 0.0f32), (4_294_967_297, 2.0), (-1, 4.0), (7, 4.0), (8, 9.0)] {
        xtc::write_frame(&mut w, step, time, &b, &x, 1000.0).unwrap();
    }
    let index = xtc::index_frames(w.as_bytes()).unwrap();
    assert_eq!(index.iter().map(|i| i.step).collect::<Vec<_>>(), [0, 1, -1, 7, 8]);
    assert!(index.iter().all(|i| i.magic == XtcMagic::V1995 && i.natoms == 12));
    assert_eq!(xtc::first_frame_at_or_after(&index, -5.0), Some(0));
    assert_eq!(xtc::first_frame_at_or_after(&index, 2.0), Some(1));
    assert_eq!(xtc::first_frame_at_or_after(&index, 2.5), Some(2));
    assert_eq!(xtc::first_frame_at_or_after(&index, 4.0), Some(2));
    assert_eq!(xtc::first_frame_at_or_after(&index, 9.5), None);
}

#[test]
fn damaged_files_are_errors_at_the_right_frame() {
    let mut g = Gen::new(0x7c_1002);
    for natoms in [4usize, 40] {
        let bytes = bytes_of(&sample(&mut g, natoms, 4));
        // What the file holds: rounded coordinates, precision -1 if uncompressed.
        let frames = xtc::read_frames(&bytes).unwrap();
        let index = xtc::index_frames(&bytes).unwrap();

        // Every truncation: the frames before the cut are intact, then an error.
        for cut in (1..bytes.len()).step_by(3) {
            let whole = index.iter().take_while(|i| i.offset + i.len <= cut).count();
            let mut r = XdrReader::new(&bytes[..cut]);
            for frame in frames.iter().take(whole) {
                assert_eq!(xtc::read_frame(&mut r, Some(natoms)).unwrap().as_ref(), Some(frame));
            }
            if r.is_at_end() {
                assert_eq!(xtc::read_frame(&mut r, Some(natoms)).unwrap(), None);
            } else {
                let at = r.position();
                assert!(xtc::read_frame(&mut r, Some(natoms)).is_err(), "cut {cut}");
                assert_eq!(r.position(), at);
                assert!(xtc::skip_frame(&mut r).is_err(), "cut {cut}");
                assert_eq!(r.position(), at);
                assert!(xtc::read_frames(&bytes[..cut]).is_err());
                assert!(xtc::index_frames(&bytes[..cut]).is_err());
            }
        }

        // A wrong magic number in the third frame.
        let mut bad = bytes.clone();
        bad[index[2].offset + 3] ^= 0x40;
        let mut r = XdrReader::new(&bad);
        assert!(xtc::read_frame(&mut r, None).unwrap().is_some());
        assert!(xtc::read_frame(&mut r, None).unwrap().is_some());
        let err = xtc::read_frame(&mut r, None).unwrap_err();
        assert!(matches!(&err, GmxError::InvalidInput(m) if m.contains("Magic Number")), "{err:?}");
        assert!(xtc::index_frames(&bad).is_err());

        // A frame of another size where the first size is expected.
        let mut mixed = bytes.clone();
        mixed.extend_from_slice(&bytes_of(&sample(&mut g, natoms + 1, 1)));
        assert!(matches!(xtc::read_frames(&mixed), Err(GmxError::InconsistentInput(_))));
        assert_eq!(xtc::index_frames(&mixed).unwrap().len(), 5);
        // Fewer atoms than the first frame is accepted, as upstream.
        let mut fewer = bytes.clone();
        fewer.extend_from_slice(&bytes_of(&sample(&mut g, natoms - 1, 1)));
        let read = xtc::read_frames(&fewer).unwrap();
        assert_eq!(read.len(), 5);
        assert_eq!(read[4].x.len(), natoms - 1);

        // Header and coordinate block disagree on the atom count.
        let mut bad = bytes.clone();
        bad[index[1].offset + 7] ^= 1;
        assert!(xtc::index_frames(&bad).is_err());
        assert!(xtc::read_frames(&bad).is_err());
    }
}

#[test]
fn random_damage_never_panics() {
    let mut g = Gen::new(0x7c_1003);
    let good = bytes_of(&sample(&mut g, 33, 3));
    for _ in 0..20_000 {
        let mut bad = good.clone();
        for _ in 0..1 + g.below(3) {
            let at = g.below(bad.len() as u64) as usize;
            bad[at] = g.u64() as u8;
        }
        let _ = xtc::read_frames(&bad);
        let _ = xtc::index_frames(&bad);
    }
}

#[test]
fn files_round_trip_and_missing_files_are_errors() {
    let mut g = Gen::new(0x7c_1004);
    let frames = sample(&mut g, 25, 3);
    let dir = std::env::temp_dir().join(format!("gmx-rs-io-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("a.xtc");
    xtc::write_file(&path, &frames).unwrap();
    let back = xtc::read_file(&path).unwrap();
    assert_eq!(back.len(), 3);
    assert_eq!(bytes_of(&back), bytes_of(&frames));
    assert!(matches!(xtc::read_file(&dir.join("missing.xtc")), Err(GmxError::FileIo(_))));
    assert!(matches!(
        xtc::write_file(&dir.join("no/such/dir.xtc"), &frames),
        Err(GmxError::FileIo(_))
    ));
    // A frame that cannot be encoded: no file appears.
    let mut bad = frames.clone();
    bad[2].x[0][0] = f32::NAN;
    let other = dir.join("b.xtc");
    assert!(xtc::write_file(&other, &bad).is_err());
    assert!(!other.exists());
    let _ = std::fs::remove_dir_all(&dir);
}
