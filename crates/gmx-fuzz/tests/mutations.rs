// SPDX-License-Identifier: LGPL-2.1-or-later
//! Every reader takes its seeds, the inputs that once broke it, and a fixed set of changed
//! files without a panic and in little time.
#![allow(clippy::unwrap_used, clippy::panic)]

use std::panic::catch_unwind;
use std::time::{Duration, Instant};

use gmx_fuzz::{TARGETS, Target};
use gmx_testkit::Gen;

/// Changed files for each target. `cargo xtask fuzz` is the thorough check.
const CASES: usize = 1500;
/// Larger seeds take too long here.
const MAX_SEED: usize = 40_000;

/// Numbers that are likely to be a length, a count or a version that breaks something.
fn number(g: &mut Gen) -> i32 {
    g.pick(&[-1, 0, 1, 2, 127, 255, 256, 65_536, i32::MAX, i32::MIN, 0x7fff_fff0, 1 << 24])
}

fn change(g: &mut Gen, data: &mut Vec<u8>, other: &[u8]) {
    let at = |g: &mut Gen, n: usize| g.below(n as u64 + 1) as usize;
    let n = data.len();
    match g.below(9) {
        0 if n > 0 => data[g.below(n as u64) as usize] ^= 1 << g.below(8),
        1 if n > 0 => data[g.below(n as u64) as usize] = g.below(256) as u8,
        // A whole number of XDR, mostly near the start, where the headers are.
        2 | 3 if n >= 8 => {
            let end = if g.chance(0.7) { (n / 4).min(400) } else { n / 4 };
            let i = 4 * g.below(end as u64) as usize;
            data[i..i + 4].copy_from_slice(&number(g).to_be_bytes());
        }
        4 => data.truncate(at(g, n)),
        5 => {
            let (a, b) = (at(g, n), at(g, n));
            data.drain(a.min(b)..a.max(b).min(a.min(b) + 64));
        }
        6 => {
            let (a, b) = (at(g, other.len()), at(g, other.len()));
            let part = &other[a.min(b)..a.max(b).min(a.min(b) + 200)];
            let i = at(g, n);
            data.splice(i..i, part.iter().copied());
        }
        // Text: a word becomes a number, or the end of a line.
        7 => {
            let i = at(g, n);
            let end = data[i..].iter().position(u8::is_ascii_whitespace).map_or(n, |e| i + e);
            data.splice(i..end, number(g).to_string().into_bytes());
        }
        _ => {
            let i = at(g, n);
            data.splice(
                i..i,
                g.pick(&[&b"\n"[..], b" ", b"[ ", b"\"", b"\\\n", b"nan", b"1e99"]).iter().copied(),
            );
        }
    }
}

fn check(target: Target, data: &[u8], what: &str) {
    let start = Instant::now();
    let passed = catch_unwind(|| (target.run)(data)).is_ok();
    let slow = start.elapsed() > Duration::from_secs(20);
    if !passed || slow {
        let path = std::env::temp_dir().join(format!("gmx-fuzz-failed.{}", target.name));
        std::fs::write(&path, data).unwrap();
        let how = if passed { "took too long" } else { "panicked" };
        panic!("{} {how} with {what}, saved as {}", target.name, path.display());
    }
}

#[test]
fn changed_files_are_read_or_refused() {
    std::thread::scope(|s| {
        for (n, target) in TARGETS.into_iter().enumerate() {
            s.spawn(move || {
                let paths = target.seeds();
                assert!(!paths.is_empty(), "no seeds for {}", target.name);
                let mut seeds = Vec::new();
                for path in paths {
                    let data = std::fs::read(&path).unwrap();
                    check(target, &data, &path.display().to_string());
                    if data.len() <= MAX_SEED {
                        seeds.push(data);
                    }
                }
                let mut g = Gen::new(0xf022 + n as u64);
                for case in 0..CASES {
                    let mut data = seeds[g.below(seeds.len() as u64) as usize].clone();
                    let other = &seeds[g.below(seeds.len() as u64) as usize];
                    for _ in 0..=g.below(4) {
                        change(&mut g, &mut data, other);
                    }
                    check(target, &data, &format!("case {case}"));
                }
            });
        }
    });
}
