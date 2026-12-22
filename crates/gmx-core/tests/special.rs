// SPDX-License-Identifier: LGPL-2.1-or-later
//! `erf` and `erfc` against exact values, on every platform.
#![allow(clippy::unwrap_used)]

use gmx_core::special::{erf, erfc};

/// The bounds are the largest differences seen: over 10^6 points `erfc` was at most 2.6 ulp
/// from the exact value (F-33).
#[test]
fn error_functions_are_close_to_the_exact_values() {
    let number = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
    let (mut n, mut worst) = (0, [0; 2]);
    for line in include_str!("data/erf_exact.txt").lines().filter(|l| !l.starts_with('#')) {
        let v: Vec<f64> = line.split(' ').map(number).collect();
        for (k, ours) in [erf(v[0]), erfc(v[0])].into_iter().enumerate() {
            let ulps = ours.to_bits().abs_diff(v[k + 1].to_bits());
            assert!(ulps <= [1, 3][k], "function {k} at {}: {ulps} ulp off", v[0]);
            worst[k] = worst[k].max(ulps);
        }
        n += 1;
    }
    assert_eq!(n, 500);
    println!("{n} points: erf within {} ulp, erfc within {} ulp", worst[0], worst[1]);
}
