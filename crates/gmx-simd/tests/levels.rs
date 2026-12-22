// SPDX-License-Identifier: LGPL-2.1-or-later
//! Every level gives the results of the plain loops, bit for bit.
#![allow(clippy::unwrap_used, clippy::float_cmp)]

use gmx_core::RVec;
use gmx_simd::Level;
use gmx_simd::kernels::{add, scaled_sum};
use gmx_testkit::Gen;
use gmx_testkit::cmp::{assert_bits_eq, flat};

/// Of all sizes, with zeros of both signs and with numbers that are not finite.
fn numbers(g: &mut Gen, n: usize) -> Vec<RVec> {
    let mut one = || match g.below(20) {
        0 => 0.0,
        1 => -0.0,
        2 => f32::INFINITY,
        3 => f32::MIN_POSITIVE * g.f32(-1.0, 1.0),
        4 => f32::MAX * g.f32(-1.0, 1.0),
        _ => g.f32(-1.0, 1.0) * 10f32.powi(g.int(-20, 20) as i32),
    };
    (0..n).map(|_| [one(), one(), one()]).collect()
}

/// All that is not a number is the same.
fn same(ours: &[RVec], want: &[RVec], what: &dyn std::fmt::Debug) {
    let plain = |x: &[RVec]| -> Vec<f32> {
        flat(x).iter().map(|v| if v.is_nan() { f32::NAN } else { *v }).collect()
    };
    assert_bits_eq(&plain(ours), &plain(want), what);
}

#[test]
fn kernels_are_the_same_at_every_level() {
    let mut g = Gen::new(0x51_3d);
    for n in (0..70).chain([1000, 1001, 1002, 1003]) {
        for level in Level::all() {
            // Vectors that start at any place in memory.
            let skip = g.below(4) as usize;
            let (a, b) = (numbers(&mut g, n + skip), numbers(&mut g, n));
            let (a, scale) = (&a[skip..], g.f32(-3.0, 3.0));

            let mut sum = a.to_vec();
            add(level, &mut sum, &b).unwrap();
            let plain = |f: &dyn Fn(f32, f32) -> f32| -> Vec<RVec> {
                a.iter().zip(&b).map(|(a, b)| [0, 1, 2].map(|d| f(a[d], b[d]))).collect()
            };
            same(&sum, &plain(&|a, b| a + b), &(level, n));

            let mut out = vec![[0.0; 3]; n + skip];
            scaled_sum(level, &mut out[skip..], a, scale, &b).unwrap();
            same(&out[skip..], &plain(&|a, b| a + scale * b), &(level, n));
            assert_eq!(out[..skip], [[0.0; 3]; 4][..skip]);
        }
    }
}

#[test]
fn levels() {
    assert_eq!(Level::SCALAR.width(), 1);
    assert_eq!(Level::FOUR.width(), 4);
    assert_ne!(Level::FOUR, Level::SCALAR);
    assert_eq!(Level::default(), Level::native());
    assert_ne!(Level::native(), Level::SCALAR);
    let width = Level::native().width();
    println!("vectors of {width}");
    assert!(width.is_power_of_two());
    // AVX2 with FMA, or NEON.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        assert!(width >= 8);
    }
    #[cfg(target_arch = "aarch64")]
    assert!(width >= 4);
}

#[test]
fn arrays_must_fit() {
    let (mut a, b) = ([[0.0; 3]; 2], [[1.0; 3]; 3]);
    assert!(add(Level::SCALAR, &mut a, &b).is_err());
    assert!(scaled_sum(Level::SCALAR, &mut a, &b, 1.0, &b).is_err());
    assert!(scaled_sum(Level::SCALAR, &mut a, &b[..2], 1.0, &b).is_err());
    assert_eq!(a, [[0.0; 3]; 2]);
}
