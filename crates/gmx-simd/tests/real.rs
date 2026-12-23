// SPDX-License-Identifier: LGPL-2.1-or-later
//! Vectors give the bits of the same code for single numbers.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_simd::real::{MAX_WIDTH, Real, Vector};
use gmx_simd::{Level, Simd, WithSimd};
use gmx_testkit::Gen;

fn formula<T: Real>(a: T, b: T) -> [T; 5] {
    let c = a.splat(1.5);
    [
        a * b + c,
        -(a - b) / (b * b + c),
        (a * a + b * b).sqrt() - a,
        a.at_least(b),
        (a / b).at_least(-c),
    ]
}

struct Compare<'a>(&'a [f32], &'a [f32]);

impl WithSimd for Compare<'_> {
    type Output = usize;

    fn with_simd<S: Simd>(self, s: S) -> usize {
        let width = Vector::<S>::WIDTH.min(MAX_WIDTH);
        for (a, b) in self.0.chunks_exact(width).zip(self.1.chunks_exact(width)) {
            let (va, vb) = (Vector::from_fn(s, |i| a[i]), Vector::from_fn(s, |i| b[i]));
            let got = formula(va, vb).map(Vector::to_array);
            for l in 0..width {
                for (got, want) in got.iter().zip(formula(a[l], b[l])) {
                    let same =
                        got[l].to_bits() == want.to_bits() || got[l].is_nan() && want.is_nan();
                    assert!(same, "{} {}: {} {want}", a[l], b[l], got[l]);
                }
            }
            let less = a.iter().zip(b).all(|(a, b)| a < b);
            assert_eq!(va.all_less_than(vb), less);
        }
        width
    }
}

#[test]
fn vectors_are_like_numbers() {
    let mut g = Gen::new(0x5201);
    let special = [0.0, -0.0, f32::NAN, f32::INFINITY, f32::MIN_POSITIVE, 1.0];
    let mut some = || -> Vec<f32> {
        let one = |g: &mut Gen| if g.below(8) == 0 { g.pick(&special) } else { g.f32(-3.0, 3.0) };
        (0..4800).map(|_| one(&mut g)).collect()
    };
    let (a, b) = (some(), some());
    let above: Vec<f32> = a.iter().map(|a| a + 1.0).collect();
    for level in Level::all() {
        assert_eq!(level.run(Compare(&a, &b)), level.width());
        level.run(Compare(&a, &above));
    }
}

struct Exp<'a>(&'a [f32]);

impl WithSimd for Exp<'_> {
    type Output = Vec<f32>;

    fn with_simd<S: Simd>(self, s: S) -> Vec<f32> {
        let width = Vector::<S>::WIDTH.min(MAX_WIDTH);
        let mut out = Vec::new();
        for x in self.0.chunks(width) {
            let v = Vector::from_fn(s, |i| x.get(i).copied().unwrap_or_default());
            out.extend_from_slice(&v.exp().to_array()[..x.len()]);
        }
        out
    }
}

/// Within one unit in the last place, and the same bits at all levels.
#[test]
fn exponential_function() {
    let x: Vec<f32> = (0..=350_000).map(|i| -87.0 + i as f32 * 0.0005).collect();
    let want = Level::SCALAR.run(Exp(&x));
    for (x, y) in x.iter().zip(&want) {
        let exact = f64::from(*x).exp();
        let error = (f64::from(*y) - exact).abs() / (exact * f64::from(f32::EPSILON));
        assert!(error < 1.0, "exp({x}) = {y}, not {exact}");
    }
    for level in Level::all() {
        let got = level.run(Exp(&x));
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{level:?}");
    }
    let small = Level::widest().run(Exp(&[-88.0, -1e9, f32::NEG_INFINITY]));
    assert!(small.iter().all(|y| (0.0..2e-38).contains(y)), "{small:?}");
}
