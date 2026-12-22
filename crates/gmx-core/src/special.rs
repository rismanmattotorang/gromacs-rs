// SPDX-License-Identifier: LGPL-2.1-or-later
//
// The approximation and its coefficients are those of FreeBSD's msun, s_erf.c:
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================

//! Error function and complementary error function.
//!
//! GROMACS takes them from the C library; stable Rust has neither. The C libraries in use
//! differ from each other in the last bit, so everything derived from these functions
//! (the Ewald coefficient, its potential shift and the correction tables) is compared with
//! the reference to a few units in the last place and not bit for bit.

/// `erf(1)` rounded to single precision.
const ERX: f64 = 0.8450629115104675;
/// `8 (2 / sqrt(pi) - 1)`.
const EFX8: f64 = 1.0270333367641007;
/// erf on [0, 0.84375], numerator.
const PP: [f64; 5] = [
    0.12837916709551256,
    -0.3250421072470015,
    -0.02848174957559851,
    -0.005770270296489442,
    -2.3763016656650163e-05,
];
/// erf on [0, 0.84375], denominator.
const QQ: [f64; 6] = [
    1.0,
    0.39791722395915535,
    0.0650222499887673,
    0.005081306281875766,
    0.00013249473800432164,
    -3.960228278775368e-06,
];
/// erf on [0.84375, 1.25], numerator.
const PA: [f64; 7] = [
    -0.0023621185607526594,
    0.41485611868374833,
    -0.3722078760357013,
    0.31834661990116175,
    -0.11089469428239668,
    0.035478304325618236,
    -0.002166375594868791,
];
/// erf on [0.84375, 1.25], denominator.
const QA: [f64; 7] = [
    1.0,
    0.10642088040084423,
    0.540397917702171,
    0.07182865441419627,
    0.12617121980876164,
    0.01363708391202905,
    0.011984499846799107,
];
/// erfc on [1.25, 1/0.35], numerator.
const RA: [f64; 8] = [
    -0.009864944034847148,
    -0.6938585727071818,
    -10.558626225323291,
    -62.375332450326006,
    -162.39666946257347,
    -184.60509290671104,
    -81.2874355063066,
    -9.814329344169145,
];
/// erfc on [1.25, 1/0.35], denominator.
const SA: [f64; 9] = [
    1.0,
    19.651271667439257,
    137.65775414351904,
    434.56587747522923,
    645.3872717332679,
    429.00814002756783,
    108.63500554177944,
    6.570249770319282,
    -0.0604244152148581,
];
/// erfc on [1/0.35, 28], numerator.
const RB: [f64; 7] = [
    -0.0098649429247001,
    -0.799283237680523,
    -17.757954917754752,
    -160.63638485582192,
    -637.5664433683896,
    -1025.0951316110772,
    -483.5191916086514,
];
/// erfc on [1/0.35, 28], denominator.
const SB: [f64; 8] = [
    1.0,
    30.33806074348246,
    325.7925129965739,
    1536.729586084437,
    3199.8582195085955,
    2553.0504064331644,
    474.52854120695537,
    -22.44095244658582,
];

/// Horner's scheme, lowest order first.
fn poly(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |sum, &c| c + x * sum)
}

/// `erfc(|x|)` for `0.84375 <= |x| < 28`.
fn erfc_tail(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.25 {
        let s = x - 1.0;
        return 1.0 - ERX - poly(&PA, s) / poly(&QA, s);
    }
    let s = 1.0 / (x * x);
    // The boundary is where the high word of x is that of 1 / 0.35.
    let ratio = if x.to_bits() >> 32 < 0x4006_db6d {
        poly(&RA, s) / poly(&SA, s)
    } else {
        poly(&RB, s) / poly(&SB, s)
    };
    // exp(-x^2) with x^2 split so that the first part is exact.
    let z = f64::from_bits(x.to_bits() & 0xffff_ffff_0000_0000);
    (-z * z - 0.5625).exp() * ((z - x) * (z + x) + ratio).exp() / x
}

/// The error function, `2 / sqrt(pi)` times the integral of `exp(-t^2)` from 0 to `x`.
#[must_use]
pub fn erf(x: f64) -> f64 {
    let a = x.abs();
    if a.is_nan() {
        x
    } else if a < 0.843_75 {
        if a < 2.0_f64.powi(-28) {
            // Avoids underflow.
            0.125 * (8.0 * x + EFX8 * x)
        } else {
            let z = x * x;
            x + x * (poly(&PP, z) / poly(&QQ, z))
        }
    } else if a < 6.0 {
        (1.0 - erfc_tail(x)).copysign(x)
    } else {
        1.0_f64.copysign(x)
    }
}

/// The complementary error function `1 - erf(x)`, accurate also where `erf(x)` is close
/// to 1.
#[must_use]
pub fn erfc(x: f64) -> f64 {
    let a = x.abs();
    if a.is_nan() {
        x
    } else if a < 0.843_75 {
        if a < 2.0_f64.powi(-56) {
            return 1.0 - x;
        }
        let z = x * x;
        let y = poly(&PP, z) / poly(&QQ, z);
        if x < 0.25 { 1.0 - (x + x * y) } else { 0.5 - (x - 0.5 + x * y) }
    } else if a < 28.0 {
        if x < 0.0 { 2.0 - erfc_tail(x) } else { erfc_tail(x) }
    } else if x < 0.0 {
        2.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        // Abramowitz and Stegun, table 7.1, and exact limits.
        for (x, want) in [
            (0.0, 0.0),
            (0.1, 0.112_462_916_018_284_9),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (1.5, 0.966_105_146_475_310_7),
            (2.0, 0.995_322_265_018_952_7),
            (3.0, 0.999_977_909_503_001_4),
        ] {
            assert!((erf(x) - want).abs() < 3e-16, "erf({x}) = {}", erf(x));
            assert_eq!(erf(-x), -erf(x));
            assert!((erfc(x) - (1.0 - want)).abs() < 3e-16, "erfc({x}) = {}", erfc(x));
            assert!((erfc(-x) - (1.0 + want)).abs() < 5e-16);
        }
        assert!((erfc(5.0) / 1.537_459_794_428_034_8e-12 - 1.0).abs() < 1e-15);
        assert_eq!((erf(7.0), erf(f64::NEG_INFINITY)), (1.0, -1.0));
        assert_eq!((erfc(30.0), erfc(f64::NEG_INFINITY)), (0.0, 2.0));
        assert!(erf(f64::NAN).is_nan() && erfc(f64::NAN).is_nan());
    }

    #[test]
    fn erfc_equals_exact_values() {
        // From 700-digit arithmetic, rounded; at least one point in every branch.
        for (x, want) in [
            (0.01, 0.988_716_584_444_150_3),
            (0.125, 0.859_683_795_198_666_2),
            (0.2, 0.777_297_410_789_521_5),
            (0.3, 0.671_373_240_540_872_6),
            (0.5, 0.479_500_122_186_953_5),
            (0.8, 0.257_899_035_292_339_5),
            (0.9, 0.203_091_787_577_167_86),
            (1.1, 0.119_794_930_425_918_27),
            (1.3, 0.065_992_055_059_347_55),
            (2.0, 0.004_677_734_981_047_266),
            (2.8, 7.501_319_466_545_911e-05),
            (2.9, 4.109_787_809_945_886e-05),
            (2.95, 3.020_304_206_413_823e-05),
            (3.5, 7.430_983_723_414_128e-07),
            (6.5, 3.842_148_327_120_647_5e-20),
            (12.0, 1.356_261_169_205_904_2e-64),
            (20.0, 5.395_865_611_607_901e-176),
            (26.0, 5.663_192_408_856_143e-296),
        ] {
            // One unit of the last place is about 1.1e-16 to 2.2e-16 of the value.
            assert!((erfc(x) - want).abs() <= 2.3e-16 * want, "erfc({x}) = {:?}", erfc(x));
        }
        assert!(erfc(27.2) > 0.0 && erfc(28.0) == 0.0);
    }

    #[test]
    fn continuous_where_the_approximation_changes() {
        for x in [2.0_f64.powi(-28), 0.25, 0.843_75, 1.25, 1.0 / 0.35, 6.0] {
            let (lo, hi) = (x * (1.0 - 1e-15), x * (1.0 + 1e-15));
            assert!((erf(hi) - erf(lo)).abs() <= 4e-15 * x.max(1.0), "erf near {x}");
            assert!((erfc(hi) / erfc(lo) - 1.0).abs() < 2e-13, "erfc near {x}");
        }
    }
}
