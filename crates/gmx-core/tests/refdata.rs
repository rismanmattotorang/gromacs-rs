// SPDX-License-Identifier: LGPL-2.1-or-later
//! Reference-data tests: the XML reference data of the GROMACS test suite, copied to
//! `tests/refdata/`, checked without the oracle being present.
//!
//! Integer data are compared bitwise (T0). Upstream stores reals with 17 significant
//! digits from a double-precision build and compares them with a tolerance; the same is
//! done here, with the tolerance stated at each comparison.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::needless_range_loop)]

use gmx_core::pbc;
use gmx_core::random::{
    ExponentialDistribution, GammaDistribution, NormalDistribution, RandomDomain,
    TabulatedNormalDistribution, ThreeFry2x64, ThreeFry2x64General, UniformIntDistribution,
    UniformRealDistribution, generate_canonical,
};
use gmx_testkit::cmp::{rel_close, ulp_distance};
use gmx_testkit::refdata;

/// The three inputs of upstream `ThreeFryKnownAnswersTest`: (file tag, counter, key).
const KNOWN_ANSWER_INPUTS: [(&str, [u64; 2], [u64; 2]); 3] = [
    ("AllZero_0_0_0_0", [0, 0], [0, 0]),
    ("AllOne_184_184_184_184", [u64::MAX, u64::MAX], [u64::MAX, u64::MAX]),
    (
        "Pi_261_137_118_589",
        [0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344],
        [0xa409_3822_299f_31d0, 0x082e_fa98_ec4e_6c89],
    ),
];

fn known_answer<const R: u32>(variant: &str) {
    for (tag, ctr, key) in KNOWN_ANSWER_INPUTS {
        let file = format!("random/AllHardware_ThreeFryKnownAnswersTest_{variant}_{tag}.xml");
        let expected = refdata::u64s(&file).unwrap();
        assert_eq!(expected.len(), 2, "{file}");
        let mut rng = ThreeFry2x64General::<R, 0>::from_key(key[0], key[1]);
        rng.restart(ctr[0], ctr[1]).unwrap();
        let got = [rng.next_u64().unwrap(), rng.next_u64().unwrap()];
        assert_eq!(got.as_slice(), expected.as_slice(), "{file}");
    }
}

#[test]
fn threefry_known_answers_20_rounds() {
    known_answer::<20>("Default");
}

#[test]
fn threefry_known_answers_13_rounds() {
    known_answer::<13>("Fast");
}

#[test]
fn threefry_known_answers_40_rounds() {
    known_answer::<40>("Using40Rounds");
}

#[test]
fn threefry_internal_counter_sequence() {
    // Upstream ThreeFry2x64Test.InternalCounterSequence: 66 internal counter bits, so
    // the counter carries from word 1 into word 0 after four blocks.
    let expected = refdata::u64s("random/ThreeFry2x64Test_InternalCounterSequence.xml").unwrap();
    assert_eq!(expected.len(), 16);
    let mut rng = ThreeFry2x64::<66>::new(123456, RandomDomain::Other);
    let got: Vec<u64> = (0..16).map(|_| rng.next_u64().unwrap()).collect();
    assert_eq!(got, expected);
    // The same test draws 16 values with 64 and 128 counter bits and expects no error.
    let mut b = ThreeFry2x64::<64>::new(123456, RandomDomain::Other);
    let mut c = ThreeFry2x64::<128>::new(123456, RandomDomain::Other);
    for _ in 0..16 {
        b.next_u64().unwrap();
        c.next_u64().unwrap();
    }
}

#[test]
fn uniform_int_distribution_output() {
    let expected = refdata::ints("random/UniformIntDistributionTest_Output.xml").unwrap();
    assert_eq!(expected.len(), 10);
    let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
    let mut dist = UniformIntDistribution::<i32>::new(1, 1000).unwrap();
    let got: Vec<i64> = (0..10).map(|_| i64::from(dist.sample(&mut rng).unwrap())).collect();
    assert_eq!(got, expected);
}

#[test]
fn generate_canonical_output() {
    let expected =
        refdata::reals("random/UniformRealDistributionTest_GenerateCanonical.xml").unwrap();
    assert_eq!(expected.len(), 10);
    // Double precision: the reference was written by a double build; exact.
    let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
    for e in &expected {
        let got: f64 = generate_canonical(&mut rng, 53).unwrap();
        assert_eq!(ulp_distance(got, *e), 0, "{got} vs {e}");
    }
    // Single precision: the same 64 bits rounded to 24, so within half a float ulp of
    // the double value, i.e. 2^-25 absolute on [0, 1).
    let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
    for e in &expected {
        let got: f32 = generate_canonical(&mut rng, 24).unwrap();
        assert!((f64::from(got) - e).abs() <= 2.0_f64.powi(-25), "{got} vs {e}");
    }
}

#[test]
fn uniform_real_distribution_output() {
    let expected = refdata::reals("random/UniformRealDistributionTest_Output.xml").unwrap();
    assert_eq!(expected.len(), 10);
    let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
    let mut dist = UniformRealDistribution::<f64>::new(1.0, 10.0).unwrap();
    for e in &expected {
        let got = dist.sample(&mut rng).unwrap();
        assert_eq!(ulp_distance(got, *e), 0, "{got} vs {e}");
    }
    let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
    let mut dist = UniformRealDistribution::<f32>::new(1.0, 10.0).unwrap();
    for e in &expected {
        // Two float roundings on values up to 10: relative 2^-22 is ample.
        let got = f64::from(dist.sample(&mut rng).unwrap());
        assert!(rel_close(got, *e, 2.4e-7, 0.0), "{got} vs {e}");
    }
}

#[test]
fn normal_distribution_output() {
    let expected = refdata::reals("random/NormalDistributionTest_Output.xml").unwrap();
    assert_eq!(expected.len(), 10);
    // Double precision: exact up to the host's `log`; four ulp covers libm differences.
    let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
    let mut dist = NormalDistribution::<f64>::new(2.0, 5.0);
    for e in &expected {
        let got = dist.sample(&mut rng).unwrap();
        assert!(ulp_distance(got, *e) <= 4, "{got} vs {e}");
    }
    // Single precision: mean 2, sigma 5; float rounding of the uniforms is amplified by
    // the transform, so compare with an absolute tolerance of 2e-5.
    let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
    let mut dist = NormalDistribution::<f32>::new(2.0, 5.0);
    for e in &expected {
        let got = f64::from(dist.sample(&mut rng).unwrap());
        assert!((got - e).abs() <= 2e-5, "{got} vs {e}");
    }
}

#[test]
fn gamma_distribution_output() {
    let expected = refdata::reals("random/GammaDistributionTest_Output.xml").unwrap();
    assert_eq!(expected.len(), 30);
    let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
    for (alpha, part) in [0.1, 1.0, 2.0].into_iter().zip(expected.chunks(10)) {
        let mut dist = GammaDistribution::new(alpha, 5.0).unwrap();
        for e in part {
            // Upstream's tolerance: four ulp of 1, relative to the larger of 1 and the value.
            let got = f64::from(dist.sample(&mut rng).unwrap());
            let tolerance = 4.0 * f64::from(f32::EPSILON) * e.abs().max(1.0);
            assert!((got - e).abs() <= tolerance, "alpha {alpha}: {got} vs {e}");
        }
    }
}

#[test]
fn exponential_distribution_output() {
    let expected = refdata::reals("random/ExponentialDistributionTest_Output.xml").unwrap();
    assert_eq!(expected.len(), 10);
    let mut rng = ThreeFry2x64::<8>::new(123456, RandomDomain::Other);
    let mut dist = ExponentialDistribution::new(5.0);
    for e in &expected {
        let got = f64::from(dist.sample(&mut rng).unwrap());
        assert!((got - e).abs() <= 1e-6, "{got} vs {e}");
    }
}

#[test]
fn tabulated_normal_distribution_output() {
    let expected =
        refdata::reals("random/TabulatedNormalDistributionTest_OutputDouble14.xml").unwrap();
    assert_eq!(expected.len(), 10);
    let mut rng = ThreeFry2x64::<2>::new(123456, RandomDomain::Other);
    let mut dist = TabulatedNormalDistribution::new(2.0, 5.0);
    for e in &expected {
        let got = dist.sample(&mut rng).unwrap();
        // Half an ulp of the table value times 5, of the product and of the sum. Upstream's
        // file for `float` is 2e-6 off the exact quantile in one value.
        assert!((f64::from(got) - e).abs() <= 1.6e-6, "{got} vs {e}");
    }
    // The table is odd and has variance 1 (upstream HasValidProperties).
    let table = TabulatedNormalDistribution::table();
    let variance = table.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / 16384.0;
    assert!((variance - 1.0).abs() < 1e-7, "{variance}");
    assert!(table.iter().zip(table.iter().rev()).all(|(a, b)| *a == -b));
    assert!(table.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn calc_shifts_works() {
    // Upstream PbcTest.CalcShiftsWorks.
    let expected = refdata::reals("pbcutil/PbcTest_CalcShiftsWorks.xml").unwrap();
    assert_eq!(expected.len(), 3 * pbc::NUM_SHIFT_VECTORS);
    let b = [[0.01, 1.0, -100.0], [300.0, -0.03, 3.0], [-6.0, -600.0, 0.06]];
    let shifts = pbc::calc_shifts(&b);
    for (i, e) in expected.iter().enumerate() {
        let got = f64::from(shifts[i / 3][i % 3]);
        // Sums of three float products of magnitude up to 600: relative 1e-6 with an
        // absolute floor for the components that cancel to about 0.01.
        assert!(rel_close(got, *e, 1e-6, 1e-4), "component {i}: {got} vs {e}");
    }
    assert_eq!(shifts[pbc::CENTRAL_SHIFT_INDEX], [0.0, 0.0, 0.0]);
}
