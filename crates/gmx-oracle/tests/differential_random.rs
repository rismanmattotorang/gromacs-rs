// SPDX-License-Identifier: LGPL-2.1-or-later
//! Differential tests: `gmx_core::random` against the C++ oracle. Tolerance class T0.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::random::{
    GammaDistribution, NormalDistribution, RandomDomain, TabulatedNormalDistribution, ThreeFry2x64,
    ThreeFry2x64General, UniformIntDistribution, UniformRealDistribution, generate_canonical,
};
use gmx_core::random::{RandomEngine, ThreeFry2x64Fast};
use gmx_oracle::oracle;
use gmx_oracle::random::{Distribution, Engine, Op, draw, operate};
use gmx_testkit::Gen;
use gmx_testkit::cmp::assert_bits_eq;

/// The Rust stream for one request, with the semantics of the shim: construct, restart,
/// discard, draw; stop at the first error and report it.
fn rust_stream<const R: u32, const B: u32>(
    key: [u64; 2],
    ctr: [u64; 2],
    discard: u64,
    n: usize,
) -> (Vec<u64>, bool) {
    let mut rng = ThreeFry2x64General::<R, B>::from_key(key[0], key[1]);
    let mut out = Vec::with_capacity(n);
    if rng.restart(ctr[0], ctr[1]).is_err() {
        return (out, true);
    }
    if discard > 0 && rng.discard(discard).is_err() {
        return (out, true);
    }
    for _ in 0..n {
        match rng.next_u64() {
            Ok(v) => out.push(v),
            Err(_) => return (out, true),
        }
    }
    (out, false)
}

fn rust_stream_dyn(
    rounds: u32,
    bits: u32,
    key: [u64; 2],
    ctr: [u64; 2],
    discard: u64,
    n: usize,
) -> (Vec<u64>, bool) {
    macro_rules! dispatch {
        ($($r:literal),* ; $bits:tt) => {
            match rounds { $($r => dispatch!(@bits $r ; $bits),)* _ => panic!("rounds {rounds}") }
        };
        (@bits $r:literal ; [$($b:literal),*]) => {
            match bits { $($b => rust_stream::<$r, $b>(key, ctr, discard, n),)* _ => panic!("bits {bits}") }
        };
    }
    dispatch!(13, 20, 40 ; [1, 2, 3, 8, 10, 16, 32, 63, 64, 65, 66, 127, 128])
}

/// Mask a counter so that the high `bits` bits (the internal counter) are clear.
fn user_counter(ctr: [u64; 2], bits: u32) -> [u64; 2] {
    match bits {
        0 => ctr,
        1..=63 => [ctr[0], ctr[1] & (u64::MAX >> bits)],
        64 => [ctr[0], 0],
        65..=127 => [ctr[0] & (u64::MAX >> (bits - 64)), 0],
        _ => [0, 0],
    }
}

#[test]
fn threefry_streams_are_bit_identical() {
    let mut g = Gen::new(0x7f2f_0001);
    let mut compared = 0u64;
    for rounds in oracle::THREEFRY_ROUNDS {
        for bits in oracle::THREEFRY_BITS {
            for case in 0..60 {
                let key = [g.u64(), g.u64()];
                let raw = [g.u64(), g.u64()];
                // One case in six keeps reserved counter bits set: both must refuse.
                let ctr = if case % 6 == 5 { raw } else { user_counter(raw, bits) };
                let discard = if case % 3 == 0 { 0 } else { g.below(40) };
                let n = 64;
                let theirs = oracle::threefry(rounds, bits, key, ctr, discard, n).unwrap();
                let (ours, ours_err) = rust_stream_dyn(rounds, bits, key, ctr, discard, n);
                let label = (rounds, bits, key, ctr, discard);
                assert_bits_eq(&ours, &theirs.values, &label);
                assert_eq!(ours_err, theirs.internal_error, "error flag for {label:?}");
                compared += ours.len() as u64;
            }
        }
    }
    println!("threefry: {compared} values compared, all bit-identical");
    assert!(compared > 50_000);
}

#[test]
fn threefry_seeded_with_domains_matches() {
    assert_eq!(oracle::random_domains(), RandomDomain::ALL.map(RandomDomain::key));
    let mut g = Gen::new(0x7f2f_0002);
    for domain in RandomDomain::ALL {
        let seed = g.u64();
        let mut rng = ThreeFry2x64::<64>::new(seed, domain);
        let ours: Vec<u64> = (0..32).map(|_| rng.next_u64().unwrap()).collect();
        let theirs = oracle::threefry(20, 64, [seed, domain.key()], [0, 0], 0, 32).unwrap();
        assert_bits_eq(&ours, &theirs.values, &domain);
    }
}

#[test]
fn internal_counter_exhaustion_matches() {
    // 2 bits: 8 values, then InternalError. 8 bits: 512 values.
    for (bits, expect) in [(2u32, 8usize), (8, 512)] {
        let theirs = oracle::threefry(20, bits, [123456, 0], [0, 0], 0, 600).unwrap();
        let (ours, err) = rust_stream_dyn(20, bits, [123456, 0], [0, 0], 0, 600);
        assert_eq!(theirs.values.len(), expect);
        assert!(theirs.internal_error && err);
        assert_bits_eq(&ours, &theirs.values, &bits);
    }
}

#[test]
fn canonical_and_uniform_real_are_bit_identical() {
    let mut g = Gen::new(0x7f2f_0003);
    let n = 2000;
    for _ in 0..20 {
        let key = [g.u64(), g.u64()];
        for bits in [16u32, 24] {
            let mut rng = ThreeFry2x64::<64>::from_key(key[0], key[1]);
            let ours: Vec<f32> =
                (0..n).map(|_| generate_canonical(&mut rng, bits).unwrap()).collect();
            assert_bits_eq(&ours, &oracle::canonical_f32(key, bits, n).unwrap(), &(key, bits));
        }
        for bits in [32u32, 53] {
            let mut rng = ThreeFry2x64::<64>::from_key(key[0], key[1]);
            let ours: Vec<f64> =
                (0..n).map(|_| generate_canonical(&mut rng, bits).unwrap()).collect();
            assert_bits_eq(&ours, &oracle::canonical_f64(key, bits, n).unwrap(), &(key, bits));
        }
        let (a, b) = match g.below(4) {
            0 => (0.0, 1.0),
            1 => (-1.0, 1.0),
            2 => (g.f64(-1e6, 0.0), g.f64(1e-3, 1e6)),
            _ => (g.f64(1.0, 2.0), g.f64(2.0001, 2.5)),
        };
        let mut rng = ThreeFry2x64::<64>::from_key(key[0], key[1]);
        let mut d = UniformRealDistribution::<f64>::new(a, b).unwrap();
        let ours: Vec<f64> = (0..n).map(|_| d.sample(&mut rng).unwrap()).collect();
        assert_bits_eq(&ours, &oracle::uniform_real_f64(key, a, b, n).unwrap(), &(key, a, b));

        let (a, b) = (a as f32, b as f32);
        let mut rng = ThreeFry2x64::<64>::from_key(key[0], key[1]);
        let mut d = UniformRealDistribution::<f32>::new(a, b).unwrap();
        let ours: Vec<f32> = (0..n).map(|_| d.sample(&mut rng).unwrap()).collect();
        assert_bits_eq(&ours, &oracle::uniform_real_f32(key, a, b, n).unwrap(), &(key, a, b));
    }
}

#[test]
fn normal_distribution_is_bit_identical_on_this_host() {
    // T0 holds where the host libm's log/logf are the ones the oracle links, which is
    // the case when both run on the same machine.
    let mut g = Gen::new(0x7f2f_0004);
    let n = 4001; // odd: ends on the first sample of a pair
    for _ in 0..20 {
        let key = [g.u64(), g.u64()];
        let (mean, stddev) = (g.f64(-10.0, 10.0), g.f64(0.01, 50.0));
        let mut rng = ThreeFry2x64::<64>::from_key(key[0], key[1]);
        let mut d = NormalDistribution::<f64>::new(mean, stddev);
        let ours: Vec<f64> = (0..n).map(|_| d.sample(&mut rng).unwrap()).collect();
        assert_bits_eq(
            &ours,
            &oracle::normal_f64(key, mean, stddev, n).unwrap(),
            &(key, mean, stddev),
        );

        let (mean, stddev) = (mean as f32, stddev as f32);
        let mut rng = ThreeFry2x64::<64>::from_key(key[0], key[1]);
        let mut d = NormalDistribution::<f32>::new(mean, stddev);
        let ours: Vec<f32> = (0..n).map(|_| d.sample(&mut rng).unwrap()).collect();
        assert_bits_eq(
            &ours,
            &oracle::normal_f32(key, mean, stddev, n).unwrap(),
            &(key, mean, stddev),
        );
    }
}

#[test]
fn uniform_int_is_bit_identical() {
    let mut g = Gen::new(0x7f2f_0005);
    let n = 3000;
    macro_rules! check {
        ($t:ty, $oracle:ident, $a:expr, $b:expr, $key:expr) => {{
            let (a, b): ($t, $t) = ($a, $b);
            let mut rng = ThreeFry2x64::<64>::from_key($key[0], $key[1]);
            let mut d = UniformIntDistribution::<$t>::new(a, b).unwrap();
            let ours: Vec<$t> = (0..n).map(|_| d.sample(&mut rng).unwrap()).collect();
            let theirs = oracle::$oracle($key, a, b, n).unwrap();
            assert_eq!(ours, theirs, "{} [{a}, {b}] key {:?}", stringify!($t), $key);
        }};
    }
    for _ in 0..25 {
        let key = [g.u64(), g.u64()];
        let lo = g.int(-1000, 1000) as i32;
        let span = match g.below(5) {
            0 => 0,
            1 => (1i64 << g.below(30)) - 1,
            2 => 1i64 << g.below(30),
            3 => g.int(1, 999),
            _ => g.int(1, 1 << 30),
        } as i32;
        check!(i32, uniform_int_i32, lo, lo + span, key);
        check!(i32, uniform_int_i32, 1, 1000, key);
        check!(i32, uniform_int_i32, 0, i32::MAX, key);
        check!(u32, uniform_int_u32, 0, u32::MAX, key);
        check!(u32, uniform_int_u32, 5, 5 + span as u32, key);
        let wide = (g.u64() >> g.below(63)) as i64 & i64::MAX;
        check!(i64, uniform_int_i64, -7, -7 + wide.min(i64::MAX - 8), key);
        check!(i64, uniform_int_i64, 0, i64::MAX, key);
        check!(u64, uniform_int_u64, 3, 3 + (wide as u64).min((1 << 63) - 4), key);
        check!(u64, uniform_int_u64, 0, (1 << 63) - 1, key);
        // Ranges of 2^63 or more need a 64-bit shift of a 64-bit value upstream, which
        // is undefined behaviour; there is no oracle for them (see UniformIntDistribution).
        assert!(oracle::uniform_int_u64(key, 0, 1 << 63, 1).is_err());
    }
}

#[test]
fn unit_constants_are_bit_identical() {
    let ours = gmx_oracle::rust_units();
    let theirs = oracle::units();
    for (i, name) in gmx_oracle::UNIT_NAMES.iter().enumerate() {
        assert_eq!(ours[i].to_bits(), theirs[i].to_bits(), "{name}: {} vs {}", ours[i], theirs[i]);
    }
}

#[test]
fn gamma_and_tabulated_normal_are_bit_identical() {
    let mut g = Gen::new(0x7f2f_0007);
    // Shapes below, at and above 1, and those of large temperature coupling groups.
    let mut shapes = vec![0.1f32, 0.5, 1.0, 1.0 + f32::EPSILON, 2.0, 1.0e6, 3.0e8];
    shapes.extend((0..60).map(|i| 10f32.powf(g.f32(-1.5, 1.5 + 0.1 * i as f32))));
    for alpha in shapes {
        let key = [g.u64(), g.u64()];
        let theta = g.pick(&[1.0f32, 5.0, 0.3]);
        let n = 4000;
        let mut rng = ThreeFry2x64::<64>::from_key(key[0], key[1]);
        let mut d = GammaDistribution::new(alpha, theta).unwrap();
        let ours: Vec<f32> = (0..n).map(|_| d.sample(&mut rng).unwrap()).collect();
        let theirs = oracle::gamma_f32(key, alpha, theta, n).unwrap();
        assert_bits_eq(&ours, &theirs, &(key, alpha, theta));
    }
    for _ in 0..20 {
        let key = [g.u64(), g.u64()];
        let (mean, stddev) = (g.f32(-10.0, 10.0), g.f32(0.01, 50.0));
        let mut rng = ThreeFry2x64::<64>::from_key(key[0], key[1]);
        let mut d = TabulatedNormalDistribution::new(mean, stddev);
        let ours: Vec<f32> = (0..40_001).map(|_| d.sample(&mut rng).unwrap()).collect();
        let theirs = oracle::tabulated_normal_f32(key, mean, stddev, 40_001).unwrap();
        assert_bits_eq(&ours, &theirs, &(key, mean, stddev));
    }
}

fn use_engine<const R: u32, const B: u32>(ops: &[Op]) -> Vec<Option<u64>> {
    let mut rng = ThreeFry2x64General::<R, B>::from_key(0, 0);
    let done = |r: gmx_core::GmxResult<()>| r.ok().map(|()| 0);
    let mut one = |op: &Op| match *op {
        Op::Next => rng.next_u64().ok(),
        Op::Restart(a, b) => done(rng.restart(a, b)),
        Op::Discard(n) => done(rng.discard(n)),
        Op::Seed(a, b) => {
            rng.seed_key(a, b);
            Some(0)
        }
    };
    ops.iter().map(&mut one).collect()
}

/// Engines that are seeded and restarted again and again, and used after they had no more
/// numbers.
#[test]
fn engines_can_be_used_in_any_way() {
    let mut g = Gen::new(0x7f2f_0008);
    let mut num_failed = 0;
    for case in 0..2000 {
        let engine = [Engine::Bits2, Engine::Bits8, Engine::Bits64, Engine::Fast64][case % 4];
        let bits = [2, 8, 64, 64][case % 4];
        let mut ops = Vec::new();
        while ops.len() < 60 {
            let raw = [g.u64(), g.u64()];
            let [a, b] = user_counter(raw, bits);
            match g.below(16) {
                0 | 1 => ops.push(Op::Restart(a, b)),
                // What comes after a reserved counter is another (F-9).
                2 => ops.extend([Op::Restart(raw[0], raw[1]), Op::Restart(a, b)]),
                3 => ops.push(Op::Seed(raw[0], raw[1])),
                4 => ops.push(Op::Discard(g.below(12))),
                5 => ops.push(Op::Discard(g.u64() >> g.below(64))),
                _ => ops.push(Op::Next),
            }
        }
        // SAFETY: these engines have a counter.
        let theirs = unsafe { operate(engine, &ops) };
        let ours = match engine {
            Engine::Bits2 => use_engine::<20, 2>(&ops),
            Engine::Bits8 => use_engine::<20, 8>(&ops),
            Engine::Bits64 => use_engine::<20, 64>(&ops),
            _ => use_engine::<13, 64>(&ops),
        };
        for (i, op) in ops.iter().enumerate() {
            assert_eq!(ours[i], theirs[i], "case {case}, {engine:?}, step {i}, {op:?} of {ops:?}");
        }
        num_failed += theirs.iter().filter(|v| v.is_none()).count();
    }
    assert!(num_failed > 3000, "{num_failed}");
}

fn take<R: RandomEngine>(
    mut rng: R,
    distribution: Distribution,
    reset_each: i32,
    n: usize,
) -> Vec<f64> {
    macro_rules! sample {
        ($dist:expr) => {{
            let mut dist = $dist;
            let mut out = Vec::new();
            for i in 0..n as i32 {
                if reset_each > 0 && i % reset_each == reset_each - 1 {
                    dist.reset();
                }
                match dist.sample(&mut rng) {
                    Ok(v) => out.push(f64::from(v)),
                    Err(_) => break,
                }
            }
            out
        }};
    }
    match distribution {
        Distribution::UniformF32(a, b) => {
            sample!(UniformRealDistribution::<f32>::new(a, b).unwrap())
        }
        Distribution::UniformF64(a, b) => {
            sample!(UniformRealDistribution::<f64>::new(a, b).unwrap())
        }
        Distribution::NormalF32(a, b) => sample!(NormalDistribution::<f32>::new(a, b)),
        Distribution::NormalF64(a, b) => sample!(NormalDistribution::<f64>::new(a, b)),
        Distribution::Gamma(a, b) => {
            let mut dist = GammaDistribution::new(a, b).unwrap();
            (0..n).map_while(|_| dist.sample(&mut rng).ok().map(f64::from)).collect()
        }
        Distribution::Tabulated(a, b) => sample!(TabulatedNormalDistribution::new(a, b)),
        Distribution::Int(a, b) => sample!(UniformIntDistribution::<i32>::new(a, b).unwrap()),
    }
}

/// All distributions on engines with few numbers or 13 rounds, with resets and with extreme
/// parameters.
#[test]
fn distributions_on_all_engines_are_bit_identical() {
    use Distribution as D;
    let mut g = Gen::new(0x7f2f_0009);
    let next = |v: f32| f32::from_bits(v.to_bits() + 1);
    let distributions = [
        D::UniformF32(0.0, 1.0),
        D::UniformF32(1.0, next(1.0)),
        D::UniformF32(-f32::MAX, 0.0),
        D::UniformF32(0.0, f32::MIN_POSITIVE),
        D::UniformF32(1e8, 1e8 + 16.0),
        D::UniformF64(-1.0, 1.0),
        D::UniformF64(1.0, 1.0 + f64::EPSILON),
        D::UniformF64(0.0, f64::MAX),
        D::UniformF64(0.0, 5e-324),
        D::NormalF32(0.0, 1.0),
        D::NormalF32(3.0, 0.0),
        D::NormalF32(0.0, -2.0),
        D::NormalF32(1e30, 1e38),
        D::NormalF64(0.0, 1.0),
        D::NormalF64(-1.0, 1e-300),
        D::Gamma(1.0, 1.0),
        D::Gamma(0.02, 1.0),
        D::Gamma(next(1.0), 1e-30),
        D::Gamma(1e30, 1.0),
        D::Tabulated(0.0, 1.0),
        D::Tabulated(5.0, 0.0),
        D::Tabulated(0.0, -1e38),
        D::Int(0, 0),
        D::Int(-5, 5),
        D::Int(0, i32::MAX),
        D::Int(i32::MIN, -1),
    ];
    let (mut num_values, mut num_ended) = (0, 0);
    for distribution in distributions {
        for case in 0..40 {
            let engine = [Engine::Bits2, Engine::Bits8, Engine::Bits64, Engine::Fast64][case % 4];
            let key = [g.u64(), g.u64()];
            let ctr = user_counter([g.u64(), g.u64()], [2, 8, 64, 64][case % 4]);
            let reset_each = g.pick(&[0, 0, 3, 5]);
            let n = 1500;
            // SAFETY: the parameters are valid, and these engines have a counter.
            let theirs = unsafe { draw(engine, distribution, key, ctr, reset_each, n) }.unwrap();
            macro_rules! ours {
                ($engine:ty) => {{
                    let mut rng = <$engine>::from_key(key[0], key[1]);
                    rng.restart(ctr[0], ctr[1]).unwrap();
                    take(rng, distribution, reset_each, n)
                }};
            }
            let ours = match engine {
                Engine::Bits2 => ours!(ThreeFry2x64::<2>),
                Engine::Bits8 => ours!(ThreeFry2x64::<8>),
                Engine::Bits64 => ours!(ThreeFry2x64::<64>),
                _ => ours!(ThreeFry2x64Fast::<64>),
            };
            let what = (engine, distribution, key, ctr, reset_each);
            assert_eq!(ours.len(), theirs.len(), "{what:?}");
            assert_bits_eq(&ours, &theirs, &what);
            num_values += ours.len();
            num_ended += usize::from(ours.len() < n);
        }
    }
    println!("{num_values} values, {num_ended} times the engine had no more");
    assert!(num_ended > 300);
}

/// What the coordinate update does: an engine without a counter of its own gives two numbers,
/// and eight values of the tabulated distribution.
#[test]
fn engines_without_counter_are_bit_identical() {
    let mut g = Gen::new(0x7f2f_000a);
    for _ in 0..500 {
        let (key, ctr) = ([g.u64(), g.u64()], [g.u64(), g.u64()]);
        let ops = [Op::Seed(key[0], key[1]), Op::Restart(ctr[0], ctr[1]), Op::Next, Op::Next];
        let tabulated = Distribution::Tabulated(0.0, 1.0);
        // SAFETY: no more than two numbers are drawn from each start.
        let (values, normal) = unsafe {
            (operate(Engine::Bits0, &ops), draw(Engine::Bits0, tabulated, key, ctr, 0, 8).unwrap())
        };
        assert_eq!(use_engine::<20, 0>(&ops), values);
        let mut rng = ThreeFry2x64::<0>::from_key(key[0], key[1]);
        rng.restart(ctr[0], ctr[1]).unwrap();
        assert_bits_eq(&take(rng, tabulated, 0, 8), &normal, &(key, ctr));
    }
}
