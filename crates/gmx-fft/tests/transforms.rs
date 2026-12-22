// SPDX-License-Identifier: LGPL-2.1-or-later
//! Transforms against the sum that defines them, and the fast ones against the reference.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;
use std::sync::Arc;

use gmx_fft::{Complex, FastFft, Fft3d, ReferenceFft};
use gmx_parallel::Team;
use gmx_testkit::Gen;

fn both(n: [usize; 3]) -> [Box<dyn Fft3d>; 2] {
    [Box::new(FastFft::new(n).unwrap()), Box::new(ReferenceFft::new(n).unwrap())]
}

fn rms(a: impl Iterator<Item = f32>) -> f64 {
    let (n, sum) = a.fold((0_usize, 0.0), |(n, s), v| (n + 1, s + f64::from(v).powi(2)));
    (sum / n as f64).sqrt()
}

#[test]
fn transforms_are_the_sum_that_defines_them() {
    let mut g = Gen::new(0x3911);
    for n in [[1, 1, 1], [2, 3, 4], [5, 7, 6], [8, 9, 10], [11, 13, 12], [16, 4, 15], [3, 22, 9]] {
        for fft in both(n) {
            let real: Vec<f32> = (0..fft.real_len()).map(|_| g.f32(-1.0, 1.0)).collect();
            let mut complex = vec![Complex::default(); fft.complex_len()];
            fft.forward(&real, &mut complex).unwrap();
            let nzc = n[2] / 2 + 1;
            let scale = (real.len() as f64).sqrt();
            for (i, c) in complex.iter().enumerate() {
                let k = [i % n[0], i / n[0] / nzc, i / n[0] % nzc];
                let (mut re, mut im) = (0.0, 0.0);
                for (j, &v) in real.iter().enumerate() {
                    let x = [j / n[2] / n[1], j / n[2] % n[1], j % n[2]];
                    let turns: f64 =
                        (0..3).map(|d| ((k[d] * x[d]) % n[d]) as f64 / n[d] as f64).sum();
                    let angle = -2.0 * PI * turns;
                    re += f64::from(v) * angle.cos();
                    im += f64::from(v) * angle.sin();
                }
                let off = (f64::from(c.re) - re).hypot(f64::from(c.im) - im);
                assert!(off < 4e-7 * scale, "{fft:?} {k:?}: {c:?} not {re} {im}");
            }
            // There and back is the number of points.
            let mut back = vec![0.0; fft.real_len()];
            fft.backward(&complex, &mut back).unwrap();
            for (a, b) in real.iter().zip(&back) {
                assert!((a - b / real.len() as f32).abs() < 1e-6, "{fft:?}");
            }
        }
    }
}

/// T1: single precision in place of double, on grids as `grompp` chooses them and others, also
/// for complex grids that no real grid has.
#[test]
fn the_fast_transform_is_that_of_the_reference() {
    let mut g = Gen::new(0x3912);
    let mut worst = [0.0_f64; 2];
    for n in [
        [48, 48, 48],
        [40, 44, 56],
        [25, 28, 32],
        [60, 52, 42],
        [64, 36, 20],
        [7, 9, 11],
        [8, 16, 1],
        [1, 1, 2],
        [9, 1, 3],
        [17, 24, 31],
        [100, 10, 80],
    ] {
        let [fast, reference] = both(n);
        let real: Vec<f32> = (0..fast.real_len()).map(|_| g.f32(-1.0, 1.0)).collect();
        let mut got = vec![Complex::default(); fast.complex_len()];
        let mut want = got.clone();
        fast.forward(&real, &mut got).unwrap();
        reference.forward(&real, &mut want).unwrap();
        let flat = |c: &[Complex]| c.iter().flat_map(|c| [c.re, c.im]).collect::<Vec<_>>();
        let off = |a: &[f32], b: &[f32]| {
            rms(a.iter().zip(b).map(|(a, b)| a - b)) / rms(b.iter().copied()).max(1e-30)
        };
        worst[0] = worst[0].max(off(&flat(&got), &flat(&want)));

        let complex: Vec<Complex> = (0..fast.complex_len())
            .map(|_| Complex::new(g.f32(-1.0, 1.0), g.f32(-1.0, 1.0)))
            .collect();
        let mut got = vec![0.0; fast.real_len()];
        let mut want = got.clone();
        fast.backward(&complex, &mut got).unwrap();
        reference.backward(&complex, &mut want).unwrap();
        worst[1] = worst[1].max(off(&got, &want));
    }
    println!("relative RMS difference: forward {:.1e}, backward {:.1e}", worst[0], worst[1]);
    assert!(worst.iter().all(|w| *w < 4e-7), "{worst:?}");
}

#[test]
fn bad_input_is_refused() {
    for n in [[0, 4, 4], [1 << 20, 1 << 20, 4]] {
        assert!(FastFft::new(n).is_err() && ReferenceFft::new(n).is_err());
    }
    for fft in both([4; 3]) {
        assert_eq!(fft.size(), [4; 3]);
        assert!(fft.forward(&[0.0; 63], &mut [Complex::default(); 48]).is_err());
        assert!(fft.forward(&[0.0; 64], &mut [Complex::default(); 47]).is_err());
        assert!(fft.backward(&[Complex::default(); 47], &mut [0.0; 64]).is_err());
        assert!(fft.backward(&[Complex::default(); 48], &mut [0.0; 65]).is_err());
    }
}

#[test]
fn threads_change_nothing() {
    let mut g = Gen::new(0x3913);
    let team = Arc::new(Team::new(3).unwrap());
    for n in [[52, 52, 52], [25, 28, 33], [1, 3, 2], [9, 1, 16], [40, 17, 1]] {
        let one = FastFft::new(n).unwrap();
        let several = one.clone().with_team(Arc::clone(&team));
        let real: Vec<f32> = (0..one.real_len()).map(|_| g.f32(-1.0, 1.0)).collect();
        let mut complex = [(); 2].map(|()| vec![Complex::default(); one.complex_len()]);
        one.forward(&real, &mut complex[0]).unwrap();
        several.forward(&real, &mut complex[1]).unwrap();
        assert!(complex[0] == complex[1], "{n:?}");
        let mut back = [(); 2].map(|()| vec![0.0; one.real_len()]);
        one.backward(&complex[0], &mut back[0]).unwrap();
        several.backward(&complex[0], &mut back[1]).unwrap();
        assert!(back[0] == back[1], "{n:?}");
    }
}
