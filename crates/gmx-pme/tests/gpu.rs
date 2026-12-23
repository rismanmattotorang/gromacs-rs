// SPDX-License-Identifier: LGPL-2.1-or-later
//! PME on every card of the machine against that of the processor. Without a card the tests
//! pass and say so, unless `GMX_ACCEL_REQUIRED` is set.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::print_stderr)]

use gmx_accel::{Device, devices_for_tests};
use gmx_core::{GmxError, Matrix3, RVec};
use gmx_pme::Pme;
use gmx_pme::gpu::GpuPme;
use gmx_testkit::{Gen, boxes};

fn on_all(test: impl Fn(&Device)) {
    let all = devices_for_tests();
    if all.is_empty() {
        assert!(std::env::var_os("GMX_ACCEL_REQUIRED").is_none(), "there is no device");
        eprintln!("there is no device: nothing was tested");
    }
    for info in all {
        test(&Device::open(info.id).unwrap());
    }
}

/// Differences over forces, as root mean squares (class T1 of SPECS §13).
fn difference(got: &[RVec], want: &[RVec]) -> f64 {
    let (mut off, mut all) = (0.0, 0.0);
    for (got, want) in got.iter().flatten().zip(want.iter().flatten()) {
        off += f64::from(got - want).powi(2);
        all += f64::from(*want).powi(2);
    }
    (off / all).sqrt()
}

/// Grids whose lines have an odd or even number of points, with each radix in each dimension.
const GRIDS: [[usize; 3]; 10] = [
    [32, 32, 32],
    [24, 25, 28],
    [25, 28, 24],
    [28, 24, 25],
    [21, 35, 27],
    [16, 18, 49],
    [30, 20, 45],
    [40, 42, 64],
    [9, 7, 8],
    [44, 26, 65],
];

#[test]
fn forces_energy_and_virial_are_those_of_the_processor() {
    on_all(|device| {
        let mut g = Gen::new(0x5501);
        for (round, n) in GRIDS.into_iter().chain(GRIDS).enumerate() {
            // The second time the grid is so coarse that its shortest waves count.
            let spacing = if round < 10 { 0.11 } else { 0.35 };
            let size = n.map(|n| spacing * n as f32);
            // There the place of an atom on the grid counts more. The card rounds it in another
            // way when it computes it in a tilted box, by up to 3e-5 of a grid spacing.
            let limit = if round < 10 { 5e-6 } else { 6e-5 };
            let mut b = boxes::rectangular(size[0], size[1], size[2]);
            if round % 3 == 2 {
                b[1][0] = 0.3 * size[0];
                b[2][0] = -0.2 * size[0];
                b[2][1] = 0.4 * size[1];
            }
            // Atoms may be out of the box, and some have no charge.
            let atoms = [1000, 63, 65][round % 3];
            let x: Vec<RVec> = (0..atoms)
                .map(|_| {
                    let s: [f32; 3] = std::array::from_fn(|_| g.f32(-0.9, 1.9));
                    std::array::from_fn(|d| (0..3).map(|k| s[k] * b[k][d]).sum())
                })
                .collect();
            let q: Vec<f32> =
                (0..atoms).map(|i| if i % 7 == 0 { 0.0 } else { g.f32(-1.0, 1.0) }).collect();
            let beta = 3.1;
            let pme =
                if round % 4 == 3 { Pme::p3m(n, 4).unwrap() } else { Pme::new(n, 4).unwrap() };
            let mut want = vec![[0.0; 3]; atoms];
            let placed = pme.place(&x, &b).unwrap();
            let sums = pme.coulomb(&placed, &q, beta, 1.7, true, 1.0, &mut want).unwrap().unwrap();

            let native = device.adds_floats() && round < 10;
            let mut card = GpuPme::with_additions(device, &pme, native).unwrap();
            let on_card = device.buffer("positions", atoms).unwrap();
            device.upload(&on_card, &x).unwrap();
            // Several times, so that nothing of the first is left in the second. The last ones
            // take the positions from the card.
            for (energy, there) in [(false, false), (true, false), (true, true), (false, true)] {
                let mut f = vec![[1.0; 3]; atoms];
                let out = if there {
                    // Others in between, so that nothing is left of those of the first.
                    card.start(&vec![[0.3; 3]; atoms], &q, &b, beta, 1.7, false).map(drop).unwrap();
                    card.start_at(&on_card, &b, beta, 1.7, energy).unwrap()
                } else {
                    card.start(&x, &q, &b, beta, 1.7, energy).unwrap()
                };
                let out = out.finish(&mut f).unwrap();
                f.iter_mut().flatten().for_each(|v| *v -= 1.0);
                let off = difference(&f, &want);
                assert!(off < limit, "{n:?}: forces differ by {off}");
                let Some(out) = out else {
                    assert!(!energy);
                    continue;
                };
                assert!(energy);
                assert!((out.energy - sums.energy).abs() < 2e-6 * sums.energy, "{n:?}");
                for (a, b) in out.virial.iter().flatten().zip(sums.virial.iter().flatten()) {
                    assert!((a - b).abs() < 3e-6 * sums.energy, "{n:?}: virial {a} {b}");
                }
            }
            // They stay on the card.
            card.launch(&on_card, &b, beta, 1.7).unwrap();
            let mut stream = device.stream();
            let f = stream.read(card.forces().unwrap()).unwrap();
            let f = f.wait(&stream.submit().unwrap()).unwrap();
            let off = difference(&f, &want);
            assert!(off < limit, "{n:?}: forces that stay differ by {off}");
        }
    });
}

#[test]
fn input_without_a_meaning_is_refused() {
    on_all(|device| {
        for (n, order) in [([32; 3], 5), ([32, 34, 32], 4), ([32, 32, 1024], 4)] {
            let pme = Pme::new(n, order).unwrap();
            assert!(matches!(GpuPme::new(device, &pme), Err(GmxError::InvalidInput(_))), "{n:?}");
        }
        let mut card = GpuPme::new(device, &Pme::new([8; 3], 4).unwrap()).unwrap();
        let b = boxes::rectangular(1.0, 1.0, 1.0);
        let (x, q) = ([[0.5; 3], [0.1; 3]], [1.0, -1.0]);
        let mut run = |x: &[RVec], q: &[f32], b: &Matrix3, beta: f32, epsilon: f32| {
            card.start(x, q, b, beta, epsilon, true).map(drop)
        };
        assert!(matches!(run(&x, &q[..1], &b, 3.0, 1.0), Err(GmxError::InconsistentInput(_))));
        for (beta, epsilon) in [(0.0, 1.0), (f32::NAN, 1.0), (3.0, 0.0), (3.0, f32::INFINITY)] {
            assert!(matches!(run(&x, &q, &b, beta, epsilon), Err(GmxError::InvalidInput(_))));
        }
        assert!(run(&x, &q, &[[0.0; 3]; 3], 3.0, 1.0).is_err());
        for far in [2.5, -2.5, f32::NAN] {
            let x = [[0.5; 3], [0.1, far * 1.7, 0.1]];
            assert!(matches!(run(&x, &q, &b, 3.0, 1.0), Err(GmxError::Range(_))));
        }
        assert!(run(&x, &q, &b, 3.0, 1.0).is_ok());
        // No atoms at all.
        assert!(run(&[], &[], &b, 3.0, 1.0).is_ok());
        let place = device.buffer("positions", 3).unwrap();
        // Two charges for three atoms.
        let refused = card.start_at(&place, &b, 3.0, 1.0, false).map(drop);
        assert!(matches!(refused, Err(GmxError::InvalidInput(_))));
        let running = card.start(&x, &q, &b, 3.0, 1.0, false).unwrap();
        assert!(matches!(running.finish(&mut [[0.0; 3]]), Err(GmxError::InconsistentInput(_))));
    });
}
