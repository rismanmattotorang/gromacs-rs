// SPDX-License-Identifier: LGPL-2.1-or-later
//! Properties PME and the Ewald sums must have whatever GROMACS does: transforms against
//! their definition, PME against the plain sum, forces and virials against derivatives of the
//! energy, and errors for input that makes no sense.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use gmx_core::units::{ENM2DEBYE, ONE_4PI_EPS0};
use gmx_core::{Matrix3, RVec};
use gmx_pme::ewald::{self, DipoleSettings, Geometry};
use gmx_pme::fft::{Complex, Fft3d};
use gmx_pme::grid::{self, Splines, UnitCell};
use gmx_pme::pme::{MeshOutput, Pme, lj_coefficients};
use gmx_testkit::{Gen, boxes};

#[test]
fn transform_is_the_sum_that_defines_it() {
    let mut g = Gen::new(0x3911);
    for n in [[1, 1, 1], [2, 3, 4], [5, 7, 6], [8, 9, 10], [11, 13, 12], [16, 4, 15], [3, 22, 9]] {
        let fft = Fft3d::new(n).unwrap();
        let real: Vec<f32> = (0..fft.real_len()).map(|_| g.f32(-1.0, 1.0)).collect();
        let mut complex = vec![Complex::default(); fft.complex_len()];
        fft.forward(&real, &mut complex).unwrap();
        let nzc = n[2] / 2 + 1;
        let rms = (real.len() as f64).sqrt();
        for (i, c) in complex.iter().enumerate() {
            let k = [i % n[0], i / n[0] / nzc, i / n[0] % nzc];
            let (mut re, mut im) = (0.0, 0.0);
            for (j, &v) in real.iter().enumerate() {
                let x = [j / n[2] / n[1], j / n[2] % n[1], j % n[2]];
                let turns: f64 = (0..3).map(|d| ((k[d] * x[d]) % n[d]) as f64 / n[d] as f64).sum();
                let angle = -2.0 * PI * turns;
                re += f64::from(v) * angle.cos();
                im += f64::from(v) * angle.sin();
            }
            let off = (f64::from(c.re) - re).hypot(f64::from(c.im) - im);
            assert!(off < 3e-7 * rms, "{n:?} {k:?}: {c:?} not {re} {im}");
        }
        // There and back is the number of points.
        let mut back = vec![0.0; fft.real_len()];
        fft.backward(&complex, &mut back).unwrap();
        for (a, b) in real.iter().zip(&back) {
            assert!((a - b / real.len() as f32).abs() < 1e-6, "{n:?}");
        }
    }
}

fn system(g: &mut Gen, n: usize, b: &Matrix3) -> (Vec<RVec>, Vec<f32>) {
    let x = (0..n).map(|_| std::array::from_fn(|d| g.f32(0.0, 1.0) * b[d][d])).collect();
    let mut q: Vec<f32> = (0..n).map(|_| g.f32(-1.0, 1.0)).collect();
    let mean = q.iter().sum::<f32>() / n as f32;
    q.iter_mut().for_each(|q| *q -= mean);
    (x, q)
}

#[test]
fn a_fine_grid_gives_the_plain_ewald_sum() {
    let mut g = Gen::new(0x3912);
    let mut worst = [0.0_f64; 3];
    for _ in 0..10 {
        let b = boxes::rectangular(g.f32(2.0, 3.0), g.f32(2.0, 3.0), g.f32(2.0, 3.0));
        let (x, q) = system(&mut g, 30, &b);
        let beta = 2.0;
        let pme = Pme::new([36, 40, 45], 8).unwrap();
        let mut f = vec![[0.0; 3]; x.len()];
        let out = pme.coulomb(&pme.place(&x, &b).unwrap(), &q, beta, 1.0, true, 1.0, &mut f);
        let out = out.unwrap().unwrap();
        let mut f2 = vec![[0.0; 3]; x.len()];
        let (energy, virial) =
            ewald::ewald_reciprocal(&x, &q, &b, [15; 3], beta, 1.0, &mut f2).unwrap();
        worst[0] = worst[0].max((out.energy / f64::from(energy) - 1.0).abs());
        for (a, b) in out.virial.iter().flatten().zip(virial.iter().flatten()) {
            worst[1] = worst[1].max((a - f64::from(*b)).abs() / f64::from(energy));
        }
        let (mut off, mut size) = (0.0, 0.0);
        for (a, b) in f.iter().flatten().zip(f2.iter().flatten()) {
            off += f64::from(a - b).powi(2);
            size += f64::from(*b).powi(2);
        }
        worst[2] = worst[2].max((off / size).sqrt());
    }
    println!("PME against plain Ewald, energy, virial, forces: {worst:?}");
    assert!(worst.iter().all(|w| *w < 2e-5), "{worst:?}");
}

/// The influence function of P3M is the one with the smallest error of the forces.
#[test]
fn p3m_is_more_accurate_than_pme_on_a_coarse_grid() {
    let mut g = Gen::new(0x3914);
    for order in 3..=8 {
        let mut errors = [0.0_f64; 2];
        for _ in 0..6 {
            let b = boxes::rectangular(2.5, 2.5, 2.5);
            let (x, q) = system(&mut g, 60, &b);
            let mut exact = vec![[0.0; 3]; x.len()];
            ewald::ewald_reciprocal(&x, &q, &b, [15; 3], 2.5, 1.0, &mut exact).unwrap();
            let methods = [Pme::new([16; 3], order).unwrap(), Pme::p3m([16; 3], order).unwrap()];
            for (pme, error) in methods.iter().zip(&mut errors) {
                let mut f = vec![[0.0; 3]; x.len()];
                pme.coulomb(&pme.place(&x, &b).unwrap(), &q, 2.5, 1.0, false, 1.0, &mut f).unwrap();
                let off = f.iter().flatten().zip(exact.iter().flatten());
                *error += off.map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>();
            }
        }
        let [pme, p3m] = errors.map(f64::sqrt);
        println!("order {order}: error of PME {pme:.3e}, of P3M {p3m:.3e}");
        assert!(pme > p3m, "order {order}: {pme} {p3m}");
    }
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Coulomb,
    Geometric,
    LorentzBerthelot,
}

fn run(
    pme: &Pme,
    kind: Kind,
    x: &[RVec],
    b: &Matrix3,
    c: &[f32],
    sigma: &[f32],
) -> (MeshOutput, Vec<RVec>) {
    let mut f = vec![[0.0; 3]; x.len()];
    let atoms = pme.place(x, b).unwrap();
    let out = match kind {
        Kind::Coulomb => pme.coulomb(&atoms, c, 2.5, 1.0, true, 1.0, &mut f),
        Kind::Geometric => pme.lennard_jones_geometric(&atoms, c, 2.5, true, 1.0, &mut f),
        Kind::LorentzBerthelot => {
            pme.lennard_jones_lorentz_berthelot(&atoms, c, sigma, 2.5, true, 1.0, &mut f)
        }
    };
    (out.unwrap().unwrap(), f)
}

/// Forces are the slope of the energy, and the virial is half its slope under strain.
#[test]
fn forces_and_virial_are_derivatives_of_the_energy() {
    let mut g = Gen::new(0x3913);
    let pme = Pme::new([32, 30, 36], 6).unwrap();
    for (round, kind) in [Kind::Coulomb, Kind::Geometric, Kind::LorentzBerthelot]
        .into_iter()
        .cycle()
        .take(12)
        .enumerate()
    {
        let mut b = boxes::rectangular(2.5, 2.4, 2.8);
        if round >= 3 {
            b[1][0] = g.f32(-1.0, 1.0);
            b[2][0] = g.f32(-1.0, 1.0);
            b[2][1] = g.f32(-1.0, 1.0);
        }
        let (x, q) = system(&mut g, 12, &b);
        let (c6, sigma): (Vec<f32>, Vec<f32>) =
            q.iter().map(|q| lj_coefficients(0.005 * (2.1 + q), 5e-6 * (2.2 - q))).unzip();
        let c = if matches!(kind, Kind::Coulomb) { &q } else { &c6 };
        let (out, f) = run(&pme, kind, &x, &b, c, &sigma);
        let size = out.energy.abs();
        let h = 0.01_f32;
        for d in 0..3 {
            let a = g.below(12) as usize;
            let energy = |step: f32| {
                let mut x = x.clone();
                x[a][d] += step;
                run(&pme, kind, &x, &b, c, &sigma).0.energy
            };
            let slope = (energy(h) - energy(-h)) / f64::from(2.0 * h);
            assert!(
                (slope + f64::from(f[a][d])).abs() < 5e-3 * size,
                "{kind:?} atom {a} {d}: {slope} {}, energy {size}",
                f[a][d]
            );
        }
        // Strain of dimension i along j, for the elements that keep the box triangular.
        for i in 0..3 {
            for j in 0..=i {
                let strained = |e: f32| {
                    // Component j grows by e times component i.
                    let shear = |v: &RVec| {
                        let mut v = *v;
                        v[j] += e * v[i];
                        v
                    };
                    let x: Vec<RVec> = x.iter().map(shear).collect();
                    let b = [shear(&b[0]), shear(&b[1]), shear(&b[2])];
                    run(&pme, kind, &x, &b, c, &sigma).0.energy
                };
                let h = 2e-3_f32;
                let slope = 0.5 * (strained(h) - strained(-h)) / f64::from(2.0 * h);
                assert!(
                    (slope - out.virial[i][j]).abs() < 1e-3 * size,
                    "{kind:?} virial {i}{j}: {slope} {}, energy {size}",
                    out.virial[i][j]
                );
                assert_eq!(out.virial[i][j].to_bits(), out.virial[j][i].to_bits());
            }
        }
    }
}

/// `scale` multiplies the forces and nothing else; forces are added to what is there.
#[test]
fn scale_and_accumulation() {
    let mut g = Gen::new(0x3914);
    let b = boxes::rectangular(2.5, 2.4, 2.8);
    let (x, q) = system(&mut g, 12, &b);
    let pme = Pme::new([16; 3], 4).unwrap();
    let (out, f) = run(&pme, Kind::Coulomb, &x, &b, &q, &[]);
    let mut half = vec![[1.0; 3]; 12];
    let atoms = pme.place(&x, &b).unwrap();
    let again = pme.coulomb(&atoms, &q, 2.5, 1.0, true, 0.5, &mut half).unwrap().unwrap();
    assert_eq!(again.energy.to_bits(), out.energy.to_bits());
    for (a, b) in half.iter().flatten().zip(f.iter().flatten()) {
        assert!((a - 1.0 - 0.5 * b).abs() < 1e-4 * (1.0 + b.abs()));
    }
    assert!(pme.coulomb(&atoms, &q, 2.5, 1.0, false, 1.0, &mut half).unwrap().is_none());
    let ones = [1.0; 12];
    let mut whole = vec![[0.0; 3]; 12];
    let mut third = vec![[0.0; 3]; 12];
    pme.lennard_jones_geometric(&atoms, &ones, 2.5, false, 1.0, &mut whole).unwrap();
    pme.lennard_jones_geometric(&atoms, &ones, 2.5, false, 0.3, &mut third).unwrap();
    for (a, b) in third.iter().flatten().zip(whole.iter().flatten()) {
        assert!((a - 0.3 * b).abs() < 1e-4 * (1.0 + b.abs()), "{a} {b}");
    }
    let mut whole = vec![[0.0; 3]; 12];
    pme.lennard_jones_lorentz_berthelot(&atoms, &ones, &ones, 2.5, false, 1.0, &mut whole).unwrap();
    let mut third = vec![[0.0; 3]; 12];
    pme.lennard_jones_lorentz_berthelot(&atoms, &ones, &ones, 2.5, false, 0.3, &mut third).unwrap();
    for (a, b) in third.iter().flatten().zip(whole.iter().flatten()) {
        assert!((a - 0.3 * b).abs() < 1e-4 * (1.0 + b.abs()), "{a} {b}");
    }
    // Permittivity divides the energy.
    let water = pme.coulomb(&atoms, &q, 2.5, 80.0, true, 1.0, &mut half).unwrap().unwrap();
    assert!((water.energy * 80.0 / out.energy - 1.0).abs() < 1e-6);
}

/// With two states the results are those of the states with their weights, and dV/dλ is the
/// slope of the energy. Only the force on a net charge in state B is not (F-49).
#[test]
fn two_states_are_mixed() {
    let mut g = Gen::new(0x3916);
    let b = boxes::rectangular(2.5, 2.0, 3.0);
    let (x, qa) = system(&mut g, 12, &b);
    let mut qb = qa.clone();
    qb[2] *= 0.3;
    qb[3] += 0.7 * qa[2];
    let close = |a: f32, b: f32, size: f32| assert!((a - b).abs() < 1e-5 * size, "{a} {b}");
    for lambda in [0.0_f32, 0.3, 1.0] {
        let mix = |a: f32, b: f32| (1.0 - lambda) * a + lambda * b;
        let one = |q: &[f32]| {
            let mut f = vec![[0.0; 3]; 12];
            let (e, v) = ewald::ewald_reciprocal(&x, q, &b, [8; 3], 3.0, 1.5, &mut f).unwrap();
            (e, v, f)
        };
        let ((ea, va, fa), (eb, vb, fb)) = (one(&qa), one(&qb));
        let mut f = vec![[0.0; 3]; 12];
        let (e, dvdl, v) =
            ewald::ewald_reciprocal_perturbed(&x, [&qa, &qb], lambda, &b, [8; 3], 3.0, 1.5, &mut f)
                .unwrap();
        close(e, mix(ea, eb), ea);
        close(dvdl, eb - ea, ea);
        for ((v, a), b) in v.iter().flatten().zip(va.iter().flatten()).zip(vb.iter().flatten()) {
            close(*v, mix(*a, *b), ea);
        }
        for ((f, a), b) in f.iter().flatten().zip(fa.iter().flatten()).zip(fb.iter().flatten()) {
            close(*f, mix(*a, *b), 1e3);
        }
        for (geometry, epsilon_surface) in [(Geometry::ThreeD, 1.0), (Geometry::ThreeDC, 0.0)] {
            let settings =
                DipoleSettings { geometry, epsilon_r: 1.0, epsilon_surface, wall_scale: None };
            for sums in [[0.0, 0.0], [0.5, 0.0]] {
                let one = |q: &[f32], sum: f64| {
                    let mut f = vec![[0.0; 3]; 12];
                    let m = dipole(&x, q);
                    let out = ewald::dipole_correction(&x, q, sum, m, &b, &settings, &mut f);
                    let (e, v) = out.unwrap();
                    (e, v, f)
                };
                let ((ea, va, fa), (eb, vb, fb)) = (one(&qa, sums[0]), one(&qb, sums[1]));
                let mut f = vec![[0.0; 3]; 12];
                let m = [dipole(&x, &qa), dipole(&x, &qb)];
                let (e, dvdl, v) = ewald::dipole_correction_perturbed(
                    &x,
                    [&qa, &qb],
                    sums,
                    m,
                    lambda,
                    &b,
                    &settings,
                    &mut f,
                )
                .unwrap();
                let size = ea.abs() + eb.abs();
                close(e, mix(ea, eb), size);
                close(dvdl, eb - ea, size);
                (0..3).for_each(|d| close(v[d], mix(va[d], vb[d]), size));
                for ((f, a), b) in f.iter().zip(&fa).zip(&fb) {
                    (0..3).for_each(|d| close(f[d], mix(a[d], b[d]), 1e3));
                }
            }
        }
        let one = |sum| ewald::charge_correction(sum, &b, 3.0, 1.5).unwrap();
        let ((ea, va), (eb, vb)) = (one(1.0), one(-2.0));
        let (e, dvdl, v) =
            ewald::charge_correction_perturbed([1.0, -2.0], lambda, &b, 3.0, 1.5).unwrap();
        close(e, mix(ea, eb), eb.abs());
        close(dvdl, eb - ea, eb.abs());
        close(v, mix(va, vb), vb.abs());
    }
}

fn dipole(x: &[RVec], q: &[f32]) -> RVec {
    std::array::from_fn(|d| {
        let m: f64 = x.iter().zip(q).map(|(x, q)| f64::from(x[d]) * f64::from(*q)).sum();
        (m * ENM2DEBYE) as f32
    })
}

/// Energy and forces of the dipole correction belong together. Its virial is, as in GROMACS,
/// twice the right one, divided by the volume (F-47).
#[test]
fn dipole_correction_derivatives() {
    let mut g = Gen::new(0x3915);
    let b = boxes::rectangular(2.5, 2.0, 3.0);
    let volume = 15.0;
    for (geometry, epsilon_surface) in [(Geometry::ThreeD, 1.0), (Geometry::ThreeDC, 0.0)] {
        let (x, q) = system(&mut g, 12, &b);
        let settings =
            DipoleSettings { geometry, epsilon_r: 1.0, epsilon_surface, wall_scale: None };
        let run = |x: &[RVec], b: &Matrix3| {
            let mut f = vec![[0.0; 3]; 12];
            let (e, v) =
                ewald::dipole_correction(x, &q, 0.0, dipole(x, &q), b, &settings, &mut f).unwrap();
            (f64::from(e), v, f)
        };
        let (energy, virial, f) = run(&x, &b);
        // The formula itself.
        let m = dipole(&x, &q).map(|m| f64::from(m) / ENM2DEBYE);
        let (prefactor, square) = match geometry {
            Geometry::ThreeD => (2.0 * PI / 3.0, m.iter().map(|m| m * m).sum::<f64>()),
            Geometry::ThreeDC => (2.0 * PI, m[2] * m[2]),
        };
        let want = prefactor * ONE_4PI_EPS0 / volume * square;
        assert!((energy / want - 1.0).abs() < 1e-5, "{energy} {want}");
        for d in 0..3 {
            let moved = |e: f32| {
                let mut x = x.clone();
                x[3][d] += e;
                run(&x, &b).0
            };
            let slope = (moved(0.01) - moved(-0.01)) / 0.02;
            assert!((slope + f64::from(f[3][d])).abs() < 1e-3 * energy, "{slope} {:?}", f[3]);
            let strained = |e: f32| {
                let stretch = |mut v: RVec| {
                    v[d] *= 1.0 + e;
                    v
                };
                run(&x.iter().map(|&x| stretch(x)).collect::<Vec<_>>(), &b.map(stretch)).0
            };
            let right = 0.5 * (strained(0.01) - strained(-0.01)) / 0.02;
            assert!(
                (right - 0.5 * volume * f64::from(virial[d])).abs() < 1e-3 * energy,
                "{geometry:?} {d}: {right} {}",
                virial[d]
            );
        }
    }
}

/// The energy of a net charge is proportional to 1/V, so its virial is minus half the energy
/// on the diagonal; what GROMACS adds is that times 2/V (F-47).
#[test]
fn virial_of_a_net_charge() {
    let b = boxes::rectangular(2.5, 2.0, 3.0);
    let (energy, virial) = ewald::charge_correction(2.0, &b, 3.0, 1.0).unwrap();
    let wider = boxes::rectangular(2.5 * 1.01, 2.0, 3.0);
    let narrower = boxes::rectangular(2.5 * 0.99, 2.0, 3.0);
    let at = |b: &Matrix3| f64::from(ewald::charge_correction(2.0, b, 3.0, 1.0).unwrap().0);
    let right = 0.5 * (at(&wider) - at(&narrower)) / 0.02;
    assert!((right / (-0.5 * f64::from(energy)) - 1.0).abs() < 1e-3);
    assert!((right / (0.5 * 15.0 * f64::from(virial)) - 1.0).abs() < 1e-3);
}

#[test]
fn bad_input_is_refused() {
    let b = boxes::rectangular(2.0, 2.0, 2.0);
    for n in [[0, 4, 4], [1 << 20, 1 << 20, 4]] {
        assert!(Fft3d::new(n).is_err());
    }
    let fft = Fft3d::new([4; 3]).unwrap();
    assert!(fft.forward(&[0.0; 63], &mut [Complex::default(); 48]).is_err());
    assert!(fft.backward(&[Complex::default(); 47], &mut [0.0; 64]).is_err());
    for (n, order) in [([16; 3], 2), ([32; 3], 13), ([16, 5, 16], 4), ([16; 3], 10)] {
        assert!(Pme::new(n, order).is_err(), "{n:?} {order}");
    }
    for (n, order) in [([16; 3], 2), ([32; 3], 9), ([16, 5, 16], 4)] {
        assert!(Pme::p3m(n, order).is_err(), "{n:?} {order}");
    }
    let pme = Pme::new([16; 3], 4).unwrap();
    for bad in [[[0.0; 3]; 3], boxes::rectangular(f32::NAN, 1.0, 1.0)] {
        assert!(pme.place(&[[0.0; 3]], &bad).is_err());
    }
    for x in [f32::NAN, f32::INFINITY, -1e9, 1e9, 40.0, 6.1, -4.1] {
        assert!(pme.place(&[[x, 0.0, 0.0]], &b).is_err(), "{x}");
    }
    let atoms = pme.place(&[[0.5; 3], [1.0; 3]], &b).unwrap();
    let mut f = [[0.0; 3]; 2];
    assert!(pme.coulomb(&atoms, &[1.0], 3.0, 1.0, true, 1.0, &mut f).is_err());
    assert!(pme.coulomb(&atoms, &[1.0; 2], 3.0, 1.0, true, 1.0, &mut f[..1]).is_err());
    assert!(pme.coulomb(&atoms, &[1.0; 2], 0.0, 1.0, true, 1.0, &mut f).is_err());
    let lb = pme.lennard_jones_lorentz_berthelot(&atoms, &[1.0; 2], &[1.0], 3.0, true, 1.0, &mut f);
    assert!(lb.is_err());
    let cell = UnitCell::new(&b).unwrap();
    let splines = Splines::new(&[[0.5; 3]], &cell, [16; 3], 4).unwrap();
    assert!(grid::spread(&splines, &[1.0], [2; 3]).is_err());
    let short = ewald::ewald_reciprocal(&[[0.0; 3]], &[1.0; 2], &b, [3; 3], 3.0, 1.0, &mut f);
    assert!(short.is_err());
    assert!(pme.coulomb(&atoms, &[1.0; 2], 3.0, 0.0, true, 1.0, &mut f).is_err());

    // The plain sum and the corrections.
    let x = [[0.5; 3], [1.0; 3]];
    let mut sum = |b: &Matrix3, beta: f32, epsilon_r: f32| {
        ewald::ewald_reciprocal(&x, &[1.0, -1.0], b, [3; 3], beta, epsilon_r, &mut f).is_err()
    };
    let mut skewed = b;
    skewed[1][0] = 0.5;
    let huge = boxes::rectangular(1e13, 1e13, 1e13);
    assert!(!sum(&b, 3.0, 1.0) && sum(&skewed, 3.0, 1.0) && sum(&huge, 3.0, 1.0));
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(sum(&b, bad, 1.0) && sum(&b, 3.0, bad), "{bad}");
        assert!(ewald::charge_correction(1.0, &b, bad, 1.0).is_err(), "{bad}");
        assert!(ewald::charge_correction(1.0, &b, 3.0, bad).is_err(), "{bad}");
    }
    assert!(ewald::charge_correction(1.0, &huge, 3.0, 1.0).is_err());
    assert!(ewald::charge_correction(f64::NAN, &b, 3.0, 1.0).is_err());
    for (epsilon_r, epsilon_surface) in [(0.0, 1.0), (f32::NAN, 1.0), (1.0, -0.5), (1.0, f32::NAN)]
    {
        for geometry in [Geometry::ThreeD, Geometry::ThreeDC] {
            let s = DipoleSettings { geometry, epsilon_r, epsilon_surface, wall_scale: None };
            let mut f = [[0.0; 3]; 2];
            let out = ewald::dipole_correction(&x, &[1.0, -1.0], 0.0, [1.0; 3], &b, &s, &mut f);
            assert!(out.is_err(), "{s:?}");
        }
    }
}
