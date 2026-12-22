// SPDX-License-Identifier: LGPL-2.1-or-later
//! Differential tests of PME, the plain Ewald sum and the corrections to them.
//!
//! Splines and spreading are T0 where GROMACS runs scalar code (all orders except 4 and 5).
//! The transform, the solver and what follows from them are T1: other FFT, SIMD exponential.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::units::ENM2DEBYE;
use gmx_core::{Matrix3, RVec};
use gmx_fft::{Complex, FastFft, Fft3d};
use gmx_oracle::pme::{self as oracle, EwaldPerturbation, MeshKind, PmeInput};
use gmx_parallel::Team;
use gmx_pme::ewald::{self, DipoleSettings, Geometry};
use gmx_pme::grid::{self, Splines, UnitCell};
use gmx_pme::pme::{MeshOutput, Pme, lj_coefficients};
use gmx_pme::solve::solve_coulomb;
use gmx_testkit::{Gen, boxes};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

fn norm(v: impl Iterator<Item = f32>) -> f64 {
    v.map(|v| f64::from(v).powi(2)).sum::<f64>().sqrt()
}

/// Norm of the difference over the norm of the reference.
fn relative(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let size = norm(b.iter().copied());
    norm(a.iter().zip(b).map(|(a, b)| a - b)) / size.max(f64::MIN_POSITIVE)
}

/// Norm of the difference of forces, relative to their norm, or where forces cancel (a lone
/// atom feels only its own images) to that of the terms that do: energy per grid spacing.
fn force_difference(a: &[f32], b: &[f32], energy: f32, s: &System) -> f64 {
    let spacing = (0..3).map(|d| s.b[d][d] / s.grid[d] as f32).fold(f32::MAX, f32::min);
    let size = norm(b.iter().copied()).max(f64::from(energy.abs() / spacing));
    norm(a.iter().zip(b).map(|(a, b)| a - b)) / size
}

struct System {
    grid: [usize; 3],
    order: usize,
    b: Matrix3,
    x: Vec<RVec>,
    q: Vec<f32>,
    beta: f32,
}

impl System {
    fn random(g: &mut Gen, orders: &[usize]) -> Self {
        let order = g.pick(orders);
        let mut b = match g.below(4) {
            0 => boxes::rhombic_dodecahedron(g.f32(2.0, 5.0)),
            1 => boxes::truncated_octahedron(g.f32(2.0, 5.0)),
            2 => boxes::rectangular(g.f32(1.0, 6.0), g.f32(1.0, 6.0), g.f32(1.0, 6.0)),
            _ => boxes::rectangular(3.0, 3.0, 3.0),
        };
        if g.chance(0.3) {
            b[1][0] = g.f32(-0.5, 0.5) * b[0][0];
        }
        let sizes = [10, 11, 12, 14, 15, 16, 18, 20, 21, 24, 25, 28, 13];
        let grid = std::array::from_fn(|_| g.pick(&sizes).max(2 * (order - 1)));
        let n = g.int(1, 60) as usize;
        let mut x: Vec<RVec> =
            (0..n).map(|_| std::array::from_fn(|d| g.f32(-0.7, 1.7) * b[d][d])).collect();
        if g.chance(0.3) {
            // On grid points and on the box edge.
            x[0] = [0.0; 3];
            x[n - 1] = [b[0][0], b[1][1], b[2][2]];
        }
        let mut q: Vec<f32> = (0..n).map(|_| g.f32(-1.0, 1.0)).collect();
        if g.chance(0.3) {
            q[g.below(n as u64) as usize] = 0.0;
        }
        Self { grid, order, b, x, q, beta: g.f32(1.0, 4.0) }
    }

    fn input(&self) -> PmeInput<'_> {
        PmeInput {
            grid: self.grid,
            order: self.order,
            box_: self.b,
            beta: self.beta,
            epsilon_r: 1.0,
            x: &self.x,
            coefficient: &self.q,
        }
    }
}

fn complex(v: &[[f32; 2]]) -> Vec<Complex> {
    v.iter().map(|&[re, im]| Complex { re, im }).collect()
}

fn flat(v: &[Complex]) -> Vec<f32> {
    v.iter().flat_map(|c| [c.re, c.im]).collect()
}

/// Half the sum of charge times potential, from the grids of GROMACS.
fn energy_from_grids(s: &oracle::Stages) -> f64 {
    // The solver leaves the wave zero alone, so the potential has a constant part.
    let potential = s.potential_grid.iter().map(|&v| f64::from(v));
    let mean = potential.clone().sum::<f64>() / potential.len() as f64;
    let charge = s.charge_grid.iter().map(|&q| f64::from(q));
    0.5 * charge.zip(potential).map(|(q, v)| q * (v - mean)).sum::<f64>()
}

#[derive(Default, Debug)]
struct Worst {
    fft: f64,
    solve: f64,
    backward: f64,
    energy: f64,
    virial: f64,
    /// Ours and GROMACS's energy against half the sum of charge times potential.
    energy_from_grids: [f64; 2],
}

#[test]
fn every_step_of_coulomb_pme_agrees() {
    let mut g = Gen::new(0x3901);
    let mut worst = Worst::default();
    let (mut spline_values, mut grid_values, mut spread_simd, mut gather_simd) = (0, 0, 0.0, 0.0);
    for round in 0..400 {
        let s = System::random(&mut g, &[3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        let theirs = oracle::pme_stages(&s.input()).unwrap();
        let cell = UnitCell::new(&s.b).unwrap();
        let scalar = !(4..=5).contains(&s.order);

        let team = Team::new(2).unwrap();
        let splines = Splines::new(&s.x, &cell, s.grid, s.order, &team).unwrap();
        let index: Vec<[i32; 3]> = splines.index.iter().map(|i| i.map(|v| v as i32)).collect();
        assert_eq!(index, theirs.index, "round {round}");
        assert_eq!(bits(&splines.theta.concat()), bits(&theirs.theta), "round {round}");
        assert_eq!(bits(&splines.dtheta.concat()), bits(&theirs.dtheta), "round {round}");
        spline_values += 2 * theirs.theta.len();

        let charges = grid::spread(&splines, &s.q, s.grid).unwrap();
        if scalar {
            assert_eq!(bits(&charges), bits(&theirs.charge_grid), "round {round}");
            grid_values += charges.len();
        } else {
            spread_simd = f64::max(spread_simd, relative(&charges, &theirs.charge_grid));
        }

        // Every later step starts from GROMACS's result of the one before.
        let fft = FastFft::new(s.grid).unwrap();
        let mut ours = vec![Complex::default(); fft.complex_len()];
        fft.forward(&theirs.charge_grid, &mut ours).unwrap();
        let before: Vec<f32> = theirs.before.concat();
        worst.fft = worst.fft.max(relative(&flat(&ours), &before));

        let moduli = grid::bspline_moduli(s.grid, s.order).unwrap();
        let mut k = complex(&theirs.before);
        let out = solve_coulomb(&mut k, s.grid, &moduli, &cell, s.beta, 1.0, true, &team);
        let out = out.unwrap().unwrap();
        let after: Vec<f32> = theirs.after.concat();
        worst.solve = worst.solve.max(relative(&flat(&k), &after));
        let energy = f64::from(theirs.result.energy);
        let from_grids = energy_from_grids(&theirs);
        // On even grids the highest wave of a triclinic box has no conjugate; the transform
        // drops the imaginary part that is left.
        let triclinic = s.b[1][0] != 0.0 || s.b[2][0] != 0.0 || s.b[2][1] != 0.0;
        let exact = !triclinic || s.grid.iter().all(|n| n % 2 == 1);
        for (w, e) in worst.energy_from_grids.iter_mut().zip([out.energy, energy]).filter(|_| exact)
        {
            *w = w.max((e - from_grids).abs() / from_grids.abs());
        }
        worst.energy = worst.energy.max((out.energy - energy).abs() / energy.abs());
        for (a, b) in out.virial.iter().flatten().zip(theirs.result.virial.iter().flatten()) {
            worst.virial = worst.virial.max((a - f64::from(*b)).abs() / energy.abs());
        }
        // The same without energy.
        let mut again = complex(&theirs.before);
        let none =
            solve_coulomb(&mut again, s.grid, &moduli, &cell, s.beta, 1.0, false, &team).unwrap();
        assert!(none.is_none() && again == k);

        let mut potential = vec![0.0; fft.real_len()];
        fft.backward(&complex(&theirs.after), &mut potential).unwrap();
        worst.backward = worst.backward.max(relative(&potential, &theirs.potential_grid));

        let mut f = vec![[0.0; 3]; s.x.len()];
        grid::gather(&splines, &s.q, &theirs.potential_grid, s.grid, &cell, 1.0, &mut f, &team)
            .unwrap();
        let (f, want) = (f.concat(), theirs.result.f.concat());
        if scalar {
            assert_eq!(bits(&f), bits(&want), "round {round}");
        } else {
            let d = force_difference(&f, &want, theirs.result.energy, &s);
            gather_simd = f64::max(gather_simd, d);
        }
    }
    println!(
        "PME steps: {spline_values} spline values and {grid_values} grid values identical; \
         {worst:?}; orders 4 and 5 with SIMD: spreading {spread_simd:.1e}, gathering \
         {gather_simd:.1e}"
    );
    assert!(worst.fft < 5e-7 && worst.backward < 5e-7 && worst.solve < 5e-7, "{worst:?}");
    assert!(
        worst.energy_from_grids[0] < 5e-7 && worst.energy < 1.5e-5 && worst.virial < 5e-6,
        "{worst:?}"
    );
    assert!(spread_simd < 2e-7 && gather_simd < 5e-7);
}

fn compare(ours: &MeshOutput, f: &[RVec], theirs: &oracle::MeshResult, s: &System) -> [f64; 3] {
    let energy = f64::from(theirs.energy);
    let virial = ours
        .virial
        .iter()
        .flatten()
        .zip(theirs.virial.iter().flatten())
        .map(|(a, b)| (a - f64::from(*b)).abs())
        .fold(0.0, f64::max);
    [
        (ours.energy - energy).abs() / energy.abs(),
        virial / energy.abs(),
        force_difference(&f.concat(), &theirs.f.concat(), theirs.energy, s),
    ]
}

#[test]
fn whole_pme_agrees_for_coulomb_and_lennard_jones() {
    let mut g = Gen::new(0x3902);
    let mut worst = [[0.0_f64; 3]; 4];
    for _ in 0..150 {
        let s = System::random(&mut g, &[3, 4, 5, 6, 8]);
        let pme = Pme::new(s.grid, s.order).unwrap();
        let p3m = Pme::p3m(s.grid, s.order).unwrap();
        let atoms = pme.place(&s.x, &s.b).unwrap();
        let types: Vec<(f32, f32)> = (0..s.x.len())
            .map(|_| match g.below(4) {
                0 => lj_coefficients(0.0, 0.0),
                _ => lj_coefficients(g.f32(1e-3, 2e-2), g.f32(1e-6, 3e-5)),
            })
            .collect();
        let (c6, sigma): (Vec<f32>, Vec<f32>) = types.into_iter().unzip();
        if c6.iter().all(|c| *c == 0.0) {
            continue;
        }
        for (kind, worst) in worst.iter_mut().enumerate() {
            let mut f = vec![[0.0; 3]; s.x.len()];
            let epsilon_r = g.pick(&[1.0, 1.0, 2.5, 80.0]);
            let (out, theirs) = match kind {
                0 => (
                    pme.coulomb(&atoms, &s.q, s.beta, epsilon_r, true, 1.0, &mut f),
                    oracle::pme_do(&PmeInput { epsilon_r, ..s.input() }, MeshKind::Coulomb),
                ),
                1 => (
                    pme.lennard_jones_geometric(&atoms, &c6, s.beta, true, 1.0, &mut f),
                    oracle::pme_do(
                        &PmeInput { coefficient: &c6, ..s.input() },
                        MeshKind::Geometric,
                    ),
                ),
                3 => (
                    p3m.coulomb(&atoms, &s.q, s.beta, epsilon_r, true, 1.0, &mut f),
                    oracle::pme_do(&PmeInput { epsilon_r, ..s.input() }, MeshKind::P3m),
                ),
                _ => (
                    pme.lennard_jones_lorentz_berthelot(
                        &atoms, &c6, &sigma, s.beta, true, 1.0, &mut f,
                    ),
                    oracle::pme_do(
                        &PmeInput { coefficient: &c6, ..s.input() },
                        MeshKind::LorentzBerthelot(&sigma),
                    ),
                ),
            };
            let d = compare(&out.unwrap().unwrap(), &f, &theirs.unwrap(), &s);
            (0..3).for_each(|i| worst[i] = worst[i].max(d[i]));
        }
    }
    println!("whole PME, relative differences of energy, virial, forces: {worst:?}");
    for w in worst {
        assert!(w[0] < 1.5e-5 && w[1] < 5e-6 && w[2] < 2e-6, "{worst:?}");
    }
}

#[test]
fn p3m_moduli_are_identical() {
    let mut g = Gen::new(0x3904);
    let mut values = 0;
    for order in 3..=8 {
        for round in 0..200 {
            let least = 2 * (order - 1);
            let n =
                std::array::from_fn(
                    |d| if d == 0 { least + round } else { g.int(14, 400) as usize },
                );
            let ours = grid::p3m_moduli(n, order).unwrap();
            let theirs = oracle::p3m_moduli(n, order).unwrap();
            assert_eq!(bits(&ours.concat()), bits(&theirs.concat()), "{n:?}, order {order}");
            values += ours.concat().len();
        }
    }
    assert!(grid::p3m_moduli([32; 3], 9).is_err() && oracle::p3m_moduli([32; 3], 9).is_err());
    println!("{values} P3M moduli identical");
}

#[test]
fn plain_ewald_and_corrections_are_identical() {
    let mut g = Gen::new(0x3903);
    let mut values = 0;
    for round in 0..300 {
        let mut s = System::random(&mut g, &[4]);
        s.b = boxes::rectangular(g.f32(1.0, 5.0), g.f32(1.0, 5.0), g.f32(1.0, 5.0));
        s.grid = std::array::from_fn(|_| g.int(1, 7) as usize);
        let epsilon_r = g.pick(&[1.0_f32, 2.5]);
        let qsum: f64 = s.q.iter().map(|&q| f64::from(q)).sum();
        let input = PmeInput { epsilon_r, ..s.input() };
        let (theirs, net) = oracle::ewald(&input, qsum).unwrap();
        let mut f = vec![[0.0; 3]; s.x.len()];
        let (energy, virial) =
            ewald::ewald_reciprocal(&s.x, &s.q, &s.b, s.grid, s.beta, epsilon_r, &mut f).unwrap();
        assert_eq!(energy.to_bits(), theirs.energy.to_bits(), "round {round}");
        assert_eq!(bits(&virial.concat()), bits(&theirs.virial.concat()), "round {round}");
        assert_eq!(bits(&f.concat()), bits(&theirs.f.concat()), "round {round}");
        let (e, v) = ewald::charge_correction(qsum, &s.b, s.beta, epsilon_r).unwrap();
        assert_eq!(bits(&[e, v]), bits(&net), "round {round}");

        let slab = g.chance(0.5);
        let settings = DipoleSettings {
            geometry: if slab { Geometry::ThreeDC } else { Geometry::ThreeD },
            epsilon_r,
            epsilon_surface: g.pick(&[0.0, 1.0, 78.0]),
            wall_scale: g.pick(&[None, Some(1.0), Some(3.0), Some(2.7)]),
        };
        let mu: RVec = std::array::from_fn(|d| {
            let m: f64 = s.x.iter().zip(&s.q).map(|(x, q)| f64::from(x[d] * q)).sum();
            (m * ENM2DEBYE) as f32
        });
        // Upstream ignores a net charge of up to 1e-4.
        let qsum = g.pick(&[qsum, 0.0, 9e-5, 2e-4, -5e-3]);
        let mut f = vec![[0.0; 3]; s.x.len()];
        let (e, v) =
            ewald::dipole_correction(&s.x, &s.q, qsum, mu, &s.b, &settings, &mut f).unwrap();
        let (e2, v2, f2) = oracle::ewald_dipole(
            &input,
            slab,
            settings.epsilon_surface,
            settings.wall_scale,
            qsum,
            mu,
        )
        .unwrap();
        assert_eq!(e.to_bits(), e2.to_bits(), "round {round} {settings:?}");
        assert_eq!(v, v2, "round {round} {settings:?}");
        assert_eq!(f, f2, "round {round} {settings:?}");
        values += 16 + 6 * f.len();
    }
    println!("plain Ewald and corrections: {values} values identical");
}

/// The same with two states, bit for bit.
#[test]
fn perturbed_ewald_is_identical() {
    let mut g = Gen::new(0x3904);
    let mut values = 0;
    for round in 0..300 {
        let mut s = System::random(&mut g, &[4]);
        s.b = boxes::rectangular(g.f32(1.0, 5.0), g.f32(1.0, 5.0), g.f32(1.0, 5.0));
        s.grid = std::array::from_fn(|_| g.int(1, 7) as usize);
        let epsilon_r = g.pick(&[1.0_f32, 2.5]);
        let charge_b: Vec<f32> =
            s.q.iter().map(|&q| if g.chance(0.5) { q } else { g.f32(-1.0, 1.0) }).collect();
        let lambda = g.pick(&[0.0, 0.25, 0.7, 1.0]);
        let charge = [&s.q[..], &charge_b];
        let slab = g.chance(0.7);
        let dipole = charge.map(|q| {
            std::array::from_fn(|d| {
                let m: f64 = s.x.iter().zip(q).map(|(x, q)| f64::from(x[d] * q)).sum();
                (m * ENM2DEBYE) as f32
            })
        });
        let sum = |q: &[f32]| q.iter().map(|&q| f64::from(q)).sum::<f64>();
        let qsum = charge.map(|q| g.pick(&[sum(q), 0.0, 9e-5, 2e-4]));
        let epsilon_surface = g.pick(&[0.0, 1.0, 78.0]);
        let wall_scale = g.pick(&[None, Some(1.0), Some(3.0), Some(2.7)]);
        let perturbation = EwaldPerturbation {
            charge_b: &charge_b,
            lambda,
            qsum,
            dipole,
            slab,
            epsilon_surface,
            wall_scale,
        };
        let mut long = s.b;
        long[2][2] *= wall_scale.unwrap_or(1.0);
        let input = PmeInput { epsilon_r, ..s.input() };
        let ([sum, net, surface], [f, f_surface]) =
            oracle::ewald_perturbed(&input, &perturbation).unwrap();
        let n = s.x.len();
        let mut ours = vec![[0.0; 3]; n];
        let (e, dvdl, v) = ewald::ewald_reciprocal_perturbed(
            &s.x, charge, lambda, &long, s.grid, s.beta, epsilon_r, &mut ours,
        )
        .unwrap();
        assert_eq!(bits(&[e, 0.0 + dvdl]), bits(&[sum.0, sum.1]), "round {round}");
        assert_eq!(bits(&v.concat()), bits(&sum.2.concat()), "round {round}");
        assert_eq!(bits(&ours.concat()), bits(&f.concat()), "round {round}");
        let (e, dvdl, v) =
            ewald::charge_correction_perturbed(qsum, lambda, &s.b, s.beta, epsilon_r).unwrap();
        // Upstream adds dV/dλ to zero, which has no sign then.
        assert_eq!(bits(&[e, 0.0 + dvdl, v]), bits(&[net.0, net.1, net.2[0][0]]), "round {round}");
        let geometry = if slab { Geometry::ThreeDC } else { Geometry::ThreeD };
        let settings = DipoleSettings { geometry, epsilon_r, epsilon_surface, wall_scale };
        let mut ours = vec![[0.0; 3]; n];
        let (e, dvdl, v) = ewald::dipole_correction_perturbed(
            &s.x, charge, qsum, dipole, lambda, &s.b, &settings, &mut ours,
        )
        .unwrap();
        assert_eq!((e, dvdl), (surface.0, surface.1), "round {round} {settings:?}");
        assert_eq!(v, std::array::from_fn(|d| surface.2[d][d]), "round {round} {settings:?}");
        assert_eq!(ours, f_surface, "round {round} {settings:?}");
        values += 19 + 6 * n;
    }
    println!("perturbed Ewald and corrections: {values} values identical");
}

/// GROMACS adds the energy of the whole grid in single precision. On the 104³ points of
/// villin small terms get lost and it is off by 4e-4; the port adds in double (F-48).
#[test]
fn energy_of_a_large_grid() {
    let path = gmx_testkit::refdata::path("mdrun/villin-pme.tpr");
    let tpr = gmx_io::tpr::read(&std::fs::read(path).unwrap()).unwrap();
    let ir = tpr.ir.unwrap();
    let mut x = tpr.state.x.unwrap();
    let b = tpr.state.box_;
    gmx_core::pbc::put_atoms_in_box(gmx_core::pbc::PbcType::Xyz, &b, &mut x, None).unwrap();
    let q: Vec<f32> = tpr.mtop.unwrap().atoms().map(|a| a.atom.q).collect();
    let input = PmeInput {
        grid: [ir.nkx, ir.nky, ir.nkz].map(|n| n as usize),
        order: ir.pme_order as usize,
        box_: b,
        beta: 3.470459,
        epsilon_r: 1.0,
        x: &x,
        coefficient: &q,
    };
    let theirs = oracle::pme_stages(&input).unwrap();
    let from_grids = energy_from_grids(&theirs);
    let pme = Pme::new(input.grid, input.order).unwrap();
    let mut f = vec![[0.0; 3]; x.len()];
    let atoms = pme.place(&x, &b).unwrap();
    let ours = pme.coulomb(&atoms, &q, input.beta, 1.0, true, 1.0, &mut f).unwrap().unwrap();
    println!(
        "villin, {:?} points: {:.3} from the grids of GROMACS, its own sum {:.3}, port {:.3}",
        input.grid, from_grids, theirs.result.energy, ours.energy
    );
    assert!((ours.energy / from_grids - 1.0).abs() < 2e-6);
    let off = f64::from(theirs.result.energy) / from_grids - 1.0;
    assert!((1e-5..1e-3).contains(&off.abs()), "{off}");
}
