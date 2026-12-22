// SPDX-License-Identifier: LGPL-2.1-or-later
//! Free-energy perturbation: derivatives, energies at other λ, and the end states. The
//! comparison with `gmx mdrun` is in `runs.rs`.
#![allow(clippy::unwrap_used, clippy::panic)]

use gmx_core::{GmxError, RVec};
use gmx_integrate::energy::data::{EnergyData, LambdaComponent};
use gmx_integrate::forces::{ForceCalculator, ForceStep, StepForces};
use gmx_integrate::lambda::{Lambdas, current_lambdas, initial_lambdas};
use gmx_io::tpr::{self, FepVals, InputRec, Tpr};
use gmx_io::trr;
use gmx_testkit::{Gen, refdata};
use gmx_topology::{IParams, InteractionFunction as F, Mtop};

const ALL: ForceStep = ForceStep { search: true, virial: true, energy: true };

/// The components in the potential energy.
const COMPONENTS: [LambdaComponent; 5] = [
    LambdaComponent::Fep,
    LambdaComponent::Coulomb,
    LambdaComponent::VanDerWaals,
    LambdaComponent::Bonded,
    LambdaComponent::Restraint,
];

/// Runs with every kind of perturbation: charges and types with soft core and without, a net
/// charge, LJ-PME, bonded interactions, restraints, and a molecule with its interactions.
const SYSTEMS: [&str; 11] = [
    "fep-together",
    "fep-intramol",
    "fep-net-charge",
    "fep-relative",
    "fep-restraints",
    "fep-posres",
    "fep-gapsys",
    "fep-linear",
    "fep-ljpme",
    "fep-cmap",
    PLAIN_EWALD,
];

/// Not from a file: `gmx grompp` refuses free-energy perturbation with plain Ewald.
const PLAIN_EWALD: &str = "plain Ewald";

/// The run that a system is taken from.
fn source(name: &str) -> &str {
    // Plain Ewald needs a rectangular box.
    if name == PLAIN_EWALD { "fep-cmap" } else { name }
}

fn load(name: &str) -> Tpr {
    let mut tpr = tpr::read_file(refdata::path(&format!("runs/{}.tpr", source(name)))).unwrap();
    if name == PLAIN_EWALD {
        let ir = tpr.ir.as_mut().unwrap();
        ir.coulombtype = 4;
        (ir.nkx, ir.nky, ir.nkz) = (8, 8, 8);
        // With a net charge in state B.
        let atoms = &mut tpr.mtop.as_mut().unwrap().moltype[0].atoms.atom;
        for atom in atoms.iter_mut().skip(3).step_by(4) {
            atom.q_b = 0.1 - 0.5 * atom.q;
        }
    }
    tpr
}

/// The first step at some λ: potential energy, dV/dλ of each component, all energies and
/// the forces.
struct Step {
    potential: f64,
    dvdl: [f64; 7],
    energies: EnergyData,
    f: Vec<RVec>,
}

/// The atoms after 20 steps.
fn positions(name: &str) -> Vec<RVec> {
    let frames = trr::read_file(&refdata::path(&format!("runs/{}.trr", source(name)))).unwrap();
    frames.last().unwrap().x.as_ref().unwrap().to_f32()
}

fn step(ir: &InputRec, mtop: &Mtop, tpr: &Tpr, x: &[RVec], lambda: Option<&Lambdas>) -> Step {
    let mut c = ForceCalculator::new(ir, mtop, x).unwrap();
    if let Some(lambda) = lambda {
        c.set_lambda(lambda);
    }
    let mut e = EnergyData::new(c.num_energy_groups(), c.num_foreign_lambda());
    let mut out = StepForces::default();
    c.calculate(ALL, 0.0, &tpr.state.box_, &mut x.to_vec(), None, &mut e, &mut out).unwrap();
    Step {
        // More digits than the term for the potential energy has.
        potential: e.term[..F::PotentialEnergy.index()].iter().map(|&e| f64::from(e)).sum(),
        dvdl: std::array::from_fn(|i| e.dvdl_linear[i] + e.dvdl_nonlinear[i]),
        energies: e,
        f: out.f,
    }
}

fn close(a: f64, b: f64, bound: f64, what: &str) {
    println!("{what}: {a} {b}");
    assert!((a - b).abs() <= bound, "{what}: {a} {b}, bound {bound}");
}

/// dV/dλ is the slope of the energy, for each component on its own.
#[test]
fn the_derivative_is_the_slope_of_the_energy() {
    for name in SYSTEMS {
        let tpr = load(name);
        let (ir, mtop) = (tpr.ir.as_ref().unwrap(), tpr.mtop.as_ref().unwrap());
        let x = positions(name);
        let at = |lambda: &Lambdas| step(ir, mtop, &tpr, &x, Some(lambda));
        let middle: Lambdas = [0.4, 0.4, 0.35, 0.45, 0.4, 0.55, 0.4];
        let here = at(&middle);
        let mut perturbed = 0;
        for component in COMPONENTS.map(|c| c as usize) {
            let slope = |h: f32| {
                let [up, down] = [h, -h].map(|h| {
                    let mut lambda = middle;
                    lambda[component] += h;
                    at(&lambda).potential
                });
                (up - down) / (2.0 * f64::from(h))
            };
            // Without the third derivative; single precision allows no smaller steps.
            let want = (4.0 * slope(0.02) - slope(0.04)) / 3.0;
            let what = format!("{name}, component {component}");
            close(here.dvdl[component], want, 0.05 + 2e-3 * want.abs(), &what);
            perturbed += usize::from(want.abs() > 0.4);
        }
        assert!(perturbed > 0, "{name}");
    }
}

/// The energies at the λ of the other states are those of a step there.
#[test]
fn energies_at_other_lambdas_are_those_of_a_step_there() {
    for name in SYSTEMS {
        let tpr = load(name);
        let (ir, mtop) = (tpr.ir.as_ref().unwrap(), tpr.mtop.as_ref().unwrap());
        let x = positions(name);
        let fep = &ir.fepvals;
        let start = initial_lambdas(fep).unwrap();
        let mut here = step(ir, mtop, &tpr, &x, None);
        here.energies.sum_potential(&start, Some(fep)).unwrap();
        let (_, slopes) = here.energies.foreign.terms(fep).unwrap();
        let n = fep.all_lambda[0].len();
        for i in 0..n {
            let lambda: Lambdas = std::array::from_fn(|c| fep.all_lambda[c][i] as f32);
            let there = step(ir, mtop, &tpr, &x, Some(&lambda));
            // dV/dλ along the path: of the components that change to a neighbour.
            let slope: f64 = (0..7)
                .map(|c| {
                    let path = &fep.all_lambda[c];
                    let neighbours = [i.checked_sub(1), Some(i + 1).filter(|&j| j < n)];
                    let changed: Vec<bool> =
                        neighbours.iter().flatten().map(|&j| path[j] != path[i]).collect();
                    let share = changed.iter().filter(|&&c| c).count() as f64;
                    there.dvdl[c] * share / changed.len() as f64
                })
                .sum();
            close(slopes[i], slope, 3e-3 + 2e-5 * slope.abs(), &format!("{name}, slope {i}"));
            let difference = here.energies.foreign.delta_h(i);
            let want = there.potential - here.potential;
            // Of energies of up to 3000 kJ/mol in single precision.
            close(difference, want, 3e-3 + 2e-5 * want.abs(), &format!("{name}, state {i}"));
        }
    }
}

/// The forces are derivatives of the energy, also those on perturbed atoms.
#[test]
fn forces_are_derivatives_at_every_lambda() {
    for name in SYSTEMS {
        let tpr = load(name);
        let (ir, mtop) = (tpr.ir.as_ref().unwrap(), tpr.mtop.as_ref().unwrap());
        let x = positions(name);
        let mut g = Gen::new(0x5e1f);
        let perturbed: Vec<usize> = mtop
            .atoms()
            .enumerate()
            .filter(|(_, a)| a.atom.q != a.atom.q_b || a.atom.type_ != a.atom.type_b)
            .map(|(i, _)| i)
            .collect();
        // Without perturbed atoms it is the bonded terms of the molecule.
        let moved: Vec<usize> =
            if perturbed.is_empty() { (0..9).collect() } else { perturbed.clone() };
        for lambda in [[0.3; 7], [0.8; 7]] {
            let f = step(ir, mtop, &tpr, &x, Some(&lambda)).f;
            for _ in 0..3 {
                let along: Vec<RVec> = moved.iter().map(|_| g.point(-1.0, 1.0)).collect();
                let energy = |h: f32| {
                    let mut x = x.clone();
                    for (&i, along) in moved.iter().zip(&along) {
                        (0..3).for_each(|d| x[i][d] += h * along[d]);
                    }
                    step(ir, mtop, &tpr, &x, Some(&lambda)).potential
                };
                let slope = |h: f32| (energy(h) - energy(-h)) / (2.0 * f64::from(h));
                let want = (4.0 * slope(5e-4) - slope(1e-3)) / 3.0;
                let force: f64 = moved
                    .iter()
                    .zip(&along)
                    .flat_map(|(&i, along)| (0..3).map(move |d| (i, d, along[d])))
                    .map(|(i, d, along)| -f64::from(f[i][d]) * f64::from(along))
                    .sum();
                close(force, want, 8.0 + 4e-3 * want.abs(), &format!("{name}, λ {}", lambda[0]));
            }
        }
    }
}

/// A topology without perturbation, in state A or B.
fn end_state(mtop: &Mtop, state_b: bool) -> Mtop {
    let mut out = mtop.clone();
    for atom in out.moltype.iter_mut().flat_map(|m| &mut m.atoms.atom) {
        if state_b {
            (atom.m, atom.q, atom.type_) = (atom.m_b, atom.q_b, atom.type_b);
        }
        (atom.m_b, atom.q_b, atom.type_b) = (atom.m, atom.q, atom.type_);
    }
    let end = |a: &mut f32, b: &mut f32| if state_b { *a = *b } else { *b = *a };
    for params in &mut out.ffparams.iparams {
        match params {
            IParams::Harmonic { r_a, kr_a, r_b, kr_b } => {
                end(r_a, r_b);
                end(kr_a, kr_b);
            }
            IParams::Restraint { low_a, up1_a, up2_a, k_a, low_b, up1_b, up2_b, k_b } => {
                end(low_a, low_b);
                end(up1_a, up1_b);
                end(up2_a, up2_b);
                end(k_a, k_b);
            }
            IParams::Lj14 { c6_a, c12_a, c6_b, c12_b } => {
                end(c6_a, c6_b);
                end(c12_a, c12_b);
            }
            IParams::ProperDihedral { phi_a, cp_a, phi_b, cp_b, .. } => {
                end(phi_a, phi_b);
                end(cp_a, cp_b);
            }
            IParams::RyckaertBellemans { rbc_a, rbc_b } => {
                rbc_a.iter_mut().zip(rbc_b).for_each(|(a, b)| end(a, b));
            }
            IParams::DihedralRestraint { phi_a, dphi_a, kfac_a, phi_b, dphi_b, kfac_b } => {
                end(phi_a, phi_b);
                end(dphi_a, dphi_b);
                end(kfac_a, kfac_b);
            }
            IParams::Cmap { cmap_a, cmap_b } => {
                if state_b {
                    *cmap_a = *cmap_b
                } else {
                    *cmap_b = *cmap_a
                }
            }
            _ => {}
        }
    }
    out
}

/// At λ of 0 and 1 the energies and forces are those of the end states without perturbation,
/// computed by the kernel for all other atoms.
#[test]
fn the_end_states_are_systems_without_perturbation() {
    // Not the one with position restraints, whose two states are in a list of the topology.
    for name in SYSTEMS.into_iter().filter(|&name| name != "fep-posres") {
        let tpr = load(name);
        let (ir, mtop) = (tpr.ir.as_ref().unwrap(), tpr.mtop.as_ref().unwrap());
        let x = positions(name);
        for (lambda, state_b) in [([0.0; 7], false), ([1.0; 7], true)] {
            let perturbed = step(ir, mtop, &tpr, &x, Some(&lambda));
            let plain = InputRec { efep: 0, ..ir.clone() };
            let plain = step(&plain, &end_state(mtop, state_b), &tpr, &x, None);
            let what = format!("{name}, λ {}", lambda[0]);
            close(perturbed.potential, plain.potential, 0.02, &what);
            let largest = plain.f.iter().flatten().fold(0.0_f32, |m, f| m.max(f.abs()));
            for (a, b) in perturbed.f.iter().flatten().zip(plain.f.iter().flatten()) {
                assert!((a - b).abs() < 1e-5 * largest, "{what}: {a} {b}, largest {largest}");
            }
        }
    }
}

/// The grid acts on excluded pairs at every distance, so that all of them must be in the list.
#[test]
fn a_decoupled_molecule_must_fit_into_the_list_radius() {
    let result = |name: &str, moved: f32| {
        let tpr = load(name);
        let (ir, mtop) = (tpr.ir.as_ref().unwrap(), tpr.mtop.as_ref().unwrap());
        let mut x = positions(name);
        x[1][0] += moved;
        let mut c = ForceCalculator::new(ir, mtop, &x).unwrap();
        let mut e = EnergyData::new(c.num_energy_groups(), c.num_foreign_lambda());
        c.calculate(ALL, 0.0, &tpr.state.box_, &mut x, None, &mut e, &mut StepForces::default())
    };
    assert!(result("fep-together", 0.1).is_ok());
    // The list has a little more than its radius of 1.05 nm, as upstream.
    assert!(result("fep-together", 1.05).is_ok());
    let error = result("fep-together", 1.4).unwrap_err();
    assert!(matches!(&error, GmxError::InconsistentInput(e) if e.contains("beyond the pair-list")));
    // With a reaction field the kernel itself refuses pairs beyond the cut-off.
    assert!(result("fep-linear", 0.1).is_ok());
    let error = result("fep-linear", 1.07).unwrap_err().to_string();
    assert!(error.contains("not allowed with reaction-field"), "{error}");
}

/// Slow growth goes along the states and stops at their ends.
#[test]
fn slow_growth_follows_the_states() {
    let mut fep = FepVals {
        init_fep_state: 1,
        init_lambda_without_states: -1.0,
        delta_lambda: 0.1,
        n_lambda: 3,
        all_lambda: std::array::from_fn(|c| {
            if c == 2 { vec![0.0, 1.0, 1.0] } else { vec![0.0, 0.0, 1.0] }
        }),
        ..FepVals::default()
    };
    // Half way there is state 1; from there on only the other components change.
    let near = |step: i64, fep: &FepVals, coulomb: f32, other: f32| {
        let lambda = current_lambdas(step, fep, -1).unwrap();
        assert!(
            (lambda[2] - coulomb).abs() < 1e-6 && (lambda[3] - other).abs() < 1e-6,
            "{lambda:?}"
        );
    };
    near(0, &fep, 1.0, 0.0);
    near(1, &fep, 1.0, 0.2);
    near(5, &fep, 1.0, 1.0);
    near(500, &fep, 1.0, 1.0);
    fep.delta_lambda = -0.1;
    near(1, &fep, 0.8, 0.0);
    near(500, &fep, 0.0, 0.0);
    assert_eq!(initial_lambdas(&fep).unwrap(), [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    // States that do not exist, and components of another length.
    fep.delta_lambda = 0.0;
    assert!(current_lambdas(0, &fep, 3).is_err());
    fep.init_fep_state = 3;
    assert!(initial_lambdas(&fep).is_err() && current_lambdas(0, &fep, -1).is_err());
    fep.delta_lambda = 0.1;
    fep.all_lambda[4].pop();
    assert!(current_lambdas(0, &fep, -1).is_err());
    // Without states all components are the same, from a start of its own.
    let single = FepVals {
        init_fep_state: -1,
        init_lambda_without_states: 0.25,
        delta_lambda: 0.5,
        ..FepVals::default()
    };
    assert_eq!(initial_lambdas(&single).unwrap(), [0.25; 7]);
    assert_eq!(current_lambdas(3, &single, -1).unwrap(), [1.75; 7]);
}
