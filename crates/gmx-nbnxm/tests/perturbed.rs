// SPDX-License-Identifier: LGPL-2.1-or-later
//! The kernel for perturbed pairs: upstream's reference data, and properties that need no
//! C++. The bitwise comparison is `gmx-oracle/tests/differential_perturbed.rs`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS, PbcType, calc_shifts};
use gmx_core::softcore::{SoftCoreParameters, SoftcoreType};
use gmx_core::units::ONE_4PI_EPS0;
use gmx_core::{GmxError, RVec};
use gmx_nbnxm::constants::{
    CoulombType, InteractionConstants, LjPmeCombination, Modifier, NonbondedSettings, VdwType,
    ewald_coeff_lj, ewald_coeff_q, lj_pme_grid_parameters, nonbonded_parameters,
};
use gmx_nbnxm::kernel_ref::{KernelAtoms, KernelOutput, LjParameters, ReferenceKernel};
use gmx_nbnxm::pairlist::{
    SearchAtoms, add_distant_exclusions, atom_pair_list, num_perturbed_exclusions,
    perturbed_list_radius, take_perturbed_pairs,
};
use gmx_nbnxm::perturbed::{
    NonbondedLambda, PerturbedAtoms, PerturbedI, PerturbedJ, PerturbedKernel, PerturbedList,
    PerturbedOutput, PerturbedWork,
};
use gmx_nbnxm::tables::EwaldTables;
use gmx_testkit::{Gen, boxes, refdata};
use gmx_topology::{IParams, ListOfLists};

const ALL: PerturbedWork = PerturbedWork { forces: true, shift_forces: true, energy: true };
const SOFT_CORES: [SoftcoreType; 2] = [SoftcoreType::Beutler, SoftcoreType::Gapsys];

fn settings(coulomb_type: CoulombType, vdw_type: VdwType, m: Modifier) -> NonbondedSettings {
    NonbondedSettings {
        coulomb_type,
        coulomb_modifier: Modifier::PotentialShift,
        rcoulomb: 1.0,
        epsilon_r: 1.0,
        epsilon_rf: 0.0,
        ewald_rtol: 1e-5,
        vdw_type,
        vdw_modifier: m,
        rvdw: 1.0,
        rvdw_switch: 0.8,
        ewald_rtol_lj: 1e-3,
    }
}

fn soft_core(softcore_type: SoftcoreType, alpha: f32, coulomb: bool) -> SoftCoreParameters {
    SoftCoreParameters {
        alpha_vdw: alpha,
        alpha_coulomb: if coulomb { alpha } else { 0.0 },
        lambda_power: 1,
        sigma6_with_invalid_sigma: 0.3_f32.powi(6),
        sigma6_minimum: if coulomb { 0.3_f32.powi(6) } else { 0.0 },
        softcore_type,
        gapsys_scale_linpoint_vdw: alpha,
        gapsys_scale_linpoint_coul: alpha,
        gapsys_sigma6_vdw: 0.3_f32.powi(6),
    }
}

/// `nbnxm/tests/freeenergykernel.cpp`: one atom with four others, of which one is itself.
#[test]
fn upstream_reference_data() {
    let lj = IParams::Lj { c6: 0.001_458, c12: 1.006_288_2e-6 };
    let none = IParams::Lj { c6: 0.0, c12: 0.0 };
    let iparams = [lj, none, lj, none, none, none, lj, none, lj];
    let matrix = LjParameters::new(nonbonded_parameters(3, true, &iparams).unwrap(), None).unwrap();
    let grid = lj_pme_grid_parameters(3, true, &iparams, LjPmeCombination::Geometric).unwrap();
    let list = PerturbedList {
        i: vec![PerturbedI { atom: 0, shift: 0, energy_pair: 0, j_start: 0, j_end: 4 }],
        j: (0..4).map(|atom| PerturbedJ { atom, interacts: atom > 0 }).collect(),
    };
    let far = [[1.0, 1.0, 1.0], [1.1, 1.15, 1.2], [0.9, 0.85, 0.8], [1.1, 1.15, 0.8]];
    let mut near = far;
    near[1] = [1.014, 1.005, 1.008];

    let mut files = 0;
    let mut check = |name: String, sc: SoftcoreType, form: usize, x: &[RVec], l, alpha, coul| {
        let (coulomb, vdw, modifier) = [
            (CoulombType::Cut, VdwType::Cut, Modifier::None),
            (CoulombType::Cut, VdwType::Cut, Modifier::PotentialSwitch),
            (CoulombType::Ewald, VdwType::Pme, Modifier::None),
        ][form];
        let mut ic = InteractionConstants::new(&settings(coulomb, vdw, modifier)).unwrap();
        // The constants upstream's test sets.
        ic.coulomb.epsfac = (ONE_4PI_EPS0 * 0.25) as f32;
        (ic.coulomb.rf_coefficient, ic.coulomb.rf_shift) = (0.0, 1.0);
        ic.coulomb.ewald_coeff = ewald_coeff_q(1.0, 1e-5).unwrap();
        ic.vdw.ewald_coeff = ewald_coeff_lj(1.0, 1e-5).unwrap();
        (ic.coulomb.ewald_shift, ic.vdw.ewald_shift) = (1e-5, -1.0);
        (ic.vdw.dispersion_shift.cpot, ic.vdw.repulsion_shift.cpot) = (-1.0, -1.0);
        ic.vdw.switch_distance = 0.0;
        let soft_core = soft_core(sc, alpha, coul);
        let kernel = PerturbedKernel::new(&ic, &soft_core, &matrix, &grid).unwrap();
        let atoms = PerturbedAtoms {
            x,
            charge: [&[1.0, -1.0, -1.0, 1.0], &[1.0, 0.0, 0.0, 1.0]],
            atom_type: [&[2, 2, 2, 2], &[2, 1, 0, 1]],
        };
        let mut out = PerturbedOutput::new(4, 1);
        let lambda = NonbondedLambda { coulomb: l, vdw: l };
        let shifts = [[0.0; 3]; NUM_SHIFT_VECTORS];
        kernel.run(&list, &atoms, &shifts, lambda, ALL, &mut out).unwrap();
        let mut ours = vec![out.vdw[0], out.coulomb[0], out.dvdl_coulomb, out.dvdl_vdw];
        ours.extend(out.f.iter().flatten());
        ours.extend(out.fshift[0]);
        let want = refdata::reals(&format!("nbnxm/{name}.xml")).unwrap();
        assert_eq!(ours.len(), want.len(), "{name}");
        // Upstream allows 10000 units in the last place. Positions such as 1.15 alone, rounded
        // to single precision, change the repulsion by 3e-6.
        let largest = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (i, (a, b)) in ours.iter().zip(&want).enumerate() {
            let d = (f64::from(*a) - b).abs();
            assert!(d <= 5e-6 * largest, "{name}: value {i} is {a}, expected {b}");
        }
        files += 1;
    };
    let mut k = 0;
    for sc in SOFT_CORES {
        for form in 0..3 {
            for lambda in [0.0, 0.5, 1.0] {
                for alpha in [0.0, 0.3] {
                    for coulomb in [true, false] {
                        let name = format!("NBInteraction_NonbondedFepTest_testKernel_{k}");
                        check(name, sc, form, &far, lambda, alpha, coulomb);
                        k += 1;
                    }
                }
            }
        }
    }
    for (k, (sc, form)) in SOFT_CORES.iter().flat_map(|&s| (0..3).map(move |f| (s, f))).enumerate()
    {
        let name = format!("NBInteractionShortDistance_NonbondedFepTest_testKernel_{k}");
        check(name, sc, form, &near, 1.0, 0.3, true);
    }
    assert_eq!(files, 78);
}

struct System {
    x: Vec<RVec>,
    charge: [Vec<f32>; 2],
    atom_type: [Vec<u32>; 2],
    perturbed: Vec<bool>,
    group: Vec<u16>,
    exclusions: ListOfLists,
}

/// Atoms on a lattice with some disorder, every third pair excluded, a quarter perturbed.
fn system(g: &mut Gen, side: usize) -> System {
    let n = side.pow(3);
    let mut x = Vec::new();
    for i in 0..n {
        let cell = [i % side, i / side % side, i / side / side];
        x.push(cell.map(|c| (c as f32 + 0.5 + g.f32(-0.12, 0.12)) * 2.4 / side as f32));
    }
    let perturbed: Vec<bool> = (0..n).map(|_| g.chance(0.25)).collect();
    let q: Vec<f32> = (0..n).map(|_| g.f32(-0.8, 0.8)).collect();
    let t: Vec<u32> = (0..n).map(|_| g.below(2) as u32).collect();
    let change = |i: usize| perturbed[i];
    let q_b = (0..n).map(|i| if change(i) { g.pick(&[0.0, 0.3]) } else { q[i] }).collect();
    let t_b = (0..n).map(|i| if change(i) { g.below(3) as u32 } else { t[i] }).collect();
    let mut elements = Vec::new();
    let mut ranges = vec![0];
    for i in 0..n {
        elements.extend([i as i32, (i - i % 3 + (i + 1) % 3).min(n - 1) as i32]);
        elements.push((i - i % 3 + (i + 2) % 3).min(n - 1) as i32);
        ranges.push(elements.len() as i32);
    }
    System {
        x,
        charge: [q, q_b],
        atom_type: [t, t_b],
        perturbed,
        group: (0..n).map(|_| g.below(3) as u16).collect(),
        exclusions: ListOfLists::new(ranges, elements).unwrap(),
    }
}

fn parameters() -> (LjParameters, Vec<f32>, [IParams; 9]) {
    let lj = |c6, c12| IParams::Lj { c6, c12 };
    let (a, b, ab, none) = (lj(2.6e-3, 2.6e-6), lj(1e-3, 7e-7), lj(1.6e-3, 1.35e-6), lj(0., 0.));
    let iparams = [a, ab, none, ab, b, none, none, none, none];
    let nbfp = nonbonded_parameters(3, false, &iparams).unwrap();
    let grid = lj_pme_grid_parameters(3, false, &iparams, LjPmeCombination::Geometric).unwrap();
    (LjParameters::new(nbfp, Some(LjPmeCombination::Geometric)).unwrap(), grid, iparams)
}

const FORMS: [(CoulombType, VdwType, Modifier); 5] = [
    (CoulombType::ReactionField, VdwType::Cut, Modifier::PotentialShift),
    (CoulombType::Ewald, VdwType::Cut, Modifier::PotentialShift),
    (CoulombType::Ewald, VdwType::Cut, Modifier::ForceSwitch),
    (CoulombType::ReactionField, VdwType::Cut, Modifier::PotentialSwitch),
    (CoulombType::Ewald, VdwType::Pme, Modifier::PotentialShift),
];

/// At the end states the two kernels together give what the plain kernel gives for the
/// system in that state, whether or not a soft core is set.
#[test]
fn end_states_are_those_of_the_plain_kernel() {
    let mut g = Gen::new(0x5fea);
    let (lj, grid, _) = parameters();
    let b = boxes::rectangular(2.4, 2.4, 2.4);
    let shifts = calc_shifts(&b);
    for round in 0..40 {
        let s = system(&mut g, 7);
        let n = s.x.len();
        let form = FORMS[round % FORMS.len()];
        let ic = InteractionConstants::new(&settings(form.0, form.1, form.2)).unwrap();
        let tables = EwaldTables::new(&ic, 1.1, 0.0, false).unwrap();
        let everything = vec![true; n];
        let atoms =
            SearchAtoms { has_lj: &everything, has_charge: &everything, exclusions: &s.exclusions };
        let full = atom_pair_list(&s.x, PbcType::Xyz, &b, 1.1, &atoms).unwrap();
        let groups = g.pick(&[1_usize, 3]);
        let mut rest = full.clone();
        let list = take_perturbed_pairs(&mut rest, &s.perturbed, &s.group, groups).unwrap();
        assert_eq!(rest.j.len() + list.j.len(), full.j.len());
        assert_eq!(list.num_excluded(), num_perturbed_exclusions(&s.perturbed, &s.exclusions));

        assert!(
            list.i
                .iter()
                .all(|e| e.energy_pair as usize / groups <= e.energy_pair as usize % groups)
        );

        let core = soft_core(g.pick(&SOFT_CORES), g.pick(&[0.0, 0.5]), true);
        let kernel = PerturbedKernel::new(&ic, &core, &lj, &grid).unwrap();
        for state in 0..2 {
            let plain = |list, charge: &[f32], atom_type: &[u32]| {
                let mut out = KernelOutput::new(n, groups);
                let atoms = KernelAtoms { x: &s.x, charge, atom_type, energy_group: &s.group };
                let kernel = ReferenceKernel::new(&ic, &tables, &lj).unwrap();
                kernel.run(list, &atoms, &shifts, true, &mut out).unwrap();
                out
            };
            let want = plain(&full, &s.charge[state], &s.atom_type[state]);
            let mut ours = plain(&rest, &s.charge[0], &s.atom_type[0]);
            let mut out = PerturbedOutput::new(n, groups * groups);
            let atoms = PerturbedAtoms {
                x: &s.x,
                charge: [&s.charge[0], &s.charge[1]],
                atom_type: [&s.atom_type[0], &s.atom_type[1]],
            };
            let lambda = NonbondedLambda { coulomb: state as f32, vdw: state as f32 };
            kernel.run(&list, &atoms, &shifts, lambda, ALL, &mut out).unwrap();
            for (to, from) in [(&mut ours.coulomb, &out.coulomb), (&mut ours.vdw, &out.vdw)] {
                to.iter_mut().zip(from).for_each(|(to, from)| *to += from);
            }
            let sum = |e: &[f32], i: usize, j: usize| {
                if i == j { e[i * groups + i] } else { e[i * groups + j] + e[j * groups + i] }
            };
            let case = (round, form, core.softcore_type, state);
            for i in 0..groups {
                for j in 0..=i {
                    for (a, b) in [(&ours.coulomb, &want.coulomb), (&ours.vdw, &want.vdw)] {
                        let (a, b) = (sum(a, i, j), sum(b, i, j));
                        let size = b.abs().max(1e3);
                        assert!((a - b).abs() < 2e-5 * size, "{case:?}: energy {a} {b}");
                    }
                }
            }
            let rms = |f: &[RVec]| {
                (f.iter().flatten().map(|v| f64::from(v * v)).sum::<f64>() / n as f64).sqrt()
            };
            let mut difference = want.f.clone();
            for (i, d) in difference.iter_mut().enumerate() {
                (0..3).for_each(|k| d[k] -= ours.f[i][k] + out.f[i][k]);
            }
            assert!(rms(&difference) < 1e-5 * rms(&want.f), "{case:?}: {}", rms(&difference));
            for k in 0..3 {
                let total = |f: &[RVec; NUM_SHIFT_VECTORS]| f[CENTRAL_SHIFT_INDEX + 1][k];
                let (a, b) = (total(&ours.fshift) + total(&out.fshift), total(&want.fshift));
                assert!((a - b).abs() < 1e-4 * b.abs().max(1e3), "{case:?}: shift {a} {b}");
            }
        }
    }
}

/// Energy of a pair at a distance and λ, its force along x on the second atom, and dV/dλ.
struct PairKernel<'a> {
    kernel: PerturbedKernel<'a>,
    charge: [[f32; 2]; 2],
    atom_type: [[u32; 2]; 2],
    interacts: bool,
}

impl PairKernel<'_> {
    fn at(&self, r: f32, lambda: NonbondedLambda) -> ([f64; 2], f64, [f64; 2]) {
        let list = PerturbedList {
            i: vec![PerturbedI {
                atom: 0,
                shift: CENTRAL_SHIFT_INDEX as u32,
                energy_pair: 0,
                j_start: 0,
                j_end: 1,
            }],
            j: vec![PerturbedJ { atom: 1, interacts: self.interacts }],
        };
        let x = [[0.0; 3], [r, 0.0, 0.0]];
        let atoms = PerturbedAtoms {
            x: &x,
            charge: [&self.charge[0], &self.charge[1]],
            atom_type: [&self.atom_type[0], &self.atom_type[1]],
        };
        let mut out = PerturbedOutput::new(2, 1);
        let shifts = [[0.0; 3]; NUM_SHIFT_VECTORS];
        self.kernel.run(&list, &atoms, &shifts, lambda, ALL, &mut out).unwrap();
        assert_eq!(out.f[0][0], -out.f[1][0]);
        let d = f64::from;
        ([d(out.coulomb[0]), d(out.vdw[0])], d(out.f[1][0]), [d(out.dvdl_coulomb), d(out.dvdl_vdw)])
    }
}

/// The force is minus the slope of the energy with the distance, and dV/dλ its slope with
/// each λ, close to an atom that vanishes too.
#[test]
fn forces_and_dvdl_are_slopes_of_the_energy() {
    let mut g = Gen::new(0x5feb);
    let (lj, grid, _) = parameters();
    let mut soft = 0;
    for round in 0..3000 {
        let form = g.pick(&FORMS);
        let ic = InteractionConstants::new(&settings(form.0, form.1, form.2)).unwrap();
        let sc = g.pick(&SOFT_CORES);
        let mut core = soft_core(sc, g.f32(0.3, 0.8), g.chance(0.7));
        core.lambda_power = g.pick(&[1, 2]);
        let vanishes = g.chance(0.7);
        let pair = PairKernel {
            kernel: PerturbedKernel::new(&ic, &core, &lj, &grid).unwrap(),
            charge: [[0.4, g.f32(-0.8, 0.8)], [0.4, if vanishes { 0.0 } else { 0.2 }]],
            atom_type: [[0, 1], [0, if vanishes { 2 } else { 0 }]],
            interacts: g.chance(0.85),
        };
        let lambda = NonbondedLambda { coulomb: g.f32(0.1, 0.9), vdw: g.f32(0.1, 0.9) };
        let r = if vanishes { g.f32(0.08, 0.97) } else { g.f32(0.25, 0.97) };
        soft += usize::from(vanishes && r < 0.25);
        let (e, f, dvdl) = pair.at(r, lambda);

        // The steps are measured, not assumed, since they are rounded.
        let h = 2e-3 * r;
        let (up, down) = (r + h, r - h);
        let total = |r| pair.at(r, lambda).0.iter().sum::<f64>();
        let slope = (total(up) - total(down)) / f64::from(up - down);
        let size = f.abs().max(20.0 * (e[0].abs() + e[1].abs())).max(30.0);
        // The linear part of the Gapsys potential joins the rest with a smooth force only.
        assert!((f + slope).abs() < 3e-3 * size, "{round} {form:?} {sc:?} r {r}: {f} {slope}");

        for (what, d) in dvdl.iter().enumerate() {
            let at = |h: f32| {
                let mut l = lambda;
                if what == 0 {
                    l.coulomb += h
                } else {
                    l.vdw += h
                };
                (f64::from(if what == 0 { l.coulomb } else { l.vdw }), pair.at(r, l).0[what])
            };
            let (up, down) = (at(1.5e-3), at(-1.5e-3));
            let slope = (up.1 - down.1) / (up.0 - down.0);
            let size = d.abs().max(10.0 * e[what].abs()).max(10.0);
            assert!(
                (d - slope).abs() < 3e-3 * size,
                "{round} {form:?} {sc:?} r {r} {what}: {d} {slope}"
            );
        }
    }
    assert!(soft > 200, "{soft}");
}

/// The Ewald grids act on excluded pairs at any distance, so the kernel takes that away
/// beyond the cut-off too, half of it for an atom with itself.
#[test]
fn excluded_pairs_lose_what_the_grids_give() {
    let (lj, grid, _) = parameters();
    let ic = InteractionConstants::new(&settings(
        CoulombType::Ewald,
        VdwType::Pme,
        Modifier::PotentialShift,
    ))
    .unwrap();
    let core = soft_core(SoftcoreType::Beutler, 0.5, true);
    let pair = PairKernel {
        kernel: PerturbedKernel::new(&ic, &core, &lj, &grid).unwrap(),
        charge: [[1.0; 2], [0.0; 2]],
        atom_type: [[0; 2], [2; 2]],
        interacts: false,
    };
    let lambda = NonbondedLambda { coulomb: 0.25, vdw: 0.25 };
    let beta = f64::from(ic.vdw.ewald_coeff);
    let c6 = f64::from(grid[0]) / 6.0;
    for r in [0.3, 0.99, 1.4] {
        let (e, f, dvdl) = pair.at(r, lambda);
        let r = f64::from(r);
        let coulomb = -gmx_core::special::erf(f64::from(ic.coulomb.ewald_coeff) * r) / r;
        let x = (beta * r).powi(2);
        let vdw = c6 / r.powi(6) * (1.0 - (-x).exp() * (1.0 + x + 0.5 * x * x));
        // Beyond the cut-off the approximations of the kernel are less accurate.
        let tolerance = if r < 1.0 { 3e-5 } else { 3e-4 };
        for (k, full) in [ONE_4PI_EPS0 * coulomb, vdw].into_iter().enumerate() {
            assert!(
                (e[k] - 0.75 * full).abs() < tolerance * full.abs(),
                "{r} {k}: {} {full}",
                e[k]
            );
            assert!((dvdl[k] + full).abs() < tolerance * full.abs(), "{r} {k}: {} {full}", dvdl[k]);
        }
        assert!(f != 0.0);
    }
}

#[test]
fn bad_input_is_refused() {
    let (lj, grid, _) = parameters();
    let core = soft_core(SoftcoreType::Beutler, 0.5, true);
    let refused = |r: Result<(), GmxError>, what: &str| match r {
        Err(GmxError::InvalidInput(m)) => assert!(m.contains(what), "{m}"),
        other => panic!("{what}: {other:?}"),
    };
    let make = |c: CoulombType, v: VdwType, m: Modifier| {
        InteractionConstants::new(&settings(c, v, m)).unwrap()
    };
    let new = |ic: &InteractionConstants, grid: &[f32]| {
        PerturbedKernel::new(ic, &core, &lj, grid).map(|_| ())
    };
    let mut ic = make(CoulombType::Cut, VdwType::Cut, Modifier::None);
    ic.vdw.modifier = Modifier::ExactCutoff;
    refused(new(&ic, &grid), "no perturbed kernel");
    let mut ic = make(CoulombType::Cut, VdwType::Cut, Modifier::None);
    ic.coulomb.modifier = Modifier::PotentialSwitch;
    refused(new(&ic, &grid), "switches the Coulomb potential");
    let ic = make(CoulombType::Ewald, VdwType::Pme, Modifier::None);
    refused(new(&ic, &grid[2..]), "grid parameters");
    new(&ic, &grid).unwrap();

    let ic = make(CoulombType::ReactionField, VdwType::Cut, Modifier::None);
    let kernel = PerturbedKernel::new(&ic, &core, &lj, &[]).unwrap();
    let x = [[0.0; 3], [1.5, 0.0, 0.0]];
    let atoms =
        PerturbedAtoms { x: &x, charge: [&[1.0; 2], &[0.0; 2]], atom_type: [&[0; 2], &[2; 2]] };
    let i = PerturbedI { atom: 0, shift: 22, energy_pair: 0, j_start: 0, j_end: 1 };
    let list = PerturbedList { i: vec![i], j: vec![PerturbedJ { atom: 1, interacts: true }] };
    let half = NonbondedLambda { coulomb: 0.5, vdw: 0.5 };
    let shifts = [[0.0; 3]; NUM_SHIFT_VECTORS];
    let run = |list: &PerturbedList, atoms: &PerturbedAtoms<'_>, n, energies| {
        let mut out = PerturbedOutput::new(n, energies);
        kernel.run(list, atoms, &shifts, half, ALL, &mut out)
    };
    run(&list, &atoms, 2, 1).unwrap();
    refused(run(&list, &atoms, 1, 1), "number of forces");
    refused(run(&list, &atoms, 2, 0), "i-entry");
    let short = PerturbedAtoms { charge: [&[1.0; 2], &[0.0]], ..atoms };
    refused(run(&list, &short, 2, 1), "charges or types");
    let unknown = PerturbedAtoms { atom_type: [&[0; 2], &[3; 2]], ..atoms };
    refused(run(&list, &unknown, 2, 1), "atom type out of range");
    for i in [
        PerturbedI { atom: 2, ..i },
        PerturbedI { shift: 45, ..i },
        PerturbedI { j_start: 1, j_end: 0, ..i },
        PerturbedI { j_end: 2, ..i },
    ] {
        refused(run(&PerturbedList { i: vec![i], ..list.clone() }, &atoms, 2, 1), "i-entry");
    }
    let far = PerturbedList { j: vec![PerturbedJ { atom: 2, interacts: true }], ..list.clone() };
    refused(run(&far, &atoms, 2, 1), "j-entry");
    // An excluded pair further apart than the cut-off of the reaction field.
    let excluded = PerturbedList { j: vec![PerturbedJ { atom: 1, interacts: false }], ..list };
    refused(run(&excluded, &atoms, 2, 1), "beyond the Coulomb cut-off");
}

#[test]
fn exclusions_are_counted_once() {
    // 0-1 named twice and from both sides, 1-2 between atoms that do not change, 2-3.
    let lists = ListOfLists::new(vec![0, 3, 5, 7, 7], vec![1, 0, 1, 0, 2, 2, 3]).unwrap();
    assert_eq!(num_perturbed_exclusions(&[true, false, false, false], &lists), 2);
    assert_eq!(num_perturbed_exclusions(&[false, false, false, true], &lists), 2);
    assert_eq!(num_perturbed_exclusions(&[true; 4], &lists), 7);
    assert_eq!(num_perturbed_exclusions(&[false; 4], &lists), 0);
}

#[test]
fn bad_lists_are_not_split() {
    let none = ListOfLists::new(vec![0, 0, 0], Vec::new()).unwrap();
    let flags = [true; 2];
    let atoms = SearchAtoms { has_lj: &flags, has_charge: &flags, exclusions: &none };
    let x = [[0.0; 3], [0.3, 0.0, 0.0]];
    let b = boxes::rectangular(3.0, 3.0, 3.0);
    let list = atom_pair_list(&x, PbcType::Xyz, &b, 1.0, &atoms).unwrap();
    let refused = |mut list: gmx_nbnxm::PairList, perturbed: &[bool], group: &[u16], groups| {
        matches!(
            take_perturbed_pairs(&mut list, perturbed, group, groups),
            Err(GmxError::InvalidInput(_))
        )
    };
    assert!(!refused(list.clone(), &flags, &[], 1));
    assert!(refused(list.clone(), &[true], &[], 1));
    assert!(refused(list.clone(), &flags, &[], 2));
    assert!(refused(list.clone(), &flags, &[0, 2], 2));
    let clusters = gmx_nbnxm::PairList { cluster_size: 4, ..list };
    assert!(refused(clusters, &flags, &[], 1));
}

/// Excluded pairs beyond the radius of the list are those that a longer list has.
#[test]
fn distant_exclusions_are_those_of_a_longer_list() {
    let mut g = Gen::new(0xd157);
    let mut added = 0;
    for round in 0..200 {
        let b = if round % 2 == 0 {
            boxes::rectangular(3.0, 2.9, 3.1)
        } else {
            [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [1.5, 1.5, 2.2]]
        };
        let mut x: Vec<RVec> = (0..30).map(|_| g.point(0.0, 3.0)).collect();
        gmx_core::pbc::put_atoms_in_box(PbcType::Xyz, &b, &mut x, None).unwrap();
        let perturbed: Vec<bool> = x.iter().map(|_| g.chance(0.3)).collect();
        let group: Vec<u16> = x.iter().map(|_| g.int(0, 1) as u16).collect();
        let mut excluded = vec![[false; 30]; 30];
        for i in 0..30 {
            excluded[i][i] = true;
            for j in 0..i {
                (excluded[i][j], excluded[j][i]) = (g.chance(0.4), false);
                excluded[j][i] = excluded[i][j];
            }
        }
        let (mut starts, mut all) = (vec![0], Vec::new());
        for row in &excluded {
            all.extend(row.iter().enumerate().filter(|(_, e)| **e).map(|(j, _)| j as i32));
            starts.push(all.len() as i32);
        }
        let exclusions = ListOfLists::new(starts, all).unwrap();
        let flags = [true; 30];
        let atoms = SearchAtoms { has_lj: &flags, has_charge: &flags, exclusions: &exclusions };
        let list = |radius: f32| {
            let mut list = atom_pair_list(&x, PbcType::Xyz, &b, radius, &atoms).unwrap();
            take_perturbed_pairs(&mut list, &perturbed, &group, 2).unwrap()
        };
        // Atoms, shift, and groups of each excluded pair.
        let pairs = |list: &PerturbedList| {
            let of = |e: &PerturbedI| {
                let (atom, shift, energy_pair) = (e.atom, e.shift, e.energy_pair);
                list.j[e.j_start as usize..e.j_end as usize]
                    .iter()
                    .filter(|j| !j.interacts)
                    .map(move |j| (atom, j.atom, shift, energy_pair))
                    .collect::<Vec<_>>()
            };
            let mut pairs: Vec<_> = list.i.iter().flat_map(of).collect();
            pairs.sort_unstable();
            pairs
        };
        let mut ours = list(1.0);
        let before = ours.j.len();
        let radii = [1.0, 1.2];
        let pbc = PbcType::Xyz;
        add_distant_exclusions(&mut ours, &x, pbc, &b, radii, &perturbed, &exclusions, &group, 2)
            .unwrap();
        added += ours.j.len() - before;
        assert_eq!(pairs(&ours), pairs(&list(1.2)), "round {round}");
    }
    assert!(added > 1000, "{added}");
}

/// The size of the cells follows the density where the atoms are.
#[test]
fn the_radius_for_exclusions_has_a_tenth_of_two_cells_more() {
    let b = boxes::rectangular(4.0, 4.0, 4.0);
    // 64 atoms in 4x4x4 places: 16 cells of 4 atoms would be 1.6 nm long, so there are 2.
    let place = |i: usize| [i % 4, i / 4 % 4, i / 16].map(|k| k as f32 + 0.5);
    let even: Vec<RVec> = (0..64).map(place).collect();
    let radius = |x: &[RVec], pbc, rlist| perturbed_list_radius(x, pbc, &b, rlist);
    assert!((radius(&even, PbcType::Xyz, 1.0) - 1.4).abs() < 1e-6);
    // All in an eighth of the box: the density there is 8 times that, and the cells 0.8 nm.
    let corner: Vec<RVec> = even.iter().map(|x| x.map(|v| 0.5 * v)).collect();
    assert!((radius(&corner, PbcType::Xyz, 1.0) - 1.16).abs() < 1e-6);
    // Not beyond half the box, nor without a box or atoms.
    assert!((radius(&even, PbcType::Xyz, 1.9) - 2.0).abs() < 1e-6);
    assert_eq!(radius(&even, PbcType::No, 1.0).to_bits(), 1.0_f32.to_bits());
    assert_eq!(radius(&[], PbcType::Xyz, 1.0).to_bits(), 1.0_f32.to_bits());
}
