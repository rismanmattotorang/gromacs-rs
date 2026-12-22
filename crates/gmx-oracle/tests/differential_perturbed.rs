// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential test of the kernel for perturbed pairs against the scalar kernel of the
//! pinned GROMACS: every form of the interactions and of the soft core.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use gmx_core::RVec;
use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS, calc_shifts};
use gmx_core::softcore::{SoftCoreParameters, SoftcoreType};
use gmx_nbnxm::kernel_ref::LjParameters;
use gmx_nbnxm::perturbed::{
    NonbondedLambda, PerturbedAtoms, PerturbedI, PerturbedJ, PerturbedKernel, PerturbedList,
    PerturbedOutput, PerturbedWork,
};
use gmx_oracle::nonbonded::{self, PerturbedIn};
use gmx_testkit::{Gen, boxes, cmp};
use interactions::constants;

mod interactions;

/// Some λ, often an end state.
fn lambda(g: &mut Gen) -> f32 {
    if g.chance(0.4) { g.pick(&[0.0, 1.0, 0.5]) } else { g.f32(0.0, 1.0) }
}

fn random_list(g: &mut Gen, n: usize, num_energies: usize, exclusions: bool) -> PerturbedList {
    let mut list = PerturbedList::default();
    for atom in 0..n as u32 {
        for _ in 0..g.int(0, 2) {
            let j_start = list.j.len() as u32;
            for j in 0..n as u32 {
                if g.chance(0.6) {
                    let interacts = j != atom && !(exclusions && g.chance(0.2));
                    if interacts || exclusions {
                        list.j.push(PerturbedJ { atom: j, interacts });
                    }
                }
            }
            if list.j.len() == j_start as usize {
                continue;
            }
            let shift = if g.chance(0.6) {
                CENTRAL_SHIFT_INDEX as u32
            } else {
                g.below(NUM_SHIFT_VECTORS as u64) as u32
            };
            list.i.push(PerturbedI {
                atom,
                shift,
                energy_pair: g.below(num_energies as u64) as u32,
                j_start,
                j_end: list.j.len() as u32,
            });
        }
    }
    list
}

#[test]
fn perturbed_kernels_are_identical() {
    let mut g = Gen::new(0x5fe9);
    let mut kernels = BTreeMap::new();
    let (mut compared, mut refused) = (0, 0);
    for round in 0..6000 {
        let coulomb = g.pick(&[0, 1, 3]);
        let vdw = if g.chance(0.3) { 5 } else { 0 };
        let vdw_modifier = if vdw == 5 { g.pick(&[1, 2]) } else { g.pick(&[1, 2, 3, 5]) };
        let types = [coulomb, g.pick(&[1, 2]), vdw, vdw_modifier];
        let rc = g.f32(0.7, 1.2);
        // The kernel checks both cut-offs, whichever is longer.
        let rvdw = if g.chance(0.4) { rc * g.f32(0.7, 1.3) } else { rc };
        let rswitch = rvdw * g.f32(0.6, 0.95);
        let reals =
            [rc, g.f32(1.0, 3.0), g.pick(&[0.0, 1.0, 78.0]), 1e-5, rvdw, rswitch, 1e-3, rc, 0.0];
        let theirs = nonbonded::interaction_constants(types, reals, true).unwrap();
        let mut ic = constants(types, &theirs.values);
        ic.vdw.switch_distance = rswitch;

        let num_types = g.int(1, 5) as usize;
        let mut nbfp = vec![0.0_f32; 2 * num_types * num_types];
        let mut grid = nbfp.clone();
        for i in 0..num_types {
            for j in 0..=i {
                let (c6, c12) = match g.below(8) {
                    0..=2 => (0.0, 0.0),
                    3 => (0.0, g.f32(1e-7, 1e-4)),
                    4 => (g.f32(1e-4, 0.06), 0.0),
                    _ => (g.f32(1e-4, 0.06), g.f32(1e-7, 1e-4)),
                };
                let c6_grid = if g.chance(0.3) { 0.0 } else { g.f32(1e-4, 0.06) };
                for at in [i * num_types + j, j * num_types + i] {
                    nbfp[2 * at] = c6;
                    nbfp[2 * at + 1] = c12;
                    grid[2 * at] = c6_grid;
                }
            }
        }
        let lj = LjParameters::new(nbfp.clone(), None).unwrap();

        let alpha = if g.chance(0.2) { 0.0 } else { g.f32(0.1, 1.0) };
        let alpha_coulomb = match g.below(4) {
            0 => 0.0,
            1 => g.f32(0.1, 1.0),
            _ => alpha,
        };
        let soft_core = SoftCoreParameters {
            alpha_vdw: alpha,
            alpha_coulomb,
            lambda_power: g.pick(&[1, 2]),
            sigma6_with_invalid_sigma: g.f32(0.2, 0.4).powi(6),
            sigma6_minimum: if g.chance(0.5) { 0.0 } else { g.f32(0.1, 0.35).powi(6) },
            softcore_type: if g.chance(0.5) { SoftcoreType::Beutler } else { SoftcoreType::Gapsys },
            gapsys_scale_linpoint_vdw: alpha,
            // Long enough that the linearisation point can reach the cut-off.
            gapsys_scale_linpoint_coul: alpha_coulomb * g.pick(&[1.0, 1.0, 3.0]),
            gapsys_sigma6_vdw: g.f32(0.2, 0.4).powi(6),
        };
        let gapsys = soft_core.softcore_type == SoftcoreType::Gapsys;
        let lambda_vdw = lambda(&mut g);
        let lambda_coulomb = if g.chance(0.5) { lambda_vdw } else { lambda(&mut g) };

        let n = g.int(1, 20) as usize;
        let shifts = calc_shifts(&boxes::rectangular(2.5, 2.4, 2.6));
        let extent = g.f32(0.2, 1.4);
        let mut x: Vec<RVec> = (0..n).map(|_| g.point(0.0, extent)).collect();
        if n > 1 && g.chance(0.2) {
            x[n - 1] = x[0];
        }
        if n > 1 && g.chance(0.2) {
            // Exactly at a cut-off is outside.
            x[0] = [0.0; 3];
            x[n - 1] = [0.0, g.pick(&[rc, rvdw]), 0.0];
        }
        let mut charges =
            || (0..n).map(|_| if g.chance(0.3) { 0.0 } else { g.f32(-1.0, 1.0) }).collect();
        let charge: [Vec<f32>; 2] = [charges(), charges()];
        let mut some_types = || (0..n).map(|_| g.below(num_types as u64) as u32).collect();
        let atom_type: [Vec<u32>; 2] = [some_types(), some_types()];
        let num_energies = g.pick(&[1, 1, 4]);
        // Most lists with a reaction field have no excluded pair beyond the cut-off.
        let exclusions = coulomb == 3 || g.chance(0.6);
        let list = random_list(&mut g, n, num_energies, exclusions);
        if list.i.is_empty() {
            continue;
        }

        let kernel = PerturbedKernel::new(&ic, &soft_core, &lj, &grid).unwrap();
        let atoms = PerturbedAtoms {
            x: &x,
            charge: [&charge[0], &charge[1]],
            atom_type: [&atom_type[0], &atom_type[1]],
        };
        let i: Vec<[i32; 4]> = list
            .i
            .iter()
            .map(|e| [e.atom, e.shift, e.energy_pair, e.j_end - e.j_start].map(|v| v as i32))
            .collect();
        let j: Vec<[i32; 2]> =
            list.j.iter().map(|j| [j.atom as i32, i32::from(j.interacts)]).collect();
        let int_type = atom_type.clone().map(|t| t.iter().map(|&t| t as i32).collect::<Vec<_>>());
        for work in [Some([true, true, true]), Some([true, g.chance(0.5), false]), None] {
            let want = nonbonded::perturbed_kernel(&PerturbedIn {
                types,
                reals,
                soft_core: [
                    soft_core.alpha_vdw,
                    soft_core.alpha_coulomb,
                    soft_core.lambda_power as f32,
                    soft_core.sigma6_with_invalid_sigma,
                    soft_core.sigma6_minimum,
                    f32::from(u8::from(gapsys)),
                    soft_core.gapsys_scale_linpoint_vdw,
                    soft_core.gapsys_scale_linpoint_coul,
                    soft_core.gapsys_sigma6_vdw,
                ],
                num_types,
                nbfp: &nbfp,
                nbfp_grid: &grid,
                x: &x,
                charge: [&charge[0], &charge[1]],
                atom_type: [&int_type[0], &int_type[1]],
                i: &i,
                j: &j,
                shift_vectors: &shifts,
                num_energies,
                lambda: [lambda_coulomb, lambda_vdw],
                work,
                simd: false,
            })
            .unwrap();
            let ours_work = work.map_or(
                PerturbedWork { forces: false, shift_forces: false, energy: true },
                |[forces, shift_forces, energy]| PerturbedWork { forces, shift_forces, energy },
            );
            let mut out = PerturbedOutput::new(n, num_energies);
            let lambda = NonbondedLambda { coulomb: lambda_coulomb, vdw: lambda_vdw };
            let result = kernel.run(&list, &atoms, &shifts, lambda, ours_work, &mut out);
            assert_eq!(result.is_err(), want.refused, "round {round}: {result:?}");
            refused += usize::from(want.refused);

            let case = (round, types, soft_core, lambda, work);
            cmp::assert_bits_eq(&cmp::flat(&out.f), &cmp::flat(&want.f), &case);
            cmp::assert_bits_eq(&cmp::flat(&out.fshift), &cmp::flat(&want.fshift), &case);
            cmp::assert_bits_eq(&out.coulomb, &want.coulomb, &case);
            cmp::assert_bits_eq(&out.vdw, &want.vdw, &case);
            cmp::assert_bits_eq(&[out.dvdl_coulomb, out.dvdl_vdw], &want.dvdl, &case);
            compared += 3 * n + 3 * NUM_SHIFT_VECTORS + 2 * num_energies + 2;
            let core = kernel.has_soft_core().then_some(gapsys);
            let form = if vdw == 5 { 5 } else { [0, 0, 0, 3, 0, 4][vdw_modifier as usize] };
            *kernels.entry((core, coulomb == 3, form, work.is_some())).or_insert(0) += 1;
        }
    }
    println!(
        "perturbed kernel: {} variants, {compared} values identical, {refused} refused by both",
        kernels.len()
    );
    // 3 soft cores, 2 kinds of electrostatics, 4 of Lennard-Jones, with and without forces.
    assert_eq!(kernels.len(), 3 * 2 * 4 * 2);
    assert!(refused > 100 && kernels.values().all(|&n| n > 40), "{refused} {kernels:?}");
}
