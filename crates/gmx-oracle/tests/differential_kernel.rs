// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential test of the plain reference kernel against the pinned GROMACS: every
//! kernel variant, on random cluster pair lists.
//!
//! The interaction constants and the Ewald table are those of GROMACS, so that the kernel
//! is tested alone: the port computes them with its own `erf` (F-33).
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use gmx_core::RVec;
use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS, calc_shifts};
use gmx_nbnxm::constants::{
    CoulombConstants, CoulombType, InteractionConstants, LjPmeCombination, Modifier,
    ShiftConstants, SwitchConstants, VdwConstants, VdwType,
};
use gmx_nbnxm::kernel_ref::{
    CoulombKernel, IEntry, INTERACTION_MASK_ALL, JEntry, KernelAtoms, KernelOutput, LjParameters,
    PairList, ReferenceKernel, VdwKernel,
};
use gmx_nbnxm::tables::{EwaldCorrectionTable, EwaldTables};
use gmx_oracle::nonbonded::{self, KernelIn, Table};
use gmx_testkit::{Gen, boxes, cmp};

fn constants(types: [i32; 4], v: &[f32; 18]) -> InteractionConstants {
    let shift = |k: usize| ShiftConstants { c2: v[k], c3: v[k + 1], cpot: v[k + 2] };
    InteractionConstants {
        vdw: VdwConstants {
            type_: VdwType::from_i32(types[2]).unwrap(),
            modifier: Modifier::from_i32(types[3]).unwrap(),
            cutoff: v[0],
            // Set by the caller.
            switch_distance: 0.0,
            dispersion_shift: shift(1),
            repulsion_shift: shift(4),
            switch: SwitchConstants { c3: v[7], c4: v[8], c5: v[9] },
            ewald_coeff: v[10],
            ewald_shift: v[11],
        },
        coulomb: CoulombConstants {
            type_: CoulombType::from_i32(types[0]).unwrap(),
            modifier: Modifier::from_i32(types[1]).unwrap(),
            cutoff: v[12],
            epsfac: v[13],
            rf_coefficient: v[14],
            rf_shift: v[15],
            ewald_coeff: v[16],
            ewald_shift: v[17],
        },
    }
}

fn table(t: &Table) -> Option<EwaldCorrectionTable> {
    (!t.f.is_empty()).then(|| EwaldCorrectionTable {
        scale: t.scale,
        f: t.f.clone(),
        v: t.v.clone(),
        fdv0: t.fdv0.clone(),
    })
}

/// A random list: each i-cluster in one or two shifts, exclusions, and the pair of a
/// cluster with itself first in the central shift.
fn random_list(g: &mut Gen, size: usize, clusters: usize) -> PairList {
    let mut list = PairList { cluster_size: size, i: Vec::new(), j: Vec::new() };
    // Bits of the pairs with j above i.
    let half = if size == 1 { 0 } else { 0x08ce };
    for ci in 0..clusters {
        for central in [true, false] {
            if !central && g.chance(0.4) {
                continue;
            }
            let j_start = list.j.len() as u32;
            if central && g.chance(0.9) {
                let interacts = half & if g.chance(0.5) { u32::MAX } else { g.u64() as u32 };
                list.j.push(JEntry { cluster: ci as u32, interacts });
            }
            for cj in 0..clusters {
                if (central && cj <= ci) || g.chance(0.5) {
                    continue;
                }
                let interacts = match g.below(6) {
                    0 => g.u64() as u32,
                    1 => 0,
                    _ => INTERACTION_MASK_ALL,
                };
                list.j.push(JEntry { cluster: cj as u32, interacts });
            }
            let shift = if central {
                CENTRAL_SHIFT_INDEX as u32
            } else {
                g.below(NUM_SHIFT_VECTORS as u64) as u32
            };
            if shift as usize == CENTRAL_SHIFT_INDEX && !central {
                list.j.truncate(j_start as usize);
                continue;
            }
            if list.j.len() == j_start as usize {
                continue;
            }
            list.i.push(IEntry {
                cluster: ci as u32,
                shift,
                do_lj: g.chance(0.8),
                half_lj: g.chance(0.3),
                do_coulomb: g.chance(0.8),
                j_start,
                j_end: list.j.len() as u32,
            });
        }
    }
    list
}

#[test]
fn reference_kernels_are_identical() {
    let mut g = Gen::new(0x3801);
    let mut kernels = BTreeMap::new();
    let mut compared = 0;
    for round in 0..1500 {
        let size = if g.chance(0.5) { 1 } else { 4 };
        let coulomb = g.pick(&[0, 1, 3]);
        let ewald = coulomb == 3;
        let vdw = if g.chance(0.4) { 5 } else { 0 };
        let vdw_modifier = if vdw == 5 { g.pick(&[1, 2]) } else { g.pick(&[1, 2, 3, 5]) };
        let types = [coulomb, g.pick(&[1, 2]), vdw, vdw_modifier];
        let rc = g.f32(0.7, 1.2);
        let rvdw = if ewald && g.chance(0.5) { rc * g.f32(0.7, 0.98) } else { rc };
        let rswitch = rvdw * g.f32(0.6, 0.95);
        let reals =
            [rc, g.f32(1.0, 3.0), g.pick(&[0.0, 1.0, 78.0]), 1e-5, rvdw, rswitch, 1e-3, rc, 0.0];

        let theirs = nonbonded::interaction_constants(types, reals, false).unwrap();
        let mut ic = constants(types, &theirs.values);
        ic.vdw.switch_distance = rswitch;
        let tables = EwaldTables { coulomb: table(&theirs.coulomb), vdw: table(&theirs.vdw) };

        let num_types = g.int(1, 4) as usize;
        let mut nbfp = vec![0.0_f32; 2 * num_types * num_types];
        for i in 0..num_types {
            for j in 0..=i {
                let (c6, c12) = if g.chance(0.15) {
                    (0.0, 0.0)
                } else {
                    (g.f32(1e-4, 0.06), g.f32(1e-7, 1e-4))
                };
                for at in [i * num_types + j, j * num_types + i] {
                    nbfp[2 * at] = c6;
                    nbfp[2 * at + 1] = c12;
                }
            }
        }
        // The filler type, as the C++ adds it.
        let n1 = num_types + 1;
        let mut filled = vec![0.0; 2 * n1 * n1];
        for i in 0..num_types {
            let row = &nbfp[2 * i * num_types..2 * (i + 1) * num_types];
            filled[2 * i * n1..][..2 * num_types].copy_from_slice(row);
        }
        let lorentz_berthelot = g.chance(0.5);
        let rule = if lorentz_berthelot {
            LjPmeCombination::LorentzBerthelot
        } else {
            LjPmeCombination::Geometric
        };
        let lj = LjParameters::new(filled, (vdw == 5).then_some(rule)).unwrap();

        let clusters = g.int(1, 12) as usize;
        let n = clusters * size;
        let box_ = boxes::rectangular(2.5, 2.4, 2.6);
        let shifts = calc_shifts(&box_);
        let extent = g.f32(0.3, 2.4);
        let mut x: Vec<RVec> = (0..n).map(|_| g.point(0.0, extent)).collect();
        if n > 1 && g.chance(0.1) {
            // Atoms on top of each other: the smallest distance applies.
            x[n - 1] = x[0];
        }
        if n > size && g.chance(0.3) {
            // A pair exactly at a cut-off is outside.
            x[0] = [0.0; 3];
            x[n - 1] = [0.0, g.pick(&[rc, rvdw]), 0.0];
        }
        let charge: Vec<f32> =
            (0..n).map(|_| if g.chance(0.2) { 0.0 } else { g.f32(-1.0, 1.0) }).collect();
        let atom_type: Vec<u32> = (0..n).map(|_| g.below(n1 as u64) as u32).collect();
        let num_groups = g.pick(&[1, 1, 2, 3, 5]);
        let group: Vec<u16> = (0..n).map(|_| g.below(num_groups as u64) as u16).collect();
        let list = random_list(&mut g, size, clusters);
        if list.i.is_empty() {
            continue;
        }

        let kernel = ReferenceKernel::new(&ic, &tables, &lj).unwrap();
        for energy in [false, true] {
            let mut out = KernelOutput::new(n, num_groups);
            let atoms =
                KernelAtoms { x: &x, charge: &charge, atom_type: &atom_type, energy_group: &group };
            kernel.run(&list, &atoms, &shifts, energy, &mut out).unwrap();

            let ci: Vec<[i32; 4]> = list
                .i
                .iter()
                .map(|e| {
                    let flags = u32::from(e.do_lj) << 7
                        | u32::from(e.half_lj) << 8
                        | u32::from(e.do_coulomb) << 9;
                    [e.cluster, e.shift | flags, e.j_start, e.j_end].map(|v| v as i32)
                })
                .collect();
            let cj: Vec<[u32; 2]> = list.j.iter().map(|j| [j.cluster, j.interacts]).collect();
            let want = nonbonded::kernel_ref(&KernelIn {
                types,
                reals,
                cluster_size: size,
                lorentz_berthelot,
                num_types,
                nbfp: &nbfp,
                x: &x,
                charge: &charge,
                atom_type: &atom_type.iter().map(|&t| t as i32).collect::<Vec<_>>(),
                energy_group: &group.iter().map(|&t| i32::from(t)).collect::<Vec<_>>(),
                num_groups,
                ci: &ci,
                cj: &cj,
                shift_vectors: &shifts,
                energy,
            })
            .unwrap();

            let case = (round, size, types, num_groups, energy);
            if vdw == 5 {
                cmp::assert_bits_eq(lj.combination_parameters(), &want.comb, &case);
            }
            let coulomb_index = match kernel.coulomb_kernel() {
                CoulombKernel::ReactionField => 0,
                CoulombKernel::Table => 1,
                CoulombKernel::TableTwin => 2,
            };
            let vdw_index = match kernel.vdw_kernel() {
                VdwKernel::Cut => 2,
                VdwKernel::ForceSwitch => 3,
                VdwKernel::PotentialSwitch => 4,
                VdwKernel::EwaldGeometric => 5,
                VdwKernel::EwaldLorentzBerthelot => 6,
            };
            assert_eq!([coulomb_index, vdw_index], want.kernel, "{case:?}");
            cmp::assert_bits_eq(&cmp::flat(&out.f), &cmp::flat(&want.f), &case);
            cmp::assert_bits_eq(&cmp::flat(&out.fshift), &cmp::flat(&want.fshift), &case);
            cmp::assert_bits_eq(&out.coulomb, &want.coulomb, &case);
            cmp::assert_bits_eq(&out.vdw, &want.vdw, &case);
            compared += 3 * n + 3 * NUM_SHIFT_VECTORS + 2 * num_groups * num_groups;
            let mode = if energy { 1 + usize::from(num_groups > 1) } else { 0 };
            *kernels.entry((size, want.kernel, mode)).or_insert(0) += 1;
        }
    }
    println!("reference kernels: {} variants, {compared} values identical", kernels.len());
    // 2 cluster sizes, 3 kinds of electrostatics, 5 of Lennard-Jones, 3 of energies.
    assert_eq!(kernels.len(), 2 * 3 * 5 * 3);
}
