// SPDX-License-Identifier: LGPL-2.1-or-later
//! The kernels for graphics cards against those for processors, on every device of the machine.
//! Without one the tests pass and say so, unless `GMX_ACCEL_REQUIRED` is set.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::print_stderr)]

use std::f64::consts::FRAC_2_SQRT_PI;

use gmx_accel::{Device, devices_for_tests};
use gmx_core::pbc::{NUM_SHIFT_VECTORS, PbcType, calc_shifts, put_atoms_in_box};
use gmx_core::special::erf;
use gmx_core::{GmxError, Matrix3, RVec};
use gmx_nbnxm::constants::{
    CoulombType, InteractionConstants, LjPmeCombination, Modifier, NonbondedSettings,
    ShiftConstants, VdwType,
};
use gmx_nbnxm::gpu::GpuKernel;
use gmx_nbnxm::kernel_gpu_ref::GpuReferenceKernel;
use gmx_nbnxm::kernel_ref::{KernelAtoms, KernelOutput, LjParameters, ReferenceKernel};
use gmx_nbnxm::super_grid::{CLUSTER, CLUSTERS_PER_BIN, SuperClusterGrid};
use gmx_nbnxm::super_list::{GROUP, SuperClusterPairList, super_cluster_pair_list};
use gmx_nbnxm::{EwaldTables, SearchAtoms, atom_pair_list};
use gmx_parallel::Team;
use gmx_testkit::{Gen, boxes};
use gmx_topology::ListOfLists;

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

/// Molecules of six atoms, which exclude each other, in a box of 2.6 by 2.7 by 2.8 nm.
struct System {
    b: Matrix3,
    shifts: [RVec; NUM_SHIFT_VECTORS],
    x: Vec<RVec>,
    charge: Vec<f32>,
    types: Vec<u32>,
    exclusions: ListOfLists,
    /// Three types, and that of places without an atom.
    nbfp: Vec<f32>,
}

const FILLER_TYPE: u32 = 3;

impl System {
    fn new(g: &mut Gen) -> Self {
        let b = boxes::rectangular(2.6, 2.7, 2.8);
        let mut x: Vec<RVec> = Vec::new();
        for k in 0..216 {
            let p = [k / 36, k / 6 % 6, k % 6].map(|v| v as f32 * 0.43 + 0.1);
            for at in [[0.0; 3], [0.1, 0.0, 0.0], [-0.03, 0.095, 0.0]] {
                x.push(std::array::from_fn(|d| p[d] + at[d] + g.f32(-0.02, 0.02)));
            }
        }
        put_atoms_in_box(PbcType::Xyz, &b, &mut x, None).unwrap();
        let n = x.len();
        // 6 C6 and 12 C12 from sigma and epsilon; the last type has neither.
        let atoms: [(f64, f64); 4] = [(0.31, 0.65), (0.25, 0.1), (0.35, 0.4), (0.0, 0.0)];
        let mut nbfp = Vec::new();
        for (si, ei) in atoms {
            for (sj, ej) in atoms {
                let (s6, e) = ((0.5 * (si + sj)).powi(6), (ei * ej).sqrt());
                nbfp.extend([(24.0 * e * s6) as f32, (48.0 * e * s6 * s6) as f32]);
            }
        }
        let mut ranges = vec![0];
        // Two neighbours each, so that some excluded pairs are where forces are switched.
        ranges.extend((1..=n as i32).map(|i| 6 * i));
        let elements = (0..n).flat_map(|i| (i / 6 * 6..i / 6 * 6 + 6).map(|j| j as i32));
        Self {
            shifts: calc_shifts(&b),
            b,
            charge: (0..n).map(|i| [-0.8, 0.5, 0.3][i % 3]).collect(),
            types: (0..n).map(|_| g.below(3) as u32).collect(),
            exclusions: ListOfLists::new(ranges, elements.collect()).unwrap(),
            nbfp,
            x,
        }
    }

    fn list(&self, radius: f32) -> (SuperClusterGrid, SuperClusterPairList, Vec<u32>) {
        let grid = SuperClusterGrid::new(&self.x, &self.charge, &self.b).unwrap();
        let mut list = SuperClusterPairList::default();
        super_cluster_pair_list(
            &grid,
            PbcType::Xyz,
            &self.b,
            radius,
            &self.exclusions,
            (3, 500),
            &Team::default(),
            &mut list,
        )
        .unwrap();
        let types = grid.sorted(&self.types, FILLER_TYPE);
        (grid, list, types)
    }

    /// Forces and energies of the plain kernel for atoms.
    fn reference(&self, ic: &InteractionConstants, lj: &LjParameters) -> KernelOutput {
        let n = self.x.len();
        let tables = EwaldTables::new(ic, 1.0, 0.0, false).unwrap();
        let yes = vec![true; n];
        let of = SearchAtoms { has_lj: &yes, has_charge: &yes, exclusions: &self.exclusions };
        let pairs = atom_pair_list(&self.x, PbcType::Xyz, &self.b, 1.0, &of).unwrap();
        let atoms = KernelAtoms {
            x: &self.x,
            charge: &self.charge,
            atom_type: &self.types,
            energy_group: &[],
        };
        let mut out = KernelOutput::new(n, 1);
        let kernel = ReferenceKernel::new(ic, &tables, lj).unwrap();
        kernel.run(&pairs, &atoms, &self.shifts, true, &mut out).unwrap();
        out
    }
}

/// Results in double precision.
struct Exact {
    f: Vec<[f64; 3]>,
    coulomb: f64,
    vdw: f64,
    /// Sum of the products of distances and forces.
    virial: [f64; 9],
}

/// The interactions of all pairs of atoms in double precision, from the formulas alone.
fn exact(s: &System, ic: &InteractionConstants, lj: &LjParameters) -> Exact {
    let (c, v) = (&ic.coulomb, &ic.vdw);
    let wide = f64::from;
    let (beta, lj_beta) = (wide(c.ewald_coeff), wide(v.ewald_coeff));
    let (n, types) = (s.x.len(), lj.num_types());
    let mut f = vec![[0.0; 3]; n];
    let (mut coulomb, mut vdw, mut virial) = (0.0, 0.0, [0.0; 9]);
    let ewald = c.type_ == CoulombType::Ewald;
    for i in 0..n {
        // What a charge or an atom has with itself.
        let q2 = wide(c.epsfac) * wide(s.charge[i]).powi(2);
        coulomb -= q2 * if ewald { beta * FRAC_2_SQRT_PI / 2.0 } else { wide(c.rf_shift) / 2.0 };
        if lj.pme_rule().is_some() {
            let c6 = wide(lj.matrix()[2 * (types + 1) * s.types[i] as usize]);
            vdw += 0.5 * c6 / 6.0 * lj_beta.powi(6) / 6.0;
        }
        for j in i..n {
            for shift in &s.shifts {
                let d: [f64; 3] =
                    std::array::from_fn(|d| wide(s.x[i][d]) + wide(shift[d]) - wide(s.x[j][d]));
                let r2: f64 = d.iter().map(|d| d * d).sum();
                // An atom and its images: each pair of images is there twice.
                if r2 >= wide(c.cutoff).powi(2) || i == j {
                    continue;
                }
                let r = r2.sqrt();
                let own = i / 6 == j / 6 && shift.iter().all(|&v| v == 0.0);
                assert!(own || i / 6 != j / 6, "a molecule meets its image");
                let on = if own { 0.0 } else { 1.0 };
                let qq = wide(c.epsfac) * wide(s.charge[i]) * wide(s.charge[j]);
                let mut force = if ewald {
                    let z = beta * r;
                    let grid = erf(z) / r - FRAC_2_SQRT_PI * beta * (-z * z).exp();
                    coulomb += qq * (on * (1.0 / r - wide(c.ewald_shift)) - erf(z) / r);
                    qq * (on / r - grid) / r2
                } else {
                    coulomb += qq * (on / r + wide(c.rf_coefficient) * r2 - wide(c.rf_shift));
                    qq * (on / (r2 * r) - 2.0 * wide(c.rf_coefficient))
                };
                if r2 < wide(v.cutoff).powi(2) {
                    let (ti, tj) = (s.types[i] as usize, s.types[j] as usize);
                    let at = 2 * (ti * types + tj);
                    let (c6, c12) = (wide(lj.matrix()[at]), wide(lj.matrix()[at + 1]));
                    let whole6 = r2.powi(-3);
                    let mut fr = on * (c12 * whole6 * whole6 - c6 * whole6);
                    let (disp, rep) = (&v.dispersion_shift, &v.repulsion_shift);
                    let mut e = on * c12 * (whole6 * whole6 + wide(rep.cpot)) / 12.0
                        - on * c6 * (whole6 + wide(disp.cpot)) / 6.0;
                    let t = (r - wide(v.switch_distance)).max(0.0);
                    if v.modifier == Modifier::ForceSwitch {
                        let term = |s: &ShiftConstants| (wide(s.c2) + wide(s.c3) * t) * t * t * r;
                        // Excluded pairs too (F-158).
                        fr += c12 * term(rep) - c6 * term(disp);
                        let area = |s: &ShiftConstants| {
                            (wide(s.c2) / 3.0 + wide(s.c3) / 4.0 * t) * t.powi(3)
                        };
                        e -= c12 * area(rep) - c6 * area(disp);
                    } else if v.modifier == Modifier::PotentialSwitch {
                        let [a, b, c] = [v.switch.c3, v.switch.c4, v.switch.c5].map(wide);
                        let sw = 1.0 + ((c * t + b) * t + a) * t.powi(3);
                        fr = fr * sw - r * e * ((5.0 * c * t + 4.0 * b) * t + 3.0 * a) * t * t;
                        e *= sw;
                    }
                    if let Some(rule) = lj.pme_rule() {
                        let of = |t: usize| {
                            let p = lj.combination_parameters();
                            (wide(p[2 * t]), wide(p[2 * t + 1]))
                        };
                        let ((a, b), (a2, b2)) = (of(ti), of(tj));
                        let grid = match rule {
                            LjPmeCombination::Geometric => a * a2,
                            LjPmeCombination::LorentzBerthelot => b * b2 * (a + a2).powi(6),
                        };
                        let x = lj_beta * lj_beta * r2;
                        let gone = (-x).exp() * (1.0 + x + x * x / 2.0);
                        fr += grid * (whole6 * (1.0 - gone) - (-x).exp() * lj_beta.powi(6) / 6.0);
                        e += grid / 6.0 * (whole6 * (1.0 - gone) + on * wide(v.ewald_shift));
                    }
                    force += fr / r2;
                    vdw += e;
                }
                for k in 0..3 {
                    f[i][k] += force * d[k];
                    f[j][k] -= force * d[k];
                }
                for k in 0..9 {
                    virial[k] += force * d[k / 3] * d[k % 3];
                }
            }
        }
    }
    Exact { f, coulomb, vdw, virial }
}

fn settings(coulomb_type: CoulombType, vdw: (VdwType, Modifier), rvdw: f32) -> NonbondedSettings {
    NonbondedSettings {
        coulomb_type,
        coulomb_modifier: Modifier::PotentialShift,
        rcoulomb: 0.9,
        epsilon_r: 1.0,
        epsilon_rf: 0.0,
        ewald_rtol: 1e-5,
        vdw_type: vdw.0,
        vdw_modifier: vdw.1,
        rvdw,
        rvdw_switch: 0.65,
        ewald_rtol_lj: 1e-3,
    }
}

/// Largest component of the forces.
fn size(f: &[RVec]) -> f32 {
    f.iter().flatten().fold(0.0, |m, v| m.max(v.abs()))
}

/// Differences over forces, as root mean squares (class T1 of SPECS §13).
fn difference(pairs: impl Iterator<Item = (RVec, [f64; 3])>) -> f64 {
    let (mut off, mut all) = (0.0, 0.0);
    for (got, want) in pairs {
        for d in 0..3 {
            off += (f64::from(got[d]) - want[d]).powi(2);
            all += want[d].powi(2);
        }
    }
    (off / all).sqrt()
}

#[test]
fn all_forms_agree_with_their_formulas() {
    let lj_forms = [
        (VdwType::Cut, Modifier::None, None),
        (VdwType::Cut, Modifier::PotentialShift, None),
        (VdwType::Cut, Modifier::ForceSwitch, None),
        (VdwType::Cut, Modifier::PotentialSwitch, None),
        (VdwType::Pme, Modifier::PotentialShift, Some(LjPmeCombination::Geometric)),
        (VdwType::Pme, Modifier::PotentialShift, Some(LjPmeCombination::LorentzBerthelot)),
    ];
    let coulomb_forms =
        [(CoulombType::ReactionField, 0.9), (CoulombType::Ewald, 0.9), (CoulombType::Ewald, 0.75)];
    on_all(|device| {
        let mut g = Gen::new(0x5301);
        for round in 0..36 {
            let s = System::new(&mut g);
            let (type_, modifier, rule) = lj_forms[round % 6];
            let (coulomb, rvdw) = coulomb_forms[round / 6 % 3];
            let what = format!("round {round}: {coulomb:?} {rvdw} {type_:?} {modifier:?} {rule:?}");
            let ic =
                InteractionConstants::new(&settings(coulomb, (type_, modifier), rvdw)).unwrap();
            let lj = LjParameters::new(s.nbfp.clone(), rule).unwrap();
            let want = exact(&s, &ic, &lj);
            // The plain kernel for processors has the same formulas and fewer digits.
            let plain = s.reference(&ic, &lj);
            let off = difference(plain.f.iter().copied().zip(want.f.iter().copied()));
            let limit = if rule.is_some() { 1e-3 } else { 5e-6 };
            assert!(off < limit, "{what}: forces of the plain kernel differ by {off}");

            let (grid, list, types) = s.list(1.0);
            // The second half adds as cards without atomic numbers of this kind do.
            let native = device.adds_floats() && round < 18;
            let mut kernel = GpuKernel::with_additions(device, &ic, &lj, native).unwrap();
            kernel.set_list(&list, &grid, &types).unwrap();
            for sums in [true, false] {
                let mut out = KernelOutput::new(grid.atoms().len(), 1);
                kernel.start(grid.xq(), &s.shifts, sums).unwrap().finish(&mut out).unwrap();
                let got = |atom: usize| out.f[grid.places()[atom] as usize];
                let off = difference(want.f.iter().enumerate().map(|(a, &f)| (got(a), f)));
                assert!(off < 2e-6, "{what}: forces differ by {off}");
                if !sums {
                    assert_eq!((out.coulomb[0], out.vdw[0]), (0.0, 0.0), "{what}");
                    assert_eq!(out.fshift, [[0.0; 3]; NUM_SHIFT_VECTORS], "{what}");
                    continue;
                }
                let mut virial = [0.0; 9];
                let atoms = (0..s.x.len()).map(|a| (s.x[a], got(a)));
                for (x, f) in atoms.chain(s.shifts.into_iter().zip(out.fshift)) {
                    for k in 0..9 {
                        virial[k] += f64::from(x[k / 3]) * f64::from(f[k % 3]);
                    }
                }
                let size = want.virial.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                for (got, want) in virial.iter().zip(want.virial) {
                    assert!((got - want).abs() < 1.5e-5 * size, "{what}: virial {got} {want}");
                }
                for (got, want, limit) in
                    [(out.coulomb[0], want.coulomb, 2e-5), (out.vdw[0], want.vdw, 1e-6)]
                {
                    let off = f64::from(got) - want;
                    assert!(off.abs() < limit * want.abs(), "{what}: energy {got} {want}");
                }
            }
        }
    });
}

#[test]
fn shift_forces_agree_with_the_plain_kernel_for_the_same_list() {
    on_all(|device| {
        let mut g = Gen::new(0x5302);
        // The approximation of the Ewald correction is off by up to 6e-7 for each pair, which is
        // more of a shift force: there most of the pairs cancel.
        for (coulomb, limit) in [(CoulombType::ReactionField, 5e-6), (CoulombType::Ewald, 2e-5)] {
            let s = System::new(&mut g);
            let set = settings(coulomb, (VdwType::Cut, Modifier::PotentialShift), 0.9);
            let ic = InteractionConstants::new(&set).unwrap();
            let lj = LjParameters::new(s.nbfp.clone(), None).unwrap();
            let tables = EwaldTables::new(&ic, 1.0, 0.0, false).unwrap();
            let (grid, list, types) = s.list(1.0);
            let mut want = KernelOutput::new(grid.atoms().len(), 1);
            let plain = GpuReferenceKernel::new(&ic, &tables, &lj).unwrap();
            plain.run(&list, &grid, &types, &s.shifts, true, &mut want).unwrap();
            let mut kernel = GpuKernel::new(device, &ic, &lj).unwrap();
            kernel.set_list(&list, &grid, &types).unwrap();
            // Results are added to what is there.
            let mut out = KernelOutput::new(grid.atoms().len(), 1);
            for _ in 0..2 {
                kernel.start(grid.xq(), &s.shifts, true).unwrap().finish(&mut out).unwrap();
            }
            let off = difference(
                out.f
                    .iter()
                    .map(|f| f.map(|v| 0.5 * v))
                    .zip(want.f.iter().map(|f| f.map(f64::from))),
            );
            assert!(off < 5e-6, "forces differ by {off}");
            let half = out.fshift.iter().map(|f| f.map(|v| 0.5 * v));
            let off = difference(half.zip(want.fshift.iter().map(|f| f.map(f64::from))));
            assert!(off < limit, "shift forces differ by {off}");
            assert!((0.5 * out.coulomb[0] - want.coulomb[0]).abs() < 0.4);
            assert!((0.5 * out.vdw[0] - want.vdw[0]).abs() < 2e-5 * want.vdw[0].abs().max(1000.0));
        }
    });
}

#[test]
fn pruning_leaves_all_pairs_inside_the_radius_and_the_forces() {
    on_all(|device| {
        let mut g = Gen::new(0x5303);
        let mut s = System::new(&mut g);
        let set = settings(CoulombType::Ewald, (VdwType::Cut, Modifier::PotentialShift), 0.9);
        let ic = InteractionConstants::new(&set).unwrap();
        let lj = LjParameters::new(s.nbfp.clone(), None).unwrap();
        let mut kernel = GpuKernel::new(device, &ic, &lj).unwrap();
        let (mut grid, list, types) = s.list(1.1);
        kernel.set_list(&list, &grid, &types).unwrap();
        let all: Vec<u32> = list.groups().iter().map(|g| g.halves[0].pairs).collect();
        assert_eq!(kernel.pairs_left().unwrap(), all);
        let ones = |of: &[u32]| of.iter().map(|m| m.count_ones()).sum::<u32>();

        // A smaller radius first: what it leaves out comes back.
        for radius in [0.5, 0.92, 1.1] {
            for x in s.x.as_flattened_mut() {
                *x += g.f32(-0.02, 0.02);
            }
            grid.set_positions(&s.x).unwrap();
            kernel.prune(grid.xq(), &s.shifts, radius).unwrap();
            let left = kernel.pairs_left().unwrap();
            let mut checked = 0;
            for e in list.bins() {
                for at in e.start as usize..e.end as usize {
                    let group = &list.groups()[at];
                    for bit in 0..GROUP * CLUSTERS_PER_BIN {
                        let ci = e.bin as usize * CLUSTERS_PER_BIN + bit % CLUSTERS_PER_BIN;
                        let cj = group.clusters[bit / CLUSTERS_PER_BIN] as usize;
                        let mut least = f32::INFINITY;
                        for k in 0..CLUSTER * CLUSTER {
                            let a = grid.xq()[ci * CLUSTER + k % CLUSTER];
                            let b = grid.xq()[cj * CLUSTER + k / CLUSTER];
                            let shift = s.shifts[e.shift as usize];
                            let d2 = (0..3).map(|d| (a[d] + shift[d] - b[d]).powi(2)).sum();
                            least = least.min(d2);
                        }
                        let of_list = all[at] >> bit & 1 == 1;
                        let got = left[at] >> bit & 1 == 1;
                        // Rounding may decide for distances at the radius.
                        if (least - radius * radius).abs() > 1e-5 {
                            assert_eq!(got, of_list && least < radius * radius);
                            checked += 1;
                        }
                    }
                }
            }
            assert!(checked > 5_000, "{checked}");
            assert!(ones(&left) < ones(&all));
            if radius < 0.9 {
                assert!(ones(&left) < ones(&all) / 2);
                continue;
            }
            let mut out = KernelOutput::new(grid.atoms().len(), 1);
            kernel.start(grid.xq(), &s.shifts, false).unwrap().finish(&mut out).unwrap();
            let mut want = KernelOutput::new(grid.atoms().len(), 1);
            let mut whole = GpuKernel::new(device, &ic, &lj).unwrap();
            whole.set_list(&list, &grid, &types).unwrap();
            whole.start(grid.xq(), &s.shifts, false).unwrap().finish(&mut want).unwrap();
            let scale = size(&want.f);
            for (got, want) in out.f.iter().flatten().zip(want.f.iter().flatten()) {
                assert!((got - want).abs() < 1e-6 * scale, "{got} {want}");
            }
        }
    });
}

/// With positions of the card, in the order of the atoms, and forces that stay there.
#[test]
fn positions_and_forces_can_stay_on_the_card() {
    on_all(|device| {
        let mut g = Gen::new(0x5305);
        let mut s = System::new(&mut g);
        let set = settings(CoulombType::Ewald, (VdwType::Cut, Modifier::PotentialShift), 0.9);
        let ic = InteractionConstants::new(&set).unwrap();
        let lj = LjParameters::new(s.nbfp.clone(), None).unwrap();
        let mut kernel = GpuKernel::new(device, &ic, &lj).unwrap();
        let (mut grid, list, types) = s.list(1.1);
        kernel.set_list(&list, &grid, &types).unwrap();
        // This one brings the charges.
        kernel.prune(grid.xq(), &s.shifts, 1.0).unwrap();
        for x in s.x.as_flattened_mut() {
            *x += g.f32(-0.02, 0.02);
        }
        let x = device.buffer("positions", s.x.len()).unwrap();
        device.upload(&x, &s.x).unwrap();
        kernel.take_positions(&x, &s.shifts).unwrap();
        kernel.prune_there(0.95).unwrap();
        let mut got = KernelOutput::new(grid.atoms().len(), 1);
        kernel.start_there(true).unwrap().finish(&mut got).unwrap();
        kernel.launch().unwrap();
        let (f, places) = kernel.forces().unwrap();
        assert_eq!(places.len(), s.x.len());
        let mut stream = device.stream();
        let stay = stream.read(f).unwrap();
        let stay = stay.wait(&stream.submit().unwrap()).unwrap();

        grid.set_positions(&s.x).unwrap();
        let mut want = KernelOutput::new(grid.atoms().len(), 1);
        let mut other = GpuKernel::new(device, &ic, &lj).unwrap();
        other.set_list(&list, &grid, &types).unwrap();
        other.prune(grid.xq(), &s.shifts, 0.95).unwrap();
        other.start(grid.xq(), &s.shifts, true).unwrap().finish(&mut want).unwrap();
        let scale = size(&want.f);
        for ((a, b), want) in got.f.iter().zip(&stay).zip(&want.f) {
            for d in 0..3 {
                assert!((a[d] - want[d]).abs() < 1e-6 * scale);
                assert!((b[d] - want[d]).abs() < 1e-6 * scale);
            }
        }
        assert!((got.coulomb[0] - want.coulomb[0]).abs() < 1e-5 * want.coulomb[0].abs());
        let few = device.buffer("positions", 3).unwrap();
        let refused = kernel.take_positions(&few, &s.shifts);
        assert!(matches!(refused, Err(GmxError::InvalidInput(_))));
    });
}

/// Two atoms at exactly a cut-off do not interact, as in the kernels for processors.
#[test]
fn the_cut_offs_do_not_belong_to_the_range() {
    on_all(|device| {
        let b = boxes::rectangular(2.6, 2.7, 2.8);
        let shifts = calc_shifts(&b);
        let nbfp = vec![0.0157, 3.16e-5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let lj = LjParameters::new(nbfp, None).unwrap();
        // The force at `distance`, with the second cut-off for Lennard-Jones.
        let force = |distance: f32, rvdw: f32, q: f32| {
            let mut set =
                settings(CoulombType::Ewald, (VdwType::Cut, Modifier::PotentialShift), rvdw);
            set.rcoulomb = 0.75;
            let ic = InteractionConstants::new(&set).unwrap();
            let x = [[0.5, 1.0, 1.0], [0.5 + distance, 1.0, 1.0]];
            let grid = SuperClusterGrid::new(&x, &[q, -q], &b).unwrap();
            let own = ListOfLists::new(vec![0, 1, 2], vec![0, 1]).unwrap();
            let mut list = SuperClusterPairList::default();
            let (size, team) = ((1, 0), Team::default());
            super_cluster_pair_list(&grid, PbcType::Xyz, &b, 1.0, &own, size, &team, &mut list)
                .unwrap();
            let mut kernel = GpuKernel::new(device, &ic, &lj).unwrap();
            kernel.set_list(&list, &grid, &grid.sorted(&[0, 0], 1)).unwrap();
            let mut out = KernelOutput::new(grid.atoms().len(), 1);
            kernel.start(grid.xq(), &shifts, false).unwrap().finish(&mut out).unwrap();
            out.f[grid.places()[0] as usize][0]
        };
        assert_eq!(force(0.75, 0.75, 0.4), 0.0);
        assert!(force(0.749, 0.75, 0.0).abs() > 0.01);
        assert_eq!(force(0.5, 0.5, 0.0), 0.0);
        assert!(force(0.499, 0.5, 0.0).abs() > 0.1);
    });
}

#[test]
fn input_without_a_meaning_is_refused() {
    fn invalid<T>(r: Result<T, GmxError>) {
        assert!(matches!(r, Err(GmxError::InvalidInput(_))));
    }
    on_all(|device| {
        let s = System::new(&mut Gen::new(0x5304));
        let plain = (VdwType::Cut, Modifier::PotentialShift);
        let ic = |c, v, rvdw| InteractionConstants::new(&settings(c, v, rvdw)).unwrap();
        let lj = LjParameters::new(s.nbfp.clone(), None).unwrap();
        invalid(GpuKernel::new(device, &ic(CoulombType::ReactionField, plain, 0.8), &lj));
        invalid(GpuKernel::new(device, &ic(CoulombType::Ewald, plain, 1.0), &lj));
        let grid_lj = (VdwType::Pme, Modifier::PotentialShift);
        invalid(GpuKernel::new(device, &ic(CoulombType::Ewald, grid_lj, 0.9), &lj));

        let mut kernel = GpuKernel::new(device, &ic(CoulombType::Ewald, plain, 0.9), &lj).unwrap();
        let (grid, list, mut types) = s.list(1.0);
        invalid(kernel.start(grid.xq(), &s.shifts, false));
        invalid(kernel.prune(grid.xq(), &s.shifts, 0.9));
        invalid(kernel.pairs_left());
        invalid(kernel.set_list(&list, &grid, &types[1..]));
        kernel.set_list(&list, &grid, &types).unwrap();
        types[5] = 4;
        invalid(kernel.set_list(&list, &grid, &types));
        let small = SuperClusterGrid::new(&s.x[..30], &s.charge[..30], &s.b).unwrap();
        invalid(kernel.set_list(&list, &small, &vec![0; small.atoms().len()]));
        invalid(kernel.start(&grid.xq()[1..], &s.shifts, false));
        for radius in [0.0, -1.0, f32::NAN, 1.01] {
            invalid(kernel.prune(grid.xq(), &s.shifts, radius));
        }
        let running = kernel.start(grid.xq(), &s.shifts, false).unwrap();
        invalid(running.finish(&mut KernelOutput::new(3, 1)));
        let running = kernel.start(grid.xq(), &s.shifts, true).unwrap();
        invalid(running.finish(&mut KernelOutput::new(grid.atoms().len(), 2)));

        // No atoms, and no pairs.
        let none = SuperClusterGrid::new(&[], &[], &s.b).unwrap();
        kernel.set_list(&SuperClusterPairList::default(), &none, &[]).unwrap();
        let mut out = KernelOutput::new(0, 1);
        kernel.start(&[], &s.shifts, true).unwrap().finish(&mut out).unwrap();
        assert_eq!((out.coulomb[0], out.vdw[0]), (0.0, 0.0));
    });
}
