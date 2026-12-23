// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package.
//
// Copyright 1991- The GROMACS Authors
// and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
// Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
//
// GROMACS is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public License
// as published by the Free Software Foundation; either version 2.1
// of the License, or (at your option) any later version.
//
// GROMACS is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with GROMACS; if not, see
// https://www.gnu.org/licenses, or write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
//
// If you want to redistribute modifications to GROMACS, please
// consider that scientific software is very special. Version
// control is crucial - bugs must be traceable. We will be happy to
// consider code for inclusion in the official distribution, but
// derived work must not be called official GROMACS. Details are found
// in the README & COPYING files - if they are missing, get the
// official version at https://www.gromacs.org.
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/nbnxm/simd_kernel.h @ ee69e670
// Ported from: src/gromacs/nbnxm/simd_kernel_inner.h @ ee69e670
// Ported from: src/gromacs/nbnxm/simd_prune_kernel.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/simd_coulomb_functions.h @ ee69e670
// Ported from: src/gromacs/nbnxm/simd_lennardjones_functions.h @ ee69e670
// Ported from: src/gromacs/nbnxm/atomdata.cpp @ ee69e670
// Ported from: src/gromacs/simd/include/gromacs/simd/simd_math.h @ ee69e670

//! Forces of a list of pairs of clusters with vector instructions (`nbnxmKernelSimd`).
//!
//! Tolerance class **T1** against [`crate::kernel_ref`], which is bit for bit the kernel of
//! upstream without vector instructions: the same formulas with fused operations, another order of sums, and an analytical Ewald correction
//! in place of the table. The energy of an atom with its own Ewald charge is the exact one
//! rather than that of the table, as upstream.
//!
//! One kernel stands for all. With 128 and 256 bits j-clusters are as long as a vector, 4 and 8
//! atoms, and the four atoms of the i-cluster are taken one after the other (4xM). With 512 bits
//! two atoms of the i-cluster meet a j-cluster of 8 atoms in one vector (2xMM).
//!
//! A list for many steps has pairs that are out of range at most of them. [`VectorKernel::prune`]
//! takes a shorter one out of it, which is good for a few steps (T0).
//!
//! # Differences from upstream
//!
//! * The inverse square root is a square root and a division, which round correctly and are the
//!   same on all processors; upstream refines an estimate. A refined estimate was slower here with
//!   256 bits, and with 512 bits no more than 3% faster.
//! * Energies of clusters are added up in double precision.
//! * Upstream has one list and one array of forces per thread. Here their number does not
//!   depend on the threads, so that all sums have the same order for any number of them.
//! * Without a cut-off modifier for a combination rule upstream reads the tolerance from
//!   `GMX_LJCOMB_TOL` and the choice from `GMX_NO_LJ_COMB_RULE`; here the rule is found with
//!   the default tolerance.
//! * With negative parameters no combination rule is used (F-157).
//! * Upstream has 2xMM for vectors of 256 bits, too, and lets the user choose. Here the layout
//!   follows from the vectors.
//! * There is no kernel for Lennard-Jones PME with a Lorentz-Berthelot grid, as upstream.

use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS};
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_parallel::Team;
pub use gmx_simd::Level;
#[cfg(target_arch = "x86_64")]
use gmx_simd::wide::{V3, V4, b16, cast, f32x8, f32x16};
use gmx_simd::{Simd, WithSimd};

use crate::cluster_list::{BLOCK, ClusterPairList, diagonal_mask};
use crate::constants::InteractionConstants;
use crate::grid::{ClusterGrid, I_CLUSTER};
use crate::kernel_ref::{
    CoulombKernel, INTERACTION_MASK_ALL, JEntry, KernelOutput, LjParameters, MIN_DISTANCE_SQUARED,
    VdwKernel,
};

const RF: u8 = 0;
const EWALD: u8 = 1;
const EWALD_TWIN: u8 = 2;

const CUT_MATRIX: u8 = 0;
const CUT_GEOMETRIC: u8 = 1;
const CUT_LORENTZ_BERTHELOT: u8 = 2;
const FORCE_SWITCH: u8 = 3;
const POTENTIAL_SWITCH: u8 = 4;
const LJ_EWALD: u8 = 5;

const NO_ENERGY: u8 = 0;
const ENERGY: u8 = 1;
const ENERGY_GROUPS: u8 = 2;

const LJ_ONLY: u8 = 0;
const LJ_COULOMB: u8 = 1;
const HALF_LJ_COULOMB: u8 = 2;

/// How the parameters of pairs are found (`LJCombinationRule`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CombinationRule {
    /// The product of one parameter per atom for C6, and one for C12.
    Geometric,
    /// The mean of the diameters, and the root of the product of the depths.
    LorentzBerthelot,
    /// A matrix over the pairs of types.
    None,
}

/// A kernel with its constants and parameters, for all steps of a run.
#[derive(Debug, Clone)]
pub struct VectorKernel {
    level: Level,
    ic: InteractionConstants,
    coulomb: CoulombKernel,
    vdw: VdwKernel,
    rule: CombinationRule,
    /// Types of atoms, and one more for places without an atom.
    num_types: usize,
    /// `6 C6`, `12 C12` for every pair of types.
    nbfp: Vec<f32>,
    /// Two parameters per type for the rule, or the geometric one of the Ewald grid.
    comb: [Vec<f32>; 2],
}

/// The atoms of the clusters but for their positions.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ClusterAtoms {
    /// Types of atoms the kernel has parameters for.
    num_types: usize,
    charge: Vec<f32>,
    atom_type: Vec<u32>,
    comb: [Vec<f32>; 2],
    group: Vec<u16>,
}

/// `sixthroot`.
fn sixth_root(x: f32) -> f32 {
    x.cbrt().sqrt()
}

/// `gmx_within_tol`.
fn within_tolerance(a: impl Into<f64>, b: impl Into<f64>) -> bool {
    const TOLERANCE: f64 = 1e-5_f32 as f64;
    let (a, b) = (a.into(), b.into());
    (a - b).abs() <= TOLERANCE * 0.5 * (a.abs() + b.abs())
}

/// Whether a rule gives the parameters of all pairs (`nbnxm_atomdata_params_init`).
///
/// The test of upstream for the geometric rule compares squares, so that it takes negative
/// parameters for positive ones, and roots of negative ones are not numbers (F-157). No rule
/// is used for these here.
fn combination_rule(matrix: &[f32], num_types: usize) -> CombinationRule {
    let at =
        |i: usize, j: usize| (matrix[2 * (i * num_types + j)], matrix[2 * (i * num_types + j) + 1]);
    let sixth_twelfth =
        |(c6, c12): (f32, f32)| ((f64::from(c6) / 6.0) as f32, (f64::from(c12) / 12.0) as f32);
    let depth = |c6: f32, c12: f32| 0.25 * f64::from(c6) * f64::from(c6) / f64::from(c12);
    let mut lorentz_berthelot = true;
    let sigma_epsilon: Vec<(f32, f32)> = (0..num_types)
        .map(|i| {
            let (c6, c12) = sixth_twelfth(at(i, i));
            if c6 > 0.0 && c12 > 0.0 {
                (sixth_root(c12 / c6), depth(c6, c12) as f32)
            } else {
                // The rule has no place for only one of the two.
                lorentz_berthelot &= c6 == 0.0 && c12 == 0.0;
                (0.0, 0.0)
            }
        })
        .collect();
    let mut geometric = matrix.iter().all(|&c| c >= 0.0);
    for i in 0..num_types {
        for j in 0..num_types {
            let ((c6, c12), (i6, i12), (j6, j12)) = (at(i, j), at(i, i), at(j, j));
            geometric &=
                within_tolerance(c6 * c6, i6 * j6) && within_tolerance(c12 * c12, i12 * j12);
            let (c6, c12) = sixth_twelfth((c6, c12));
            let ((si, ei), (sj, ej)) = (sigma_epsilon[i], sigma_epsilon[j]);
            lorentz_berthelot &= (c6 == 0.0 && c12 == 0.0 && (ei == 0.0 || ej == 0.0))
                || (c6 > 0.0
                    && c12 > 0.0
                    && within_tolerance(sixth_root(c12 / c6), 0.5 * f64::from(si + sj))
                    && within_tolerance(depth(c6, c12), (ei * ej).sqrt()));
        }
    }
    match (geometric, lorentz_berthelot) {
        (true, _) => CombinationRule::Geometric,
        (_, true) => CombinationRule::LorentzBerthelot,
        _ => CombinationRule::None,
    }
}

impl VectorKernel {
    /// The kernel for these interactions with the instructions of `level`, or `None` when
    /// there is none: for Lennard-Jones PME with a Lorentz-Berthelot grid, and for vectors of
    /// other than 4, 8 or 16 numbers. `coulomb` and `vdw` are those of the reference kernel.
    #[must_use]
    pub fn new(
        level: Level,
        ic: &InteractionConstants,
        (coulomb, vdw): (CoulombKernel, VdwKernel),
        lj: &LjParameters,
    ) -> Option<Self> {
        if vdw == VdwKernel::EwaldLorentzBerthelot || !matches!(level.width(), 4 | 8 | 16) {
            return None;
        }
        let n = lj.num_types();
        let num_types = n + 1;
        let mut nbfp = vec![0.0; 2 * num_types * num_types];
        if n > 0 {
            for (to, from) in
                nbfp.chunks_exact_mut(2 * num_types).zip(lj.matrix().chunks_exact(2 * n))
            {
                to[..2 * n].copy_from_slice(from);
            }
        }
        let rule = if vdw == VdwKernel::Cut {
            combination_rule(lj.matrix(), n)
        } else {
            CombinationRule::None
        };
        let comb = |(c6, c12): (f32, f32)| match rule {
            CombinationRule::LorentzBerthelot if c6 > 0.0 && c12 > 0.0 => {
                ((0.5 * f64::from(sixth_root(c12 / c6))) as f32, (c6 * c6 / c12).sqrt())
            }
            CombinationRule::LorentzBerthelot => (0.0, 0.0),
            // Also what the Ewald grid is made with.
            CombinationRule::Geometric | CombinationRule::None => (c6.sqrt(), c12.sqrt()),
        };
        let diagonal = nbfp.chunks_exact(2).step_by(num_types + 1).map(|p| comb((p[0], p[1])));
        let (a, b) = diagonal.unzip();
        Some(Self { level, ic: *ic, coulomb, vdw, rule, num_types, nbfp, comb: [a, b] })
    }

    /// Atoms of a j-cluster that the kernel needs.
    #[must_use]
    pub fn j_cluster_size(&self) -> usize {
        self.level.width().min(8)
    }

    /// The combination rule found in the parameters.
    #[must_use]
    pub fn combination_rule(&self) -> CombinationRule {
        self.rule
    }

    /// Sorts what the kernel needs of atoms into clusters (`nbnxm_atomdata_set`).
    /// `energy_group` can be empty for one energy group.
    ///
    /// # Errors
    /// `InvalidInput` for arrays that do not fit the clusters and types out of range.
    pub fn atoms(
        &self,
        grid: &ClusterGrid,
        charge: &[f32],
        atom_type: &[u32],
        energy_group: &[u16],
    ) -> GmxResult<ClusterAtoms> {
        let n = grid.num_atoms();
        if charge.len() != n
            || atom_type.len() != n
            || atom_type.iter().any(|&t| t as usize >= self.num_types - 1)
            || !(energy_group.is_empty() || energy_group.len() == n)
        {
            return Err(bad("the atoms do not fit the clusters or the parameters"));
        }
        let atom_type = grid.sorted(atom_type, self.num_types as u32 - 1);
        let of_types = |p: &[f32]| atom_type.iter().map(|&t| p[t as usize]).collect();
        Ok(ClusterAtoms {
            num_types: self.num_types,
            charge: grid.sorted(charge, 0.0),
            comb: [of_types(&self.comb[0]), of_types(&self.comb[1])],
            group: grid.sorted(energy_group, 0),
            atom_type,
        })
    }

    /// Takes the pairs of clusters out of `outer` that have a pair of atoms within `radius` now,
    /// for each part of the list. The entries keep their order.
    ///
    /// # Errors
    /// `InvalidInput` when list and clusters do not belong together.
    pub fn prune(
        &self,
        outer: &[ClusterPairList],
        grid: &ClusterGrid,
        shift_vectors: &[RVec; NUM_SHIFT_VECTORS],
        radius: f32,
        team: &Team,
        inner: &mut Vec<ClusterPairList>,
    ) -> GmxResult<()> {
        if grid.j_cluster_size() != self.j_cluster_size() || !outer.iter().all(|l| l.is_of(grid)) {
            return Err(bad("the list and the clusters do not fit together"));
        }
        let radius2 = radius * radius;
        inner.resize_with(outer.len(), ClusterPairList::default);
        team.for_each(outer.iter().zip(inner).collect(), |(outer, inner)| {
            run_at(self.level, Prune { outer, x: grid.x(), shift_vectors, radius2, inner });
        });
        Ok(())
    }

    /// Adds forces and shift forces of all pairs in the parts of a list, and with `energy` the
    /// energies, to `out`, whose atoms are in their own order. The list must be one of this
    /// grid: of another one only the size is noticed. `buffers` only saves making new ones.
    ///
    /// The result does not depend on the number of threads in `team`.
    ///
    /// # Errors
    /// `InvalidInput` when list, clusters and atoms do not belong together.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        lists: &[ClusterPairList],
        grid: &ClusterGrid,
        atoms: &ClusterAtoms,
        shift_vectors: &[RVec; NUM_SHIFT_VECTORS],
        energy: bool,
        team: &Team,
        buffers: &mut KernelBuffers,
        out: &mut KernelOutput,
    ) -> GmxResult<()> {
        let places = grid.atoms().len();
        if grid.j_cluster_size() != self.j_cluster_size()
            || !lists.iter().all(|l| l.is_of(grid))
            || (atoms.num_types, atoms.charge.len()) != (self.num_types, places)
        {
            return Err(bad("the list, the clusters and the atoms do not fit together"));
        }
        let groups = out.num_energy_groups;
        if out.f.len() != grid.num_atoms()
            || energy
                && (groups == 0
                    || out.coulomb.len() != groups * groups
                    || out.vdw.len() != groups * groups
                    || atoms.group.iter().any(|&g| usize::from(g) >= groups))
        {
            return Err(bad("the output does not fit the atoms"));
        }
        let KernelBuffers { parts, total } = buffers;
        parts.resize_with(lists.len(), PartOutput::default);
        team.for_each(lists.iter().zip(&mut *parts).collect(), |(list, part)| {
            part.clear(list, places, if energy { groups * groups } else { 0 });
            let job = Job { kernel: self, list, grid, atoms, shift_vectors, groups, out: part };
            job.run(energy);
        });
        // `reduceForces`. Each block of places gets its forces from the parts in their order.
        total.resize(3 * places, 0.0);
        let parts = &*parts;
        let blocks = total.chunks_mut(3 * BLOCK * BLOCKS_AT_A_TIME).enumerate().collect();
        team.for_each(blocks, |(piece, total): (usize, &mut [f32])| {
            for (block, total) in (piece * BLOCKS_AT_A_TIME..).zip(total.chunks_mut(3 * BLOCK)) {
                total.fill(0.0);
                for (_, part) in lists.iter().zip(parts).filter(|(l, _)| l.touched()[block]) {
                    let f = &part.f[3 * BLOCK * block..][..total.len()];
                    total.iter_mut().zip(f).for_each(|(to, f)| *to += f);
                }
            }
        });
        let (total, width) = (&*total, self.j_cluster_size());
        let pieces = out.f.chunks_mut(ATOMS_AT_A_TIME).zip(grid.places().chunks(ATOMS_AT_A_TIME));
        team.for_each(pieces.collect(), |(f, places): (&mut [RVec], &[u32])| {
            for (f, &place) in f.iter_mut().zip(places) {
                let (cluster, i) = (place as usize / width, place as usize % width);
                (0..3).for_each(|d| f[d] += total[(3 * cluster + d) * width + i]);
            }
        });
        let mut sums =
            Sums { coulomb: vec![0.0; groups * groups], vdw: vec![0.0; groups * groups] };
        for part in parts {
            for (to, f) in out.fshift.iter_mut().zip(&part.fshift) {
                (0..3).for_each(|d| to[d] += f[d]);
            }
            let add = |to: &mut [f64], v: &[f64]| to.iter_mut().zip(v).for_each(|(a, b)| *a += b);
            add(&mut sums.coulomb, &part.sums.coulomb);
            add(&mut sums.vdw, &part.sums.vdw);
        }
        if energy {
            let add = |to: &mut [f32], v: &[f64]| {
                to.iter_mut().zip(v).for_each(|(to, v)| *to += *v as f32);
            };
            add(&mut out.coulomb, &sums.coulomb);
            add(&mut out.vdw, &sums.vdw);
        }
        Ok(())
    }
}

/// Blocks of places and atoms that one thread takes at a time.
const BLOCKS_AT_A_TIME: usize = 16;
const ATOMS_AT_A_TIME: usize = 1024;

/// Memory of [`VectorKernel::run`], for use in the next step.
#[derive(Debug, Clone, Default)]
pub struct KernelBuffers {
    parts: Vec<PartOutput>,
    /// Forces of all parts in the order of places.
    total: Vec<f32>,
}

/// What one part of a list gives.
#[derive(Debug, Clone)]
struct PartOutput {
    /// In the order of places. Only the blocks that the list touches are ever used.
    f: Vec<f32>,
    fshift: [RVec; NUM_SHIFT_VECTORS],
    sums: Sums,
}

impl Default for PartOutput {
    fn default() -> Self {
        Self { f: Vec::new(), fshift: [[0.0; 3]; NUM_SHIFT_VECTORS], sums: Sums::default() }
    }
}

impl PartOutput {
    fn clear(&mut self, list: &ClusterPairList, places: usize, num_energies: usize) {
        self.f.resize(3 * places, 0.0);
        for (f, _) in self.f.chunks_mut(3 * BLOCK).zip(list.touched()).filter(|(_, t)| **t) {
            f.fill(0.0);
        }
        self.fshift = [[0.0; 3]; NUM_SHIFT_VECTORS];
        for sums in [&mut self.sums.coulomb, &mut self.sums.vdw] {
            sums.clear();
            sums.resize(num_energies, 0.0);
        }
    }
}

/// The pairs of clusters with atoms in range (`nbnxmSimdPruneKernel`).
struct Prune<'a> {
    outer: &'a ClusterPairList,
    x: &'a [f32],
    shift_vectors: &'a [RVec; NUM_SHIFT_VECTORS],
    radius2: f32,
    inner: &'a mut ClusterPairList,
}

#[allow(clippy::inline_always)]
impl Kernel for Prune<'_> {
    #[inline(always)]
    fn run<S: Simd, L: Layout<S>>(self, simd: S) {
        let s = Ops(simd);
        let n = L::J_SIZE;
        let x = L::packs(self.x);
        let radius2 = s.splat(self.radius2);
        let outer = self.outer;
        self.inner.refill(outer, |i, js| {
            let shift = self.shift_vectors[i.shift as usize];
            let first = i.cluster as usize * I_CLUSTER;
            let start = first / n * 3 * n + first % n;
            let xi: [[S::f32s; 3]; I_CLUSTER] = std::array::from_fn(|v| {
                std::array::from_fn(|d| L::i_atoms(s, v, |i| self.x[start + d * n + i] + shift[d]))
            });
            js.in_range(|cj| {
                let xj: [S::f32s; 3] = std::array::from_fn(|d| L::load(s, &x[3 * cj + d]));
                let mut any = s.0.less_than_f32s(radius2, radius2);
                for xi in &xi[..L::VECTORS] {
                    let (dx, dy, dz) =
                        (s.sub(xi[0], xj[0]), s.sub(xi[1], xj[1]), s.sub(xi[2], xj[2]));
                    let rsq = s.fma(dz, dz, s.fma(dy, dy, s.mul(dx, dx)));
                    any = s.0.or_m32s(any, s.0.less_than_f32s(rsq, radius2));
                }
                s.0.first_true_m32s(any) < S::F32_LANES
            });
        });
    }
}

/// A kernel for any vectors and layout.
trait Kernel {
    fn run<S: Simd, L: Layout<S>>(self, simd: S);
}

/// Runs a kernel with the layout that belongs to the vectors of a level.
fn run_at(level: Level, kernel: impl Kernel) {
    struct Narrow<K>(K);
    #[allow(clippy::inline_always)]
    impl<K: Kernel> WithSimd for Narrow<K> {
        type Output = ();
        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) {
            // The wide vectors have their own layout below.
            debug_assert!(S::F32_LANES <= 8, "no layout for these vectors");
            if S::F32_LANES <= 8 {
                self.0.run::<S, OneAtom>(simd);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(wide) = level.wide() {
        return wide.vectorize(
            #[inline(always)]
            || kernel.run::<_, TwoAtoms>(wide),
        );
    }
    level.run(Narrow(kernel));
}

/// How the atoms of a pair of clusters are put into vectors (`KernelLayout`).
trait Layout<S: Simd> {
    /// Atoms of a j-cluster.
    const J_SIZE: usize = S::F32_LANES / Self::I_ATOMS;
    /// Atoms of the i-cluster in one vector, and vectors for the cluster.
    const I_ATOMS: usize;
    const VECTORS: usize = I_CLUSTER / Self::I_ATOMS;
    /// One value for each atom of a j-cluster, as they are in the memory.
    type Pack: Copy;

    fn packs(values: &[f32]) -> &[Self::Pack];
    fn packs_mut(values: &mut [f32]) -> &mut [Self::Pack];
    /// The j-cluster, once for each i-atom of the vector.
    fn load(s: Ops<S>, pack: &Self::Pack) -> S::f32s;
    /// The values of the i-atoms of vector `v`, each repeated for the whole j-cluster. Zero for
    /// vectors that there are not.
    fn i_atoms(s: Ops<S>, v: usize, value: impl Fn(usize) -> f32) -> S::f32s;
    /// The pairs of vector `v` out of the bits of a pair of clusters.
    fn mask(s: Ops<S>, bits: u32, v: usize) -> S::m32s;
    /// `rows` has the values of a j-cluster for each i-atom of the vector.
    fn rows(s: Ops<S>, rows: &[[f32; 8]; 2]) -> S::f32s;
    /// Subtracts the sum over the i-atoms.
    fn subtract(s: Ops<S>, pack: &mut Self::Pack, v: S::f32s);
    /// Adds the first values of an array.
    fn add(s: Ops<S>, pack: &mut Self::Pack, v: &[f32; 8]);
    /// The sum over the j-cluster for each of the i-atoms.
    fn sums(s: Ops<S>, v: S::f32s) -> [f32; 2];
}

/// One i-atom and a j-cluster as long as the vector (4xM).
struct OneAtom;

#[allow(clippy::inline_always)]
impl<S: Simd> Layout<S> for OneAtom {
    const I_ATOMS: usize = 1;
    type Pack = S::f32s;

    #[inline(always)]
    fn packs(values: &[f32]) -> &[S::f32s] {
        S::as_simd_f32s(values).0
    }
    #[inline(always)]
    fn packs_mut(values: &mut [f32]) -> &mut [S::f32s] {
        S::as_mut_simd_f32s(values).0
    }
    #[inline(always)]
    fn load(_: Ops<S>, pack: &S::f32s) -> S::f32s {
        *pack
    }
    #[inline(always)]
    fn i_atoms(s: Ops<S>, v: usize, value: impl Fn(usize) -> f32) -> S::f32s {
        s.splat(value(v))
    }
    #[inline(always)]
    fn mask(s: Ops<S>, bits: u32, v: usize) -> S::m32s {
        const LANES: [u32; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
        let s = s.0;
        let lanes = s.partial_load_u32s(&LANES[..S::U32_LANES.min(8)]);
        let bits = s.splat_u32s(bits >> (v * S::F32_LANES));
        s.equal_u32s(s.and_u32s(bits, lanes), lanes)
    }
    #[inline(always)]
    fn rows(s: Ops<S>, rows: &[[f32; 8]; 2]) -> S::f32s {
        s.0.partial_load_f32s(&rows[0][..S::F32_LANES.min(8)])
    }
    #[inline(always)]
    fn subtract(s: Ops<S>, pack: &mut S::f32s, v: S::f32s) {
        *pack = s.sub(*pack, v);
    }
    #[inline(always)]
    fn add(s: Ops<S>, pack: &mut S::f32s, v: &[f32; 8]) {
        *pack = s.add(*pack, s.0.partial_load_f32s(&v[..S::F32_LANES.min(8)]));
    }
    #[inline(always)]
    fn sums(s: Ops<S>, v: S::f32s) -> [f32; 2] {
        [s.0.reduce_sum_f32s(v), 0.0]
    }
}

/// Two i-atoms and a j-cluster of 8 atoms in a vector of 16 (2xMM).
#[cfg(target_arch = "x86_64")]
struct TwoAtoms;

#[cfg(target_arch = "x86_64")]
#[allow(clippy::inline_always)]
impl TwoAtoms {
    #[inline(always)]
    fn halves(s: Ops<V4>, v: f32x16) -> [f32x8; 2] {
        let v = cast(v);
        [
            cast(s.0.avx512f._mm512_castps512_ps256(v)),
            cast(s.0.avx512dq._mm512_extractf32x8_ps::<1>(v)),
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::inline_always)]
impl Layout<V4> for TwoAtoms {
    const I_ATOMS: usize = 2;
    type Pack = f32x8;

    #[inline(always)]
    fn packs(values: &[f32]) -> &[f32x8] {
        V3::as_simd_f32s(values).0
    }
    #[inline(always)]
    fn packs_mut(values: &mut [f32]) -> &mut [f32x8] {
        V3::as_mut_simd_f32s(values).0
    }
    #[inline(always)]
    fn load(s: Ops<V4>, pack: &f32x8) -> f32x16 {
        cast(s.0.avx512dq._mm512_broadcast_f32x8(cast(*pack)))
    }
    #[inline(always)]
    fn i_atoms(s: Ops<V4>, v: usize, value: impl Fn(usize) -> f32) -> f32x16 {
        if v >= I_CLUSTER / 2 {
            return s.splat(0.0);
        }
        let (a, b) = (s.splat(value(2 * v)), s.0.splat_f32x8(value(2 * v + 1)));
        cast(s.0.avx512dq._mm512_insertf32x8::<1>(cast(a), cast(b)))
    }
    #[inline(always)]
    fn mask(_: Ops<V4>, bits: u32, v: usize) -> b16 {
        b16((bits >> (16 * v)) as u16)
    }
    #[inline(always)]
    fn rows(_: Ops<V4>, rows: &[[f32; 8]; 2]) -> f32x16 {
        cast(*rows)
    }
    #[inline(always)]
    fn subtract(s: Ops<V4>, pack: &mut f32x8, v: f32x16) {
        let [a, b] = Self::halves(s, v);
        *pack = s.0.sub_f32x8(*pack, s.0.add_f32x8(a, b));
    }
    #[inline(always)]
    fn add(s: Ops<V4>, pack: &mut f32x8, v: &[f32; 8]) {
        *pack = s.0.add_f32x8(*pack, cast(*v));
    }
    #[inline(always)]
    fn sums(s: Ops<V4>, v: f32x16) -> [f32; 2] {
        let v3: V3 = *s.0;
        Self::halves(s, v).map(
            #[inline(always)]
            |half| v3.reduce_sum_f32s(half),
        )
    }
}

fn bad(what: &str) -> GmxError {
    GmxError::InvalidInput(format!("vector kernel: {what}"))
}

struct Job<'a> {
    kernel: &'a VectorKernel,
    list: &'a ClusterPairList,
    grid: &'a ClusterGrid,
    atoms: &'a ClusterAtoms,
    shift_vectors: &'a [RVec; NUM_SHIFT_VECTORS],
    /// Number of energy groups.
    groups: usize,
    out: &'a mut PartOutput,
}

impl Job<'_> {
    fn run(self, energy: bool) {
        match (self.kernel.coulomb, energy, self.groups) {
            (CoulombKernel::ReactionField, false, _) => self.vdw::<RF, NO_ENERGY>(),
            (CoulombKernel::ReactionField, true, 1) => self.vdw::<RF, ENERGY>(),
            (CoulombKernel::ReactionField, true, _) => self.vdw::<RF, ENERGY_GROUPS>(),
            (CoulombKernel::Table, false, _) => self.vdw::<EWALD, NO_ENERGY>(),
            (CoulombKernel::Table, true, 1) => self.vdw::<EWALD, ENERGY>(),
            (CoulombKernel::Table, true, _) => self.vdw::<EWALD, ENERGY_GROUPS>(),
            (CoulombKernel::TableTwin, false, _) => self.vdw::<EWALD_TWIN, NO_ENERGY>(),
            (CoulombKernel::TableTwin, true, 1) => self.vdw::<EWALD_TWIN, ENERGY>(),
            (CoulombKernel::TableTwin, true, _) => self.vdw::<EWALD_TWIN, ENERGY_GROUPS>(),
        }
    }

    fn vdw<const COUL: u8, const EN: u8>(self) {
        let level = self.kernel.level;
        match (self.kernel.vdw, self.kernel.rule) {
            (VdwKernel::Cut, CombinationRule::None) => {
                run_at(level, Variant::<COUL, CUT_MATRIX, EN>(self));
            }
            (VdwKernel::Cut, CombinationRule::Geometric) => {
                run_at(level, Variant::<COUL, CUT_GEOMETRIC, EN>(self));
            }
            (VdwKernel::Cut, CombinationRule::LorentzBerthelot) => {
                run_at(level, Variant::<COUL, CUT_LORENTZ_BERTHELOT, EN>(self));
            }
            (VdwKernel::ForceSwitch, _) => run_at(level, Variant::<COUL, FORCE_SWITCH, EN>(self)),
            (VdwKernel::PotentialSwitch, _) => {
                run_at(level, Variant::<COUL, POTENTIAL_SWITCH, EN>(self));
            }
            (VdwKernel::EwaldGeometric | VdwKernel::EwaldLorentzBerthelot, _) => {
                run_at(level, Variant::<COUL, LJ_EWALD, EN>(self));
            }
        }
    }
}

struct Variant<'a, const COUL: u8, const VDW: u8, const EN: u8>(Job<'a>);

/// Short names for operations on vectors.
#[derive(Clone, Copy)]
struct Ops<S: Simd>(S);

#[allow(clippy::inline_always)]
impl<S: Simd> Ops<S> {
    #[inline(always)]
    fn splat(self, a: f32) -> S::f32s {
        self.0.splat_f32s(a)
    }
    #[inline(always)]
    fn add(self, a: S::f32s, b: S::f32s) -> S::f32s {
        self.0.add_f32s(a, b)
    }
    #[inline(always)]
    fn sub(self, a: S::f32s, b: S::f32s) -> S::f32s {
        self.0.sub_f32s(a, b)
    }
    #[inline(always)]
    fn mul(self, a: S::f32s, b: S::f32s) -> S::f32s {
        self.0.mul_f32s(a, b)
    }
    /// `a * b + c`.
    #[inline(always)]
    fn fma(self, a: S::f32s, b: S::f32s, c: S::f32s) -> S::f32s {
        self.0.mul_add_f32s(a, b, c)
    }
    /// `c - a * b`.
    #[inline(always)]
    fn fnma(self, a: S::f32s, b: S::f32s, c: S::f32s) -> S::f32s {
        self.0.negate_mul_add_f32s(a, b, c)
    }
    /// `a` where the mask is set and zero elsewhere.
    #[inline(always)]
    fn keep(self, mask: S::m32s, a: S::f32s) -> S::f32s {
        self.0.select_f32s(mask, a, self.0.splat_f32s(0.0))
    }

    /// `(erfc)`-part of the force over z³ (`pmeForceCorrection`).
    #[inline(always)]
    #[allow(clippy::excessive_precision, clippy::unreadable_literal)]
    fn ewald_force(self, z2: S::f32s) -> S::f32s {
        let c = |v| self.splat(v);
        let z4 = self.mul(z2, z2);
        let d0 = self.fma(c(0.0011193462567257629232), z4, c(0.11583842382862377919));
        let d1 = self.fma(c(0.014866955030185295499), z4, c(0.50736591960530292870));
        let d0 = self.fma(d0, z4, c(1.0));
        let d0 = self.fma(d1, z2, d0);
        let n0 = self.fma(c(-1.7357322914161492954e-8), z4, c(-0.000053401640219807709149));
        let n1 = self.fma(c(1.4703624142580877519e-6), z4, c(0.0010054721316683106153));
        let n0 = self.fma(n0, z4, c(-0.019278317264888380590));
        let n1 = self.fma(n1, z4, c(0.069670166153766424023));
        let n0 = self.fma(n0, z4, c(-0.75225204789749321333));
        let n0 = self.fma(n1, z2, n0);
        self.0.div_f32s(n0, d0)
    }

    /// erf(z) / z (`pmePotentialCorrection`).
    #[inline(always)]
    #[allow(clippy::excessive_precision, clippy::unreadable_literal)]
    fn ewald_potential(self, z2: S::f32s) -> S::f32s {
        let c = |v| self.splat(v);
        let z4 = self.mul(z2, z2);
        let d1 = self.fma(c(0.0066752224023576045451), z4, c(0.43336185284710920150));
        let d0 = self.fma(c(0.078647795836373922256), z4, c(1.0));
        let d0 = self.fma(d1, z2, d0);
        let n0 = self.fma(c(1.9296833005951166339e-8), z4, c(0.000041603292906656984871));
        let n1 = self.fma(c(-1.4213390571557850962e-6), z4, c(-0.00013134036773265025626));
        let n0 = self.fma(n0, z4, c(0.038657983986041781264));
        let n1 = self.fma(n1, z4, c(0.11285044772717598220));
        let n0 = self.fma(n0, z4, c(1.1283802385263030286));
        let n0 = self.fma(n1, z2, n0);
        self.0.div_f32s(n0, d0)
    }

    /// The exponential of numbers from -87 to 88 (`exp`).
    #[inline(always)]
    #[allow(clippy::excessive_precision, clippy::unreadable_literal)]
    fn exp(self, x: S::f32s) -> S::f32s {
        let (s, c) = (self.0, |v| self.splat(v));
        // In a sum with 1.5 * 2^23 the last bits are an integer.
        let magic = c(12_582_912.0);
        let sum = self.fma(x, c(std::f32::consts::LOG2_E), magic);
        let whole = self.sub(sum, magic);
        let bits = s.add_u32s(s.transmute_u32s_f32s(sum), s.splat_u32s(127));
        let power = s.transmute_f32s_u32s(s.wrapping_dyn_shl_u32s(bits, s.splat_u32s(23)));
        let x = self.fma(c(-0.693145751953125), whole, x);
        let x = self.fma(c(-1.428606765330187045e-06), whole, x);
        let p = self.fma(c(0.00136324646882712841033936), x, c(0.00836596917361021041870117));
        let p = self.fma(p, x, c(0.0416710823774337768554688));
        let p = self.fma(p, x, c(0.166665524244308471679688));
        let p = self.fma(p, x, c(0.499999850988388061523438));
        let p = self.fma(self.mul(x, x), p, x);
        self.fma(p, power, power)
    }
}

/// What the inner loop reads.
struct Inner<'a, S: Simd, L: Layout<S>> {
    s: Ops<S>,
    x: &'a [L::Pack],
    q: &'a [L::Pack],
    /// Parameters of the combination rule.
    comb: [&'a [L::Pack]; 2],
    types: &'a [u32],
    nbfp: &'a [f32],
    num_types: usize,
    group: &'a [u16],
    num_groups: usize,
    cutoff2: S::f32s,
    vdw_cutoff2: S::f32s,
    /// Twice the coefficient of the reaction field, or β; its shift, or β²; shift of the Ewald
    /// potential.
    coulomb: [S::f32s; 3],
    lj: LjConstants<S>,
}

#[derive(Clone, Copy)]
struct LjConstants<S: Simd> {
    /// Potential shifts of dispersion and repulsion.
    shift: [S::f32s; 2],
    r_switch: S::f32s,
    /// c2 and c3 of dispersion and repulsion; c3, c4 and c5 of the potential switch.
    switch: [S::f32s; 4],
    /// Of the switched potential, or of the derivative.
    more: [S::f32s; 6],
    /// Ewald coefficient to the powers 2 and 6 / 6, and the potential shift.
    ewald: [S::f32s; 3],
}

/// The i-cluster: vectors that repeat the value of one or two atoms, zero after the last atom.
struct ICluster<S: Simd> {
    cluster: usize,
    central: bool,
    x: [[S::f32s; 3]; I_CLUSTER],
    q: [S::f32s; I_CLUSTER],
    comb: [[S::f32s; 2]; I_CLUSTER],
    types: [usize; I_CLUSTER],
    group: [usize; I_CLUSTER],
    f: [[S::f32s; 3]; I_CLUSTER],
    v_coulomb: S::f32s,
    v_vdw: S::f32s,
}

/// Pairs of one atom with a j-cluster.
struct Row<S: Simd> {
    within: S::m32s,
    interacts: S::m32s,
    rsq: S::f32s,
    rinv: S::f32s,
    rinvsq: S::f32s,
}

#[allow(clippy::inline_always)]
impl<'a, S: Simd, L: Layout<S>> Inner<'a, S, L> {
    fn new(s: Ops<S>, job: &Job<'a>) -> Self {
        let k = job.kernel;
        let (c, vdw) = (&k.ic.coulomb, &k.ic.vdw);
        let (disp, rep, sw) = (&vdw.dispersion_shift, &vdw.repulsion_shift, &vdw.switch);
        let coulomb = if k.coulomb == CoulombKernel::ReactionField {
            [-2.0 * c.rf_coefficient, c.rf_shift, 0.0]
        } else {
            [c.ewald_coeff, c.ewald_coeff * c.ewald_coeff, c.ewald_shift]
        };
        let switched = k.vdw == VdwKernel::PotentialSwitch;
        let switch =
            if switched { [sw.c3, sw.c4, sw.c5, 0.0] } else { [disp.c2, disp.c3, rep.c2, rep.c3] };
        let (third, fourth) = (-1.0_f32 / 3.0, -1.0_f32 / 4.0);
        let more = if switched {
            [3.0 * sw.c3, 4.0 * sw.c4, 5.0 * sw.c5, 0.0, 0.0, 0.0]
        } else {
            [
                third * disp.c2,
                fourth * disp.c3,
                disp.cpot / 6.0,
                third * rep.c2,
                fourth * rep.c3,
                rep.cpot / 12.0,
            ]
        };
        let beta2 = vdw.ewald_coeff * vdw.ewald_coeff;
        Self {
            s,
            x: L::packs(job.grid.x()),
            q: L::packs(&job.atoms.charge),
            comb: [L::packs(&job.atoms.comb[0]), L::packs(&job.atoms.comb[1])],
            types: &job.atoms.atom_type,
            nbfp: &k.nbfp,
            num_types: k.num_types,
            group: &job.atoms.group,
            num_groups: job.groups,
            cutoff2: s.splat(c.cutoff * c.cutoff),
            vdw_cutoff2: s.splat(vdw.cutoff * vdw.cutoff),
            coulomb: coulomb.map(|v| s.splat(v)),
            lj: LjConstants {
                shift: [disp.cpot, rep.cpot].map(|v| s.splat(v)),
                r_switch: s.splat(vdw.switch_distance),
                switch: switch.map(|v| s.splat(v)),
                more: more.map(|v| s.splat(v)),
                ewald: [beta2, beta2 * beta2 * beta2 / 6.0, vdw.ewald_shift].map(|v| s.splat(v)),
            },
        }
    }

    #[inline(always)]
    fn mask(&self, bits: u32, i: usize) -> S::m32s {
        L::mask(self.s, bits, i)
    }

    /// `6 C6` and `12 C12` of the i-atoms of vector `v` with a j-cluster.
    #[inline(always)]
    fn parameters(&self, types: &[usize; I_CLUSTER], v: usize, cj: usize) -> [S::f32s; 2] {
        let mut c = [[[0.0_f32; 8]; 2]; 2];
        let j_types = &self.types[cj * L::J_SIZE..(cj + 1) * L::J_SIZE];
        for k in 0..L::I_ATOMS.min(2) {
            let i_type = types[v * L::I_ATOMS + k];
            let row = &self.nbfp[2 * self.num_types * i_type..][..2 * self.num_types];
            for (l, &t) in j_types.iter().enumerate().take(8) {
                let at = 2 * t as usize;
                c[0][k][l] = row[at];
                c[1][k][l] = row[at + 1];
            }
        }
        c.map(|c| L::rows(self.s, &c))
    }

    /// Force times distance and energy.
    #[inline(always)]
    fn lennard_jones<const VDW: u8, const EN: u8, const CHECK: bool>(
        &self,
        r: &Row<S>,
        i_comb: [S::f32s; 2],
        (types, v): (&[usize; I_CLUSTER], usize),
        cj: usize,
        within: S::m32s,
    ) -> (S::f32s, S::f32s) {
        let (s, k) = (self.s, &self.lj);
        let energies = EN != NO_ENERGY;
        let comb = |k: usize| L::load(s, &self.comb[k][cj]);
        let zero = s.splat(0.0);
        let (sixth, twelfth) = (s.splat(1.0 / 6.0), s.splat(1.0 / 12.0));
        let keep = |v| if CHECK { s.keep(r.interacts, v) } else { v };

        if VDW == CUT_LORENTZ_BERTHELOT {
            let sigma = s.add(i_comb[0], comb(0));
            let epsilon = s.mul(i_comb[1], comb(1));
            let sr = s.mul(sigma, r.rinv);
            let sr2 = s.mul(sr, sr);
            let sr6 = keep(s.mul(s.mul(sr2, sr2), sr2));
            let f6 = s.mul(epsilon, sr6);
            let f12 = s.mul(f6, sr6);
            let f = s.sub(f12, f6);
            if !energies {
                return (f, zero);
            }
            let sigma2 = s.mul(sigma, sigma);
            let sigma6 = s.mul(s.mul(sigma2, sigma2), sigma2);
            let c6 = s.mul(epsilon, sigma6);
            let c12 = s.mul(c6, sigma6);
            let v6 = s.mul(sixth, s.fma(c6, k.shift[0], f6));
            let v = s.sub(s.mul(twelfth, s.fma(c12, k.shift[1], f12)), v6);
            return (f, s.keep(within, keep(v)));
        }

        let [c6, c12] = if VDW == CUT_GEOMETRIC {
            [s.mul(i_comb[0], comb(0)), s.mul(i_comb[1], comb(1))]
        } else {
            self.parameters(types, v, cj)
        };
        let r6_all = s.mul(s.mul(r.rinvsq, r.rinvsq), r.rinvsq);
        let r6 = keep(r6_all);
        let r12 = s.mul(r6, r6);
        let (mut f, mut v) = (zero, zero);
        if VDW == FORCE_SWITCH {
            let dist = s.mul(r.rsq, r.rinv);
            let rsw = s.0.max_f32s(s.sub(dist, k.r_switch), zero);
            let rsw2 = s.mul(rsw, rsw);
            let rsw2r = s.mul(rsw2, dist);
            let [d2, d3, p2, p3] = k.switch;
            let f6 = s.mul(c6, s.fma(s.fma(d3, rsw, d2), rsw2r, r6));
            f = s.sub(s.mul(c12, s.fma(s.fma(p3, rsw, p2), rsw2r, r12)), f6);
            if energies {
                let m = k.more;
                let rsw3 = s.mul(rsw2, rsw);
                let shift6 = s.fma(s.fma(m[1], rsw, m[0]), rsw3, m[2]);
                let shift12 = s.fma(s.fma(m[4], rsw, m[3]), rsw3, m[5]);
                let v6 = s.mul(c6, s.fma(sixth, r6, shift6));
                v = keep(s.sub(s.mul(c12, s.fma(twelfth, r12, shift12)), v6));
            }
        } else {
            let (f6, f12) = (s.mul(c6, r6), s.mul(c12, r12));
            f = s.add(f, s.sub(f12, f6));
            if VDW == POTENTIAL_SWITCH {
                let plain = s.sub(s.mul(twelfth, f12), s.mul(sixth, f6));
                let dist = s.mul(r.rsq, r.rinv);
                let rsw = s.0.max_f32s(s.sub(dist, k.r_switch), zero);
                let rsw2 = s.mul(rsw, rsw);
                let [c3, c4, c5, _] = k.switch;
                let poly = s.fma(s.fma(c5, rsw, c4), rsw, c3);
                let sw = s.fma(poly, s.mul(rsw2, rsw), s.splat(1.0));
                let m = k.more;
                let dsw = s.mul(s.fma(s.fma(m[2], rsw, m[1]), rsw, m[0]), rsw2);
                f = s.fnma(s.mul(dsw, plain), dist, s.mul(sw, f));
                v = keep(s.mul(sw, plain));
            } else if energies {
                let v6 = s.mul(sixth, s.fma(c6, k.shift[0], f6));
                v = keep(s.sub(s.mul(twelfth, s.fma(c12, k.shift[1], f12)), v6));
            }
            if VDW == LJ_EWALD {
                let [beta2, beta6_6, shift] = k.ewald;
                let one = s.splat(1.0);
                let grid6 = s.mul(i_comb[0], comb(0));
                let z2 = s.mul(beta2, s.keep(r.within, r.rsq));
                let exp = s.exp(s.sub(zero, z2));
                let poly = s.fma(s.fma(s.splat(0.5), z2, one), z2, one);
                f = s.fma(grid6, s.fnma(exp, s.fma(r6_all, poly, beta6_6), r6_all), f);
                if energies {
                    let part = s.fma(r6_all, s.fnma(exp, poly, one), keep(shift));
                    v = s.fma(s.mul(sixth, grid6), part, v);
                }
            }
        }
        (f, if energies { s.keep(within, v) } else { zero })
    }

    /// The pairs of the i-cluster with one j-cluster (`simd_kernel_inner.h`).
    #[inline(always)]
    fn pairs<const COUL: u8, const VDW: u8, const EN: u8, const WHAT: u8, const CHECK: bool>(
        &self,
        ic: &mut ICluster<S>,
        entry: &JEntry,
        f: &mut [L::Pack],
        sums: &mut Sums,
    ) {
        let s = self.s;
        let cj = entry.cluster as usize;
        let [xj, yj, zj] = {
            let x = &self.x[3 * cj..3 * cj + 3];
            [L::load(s, &x[0]), L::load(s, &x[1]), L::load(s, &x[2])]
        };
        // Excluded pairs feel the reaction field or the grid.
        let all = WHAT != LJ_ONLY || VDW == LJ_EWALD;
        let valid = if CHECK && all && ic.central {
            diagonal_mask(ic.cluster, cj, L::J_SIZE)
        } else {
            INTERACTION_MASK_ALL
        };
        let zero = s.splat(0.0);
        let mut fj = [zero; 3];
        for i in 0..L::VECTORS {
            let [xi, yi, zi] = ic.x[i];
            let (dx, dy, dz) = (s.sub(xi, xj), s.sub(yi, yj), s.sub(zi, zj));
            let rsq = s.fma(dz, dz, s.fma(dy, dy, s.mul(dx, dx)));
            let mut within = s.0.less_than_f32s(rsq, self.cutoff2);
            let mut interacts = within;
            if CHECK {
                interacts = self.mask(entry.interacts, i);
                within = s.0.and_m32s(within, if all { self.mask(valid, i) } else { interacts });
            }
            let rsq = s.0.max_f32s(rsq, s.splat(MIN_DISTANCE_SQUARED));
            let rinv = s.keep(within, s.0.div_f32s(s.splat(1.0), s.0.sqrt_f32s(rsq)));
            let rinvsq = s.mul(rinv, rinv);
            let row = Row { within, interacts, rsq, rinv, rinvsq };
            let mut fr = zero;

            if WHAT != LJ_ONLY {
                let qq = s.mul(ic.q[i], L::load(s, &self.q[cj]));
                let direct = if CHECK { s.keep(interacts, rinv) } else { rinv };
                let k = self.coulomb;
                let (force, correction) = if COUL == RF {
                    let force = s.fma(rsq, k[0], direct);
                    (force, s.fma(rsq, s.mul(s.splat(0.5), k[0]), k[1]))
                } else {
                    let z2 = s.mul(k[1], s.keep(within, rsq));
                    let force = s.fma(s.mul(k[0], s.ewald_force(z2)), z2, direct);
                    let correction = if EN == NO_ENERGY {
                        zero
                    } else {
                        let shift = if CHECK { s.keep(interacts, k[2]) } else { k[2] };
                        s.add(s.mul(k[0], s.ewald_potential(z2)), shift)
                    };
                    (force, correction)
                };
                fr = s.mul(qq, force);
                if EN != NO_ENERGY {
                    let v = s.keep(within, s.mul(qq, s.sub(direct, correction)));
                    if EN == ENERGY {
                        ic.v_coulomb = s.add(ic.v_coulomb, v);
                    } else {
                        self.add_to_groups(&ic.group, i, cj, v, &mut sums.coulomb);
                    }
                }
            }
            if WHAT != HALF_LJ_COULOMB || i < L::VECTORS / 2 {
                let twin = COUL == EWALD_TWIN;
                let close = if twin { s.0.less_than_f32s(rsq, self.vdw_cutoff2) } else { within };
                let close = if twin { s.0.and_m32s(close, within) } else { close };
                let (mut force, v) = self.lennard_jones::<VDW, EN, CHECK>(
                    &row,
                    ic.comb[i],
                    (&ic.types, i),
                    cj,
                    close,
                );
                if twin {
                    force = s.keep(close, force);
                }
                fr = s.add(fr, force);
                if EN == ENERGY {
                    ic.v_vdw = s.add(ic.v_vdw, v);
                } else if EN == ENERGY_GROUPS {
                    self.add_to_groups(&ic.group, i, cj, v, &mut sums.vdw);
                }
            }
            let fscal = s.mul(rinvsq, fr);
            for (d, delta) in [dx, dy, dz].into_iter().enumerate() {
                let t = s.mul(fscal, delta);
                ic.f[i][d] = s.add(ic.f[i][d], t);
                fj[d] = s.add(fj[d], t);
            }
        }
        for (f, fj) in f[3 * cj..3 * cj + 3].iter_mut().zip(fj) {
            L::subtract(s, f, fj);
        }
    }

    #[inline(always)]
    fn add_to_groups(
        &self,
        i_group: &[usize; I_CLUSTER],
        i: usize,
        cj: usize,
        v: S::f32s,
        sums: &mut [f64],
    ) {
        let mut values = [0.0_f32; 16];
        self.s.0.partial_store_f32s(&mut values[..S::F32_LANES.min(16)], v);
        let j_group = &self.group[cj * L::J_SIZE..(cj + 1) * L::J_SIZE];
        for (values, i_group) in
            values.chunks_exact(L::J_SIZE).zip(&i_group[i * L::I_ATOMS..(i + 1) * L::I_ATOMS])
        {
            for (v, &g) in values.iter().zip(j_group) {
                sums[i_group * self.num_groups + usize::from(g)] += f64::from(*v);
            }
        }
    }
}

/// Energies.
#[derive(Debug, Clone, Default)]
struct Sums {
    coulomb: Vec<f64>,
    vdw: Vec<f64>,
}

#[allow(clippy::inline_always)]
impl<const COUL: u8, const VDW: u8, const EN: u8> Kernel for Variant<'_, COUL, VDW, EN> {
    #[inline(always)]
    fn run<S: Simd, L: Layout<S>>(self, simd: S) {
        let s = Ops(simd);
        let inner = Inner::<S, L>::new(s, &self.0);
        let Job { kernel, list, grid, atoms, shift_vectors, groups: _, out } = self.0;
        let PartOutput { f, fshift, sums } = out;
        let f = L::packs_mut(f);
        let n = L::J_SIZE;
        let ic = &kernel.ic;
        let epsfac = ic.coulomb.epsfac;
        let self_energy = if COUL == RF {
            0.5 * ic.coulomb.rf_shift
        } else {
            (0.5 * f64::from(ic.coulomb.ewald_coeff) * std::f64::consts::FRAC_2_SQRT_PI) as f32
        };
        let beta2 = ic.vdw.ewald_coeff * ic.vdw.ewald_coeff;
        let lj_self = beta2 * beta2 * beta2 / 6.0;
        for e in list.i() {
            let ci = e.cluster as usize;
            let shift = shift_vectors[e.shift as usize];
            let first = ci * I_CLUSTER;
            let start = first / n * 3 * n + first % n;
            let central = e.shift as usize == CENTRAL_SHIFT_INDEX;
            let half_lj = (e.half_lj || !e.do_lj) && e.do_coulomb;
            let zero = s.splat(0.0);
            let x = grid.x();
            let mut ic = ICluster::<S> {
                cluster: ci,
                central,
                x: std::array::from_fn(|i| {
                    std::array::from_fn(|d| L::i_atoms(s, i, |i| x[start + d * n + i] + shift[d]))
                }),
                q: std::array::from_fn(|i| L::i_atoms(s, i, |i| epsfac * atoms.charge[first + i])),
                comb: std::array::from_fn(|i| {
                    std::array::from_fn(|c| L::i_atoms(s, i, |i| atoms.comb[c][first + i]))
                }),
                types: std::array::from_fn(|i| atoms.atom_type[first + i] as usize),
                group: std::array::from_fn(|i| usize::from(atoms.group[first + i])),
                f: [[zero; 3]; I_CLUSTER],
                v_coulomb: zero,
                v_vdw: zero,
            };
            let js = &list.j()[e.j_start as usize..e.j_end as usize];

            let itself =
                central && js.first().is_some_and(|j| j.cluster as usize == ci * I_CLUSTER / n);
            if EN != NO_ENERGY && itself && (e.do_coulomb || VDW == LJ_EWALD) {
                for i in 0..I_CLUSTER {
                    let pair =
                        if EN == ENERGY_GROUPS { ic.group[i] * (inner.num_groups + 1) } else { 0 };
                    let q = atoms.charge[first + i];
                    if e.do_coulomb {
                        sums.coulomb[pair] -= f64::from(epsfac * q * q * self_energy);
                    }
                    if VDW == LJ_EWALD {
                        let c6 = kernel.nbfp[2 * (kernel.num_types + 1) * ic.types[i]] / 6.0;
                        sums.vdw[pair] += 0.5 * f64::from(c6) * f64::from(lj_self);
                    }
                }
            }

            // Pairs with exclusions come first.
            let full = |j: &JEntry| j.interacts == INTERACTION_MASK_ALL;
            let checked = js.iter().position(full).unwrap_or(js.len());
            // The cluster itself can be complete when the bits of the diagonal are.
            let (checked, rest) = js.split_at(checked.max(usize::from(itself)));
            macro_rules! run {
                ($what:ident) => {
                    for j in checked {
                        inner.pairs::<COUL, VDW, EN, $what, true>(&mut ic, j, f, sums);
                    }
                    for j in rest {
                        inner.pairs::<COUL, VDW, EN, $what, false>(&mut ic, j, f, sums);
                    }
                };
            }
            if half_lj {
                run!(HALF_LJ_COULOMB);
            } else if e.do_coulomb {
                run!(LJ_COULOMB);
            } else {
                run!(LJ_ONLY);
            }

            let mut total = [0.0_f32; 3];
            let mut fi = [[0.0_f32; I_CLUSTER]; 3];
            for (v, f) in ic.f[..L::VECTORS].iter().enumerate() {
                for d in 0..3 {
                    for (k, sum) in L::sums(s, f[d])[..L::I_ATOMS].iter().enumerate() {
                        fi[d][v * L::I_ATOMS + k] = *sum;
                        total[d] += *sum;
                    }
                }
            }
            add_to_cluster::<S, L>(s, f, first, &fi);
            let to = &mut fshift[e.shift as usize];
            (0..3).for_each(|d| to[d] += total[d]);
            if EN == ENERGY {
                sums.coulomb[0] += f64::from(s.0.reduce_sum_f32s(ic.v_coulomb));
                sums.vdw[0] += f64::from(s.0.reduce_sum_f32s(ic.v_vdw));
            }
        }
    }
}

/// Adds forces to those of an i-cluster, which can be half of a vector.
#[allow(clippy::inline_always)]
#[inline(always)]
fn add_to_cluster<S: Simd, L: Layout<S>>(
    s: Ops<S>,
    f: &mut [L::Pack],
    first: usize,
    fi: &[[f32; I_CLUSTER]; 3],
) {
    let (pack, offset) = (first / L::J_SIZE, first % L::J_SIZE);
    for (d, fi) in fi.iter().enumerate() {
        let mut v = [0.0_f32; 8];
        v[offset..offset + I_CLUSTER].copy_from_slice(fi);
        L::add(s, &mut f[3 * pack + d], &v);
    }
}
