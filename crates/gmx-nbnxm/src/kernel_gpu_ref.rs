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
// Ported from: src/gromacs/nbnxm/kernels_reference/kernel_gpu_ref.cpp @ ee69e670

//! The plain kernel for lists of graphics cards (`nbnxm_kernel_gpu_ref`), which kernels on a
//! card are checked with.
//!
//! Tolerance class **T0** for forces, shift forces and Lennard-Jones energies; energies of the
//! Ewald correction are **T1**, because the error function of the C library is not the same
//! everywhere.
//!
//! As upstream, the kernel knows no more than a plain Lennard-Jones cut-off with a shift of the
//! potential, and with a shorter Lennard-Jones cut-off it leaves the Coulomb energy of pairs
//! beyond it out ([`Self::energies_are_whole`](GpuReferenceKernel::energies_are_whole)).
//!
//! # Differences from upstream
//!
//! * Upstream runs force and potential switches and Lennard-Jones PME as a plain cut-off. Here
//!   they are `NotImplemented`.

use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS};
use gmx_core::special::erf;
use gmx_core::{GmxError, GmxResult, RVec};

use crate::constants::{CoulombType, InteractionConstants, Modifier, VdwType};
use crate::kernel_ref::{KernelOutput, LjParameters, MIN_DISTANCE_SQUARED};
use crate::super_grid::{BIN, CLUSTER, CLUSTERS_PER_BIN, SuperClusterGrid};
use crate::super_list::{BinEntry, GROUP, HALF, SuperClusterPairList};
use crate::tables::{EwaldCorrectionTable, EwaldTables};

/// `M_1_SQRTPI`
const ONE_OVER_SQRT_PI: f64 = 0.564_189_583_547_756;

/// A kernel with its constants, table and parameters.
#[derive(Debug, Clone, Copy)]
pub struct GpuReferenceKernel<'a> {
    ic: &'a InteractionConstants,
    table: Option<&'a EwaldCorrectionTable>,
    lj: &'a LjParameters,
}

impl<'a> GpuReferenceKernel<'a> {
    /// Takes the constants, the correction table and the parameters of the atom types.
    ///
    /// # Errors
    /// * `NotImplemented` for switched Lennard-Jones interactions and Lennard-Jones PME.
    /// * `InvalidInput` for cut-offs that are not positive, a longer one for Lennard-Jones than
    ///   for Coulomb interactions, and an Ewald table that is missing or too short.
    pub fn new(
        ic: &'a InteractionConstants,
        tables: &'a EwaldTables,
        lj: &'a LjParameters,
    ) -> GmxResult<Self> {
        let bad = |what: &str| Err(GmxError::InvalidInput(format!("non-bonded kernel: {what}")));
        let plain = matches!(
            ic.vdw.modifier,
            Modifier::None | Modifier::PotentialShift | Modifier::ExactCutoff
        );
        if ic.vdw.type_ != VdwType::Cut || !plain {
            return Err(GmxError::NotImplemented(
                "the reference kernel for graphics cards has a plain Lennard-Jones cut-off only"
                    .into(),
            ));
        }
        let (rc, rvdw) = (ic.coulomb.cutoff, ic.vdw.cutoff);
        if !(rc > 0.0 && rvdw > 0.0 && rvdw <= rc) {
            return bad("no kernel for these cut-offs");
        }
        let table = if ic.coulomb.type_ == CoulombType::Ewald {
            let Some(t) = &tables.coulomb else {
                return bad("Ewald electrostatics needs a correction table");
            };
            // Up to rounding, no distance inside the cut-off is above rc.
            let last = (f64::from(rc) * f64::from(t.scale) * (1.0 + 1e-6)) as usize;
            if t.scale.is_nan() || t.scale <= 0.0 || t.f.len() <= last + 1 {
                return bad("the correction table does not reach the cut-off");
            }
            Some(t)
        } else {
            None
        };
        Ok(Self { ic, table, lj })
    }

    /// Whether energies have the Coulomb interactions of all pairs. Those of pairs beyond the
    /// Lennard-Jones cut-off are missing otherwise.
    #[must_use]
    pub fn energies_are_whole(&self) -> bool {
        self.ic.vdw.cutoff >= self.ic.coulomb.cutoff
    }

    /// Adds the forces and shift forces of all pairs in the list, and with `energy` the
    /// energies, to `out`. `atom_type` is that of each place of the grid; the last type is that
    /// of places without an atom.
    ///
    /// # Errors
    /// `InvalidInput` when the arrays do not fit together or an index is out of range.
    pub fn run(
        &self,
        list: &SuperClusterPairList,
        grid: &SuperClusterGrid,
        atom_type: &[u32],
        shift_vectors: &[RVec; NUM_SHIFT_VECTORS],
        energy: bool,
        out: &mut KernelOutput,
    ) -> GmxResult<()> {
        let bad = |what: &str| Err(GmxError::InvalidInput(format!("non-bonded kernel: {what}")));
        let xq = grid.xq();
        if atom_type.len() != xq.len() || out.f.len() != xq.len() {
            return bad("wrong number of types or forces");
        }
        if atom_type.iter().any(|&t| t as usize >= self.lj.num_types()) {
            return bad("atom type out of range");
        }
        if out.coulomb.is_empty() || out.vdw.is_empty() {
            return bad("no place for the energies");
        }
        let entry_ok =
            |e: &BinEntry| e.bin < grid.num_bins() as u32 && e.end as usize <= list.groups().len();
        let clusters = (grid.num_bins() * CLUSTERS_PER_BIN) as u32;
        let groups_ok = list.groups().iter().all(|g| g.clusters.iter().all(|&c| c < clusters));
        if !(list.bins().iter().all(entry_ok) && groups_ok) {
            return bad("the list is not one of this grid");
        }
        for entry in list.bins() {
            self.entry(list, entry, xq, atom_type, shift_vectors, energy, out);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn entry(
        &self,
        list: &SuperClusterPairList,
        entry: &BinEntry,
        xq: &[[f32; 4]],
        atom_type: &[u32],
        shift_vectors: &[RVec; NUM_SHIFT_VECTORS],
        energy: bool,
        out: &mut KernelOutput,
    ) {
        let coulomb = &self.ic.coulomb;
        let (rcut2, rvdw2) =
            (coulomb.cutoff * coulomb.cutoff, self.ic.vdw.cutoff * self.ic.vdw.cutoff);
        let (dispersion, repulsion) =
            (self.ic.vdw.dispersion_shift.cpot, self.ic.vdw.repulsion_shift.cpot);
        let types = self.lj.num_types();
        let shift = entry.shift as usize;
        let [sx, sy, sz] = shift_vectors[shift];
        let central = shift == CENTRAL_SHIFT_INDEX;
        let first_cluster = entry.bin * CLUSTERS_PER_BIN as u32;
        let groups = &list.groups()[entry.start as usize..entry.end as usize];
        let (mut v_coulomb, mut v_vdw) = (0.0_f32, 0.0_f32);

        if central && groups.first().is_some_and(|g| g.clusters[0] == first_cluster) {
            // The bin with itself: the energy of the charges with themselves.
            let start = entry.bin as usize * BIN;
            for &[_, _, _, q] in &xq[start..start + BIN] {
                v_coulomb += q * q;
            }
            let factor = if self.table.is_none() {
                f64::from(-coulomb.epsfac) * 0.5 * f64::from(coulomb.rf_shift)
            } else {
                f64::from(-coulomb.epsfac * coulomb.ewald_coeff) * ONE_OVER_SQRT_PI
            };
            v_coulomb = (f64::from(v_coulomb) * factor) as f32;
        }

        for group in groups {
            let excluded = group.halves.map(|h| &list.exclusions()[h.exclusions as usize].0);
            for bit in 0..GROUP * CLUSTERS_PER_BIN {
                if group.halves[0].pairs >> bit & 1 == 0 {
                    continue;
                }
                let cj = group.clusters[bit / CLUSTERS_PER_BIN] as usize;
                let ci = first_cluster as usize + bit % CLUSTERS_PER_BIN;
                for ic in 0..CLUSTER {
                    let ia = ci * CLUSTER + ic;
                    let [x, y, z, q] = xq[ia];
                    let (ix, iy, iz, iq) = (sx + x, sy + y, sz + z, coulomb.epsfac * q);
                    let row = types * 2 * atom_type[ia] as usize;
                    let mut fi = [0.0_f32; 3];
                    for jc in 0..CLUSTER {
                        let ja = cj * CLUSTER + jc;
                        if central && ci == cj && ja <= ia {
                            continue;
                        }
                        let excluded = excluded[jc / HALF][jc % HALF * CLUSTER + ic];
                        let interact = (excluded >> bit & 1) as f32;
                        let [jx, jy, jz, jq] = xq[ja];
                        let (dx, dy, dz) = (ix - jx, iy - jy, iz - jz);
                        let rsq = dx * dx + dy * dy + dz * dz;
                        if rsq >= rcut2 {
                            continue;
                        }
                        let rsq = rsq.max(MIN_DISTANCE_SQUARED);
                        let rinv = 1.0 / rsq.sqrt();
                        let rinvsq = rinv * rinv;
                        let qq = iq * jq;
                        let mut v = 0.0;
                        let mut force;
                        if let Some(table) = self.table {
                            let r = rsq * rinv;
                            let rt = r * table.scale;
                            let n = rt as usize;
                            let eps = rt - n as f32;
                            let correction = (1.0 - eps) * table.f[n] + eps * table.f[n + 1];
                            force = qq * (interact * rinvsq - correction) * rinv;
                            if energy {
                                let erf = erf(f64::from(coulomb.ewald_coeff * r)) as f32;
                                v = qq * ((interact - erf) * rinv - interact * coulomb.ewald_shift);
                            }
                        } else {
                            let krsq = coulomb.rf_coefficient * rsq;
                            force = qq * (interact * rinv - 2.0 * krsq) * rinvsq;
                            if energy {
                                v = qq * (interact * rinv + krsq - coulomb.rf_shift);
                            }
                        }
                        if rsq < rvdw2 {
                            let at = row + 2 * atom_type[ja] as usize;
                            let (c6, c12) = (self.lj.matrix()[at], self.lj.matrix()[at + 1]);
                            let rinvsix = interact * rinvsq * rinvsq * rinvsq;
                            let disp = c6 * rinvsix;
                            let rep = c12 * rinvsix * rinvsix;
                            force += (rep - disp) * rinvsq;
                            if energy {
                                v_coulomb += v;
                                v_vdw += (rep + interact * c12 * repulsion) / 12.0
                                    - (disp + interact * c6 * dispersion) / 6.0;
                            }
                        }
                        let f = [force * dx, force * dy, force * dz];
                        for d in 0..3 {
                            fi[d] += f[d];
                            out.f[ja][d] -= f[d];
                        }
                    }
                    for d in 0..3 {
                        out.f[ia][d] += fi[d];
                        out.fshift[shift][d] += fi[d];
                    }
                }
            }
        }
        if energy {
            out.coulomb[0] += v_coulomb;
            out.vdw[0] += v_vdw;
        }
    }
}
