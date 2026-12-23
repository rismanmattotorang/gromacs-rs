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
// Ported from: src/gromacs/nbnxm/cuda/nbnxm_cuda_kernel.cuh @ ee69e670
// Ported from: src/gromacs/nbnxm/cuda/nbnxm_cuda_kernel_pruneonly.cuh @ ee69e670
// Ported from: src/gromacs/nbnxm/nbnxm_gpu_data_mgmt.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/cuda/nbnxm_gpu_buffer_ops_internal.cu @ ee69e670

//! Short-range forces on a graphics card.
//!
//! A [`GpuKernel`] has the parameters and a list of pairs on the card. [`GpuKernel::start`]
//! sends positions and returns while the card computes; [`Running::finish`] waits and adds the
//! results. [`GpuKernel::prune`] shortens the list to pairs inside a smaller radius.
//!
//! Positions can also come from another buffer of the card ([`GpuKernel::take_positions`]), and
//! forces can stay there ([`GpuKernel::launch`]).
//!
//! Tolerance class **T1** against [`crate::kernel_gpu_ref`] and [`crate::kernel_ref`]. Pairs
//! are added in the order in which the card comes to them, so that two runs on the same card
//! can differ in the last bits, as upstream.
//!
//! # Differences from upstream
//!
//! * One source in WGSL instead of one for each of CUDA, HIP and SYCL (ADR 0012).
//! * The Ewald correction always comes from the approximation that upstream uses on current
//!   cards (`pmecorrF`), never from a table, and that of the energy likewise instead of `erfc`. Both end at `beta r = 4`,
//!   which small values of `ewald-rtol` reach; beyond, `erf` is 1 in single precision.
//! * The grid part of Lennard-Jones PME comes from a series at short distances, where the
//!   difference in upstream's formula loses most of its digits. This matters for excluded
//!   pairs only.
//! * Energies and shift forces are added per bin on the card and in double precision
//!   afterwards, so that they do not lose digits in large systems.
//! * Energies of the charges with themselves are added by the processor.
//! * A card is told which pairs are close by a call of its own instead of the first step with
//!   a new list.
//! * A cut-off with parameters from a combination rule has no kernel of its own: the matrix
//!   of all pairs of types gives the same forces.

use gmx_accel::{Access, Buffer, Device, Event, Kernel, Readback, Stream, addition};
use gmx_core::pbc::NUM_SHIFT_VECTORS;
use gmx_core::{GmxError, GmxResult, RVec};

use crate::constants::{CoulombType, InteractionConstants, LjPmeCombination, Modifier, VdwType};
use crate::kernel_ref::{KernelOutput, LjParameters, MIN_DISTANCE_SQUARED};
use crate::super_grid::{CLUSTERS_PER_BIN, SuperClusterGrid};
use crate::super_list::{GROUP, HALF, SuperClusterPairList};

const COMMON: &str = include_str!("gpu/common.wgsl");
const PAIRS: &str = include_str!("gpu/pairs.wgsl");
const PRUNE: &str = include_str!("gpu/prune.wgsl");
const POSITIONS: &str = include_str!("gpu/positions.wgsl");

/// `M_1_SQRTPI`
const ONE_OVER_SQRT_PI: f64 = 0.564_189_583_547_756;
/// Values per bin: two energies and a shift force.
const SUMS: usize = 5;
/// Words of `Parameters` in the kernels, and the places of those that change.
const PARAMETERS: usize = 28;
const NUM_BINS: usize = 25;
const PRUNE2: usize = 27;

/// Short-range forces on a card.
#[derive(Debug)]
pub struct GpuKernel {
    device: Device,
    forces: Kernel,
    forces_and_sums: Kernel,
    pruning: Kernel,
    sorting: Kernel,
    /// `Parameters` as bits.
    values: [u32; PARAMETERS],
    num_types: usize,
    /// Energy per squared charge, and that of each type with itself.
    self_coulomb: f64,
    self_lj: Vec<f64>,
    parameters: Buffer<u32>,
    lj: Buffer<[f32; 2]>,
    shifts: Buffer<[f32; 4]>,
    list: Option<OnCard>,
}

/// Atoms and pairs on the card.
#[derive(Debug)]
struct OnCard {
    xq: Buffer<[f32; 4]>,
    types: Buffer<u32>,
    bins: Buffer<[u32; 4]>,
    groups: Buffer<[u32; GROUP + 4]>,
    pairs: Buffer<u32>,
    exclusions: Buffer<u32>,
    /// The place of each atom, and what the kernel that sorts needs to know.
    places: Buffer<u32>,
    sorting: Buffer<u32>,
    f: Buffer<[f32; 3]>,
    sums: Buffer<[f32; SUMS]>,
    /// Number of workgroups.
    size: [u32; 3],
    radius: f32,
    /// The shift of each bin.
    shift: Vec<u32>,
    self_energy: [f64; 2],
}

fn bad<T>(what: &str) -> GmxResult<T> {
    Err(GmxError::InvalidInput(format!("non-bonded kernel for graphics cards: {what}")))
}

/// Memory on the card with these contents.
fn sent<T: bytemuck::Pod>(device: &Device, label: &str, data: &[T]) -> GmxResult<Buffer<T>> {
    let buffer = device.buffer(label, data.len())?;
    device.upload(&buffer, data)?;
    Ok(buffer)
}

impl GpuKernel {
    /// Compiles the kernels for these interactions.
    ///
    /// # Errors
    /// * `InvalidInput` for a Lennard-Jones cut-off that is longer than the Coulomb one, or
    ///   shorter without Ewald electrostatics; for the modifier `ExactCutoff`; and when
    ///   parameters per type are missing for Lennard-Jones PME.
    /// * `Internal` when the card or its driver fails.
    pub fn new(device: &Device, ic: &InteractionConstants, lj: &LjParameters) -> GmxResult<Self> {
        let native = device.adds_floats();
        Self::with_additions(device, ic, lj, native)
    }

    /// As [`Self::new`], for tests of the way in which cards without `atomic<f32>` add.
    ///
    /// # Errors
    /// See [`Self::new`].
    pub fn with_additions(
        device: &Device,
        ic: &InteractionConstants,
        lj: &LjParameters,
        native: bool,
    ) -> GmxResult<Self> {
        let (c, vdw) = (&ic.coulomb, &ic.vdw);
        let ewald = c.type_ == CoulombType::Ewald;
        let cutoffs = vdw.cutoff > 0.0
            && (vdw.cutoff == c.cutoff || ewald && vdw.cutoff < c.cutoff)
            && c.cutoff.is_finite();
        if !cutoffs {
            return bad("no kernel for these cut-offs");
        }
        let form = match (vdw.type_, vdw.modifier, lj.pme_rule()) {
            (VdwType::Pme, _, Some(LjPmeCombination::Geometric)) => 3,
            (VdwType::Pme, _, Some(LjPmeCombination::LorentzBerthelot)) => 4,
            (VdwType::Pme, _, None) => {
                return bad("Lennard-Jones PME needs combination parameters per type");
            }
            (VdwType::Cut, Modifier::None | Modifier::PotentialShift, _) => 0,
            (VdwType::Cut, Modifier::ForceSwitch, _) => 1,
            (VdwType::Cut, Modifier::PotentialSwitch, _) => 2,
            (VdwType::Cut, Modifier::ExactCutoff, _) => {
                return bad("unsupported Lennard-Jones modifier");
            }
        };

        let (disp, rep, sw) = (&vdw.dispersion_shift, &vdw.repulsion_shift, &vdw.switch);
        let lj_beta2 = vdw.ewald_coeff * vdw.ewald_coeff;
        let lj_beta6_6 = (f64::from(lj_beta2 * lj_beta2 * lj_beta2) / 6.0) as f32;
        let numbers = [
            [c.cutoff * c.cutoff, vdw.cutoff * vdw.cutoff, MIN_DISTANCE_SQUARED, c.epsfac],
            [c.rf_coefficient, c.rf_shift, c.ewald_coeff, c.ewald_shift],
            [disp.cpot, disp.c2, disp.c3, 0.0],
            [rep.cpot, rep.c2, rep.c3, 0.0],
            [sw.c3, sw.c4, sw.c5, 0.0],
            [vdw.switch_distance, lj_beta2, lj_beta6_6, vdw.ewald_shift],
        ];
        let mut values = [0; PARAMETERS];
        for (v, x) in values.iter_mut().zip(numbers.as_flattened()) {
            *v = x.to_bits();
        }
        values[24] = lj.num_types() as u32;
        values[26] = device.most_groups();

        let grid = |pairs| [&[Access::Constants][..], &[Access::Read; 4], &[pairs]].concat();
        let pruning =
            device.kernel(&[COMMON, PRUNE].concat(), "prune", &grid(Access::Write), &[])?;
        let float = if native { "atomic<f32>" } else { "atomic<u32>" };
        let add = addition("forces", native) + &addition("sums", native);
        let source = [COMMON, PAIRS].concat().replace("FLOAT", float).replace("//ADD", &add);
        let access = [&grid(Access::Read)[..], &[Access::Read; 3], &[Access::Write; 2]].concat();
        let kernel = |sums: bool| {
            let constants =
                [("EWALD", f64::from(ewald)), ("LJ", f64::from(form)), ("SUMS", f64::from(sums))];
            device.kernel(&source, "nonbonded", &access, &constants)
        };

        // The part of a grid that a charge or an atom has with itself, or the reaction field.
        let self_coulomb = if ewald {
            -f64::from(c.epsfac) * f64::from(c.ewald_coeff) * ONE_OVER_SQRT_PI
        } else {
            -0.5 * f64::from(c.epsfac) * f64::from(c.rf_shift)
        };
        let n = lj.num_types();
        let c6 = lj.matrix().iter().step_by(2 * (n + 1)).copied();
        let factor = if form >= 3 { f64::from(lj_beta6_6) / 12.0 } else { 0.0 };
        let table: Vec<[f32; 2]> = [lj.matrix(), lj.combination_parameters()]
            .iter()
            .flat_map(|of| of.chunks_exact(2).map(|p| [p[0], p[1]]))
            .collect();
        Ok(Self {
            forces: kernel(false)?,
            forces_and_sums: kernel(true)?,
            pruning,
            sorting: device.kernel(
                POSITIONS,
                "sort_positions",
                &[Access::Constants, Access::Read, Access::Read, Access::Write],
                &[],
            )?,
            num_types: n,
            self_coulomb,
            self_lj: c6.map(|c6| f64::from(c6) * factor).collect(),
            parameters: device.constants("parameters", &values)?,
            values,
            lj: sent(device, "Lennard-Jones parameters", &table)?,
            shifts: device.buffer("shift vectors", NUM_SHIFT_VECTORS)?,
            list: None,
            device: device.clone(),
        })
    }

    /// Sends a new list of pairs with the types of its atoms. The energy of the charges with
    /// themselves is that of the grid as it is now; other charges need a new list. `atom_type` is that
    /// of each place of the grid; the last type is that of places without an atom.
    ///
    /// # Errors
    /// `InvalidInput` when the arrays do not fit together or the list is for another grid;
    /// `Internal` when it does not fit on the card.
    pub fn set_list(
        &mut self,
        list: &SuperClusterPairList,
        grid: &SuperClusterGrid,
        atom_type: &[u32],
    ) -> GmxResult<()> {
        let n = grid.xq().len();
        if atom_type.len() != n || atom_type.iter().any(|&t| t as usize >= self.num_types) {
            return bad("an atom type is missing or out of range");
        }
        let clusters = (grid.num_bins() * CLUSTERS_PER_BIN) as u32;
        let bins_ok = list.bins().iter().all(|e| {
            (e.bin as usize) < grid.num_bins()
                && (e.shift as usize) < NUM_SHIFT_VECTORS
                && e.end as usize <= list.groups().len()
        });
        let groups_ok = list.groups().iter().all(|g| g.clusters.iter().all(|&c| c < clusters));
        if !bins_ok || !groups_ok {
            return bad("the list is not one of this grid");
        }
        let most = self.device.most_groups() as usize;
        let rows = list.bins().len().div_ceil(most);
        if rows > most || grid.places().len().div_ceil(64 * most) > most {
            return bad("the list has too many entries");
        }

        let d = &self.device;
        let bins: Vec<_> = list.bins().iter().map(|e| [e.bin, e.shift, e.start, e.end]).collect();
        let groups: Vec<_> = list
            .groups()
            .iter()
            .map(|g| {
                let ([a, b, c, d], [lower, upper]) = (g.clusters, g.halves);
                [a, b, c, d, lower.pairs, lower.exclusions, upper.pairs, upper.exclusions]
            })
            .collect();
        let pairs: Vec<u32> = groups.iter().map(|g| g[GROUP]).collect();
        let exclusions: Vec<u32> = list.exclusions().iter().flat_map(|e| e.0).collect();
        let square = |q: f32| f64::from(q) * f64::from(q);
        let charges: f64 = grid.xq().iter().map(|&[_, _, _, q]| square(q)).sum();
        let grid_part: f64 = atom_type.iter().map(|&t| self.self_lj[t as usize]).sum();
        let new = OnCard {
            xq: d.buffer("positions and charges", n)?,
            types: sent(d, "types", atom_type)?,
            bins: sent(d, "bins", &bins)?,
            groups: sent(d, "groups", &groups)?,
            pairs: sent(d, "pairs", &pairs)?,
            exclusions: if exclusions.is_empty() {
                d.buffer("exclusions", HALF * crate::super_grid::CLUSTER)?
            } else {
                sent(d, "exclusions", &exclusions)?
            },
            places: sent(d, "places", grid.places())?,
            sorting: d.constants("atoms", &[grid.places().len() as u32, most as u32, 0, 0])?,
            f: d.buffer("forces", n)?,
            sums: d.buffer("energies and shift forces", bins.len())?,
            size: [list.bins().len().min(most) as u32, rows as u32, 1],
            radius: list.radius(),
            shift: list.bins().iter().map(|e| e.shift).collect(),
            self_energy: [self.self_coulomb * charges, grid_part],
        };
        // Without a list, should the upload fail.
        self.list = None;
        self.values[NUM_BINS] = bins.len() as u32;
        self.device.upload(&self.parameters, &self.values)?;
        self.list = Some(new);
        Ok(())
    }

    /// Sends positions, in the order of the clusters, and charges, for [`Self::prune_there`],
    /// [`Self::start_there`] and [`Self::launch`].
    ///
    /// # Errors
    /// `InvalidInput` without a list, or for another number of positions; `Internal` when the
    /// card fails.
    pub fn send_positions(
        &self,
        xq: &[[f32; 4]],
        shifts: &[RVec; NUM_SHIFT_VECTORS],
    ) -> GmxResult<()> {
        let list = self.list()?;
        if xq.len() != list.xq.len() {
            return bad("wrong number of positions");
        }
        self.device.upload(&list.xq, xq)?;
        self.set_shifts(shifts)
    }

    fn set_shifts(&self, shifts: &[RVec; NUM_SHIFT_VECTORS]) -> GmxResult<()> {
        let shifts = shifts.map(|[x, y, z]| [x, y, z, 0.0]);
        self.device.upload(&self.shifts, &shifts)
    }

    /// Takes positions, in the order of the atoms, from another buffer on the card, for
    /// [`Self::prune_there`], [`Self::start_there`] and [`Self::launch`]. Charges are those of
    /// the last [`Self::send_positions`], which must come first with a new list.
    ///
    /// # Errors
    /// `InvalidInput` without a list, or for another number of atoms; `Internal` when the
    /// card fails.
    pub fn take_positions(
        &self,
        x: &Buffer<[f32; 3]>,
        shifts: &[RVec; NUM_SHIFT_VECTORS],
    ) -> GmxResult<()> {
        let l = self.list()?;
        if x.len() != l.places.len() {
            return bad("wrong number of positions");
        }
        self.set_shifts(shifts)?;
        let groups = (x.len() as u32).div_ceil(64);
        let most = self.device.most_groups();
        let mut stream = self.device.stream();
        let args = [l.sorting.arg(), x.arg(), l.places.arg(), l.xq.arg()];
        stream.run(&self.sorting, &args, [groups.min(most), groups.div_ceil(most), 1])?;
        stream.submit().map(drop)
    }

    fn list(&self) -> GmxResult<&OnCard> {
        match &self.list {
            Some(list) => Ok(list),
            None => bad("there is no list of pairs"),
        }
    }

    /// Leaves only pairs of clusters with atoms inside `radius` at these positions, out of
    /// all in the list. Pairs that an earlier call left out can return.
    ///
    /// # Errors
    /// `InvalidInput` without a list, for another number of positions, and for a radius that
    /// is not positive or larger than that of the list; `Internal` when the card fails.
    pub fn prune(
        &mut self,
        xq: &[[f32; 4]],
        shifts: &[RVec; NUM_SHIFT_VECTORS],
        radius: f32,
    ) -> GmxResult<()> {
        self.send_positions(xq, shifts)?;
        self.prune_there(radius)
    }

    /// As [`Self::prune`], at the positions that are on the card.
    ///
    /// # Errors
    /// See [`Self::prune`].
    pub fn prune_there(&mut self, radius: f32) -> GmxResult<()> {
        if self.list.as_ref().is_some_and(|l| radius.is_nan() || radius <= 0.0 || radius > l.radius)
        {
            return bad("no such radius for pruning");
        }
        self.values[PRUNE2] = (radius * radius).to_bits();
        self.device.upload(&self.parameters, &self.values)?;
        let l = self.list()?;
        let mut stream = self.device.stream();
        stream.clear(&l.pairs);
        let args = [
            self.parameters.arg(),
            l.xq.arg(),
            self.shifts.arg(),
            l.bins.arg(),
            l.groups.arg(),
            l.pairs.arg(),
        ];
        stream.run(&self.pruning, &args, l.size)?;
        stream.submit().map(drop)
    }

    /// The pairs of each group that are left, in the bits of
    /// [`HalfGroup::pairs`](crate::super_list::HalfGroup::pairs).
    ///
    /// # Errors
    /// `InvalidInput` without a list; `Internal` when the card fails.
    pub fn pairs_left(&self) -> GmxResult<Vec<u32>> {
        let list = self.list()?;
        let mut stream = self.device.stream();
        let pairs = stream.read(&list.pairs)?;
        pairs.wait(&stream.submit()?)
    }

    /// Starts the computation of forces, and with `sums` of energies and shift forces, at the
    /// positions of [`SuperClusterGrid::xq`].
    ///
    /// # Errors
    /// `InvalidInput` without a list, or for another number of positions; `Internal` when the
    /// card fails.
    pub fn start(
        &self,
        xq: &[[f32; 4]],
        shifts: &[RVec; NUM_SHIFT_VECTORS],
        sums: bool,
    ) -> GmxResult<Running<'_>> {
        self.send_positions(xq, shifts)?;
        self.start_there(sums)
    }

    /// As [`Self::start`], at the positions that are on the card.
    ///
    /// # Errors
    /// `InvalidInput` without a list; `Internal` when the card fails.
    pub fn start_there(&self, sums: bool) -> GmxResult<Running<'_>> {
        self.start_with(sums, |_, _, _| Ok(()))
    }

    /// As [`Self::start_there`]. `more` can add to the forces, the last buffer that it gets,
    /// with the positions and charges in the other. Both are in the order of the clusters.
    ///
    /// # Errors
    /// See [`Self::start_there`], and those of `more`.
    pub fn start_with(
        &self,
        sums: bool,
        more: impl FnOnce(&mut Stream<'_>, &Buffer<[f32; 4]>, &Buffer<[f32; 3]>) -> GmxResult<()>,
    ) -> GmxResult<Running<'_>> {
        let l = self.list()?;
        let mut stream = self.device.stream();
        self.add_to(&mut stream, l, sums)?;
        more(&mut stream, &l.xq, &l.f)?;
        let f = stream.read(&l.f)?;
        let sums = if sums { Some(stream.read(&l.sums)?) } else { None };
        Ok(Running { list: l, f, sums, event: stream.submit()? })
    }

    /// Computes forces at the positions that are on the card, and leaves them in
    /// [`Self::forces`].
    ///
    /// # Errors
    /// `InvalidInput` without a list; `Internal` when the card fails.
    pub fn launch(&self) -> GmxResult<()> {
        self.launch_with(|_, _, _| Ok(()))
    }

    /// As [`Self::launch`], with `more` as for [`Self::start_with`].
    ///
    /// # Errors
    /// See [`Self::launch`], and those of `more`.
    pub fn launch_with(
        &self,
        more: impl FnOnce(&mut Stream<'_>, &Buffer<[f32; 4]>, &Buffer<[f32; 3]>) -> GmxResult<()>,
    ) -> GmxResult<()> {
        let l = self.list()?;
        let mut stream = self.device.stream();
        self.add_to(&mut stream, l, false)?;
        more(&mut stream, &l.xq, &l.f)?;
        stream.submit().map(drop)
    }

    /// The last forces, in the order of the clusters, and the place of each atom there.
    ///
    /// # Errors
    /// `InvalidInput` without a list.
    pub fn forces(&self) -> GmxResult<(&Buffer<[f32; 3]>, &Buffer<u32>)> {
        self.list().map(|l| (&l.f, &l.places))
    }

    fn add_to(&self, stream: &mut Stream<'_>, l: &OnCard, sums: bool) -> GmxResult<()> {
        stream.clear(&l.f);
        stream.clear(&l.sums);
        let args = [
            self.parameters.arg(),
            l.xq.arg(),
            self.shifts.arg(),
            l.bins.arg(),
            l.groups.arg(),
            l.pairs.arg(),
            l.exclusions.arg(),
            l.types.arg(),
            self.lj.arg(),
            l.f.arg(),
            l.sums.arg(),
        ];
        let kernel = if sums { &self.forces_and_sums } else { &self.forces };
        stream.run(kernel, &args, l.size)
    }
}

/// Forces that a card is computing.
#[derive(Debug)]
pub struct Running<'a> {
    list: &'a OnCard,
    f: Readback<[f32; 3]>,
    sums: Option<Readback<[f32; SUMS]>>,
    event: Event,
}

impl Running<'_> {
    /// The end of the stream, for what else is read from it.
    #[must_use]
    pub fn event(&self) -> &Event {
        &self.event
    }

    /// Waits for the card and adds what it found.
    ///
    /// # Errors
    /// `InvalidInput` for another number of forces, or more than one energy group;
    /// `Internal` when the card fails.
    pub fn finish(self, out: &mut KernelOutput) -> GmxResult<()> {
        if out.f.len() != self.list.f.len() {
            return bad("wrong number of forces");
        }
        if self.sums.is_some() && (out.coulomb.len() != 1 || out.vdw.len() != 1) {
            return bad("there are no kernels with energy groups");
        }
        let f = self.f.wait(&self.event)?;
        let sums = self.sums.map(|s| s.wait(&self.event)).transpose()?;
        for (out, f) in out.f.iter_mut().zip(f) {
            for d in 0..3 {
                out[d] += f[d];
            }
        }
        let Some(sums) = sums else {
            return Ok(());
        };
        let mut energy = self.list.self_energy;
        let mut on_shifts = [[0.0_f64; 3]; NUM_SHIFT_VECTORS];
        for ([coulomb, vdw, x, y, z], &shift) in sums.into_iter().zip(&self.list.shift) {
            energy[0] += f64::from(coulomb);
            energy[1] += f64::from(vdw);
            for (sum, f) in on_shifts[shift as usize].iter_mut().zip([x, y, z]) {
                *sum += f64::from(f);
            }
        }
        out.coulomb[0] += energy[0] as f32;
        out.vdw[0] += energy[1] as f32;
        for (out, sum) in out.fshift.as_flattened_mut().iter_mut().zip(on_shifts.as_flattened()) {
            *out += *sum as f32;
        }
        Ok(())
    }
}
