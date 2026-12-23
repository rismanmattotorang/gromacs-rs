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
// Ported from: src/gromacs/listed_forces/listed_forces_gpu_impl.cpp @ ee69e670
// Ported from: src/gromacs/listed_forces/listed_forces_gpu_impl_gpu.cpp @ ee69e670
// Ported from: src/gromacs/listed_forces/listed_forces_gpu_internal_shared.h @ ee69e670

//! Bonds, angles, dihedrals and 1-4 pairs on a graphics card, next to the short-range forces.
//!
//! Tolerance class **T1** against [`crate::listed::ListedSetup::calculate`].
//!
//! # Differences from upstream
//!
//! * One source in WGSL instead of one for each of CUDA, HIP and SYCL (ADR 0012), and one kernel
//!   for each kind of interaction instead of one for all.
//! * Angles, sines and cosines are computed with the polynomials of Cephes: WGSL promises only
//!   three digits for its own. An angle comes from the sine and the cosine, not from the cosine
//!   alone, which has few digits near 0 and 180 degrees.
//! * Energies and forces on images are added per workgroup on the card and in double precision
//!   afterwards.
//! * Interactions that refer to missing atoms or parameters are refused.
//!
//! * Ryckaert-Bellemans dihedrals with three atoms in a line have the energy of those of the
//!   processor. Theirs is not a number.
//!
//! As upstream, a bond of length zero has an energy, which the processor leaves out (F-162), and
//! pairs further apart than the table of the processor are computed, not left out.

use gmx_accel::{Access, Buffer, Device, Event, Kernel, Readback, Stream, addition};
use gmx_core::pbc::{NUM_SHIFT_VECTORS, PbcType, num_pbc_dimensions};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_topology::{FfParams, IParams, InteractionFunction as F, LocalTopology, Mtop};

use crate::listed::ListedOutput;

const SOURCE: &str = include_str!("gpu/listed.wgsl");

/// Invocations of a workgroup.
const GROUP: usize = 64;
/// Rows that a workgroup writes: forces on images and energies.
const ROWS: usize = NUM_SHIFT_VECTORS + 1;
/// Words of `Parameters` in the kernels, and the first that do not depend on the box.
const PARAMETERS: usize = 20;
const SCALE: usize = 3;
const COUNT: usize = 7;
const WIDTH: usize = 11;
const FIRST: usize = 15;
const ROW: usize = 16;
const NUM_KINDS: usize = 8;

/// The functions that a card computes (`sc_functionTypesOnGpu`), with the number of their kind
/// in the kernels.
const ON_CARD: [(F, usize); 9] = [
    (F::Bonds, 0),
    (F::Angles, 1),
    (F::Gromos96Angles, 2),
    (F::UreyBradleyPotential, 3),
    (F::ProperDihedrals, 4),
    (F::RyckaertBellemansDihedrals, 5),
    (F::ImproperDihedrals, 6),
    (F::PeriodicImproperDihedrals, 4),
    (F::LennardJones14, 7),
];

fn bad<T>(what: &str) -> GmxResult<T> {
    Err(GmxError::InvalidInput(format!("bonded forces on graphics cards: {what}")))
}

/// Whether a card computes some of the interactions of a system
/// (`bondedInteractionsCanRunOnGpu`).
#[must_use]
pub fn has_interactions(mtop: &Mtop) -> bool {
    let lists = mtop.moltype.iter().map(|m| &m.ilist).chain(&mtop.intermolecular_ilist);
    lists.into_iter().any(|l| ON_CARD.iter().any(|&(f, _)| !l[f].is_empty()))
}

/// The functions of `top` that a card computes: those it can, without perturbed interactions.
#[must_use]
pub fn functions(top: &LocalTopology) -> Vec<F> {
    let there = |&f: &F| !top.il[f].is_empty() && !top.has_perturbed(f);
    ON_CARD.iter().map(|&(f, _)| f).filter(there).collect()
}

/// The numbers of an interaction in the order in which the kernels want them.
fn numbers(ip: &IParams) -> [f32; 6] {
    match *ip {
        IParams::Harmonic { r_a, kr_a, .. } => [r_a, kr_a, 0.0, 0.0, 0.0, 0.0],
        IParams::UreyBradley { theta_a, ktheta_a, r13_a, k_ub_a, .. } => {
            [theta_a, ktheta_a, r13_a, k_ub_a, 0.0, 0.0]
        }
        IParams::ProperDihedral { phi_a, cp_a, mult, .. } => {
            [phi_a, cp_a, mult as f32, 0.0, 0.0, 0.0]
        }
        IParams::RyckaertBellemans { rbc_a, .. } => rbc_a,
        IParams::Lj14 { c6_a, c12_a, .. } => [c6_a, c12_a, 0.0, 0.0, 0.0, 0.0],
        _ => [0.0; 6],
    }
}

fn fits(kind: usize, ip: &IParams) -> bool {
    match kind {
        0 | 1 | 2 | 6 => matches!(ip, IParams::Harmonic { .. }),
        3 => matches!(ip, IParams::UreyBradley { .. }),
        4 => matches!(ip, IParams::ProperDihedral { .. }),
        5 => matches!(ip, IParams::RyckaertBellemans { .. }),
        _ => matches!(ip, IParams::Lj14 { .. }),
    }
}

/// The interactions of one function.
#[derive(Debug)]
struct Part {
    function: F,
    kind: usize,
    values: [u32; PARAMETERS],
    parameters: Buffer<u32>,
    /// The first group in the sums, and how many there are.
    first: usize,
    count: usize,
    groups: [u32; 3],
}

#[derive(Debug)]
struct Lists {
    parts: Vec<Part>,
    list: Buffer<u32>,
    sums: Buffer<[f32; 4]>,
}

/// Listed interactions on a card.
#[derive(Debug)]
pub struct GpuListed {
    device: Device,
    source: String,
    /// Without and with sums, made when they are needed.
    kernels: [Option<[Kernel; 2]>; NUM_KINDS],
    iparams: Vec<IParams>,
    numbers: Buffer<[f32; 6]>,
    scale: f32,
    lists: Option<Lists>,
}

impl GpuListed {
    /// Sends the parameters of a force field. `epsfac` is that of
    /// [`ListedSetup`](crate::listed::ListedSetup).
    ///
    /// # Errors
    /// `Internal` when the card or its driver fails.
    pub fn new(device: &Device, ffparams: &FfParams, epsfac: f32) -> GmxResult<Self> {
        Self::with_additions(device, ffparams, epsfac, device.adds_floats())
    }

    /// As [`Self::new`], for tests of the way in which cards without `atomic<f32>` add.
    ///
    /// # Errors
    /// See [`Self::new`].
    pub fn with_additions(
        device: &Device,
        ffparams: &FfParams,
        epsfac: f32,
        native: bool,
    ) -> GmxResult<Self> {
        let float = if native { "atomic<f32>" } else { "atomic<u32>" };
        let source = SOURCE.replace("FLOAT", float).replace("//ADD", &addition("forces", native));
        let all: Vec<_> = ffparams.iparams.iter().map(numbers).collect();
        let numbers = device.buffer("parameters of interactions", all.len().max(1))?;
        device.upload(&numbers, &all)?;
        Ok(Self {
            device: device.clone(),
            source,
            kernels: [const { None }; NUM_KINDS],
            iparams: ffparams.iparams.clone(),
            numbers,
            scale: epsfac * ffparams.fudge_qq,
            lists: None,
        })
    }

    fn prepare(&mut self, kind: usize) -> GmxResult<()> {
        if self.kernels[kind].is_some() {
            return Ok(());
        }
        let read = Access::Read;
        let access = [Access::Constants, read, read, read, Access::Write, Access::Write];
        let kernel = |sums: bool| {
            let constants = [("KIND", kind as f64), ("SUMS", f64::from(sums))];
            self.device.kernel(&self.source, "listed", &access, &constants)
        };
        self.kernels[kind] = Some([kernel(false)?, kernel(true)?]);
        Ok(())
    }

    /// Sends the interactions `functions` of `top`. `places` says where the positions and
    /// forces of each atom are in buffers of `num_places`.
    ///
    /// # Errors
    /// `InvalidInput` for functions that are not among [`functions`], lists that refer to
    /// missing atoms or wrong parameters, and places out of range; `Internal` when the card
    /// fails.
    pub fn set_lists(
        &mut self,
        top: &LocalTopology,
        functions: &[F],
        places: &[u32],
        num_places: usize,
    ) -> GmxResult<()> {
        self.lists = None;
        if places.iter().any(|&p| p as usize >= num_places) {
            return bad("a place is out of range");
        }
        let most = self.device.most_groups() as usize;
        let (mut parts, mut list, mut rows) = (Vec::new(), Vec::new(), 0);
        for &function in functions {
            let Some(&(_, kind)) = ON_CARD.iter().find(|&&(f, _)| f == function) else {
                return bad("there is no kernel for one of the functions");
            };
            if top.has_perturbed(function) {
                return bad("perturbed interactions are not supported");
            }
            let (iatoms, size) = (&top.il[function].iatoms, function.num_atoms() + 1);
            if iatoms.len() % size != 0 {
                return bad("the last interaction is not complete");
            }
            let first = list.len();
            for entry in iatoms.chunks_exact(size) {
                let of = usize::try_from(entry[0]).ok().and_then(|t| self.iparams.get(t));
                if !of.is_some_and(|ip| fits(kind, ip)) {
                    return bad("an interaction has no parameters or those of another function");
                }
                list.push(entry[0] as u32);
                for &a in &entry[1..] {
                    match usize::try_from(a).ok().and_then(|a| places.get(a)) {
                        Some(&place) => list.push(place),
                        None => return bad("an interaction refers to a missing atom"),
                    }
                }
            }
            let count = iatoms.len() / size;
            if count == 0 {
                continue;
            }
            let groups = count.div_ceil(GROUP);
            if groups.div_ceil(most) > most || list.len() > u32::MAX as usize {
                return bad("there are too many interactions");
            }
            self.prepare(kind)?;
            let mut values = [0; PARAMETERS];
            values[SCALE] = self.scale.to_bits();
            values[COUNT] = count as u32;
            values[WIDTH] = most as u32;
            values[FIRST] = first as u32;
            values[ROW] = (rows * ROWS) as u32;
            parts.push(Part {
                function,
                kind,
                parameters: self.device.constants("parameters of a list", &values)?,
                values,
                first: rows,
                count: groups,
                groups: [groups.min(most) as u32, groups.div_ceil(most) as u32, 1],
            });
            rows += groups;
        }
        let on_card = self.device.buffer("listed interactions", list.len().max(1))?;
        self.device.upload(&on_card, &list)?;
        let sums = self.device.buffer("sums of listed interactions", (rows * ROWS).max(1))?;
        self.lists = Some(Lists { parts, list: on_card, sums });
        Ok(())
    }

    /// Adds the forces at the positions `xq`, with the charges, to `f`, as a part of `stream`.
    /// Both are in the order of the places. The box `b` holds for all of a stream.
    ///
    /// # Errors
    /// `InvalidInput` without lists; `Internal` when the card fails; those of
    /// [`num_pbc_dimensions`].
    pub fn run(
        &mut self,
        stream: &mut Stream<'_>,
        (pbc_type, b): (PbcType, &Matrix3),
        xq: &Buffer<[f32; 4]>,
        f: &Buffer<[f32; 3]>,
        sums: bool,
    ) -> GmxResult<()> {
        let Some(lists) = &mut self.lists else { return bad("there are no lists") };
        let cell = cell(pbc_type, b)?;
        for part in &mut lists.parts {
            for (at, v) in cell {
                part.values[at] = v.to_bits();
            }
            self.device.upload(&part.parameters, &part.values)?;
            let args = [
                part.parameters.arg(),
                xq.arg(),
                lists.list.arg(),
                self.numbers.arg(),
                f.arg(),
                lists.sums.arg(),
            ];
            if let Some(kernels) = &self.kernels[part.kind] {
                stream.run(&kernels[usize::from(sums)], &args, part.groups)?;
            }
        }
        Ok(())
    }

    /// Asks for the energies and forces on images of a [`Self::run`] with sums in the same
    /// stream.
    ///
    /// # Errors
    /// `InvalidInput` without lists; `Internal` when the card fails.
    pub fn read_sums(&self, stream: &mut Stream<'_>) -> GmxResult<ListedSums> {
        let Some(lists) = &self.lists else { return bad("there are no lists") };
        let parts = lists.parts.iter().map(|p| (p.function, p.first, p.count)).collect();
        Ok(ListedSums { parts, sums: stream.read(&lists.sums)? })
    }
}

/// Energies and forces on images on their way from a card.
#[derive(Debug)]
pub struct ListedSums {
    parts: Vec<(F, usize, usize)>,
    sums: Readback<[f32; 4]>,
}

impl ListedSums {
    /// Waits for them and adds them to `out`; the energies of pairs to those of the first
    /// energy group with itself. `event` is the end of the stream.
    ///
    /// # Errors
    /// `InvalidInput` for the event of another stream; `Internal` when the card fails.
    pub fn wait(self, event: &Event, out: &mut ListedOutput) -> GmxResult<()> {
        let sums = self.sums.wait(event)?;
        let mut on_images = [[0.0_f64; 3]; NUM_SHIFT_VECTORS];
        for (function, first, count) in self.parts {
            let mut energy = [0.0_f64; 2];
            for group in sums.chunks_exact(ROWS).skip(first).take(count) {
                for (sum, f) in on_images.iter_mut().zip(group) {
                    (0..3).for_each(|d| sum[d] += f64::from(f[d]));
                }
                (0..2).for_each(|i| energy[i] += f64::from(group[NUM_SHIFT_VECTORS][i]));
            }
            if function == F::LennardJones14 {
                out.vdw_14[0] += energy[0] as f32;
                out.coulomb_14[0] += energy[1] as f32;
            } else {
                out.term[function.index()] += energy[0] as f32;
            }
        }
        for (out, sum) in out.fshift.as_flattened_mut().iter_mut().zip(on_images.as_flattened()) {
            *out += *sum as f32;
        }
        Ok(())
    }
}

/// The box (`setPbcAiuc`) with the places of its numbers in `Parameters`.
fn cell(pbc_type: PbcType, b: &Matrix3) -> GmxResult<[(usize, f32); 9]> {
    let dimensions = usize::try_from(num_pbc_dimensions(pbc_type)?).unwrap_or(0);
    let of = |d: usize| if d < dimensions { b[d] } else { [0.0; 3] };
    let inverse: RVec = std::array::from_fn(|d| if d < dimensions { 1.0 / b[d][d] } else { 0.0 });
    let ([xx, ..], [yx, yy, _], [zx, zy, zz]) = (of(0), of(1), of(2));
    let [x, y, z] = inverse;
    Ok([(0, x), (1, y), (2, z), (4, xx), (8, yx), (9, yy), (12, zx), (13, zy), (14, zz)])
}
