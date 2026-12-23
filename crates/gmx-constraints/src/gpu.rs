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
// Ported from: src/gromacs/mdlib/lincs_gpu.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/lincs_gpu_internal_sycl.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/settle_gpu.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/settle_gpu_internal_sycl.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/constraint_gpu_helpers.cpp @ ee69e670

//! LINCS and SETTLE on a graphics card, for positions after a step.
//!
//! Tolerance class **T1** against [`Constraints::apply_to_positions`].
//!
//! # Differences from upstream
//!
//! * One source in WGSL instead of one for each of CUDA, HIP and SYCL (ADR 0012).
//! * Constraints in triangles are refused. Upstream does so too unless an environment variable
//!   turns its unfinished support on.
//! * Constraints that are coupled to each other are put into a workgroup in the order in which
//!   the matrix lists them. Theirs is another one, which changes the order of sums only.
//! * The virial is added per workgroup on the card and in double precision afterwards.
//!
//! As upstream, nothing is said about constraints that rotate too much, and their deviation is
//! not measured.

use gmx_accel::{Access, Arg, Buffer, Device, Event, Kernel, Readback, Stream, addition};
use gmx_core::pbc::{PbcType, num_pbc_dimensions};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_topology::{InteractionFunction as F, Mtop};

use crate::all::Constraints;
use crate::lincs::{Lincs, Matrix};
use crate::settle::SettleData;

const COMMON: &str = include_str!("gpu/common.wgsl");
const LINCS: &str = include_str!("gpu/lincs.wgsl");
const SETTLE: &str = include_str!("gpu/settle.wgsl");

/// Invocations of a workgroup, and the most constraints that can be coupled to each other.
pub const GROUP: usize = 256;
/// The place of a constraint that is none.
const NONE: u32 = u32::MAX;
/// Words of `Parameters` in the kernels.
const PARAMETERS: usize = 24;

fn bad<T>(what: &str) -> GmxResult<T> {
    Err(GmxError::InvalidInput(format!("constraints on graphics cards: {what}")))
}

/// What decides whether LINCS can do the constraints of a system on a card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoupledConstraints {
    /// The most constraints that are coupled to each other; no more than [`GROUP`] can be
    /// (`isNumCoupledConstraintsSupported`).
    pub most: usize,
    /// Whether there are constraints in triangles, which are refused.
    pub triangles: bool,
}

/// Looks at the constraints of all molecules.
///
/// # Errors
/// `InvalidInput` for constraints that refer to missing atoms or parameters.
pub fn coupled_constraints(mtop: &Mtop) -> GmxResult<CoupledConstraints> {
    let triangles = Lincs::from_mtop(mtop, 1, 1, true, 0)?.num_triangle_constraints() > 0;
    let mut most = 0;
    for molt in &mtop.moltype {
        // Any other atom in the same group; the last one points to itself.
        let mut next: Vec<usize> = (0..molt.atoms.atom.len()).collect();
        let last = |next: &[usize], mut a: usize| {
            while next[a] != a {
                a = next[a];
            }
            a
        };
        let pairs: Vec<[usize; 2]> = molt.ilist[F::Constraints]
            .iatoms
            .chunks_exact(3)
            .map(|c| [c[1] as usize, c[2] as usize])
            .collect();
        for &[i, j] in &pairs {
            let (i, j) = (last(&next, i), last(&next, j));
            next[i.min(j)] = i.max(j);
        }
        let mut count = vec![0; next.len()];
        for &[i, _] in &pairs {
            let group = last(&next, i);
            count[group] += 1;
            most = most.max(count[group]);
        }
    }
    Ok(CoupledConstraints { most, triangles })
}

/// One algorithm on the card.
#[derive(Debug)]
struct Part {
    kernel: Kernel,
    kernel_with_virial: Kernel,
    values: [u32; PARAMETERS],
    parameters: Buffer<u32>,
    virial: Buffer<[f32; 6]>,
    groups: [u32; 3],
}

impl Part {
    /// `count` things that `values` say something about.
    fn new(
        device: &Device,
        source: &str,
        access: &[Access],
        count: usize,
        values: &[(usize, u32)],
    ) -> GmxResult<Self> {
        let access = [&[Access::Constants][..], access].concat();
        let kernel =
            |virial| device.kernel(source, "main", &access, &[("VIRIAL", f64::from(virial))]);
        let most = device.most_groups() as usize;
        let groups = count.div_ceil(GROUP);
        if groups.div_ceil(most) > most {
            return bad("there are too many");
        }
        let mut all = [0; PARAMETERS];
        all[7] = count as u32;
        all[11] = most as u32;
        values.iter().for_each(|&(at, v)| all[at] = v);
        Ok(Self {
            kernel: kernel(false)?,
            kernel_with_virial: kernel(true)?,
            values: all,
            parameters: device.constants("parameters of constraints", &all)?,
            virial: device.buffer("virial of constraints", groups)?,
            groups: [groups.min(most) as u32, groups.div_ceil(most) as u32, 1],
        })
    }

    /// Sends what can change from one step to the next.
    fn set(&mut self, device: &Device, cell: &[u32; 15]) -> GmxResult<()> {
        // Every fourth word of the first is another one.
        for (at, v) in cell.iter().enumerate().filter(|(at, _)| at % 4 != 3 || *at == 3) {
            self.values[at] = *v;
        }
        device.upload(&self.parameters, &self.values)
    }

    fn run(&self, stream: &mut Stream<'_>, args: &[Arg<'_>], virial: bool) -> GmxResult<()> {
        let args = [&[self.parameters.arg()], args].concat();
        let kernel = if virial { &self.kernel_with_virial } else { &self.kernel };
        stream.run(kernel, &args, self.groups)
    }
}

/// LINCS with the constraints on the card.
#[derive(Debug)]
struct OfDistances {
    part: Part,
    constraints: Buffer<[u32; 4]>,
    ranges: Buffer<[u32; 2]>,
    coupled: Buffer<[u32; 2]>,
    matrix: Buffer<f32>,
    inverse_mass: Buffer<f32>,
}

/// SETTLE with the waters on the card.
#[derive(Debug)]
struct OfWater {
    part: Part,
    waters: Buffer<[u32; 3]>,
}

/// The constraints of a system on a card.
#[derive(Debug)]
pub struct GpuConstraints {
    device: Device,
    lincs: Option<OfDistances>,
    settle: Option<OfWater>,
    pbc_type: PbcType,
    dt: f64,
}

fn sent<T: bytemuck::Pod>(device: &Device, label: &str, data: &[T]) -> GmxResult<Buffer<T>> {
    // There are no buffers without anything in them.
    let buffer = device.buffer(label, data.len().max(1))?;
    device.upload(&buffer, data)?;
    Ok(buffer)
}

/// The place of each constraint, so that those that are coupled to each other are in the same
/// workgroup, and the number of places.
fn places(m: &Matrix<'_>) -> GmxResult<(Vec<usize>, usize)> {
    const NOT_YET: usize = usize::MAX;
    let mut place = vec![NOT_YET; m.atoms.len()];
    let mut next = 0;
    let mut together = Vec::new();
    for first in 0..place.len() {
        if place[first] != NOT_YET {
            continue;
        }
        together.clear();
        together.push(first);
        // Any other number, as a mark.
        place[first] = 0;
        let mut done = 0;
        while let Some(&c) = together.get(done) {
            done += 1;
            for &other in &m.coupled[m.ranges[c]..m.ranges[c + 1]] {
                if place[other] == NOT_YET {
                    place[other] = 0;
                    together.push(other);
                }
            }
        }
        if together.len() > GROUP {
            return bad(
                "the number of coupled constraints is higher than supported; constrain bonds \
                 with hydrogen only",
            );
        }
        if next % GROUP + together.len() > GROUP {
            next = next.next_multiple_of(GROUP);
        }
        for (i, &c) in together.iter().enumerate() {
            place[c] = next + i;
        }
        next += together.len();
    }
    Ok((place, next.next_multiple_of(GROUP)))
}

impl OfDistances {
    fn new(
        device: &Device,
        lincs: &Lincs,
        inverse_mass: &[f32],
        native: bool,
    ) -> GmxResult<Option<Self>> {
        let m = lincs.matrix();
        if m.atoms.is_empty() {
            return Ok(None);
        }
        if lincs.num_triangle_constraints() > 0 {
            return bad("constraints in triangles are not supported");
        }
        let (place, count) = places(&m)?;
        let mut constraints = vec![[NONE, NONE, 0, 0]; count];
        let mut ranges = vec![[0; 2]; count];
        let mut coupled = Vec::with_capacity(m.coupled.len());
        for (c, &[i, j]) in m.atoms.iter().enumerate() {
            let at = place[c];
            constraints[at] = [i as u32, j as u32, m.scale[c].to_bits(), m.lengths[c].to_bits()];
            let start = coupled.len() as u32;
            for n in m.ranges[c]..m.ranges[c + 1] {
                coupled.push([(place[m.coupled[n]] % GROUP) as u32, m.factors[n].to_bits()]);
            }
            ranges[at] = [start, coupled.len() as u32];
        }
        let float = if native { "atomic<f32>" } else { "atomic<u32>" };
        let load =
            if native { "atomicLoad(&xprime[i])" } else { "bitcast<f32>(atomicLoad(&xprime[i]))" };
        let functions = format!(
            "{}{}fn load_xprime(i: u32) -> f32 {{ return {load}; }}\n",
            addition("xprime", native),
            addition("velocity", native)
        );
        let source =
            [COMMON, LINCS].concat().replace("FLOAT", float).replace("//FUNCTIONS", &functions);
        let access =
            [&[Access::Read; 3][..], &[Access::Write], &[Access::Read; 2], &[Access::Write; 3]];
        let values = [(15, m.iterations as u32), (23, m.order as u32)];
        Ok(Some(Self {
            part: Part::new(device, &source, &access.concat(), count, &values)?,
            constraints: sent(device, "constraints", &constraints)?,
            ranges: sent(device, "ranges of couplings", &ranges)?,
            matrix: device.buffer("coupling matrix", coupled.len().max(1))?,
            coupled: sent(device, "coupled constraints", &coupled)?,
            inverse_mass: sent(device, "inverse masses", inverse_mass)?,
        }))
    }
}

impl OfWater {
    fn new(device: &Device, settle: &SettleData) -> GmxResult<Option<Self>> {
        let Some(m) = settle.parameters_mass_weighted().filter(|_| settle.num_settles() > 0) else {
            return Ok(None);
        };
        let waters: Vec<_> = settle.waters().map(|w| w.map(|a| a as u32)).collect();
        let numbers = [m.m_o, m.m_h, m.wh, m.ra, m.rb, m.rc, m.irc2];
        let values: Vec<_> =
            numbers.iter().enumerate().map(|(i, v)| (16 + i, v.to_bits())).collect();
        let access = [&[Access::Read; 2][..], &[Access::Write; 3]].concat();
        let source = [COMMON, SETTLE].concat();
        Ok(Some(Self {
            part: Part::new(device, &source, &access, waters.len(), &values)?,
            waters: sent(device, "waters", &waters)?,
        }))
    }
}

impl GpuConstraints {
    /// Sends the constraints of `of`, whose atoms are set, to a card.
    ///
    /// # Errors
    /// * `InvalidInput` for SHAKE, flexible constraints, constraints in triangles, and more
    ///   than [`GROUP`] constraints that are coupled to each other.
    /// * `Internal` when the card or its driver fails, or has too little memory.
    pub fn new(device: &Device, of: &Constraints) -> GmxResult<Self> {
        Self::with_additions(device, of, device.adds_floats())
    }

    /// As [`Self::new`], for tests of the way in which cards without `atomic<f32>` add.
    ///
    /// # Errors
    /// See [`Self::new`].
    pub fn with_additions(device: &Device, of: &Constraints, native: bool) -> GmxResult<Self> {
        let (lincs, settle) = of.for_card()?;
        let (dt, pbc_type) = of.step_and_pbc();
        let lincs = match lincs {
            Some(lincs) => OfDistances::new(device, lincs, of.inverse_masses(), native)?,
            None => None,
        };
        let settle = match settle {
            Some(settle) => OfWater::new(device, settle)?,
            None => None,
        };
        Ok(Self { device: device.clone(), lincs, settle, pbc_type, dt })
    }

    /// Corrects positions `xprime` that an update from `x` led to, and the velocities `v` with
    /// the displacement, as a part of `stream`. The box `b` holds for all of a stream.
    ///
    /// # Errors
    /// `Internal` when the card fails.
    pub fn run(
        &mut self,
        stream: &mut Stream<'_>,
        b: &Matrix3,
        x: &Buffer<[f32; 3]>,
        xprime: &Buffer<[f32; 3]>,
        v: &Buffer<[f32; 3]>,
        virial: bool,
    ) -> GmxResult<()> {
        let cell = cell(self.pbc_type, b, (1.0 / self.dt) as f32)?;
        if let Some(l) = &mut self.lincs {
            l.part.set(&self.device, &cell)?;
            let args = [
                l.constraints.arg(),
                l.ranges.arg(),
                l.coupled.arg(),
                l.matrix.arg(),
                l.inverse_mass.arg(),
                x.arg(),
                xprime.arg(),
                v.arg(),
                l.part.virial.arg(),
            ];
            l.part.run(stream, &args, virial)?;
        }
        if let Some(s) = &mut self.settle {
            s.part.set(&self.device, &cell)?;
            let args = [s.waters.arg(), x.arg(), xprime.arg(), v.arg(), s.part.virial.arg()];
            s.part.run(stream, &args, virial)?;
        }
        Ok(())
    }

    /// Asks for the virial that [`Self::run`] computed in the same stream.
    ///
    /// # Errors
    /// `Internal` when the card fails.
    pub fn read_virial(&self, stream: &mut Stream<'_>) -> GmxResult<ConstraintVirial> {
        let parts = [self.lincs.as_ref().map(|l| &l.part), self.settle.as_ref().map(|s| &s.part)];
        let parts = parts.into_iter().flatten().map(|p| stream.read(&p.virial));
        Ok(ConstraintVirial { parts: parts.collect::<GmxResult<_>>()?, dt: self.dt })
    }
}

/// The virial of constraints on its way from a card.
#[derive(Debug)]
pub struct ConstraintVirial {
    parts: Vec<Readback<[f32; 6]>>,
    dt: f64,
}

impl ConstraintVirial {
    /// Waits for it. `event` is the end of the stream.
    ///
    /// # Errors
    /// `InvalidInput` for the event of another stream; `Internal` when the card fails.
    pub fn wait(self, event: &Event) -> GmxResult<Matrix3> {
        let mut sum = [0.0_f64; 6];
        for part in self.parts {
            for v in part.wait(event)? {
                sum.iter_mut().zip(v).for_each(|(sum, v)| *sum += f64::from(v));
            }
        }
        let scale = 0.5 / (self.dt * self.dt);
        let [xx, xy, xz, yy, yz, zz] = sum.map(|v| (v * scale) as f32);
        Ok([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    }
}

/// The first words of `Parameters`: the box (`setPbcAiuc`) and one over the time step.
fn cell(pbc_type: PbcType, b: &Matrix3, inverse_dt: f32) -> GmxResult<[u32; 15]> {
    let dimensions = usize::try_from(num_pbc_dimensions(pbc_type)?).unwrap_or(0);
    let repeats = |d: usize| d < dimensions;
    let of = |d: usize| if repeats(d) { b[d] } else { [0.0; 3] };
    let inverse: RVec = std::array::from_fn(|d| if repeats(d) { 1.0 / b[d][d] } else { 0.0 });
    let ([xx, _, _], [yx, yy, _], [zx, zy, zz]) = (of(0), of(1), of(2));
    let [x, y, z] = inverse;
    let all = [x, y, z, inverse_dt, xx, 0.0, 0.0, 0.0, yx, yy, 0.0, 0.0, zx, zy, zz];
    Ok(all.map(f32::to_bits))
}
