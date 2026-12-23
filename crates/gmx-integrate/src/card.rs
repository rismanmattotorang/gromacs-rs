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
// Ported from: src/gromacs/mdlib/update_constrain_gpu_impl.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/leapfrog_gpu.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/gpuforcereduction_impl.cpp @ ee69e670
// Ported from: src/gromacs/taskassignment/decidegpuusage.cpp @ ee69e670

//! The step from forces to new positions on a graphics card, where positions and velocities
//! stay.
//!
//! A [`CardUpdate`] knows whether the card or the processor has the newer positions and
//! velocities, and copies them only when the other needs them: for a pair search, for output,
//! for the kinetic energy, for scaling with the pressure, and for forces that the processor
//! computes.
//!
//! Tolerance class **T1** for a step against [`crate::leapfrog`] with
//! [`gmx_constraints::Constraints`]; whole runs as those with forces on a card.
//!
//! # Differences from upstream
//!
//! * One source in WGSL instead of one for each of CUDA, HIP and SYCL (ADR 0012).
//! * Parrinello-Rahman coupling works with all boxes. Theirs ignores the elements off the
//!   diagonal but for an assertion in debug builds.
//! * Stochastic dynamics on a card is not there yet. Virtual sites are not either; upstream
//!   has them as an experiment that an environment variable turns on.
//! * Positions and velocities are scaled with the pressure by the processor.

use gmx_accel::{Access, Buffer, Device, Kernel};
use gmx_constraints::gpu::{self, GpuConstraints};
use gmx_constraints::{Constraints, count_flexible_constraints};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::tpr::InputRec;
use gmx_topology::ifunc::{ALL_INTERACTION_FUNCTIONS, category};
use gmx_topology::{IParams, InteractionFunction as F, Mtop, ParticleType};

use crate::energy::integrator;
use crate::forces::unsupported;
use crate::leapfrog::{PressureCoupling, TemperatureCoupling};

const LEAPFROG: &str = include_str!("card/leapfrog.wgsl");
const REDUCTION: &str = include_str!("card/reduction.wgsl");

/// Invocations of a workgroup.
const GROUP: usize = 64;

/// Who has the newest values.
#[derive(Debug, Clone, Copy, Default)]
struct There {
    processor: bool,
    card: bool,
}

const PROCESSOR: There = There { processor: true, card: false };
const CARD: There = There { processor: false, card: true };

/// Forces that are on the card.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ForcesThere<'a> {
    /// In the order of the clusters.
    pub(crate) pairs: &'a Buffer<RVec>,
    pub(crate) places: &'a Buffer<u32>,
    pub(crate) mesh: Option<&'a Buffer<RVec>>,
}

/// What a leap-frog step needs besides forces.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CardStep<'a> {
    pub(crate) dt: f32,
    pub(crate) b: &'a Matrix3,
    /// The factor for the velocities of each group, if they are scaled.
    pub(crate) lambda: Option<&'a [f32]>,
    /// The matrix of Parrinello-Rahman coupling times its time step.
    pub(crate) parrinello_rahman: Matrix3,
    pub(crate) virial: bool,
}

/// Positions and velocities on a card.
#[derive(Debug)]
pub(crate) struct CardUpdate {
    device: Device,
    leapfrog: Kernel,
    reduction: Kernel,
    constraints: Option<GpuConstraints>,
    parameters: Buffer<f32>,
    size: Buffer<u32>,
    atoms: Buffer<[u32; 2]>,
    lambdas: Buffer<f32>,
    num_groups: usize,
    x: Buffer<RVec>,
    old: Buffer<RVec>,
    v: Buffer<RVec>,
    f: Buffer<RVec>,
    of_processor: Buffer<RVec>,
    x_is: There,
    v_is: There,
    groups: [u32; 3],
}

/// Refuses what cannot be done on a card (`decideWhetherToUseGpuForUpdate`), with all reasons.
pub(crate) fn check(
    ir: &InputRec,
    mtop: &Mtop,
    forces_on_card: bool,
    constraint_pulling: bool,
) -> GmxResult<()> {
    let count = |f| mtop.ftype_count(f);
    let distances = count(F::Constraints) + count(F::ConstraintsNoCoupling);
    // Not here: a finite permittivity at the surface, which no run has yet.
    let of_flag = |flag| -> i64 {
        ALL_INTERACTION_FUNCTIONS.iter().filter(|f| f.is(flag)).map(|&f| count(f)).sum()
    };
    let (sites, constrained) = (of_flag(category::VIRTUAL_SITE), of_flag(category::CONSTRAINT) > 0);
    let simple_sites = [F::VirtualSite1, F::VirtualSite2, F::VirtualSite3].map(count);
    let sd = ir.e_i == integrator::SD;
    let supported_coupling = [
        PressureCoupling::No,
        PressureCoupling::ParrinelloRahman,
        PressureCoupling::Berendsen,
        PressureCoupling::CRescale,
    ];
    let perturbed_constraints = mtop
        .ffparams
        .iparams
        .iter()
        .any(|p| matches!(p, IParams::Constraint { d_a, d_b } if d_a != d_b));
    let atoms = || mtop.moltype.iter().flat_map(|m| &m.atoms.atom);
    let lincs = constrained && distances > 0 && ir.e_constr_alg == 0;
    let couplings = if lincs { Some(gpu::coupled_constraints(mtop)?) } else { None };
    let reasons = [
        (ir.use_mts, "Multiple time stepping is not supported."),
        (ir.e_constr_alg == 1 && count(F::Constraints) > 0, "SHAKE constraints are not supported."),
        (
            !forces_on_card,
            "Either PME or short-ranged non-bonded interaction tasks must run on the GPU.",
        ),
        (ir.e_i != integrator::MD && !sd, "Only the md and sd integrators are supported."),
        (
            ir.etc == TemperatureCoupling::NoseHoover as i32,
            "Nose-Hoover temperature coupling is not supported.",
        ),
        (
            !supported_coupling.iter().any(|&c| c as i32 == ir.epc),
            "Only Parrinello-Rahman, Berendsen, and C-rescale pressure coupling are supported.",
        ),
        (
            sd && ir.epc == PressureCoupling::ParrinelloRahman as i32,
            "The SD integrator cannot be used with Parrinello-Rahman pressure coupling. \
             C-rescale pressure coupling is recommended.",
        ),
        (
            sd && ir.opts.annealing.iter().any(|&a| a != 0),
            "The SD integrator cannot be used with simulated annealing",
        ),
        (ir.cos_accel != 0.0 || ir.use_constant_acceleration, "Acceleration is not supported."),
        (ir.deform != [[0.0; 3]; 3], "Box deformation is not supported."),
        (
            sites > 0,
            "Virtual sites with GPU update are considered an experimental feature and disabled \
             by default",
        ),
        (
            sites != simple_sites.iter().sum::<i64>(),
            "Virtual sites other than VS1, VS2 and VS3 are not supported.",
        ),
        (constraint_pulling, "Constraints pulling is not supported."),
        (count(F::OrientationRestraints) > 0, "Orientation restraints are not supported."),
        (
            ir.efep != 0 && (atoms().any(|a| a.m != a.m_b) || perturbed_constraints),
            "Free energy perturbation for mass and constraints are not supported.",
        ),
        (atoms().any(|a| a.ptype == ParticleType::Shell), "Shells are not supported."),
        (count_flexible_constraints(mtop)? > 0, "Flexible constraints are not supported."),
        (ir.e_swap_coords != 0, "Swapping the coordinates is not supported."),
        (count(F::ConstraintsNoCoupling) > 0, "Non-connecting constraints are not supported"),
        (
            couplings.is_some_and(|c| c.most > gpu::GROUP),
            "The number of coupled constraints is higher than supported in the GPU LINCS code.",
        ),
        (ir.opts.n_freeze.as_flattened().iter().any(|&f| f != 0), "Frozen atoms not supported."),
        (
            couplings.is_some_and(|c| c.triangles),
            "Triangle constraints with LINCS on the GPU are pending validation and disabled by \
             default",
        ),
    ];
    let reasons: Vec<_> = reasons.iter().filter(|r| r.0).map(|r| format!("\n  {}", r.1)).collect();
    if !reasons.is_empty() {
        return Err(GmxError::InconsistentInput(format!(
            "Update task can not run on the GPU, because the following condition(s) were not \
             satisfied:{}",
            reasons.concat()
        )));
    }
    if sd {
        return Err(unsupported("stochastic dynamics on a graphics card"));
    }
    Ok(())
}

impl CardUpdate {
    /// For atoms with these inverse masses and groups of temperature coupling.
    pub(crate) fn new(
        device: &Device,
        inverse_mass: &[f32],
        temperature_group: &[u16],
        num_groups: usize,
        constraints: Option<&Constraints>,
    ) -> GmxResult<Self> {
        let n = inverse_mass.len();
        let most = device.most_groups() as usize;
        let groups = n.div_ceil(GROUP);
        if groups.div_ceil(most) > most {
            return Err(GmxError::InvalidInput("too many atoms for the card".to_owned()));
        }
        let atoms: Vec<[u32; 2]> = inverse_mass
            .iter()
            .enumerate()
            .map(|(a, m)| [m.to_bits(), temperature_group.get(a).map_or(0, |&g| u32::from(g))])
            .collect();
        let place = |label: &str| device.buffer(label, n);
        let (constants, read, write) = (Access::Constants, Access::Read, Access::Write);
        let new = Self {
            leapfrog: device.kernel(
                LEAPFROG,
                "leapfrog",
                &[constants, read, read, read, write, write, write],
                &[],
            )?,
            reduction: device.kernel(
                REDUCTION,
                "add_forces",
                &[constants, read, read, read, read, write],
                &[],
            )?,
            constraints: constraints.map(|c| GpuConstraints::new(device, c)).transpose()?,
            parameters: device.constants("leap-frog", &[0.0; 16])?,
            size: device.constants("atoms", &[0; 4])?,
            atoms: device.buffer("inverse masses", n)?,
            lambdas: device.buffer("scaling of velocities", num_groups.max(1))?,
            num_groups: num_groups.max(1),
            x: place("positions")?,
            old: place("old positions")?,
            v: place("velocities")?,
            f: place("forces")?,
            of_processor: place("forces of the processor")?,
            x_is: PROCESSOR,
            v_is: PROCESSOR,
            groups: [groups.min(most) as u32, groups.div_ceil(most) as u32, 1],
            device: device.clone(),
        };
        device.upload(&new.atoms, &atoms)?;
        Ok(new)
    }

    /// The positions, if the card has the newest.
    pub(crate) fn positions(&self) -> Option<&Buffer<RVec>> {
        self.x_is.card.then_some(&self.x)
    }

    /// Copies the positions and the velocities that are asked for, if they are newer than those
    /// of the processor.
    pub(crate) fn fetch(
        &mut self,
        x: Option<&mut Vec<RVec>>,
        v: Option<&mut Vec<RVec>>,
    ) -> GmxResult<()> {
        let x = x.filter(|_| !self.x_is.processor);
        let v = v.filter(|_| !self.v_is.processor);
        if x.is_none() && v.is_none() {
            return Ok(());
        }
        let mut stream = self.device.stream();
        let new_x = x.is_some().then(|| stream.read(&self.x)).transpose()?;
        let new_v = v.is_some().then(|| stream.read(&self.v)).transpose()?;
        let event = stream.submit()?;
        if let (Some(x), Some(new)) = (x, new_x) {
            *x = new.wait(&event)?;
            self.x_is.processor = true;
        }
        if let (Some(v), Some(new)) = (v, new_v) {
            *v = new.wait(&event)?;
            self.v_is.processor = true;
        }
        Ok(())
    }

    /// The processor has changed them. It must have fetched them before.
    pub(crate) fn changed(&mut self, x: bool, v: bool) {
        if x {
            self.x_is = PROCESSOR;
        }
        if v {
            self.v_is = PROCESSOR;
        }
    }

    /// Takes all forces from the processor.
    pub(crate) fn set_forces(&self, f: &[RVec]) -> GmxResult<()> {
        self.device.upload(&self.f, f)
    }

    /// Adds forces that are on the card, and those of the processor if there are any.
    pub(crate) fn add_forces(&self, there: ForcesThere<'_>, more: &[RVec]) -> GmxResult<()> {
        let flags = [u32::from(!more.is_empty()), u32::from(there.mesh.is_some())];
        let most = self.device.most_groups();
        self.device.upload(&self.size, &[self.x.len() as u32, most, flags[0], flags[1]])?;
        self.device.upload(&self.of_processor, more)?;
        let mut stream = self.device.stream();
        let args = [
            self.size.arg(),
            there.places.arg(),
            there.pairs.arg(),
            self.of_processor.arg(),
            there.mesh.unwrap_or(&self.of_processor).arg(),
            self.f.arg(),
        ];
        stream.run(&self.reduction, &args, self.groups)?;
        stream.submit().map(drop)
    }

    /// Does a step with the forces that are there, from the newest positions and velocities.
    /// Returns the virial of the constraints if it is wanted.
    pub(crate) fn step(
        &mut self,
        step: &CardStep<'_>,
        x: &mut [RVec],
        v: &mut [RVec],
    ) -> GmxResult<Matrix3> {
        if !self.x_is.card {
            self.device.upload(&self.x, x)?;
        }
        if !self.v_is.card {
            self.device.upload(&self.v, v)?;
        }
        let ones;
        let lambda = match step.lambda {
            Some(lambda) if lambda.len() == self.num_groups => lambda,
            Some(_) => return Err(GmxError::InvalidInput("leap-frog: groups".to_owned())),
            None => {
                ones = vec![1.0; self.num_groups];
                &ones
            }
        };
        self.device.upload(&self.lambdas, lambda)?;
        let [a, b, c] = step.parrinello_rahman;
        let bits = |n: u32| f32::from_bits(n);
        let (n, most) = (self.x.len() as u32, self.device.most_groups());
        #[rustfmt::skip]
        let values = [
            a[0], a[1], a[2], step.dt,
            b[0], b[1], b[2], 0.0,
            c[0], c[1], c[2], 0.0,
            bits(n), bits(most), 0.0, 0.0,
        ];
        self.device.upload(&self.parameters, &values)?;

        let mut stream = self.device.stream();
        let args = [
            self.parameters.arg(),
            self.atoms.arg(),
            self.lambdas.arg(),
            self.f.arg(),
            self.x.arg(),
            self.old.arg(),
            self.v.arg(),
        ];
        stream.run(&self.leapfrog, &args, self.groups)?;
        let mut virial = None;
        if let Some(c) = &mut self.constraints {
            c.run(&mut stream, step.b, &self.old, &self.x, &self.v, step.virial)?;
            if step.virial {
                virial = Some(c.read_virial(&mut stream)?);
            }
        }
        let event = stream.submit()?;
        (self.x_is, self.v_is) = (CARD, CARD);
        if cfg!(debug_assertions) {
            // Nobody may use the old ones.
            x.fill([f32::NAN; 3]);
            v.fill([f32::NAN; 3]);
        }
        virial.map_or(Ok([[0.0; 3]; 3]), |v| v.wait(&event))
    }
}
