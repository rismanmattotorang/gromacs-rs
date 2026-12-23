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
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/mdlib/constr.cpp, src/gromacs/mdlib/splitter.cpp,
//   src/gromacs/mdlib/shake.cpp (make_shake_sblock_serial) @ ee69e670

//! All constraints of a system together (`Constraints` in `constr.cpp`): LINCS or SHAKE for
//! distances and SETTLE for water, with the virial, dH/dλ and the correction of velocities
//! that a step needs.
//!
//! The order is that of upstream: distance constraints, then SETTLE, then the velocities of
//! frozen dimensions are set to zero. One thread, no domain decomposition.
//!
//! Not ported: essential dynamics and the PDB files of a step that failed. What upstream prints as a warning is returned.

use std::cmp::{max, min};
use std::sync::Arc;

use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_parallel::Team;
use gmx_topology::{InteractionFunction as F, LocalTopology, Mtop};

use crate::lincs::{Lincs, LincsOptions, LincsReport, LincsVariable, count_flexible_constraints};
use crate::settle::{SettleData, csettle, settle_proj};
use crate::shake::{ShakeData, ShakeOptions, ShakeVariable, constrain_shake};

/// The algorithm for distances other than those of rigid water (`ConstraintAlgorithm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintAlgorithm {
    /// LINCS.
    Lincs,
    /// SHAKE, with RATTLE for velocities.
    Shake,
}

/// Run parameters of the constraints.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct ConstraintSettings {
    /// The algorithm.
    pub algorithm: ConstraintAlgorithm,
    /// The integrator is one of dynamics (`EI_DYNAMICS`).
    pub dynamics: bool,
    /// The integrator is velocity Verlet (`EI_VV`).
    pub velocity_verlet: bool,
    /// The velocities are part of the state: leap-frog, `sd` and velocity Verlet
    /// (`EI_STATE_VELOCITY`).
    pub state_velocity: bool,
    /// Velocity Verlet that averages the kinetic energy (`md-vv-avek`).
    pub average_kinetic: bool,
    /// Pressure is coupled with MTTK, which excludes constraints.
    pub mttk: bool,
    /// Time step (ps).
    pub delta_t: f64,
    /// Periodicity; [`PbcType::No`] for none.
    pub pbc_type: PbcType,
    /// Iterations of LINCS (`lincs-iter`).
    pub lincs_iter: usize,
    /// Order of the expansion of LINCS (`lincs-order`).
    pub lincs_order: usize,
    /// Angle above which LINCS warns (degrees).
    pub lincs_warn_angle: f32,
    /// Relative tolerance of SHAKE.
    pub shake_tol: f32,
    /// SHAKE with successive over-relaxation.
    pub shake_sor: bool,
    /// Step size for flexible constraints; zero makes them rigid (`fcstep`).
    pub flexible_step_size: f32,
    /// Free-energy perturbation is on.
    pub fep: bool,
    /// Change of λ in each step.
    pub delta_lambda: f64,
    /// Frozen dimensions of each freeze group.
    pub freeze: Vec<[bool; 3]>,
    /// Number of warnings after which a run stops; 999 upstream.
    pub max_warn: i32,
    /// There are other constraints ([`OtherConstraints`]), also in a system without any here.
    pub with_others: bool,
}

/// Constraints on positions that are applied after those of the topology, in the same calls:
/// those of pulling.
pub trait OtherConstraints: std::fmt::Debug {
    /// Moves the atoms from `xprime`, where they are after an update from `x`, and changes
    /// the velocities `v` to match. The step is `delta_step` after the present one. Adds to
    /// `virial`.
    ///
    /// # Errors
    /// They cannot be met.
    fn apply(
        &mut self,
        delta_step: i32,
        b: &Matrix3,
        x: &[RVec],
        xprime: &mut [RVec],
        v: Option<&mut [RVec]>,
        virial: Option<&mut Matrix3>,
    ) -> GmxResult<()>;
}

/// What `Constraints::apply` corrects (`ConstraintVariable`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintVariable {
    /// Positions, mass-weighted.
    Positions,
    /// Velocities, mass-weighted.
    Velocities,
    /// Another derivative of positions, mass-weighted.
    Derivative,
    /// As [`Self::Derivative`], with only the components along flexible constraints.
    DerivativeFlexibleOnly,
    /// Forces, with all masses one.
    Force,
    /// Forces of an energy minimization, where they are displacements: with the masses that
    /// the atoms have there, one or none for what is frozen (`ForceDispl`).
    ForceDisplacement,
}

/// When and how the constraints of a call act.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstraintStep {
    /// The deviation of the lengths is calculated ([`Constraints::rmsd`]).
    pub compute_rmsd: bool,
    /// The step whose lengths are used, relative to that of `lambda`: 1 in an update.
    pub delta_step: i32,
    /// The part of the time step that the displacement took: 0.5 for the second half of the
    /// update of stochastic dynamics, otherwise 1.
    pub step_scaling: f32,
    /// λ of bonded interactions.
    pub lambda: f32,
}

/// What happened in one call of [`Constraints`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConstraintReport {
    /// The constraints are fulfilled.
    pub ok: bool,
    /// The report of LINCS, if it constrained positions.
    pub lincs: Option<LincsReport>,
    /// SHAKE did not converge.
    pub shake_failed: bool,
    /// A water molecule could not be settled.
    pub settle_failed: bool,
}

#[derive(Debug, Clone)]
enum Distances {
    None,
    Lincs(Box<Lincs>),
    /// With the constraints in the order of the blocks.
    Shake(ShakeData, Vec<i32>),
}

/// The constraints of a system (`Constraints`).
#[derive(Debug, Clone)]
pub struct Constraints {
    settings: ConstraintSettings,
    num_flexible: usize,
    num_constraints: i64,
    distances: Distances,
    settles: Option<SettleData>,
    settle_atoms: Vec<i32>,
    inverse_masses: Vec<f32>,
    freeze_group: Vec<u16>,
    settle_warnings: i32,
}

fn bad(m: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(m.into())
}

/// Sorts the constraints `type, i, j` into blocks that SHAKE can treat one after the other
/// (`make_shake_sblock_serial`, `gen_sblocks`), and returns the boundaries of the blocks.
///
/// A block is a range of atoms: groups of connected atoms whose ranges overlap are one
/// block. Upstream aborts when it merges the last two groups (F-76).
fn sort_shake_blocks(iatoms: &mut Vec<i32>, natoms: usize) -> GmxResult<Vec<usize>> {
    let mut constraints: Vec<[i32; 3]> = iatoms.as_chunks().0.to_vec();
    let atom = |i: i32| {
        usize::try_from(i)
            .ok()
            .filter(|&i| i < natoms)
            .ok_or_else(|| bad("constraint atom index out of range"))
    };
    // Atoms that a constraint spans belong to the same block, whether connected or not. So
    // the blocks are the unions of overlapping ranges.
    let mut reach: Vec<usize> = (0..natoms).collect();
    for c in &constraints {
        let (i, j) = (atom(c[1])?, atom(c[2])?);
        reach[min(i, j)] = max(reach[min(i, j)], max(i, j));
    }
    let mut block = vec![0; natoms];
    let (mut current, mut end) = (0, 0);
    for (i, &reach) in reach.iter().enumerate() {
        if i > end {
            current += 1;
        }
        end = max(end, reach);
        block[i] = current;
    }
    constraints.sort_by_key(|c| (block[c[1] as usize], min(c[1], c[2]), max(c[1], c[2])));
    let block_of = |c: &[i32; 3]| block[c[1] as usize];
    let mut boundaries = Vec::new();
    for (k, c) in constraints.iter().enumerate() {
        if k == 0 || block_of(c) != block_of(&constraints[k - 1]) {
            boundaries.push(k);
        }
    }
    boundaries.push(constraints.len());
    *iatoms = constraints.into_flattened();
    Ok(boundaries)
}

impl Constraints {
    /// Uses these threads from now on, for SETTLE and LINCS. Their number does not change results.
    pub fn set_team(&mut self, team: &Arc<Team>) {
        if let Some(settles) = &mut self.settles {
            settles.set_team(team);
        }
        if let Distances::Lincs(lincs) = &mut self.distances {
            lincs.set_team(team);
        }
    }

    /// The constraints of `mtop`, or `None` if it has none (`makeConstraints`).
    /// [`Self::set_atoms`] must follow.
    ///
    /// # Errors
    /// For combinations that upstream refuses as well: MTTK, SHAKE with flexible
    /// constraints, SETTLE with perturbed masses or different kinds of water.
    pub fn new(mtop: &Mtop, settings: ConstraintSettings) -> GmxResult<Option<Self>> {
        let num_distances =
            mtop.ftype_count(F::Constraints) + mtop.ftype_count(F::ConstraintsNoCoupling);
        let num_settles = mtop.ftype_count(F::Settle);
        if num_distances + num_settles == 0 && !settings.with_others {
            return Ok(None);
        }
        if settings.mttk && num_distances + num_settles > 0 {
            return Err(bad("Constraints are not implemented with MTTK pressure control."));
        }
        let mut num_flexible = 0;
        let mut distances = Distances::None;
        if num_distances > 0 {
            if settings.flexible_step_size != 0.0 {
                num_flexible = count_flexible_constraints(mtop)?;
            }
            distances = match settings.algorithm {
                ConstraintAlgorithm::Lincs => Distances::Lincs(Box::new(Lincs::from_mtop(
                    mtop,
                    settings.lincs_iter,
                    settings.lincs_order,
                    settings.dynamics,
                    num_flexible,
                )?)),
                ConstraintAlgorithm::Shake if num_flexible > 0 => {
                    return Err(bad(
                        "flexible constraints cannot be used with SHAKE, select LINCS",
                    ));
                }
                ConstraintAlgorithm::Shake => Distances::Shake(ShakeData::default(), Vec::new()),
            };
        }
        let settles = if num_settles > 0 {
            let perturbed = mtop.moltype.iter().any(|molt| {
                molt.ilist[F::Settle].iatoms.chunks_exact(4).flat_map(|e| &e[1..]).any(|&i| {
                    let atom = usize::try_from(i).ok().and_then(|i| molt.atoms.atom.get(i));
                    atom.is_some_and(|a| a.m != a.m_b)
                })
            });
            if perturbed {
                return Err(bad("SETTLE is not implemented for atoms whose mass is perturbed"));
            }
            Some(SettleData::from_mtop(mtop)?)
        } else {
            None
        };
        Ok(Some(Self {
            settings,
            num_flexible,
            num_constraints: num_distances,
            distances,
            settles,
            settle_atoms: Vec::new(),
            inverse_masses: Vec::new(),
            freeze_group: Vec::new(),
            settle_warnings: 0,
        }))
    }

    /// Number of flexible constraints (`numFlexibleConstraints`).
    #[must_use]
    pub fn num_flexible(&self) -> usize {
        self.num_flexible
    }

    /// Number of all distance constraints, without rigid water (`numConstraintsTotal`).
    #[must_use]
    pub fn num_constraints(&self) -> i64 {
        self.num_constraints
    }

    /// LINCS and SETTLE, for a graphics card. An error for what it cannot do.
    pub(crate) fn for_card(&self) -> GmxResult<(Option<&Lincs>, Option<&SettleData>)> {
        let lincs = match &self.distances {
            Distances::None => None,
            Distances::Lincs(lincs) => Some(&**lincs),
            Distances::Shake(..) => return Err(bad("SHAKE constraints are not supported")),
        };
        if self.num_flexible > 0 {
            return Err(bad("flexible constraints are not supported"));
        }
        Ok((lincs, self.settles.as_ref()))
    }

    /// The time step and the periodicity.
    pub(crate) fn step_and_pbc(&self) -> (f64, PbcType) {
        (self.settings.delta_t, self.settings.pbc_type)
    }

    /// The inverse masses of the atoms.
    pub(crate) fn inverse_masses(&self) -> &[f32] {
        &self.inverse_masses
    }

    /// Root mean square deviation of the lengths in LINCS after the last call that computed
    /// it; zero for other algorithms.
    #[must_use]
    pub fn rmsd(&self) -> f32 {
        match &self.distances {
            Distances::Lincs(lincs) => lincs.rmsd(),
            _ => 0.0,
        }
    }

    /// Sets the interactions and the masses of the atoms at `lambda` (`setConstraints`).
    /// `freeze_group` has the group of each atom, or is empty.
    ///
    /// # Errors
    /// If lists and arrays do not fit together.
    pub fn set_atoms(
        &mut self,
        mtop: &Mtop,
        top: &LocalTopology,
        masses: &[f32],
        inverse_masses: &[f32],
        lambda: f32,
        freeze_group: &[u16],
    ) -> GmxResult<()> {
        let n = inverse_masses.len();
        if masses.len() != n || !(freeze_group.is_empty() || freeze_group.len() == n) {
            return Err(bad("masses and freeze groups of different numbers of atoms"));
        }
        if freeze_group.iter().any(|&g| usize::from(g) >= self.settings.freeze.len()) {
            return Err(bad("freeze group without dimensions"));
        }
        let iatoms = &top.il[F::Constraints].iatoms;
        match &mut self.distances {
            Distances::None => {}
            Distances::Lincs(lincs) => {
                let (iparams, dynamics) = (&mtop.ffparams.iparams, self.settings.dynamics);
                lincs.set_constraints(iatoms, iparams, inverse_masses, lambda, dynamics)?;
            }
            Distances::Shake(shake, sorted) => {
                sorted.clone_from(iatoms);
                shake.sblock = sort_shake_blocks(sorted, n)?;
                shake.scaled_lagrange_multiplier.resize(sorted.len() / 3, 0.0);
            }
        }
        if let Some(settles) = &mut self.settles {
            self.settle_atoms.clone_from(&top.il[F::Settle].iatoms);
            settles.set_constraints(&self.settle_atoms, n, masses, inverse_masses)?;
        }
        self.inverse_masses = inverse_masses.to_vec();
        self.freeze_group = freeze_group.to_vec();
        Ok(())
    }

    /// Changes the masses, when they depend on λ. Atoms of SETTLE have no perturbed masses.
    ///
    /// # Errors
    /// `InvalidInput` for another number of atoms than in [`Self::set_atoms`].
    pub fn set_inverse_masses(&mut self, inverse_masses: &[f32]) -> GmxResult<()> {
        if inverse_masses.len() != self.inverse_masses.len() {
            return Err(bad("masses of another number of atoms"));
        }
        self.inverse_masses.copy_from_slice(inverse_masses);
        Ok(())
    }

    /// Corrects positions `xprime` that an update from `x` led to, and the velocities `v`
    /// with the displacement (`apply` for positions).
    ///
    /// `virial` is set to that of the constraints; dH/dλ is added to `dhdl`.
    ///
    /// # Errors
    /// For arrays that are too short, and when there are more warnings than a run may have.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_to_positions(
        &mut self,
        mtop: &Mtop,
        step: ConstraintStep,
        b: &Matrix3,
        x: &[RVec],
        xprime: &mut [RVec],
        v: Option<&mut [RVec]>,
        dhdl: Option<&mut f32>,
        virial: Option<&mut Matrix3>,
        others: Option<&mut (dyn OtherConstraints + '_)>,
    ) -> GmxResult<ConstraintReport> {
        let max_warn = self.settings.max_warn;
        self.positions(mtop, step, b, x, xprime, v, dhdl, virial, others, max_warn)
    }

    /// [`Self::apply_to_positions`] with a limit of its own on the warnings of LINCS.
    #[allow(clippy::too_many_arguments)]
    fn positions(
        &mut self,
        mtop: &Mtop,
        step: ConstraintStep,
        b: &Matrix3,
        x: &[RVec],
        xprime: &mut [RVec],
        mut v: Option<&mut [RVec]>,
        dhdl: Option<&mut f32>,
        mut virial: Option<&mut Matrix3>,
        others: Option<&mut (dyn OtherConstraints + '_)>,
        max_lincs_warn: i32,
    ) -> GmxResult<ConstraintReport> {
        let v_len = v.as_ref().map_or(usize::MAX, |v| v.len());
        self.check(&[x.len(), xprime.len(), v_len])?;
        if virial.is_some() && step.step_scaling != 1.0 {
            return Err(bad("the virial of the constraints is that of a whole step"));
        }
        let mut report = ConstraintReport { ok: true, ..ConstraintReport::default() };
        let (lambda, invdt) = self.lambda_and_inverse_step(step);
        if let Some(virial) = virial.as_deref_mut() {
            *virial = [[0.0; 3]; 3];
        }
        let pbc = Pbc::new_dd(self.settings.pbc_type, None, false, b)?;
        let pbc = pbc.as_ref();
        match &mut self.distances {
            Distances::None => {}
            Distances::Lincs(lincs) => {
                let lincs_report = lincs.constrain_positions(
                    &LincsOptions {
                        fep: self.settings.fep,
                        delta_t: self.settings.delta_t,
                        warn_angle: self.settings.lincs_warn_angle,
                        max_warn: max_lincs_warn,
                    },
                    &self.inverse_masses,
                    x,
                    xprime,
                    pbc,
                    lambda,
                    dhdl,
                    invdt,
                    v.as_deref_mut(),
                    virial.as_deref_mut(),
                    step.compute_rmsd,
                )?;
                report.ok = lincs_report.ok;
                report.lincs = Some(lincs_report);
            }
            Distances::Shake(shake, iatoms) => {
                let ok = constrain_shake(
                    shake,
                    &self.inverse_masses,
                    iatoms,
                    &mtop.ffparams.iparams,
                    &shake_options(&self.settings),
                    x,
                    xprime,
                    pbc,
                    lambda,
                    dhdl.unwrap_or(&mut 0.0),
                    invdt,
                    v.as_deref_mut(),
                    virial.as_deref_mut(),
                    ShakeVariable::Positions,
                )?;
                report.ok = ok;
                report.shake_failed = !ok;
            }
        }
        if let Some(settles) = &self.settles {
            let (v, virial) = (v.as_deref_mut(), virial.as_deref_mut());
            if csettle(settles, pbc, x, xprime, invdt, v, virial)? {
                self.settle_warnings += 1;
                if self.settle_warnings > self.settings.max_warn {
                    return Err(GmxError::InconsistentInput(format!(
                        "Too many SETTLE warnings ({})",
                        self.settle_warnings
                    )));
                }
                report.settle_failed = true;
                report.ok = false;
            }
        }
        if let Some(virial) = virial.as_deref_mut() {
            let dt = self.settings.delta_t;
            self.scale_virial((0.5 / (dt * dt)) as f32, virial);
        }
        if let Some(others) = others {
            others.apply(step.delta_step, b, x, xprime, v.as_deref_mut(), virial)?;
        }
        if let Some(v) = v {
            self.stop_frozen(v);
        }
        Ok(report)
    }

    /// Removes the components of `derivative` along the constraints of `x` (`apply` for
    /// the other variables, with `min_proj` the same array).
    ///
    /// With [`ConstraintVariable::DerivativeFlexibleOnly`] SHAKE and SETTLE do nothing.
    /// `virial` is set to that of the constraints; dH/dλ is added to `dhdl`.
    ///
    /// # Errors
    /// For arrays that are too short, for positions, for SHAKE with anything but
    /// velocities, and for a virial where upstream has none.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_to_derivative(
        &mut self,
        mtop: &Mtop,
        variable: ConstraintVariable,
        step: ConstraintStep,
        b: &Matrix3,
        x: &[RVec],
        derivative: &mut [RVec],
        dhdl: Option<&mut f32>,
        mut virial: Option<&mut Matrix3>,
    ) -> GmxResult<ConstraintReport> {
        use ConstraintVariable as V;
        self.check(&[x.len(), derivative.len()])?;
        let lincs_variable = match variable {
            V::Positions => return Err(bad("positions are not a derivative")),
            V::Velocities | V::Derivative | V::ForceDisplacement => LincsVariable::Derivative,
            V::DerivativeFlexibleOnly => LincsVariable::DerivativeFlexibleOnly,
            V::Force => LincsVariable::Force,
        };
        if variable == V::ForceDisplacement && self.settings.dynamics {
            // Upstream stops: the matrices of LINCS and SETTLE have the masses of dynamics.
            return Err(bad("forces are displacements in an energy minimization only"));
        }
        if virial.is_some() && !matches!(variable, V::Velocities | V::Force | V::ForceDisplacement)
        {
            return Err(bad("Unsupported constraint quantity for virial"));
        }
        if virial.is_some() && step.step_scaling != 1.0 {
            return Err(bad("the virial of the constraints is that of a whole step"));
        }
        let mut report = ConstraintReport { ok: true, ..ConstraintReport::default() };
        let (lambda, invdt) = self.lambda_and_inverse_step(step);
        if let Some(virial) = virial.as_deref_mut() {
            *virial = [[0.0; 3]; 3];
        }
        let pbc = Pbc::new_dd(self.settings.pbc_type, None, false, b)?;
        let pbc = pbc.as_ref();
        match &mut self.distances {
            Distances::None => {}
            Distances::Lincs(lincs) => {
                let before = derivative.to_vec();
                lincs.project(
                    lincs_variable,
                    &self.inverse_masses,
                    x,
                    &before,
                    derivative,
                    pbc,
                    dhdl.filter(|_| self.settings.fep),
                    virial.as_deref_mut(),
                )?;
            }
            Distances::Shake(shake, iatoms) => {
                if variable != V::Velocities {
                    return Err(bad("SHAKE constrains positions and velocities only"));
                }
                report.ok = constrain_shake(
                    shake,
                    &self.inverse_masses,
                    iatoms,
                    &mtop.ffparams.iparams,
                    &shake_options(&self.settings),
                    x,
                    derivative,
                    pbc,
                    lambda,
                    dhdl.unwrap_or(&mut 0.0),
                    invdt,
                    None,
                    virial.as_deref_mut(),
                    ShakeVariable::Velocities,
                )?;
                report.shake_failed = !report.ok;
            }
        }
        if let (Some(settles), true) = (&self.settles, variable != V::DerivativeFlexibleOnly) {
            let before = derivative.to_vec();
            settle_proj(
                settles,
                variable == V::Force,
                &self.settle_atoms,
                pbc,
                x,
                &before,
                derivative,
                if virial.is_some() { self.inverse_masses.len() } else { 0 },
                virial.as_deref_mut(),
            )?;
        }
        if let Some(virial) = virial {
            let force = matches!(variable, V::Force | V::ForceDisplacement);
            let factor = if force { 0.5 } else { 0.5 / self.settings.delta_t };
            self.scale_virial(factor as f32, virial);
        }
        if variable == V::Velocities {
            self.stop_frozen(derivative);
        }
        Ok(report)
    }

    /// Constrains the positions and velocities a run starts from (`do_constrain_first`).
    ///
    /// Velocity Verlet starts from velocities at the same time as the positions. The other
    /// integrators with velocities have them half a step before: there the positions one step
    /// back are constrained, which corrects the velocities. With `md-vv-avek` upstream does
    /// one after the other. Integrators whose velocities are no part of the state leave
    /// them alone.
    ///
    /// Returns the reports of the calls in this order. LINCS lists no rotated constraints
    /// for the first: upstream compares the result with itself there.
    ///
    /// # Errors
    /// As for [`Self::apply_to_positions`].
    pub fn constrain_start(
        &mut self,
        mtop: &Mtop,
        b: &Matrix3,
        x: &mut [RVec],
        v: &mut [RVec],
        lambda: f32,
        mut others: Option<&mut (dyn OtherConstraints + '_)>,
    ) -> GmxResult<Vec<ConstraintReport>> {
        let step = |delta_step| ConstraintStep {
            compute_rmsd: true,
            delta_step,
            step_scaling: 1.0,
            lambda,
        };
        self.check(&[x.len(), v.len()])?;
        let start = x.to_vec();
        let first = others.as_mut().map(|o| &mut **o as &mut dyn OtherConstraints);
        let first =
            self.positions(mtop, step(0), b, &start, x, None, None, None, first, i32::MAX)?;
        let mut reports = vec![first];
        if self.settings.velocity_verlet {
            let variable = ConstraintVariable::Velocities;
            reports.push(self.apply_to_derivative(mtop, variable, step(0), b, x, v, None, None)?);
            if !self.settings.average_kinetic {
                return Ok(reports);
            }
        } else if !self.settings.state_velocity {
            return Ok(reports);
        }
        let dt = self.settings.delta_t as f32;
        let mut before = Vec::with_capacity(x.len());
        for (v, x) in v.iter_mut().zip(&*x) {
            *v = v.map(|v| -v);
            before.push(std::array::from_fn(|d| x[d] + dt * v[d]));
        }
        let report = self.apply_to_positions(
            mtop,
            step(-1),
            b,
            x,
            &mut before,
            Some(v),
            None,
            None,
            others,
        )?;
        reports.push(report);
        v.iter_mut().for_each(|v| *v = v.map(|v| -v));
        Ok(reports)
    }

    fn check(&self, lengths: &[usize]) -> GmxResult<()> {
        if self.inverse_masses.is_empty() {
            return Err(bad("the atoms of the constraints were not set"));
        }
        if lengths.iter().any(|&l| l < self.inverse_masses.len()) {
            return Err(bad("fewer coordinates than atoms with constraints"));
        }
        Ok(())
    }

    /// λ at the step that the lengths belong to, and one over the scaled time step.
    fn lambda_and_inverse_step(&self, step: ConstraintStep) -> (f32, f32) {
        let s = &self.settings;
        let mut lambda = step.lambda;
        if s.fep && s.dynamics {
            lambda = (f64::from(lambda) + f64::from(step.delta_step) * s.delta_lambda) as f32;
        }
        let scaled = (f64::from(step.step_scaling) * s.delta_t) as f32;
        // A time step of zero must not give infinities.
        let invdt = if s.delta_t == 0.0 { 0.0 } else { (1.0 / f64::from(scaled)) as f32 };
        (lambda, invdt)
    }

    fn scale_virial(&self, factor: f32, virial: &mut Matrix3) {
        // Velocity Verlet constrains over half the distance.
        let factor = if self.settings.velocity_verlet { factor * 2.0 } else { factor };
        virial.as_flattened_mut().iter_mut().for_each(|v| *v *= factor);
    }

    fn stop_frozen(&self, v: &mut [RVec]) {
        for (v, &group) in v.iter_mut().zip(&self.freeze_group) {
            for (v, &frozen) in v.iter_mut().zip(&self.settings.freeze[usize::from(group)]) {
                if frozen {
                    *v = 0.0;
                }
            }
        }
    }
}

fn shake_options(s: &ConstraintSettings) -> ShakeOptions {
    ShakeOptions { shake_tol: s.shake_tol, fep: s.fep, delta_t: s.delta_t, shake_sor: s.shake_sor }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_ranges_are_one_block() {
        // 0-1; 2-5 spans 3-4, which is not bonded to it; 6 has none; 8-7 and 7-9 share an atom.
        let mut iatoms = vec![0, 8, 7, 1, 7, 9, 2, 3, 4, 3, 5, 2, 4, 0, 1];
        let blocks = sort_shake_blocks(&mut iatoms, 10).unwrap();
        assert_eq!(iatoms, [4, 0, 1, 3, 5, 2, 2, 3, 4, 0, 8, 7, 1, 7, 9]);
        assert_eq!(blocks, [0, 1, 3, 5]);
        // Upstream aborts here (F-76).
        let mut iatoms = vec![0, 0, 2, 0, 1, 3];
        assert_eq!(sort_shake_blocks(&mut iatoms, 4).unwrap(), [0, 2]);
        assert_eq!(sort_shake_blocks(&mut Vec::new(), 3).unwrap(), [0]);
        assert!(sort_shake_blocks(&mut vec![0, 0, 3], 3).is_err());
        assert!(sort_shake_blocks(&mut vec![0, -1, 2], 3).is_err());
    }
}
