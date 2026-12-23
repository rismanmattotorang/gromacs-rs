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
// Ported from: src/gromacs/ewald/pme.cpp @ ee69e670

//! Smooth particle-mesh Ewald on one rank (`gmx_pme_do`).
//!
//! Tolerance class **T1**: see [`crate::solve`] and [`gmx_fft`]; the particle side is
//! T0 ([`crate::grid`]) but for the order in which atoms are spread on the grid
//! ([`grid::spread_in_slabs`]).
//!
//! # Differences from upstream
//!
//! * One call treats one set of coefficients. For a free-energy perturbation the caller
//!   calls once per state with `scale` = 1-λ and λ and combines the energies.
//! * The caller scales the box with walls.

use std::sync::Arc;

use gmx_core::timing::{Counter, WallCycles};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_fft::{Complex, FastFft, Fft3d};
use gmx_parallel::Team;

use crate::grid::{self, Slabs, Splines, UnitCell};
pub use crate::solve::MeshOutput;
use crate::solve::{NUM_LB_GRIDS, solve_coulomb, solve_lennard_jones};

/// Pascal's triangle over 2⁶ (`lb_scale_factor`).
const LB_SCALE: [f32; NUM_LB_GRIDS] =
    [1.0 / 64.0, 6.0 / 64.0, 15.0 / 64.0, 20.0 / 64.0, 15.0 / 64.0, 6.0 / 64.0, 1.0 / 64.0];

/// PME for one grid size and interpolation order.
#[derive(Debug, Clone)]
pub struct Pme {
    n: [usize; 3],
    order: usize,
    moduli: [Vec<f32>; 3],
    fft: FastFft,
    team: Arc<Team>,
    cycles: Arc<WallCycles>,
}

/// Atoms on the grid, for one or several calls with the same positions.
#[derive(Debug, Clone)]
pub struct PlacedAtoms {
    cell: UnitCell,
    slabs: Slabs,
    /// In the order of the slabs.
    splines: Splines,
}

impl Pme {
    /// Prepares PME on a grid of `n` points with splines of an order from 3 to 12.
    ///
    /// # Errors
    /// `InvalidInput` for another order, or a grid with fewer than `2 (order - 1)` points
    /// in a dimension.
    pub fn new(n: [usize; 3], order: usize) -> GmxResult<Self> {
        let (fft, team) = (FastFft::new(n)?, Arc::default());
        Ok(Self {
            n,
            order,
            moduli: grid::bspline_moduli(n, order)?,
            fft,
            team,
            cycles: Arc::default(),
        })
    }

    /// Prepares P3M, which differs from PME by its influence function, with splines of an order
    /// from 3 to 8.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn p3m(n: [usize; 3], order: usize) -> GmxResult<Self> {
        let (fft, team) = (FastFft::new(n)?, Arc::default());
        Ok(Self {
            n,
            order,
            moduli: grid::p3m_moduli(n, order)?,
            fft,
            team,
            cycles: Arc::default(),
        })
    }

    /// The grid, the order of the splines and their moduli.
    pub(crate) fn setup(&self) -> ([usize; 3], usize, &[Vec<f32>; 3]) {
        (self.n, self.order, &self.moduli)
    }

    /// Uses these threads from now on. Their number does not change results.
    pub fn set_team(&mut self, team: &Arc<Team>) {
        self.team = Arc::clone(team);
        self.fft = self.fft.clone().with_team(Arc::clone(team));
    }

    /// Counts times in `cycles` from now on.
    pub fn count_in(&mut self, cycles: Arc<WallCycles>) {
        self.cycles = cycles;
    }

    /// Computes the splines of the atoms. They may be outside the box, by up to two cells.
    ///
    /// # Errors
    /// `InvalidInput` for a box PME cannot use, `Range` for atoms too far away.
    pub fn place(&self, x: &[RVec], b: &Matrix3) -> GmxResult<PlacedAtoms> {
        let _time = self.cycles.go_on(Counter::PmeSpread);
        let cell = UnitCell::new(b)?;
        let slabs = Slabs::new(x, &cell, self.n, self.order, &self.team)?;
        let splines = Splines::of_slabs(&slabs, x, &cell, self.n, self.order, &self.team)?;
        Ok(PlacedAtoms { cell, slabs, splines })
    }

    /// Takes the atoms back when nothing more is to be done with them, to save memory for the
    /// next step.
    pub fn remove(&self, atoms: PlacedAtoms) {
        atoms.splines.recycle(&self.team);
        atoms.slabs.recycle(&self.team);
    }

    /// Coefficients in the order of the slabs.
    fn sorted(&self, atoms: &PlacedAtoms, coefficient: &[f32]) -> GmxResult<Vec<f32>> {
        let order = &atoms.slabs.atoms;
        if coefficient.len() != order.len() {
            return Err(GmxError::InconsistentInput(format!(
                "{} coefficients for {} atoms",
                coefficient.len(),
                order.len()
            )));
        }
        let mut out = self.team.scratch(order.len());
        out.iter_mut().zip(order).for_each(|(c, &a)| *c = coefficient[a as usize]);
        Ok(out)
    }

    fn to_reciprocal(&self, atoms: &PlacedAtoms, coefficient: &[f32]) -> GmxResult<Vec<Complex>> {
        let time = self.cycles.start(Counter::PmeSpread);
        let (slabs, splines) = (&atoms.slabs, &atoms.splines);
        let coefficient = self.sorted(atoms, coefficient)?;
        let real = grid::spread_in_slabs(slabs, splines, &coefficient, self.n, &self.team)?;
        self.team.recycle(coefficient);
        drop(time);
        let _time = self.cycles.start(Counter::PmeFft);
        let mut out = self.team.scratch(self.fft.complex_len());
        self.fft.forward(&real, &mut out)?;
        self.team.recycle(real);
        Ok(out)
    }

    fn add_forces(
        &self,
        atoms: &PlacedAtoms,
        coefficient: &[f32],
        mut potential: Vec<Complex>,
        scale: f32,
        f: &mut [RVec],
    ) -> GmxResult<()> {
        let time = self.cycles.start(Counter::PmeFft);
        let mut real = self.team.scratch(self.fft.real_len());
        self.fft.backward_in_place(&mut potential, &mut real)?;
        self.team.recycle(potential);
        drop(time);
        let _time = self.cycles.start(Counter::PmeGather);
        let PlacedAtoms { cell, slabs, splines } = atoms;
        let (n, team) = (self.n, &self.team);
        let coefficient = self.sorted(atoms, coefficient)?;
        grid::gather_in_slabs(slabs, splines, &coefficient, &real, n, cell, scale, f, team)?;
        self.team.recycle(coefficient);
        self.team.recycle(real);
        Ok(())
    }

    /// Adds the Coulomb mesh forces of charges, times `scale`, to `f`; returns energy and
    /// virial, not scaled, when asked for. For a net charge see
    /// [`crate::ewald::charge_correction`].
    ///
    /// # Errors
    /// `InconsistentInput` when the arrays differ in length, `InvalidInput` when the Ewald
    /// coefficient or the permittivity is not positive.
    #[allow(clippy::too_many_arguments)]
    pub fn coulomb(
        &self,
        atoms: &PlacedAtoms,
        charge: &[f32],
        ewald_coefficient: f32,
        epsilon_r: f32,
        energy: bool,
        scale: f32,
        f: &mut [RVec],
    ) -> GmxResult<Option<MeshOutput>> {
        let mut g = self.to_reciprocal(atoms, charge)?;
        let time = self.cycles.start(Counter::PmeSolve);
        let out = solve_coulomb(
            &mut g,
            self.n,
            &self.moduli,
            &atoms.cell,
            ewald_coefficient,
            epsilon_r,
            energy,
            &self.team,
        )?;
        drop(time);
        self.add_forces(atoms, charge, g, scale, f)?;
        Ok(out)
    }

    /// Adds the dispersion mesh forces with the geometric combination rule. `c6` has the
    /// square root of each atom's C6, see [`lj_coefficients`].
    ///
    /// # Errors
    /// As [`Pme::coulomb`].
    pub fn lennard_jones_geometric(
        &self,
        atoms: &PlacedAtoms,
        c6: &[f32],
        ewald_coefficient: f32,
        energy: bool,
        scale: f32,
        f: &mut [RVec],
    ) -> GmxResult<Option<MeshOutput>> {
        let mut g = [self.to_reciprocal(atoms, c6)?];
        let (n, cell) = (self.n, &atoms.cell);
        let time = self.cycles.start(Counter::PmeSolveLj);
        let out = solve_lennard_jones(&mut g, n, &self.moduli, cell, ewald_coefficient, energy)?;
        drop(time);
        let [g] = g;
        self.add_forces(atoms, c6, g, scale, f)?;
        Ok(out)
    }

    /// Adds the dispersion mesh forces with the Lorentz-Berthelot combination rule, a sum of
    /// seven grids. `c6` and `sigma` come from [`lj_coefficients`].
    ///
    /// # Errors
    /// As [`Pme::coulomb`]; `InvalidInput` when a sigma is not positive.
    #[allow(clippy::too_many_arguments)]
    pub fn lennard_jones_lorentz_berthelot(
        &self,
        atoms: &PlacedAtoms,
        c6: &[f32],
        sigma: &[f32],
        ewald_coefficient: f32,
        energy: bool,
        scale: f32,
        f: &mut [RVec],
    ) -> GmxResult<Option<MeshOutput>> {
        if c6.len() != sigma.len() {
            return Err(GmxError::InconsistentInput("C6 and sigma differ in number".to_owned()));
        }
        if !sigma.iter().all(|s| s.is_finite() && *s > 0.0) {
            return Err(GmxError::InvalidInput("a Lennard-Jones sigma is not positive".to_owned()));
        }
        let first: Vec<f32> = c6
            .iter()
            .zip(sigma)
            .map(|(c6, s)| {
                let s2 = s * s;
                c6 / (s2 * s2)
            })
            .collect();
        let next = |c: &mut Vec<f32>| c.iter_mut().zip(sigma).for_each(|(c, s)| *c *= s);
        let mut coefficient = first.clone();
        let mut grids = Vec::with_capacity(NUM_LB_GRIDS);
        for _ in 0..NUM_LB_GRIDS {
            next(&mut coefficient);
            grids.push(self.to_reciprocal(atoms, &coefficient)?);
        }
        let (n, cell) = (self.n, &atoms.cell);
        let time = self.cycles.start(Counter::PmeSolveLj);
        let out =
            solve_lennard_jones(&mut grids, n, &self.moduli, cell, ewald_coefficient, energy)?;
        drop(time);
        // Each grid acts on the coefficients of its mirror image.
        coefficient = first;
        for (g, factor) in grids.into_iter().zip(LB_SCALE).rev() {
            next(&mut coefficient);
            self.add_forces(atoms, &coefficient, g, scale * factor, f)?;
        }
        Ok(out)
    }
}

/// The coefficients of an atom for Lennard-Jones PME (`MDAtoms::reinitialize`): the square
/// root of C6 and sigma. `c6` and `c12` are those of the atom type with itself.
#[must_use]
pub fn lj_coefficients(c6: f32, c12: f32) -> (f32, f32) {
    let sigma = if c6 == 0.0 || c12 == 0.0 { 1.0 } else { (c12 / c6).cbrt().sqrt() };
    (c6.sqrt(), sigma)
}
