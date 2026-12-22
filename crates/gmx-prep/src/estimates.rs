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
// Ported from: src/gromacs/fft/calcgrid.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/perf_est.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/nbnxm_geometry.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/compute_io.cpp @ ee69e670
//! What a run will need: the grid for long-range interactions, how the work divides between
//! it and the rest, and how much will be written.

use gmx_core::math::{norm2, scale};
use gmx_core::{GmxError, GmxResult, Matrix3};
use gmx_io::ctext::fmt_f;
use gmx_io::tpr::InputRec;
use gmx_topology::ifunc::{NUM_INTERACTION_FUNCTIONS, category};
use gmx_topology::mtop::AtomGroupType;
use gmx_topology::{InteractionFunction, Mtop};

use crate::mdp::general;
use crate::parameter_checks::{
    OutputControl, barostat, coulomb, is_pme, is_reaction_field, modifier, pbc, vdw,
};

/// `minimalPmeGridSize`
pub(crate) fn minimal_grid(pme_order: i32) -> GmxResult<i32> {
    let size = 2 * (pme_order - 1);
    if pme_order < 3 || size < pme_order + 1 {
        return Err(GmxError::Internal("pmeOrder has to be >= 3".into()));
    }
    Ok(size)
}

/// Sizes for small grids.
const SMALL: [i64; 15] = [6, 8, 10, 12, 14, 16, 20, 24, 25, 28, 32, 36, 40, 42, 44];
/// Sizes for larger grids, which can be multiplied by powers of two.
const LARGE: [i64; 14] = [45, 48, 50, 52, 54, 56, 60, 64, 70, 72, 75, 80, 81, 84];
/// More points than this along a dimension are not useful.
const MAX_GRID: f64 = 1e8;

/// The smallest size of at least `least` points that suits a Fourier transform.
fn grid_size(least: i64) -> i64 {
    if let Some(n) = SMALL.iter().find(|n| **n >= least) {
        return *n;
    }
    let mut factor = 1;
    while factor * LARGE[LARGE.len() - 1] < least {
        factor *= 2;
    }
    // GROMACS never uses the first of the sizes.
    let sizes = LARGE.iter().skip(1).map(|n| factor * n);
    let is_good = |n: &i64| ((n % 4 == 0 && *n != 140) || *n == 90) && *n >= least;
    sizes.filter(is_good).min().unwrap_or(factor * LARGE[LARGE.len() - 1])
}

/// Chooses the numbers of grid points that are not given, for a spacing (nm) that is at most
/// `spacing` along the box vectors (`calcFftGrid`).
///
/// # Errors
/// A number has to be chosen, but the spacing is not positive, or the grid is far too large.
pub fn choose_grid(
    b: &Matrix3,
    spacing: f32,
    least: i32,
    grid: &mut [i32; 3],
    log: &mut Vec<String>,
) -> GmxResult<()> {
    let is_open = grid.map(|n| n <= 0);
    let any_open = is_open.contains(&true);
    if any_open && (spacing <= 0.0 || spacing.is_nan()) {
        let spacing = general(f64::from(spacing));
        return Err(GmxError::InvalidInput(format!("invalid fourier grid spacing: {spacing}")));
    }
    if any_open {
        let open = ["X", "Y", "Z"].iter().zip(is_open).filter(|(_, open)| *open);
        let open: String = open.map(|(d, _)| format!(" {d}")).collect();
        log.push(format!("Calculating fourier grid dimensions for{open}"));
    }
    // The spacing counts along the box vectors, so that triclinic boxes are as accurate.
    let lengths = b.map(|v| norm2(v).sqrt());
    let mut text = Vec::new();
    for d in 0..3 {
        if is_open[d] {
            let points = f64::from(lengths[d] / spacing) + 0.999;
            if points.is_nan() || points > MAX_GRID {
                return Err(GmxError::InvalidInput("The Fourier grid is too large".into()));
            }
            grid[d] = grid_size((points as i64).max(i64::from(least))) as i32;
        }
        text.push(fmt_f(f64::from(lengths[d] / grid[d] as f32), 0, 3));
    }
    let [x, y, z] = grid;
    log.push(format!("Using a fourier grid of {x}x{y}x{z}, spacing {}", text.join(" ")));
    Ok(())
}

/// The box for long-range interactions (`EwaldBoxZScaler::scaleBox`): with two walls it is
/// longer.
pub(crate) fn ewald_box(ir: &InputRec, b: &Matrix3) -> Matrix3 {
    let mut b = *b;
    if ir.pbc_type == pbc::XY && ir.nwall == 2 {
        b[2] = scale(ir.wall_ewald_zfac, b[2]);
    }
    b
}

/// The vector units of a processor, on which it depends how expensive interactions are in
/// GROMACS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorUnits {
    /// Numbers of single precision in a register.
    pub width: u32,
    /// Whether there are fused multiply-add operations.
    pub fused_multiply_add: bool,
}

impl Default for VectorUnits {
    /// Those of the processor for which GROMACS measured the costs: AVX2.
    fn default() -> Self {
        Self { width: 8, fused_multiply_add: true }
    }
}

/// The time without vector units, relative to that on the processor of reference
/// (`simd_cycle_factor`).
const SCALAR: f64 = 5.0;

impl VectorUnits {
    /// `simd_cycle_factor`
    fn time(self) -> f64 {
        let speedup = (2.0 * f64::from(self.width)).sqrt();
        SCALAR / if self.fused_multiply_add { speedup * 1.25 } else { speedup }
    }

    /// By how much the pairs beyond the cut-off make a list larger, as a distance
    /// (`nbnxmPairlistVolumeRadiusIncrease`).
    fn radius_increase(self, density: f32) -> f32 {
        const I_SIZE: f32 = 4.0;
        const OUTSIDE: f32 = 0.6;
        let is_wide = self.width > 8 || (self.width == 8 && self.fused_multiply_add);
        let j_size = if is_wide { 8.0 } else { 4.0 };
        OUTSIDE * ((I_SIZE - 1.0) / density + (j_size - 1.0) / density).cbrt()
    }
}

/// The numbers of distances that bonded interactions need at a step: those calculated one by
/// one, and those calculated with vector units (`count_bonded_distances`).
fn bonded_distances(mtop: &Mtop, ir: &InputRec, output: &OutputControl) -> [f64; 2] {
    use InteractionFunction::{
        Angles, ConnectBonds, FlatBottomedPositionRestraints, LennardJones14, PositionRestraints,
        ProperDihedrals, RyckaertBellemansDihedrals,
    };
    // The versions for vector units calculate neither energies nor the virial.
    let mut scalar_steps = 0.0;
    if output.nstcalcenergy > 0 {
        scalar_steps = 1.0 / f64::from(output.nstcalcenergy);
    }
    if ir.epc != barostat::NO && 1.0 / f64::from(ir.nstpcouple) > scalar_steps {
        scalar_steps = 1.0 / f64::from(ir.nstpcouple);
    }
    let mut total = [0.0; 2];
    for block in &mtop.molblock {
        let kind = usize::try_from(block.type_).ok().and_then(|t| mtop.moltype.get(t));
        let Some(kind) = kind else { continue };
        for (function, list) in kind.ilist.iter().filter(|(f, _)| f.is(category::BONDED_FORCE)) {
            let n = function.num_atoms();
            let distances = n as f64 - 1.0;
            let [scalar, vector] = match function {
                PositionRestraints | FlatBottomedPositionRestraints => [1.0, 0.0],
                ConnectBonds => [0.0, 0.0],
                Angles | ProperDihedrals | RyckaertBellemansDihedrals | LennardJones14 => {
                    [scalar_steps * distances, (1.0 - scalar_steps) * distances]
                }
                _ => [distances, 0.0],
            };
            let count = (i64::from(block.nmol) * list.len() as i64 / (1 + n as i64)) as f64;
            total[0] += count * scalar;
            total[1] += count * vector;
        }
    }
    total
}

/// Atoms by which non-bonded interactions they have.
#[derive(Debug, Default)]
struct Interacting {
    both: i64,
    only_charge: i64,
    only_dispersion: i64,
    charge_changes: bool,
    type_changes: bool,
}

impl Interacting {
    fn count(mtop: &Mtop) -> Self {
        let mut this = Self::default();
        let types = usize::try_from(mtop.ffparams.atnr).unwrap_or(0);
        for block in &mtop.molblock {
            let kind = usize::try_from(block.type_).ok().and_then(|t| mtop.moltype.get(t));
            let Some(kind) = kind else { continue };
            for a in &kind.atoms.atom {
                if a.q != 0.0 || a.q_b != 0.0 {
                    let own = mtop.ffparams.iparams.get((types + 1) * usize::from(a.type_));
                    let [c6, c12, ..] = own.map_or([0; 12], |p| p.union_cells());
                    if f32::from_bits(c6) != 0.0 || f32::from_bits(c12) != 0.0 {
                        this.both += i64::from(block.nmol);
                    } else {
                        this.only_charge += i64::from(block.nmol);
                    }
                }
                this.charge_changes |= a.q != a.q_b;
                this.type_changes |= a.type_ != a.type_b;
            }
        }
        this.only_dispersion = i64::from(mtop.natoms) - this.both - this.only_charge;
        this
    }
}

const LORENTZ_BERTHELOT: i32 = 1;

/// The cost of the pairs within the cut-off (`pp_verlet_load`).
fn pair_cost(mtop: &Mtop, ir: &InputRec, b: &Matrix3, atoms: &Interacting, v: VectorUnits) -> f64 {
    const DISPERSION: f64 = 2.5;
    const REACTION_FIELD_DISPERSION: f64 = 2.9;
    const REACTION_FIELD: f64 = 2.4;
    const EWALD_DISPERSION: f64 = 4.2;
    const EWALD: f64 = 3.8;
    const EXPENSIVE_DISPERSION: f64 = 1.0;
    const PLAIN_KERNEL: f64 = 8.0;
    let volume = b[0][0] * (b[1][1] * b[2][2] - b[2][1] * b[1][2])
        - b[1][0] * (b[0][1] * b[2][2] - b[2][1] * b[0][2])
        + b[2][0] * (b[0][1] * b[1][2] - b[1][1] * b[0][2]);
    let num_atoms = mtop.natoms as f32;
    let radius = f64::from(ir.rlist + v.radius_increase(num_atoms / volume));
    let pairs =
        0.5 * 4.0 / 3.0 * std::f64::consts::PI * radius * radius * radius * f64::from(mtop.natoms)
            / f64::from(volume);
    let is_simple = is_reaction_field(ir.coulombtype) || ir.coulombtype == coulomb::CUT;
    let (mut both, mut charge) = if is_simple {
        (REACTION_FIELD_DISPERSION, REACTION_FIELD)
    } else {
        (EWALD_DISPERSION, EWALD)
    };
    let mut dispersion = DISPERSION;
    if ir.vdw_modifier == modifier::SWITCH || ir.vdwtype == vdw::PME {
        both += EXPENSIVE_DISPERSION;
        dispersion += EXPENSIVE_DISPERSION;
    }
    if ir.vdwtype == vdw::PME && ir.ljpme_combination_rule == LORENTZ_BERTHELOT {
        for cost in [&mut both, &mut charge, &mut dispersion] {
            *cost *= PLAIN_KERNEL;
        }
    }
    let per_pair = atoms.both as f64 * both
        + atoms.only_charge as f64 * charge
        + atoms.only_dispersion as f64 * dispersion;
    per_pair * pairs * v.time()
}

/// An estimate of the part that the grid has in the cost of a step (`pme_load_estimate`).
#[must_use]
pub fn grid_load(
    mtop: &Mtop,
    ir: &InputRec,
    output: &OutputControl,
    b: &Matrix3,
    v: VectorUnits,
) -> f32 {
    const BONDED: f64 = 25.0;
    const REDISTRIBUTION: f64 = 100.0;
    const SPREADING: f64 = 5.0;
    const TRANSFORM: f64 = 3.0;
    const SOLVING: f64 = 9.0;
    let [scalar, vector] = bonded_distances(mtop, ir, output);
    let bonded = BONDED * (scalar * SCALAR + vector * v.time());
    let atoms = Interacting::count(mtop);
    let pairs = pair_cost(mtop, ir, b, &atoms, v);

    let points = f64::from(ir.nkx) * f64::from(ir.nky) * f64::from((ir.nkz + 1) / 2);
    let transform = points * points.ln() / 2f64.ln();
    let order = f64::from(ir.pme_order);
    let order3 = order * order * order;
    let mut grid = 0.0;
    if is_pme(ir.coulombtype) {
        let states = if ir.efep != 0 && atoms.charge_changes { 2.0 } else { 1.0 };
        let charges = (atoms.both + atoms.only_charge) as f64;
        grid += REDISTRIBUTION * charges
            + states * SPREADING * charges * order3
            + states * TRANSFORM * transform
            + states * SOLVING * points * v.time();
    }
    if ir.vdwtype == vdw::PME {
        let mut states = if ir.efep != 0 && atoms.type_changes { 2.0 } else { 1.0 };
        if ir.ljpme_combination_rule == LORENTZ_BERTHELOT {
            // That many grids.
            states *= 7.0;
        }
        let atoms = (atoms.both + atoms.only_dispersion) as f64;
        grid += REDISTRIBUTION * atoms
            + states * SPREADING * atoms * order3
            + states * TRANSFORM * 2.0 * transform
            + states * SOLVING * points * v.time();
    }
    (grid / (bonded + pairs + grid)) as f32
}

/// How often something happens in a run (`div_nsteps`).
fn times(steps: i32, interval: i32) -> f64 {
    if interval > 0 {
        // GROMACS lets the sum overflow for a run of the largest number of steps.
        f64::from((1i32.wrapping_add(steps)).wrapping_add(interval - 1) / interval)
    } else {
        0.0
    }
}

/// An estimate of what a run writes, in megabytes (`compute_io`).
#[must_use]
pub fn output_size(mtop: &Mtop, ir: &InputRec, output: &OutputControl) -> f64 {
    const REAL: f64 = 4.0;
    // Only the low half of the number of steps counts.
    let steps = ir.nsteps as i32;
    let atoms = f64::from(mtop.natoms);
    let terms = NUM_INTERACTION_FUNCTIONS as f64;
    let compressed = if output.nstxout_compressed > 0 {
        let kind = AtomGroupType::CompressedPositionOutput;
        let num_atoms = usize::try_from(mtop.natoms).unwrap_or(0);
        (0..num_atoms).filter(|a| mtop.groups.group_of(kind, *a) == 0).count()
    } else {
        0
    };
    let mut size = 80.0 * atoms;
    let frames =
        times(steps, output.nstxout) + times(steps, output.nstfout) + times(steps, output.nstvout);
    size += frames * REAL * (3.0 * atoms);
    // About five bytes for each atom.
    size += times(steps, output.nstxout_compressed) * (14.0 * 4.0 + compressed as f64 * 5.0);
    size += times(steps, output.nstlog) * (terms * 16.0 * 2.0);
    size += times(2i32.wrapping_add(steps), output.nstenergy) * terms * 3.0 * REAL;
    let f = &ir.fepvals;
    if (ir.efep != 0 || ir.sim_temp) && f.nstdhdl > 0 {
        let states = f64::from(f.n_lambda);
        let derivatives = f.separate_dvdl.iter().filter(|s| **s).count() as f64;
        let moves = ir.expandedvals.as_ref().is_some_and(|e| e.elmcmove > 0);
        let energy = f.dhdl_print_energy != 0;
        let samples = times(steps, f.nstdhdl);
        if f.separate_dhdl_file == 0 {
            // Characters.
            let mut line = 8.0 + derivatives * 8.0 + states * 10.0;
            line += if moves { 5.0 } else { 0.0 };
            line += if energy { 12.0 } else { 0.0 };
            size += samples * line;
        } else if f.dh_hist_size <= 0 {
            let numbers = states + derivatives + f64::from(moves) + f64::from(energy);
            size += samples * numbers * REAL;
        } else {
            size += times(steps, output.nstenergy) * 4.0 * f64::from(f.dh_hist_size) * states;
        }
    }
    if let Some(pull) = &ir.pull_params {
        // About 20 characters for each line.
        size += times(steps, pull.nstxout) * 20.0;
        size += times(steps, pull.nstfout) * 20.0;
    }
    size / (1024.0 * 1024.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_suit_a_transform() {
        assert_eq!([1, 6, 7, 43, 44].map(grid_size), [6, 6, 8, 44, 44]);
        // 45 and 50 are never used, and neither are 90 (finding F-99) and 140.
        assert_eq!([45, 49, 81, 85, 91, 129, 169].map(grid_size), [48, 52, 84, 96, 96, 144, 192]);
        let mut log = Vec::new();
        let b = [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]];
        let mut grid = [0, 20, 0];
        assert!(choose_grid(&b, 0.12, 6, &mut grid, &mut log).is_ok());
        assert_eq!(grid, [25, 20, 42]);
        assert_eq!(log[0], "Calculating fourier grid dimensions for X Z");
        assert_eq!(log[1], "Using a fourier grid of 25x20x42, spacing 0.120 0.200 0.119");
        assert!(choose_grid(&b, 0.0, 6, &mut grid, &mut log).is_ok());
        assert!(choose_grid(&b, 0.0, 6, &mut [0; 3], &mut log).is_err());
        assert!(choose_grid(&b, 1e-9, 6, &mut [0; 3], &mut log).is_err());
        assert!(minimal_grid(2).is_err());
    }
}
