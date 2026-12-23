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
// Ported from: src/gromacs/domdec/domdec_setup.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/perf_est.cpp @ ee69e670 (count_bonded_distances)
// Ported from: src/gromacs/ewald/pme.cpp @ ee69e670 (gmx_pme_check_restrictions)

//! The grid of cells for a number of ranks (`getDDGridSetup`, `optimizeDDCells`): of all ways
//! to write the number as a product of three, the one with the lowest estimated cost of
//! communication that the box, the smallest allowed cell and the PME grid permit.
//!
//! The estimate is computed in single precision in upstream's order, since two grids can
//! cost nearly the same and the choice must be upstream's.

use gmx_core::{GmxError, GmxResult, Matrix3};
use gmx_io::ctext::format_general;
use gmx_io::tpr::{InputRec, KvtValue};
use gmx_topology::Mtop;
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;
use gmx_topology::{InteractionFunction as F, category};

use crate::unit_cell::{PBC_SCREW, PBC_XYZ, UnitCell};

/// The margin of the smallest cell for a box that pressure coupling scales
/// (`DD_GRID_MARGIN_PRES_SCALE`).
const GRID_MARGIN_PRESSURE_SCALING: f64 = 1.05;
/// `PME_ORDER_MAX`.
const PME_ORDER_MAX: i32 = 12;
/// `ir.pbc_type` of a box that is periodic in x and y.
const PBC_XY: i32 = 2;
/// `ir.ewald_geometry` of a slab (`EwaldGeometry::ThreeDC`).
const EWALD_3DC: i32 = 1;
/// `ir.coulombtype` of plain Ewald summation.
const COULOMB_EWALD: i32 = 4;
/// `ir.vdwtype` of LJ-PME.
const VDW_PME: i32 = 5;

/// `usingPme`.
#[must_use]
pub fn uses_pme(coulombtype: i32) -> bool {
    // PME, P3M-AD, PME-User, PME-Switch, PME-User-Switch.
    matches!(coulombtype, 3 | 5 | 13 | 14 | 15)
}

/// The prime factors of `n` in rising order, and how often each divides it (`factorize`).
///
/// # Errors
/// `InvalidInput` unless `n` is positive.
pub fn factorize(mut n: i32) -> GmxResult<(Vec<i32>, Vec<i32>)> {
    if n <= 0 {
        return Err(GmxError::InvalidInput("Can only factorize positive integers.".into()));
    }
    let (mut factors, mut counts): (Vec<i32>, Vec<i32>) = (Vec::new(), Vec::new());
    let mut d = 2;
    while n > 1 {
        while n % d == 0 {
            match counts.last_mut() {
                Some(count) if factors.last() == Some(&d) => *count += 1,
                _ => {
                    factors.push(d);
                    counts.push(1);
                }
            }
            n /= d;
        }
        d += 1;
    }
    Ok((factors, counts))
}

/// The part of the volume of a cell that is sent to its neighbours, for cells of `cells`
/// and a cut-off (`comm_box_frac`).
#[must_use]
pub fn comm_box_frac(cells: [i32; 3], cutoff: f32, cell: &UnitCell) -> f32 {
    let mut nw = [0.0_f32; 3];
    for i in 0..3 {
        let bt = cell.box_size[i] * cell.skew_fac[i];
        nw[i] = cells[i] as f32 * cutoff / bt;
    }
    let pi = std::f64::consts::PI;
    let mut volume = 0.0_f32;
    for i in 0..3 {
        if cells[i] > 1 {
            volume += nw[i];
            for j in i + 1..3 {
                if cells[j] > 1 {
                    volume = (f64::from(volume) + f64::from(nw[i] * nw[j]) * pi / 4.0) as f32;
                    for k in j + 1..3 {
                        if cells[k] > 1 {
                            let more = f64::from(nw[i] * nw[j] * nw[k]) * pi / 6.0;
                            volume = (f64::from(volume) + more) as f32;
                        }
                    }
                }
            }
        }
    }
    volume
}

/// `inhomogeneous_z`: a slab, which is not cut along z.
fn inhomogeneous_z(ir: &InputRec) -> bool {
    (uses_pme(ir.coulombtype) || ir.coulombtype == COULOMB_EWALD)
        && ir.pbc_type == PBC_XYZ
        && ir.ewald_geometry == EWALD_3DC
}

/// `comm_pme_cost_vol`.
fn comm_pme_cost_vol(npme: i32, a: i32, b: i32, c: i32) -> f32 {
    let up = |n: i32| ((n + npme - 1) / npme) as f32;
    let mut volume = (npme - 1) as f32;
    volume *= npme as f32;
    volume *= up(a);
    volume *= up(b);
    volume *= c as f32;
    volume
}

/// Whether a PME grid can be shared by ranks in this way (`gmx_pme_check_restrictions` with
/// threads, without a card, and without errors).
#[must_use]
pub fn pme_grid_fits(order: i32, grid: [i32; 3], ranks_x: i32) -> bool {
    if order > PME_ORDER_MAX {
        return false;
    }
    let smallest = 2 * (order - 1);
    if grid.iter().any(|&n| n < smallest) {
        return false;
    }
    // Several pulses of communication are possible along y only.
    !(grid[0] < ranks_x * order && grid[0] != ranks_x * (order - 1))
}

fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// What the choice of a grid depends on.
#[derive(Debug, Clone, Copy)]
pub struct GridInput<'a> {
    /// The run parameters.
    pub ir: &'a InputRec,
    /// The box.
    pub box_: &'a Matrix3,
    /// The unit cell, without numbers of cells.
    pub cell: &'a UnitCell,
    /// Number of atoms.
    pub natoms: i64,
    /// The smallest allowed cell (`cellSizeLimit`).
    pub limit: f32,
    /// The largest distance of interactions between cells (`DDSystemInfo::cutoff`).
    pub cutoff: f32,
    /// Distances in bonded interactions per atom that need the periodic image, 0 when no
    /// bonded interaction crosses cells (`pbcdxr`).
    pub bonded_distances: f32,
    /// The ranks that do PME: those for PME only if there are any, else all, and 0 without
    /// PME.
    pub pme_ranks: i32,
}

/// The estimated cost of communication for a grid, or `None` if the grid is not possible
/// (`comm_cost_est`).
#[must_use]
pub fn communication_cost(input: &GridInput<'_>, nc: [i32; 3]) -> Option<f32> {
    let GridInput { ir, box_, cell, natoms, limit, cutoff, bonded_distances, pme_ranks } = *input;
    let mut npme = [1, 1, 1];
    // The cost of an image search relative to that of sending an atom.
    let (rect_factor, tric_factor) = (0.1_f32, 0.2_f32);

    if (ir.pbc_type == PBC_XY && ir.nwall < 2 && nc[2] > 1)
        || (ir.pbc_type == PBC_SCREW && (nc[0] == 1 || nc[1] > 1 || nc[2] > 1))
    {
        return None;
    }
    if inhomogeneous_z(ir) && nc[2] > 1 {
        return None;
    }
    // A triclinic box needs cells in the lower dimension, too.
    for i in 0..3 {
        for j in i + 1..cell.npbcdim {
            if (box_[j][i] != 0.0
                || ir.deform[j][i] != 0.0
                || (ir.epc != 0 && ir.compress[j][i] != 0.0))
                && nc[j] > 1
                && nc[i] == 1
            {
                return None;
            }
        }
    }
    let mut bt = [0.0_f32; 3];
    for i in 0..3 {
        bt[i] = cell.box_size[i] * cell.skew_fac[i];
        // Without periodicity two cells can have any size.
        if !(i >= cell.npbcdim && nc[i] <= 2) && bt[i] < nc[i] as f32 * limit {
            return None;
        }
        // The cut-off must fit in all cells but one.
        if i < cell.npbcdim && nc[i] > 1 && (nc[i] - 1) as f32 * bt[i] < nc[i] as f32 * cutoff {
            return None;
        }
    }
    if pme_ranks > 1 {
        if nc[0] == 1 && nc[1] > 1 {
            npme = [1, pme_ranks, 1];
        } else if nc[1] == 1 {
            npme = [pme_ranks, 1, 1];
        } else {
            // PME in pencils if its ranks are not a multiple of the cells along x.
            npme[0] = if pme_ranks % nc[0] == 0 { nc[0] } else { pme_ranks };
            npme[1] = pme_ranks / npme[0];
        }
    }
    if uses_pme(ir.coulombtype) || ir.vdwtype == VDW_PME {
        let along_x = if pme_ranks > 1 { npme[0] } else { nc[0] };
        if !pme_grid_fits(ir.pme_order, [ir.nkx, ir.nky, ir.nkz], along_x) {
            return None;
        }
    }
    // Of two dimensions that are nearly as long, the lower one gets more cells, so that the
    // choice does not depend on the rounding of the box.
    for i in 0..3 {
        for j in i + 1..3 {
            if f64::from((bt[j] - bt[i]).abs()) < 0.01 * f64::from(bt[i])
                && nc[j] > nc[i]
                && (pme_ranks <= 1
                    || !((i == 0 && j == 1 && nc[1] != npme[1])
                        || (i == 1 && j == 2 && npme[1] > 1)))
            {
                return None;
            }
        }
    }

    let volume = comm_box_frac(nc, cutoff, cell);
    let atoms = (3 * natoms) as f32;
    let mut pme = 0.0_f32;
    for i in 0..2 {
        // The largest part that PME has to send on.
        if nc[i] % npme[i] != 0 {
            let part: f32 = if nc[i] > npme[i] {
                if npme[i] == 2 { (1.0_f64 / 3.0) as f32 } else { 0.5 }
            } else {
                (1.0 - f64::from(gcd(nc[i], npme[i])) / f64::from(npme[i])) as f32
            };
            pme += atoms * part;
        }
        // The overlap of the grids.
        if npme[i] > 1 {
            let nk = if i == 0 { ir.nkx } else { ir.nky };
            let overlap = if nk % npme[i] == 0 { ir.pme_order - 1 } else { ir.pme_order };
            let mut more = npme[i] as f32;
            more *= overlap as f32;
            more *= ir.nkx as f32;
            more *= ir.nky as f32;
            more *= ir.nkz as f32;
            more /= nk as f32;
            pme += more;
        }
    }
    pme += comm_pme_cost_vol(npme[1], ir.nky, ir.nkz, ir.nkx);
    pme += comm_pme_cost_vol(npme[0], ir.nkx, ir.nky, ir.nkz);

    // Bonded interactions need the periodic image if some dimension has one cell.
    let mut images = 0.0_f32;
    if (nc[0] == 1 || nc[1] == 1) || (nc[2] == 1 && ir.pbc_type != PBC_XY) {
        let tilted = (cell.tric_dir[0] && nc[0] == 1) || (cell.tric_dir[1] && nc[1] == 1);
        images = bonded_distances * if tilted { tric_factor } else { rect_factor };
    }
    Some(atoms * (volume + images) + pme)
}

/// `assign_factors`: tries all ways to give the factors to the three dimensions.
fn assign_factors(
    input: &GridInput<'_>,
    factors: &[i32],
    counts: &[i32],
    trial: &mut [i32; 3],
    best: &mut [i32; 3],
) {
    let (Some(&factor), Some(&count)) = (factors.first(), counts.first()) else {
        // Not a cost that is not a number, as for a system without any extent.
        if let Some(cost) = communication_cost(input, *trial).filter(|c| *c >= 0.0)
            && (best[0] == 0 || communication_cost(input, *best).is_none_or(|b| cost < b))
        {
            *best = *trial;
        }
        return;
    };
    for x in (0..=count).rev() {
        (0..x).for_each(|_| trial[0] *= factor);
        for y in (0..=count - x).rev() {
            (0..y).for_each(|_| trial[1] *= factor);
            (0..count - x - y).for_each(|_| trial[2] *= factor);
            assign_factors(input, &factors[1..], &counts[1..], trial, best);
            (0..count - x - y).for_each(|_| trial[2] /= factor);
            (0..y).for_each(|_| trial[1] /= factor);
        }
        (0..x).for_each(|_| trial[0] /= factor);
    }
}

/// The best grid for `ranks` cells, all zero if there is none (`optimizeDDCells`). What
/// upstream writes to the log is added to `log`.
///
/// # Errors
/// `InvalidInput` unless `ranks` is positive.
pub fn optimize_cells(
    input: &GridInput<'_>,
    ranks: i32,
    log: &mut Vec<String>,
) -> GmxResult<[i32; 3]> {
    let (ir, cell) = (input.ir, input.cell);
    log.push(format!(
        "Optimizing the DD grid for {ranks} cells with a minimum initial size of {:.3} nm",
        input.limit
    ));
    if inhomogeneous_z(ir) {
        log.push(
            "Ewald_geometry=3dc: assuming inhomogeneous particle distribution in z, will not \
             decompose in z."
                .into(),
        );
    }
    if input.limit > 0.0 {
        let mut text = String::from("The maximum allowed number of cells is:");
        for (d, name) in ['X', 'Y', 'Z'].into_iter().enumerate() {
            let mut most = (cell.box_size[d] * cell.skew_fac[d] / input.limit) as i32;
            if d >= cell.npbcdim && most < 2 {
                most = 2;
            }
            if d == 2 && inhomogeneous_z(ir) {
                most = 1;
            }
            text.push_str(&format!(" {name} {most}"));
        }
        log.push(text);
    }
    let (factors, counts) = factorize(ranks)?;
    let (mut trial, mut best) = ([1, 1, 1], [0, 0, 0]);
    assign_factors(input, &factors, &counts, &mut trial, &mut best);
    Ok(best)
}

/// The smallest cell at the start, from that of the system (`getDDGridSetupCellSizeLimit`):
/// larger when cells or the box will change their size.
///
/// # Errors
/// `InvalidInput` for a scaling of 1 or more with load balancing.
pub fn cell_size_limit(
    load_balancing: bool,
    dlb_scale: f32,
    ir: &InputRec,
    system_limit: f32,
    ranks: i32,
    log: &mut Vec<String>,
) -> GmxResult<f32> {
    if ranks == 1 {
        return Ok(system_limit);
    }
    let mut limit = system_limit;
    if load_balancing {
        if dlb_scale >= 1.0 {
            return Err(GmxError::InvalidInput(
                "The value for option -dds should be smaller than 1".into(),
            ));
        }
        log.push(format!(
            "Scaling the initial minimum size with 1/{} (option -dds) = {}",
            format_general(f64::from(dlb_scale), 6, false),
            format_general(f64::from(1.0 / dlb_scale), 6, false)
        ));
        limit /= dlb_scale;
    } else if ir.epc != 0 {
        log.push(format!(
            "To account for pressure scaling, scaling the initial minimum size with {}",
            format_general(GRID_MARGIN_PRESSURE_SCALING, 6, false)
        ));
        limit = (f64::from(limit) * GRID_MARGIN_PRESSURE_SCALING) as f32;
    }
    Ok(limit)
}

/// The dimensions with more than one cell, in the order of the decomposition, and their
/// number (`set_dd_dim`). Without any the first entry is x.
#[must_use]
pub fn dimensions(cells: [i32; 3], order_zyx: bool) -> (usize, [usize; 3]) {
    let mut dims = [0; 3];
    let mut n = 0;
    let order = if order_zyx { [2, 1, 0] } else { [0, 1, 2] };
    for dim in order {
        if cells[dim] > 1 {
            dims[n] = dim;
            n += 1;
        }
    }
    (n, dims)
}

/// The number of distances in bonded interactions that are computed without and with vector
/// code, which is roughly their cost (`count_bonded_distances` for the Verlet scheme and a
/// build with vector code).
#[must_use]
pub fn count_bonded_distances(mtop: &Mtop, ir: &InputRec) -> (f64, f64) {
    // The vector versions compute no energies and no shift forces.
    let setting = |key: &str| match ir.params.get_path(&["output-control", key]) {
        Some(KvtValue::Int(n)) => Some(*n),
        _ => None,
    };
    let every = setting("nstcalcenergy").unwrap_or(0);
    let mut plain_part = if every > 0 { 1.0 / f64::from(every) } else { 0.0 };
    if ir.epc != 0 && 1.0 / f64::from(ir.nstpcouple) > plain_part {
        plain_part = 1.0 / f64::from(ir.nstpcouple);
    }
    let (mut plain, mut vector) = (0.0_f64, 0.0_f64);
    for block in &mtop.molblock {
        let Some(molecule) = mtop.moltype.get(block.type_ as usize) else { continue };
        for &ftype in &ALL_INTERACTION_FUNCTIONS {
            if !ftype.is(category::BONDED_FORCE) {
                continue;
            }
            let atoms = ftype.num_atoms() as i32;
            let between = f64::from(atoms - 1);
            let (in_plain, in_vector) = match ftype {
                F::PositionRestraints | F::FlatBottomedPositionRestraints => (1.0, 0.0),
                F::ConnectBonds => (0.0, 0.0),
                F::Angles
                | F::ProperDihedrals
                | F::RyckaertBellemansDihedrals
                | F::LennardJones14 => (plain_part * between, (1.0 - plain_part) * between),
                _ => (between, 0.0),
            };
            let bonds = block.nmol.wrapping_mul(molecule.ilist[ftype].len() as i32) / (1 + atoms);
            plain += f64::from(bonds) * in_plain;
            vector += f64::from(bonds) * in_vector;
        }
    }
    (plain, vector)
}
