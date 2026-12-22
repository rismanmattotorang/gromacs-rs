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
// Ported from: src/gromacs/mdlib/wall.cpp @ ee69e670

//! The Lennard-Jones interaction of atoms with walls at `z = 0` and at the height of the box
//! (`do_walls`), and the files with its tables (`make_wall_tables`).
//!
//! An atom beyond a wall is an error unless `wall_r_linpot` is positive: then the potential goes
//! on as a line from that distance. The virial of a wall has its force act at the distance from
//! the wall, or at `wall_r_linpot` when that is larger. The linear part of the energy of perturbed
//! atoms has the weight of each state twice, as upstream (F-132).
//!
//! Upstream looks up a distance that is not a number outside a table; here it is an error.

use std::f64::consts::PI;

use gmx_bonded::table_files::{TableReport, WallTable};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::tpr::InputRec;
use gmx_topology::Mtop;
use gmx_topology::mtop::AtomGroupType;

use crate::leapfrog::bad;

const NINE_THREE: i32 = 0;
const TEN_FOUR: i32 = 1;
const TABLE: i32 = 2;
const TWELVE_SIX: i32 = 3;

/// How the potential depends on the distance (`WallType`).
#[derive(Debug, Clone, PartialEq)]
enum Form {
    /// Integrated over the volume behind the wall.
    NineThree,
    /// Integrated over the surface of the wall.
    TenFour,
    TwelveSix,
    /// A table for each energy group.
    Tables(Vec<WallTable>),
}

#[derive(Debug, Clone, PartialEq)]
struct Wall {
    form: Form,
    /// Factors of the dispersion and the repulsion.
    factors: [f32; 2],
    /// C6 and C12 with each type of atoms.
    parameters: Vec<[f32; 2]>,
}

/// The walls of a system.
#[derive(Debug, Clone, PartialEq)]
pub struct Walls {
    walls: Vec<Wall>,
    linear_below: f32,
}

/// What the energies and forces are added to.
#[derive(Debug)]
pub struct WallOutput<'a> {
    /// Lennard-Jones energies between groups, those of the walls being the last ones.
    pub energies: &'a mut [f32],
    /// Number of energy groups.
    pub num_groups: usize,
    /// The forces.
    pub f: &'a mut [RVec],
}

fn num_walls(ir: &InputRec) -> usize {
    usize::try_from(ir.nwall).unwrap_or(0).min(2)
}

impl Walls {
    /// `None` without walls. `nbfp` has the parameters of all pairs of types, with the factors
    /// 6 and 12, and `tables` one for each wall and energy group of atoms if the run needs them.
    ///
    /// # Errors
    /// `InvalidInput` for a missing table, a type or form that does not exist, and when there
    /// are no energy groups but those of the walls.
    pub fn new(
        ir: &InputRec,
        nbfp: &[f32],
        num_types: usize,
        num_groups: usize,
        tables: Vec<Vec<WallTable>>,
    ) -> GmxResult<Option<Self>> {
        let n = num_walls(ir);
        if n == 0 {
            return Ok(None);
        }
        if num_groups <= n {
            return Err(bad("the walls need energy groups of their own"));
        }
        let mut tables = tables.into_iter();
        let mut walls = Vec::with_capacity(n);
        for w in 0..n {
            let density = f64::from(ir.wall_density[w]);
            let (form, factors) = match ir.wall_type {
                NINE_THREE => (Form::NineThree, [density * PI / 6.0, density * PI / 45.0]),
                TEN_FOUR => (Form::TenFour, [density * PI / 2.0, density * PI / 5.0]),
                TWELVE_SIX => (Form::TwelveSix, [1.0; 2]),
                TABLE => {
                    let tables = tables.next().filter(|t| t.len() == num_groups - n);
                    let tables = tables.ok_or_else(|| {
                        bad("the interaction with walls needs a table for each energy group")
                    })?;
                    (Form::Tables(tables), [1.0; 2])
                }
                other => return Err(bad(&format!("wall type {other}"))),
            };
            let row = usize::try_from(ir.wall_atomtype[w]).ok().filter(|&t| t < num_types);
            let row = row.ok_or_else(|| bad("a wall has an unknown type of atoms"))?;
            let parameters = nbfp[2 * num_types * row..][..2 * num_types]
                .chunks_exact(2)
                .map(|c| [c[0] * (1.0_f64 / 6.0) as f32, c[1] * (1.0_f64 / 12.0) as f32])
                .collect();
            walls.push(Wall { form, factors: factors.map(|f| f as f32), parameters });
        }
        Ok(Some(Self { walls, linear_below: ir.wall_r_linpot }))
    }

    /// Adds the interactions of all atoms (`do_walls`). `types` are those in state A, and with
    /// perturbed atoms in state B, and `lambda` that of the Lennard-Jones interactions. Returns
    /// the component of the virial along z and dV/dλ.
    ///
    /// # Errors
    /// `SimulationInstability` for an atom beyond a wall, unless the potential goes on there, and
    /// `InvalidInput` when the numbers of atoms, types or groups contradict each other.
    pub fn calculate(
        &self,
        b: &Matrix3,
        x: &[RVec],
        types: (&[u32], Option<&[u32]>),
        lambda: f32,
        energy_group: &[u16],
        out: WallOutput<'_>,
    ) -> GmxResult<(f32, f32)> {
        let WallOutput { energies, num_groups, f } = out;
        let n = x.len();
        let known = |types: &[u32]| {
            let last = types.iter().max().map_or(0, |&t| t as usize);
            types.len() == n && (n == 0 || self.walls.iter().all(|w| last < w.parameters.len()))
        };
        if !(known(types.0) && types.1.is_none_or(known) && energy_group.len() == n)
            || f.len() != n
            || energies.len() != num_groups * num_groups
            || energy_group.iter().any(|&g| usize::from(g) + self.walls.len() >= num_groups)
        {
            return Err(bad("walls: the numbers of atoms, types or groups differ"));
        }
        let states = match types {
            (a, None) => vec![(a, 1.0, 0.0)],
            (a, Some(b)) => vec![(a, 1.0 - lambda, -1.0), (b, lambda, 1.0)],
        };
        let mut sum_rf = 0.0_f64;
        let mut dvdl = 0.0_f32;
        for (types, weight, sign) in states {
            let mut v_state = 0.0_f32;
            for (i, (x, &t)) in x.iter().zip(types).enumerate() {
                for (w, wall) in self.walls.iter().enumerate() {
                    let [cd, cr] = wall.parameters[t as usize];
                    if cd == 0.0 && cr == 0.0 {
                        continue;
                    }
                    let group = usize::from(energy_group[i]);
                    let distance = if w == 0 { x[2] } else { b[2][2] - x[2] };
                    let inside = distance < self.linear_below;
                    let r = if inside { self.linear_below } else { distance };
                    if r <= 0.0 {
                        return Err(GmxError::SimulationInstability(format!(
                            "An atom is beyond the wall: coordinates {:.6} {:.6} {:.6}, distance \
                             {r:.6}\nYou might want to use the mdp option wall_r_linpot",
                            x[0], x[1], x[2]
                        )));
                    }
                    let (mut v, mut force) = wall.interaction(r, [cd, cr], weight, group)?;
                    if inside {
                        v += (self.linear_below - distance) * force;
                    }
                    sum_rf += f64::from(r * force);
                    if w == 1 {
                        force = -force;
                    }
                    energies[group * num_groups + num_groups - self.walls.len() + w] += weight * v;
                    v_state += v;
                    f[i][2] += force;
                }
            }
            dvdl += sign * v_state;
        }
        Ok(((-0.5 * sum_rf) as f32, dvdl))
    }
}

impl Wall {
    /// The potential at the distance `r`, and `weight` times the force away from the wall.
    fn interaction(
        &self,
        r: f32,
        [cd, cr]: [f32; 2],
        weight: f32,
        group: usize,
    ) -> GmxResult<(f32, f32)> {
        let [fac_d, fac_r] = self.factors;
        let r1 = 1.0 / r;
        let r2 = r1 * r1;
        let r4 = r2 * r2;
        Ok(match &self.form {
            Form::NineThree => {
                let vd = fac_d * cd * r2 * r1;
                let vr = fac_r * cr * r4 * r4 * r1;
                (vr - vd, weight * (9.0 * vr - 3.0 * vd) * r1)
            }
            Form::TenFour => {
                let vd = fac_d * cd * r4;
                let vr = fac_r * cr * r4 * r4 * r2;
                (vr - vd, weight * (10.0 * vr - 4.0 * vd) * r1)
            }
            Form::TwelveSix => {
                let vd = cd * r4 * r2;
                let vr = cr * r4 * r4 * r4;
                (vr - vd, weight * (12.0 * vr - 6.0 * vd) * r1)
            }
            Form::Tables(tables) => {
                if r.is_nan() {
                    return Err(GmxError::SimulationInstability(
                        "the distance of an atom from a wall is not a number".to_owned(),
                    ));
                }
                let (v, force) = table_force(&tables[group], r, cd, cr);
                (v, force * weight)
            }
        })
    }
}

/// `tableForce`
fn table_force(table: &WallTable, r: f32, cd: f32, cr: f32) -> (f32, f32) {
    let Some((points, eps)) = table.point(r) else { return (0.0, 0.0) };
    let eps2 = eps * eps;
    let [(vd, fd), (vr, fr)] = [(points[0], 6.0 * cd), (points[1], 12.0 * cr)].map(
        |([yt, ft, geps, heps2], c): ([f32; 4], f32)| {
            let (geps, heps2) = (geps * eps, heps2 * eps2);
            let fp = ft + geps + heps2;
            let v = yt + fp * eps;
            let f = (f64::from(fp + geps) + 2.0 * f64::from(heps2)) as f32;
            (c * v, c * f)
        },
    );
    (vd + vr, -(fd + fr) * table.scale)
}

/// Reads the tables of the interaction with walls if the run needs them (`make_wall_tables`):
/// for each wall and energy group of atoms the file with the names of both behind that of
/// `base`, which ends in `.xvg`. `read` gives the rows of a file.
///
/// # Errors
/// `InvalidInput` when the groups contradict the walls, and errors of `read` and of
/// [`WallTable::from_rows`].
pub fn read_wall_tables(
    ir: &InputRec,
    mtop: &Mtop,
    base: &str,
    mut read: impl FnMut(&str) -> GmxResult<Vec<Vec<f64>>>,
) -> GmxResult<(Vec<Vec<WallTable>>, Vec<TableReport>)> {
    let n = num_walls(ir);
    if n == 0 || ir.wall_type != TABLE {
        return Ok(Default::default());
    }
    let names = mtop.groups.groups[AtomGroupType::EnergyOutput as usize]
        .iter()
        .map(|&g| usize::try_from(g).ok().and_then(|g| mtop.groups.group_names.get(g)))
        .collect::<Option<Vec<_>>>();
    let names = names.filter(|names| names.len() > n);
    let names = names.ok_or_else(|| bad("the walls need energy groups of their own"))?;
    let (groups, walls) = names.split_at(names.len() - n);
    let stem = base.strip_suffix(".xvg").unwrap_or(base);
    let mut reports = Vec::new();
    let tables = walls
        .iter()
        .map(|wall| {
            let of_group = |group: &&String| {
                let file = format!("{stem}_{group}_{wall}.xvg");
                let (table, report) = WallTable::from_rows(&read(&file)?, &file)?;
                reports.push(report);
                Ok(table)
            };
            groups.iter().map(of_group).collect()
        })
        .collect::<GmxResult<_>>()?;
    Ok((tables, reports))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    // `differential_walls.rs` in gmx-oracle has the numbers of upstream.
    use super::*;

    const BOX: Matrix3 = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]];
    /// Two types of atoms.
    const NBFP: [f32; 8] = [0.02, 3e-5, 0.03, 2e-5, 0.03, 2e-5, 0.05, 9e-5];

    fn input(wall_type: i32) -> InputRec {
        InputRec {
            nwall: 2,
            wall_type,
            wall_atomtype: [0, 1],
            wall_density: [60.0, 80.0],
            wall_r_linpot: 0.25,
            ..InputRec::default()
        }
    }

    fn table() -> WallTable {
        let rows: Vec<Vec<f64>> = (0..400)
            .map(|i| f64::from(i) * 0.01)
            .map(|r| {
                let (d, c) = ((r + 0.2).powi(-3), (r + 0.2).powi(-9));
                vec![r, 0.0, 0.0, -d, -3.0 * d / (r + 0.2), c, 9.0 * c / (r + 0.2)]
            })
            .collect();
        WallTable::from_rows(&rows, "wall").unwrap().0
    }

    fn walls(wall_type: i32) -> Walls {
        let tables = if wall_type == TABLE { vec![vec![table()]; 2] } else { Vec::new() };
        Walls::new(&input(wall_type), &NBFP, 2, 3, tables).unwrap().unwrap()
    }

    /// Energy, force along z, virial and dV/dλ of an atom at the height `z`.
    fn atom(walls: &Walls, z: f32, state_b: Option<u32>, lambda: f32) -> GmxResult<[f32; 4]> {
        let (mut energies, mut f) = ([0.0; 9], [[0.0; 3]]);
        let out = WallOutput { energies: &mut energies, num_groups: 3, f: &mut f };
        let b = state_b.map(|t| [t]);
        let types = (&[0][..], b.as_ref().map(|t| &t[..]));
        let (virial, dvdl) = walls.calculate(&BOX, &[[1.0, 2.0, z]], types, lambda, &[0], out)?;
        assert_eq!(energies[0], 0.0);
        assert_eq!(energies[3..], [0.0; 6]);
        assert_eq!(f[0][..2], [0.0; 2]);
        Ok([energies[1] + energies[2], f[0][2], virial, dvdl])
    }

    #[test]
    fn forces_and_slopes_are_derivatives_of_the_energy() {
        for wall_type in 0..4 {
            let walls = walls(wall_type);
            for (z, b) in
                [(0.15_f32, None), (0.3, Some(1)), (0.6, Some(1)), (3.5, Some(1)), (3.9, None)]
            {
                let h = 2e-3;
                let energy = |z, lambda| atom(&walls, z, b, lambda).unwrap()[0];
                let [_, f, virial, dvdl] = atom(&walls, z, b, 0.3).unwrap();
                let slope = -(energy(z + h, 0.3) - energy(z - h, 0.3)) / (2.0 * h);
                assert!((f - slope).abs() < 0.01 * f.abs() + 0.01, "{wall_type} {z}: {f} {slope}");
                let slope = energy(z, 1.0) - energy(z, 0.0);
                assert!(
                    (dvdl - slope).abs() <= 1e-3 * slope.abs(),
                    "{wall_type} {z}: {dvdl} {slope}"
                );
                // Nearly all of the force is that of the wall nearby.
                let r = if z < 2.0 { z } else { 4.0 - z };
                let expected = -0.5 * r.max(0.25) * f.abs() * f.signum() * (2.0 - z).signum();
                assert!(
                    (virial - expected).abs() < 0.03 * expected.abs() + 0.03,
                    "{virial} {expected}"
                );
            }
        }
    }

    /// The linear part of the energy has the weight of a state twice (F-132).
    #[test]
    fn the_linear_part_of_perturbed_atoms_is_that_of_upstream() {
        let walls = walls(0);
        let energy = |lambda| atom(&walls, 0.15, Some(0), lambda).unwrap()[0];
        let at_limit = atom(&walls, 0.25, None, 0.0).unwrap()[0];
        let linear = energy(0.0) - at_limit;
        assert!((energy(0.5) - (at_limit + 0.5 * linear)).abs() < 1e-3 * linear.abs());
        let forces = [0.0, 0.5].map(|l| atom(&walls, 0.15, Some(0), l).unwrap()[1]);
        assert!((forces[0] - forces[1]).abs() < 1e-5 * forces[0].abs());
    }

    #[test]
    fn atoms_beyond_a_wall_need_a_linear_potential() {
        for wall_type in 0..4 {
            let mut walls = walls(wall_type);
            assert!(atom(&walls, -0.1, None, 0.0).is_ok());
            walls.linear_below = -1.0;
            for z in [-0.1, 0.0, 4.0, 4.1] {
                let error = atom(&walls, z, None, 0.0).unwrap_err().to_string();
                assert!(error.contains("beyond the wall"), "{error}");
            }
        }
        assert!(atom(&walls(TABLE), f32::NAN, None, 0.0).is_err());
    }

    #[test]
    fn walls_that_make_no_sense_are_refused() {
        let new = |ir: &InputRec, groups| Walls::new(ir, &NBFP, 2, groups, Vec::new());
        assert!(new(&InputRec::default(), 1).unwrap().is_none());
        assert!(new(&input(0), 3).is_ok());
        assert!(new(&input(0), 2).is_err());
        assert!(new(&input(TABLE), 3).is_err());
        assert!(new(&input(4), 3).is_err());
        for t in [-1, 2] {
            assert!(new(&InputRec { wall_atomtype: [0, t], ..input(0) }, 3).is_err());
        }
        let walls = walls(0);
        let refused = |types: &[u32], group: &[u16]| {
            let (mut energies, mut f) = ([0.0; 9], [[0.0; 3]]);
            let out = WallOutput { energies: &mut energies, num_groups: 3, f: &mut f };
            walls.calculate(&BOX, &[[1.0; 3]], (types, None), 0.0, group, out).is_err()
        };
        assert!(!refused(&[1], &[0]));
        assert!(refused(&[2], &[0]) && refused(&[0], &[1]) && refused(&[], &[0]));
    }
}
