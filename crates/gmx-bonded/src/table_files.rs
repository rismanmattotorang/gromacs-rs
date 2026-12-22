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
// Ported from: src/gromacs/mdlib/forcerec.cpp @ ee69e670
// Ported from: src/gromacs/tables/forcetable.cpp @ ee69e670

//! Tables of bonded interactions from the files that `mdrun -tableb` names
//! (`make_bonded_tables`, `make_bonded_table`), and those of the interaction with walls
//! (`make_tables`, `make_wall_tables`).
//!
//! A file has the coordinate, the potential and the force, or a force that is zero everywhere,
//! which is then computed from the potential with cubic splines. Angles and dihedrals are in
//! degrees. Files for walls have the potential and force of the charges, the dispersion and
//! the repulsion; those of the charges are not used.
//!
//! Upstream looks at any file; here one whose first coordinates do not grow is an error, as
//! nothing can be looked up in it.

use std::collections::BTreeSet;

use gmx_core::units::{DEG2RAD, RAD2DEG};
use gmx_core::{GmxError, GmxResult};
use gmx_topology::{IParams, InteractionFunction as F, Mtop};

use crate::tab::{BondedTable, BondedTables};

/// Tables are found by their number, so that a large one needs much memory.
const LARGEST_NUMBER: usize = 1 << 20;

/// The interactions that a table is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableKind {
    /// Distances in nm.
    Bond,
    /// Angles from 0 to 180 degrees.
    Angle,
    /// Dihedrals from -180 to 180 degrees.
    Dihedral,
    /// Distances from a wall in nm.
    Wall,
}

/// What is worth telling about a table.
#[derive(Debug, Clone, PartialEq)]
pub struct TableReport {
    /// The file.
    pub file: String,
    /// The interactions.
    pub kind: TableKind,
    /// Number of points in the file.
    pub points: usize,
    /// Points per nm or degree.
    pub scale: f64,
    /// For each potential whose forces were computed, which can be only one unless the table is
    /// for walls: its number, the first and last coordinate of the range, and whether the third
    /// derivative was fitted at its end, or the force is zero there.
    pub forces_made: Vec<(usize, f64, f64, bool)>,
    /// For each potential that the forces do not belong to: its number, how many points are not
    /// zero, and their mean deviation in percent.
    pub deviation: Vec<(usize, usize, i64)>,
    /// The table is zero everywhere.
    pub all_zero: bool,
}

fn invalid(m: String) -> GmxError {
    GmxError::InvalidInput(m)
}

/// `spline_forces` with a fit of the third derivative at the start, and with `fit_end` also at
/// the end, where the force is zero otherwise.
fn spline_forces(h: f64, v: &[f64], fit_end: bool, f: &mut [f64]) -> GmxResult<()> {
    let nx = v.len();
    if nx < 4 {
        return Err(invalid(format!(
            "Can not generate splines with third derivative boundary conditions with less than 4 \
             ({nx}) points"
        )));
    }
    let v3 = v[3] - 3.0 * v[2] + 3.0 * v[1] - v[0];
    let b_s = 2.0 * (v[1] - v[0]) + v3 / 6.0;
    let (b_e, end) = if fit_end {
        let v3 = v[nx - 1] - 3.0 * v[nx - 2] + 3.0 * v[nx - 3] - v[nx - 4];
        (2.0 * (v[nx - 1] - v[nx - 2]) + v3 / 6.0, nx)
    } else {
        (3.0 * (v[nx - 1] - v[nx - 3]) + f[nx - 1] * h, nx - 1)
    };
    let mut gamma = vec![0.0; nx];
    let mut beta = 1.0;
    f[0] = b_s / beta;
    for i in 1..end {
        gamma[i] = 1.0 / beta;
        beta = 4.0 - gamma[i];
        // The last of these is replaced below; upstream reads behind the end of the potential
        // for it.
        let after = v.get(i + 1).copied().unwrap_or(0.0);
        let b = 3.0 * (after - v[i - 1]);
        f[i] = (b - f[i - 1]) / beta;
    }
    gamma[end - 1] = 1.0 / beta;
    beta = if fit_end { 1.0 } else { 4.0 } - gamma[end - 1];
    f[end - 1] = (b_e - f[end - 2]) / beta;
    for i in (0..end - 1).rev() {
        f[i] -= gamma[i + 1] * f[i + 1];
    }
    for f in &mut f[..end] {
        *f = -*f / h;
    }
    Ok(())
}

/// `set_forces`: computes the forces between the zeros at the ends of a potential. Returns the
/// range and whether the third derivative was fitted at its end.
fn set_forces(h: f64, v: &[f64], f: &mut [f64]) -> GmxResult<(usize, usize, bool)> {
    let nx = v.len();
    let start = v.iter().position(|&v| v != 0.0).unwrap_or(0);
    let mut end = v.iter().rposition(|&v| v != 0.0).map_or(nx, |last| last + 1);
    // Up to two points from the end the range is that of the table.
    end = if end > nx - 2 { nx } else { end + 1 };
    spline_forces(h, &v[start..end], end == nx, &mut f[start..end])?;
    Ok((start, end, end == nx))
}

/// `copy2table` for a table of its own.
fn spline_table(x: &[f64], v: &[f64], f: &[f64]) -> Vec<f32> {
    spline_points(x, v, f).flatten().map(|c| c as f32).collect()
}

/// The numbers of each point of a table (`copy2table`).
fn spline_points(x: &[f64], v: &[f64], f: &[f64]) -> impl Iterator<Item = [f64; 4]> {
    let n = x.len();
    let mut h = 0.0;
    (0..n).map(move |i| {
        let g_h = if i + 1 < n {
            h = x[i + 1] - x[i];
            [
                3.0 * (v[i + 1] - v[i]) + (f[i + 1] + 2.0 * f[i]) * h,
                -2.0 * (v[i + 1] - v[i]) - (f[i + 1] + f[i]) * h,
            ]
        } else {
            // Rounding of an angle can lead there.
            [0.0; 2]
        };
        [v[i], -f[i] * h, g_h[0], g_h[1]]
    })
}

/// What a file has: the coordinates, the potentials with their forces, and the scale.
struct Columns {
    x: Vec<f64>,
    tables: Vec<[Vec<f64>; 2]>,
    scale: f64,
}

/// `read_tables`
fn read_columns(
    kind: TableKind,
    rows: &[Vec<f64>],
    file: &str,
) -> GmxResult<(Columns, TableReport)> {
    let num_tables = if kind == TableKind::Wall { 3 } else { 1 };
    let (columns, wanted) = (rows.first().map_or(0, Vec::len), 2 * num_tables + 1);
    if columns != wanted || rows.iter().any(|r| r.len() != wanted) {
        return Err(invalid(format!(
            "Trying to read file {file}, but nr columns = {columns}, should be {wanted}"
        )));
    }
    let column = |k: usize| rows.iter().map(|r| r[k]).collect::<Vec<f64>>();
    let x = column(0);
    let nx = x.len();
    let (first, last) = (x[0], x[nx - 1]);
    let start = if kind == TableKind::Dihedral { -180.0 } else { 0.0 };
    if matches!(kind, TableKind::Bond | TableKind::Wall) {
        if first != 0.0 {
            return Err(invalid(format!(
                "The first distance in file {file} is {first:.6} nm instead of 0.000000 nm"
            )));
        }
    } else if first != start || last != 180.0 {
        return Err(invalid(format!(
            "The angles in file {file} should go from {start:.6} to 180.000000 instead of \
             {first:.6} to {last:.6}"
        )));
    }
    let scale = (nx - 1) as f64 / (last - first);
    if !(scale.is_finite() && scale > 0.0) {
        return Err(invalid(format!("The x values in table file '{file}' do not grow")));
    }
    for (i, &[a, b, c]) in x.windows(3).filter_map(<[f64]>::first_chunk).enumerate() {
        let (dx0, dx1) = (b - a, c - b);
        if (dx1 - dx0).abs() >= 0.005 * (dx0.abs() + dx1.abs()) {
            // The points before are looked at first.
            check_range(&rows[..i + 2], 1, file)?;
            return Err(invalid(format!(
                "In table file '{file}' the x values are not equally spaced: {a:.6} {b:.6} {c:.6}"
            )));
        }
    }
    check_range(rows, num_tables, file)?;
    let mut report = TableReport {
        file: file.to_owned(),
        kind,
        points: nx,
        scale,
        forces_made: Vec::new(),
        deviation: Vec::new(),
        all_zero: rows.iter().all(|r| r[1..].iter().all(|&v| v == 0.0)),
    };
    let mut tables = Vec::with_capacity(num_tables);
    for k in 0..num_tables {
        let (v, mut f) = (column(1 + 2 * k), column(2 + 2 * k));
        if v.iter().any(|&v| v != 0.0) && f.iter().all(|&f| f == 0.0) {
            if kind == TableKind::Dihedral {
                return Err(invalid(
                    "Force generation for dihedral tables is not (yet) implemented".to_owned(),
                ));
            }
            let h = 1.0 / scale;
            let (start, end, fitted) = set_forces(h, &v, &mut f)?;
            report.forces_made.push((k, start as f64 * h, (end - 1) as f64 * h, fitted));
        } else if let Some((n, mean)) = deviation(&v, &f, scale).filter(|&(_, mean)| mean > 0.2) {
            // Halves are rounded away from zero.
            report.deviation.push((k, n, (100.0 * mean).round() as i64));
        }
        tables.push([v, f]);
    }
    Ok((Columns { x, tables, scale }, report))
}

/// Refuses values that are too large in the first `num_tables` potentials and their forces. Not
/// a number is no value either.
fn check_range(rows: &[Vec<f64>], num_tables: usize, file: &str) -> GmxResult<()> {
    const LARGEST: f64 = 0.01 * f32::MAX as f64;
    for k in 0..num_tables {
        for row in rows {
            for (what, value) in [("potential", row[1 + 2 * k]), ("force", row[2 + 2 * k])] {
                if value.is_nan() || value.abs() > LARGEST {
                    return Err(invalid(format!(
                        "Out of range {what} value {value} in file '{file}'"
                    )));
                }
            }
        }
    }
    Ok(())
}

impl BondedTable {
    /// Makes a table from the rows of a file (`make_bonded_table`). `file` is its name for
    /// messages.
    ///
    /// # Errors
    /// `InvalidInput` if the file does not have three columns, the coordinates are not those of
    /// `kind` or not equally spaced, values are too large, or forces are missing and cannot be
    /// computed, and for the kind of walls.
    pub fn from_rows(
        kind: TableKind,
        rows: &[Vec<f64>],
        file: &str,
    ) -> GmxResult<(Self, TableReport)> {
        if kind == TableKind::Wall {
            return Err(invalid(format!("the table {file} is for a wall, not for bonds")));
        }
        let (Columns { mut x, mut tables, mut scale }, report) = read_columns(kind, rows, file)?;
        let [v, f] = &mut tables[0];
        if kind != TableKind::Bond {
            x.iter_mut().for_each(|x| *x *= DEG2RAD);
            f.iter_mut().for_each(|f| *f *= RAD2DEG);
            scale *= RAD2DEG;
        }
        Ok((Self { n: x.len(), scale: scale as f32, data: spline_table(&x, v, f) }, report))
    }
}

/// The dispersion and repulsion of a wall as functions of the distance.
#[derive(Debug, Clone, PartialEq)]
pub struct WallTable {
    /// Points per nm.
    pub scale: f32,
    /// Eight numbers per point: value and derivatives of the dispersion and of the repulsion,
    /// with the factors 1/6 and 1/12.
    pub data: Vec<f32>,
}

impl WallTable {
    /// Makes a table from the rows of a file (`make_tables` with `GMX_MAKETABLES_FORCEUSER`).
    /// `file` is its name for messages.
    ///
    /// # Errors
    /// As [`BondedTable::from_rows`], for seven columns.
    pub fn from_rows(rows: &[Vec<f64>], file: &str) -> GmxResult<(Self, TableReport)> {
        let (Columns { x, tables, scale }, report) = read_columns(TableKind::Wall, rows, file)?;
        let mut data = vec![0.0; 8 * x.len()];
        for (k, factor) in [(0, 1.0 / 6.0), (1, 1.0 / 12.0)] {
            let [v, f] = &tables[k + 1];
            for (i, point) in spline_points(&x, v, f).enumerate() {
                let factor = f64::from(factor as f32);
                let to = &mut data[8 * i + 4 * k..][..4];
                to.iter_mut().zip(point).for_each(|(to, c)| *to = (factor * c) as f32);
            }
        }
        Ok((Self { scale: scale as f32, data }, report))
    }

    /// The four numbers of the dispersion and of the repulsion at the point below the distance
    /// `r`, and the fraction of the interval; `None` beyond the table.
    #[must_use]
    pub fn point(&self, r: f32) -> Option<([[f32; 4]; 2], f32)> {
        let rt = r * self.scale;
        // Not a number becomes 0, and the fraction stays what it was.
        let n = rt as usize;
        let (dispersion, rest) = self.data.get(n.checked_mul(8)?..)?.split_first_chunk()?;
        Some(([*dispersion, *rest.first_chunk()?], rt - n as f32))
    }
}

/// Mean deviation of the forces from the differences of the potential, and the number of points
/// that it is over.
fn deviation(v: &[f64], f: &[f64], scale: f64) -> Option<(usize, f64)> {
    let (mut sum, mut n) = (0.0, 0);
    for (v, &f) in v.windows(3).zip(&f[1..]) {
        if v[0] != 0.0 && v[2] != 0.0 && f != 0.0 {
            let numerical = -(v[2] - v[0]) * 0.5 * scale;
            if f + numerical != 0.0 {
                sum += (2.0 * (f - numerical) / (f + numerical)).abs();
            }
            n += 1;
        }
    }
    (n > 0).then(|| (n, sum / n as f64))
}

/// Makes the tables that the bonded interactions of a system need (`make_bonded_tables`): of
/// `files`, the first whose name ends in `_b`, `_a` or `_d`, the number of the table and
/// `.xvg`. `read` gives the rows of a file.
///
/// # Errors
/// `InvalidInput` for a table without a file or with a negative number, and errors of `read`
/// and of [`BondedTable::from_rows`].
pub fn read_bonded_tables(
    mtop: &Mtop,
    files: &[String],
    mut read: impl FnMut(&str) -> GmxResult<Vec<Vec<f64>>>,
) -> GmxResult<(BondedTables, Vec<TableReport>)> {
    let mut out = BondedTables::default();
    let mut reports = Vec::new();
    for (kind, letter, ftypes) in [
        (TableKind::Bond, 'b', &[F::TabulatedBonds, F::TabulatedBondsNoCoupling][..]),
        (TableKind::Angle, 'a', &[F::TabulatedAngles]),
        (TableKind::Dihedral, 'd', &[F::TabulatedDihedrals]),
    ] {
        let mut used = BTreeSet::new();
        for &ftype in ftypes {
            let stride = 1 + ftype.num_atoms();
            for i in mtop.moltype.iter().flat_map(|m| m.ilist[ftype].iatoms.chunks(stride)) {
                let parameters =
                    usize::try_from(i[0]).ok().and_then(|t| mtop.ffparams.iparams.get(t));
                let Some(IParams::Tabulated { table, .. }) = parameters else {
                    return Err(invalid("a tabulated interaction without a table".to_owned()));
                };
                used.insert(usize::try_from(*table).map_err(|_| {
                    invalid(format!("A bonded table number is smaller than 0: {table}"))
                })?);
            }
        }
        let tables = match kind {
            TableKind::Bond | TableKind::Wall => &mut out.bond,
            TableKind::Angle => &mut out.angle,
            TableKind::Dihedral => &mut out.dihedral,
        };
        for number in used {
            let ending = format!("_{letter}{number}.xvg");
            let Some(file) = files.iter().find(|f| f.ends_with(&ending)) else {
                let names: Vec<&str> = ftypes.iter().map(|f| f.info().long_name).collect();
                return Err(invalid(format!(
                    "Tabulated interaction of type '{}' with index {number} cannot be used because \
                     no table file whose name matched '{ending}' was passed via the gmx mdrun \
                     -tableb command-line option.",
                    names.join("' or '")
                )));
            };
            if number > LARGEST_NUMBER {
                return Err(invalid(format!("bonded table number {number}")));
            }
            let (table, report) = BondedTable::from_rows(kind, &read(file)?, file)?;
            tables.resize(number + 1, BondedTable::default());
            tables[number] = table;
            reports.push(report);
        }
    }
    Ok((out, reports))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    // `differential_table.rs` in gmx-oracle has the tables themselves.
    use super::*;
    use gmx_topology::MolType;

    fn system(ftype: F, numbers: &[i32]) -> Mtop {
        let mut mtop = Mtop::default();
        let mut molecule = MolType::default();
        for (i, &table) in numbers.iter().enumerate() {
            mtop.ffparams.functype.push(ftype);
            mtop.ffparams.iparams.push(IParams::Tabulated { table, k_a: 1.0, k_b: 1.0 });
            let list = &mut molecule.ilist[ftype].iatoms;
            list.push(i as i32);
            list.extend(0..ftype.num_atoms() as i32);
        }
        mtop.moltype.push(molecule);
        mtop
    }

    fn rows() -> Vec<Vec<f64>> {
        (0..5).map(|i| f64::from(i) * 0.1).map(|x| vec![x, x * x, -2.0 * x]).collect()
    }

    #[test]
    fn only_tables_in_use_are_read() {
        let files = ["x_b11.xvg", "x_b1.xvg", "y_b1.xvg", "x_a3.xvg", "x_b3.xvg"].map(String::from);
        let mut seen = Vec::new();
        let mut read = |file: &str| {
            seen.push(file.to_owned());
            Ok(rows())
        };
        let mtop = system(F::TabulatedBondsNoCoupling, &[3, 1, 3]);
        let (tables, reports) = read_bonded_tables(&mtop, &files, &mut read).unwrap();
        assert_eq!(seen, ["x_b1.xvg", "x_b3.xvg"]);
        assert_eq!(reports.len(), 2);
        assert_eq!(tables.bond.iter().map(|t| t.n).collect::<Vec<_>>(), [0, 5, 0, 5]);
        assert!(tables.angle.is_empty() && tables.dihedral.is_empty());
    }

    #[test]
    fn a_table_without_a_file_is_an_error() {
        let files = ["x_b11.xvg".to_owned(), "x_b0.xvg".to_owned()];
        for (ftype, number) in [
            (F::TabulatedBonds, 1),
            (F::TabulatedAngles, 0),
            (F::TabulatedDihedrals, 0),
            (F::TabulatedBonds, -1),
        ] {
            let mtop = system(ftype, &[number]);
            assert!(read_bonded_tables(&mtop, &files, |_| Ok(rows())).is_err());
        }
        // A number for which there is no memory.
        let files = [format!("x_b{}.xvg", i32::MAX)];
        let mtop = system(F::TabulatedBonds, &[i32::MAX]);
        assert!(read_bonded_tables(&mtop, &files, |_| Ok(rows())).is_err());
    }

    #[test]
    fn tables_that_upstream_cannot_use_are_errors() {
        let table = |rows: &[Vec<f64>]| BondedTable::from_rows(TableKind::Bond, rows, "x");
        assert!(table(&rows()).is_ok());
        assert!(table(&[]).is_err());
        assert!(table(&rows()[..1]).is_err());
        let falling: Vec<_> = rows().iter().map(|r| vec![-r[0], r[1], r[2]]).collect();
        assert!(table(&falling).is_err());
        let mut damaged = rows();
        damaged[2][1] = f64::NAN;
        assert!(table(&damaged).is_err());
        damaged[2].pop();
        assert!(table(&damaged).is_err());
    }
}
