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
// Ported from: src/gromacs/pulling/output.cpp @ ee69e670
//! What pulling writes: the values of the coordinates, by default `pullx.xvg`, and the forces
//! along them, `pullf.xvg`.

use gmx_core::{DVec, GmxResult, IVec};
use gmx_io::cpt::{PullCoordinateHistory, PullHistory};
use gmx_io::ctext::format_general;
use gmx_io::xvg::{self, XvgFormat};

use super::{Coordinate, Pull, PullGeometry, bad};

/// The two files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PullFile {
    /// Values of the coordinates.
    Coordinates,
    /// Forces along the coordinates.
    Forces,
}

/// Which files the pulling of a run writes.
#[must_use]
pub fn writes_file(params: &gmx_io::tpr::modules::PullParams, file: PullFile) -> bool {
    match file {
        PullFile::Coordinates => params.nstxout != 0,
        PullFile::Forces => params.nstfout != 0,
    }
}

const AXES: [char; 3] = ['X', 'Y', 'Z'];

/// The axes that a coordinate uses.
fn axes(dim: IVec) -> impl Iterator<Item = usize> {
    (0..3).filter(move |&m| dim[m] != 0)
}

fn legends(pull: &Pull) -> Vec<String> {
    let mut names = Vec::new();
    for (i, c) in pull.coordinates.iter().enumerate() {
        let n = i + 1;
        names.push(n.to_string());
        if pull.params.print_ref_value {
            names.push(format!("{n} ref"));
        }
        let num_groups = c.groups.len();
        if pull.params.print_comp {
            for g in (0..num_groups).step_by(2) {
                for m in axes(c.dim) {
                    names.push(if num_groups <= 2 {
                        format!("{n} d{}", AXES[m])
                    } else {
                        format!("{n} g {}-{} d{}", g + 1, g + 2, AXES[m])
                    });
                }
            }
        }
        if pull.params.print_com {
            for g in 1..=num_groups {
                names.extend(axes(c.dim).map(|m| format!("{n} g {g} {}", AXES[m])));
            }
        }
    }
    names
}

fn add(sum: &mut DVec, v: DVec) {
    (0..3).for_each(|m| sum[m] += v[m]);
}

fn value(line: &mut String, v: f64) {
    line.push('\t');
    line.push_str(&format_general(v, 6, false));
}

/// The columns of a coordinate; `dyna_x` of `c` is the centre of the atoms in a cylinder.
fn columns(
    line: &mut String,
    pull: &Pull,
    coordinate: &Coordinate,
    c: &PullCoordinateHistory,
    centres: &[DVec],
    count: i32,
) {
    let count = f64::from(count);
    let to_user = coordinate.geometry.to_user();
    value(line, c.value * to_user / count);
    if pull.params.print_ref_value {
        value(line, c.value_ref * to_user / count);
    }
    let mut vector = |v: DVec| axes(coordinate.dim).for_each(|m| value(line, v[m] / count));
    if pull.params.print_comp {
        c.dr[..coordinate.groups.len() / 2].iter().for_each(|v| vector(*v));
    }
    if pull.params.print_com {
        for (i, &group) in coordinate.groups.iter().enumerate() {
            let is_cylinder = i == 0 && coordinate.geometry == PullGeometry::Cylinder;
            vector(if is_cylinder { c.dyna_x } else { centres[group] });
        }
    }
}

/// The output of pulling with the sums for averages over it.
#[derive(Debug, Clone, Default)]
pub struct PullOutput {
    history: Option<PullHistory>,
}

impl PullOutput {
    /// Starts with empty sums (`initPullHistory`).
    #[must_use]
    pub fn new(pull: &Pull) -> Self {
        let averages = pull.params.x_out_average || pull.params.f_out_average;
        Self {
            history: averages.then(|| PullHistory {
                coordinates: vec![PullCoordinateHistory::default(); pull.coordinates.len()],
                groups: vec![[0.0; 3]; pull.groups.len()],
                ..PullHistory::default()
            }),
        }
    }

    /// The sums for a checkpoint, if there are any.
    #[must_use]
    pub fn history(&self) -> Option<&PullHistory> {
        self.history.as_ref()
    }

    /// Goes on with the sums of a checkpoint.
    ///
    /// # Errors
    /// They are of another number of coordinates or groups.
    pub fn restore(&mut self, history: &PullHistory) -> GmxResult<()> {
        let Some(ours) = &mut self.history else { return Ok(()) };
        if ours.coordinates.len() != history.coordinates.len()
            || ours.groups.len() != history.groups.len()
        {
            return Err(bad("the sums of the checkpoint are of other pull coordinates"));
        }
        ours.clone_from(history);
        Ok(())
    }

    /// The lines of this step for the files of coordinates and forces (`pull_print_output`).
    pub fn step(&mut self, pull: &Pull, step: i64, t: f64) -> [Option<String>; 2] {
        let params = &pull.params;
        let due = |interval: i32| interval != 0 && step % i64::from(interval) == 0;
        let mut lines = [None, None];
        if params.nstxout != 0 {
            let history = self.history.as_mut().filter(|_| params.x_out_average);
            lines[0] = positions(pull, history, params.nstxout, due(params.nstxout), t);
        }
        if params.nstfout != 0 {
            let history = self.history.as_mut().filter(|_| params.f_out_average);
            lines[1] = forces(pull, history, params.nstfout, due(params.nstfout), t);
        }
        lines
    }
}

fn now(c: &Coordinate) -> PullCoordinateHistory {
    PullCoordinateHistory {
        value_ref: c.reference,
        value: c.value,
        dr: c.dr,
        scalar_force: c.force,
        dyna_x: c.cylinder_centre().unwrap_or_default(),
    }
}

fn positions(
    pull: &Pull,
    history: Option<&mut PullHistory>,
    interval: i32,
    due: bool,
    t: f64,
) -> Option<String> {
    let mut line = format!("{t:.4}");
    let Some(sums) = history else {
        let centres: Vec<DVec> = pull.groups.iter().map(|g| g.x).collect();
        for c in &pull.coordinates {
            columns(&mut line, pull, c, &now(c), &centres, 1);
        }
        return due.then(|| line + "\n");
    };
    // When a run goes on in the files of the one before, the last value is in the sums already.
    if sums.num_values_in_x_sum < interval {
        sums.num_values_in_x_sum += 1;
        for (sum, c) in sums.coordinates.iter_mut().zip(&pull.coordinates) {
            let c = now(c);
            sum.value += c.value;
            sum.value_ref += c.value_ref;
            sum.dr.iter_mut().zip(c.dr).for_each(|(sum, dr)| add(sum, dr));
            add(&mut sum.dyna_x, c.dyna_x);
        }
        for (sum, g) in sums.groups.iter_mut().zip(&pull.groups) {
            add(sum, g.x);
        }
    }
    if !due {
        return None;
    }
    for (sum, c) in sums.coordinates.iter_mut().zip(&pull.coordinates) {
        columns(&mut line, pull, c, sum, &sums.groups, sums.num_values_in_x_sum);
        *sum = PullCoordinateHistory { scalar_force: sum.scalar_force, ..Default::default() };
    }
    sums.num_values_in_x_sum = 0;
    sums.groups.fill([0.0; 3]);
    Some(line + "\n")
}

fn forces(
    pull: &Pull,
    history: Option<&mut PullHistory>,
    interval: i32,
    due: bool,
    t: f64,
) -> Option<String> {
    let mut line = format!("{t:.4}");
    let Some(sums) = history else {
        pull.coordinates.iter().for_each(|c| value(&mut line, c.force));
        return due.then(|| line + "\n");
    };
    if sums.num_values_in_f_sum < interval {
        sums.num_values_in_f_sum += 1;
        for (sum, c) in sums.coordinates.iter_mut().zip(&pull.coordinates) {
            sum.scalar_force += c.force;
        }
    }
    if !due {
        return None;
    }
    for sum in &mut sums.coordinates {
        value(&mut line, sum.scalar_force / f64::from(sums.num_values_in_f_sum));
        sum.scalar_force = 0.0;
    }
    sums.num_values_in_f_sum = 0;
    Some(line + "\n")
}

/// The start of a new file (`open_pull_out`), after the lines of comment that `comment` has.
///
/// # Errors
/// As [`xvg::header`].
pub fn header(pull: &Pull, file: PullFile, comment: &str, format: XvgFormat) -> GmxResult<String> {
    let has_angle = pull.coordinates.iter().any(|c| c.geometry.is_angle());
    let (title, unit, names) = match file {
        PullFile::Coordinates => (
            if pull.params.x_out_average { "Pull Average COM" } else { "Pull COM" },
            if has_angle { "Position (nm, deg)" } else { "Position (nm)" },
            legends(pull),
        ),
        PullFile::Forces => (
            if pull.params.f_out_average { "Pull Average force" } else { "Pull force" },
            if has_angle { "Force (kJ/mol/nm, kJ/mol/rad)" } else { "Force (kJ/mol/nm)" },
            (1..=pull.coordinates.len()).map(|n| n.to_string()).collect(),
        ),
    };
    let mut text = xvg::header(comment, title, "Time (ps)", unit, format)?;
    if names.len() > 1 {
        text += &xvg::legend(&names, format)?;
    }
    Ok(text)
}
