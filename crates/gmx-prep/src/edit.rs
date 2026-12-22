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
// Ported from: src/gromacs/gmxpreprocess/editconf.cpp @ ee69e670
//! Changing a structure and its box: what `gmx editconf` does.
//!
//! # Differences from GROMACS
//! * B-factors that are all zero or not finite are an error in place of an endless loop, and so
//!   are those for atoms that do not exist, which upstream writes somewhere.

use gmx_core::math::{add, cross, det, dot, is_triclinic, norm2, sub};
use gmx_core::pbc::{
    BoxCenter, NCUCVERT, NTRICIMG, PbcType, box_from_lengths_and_angles, calc_box_center,
    calc_compact_unitcell_vertices, calc_triclinic_images, check_box, compact_unitcell_edges,
};
use gmx_core::units::{AMU, DEG2RAD, NANO, NM2A, RAD2DEG};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::atom_properties::AtomProperties;
use gmx_io::ctext::{self, fmt_f, scan_float, scan_int};
use gmx_io::pdb::{self, Connections, PdbAtom, PdbModel, PdbResidue, PdbWriteOptions};
use gmx_topology::{Atom, Atoms, IParams, Mtop, ResInfo};

use crate::configuration::{Chain, Configuration};
use crate::conformation::rotate;
use crate::mdp::general;
use crate::principal_axes::{orient, principal_axes, transform};

/// The kinds of boxes (`-bt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BoxShape {
    /// Any lengths and angles.
    #[default]
    Triclinic,
    /// All edges the same.
    Cubic,
    /// Rhombic dodecahedron.
    Dodecahedron,
    /// Truncated octahedron.
    Octahedron,
}

/// What goes to the occupancies and B-factors of a run input file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Charges {
    /// The charge to the occupancy, the radius to the B-factor, as for MEAD.
    Occupancy,
    /// The other way round, as for GRASP.
    BFactor,
}

/// Where the radii of atoms are from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Radii {
    /// The database, not the parameters of the topology.
    pub from_database: bool,
    /// The place of the minimum of the potential, not that of its zero.
    pub at_minimum: bool,
    /// For atoms without one (nm).
    pub default: f32,
}

/// What to change. Things are done in the order of the fields but for `center`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Changes {
    /// Groups are asked for.
    pub with_groups: bool,
    /// Make molecules whole.
    pub make_whole: bool,
    /// Turn the principal axes to those of the coordinates.
    pub orient: bool,
    /// Factors for each direction.
    pub scale: Option<RVec>,
    /// Scale to this density (g/l), in place of `scale`.
    pub density: Option<f32>,
    /// Turn the principal axis to this direction, around a point.
    pub align: Option<(RVec, RVec)>,
    /// Move by this (nm).
    pub translate: Option<RVec>,
    /// Turn around the axes (degrees).
    pub rotate: Option<RVec>,
    /// The kind of a new box.
    pub shape: BoxShape,
    /// Its edges (nm).
    pub edges: Option<RVec>,
    /// Its angles (degrees).
    pub angles: Option<RVec>,
    /// The least distance from the box (nm).
    pub distance: Option<f32>,
    /// Move the centre to that of the box; by default if the box changes or there is a `center`.
    pub to_center: Option<bool>,
    /// Another place for the centre.
    pub center: Option<RVec>,
    /// Number for the first residue, if not negative.
    pub first_residue: Option<i32>,
    /// Identifier of all chains.
    pub chain: Option<u8>,
}

/// What a PDB file gets in addition.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Extras {
    /// The chemical bonds.
    pub connections: Option<Connections>,
    /// The meaning of occupancies and B-factors.
    pub charges: Option<Charges>,
    /// The text of a file with B-factors.
    pub b_factors: Option<Vec<u8>>,
    /// B-factors are for atoms, not residues.
    pub per_atom: bool,
    /// Atoms that show the range of B-factors.
    pub legend: bool,
    /// Numbers of boxes to draw.
    pub boxes: Option<RVec>,
}

/// Asks for a group with a text, and gives its atoms.
pub type Choose<'a> = &'a mut dyn FnMut(&str, &Configuration) -> GmxResult<Vec<usize>>;

fn invalid(text: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(text.into())
}

fn d(x: f32) -> f64 {
    f64::from(x)
}

fn numbers<const N: usize>(values: [f64; N], width: usize, precision: usize) -> String {
    values.map(|v| fmt_f(v, width, precision)).concat()
}

fn list(values: impl IntoIterator<Item = f32>) -> String {
    values.into_iter().map(|v| general(d(v))).collect::<Vec<_>>().join(" ")
}

/// Lengths, angles and volume of a box as text.
fn describe_box(name: &str, b: &Matrix3) -> [String; 3] {
    let length = |v: RVec| d(norm2(v).sqrt());
    let angle = |a: RVec, b: RVec, check: RVec| {
        if norm2(check) == 0.0 {
            return 0.0;
        }
        RAD2DEG * d(norm2(cross(a, b)).sqrt().atan2(dot(a, b)))
    };
    let angles = [angle(b[1], b[2], b[2]), angle(b[0], b[2], b[2]), angle(b[0], b[1], b[1])];
    let lengths = b.map(length);
    [
        format!("{name}box vectors :{} (nm)", numbers(lengths, 7, 3)),
        format!("{name}box angles  :{} (degrees)", numbers(angles, 7, 2)),
        format!("{name}box volume  :{}               (nm^3)", numbers([d(det(b))], 7, 2)),
    ]
}

struct Geometry {
    center: RVec,
    size: RVec,
}

/// `calc_geom`
fn geometry(group: &[usize], x: &[RVec]) -> Geometry {
    let Some(&first) = group.first() else {
        return Geometry { center: [0.0; 3], size: [0.0; 3] };
    };
    let (mut low, mut high, mut center) = (x[first], x[first], [0.0; 3]);
    for &i in group {
        center = add(center, x[i]);
        for j in 0..3 {
            low[j] = if x[i][j] < low[j] { x[i][j] } else { low[j] };
            high[j] = if x[i][j] > high[j] { x[i][j] } else { high[j] };
        }
    }
    let factor = (1.0 / group.len() as f64) as f32;
    Geometry { center: center.map(|c| factor * c), size: sub(high, low) }
}

/// The largest distance between two atoms.
fn diameter(group: &[usize], x: &[RVec]) -> f32 {
    let mut largest = 0.0f32;
    for (n, &i) in group.iter().enumerate() {
        for &j in &group[n + 1..] {
            // `std::max` keeps the first of two that cannot be compared.
            let distance2 = norm2(sub(x[j], x[i]));
            largest = if distance2 < largest { largest } else { distance2 };
        }
    }
    largest.sqrt()
}

/// Moves atoms by box vectors until each is near the one before it (`rm_gropbc`).
fn make_whole(x: &mut [RVec], b: &Matrix3) {
    for n in 1..x.len() {
        for m in (0..3).rev() {
            let distance = x[n][m] - x[n - 1][m];
            if d(distance.abs()) > 0.9 * d(b[m][m]) {
                let sign = if distance > 0.0 { -1.0 } else { 1.0 };
                (0..=m).for_each(|k| x[n][k] += sign * b[m][k]);
            }
        }
    }
}

/// The rotation from an axis to a direction (`calc_rotmatrix`).
fn rotation(axis: RVec, target: RVec, log: &mut Vec<String>) -> Matrix3 {
    let cos = cos_angle(axis, target);
    let sin = (1.0 - d(cos * cos)).sqrt() as f32;
    let normal = unit(cross(axis, target));
    log.push(format!("Aligning {} to {} : xprod  {}", list(axis), list(target), list(normal)));
    let [ux, uy, uz] = normal;
    let diagonal = |u: f32| (d(u * u) + (1.0 - d(u * u)) * d(cos)) as f32;
    let rest = 1.0 - cos;
    let matrix = [
        [diagonal(ux), ux * uy * rest - uz * sin, ux * uz * rest + uy * sin],
        [ux * uy * rest + uz * sin, diagonal(uy), uy * uz * rest - ux * sin],
        [ux * uz * rest - uy * sin, uy * uz * rest + ux * sin, diagonal(uz)],
    ];
    log.push(format!("Rotation matrix: \n{}", matrix.map(list).join("\n")));
    matrix
}

fn unit(a: RVec) -> RVec {
    let inverse = 1.0 / norm2(a).sqrt();
    a.map(|c| inverse * c)
}

fn cos_angle(a: RVec, b: RVec) -> f32 {
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for m in 0..3 {
        ab += d(a[m]) * d(b[m]);
        aa += d(a[m]) * d(a[m]);
        bb += d(b[m]) * d(b[m]);
    }
    let product = aa * bb;
    let cos = if product > 0.0 { (ab * (1.0 / product.sqrt())) as f32 } else { 1.0 };
    cos.clamp(-1.0, 1.0)
}

/// The new box, from its lengths or the size of the system.
fn new_box(changes: &Changes, old: &Matrix3, size: RVec, diameter: f32) -> Matrix3 {
    let distance = changes.distance.unwrap_or(0.0);
    let mut b = Matrix3::default();
    if changes.shape == BoxShape::Triclinic {
        let mut edges = changes.edges.unwrap_or([0.0; 3]);
        if changes.distance.is_some() {
            edges = size.map(|s| s + 2.0 * distance);
        } else if changes.edges.is_none() {
            edges = old.map(|v| norm2(v).sqrt());
        }
        if let Some(angles) = changes.angles {
            return box_from_lengths_and_angles(edges, angles);
        }
        (0..3).for_each(|i| b[i][i] = edges[i]);
        return b;
    }
    let edge = changes.edges.map_or(diameter + 2.0 * distance, |e| e[0]);
    let (sqrt2, sqrt6) = (2.0f64.sqrt(), 6.0f64.sqrt());
    match changes.shape {
        BoxShape::Dodecahedron => {
            let half = edge / 2.0;
            [[edge, 0.0, 0.0], [0.0, edge, 0.0], [half, half, (d(edge) * sqrt2 / 2.0) as f32]]
        }
        BoxShape::Octahedron => [
            [edge, 0.0, 0.0],
            [edge / 3.0, (d(edge) * sqrt2 * 2.0 / 3.0) as f32, 0.0],
            [-edge / 3.0, (d(edge) * sqrt2 / 3.0) as f32, (d(edge) * sqrt6 / 3.0) as f32],
        ],
        _ => [[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]],
    }
}

/// Changes a structure and its box. Velocities that are all zero are removed.
///
/// `masses` is for structures whose atoms have none.
///
/// # Errors
/// `InvalidInput` for a density without mass or volume or positions that are not finite, and
/// those of `choose`.
pub fn change(
    system: &mut Configuration,
    changes: &Changes,
    masses: Option<&AtomProperties>,
    choose: Choose<'_>,
    log: &mut Vec<String>,
) -> GmxResult<()> {
    let n = system.atoms.len();
    log.push(format!("Read {n} atoms"));
    if system.pbc_type != PbcType::No {
        let volume = det(&system.box_);
        log.push(format!(
            "Volume: {} nm^3, corresponds to roughly {} electrons",
            general(d(volume)),
            100i32.wrapping_mul((d(volume) * 4.5) as i32)
        ));
    }
    let moves = system.v.iter().flatten().flatten().any(|v| *v != 0.0);
    if !moves {
        system.v = None;
    }
    log.push(if moves { "Velocities found" } else { "No velocities found" }.into());
    if changes.make_whole {
        make_whole(&mut system.x, &system.box_);
    }

    let has_new_box = changes.distance.is_some() || changes.edges.is_some();
    let to_center = changes.to_center.unwrap_or(has_new_box || changes.center.is_some());
    let is_scaled = changes.scale.is_some() || changes.density.is_some();
    let needs_geometry = to_center
        || changes.rotate.is_some()
        || changes.orient
        || is_scaled
        || changes.distance.is_some();
    let all: Vec<usize> = (0..n).collect();
    let mut group = all.clone();
    let mut widest = 0.0;
    if needs_geometry {
        if changes.with_groups {
            group = choose("Select a group for determining the system size:", system)?;
        }
        let g = geometry(&group, &system.x);
        log.push(format!("    system size :{} (nm)", numbers(g.size.map(d), 7, 3)));
        if changes.shape != BoxShape::Triclinic {
            widest = diameter(&group, &system.x);
            log.push(format!("    diameter    :{}               (nm)", fmt_f(d(widest), 7, 3)));
        }
        log.push(format!("    center      :{} (nm)", numbers(g.center.map(d), 7, 3)));
        log.extend(describe_box("    ", &system.box_));
    }

    let mut mass = 0.0f32;
    if changes.density.is_some() || changes.orient || changes.align.is_some() {
        for i in 0..n {
            if let Some(masses) = masses {
                let value =
                    masses.get_or_default(system.residue_name(i)?, &system.atoms.atomname[i]);
                system.atoms.atom[i].m = value;
            }
            mass += system.atoms.atom[i].m;
        }
    }
    if changes.orient {
        let group = choose("Select group for the determining the orientation", system)?;
        orient(&group, &system.atoms.atom, &mut system.x, system.v.as_deref_mut())?;
    }
    let mut scale = changes.scale;
    if let Some(density) = changes.density {
        let volume = det(&system.box_);
        let old = ((d(mass) * AMU) / (d(volume) * NANO * NANO * NANO)) as f32;
        log.push(format!("Volume  of input {} (nm^3)", general(d(volume))));
        log.push(format!("Mass    of input {} (a.m.u.)", general(d(mass))));
        log.push(format!("Density of input {} (g/l)", general(d(old))));
        if volume == 0.0 || mass == 0.0 {
            return Err(invalid(format!(
                "Cannot scale density with zero mass ({}) or volume ({})",
                general(d(mass)),
                general(d(volume))
            )));
        }
        let factor = (old / density).cbrt();
        log.push(format!("Scaling all box vectors by {}", general(d(factor))));
        scale = Some([factor; 3]);
    }
    if let Some(scale) = scale {
        for x in system.x.iter_mut().chain(&mut system.box_) {
            (0..3).for_each(|j| x[j] *= scale[j]);
        }
    }
    if let Some((target, pivot)) = changes.align {
        let group = if changes.with_groups {
            choose("Select a group that you want to align:", system)?
        } else {
            all.clone()
        };
        log.push(format!(
            "Aligning {} atoms (out of {n}) to {}, center of rotation {}",
            group.len(),
            list(target),
            list(pivot)
        ));
        let x = &mut system.x;
        group.iter().for_each(|&i| x[i] = sub(x[i], pivot));
        let axes = principal_axes(&group, &system.atoms.atom, x)?;
        // The last component of each axis, not one of the axes.
        let axis = [axes[0][2], axes[1][2], axes[2][2]];
        let target = unit(target);
        log.push(format!("Using {} as principal axis", list(axis)));
        let matrix = rotation(axis, target, log);
        group.iter().for_each(|&i| transform([&mut x[i]], &matrix));
        group.iter().for_each(|&i| x[i] = add(x[i], pivot));
    }
    if let Some(shift) = changes.translate {
        // This is also the group for the size and centre from here on.
        group = if changes.with_groups {
            choose("Select a group that you want to translate:", system)?
        } else {
            all
        };
        log.push(format!("Translating {} atoms (out of {n}) by {} nm", group.len(), list(shift)));
        group.iter().for_each(|&i| system.x[i] = add(system.x[i], shift));
    }
    if let Some(angles) = changes.rotate {
        log.push(format!(
            "Rotating {}, {}, {} degrees around the X, Y and Z axis respectively",
            general(d(angles[0])),
            general(d(angles[1])),
            general(d(angles[2]))
        ));
        let angles = angles.map(|a| (d(a) * DEG2RAD) as f32);
        rotate(&mut system.x, angles);
        if let Some(v) = &mut system.v {
            rotate(v, angles);
        }
    }

    let g = geometry(&group, &system.x);
    if needs_geometry && (is_scaled || changes.orient || changes.rotate.is_some()) {
        let size = g.size.map(|s| fmt_f(d(s), 6, 3)).join(" ");
        log.push(format!("new system size : {size}"));
    }
    if has_new_box || changes.shape == BoxShape::Triclinic && changes.angles.is_some() {
        system.pbc_type = PbcType::Xyz;
        system.box_ = new_box(changes, &system.box_, g.size, widest);
    }
    if to_center {
        let place = changes.center;
        let place = place.unwrap_or_else(|| calc_box_center(BoxCenter::Tric, &system.box_));
        let shift = sub(place, g.center);
        log.push(format!("    shift       :{} (nm)", numbers(shift.map(d), 7, 3)));
        system.x.iter_mut().for_each(|x| *x = add(*x, shift));
    }
    if needs_geometry {
        let g = geometry(&group, &system.x);
        log.push(format!("new center      :{} (nm)", numbers(g.center.map(d), 7, 3)));
    }
    if changes.orient || is_scaled || has_new_box {
        log.extend(describe_box("new ", &system.box_));
    }
    if let Some(problem) = check_box(PbcType::Xyz, &system.box_) {
        log.push(format!(
            "\nWARNING: {problem}\nSee the GROMACS manual for a description of the requirements \
             that\nmust be satisfied by descriptions of simulation cells."
        ));
    }
    if let (Some(distance), BoxShape::Triclinic) = (changes.distance, changes.shape)
        && is_triclinic(&system.box_)
    {
        log.push(format!(
            "\nWARNING: Your box is triclinic with non-orthogonal axes. In this case, the\n\
             distance from the solute to a box surface along the corresponding normal\nvector \
             might be somewhat smaller than your specified value {}.\nYou can check the actual \
             value with g_mindist -pi",
            fmt_f(d(distance), 0, 6)
        ));
    }
    Ok(())
}

/// Gives the residues of a group new numbers (`renum_resnr`).
fn renumber(system: &mut Configuration, group: &[usize], mut number: i32) -> GmxResult<()> {
    let mut previous = None;
    for &i in group {
        let residue = system.residue(i)?;
        if previous != Some(residue) {
            system.atoms.resinfo[residue].nr = number;
            number = number.wrapping_add(1);
        }
        previous = Some(residue);
    }
    Ok(())
}

/// Writes charges and radii (Å) to the occupancies and B-factors, whose other values are lost.
///
/// # Errors
/// `InconsistentInput` if the topology lacks the parameters of an atom.
pub fn set_charges(
    system: &mut Configuration,
    mtop: &Mtop,
    charges: Charges,
    radii: Radii,
    database: &AtomProperties,
) -> GmxResult<()> {
    let mut out = Vec::with_capacity(system.atoms.len());
    for (i, atom) in system.atoms.atom.iter().enumerate() {
        let radius = if radii.from_database {
            let found = database.get(system.residue_name(i)?, &system.atoms.atomname[i]);
            found.unwrap_or(radii.default)
        } else {
            let index = i64::from(atom.type_) * i64::from(mtop.ffparams.atnr + 1);
            let parameters = usize::try_from(index).ok();
            // Upstream takes the first two parameters of either function for C6 and C12.
            let (c6, c12) = match parameters.and_then(|p| mtop.ffparams.iparams.get(p)) {
                Some(IParams::Lj { c6, c12 }) => (d(*c6), d(*c12)),
                Some(IParams::Buckingham { a, b, .. }) => (d(*a), d(*b)),
                _ => {
                    return Err(GmxError::InconsistentInput(
                        "The topology has no parameters for the type of an atom".into(),
                    ));
                }
            };
            if c6 != 0.0 && c12 != 0.0 {
                let sixth = if radii.at_minimum { 2.0 * c12 / c6 } else { c12 / c6 };
                (0.5 * d((sixth as f32).cbrt().sqrt())) as f32
            } else {
                radii.default
            }
        };
        let radius = (d(radius) * NM2A) as f32;
        let (occupancy, b_factor) = match charges {
            Charges::Occupancy => (atom.q, radius),
            Charges::BFactor => (radius, atom.q),
        };
        out.push(PdbAtom { occupancy, b_factor, ..PdbAtom::default() });
    }
    system.pdb = Some(out);
    Ok(())
}

/// Numbers of atoms or residues and their B-factors (`read_bfac`).
fn read_b_factors(text: &[u8]) -> GmxResult<Vec<(i32, f64)>> {
    let end = text.iter().position(|c| *c == b'\n').map_or(text.len(), |n| n + 1);
    let (first, rest) = text.split_at(end);
    let mut lines = ctext::lines(rest, 4096);
    // GROMACS ends with a crash after it said that such a file is empty.
    let count = scan_int(first).filter(|_| first.len() < 4096);
    let (count, _) = count.ok_or_else(|| {
        invalid("The file with B-factors must start with a line with their number")
    })?;
    let count = usize::try_from(count).map_err(|_| invalid("A negative number of B-factors"))?;
    let mut out = Vec::new();
    for line in 0..count {
        let text = lines.next().flatten();
        let text = text.ok_or_else(|| {
            invalid(format!("Cannot read string from buffer (B-factors, line {})", line + 2))
        })?;
        let number = scan_int(text);
        let value = number.and_then(|(_, used)| scan_float(&text[used..]));
        out.push((number.map_or(0, |(n, _)| n), value.map_or(0.0, |(v, _)| v)));
    }
    Ok(out)
}

/// `set_pdb_conf_bfac`
fn set_b_factors(
    system: &mut Configuration,
    mut values: Vec<(i32, f64)>,
    per_atom: bool,
    log: &mut Vec<String>,
) -> GmxResult<()> {
    if values.iter().any(|(_, v)| v.is_infinite())
        || !values.is_empty() && values.iter().all(|(_, v)| *v == 0.0)
    {
        return Err(invalid("The B-factors are all zero, or one is infinite"));
    }
    let (mut high, mut low) = (-1e10f32, 1e10f32);
    for (_, v) in &values {
        if *v > d(high) {
            high = *v as f32;
        }
        if *v < d(low) {
            low = *v as f32;
        }
    }
    // In GROMACS infinite values are divided without end.
    if high.is_infinite() || low.is_infinite() {
        return Err(invalid("A B-factor is too large"));
    }
    while d(high) > 99.99 || d(low) < -99.99 {
        log.push(format!(
            "Range of values for B-factors too large (min {}, max {}) will scale down a factor 10",
            general(d(low)),
            general(d(high))
        ));
        values.iter_mut().for_each(|(_, v)| *v /= 10.0);
        (high, low) = (high / 10.0, low / 10.0);
    }
    while d(high.abs()) < 0.5 && d(low.abs()) < 0.5 {
        if high == 0.0 && low == 0.0 {
            return Err(invalid("The B-factors are too small"));
        }
        log.push(format!(
            "Range of values for B-factors too small (min {}, max {}) will scale up a factor 10",
            general(d(low)),
            general(d(high))
        ));
        values.iter_mut().for_each(|(_, v)| *v *= 10.0);
        (high, low) = (high * 10.0, low * 10.0);
    }

    let per_atom = per_atom || values.len() > system.atoms.resinfo.len();
    let number_of = |i: usize| Ok(system.atoms.resinfo[system.residue(i)?].nr);
    let numbers = (0..system.atoms.len()).map(number_of).collect::<GmxResult<Vec<i32>>>()?;
    let pdb = system.pdb.get_or_insert_with(|| vec![PdbAtom::default(); numbers.len()]);
    pdb.iter_mut().for_each(|a| a.b_factor = 0.0);
    log.push(if per_atom {
        format!("Will attach {} B-factors to {} atoms", values.len(), numbers.len())
    } else {
        let residues = system.atoms.resinfo.len();
        format!("Will attach {} B-factors to {residues} residues", values.len())
    });
    for (number, value) in values {
        if per_atom {
            let atom = usize::try_from(i64::from(number) - 1).ok().and_then(|i| pdb.get_mut(i));
            let missing = || invalid(format!("There is a B-factor for atom {number}"));
            atom.ok_or_else(missing)?.b_factor = value as f32;
            continue;
        }
        let mut found = false;
        for (atom, _) in pdb.iter_mut().zip(&numbers).filter(|(_, n)| **n == number) {
            atom.b_factor = value as f32;
            found = true;
        }
        if !found {
            log.push(format!("Residue nr {number} not found"));
        }
    }
    Ok(())
}

/// Atoms whose B-factors are the range of those of the others (`pdb_legend`).
fn write_legend(out: &mut Vec<u8>, m: &PdbModel, log: &mut Vec<String>) {
    let least = |a: f32, b: f32| if b < a { b } else { a };
    let low = m.x.iter().fold([1e10; 3], |low, x| [0, 1, 2].map(|i| least(low[i], x[i])));
    let b_low = m.atoms.iter().fold(1e10, |low, a| least(low, a.b_factor));
    let b_high = m.atoms.iter().fold(-1e10f32, |h, a| if h < a.b_factor { a.b_factor } else { h });
    log.push(format!("B-factors range from {} to {}", general(d(b_low)), general(d(b_high))));
    for i in 1..12 {
        let place = [(d(low[0]) + f64::from(i) * 0.12) * 10.0, d(low[1] * 10.0), d(low[2] * 10.0)];
        let b_factor = d(b_low) + (f64::from(i) - 1.0) * d(b_high - b_low) / 10.0;
        let (atom, residue) = (m.atoms.len() as i32 + 1 + i, m.residues.len() + 1);
        out.extend(
            format!(
                "ATOM  {atom:5}  CA  LEG  {residue:4}    {}{}\n",
                numbers(place, 8, 3),
                numbers([1.0, b_factor], 6, 2)
            )
            .into_bytes(),
        );
    }
}

/// The edges of a grid of boxes as atoms with bonds (`visualize_box`).
fn write_boxes(
    out: &mut Vec<u8>,
    atoms: usize,
    residues: usize,
    b: &Matrix3,
    grid: RVec,
) -> GmxResult<()> {
    const EDGES: [usize; 24] =
        [0, 1, 1, 3, 3, 2, 0, 2, 0, 4, 1, 5, 3, 7, 2, 6, 4, 5, 5, 7, 7, 6, 6, 4];
    let (first_atom, first_residue) = (atoms as i32 + 1, residues as i32 + 1);
    let mut corners: Vec<RVec> = Vec::new();
    let mut edges = Vec::new();
    let corners_of_one = if is_triclinic(b) {
        let count = grid.map(|g| g.round_ties_even() as i32);
        let vertices = calc_compact_unitcell_vertices(BoxCenter::Tric, b);
        for z in 0..count[2] {
            for y in 0..count[1] {
                for x in 0..count[0] {
                    if corners.len() > 1_000_000 {
                        return Err(invalid("Too many boxes to visualize"));
                    }
                    let shift = [0, 1, 2]
                        .map(|i| x as f32 * b[0][i] + y as f32 * b[1][i] + z as f32 * b[2][i]);
                    // GROMACS adds to the first ones in place, which do not move.
                    corners.extend(vertices.map(|v| add(v, shift)));
                }
            }
        }
        for first in (0..corners.len()).step_by(NCUCVERT) {
            edges.extend(compact_unitcell_edges().map(|e| first + e));
        }
        corners.iter_mut().for_each(|c| *c = c.map(|c| 10.0 * c));
        NCUCVERT
    } else {
        for i in 0..8 {
            let on = |bit: usize| ((i >> bit) & 1) as f32;
            corners.push([on(0) * 10.0 * b[0][0], on(1) * 10.0 * b[1][1], on(2) * 10.0 * b[2][2]]);
        }
        edges.extend(EDGES);
        8
    };
    let atom = PdbAtom { name: "C".into(), ..PdbAtom::default() };
    for (i, x) in corners.iter().enumerate() {
        let number = i as i32;
        let residue = PdbResidue {
            name: "BOX".into(),
            number: first_residue + number,
            insertion_code: b' ',
            chain_id: b'K'.wrapping_add((i / corners_of_one) as u8),
            chain_number: 0,
        };
        pdb::write_atom(out, first_atom + number, &atom, &residue, *x);
    }
    for pair in edges.chunks_exact(2) {
        let [a, b] = [pair[0], pair[1]].map(|e| first_atom + e as i32);
        out.extend(format!("CONECT{a:5}{b:5}\n").into_bytes());
    }
    Ok(())
}

/// The formats that [`write()`] makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Structures as [`Configuration::to_file`] writes them, by the name of the file.
    Simple,
    /// PDB.
    Pdb,
    /// PQR.
    Pqr,
}

/// Writes a structure, or one group of it if groups are asked for.
///
/// # Errors
/// `InvalidInput` for B-factors together with a group or for ones that make no sense, and
/// those of `choose`.
pub fn write(
    system: &mut Configuration,
    name: &std::path::Path,
    format: Format,
    changes: &Changes,
    extras: &Extras,
    choose: Choose<'_>,
    log: &mut Vec<String>,
) -> GmxResult<Vec<u8>> {
    let mut group = None;
    if changes.with_groups {
        group = Some(choose("Select a group for output:", system)?);
    }
    if let Some(first) = changes.first_residue.filter(|n| *n >= 0) {
        match &group {
            Some(group) => renumber(system, group, first)?,
            None => {
                let all: Vec<usize> = (0..system.atoms.len()).collect();
                renumber(system, &all, first)?;
            }
        }
    }
    if group.is_some() && (extras.b_factors.is_some() || extras.legend) {
        return Err(invalid("Sorry, cannot do bfactors with an index group."));
    }
    if let Some(id) = changes.chain.filter(|_| group.is_some() || format != Format::Simple) {
        system.chains.iter_mut().for_each(|c| c.id = id);
    }
    if format == Format::Simple {
        return system.to_file_of(name, group.as_deref());
    }

    let mut out = Vec::new();
    if group.is_none() {
        let text = match extras.charges {
            Some(Charges::Occupancy) => {
                "REMARK    The B-factors in this file hold atomic radii\nREMARK    The occupancy \
                 in this file hold atomic charges\n"
            }
            Some(Charges::BFactor) => {
                "GRASP PDB FILE\nFORMAT NUMBER=1\nREMARK    The B-factors in this file hold \
                 atomic charges\nREMARK    The occupancy in this file hold atomic radii\n"
            }
            None => "",
        };
        out.extend(text.as_bytes());
        if let (Some(text), None) = (&extras.b_factors, extras.charges) {
            set_b_factors(system, read_b_factors(text)?, extras.per_atom, log)?;
        }
    }
    let mut model = system.to_pdb()?;
    model.connections = extras.connections.clone().unwrap_or_default();
    let options = PdbWriteOptions {
        atoms: group.as_deref(),
        connections: extras.connections.is_some(),
        pqr: format == Format::Pqr,
        ..PdbWriteOptions::default()
    };
    pdb::write_model(&mut out, &model, &options)?;
    if group.is_none() {
        let (mut atoms, mut residues) = (model.atoms.len(), model.residues.len());
        if extras.legend {
            write_legend(&mut out, &model, log);
            // The number of residues is also 12 then.
            (atoms, residues) = (atoms + 12, 12);
        }
        if let Some(grid) = extras.boxes {
            write_boxes(&mut out, atoms, residues, &system.box_, grid)?;
        }
    }
    Ok(out)
}

/// The places of the images of a box, as a structure (`visualize_images`).
///
/// # Errors
/// None in practice; those of the types of numbers.
pub fn images(pbc_type: PbcType, box_: &Matrix3) -> GmxResult<Configuration> {
    let mut out = Configuration::empty("Images");
    (out.pbc_type, out.box_) = (pbc_type, *box_);
    out.x.push([0.0; 3]);
    out.x.extend(calc_triclinic_images(box_));
    let mut atoms = Atoms::default();
    for i in 0..NTRICIMG as i32 + 1 {
        atoms.atom.push(Atom { resind: i, ..Atom::default() });
        atoms.atomname.push("C".into());
        atoms.resinfo.push(ResInfo { name: "ALA".into(), nr: i + 1, ic: 0 });
        out.chains.push(Chain { id: b'A' + (i / NCUCVERT as i32) as u8, number: 0 });
    }
    out.atoms = atoms;
    Ok(out)
}
