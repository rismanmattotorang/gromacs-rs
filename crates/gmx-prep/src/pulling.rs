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
// Ported from: src/gromacs/gmxpreprocess/readpull.cpp @ ee69e670
//! Pulling on centres of mass in the run parameters: reading them, looking up the groups, and
//! the reference values of coordinates that start from where the structure has them.
//!
//! # Differences from GROMACS
//! * Coordinates that transform others are not implemented, and neither are potentials of other
//!   modules: such a coordinate is an error.
//! * A coordinate with too few groups is an error; GROMACS then also looks at the numbers of the
//!   missing ones, which are not defined. Here they are 0.
//! * A reference atom that is not in the system is an error; GROMACS reads beyond the
//!   positions.
//! * More than [`MAX_PULL`] groups or coordinates are an error; with very many GROMACS is busy
//!   for hours.

use gmx_core::pbc::Pbc;
use gmx_core::{GmxResult, Matrix3, RVec};
use gmx_integrate::dynamics::masses;
use gmx_integrate::list_tuning::pbc_type;
use gmx_integrate::pull::{Pull, PullGeometry, PullType};
use gmx_io::ctext::fmt_f;
use gmx_io::index::IndexGroup;
use gmx_io::tpr::InputRec;
use gmx_io::tpr::modules::{PullCoord, PullGroup, PullParams};
use gmx_topology::Mtop;

use crate::mdp::{Mdp, general};
use crate::scan::Scan;
use crate::warnings::Warnings;

/// The largest number of groups, and of coordinates.
pub const MAX_PULL: i32 = 10_000;

const TYPES: [&str; 6] = [
    "umbrella",
    "constraint",
    "constant-force",
    "flat-bottom",
    "flat-bottom-high",
    "external-potential",
];
const GEOMETRIES: [&str; 9] = [
    "distance",
    "direction",
    "cylinder",
    "direction-periodic",
    "direction-relative",
    "angle",
    "dihedral",
    "angle-axis",
    "transformation",
];
const EXTERNAL: usize = 5;
/// `c_pullGroupSmallGroupThreshold`
const SMALL_GROUP: f32 = 0.5;

/// What pulling needs of the run parameters besides [`PullParams`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PullNames {
    /// The names of the groups. The first is the fixed point, without a name.
    pub groups: Vec<String>,
    /// The reference atoms as they were given: 0 for none, and negative for cosine weights.
    pub reference_atoms: Vec<i32>,
}

/// The name of the type of a coordinate.
fn type_name(kind: PullType) -> &'static str {
    TYPES[kind as usize]
}

/// The name of the geometry of a coordinate.
pub(crate) fn geometry_name(geometry: PullGeometry) -> &'static str {
    GEOMETRIES[geometry as usize]
}

/// `string2dvec`
fn vector(text: &str, w: &Warnings) -> GmxResult<[f64; 3]> {
    let mut scan = Scan::new(text.as_bytes());
    if let [Some(x), Some(y), Some(z), None] = std::array::from_fn(|_| scan.float()) {
        return Ok([x, y, z]);
    }
    Err(w.end(format!("Expected three numbers at input line {text}")))
}

/// `process_pull_dim`
fn dimensions(text: &str, geometry: PullGeometry, w: &Warnings) -> GmxResult<[i32; 3]> {
    let mut scan = Scan::new(text.as_bytes());
    let mut dim = [0; 3];
    for d in &mut dim {
        let Some(word) = scan.word() else {
            let message = format!("Less than 3 pull dimensions given in pull_dim: '{text}'");
            return Err(w.end(message));
        };
        *d = match word.as_bytes().first() {
            Some(b'N' | b'n') => 0,
            Some(b'Y' | b'y') => 1,
            _ => {
                return Err(
                    w.end(format!("Please use Y(ES) or N(O) for pull_dim only (not {word})"))
                );
            }
        };
    }
    match dim.iter().sum::<i32>() {
        0 => Err(w.end("All entries in pull dim are N")),
        1 | 2 if geometry == PullGeometry::Dihedral => {
            Err(w.end("Pull geometry dihedral is only useful with pull-dim = Y Y Y"))
        }
        1 if matches!(geometry, PullGeometry::Angle | PullGeometry::AngleAxis) => {
            Err(w.end(format!(
                "Pull geometry {} is only useful with pull-dim = Y for at least 2 dimensions",
                geometry_name(geometry)
            )))
        }
        _ => Ok(dim),
    }
}

/// Checks what an external potential needs.
fn check_external(c: &PullCoord, number: usize, w: &mut Warnings) {
    let name = TYPES[EXTERNAL];
    if c.external_potential_provider.is_empty() {
        w.error(format!(
            "The use of pull type '{name}' for pull coordinate {number} requires that the name of \
             the module providing the potential external is set with the option \
             pull-coord{number}-potential-provider"
        ));
    }
    if c.rate != 0.0 {
        w.error(format!(
            "The use of pull type '{name}' for pull coordinate {number} requires that the pull \
             rate is zero"
        ));
    }
    if c.e_geom == PullGeometry::Cylinder as i32 {
        w.note(format!(
            "With pull type '{name}' and geometry '{}', the distance component along the cylinder \
             axis between atoms in the cylinder group and the COM of the pull group should be \
             smaller than half the box length",
            geometry_name(PullGeometry::Cylinder)
        ));
    }
}

/// Warns if the reference value works only with the distance or angle that is added to it.
fn check_start(c: &PullCoord, geometry: PullGeometry, w: &mut Warnings) {
    if !c.start {
        return;
    }
    let (name, init) = (geometry_name(geometry), general(f64::from(c.init)));
    let range = match geometry {
        PullGeometry::Distance => {
            if c.init < 0.0 {
                w.warning(format!(
                    "The initial reference distance set by pull-coord-init is set to a negative \
                     value ({init}) with geometry {name} while distances need to be non-negative. \
                     This may work, since you have set pull-coord-start to 'yes' which modifies \
                     this value, but only for certain starting distances. If this is a mistake you \
                     may want to use geometry {} instead.",
                    geometry_name(PullGeometry::Direction)
                ));
            }
            return;
        }
        PullGeometry::Angle | PullGeometry::AngleAxis => (0.0, "[0, 180]"),
        PullGeometry::Dihedral => (-180.0, "[-180, 180]"),
        _ => return,
    };
    if c.init < range.0 || c.init > 180.0 {
        w.warning(format!(
            "The initial reference angle set by pull-coord-init ({init}) is outside of the \
             allowed range {} degrees for geometry ({name}). This may work, since you have set \
             pull-coord-start to 'yes' which modifies this value, but only for certain starting \
             angles.",
            range.1
        ));
    }
}

/// The direction of a coordinate, of length one if the geometry has one.
fn direction(
    text: &str,
    geometry: PullGeometry,
    dim: [i32; 3],
    w: &mut Warnings,
) -> GmxResult<[f64; 3]> {
    use PullGeometry::{Angle, AngleAxis, Cylinder, Direction, DirectionPeriodic};
    let v = vector(text, w)?;
    let length2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let name = geometry_name(geometry);
    if !matches!(geometry, Direction | Cylinder | DirectionPeriodic | AngleAxis) {
        if length2 > 0.0 {
            let other = if geometry == Angle { AngleAxis } else { Direction };
            w.warning(format!(
                "A pull vector is given ({}  {}  {}) but will not be used with geometry {name}. If \
                 you really want to use this vector, consider using geometry {} instead.",
                general(v[0]),
                general(v[1]),
                general(v[2]),
                geometry_name(other)
            ));
        }
        return Ok(v);
    }
    if length2 == 0.0 {
        return Err(w.end(format!("With pull geometry {name} the pull vector can not be 0,0,0")));
    }
    for (d, axis) in ['x', 'y', 'z'].into_iter().enumerate() {
        if v[d] != 0.0 && dim[d] == 0 {
            return Err(w.end(format!(
                "pull-coord-vec has non-zero {axis}-component while pull_dim for the \
                 {axis}-dimension is set to N"
            )));
        }
    }
    let scale = 1.0 / length2.sqrt();
    Ok(v.map(|x| scale * x))
}

/// Reads one coordinate; `num_groups` includes the fixed point.
fn read_coordinate(
    number: usize,
    num_groups: usize,
    mdp: &mut Mdp,
    w: &mut Warnings,
) -> GmxResult<PullCoord> {
    let option = |name: &str| format!("pull-coord{number}-{name}");
    let mut c = PullCoord {
        e_type: mdp.choice(&option("type"), &TYPES, 0, w),
        external_potential_provider: mdp.text_value(&option("potential-provider"), ""),
        expression: mdp.text_value(&option("expression"), ""),
        ..PullCoord::default()
    };
    // Only for transformations: the step of a derivative.
    mdp.real(&option("dx"), 1e-9, w);
    c.e_geom = mdp.choice(&option("geometry"), &GEOMETRIES, 0, w);
    let geometry = PullGeometry::from_i32(c.e_geom)?;
    let name = geometry_name(geometry);

    let groups_option = option("groups");
    let groups = mdp.text_value(&groups_option, "");
    let mut scan = Scan::new(groups.as_bytes());
    let given: Vec<i32> = (0..7).map_while(|_| scan.int()).collect();
    let needed = geometry.num_groups();
    if given.len() != needed {
        w.clear_line();
        w.error(format!(
            "{groups_option} should contain {needed} pull group indices with geometry {name}. \
             Found {} groups.",
            given.len()
        ));
    }
    c.group = given;
    c.group.resize(needed, 0);
    for &group in &c.group {
        if usize::try_from(group).is_ok_and(|g| g < num_groups) {
            continue;
        }
        return Err(w.end(format!(
            "{groups_option} contains an invalid pull group {group}, you should have 0 <= group \
             <= {}",
            num_groups - 1
        )));
    }

    let dim = mdp.text_value(&option("dim"), "Y Y Y");
    let origin = mdp.text_value(&option("origin"), "0.0 0.0 0.0");
    let along = mdp.text_value(&option("vec"), "0.0 0.0 0.0");
    c.start = mdp.yes(&option("start"), w);
    c.init = mdp.real(&option("init"), 0.0, w);
    c.rate = mdp.real(&option("rate"), 0.0, w);
    c.k = mdp.real(&option("k"), 0.0, w);
    c.k_b = mdp.real(&option("kB"), f64::from(c.k), w);

    // init_pull_coord
    let without_constraint = matches!(
        geometry,
        PullGeometry::Cylinder
            | PullGeometry::DirectionRelative
            | PullGeometry::Angle
            | PullGeometry::AngleAxis
            | PullGeometry::Dihedral
    );
    if c.e_type == PullType::Constraint as i32 && without_constraint {
        return Err(w.end(format!(
            "Pulling of type {} can not be combined with geometry {name}. Consider using pull type \
             {}.",
            type_name(PullType::Constraint),
            type_name(PullType::Umbrella)
        )));
    }
    if c.e_type == EXTERNAL as i32 {
        check_external(&c, number, w);
    }
    c.dim = dimensions(&dim, geometry, w)?;
    let origin = vector(&origin, w)?;
    let distance2 = origin[0] * origin[0] + origin[1] * origin[1] + origin[2] * origin[2];
    if c.group[0] != 0 && distance2 > 0.0 {
        return Err(w.end("The pull origin can only be set with an absolute reference"));
    }
    check_start(&c, geometry, w);
    c.vec = direction(&along, geometry, c.dim, w)?.map(|x| x as f32);
    c.origin = origin.map(|x| x as f32);
    Ok(c)
}

/// Reads all parameters of pulling (`read_pullparams`).
///
/// # Errors
/// GROMACS stops, or a coordinate is not implemented.
pub(crate) fn read(mdp: &mut Mdp, w: &mut Warnings) -> GmxResult<(PullParams, PullNames)> {
    let mut p = PullParams::default();
    mdp.comment("Cylinder radius for dynamic reaction force groups (nm)");
    p.cylinder_r = mdp.real("pull-cylinder-r", 1.5, w);
    p.constr_tol = mdp.real("pull-constr-tol", 1e-6, w);
    p.print_com = mdp.yes("pull-print-com", w);
    p.print_ref_value = mdp.yes("pull-print-ref-value", w);
    p.print_comp = mdp.yes("pull-print-components", w);
    p.nstxout = mdp.int("pull-nstxout", 50, w);
    p.nstfout = mdp.int("pull-nstfout", 50, w);
    p.set_pbc_ref_to_prev_step_com = mdp.yes("pull-pbc-ref-prev-step-com", w);
    p.x_out_average = mdp.yes("pull-xout-average", w);
    p.f_out_average = mdp.yes("pull-fout-average", w);
    mdp.comment("Number of pull groups");
    let num_groups = mdp.int("pull-ngroups", 1, w);
    mdp.comment("Number of pull coordinates");
    let num_coordinates = mdp.int("pull-ncoords", 1, w);
    for (n, name) in [(num_groups, "pull-ngroups"), (num_coordinates, "pull-ncoords")] {
        if n < 1 {
            return Err(w.end(format!("{name} should be >= 1")));
        }
        if n > MAX_PULL {
            return Err(w.end(format!("{name} should be <= {MAX_PULL}")));
        }
    }

    mdp.comment("Group and coordinate parameters");
    let mut names = PullNames { groups: vec![String::new()], reference_atoms: vec![-1] };
    p.group.push(PullGroup::default());
    for number in 1..=num_groups {
        let option = |name: &str| format!("pull-group{number}-{name}");
        names.groups.push(mdp.text_value(&option("name"), ""));
        let weights = mdp.text_value(&option("weights"), "");
        let pbcatom = mdp.int(&option("pbcatom"), 0, w);
        names.reference_atoms.push(pbcatom);
        let mut scan = Scan::new(weights.as_bytes());
        let weight = std::iter::from_fn(|| scan.float()).map(|v| v as f32).collect();
        p.group.push(PullGroup { ind: Vec::new(), weight, pbcatom });
    }
    for number in 1..=num_coordinates as usize {
        p.coord.push(read_coordinate(number, p.group.len(), mdp, w)?);
    }
    Ok((p, names))
}

/// Looks up the atoms of the groups and their reference atoms (`process_pull_groups`), and
/// checks which groups the coordinates have (`checkPullCoords`). `find` gives the number of a
/// group of `index`.
///
/// # Errors
/// GROMACS stops.
pub(crate) fn assign_atoms(
    p: &mut PullParams,
    names: &PullNames,
    index: &[IndexGroup],
    num_atoms: usize,
    find: impl Fn(&str) -> GmxResult<usize>,
    log: &mut Vec<String>,
    w: &Warnings,
) -> GmxResult<()> {
    let mut found = Vec::with_capacity(names.groups.len());
    for name in names.groups.iter().skip(1) {
        let atoms = &index[find(name)?].atoms;
        let outside = |a: &&i32| usize::try_from(**a).map_or(true, |a| a >= num_atoms);
        if let Some(a) = atoms.iter().find(outside) {
            let number = i64::from(*a) + 1;
            return Err(w.end(format!("Invalid atom number {number} in indexfile")));
        }
        found.push(atoms);
    }
    if let Some(fixed) = p.group.first_mut() {
        fixed.pbcatom = -1;
    }
    for (((g, group), name), atoms) in
        p.group.iter_mut().enumerate().skip(1).zip(names.groups.iter().skip(1)).zip(found)
    {
        if name.is_empty() {
            return Err(
                w.end(format!("Pull option pull_group{g} required by grompp has not been set."))
            );
        }
        log.push(format!("Pull group {g} '{name}' has {} atoms", atoms.len()));
        if atoms.is_empty() {
            return Err(w.end(format!("Pull group {g} '{name}' is empty")));
        }
        group.ind.clone_from(atoms);
        if !group.weight.is_empty() && group.weight.len() != atoms.len() {
            return Err(w.end(format!(
                "Number of weights ({}) for pull group {g} '{name}' does not match the number of \
                 atoms ({})",
                group.weight.len(),
                atoms.len()
            )));
        }
        group.pbcatom = match group.pbcatom {
            // No reference is needed.
            _ if atoms.len() == 1 => -1,
            0 => atoms[(atoms.len() - 1) / 2],
            // Below zero: cosine weights.
            a => (a - 1).max(-1),
        };
    }

    // Upstream's loop passes over every second coordinate (F-153).
    for (i, c) in p.coord.iter().enumerate().step_by(2) {
        let [first, second, ..] = c.group[..] else { continue };
        if first == second {
            return Err(
                w.end(format!("Identical pull group indices in pull-coord{}-groups", i + 1))
            );
        }
        let reference = usize::try_from(first).ok().and_then(|g| p.group.get(g));
        if c.e_geom == PullGeometry::Cylinder as i32
            && reference.is_some_and(|g| !g.weight.is_empty())
        {
            return Err(
                w.end("Weights are not supported for the reference group with cylinder pulling")
            );
        }
    }
    Ok(())
}

/// The reference value is one that the coordinate can have.
fn check_reference(geometry: PullGeometry, init: f32, w: &Warnings) -> GmxResult<()> {
    let value = general(f64::from(init));
    let message = match geometry {
        PullGeometry::Distance if init < 0.0 => format!(
            "The initial pull distance ({value}) needs to be non-negative with geometry {}. If you \
             want a signed distance, use geometry {} instead.",
            geometry_name(PullGeometry::Distance),
            geometry_name(PullGeometry::Direction)
        ),
        PullGeometry::Angle | PullGeometry::AngleAxis if !(0.0..=180.0).contains(&init) => format!(
            "The initial pull reference angle ({value}) is outside of the allowed range [0, 180] \
             degrees."
        ),
        PullGeometry::Dihedral if !(-180.0..=180.0).contains(&init) => format!(
            "The initial pull reference angle ({value}) is outside of the allowed range [-180, \
             180] degrees."
        ),
        _ => return Ok(()),
    };
    if init.is_nan() { Ok(()) } else { Err(w.end(message)) }
}

/// Checks how large the groups are, and sets the reference values of coordinates that start
/// from where the structure has them (`set_pull_init`). `lambda` is that of the masses.
///
/// # Errors
/// GROMACS stops, or a coordinate is not implemented.
pub(crate) fn set_references(
    ir: &mut InputRec,
    reference_atoms: &[i32],
    mtop: &Mtop,
    (x, b): (&[RVec], &Matrix3),
    lambda: f32,
    log: &mut Vec<String>,
    w: &mut Warnings,
) -> GmxResult<()> {
    let Some(mut pull) = Pull::new(ir, mtop, lambda)? else { return Ok(()) };
    let masses = masses(ir, mtop, lambda)?;
    let pbc = Pbc::new(pbc_type(ir)?, b)?;
    let t = ir.init_t + ir.init_step as f64 * ir.delta_t;
    let Some(p) = &mut ir.pull_params else { return Ok(()) };
    if p.set_pbc_ref_to_prev_step_com {
        pull.start_from_reference_atoms(&masses, &pbc, x)?;
    }
    pull.update_centres(&masses, &pbc, t, x, None)?;

    for (g, (group, given)) in p.group.iter().zip(reference_atoms).enumerate() {
        let (threshold, atom) = (general(f64::from(SMALL_GROUP)), group.pbcatom + 1);
        if !pull.group_obeys_pbc(g, x, &pbc, SMALL_GROUP) {
            if *given == 0 {
                w.error(format!(
                    "When the maximum distance from a pull group reference atom to other atoms in \
                     the group is larger than {threshold} times half the box size a centrally \
                     placed atom should be chosen as pbcatom. Pull group {g} is larger than that \
                     and does not have a specific atom selected as reference atom."
                ));
            } else if !p.set_pbc_ref_to_prev_step_com {
                w.error(format!(
                    "The maximum distance from the chosen PBC atom ({atom}) of pull group {g} to \
                     other atoms in the group is larger than {threshold} times half the box size. \
                     Set the pull-pbc-ref-prev-step-com option to yes."
                ));
            }
        }
        // Upstream looks for groups that are larger than 0.9 only among those that are not
        // larger than 0.5, so its warning about them never comes (F-156).
    }

    log.push("Pull group  natoms  pbc atom  distance at start  reference at t=0".to_owned());
    let PullParams { group: groups, coord, .. } = p;
    for (i, c) in coord.iter_mut().enumerate() {
        let geometry = PullGeometry::from_i32(c.e_geom)?;
        let line = |g: i32| {
            let group = usize::try_from(g).ok().and_then(|g| groups.get(g));
            let (n, atom) = group.map_or((0, 0), |g| (g.ind.len(), g.pbcatom + 1));
            format!("{g:8}  {n:8}  {atom:8}")
        };
        let lines = [line(c.group[0]), line(c.group[1])];
        let value = pull.coordinate_value(i, &pbc)? * geometry.to_user();
        if c.start {
            c.init = (value + f64::from(c.init)) as f32;
        }
        check_reference(geometry, c.init, w)?;
        let unit = if geometry.is_angle() { "deg" } else { "nm" };
        let [first, second] = lines;
        log.push(first);
        log.push(format!(
            "{second}  {} {unit}     {} {unit}",
            fmt_f(value, 10, 3),
            fmt_f(f64::from(c.init), 10, 3)
        ));
    }
    Ok(())
}
