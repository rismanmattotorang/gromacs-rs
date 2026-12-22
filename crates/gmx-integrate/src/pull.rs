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
// Ported from: src/gromacs/pulling/pull.cpp @ ee69e670
// Ported from: src/gromacs/pulling/pullutil.cpp @ ee69e670

//! Pulling on centres of mass (`pull_t`): umbrella and flat-bottomed potentials, constant
//! forces, and constraints.
//!
//! A pull coordinate is a distance, an angle or a component along a vector of the centres of
//! mass of up to six groups of atoms. [`Pull::potential`] gives the energy and the force along
//! each coordinate, [`Pull::apply_forces`] passes the forces on to the atoms, and
//! [`Pull::constrain`] moves the groups such that constrained coordinates have their values.
//!
//! Tolerance class **T0** for one thread: sums are in double precision and in the order of the
//! atoms in the group. Groups of more than 100 atoms are summed by thread upstream.
//!
//! # Differences from upstream
//!
//! * The forces between the second pair of groups are not set upstream for the geometry
//!   `direction-relative`, but added to the atoms (F-148). They are zero here.
//! * A cylinder coordinate after one of another geometry stops upstream, which mixes up the
//!   sums of the coordinates (F-149). It works here.
//! * Constraints that cannot be solved give an error; upstream goes on with positions that are
//!   not numbers. Constraints that do not converge in 100 iterations are left as they are, as
//!   upstream (F-150).
//! * Cosine weights without a periodic dimension to pull along are an error; upstream then reads
//!   in front of the coordinates.
//! * Transformation coordinates and external potentials (AWH) are not ported and refused.
//!
//! Kept as upstream: the forces on a group with cosine weights have a wrong factor (F-155),
//! which also keeps constraints on it from being met, and the sideways force of a cylinder is
//! right only if the components of its direction add up to one (F-151).

use std::f64::consts::PI;

use gmx_core::pbc::{Pbc, num_pbc_dimensions};
use gmx_core::units::{DEG2RAD, RAD2DEG};
use gmx_core::{DVec, GmxError, GmxResult, IVec, Matrix3, RVec};
use gmx_io::tpr::InputRec;
use gmx_io::tpr::modules::{PullCoord, PullParams};
use gmx_topology::Mtop;
use gmx_topology::mtop::AtomGroupType;

use crate::energy::integrator;
use crate::leapfrog::bad;
use crate::list_tuning::pbc_type;

/// Most iterations for constraints.
const MAX_ITERATIONS: usize = 100;

/// `please_cite` of `Engin2010`.
const COSINE_CITATION: &str = "
++++ PLEASE READ AND CITE THE FOLLOWING REFERENCE ++++
O. Engin, A. Villa, M. Sayar, B. Hess
Driving Forces for Adsorption of Amphiphilic Peptides to Air-Water Interface
J. Phys. Chem. B (2010)
https://doi.org/10.1021/jp1024922
-------- -------- --- Thank You --- -------- --------

";

pub mod output;

/// How a pull coordinate acts (`PullingAlgorithm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PullType {
    /// A harmonic potential.
    Umbrella,
    /// A constraint.
    Constraint,
    /// A linear potential.
    ConstantForce,
    /// A harmonic potential above the reference value.
    FlatBottom,
    /// A harmonic potential below the reference value.
    FlatBottomHigh,
}

/// What a pull coordinate is (`PullGroupGeometry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PullGeometry {
    /// The distance between two centres of mass.
    Distance,
    /// Its component along a vector.
    Direction,
    /// The same, where the first group is made of the atoms in a cylinder around the second.
    Cylinder,
    /// As [`Self::Direction`], for distances of more than half the box.
    DirectionPeriodic,
    /// The component along the vector between two more groups.
    DirectionRelative,
    /// The angle between the vectors between two pairs of groups.
    Angle,
    /// The dihedral angle of three such vectors.
    Dihedral,
    /// The angle between the vector between two groups and a given one.
    AngleAxis,
}

impl PullGeometry {
    /// The geometry with a number in a run input file.
    ///
    /// # Errors
    /// There is no such geometry, or `NotImplemented` for a transformation.
    pub fn from_i32(value: i32) -> GmxResult<Self> {
        Ok(match value {
            0 => Self::Distance,
            1 => Self::Direction,
            2 => Self::Cylinder,
            3 => Self::DirectionPeriodic,
            4 => Self::DirectionRelative,
            5 => Self::Angle,
            6 => Self::Dihedral,
            7 => Self::AngleAxis,
            8 => return Err(GmxError::NotImplemented("a transformation pull coordinate".into())),
            _ => return Err(bad(&format!("pull geometry {value}"))),
        })
    }

    /// The value is an angle.
    #[must_use]
    pub const fn is_angle(self) -> bool {
        matches!(self, Self::Angle | Self::Dihedral | Self::AngleAxis)
    }

    const fn is_directional(self) -> bool {
        matches!(
            self,
            Self::Direction | Self::DirectionPeriodic | Self::DirectionRelative | Self::Cylinder
        )
    }

    /// How many groups a coordinate has.
    #[must_use]
    pub const fn num_groups(self) -> usize {
        match self {
            Self::Dihedral => 6,
            Self::Angle | Self::DirectionRelative => 4,
            _ => 2,
        }
    }

    /// From nm or radians to nm or degrees (`pull_conversion_factor_internal2userinput`).
    #[must_use]
    pub const fn to_user(self) -> f64 {
        if self.is_angle() { RAD2DEG } else { 1.0 }
    }

    const fn to_internal(self) -> f64 {
        if self.is_angle() { DEG2RAD } else { 1.0 }
    }
}

/// How periodic images are chosen for the centre of a group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupPbc {
    None,
    ReferenceAtom,
    Cosine,
    PreviousCentre,
}

/// `pull_group_work_t`
#[derive(Debug, Clone)]
struct Group {
    atoms: Vec<usize>,
    pbc: GroupPbc,
    reference_atom: usize,
    needs_com: bool,
    /// On top of the masses; none if all are 1.
    weights: Vec<f32>,
    /// One over the weighted mass.
    mass_scale: f32,
    weight_scale: f32,
    /// Zero for a group that cannot move.
    inverse_mass: f32,
    x: DVec,
    /// After the update, before constraints.
    x_new: DVec,
    x_previous_step: DVec,
    /// The place that images are chosen for.
    x_pbc: RVec,
}

/// The atoms in a cylinder, with weights that depend on the distance from the axis.
#[derive(Debug, Clone, Default)]
struct CylinderGroup {
    weights: Vec<f32>,
    /// Mass times the gradient of the weight.
    gradient: Vec<DVec>,
    /// Along the axis.
    axial: Vec<f64>,
    mass_scale: f32,
    x: DVec,
}

/// The present state of a pull coordinate (`pull_coord_work_t`).
#[derive(Debug, Clone)]
pub struct Coordinate {
    kind: PullType,
    geometry: PullGeometry,
    groups: Vec<usize>,
    dim: IVec,
    origin: DVec,
    init: f32,
    rate: f32,
    k: f32,
    k_b: f32,
    /// The reference value (nm or radians).
    pub reference: f64,
    /// The value (nm or radians).
    pub value: f64,
    /// The force along it (kJ/mol/nm or kJ/mol/rad).
    pub force: f64,
    /// The vectors between the pairs of groups.
    pub dr: [DVec; 3],
    direction: DVec,
    direction_length: f64,
    radial_force: DVec,
    cylinder_deviation: f64,
    /// Normals of the planes of a dihedral angle.
    normals: [DVec; 2],
    cylinder: Option<Box<CylinderGroup>>,
}

impl Coordinate {
    /// The groups of atoms, where zero is a fixed point.
    #[must_use]
    pub fn groups(&self) -> &[usize] {
        &self.groups
    }

    /// The geometry.
    #[must_use]
    pub const fn geometry(&self) -> PullGeometry {
        self.geometry
    }

    /// The type.
    #[must_use]
    pub const fn kind(&self) -> PullType {
        self.kind
    }

    /// The dimensions it uses.
    #[must_use]
    pub const fn dimensions(&self) -> IVec {
        self.dim
    }

    /// The centre of the atoms in the cylinder.
    #[must_use]
    pub fn cylinder_centre(&self) -> Option<DVec> {
        self.cylinder.as_ref().map(|c| c.x)
    }

    /// `updatePullCoordReferenceValue`
    fn update_reference(&mut self, index: usize, t: f64) -> GmxResult<()> {
        if self.rate != 0.0 {
            let value = f64::from(self.init) + f64::from(self.rate) * t;
            self.reference = self.checked_reference(index, value * self.geometry.to_internal())?;
        }
        Ok(())
    }

    /// `sanitizePullCoordReferenceValue`
    fn checked_reference(&self, index: usize, value: f64) -> GmxResult<f64> {
        match self.geometry {
            PullGeometry::Distance if value < 0.0 => Err(bad(&format!(
                "Pull reference distance for coordinate {} ({value:.6}) needs to be non-negative",
                index + 1
            ))),
            PullGeometry::Angle | PullGeometry::AngleAxis if !(0.0..=PI).contains(&value) => {
                Err(bad(&format!(
                    "Pull reference angle for coordinate {} ({:.6}) needs to be in the allowed \
                     interval [0,180] deg",
                    index + 1,
                    value * RAD2DEG
                )))
            }
            PullGeometry::Dihedral => Ok(periodic(value)),
            _ => Ok(value),
        }
    }

    /// Half the shortest distance to an image, squared (`max_pull_distance2`).
    fn max_distance2(&self, pbc: &Pbc) -> f32 {
        let b = pbc.box_();
        let mut max = f32::MAX;
        for m in 0..pbc.ndim_epbc() as usize {
            let mut image = b[m][m] * b[m][m];
            if self.geometry.is_directional() {
                if self.direction[m] == 0.0 {
                    continue;
                }
                for row in &b[m + 1..] {
                    image -= row[m] * row[m];
                }
            } else {
                if self.dim[m] == 0 {
                    continue;
                }
                for d in (0..m).filter(|&d| self.dim[d] != 0) {
                    image += b[m][d] * b[m][d];
                }
            }
            // As `std::min`.
            max = if image < max { image } else { max };
        }
        (0.25 * f64::from(max)) as f32
    }

    /// The vector from one centre to another, of which `pair` is the number
    /// (`low_get_pull_coord_dr`).
    fn vector(
        &self,
        groups: &[Group],
        pbc: &Pbc,
        x: DVec,
        reference: DVec,
        pair: usize,
        max_distance2: Option<f64>,
    ) -> GmxResult<DVec> {
        // With a fixed point as the first group, this is where all vectors of the coordinate
        // start (F-154). In another place it is at zero.
        let mut reference =
            if groups[self.groups[0]].atoms.is_empty() { self.origin } else { reference };
        let mut shift = [0.0; 3];
        if self.geometry == PullGeometry::DirectionPeriodic {
            shift = scaled(self.reference, self.direction);
            add(&mut reference, shift);
        }
        let mut dr = pbc.dx_f64(x, reference);
        let directional = self.geometry.is_directional();
        let mut dr2 = 0.0;
        for m in 0..3 {
            dr[m] *= f64::from(self.dim[m]);
            if self.dim[m] != 0 && !(directional && self.direction[m] == 0.0) {
                dr2 += dr[m] * dr[m];
            }
        }
        if let Some(max) = max_distance2.filter(|&max| max > 0.0 && dr2 > 0.98 * 0.98 * max) {
            return Err(GmxError::SimulationInstability(format!(
                "Distance between pull groups {} and {} ({:.6} nm) is larger than 0.49 times the \
                 box size ({:.6}).\n{}",
                self.groups[2 * pair],
                self.groups[2 * pair + 1],
                dr2.sqrt(),
                (0.98 * 0.98 * max).sqrt(),
                if self.geometry == PullGeometry::Direction {
                    "You might want to consider using \"pull-geometry = direction-periodic\" \
                     instead.\n"
                } else {
                    ""
                }
            )));
        }
        if self.geometry == PullGeometry::DirectionPeriodic {
            add(&mut dr, shift);
        }
        Ok(dr)
    }

    /// `get_pull_coord_distance`
    fn update(&mut self, groups: &[Group], pbc: &Pbc) -> GmxResult<()> {
        let max = (self.geometry != PullGeometry::DirectionPeriodic)
            .then(|| f64::from(self.max_distance2(pbc)));
        if self.geometry == PullGeometry::DirectionRelative {
            // The direction of the last step was used for the largest distance, as upstream.
            let mut v = pbc.dx_f64(groups[self.groups[3]].x, groups[self.groups[2]].x);
            (0..3).for_each(|m| v[m] *= f64::from(self.dim[m]));
            self.direction_length = norm(v);
            self.direction = v.map(|v| v / self.direction_length);
        }
        for pair in 0..self.groups.len() / 2 {
            let from = match &self.cylinder {
                Some(cylinder) if pair == 0 => cylinder.x,
                _ => groups[self.groups[2 * pair]].x,
            };
            let to = groups[self.groups[2 * pair + 1]].x;
            self.dr[pair] = self.vector(groups, pbc, to, from, pair, max)?;
        }
        self.value = match self.geometry {
            PullGeometry::Distance => norm(self.dr[0]),
            PullGeometry::Direction
            | PullGeometry::DirectionPeriodic
            | PullGeometry::DirectionRelative
            | PullGeometry::Cylinder => {
                let mut value = 0.0;
                for m in 0..3 {
                    value += self.direction[m] * self.dr[0][m];
                }
                value
            }
            PullGeometry::Angle => angle(self.dr[0], self.dr[1]),
            PullGeometry::AngleAxis => angle(self.dr[0], self.direction),
            PullGeometry::Dihedral => {
                let dr32 = scaled(-1.0, self.dr[1]);
                self.normals = [cross(self.dr[0], dr32), cross(dr32, self.dr[2])];
                let phi = angle(self.normals[0], self.normals[1]);
                let sign = if dot(self.dr[0], self.normals[1]) < 0.0 { 1.0 } else { -1.0 };
                sign * phi
            }
        };
        Ok(())
    }

    /// The value minus the reference value, both updated (`get_pull_coord_deviation`).
    fn deviation(&mut self, index: usize, groups: &[Group], pbc: &Pbc, t: f64) -> GmxResult<f64> {
        self.update_reference(index, t)?;
        self.update(groups, pbc)?;
        let deviation = self.value - self.reference;
        Ok(match self.geometry {
            // There is no direction to act along.
            PullGeometry::Distance if self.value == 0.0 => 0.0,
            PullGeometry::Dihedral => periodic(deviation),
            _ => deviation,
        })
    }

    /// The forces between the pairs of groups (`calculateVectorForces`).
    fn vector_forces(&self) -> [DVec; 3] {
        let mut out = [[0.0; 3]; 3];
        match self.geometry {
            PullGeometry::Distance => {
                let inverse = if self.value > 0.0 { 1.0 / self.value } else { 0.0 };
                out[0] = self.dr[0].map(|dr| self.force * dr * inverse);
            }
            PullGeometry::Angle | PullGeometry::AngleAxis => {
                let cosine = self.value.cos();
                let square = cosine * cosine;
                // The direction is not defined for 0 and 180 degrees.
                if square < 1.0 {
                    let a = -(1.0 / (1.0 - square).sqrt());
                    let b = a * cosine;
                    let inverse = 1.0 / norm(self.dr[0]);
                    let first = scaled(inverse, self.dr[0]);
                    let (second, inverse2) = if self.geometry == PullGeometry::Angle {
                        let inverse = 1.0 / norm(self.dr[1]);
                        (scaled(inverse, self.dr[1]), inverse)
                    } else {
                        (self.direction, 0.0)
                    };
                    for m in 0..3 {
                        out[0][m] = self.force * inverse * (a * second[m] - b * first[m]);
                        if self.geometry == PullGeometry::Angle {
                            out[1][m] = self.force * inverse2 * (a * first[m] - b * second[m]);
                        }
                    }
                }
            }
            PullGeometry::Dihedral => {
                let [m, n] = self.normals;
                let (m2, n2) = (dot(m, m), dot(n, n));
                let dr32 = scaled(-1.0, self.dr[1]);
                let distance2 = dot(dr32, dr32);
                let tolerance = distance2 * f64::from(f32::EPSILON);
                if m2 > tolerance && n2 > tolerance {
                    let inverse = 1.0 / distance2.sqrt();
                    let inverse2 = inverse * inverse;
                    let distance = distance2 * inverse;
                    let first = self.force * distance / m2;
                    out[0] = scaled(-first, m);
                    let last = -self.force * distance / n2;
                    out[2] = scaled(last, n);
                    let a = -dot(self.dr[0], dr32) * inverse2;
                    let b = -dot(self.dr[2], dr32) * inverse2;
                    let (u, v) = (scaled(-a, out[0]), scaled(b, out[2]));
                    out[1] = std::array::from_fn(|m| u[m] - v[m]);
                }
            }
            _ => out[0] = self.direction.map(|v| self.force * v),
        }
        out
    }
}

/// Pulling (`pull_t`).
#[derive(Debug, Clone)]
pub struct Pull {
    params: PullParams,
    groups: Vec<Group>,
    coordinates: Vec<Coordinate>,
    /// Dimension of cosine weights.
    cosine: Option<usize>,
    /// What the log says about it.
    description: String,
}

fn dot(a: DVec, b: DVec) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: DVec) -> f64 {
    dot(a, a).sqrt()
}

fn scaled(a: f64, v: DVec) -> DVec {
    v.map(|v| a * v)
}

fn add(a: &mut DVec, b: DVec) {
    (0..3).for_each(|m| a[m] += b[m]);
}

fn cross(a: DVec, b: DVec) -> DVec {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn angle(a: DVec, b: DVec) -> f64 {
    norm(cross(a, b)).atan2(dot(a, b))
}

/// Moves an angle by one turn into [-π, π) (`make_periodic_2pi`).
fn periodic(x: f64) -> f64 {
    if x >= PI {
        x - 2.0 * PI
    } else if x < -PI {
        x + 2.0 * PI
    } else {
        x
    }
}

fn atan2_positive(y: f64, x: f64) -> f64 {
    let a = y.atan2(x);
    if a < 0.0 { a + 2.0 * PI } else { a }
}

fn to_f64(v: RVec) -> DVec {
    v.map(f64::from)
}

impl Group {
    /// The sums of `sum_com_part` and the centre that follows from them.
    fn update(&mut self, masses: &[f32], pbc: &Pbc, x: &[RVec], x_new: Option<&[RVec]>) {
        let (mut wm, mut wwm) = (0.0_f64, 0.0_f64);
        let (mut sum, mut sum_new) = ([0.0_f64; 3], [0.0_f64; 3]);
        if let [only] = self.atoms[..]
            && masses[only] == 0.0
        {
            // The mass does not matter.
            sum = to_f64(x[only]);
            (wm, wwm) = (1.0, 1.0);
        } else {
            for (i, &a) in self.atoms.iter().enumerate() {
                let mut mass = masses[a];
                if let Some(w) = self.weights.get(i) {
                    mass *= w;
                    wwm += f64::from(mass * w);
                }
                wm += f64::from(mass);
                let dx = match self.pbc {
                    GroupPbc::None => x[a],
                    _ => pbc.dx(x[a], self.x_pbc),
                };
                for d in 0..3 {
                    sum[d] += f64::from(mass * dx[d]);
                }
                if let Some(x_new) = x_new {
                    for d in 0..3 {
                        sum_new[d] += f64::from(match self.pbc {
                            GroupPbc::None => mass * x_new[a][d],
                            _ => mass * (dx[d] + x_new[a][d] - x[a][d]),
                        });
                    }
                }
            }
        }
        if self.weights.is_empty() {
            wwm = wm;
        }
        self.mass_scale = (1.0 / wm) as f32;
        if self.inverse_mass != 0.0 {
            self.weight_scale = (wm / wwm) as f32;
            self.inverse_mass = (wwm / (wm * wm)) as f32;
        }
        let scale = f64::from(self.mass_scale);
        for d in 0..3 {
            self.x[d] = sum[d] * scale;
            if x_new.is_some() {
                self.x_new[d] = sum_new[d] * scale;
            }
            if self.pbc != GroupPbc::None {
                self.x[d] += f64::from(self.x_pbc[d]);
                if x_new.is_some() {
                    self.x_new[d] += f64::from(self.x_pbc[d]);
                }
            }
        }
    }

    /// The same with weights of a cosine over the box (`sum_com_part_cosweight`).
    fn update_cosine(
        &mut self,
        masses: &[f32],
        x: &[RVec],
        x_new: Option<&[RVec]>,
        dim: usize,
        two_pi_box: f32,
    ) {
        let (mut c, mut s) = (0.0_f64, 0.0_f64);
        let (mut cc, mut cs, mut ss) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut c_new, mut s_new) = (0.0_f64, 0.0_f64);
        for &a in &self.atoms {
            let m = masses[a];
            let phase = x[a][dim] * two_pi_box;
            let (cw, sw) = (phase.cos(), phase.sin());
            c += f64::from(cw * m);
            s += f64::from(sw * m);
            cc += f64::from(cw * cw * m);
            cs += f64::from(cw * sw * m);
            ss += f64::from(sw * sw * m);
            if let Some(x_new) = x_new {
                let phase = x_new[a][dim] * two_pi_box;
                c_new += f64::from(phase.cos() * m);
                s_new += f64::from(phase.sin() * m);
            }
        }
        self.x[dim] = atan2_positive(s, c) / f64::from(two_pi_box);
        let wm = (c * c + s * s).sqrt();
        let wwm = (cc * c * c + cs * c * s + ss * s * s) / (wm * wm);
        self.mass_scale = (1.0 / wm) as f32;
        self.weight_scale = (wm / wwm) as f32;
        self.inverse_mass = (wwm / (wm * wm)) as f32;
        c *= f64::from(self.inverse_mass);
        s *= f64::from(self.inverse_mass);
        self.weights.clear();
        self.weights.extend(self.atoms.iter().map(|&a| {
            let phase = two_pi_box * x[a][dim];
            (c * f64::from(phase.cos()) + s * f64::from(phase.sin())) as f32
        }));
        if x_new.is_some() {
            self.x_new[dim] = atan2_positive(s_new, c_new) / f64::from(two_pi_box);
        }
    }

    /// `apply_forces_grp`
    fn apply(&self, masses: &[f32], force: DVec, sign: f64, f: &mut [RVec]) {
        if let [only] = self.atoms[..] {
            for d in 0..3 {
                f[only][d] = (f64::from(f[only][d]) + sign * force[d]) as f32;
            }
            return;
        }
        let scale = f64::from(self.mass_scale);
        for (i, &a) in self.atoms.iter().enumerate() {
            let mut mass = f64::from(masses[a]);
            if let Some(&w) = self.weights.get(i) {
                mass *= f64::from(w);
            }
            for d in 0..3 {
                f[a][d] = (f64::from(f[a][d]) + sign * mass * force[d] * scale) as f32;
            }
        }
    }
}

impl Pull {
    /// Prepares pulling as the run input wants it (`init_pull`); `None` without pulling. The
    /// masses of the groups are those at `lambda`.
    ///
    /// # Errors
    /// A combination of settings that does not work, or groups that are not in the topology.
    /// `NotImplemented` for external potentials and transformation coordinates.
    pub fn new(ir: &InputRec, mtop: &Mtop, lambda: f32) -> GmxResult<Option<Self>> {
        let Some(params) = ir.pull_params.as_ref().filter(|_| ir.pull) else { return Ok(None) };
        if params.group.first().is_none_or(|g| !g.ind.is_empty()) {
            return Err(bad("pull group 0 has to be the fixed point"));
        }
        let mut coordinates = Vec::with_capacity(params.coord.len());
        for (i, c) in params.coord.iter().enumerate() {
            coordinates.push(new_coordinate(c, i, params.group.len())?);
        }
        let num_pbc = num_pbc_dimensions(pbc_type(ir)?)? as usize;
        let mut pull = Self {
            params: params.clone(),
            groups: Vec::with_capacity(params.group.len()),
            coordinates,
            cosine: None,
            description: String::new(),
        };
        pull.description = pull.describe();
        let atoms: Vec<_> = mtop.atoms().collect();
        for index in 0..params.group.len() {
            let group = pull.new_group(ir, mtop, &atoms, index, lambda, num_pbc)?;
            pull.groups.push(group);
        }
        let is_weighted = |g: &Group| g.needs_com && g.pbc == GroupPbc::Cosine;
        if pull.cosine.is_none() && pull.groups.iter().any(is_weighted) {
            return Err(bad("cosine weighting without a periodic dimension to pull along"));
        }
        for c in &mut pull.coordinates {
            if c.geometry == PullGeometry::Cylinder {
                if pull.groups[c.groups[0]].atoms.is_empty() {
                    return Err(bad(
                        "A cylinder pull group is not supported when using absolute reference!",
                    ));
                }
                c.cylinder = Some(Box::default());
            }
        }
        Ok(Some(pull))
    }

    /// The first lines of the log (`init_pull`).
    fn describe(&self) -> String {
        let mut s = "\n".to_owned();
        if self.has_potential() {
            s += "Will apply potential COM pulling\n";
        }
        if self.has_constraint() {
            s += "Will apply constraint COM pulling\n";
        }
        let plural = |n: usize| if n == 1 { "" } else { "s" };
        let (coordinates, groups) = (self.coordinates.len(), self.params.group.len() - 1);
        s += &format!(
            "with {coordinates} pull coordinate{} and {groups} group{}\n",
            plural(coordinates),
            plural(groups)
        );
        if self
            .coordinates
            .iter()
            .any(|c| c.groups[..2].iter().any(|&g| self.params.group[g].ind.is_empty()))
        {
            s += "with an absolute reference\n";
        }
        let mut cosine = false;
        for (i, group) in self.params.group.iter().enumerate().skip(1) {
            if group.ind.len() > 1 && group.pbcatom < 0 {
                s += &format!("Cosine weighting is used for group {i}\n");
                cosine = true;
            }
        }
        if cosine {
            s += COSINE_CITATION;
        }
        s
    }

    /// One group, with its masses (`init_pull_group_index`).
    fn new_group(
        &mut self,
        ir: &InputRec,
        mtop: &Mtop,
        topology: &[gmx_topology::mtop::GlobalAtom<'_>],
        index: usize,
        lambda: f32,
        num_pbc: usize,
    ) -> GmxResult<Group> {
        let input = &self.params.group[index];
        let atom = |a: i32| {
            usize::try_from(a).ok().filter(|&a| a < topology.len()).ok_or_else(|| {
                bad(&format!(
                    "pull group {index} has atom {}, which is not there",
                    i64::from(a) + 1
                ))
            })
        };
        let atoms = input.ind.iter().map(|&a| atom(a)).collect::<GmxResult<Vec<_>>>()?;
        let pbc = match (atoms.len(), input.pbcatom) {
            (0 | 1, _) => GroupPbc::None,
            (_, a) if a < 0 => GroupPbc::Cosine,
            _ if self.params.set_pbc_ref_to_prev_step_com => GroupPbc::PreviousCentre,
            _ => GroupPbc::ReferenceAtom,
        };
        let reference_atom =
            if atoms.len() > 1 && input.pbcatom >= 0 { atom(input.pbcatom)? } else { 0 };
        let mut group = Group {
            pbc,
            reference_atom,
            // The first group of a cylinder is only looked at in the cylinder.
            needs_com: index > 0
                && self.coordinates.iter().any(|c| {
                    let first = usize::from(c.geometry == PullGeometry::Cylinder);
                    c.groups[first..].contains(&index)
                }),
            weights: Vec::new(),
            mass_scale: 0.0,
            weight_scale: 1.0,
            inverse_mass: 0.0,
            x: [0.0; 3],
            x_new: [0.0; 3],
            x_previous_step: [0.0; 3],
            x_pbc: [0.0; 3],
            atoms,
        };
        if group.atoms.is_empty() {
            return Ok(group);
        }
        if !input.weight.is_empty() && input.weight.len() != group.atoms.len() {
            return Err(bad(&format!("pull group {index}: not one weight for each atom")));
        }
        let (mut dimensions, mut constrained) = ([false; 3], [false; 3]);
        for c in self.coordinates.iter().filter(|c| c.groups.contains(&index)) {
            for d in (0..3).filter(|&d| c.dim[d] == 1) {
                dimensions[d] = true;
                constrained[d] |= c.kind == PullType::Constraint;
            }
        }
        if pbc == GroupPbc::Cosine {
            if !input.weight.is_empty() {
                return Err(bad(
                    "Pull groups can not have relative weights and cosine weighting at same time",
                ));
            }
            for d in (0..num_pbc).filter(|&d| dimensions[d]) {
                if self.cosine.is_some_and(|other| other != d) {
                    return Err(bad(
                        "Can only use cosine weighting with pulling in one dimension (use mdp \
                         option pull-coord?-dim)",
                    ));
                }
                self.cosine = Some(d);
            }
        }

        let minimization = integrator::is_energy_minimization(ir.e_i);
        let brownian = ir.e_i == integrator::BD;
        let store = !input.weight.is_empty() || minimization || brownian;
        let is_constraint = constrained.iter().any(|&c| c);
        let mut frozen = 0;
        let (mut mass, mut wm, mut wwm) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (i, &a) in group.atoms.iter().enumerate() {
            if is_constraint && !ir.opts.n_freeze.is_empty() {
                let freeze = usize::from(mtop.groups.group_of(AtomGroupType::Freeze, a));
                let freeze = ir.opts.n_freeze.get(freeze).copied().unwrap_or_default();
                frozen += (0..3).filter(|&d| constrained[d] && freeze[d] != 0).count();
            }
            let atom = topology[a].atom;
            let mut m =
                if ir.efep == 0 { atom.m } else { (1.0 - lambda) * atom.m + lambda * atom.m_b };
            let mut w = input.weight.get(i).copied().unwrap_or(1.0);
            // The integrator has other masses, or none: the true one goes into the weight.
            if minimization {
                w *= m;
                m = 1.0;
            } else if brownian {
                let step = if ir.bd_fric == 0.0 {
                    let t =
                        usize::from(mtop.groups.group_of(AtomGroupType::TemperatureCoupling, a));
                    let tau = ir.opts.tau_t.get(t).ok_or_else(|| bad("no coupling time"))?;
                    (ir.delta_t / f64::from(*tau)) as f32
                } else {
                    (f64::from(ir.bd_fric) * ir.delta_t) as f32
                };
                w *= m / step;
                m = step;
            }
            if store {
                group.weights.push(w);
            }
            mass += f64::from(m);
            wm += f64::from(m * w);
            wwm += f64::from(m * w * w);
        }
        if wm == 0.0 {
            // The mass of a single atom does not matter for a potential.
            if group.atoms.len() == 1 && !is_constraint {
                wwm = 1.0;
            } else {
                return Err(bad(&format!(
                    "The total{} mass of pull group {index} is zero",
                    if input.weight.is_empty() { "" } else { " weighted" }
                )));
            }
        }
        let mut line =
            format!("Pull group {index}: {:5} atoms, mass {mass:9.3}", group.atoms.len());
        if store {
            line += &format!(", weighted mass {:9.3}", wm * wm / wwm);
        }
        if pbc == GroupPbc::Cosine {
            line += ", cosine weighting will be used";
        }
        line += "\n";
        // Minus one until the masses are known.
        group.inverse_mass = -1.0;
        if frozen > 0 {
            let all = group.atoms.len() * constrained.iter().filter(|&&c| c).count();
            if frozen < all {
                line += &format!(
                    "\nWARNING: In pull group {index} some, but not all of the degrees of freedom\n         \
                     that are subject to pulling are frozen.\n         \
                     For constraint pulling the whole group will be frozen.\n\n"
                );
            }
            group.inverse_mass = 0.0;
            group.weight_scale = 1.0;
        }
        self.description += &line;
        Ok(group)
    }

    /// What the log says about pulling at the start.
    #[must_use]
    pub fn description(&self) -> &str {
        &self.description
    }

    /// The parameters.
    #[must_use]
    pub const fn params(&self) -> &PullParams {
        &self.params
    }

    /// The coordinates.
    #[must_use]
    pub fn coordinates(&self) -> &[Coordinate] {
        &self.coordinates
    }

    /// The centre of a group.
    #[must_use]
    pub fn centre(&self, group: usize) -> DVec {
        self.groups.get(group).map_or([0.0; 3], |g| g.x)
    }

    /// The centre of each group before the present step, for a checkpoint
    /// (`prevStepPullCom`).
    #[must_use]
    pub fn previous_centres(&self) -> Vec<DVec> {
        self.groups.iter().map(|g| g.x_previous_step).collect()
    }

    /// Goes on with these centres (`setPrevStepPullCom`).
    ///
    /// # Errors
    /// There is not one for each group.
    pub fn restore_previous_centres(&mut self, centres: &[DVec]) -> GmxResult<()> {
        if centres.len() != self.groups.len() {
            return Err(bad("the checkpoint has another number of pull groups"));
        }
        for (group, &x) in self.groups.iter_mut().zip(centres) {
            group.x_previous_step = x;
        }
        Ok(())
    }

    /// A coordinate has a potential.
    #[must_use]
    pub fn has_potential(&self) -> bool {
        self.coordinates.iter().any(|c| c.kind != PullType::Constraint)
    }

    /// A coordinate is constrained.
    #[must_use]
    pub fn has_constraint(&self) -> bool {
        self.coordinates.iter().any(|c| c.kind == PullType::Constraint)
    }

    fn check(&self, masses: &[f32], x: &[RVec]) -> GmxResult<()> {
        let atoms = self.groups.iter().flat_map(|g| {
            g.atoms.iter().chain((g.pbc == GroupPbc::ReferenceAtom).then_some(&g.reference_atom))
        });
        let largest = atoms.max().copied().unwrap_or(0);
        if largest >= masses.len() || largest >= x.len() {
            return Err(bad("pull groups with atoms that are not there"));
        }
        Ok(())
    }

    /// The first centres of groups that choose images by the centre in the step before, with
    /// the reference atom instead (`initPullComFromPrevStep`).
    ///
    /// # Errors
    /// The arrays have too few atoms.
    pub fn start_from_reference_atoms(
        &mut self,
        masses: &[f32],
        pbc: &Pbc,
        x: &[RVec],
    ) -> GmxResult<()> {
        self.check(masses, x)?;
        for group in &mut self.groups {
            if group.needs_com && group.pbc == GroupPbc::PreviousCentre {
                group.x_pbc =
                    *x.get(group.reference_atom).ok_or_else(|| bad("no reference atom"))?;
                group.update(masses, pbc, x, None);
                group.x_previous_step = group.x;
            }
        }
        Ok(())
    }

    /// The centres are now those of the step before (`updatePrevStepPullCom`).
    pub fn end_step(&mut self) {
        for group in self.groups.iter_mut().filter(|g| g.needs_com) {
            group.x_previous_step = group.x;
        }
    }

    /// The centres of all groups, for constraints also of the new positions
    /// (`pull_calc_coms`).
    ///
    /// # Errors
    /// Arrays with too few atoms, cosine weights along a tilted box vector, or a cylinder
    /// without atoms.
    pub fn update_centres(
        &mut self,
        masses: &[f32],
        pbc: &Pbc,
        t: f64,
        x: &[RVec],
        x_new: Option<&[RVec]>,
    ) -> GmxResult<()> {
        self.check(masses, x)?;
        if let Some(x_new) = x_new {
            self.check(masses, x_new)?;
        }
        let b = pbc.box_();
        let mut two_pi_box = 0.0;
        if let Some(d) = self.cosine {
            if (d + 1..pbc.ndim_epbc() as usize).any(|m| b[m][d] != 0.0) {
                return Err(bad("Can not do cosine weighting for triclinic dimensions"));
            }
            two_pi_box = (2.0 * PI / f64::from(b[d][d])) as f32;
        }
        for group in self.groups.iter_mut().filter(|g| g.needs_com) {
            match (group.pbc, self.cosine) {
                (GroupPbc::Cosine, Some(d)) => {
                    group.update_cosine(masses, x, x_new, d, two_pi_box);
                    continue;
                }
                (GroupPbc::ReferenceAtom, _) => group.x_pbc = x[group.reference_atom],
                (GroupPbc::PreviousCentre, _) => {
                    group.x_pbc = group.x_previous_step.map(|x| x as f32);
                }
                _ => {}
            }
            group.update(masses, pbc, x, x_new);
        }
        self.update_cylinders(masses, pbc, t, x)
    }

    /// `make_cyl_refgrps`
    fn update_cylinders(&mut self, masses: &[f32], pbc: &Pbc, t: f64, x: &[RVec]) -> GmxResult<()> {
        let radius = self.params.cylinder_r;
        let inverse_r2 = 1.0 / f64::from(radius * radius);
        for (index, c) in self.coordinates.iter_mut().enumerate() {
            let Some(cylinder) = &mut c.cylinder else { continue };
            if c.rate != 0.0 {
                c.reference = f64::from(c.init) + f64::from(c.rate) * t;
            }
            // Where the cylinder is expected, for the images of the atoms.
            let centre = self.groups[c.groups[1]].x;
            let expected: DVec = std::array::from_fn(|d| centre[d] - c.direction[d] * c.reference);
            let place = expected.map(|x| x as f32);
            let direction = c.direction.map(|v| v as f32);
            let atoms = &self.groups[c.groups[0]].atoms;
            cylinder.weights.clear();
            cylinder.weights.resize(atoms.len(), 0.0);
            cylinder.gradient.resize(atoms.len(), [0.0; 3]);
            cylinder.axial.resize(atoms.len(), 0.0);
            let (mut sum, mut wm) = (0.0_f64, 0.0_f64);
            let (mut radial0, mut radial1) = ([0.0_f64; 3], [0.0_f64; 3]);
            for (i, &a) in atoms.iter().enumerate() {
                let dx = pbc.dx_aiuc(x[a], place).0;
                let axial =
                    f64::from(direction[0] * dx[0] + direction[1] * dx[1] + direction[2] * dx[2]);
                let mut radial = [0.0; 3];
                let mut r2 = 0.0;
                for m in 0..3 {
                    radial[m] = f64::from(dx[m]) - axial * f64::from(direction[m]);
                    r2 += radial[m] * radial[m];
                }
                let r2 = r2 * inverse_r2;
                if r2 < 1.0 {
                    let mass = f64::from(masses[a]);
                    let weight = 1.0 + (-2.0 + r2) * r2;
                    let slope = (-4.0 + 4.0 * r2) * inverse_r2;
                    cylinder.weights[i] = weight as f32;
                    sum += mass * weight * axial;
                    wm += mass * weight;
                    let gradient = scaled(mass * slope, radial);
                    cylinder.gradient[i] = gradient;
                    cylinder.axial[i] = axial;
                    add(&mut radial0, gradient);
                    add(&mut radial1, gradient.map(|g| g * axial));
                }
            }
            if wm == 0.0 {
                return Err(bad(&format!(
                    "The mass of the cylinder selection of pull group {0} is zero. This means \
                     that group {0} does not cover the whole area. Maybe you did not put the \
                     correct group as group 1 in the pull coordinate?",
                    index + 1
                )));
            }
            cylinder.mass_scale = (1.0 / wm) as f32;
            c.cylinder_deviation = 0.0;
            for m in 0..3 {
                let distance = -c.direction[m] * sum * f64::from(cylinder.mass_scale);
                cylinder.x[m] = expected[m] - distance;
                // The sum of the components, as upstream, is right for the direction of a box vector
                // along an axis, but not for the opposite one (F-151).
                c.cylinder_deviation += distance;
            }
            for m in 0..3 {
                c.radial_force[m] = (radial1[m] + radial0[m] * c.cylinder_deviation) / wm;
            }
        }
        Ok(())
    }

    /// The energy (kJ/mol) and the forces along the coordinates (`pull_potential`), for
    /// [`Self::apply_forces`]. Adds the derivative with respect to λ of the restraints to
    /// `dvdl`.
    ///
    /// # Errors
    /// As [`Self::update_centres`], or groups at almost half the box from each other.
    pub fn potential(
        &mut self,
        masses: &[f32],
        pbc: &Pbc,
        t: f64,
        lambda: f32,
        x: &[RVec],
        dvdl: &mut f32,
    ) -> GmxResult<f32> {
        self.update_centres(masses, pbc, t, x, None)?;
        let (mut energy, mut slope) = (0.0_f32, 0.0_f32);
        for (i, c) in self.coordinates.iter_mut().enumerate() {
            c.force = 0.0;
            if c.kind == PullType::Constraint {
                continue;
            }
            let mut deviation = c.deviation(i, &self.groups, pbc, t)?;
            let k = ((1.0 - f64::from(lambda)) * f64::from(c.k) + f64::from(lambda * c.k_b)) as f32;
            let (k, dk) = (f64::from(k), f64::from(c.k_b - c.k));
            if c.kind == PullType::ConstantForce {
                c.force += -k;
                energy = (f64::from(energy) + k * c.value) as f32;
                slope = (f64::from(slope) + dk * c.value) as f32;
                continue;
            }
            if (c.kind == PullType::FlatBottom && deviation < 0.0)
                || (c.kind == PullType::FlatBottomHigh && deviation > 0.0)
            {
                deviation = 0.0;
            }
            c.force += -k * deviation;
            energy = (f64::from(energy) + 0.5 * k * (deviation * deviation)) as f32;
            slope = (f64::from(slope) + 0.5 * dk * (deviation * deviation)) as f32;
        }
        *dvdl += slope;
        Ok(energy)
    }

    /// Adds the forces of the potentials to the atoms and returns their virial
    /// (`pull_apply_forces`).
    ///
    /// # Errors
    /// The arrays have too few atoms.
    pub fn apply_forces(&self, masses: &[f32], f: &mut [RVec]) -> GmxResult<Matrix3> {
        self.check(masses, f)?;
        let mut virial = [[0.0_f32; 3]; 3];
        for c in self.coordinates.iter().rev().filter(|c| c.kind != PullType::Constraint) {
            let forces = c.vector_forces();
            let pairs = c.groups.len() / 2;
            if c.geometry != PullGeometry::DirectionPeriodic {
                for (force, dr) in forces.iter().zip(&c.dr).take(pairs) {
                    for (row, force) in virial.iter_mut().zip(force) {
                        for (v, dr) in row.iter_mut().zip(dr) {
                            *v = (f64::from(*v) - 0.5 * force * dr) as f32;
                        }
                    }
                }
            }
            let group = |i: usize| &self.groups[c.groups[i]];
            if let Some(cylinder) = &c.cylinder {
                apply_cylinder(cylinder, &group(0).atoms, masses, forces[0], c, f);
                let total = std::array::from_fn(|d| forces[0][d] + c.force * c.radial_force[d]);
                group(1).apply(masses, total, 1.0, f);
                continue;
            }
            if c.geometry == PullGeometry::DirectionRelative {
                // The torque on the two groups that define the direction.
                let along = {
                    let mut along = 0.0;
                    for m in 0..3 {
                        along += c.dr[0][m] * c.direction[m];
                    }
                    along
                };
                let force = std::array::from_fn(|m| {
                    (c.dr[0][m] - along * c.direction[m]) / c.direction_length * c.force
                });
                group(2).apply(masses, force, -1.0, f);
                group(3).apply(masses, force, 1.0, f);
            }
            for (pair, &force) in forces.iter().enumerate().take(pairs) {
                if pair == 1 && c.geometry == PullGeometry::DirectionRelative {
                    // Upstream adds forces that it has not set (F-148).
                    continue;
                }
                if !group(2 * pair).atoms.is_empty() {
                    group(2 * pair).apply(masses, force, -1.0, f);
                }
                group(2 * pair + 1).apply(masses, force, 1.0, f);
            }
        }
        Ok(virial)
    }

    /// Sets the forces of constraints to zero, before the first of several calls of
    /// [`Self::constrain`] in a step (`clear_pull_forces`).
    pub fn clear_forces(&mut self) {
        self.coordinates.iter_mut().for_each(|c| c.force = 0.0);
    }

    /// Moves the groups of constrained coordinates, and changes the velocities to match
    /// (`pull_constraint`). `x` are the positions before the step. Subtracts the virial.
    ///
    /// # Errors
    /// As [`Self::update_centres`], or a constraint that cannot be met.
    #[allow(clippy::too_many_arguments)]
    pub fn constrain(
        &mut self,
        masses: &[f32],
        pbc: &Pbc,
        dt: f64,
        t: f64,
        x: &[RVec],
        x_new: &mut [RVec],
        mut v: Option<&mut [RVec]>,
        virial: Option<&mut Matrix3>,
    ) -> GmxResult<()> {
        if v.as_ref().is_some_and(|v| v.len() < x_new.len()) {
            return Err(bad("pull constraints: velocities of too few atoms"));
        }
        self.update_centres(masses, pbc, t, x, Some(x_new))?;
        let mut moved: Vec<DVec> = self.groups.iter().map(|g| g.x_new).collect();
        let mut directions = vec![[0.0; 3]; self.coordinates.len()];
        let mut total = vec![0.0_f64; self.coordinates.len()];
        let constrained: Vec<usize> = (0..self.coordinates.len())
            .filter(|&c| self.coordinates[c].kind == PullType::Constraint)
            .collect();
        for &i in &constrained {
            let c = &mut self.coordinates[i];
            c.update(&self.groups, pbc)?;
            directions[i] = if c.geometry == PullGeometry::Distance {
                c.dr[0]
            } else {
                scaled(dot(c.direction, c.dr[0]), c.direction)
            };
            if dot(directions[i], directions[i]) == 0.0 {
                return Err(bad(&format!(
                    "Distance for pull coordinate {} is zero with constraint pulling, which is \
                     not allowed.",
                    i + 1
                )));
            }
        }
        for _ in 0..MAX_ITERATIONS {
            for &i in &constrained {
                self.coordinates[i].update_reference(i, t)?;
                self.correct(i, pbc, directions[i], &mut moved, &mut total[i])?;
            }
            let mut converged = true;
            for &i in &constrained {
                let c = &self.coordinates[i];
                let [a, b] = [c.groups[0], c.groups[1]];
                let dr = c.vector(&self.groups, pbc, moved[b], moved[a], 0, None)?;
                let value = if c.geometry == PullGeometry::Distance {
                    norm(dr)
                } else {
                    dot(scaled(dot(dr, c.direction), c.direction), c.direction)
                };
                converged &= (value - c.reference).abs() < f64::from(self.params.constr_tol);
            }
            if converged {
                break;
            }
        }
        let inverse_dt = (1.0 / dt) as f32;
        for (group, moved) in self.groups.iter().zip(&moved) {
            let dr: DVec = std::array::from_fn(|d| moved[d] - group.x_new[d]);
            if dot(dr, dr) == 0.0 {
                continue;
            }
            let dr = dr.map(|dr| dr as f32);
            for (j, &a) in group.atoms.iter().enumerate() {
                let dx = match group.weights.get(j) {
                    Some(w) => dr.map(|dr| group.weight_scale * w * dr),
                    None => dr,
                };
                for d in 0..3 {
                    x_new[a][d] += dx[d];
                    if let Some(v) = &mut v {
                        v[a][d] += inverse_dt * dx[d];
                    }
                }
            }
        }
        let mut sum = [[0.0_f32; 3]; 3];
        if let Some(virial) = &virial {
            sum = **virial;
        }
        for &i in &constrained {
            let c = &mut self.coordinates[i];
            let inverse_mass =
                self.groups[c.groups[0]].inverse_mass + self.groups[c.groups[1]].inverse_mass;
            c.force += total[i] / (f64::from(inverse_mass) * dt * dt);
            if c.geometry != PullGeometry::DirectionPeriodic {
                let force = c.force / norm(directions[i]);
                for (row, a) in sum.iter_mut().zip(directions[i]) {
                    for (v, b) in row.iter_mut().zip(directions[i]) {
                        *v = (f64::from(*v) - 0.5 * force * a * b) as f32;
                    }
                }
            }
        }
        if let Some(virial) = virial {
            *virial = sum;
        }
        Ok(())
    }

    /// One correction of a constraint, as in SHAKE.
    fn correct(
        &self,
        index: usize,
        pbc: &Pbc,
        direction: DVec,
        moved: &mut [DVec],
        total: &mut f64,
    ) -> GmxResult<()> {
        let c = &self.coordinates[index];
        let [a, b] = [c.groups[0], c.groups[1]];
        let dr = c.vector(&self.groups, pbc, moved[b], moved[a], 0, None)?;
        let inverse = [a, b].map(|g| self.groups[g].inverse_mass);
        let rm = 1.0 / f64::from(inverse[0] + inverse[1]);
        let [inverse_a, inverse_b] = inverse.map(f64::from);
        let (lambda, along) = if c.geometry == PullGeometry::Distance {
            if c.reference <= 0.0 {
                return Err(bad(&format!(
                    "The pull constraint reference distance for group {index} is <= 0 ({:.6})",
                    c.reference
                )));
            }
            let qa = dot(direction, direction);
            let qb = dot(dr, direction) * 2.0;
            let qc = dot(dr, dr) - c.reference * c.reference;
            let root = (qb * qb - 4.0 * qa * qc).sqrt();
            let lambda = if qb < 0.0 { 0.5 * (qb - root) / qa } else { -qc / (-0.5 * (qb + root)) };
            *total += -lambda * norm(direction);
            (lambda, direction)
        } else {
            let lambda = dot(dr, c.direction) - c.reference;
            *total += -lambda;
            (lambda, c.direction)
        };
        if !lambda.is_finite() {
            return Err(GmxError::SimulationInstability(format!(
                "pull coordinate {} cannot be constrained to {:.6} nm in this step",
                index + 1,
                c.reference
            )));
        }
        add(&mut moved[b], scaled(-lambda * rm * inverse_b, along));
        add(&mut moved[a], scaled(lambda * rm * inverse_a, along));
        Ok(())
    }

    /// The value of a coordinate for the centres of the last [`Self::update_centres`]
    /// (`get_pull_coord_value`), in nm or radians.
    ///
    /// # Errors
    /// There is no such coordinate, or its groups are at almost half the box from each other.
    pub fn coordinate_value(&mut self, index: usize, pbc: &Pbc) -> GmxResult<f64> {
        let c = self.coordinates.get_mut(index).ok_or_else(|| bad("no such pull coordinate"))?;
        c.update(&self.groups, pbc)?;
        Ok(c.value)
    }

    /// The atoms of a group are at less than `margin` times half the box from the place that
    /// their images are chosen for (`pullCheckPbcWithinGroup`).
    #[must_use]
    pub fn group_obeys_pbc(&self, index: usize, x: &[RVec], pbc: &Pbc, margin: f32) -> bool {
        let Some(group) = self.groups.get(index) else { return true };
        let periodic = pbc.ndim_epbc() as usize;
        if periodic == 0 || !matches!(group.pbc, GroupPbc::ReferenceAtom | GroupPbc::PreviousCentre)
        {
            return true;
        }
        let mut used = [false; 3];
        for c in &self.coordinates {
            let first = usize::from(c.geometry == PullGeometry::Cylinder);
            if c.groups[first..].contains(&index) {
                (0..3).for_each(|d| used[d] |= c.dim[d] != 0);
            }
        }
        let b = pbc.box_();
        let (mut uses_pbc, mut rectangular) = ([false; 3], true);
        for d in (0..periodic).filter(|&d| used[d]) {
            uses_pbc[d] = true;
            for d2 in (d + 1..periodic).filter(|&d2| b[d2][d] != 0.0) {
                uses_pbc[d2] = true;
                rectangular = false;
            }
        }
        let half = pbc.hbox_diag();
        let mut largest2 = 0.0_f32;
        for d in (0..periodic).filter(|&d| uses_pbc[d]) {
            let length2 = b[d][0] * b[d][0] + b[d][1] * b[d][1] + b[d][2] * b[d][2];
            largest2 = (f64::from(largest2) + f64::from(margin) * 0.25 * f64::from(length2)) as f32;
        }
        group.atoms.iter().all(|&a| {
            let dx = pbc.dx(x[a], group.x_pbc);
            let mut dimensions = (0..periodic).filter(|&d| uses_pbc[d]);
            if rectangular {
                dimensions.all(|d| !(dx[d] < -(margin * half[d]) || dx[d] > margin * half[d]))
            } else {
                // As upstream, this distance is for `margin` of the square (F-152).
                let r2 = dimensions.fold(0.0, |sum, d| sum + dx[d] * dx[d]);
                r2.is_nan() || r2 <= largest2
            }
        })
    }
}

/// `apply_forces_cyl_grp`, of the opposite force.
fn apply_cylinder(
    cylinder: &CylinderGroup,
    atoms: &[usize],
    masses: &[f32],
    force: DVec,
    c: &Coordinate,
    f: &mut [RVec],
) {
    let scale = f64::from(cylinder.mass_scale);
    for (i, &a) in atoms.iter().enumerate() {
        let weight = f64::from(cylinder.weights[i]);
        if weight == 0.0 {
            continue;
        }
        let mass = f64::from(masses[a]);
        let axial = cylinder.axial[i] + c.cylinder_deviation;
        for m in 0..3 {
            let part = mass * weight * force[m] + cylinder.gradient[i][m] * axial * c.force;
            f[a][m] = (f64::from(f[a][m]) - scale * part) as f32;
        }
    }
}

fn new_coordinate(c: &PullCoord, index: usize, num_groups: usize) -> GmxResult<Coordinate> {
    let geometry = PullGeometry::from_i32(c.e_geom)?;
    let kind = match c.e_type {
        0 => PullType::Umbrella,
        1 => PullType::Constraint,
        2 => PullType::ConstantForce,
        3 => PullType::FlatBottom,
        4 => PullType::FlatBottomHigh,
        5 => return Err(GmxError::NotImplemented("an external pull potential".into())),
        other => return Err(bad(&format!("pull type {other}"))),
    };
    let groups: Vec<usize> = c.group.iter().filter_map(|&g| usize::try_from(g).ok()).collect();
    if groups.len() != geometry.num_groups()
        || groups.len() != c.group.len()
        || groups.iter().any(|&g| g >= num_groups)
    {
        return Err(bad(&format!("pull coordinate {} has groups {:?}", index + 1, c.group)));
    }
    if kind == PullType::Constraint
        && !matches!(
            geometry,
            PullGeometry::Distance | PullGeometry::Direction | PullGeometry::DirectionPeriodic
        )
    {
        return Err(bad(&format!(
            "Pulling of type constraint can not be combined with the geometry of coordinate {}. \
             Consider using pull type umbrella.",
            index + 1
        )));
    }
    let mut out = Coordinate {
        kind,
        geometry,
        groups,
        dim: c.dim,
        origin: to_f64(c.origin),
        init: c.init,
        rate: c.rate,
        k: c.k,
        k_b: c.k_b,
        reference: 0.0,
        value: 0.0,
        force: 0.0,
        dr: [[0.0; 3]; 3],
        direction: to_f64(c.vec),
        direction_length: 0.0,
        radial_force: [0.0; 3],
        cylinder_deviation: 0.0,
        normals: [[0.0; 3]; 2],
        cylinder: None,
    };
    if matches!(
        geometry,
        PullGeometry::Distance
            | PullGeometry::DirectionRelative
            | PullGeometry::Angle
            | PullGeometry::Dihedral
    ) {
        out.direction = [0.0; 3];
    }
    if c.rate == 0.0 {
        let value = f64::from(c.init) * geometry.to_internal();
        out.reference = out.checked_reference(index, value)?;
    }
    Ok(out)
}
