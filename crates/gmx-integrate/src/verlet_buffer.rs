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
// Ported from: src/gromacs/mdlib/calc_verletbuf.cpp @ ee69e670
//! The cut-off of the pair list from a tolerance: how much energy the system may gain, and by
//! how much the pressure may be wrong, because pairs come within the cut-off that are not in
//! the list.
//!
//! The drift is estimated from the displacements of atoms that do not interact, at a uniform
//! density. An atom with a constraint moves less; only its constraint to the heaviest atom
//! counts. See the comments of upstream on how good this is.
//!
//! # Differences from GROMACS
//! * GROMACS adds up the pairs of atom types in the order of a hash table, here it is the order
//!   in which the types are met. The sum can differ in its last bits. The cut-off is a multiple
//!   of the resolution, so this has next to no effect on it.
//! * The environment variable for the resolution is not used.

use std::collections::HashMap;
use std::f64::consts::{FRAC_2_SQRT_PI, PI};

use gmx_core::pbc::{PbcType, put_atoms_in_box};
use gmx_core::special::erfc;
use gmx_core::units::{BOLTZ, ONE_4PI_EPS0, PRESFAC};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::tpr::InputRec;
use gmx_nbnxm::constants::{ewald_coeff_lj, ewald_coeff_q};
use gmx_topology::ifunc::{ALL_INTERACTION_FUNCTIONS, category};
use gmx_topology::{FfParams, IParams, InteractionFunction, MolType, Mtop, ParticleType};

/// The resolution of the size of the buffer (nm).
const RESOLUTION: f64 = 0.001;
/// `IntegrationAlgorithm::BD`
const BROWNIAN: i32 = 3;

fn d(x: f32) -> f64 {
    f64::from(x)
}

/// `std::erfc(float)`
fn erfcf(x: f32) -> f32 {
    erfc(d(x)) as f32
}

fn invalid(text: &str) -> GmxError {
    GmxError::InvalidInput(text.to_owned())
}

fn index(i: i32, len: usize) -> GmxResult<usize> {
    let known = usize::try_from(i).ok().filter(|i| *i < len);
    known.ok_or_else(|| invalid("The topology refers to something that does not exist"))
}

/// Numbers of atoms in the clusters of the pair list (`VerletbufListSetup`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterSizes {
    /// In the clusters i.
    pub i: usize,
    /// In the clusters j.
    pub j: usize,
}

/// The force between two atoms at the cut-off: the potential and its derivatives, with a
/// minus sign for the odd ones (`pot_derivatives_t`).
#[derive(Debug, Clone, Copy, Default)]
struct Derivatives {
    pot: f32,
    md1: f32,
    d2: f32,
    md3: f32,
}

impl Derivatives {
    /// Of the force instead of the potential (`getForceDerivatives`).
    fn of_force(self) -> Self {
        Self { pot: self.md1, md1: self.d2, d2: self.md3, md3: 0.0 }
    }

    fn combine(self, a: f32, other: Self, b: f32) -> Self {
        Self {
            pot: a * self.pot + b * other.pot,
            md1: a * self.md1 + b * other.md1,
            d2: a * self.d2 + b * other.d2,
            md3: a * self.md3 + b * other.md3,
        }
    }
}

/// The steps in which 1/mass, charge and length of a constraint are stored.
#[derive(Debug, Clone, Copy)]
struct Resolutions {
    inv_mass: f32,
    charge: f32,
    length: f32,
}

/// What matters of an atom (`AtomNonbondedAndKineticProperties`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Properties {
    inv_mass: i16,
    atom_type: u16,
    charge: i16,
    constraint_inv_mass: i16,
    constraint_length: i16,
}

/// `static_cast<int16_t>`
fn short(x: f32) -> i16 {
    x as i32 as i16
}

impl Properties {
    const NEW: Self = Self {
        inv_mass: 0,
        atom_type: 0,
        charge: 0,
        constraint_inv_mass: i16::MAX,
        constraint_length: 0,
    };

    fn set(&mut self, r: Resolutions, mass: f32, atom_type: u16, charge: f32) {
        self.inv_mass = short(1.0 / (mass * r.inv_mass) + 0.5).max(1);
        self.atom_type = atom_type;
        self.charge = short(charge / r.charge + 0.5f32.copysign(charge));
    }

    fn constrain(&mut self, r: Resolutions, mass: f32, length: f32) {
        let inv_mass = 1.0 / mass;
        if inv_mass < r.inv_mass * f32::from(self.constraint_inv_mass) {
            self.constraint_inv_mass = short(inv_mass / r.inv_mass + 0.5).max(1);
            self.constraint_length = short(length / r.length + 0.5);
        }
    }
}

/// Atoms with the same properties.
#[derive(Debug, Clone, Copy)]
struct Kind {
    inv_mass: f32,
    atom_type: usize,
    charge: f32,
    /// The inverse mass of a not much lighter atom that it has a constraint with, and the
    /// length of the constraint.
    constraint: Option<(f32, f32)>,
    /// How many there are.
    n: i32,
}

impl Kind {
    fn new(p: Properties, n: i32, r: Resolutions) -> Self {
        let constrained = p.constraint_length > 0
            && 0.4 * f32::from(p.constraint_inv_mass) < f32::from(p.inv_mass);
        Self {
            inv_mass: r.inv_mass * f32::from(p.inv_mass),
            atom_type: usize::from(p.atom_type),
            charge: r.charge * f32::from(p.charge),
            constraint: constrained.then(|| {
                (
                    r.inv_mass * f32::from(p.constraint_inv_mass),
                    r.length * f32::from(p.constraint_length),
                )
            }),
            n,
        }
    }

    /// The variances of the displacement: by rotation about the atom of the constraint, and
    /// the rest (`get_atom_sigma2`, `constrained_atom_sigma2`).
    fn variances(&self, kt: f32) -> (f32, f32) {
        let Some((other_inv_mass, length)) = self.constraint else {
            return (0.0, kt * self.inv_mass);
        };
        let both = 1.0 / self.inv_mass + 1.0 / other_inv_mass;
        let fraction = 1.0 / (other_inv_mass * both);
        let arm = length * fraction;
        let relative = kt * fraction * self.inv_mass / (arm * arm);
        // The mean square displacement on a sphere, by a rational function that is never too
        // small and is constant from its maximum on.
        let a = (1.0 / 3.0) as f32;
        let b = (2.0 / 45.0) as f32;
        let relative = relative.min(1.0 / b.sqrt());
        let rotation = arm * arm * relative / (1.0 + a * relative + b * (relative * relative));
        (rotation, kt / both)
    }
}

/// The root mean square and the largest of a list of values (`RmsMax`).
#[derive(Default)]
struct RmsMax {
    squares: f64,
    count: i32,
    max: f32,
}

impl RmsMax {
    fn add(&mut self, value: f32, count: i32) {
        if value != 0.0 {
            self.squares += d(count as f32 * (value * value));
            self.count = self.count.wrapping_add(count);
            self.max = self.max.max(value.abs());
        }
    }

    /// 100 steps up to the root mean square, or as many as fit 16 bits.
    fn resolution(&self) -> f32 {
        let rms =
            if self.count > 0 { (self.squares / f64::from(self.count)).sqrt() as f32 } else { 0.0 };
        (self.max / f32::from(i16::MAX)).max(rms * 0.01)
    }
}

/// What of the parameters matters for the kinds of atoms.
#[derive(Debug, Clone, Copy)]
struct Settings {
    /// The friction does not depend on the mass (`setMassesToOne`).
    equal_masses: bool,
    perturbed: bool,
}

impl Settings {
    fn mass(self, kind: &MolType, atom: usize) -> f32 {
        if self.equal_masses { 1.0 } else { kind.atoms.atom[atom].m }
    }

    /// Calls `f` for the two atoms and the length of every constraint of a molecule type that
    /// has a known length.
    fn constraints(
        self,
        kind: &MolType,
        params: &FfParams,
        mut f: impl FnMut(usize, usize, f32),
    ) -> GmxResult<()> {
        let n = kind.atoms.len();
        for function in
            [InteractionFunction::Constraints, InteractionFunction::ConstraintsNoCoupling]
        {
            for (p, atoms) in kind.ilist[function].entries(2) {
                let (i, j) = (index(atoms[0], n)?, index(atoms[1], n)?);
                let IParams::Constraint { d_a, d_b } =
                    params.iparams[index(p, params.num_types())?]
                else {
                    return Err(invalid("A constraint without a length"));
                };
                if !(self.perturbed && d_a != d_b) && d_a != 0.0 {
                    if d_a.is_nan() || d_a < 0.0 {
                        return Err(invalid("A constraint has a negative length"));
                    }
                    f(i, j, d_a);
                }
            }
        }
        Ok(())
    }
}

/// The atoms and the first distance of every SETTLE.
fn settles<'a>(
    kind: &'a MolType,
    params: &'a FfParams,
) -> impl Iterator<Item = GmxResult<([usize; 3], f32)>> + 'a {
    let n = kind.atoms.len();
    kind.ilist[InteractionFunction::Settle].entries(3).map(move |(p, a)| {
        let atoms = [index(a[0], n)?, index(a[1], n)?, index(a[2], n)?];
        match params.iparams[index(p, params.num_types())?] {
            IParams::Settle { doh, .. } => Ok((atoms, doh)),
            _ => Err(invalid("A SETTLE without distances")),
        }
    })
}

/// The masses that virtual sites move like (`get_vsite_masses`).
fn site_masses(kind: &MolType, params: &FfParams, settings: Settings) -> GmxResult<Vec<f32>> {
    use InteractionFunction::{VirtualSite2, VirtualSite3, VirtualSiteN};
    let n = kind.atoms.len();
    let mut masses = vec![0f32; n];
    let square = |x: f32| x * x;
    for function in ALL_INTERACTION_FUNCTIONS {
        if !function.is(category::VIRTUAL_SITE) {
            continue;
        }
        let mut entries = kind.ilist[function].entries(function.num_atoms());
        while let Some((p, atoms)) = entries.next() {
            let param = params.iparams[index(p, params.num_types())?];
            let site = index(atoms[0], n)?;
            if function == VirtualSiteN {
                let mut inverse = 0f32;
                let mut entry = (param, index(atoms[1], n)?);
                let IParams::VirtualSiteN { n: number, .. } = param else {
                    return Err(invalid("A virtual site without parameters"));
                };
                for left in (0..number).rev() {
                    let (IParams::VirtualSiteN { a, .. }, from) = entry else {
                        return Err(invalid("A virtual site without parameters"));
                    };
                    let atom = &kind.atoms.atom[from];
                    let mass =
                        if atom.ptype == ParticleType::VSite { masses[from] } else { atom.m };
                    if mass <= 0.0 {
                        return Err(GmxError::Internal(
                            "The mass of a vsiten constructing atom is <= 0".into(),
                        ));
                    }
                    inverse += a * a / mass;
                    if left > 0 {
                        let (p, atoms) = entries
                            .next()
                            .ok_or_else(|| invalid("A virtual site without all its atoms"))?;
                        entry =
                            (params.iparams[index(p, params.num_types())?], index(atoms[1], n)?);
                    }
                }
                masses[site] = 1.0 / inverse;
                continue;
            }
            let mut m = [0f32; 5];
            for (m, a) in m.iter_mut().zip(&atoms[1..]) {
                let a = index(*a, n)?;
                let mass = settings.mass(kind, a);
                *m = if mass == 0.0 { masses[a] } else { mass };
            }
            let m = &m[..atoms.len() - 1];
            masses[site] = match (function, param) {
                (VirtualSite2, IParams::VirtualSite { a, .. }) => {
                    (m[0] * m[1]) / (m[1] * square(1.0 - a) + m[0] * square(a))
                }
                (VirtualSite3, IParams::VirtualSite { a, b, .. }) => {
                    (m[0] * m[1] * m[2])
                        / (m[1] * m[2] * square(1.0 - a - b)
                            + m[0] * m[2] * square(a)
                            + m[0] * m[1] * square(b))
                }
                // The lightest atom, which is nearly always too fast.
                _ => m[1..].iter().fold(m[0], |a, b| a.min(*b)),
            };
        }
    }
    Ok(masses)
}

/// The different kinds of atoms (`getVerletBufferAtomtypes`).
fn kinds(mtop: &Mtop, settings: Settings) -> GmxResult<Vec<Kind>> {
    let params = &mtop.ffparams;
    let blocks: Vec<(&MolType, i32)> = mtop
        .molblock
        .iter()
        .map(|b| Ok((&mtop.moltype[index(b.type_, mtop.moltype.len())?], b.nmol)))
        .collect::<GmxResult<_>>()?;
    let (mut inv_mass, mut charge, mut length) =
        (RmsMax::default(), RmsMax::default(), RmsMax::default());
    for (kind, n) in &blocks {
        for a in 0..kind.atoms.len() {
            let mass = settings.mass(kind, a);
            if mass != 0.0 {
                inv_mass.add(1.0 / mass, *n);
            }
            charge.add(kind.atoms.atom[a].q, *n);
        }
        settings.constraints(kind, params, |_, _, l| length.add(l, *n))?;
        for settle in settles(kind, params) {
            length.add(settle?.1, n * 2);
        }
    }
    let one_if_zero = |x: f32| if x == 0.0 { 1.0 } else { x };
    if inv_mass.resolution() == 0.0 {
        return Err(invalid("No atom has a mass"));
    }
    let r = Resolutions {
        inv_mass: inv_mass.resolution(),
        charge: one_if_zero(charge.resolution()),
        length: one_if_zero(length.resolution()),
    };

    let mut found: HashMap<Properties, usize> = HashMap::new();
    let mut list: Vec<(Properties, i32)> = Vec::new();
    for (kind, n) in &blocks {
        let mut all = vec![Properties::NEW; kind.atoms.len()];
        settings.constraints(kind, params, |i, j, l| {
            all[i].constrain(r, settings.mass(kind, j), l);
            all[j].constrain(r, settings.mass(kind, i), l);
        })?;
        for settle in settles(kind, params) {
            let ([o, h1, h2], l) = settle?;
            all[o].constrain(r, settings.mass(kind, h1), l);
            all[h1].constrain(r, settings.mass(kind, o), l);
            all[h2].constrain(r, settings.mass(kind, o), l);
        }
        let sites = site_masses(kind, params, settings)?;
        for (a, (p, atom)) in all.iter_mut().zip(&kind.atoms.atom).enumerate() {
            let mass =
                if atom.ptype == ParticleType::VSite { sites[a] } else { settings.mass(kind, a) };
            if mass != 0.0 {
                p.set(r, mass, atom.type_, atom.q);
                let i = *found.entry(*p).or_insert_with(|| {
                    list.push((*p, 0));
                    list.len() - 1
                });
                list[i].1 = list[i].1.wrapping_add(*n);
            }
        }
    }
    Ok(list.into_iter().map(|(p, n)| Kind::new(p, n, r)).collect())
}

/// The shift and scale of a Gaussian that is like the distribution of an atom with two
/// degrees of freedom at `x`, and larger elsewhere (`approx_2dof`).
fn two_dimensions(s2: f32, x: f32) -> (f32, f32) {
    let ex = (-x * x / (2.0 * s2)).exp();
    let er = erfcf(x / (2.0 * s2).sqrt());
    let shift = d(-x) + (d(2.0 * s2) / PI).sqrt() * d(ex) / d(er);
    let scale = 0.5 * PI * (d(ex * ex) / (PI * d(er) * d(er))).exp() * d(er);
    (shift as f32, scale as f32)
}

/// The drift of a pair of atoms, not yet multiplied by the density (`energyDriftAtomPair`).
/// `rotation` has the variances of the atoms with a constraint.
fn pair_drift(rotation: [Option<f32>; 2], s2: f32, buffer: f32, v: &Derivatives) -> f32 {
    // Beyond, the error function gets too close to what a `f32` can hold.
    const MAX_ARGUMENT: f32 = 8.0;
    let mut r = buffer;
    let mut scale = 1.0f32;
    let (exp, erfc);
    if r * r > 2.0 * s2 * MAX_ARGUMENT * MAX_ARGUMENT {
        (exp, erfc) = (0.0, 0.0);
    } else {
        for s in rotation.into_iter().flatten() {
            let (shift, factor) = two_dimensions(s, buffer * s / s2);
            r += shift;
            scale *= factor;
        }
        exp = (d((-r * r / (2.0 * s2)).exp()) / (2.0 * PI).sqrt()) as f32;
        erfc = (0.5 * d(erfcf(r / (2.0 * s2).sqrt()))) as f32;
    }
    let s = s2.sqrt();
    let r2 = r * r;
    let pot0 = scale * v.pot * (s * exp - r * erfc);
    let pot1 = scale * v.md1 / 2.0 * ((r2 + s2) * erfc - r * s * exp);
    let pot2 = scale * v.d2 / 6.0 * (s * (r2 + 2.0 * s2) * exp - r * (r2 + 3.0 * s2) * erfc);
    let pot3 = scale * v.md3 / 24.0
        * ((r2 * r2 + 6.0 * r2 * s2 + 3.0 * s2 * s2) * erfc - r * s * (r2 + 5.0 * s2) * exp);
    pot0 + pot1 + pot2 + pot3
}

/// The part of the surface of a cluster that is not covered by its other atoms
/// (`surface_frac`).
fn surface_fraction(cluster_size: usize, distance: f32, rlist: f32) -> GmxResult<f32> {
    if d(rlist) < 0.5 * d(distance) {
        return Ok(1.0);
    }
    let x = d((0.5 * d(distance) / d(rlist)) as f32);
    let area = match cluster_size {
        1 => 1.0,
        2 => 1.0 + x,
        // A tetrahedron, by a Taylor expansion.
        4 => {
            1.0 + 1.0 / PI
                * (6.0 * (1.0 / 3f64.sqrt()).acos() * x
                    + 3f64.sqrt()
                        * x
                        * x
                        * (1.0
                            + 5.0 / 18.0 * x * x
                            + 7.0 / 45.0 * x * x * x * x
                            + 83.0 / 756.0 * x * x * x * x * x * x))
        }
        _ => {
            return Err(GmxError::Internal(
                "surface_frac called with unsupported cluster_size".into(),
            ));
        }
    };
    Ok(area as f32 / cluster_size as f32)
}

/// `md3_force_switch`
fn force_switch_md3(p: f32, switch: f32, rc: f32) -> f32 {
    let range = rc - switch;
    let a = -((p + 4.0) * rc - (p + 1.0) * switch) / (rc.powf(p + 2.0) * (range * range));
    let b = ((p + 3.0) * rc - (p + 1.0) * switch) / (rc.powf(p + 2.0) * (range * (range * range)));
    (p + 2.0) * (p + 1.0) * p * rc.powf(p + 3.0) + (2.0 * a + 6.0 * b * range)
}

/// Of dispersion and repulsion, for C6 and C12 of 1 (`getVdwDerivatives`).
fn vdw_derivatives(ir: &InputRec, power: f32) -> GmxResult<(Derivatives, Derivatives)> {
    let (mut disp, mut rep) = (Derivatives::default(), Derivatives::default());
    let r = ir.rvdw;
    match (ir.vdwtype, ir.vdw_modifier) {
        (0, 1 | 2) => {
            disp.md1 = (-6.0 * d(r).powf(-7.0)) as f32;
            disp.d2 = 7.0 * disp.md1 / r;
            disp.md3 = 8.0 * disp.d2 / r;
            rep.md1 = power * r.powf(-(power + 1.0));
            rep.d2 = (power + 1.0) * rep.md1 / r;
            rep.md3 = (power + 2.0) * rep.d2 / r;
        }
        (0, 5) => {
            disp.md3 = -force_switch_md3(6.0, ir.rvdw_switch, r);
            rep.md3 = force_switch_md3(power, ir.rvdw_switch, r);
        }
        (0, 3) => {
            let range = r - ir.rvdw_switch;
            let switch = (60.0 / d(range * (range * range))) as f32;
            disp.md3 = (-d(r).powf(-6.0) * d(switch)) as f32;
            rep.md3 = r.powf(-power) * switch;
        }
        (0, _) => return Err(GmxError::Internal("Unimplemented VdW modifier".into())),
        (5, _) => {
            let br = ewald_coeff_lj(r, ir.ewald_rtol_lj)? * r;
            let br2 = br * br;
            let br4 = br2 * br2;
            let br6 = br4 * br2;
            disp.md1 = (d(-(-br2).exp())
                * (d(br6) + 3.0 * d(br4) + 6.0 * d(br2) + 6.0)
                * d(r).powf(-7.0)) as f32;
            rep.md1 = power * r.powf(-(power + 1.0));
        }
        _ => {
            return Err(invalid(
                "Energy drift calculation is only implemented for plain cut-off Lennard-Jones \
                 interactions",
            ));
        }
    }
    Ok((disp, rep))
}

/// Of the Coulomb interaction of two unit charges (`getElecDerivatives`).
fn coulomb_derivatives(ir: &InputRec) -> GmxResult<Derivatives> {
    let factor = d((ONE_4PI_EPS0 / d(ir.epsilon_r)) as f32);
    let rc = ir.rcoulomb;
    let mut out = Derivatives::default();
    match ir.coulombtype {
        // Cut-off and reaction fields
        0 | 1 | 2 | 11 | 16 => {
            let cube = rc * (rc * rc);
            let (eps, k) = if ir.coulombtype == 0 {
                (1.0, 0.0)
            } else {
                let eps = ir.epsilon_rf / ir.epsilon_r;
                if eps == 0.0 {
                    (eps, (0.5 / d(cube)) as f32)
                } else {
                    (eps, (eps - ir.epsilon_r) / (cube * (2.0 * eps + ir.epsilon_r)))
                }
            };
            if eps > 0.0 {
                out.md1 = (factor * (1.0 / d(rc * rc) - d(2.0 * k * rc))) as f32;
            }
            out.d2 = (factor * (2.0 / d(cube) + d(2.0 * k))) as f32;
        }
        // PME in all its forms, and Ewald
        3 | 4 | 5 | 13 | 14 | 15 => {
            let b = ewald_coeff_q(rc, ir.ewald_rtol)?;
            let br = b * rc;
            let exp = (-br * br).exp();
            let square = rc * rc;
            out.md1 =
                (factor * (d(b * exp) * FRAC_2_SQRT_PI / d(rc) + d(erfcf(br) / square))) as f32;
            out.d2 = (d(factor as f32 / square)
                * (d(2.0 * b * (1.0 + br * br) * exp) * FRAC_2_SQRT_PI + d(2.0 * erfcf(br) / rc)))
                as f32;
        }
        // The fast multipole method has no cut-off.
        17 => {}
        _ => {
            return Err(invalid(
                "Energy drift calculation is only implemented for Reaction-Field and Ewald \
                 electrostatics",
            ));
        }
    }
    Ok(out)
}

/// The variance of the displacement in a time, for a mass of 1 unless the friction does not
/// depend on the mass (`displacementVariance`).
fn displacement_variance(ir: &InputRec, temperature: f32, time: f32) -> f32 {
    if ir.e_i == BROWNIAN {
        let kt = (2.0 * BOLTZ * d(temperature) * d(time)) as f32;
        if ir.bd_fric > 0.0 {
            kt / ir.bd_fric
        } else {
            let tau = &ir.opts.tau_t;
            kt * tau.iter().copied().reduce(|a, b| if a < b { b } else { a }).unwrap_or(0.0)
        }
    } else {
        (BOLTZ * d(temperature) * d(time * time)) as f32
    }
}

/// The chance that one of the atoms crosses a cell of a size in the time of the variance
/// (`chanceOfAtomCrossingCell`).
fn chance_of_atom_crossing(kinds: &[Kind], kt: f32, cell: f32) -> f32 {
    // Atoms are spread evenly over the cell, so the chance grows linearly beyond it.
    let boundary = Derivatives { pot: 0.0, md1: 1.0 / cell, d2: 0.0, md3: 0.0 };
    let mut chance = 0.0f32;
    for kind in kinds {
        let (rotation, other) = kind.variances(kt);
        let constrained = kind.constraint.map(|_| rotation);
        let mut one = pair_drift([constrained, None], rotation + other, cell, &boundary);
        if let Some((other_inv_mass, length)) = kind.constraint {
            // A constrained atom gets no further from the centre of mass of the two than
            // twice its distance from it.
            let fraction = 1.0 / (other_inv_mass * (1.0 / kind.inv_mass + 1.0 / other_inv_mass));
            let arm = length * fraction;
            let limited = pair_drift([None, None], other, cell - 2.0 * arm, &boundary);
            one = one.min(limited);
        }
        one /= cell;
        chance += kind.n as f32 * one;
    }
    chance
}

/// The same for the update groups of one molecule (`chanceOfUpdateGroupCrossingCell`).
fn chance_of_group_crossing(
    kind: &MolType,
    params: &FfParams,
    groups: &[usize],
    kt: f32,
    cell: f32,
) -> GmxResult<f32> {
    let n = kind.atoms.len();
    if groups.iter().sum::<usize>() != n {
        return Err(invalid("The update groups do not match the molecule type"));
    }
    let boundary = Derivatives { pot: 0.0, md1: 1.0 / cell, d2: 0.0, md3: 0.0 };
    // `getAtomConstraintProps`: the number of constraints of each atom and their summed length.
    let mut constraints = vec![(0i32, 0.0f32); n];
    for function in ALL_INTERACTION_FUNCTIONS {
        if !function.is(category::CONSTRAINT) || function == InteractionFunction::Settle {
            continue;
        }
        for (p, atoms) in kind.ilist[function].entries(2) {
            let IParams::Constraint { d_a, .. } = params.iparams[index(p, params.num_types())?]
            else {
                return Err(invalid("A constraint without a length"));
            };
            for a in atoms {
                let of = &mut constraints[index(*a, n)?];
                *of = (of.0 + 1, of.1 + d_a);
            }
        }
    }
    let mass = |a: usize| kind.atoms.atom[a].m;
    let mut chance = 0.0f32;
    let mut first = 0;
    for &size in groups {
        let block = first..first + size;
        first += size;
        let constrained = block.clone().filter(|&a| constraints[a].0 > 0).count() as i32;
        let mut mass_sum = 0.0f32;
        for a in block.clone() {
            mass_sum += mass(a);
        }
        // The largest distance between the centres of mass and of geometry of the group.
        let mut distance = 0.0f32;
        if constrained == 2 {
            if let Some(a) = block.clone().find(|&a| constraints[a].0 > 0) {
                distance = ((d(mass(a) / mass_sum) - 0.5).abs() * d(constraints[a].1)) as f32;
            }
        } else if constrained > 2 {
            for a in block.clone().filter(|&a| constraints[a].0 == constrained - 1) {
                distance = distance.max(constraints[a].1 / constrained as f32);
            }
        } else if size > 1 {
            // All atoms that are no virtual sites are those of a SETTLE.
            let settles = &kind.ilist[InteractionFunction::Settle];
            if settles.iatoms.is_empty() {
                return Err(invalid("An update group without constraints or SETTLE"));
            }
            for a in block.clone() {
                for (p, atoms) in settles.entries(3) {
                    if index(atoms[0], n)? != a {
                        continue;
                    }
                    let IParams::Settle { doh, dhh } =
                        params.iparams[index(p, params.num_types())?]
                    else {
                        return Err(invalid("A SETTLE without distances"));
                    };
                    let height = (doh * doh - 0.25 * dhh * dhh).sqrt();
                    let third = 1.0f32 / 3.0f32;
                    distance = (mass(a) / mass_sum - third).abs() * height;
                }
            }
        }
        chance += pair_drift([None, None], kt / mass_sum, cell - 2.0 * distance, &boundary);
    }
    Ok(chance)
}

/// The smallest cell of a domain decomposition for which the chance that an atom, or an
/// update group, moves further than a cell between two pair searches is `chance`
/// (`minCellSizeForAtomDisplacement`). `update_groups` has the sizes of the groups of each
/// molecule type, or nothing without groups. The chance is that of the whole system, or of
/// each atom with `per_atom`.
///
/// Without dynamics or without temperature coupling this is the buffer of the pair list.
///
/// # Errors
/// [`GmxError::InvalidInput`] for a topology that does not fit its parameters or groups.
pub fn min_cell_size_for_atom_displacement(
    mtop: &Mtop,
    ir: &InputRec,
    update_groups: &[Vec<usize>],
    chance: f32,
    per_atom: bool,
) -> GmxResult<f32> {
    use crate::energy::integrator;
    if !integrator::is_dynamics(ir.e_i) || (integrator::is_md(ir.e_i) && ir.etc == 0) {
        // `minCellSizeFromPairlistBuffer`
        return Ok(ir.rlist - ir.rvdw.max(ir.rcoulomb));
    }
    let wanted = if per_atom { chance * mtop.natoms as f32 } else { chance };
    // The highest temperature of the groups (`maxReferenceTemperature`).
    let coupled = ir.opts.ref_t.iter().zip(&ir.opts.tau_t).filter(|(_, tau)| **tau >= 0.0);
    let temperature = coupled.fold(0.0, |max, (&t, _)| if max < t { t } else { max });
    let settings =
        Settings { equal_masses: ir.e_i == BROWNIAN && ir.bd_fric > 0.0, perturbed: ir.efep != 0 };
    let kinds = kinds(mtop, settings)?;
    let kt = displacement_variance(ir, temperature, (f64::from(ir.nstlist) * ir.delta_t) as f32);
    if !update_groups.is_empty() && update_groups.len() != mtop.moltype.len() {
        return Err(invalid("The update groups do not match the topology"));
    }
    let resolution = 0.001f32;
    // `maxSigma`: the chance is negligible at ten times the largest deviation.
    let Some(first) = kinds.first() else {
        return Err(invalid("No atom has a mass"));
    };
    let lightest = kinds.iter().fold(first.inv_mass, |max, k| max.max(k.inv_mass));
    let sigma = 2.0 * (kt * lightest).sqrt();
    let (mut low, mut high) = (0i32, ((10.0 * sigma / resolution) as i32).wrapping_add(1));
    let mut cell = 0.0f32;
    while high.wrapping_sub(low) > 1 {
        let middle = low.wrapping_add(high) / 2;
        cell = middle as f32 * resolution;
        let now = if update_groups.is_empty() {
            chance_of_atom_crossing(&kinds, kt, cell)
        } else {
            let mut sum = 0.0f32;
            for block in &mtop.molblock {
                let t = index(block.type_, mtop.moltype.len())?;
                let one = chance_of_group_crossing(
                    &mtop.moltype[t],
                    &mtop.ffparams,
                    &update_groups[t],
                    kt,
                    cell,
                )?;
                sum += block.nmol as f32 * one;
            }
            sum
        };
        // The chance is that of all steps between two searches.
        if now > wanted * ir.nstlist as f32 {
            low = middle;
        } else {
            high = middle;
        }
    }
    Ok(cell)
}

/// The density of the atoms (1/nm³), with the cells of the system weighted by how many are in
/// each (`computeEffectiveAtomDensity`).
///
/// # Errors
/// There are no atoms, or the cut-off is not positive or not shorter than the box.
pub fn effective_atom_density(x: &[RVec], b: &Matrix3, cutoff: f32) -> GmxResult<f32> {
    if x.is_empty() {
        return Err(invalid("Need coordinates to compute a density"));
    }
    if cutoff.is_nan() || cutoff <= 0.0 {
        return Err(invalid("The cutoff must be > 0 when computing the effective atom density"));
    }
    let mut n = [0usize; 3];
    let mut inverse = [0f32; 3];
    for k in 0..3 {
        if cutoff >= b[k][k] || b[k][k].is_nan() {
            return Err(invalid("The cutoff should be smaller than the boxsize"));
        }
        n[k] = (b[k][k] / cutoff).round() as usize;
        inverse[k] = n[k] as f32 / b[k][k];
    }
    let num_cells = n[0].checked_mul(n[1]).and_then(|m| m.checked_mul(n[2]));
    let Some(num_cells) = num_cells.filter(|n| i32::try_from(*n).is_ok()) else {
        return Err(invalid("The box is too large for the cut-off"));
    };
    let mut in_box = x.to_vec();
    put_atoms_in_box(PbcType::Xyz, b, &mut in_box, None)?;
    let mut count = vec![0i64; num_cells];
    for x in &in_box {
        let at = |k: usize| ((x[k] * inverse[k]) as usize).min(n[k] - 1);
        count[(at(0) * n[1] + at(1)) * n[2] + at(2)] += 1;
    }
    let squares: i64 = count.iter().map(|n| n * n).sum();
    Ok((squares as f64 / x.len() as f64 * d(inverse[0]) * d(inverse[1]) * d(inverse[2])) as f32)
}

/// Estimates for a system.
struct Estimate<'a> {
    kinds: Vec<Kind>,
    params: &'a FfParams,
    ir: &'a InputRec,
    num_atoms: i32,
    density: f32,
    sizes: ClusterSizes,
    dispersion: Derivatives,
    repulsion: Derivatives,
}

impl<'a> Estimate<'a> {
    fn new(mtop: &'a Mtop, density: f32, ir: &'a InputRec, sizes: ClusterSizes) -> GmxResult<Self> {
        let settings = Settings {
            equal_masses: ir.e_i == BROWNIAN && ir.bd_fric > 0.0,
            perturbed: ir.efep != 0,
        };
        let (dispersion, repulsion) = vdw_derivatives(ir, mtop.ffparams.reppow as f32)?;
        Ok(Self {
            kinds: kinds(mtop, settings)?,
            params: &mtop.ffparams,
            ir,
            num_atoms: mtop.natoms,
            density,
            sizes,
            dispersion,
            repulsion,
        })
    }

    /// `energyDrift`, of the energy or of the force.
    fn drift(
        &self,
        kt: f32,
        disp: &Derivatives,
        rep: &Derivatives,
        coulomb: &Derivatives,
        rlist: f32,
    ) -> GmxResult<f32> {
        let mut total = 0f64;
        if kt == 0.0 {
            return Ok(0.0);
        }
        let num_types = usize::try_from(self.params.atnr).unwrap_or(0);
        let variances: Vec<(f32, f32)> = self.kinds.iter().map(|k| k.variances(kt)).collect();
        for (i, a) in self.kinds.iter().enumerate() {
            for (j, b) in self.kinds.iter().enumerate().skip(i) {
                let (rotation_a, other_a) = variances[i];
                let (rotation_b, other_b) = variances[j];
                let s2 = rotation_a + other_a + rotation_b + other_b;
                let rotation = [a.constraint.map(|_| rotation_a), b.constraint.map(|_| rotation_b)];
                let params = self.params.iparams.get(a.atom_type * num_types + b.atom_type);
                let Some(IParams::Lj { c6, c12 }) = params else {
                    return Err(invalid(
                        "The Verlet buffer can only be determined for Lennard-Jones interactions",
                    ));
                };
                let lj = disp.combine(*c6, *rep, *c12);
                let pot_lj = pair_drift(rotation, s2, rlist - self.ir.rvdw, &lj);
                let qq = Derivatives {
                    pot: coulomb.pot * a.charge * b.charge,
                    md1: coulomb.md1 * a.charge * b.charge,
                    d2: coulomb.d2 * a.charge * b.charge,
                    md3: 0.0,
                };
                let pot_q = pair_drift(rotation, s2, rlist - self.ir.rcoulomb, &qq);
                let pairs = if i == j {
                    f64::from(a.n) * f64::from(a.n - 1) / 2.0
                } else {
                    f64::from(a.n) * f64::from(b.n)
                };
                let pot = (d(pot_lj + pot_q) * pairs) as f32;
                let radius = rlist + s2.sqrt();
                let pot = (d(pot)
                    * (4.0 * PI * d(radius * radius) * d(self.density) / f64::from(self.num_atoms)))
                    as f32;
                total += d(pot.abs());
            }
        }
        if total.is_finite() {
            Ok(total as f32)
        } else {
            Err(invalid("The drift estimate should be a finite value"))
        }
    }

    /// The part of the pairs that is not in the list at a distance.
    fn not_in_list(&self, r: f32) -> GmxResult<f32> {
        // The largest distance between neighbors is that in a closest packing.
        let distance = (2f64.sqrt() / d(self.density)).cbrt() as f32;
        Ok(surface_fraction(self.sizes.i.min(4), distance, r)?
            * surface_fraction(self.sizes.j.min(4), distance, r)?)
    }

    /// The error of the pressure (bar) because of missing Lennard-Jones forces
    /// (`pressureError`).
    fn pressure_error(
        &self,
        temperature: f32,
        nstlist: i32,
        first_age: i32,
        rlist: f32,
    ) -> GmxResult<f32> {
        const INTERVAL: i32 = 5;
        // Of the steps at which non-bonded forces are computed.
        let every = nonbonded_factor(self.ir);
        let lifetime = nstlist / every - 1;
        if lifetime <= 0 {
            return Ok(0.0);
        }
        let (disp, rep) = (self.dispersion.of_force(), self.repulsion.of_force());
        let mut sum = 0f32;
        let mut last = (0, 0f32);
        let mut step = 0;
        while step < lifetime + INTERVAL {
            step = step.min(lifetime);
            let time = (f64::from((step + first_age) * every) * self.ir.delta_t) as f32;
            let kt = displacement_variance(self.ir, temperature, time);
            let error = self.drift(kt, &disp, &rep, &Derivatives::default(), rlist)?;
            // The ends count in full.
            if step == 0 || step == lifetime {
                sum = (d(sum) + 0.5 * d(error)) as f32;
            }
            if step > 0 {
                let mean = f64::from(step - last.0) * 0.5 * d(last.1 + error);
                sum = (d(sum) + mean) as f32;
            }
            last = (step, error);
            step += INTERVAL;
        }
        let mean = sum / (1 + lifetime) as f32;
        // The cut-off is more than the distance over which the forces act.
        let stress = mean * self.ir.rvdw * self.not_in_list(self.ir.rlist)?;
        Ok((d(stress * (self.density / self.num_atoms as f32)) * PRESFAC) as f32)
    }
}

/// How many steps there are between those with non-bonded forces (`nonbondedMtsFactor`).
fn nonbonded_factor(ir: &InputRec) -> i32 {
    const NONBONDED: i32 = 1 << 1;
    match ir.mts_levels.get(1) {
        Some(slow) if ir.use_mts && slow.force_groups & NONBONDED != 0 => slow.step_factor.max(1),
        _ => 1,
    }
}

/// The error of the pressure (bar) with a pair list of radius `rlist` that is used for
/// `nstlist` steps (`verletBufferPressureError`). Positions are `first_age` steps older than
/// those of the list when it is first used.
///
/// # Errors
/// The interactions are not among those that the estimate is for.
pub fn pressure_error(
    mtop: &Mtop,
    density: f32,
    ir: &InputRec,
    (nstlist, first_age): (i32, i32),
    rlist: f32,
    temperature: f32,
    sizes: ClusterSizes,
) -> GmxResult<f32> {
    if temperature <= 0.0 {
        return Ok(0.0);
    }
    Estimate::new(mtop, density, ir, sizes)?.pressure_error(temperature, nstlist, first_age, rlist)
}

/// The cut-off (nm) of a pair list that is used for `nstlist` steps, so that the energy of an
/// atom drifts by no more than `verlet-buffer-tolerance` and the error of the pressure is not
/// more than its tolerance (`calcVerletBufferSize`).
///
/// # Errors
/// The integrator has no dynamics, there is no tolerance or no temperature, or the
/// interactions are not among those that the estimate is for.
pub fn pair_list_cutoff(
    mtop: &Mtop,
    density: f32,
    ir: &InputRec,
    nstlist: i32,
    lifetime: i32,
    temperature: f32,
    sizes: ClusterSizes,
) -> GmxResult<f32> {
    if !matches!(ir.e_i, 0 | 3 | 9..=12) {
        return Err(GmxError::Internal(
            "Can only determine the Verlet buffer size for integrators that perform dynamics"
                .into(),
        ));
    }
    if ir.verletbuf_tol.is_nan() || ir.verletbuf_tol <= 0.0 {
        return Err(GmxError::Internal(
            "The Verlet buffer tolerance needs to be larger than zero".into(),
        ));
    }
    if temperature.is_nan() || temperature < 0.0 {
        return Err(invalid("The Verlet buffer needs a temperature"));
    }
    let e = Estimate::new(mtop, density, ir, sizes)?;
    let coulomb = coulomb_derivatives(ir)?;
    let kt = displacement_variance(ir, temperature, (f64::from(lifetime) * ir.delta_t) as f32);
    let max_inv_mass = e.kinds.iter().map(|k| k.inv_mass).fold(0.0, f32::max);
    let max_sigma = 2.0 * (kt * max_inv_mass).sqrt();
    let cutoff = ir.rvdw.max(ir.rcoulomb);

    let mut too_small = -1;
    let mut enough = (d(5.0 * max_sigma) / RESOLUTION) as i32;
    enough = enough.saturating_add(1);
    while enough - too_small > 1 {
        let middle = (too_small + enough) / 2;
        let rlist = cutoff + (f64::from(middle) * RESOLUTION) as f32;
        let drift = e.drift(kt, &e.dispersion, &e.repulsion, &coulomb, rlist)?;
        let drift = drift * e.not_in_list(rlist)?;
        let per_time = f64::from(nstlist) * ir.delta_t * f64::from(mtop.natoms);
        let drift = (d(drift) / per_time) as f32;
        let tolerance = ir.verlet_buffer_pressure_tolerance;
        if drift.abs() > ir.verletbuf_tol
            || tolerance > 0.0 && e.pressure_error(temperature, nstlist, 0, rlist)? > tolerance
        {
            too_small = middle;
        } else {
            enough = middle;
        }
    }
    Ok((d(cutoff) + f64::from(enough) * RESOLUTION) as f32)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    // The tests of `mdlib/tests/calc_verletbuf.cpp`; `tests/verlet_buffer.rs` has the others.
    use super::*;

    const TENTHS: Resolutions = Resolutions { inv_mass: 0.1, charge: 0.1, length: 0.1 };

    #[test]
    fn constraints_that_change_have_no_known_length() {
        let mut kind = MolType::default();
        kind.atoms.atom = vec![gmx_topology::Atom::default(); 2];
        let mut params = FfParams::default();
        for (d_a, d_b) in [(0.1, 0.1), (0.1, 0.2), (0.0, 0.0)] {
            kind.ilist[InteractionFunction::Constraints].push(params.iparams.len() as i32, &[0, 1]);
            params.functype.push(InteractionFunction::Constraints);
            params.iparams.push(IParams::Constraint { d_a, d_b });
        }
        for (perturbed, expected) in [(false, vec![0.1, 0.1]), (true, vec![0.1])] {
            let mut found = Vec::new();
            let settings = Settings { equal_masses: false, perturbed };
            settings.constraints(&kind, &params, |_, _, length| found.push(length)).unwrap();
            assert_eq!(found, expected);
        }
    }

    #[test]
    fn atoms_far_apart_do_not_cover_each_other() {
        // Up to half the distance between the atoms their spheres do not touch.
        assert_eq!(surface_fraction(2, 0.2, 0.09).unwrap(), 1.0);
        assert_eq!(surface_fraction(4, 0.2, 0.09).unwrap(), 1.0);
        assert!((surface_fraction(2, 0.2, 0.125).unwrap() - 0.9).abs() < 1e-6);
        assert!(surface_fraction(3, 0.2, 0.125).is_err());
    }

    #[test]
    fn properties_are_accurate() {
        for (inv_mass, charge, length) in [
            (8.0f32, -2.0f32, None),
            (10.149, 0.149, Some(3.2499f32)),
            (20.051, -0.951, Some(4.9501)),
        ] {
            let mut p = Properties::NEW;
            p.set(TENTHS, 1.0 / inv_mass, 0, charge);
            if let Some(length) = length {
                // The heavier partner is the one that counts.
                p.constrain(TENTHS, 1.0 / inv_mass, 1.0);
                p.constrain(TENTHS, 2.0 / inv_mass, length);
            }
            let kind = Kind::new(p, 1, TENTHS);
            assert!((kind.inv_mass - inv_mass).abs() < 0.05);
            assert!((kind.charge - charge).abs() < 0.05);
            assert_eq!(kind.constraint.is_some(), length.is_some());
            if let (Some((m, l)), Some(length)) = (kind.constraint, length) {
                assert!((m - 0.5 * inv_mass).abs() < 0.05 && (l - length).abs() < 0.05);
            }
        }
    }

    #[test]
    fn displacements_of_a_constrained_atom_are_close_to_the_exact_ones() {
        // Place and value of the maximum of the exact displacement.
        const PLACE: f32 = 4.5119;
        const VALUE: f32 = 2.5695 / 2.0;
        let (mass, arm) = (10.0f32, 0.1f32);
        let r = Resolutions { inv_mass: 1.0 / mass * 0.01, charge: 1.0, length: 2.0 * arm * 0.01 };
        let mut p = Properties::NEW;
        p.set(r, mass, 0, 0.0);
        p.constrain(r, mass, 2.0 * arm);
        let kind = Kind::new(p, 1, r);
        let (mut before, mut after, mut last) = (0, 0, 0.0f32);
        for i in 0..=200u8 {
            let kt = f32::from(i) * 0.01;
            let rotation = kt / (2.0 * mass);
            let (plane, space) = kind.variances(kt);
            assert!(plane >= last && plane <= rotation, "{i}: {last} {plane} {rotation}");
            if rotation / (arm * arm) >= PLACE {
                let most = VALUE * arm * arm;
                assert!(plane >= most && plane <= 1.04 * most, "{i}: {plane}");
                after += 1;
            } else {
                before += 1;
            }
            assert!((space - rotation).abs() <= 1e-6 * rotation, "{i}: {space} {rotation}");
            last = plane;
        }
        assert!(before >= 20 && after >= 20);
    }
}
