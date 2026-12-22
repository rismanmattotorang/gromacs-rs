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
// Ported from: src/gromacs/mdlib/dispersioncorrection.cpp @ ee69e670
// Ported from: src/gromacs/tables/forcetable.cpp @ ee69e670

//! Correction of energy and pressure for the Lennard-Jones interactions that the cut-off
//! leaves out, or that a switch changes, for a homogeneous fluid.
//!
//! The averages of C6 and C12 over all pairs of atoms that are not excluded are multiplied
//! by integrals of the missing part of the potential over all distances. Arithmetic is
//! upstream's: averages and integrals in double, results in single precision.

use std::f64::consts::PI;

use gmx_core::units::PRESFAC;
use gmx_core::{GmxError, GmxResult, Matrix3};
use gmx_topology::Mtop;
use gmx_topology::atoms::Atom;

use crate::constants::{
    LjPmeCombination, Modifier, VdwConstants, VdwType, lj_pme_grid_parameters, nonbonded_parameters,
};

/// What is corrected (`DispersionCorrectionType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispersionCorrectionType {
    /// Nothing.
    No,
    /// Energy and pressure, for the dispersion.
    EnergyPressure,
    /// Energy, for the dispersion.
    Energy,
    /// Energy and pressure, for dispersion and repulsion.
    AllEnergyPressure,
    /// Energy, for dispersion and repulsion.
    AllEnergy,
}

impl DispersionCorrectionType {
    /// Converts the value stored in a run input file.
    ///
    /// # Errors
    /// `InvalidInput` for a value without a meaning.
    pub fn from_i32(value: i32) -> GmxResult<Self> {
        match value {
            0 => Ok(Self::No),
            1 => Ok(Self::EnergyPressure),
            2 => Ok(Self::Energy),
            3 => Ok(Self::AllEnergyPressure),
            4 => Ok(Self::AllEnergy),
            _ => Err(GmxError::InvalidInput(format!("dispersion correction type {value}"))),
        }
    }

    fn has_repulsion(self) -> bool {
        matches!(self, Self::AllEnergy | Self::AllEnergyPressure)
    }

    fn has_pressure(self) -> bool {
        matches!(self, Self::EnergyPressure | Self::AllEnergyPressure)
    }
}

/// How a system is corrected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DispersionSettings {
    /// What is corrected.
    pub kind: DispersionCorrectionType,
    /// Combination rule of the grid, for Lennard-Jones PME. The correction is then for the
    /// difference between the parameters and those of the rule.
    pub pme_rule: LjPmeCombination,
    /// The system has a state B.
    pub perturbed: bool,
    /// The last molecule is a test particle (integrators `tpi` and `tpic`): only its
    /// interactions with the rest are corrected.
    pub test_particle: bool,
}

/// The corrections for a box (`DispersionCorrection::Correction`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Correction {
    /// Added to each diagonal element of the virial (kJ/mol).
    pub virial: f32,
    /// Added to the pressure (bar).
    pub pressure: f32,
    /// Added to the energy (kJ/mol).
    pub energy: f32,
    /// Added to dH/dλ (kJ/mol).
    pub dvdl: f32,
}

/// Averages over the pairs of a topology in one state (C6, C12).
type Averages = [f32; 2];

/// Values for the dispersion and the repulsion.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Both {
    six: f32,
    twelve: f32,
}

impl Both {
    fn add(&mut self, six: f64, twelve: f64) {
        self.six = (f64::from(self.six) + six) as f32;
        self.twelve = (f64::from(self.twelve) + twelve) as f32;
    }
}

/// Parameters of the correction that do not depend on the box.
#[derive(Debug, Clone, PartialEq)]
pub struct DispersionCorrection {
    settings: DispersionSettings,
    num_atoms: i32,
    /// Number of interactions to correct for, usually half the number of atoms.
    num_corrections: f32,
    averages: [Averages; 2],
    integrals: Integrals,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Integrals {
    energy_shift: Both,
    energy: Both,
    virial: Both,
}

fn invalid(what: String) -> GmxError {
    GmxError::InvalidInput(what)
}

impl DispersionCorrection {
    /// Prepares the correction of a system.
    ///
    /// # Errors
    /// `InvalidInput` when the topology is inconsistent, a switched interaction has no
    /// switching distance above 0 and below the cut-off, or the cut-off is too short.
    pub fn new(mtop: &Mtop, settings: &DispersionSettings, vdw: &VdwConstants) -> GmxResult<Self> {
        let mut out = Self {
            settings: *settings,
            num_atoms: 0,
            num_corrections: 0.0,
            averages: [[0.0; 2]; 2],
            integrals: Integrals::default(),
        };
        if settings.kind == DispersionCorrectionType::No {
            return Ok(out);
        }
        let types = usize::try_from(mtop.ffparams.atnr)
            .map_err(|_| invalid(format!("{} atom types", mtop.ffparams.atnr)))?;
        let mut nbfp = nonbonded_parameters(types, false, &mtop.ffparams.iparams)?;
        if vdw.type_ == VdwType::Pme {
            let rule = settings.pme_rule;
            let grid = lj_pme_grid_parameters(types, false, &mtop.ffparams.iparams, rule)?;
            nbfp.iter_mut().step_by(2).zip(grid.iter().step_by(2)).for_each(|(a, b)| *a -= b);
        }
        let pairs = Pairs::new(mtop, types, nbfp)?;
        if settings.test_particle {
            let last = pairs.blocks.last().map_or(0, |b| b.atoms.len() as i32);
            out.num_atoms = mtop.natoms - last;
            out.num_corrections = last as f32;
        } else {
            out.num_atoms = mtop.natoms;
            out.num_corrections = (0.5 * f64::from(mtop.natoms)) as f32;
        }
        for state in 0..if settings.perturbed { 2 } else { 1 } {
            out.averages[state] = if settings.test_particle {
                pairs.average_of_test_particle(state)?
            } else {
                pairs.average(state)
            };
        }
        out.integrals = Integrals::new(vdw, mtop.ffparams.reppow)?;
        Ok(out)
    }

    /// The averages of C6 and C12 over all pairs, in state A and B. Those of B are 0 in a
    /// system that is not perturbed.
    #[must_use]
    pub fn averages(&self) -> [[f32; 2]; 2] {
        self.averages
    }

    /// Computes the integrals for other constants of the interaction, for instance after the
    /// cut-off was changed to balance PME (`DispersionCorrection::setParameters`).
    ///
    /// # Errors
    /// As [`DispersionCorrection::new`].
    pub fn set_parameters(&mut self, vdw: &VdwConstants, repulsion_power: f64) -> GmxResult<()> {
        if self.settings.kind != DispersionCorrectionType::No {
            self.integrals = Integrals::new(vdw, repulsion_power)?;
        }
        Ok(())
    }

    /// The corrections for a box (`DispersionCorrection::calculate`). `lambda` is the van
    /// der Waals coupling parameter and has no effect without a state B.
    ///
    /// # Errors
    /// `InvalidInput` for a box without volume.
    pub fn calculate(&self, b: &Matrix3, lambda: f32) -> GmxResult<Correction> {
        let kind = self.settings.kind;
        let mut out = Correction::default();
        if kind == DispersionCorrectionType::No {
            return Ok(out);
        }
        let inverse_volume = 1.0 / determinant(b);
        if !(inverse_volume.is_finite() && inverse_volume > 0.0) {
            return Err(invalid(format!("dispersion correction in the box {b:?}")));
        }
        let density = self.num_atoms as f32 * inverse_volume;
        let n = self.num_corrections;
        let [a, state_b] = self.averages;
        let [c6, c12] = if self.settings.perturbed {
            std::array::from_fn(|k| (1.0 - lambda) * a[k] + lambda * state_b[k])
        } else {
            a
        };
        let i = &self.integrals;
        let difference = n * (density * i.energy.six - i.energy_shift.six);
        out.energy += c6 * difference;
        if self.settings.perturbed {
            out.dvdl += (state_b[0] - a[0]) * difference;
        }
        if kind.has_repulsion() {
            let difference = n * (density * i.energy.twelve - i.energy_shift.twelve);
            out.energy += c12 * difference;
            if self.settings.perturbed {
                out.dvdl += (state_b[1] - a[1]) * difference;
            }
        }
        if kind.has_pressure() {
            out.virial = (f64::from(n * density * c6 * i.virial.six) / 3.0) as f32;
            if kind.has_repulsion() {
                out.virial = (f64::from(out.virial)
                    + f64::from(n * density * c12 * i.virial.twelve) / 3.0)
                    as f32;
            }
            // The factor 2 is because of the definition of the virial.
            out.pressure =
                (-2.0 * f64::from(inverse_volume) * f64::from(out.virial) * PRESFAC) as f32;
        }
        Ok(out)
    }
}

fn determinant(a: &Matrix3) -> f32 {
    a[0][0] * (a[1][1] * a[2][2] - a[2][1] * a[1][2])
        - a[1][0] * (a[0][1] * a[2][2] - a[2][1] * a[0][2])
        + a[2][0] * (a[0][1] * a[1][2] - a[1][1] * a[0][2])
}

/// Atoms of a block of molecules.
struct Block<'a> {
    molecules: i32,
    atoms: &'a [Atom],
    excluded: &'a gmx_topology::mtop::ListOfLists,
}

/// Sums over the pairs of a topology (`DispersionCorrection::TopologyParams`).
struct Pairs<'a> {
    blocks: Vec<Block<'a>>,
    types: usize,
    /// `6 C6, 12 C12` of each pair of types.
    nbfp: Vec<f32>,
}

/// Running sums of C6 and C12.
#[derive(Default)]
struct Sum {
    six: f64,
    twelve: f64,
    pairs: i64,
}

impl Sum {
    fn add(&mut self, count: i64, [c6, c12]: [f32; 2]) {
        // The parameters have the factors 6 and 12 of the derivative.
        self.six += f64::from(count as f32 * c6) / 6.0;
        self.twelve += f64::from(count as f32 * c12) / 12.0;
        self.pairs += count;
    }

    fn average(&self) -> Averages {
        if self.pairs <= 0 {
            return [0.0; 2];
        }
        [(self.six / self.pairs as f64) as f32, (self.twelve / self.pairs as f64) as f32]
    }
}

impl<'a> Pairs<'a> {
    fn new(mtop: &'a Mtop, types: usize, nbfp: Vec<f32>) -> GmxResult<Self> {
        let blocks: Option<Vec<Block>> = mtop
            .molblock
            .iter()
            .map(|b| {
                let t = mtop.moltype.get(usize::try_from(b.type_).ok()?)?;
                let atoms = &t.atoms.atom[..];
                let known = atoms
                    .iter()
                    .all(|a| usize::from(a.type_) < types && usize::from(a.type_b) < types);
                let inside = t.excls.elements.iter().all(|&k| k >= 0 && (k as usize) < atoms.len());
                let fits = known && inside && t.excls.len() == atoms.len() && b.nmol >= 0;
                fits.then_some(Block { molecules: b.nmol, atoms, excluded: &t.excls })
            })
            .collect();
        let blocks = blocks.ok_or_else(|| {
            invalid("dispersion correction: unknown molecule or atom types or exclusions".into())
        })?;
        Ok(Self { blocks, types, nbfp })
    }

    fn parameters(&self, i: usize, j: usize) -> [f32; 2] {
        let at = 2 * (self.types * i + j);
        [self.nbfp[at], self.nbfp[at + 1]]
    }

    fn average(&self, state: usize) -> Averages {
        let mut count = vec![0_i64; self.types];
        for b in &self.blocks {
            for a in b.atoms {
                count[type_of(a, state)] += i64::from(b.molecules);
            }
        }
        let mut sum = Sum::default();
        for i in 0..self.types {
            for j in i..self.types {
                let pairs =
                    if i == j { count[i] * (count[i] - 1) / 2 } else { count[i] * count[j] };
                sum.add(pairs, self.parameters(i, j));
            }
        }
        // Without the excluded pairs: some combinations may never occur and have any value.
        for b in &self.blocks {
            for (i, a) in b.atoms.iter().enumerate() {
                for &k in b.excluded.list(i) {
                    if k as usize > i {
                        let other = type_of(&b.atoms[k as usize], state);
                        let p = self.parameters(type_of(a, state), other);
                        sum.add(-i64::from(b.molecules), p);
                    }
                }
            }
        }
        sum.average()
    }

    fn average_of_test_particle(&self, state: usize) -> GmxResult<Averages> {
        let Some((last, others)) = self.blocks.split_last() else { return Ok([0.0; 2]) };
        if last.molecules < 1 || (others.is_empty() && last.molecules == 1) {
            return Err(invalid("a system of nothing but a test particle".to_owned()));
        }
        let mut sum = Sum::default();
        for (m, b) in self.blocks.iter().enumerate() {
            // The test particle does not interact with itself.
            let molecules = b.molecules - i32::from(m == others.len());
            for other in b.atoms {
                for a in last.atoms {
                    let p = self.parameters(type_of(a, state), type_of(other, state));
                    sum.add(i64::from(molecules), p);
                }
            }
        }
        Ok(sum.average())
    }
}

fn type_of(a: &Atom, state: usize) -> usize {
    usize::from(if state == 0 { a.type_ } else { a.type_b })
}

impl Integrals {
    /// `DispersionCorrection::setInteractionParameters`.
    fn new(vdw: &VdwConstants, repulsion_power: f64) -> GmxResult<Self> {
        let mut out = Self::default();
        let (mut energy, mut virial) = (Both::default(), Both::default());
        let rc = f64::from(vdw.cutoff);
        let switched = matches!(vdw.modifier, Modifier::PotentialSwitch | Modifier::ForceSwitch);
        if !(rc.is_finite() && rc > 0.0) {
            return Err(invalid(format!("dispersion correction for a cut-off of {rc} nm")));
        }
        let shift_only = matches!(vdw.modifier, Modifier::None | Modifier::PotentialShift);
        if vdw.type_ == VdwType::Pme && !shift_only {
            return Err(invalid(format!(
                "dispersion correction for Lennard-Jones PME with modifier {:?}",
                vdw.modifier
            )));
        }
        if switched {
            let r1 = f64::from(vdw.switch_distance);
            if !(r1 > 0.0 && r1 < rc) {
                return Err(invalid(format!(
                    "dispersion correction for an interaction switched off from {r1} to {rc} nm"
                )));
            }
        }
        if switched || vdw.modifier == Modifier::PotentialShift {
            // The cut-offs are rounded to points of the table.
            let end = (vdw.cutoff * SCALE).ceil();
            let start = if switched { (vdw.switch_distance * SCALE).floor() } else { end };
            let r0 = f64::from(start / SCALE);
            let rc3 = r0 * r0 * r0;
            let rc9 = rc3 * rc3 * rc3;
            let shift =
                [f64::from((-1.0 / (rc3 * rc3)) as f32), f64::from((1.0 / (rc9 * rc3)) as f32)];
            out.energy_shift = Both { six: shift[0] as f32, twelve: shift[1] as f32 };
            if switched {
                let six = LjTable::new(6.0, vdw, repulsion_power)?;
                let twelve = LjTable::new(12.0, vdw, repulsion_power)?;
                let (start, end) = (start as usize, end as usize);
                if vdw.modifier == Modifier::ForceSwitch {
                    out.energy_shift = Both {
                        six: (shift[0] - 6.0 * f64::from(six.point(start)[0])) as f32,
                        twelve: (shift[1] - 12.0 * f64::from(twelve.point(start)[0])) as f32,
                    };
                } else {
                    out.energy_shift = Both::default();
                }
                add_constant(&mut energy, &out.energy_shift, rc3);
                let (six, twelve) = (six.integrate(start, end), twelve.integrate(start, end));
                energy.add(-six[0], -twelve[0]);
                virial.add(-six[1], -twelve[1]);
            } else {
                add_constant(&mut energy, &out.energy_shift, rc3);
            }
            add_beyond(&mut energy, &mut virial, r0);
        } else {
            add_beyond(&mut energy, &mut virial, rc);
        }
        out.energy = energy;
        // The factor 0.5 is due to the definition of the virial.
        out.virial = Both {
            six: (0.5 * f64::from(virial.six)) as f32,
            twelve: (0.5 * f64::from(virial.twelve)) as f32,
        };
        let all = [out.energy_shift, out.energy, out.virial];
        if !all.iter().all(|b| b.six.is_finite() && b.twelve.is_finite()) {
            return Err(invalid(format!("dispersion correction for a cut-off of {rc} nm")));
        }
        Ok(out)
    }
}

/// A constant shift of the potential from 0 to the radius with the third power `rc3`. This
/// counts the interaction of an atom with itself, which `calculate` takes off.
fn add_constant(energy: &mut Both, shift: &Both, rc3: f64) {
    energy.add(
        4.0 * PI * f64::from(shift.six) * rc3 / 3.0,
        4.0 * PI * f64::from(shift.twelve) * rc3 / 3.0,
    );
}

/// What a cut-off at `r` leaves out (`addCorrectionBeyondCutoff`).
fn add_beyond(energy: &mut Both, virial: &mut Both, r: f64) {
    let rc3 = r * r * r;
    let rc9 = rc3 * rc3 * rc3;
    energy.add(-4.0 * PI / (3.0 * rc3), 4.0 * PI / (9.0 * rc9));
    virial.add(8.0 * PI / rc3, -16.0 * PI / (3.0 * rc9));
}

/// Points per nm of the tables.
const SCALE: f32 = 500.0;

/// Cubic spline table of the dispersion or the repulsion with a switch, divided by 6 or 12
/// (a column of `make_tables`).
struct LjTable {
    /// The factor the table is divided by.
    factor: f64,
    /// Y, F, G, H of each point.
    data: Vec<[f32; 4]>,
}

impl LjTable {
    /// `fill_table` and `copy2table` for `LJ6Switch`, `LJ12Switch`, `LJ6Shift`, `LJ12Shift`.
    fn new(factor: f64, vdw: &VdwConstants, repulsion_power: f64) -> GmxResult<Self> {
        const NX0: usize = 10;
        let dispersion = factor == 6.0;
        let points = vdw.cutoff * SCALE;
        if !(points >= (NX0 + 2) as f32 && points < 1.0e8) {
            return Err(invalid(format!("no table for a cut-off of {} nm", vdw.cutoff)));
        }
        let n = points as usize;
        let is_12 = (repulsion_power - 12.0).abs()
            <= 0.5 * (10.0 * f64::EPSILON) * (repulsion_power.abs() + 12.0);
        let (r1, rc) = (f64::from(vdw.switch_distance), f64::from(vdw.cutoff));
        let force_switch = vdw.modifier == Modifier::ForceSwitch;
        let ksw = 1.0 / power5(rc - r1);
        // Coefficients of the switched force.
        let p = if dispersion { 6.0 } else { repulsion_power };
        let d = rc - r1;
        let sign = if dispersion { -1.0 } else { 1.0 };
        let mut a = p * ((p + 1.0) * r1 - (p + 4.0) * rc) / (rc.powf(p + 2.0) * (d * d));
        let mut b = -p * ((p + 1.0) * r1 - (p + 3.0) * rc) / (rc.powf(p + 2.0) * power3(d));
        let mut c = 1.0 / rc.powf(p) - a / 3.0 * power3(d) - b / 4.0 * power4(d);
        (a, b, c) = (sign * a, sign * b, sign * c);
        let (a_3, b_4) = (a / 3.0, b / 4.0);

        let x: Vec<f64> = (0..n).map(|i| i as f64 / f64::from(SCALE)).collect();
        let mut v = vec![0.0_f64; n];
        let mut f = vec![0.0_f64; n];
        for i in NX0..n {
            let r = x[i];
            if r >= rc {
                continue;
            }
            let r2 = r * r;
            let r6 = 1.0 / (r2 * r2 * r2);
            let (mut vt, mut ft);
            if dispersion {
                vt = -r6;
                ft = 6.0 * vt / r;
            } else {
                vt = if is_12 { r6 * r6 } else { r.powf(-repulsion_power) };
                ft = repulsion_power * vt / r;
            }
            let s = r - r1;
            if force_switch {
                vt -= c;
                if r > r1 {
                    let s2 = s * s;
                    let s3 = s * s2;
                    vt += -a_3 * s3 - b_4 * s2 * s2;
                    ft += a * s2 + b * s3;
                }
            } else if r > r1 {
                let sw = 1.0 - 10.0 * power3(s) * ksw * (d * d) + 15.0 * power4(s) * ksw * d
                    - 6.0 * power5(s) * ksw;
                let dsw = -30.0 * (s * s) * ksw * (d * d) + 60.0 * power3(s) * ksw * d
                    - 30.0 * power4(s) * ksw;
                ft = ft * sw - vt * dsw;
                vt *= sw;
            }
            (v[i], f[i]) = (vt, ft);
        }
        for i in (0..NX0).rev() {
            v[i] = v[i + 1] + f[i + 1] * (x[i + 1] - x[i]);
            f[i] = f[i + 1];
        }
        let scale = f64::from((1.0 / factor) as f32);
        let mut h = 0.0;
        let data = (0..n)
            .map(|i| {
                let (mut gg, mut hh) = (0.0, 0.0);
                if i < n - 1 {
                    h = x[i + 1] - x[i];
                    gg = 3.0 * (v[i + 1] - v[i]) + (f[i + 1] + 2.0 * f[i]) * h;
                    hh = -2.0 * (v[i + 1] - v[i]) - (f[i + 1] + f[i]) * h;
                }
                [v[i], -f[i] * h, gg, hh].map(|v| (scale * v) as f32)
            })
            .collect();
        Ok(Self { factor, data })
    }

    /// Zero past the last point, as in the memory upstream allocates.
    fn point(&self, i: usize) -> [f32; 4] {
        self.data.get(i).copied().unwrap_or_default()
    }

    /// Integrals of energy and virial between two points, exact for the spline
    /// (`integrate_table`).
    fn integrate(&self, start: usize, end: usize) -> [f64; 2] {
        let inv = 1.0 / f64::from(SCALE);
        let inv2 = inv * inv;
        let inv3 = inv * inv2;
        let (mut energy, mut virial) = (0.0_f64, 0.0_f64);
        for i in start..end {
            let r = i as f64 * inv;
            let (ea, eb, ec) = (inv3, 2.0 * inv2 * r, inv * r * r);
            let (pa, pb, pc, pd) = (inv3, 3.0 * inv2 * r, 3.0 * inv * r * r, r * r * r);
            let [y, f, g, h] = self.point(i).map(f64::from);
            energy += y * (ea / 3.0 + eb / 2.0 + ec)
                + f * (ea / 4.0 + eb / 3.0 + ec / 2.0)
                + g * (ea / 5.0 + eb / 4.0 + ec / 3.0)
                + h * (ea / 6.0 + eb / 5.0 + ec / 4.0);
            virial += f * (pa / 4.0 + pb / 3.0 + pc / 2.0 + pd)
                + 2.0 * g * (pa / 5.0 + pb / 4.0 + pc / 3.0 + pd / 2.0)
                + 3.0 * h * (pa / 6.0 + pb / 5.0 + pc / 4.0 + pd / 3.0);
        }
        [4.0 * PI * energy * self.factor, 4.0 * PI * virial * self.factor]
    }
}

fn power3(x: f64) -> f64 {
    x * (x * x)
}

fn power4(x: f64) -> f64 {
    (x * x) * (x * x)
}

fn power5(x: f64) -> f64 {
    x * power4(x)
}
