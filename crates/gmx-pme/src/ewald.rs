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
// Ported from: src/gromacs/ewald/ewald.cpp @ ee69e670
// Ported from: src/gromacs/ewald/long_range_correction.cpp @ ee69e670

//! The plain Ewald sum over reciprocal space, and corrections to the long-range Coulomb
//! interaction that PME needs too.
//!
//! Tolerance class **T0** against GROMACS on the same machine: energies are single-precision
//! sums over wave vectors and atoms, as upstream.
//!
//! [`charge_correction`] treats one set of charges; for a free-energy perturbation the caller
//! combines the results of both states. The other two have functions of their own for that.
//! The z scaling of the box with walls is not ported.

use gmx_core::units::{DEBYE2ENM, ONE_4PI_EPS0};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

const PI: f64 = std::f64::consts::PI;

type C32 = [f32; 2];

fn cmul(a: C32, b: C32) -> C32 {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn invalid(msg: String) -> GmxError {
    GmxError::InvalidInput(msg)
}

/// Diagonal of a box that has a volume.
fn diagonal(b: &Matrix3) -> GmxResult<RVec> {
    let d = [b[0][0], b[1][1], b[2][2]];
    if d.iter().all(|&v| positive(v)) && positive(d[0] * d[1] * d[2]) {
        Ok(d)
    } else {
        Err(invalid(format!("no Ewald sum in the box {b:?}")))
    }
}

fn check_atoms(x: &[RVec], charge: &[f32], f: &[RVec]) -> GmxResult<()> {
    if x.len() == charge.len() && x.len() == f.len() {
        return Ok(());
    }
    Err(GmxError::InconsistentInput(format!(
        "{} positions, {} charges, {} forces",
        x.len(),
        charge.len(),
        f.len()
    )))
}

/// Energy and virial of the reciprocal sum with up to `kmax` wave vectors per dimension
/// and direction (`do_ewald`); adds the forces to `f`.
///
/// # Errors
/// * `InvalidInput` for a triclinic box, which upstream takes to be rectangular, and for a
///   coefficient or permittivity that is not positive.
/// * `InconsistentInput` when the arrays differ in length.
pub fn ewald_reciprocal(
    x: &[RVec],
    charge: &[f32],
    b: &Matrix3,
    kmax: [usize; 3],
    ewald_coefficient: f32,
    epsilon_r: f32,
    f: &mut [RVec],
) -> GmxResult<(f32, Matrix3)> {
    let (energy, _, virial) =
        reciprocal_of_states(x, &[charge], 0.0, b, kmax, ewald_coefficient, epsilon_r, f)?;
    Ok((energy, virial))
}

/// [`ewald_reciprocal`] of the charges `charge` of the end states at `lambda`. Returns
/// energy, dV/dλ and virial.
///
/// # Errors
/// As [`ewald_reciprocal`].
#[allow(clippy::too_many_arguments)]
pub fn ewald_reciprocal_perturbed(
    x: &[RVec],
    charge: [&[f32]; 2],
    lambda: f32,
    b: &Matrix3,
    kmax: [usize; 3],
    ewald_coefficient: f32,
    epsilon_r: f32,
    f: &mut [RVec],
) -> GmxResult<(f32, f32, Matrix3)> {
    reciprocal_of_states(x, &charge, lambda, b, kmax, ewald_coefficient, epsilon_r, f)
}

/// `do_ewald` for one state with `lambda` zero, or for two.
#[allow(clippy::too_many_arguments)]
fn reciprocal_of_states(
    x: &[RVec],
    states: &[&[f32]],
    lambda: f32,
    b: &Matrix3,
    kmax: [usize; 3],
    ewald_coefficient: f32,
    epsilon_r: f32,
    f: &mut [RVec],
) -> GmxResult<(f32, f32, Matrix3)> {
    states.iter().try_for_each(|charge| check_atoms(x, charge, f))?;
    let size = diagonal(b)?;
    if (0..3).any(|i| (0..3).any(|j| i != j && b[i][j] != 0.0)) {
        return Err(invalid("the plain Ewald sum needs a rectangular box".to_owned()));
    }
    if !positive(ewald_coefficient) || !positive(epsilon_r) || kmax.iter().any(|&k| k > 1 << 20) {
        return Err(invalid(format!(
            "Ewald sum with {kmax:?} wave vectors, coefficient {ewald_coefficient}, permittivity \
             {epsilon_r}"
        )));
    }
    let factor = (-1.0 / f64::from(4.0 * ewald_coefficient * ewald_coefficient)) as f32;
    let volume = f64::from(size[0] * size[1] * size[2]);
    let scale_recip = (4.0 * PI / volume * ONE_4PI_EPS0 / f64::from(epsilon_r)) as f32;
    let lll = size.map(|v| (2.0 * PI / f64::from(v)) as f32);

    // exp(i k x) for each number of waves, atom and dimension.
    let n_table = kmax.iter().max().copied().unwrap_or(0) + 1;
    let mut eir: Vec<Vec<[C32; 3]>> = vec![vec![[[1.0, 0.0]; 3]; x.len()]];
    if n_table > 1 {
        let one = |p: &RVec| {
            std::array::from_fn(|m| {
                let a = p[m] * lll[m];
                [a.cos(), a.sin()]
            })
        };
        eir.push(x.iter().map(one).collect());
    }
    for j in 2..n_table {
        let next = eir[j - 1]
            .iter()
            .zip(&eir[1])
            .map(|(a, b)| std::array::from_fn(|m| cmul(a[m], b[m])))
            .collect();
        eir.push(next);
    }
    let wave = |k: i64, atom: usize, d: usize| {
        let [re, im] = eir[k.unsigned_abs() as usize][atom][d];
        [re, if k < 0 { -im } else { im }]
    };

    let mut energies = [0.0_f32; 2];
    let mut vir = Matrix3::default();
    let mut tab_xy: Vec<C32> = vec![[0.0; 2]; x.len()];
    let mut tab_qxyz = tab_xy.clone();
    let [kx, ky, kz] = kmax.map(|k| k as i64);
    for ((&charge, scale), energy) in states.iter().zip([1.0 - lambda, lambda]).zip(&mut energies) {
        let (mut low_y, mut low_z) = (0, 1);
        for ix in 0..=kx {
            let mx = ix as f32 * lll[0];
            for iy in low_y..=ky {
                let my = iy as f32 * lll[1];
                for (a, t) in tab_xy.iter_mut().enumerate() {
                    *t = cmul(wave(ix, a, 0), wave(iy, a, 1));
                }
                for iz in low_z..=kz {
                    let mz = iz as f32 * lll[2];
                    let m2 = mx * mx + my * my + mz * mz;
                    let ak = (m2 * factor).exp() / m2;
                    let akv =
                        (2.0 * f64::from(ak) * (1.0 / f64::from(m2) - f64::from(factor))) as f32;
                    let (mut cs, mut ss) = (0.0_f32, 0.0_f32);
                    for (a, t) in tab_qxyz.iter_mut().enumerate() {
                        *t = cmul(tab_xy[a], wave(iz, a, 2)).map(|v| charge[a] * v);
                        cs += t[0];
                        ss += t[1];
                    }
                    *energy += ak * (cs * cs + ss * ss);
                    let t = scale * akv * (cs * cs + ss * ss);
                    let m = [mx, my, mz];
                    for i in 0..3 {
                        for j in i..3 {
                            vir[i][j] -= t * m[i] * m[j];
                        }
                    }
                    for (f, t) in f.iter_mut().zip(&tab_qxyz) {
                        let s = scale * ak * (cs * t[1] - ss * t[0]);
                        for d in 0..3 {
                            f[d] += s * m[d] * 2.0 * scale_recip;
                        }
                    }
                }
                low_z = -kz;
            }
            low_y = -ky;
        }
    }
    let [first, second] = energies;
    let (mut energy, mut dvdl) = (first, 0.0);
    if states.len() > 1 {
        let weight = 1.0 - f64::from(lambda);
        energy = (weight * f64::from(first) + f64::from(lambda * second)) as f32;
        dvdl = scale_recip * (second - first);
    }
    for i in 0..3 {
        for j in i..3 {
            let v = if i == j { vir[i][j] + energy } else { vir[i][j] };
            vir[i][j] = (-0.5 * f64::from(scale_recip) * f64::from(v)) as f32;
            vir[j][i] = vir[i][j];
        }
    }
    Ok((energy * scale_recip, dvdl, vir))
}

fn positive(v: f32) -> bool {
    v.is_finite() && v > 0.0
}

/// Energy of a net charge with the uniform background that neutralises it, and what it adds
/// to each diagonal element of the virial (`ewald_charge_correction`).
///
/// # Errors
/// `InvalidInput` for a box without volume, or a coefficient or permittivity that is not
/// positive.
pub fn charge_correction(
    charge_sum: f64,
    b: &Matrix3,
    ewald_coefficient: f32,
    epsilon_r: f32,
) -> GmxResult<(f32, f32)> {
    let (energy, _, virial) =
        charge_correction_perturbed([charge_sum; 2], 0.0, b, ewald_coefficient, epsilon_r)?;
    Ok((energy, virial))
}

/// [`charge_correction`] of the net charges of the end states at `lambda`. Returns energy,
/// dV/dλ and each diagonal element of the virial.
///
/// # Errors
/// As [`charge_correction`].
pub fn charge_correction_perturbed(
    charge_sum: [f64; 2],
    lambda: f32,
    b: &Matrix3,
    ewald_coefficient: f32,
    epsilon_r: f32,
) -> GmxResult<(f32, f32, f32)> {
    let d = diagonal(b)?;
    if !positive(ewald_coefficient)
        || !positive(epsilon_r)
        || !charge_sum.iter().all(|q| q.is_finite())
    {
        return Err(invalid(format!(
            "correction for net charges of {charge_sum:?}, Ewald coefficient \
             {ewald_coefficient}, permittivity {epsilon_r}"
        )));
    }
    let vol = d[0] * d[1] * d[2];
    let square = ewald_coefficient * ewald_coefficient;
    let fac = (PI * ONE_4PI_EPS0
        / (f64::from(epsilon_r) * 2.0 * f64::from(vol) * f64::from(vol) * f64::from(square)))
        as f32;
    let [a, b] = charge_sum.map(|q| (q * q) as f32);
    let vc = (a * (1.0 - lambda) + b * lambda) * fac;
    Ok((-vol * vc, -vol * (b - a) * fac, vc))
}

/// Shape of the infinite sample that the sum over images stands for (`EwaldGeometry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Geometry {
    /// A sphere, `3d`.
    ThreeD,
    /// A slab in the xy plane, `3dc`.
    ThreeDC,
}

/// Settings of [`dipole_correction`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DipoleSettings {
    /// Shape of the sample.
    pub geometry: Geometry,
    /// Relative permittivity of the medium inside.
    pub epsilon_r: f32,
    /// Relative permittivity around a sphere; 0 stands for infinite, which needs no
    /// correction.
    pub epsilon_surface: f32,
    /// Between two walls, how many times longer the cell of the Ewald sum is than the box along
    /// z (`wall_ewald_zfac`). The background of a net charge has the height of the box, as
    /// upstream (F-131).
    pub wall_scale: Option<f32>,
}

impl DipoleSettings {
    fn volume(&self, b: &Matrix3) -> GmxResult<f32> {
        let [x, y, z] = diagonal(b)?;
        let volume = x * y * self.wall_scale.map_or(z, |scale| scale * z);
        if positive(volume) {
            Ok(volume)
        } else {
            Err(invalid(format!("Ewald cell of {volume} nm³")))
        }
    }
}

/// The dipole correction of one state (`dipcorr`, `chargecorr`).
#[derive(Debug, Clone, Copy, Default)]
struct SurfaceField {
    coefficient: f32,
    /// Minus the force on a unit charge.
    force: RVec,
    /// The force on a unit charge per distance along z, of a net charge.
    charge_factor: f32,
    volume: f32,
}

impl SurfaceField {
    fn new(settings: &DipoleSettings, mu: RVec, charge_sum: f64, volume: f32) -> Self {
        let one_4pi_eps = (ONE_4PI_EPS0 / f64::from(settings.epsilon_r)) as f32;
        match settings.geometry {
            Geometry::ThreeD if settings.epsilon_surface == 0.0 => Self::default(),
            Geometry::ThreeD => {
                let c = (2.0 * PI * ONE_4PI_EPS0
                    / f64::from((2.0 * settings.epsilon_surface + settings.epsilon_r) * volume))
                    as f32;
                Self { coefficient: c, force: mu.map(|m| 2.0 * c * m), charge_factor: 0.0, volume }
            }
            Geometry::ThreeDC => {
                let c = (2.0 * PI * f64::from(one_4pi_eps) / f64::from(volume)) as f32;
                let factor = (f64::from(2.0 * c) * charge_sum) as f32;
                Self {
                    coefficient: c,
                    force: [0.0, 0.0, 2.0 * c * mu[2]],
                    // Not for a net charge that is near zero.
                    charge_factor: if charge_sum.abs() > 1e-4 { factor } else { 0.0 },
                    volume,
                }
            }
        }
    }

    /// Energy and diagonal of the virial, the latter times `weight`.
    #[allow(clippy::too_many_arguments)]
    fn energy(
        &self,
        geometry: Geometry,
        mu: RVec,
        charge_sum: f64,
        x: &[RVec],
        charge: &[f32],
        b: &Matrix3,
        weight: f32,
    ) -> (f32, RVec) {
        let c = self.coefficient;
        let energy = match geometry {
            Geometry::ThreeD => c * (mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2]),
            Geometry::ThreeDC => {
                let mut energy = c * mu[2] * mu[2];
                if self.charge_factor != 0.0 {
                    let mut sum = 0.0_f32;
                    for (q, x) in charge.iter().zip(x) {
                        sum += q * x[2] * x[2];
                    }
                    let spread = charge_sum * f64::from(b[2][2]) * f64::from(b[2][2]) / 12.0;
                    energy = (f64::from(energy)
                        - f64::from(c) * charge_sum * (f64::from(sum) + spread))
                        as f32;
                }
                energy
            }
        };
        let per_volume = weight / self.volume;
        let virial = std::array::from_fn(|d| {
            let v = -per_volume * energy;
            match geometry {
                Geometry::ThreeD => v + per_volume * 2.0 * c * (mu[d] * mu[d]),
                Geometry::ThreeDC if d == 2 => v + per_volume * 2.0 * energy,
                Geometry::ThreeDC => v,
            }
        });
        (energy, virial)
    }
}

fn check_dipole_settings(settings: &DipoleSettings) -> GmxResult<()> {
    let surface = settings.epsilon_surface;
    if positive(settings.epsilon_r) && surface.is_finite() && surface >= 0.0 {
        return Ok(());
    }
    Err(invalid(format!("dipole correction with {settings:?}")))
}

fn from_debye(dipole: RVec) -> RVec {
    dipole.map(|v| (f64::from(v) * DEBYE2ENM) as f32)
}

/// Correction for the dipole of the unit cell at the surface of the sample, and for the net
/// charge of a slab (`ewald_LRcorrection`). `dipole` is in debye. Adds the forces to `f`;
/// returns the energy and the diagonal of the virial.
///
/// The virial is that of upstream, which has `1/volume` where ½ belongs and leaves out the
/// off-diagonal elements that [`Geometry::ThreeD`] has (F-47).
///
/// # Errors
/// `InvalidInput` for a box without volume or a permittivity that makes no sense,
/// `InconsistentInput` when the arrays differ in length.
#[allow(clippy::too_many_arguments)]
pub fn dipole_correction(
    x: &[RVec],
    charge: &[f32],
    charge_sum: f64,
    dipole: RVec,
    b: &Matrix3,
    settings: &DipoleSettings,
    f: &mut [RVec],
) -> GmxResult<(f32, RVec)> {
    check_atoms(x, charge, f)?;
    check_dipole_settings(settings)?;
    let mu = from_debye(dipole);
    let field = SurfaceField::new(settings, mu, charge_sum, settings.volume(b)?);
    if field.coefficient == 0.0 {
        return Ok((0.0, [0.0; 3]));
    }
    for ((f, q), x) in f.iter_mut().zip(charge).zip(x) {
        for d in 0..3 {
            f[d] -= field.force[d] * q;
        }
        if field.charge_factor != 0.0 {
            f[2] += field.charge_factor * q * x[2];
        }
    }
    Ok(field.energy(settings.geometry, mu, charge_sum, x, charge, b, 1.0))
}

/// [`dipole_correction`] of the end states at `lambda`. Returns energy, dV/dλ and the
/// diagonal of the virial.
///
/// With a net charge in state B the forces are not those of the energy: upstream leaves out
/// the charge of the atom in the term for the net charge of that state (F-49).
///
/// # Errors
/// As [`dipole_correction`].
#[allow(clippy::too_many_arguments)]
pub fn dipole_correction_perturbed(
    x: &[RVec],
    charge: [&[f32]; 2],
    charge_sum: [f64; 2],
    dipole: [RVec; 2],
    lambda: f32,
    b: &Matrix3,
    settings: &DipoleSettings,
    f: &mut [RVec],
) -> GmxResult<(f32, f32, RVec)> {
    charge.iter().try_for_each(|charge| check_atoms(x, charge, f))?;
    check_dipole_settings(settings)?;
    let volume = settings.volume(b)?;
    let mu = dipole.map(from_debye);
    let fields: [_; 2] =
        std::array::from_fn(|s| SurfaceField::new(settings, mu[s], charge_sum[s], volume));
    let [a, b_field] = &fields;
    if a.coefficient == 0.0 {
        return Ok((0.0, 0.0, [0.0; 3]));
    }
    let weights = [1.0 - lambda, lambda];
    let has_charge = a.charge_factor != 0.0 || b_field.charge_factor != 0.0;
    for (i, (f, x)) in f.iter_mut().zip(x).enumerate() {
        let (qa, qb) = (charge[0][i], charge[1][i]);
        for d in 0..3 {
            f[d] -= weights[0] * a.force[d] * qa + weights[1] * b_field.force[d] * qb;
        }
        if has_charge {
            f[2] += (weights[0] * a.charge_factor * qa + weights[1] * b_field.charge_factor) * x[2];
        }
    }
    let states: [_; 2] = std::array::from_fn(|s| {
        let field = &fields[s];
        field.energy(settings.geometry, mu[s], charge_sum[s], x, charge[s], b, weights[s])
    });
    let [(energy_a, virial_a), (energy_b, virial_b)] = states;
    Ok((
        weights[0] * energy_a + weights[1] * energy_b,
        energy_b - energy_a,
        std::array::from_fn(|d| virial_a[d] + virial_b[d]),
    ))
}
