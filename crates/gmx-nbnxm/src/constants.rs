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
// Ported from: src/gromacs/mdtypes/interaction_const.cpp @ ee69e670
// Ported from: src/gromacs/ewald/ewald_utils.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/rf_util.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/forcerec.cpp @ ee69e670

//! Constants of the non-bonded interactions derived from the simulation parameters:
//! conversion factor, reaction field, Ewald coefficients, potential shifts and the
//! coefficients of the force and potential switch (`interaction_const_t`), and the matrix
//! of Lennard-Jones parameters.

use gmx_core::special::erfc;
use gmx_core::units::ONE_4PI_EPS0;
use gmx_core::{GmxError, GmxResult};
use gmx_topology::IParams;

/// The cut-off that stands for "no cut-off" (`GMX_CUTOFF_INF`, nm).
pub const CUTOFF_INF: f32 = 1e18;

/// Electrostatics methods the Verlet scheme can run (`CoulombInteractionType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoulombType {
    /// Plain cut-off.
    Cut,
    /// Reaction field; the older name "reaction-field-zero" is the same method.
    ReactionField,
    /// Ewald summation by any method (PME, plain Ewald, P3M-AD).
    Ewald,
}

/// Van der Waals methods the Verlet scheme can run (`VanDerWaalsType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VdwType {
    /// Cut-off, with the modifier.
    Cut,
    /// Lennard-Jones PME.
    Pme,
}

/// What happens to an interaction at the cut-off (`InteractionModifiers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modifier {
    /// The potential is shifted to zero at the cut-off.
    PotentialShift,
    /// Nothing.
    None,
    /// The potential is switched off.
    PotentialSwitch,
    /// Nothing; pairs are checked against the cut-off exactly.
    ExactCutoff,
    /// The force is switched off.
    ForceSwitch,
}

/// Combination rule of the Lennard-Jones PME grid (`LongRangeVdW`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LjPmeCombination {
    /// Geometric.
    Geometric,
    /// Lorentz-Berthelot.
    LorentzBerthelot,
}

fn unsupported(what: &str, value: i32) -> GmxError {
    GmxError::NotImplemented(format!("{what} {value} is not supported"))
}

impl CoulombType {
    /// Converts the value stored in a run input file.
    ///
    /// # Errors
    /// `NotImplemented` for tabulated, switched and removed methods.
    pub fn from_i32(value: i32) -> GmxResult<Self> {
        match value {
            0 => Ok(Self::Cut),
            1 | 16 => Ok(Self::ReactionField),
            3..=5 => Ok(Self::Ewald),
            _ => Err(unsupported("Coulomb interaction type", value)),
        }
    }
}

impl VdwType {
    /// Converts the value stored in a run input file.
    ///
    /// # Errors
    /// `NotImplemented` for tabulated and removed methods.
    pub fn from_i32(value: i32) -> GmxResult<Self> {
        match value {
            0 => Ok(Self::Cut),
            5 => Ok(Self::Pme),
            _ => Err(unsupported("van der Waals interaction type", value)),
        }
    }
}

impl Modifier {
    /// Converts the value stored in a run input file.
    ///
    /// # Errors
    /// `NotImplemented` for values without a meaning in the Verlet scheme.
    pub fn from_i32(value: i32) -> GmxResult<Self> {
        match value {
            1 => Ok(Self::PotentialShift),
            2 => Ok(Self::None),
            3 => Ok(Self::PotentialSwitch),
            4 => Ok(Self::ExactCutoff),
            5 => Ok(Self::ForceSwitch),
            _ => Err(unsupported("interaction modifier", value)),
        }
    }
}

/// The simulation parameters the constants are derived from. A cut-off of 0 means none.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonbondedSettings {
    /// Electrostatics method.
    pub coulomb_type: CoulombType,
    /// Modifier of the electrostatics.
    pub coulomb_modifier: Modifier,
    /// Coulomb cut-off (nm).
    pub rcoulomb: f32,
    /// Relative permittivity; 0 means infinite.
    pub epsilon_r: f32,
    /// Relative permittivity of the reaction field; 0 means infinite.
    pub epsilon_rf: f32,
    /// Relative strength of the Ewald direct-space potential at the cut-off.
    pub ewald_rtol: f32,
    /// Van der Waals method.
    pub vdw_type: VdwType,
    /// Modifier of the van der Waals interaction.
    pub vdw_modifier: Modifier,
    /// Van der Waals cut-off (nm).
    pub rvdw: f32,
    /// Where the switching starts (nm).
    pub rvdw_switch: f32,
    /// The same as `ewald_rtol` for Lennard-Jones PME.
    pub ewald_rtol_lj: f32,
}

/// Coefficients of a shifted or switched force (`shift_consts_t`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ShiftConstants {
    /// Of the square of the distance from the switching distance.
    pub c2: f32,
    /// Of the third power.
    pub c3: f32,
    /// Constant added to the potential.
    pub cpot: f32,
}

/// Coefficients of the potential switch function (`switch_consts_t`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[allow(missing_docs)]
pub struct SwitchConstants {
    pub c3: f32,
    pub c4: f32,
    pub c5: f32,
}

/// Constants of the van der Waals interaction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VdwConstants {
    /// Method.
    pub type_: VdwType,
    /// Modifier.
    pub modifier: Modifier,
    /// Cut-off (nm).
    pub cutoff: f32,
    /// Where the switching starts (nm).
    pub switch_distance: f32,
    /// Shift of the dispersion.
    pub dispersion_shift: ShiftConstants,
    /// Shift of the repulsion.
    pub repulsion_shift: ShiftConstants,
    /// Potential switch.
    pub switch: SwitchConstants,
    /// Ewald coefficient (1/nm), 0 without Lennard-Jones PME.
    pub ewald_coeff: f32,
    /// Shift of the Ewald potential at the cut-off.
    pub ewald_shift: f32,
}

/// Constants of the Coulomb interaction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoulombConstants {
    /// Method.
    pub type_: CoulombType,
    /// Modifier.
    pub modifier: Modifier,
    /// Cut-off (nm).
    pub cutoff: f32,
    /// Conversion factor divided by the relative permittivity (kJ mol^-1 nm e^-2).
    pub epsfac: f32,
    /// Reaction-field coefficient `k_rf` (1/nm^3).
    pub rf_coefficient: f32,
    /// Reaction-field shift `c_rf` (1/nm).
    pub rf_shift: f32,
    /// Ewald coefficient (1/nm), 0 without Ewald summation.
    pub ewald_coeff: f32,
    /// Shift of the Ewald potential at the cut-off (1/nm).
    pub ewald_shift: f32,
}

/// All constants (`interaction_const_t` without the tables and soft-core parameters).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InteractionConstants {
    /// Van der Waals.
    pub vdw: VdwConstants,
    /// Coulomb.
    pub coulomb: CoulombConstants,
}

/// Doubles an upper bound until `f` is at most `rtol`, then bisects to a tolerance of
/// `2^-60` of it. Single precision stops the bisection long before; upstream runs all
/// the iterations.
fn bisect(rc: f32, rtol: f32, f: impl Fn(f32) -> f32) -> GmxResult<f32> {
    // Upstream gives infinity or nonsense for these, or never leaves its first loop (F-38).
    if !(rc > 0.0 && rtol >= 0.0) {
        return Err(GmxError::InvalidInput(format!(
            "no Ewald coefficient for a cut-off of {rc} and a relative tolerance of {rtol}"
        )));
    }
    let mut high = 5.0_f32;
    let mut doublings = 0;
    loop {
        doublings += 1;
        high *= 2.0;
        // Also for NaN, which the dispersion gives once x^4 overflows.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(f(high) > rtol) {
            break;
        }
    }
    let mut low = 0.0_f32;
    let mut beta = high;
    for _ in 0..doublings + 60 {
        beta = (low + high) / 2.0;
        if f(beta) > rtol {
            low = beta;
        } else {
            high = beta;
        }
    }
    Ok(beta)
}

/// Ewald coefficient at which the direct-space Coulomb potential at `rc` is `rtol` of the
/// plain one (`calc_ewaldcoeff_q`).
///
/// # Errors
/// `InvalidInput` unless `rc` is positive and `rtol` is not negative.
pub fn ewald_coeff_q(rc: f32, rtol: f32) -> GmxResult<f32> {
    bisect(rc, rtol, |beta| erfc(f64::from(beta * rc)) as f32)
}

/// The same for the dispersion (`calc_ewaldcoeff_lj`).
///
/// # Errors
/// As [`ewald_coeff_q`].
pub fn ewald_coeff_lj(rc: f32, rtol: f32) -> GmxResult<f32> {
    bisect(rc, rtol, |beta| {
        let xrc = beta * rc;
        let xrc2 = xrc * xrc;
        let xrc4 = xrc2 * xrc2;
        (f64::from((-xrc2).exp()) * (f64::from(1.0 + xrc2) + f64::from(xrc4) / 2.0)) as f32
    })
}

/// Reaction-field coefficient and shift (`calc_rffac`).
#[must_use]
pub fn reaction_field(epsilon_r: f32, epsilon_rf: f32, rc: f32) -> (f32, f32) {
    let krf = if epsilon_rf == 0.0 {
        1.0 / (2.0 * rc * rc * rc)
    } else {
        (epsilon_rf - epsilon_r) / (2.0 * epsilon_rf + epsilon_r) / (rc * rc * rc)
    };
    (krf, 1.0 / rc + krf * rc * rc)
}

fn power3(x: f32) -> f32 {
    x * (x * x)
}

fn power4(x: f32) -> f32 {
    (x * x) * (x * x)
}

fn power6(x: f32) -> f32 {
    power3(x) * power3(x)
}

/// `force_switch_constants`: with p the power of the interaction,
/// force/p = r^-(p+1) + c2 s^2 + c3 s^3 with s the distance beyond `rsw`.
fn force_switch(p: f32, rsw: f32, rc: f32) -> ShiftConstants {
    let d = rc - rsw;
    let c2 = ((p + 1.0) * rsw - (p + 4.0) * rc) / (rc.powf(p + 2.0) * (d * d));
    let c3 = -((p + 1.0) * rsw - (p + 3.0) * rc) / (rc.powf(p + 2.0) * power3(d));
    let cpot = -rc.powf(-p) + p * c2 / 3.0 * power3(d) + p * c3 / 4.0 * power4(d);
    ShiftConstants { c2, c3, cpot }
}

/// `potential_switch_constants`: sw = 1 + c3 s^3 + c4 s^4 + c5 s^5.
fn potential_switch(rsw: f32, rc: f32) -> SwitchConstants {
    let d = rc - rsw;
    SwitchConstants { c3: -10.0 / power3(d), c4: 15.0 / power4(d), c5: -6.0 / (d * power4(d)) }
}

fn cutoff_inf(cutoff: f32) -> f32 {
    if cutoff == 0.0 { CUTOFF_INF } else { cutoff }
}

impl VdwConstants {
    fn new(s: &NonbondedSettings) -> GmxResult<Self> {
        let cutoff = cutoff_inf(s.rvdw);
        let (mut ewald_coeff, mut ewald_shift) = (0.0, 0.0);
        if s.vdw_type == VdwType::Pme {
            // The coefficient is derived from the parameter, not from the cut-off above.
            ewald_coeff = ewald_coeff_lj(s.rvdw, s.ewald_rtol_lj)?;
            if s.vdw_modifier == Modifier::PotentialShift {
                let x = ewald_coeff * cutoff;
                let crc2 = x * x;
                let c = f64::from(crc2);
                ewald_shift = ((f64::from((-crc2).exp()) * (f64::from(1.0 + crc2) + 0.5 * c * c)
                    - 1.0)
                    / f64::from(power6(cutoff))) as f32;
            }
        }
        let mut dispersion_shift = ShiftConstants::default();
        let mut repulsion_shift = ShiftConstants::default();
        let mut switch = SwitchConstants::default();
        match s.vdw_modifier {
            Modifier::PotentialShift => {
                let r6 = power6(cutoff);
                dispersion_shift.cpot = -1.0 / r6;
                repulsion_shift.cpot = -1.0 / (r6 * r6);
            }
            Modifier::ForceSwitch => {
                dispersion_shift = force_switch(6.0, s.rvdw_switch, cutoff);
                repulsion_shift = force_switch(12.0, s.rvdw_switch, cutoff);
            }
            Modifier::PotentialSwitch => switch = potential_switch(s.rvdw_switch, cutoff),
            Modifier::None | Modifier::ExactCutoff => {}
        }
        Ok(Self {
            type_: s.vdw_type,
            modifier: s.vdw_modifier,
            cutoff,
            switch_distance: s.rvdw_switch,
            dispersion_shift,
            repulsion_shift,
            switch,
            ewald_coeff,
            ewald_shift,
        })
    }
}

impl CoulombConstants {
    fn new(s: &NonbondedSettings) -> GmxResult<Self> {
        let cutoff = cutoff_inf(s.rcoulomb);
        let epsfac = if s.epsilon_r == 0.0 {
            // An infinite dielectric: no Coulomb interactions.
            0.0
        } else {
            (ONE_4PI_EPS0 / f64::from(s.epsilon_r)) as f32
        };
        let shifted = s.coulomb_modifier == Modifier::PotentialShift;
        let (rf_coefficient, rf_shift) = if s.coulomb_type == CoulombType::ReactionField {
            reaction_field(s.epsilon_r, s.epsilon_rf, cutoff)
        } else {
            // A plain cut-off may run in the reaction-field kernels.
            (0.0, if shifted { 1.0 / cutoff } else { 0.0 })
        };
        let (mut ewald_coeff, mut ewald_shift) = (0.0, 0.0);
        if s.coulomb_type == CoulombType::Ewald {
            ewald_coeff = ewald_coeff_q(s.rcoulomb, s.ewald_rtol)?;
            if shifted {
                ewald_shift = erfc(f64::from(ewald_coeff * cutoff)) as f32 / cutoff;
            }
        }
        Ok(Self {
            type_: s.coulomb_type,
            modifier: s.coulomb_modifier,
            cutoff,
            epsfac,
            rf_coefficient,
            rf_shift,
            ewald_coeff,
            ewald_shift,
        })
    }
}

impl InteractionConstants {
    /// Derives the constants (`init_interaction_const`).
    ///
    /// # Errors
    /// `InvalidInput` when an Ewald coefficient is needed and the cut-off or the relative
    /// tolerance does not define one, or when a switching distance is not below the
    /// cut-off (upstream leaves that check to `grompp`).
    pub fn new(s: &NonbondedSettings) -> GmxResult<Self> {
        let switched = matches!(s.vdw_modifier, Modifier::ForceSwitch | Modifier::PotentialSwitch);
        if switched && s.rvdw_switch >= cutoff_inf(s.rvdw) {
            // The coefficients would be infinite; `grompp` refuses such input.
            return Err(GmxError::InvalidInput(format!(
                "rvdw_switch ({}) must be < rvdw ({})",
                s.rvdw_switch, s.rvdw
            )));
        }
        Ok(Self { vdw: VdwConstants::new(s)?, coulomb: CoulombConstants::new(s)? })
    }
}

fn lj(iparams: &[IParams], k: usize) -> GmxResult<(f32, f32)> {
    match iparams.get(k) {
        Some(&IParams::Lj { c6, c12 }) => Ok((c6, c12)),
        _ => Err(GmxError::InvalidInput(format!("interaction type {k} is not Lennard-Jones"))),
    }
}

/// Number of rows of a parameter matrix, once all pairs of types are known to be there.
fn matrix_size(num_types: usize, add_filler: bool, iparams: &[IParams]) -> GmxResult<usize> {
    if num_types.checked_mul(num_types).is_none_or(|n| n > iparams.len()) {
        return Err(GmxError::InvalidInput(format!(
            "{} interaction types are too few for the pairs of {num_types} atom types",
            iparams.len()
        )));
    }
    Ok(num_types + usize::from(add_filler))
}

/// The matrix of Lennard-Jones parameters, `6 C6, 12 C12` for every pair of atom types
/// (`makeNonBondedParameterLists`).
///
/// The first `num_types` squared entries of `iparams` are the pairs of types. With
/// `add_filler`, one more type without interactions is added, for filler particles.
///
/// # Errors
/// `InvalidInput` when a pair is missing or has other than Lennard-Jones parameters
/// (Buckingham interactions are not supported by the Verlet scheme).
pub fn nonbonded_parameters(
    num_types: usize,
    add_filler: bool,
    iparams: &[IParams],
) -> GmxResult<Vec<f32>> {
    let n = matrix_size(num_types, add_filler, iparams)?;
    let mut nbfp = vec![0.0_f32; 2 * n * n];
    for i in 0..num_types {
        for j in 0..num_types {
            let (c6, c12) = lj(iparams, i * num_types + j)?;
            // The factors come from the derivative.
            nbfp[2 * (n * i + j)] = c6 * 6.0;
            nbfp[2 * (n * i + j) + 1] = c12 * 12.0;
        }
    }
    Ok(nbfp)
}

/// `6 C6` as the Lennard-Jones PME grid has it, in the layout of
/// [`nonbonded_parameters`] with zeros in the place of C12
/// (`makeLJPmeC6GridCorrectionParameters`).
///
/// # Errors
/// As [`nonbonded_parameters`].
pub fn lj_pme_grid_parameters(
    num_types: usize,
    add_filler: bool,
    iparams: &[IParams],
    rule: LjPmeCombination,
) -> GmxResult<Vec<f32>> {
    let n = matrix_size(num_types, add_filler, iparams)?;
    let sixth_root = |x: f32| x.cbrt().sqrt();
    let mut grid = vec![0.0_f32; 2 * n * n];
    for i in 0..num_types {
        for j in 0..num_types {
            let (c6i, c12i) = lj(iparams, i * (num_types + 1))?;
            let (c6j, c12j) = lj(iparams, j * (num_types + 1))?;
            let mut c6 = (c6i * c6j).sqrt();
            if rule == LjPmeCombination::LorentzBerthelot && c6 != 0.0 && c12i != 0.0 && c12j != 0.0
            {
                let sigma = sixth_root(c12i / c6i) + sixth_root(c12j / c6j);
                let epsilon_i = c6i * c6i / c12i;
                let epsilon_j = c6j * c6j / c12j;
                let s = 0.5 * f64::from(sigma);
                let s3 = s * (s * s);
                c6 = (f64::from((epsilon_i * epsilon_j).sqrt()) * (s3 * s3)) as f32;
            }
            grid[2 * (i * n + j)] = c6 * 6.0;
        }
    }
    Ok(grid)
}
