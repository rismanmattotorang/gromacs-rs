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
// Ported from: src/gromacs/nbnxm/freeenergykernel.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/softcore_functions.h @ ee69e670
// Ported from: src/gromacs/nbnxm/atompairlist.h @ ee69e670
// Ported from: src/gromacs/nbnxm/freeenergydispatch.cpp @ ee69e670
// Ported from: src/gromacs/simd/include/gromacs/simd/scalar/scalar_math.h @ ee69e670

//! The kernel for pairs with a perturbed atom, in runs with free-energy perturbation.
//!
//! Such pairs are in a list of their own. Each is computed twice, with the parameters of
//! states A and B, optionally with a soft core, and the results are mixed with λ. The
//! kernel is the scalar one of the C++ (`ScalarDataTypes`), with its operand order in the
//! mixed-precision build; Ewald corrections come from the rational approximations of the
//! SIMD module, not from tables.

use gmx_core::pbc::NUM_SHIFT_VECTORS;
use gmx_core::softcore::{SoftCoreParameters, SoftcoreType};
use gmx_core::{GmxError, GmxResult, RVec};

use crate::constants::{CoulombType, InteractionConstants, Modifier, VdwType};
use crate::kernel_ref::LjParameters;

/// Smaller squared distances are replaced by this one (`c_minDistanceSquared`, nm²).
const MIN_DISTANCE_SQUARED: f32 = 1.0e-12;

/// Upper limit of r^-6 in Lennard-Jones interactions (`c_maxRInvSix`, nm^-6): overlapping
/// atoms get a large energy, not an infinite one.
const MAX_R_INV_SIX: f32 = 1.0e15;

/// An i-atom of a [`PerturbedList`] with the range of its j-atoms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerturbedI {
    /// The atom.
    pub atom: u32,
    /// Index of the periodic shift added to its position.
    pub shift: u32,
    /// Where the energies of its pairs are added.
    pub energy_pair: u32,
    /// First j-atom in [`PerturbedList::j`].
    pub j_start: u32,
    /// One past the last j-atom.
    pub j_end: u32,
}

/// A j-atom of a [`PerturbedList`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerturbedJ {
    /// The atom.
    pub atom: u32,
    /// The pair is not excluded.
    pub interacts: bool,
}

/// A list of atom pairs with a perturbed atom (`AtomPairlist`).
///
/// Each pair appears once per periodic image, and a perturbed atom with itself as an
/// excluded pair in the central shift: this gives its self-energy.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PerturbedList {
    /// The i-atoms.
    pub i: Vec<PerturbedI>,
    /// The j-atoms.
    pub j: Vec<PerturbedJ>,
}

impl PerturbedList {
    /// Number of excluded pairs in the list (`numExclusionsWithinRlist`).
    #[must_use]
    pub fn num_excluded(&self) -> usize {
        self.j.iter().filter(|j| !j.interacts).count()
    }
}

/// The atoms, with their parameters in states A and B.
#[derive(Debug, Clone, Copy)]
pub struct PerturbedAtoms<'a> {
    /// Positions (nm), all in the central box.
    pub x: &'a [RVec],
    /// Charges (e) in states A and B.
    pub charge: [&'a [f32]; 2],
    /// Atom types in states A and B.
    pub atom_type: [&'a [u32]; 2],
}

/// λ of the two kinds of non-bonded interactions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonbondedLambda {
    /// Of electrostatics (`coul-lambdas`).
    pub coulomb: f32,
    /// Of Van der Waals interactions (`vdw-lambdas`).
    pub vdw: f32,
}

/// What a call of the kernel computes besides dV/dλ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerturbedWork {
    /// Forces.
    pub forces: bool,
    /// Forces on the shifted i-atoms, for the virial. Only with `forces`.
    pub shift_forces: bool,
    /// Energies.
    pub energy: bool,
}

/// What a call of the kernel adds its results to.
#[derive(Debug, Clone, PartialEq)]
pub struct PerturbedOutput {
    /// Forces (kJ mol⁻¹ nm⁻¹); may be empty when none are computed.
    pub f: Vec<RVec>,
    /// Forces on the shifted i-atoms, per shift vector.
    pub fshift: [RVec; NUM_SHIFT_VECTORS],
    /// Coulomb energies (kJ mol⁻¹), at the places the list names.
    pub coulomb: Vec<f32>,
    /// Lennard-Jones energies, likewise.
    pub vdw: Vec<f32>,
    /// dV/dλ of the electrostatics (kJ mol⁻¹).
    pub dvdl_coulomb: f32,
    /// dV/dλ of the Van der Waals interactions.
    pub dvdl_vdw: f32,
}

impl PerturbedOutput {
    /// Zeroed output for `num_forces` atoms and `num_energies` pairs of energy groups.
    #[must_use]
    pub fn new(num_forces: usize, num_energies: usize) -> Self {
        Self {
            f: vec![[0.0; 3]; num_forces],
            fshift: [[0.0; 3]; NUM_SHIFT_VECTORS],
            coulomb: vec![0.0; num_energies],
            vdw: vec![0.0; num_energies],
            dvdl_coulomb: 0.0,
            dvdl_vdw: 0.0,
        }
    }
}

/// Which soft core acts (`KernelSoftcoreType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SoftCore {
    None,
    Beutler,
    Gapsys,
}

/// Form of the Lennard-Jones interaction (`LJKernelType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LjForm {
    Cutoff,
    ForceSwitch,
    PotentialSwitch,
    Ewald,
}

/// The kernel with its constants and parameters.
#[derive(Debug, Clone, Copy)]
pub struct PerturbedKernel<'a> {
    ic: &'a InteractionConstants,
    soft_core: &'a SoftCoreParameters,
    lj: &'a LjParameters,
    lj_grid: &'a [f32],
    form: LjForm,
    core: SoftCore,
}

impl<'a> PerturbedKernel<'a> {
    /// Selects the kernel (`gmx_nb_free_energy_kernel`, `dispatchKernel`).
    ///
    /// `lj_grid` is the matrix of [`crate::constants::lj_pme_grid_parameters`], read only
    /// with Lennard-Jones PME.
    ///
    /// # Errors
    /// `InvalidInput` for a modifier the kernels do not have, or when the grid matrix has
    /// another size than the Lennard-Jones matrix.
    pub fn new(
        ic: &'a InteractionConstants,
        soft_core: &'a SoftCoreParameters,
        lj: &'a LjParameters,
        lj_grid: &'a [f32],
    ) -> GmxResult<Self> {
        let bad = |what: String| Err(GmxError::InvalidInput(what));
        let form = match (ic.vdw.type_, ic.vdw.modifier) {
            (VdwType::Pme, Modifier::None | Modifier::PotentialShift) => LjForm::Ewald,
            (VdwType::Cut, Modifier::None | Modifier::PotentialShift) => LjForm::Cutoff,
            (VdwType::Cut, Modifier::ForceSwitch) => LjForm::ForceSwitch,
            (VdwType::Cut, Modifier::PotentialSwitch) => LjForm::PotentialSwitch,
            (t, m) => return bad(format!("no perturbed kernel for {t:?} with modifier {m:?}")),
        };
        if ic.coulomb.modifier == Modifier::PotentialSwitch {
            return bad("no perturbed kernel switches the Coulomb potential".to_owned());
        }
        if form == LjForm::Ewald && lj_grid.len() != lj.matrix().len() {
            return bad(format!(
                "{} grid parameters for a Lennard-Jones matrix of {}",
                lj_grid.len(),
                lj.matrix().len()
            ));
        }
        let sc = soft_core;
        let (used, core) = match sc.softcore_type {
            SoftcoreType::Beutler => {
                (sc.alpha_coulomb != 0.0 || sc.alpha_vdw != 0.0, SoftCore::Beutler)
            }
            SoftcoreType::Gapsys => (
                sc.gapsys_scale_linpoint_coul != 0.0 || sc.gapsys_scale_linpoint_vdw != 0.0,
                SoftCore::Gapsys,
            ),
        };
        let core = if used { core } else { SoftCore::None };
        Ok(Self { ic, soft_core, lj, lj_grid, form, core })
    }

    /// Whether a soft core acts, so that the energy is not linear in λ (`haveSoftCore`).
    #[must_use]
    pub fn has_soft_core(&self) -> bool {
        self.core != SoftCore::None
    }

    fn check(
        &self,
        list: &PerturbedList,
        atoms: &PerturbedAtoms<'_>,
        work: PerturbedWork,
        out: &PerturbedOutput,
    ) -> GmxResult<()> {
        let bad = |what: &str| Err(GmxError::InvalidInput(format!("perturbed kernel: {what}")));
        let n = atoms.x.len();
        if atoms.charge.iter().any(|q| q.len() != n) || atoms.atom_type.iter().any(|t| t.len() != n)
        {
            return bad("wrong number of charges or types");
        }
        let types = self.lj.num_types();
        if atoms.atom_type.iter().any(|t| t.iter().any(|&t| t as usize >= types)) {
            return bad("atom type out of range");
        }
        if work.forces && out.f.len() != n {
            return bad("wrong number of forces");
        }
        if out.coulomb.len() != out.vdw.len() {
            return bad("wrong number of energies");
        }
        for e in &list.i {
            if e.atom as usize >= n
                || e.shift as usize >= NUM_SHIFT_VECTORS
                || (work.energy && e.energy_pair as usize >= out.vdw.len())
                || e.j_start > e.j_end
                || e.j_end as usize > list.j.len()
            {
                return bad("an i-entry of the pair list is out of range");
            }
        }
        if list.j.iter().any(|j| j.atom as usize >= n) {
            return bad("a j-entry of the pair list is out of range");
        }
        Ok(())
    }

    /// Computes all pairs in the list at `lambda` and adds the results to `out`.
    ///
    /// dV/dλ is always computed. For energies at another λ than that of the run, ask for
    /// energies only.
    ///
    /// # Errors
    /// `InvalidInput` when the arrays do not fit together, an index is out of range, or,
    /// with a reaction field, an excluded pair is beyond the Coulomb cut-off; in the last
    /// case the results were added already.
    pub fn run(
        &self,
        list: &PerturbedList,
        atoms: &PerturbedAtoms<'_>,
        shift_vectors: &[RVec; NUM_SHIFT_VECTORS],
        lambda: NonbondedLambda,
        work: PerturbedWork,
        out: &mut PerturbedOutput,
    ) -> GmxResult<()> {
        self.check(list, atoms, work, out)?;
        let c = Constants::new(self, lambda, work.forces);
        let mut dvdl = [0.0_f32; 2];
        let mut excluded_beyond_cutoff = false;
        for e in &list.i {
            let ai = e.atom as usize;
            let shift = shift_vectors[e.shift as usize];
            let xi: RVec = std::array::from_fn(|d| shift[d] + atoms.x[ai][d]);
            let charge_i = atoms.charge.map(|q| c.facel * q[ai]);
            let row = atoms.atom_type.map(|t| self.lj.num_types() * t[ai] as usize);
            let mut pairs_in_range = false;
            let mut energy = [0.0_f32; 2];
            let mut fi = [0.0_f32; 3];
            for j in &list.j[e.j_start as usize..e.j_end as usize] {
                let aj = j.atom as usize;
                let xj = atoms.x[aj];
                let d: RVec = std::array::from_fn(|k| xi[k] - xj[k]);
                let r_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let within_cutoff = r_sq < c.cutoff_max_sq;
                // Excluded pairs beyond the cut-off count too: the Ewald grid acts on them.
                if !(within_cutoff || !j.interacts) {
                    continue;
                }
                pairs_in_range = true;
                let at: [usize; 2] =
                    std::array::from_fn(|s| 2 * (row[s] + atoms.atom_type[s][aj] as usize));
                let qq = std::array::from_fn(|s| charge_i[s] * atoms.charge[s][aj]);
                let pair = Pair::new(self, at, qq, r_sq, ai == aj);

                let mut f_scalar = 0.0;
                if within_cutoff && j.interacts {
                    f_scalar = c.interacting(&pair, &mut energy, &mut dvdl);
                }
                if !c.ewald && !j.interacts {
                    excluded_beyond_cutoff |= c.rc * c.rc <= pair.r_sq;
                    c.excluded_reaction_field(&pair, &mut f_scalar, &mut energy, &mut dvdl);
                }
                if c.ewald && (!j.interacts || pair.r < c.rc) {
                    c.ewald_correction(&pair, &mut f_scalar, &mut energy, &mut dvdl);
                }
                if self.form == LjForm::Ewald && (!j.interacts || pair.r < c.rvdw) {
                    c.lj_ewald_correction(&pair, &mut f_scalar, &mut energy, &mut dvdl);
                }
                if work.forces && f_scalar != 0.0 {
                    for k in 0..3 {
                        let t = f_scalar * d[k];
                        fi[k] += t;
                        out.f[aj][k] -= t;
                    }
                }
            }
            if pairs_in_range {
                if work.forces {
                    for k in 0..3 {
                        out.f[ai][k] += fi[k];
                    }
                    if work.shift_forces {
                        for k in 0..3 {
                            out.fshift[e.shift as usize][k] += fi[k];
                        }
                    }
                }
                if work.energy {
                    out.coulomb[e.energy_pair as usize] += energy[COULOMB];
                    out.vdw[e.energy_pair as usize] += energy[VDW];
                }
            }
        }
        if dvdl[COULOMB] != 0.0 {
            out.dvdl_coulomb += dvdl[COULOMB];
        }
        if dvdl[VDW] != 0.0 {
            out.dvdl_vdw += dvdl[VDW];
        }
        if excluded_beyond_cutoff {
            return Err(GmxError::InvalidInput(
                "One or more excluded and perturbed atom pairs are beyond the Coulomb cut-off, \
                 which is not allowed with reaction-field."
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

/// Places in the arrays of energies and of dV/dλ.
const COULOMB: usize = 0;
const VDW: usize = 1;

/// Derivative of the weights of states A and B.
const D_LAMBDA: [f32; 2] = [-1.0, 1.0];

/// A pair of atoms, with its parameters in both states.
struct Pair {
    c6: [f32; 2],
    c12: [f32; 2],
    qq: [f32; 2],
    c6_grid: [f32; 2],
    /// σ⁶ for the soft core.
    sigma6: [f32; 2],
    /// Strength of the soft core, Coulomb and Van der Waals: α, or the scaling of the
    /// linearisation point. Zero for a pair that repels in both states.
    alpha: [f32; 2],
    r_sq: f32,
    r: f32,
    r_inv: f32,
    /// The two atoms are the same.
    itself: bool,
}

impl Pair {
    #[inline]
    fn new(k: &PerturbedKernel<'_>, at: [usize; 2], qq: [f32; 2], r_sq: f32, itself: bool) -> Self {
        let sc = k.soft_core;
        let nbfp = k.lj.matrix();
        let c6 = at.map(|a| nbfp[a]);
        let c12 = at.map(|a| nbfp[a + 1]);
        let sigma6 = std::array::from_fn(|s| {
            let valid = c6[s] > 0.0 && c12[s] > 0.0;
            // The matrix has 12 C12 and 6 C6.
            let own = 0.5 * c12[s] / c6[s];
            match k.core {
                SoftCore::None => 0.0,
                SoftCore::Beutler if !valid => sc.sigma6_with_invalid_sigma,
                SoftCore::Beutler if own < sc.sigma6_minimum => sc.sigma6_minimum,
                SoftCore::Gapsys if !valid => sc.gapsys_sigma6_vdw,
                SoftCore::Beutler | SoftCore::Gapsys => own,
            }
        });
        let alpha = if c12[0] > 0.0 && c12[1] > 0.0 {
            [0.0; 2]
        } else {
            match k.core {
                SoftCore::None => [0.0; 2],
                SoftCore::Beutler => [sc.alpha_coulomb, sc.alpha_vdw],
                SoftCore::Gapsys => [sc.gapsys_scale_linpoint_coul, sc.gapsys_scale_linpoint_vdw],
            }
        };
        let c6_grid = if k.form == LjForm::Ewald { at.map(|a| k.lj_grid[a]) } else { [0.0; 2] };
        // Not max(): a NaN must stay one.
        let r_sq = if r_sq < MIN_DISTANCE_SQUARED { MIN_DISTANCE_SQUARED } else { r_sq };
        let r_inv = 1.0 / r_sq.sqrt();
        Self { c6, c12, qq, c6_grid, sigma6, alpha, r_sq, r: r_sq * r_inv, r_inv, itself }
    }
}

/// Distance of a pair in one state, after the soft core.
#[derive(Clone, Copy)]
struct Distance {
    r: f32,
    r_inv: f32,
    /// r^-6 with the Beutler soft core, otherwise 1.
    r_inv_p: f32,
}

impl Distance {
    /// From the soft-core r⁶ (`sixthRoot`).
    #[inline]
    fn soft(r6: f32) -> Self {
        let r_inv_p = 1.0 / r6;
        let r = 1.0 / r_inv_p.cbrt().sqrt();
        Self { r, r_inv: 1.0 / r, r_inv_p }
    }
}

/// Constants of the loop over pairs.
struct Constants<'a> {
    ic: &'a InteractionConstants,
    form: LjForm,
    core: SoftCore,
    /// Electrostatics is Ewald summation, not a reaction field.
    ewald: bool,
    forces: bool,
    /// Coulomb and Van der Waals have different soft-core distances.
    radii_differ: bool,
    facel: f32,
    rc: f32,
    rvdw: f32,
    cutoff_max_sq: f32,
    /// Weights of the states, for Coulomb and Van der Waals.
    factor: [[f32; 2]; 2],
    soft_factor: [[f32; 2]; 2],
    soft_dl: [[f32; 2]; 2],
    /// Third to fifth order of the switching function, and of its derivative.
    sw_v: [f32; 3],
    sw_f: [f32; 3],
    lj_coeff_sq: f32,
    lj_coeff_six_div_six: f32,
    lj_series_switch: f32,
}

const ONE_SIXTH: f32 = 1.0 / 6.0;
const ONE_TWELFTH: f32 = 1.0 / 12.0;

impl<'a> Constants<'a> {
    fn new(k: &PerturbedKernel<'a>, lambda: NonbondedLambda, forces: bool) -> Self {
        let (coulomb, vdw) = (&k.ic.coulomb, &k.ic.vdw);
        let sc = k.soft_core;
        let power = sc.lambda_power as f32;
        let factor = [lambda.coulomb, lambda.vdw].map(|l| [1.0 - l, l]);
        let squared = sc.lambda_power == 2;
        let soft_factor =
            factor.map(|f| f.map(|f| if squared { (1.0 - f) * (1.0 - f) } else { 1.0 - f }));
        let soft_dl = factor.map(|f| {
            std::array::from_fn(|s| {
                D_LAMBDA[s] * power / 6.0 * if squared { 1.0 - f[s] } else { 1.0 }
            })
        });
        let (mut sw_v, mut sw_f) = ([0.0; 3], [0.0; 3]);
        if k.form == LjForm::PotentialSwitch {
            let d = vdw.cutoff - vdw.switch_distance;
            let (d3, d4, d5) = (d * d * d, d * d * d * d, d * d * d * d * d);
            sw_v = [-10.0 / d3, 15.0 / d4, -6.0 / d5];
            sw_f = [-30.0 / d3, 60.0 / d4, -30.0 / d5];
        }
        let lj_coeff_sq = vdw.ewald_coeff * vdw.ewald_coeff;
        let no_alpha = sc.alpha_coulomb == 0.0 && sc.alpha_vdw == 0.0;
        let same = lambda.coulomb == lambda.vdw && sc.alpha_coulomb == sc.alpha_vdw;
        // Not max(): as std::max.
        let longest = if coulomb.cutoff < vdw.cutoff { vdw.cutoff } else { coulomb.cutoff };
        Self {
            ic: k.ic,
            form: k.form,
            core: k.core,
            ewald: coulomb.type_ == CoulombType::Ewald,
            forces,
            radii_differ: !no_alpha && !same,
            facel: coulomb.epsfac,
            rc: coulomb.cutoff,
            rvdw: vdw.cutoff,
            cutoff_max_sq: longest * longest,
            factor,
            soft_factor,
            soft_dl,
            sw_v,
            sw_f,
            lj_coeff_sq,
            lj_coeff_six_div_six: lj_coeff_sq * lj_coeff_sq * lj_coeff_sq / 6.0,
            lj_series_switch: (8.0 * f32::EPSILON).powf(ONE_SIXTH),
        }
    }

    /// A pair that is not excluded, within the longest cut-off: scalar force divided by
    /// the distance.
    #[inline]
    fn interacting(&self, p: &Pair, energy: &mut [f32; 2], dvdl: &mut [f32; 2]) -> f32 {
        let mut f = [[0.0_f32; 2]; 2];
        let mut v = [[0.0_f32; 2]; 2];
        // r⁶ and r⁴ with the Beutler soft core.
        let (rp, rpm2) = if self.core == SoftCore::Beutler {
            (p.r_sq * p.r_sq * p.r_sq, p.r_sq * p.r_sq)
        } else {
            (1.0, p.r_inv * p.r_inv)
        };
        for s in 0..2 {
            let has_lj = p.c6[s] != 0.0 || p.c12[s] != 0.0;
            if !(p.qq[s] != 0.0 || has_lj) {
                continue;
            }
            let (mut dc, mut dv) = (
                Distance { r: p.r, r_inv: p.r_inv, r_inv_p: 1.0 },
                Distance { r: p.r, r_inv: p.r_inv, r_inv_p: 1.0 },
            );
            if self.core == SoftCore::Beutler {
                let soft = |what: usize| {
                    Distance::soft(p.alpha[what] * self.soft_factor[what][s] * p.sigma6[s] + rp)
                };
                dc = soft(COULOMB);
                dv = if self.radii_differ { soft(VDW) } else { dc };
            }
            // With Ewald the soft core does not change which pairs are inside the cut-off.
            let r_cut = if self.ewald { p.r } else { dc.r };
            if r_cut < self.rc && p.qq[s] != 0.0 {
                (f[s][COULOMB], v[s][COULOMB]) = self.coulomb(p, s, dc, &mut dvdl[COULOMB]);
            }
            let r_cut = if self.form == LjForm::Ewald { p.r } else { dv.r };
            if r_cut < self.rvdw && has_lj {
                (f[s][VDW], v[s][VDW]) = self.lennard_jones(p, s, dv, &mut dvdl[VDW]);
            }
            // dV/dr times r, times r^-6; below times r⁴ and times the distance vector.
            f[s][COULOMB] *= dc.r_inv_p;
            f[s][VDW] *= dv.r_inv_p;
        }
        let mut f_scalar = 0.0;
        for s in 0..2 {
            for what in [COULOMB, VDW] {
                let factor = self.factor[what][s];
                energy[what] += factor * v[s][what];
                if self.forces {
                    f_scalar += factor * f[s][what] * rpm2;
                }
                dvdl[what] = if self.core == SoftCore::Beutler {
                    dvdl[what]
                        + v[s][what] * D_LAMBDA[s]
                        + factor * p.alpha[what] * self.soft_dl[what][s] * f[s][what] * p.sigma6[s]
                } else {
                    dvdl[what] + v[s][what] * D_LAMBDA[s]
                };
            }
        }
        f_scalar
    }

    /// Electrostatics in state `s`: force times distance, and energy.
    #[inline]
    fn coulomb(&self, p: &Pair, s: usize, d: Distance, dvdl: &mut f32) -> (f32, f32) {
        let c = &self.ic.coulomb;
        let qq = p.qq[s];
        let (k_rf, c_rf) = (c.rf_coefficient, c.rf_shift);
        let (mut f, mut v);
        if self.ewald {
            v = qq * (d.r_inv - c.ewald_shift);
            f = qq * d.r_inv;
        } else {
            v = qq * (d.r_inv + k_rf * d.r * d.r - c_rf);
            f = qq * (d.r_inv - 2.0 * k_rf * d.r * d.r);
        }
        let (lambda, alpha) = (self.factor[COULOMB][s], p.alpha[COULOMB]);
        if self.core != SoftCore::Gapsys || !(lambda < 1.0 && 0.0 < alpha && self.facel != 0.0) {
            return (f, v);
        }
        // Closer than rq the force is linear (`ewaldQuadraticPotential`,
        // `reactionFieldQuadraticPotential`).
        let r = d.r;
        let mut rq = (1.0 - lambda).cbrt().sqrt() * (1.0 + (qq / self.facel).abs()) * alpha;
        let moved = self.rc < rq;
        if moved {
            rq = self.rc;
        }
        if r < rq {
            // `quadraticApproximationCoulomb`
            let rq_inv = 1.0 / rq;
            let constant = qq * rq_inv;
            let linear = constant * r * rq_inv;
            let quadratic = linear * r * rq_inv;
            f = -2.0 * quadratic + 3.0 * linear;
            v = quadratic - 3.0 * (linear - constant);
            let inverse = 1.0 / (1.0 - lambda);
            let dl = D_LAMBDA[s] * 0.5 * (lambda * inverse) * (quadratic - 2.0 * linear + constant);
            if self.ewald {
                v -= qq * c.ewald_shift;
            } else {
                f -= qq * 2.0 * k_rf * r * r;
                v += qq * (k_rf * r * r - c_rf);
            }
            if !moved {
                *dvdl += dl;
            }
        }
        (f, v)
    }

    /// Lennard-Jones in state `s`: force times distance, and energy.
    #[inline]
    fn lennard_jones(&self, p: &Pair, s: usize, d: Distance, dvdl: &mut f32) -> (f32, f32) {
        let vdw = &self.ic.vdw;
        let (disp, rep) = (&vdw.dispersion_shift, &vdw.repulsion_shift);
        let (c6, c12) = (p.c6[s], p.c12[s]);
        let mut r_inv6 = if self.core == SoftCore::Beutler {
            d.r_inv_p
        } else {
            let r2 = d.r_inv * d.r_inv;
            r2 * r2 * r2
        };
        if MAX_R_INV_SIX < r_inv6 {
            r_inv6 = MAX_R_INV_SIX;
        }
        let (mut f, mut v);
        if self.form == LjForm::ForceSwitch {
            // `computeForceSwitchVariables`
            let rsw = d.r - vdw.switch_distance;
            let rsw = if rsw < 0.0 { 0.0 } else { rsw };
            let rsw2 = rsw * rsw;
            let rsw2_r = rsw2 * d.r;
            let (third, fourth) = (-1.0_f32 / 3.0, -1.0_f32 / 4.0);
            let force = |f: f32, c2: f32, c3: f32| f + (c3 * rsw + c2) * rsw2_r;
            let potential = |c3: f32, c4: f32| (c4 * rsw + c3) * (rsw2 * rsw);
            v = -c6
                * (ONE_SIXTH * (r_inv6 + disp.cpot) + potential(disp.c2 * third, disp.c3 * fourth));
            v += c12
                * (ONE_TWELFTH * (r_inv6 * r_inv6 + rep.cpot)
                    + potential(rep.c2 * third, rep.c3 * fourth));
            f = -c6 * force(r_inv6, disp.c2, disp.c3);
            f += c12 * force(r_inv6 * r_inv6, rep.c2, rep.c3);
        } else {
            let v6 = c6 * r_inv6;
            let v12 = c12 * r_inv6 * r_inv6;
            v = (v12 + c12 * rep.cpot) * ONE_TWELFTH - (v6 + c6 * disp.cpot) * ONE_SIXTH;
            f = v12 - v6;
        }
        if self.core == SoftCore::Gapsys {
            self.linear_lj_force(p, s, &mut f, &mut v, dvdl);
        }
        if self.form == LjForm::Ewald {
            // The grid potential at the cut-off.
            v += p.c6_grid[s] * vdw.ewald_shift * ONE_SIXTH;
        }
        if self.form == LjForm::PotentialSwitch {
            let t = d.r - vdw.switch_distance;
            let t = if 0.0 < t { t } else { 0.0 };
            let t2 = t * t;
            let [v3, v4, v5] = self.sw_v;
            let [f2, f3, f4] = self.sw_f;
            let sw = 1.0 + t2 * t * (v3 + t * (v4 + t * v5));
            let dsw = t2 * (f2 + t * (f3 + t * f4));
            f = f * sw - d.r * v * dsw;
            v *= sw;
        }
        (f, v)
    }

    /// The Gapsys soft core: a linear force close to the atom
    /// (`lennardJonesQuadraticPotential`).
    #[inline]
    fn linear_lj_force(&self, p: &Pair, s: usize, f: &mut f32, v: &mut f32, dvdl: &mut f32) {
        let (lambda, alpha) = (self.factor[VDW][s], p.alpha[VDW]);
        if !(lambda < 1.0 && 0.0 < alpha) {
            return;
        }
        let (r, r_sq) = (p.r, p.r_sq);
        let left = 1.0 - lambda;
        let rq = (26.0_f32 / 7.0 * p.sigma6[s] * left).cbrt().sqrt() * alpha;
        // Written so that a NaN does not pass.
        if r < rq {
            let (c6, c12) = (ONE_SIXTH * p.c6[s], ONE_TWELFTH * p.c12[s]);
            let inv = 1.0 / rq;
            let inv6 = inv * inv * inv;
            let inv6 = inv6 * inv6;
            let inv7 = inv6 * inv;
            let inv8 = inv7 * inv;
            let t14 = c12 * inv7 * inv7 * r_sq;
            let t13 = c12 * inv7 * inv6 * r;
            let t12 = c12 * inv6 * inv6;
            let t8 = inv8 * c6 * r_sq;
            let t7 = inv7 * c6 * r;
            let t6 = inv6 * c6;
            let quadratic = 156.0 * t14 - 42.0 * t8;
            let linear = 168.0 * t13 - 48.0 * t7;
            let constant = 91.0 * t12 - 28.0 * t6;
            let vdw = &self.ic.vdw;
            *f = -quadratic + linear;
            *v = 0.5 * quadratic - linear
                + constant
                + ((c12 * vdw.repulsion_shift.cpot) - (c6 * vdw.dispersion_shift.cpot));
            *dvdl += D_LAMBDA[s]
                * 28.0
                * (lambda * (1.0 / left))
                * ((6.5 * t14 - t8) - (13.0 * t13 - 2.0 * t7) + (6.5 * t12 - t6));
        }
    }

    /// The reaction field acts on excluded pairs too, without a soft core.
    #[inline]
    fn excluded_reaction_field(
        &self,
        p: &Pair,
        f_scalar: &mut f32,
        energy: &mut [f32; 2],
        dvdl: &mut [f32; 2],
    ) {
        let c = &self.ic.coulomb;
        let f = -2.0 * c.rf_coefficient;
        let v = (c.rf_coefficient * p.r_sq - c.rf_shift) * p.weight();
        for s in 0..2 {
            let factor = self.factor[COULOMB][s];
            energy[COULOMB] += factor * p.qq[s] * v;
            *f_scalar += factor * p.qq[s] * f;
            dvdl[COULOMB] += D_LAMBDA[s] * p.qq[s] * v;
        }
    }

    /// Takes away what the Ewald grid adds inside the cut-off.
    #[inline]
    fn ewald_correction(
        &self,
        p: &Pair,
        f_scalar: &mut f32,
        energy: &mut [f32; 2],
        dvdl: &mut [f32; 2],
    ) {
        let beta = self.ic.coulomb.ewald_coeff;
        let br_sq = p.r_sq * beta * beta;
        let v = beta * pme_potential_correction(br_sq) * p.weight();
        let f = if self.forces {
            -br_sq * beta * pme_force_correction(br_sq) * p.r_inv * p.r_inv
        } else {
            0.0
        };
        for s in 0..2 {
            let factor = self.factor[COULOMB][s];
            energy[COULOMB] -= factor * p.qq[s] * v;
            *f_scalar -= factor * p.qq[s] * f;
            dvdl[COULOMB] -= D_LAMBDA[s] * p.qq[s] * v;
        }
    }

    /// The same for the dispersion grid (`pmeLJCorrectionVF`).
    #[inline]
    fn lj_ewald_correction(
        &self,
        p: &Pair,
        f_scalar: &mut f32,
        energy: &mut [f32; 2],
        dvdl: &mut [f32; 2],
    ) {
        let r_inv_sq = p.r_inv * p.r_inv;
        let r_inv_six = r_inv_sq * r_inv_sq * r_inv_sq;
        let c = self.lj_coeff_six_div_six;
        let x = self.lj_coeff_sq * p.r_sq;
        let exp = (-x).exp();
        // Close to zero the full expression is lost in rounding; a series replaces it.
        let term = if x < self.lj_series_switch {
            c * (1.0 + x * (-0.75 + 0.3 * x))
        } else {
            r_inv_six * (1.0 - exp * (1.0 + x + 0.5 * x * x))
        };
        let f = if self.forces { (term - exp * c) * r_inv_sq } else { 0.0 };
        let v = if p.itself { 0.5 * c } else { term } * ONE_SIXTH;
        for s in 0..2 {
            let factor = self.factor[VDW][s];
            energy[VDW] += factor * p.c6_grid[s] * v;
            *f_scalar += factor * p.c6_grid[s] * f;
            dvdl[VDW] += D_LAMBDA[s] * p.c6_grid[s] * v;
        }
    }
}

impl Pair {
    /// One half for an atom with itself, whose interaction would be counted twice.
    #[inline]
    fn weight(&self) -> f32 {
        if self.itself { 0.5 } else { 1.0 }
    }
}

/// Force of the Coulomb grid at z² = (β r)², up to factors (`pmeForceCorrection` for one
/// float; the C++ rounds after each operation).
#[inline]
#[allow(clippy::excessive_precision)]
fn pme_force_correction(z2: f32) -> f32 {
    const FN6: f32 = -1.7357322914161492954e-8;
    const FN5: f32 = 1.4703624142580877519e-6;
    const FN4: f32 = -0.000053401640219807709149;
    const FN3: f32 = 0.0010054721316683106153;
    const FN2: f32 = -0.019278317264888380590;
    const FN1: f32 = 0.069670166153766424023;
    const FN0: f32 = -0.75225204789749321333;
    const FD4: f32 = 0.0011193462567257629232;
    const FD3: f32 = 0.014866955030185295499;
    const FD2: f32 = 0.11583842382862377919;
    const FD1: f32 = 0.50736591960530292870;
    const FD0: f32 = 1.0;
    let z4 = z2 * z2;
    let fd0 = FD4 * z4 + FD2;
    let fd1 = FD3 * z4 + FD1;
    let fd0 = fd0 * z4 + FD0;
    let fd0 = fd1 * z2 + fd0;
    let fn0 = FN6 * z4 + FN4;
    let fn1 = FN5 * z4 + FN3;
    let fn0 = fn0 * z4 + FN2;
    let fn1 = fn1 * z4 + FN1;
    let fn0 = fn0 * z4 + FN0;
    let fn0 = fn1 * z2 + fn0;
    fn0 / fd0
}

/// Potential of the Coulomb grid at z² = (β r)², divided by β (`pmePotentialCorrection` for one
/// float; the C++ rounds after each operation).
#[inline]
#[allow(clippy::excessive_precision)]
fn pme_potential_correction(z2: f32) -> f32 {
    const VN6: f32 = 1.9296833005951166339e-8;
    const VN5: f32 = -1.4213390571557850962e-6;
    const VN4: f32 = 0.000041603292906656984871;
    const VN3: f32 = -0.00013134036773265025626;
    const VN2: f32 = 0.038657983986041781264;
    const VN1: f32 = 0.11285044772717598220;
    const VN0: f32 = 1.1283802385263030286;
    const VD3: f32 = 0.0066752224023576045451;
    const VD2: f32 = 0.078647795836373922256;
    const VD1: f32 = 0.43336185284710920150;
    const VD0: f32 = 1.0;
    let z4 = z2 * z2;
    let vd1 = VD3 * z4 + VD1;
    let vd0 = VD2 * z4 + VD0;
    let vd0 = vd1 * z2 + vd0;
    let vn0 = VN6 * z4 + VN4;
    let vn1 = VN5 * z4 + VN3;
    let vn0 = vn0 * z4 + VN2;
    let vn1 = vn1 * z4 + VN1;
    let vn0 = vn0 * z4 + VN0;
    let vn0 = vn1 * z2 + vn0;
    vn0 / vd0
}
