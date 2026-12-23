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
// Ported from: src/gromacs/nbnxm/kernels_reference/kernel_ref_outer.h @ ee69e670
// Ported from: src/gromacs/nbnxm/kernels_reference/kernel_ref_inner.h @ ee69e670
// Ported from: src/gromacs/nbnxm/kernels_reference/kernel_ref_1x1.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/kernels_reference/kernel_ref_4x4.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/kerneldispatch.cpp @ ee69e670
// Ported from: src/gromacs/nbnxm/atomdata.cpp @ ee69e670

//! The plain reference kernel of the non-bonded interactions.
//!
//! One generic kernel stands for all variants the C++ makes with the preprocessor: cluster
//! sizes 1x1 (a plain list of atom pairs) and 4x4, reaction-field or tabulated Ewald
//! electrostatics, five forms of Lennard-Jones, and no energies, one energy or energies
//! per pair of energy groups. Operand order and intermediate precision are those of the
//! C++ mixed-precision build.
//!
//! The analytical Ewald variants exist upstream only as SIMD kernels. Kernels without
//! electrostatics exist only in builds with an external FMM library. Neither is here.

use gmx_core::pbc::{CENTRAL_SHIFT_INDEX, NUM_SHIFT_VECTORS};
use gmx_core::{GmxError, GmxResult, RVec};

use crate::constants::{
    CoulombType, InteractionConstants, LjPmeCombination, Modifier, VdwConstants, VdwType,
};
use crate::tables::{EwaldCorrectionTable, EwaldTables};

/// Exclusion bits of a cluster pair of which all atom pairs interact
/// (`NBNXM_INTERACTION_MASK_ALL`).
pub const INTERACTION_MASK_ALL: u32 = 0xffff_ffff;

/// Smaller squared distances are replaced by this one, so that r^-12 does not overflow
/// (`c_nbnxmMinDistanceSquared`, nm²).
pub const MIN_DISTANCE_SQUARED: f32 = 3.82e-07;

/// A j-cluster in a pair list (`nbnxm_cj_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JEntry {
    /// The cluster.
    pub cluster: u32,
    /// Bit `i * cluster_size + j` is set when atoms `i` and `j` of the two clusters
    /// interact, and clear when they are excluded.
    pub interacts: u32,
}

/// An i-cluster in a pair list, with the range of its j-clusters (`nbnxm_ci_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IEntry {
    /// The cluster.
    pub cluster: u32,
    /// Index of the periodic shift added to the positions of the i-cluster.
    pub shift: u32,
    /// Some atom of the cluster has Lennard-Jones interactions.
    pub do_lj: bool,
    /// Only the first half of the atoms has them.
    pub half_lj: bool,
    /// Some atom of the cluster has a charge.
    pub do_coulomb: bool,
    /// First j-cluster in [`PairList::j`].
    pub j_start: u32,
    /// One past the last j-cluster.
    pub j_end: u32,
}

/// A cluster pair list (`NbnxmPairlistCpu`).
///
/// A pair of clusters appears once per periodic image. The pair of a cluster with itself,
/// in the central shift, must be the first j-cluster of its i-entry: the self-energy of
/// reaction-field and Ewald electrostatics is added there.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PairList {
    /// Atoms per cluster, 1 or 4.
    pub cluster_size: usize,
    /// The i-clusters.
    pub i: Vec<IEntry>,
    /// The j-clusters.
    pub j: Vec<JEntry>,
}

/// Lennard-Jones parameters of the atom types, as the kernel reads them.
#[derive(Debug, Clone, PartialEq)]
pub struct LjParameters {
    num_types: usize,
    /// `6 C6`, `12 C12` for every pair of types.
    nbfp: Vec<f32>,
    /// Two parameters per type for the grid part of Lennard-Jones PME; empty without it.
    comb: Vec<f32>,
    pme_rule: Option<LjPmeCombination>,
}

impl LjParameters {
    /// Takes the matrix of [`crate::constants::nonbonded_parameters`] and derives the
    /// parameters per type for the combination rule of the Lennard-Jones PME grid
    /// (`set_lj_parameter_data`).
    ///
    /// # Errors
    /// `InvalidInput` when the size of `nbfp` is not two times a square.
    pub fn new(nbfp: Vec<f32>, pme_rule: Option<LjPmeCombination>) -> GmxResult<Self> {
        let num_types = (nbfp.len() / 2).isqrt();
        if 2 * num_types * num_types != nbfp.len() {
            return Err(GmxError::InvalidInput(format!(
                "{} Lennard-Jones parameters are not two for every pair of types",
                nbfp.len()
            )));
        }
        let sixth_root = |x: f32| x.cbrt().sqrt();
        let diagonal = || nbfp.chunks_exact(2).step_by(num_types + 1).map(|p| (p[0], p[1]));
        let comb = match pme_rule {
            None => Vec::new(),
            Some(LjPmeCombination::Geometric) => {
                diagonal().flat_map(|(c6, c12)| [c6.sqrt(), c12.sqrt()]).collect()
            }
            Some(LjPmeCombination::LorentzBerthelot) => diagonal()
                .flat_map(|(c6, c12)| {
                    if c6 > 0.0 && c12 > 0.0 {
                        // Half of 2^(1/6) sigma and the root of 12 epsilon.
                        [0.5 * sixth_root(c12 / c6), (c6 * c6 / c12).sqrt()]
                    } else {
                        [0.0, 0.0]
                    }
                })
                .collect(),
        };
        Ok(Self { num_types, nbfp, comb, pme_rule })
    }

    /// Number of atom types.
    #[must_use]
    pub fn num_types(&self) -> usize {
        self.num_types
    }

    /// `6 C6`, `12 C12` for every pair of types.
    #[must_use]
    pub fn matrix(&self) -> &[f32] {
        &self.nbfp
    }

    /// The two parameters per type for the grid part of Lennard-Jones PME.
    #[must_use]
    pub fn combination_parameters(&self) -> &[f32] {
        &self.comb
    }

    /// The combination rule of the grid part of Lennard-Jones PME.
    #[must_use]
    pub fn pme_rule(&self) -> Option<LjPmeCombination> {
        self.pme_rule
    }
}

/// The atoms in the order of the pair list: atom `i` of cluster `c` is `c * size + i`.
#[derive(Debug, Clone, Copy)]
pub struct KernelAtoms<'a> {
    /// Positions (nm), all in the central box.
    pub x: &'a [RVec],
    /// Charges (e).
    pub charge: &'a [f32],
    /// Atom types.
    pub atom_type: &'a [u32],
    /// Energy groups; read only when there is more than one.
    pub energy_group: &'a [u16],
}

/// What a kernel call adds its results to.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelOutput {
    /// Forces (kJ mol⁻¹ nm⁻¹).
    pub f: Vec<RVec>,
    /// Forces on the shifted i-atoms, per shift vector.
    pub fshift: [RVec; NUM_SHIFT_VECTORS],
    /// Number of energy groups.
    pub num_energy_groups: usize,
    /// Coulomb energies (kJ mol⁻¹); the group of the i-atom is the row. Pairs of
    /// different groups are found in either of their two places.
    pub coulomb: Vec<f32>,
    /// Lennard-Jones energies, likewise.
    pub vdw: Vec<f32>,
}

impl KernelOutput {
    /// Zeroed output for `num_atoms` atoms in clusters.
    #[must_use]
    pub fn new(num_atoms: usize, num_energy_groups: usize) -> Self {
        let pairs = num_energy_groups * num_energy_groups;
        Self {
            f: vec![[0.0; 3]; num_atoms],
            fshift: [[0.0; 3]; NUM_SHIFT_VECTORS],
            num_energy_groups,
            coulomb: vec![0.0; pairs],
            vdw: vec![0.0; pairs],
        }
    }
}

/// Electrostatics of a kernel (`CoulombKernelType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoulombKernel {
    /// Reaction field; also a plain cut-off, with other constants.
    ReactionField,
    /// Ewald with a correction table and one cut-off.
    Table,
    /// Ewald with a correction table and a shorter Lennard-Jones cut-off.
    TableTwin,
}

/// Lennard-Jones form of a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VdwKernel {
    /// Cut-off with a shift of the potential, which may be zero.
    Cut,
    /// Force switch.
    ForceSwitch,
    /// Potential switch.
    PotentialSwitch,
    /// Lennard-Jones PME with a geometric grid.
    EwaldGeometric,
    /// Lennard-Jones PME with a Lorentz-Berthelot grid.
    EwaldLorentzBerthelot,
}

const RF: u8 = 0;
const TAB: u8 = 1;
const TAB_TWIN: u8 = 2;

const CUT: u8 = 0;
const FORCE_SWITCH: u8 = 1;
const POT_SWITCH: u8 = 2;
const EWALD_GEOM: u8 = 3;
const EWALD_LB: u8 = 4;

const NO_ENERGY: u8 = 0;
const ENERGY: u8 = 1;
const ENERGY_GROUPS: u8 = 2;

/// A kernel with its constants, tables and parameters.
#[derive(Debug, Clone, Copy)]
pub struct ReferenceKernel<'a> {
    ic: &'a InteractionConstants,
    table: Option<&'a EwaldCorrectionTable>,
    lj: &'a LjParameters,
    coulomb: CoulombKernel,
    vdw: VdwKernel,
}

impl<'a> ReferenceKernel<'a> {
    /// Selects the kernel for the interaction constants (`getCoulombKernelType`,
    /// `getVdwKernelType`).
    ///
    /// # Errors
    /// * `InvalidInput` for a Lennard-Jones cut-off that differs from the Coulomb one,
    ///   except a shorter one with Ewald electrostatics: the kernels have no check for it.
    /// * `InvalidInput` when the Ewald table is missing or too short, or when parameters
    ///   per type are missing for Lennard-Jones PME.
    pub fn new(
        ic: &'a InteractionConstants,
        tables: &'a EwaldTables,
        lj: &'a LjParameters,
    ) -> GmxResult<Self> {
        let bad = |what: String| Err(GmxError::InvalidInput(what));
        let (rc, rvdw) = (ic.coulomb.cutoff, ic.vdw.cutoff);
        let coulomb = match ic.coulomb.type_ {
            CoulombType::Cut | CoulombType::ReactionField => CoulombKernel::ReactionField,
            CoulombType::Ewald if rc == rvdw => CoulombKernel::Table,
            CoulombType::Ewald => CoulombKernel::TableTwin,
        };
        let cutoffs_ok = match coulomb {
            CoulombKernel::TableTwin => rvdw < rc,
            _ => rvdw == rc,
        };
        if !cutoffs_ok || rc.is_nan() || rc <= 0.0 {
            return bad(format!(
                "no kernel for Coulomb cut-off {rc} and Lennard-Jones cut-off {rvdw}"
            ));
        }
        let vdw = match (ic.vdw.type_, ic.vdw.modifier, lj.pme_rule) {
            (VdwType::Pme, _, Some(LjPmeCombination::Geometric)) => VdwKernel::EwaldGeometric,
            (VdwType::Pme, _, Some(LjPmeCombination::LorentzBerthelot)) => {
                VdwKernel::EwaldLorentzBerthelot
            }
            (VdwType::Pme, _, None) => {
                return bad("Lennard-Jones PME needs combination parameters per type".to_owned());
            }
            (VdwType::Cut, Modifier::None | Modifier::PotentialShift, _) => VdwKernel::Cut,
            (VdwType::Cut, Modifier::ForceSwitch, _) => VdwKernel::ForceSwitch,
            (VdwType::Cut, Modifier::PotentialSwitch, _) => VdwKernel::PotentialSwitch,
            (VdwType::Cut, m @ Modifier::ExactCutoff, _) => {
                return bad(format!("unsupported Lennard-Jones modifier {m:?}"));
            }
        };
        let table = if coulomb == CoulombKernel::ReactionField {
            None
        } else {
            let Some(t) = &tables.coulomb else {
                return bad("Ewald electrostatics needs a correction table".to_owned());
            };
            // Up to rounding, no distance inside the cut-off is above rc.
            let last = (f64::from(rc) * f64::from(t.scale) * (1.0 + 1e-6)) as usize;
            if t.scale.is_nan() || t.scale <= 0.0 || t.fdv0.len() / 4 <= last {
                return bad(format!(
                    "a table of {} points does not reach the cut-off",
                    t.fdv0.len() / 4
                ));
            }
            Some(t)
        };
        Ok(Self { ic, table, lj, coulomb, vdw })
    }

    /// The electrostatics chosen.
    #[must_use]
    pub fn coulomb_kernel(&self) -> CoulombKernel {
        self.coulomb
    }

    /// The Lennard-Jones form chosen.
    #[must_use]
    pub fn vdw_kernel(&self) -> VdwKernel {
        self.vdw
    }

    fn check(
        &self,
        list: &PairList,
        atoms: &KernelAtoms<'_>,
        energy: bool,
        out: &KernelOutput,
    ) -> GmxResult<()> {
        let bad = |what: &str| Err(GmxError::InvalidInput(format!("non-bonded kernel: {what}")));
        let n = atoms.x.len();
        let size = list.cluster_size;
        if size != 1 && size != 4 {
            return bad("the cluster size must be 1 or 4");
        }
        if !n.is_multiple_of(size) || atoms.charge.len() != n || atoms.atom_type.len() != n {
            return bad("wrong number of atoms, charges or types");
        }
        if out.f.len() != n {
            return bad("wrong number of forces");
        }
        if atoms.atom_type.iter().any(|&t| t as usize >= self.lj.num_types) {
            return bad("atom type out of range");
        }
        let groups = out.num_energy_groups;
        if energy {
            if groups == 0
                || out.coulomb.len() != groups * groups
                || out.vdw.len() != groups * groups
            {
                return bad("wrong number of energies");
            }
            if groups > 1
                && (atoms.energy_group.len() != n
                    || atoms.energy_group.iter().any(|&g| usize::from(g) >= groups))
            {
                return bad("missing energy group, or one out of range");
            }
        }
        let clusters = n / size;
        for e in &list.i {
            if e.cluster as usize >= clusters
                || e.shift as usize >= NUM_SHIFT_VECTORS
                || e.j_start > e.j_end
                || e.j_end as usize > list.j.len()
            {
                return bad("an i-entry of the pair list is out of range");
            }
        }
        if list.j.iter().any(|j| j.cluster as usize >= clusters) {
            return bad("a j-entry of the pair list is out of range");
        }
        Ok(())
    }

    /// Adds the forces and shift forces of all pairs in the list, and with `energy` the
    /// energies, to `out`.
    ///
    /// Excluded pairs still feel the reaction field or the Ewald correction. Only pairs in
    /// the list do, so it must hold the excluded pairs inside the cut-off too.
    ///
    /// # Errors
    /// `InvalidInput` when the arrays do not fit together or an index is out of range.
    pub fn run(
        &self,
        list: &PairList,
        atoms: &KernelAtoms<'_>,
        shift_vectors: &[RVec; NUM_SHIFT_VECTORS],
        energy: bool,
        out: &mut KernelOutput,
    ) -> GmxResult<()> {
        self.check(list, atoms, energy, out)?;
        let mode = match (energy, out.num_energy_groups) {
            (false, _) => NO_ENERGY,
            (true, 1) => ENERGY,
            (true, _) => ENERGY_GROUPS,
        };
        let a = Call { kernel: self, list, atoms, shift_vectors };
        macro_rules! dispatch {
            ($n:literal, $c:ident, $v:ident) => {
                match mode {
                    NO_ENERGY => a.outer::<$n, $c, $v, NO_ENERGY>(out),
                    ENERGY => a.outer::<$n, $c, $v, ENERGY>(out),
                    _ => a.outer::<$n, $c, $v, ENERGY_GROUPS>(out),
                }
            };
            ($n:literal, $c:ident) => {
                match self.vdw {
                    VdwKernel::Cut => dispatch!($n, $c, CUT),
                    VdwKernel::ForceSwitch => dispatch!($n, $c, FORCE_SWITCH),
                    VdwKernel::PotentialSwitch => dispatch!($n, $c, POT_SWITCH),
                    VdwKernel::EwaldGeometric => dispatch!($n, $c, EWALD_GEOM),
                    VdwKernel::EwaldLorentzBerthelot => dispatch!($n, $c, EWALD_LB),
                }
            };
            ($n:literal) => {
                match self.coulomb {
                    CoulombKernel::ReactionField => dispatch!($n, RF),
                    CoulombKernel::Table => dispatch!($n, TAB),
                    CoulombKernel::TableTwin => dispatch!($n, TAB_TWIN),
                }
            };
        }
        if list.cluster_size == 1 {
            dispatch!(1);
        } else {
            dispatch!(4);
        }
        Ok(())
    }
}

/// Constants of the inner loop.
struct Constants<'a> {
    rcut2: f32,
    rvdw2: f32,
    facel: f32,
    /// Self-energy per unit of charge squared.
    self_coulomb: f32,
    k_rf: f32,
    k_rf2: f32,
    c_rf: f32,
    ewald_shift: f32,
    fdv0: &'a [f32],
    scale: f32,
    halfsp: f32,
    vdw: &'a VdwConstants,
    sw_f2: f32,
    sw_f3: f32,
    sw_f4: f32,
    lje_coeff2: f32,
    lje_coeff6_6: f32,
}

impl<'a> Constants<'a> {
    fn new(k: &ReferenceKernel<'a>) -> Self {
        let (c, vdw) = (&k.ic.coulomb, &k.ic.vdw);
        let (fdv0, scale) = k.table.map_or((&[][..], 1.0), |t| (&t.fdv0[..], t.scale));
        let lje_coeff2 = vdw.ewald_coeff * vdw.ewald_coeff;
        Self {
            rcut2: c.cutoff * c.cutoff,
            rvdw2: vdw.cutoff * vdw.cutoff,
            facel: c.epsfac,
            self_coulomb: 0.5 * fdv0.get(2).copied().unwrap_or(c.rf_shift),
            k_rf: c.rf_coefficient,
            k_rf2: 2.0 * c.rf_coefficient,
            c_rf: c.rf_shift,
            ewald_shift: c.ewald_shift,
            fdv0,
            scale,
            halfsp: (0.5 / f64::from(scale)) as f32,
            vdw,
            sw_f2: 3.0 * vdw.switch.c3,
            sw_f3: 4.0 * vdw.switch.c4,
            sw_f4: 5.0 * vdw.switch.c5,
            lje_coeff2,
            lje_coeff6_6: (f64::from(lje_coeff2 * lje_coeff2 * lje_coeff2) / 6.0) as f32,
        }
    }
}

/// Lennard-Jones interaction of one pair.
struct LjPair {
    c6: f32,
    c12: f32,
    /// Combination parameters of the two types.
    comb: [f32; 4],
    /// 1 for a pair that interacts and 0 for an excluded one.
    interact: f32,
    skipmask: f32,
    rsq: f32,
    rinv: f32,
    rinvsq: f32,
}

impl Constants<'_> {
    /// Force times distance and energy.
    #[inline(always)]
    fn lennard_jones<const COUL: u8, const VDW: u8, const EN: u8>(&self, p: &LjPair) -> (f32, f32) {
        let &LjPair { c6, c12, comb, interact, skipmask, rsq, rinv, rinvsq } = p;
        let v = self.vdw;
        let (disp, rep) = (&v.dispersion_shift, &v.repulsion_shift);
        let energies = EN != NO_ENERGY;

        let rinvsix = interact * rinvsq * rinvsq * rinvsq;
        let fr_lj6 = c6 * rinvsix;
        let fr_lj12 = c12 * rinvsix * rinvsix;
        let mut fr_lj = fr_lj12 - fr_lj6;
        let mut v_lj = 0.0;
        if energies || VDW == POT_SWITCH {
            v_lj = (fr_lj12 + c12 * rep.cpot) / 12.0 - (fr_lj6 + c6 * disp.cpot) / 6.0;
        }

        let (mut r, mut rsw) = (0.0, 0.0);
        if VDW == FORCE_SWITCH || VDW == POT_SWITCH {
            r = rsq * rinv;
            rsw = r - v.switch_distance;
            rsw = if rsw >= 0.0 { rsw } else { 0.0 };
        }
        if VDW == FORCE_SWITCH {
            fr_lj += -c6 * (disp.c2 + disp.c3 * rsw) * rsw * rsw * r
                + c12 * (rep.c2 + rep.c3 * rsw) * rsw * rsw * r;
            if energies {
                v_lj += -c6 * (-disp.c2 / 3.0 - disp.c3 / 4.0 * rsw) * rsw * rsw * rsw
                    + c12 * (-rep.c2 / 3.0 - rep.c3 / 4.0 * rsw) * rsw * rsw * rsw;
            }
        }
        if energies || VDW == POT_SWITCH {
            // After force switching but before potential switching.
            v_lj *= interact;
        }
        if VDW == POT_SWITCH {
            let c = &v.switch;
            let sw = (1.0 + f64::from((c.c3 + (c.c4 + c.c5 * rsw) * rsw) * rsw * rsw * rsw)) as f32;
            let dsw = (self.sw_f2 + (self.sw_f3 + self.sw_f4 * rsw) * rsw) * rsw * rsw;
            fr_lj = fr_lj * sw - r * v_lj * dsw;
            v_lj *= sw;
        }
        if VDW == EWALD_GEOM || VDW == EWALD_LB {
            let c6grid = if VDW == EWALD_GEOM {
                comb[0] * comb[2]
            } else {
                let sigma = comb[0] + comb[2];
                let epsilon = comb[1] * comb[3];
                let sigma2 = sigma * sigma;
                epsilon * sigma2 * sigma2 * sigma2
            };
            // The grid acts on excluded pairs too.
            let rinvsix_nm = rinvsq * rinvsq * rinvsq;
            let cr2 = self.lje_coeff2 * rsq;
            let expmcr2 = (-cr2).exp();
            let poly = (f64::from(1.0 + cr2) + 0.5 * f64::from(cr2) * f64::from(cr2)) as f32;
            fr_lj += c6grid * (rinvsix_nm - expmcr2 * (rinvsix_nm * poly + self.lje_coeff6_6));
            if energies {
                let sh_mask = v.ewald_shift * interact;
                v_lj += c6grid / 6.0 * (rinvsix_nm * (1.0 - expmcr2 * poly) + sh_mask);
            }
        }
        if COUL == TAB_TWIN {
            let mask = if rsq < self.rvdw2 { 1.0 } else { 0.0 };
            fr_lj *= mask;
            v_lj *= mask;
        } else {
            v_lj *= skipmask;
        }
        (fr_lj, v_lj)
    }

    /// Force divided by the distance, and energy.
    #[inline(always)]
    fn coulomb<const COUL: u8, const EN: u8>(
        &self,
        qq: f32,
        interact: f32,
        rsq: f32,
        rinv: f32,
        rinvsq: f32,
    ) -> (f32, f32) {
        if COUL == RF {
            let f = qq * (interact * rinv * rinvsq - self.k_rf2);
            let v = qq * (interact * rinv + self.k_rf * rsq - self.c_rf);
            return (f, v);
        }
        let rs = rsq * rinv * self.scale;
        let ri = rs as usize;
        let frac = rs - ri as f32;
        // F_i, F_(i+1) - F_i, V_i. The table was checked to reach the cut-off and rinv is
        // zero beyond it, so the entry is always there.
        let (f0, d, v0) = match self.fdv0.get(4 * ri..4 * ri + 3) {
            Some(t) => (t[0], t[1], t[2]),
            None => (f32::NAN, f32::NAN, f32::NAN),
        };
        let fexcl = f0 + frac * d;
        let v = if EN == NO_ENERGY {
            0.0
        } else {
            qq * (interact * (rinv - self.ewald_shift) - (v0 - self.halfsp * frac * (f0 + fexcl)))
        };
        ((interact * rinvsq - fexcl) * (qq * rinv), v)
    }
}

/// How much of the interactions an i-entry has.
const LJ_ONLY: u8 = 0;
const LJ_COULOMB: u8 = 1;
const HALF_LJ_COULOMB: u8 = 2;

/// The i-cluster in the inner loop.
struct ICluster<const N: usize> {
    cluster: usize,
    /// The cluster is in the central shift, so that it can pair with itself.
    central: bool,
    x: [RVec; N],
    q: [f32; N],
    f: [RVec; N],
    group: [usize; N],
    v_coulomb: f32,
    v_vdw: f32,
}

struct Call<'a, 'k> {
    kernel: &'a ReferenceKernel<'k>,
    list: &'a PairList,
    atoms: &'a KernelAtoms<'a>,
    shift_vectors: &'a [RVec; NUM_SHIFT_VECTORS],
}

impl Call<'_, '_> {
    #[inline]
    fn group<const EN: u8>(&self, atom: usize) -> usize {
        if EN == ENERGY_GROUPS { usize::from(self.atoms.energy_group[atom]) } else { 0 }
    }

    fn outer<const N: usize, const COUL: u8, const VDW: u8, const EN: u8>(
        &self,
        out: &mut KernelOutput,
    ) {
        let c = Constants::new(self.kernel);
        let lj = self.kernel.lj;
        let lj_ewald = VDW == EWALD_GEOM || VDW == EWALD_LB;
        let atoms = self.atoms;
        for e in &self.list.i {
            let cluster = e.cluster as usize;
            let central = e.shift as usize == CENTRAL_SHIFT_INDEX;
            let shift = self.shift_vectors[e.shift as usize];
            let first = cluster * N;
            let half_lj = (e.half_lj || !e.do_lj) && e.do_coulomb;
            let mut ic = ICluster::<N> {
                cluster,
                central,
                x: std::array::from_fn(|i| {
                    std::array::from_fn(|d| atoms.x[first + i][d] + shift[d])
                }),
                q: std::array::from_fn(|i| c.facel * atoms.charge[first + i]),
                f: [[0.0; 3]; N],
                group: std::array::from_fn(|i| self.group::<EN>(first + i) * out.num_energy_groups),
                v_coulomb: 0.0,
                v_vdw: 0.0,
            };
            let js = &self.list.j[e.j_start as usize..e.j_end as usize];

            let itself = central && js.first().is_some_and(|j| j.cluster == e.cluster);
            if EN != NO_ENERGY && (lj_ewald || e.do_coulomb) && itself {
                for i in 0..N {
                    let a = first + i;
                    let pair = ic.group[i] + self.group::<EN>(a);
                    out.coulomb[pair] -= ic.q[i] * atoms.charge[a] * c.self_coulomb;
                    if lj_ewald {
                        let c6 = lj.nbfp[atoms.atom_type[a] as usize * (lj.num_types + 1) * 2];
                        out.vdw[pair] = (f64::from(out.vdw[pair])
                            + 0.5 * f64::from(c6) / 6.0 * f64::from(c.lje_coeff6_6))
                            as f32;
                    }
                }
            }

            for j in js {
                if half_lj {
                    self.inner::<N, COUL, VDW, EN, HALF_LJ_COULOMB>(&c, &mut ic, j, out);
                } else if e.do_coulomb {
                    self.inner::<N, COUL, VDW, EN, LJ_COULOMB>(&c, &mut ic, j, out);
                } else {
                    self.inner::<N, COUL, VDW, EN, LJ_ONLY>(&c, &mut ic, j, out);
                }
            }

            for i in 0..N {
                for d in 0..3 {
                    out.f[first + i][d] += ic.f[i][d];
                }
            }
            for i in 0..N {
                for d in 0..3 {
                    out.fshift[e.shift as usize][d] += ic.f[i][d];
                }
            }
            if EN == ENERGY {
                out.vdw[0] += ic.v_vdw;
                out.coulomb[0] += ic.v_coulomb;
            }
        }
    }

    #[inline(always)]
    fn inner<const N: usize, const COUL: u8, const VDW: u8, const EN: u8, const WHAT: u8>(
        &self,
        c: &Constants<'_>,
        ic: &mut ICluster<N>,
        entry: &JEntry,
        out: &mut KernelOutput,
    ) {
        let atoms = self.atoms;
        let lj = self.kernel.lj;
        let cj = entry.cluster as usize;
        let itself = ic.central && cj == ic.cluster;
        // Excluded pairs feel the grid part, or the reaction field.
        let excluded_forces = WHAT != LJ_ONLY || VDW == EWALD_GEOM || VDW == EWALD_LB;
        for i in 0..N {
            let ti = atoms.atom_type[ic.cluster * N + i] as usize;
            for j in 0..N {
                let interact = ((entry.interacts >> (i * N + j)) & 1) as f32;
                let mut skipmask = if !excluded_forces {
                    interact
                } else if itself && j <= i {
                    0.0
                } else {
                    1.0
                };
                let aj = cj * N + j;
                let xj = atoms.x[aj];
                let dx = ic.x[i][0] - xj[0];
                let dy = ic.x[i][1] - xj[1];
                let dz = ic.x[i][2] - xj[2];
                let mut rsq = dx * dx + dy * dy + dz * dz;
                if rsq >= c.rcut2 {
                    skipmask = 0.0;
                }
                // Not max(): a NaN must stay one.
                if rsq < MIN_DISTANCE_SQUARED {
                    rsq = MIN_DISTANCE_SQUARED;
                }
                let rinv = 1.0 / rsq.sqrt() * skipmask;
                let rinvsq = rinv * rinv;

                let with_lj = WHAT != HALF_LJ_COULOMB || (N > 1 && i < N / 2);
                let (mut fr_lj, mut v_lj) = (0.0, 0.0);
                if with_lj {
                    let tj = atoms.atom_type[aj] as usize;
                    let at = 2 * (ti * lj.num_types + tj);
                    let comb = if VDW == EWALD_GEOM || VDW == EWALD_LB {
                        [lj.comb[2 * ti], lj.comb[2 * ti + 1], lj.comb[2 * tj], lj.comb[2 * tj + 1]]
                    } else {
                        [0.0; 4]
                    };
                    (fr_lj, v_lj) = c.lennard_jones::<COUL, VDW, EN>(&LjPair {
                        c6: lj.nbfp[at],
                        c12: lj.nbfp[at + 1],
                        comb,
                        interact,
                        skipmask,
                        rsq,
                        rinv,
                        rinvsq,
                    });
                }
                let pair = ic.group[i] + self.group::<EN>(aj);
                if with_lj && EN == ENERGY_GROUPS {
                    out.vdw[pair] += v_lj;
                } else if with_lj && EN == ENERGY {
                    ic.v_vdw += v_lj;
                }

                let mut f_coul = 0.0;
                if WHAT != LJ_ONLY {
                    let qq = skipmask * ic.q[i] * atoms.charge[aj];
                    let (f, v) = c.coulomb::<COUL, EN>(qq, interact, rsq, rinv, rinvsq);
                    f_coul = f;
                    if EN == ENERGY_GROUPS {
                        out.coulomb[pair] += v;
                    } else if EN == ENERGY {
                        ic.v_coulomb += v;
                    }
                }
                let fscal = match (with_lj, WHAT != LJ_ONLY) {
                    (true, true) => fr_lj * rinvsq + f_coul,
                    (true, false) => fr_lj * rinvsq,
                    (false, _) => f_coul,
                };
                for (d, delta) in [dx, dy, dz].into_iter().enumerate() {
                    let f = fscal * delta;
                    ic.f[i][d] += f;
                    out.f[aj][d] -= f;
                }
            }
        }
    }
}
