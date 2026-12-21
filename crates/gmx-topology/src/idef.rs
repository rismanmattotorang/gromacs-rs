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
// Ported from: src/gromacs/topology/include/gromacs/topology/idef.h @ ee69e670

//! Interaction parameters and interaction lists (`idef.h`).

use crate::ifunc::{InteractionFunction, NR_CBTDIHS, NR_RBDIHS, NUM_INTERACTION_FUNCTIONS};
use gmx_core::RVec;

/// The parameters of one interaction type (`t_iparams`).
///
/// Upstream this is a union; which member is meaningful follows from the interaction
/// function. Here each member is a variant, and `None` stands for function types without
/// parameters.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum IParams {
    /// No parameters (connection bonds, one-atom virtual sites, obsolete types).
    #[default]
    None,
    /// `harmonic`: bonds, angles, harmonic potentials, improper dihedrals, restricted bending.
    #[allow(missing_docs)]
    Harmonic { r_a: f32, kr_a: f32, r_b: f32, kr_b: f32 },
    /// `linangle`.
    #[allow(missing_docs)]
    LinearAngle { klin_a: f32, a_a: f32, klin_b: f32, a_b: f32 },
    /// `fene`.
    #[allow(missing_docs)]
    Fene { bm: f32, kb: f32 },
    /// `restraint`: restraint bonds.
    #[allow(missing_docs)]
    Restraint {
        low_a: f32,
        up1_a: f32,
        up2_a: f32,
        k_a: f32,
        low_b: f32,
        up1_b: f32,
        up2_b: f32,
        k_b: f32,
    },
    /// `tab`: tabulated bonds, angles and dihedrals.
    #[allow(missing_docs)]
    Tabulated { table: i32, k_a: f32, k_b: f32 },
    /// `cross_bb`.
    #[allow(missing_docs)]
    CrossBondBond { r1e: f32, r2e: f32, krr: f32 },
    /// `cross_ba`.
    #[allow(missing_docs)]
    CrossBondAngle { r1e: f32, r2e: f32, r3e: f32, krt: f32 },
    /// `u_b`.
    #[allow(missing_docs)]
    UreyBradley {
        theta_a: f32,
        ktheta_a: f32,
        r13_a: f32,
        k_ub_a: f32,
        theta_b: f32,
        ktheta_b: f32,
        r13_b: f32,
        k_ub_b: f32,
    },
    /// `qangle`.
    #[allow(missing_docs)]
    QuarticAngle { theta: f32, c: [f32; 5] },
    /// `bham`.
    #[allow(missing_docs)]
    Buckingham { a: f32, b: f32, c: f32 },
    /// `morse`.
    #[allow(missing_docs)]
    Morse { b0_a: f32, cb_a: f32, beta_a: f32, b0_b: f32, cb_b: f32, beta_b: f32 },
    /// `cubic`.
    #[allow(missing_docs)]
    Cubic { b0: f32, kb: f32, kcub: f32 },
    /// `polarize`.
    #[allow(missing_docs)]
    Polarize { alpha: f32 },
    /// `anharm_polarize`.
    #[allow(missing_docs)]
    AnharmonicPolarize { alpha: f32, drcut: f32, khyp: f32 },
    /// `wpol`.
    #[allow(missing_docs)]
    WaterPolarize { al_x: f32, al_y: f32, al_z: f32, r_oh: f32, r_hh: f32, r_od: f32 },
    /// `thole`.
    #[allow(missing_docs)]
    Thole { a: f32, alpha1: f32, alpha2: f32 },
    /// `lj`.
    #[allow(missing_docs)]
    Lj { c6: f32, c12: f32 },
    /// `lj14`.
    #[allow(missing_docs)]
    Lj14 { c6_a: f32, c12_a: f32, c6_b: f32, c12_b: f32 },
    /// `ljc14`.
    #[allow(missing_docs)]
    LjCoulomb14 { fqq: f32, qi: f32, qj: f32, c6: f32, c12: f32 },
    /// `ljcnb`.
    #[allow(missing_docs)]
    LjCoulombNonBonded { qi: f32, qj: f32, c6: f32, c12: f32 },
    /// `pdihs`: proper and periodic improper dihedrals, angle restraints, restricted torsions.
    #[allow(missing_docs)]
    ProperDihedral { phi_a: f32, cp_a: f32, mult: i32, phi_b: f32, cp_b: f32 },
    /// `disres`; `npair` is derived after reading.
    #[allow(missing_docs)]
    DistanceRestraint {
        low: f32,
        up1: f32,
        up2: f32,
        kfac: f32,
        type_: i32,
        label: i32,
        npair: i32,
    },
    /// `orires`.
    #[allow(missing_docs)]
    OrientationRestraint { ex: i32, power: i32, label: i32, c: f32, obs: f32, kfac: f32 },
    /// `dihres`.
    #[allow(missing_docs)]
    DihedralRestraint { phi_a: f32, dphi_a: f32, kfac_a: f32, phi_b: f32, dphi_b: f32, kfac_b: f32 },
    /// `posres`.
    #[allow(missing_docs)]
    PositionRestraint { pos0_a: RVec, fc_a: RVec, pos0_b: RVec, fc_b: RVec },
    /// `fbposres`.
    #[allow(missing_docs)]
    FlatBottomPositionRestraint { pos0: RVec, r: f32, k: f32, geom: i32 },
    /// `cbtdihs`.
    #[allow(missing_docs)]
    CombinedBendingTorsion { cbtc_a: [f32; NR_CBTDIHS], cbtc_b: [f32; NR_CBTDIHS] },
    /// `rbdihs`: Ryckaert-Bellemans and Fourier dihedrals.
    #[allow(missing_docs)]
    RyckaertBellemans { rbc_a: [f32; NR_RBDIHS], rbc_b: [f32; NR_RBDIHS] },
    /// `constr`.
    #[allow(missing_docs)]
    Constraint { d_a: f32, d_b: f32 },
    /// `settle`.
    #[allow(missing_docs)]
    Settle { doh: f32, dhh: f32 },
    /// `vsite`: construction constants; only as many as the type uses are stored in files.
    #[allow(missing_docs)]
    VirtualSite { a: f32, b: f32, c: f32, d: f32, e: f32, f: f32 },
    /// `vsiten`.
    #[allow(missing_docs)]
    VirtualSiteN { n: i32, a: f32 },
    /// `cmap`.
    #[allow(missing_docs)]
    Cmap { cmap_a: i32, cmap_b: i32 },
}

impl IParams {
    /// The image of this value in the upstream union: twelve 4-byte cells in the order of
    /// the C struct members, integers as their two's complement bits and reals as their
    /// IEEE bits. Used to compare with the reference implementation.
    #[must_use]
    pub fn union_cells(&self) -> [u32; 12] {
        let mut cells = [0u32; 12];
        let mut n = 0;
        let mut put = |bits: u32| {
            cells[n] = bits;
            n += 1;
        };
        match *self {
            Self::None => {}
            Self::Harmonic { r_a, kr_a, r_b, kr_b } => {
                put(r_a.to_bits());
                put(kr_a.to_bits());
                put(r_b.to_bits());
                put(kr_b.to_bits());
            }
            Self::LinearAngle { klin_a, a_a, klin_b, a_b } => {
                put(klin_a.to_bits());
                put(a_a.to_bits());
                put(klin_b.to_bits());
                put(a_b.to_bits());
            }
            Self::Fene { bm, kb } => {
                put(bm.to_bits());
                put(kb.to_bits());
            }
            Self::Restraint { low_a, up1_a, up2_a, k_a, low_b, up1_b, up2_b, k_b } => {
                put(low_a.to_bits());
                put(up1_a.to_bits());
                put(up2_a.to_bits());
                put(k_a.to_bits());
                put(low_b.to_bits());
                put(up1_b.to_bits());
                put(up2_b.to_bits());
                put(k_b.to_bits());
            }
            Self::Tabulated { table, k_a, k_b } => {
                put(table as u32);
                put(k_a.to_bits());
                put(k_b.to_bits());
            }
            Self::CrossBondBond { r1e, r2e, krr } => {
                put(r1e.to_bits());
                put(r2e.to_bits());
                put(krr.to_bits());
            }
            Self::CrossBondAngle { r1e, r2e, r3e, krt } => {
                put(r1e.to_bits());
                put(r2e.to_bits());
                put(r3e.to_bits());
                put(krt.to_bits());
            }
            Self::UreyBradley {
                theta_a,
                ktheta_a,
                r13_a,
                k_ub_a,
                theta_b,
                ktheta_b,
                r13_b,
                k_ub_b,
            } => {
                put(theta_a.to_bits());
                put(ktheta_a.to_bits());
                put(r13_a.to_bits());
                put(k_ub_a.to_bits());
                put(theta_b.to_bits());
                put(ktheta_b.to_bits());
                put(r13_b.to_bits());
                put(k_ub_b.to_bits());
            }
            Self::QuarticAngle { theta, c } => {
                put(theta.to_bits());
                c.iter().for_each(|v| put(v.to_bits()));
            }
            Self::Buckingham { a, b, c } => {
                put(a.to_bits());
                put(b.to_bits());
                put(c.to_bits());
            }
            Self::Morse { b0_a, cb_a, beta_a, b0_b, cb_b, beta_b } => {
                put(b0_a.to_bits());
                put(cb_a.to_bits());
                put(beta_a.to_bits());
                put(b0_b.to_bits());
                put(cb_b.to_bits());
                put(beta_b.to_bits());
            }
            Self::Cubic { b0, kb, kcub } => {
                put(b0.to_bits());
                put(kb.to_bits());
                put(kcub.to_bits());
            }
            Self::Polarize { alpha } => {
                put(alpha.to_bits());
            }
            Self::AnharmonicPolarize { alpha, drcut, khyp } => {
                put(alpha.to_bits());
                put(drcut.to_bits());
                put(khyp.to_bits());
            }
            Self::WaterPolarize { al_x, al_y, al_z, r_oh, r_hh, r_od } => {
                put(al_x.to_bits());
                put(al_y.to_bits());
                put(al_z.to_bits());
                put(r_oh.to_bits());
                put(r_hh.to_bits());
                put(r_od.to_bits());
            }
            Self::Thole { a, alpha1, alpha2 } => {
                put(a.to_bits());
                put(alpha1.to_bits());
                put(alpha2.to_bits());
            }
            Self::Lj { c6, c12 } => {
                put(c6.to_bits());
                put(c12.to_bits());
            }
            Self::Lj14 { c6_a, c12_a, c6_b, c12_b } => {
                put(c6_a.to_bits());
                put(c12_a.to_bits());
                put(c6_b.to_bits());
                put(c12_b.to_bits());
            }
            Self::LjCoulomb14 { fqq, qi, qj, c6, c12 } => {
                put(fqq.to_bits());
                put(qi.to_bits());
                put(qj.to_bits());
                put(c6.to_bits());
                put(c12.to_bits());
            }
            Self::LjCoulombNonBonded { qi, qj, c6, c12 } => {
                put(qi.to_bits());
                put(qj.to_bits());
                put(c6.to_bits());
                put(c12.to_bits());
            }
            Self::ProperDihedral { phi_a, cp_a, mult, phi_b, cp_b } => {
                put(phi_a.to_bits());
                put(cp_a.to_bits());
                put(mult as u32);
                put(phi_b.to_bits());
                put(cp_b.to_bits());
            }
            Self::DistanceRestraint { low, up1, up2, kfac, type_, label, npair } => {
                put(low.to_bits());
                put(up1.to_bits());
                put(up2.to_bits());
                put(kfac.to_bits());
                put(type_ as u32);
                put(label as u32);
                put(npair as u32);
            }
            Self::OrientationRestraint { ex, power, label, c, obs, kfac } => {
                put(ex as u32);
                put(power as u32);
                put(label as u32);
                put(c.to_bits());
                put(obs.to_bits());
                put(kfac.to_bits());
            }
            Self::DihedralRestraint { phi_a, dphi_a, kfac_a, phi_b, dphi_b, kfac_b } => {
                put(phi_a.to_bits());
                put(dphi_a.to_bits());
                put(kfac_a.to_bits());
                put(phi_b.to_bits());
                put(dphi_b.to_bits());
                put(kfac_b.to_bits());
            }
            Self::PositionRestraint { pos0_a, fc_a, pos0_b, fc_b } => {
                pos0_a.iter().for_each(|v| put(v.to_bits()));
                fc_a.iter().for_each(|v| put(v.to_bits()));
                pos0_b.iter().for_each(|v| put(v.to_bits()));
                fc_b.iter().for_each(|v| put(v.to_bits()));
            }
            Self::FlatBottomPositionRestraint { pos0, r, k, geom } => {
                pos0.iter().for_each(|v| put(v.to_bits()));
                put(r.to_bits());
                put(k.to_bits());
                put(geom as u32);
            }
            Self::CombinedBendingTorsion { cbtc_a, cbtc_b } => {
                cbtc_a.iter().for_each(|v| put(v.to_bits()));
                cbtc_b.iter().for_each(|v| put(v.to_bits()));
            }
            Self::RyckaertBellemans { rbc_a, rbc_b } => {
                rbc_a.iter().for_each(|v| put(v.to_bits()));
                rbc_b.iter().for_each(|v| put(v.to_bits()));
            }
            Self::Constraint { d_a, d_b } => {
                put(d_a.to_bits());
                put(d_b.to_bits());
            }
            Self::Settle { doh, dhh } => {
                put(doh.to_bits());
                put(dhh.to_bits());
            }
            Self::VirtualSite { a, b, c, d, e, f } => {
                put(a.to_bits());
                put(b.to_bits());
                put(c.to_bits());
                put(d.to_bits());
                put(e.to_bits());
                put(f.to_bits());
            }
            Self::VirtualSiteN { n, a } => {
                put(n as u32);
                put(a.to_bits());
            }
            Self::Cmap { cmap_a, cmap_b } => {
                put(cmap_a as u32);
                put(cmap_b as u32);
            }
        }
        cells
    }
}

/// The interactions of one function type: for each interaction the parameter type index
/// followed by the atom indices (`InteractionList`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InteractionList {
    /// `1 + number of atoms` integers per interaction.
    pub iatoms: Vec<i32>,
}

impl InteractionList {
    /// Number of integers stored (`size()` upstream, not the number of interactions).
    #[must_use]
    pub fn len(&self) -> usize {
        self.iatoms.len()
    }

    /// Whether the list holds no interaction.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.iatoms.is_empty()
    }

    /// Appends one interaction.
    pub fn push(&mut self, parameter_type: i32, atoms: &[i32]) {
        self.iatoms.push(parameter_type);
        self.iatoms.extend_from_slice(atoms);
    }

    /// The interactions as `(parameter type, atoms)`, given the atom count of the function.
    pub fn entries(&self, num_atoms: usize) -> impl Iterator<Item = (i32, &[i32])> {
        self.iatoms.chunks_exact(num_atoms + 1).map(|c| (c[0], &c[1..]))
    }
}

/// One interaction list per interaction function (`InteractionLists`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InteractionLists(Vec<InteractionList>);

impl Default for InteractionLists {
    fn default() -> Self {
        Self(vec![InteractionList::default(); NUM_INTERACTION_FUNCTIONS])
    }
}

impl InteractionLists {
    /// The lists in upstream order of the functions.
    pub fn iter(&self) -> impl Iterator<Item = (InteractionFunction, &InteractionList)> {
        crate::ifunc::ALL_INTERACTION_FUNCTIONS.iter().copied().zip(self.0.iter())
    }

    /// The non-empty lists whose function has one of the category `flags`
    /// (`extractILists`).
    pub fn with_category(
        &self,
        flags: u32,
    ) -> impl Iterator<Item = (InteractionFunction, &InteractionList)> {
        self.iter().filter(move |(f, l)| f.is(flags) && !l.is_empty())
    }
}

impl core::ops::Index<InteractionFunction> for InteractionLists {
    type Output = InteractionList;
    fn index(&self, f: InteractionFunction) -> &InteractionList {
        &self.0[f.index()]
    }
}

impl core::ops::IndexMut<InteractionFunction> for InteractionLists {
    fn index_mut(&mut self, f: InteractionFunction) -> &mut InteractionList {
        &mut self.0[f.index()]
    }
}

/// One CMAP grid: `extent × extent` points of four values each (`CmapGrid`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CmapGrid {
    /// Number of points along each of the two angles.
    pub extent: usize,
    /// Row-major grid points: energy and its derivatives.
    pub points: Vec<[f32; 4]>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_cells_follow_the_c_layout() {
        let p = IParams::ProperDihedral { phi_a: 1.0, cp_a: 2.0, mult: 3, phi_b: 4.0, cp_b: 5.0 };
        let c = p.union_cells();
        assert_eq!(
            c[..5],
            [1.0f32.to_bits(), 2.0f32.to_bits(), 3, 4.0f32.to_bits(), 5.0f32.to_bits()]
        );
        assert_eq!(c[5..], [0; 7]);
        let p = IParams::FlatBottomPositionRestraint {
            pos0: [1.0, 2.0, 3.0],
            r: 4.0,
            k: 5.0,
            geom: -1,
        };
        assert_eq!(p.union_cells()[5], u32::MAX);
        assert_eq!(IParams::None.union_cells(), [0; 12]);
    }

    #[test]
    fn lists_index_by_function() {
        let mut l = InteractionLists::default();
        l[InteractionFunction::Angles].push(7, &[0, 1, 2]);
        l[InteractionFunction::Angles].push(8, &[1, 2, 3]);
        let e: Vec<_> = l[InteractionFunction::Angles].entries(3).collect();
        assert_eq!(e, [(7, &[0, 1, 2][..]), (8, &[1, 2, 3][..])]);
        assert_eq!(l[InteractionFunction::Angles].len(), 8);
        let hit: Vec<_> = l.with_category(crate::ifunc::category::ANGLE).map(|(f, _)| f).collect();
        assert_eq!(hit, [InteractionFunction::Angles]);
        assert_eq!(l.with_category(crate::ifunc::category::CONSTRAINT).count(), 0);
    }
}
