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
// Ported from: src/gromacs/fileio/tpxio.cpp @ ee69e670

//! The topology part of a run input file (`do_mtop` and what it calls).

use super::serializer::Decoder;
use super::version::{FTUPD, tpxv};
use gmx_core::{GmxError, GmxResult};
use gmx_topology::atoms::atomic_number_to_element;
use gmx_topology::ifunc::{NR_CBTDIHS, NR_RBDIHS};
use gmx_topology::mtop::NUM_ATOM_GROUP_TYPES;
use gmx_topology::{
    Atom, Atoms, CmapGrid, FfParams, IParams, InteractionFunction as F, InteractionList,
    InteractionLists, ListOfLists, MolBlock, MolType, Mtop, ParticleType, ResInfo,
    SimulationGroups,
};

fn bad(msg: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(msg.into())
}

fn reals<const N: usize>(d: &mut Decoder<'_>) -> GmxResult<[f32; N]> {
    let mut a = [0.0f32; N];
    for v in &mut a {
        *v = d.real()?;
    }
    Ok(a)
}

/// `do_iparams`, reading.
fn do_iparams(d: &mut Decoder<'_>, ftype: F, fv: i32) -> GmxResult<IParams> {
    let b_state_stored = fv >= tpxv::HANDLE_MARTINI_BONDED_BSTATE_PARAMETERS_PROPERLY;
    Ok(match ftype {
        F::Angles
        | F::Gromos96Angles
        | F::Bonds
        | F::Gromos96Bonds
        | F::HarmonicPotential
        | F::ImproperDihedrals => {
            let [r_a, kr_a, r_b, kr_b] = reals(d)?;
            IParams::Harmonic { r_a, kr_a, r_b, kr_b }
        }
        F::RestrictedBendingPotential => {
            let [r_a, kr_a] = reals(d)?;
            let [r_b, kr_b] = if b_state_stored { reals(d)? } else { [r_a, kr_a] };
            IParams::Harmonic { r_a, kr_a, r_b, kr_b }
        }
        F::LinearAngles => {
            let [klin_a, a_a, klin_b, a_b] = reals(d)?;
            IParams::LinearAngle { klin_a, a_a, klin_b, a_b }
        }
        F::FeneBonds => {
            let [bm, kb] = reals(d)?;
            IParams::Fene { bm, kb }
        }
        F::RestraintBonds => {
            let [low_a, up1_a, up2_a, k_a, low_b, up1_b, up2_b, k_b] = reals(d)?;
            IParams::Restraint { low_a, up1_a, up2_a, k_a, low_b, up1_b, up2_b, k_b }
        }
        F::TabulatedBonds
        | F::TabulatedBondsNoCoupling
        | F::TabulatedAngles
        | F::TabulatedDihedrals => {
            let k_a = d.real()?;
            let table = d.int()?;
            let k_b = d.real()?;
            IParams::Tabulated { table, k_a, k_b }
        }
        F::CrossBondBonds => {
            let [r1e, r2e, krr] = reals(d)?;
            IParams::CrossBondBond { r1e, r2e, krr }
        }
        F::CrossBondAngles => {
            let [r1e, r2e, r3e, krt] = reals(d)?;
            IParams::CrossBondAngle { r1e, r2e, r3e, krt }
        }
        F::UreyBradleyPotential => {
            let [theta_a, ktheta_a, r13_a, k_ub_a] = reals(d)?;
            let [theta_b, ktheta_b, r13_b, k_ub_b] = if fv >= tpxv::PRE96_VERSION79 {
                reals(d)?
            } else {
                [theta_a, ktheta_a, r13_a, k_ub_a]
            };
            IParams::UreyBradley {
                theta_a,
                ktheta_a,
                r13_a,
                k_ub_a,
                theta_b,
                ktheta_b,
                r13_b,
                k_ub_b,
            }
        }
        F::QuarticAngles => {
            let theta = d.real()?;
            IParams::QuarticAngle { theta, c: reals(d)? }
        }
        F::BuckinghamShortRange => {
            let [a, b, c] = reals(d)?;
            IParams::Buckingham { a, b, c }
        }
        F::MorsePotential => {
            let [b0_a, cb_a, beta_a] = reals(d)?;
            let [b0_b, cb_b, beta_b] =
                if fv >= tpxv::PRE96_VERSION79 { reals(d)? } else { [b0_a, cb_a, beta_a] };
            IParams::Morse { b0_a, cb_a, beta_a, b0_b, cb_b, beta_b }
        }
        F::CubicBonds => {
            let [b0, kb, kcub] = reals(d)?;
            IParams::Cubic { b0, kb, kcub }
        }
        F::ConnectBonds => IParams::None,
        F::Polarization => IParams::Polarize { alpha: d.real()? },
        F::AnharmonicPolarization => {
            let [alpha, drcut, khyp] = reals(d)?;
            IParams::AnharmonicPolarize { alpha, drcut, khyp }
        }
        F::WaterPolarization => {
            let [al_x, al_y, al_z, r_oh, r_hh, r_od] = reals(d)?;
            IParams::WaterPolarize { al_x, al_y, al_z, r_oh, r_hh, r_od }
        }
        F::TholePolarization => {
            let [a, alpha1, alpha2] = reals(d)?;
            if fv < tpxv::REMOVE_THOLE_RFAC {
                d.real()?;
            }
            IParams::Thole { a, alpha1, alpha2 }
        }
        F::LennardJonesShortRange => {
            let [c6, c12] = reals(d)?;
            IParams::Lj { c6, c12 }
        }
        F::LennardJones14 => {
            let [c6_a, c12_a, c6_b, c12_b] = reals(d)?;
            IParams::Lj14 { c6_a, c12_a, c6_b, c12_b }
        }
        F::LennardJonesCoulomb14Q => {
            let [fqq, qi, qj, c6, c12] = reals(d)?;
            IParams::LjCoulomb14 { fqq, qi, qj, c6, c12 }
        }
        F::LennardJonesCoulombNonBondedPairs => {
            let [qi, qj, c6, c12] = reals(d)?;
            IParams::LjCoulombNonBonded { qi, qj, c6, c12 }
        }
        F::ProperDihedrals
        | F::PeriodicImproperDihedrals
        | F::AngleRestraints
        | F::AngleZAxisRestraints => {
            let [phi_a, cp_a, phi_b, cp_b] = reals(d)?;
            IParams::ProperDihedral { phi_a, cp_a, mult: d.int()?, phi_b, cp_b }
        }
        F::RestrictedTorsionPotential => {
            let [phi_a, cp_a] = reals(d)?;
            let [phi_b, cp_b] = if b_state_stored { reals(d)? } else { [phi_a, cp_a] };
            IParams::ProperDihedral { phi_a, cp_a, mult: 0, phi_b, cp_b }
        }
        F::DistanceRestraints => {
            let label = d.int()?;
            let type_ = d.int()?;
            let [low, up1, up2, kfac] = reals(d)?;
            IParams::DistanceRestraint { low, up1, up2, kfac, type_, label, npair: 0 }
        }
        F::OrientationRestraints => {
            let ex = d.int()?;
            let label = d.int()?;
            let power = d.int()?;
            let [c, obs, kfac] = reals(d)?;
            IParams::OrientationRestraint { ex, power, label, c, obs, kfac }
        }
        F::DihedralRestraints => {
            if fv < tpxv::PRE96_VERSION82 {
                d.int()?;
                d.int()?;
            }
            let [phi_a, dphi_a, kfac_a] = reals(d)?;
            let [phi_b, dphi_b, kfac_b] =
                if fv >= tpxv::PRE96_VERSION82 { reals(d)? } else { [phi_a, dphi_a, kfac_a] };
            IParams::DihedralRestraint { phi_a, dphi_a, kfac_a, phi_b, dphi_b, kfac_b }
        }
        F::PositionRestraints => IParams::PositionRestraint {
            pos0_a: d.rvec()?,
            fc_a: d.rvec()?,
            pos0_b: d.rvec()?,
            fc_b: d.rvec()?,
        },
        F::FlatBottomedPositionRestraints => {
            let geom = d.int()?;
            let pos0 = d.rvec()?;
            let [r, k] = reals(d)?;
            IParams::FlatBottomPositionRestraint { pos0, r, k, geom }
        }
        F::CombinedBendingTorsionPotential => {
            let cbtc_a: [f32; NR_CBTDIHS] = reals(d)?;
            let cbtc_b = if b_state_stored { reals(d)? } else { cbtc_a };
            IParams::CombinedBendingTorsion { cbtc_a, cbtc_b }
        }
        F::RyckaertBellemansDihedrals | F::FourierDihedrals => {
            let rbc_a: [f32; NR_RBDIHS] = reals(d)?;
            IParams::RyckaertBellemans { rbc_a, rbc_b: reals(d)? }
        }
        F::Constraints | F::ConstraintsNoCoupling => {
            let [d_a, d_b] = reals(d)?;
            IParams::Constraint { d_a, d_b }
        }
        F::Settle => {
            let [doh, dhh] = reals(d)?;
            IParams::Settle { doh, dhh }
        }
        F::VirtualSite1 => IParams::None,
        F::VirtualSite2 | F::VirtualSite2FixedDistance => {
            IParams::VirtualSite { a: d.real()?, b: 0.0, c: 0.0, d: 0.0, e: 0.0, f: 0.0 }
        }
        F::VirtualSite3 | F::VirtualSite3FixedDistance | F::VirtualSite3FixedAngleDistance => {
            let [a, b] = reals(d)?;
            IParams::VirtualSite { a, b, c: 0.0, d: 0.0, e: 0.0, f: 0.0 }
        }
        F::VirtualSite3Outside
        | F::VirtualSite4FixedDistance
        | F::VirtualSite4FixedDistanceNormalization => {
            let [a, b, c] = reals(d)?;
            IParams::VirtualSite { a, b, c, d: 0.0, e: 0.0, f: 0.0 }
        }
        F::VirtualSiteN => {
            let n = d.int()?;
            IParams::VirtualSiteN { n, a: d.real()? }
        }
        F::GeneralizedBorn12PolarizationUnused
        | F::GeneralizedBorn13PolarizationUnused
        | F::GeneralizedBorn14PolarizationUnused => {
            if fv < tpxv::PRE96_VERSION68 {
                reals::<4>(d)?;
            }
            if fv < tpxv::REMOVE_IMPLICIT_SOLVATION {
                reals::<5>(d)?;
            }
            IParams::None
        }
        F::DihedralEnergyCorrectionMap => {
            let cmap_a = d.int()?;
            let cmap_b = d.int()?;
            // Older files stored a zero for the B state: treat as unperturbed.
            IParams::Cmap { cmap_a, cmap_b: if fv < tpxv::CMAP_BSTATE { cmap_a } else { cmap_b } }
        }
        other => {
            return Err(bad(format!(
                "unknown function type {} ({}) in the run input file",
                other.index(),
                other.info().name
            )));
        }
    })
}

/// `do_ffparams`, reading (without the CMAP grids, which follow later in the file).
fn do_ffparams(d: &mut Decoder<'_>, fv: i32) -> GmxResult<FfParams> {
    let atnr = d.int()?;
    let num_types = d.count(4, "interaction types")?;
    let raw = d.int_array(num_types)?;
    let reppow = if fv >= tpxv::PRE96_VERSION66 { d.double()? } else { 12.0 };
    let fudge_qq = d.real()?;
    let mut functype = Vec::with_capacity(num_types);
    let mut iparams = Vec::with_capacity(num_types);
    for mut value in raw {
        // Function types added after the file was written shift the stored numbers.
        for (since, ftype) in FTUPD {
            if fv < since && value >= ftype.index() as i32 {
                value = value.saturating_add(1);
            }
        }
        let ftype = F::from_i32(value)
            .ok_or_else(|| bad(format!("unknown function type {value} in the run input file")))?;
        iparams.push(do_iparams(d, ftype, fv)?);
        functype.push(ftype);
    }
    Ok(FfParams { atnr, functype, iparams, reppow, fudge_qq, cmap_grids: Vec::new() })
}

/// `do_ilists`, reading.
fn do_ilists(d: &mut Decoder<'_>, fv: i32) -> GmxResult<InteractionLists> {
    let mut lists = InteractionLists::default();
    for ftype in gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS {
        if FTUPD.iter().any(|&(since, f)| fv < since && f == ftype) {
            continue;
        }
        let nr = d.count(4, "interaction list entries")?;
        let mut iatoms = d.int_array(nr)?;
        if fv < tpxv::PRE96_VERSION78 && ftype == F::Settle && !iatoms.is_empty() {
            // add_settle_atoms: old files stored the oxygen only.
            let mut full = Vec::with_capacity(2 * iatoms.len());
            for pair in iatoms.chunks_exact(2) {
                full.extend_from_slice(&[
                    pair[0],
                    pair[1],
                    pair[1].wrapping_add(1),
                    pair[1].wrapping_add(2),
                ]);
            }
            if iatoms.len() % 2 != 0 {
                return Err(bad("odd SETTLE list length in an old run input file"));
            }
            iatoms = full;
        }
        lists[ftype] = InteractionList { iatoms };
    }
    Ok(lists)
}

fn symbol(d: &mut Decoder<'_>, symtab: &[String]) -> GmxResult<String> {
    let i = d.int()?;
    usize::try_from(i).ok().and_then(|i| symtab.get(i)).cloned().ok_or_else(|| {
        bad(format!("symbol {i} is not in the symbol table of {} strings", symtab.len()))
    })
}

fn symbols(d: &mut Decoder<'_>, n: usize, symtab: &[String]) -> GmxResult<Vec<String>> {
    d.check_count(n as i64, 4, "names")?;
    (0..n).map(|_| symbol(d, symtab)).collect()
}

/// `do_atoms`, reading.
fn do_atoms(d: &mut Decoder<'_>, symtab: &[String], fv: i32) -> GmxResult<Atoms> {
    let nr = d.int()?;
    let nres = d.int()?;
    let nr = d.check_count(i64::from(nr), 24, "atoms")?;
    let nres = d.check_count(i64::from(nres), 4, "residues")?;
    let mut atom = Vec::with_capacity(nr);
    for _ in 0..nr {
        let [m, q, m_b, q_b] = reals(d)?;
        let type_ = d.ushort()?;
        let type_b = d.ushort()?;
        let ptype = d.int()?;
        let ptype = ParticleType::from_i32(ptype)
            .ok_or_else(|| bad(format!("particle type {ptype} in the run input file")))?;
        let resind = d.int()?;
        let atomnumber = d.int()?;
        atom.push(Atom {
            m,
            q,
            m_b,
            q_b,
            type_,
            type_b,
            ptype,
            resind,
            atomnumber,
            elem: atomic_number_to_element(atomnumber).to_owned(),
        });
    }
    let atomname = symbols(d, nr, symtab)?;
    let atomtype = symbols(d, nr, symtab)?;
    let atomtype_b = symbols(d, nr, symtab)?;
    let mut resinfo = Vec::with_capacity(nres);
    for j in 0..nres {
        let name = symbol(d, symtab)?;
        let (nr, ic) =
            if fv >= tpxv::PRE96_VERSION63 { (d.int()?, d.uchar()?) } else { (j as i32 + 1, b' ') };
        resinfo.push(ResInfo { name, nr, ic });
    }
    Ok(Atoms { atom, atomname, atomtype, atomtype_b, resinfo })
}

/// `do_moltype`, reading.
fn do_moltype(d: &mut Decoder<'_>, symtab: &[String], fv: i32) -> GmxResult<MolType> {
    let name = symbol(d, symtab)?;
    let atoms = do_atoms(d, symtab, fv)?;
    let ilist = do_ilists(d, fv)?;
    // The charge groups, one atom each since version 2020: read and dropped (do_block).
    let ncg = d.count(4, "charge groups")?;
    d.int_array(ncg + 1)?;
    // doListOfLists
    let num_lists = d.count(4, "exclusion lists")?;
    let num_elements = d.count(4, "exclusions")?;
    let ranges = d.int_array(num_lists + 1)?;
    let elements = d.int_array(num_elements)?;
    Ok(MolType { name, atoms, ilist, excls: ListOfLists::new(ranges, elements)? })
}

/// Most elements reserved ahead for a count from the file: elements are larger in memory
/// than their smallest encoding, so a damaged count must not size the allocation.
const RESERVE_LIMIT: usize = 4096;

/// `do_molblock`, reading.
fn do_molblock(d: &mut Decoder<'_>) -> GmxResult<MolBlock> {
    let type_ = d.int()?;
    let nmol = d.int()?;
    let _num_atoms_per_molecule = d.int()?;
    let n = d.count_or_zero(12, "position restraint coordinates")?;
    let posres_xa = d.rvec_array(n)?;
    let n = d.count_or_zero(12, "position restraint coordinates")?;
    let posres_xb = d.rvec_array(n)?;
    Ok(MolBlock { type_, nmol, posres_xa, posres_xb })
}

/// `do_groups`, reading.
fn do_groups(d: &mut Decoder<'_>, symtab: &[String]) -> GmxResult<SimulationGroups> {
    let mut groups = SimulationGroups::default();
    for g in &mut groups.groups {
        let n = d.count(4, "groups")?;
        *g = d.int_array(n)?;
    }
    let n = d.count(4, "group names")?;
    groups.group_names = symbols(d, n, symtab)?;
    for g in 0..NUM_ATOM_GROUP_TYPES {
        let n = d.count(d.uchar_size(), "group numbers")?;
        if n != 0 {
            groups.group_numbers[g] = d.uchar_array(n)?;
        }
    }
    Ok(groups)
}

/// `set_disres_npair`.
fn set_disres_npair(mtop: &mut Mtop) -> GmxResult<()> {
    let label = |ip: &[IParams], t: i32| -> GmxResult<i32> {
        match usize::try_from(t).ok().and_then(|t| ip.get(t)) {
            Some(IParams::DistanceRestraint { label, .. }) => Ok(*label),
            _ => Err(bad(format!(
                "distance restraint refers to interaction type {t}, which is not one"
            ))),
        }
    };
    let ip = &mut mtop.ffparams.iparams;
    let lists = mtop.moltype.iter().map(|m| &m.ilist).chain(mtop.intermolecular_ilist.iter());
    for il in lists {
        let a = &il[F::DistanceRestraints].iatoms;
        let mut npair = 0;
        for i in (0..a.len()).step_by(3) {
            if i + 3 > a.len() {
                return Err(bad("the distance restraint list is not a multiple of three long"));
            }
            npair += 1;
            if i + 3 == a.len() || label(ip, a[i])? != label(ip, a[i + 3])? {
                label(ip, a[i])?;
                if let IParams::DistanceRestraint { npair: stored, .. } = &mut ip[a[i] as usize] {
                    *stored = npair;
                }
                npair = 0;
            }
        }
    }
    Ok(())
}

/// `do_mtop` followed by `set_disres_npair` and `finalize` (`do_tpx_mtop`).
pub(crate) fn do_mtop(d: &mut Decoder<'_>, fv: i32) -> GmxResult<Mtop> {
    // do_symtab
    let nr = d.count(4, "symbols")?;
    let mut symtab = Vec::with_capacity(nr.min(RESERVE_LIMIT));
    for _ in 0..nr {
        symtab.push(d.string()?);
    }
    let name = symbol(d, &symtab)?;
    let mut ffparams = do_ffparams(d, fv)?;
    let nmoltype = d.count(4, "molecule types")?;
    let mut moltype = Vec::with_capacity(nmoltype.min(RESERVE_LIMIT));
    for _ in 0..nmoltype {
        moltype.push(do_moltype(d, &symtab, fv)?);
    }
    let nmolblock = d.count(4, "molecule blocks")?;
    let mut molblock = Vec::with_capacity(nmolblock.min(RESERVE_LIMIT));
    for _ in 0..nmolblock {
        molblock.push(do_molblock(d)?);
    }
    let natoms = d.int()?;
    let mut intermolecular_ilist = None;
    if fv >= tpxv::INTERMOLECULAR_BONDEDS && d.bool()? {
        intermolecular_ilist = Some(do_ilists(d, fv)?);
    }
    if fv < tpxv::REMOVE_ATOMTYPES {
        // do_atomtypes: read and dropped.
        let nr = d.count(4, "atom types")?;
        if fv < tpxv::REMOVE_IMPLICIT_SOLVATION {
            for _ in 0..3 {
                d.real_array(nr)?;
            }
        }
        d.int_array(nr)?;
        if (tpxv::PRE96_VERSION60..tpxv::REMOVE_IMPLICIT_SOLVATION).contains(&fv) {
            for _ in 0..2 {
                d.real_array(nr)?;
            }
        }
    }
    if fv >= tpxv::PRE96_VERSION65 {
        // do_cmap
        let ngrid = d.int()?;
        let extent = d.int()?;
        let extent =
            usize::try_from(extent).map_err(|_| bad(format!("CMAP grid extent {extent}")))?;
        let points = extent.checked_mul(extent).ok_or_else(|| bad("CMAP grid extent overflows"))?;
        // Four reals per point; grids without points take no data, so bound them separately.
        let ngrid = d.check_count(i64::from(ngrid), points.saturating_mul(16), "CMAP grids")?;
        if points == 0 && ngrid > 1 << 20 {
            return Err(bad(format!("{ngrid} empty CMAP grids in the run input file")));
        }
        for _ in 0..ngrid {
            let mut grid = CmapGrid { extent, points: Vec::with_capacity(points) };
            for _ in 0..points {
                grid.points.push(reals(d)?);
            }
            ffparams.cmap_grids.push(grid);
        }
    }
    let groups = do_groups(d, &symtab)?;
    let mut intermolecular_exclusion_group = Vec::new();
    if fv >= tpxv::STORE_NON_BONDED_INTERACTION_EXCLUSION_GROUP {
        let n = d.int64()?;
        let n = d.check_count(n, 4, "atoms in the intermolecular exclusion group")?;
        intermolecular_exclusion_group = d.int_array(n)?;
    }
    let mut mtop = Mtop {
        name,
        ffparams,
        moltype,
        molblock,
        intermolecular_ilist,
        natoms,
        groups,
        symtab,
        intermolecular_exclusion_group,
        ..Mtop::default()
    };
    set_disres_npair(&mut mtop)?;
    mtop.finalize(None)?;
    Ok(mtop)
}
