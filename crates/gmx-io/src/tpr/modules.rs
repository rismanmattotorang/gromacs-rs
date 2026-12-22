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
//
// Ported from: src/gromacs/fileio/tpxio.cpp, src/gromacs/mdtypes/pull_params.h,
//   src/gromacs/applied_forces/awh/read_params.cpp,
//   src/gromacs/applied_forces/awh/awh_params.h @ ee69e670

//! Parameters of pulling, AWH, enforced rotation and computational electrophysiology in run
//! input files. The same code reads and writes.
//!
//! Pulling is read from files since GROMACS 2016 (version 107) and electrophysiology with
//! polyatomic ions since the same release; older files with them give
//! [`GmxError::NotImplemented`].

use gmx_core::{GmxError, GmxResult, IVec, RVec};

use super::version::tpxv;
use crate::serializer::Codec;

/// Most groups of a pull coordinate (`c_pullCoordNgroupMax`).
const MAX_PULL_COORD_GROUPS: usize = 6;

/// `PullingAlgorithm::External`.
const PULL_EXTERNAL: i32 = 5;

fn too_old(what: &str) -> GmxError {
    GmxError::NotImplemented(format!("run input files with {what} this old are not read"))
}

fn do_ints(c: &mut impl Codec, list: &mut Vec<i32>, what: &str) -> GmxResult<()> {
    c.do_list(list, 4, what, |c, v| c.do_int(v))
}

/// A group of atoms to pull (`t_pull_group`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PullGroup {
    /// The atoms.
    pub ind: Vec<i32>,
    /// Weights on top of the masses, or none.
    pub weight: Vec<f32>,
    /// The atom for periodic boundary conditions, see upstream for negative values.
    pub pbcatom: i32,
}

/// A pull coordinate (`t_pull_coord`). Its index is that in [`PullParams::coord`].
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct PullCoord {
    pub e_type: i32,
    /// Name of the module, for external potentials only.
    pub external_potential_provider: String,
    pub e_geom: i32,
    /// The groups; empty for a geometry with more groups than this code knows.
    pub group: Vec<i32>,
    pub dim: IVec,
    /// For transformation coordinates.
    pub expression: String,
    pub origin: RVec,
    pub vec: RVec,
    pub start: bool,
    pub init: f32,
    pub rate: f32,
    pub k: f32,
    pub k_b: f32,
}

/// Parameters of pulling (`pull_params_t`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct PullParams {
    pub cylinder_r: f32,
    pub constr_tol: f32,
    pub print_com: bool,
    pub print_ref_value: bool,
    pub print_comp: bool,
    pub nstxout: i32,
    pub nstfout: i32,
    pub set_pbc_ref_to_prev_step_com: bool,
    pub group: Vec<PullGroup>,
    pub coord: Vec<PullCoord>,
    pub x_out_average: bool,
    pub f_out_average: bool,
}

/// `do_pull_coord`.
fn do_pull_coord(c: &mut impl Codec, p: &mut PullCoord, fv: i32) -> GmxResult<()> {
    c.do_int(&mut p.e_type)?;
    if fv >= tpxv::PULL_EXTERNAL_POTENTIAL && p.e_type == PULL_EXTERNAL {
        c.do_string(&mut p.external_potential_provider)?;
    }
    c.do_int(&mut p.e_geom)?;
    do_ints(c, &mut p.group, "groups of a pull coordinate")?;
    if p.group.len() > MAX_PULL_COORD_GROUPS {
        p.group.clear();
    }
    p.dim.iter_mut().try_for_each(|v| c.do_int(v))?;
    if fv >= tpxv::TRANSFORMATION_PULL_COORD {
        c.do_string(&mut p.expression)?;
    }
    c.do_rvec(&mut p.origin)?;
    c.do_rvec(&mut p.vec)?;
    c.do_bool(&mut p.start)?;
    for v in [&mut p.init, &mut p.rate, &mut p.k, &mut p.k_b] {
        c.do_real(v)?;
    }
    Ok(())
}

/// `do_pull`.
pub(crate) fn do_pull(c: &mut impl Codec, p: &mut PullParams, fv: i32) -> GmxResult<()> {
    if fv < tpxv::PULL_COORD_NGROUP {
        return Err(too_old("pulling"));
    }
    let ngroup = c.do_count(p.group.len(), 12, "pull groups")?;
    let ncoord = c.do_count(p.coord.len(), 60, "pull coordinates")?;
    p.group.resize(ngroup, PullGroup::default());
    p.coord.resize(ncoord, PullCoord::default());
    c.do_real(&mut p.cylinder_r)?;
    c.do_real(&mut p.constr_tol)?;
    c.do_bool(&mut p.print_com)?;
    if fv < tpxv::REPLACE_PULL_PRINT_COM12 {
        // The second of two switches for the centres of mass.
        c.do_int(&mut 0)?;
    }
    c.do_bool(&mut p.print_ref_value)?;
    c.do_bool(&mut p.print_comp)?;
    c.do_int(&mut p.nstxout)?;
    c.do_int(&mut p.nstfout)?;
    if fv >= tpxv::PULL_PREV_STEP_COMAS_REFERENCE {
        c.do_bool(&mut p.set_pbc_ref_to_prev_step_com)?;
    }
    for g in &mut p.group {
        do_ints(c, &mut g.ind, "atoms of a pull group")?;
        c.do_list(&mut g.weight, 4, "weights of a pull group", |c, v| c.do_real(v))?;
        c.do_int(&mut g.pbcatom)?;
    }
    for coord in &mut p.coord {
        do_pull_coord(c, coord, fv)?;
    }
    if fv >= tpxv::PULL_AVERAGE {
        c.do_bool(&mut p.x_out_average)?;
        c.do_bool(&mut p.f_out_average)?;
    }
    Ok(())
}

/// A dimension of an AWH bias (`AwhDimParams`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[allow(missing_docs)]
pub struct AwhDimParams {
    pub coord_provider: i32,
    pub coord_index: i32,
    pub origin: f64,
    pub end: f64,
    pub period: f64,
    pub force_constant: f64,
    pub diffusion: f64,
    pub coord_value_init: f64,
    pub cover_diameter: f64,
}

/// A bias of AWH (`AwhBiasParams`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct AwhBiasParams {
    pub target: i32,
    pub target_beta_scaling: f64,
    pub target_cutoff: f64,
    pub growth: i32,
    pub growth_factor: f64,
    pub user_data: bool,
    pub scale_target_by_metric: bool,
    pub target_metric_scaling_limit: f64,
    pub error_initial: f64,
    pub share_group: i32,
    pub equilibrate_histogram: bool,
    pub histogram_tolerance: f64,
    pub dims: Vec<AwhDimParams>,
}

/// Parameters of the accelerated weight histogram method (`AwhParams`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct AwhParams {
    pub nst_out: i32,
    pub seed: i64,
    pub nst_sample_coord: i32,
    pub num_samples_update_free_energy: i32,
    pub potential: i32,
    pub share_bias_multisim: bool,
    pub biases: Vec<AwhBiasParams>,
}

fn do_awh_bias(c: &mut impl Codec, b: &mut AwhBiasParams, fv: i32) -> GmxResult<()> {
    c.do_int(&mut b.target)?;
    c.do_double(&mut b.target_beta_scaling)?;
    c.do_double(&mut b.target_cutoff)?;
    c.do_int(&mut b.growth)?;
    if fv >= tpxv::AWH_GROWTH_FACTOR {
        c.do_double(&mut b.growth_factor)?;
    } else {
        // What older versions had in the code.
        b.growth_factor = 3.0;
    }
    let mut user_data = i32::from(b.user_data);
    c.do_int(&mut user_data)?;
    b.user_data = user_data != 0;
    if fv >= tpxv::AWH_TARGET_METRIC_SCALING {
        c.do_bool(&mut b.scale_target_by_metric)?;
        c.do_double(&mut b.target_metric_scaling_limit)?;
    } else {
        b.target_metric_scaling_limit = 10.0;
    }
    c.do_double(&mut b.error_initial)?;
    let n = c.do_count(b.dims.len(), 64, "dimensions of a bias")?;
    b.dims.resize(n, AwhDimParams::default());
    c.do_int(&mut b.share_group)?;
    c.do_bool(&mut b.equilibrate_histogram)?;
    if fv >= tpxv::AWH_HISTOGRAM_TOLERANCE {
        c.do_double(&mut b.histogram_tolerance)?;
    } else {
        b.histogram_tolerance = 0.2;
    }
    for d in &mut b.dims {
        c.do_int(&mut d.coord_provider)?;
        c.do_int(&mut d.coord_index)?;
        for v in [
            &mut d.origin,
            &mut d.end,
            &mut d.period,
            &mut d.force_constant,
            &mut d.diffusion,
            &mut d.coord_value_init,
            &mut d.cover_diameter,
        ] {
            c.do_double(v)?;
        }
    }
    Ok(())
}

/// The constructor of `AwhParams` from a file, and `AwhParams::serialize`.
pub(crate) fn do_awh(c: &mut impl Codec, p: &mut AwhParams, fv: i32) -> GmxResult<()> {
    let n = c.do_count(p.biases.len(), 45, "AWH biases")?;
    p.biases.resize(n, AwhBiasParams::default());
    c.do_int(&mut p.nst_out)?;
    c.do_int64(&mut p.seed)?;
    c.do_int(&mut p.nst_sample_coord)?;
    c.do_int(&mut p.num_samples_update_free_energy)?;
    c.do_int(&mut p.potential)?;
    c.do_bool(&mut p.share_bias_multisim)?;
    p.biases.iter_mut().try_for_each(|b| do_awh_bias(c, b, fv))
}

/// A group of atoms to rotate (`t_rotgrp`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct RotationGroup {
    pub e_type: i32,
    pub mass_weighted: bool,
    pub ind: Vec<i32>,
    /// Reference positions, one for each atom.
    pub x_ref: Vec<RVec>,
    pub input_vec: RVec,
    pub pivot: RVec,
    pub rate: f32,
    pub k: f32,
    pub slab_dist: f32,
    pub min_gaussian: f32,
    pub eps: f32,
    pub fit_type: i32,
    pub pot_angle_nstep: i32,
    pub pot_angle_step: f32,
}

/// Parameters of enforced rotation (`t_rot`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct RotationParams {
    pub nstrout: i32,
    pub nstsout: i32,
    pub grp: Vec<RotationGroup>,
}

/// `do_rot`.
pub(crate) fn do_rot(c: &mut impl Codec, p: &mut RotationParams) -> GmxResult<()> {
    let n = c.do_count(p.grp.len(), 64, "rotation groups")?;
    p.grp.resize(n, RotationGroup::default());
    c.do_int(&mut p.nstrout)?;
    c.do_int(&mut p.nstsout)?;
    for g in &mut p.grp {
        c.do_int(&mut g.e_type)?;
        let mut mass_weighted = i32::from(g.mass_weighted);
        c.do_int(&mut mass_weighted)?;
        g.mass_weighted = mass_weighted != 0;
        do_ints(c, &mut g.ind, "atoms of a rotation group")?;
        c.expect(g.ind.len(), 12, "reference positions")?;
        g.x_ref.resize(g.ind.len(), [0.0; 3]);
        g.x_ref.iter_mut().try_for_each(|x| c.do_rvec(x))?;
        c.do_rvec(&mut g.input_vec)?;
        c.do_rvec(&mut g.pivot)?;
        for v in [&mut g.rate, &mut g.k, &mut g.slab_dist, &mut g.min_gaussian, &mut g.eps] {
            c.do_real(v)?;
        }
        c.do_int(&mut g.fit_type)?;
        c.do_int(&mut g.pot_angle_nstep)?;
        c.do_real(&mut g.pot_angle_step)?;
    }
    Ok(())
}

/// A group of computational electrophysiology (`t_swapGroup`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SwapGroup {
    /// Name of the group or molecule.
    pub molname: String,
    /// The atoms.
    pub ind: Vec<i32>,
    /// Molecules asked for in the compartments A and B.
    pub nmol_req: [i32; 2],
}

/// Parameters of computational electrophysiology (`t_swapcoords`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct SwapParams {
    /// The two split groups, the solvent, and the types of ions.
    pub groups: Vec<SwapGroup>,
    pub massw_split: [bool; 2],
    pub nstswap: i32,
    pub n_average: i32,
    pub threshold: f32,
    pub cyl0r: f32,
    pub cyl0u: f32,
    pub cyl0l: f32,
    pub cyl1r: f32,
    pub cyl1u: f32,
    pub cyl1l: f32,
    pub bulk_offset: [f32; 2],
}

/// `do_swapcoords_tpx`.
pub(crate) fn do_swap(c: &mut impl Codec, p: &mut SwapParams, fv: i32) -> GmxResult<()> {
    if fv < tpxv::COMP_EL_POLYATOMIC_IONS_AND_MULTIPLE_ION_TYPES {
        return Err(too_old("computational electrophysiology"));
    }
    c.do_list(&mut p.groups, 16, "swap groups", |c, g| {
        c.do_string(&mut g.molname)?;
        do_ints(c, &mut g.ind, "atoms of a swap group")?;
        g.nmol_req.iter_mut().try_for_each(|v| c.do_int(v))
    })?;
    p.massw_split.iter_mut().try_for_each(|v| c.do_bool(v))?;
    c.do_int(&mut p.nstswap)?;
    c.do_int(&mut p.n_average)?;
    for v in [
        &mut p.threshold,
        &mut p.cyl0r,
        &mut p.cyl0u,
        &mut p.cyl0l,
        &mut p.cyl1r,
        &mut p.cyl1u,
        &mut p.cyl1l,
    ] {
        c.do_real(v)?;
    }
    if fv >= tpxv::COMP_EL_WITH_SWAP_LAYER_OFFSET {
        p.bulk_offset.iter_mut().try_for_each(|v| c.do_real(v))?;
    }
    Ok(())
}
