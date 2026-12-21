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

//! The simulation parameters of a run input file (`do_inputrec` and what it calls).
//!
//! Enumerations are kept as the integers of the file, named after the upstream field;
//! typed enumerations come with the modules that interpret them. Pulling, AWH, enforced
//! rotation and computational electrophysiology are not read yet: a file that uses one of
//! them gives [`GmxError::NotImplemented`].

use super::serializer::Decoder;
use super::version::tpxv;
use gmx_core::{GmxError, GmxResult, IVec, Matrix3, RVec};

/// A value of a key-value tree (`KeyValueTreeValue`).
#[derive(Debug, Clone, PartialEq)]
#[allow(missing_docs)]
pub enum KvtValue {
    Object(KvtObject),
    Array(Vec<KvtValue>),
    String(String),
    Bool(bool),
    Char(i8),
    UChar(u8),
    Int(i32),
    Int64(i64),
    Float(f32),
    Double(f64),
}

/// An object of a key-value tree: properties in the order they were stored
/// (`KeyValueTreeObject`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct KvtObject {
    /// Key and value of each property.
    pub properties: Vec<(String, KvtValue)>,
}

impl KvtObject {
    /// The value of `key`, if present.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&KvtValue> {
        self.properties.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// The value at a path of nested objects.
    #[must_use]
    pub fn get_path(&self, path: &[&str]) -> Option<&KvtValue> {
        let (first, rest) = path.split_first()?;
        let v = self.get(first)?;
        if rest.is_empty() {
            return Some(v);
        }
        match v {
            KvtValue::Object(o) => o.get_path(rest),
            _ => None,
        }
    }
}

const KVT_MAX_DEPTH: usize = 64;

fn kvt_value(d: &mut Decoder<'_>, depth: usize) -> GmxResult<KvtValue> {
    if depth > KVT_MAX_DEPTH {
        return Err(GmxError::InvalidInput(
            "key-value tree in the run input file is nested too deeply".into(),
        ));
    }
    Ok(match d.uchar()? {
        b'O' => KvtValue::Object(kvt_object(d, depth + 1)?),
        b'A' => {
            let n = d.count_or_zero(d.uchar_size(), "key-value tree array items")?;
            let mut items = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                items.push(kvt_value(d, depth + 1)?);
            }
            KvtValue::Array(items)
        }
        b's' => KvtValue::String(d.string()?),
        b'b' => KvtValue::Bool(d.bool()?),
        b'c' => KvtValue::Char(d.uchar()? as i8),
        b'u' => KvtValue::UChar(d.uchar()?),
        b'i' => KvtValue::Int(d.int()?),
        b'l' => KvtValue::Int64(d.int64()?),
        b'f' => KvtValue::Float(d.float()?),
        b'd' => KvtValue::Double(d.double()?),
        tag => {
            return Err(GmxError::InvalidInput(format!(
                "unknown type tag {tag} in the key-value tree of the run input file"
            )));
        }
    })
}

/// `deserializeKeyValueTree`.
fn kvt_object(d: &mut Decoder<'_>, depth: usize) -> GmxResult<KvtObject> {
    let n = d.count_or_zero(d.uchar_size(), "key-value tree properties")?;
    let mut properties = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let key = d.string()?;
        properties.push((key, kvt_value(d, depth)?));
    }
    Ok(KvtObject { properties })
}

/// Number of free-energy components (`FreeEnergyPerturbationCouplingType::Count`).
pub const NUM_FEP_COMPONENTS: usize = 7;

/// Free-energy perturbation parameters (`t_lambda`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct FepVals {
    pub init_fep_state: i32,
    pub init_lambda_without_states: f64,
    pub delta_lambda: f64,
    pub n_lambda: i32,
    /// λ of every state for each component (fep, mass, coul, vdw, bonded, restraint,
    /// temperature).
    pub all_lambda: [Vec<f64>; NUM_FEP_COMPONENTS],
    pub separate_dvdl: [bool; NUM_FEP_COMPONENTS],
    pub sc_alpha: f32,
    pub sc_power: i32,
    pub sc_r_power: f32,
    pub sc_sigma: f32,
    pub sc_sigma_min: f32,
    pub sc_coul: bool,
    pub nstdhdl: i32,
    pub separate_dhdl_file: i32,
    pub dhdl_derivatives: i32,
    pub dh_hist_size: i32,
    pub dh_hist_spacing: f64,
    pub dhdl_print_energy: i32,
    pub softcore_function: i32,
    pub sc_gapsys_scale_linpoint_lj: f32,
    pub sc_gapsys_scale_linpoint_q: f32,
    pub sc_gapsys_sigma_lj: f32,
    pub lambda_neighbors: i32,
    pub lambda_start_n: i32,
    pub lambda_stop_n: i32,
}

/// Simulated tempering parameters (`t_simtemp`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct SimTempVals {
    pub scale: i32,
    pub high: f32,
    pub low: f32,
    pub temperatures: Vec<f32>,
}

/// Expanded-ensemble parameters (`t_expanded`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct ExpandedVals {
    pub init_lambda_weights: Vec<f32>,
    pub nstexpanded: i32,
    pub elmcmove: i32,
    pub elamstats: i32,
    pub lmc_repeats: i32,
    pub gibbsdeltalam: i32,
    pub lmc_forced_nstart: i32,
    pub lmc_seed: i32,
    pub mc_temp: f32,
    pub symmetrized_t_matrix: bool,
    pub nst_tij: i32,
    pub minvarmin: i32,
    pub c_range: i32,
    pub wl_scale: f32,
    pub wl_ratio: f32,
    pub init_wl_delta: f32,
    pub wl_oneovert: bool,
    pub elmceq: i32,
    pub equil_steps: i32,
    pub equil_samples: i32,
    pub equil_n_at_lam: i32,
    pub equil_wl_delta: f32,
    pub equil_ratio: f32,
    pub init_lambda_counts: Vec<f32>,
    pub init_wl_histogram_counts: Vec<f32>,
}

/// One level of multiple time stepping (`MtsLevel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MtsLevel {
    /// Bit set of force groups computed at this level.
    pub force_groups: i32,
    /// The step is this multiple of the base step.
    pub step_factor: i32,
}

/// Per-group options (`t_grpopts`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct GroupOptions {
    pub ngtc: i32,
    pub nhchainlength: i32,
    pub ngfrz: i32,
    pub ngener: i32,
    pub nrdf: Vec<f32>,
    pub ref_t: Vec<f32>,
    pub tau_t: Vec<f32>,
    pub n_freeze: Vec<IVec>,
    pub acceleration: Vec<RVec>,
    pub egp_flags: Vec<i32>,
    pub annealing: Vec<i32>,
    pub anneal_npoints: Vec<i32>,
    pub anneal_time: Vec<Vec<f32>>,
    pub anneal_temp: Vec<Vec<f32>>,
    pub ng_qm: i32,
}

/// The simulation parameters (`t_inputrec`).
#[derive(Debug, Clone, PartialEq, Default)]
#[allow(missing_docs)]
pub struct InputRec {
    pub tpx_file_version: i32,
    pub e_i: i32,
    pub nsteps: i64,
    pub init_step: i64,
    pub simulation_part: i32,
    pub use_mts: bool,
    pub mts_levels: Vec<MtsLevel>,
    pub mass_repartition_factor: f32,
    pub ensemble_temperature_setting: i32,
    pub ensemble_temperature: f32,
    pub cutoff_scheme: i32,
    pub nstlist: i32,
    pub rtpi: f32,
    pub nstcomm: i32,
    pub comm_mode: i32,
    pub nstcgsteep: i32,
    pub nbfgscorr: i32,
    pub init_t: f64,
    pub delta_t: f64,
    pub verletbuf_tol: f32,
    pub verlet_buffer_pressure_tolerance: f32,
    pub rlist: f32,
    pub use_twin_range: bool,
    pub coulombtype: i32,
    pub coulomb_modifier: i32,
    pub rcoulomb_switch: f32,
    pub rcoulomb: f32,
    pub vdwtype: i32,
    pub vdw_modifier: i32,
    pub rvdw_switch: f32,
    pub rvdw: f32,
    pub e_disp_corr: i32,
    pub epsilon_r: f32,
    pub epsilon_rf: f32,
    pub tabext: f32,
    pub implicit_solvent: bool,
    pub fourier_spacing: f32,
    pub nkx: i32,
    pub nky: i32,
    pub nkz: i32,
    pub pme_order: i32,
    pub ewald_rtol: f32,
    pub ewald_rtol_lj: f32,
    pub ewald_geometry: i32,
    pub epsilon_surface: f32,
    pub ljpme_combination_rule: i32,
    pub continuation: bool,
    pub etc: i32,
    pub print_nh_chains: bool,
    pub nsttcouple: i32,
    pub epc: i32,
    pub epct: i32,
    pub nstpcouple: i32,
    pub tau_p: f32,
    pub ref_p: Matrix3,
    pub compress: Matrix3,
    pub refcoord_scaling: i32,
    pub posres_com: Vec<RVec>,
    pub posres_com_b: Vec<RVec>,
    pub andersen_seed: i32,
    pub shake_tol: f32,
    pub efep: i32,
    pub fepvals: FepVals,
    pub sim_temp: bool,
    pub simtempvals: Option<SimTempVals>,
    pub expanded: bool,
    pub expandedvals: Option<ExpandedVals>,
    pub e_disre: i32,
    pub e_disre_weighting: i32,
    pub disre_mixed: bool,
    pub dr_fc: f32,
    pub dr_tau: f32,
    pub nstdisreout: i32,
    pub orires_fc: f32,
    pub orires_tau: f32,
    pub nstorireout: i32,
    pub em_stepsize: f32,
    pub em_tol: f32,
    pub shake_sor: bool,
    pub niter: i32,
    pub fc_stepsize: f32,
    pub e_constr_alg: i32,
    pub n_proj_order: i32,
    pub lincs_warn_angle: f32,
    pub n_lincs_iter: i32,
    pub bd_fric: f32,
    pub ld_seed: i64,
    pub deform: Matrix3,
    pub cos_accel: f32,
    pub userint: [i32; 4],
    pub userreal: [f32; 4],
    pub adress: bool,
    pub pull: bool,
    pub do_awh: bool,
    pub rot: bool,
    pub imd: bool,
    /// Atoms of the interactive MD group (`t_IMD::ind`).
    pub imd_atoms: Vec<i32>,
    pub opts: GroupOptions,
    pub use_constant_acceleration: bool,
    pub nwall: i32,
    pub wall_type: i32,
    pub wall_r_linpot: f32,
    pub wall_atomtype: [i32; 2],
    pub wall_density: [f32; 2],
    pub wall_ewald_zfac: f32,
    pub e_swap_coords: i32,
    pub qmmm: bool,
    /// Parameters of the mdrun modules and, since 2026, output control (`params`).
    pub params: KvtObject,
    /// `internalParameters`.
    pub internal_parameters: KvtObject,
    pub pbc_type: i32,
    pub periodic_mols: bool,
}

fn not_yet(what: &str) -> GmxError {
    GmxError::NotImplemented(format!("run input files with {what} are not read yet"))
}

fn bad(msg: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(msg.into())
}

fn matrix(d: &mut Decoder<'_>) -> GmxResult<Matrix3> {
    Ok([d.rvec()?, d.rvec()?, d.rvec()?])
}

/// `do_fepvals`, reading.
fn do_fepvals(d: &mut Decoder<'_>, fv: i32) -> GmxResult<FepVals> {
    let mut f =
        FepVals { init_fep_state: -1, init_lambda_without_states: -1.0, ..FepVals::default() };
    if fv >= tpxv::PRE96_VERSION79 {
        f.init_fep_state = d.int()?;
        f.init_lambda_without_states = d.double()?;
        f.delta_lambda = d.double()?;
    } else if fv >= tpxv::PRE96_VERSION59 {
        f.init_lambda_without_states = d.double()?;
        f.delta_lambda = d.double()?;
    } else {
        f.init_lambda_without_states = f64::from(d.real()?);
        f.delta_lambda = f64::from(d.real()?);
    }
    if fv >= tpxv::PRE96_VERSION79 {
        f.n_lambda = d.int()?;
        if f.n_lambda < 0 {
            return Err(bad(format!("negative number of lambda states ({})", f.n_lambda)));
        }
        for g in 0..NUM_FEP_COMPONENTS {
            if f.n_lambda > 0 {
                f.all_lambda[g] = d.double_array(f.n_lambda as usize)?;
                // Upstream stores the whole array of flags once per component.
                for flag in &mut f.separate_dvdl {
                    *flag = d.bool()?;
                }
            } else if f.init_lambda_without_states >= 0.0 {
                f.separate_dvdl[0] = true;
            }
        }
    } else if fv >= tpxv::PRE96_VERSION64 {
        f.n_lambda = d.int()?;
        if f.n_lambda < 0 {
            return Err(bad(format!("negative number of lambda states ({})", f.n_lambda)));
        }
        let fep = d.double_array(f.n_lambda as usize)?;
        if f.n_lambda > 0 {
            for g in 1..NUM_FEP_COMPONENTS {
                f.all_lambda[g] = vec![0.0; f.n_lambda as usize];
            }
        }
        f.all_lambda[0] = fep;
        if f.init_lambda_without_states >= 0.0 {
            f.separate_dvdl[0] = true;
            // Old files have one lambda vector: it applies to all components.
            for g in 1..NUM_FEP_COMPONENTS {
                f.all_lambda[g] = f.all_lambda[0].clone();
            }
        }
    } else {
        f.n_lambda = 0;
        if f.init_lambda_without_states >= 0.0 {
            f.separate_dvdl[0] = true;
        }
    }
    f.sc_alpha = d.real()?;
    f.sc_power = d.int()?;
    f.sc_r_power = if fv >= tpxv::PRE96_VERSION79 { d.real()? } else { 6.0 };
    if f.sc_r_power != 6.0 {
        return Err(bad(format!(
            "Only sc-r-power=6 is supported. Value in file is {}",
            f.sc_r_power
        )));
    }
    f.sc_sigma = d.real()?;
    f.sc_sigma_min = if fv >= tpxv::PRE96_VERSION71 { f.sc_sigma } else { 0.0 };
    f.sc_coul = if fv >= tpxv::PRE96_VERSION79 { d.bool()? } else { true };
    f.nstdhdl = if fv >= tpxv::PRE96_VERSION64 { d.int()? } else { 1 };
    if fv >= tpxv::PRE96_VERSION73 {
        f.separate_dhdl_file = d.int()?;
        f.dhdl_derivatives = d.int()?;
    }
    if fv >= tpxv::PRE96_VERSION71 {
        f.dh_hist_size = d.int()?;
        f.dh_hist_spacing = d.double()?;
    } else {
        f.dh_hist_size = 0;
        f.dh_hist_spacing = 0.1;
    }
    f.dhdl_print_energy = if fv >= tpxv::PRE96_VERSION79 { d.int()? } else { 0 };
    if fv >= tpxv::SOFTCORE_GAPSYS {
        f.softcore_function = d.int()?;
        f.sc_gapsys_scale_linpoint_lj = d.real()?;
        f.sc_gapsys_scale_linpoint_q = d.real()?;
        f.sc_gapsys_sigma_lj = d.real()?;
    } else {
        f.softcore_function = 0;
        f.sc_gapsys_scale_linpoint_lj = 0.85;
        f.sc_gapsys_scale_linpoint_q = 0.3;
        f.sc_gapsys_sigma_lj = 0.3;
    }
    f.lambda_start_n = 0;
    f.lambda_stop_n = f.n_lambda;
    if (tpxv::PRE96_VERSION83..tpxv::PRE96_VERSION90).contains(&fv) || fv >= tpxv::PRE96_VERSION92 {
        f.lambda_neighbors = d.int()?;
        if f.lambda_neighbors >= 0 && f.init_fep_state >= 0 && f.init_lambda_without_states < 0.0 {
            // Wrapping, as the result of the overflow of absurd values is not used.
            f.lambda_start_n = f.init_fep_state.wrapping_sub(f.lambda_neighbors).max(0);
            f.lambda_stop_n = f.init_fep_state.wrapping_add(f.lambda_neighbors).wrapping_add(1);
            if f.lambda_stop_n >= f.n_lambda {
                f.lambda_stop_n = f.n_lambda;
            }
        }
    }
    Ok(f)
}

/// `do_expandedvals`, reading.
fn do_expandedvals(d: &mut Decoder<'_>, fep: &mut FepVals, fv: i32) -> GmxResult<ExpandedVals> {
    let mut e = ExpandedVals::default();
    let n = fep.n_lambda as usize;
    fep.lambda_start_n = 0;
    fep.lambda_stop_n = fep.n_lambda;
    if fv >= tpxv::PRE96_VERSION79 {
        if n > 0 {
            e.init_lambda_weights = d.real_array(n)?;
            if fv < tpxv::INPUT_HISTOGRAM_COUNTS {
                d.bool()?;
            }
        }
        e.nstexpanded = d.int()?;
        e.elmcmove = d.int()?;
        e.elamstats = d.int()?;
        e.lmc_repeats = d.int()?;
        e.gibbsdeltalam = d.int()?;
        e.lmc_forced_nstart = d.int()?;
        e.lmc_seed = d.int()?;
        e.mc_temp = d.real()?;
        e.symmetrized_t_matrix = d.bool()?;
        e.nst_tij = d.int()?;
        e.minvarmin = d.int()?;
        e.c_range = d.int()?;
        e.wl_scale = d.real()?;
        e.wl_ratio = d.real()?;
        e.init_wl_delta = d.real()?;
        e.wl_oneovert = d.bool()?;
        e.elmceq = d.int()?;
        e.equil_steps = d.int()?;
        e.equil_samples = d.int()?;
        e.equil_n_at_lam = d.int()?;
        e.equil_wl_delta = d.real()?;
        e.equil_ratio = d.real()?;
    }
    if fv >= tpxv::INPUT_HISTOGRAM_COUNTS {
        if n > 0 {
            e.init_lambda_counts = d.real_array(n)?;
            e.init_wl_histogram_counts = d.real_array(n)?;
        }
    } else {
        e.init_lambda_counts = vec![0.0; n];
        e.init_wl_histogram_counts = vec![0.0; n];
    }
    Ok(e)
}

/// `do_legacy_efield`: the electric field of old files as the key-value tree newer
/// files store.
fn do_legacy_efield(d: &mut Decoder<'_>) -> GmxResult<KvtObject> {
    let mut efield = KvtObject::default();
    for dim in ["x", "y", "z"] {
        let n = d.int()?;
        let nt = d.int()?;
        let n = d.check_count(i64::from(n), 8, "electric field terms")?;
        let nt = d.check_count(i64::from(nt), 8, "electric field terms")?;
        let aa = d.real_array(n)?;
        let phi = d.real_array(n)?;
        let at = d.real_array(nt)?;
        let phit = d.real_array(nt)?;
        if n > 0 {
            if n > 1 || nt > 1 {
                return Err(bad(
                    "Can not handle tpr files with more than one electric field term per direction.",
                ));
            }
            // With no time-dependent term upstream reads the zero it allocated.
            let first = |v: &[f32]| KvtValue::Float(v.first().copied().unwrap_or(0.0));
            efield.properties.push((
                dim.to_owned(),
                KvtValue::Object(KvtObject {
                    properties: vec![
                        ("E0".into(), first(&aa)),
                        ("omega".into(), first(&at)),
                        ("t0".into(), first(&phi)),
                        ("sigma".into(), first(&phit)),
                    ],
                }),
            ));
        }
    }
    Ok(KvtObject { properties: vec![("electric-field".into(), KvtValue::Object(efield))] })
}

/// `do_inputrec`, reading.
#[allow(clippy::too_many_lines)]
pub(crate) fn do_inputrec(d: &mut Decoder<'_>, fv: i32) -> GmxResult<InputRec> {
    let mut ir = InputRec { tpx_file_version: fv, ..InputRec::default() };
    let old_output_control = fv < tpxv::OUTPUT_CONTROL_IN_KEY_VALUE_TREE;
    let mut output_control = KvtObject::default();
    let mut params = KvtObject::default();

    ir.e_i = d.int()?;
    if fv >= tpxv::PRE96_VERSION62 {
        ir.nsteps = d.int64()?;
        ir.init_step = d.int64()?;
    } else {
        ir.nsteps = i64::from(d.int()?);
        ir.init_step = i64::from(d.int()?);
    }
    ir.simulation_part = d.int()?;
    if fv >= tpxv::MTS {
        ir.use_mts = d.bool()?;
        if ir.use_mts {
            let n = d.count(8, "multiple time stepping levels")?;
            for _ in 0..n {
                let force_groups = d.int()?;
                ir.mts_levels.push(MtsLevel { force_groups, step_factor: d.int()? });
            }
        }
    }
    ir.mass_repartition_factor = if fv >= tpxv::MASS_REPARTITIONING { d.real()? } else { 1.0 };
    if fv >= tpxv::ENSEMBLE_TEMPERATURE {
        ir.ensemble_temperature_setting = d.int()?;
        ir.ensemble_temperature = d.real()?;
    }
    let mut nstcalcenergy = 1;
    if old_output_control {
        if fv >= tpxv::PRE96_VERSION67 {
            nstcalcenergy = d.int()?;
        }
        output_control.properties.push(("nstcalcenergy".into(), KvtValue::Int(nstcalcenergy)));
    }
    if fv >= tpxv::PRE96_VERSION81 {
        ir.cutoff_scheme = d.int()?;
        if fv < tpxv::PRE96_VERSION94 {
            // The two schemes swapped numbers; 0 is Verlet now.
            ir.cutoff_scheme = match ir.cutoff_scheme {
                1 => 0,
                0 => 1,
                other => return Err(bad(format!("Unhandled cutoff scheme type {other}"))),
            };
        }
    } else {
        ir.cutoff_scheme = 1;
    }
    d.int()?; // ns_type
    ir.nstlist = d.int()?;
    d.int()?; // ndelta
    ir.rtpi = d.real()?;
    ir.nstcomm = d.int()?;
    ir.comm_mode = d.int()?;
    if fv < tpxv::REMOVE_OBSOLETE_PARAMETERS1 {
        d.int()?;
    }
    ir.nstcgsteep = d.int()?;
    ir.nbfgscorr = d.int()?;
    if old_output_control {
        for key in ["nstlog", "nstxout", "nstvout", "nstfout", "nstenergy", "nstxout-compressed"] {
            output_control.properties.push((key.into(), KvtValue::Int(d.int()?)));
        }
    }
    if fv >= tpxv::PRE96_VERSION59 {
        ir.init_t = d.double()?;
        ir.delta_t = d.double()?;
    } else {
        ir.init_t = f64::from(d.real()?);
        ir.delta_t = f64::from(d.real()?);
    }
    if old_output_control {
        output_control
            .properties
            .push(("x-compression-precision".into(), KvtValue::Float(d.real()?)));
    }
    ir.verletbuf_tol = if fv >= tpxv::PRE96_VERSION81 { d.real()? } else { 0.0 };
    ir.verlet_buffer_pressure_tolerance =
        if fv >= tpxv::VERLET_BUFFER_PRESSURE_TOL { d.real()? } else { -1.0 };
    ir.rlist = d.real()?;
    if fv >= tpxv::PRE96_VERSION67 && fv < tpxv::REMOVE_TWIN_RANGE {
        let rlistlong = d.real()?;
        ir.use_twin_range = ir.rlist > 0.0 && (rlistlong == 0.0 || rlistlong > ir.rlist);
    }
    if fv >= tpxv::PRE96_VERSION82 && fv != tpxv::PRE96_VERSION90 {
        d.int()?; // nstcalclr
    }
    // 0 is CutoffScheme::Verlet, 1 InteractionModifiers::PotShift, 2 ::None.
    let default_modifier = if ir.cutoff_scheme == 0 { 1 } else { 2 };
    ir.coulombtype = d.int()?;
    ir.coulomb_modifier = if fv >= tpxv::PRE96_VERSION81 { d.int()? } else { default_modifier };
    ir.rcoulomb_switch = d.real()?;
    ir.rcoulomb = d.real()?;
    ir.vdwtype = d.int()?;
    ir.vdw_modifier = if fv >= tpxv::PRE96_VERSION81 { d.int()? } else { default_modifier };
    ir.rvdw_switch = d.real()?;
    ir.rvdw = d.real()?;
    ir.e_disp_corr = d.int()?;
    ir.epsilon_r = d.real()?;
    ir.epsilon_rf = d.real()?;
    ir.tabext = d.real()?;
    if fv < tpxv::REMOVE_IMPLICIT_SOLVATION {
        d.int()?;
        d.int()?;
        d.real()?;
        d.real()?;
        ir.implicit_solvent = d.int()? > 0;
        for _ in 0..4 {
            d.real()?;
        }
        if fv >= tpxv::PRE96_VERSION60 {
            d.real()?;
            d.int()?;
        }
        d.real()?;
    }
    ir.fourier_spacing = if fv >= tpxv::PRE96_VERSION81 { d.real()? } else { 0.0 };
    ir.nkx = d.int()?;
    ir.nky = d.int()?;
    ir.nkz = d.int()?;
    ir.pme_order = d.int()?;
    ir.ewald_rtol = d.real()?;
    ir.ewald_rtol_lj = if fv >= tpxv::PRE96_VERSION93 { d.real()? } else { ir.ewald_rtol };
    ir.ewald_geometry = d.int()?;
    ir.epsilon_surface = d.real()?;
    if fv < tpxv::REMOVE_OBSOLETE_PARAMETERS1 {
        d.bool()?;
    }
    if fv >= tpxv::PRE96_VERSION93 {
        ir.ljpme_combination_rule = d.int()?;
    }
    ir.continuation = d.bool()?;
    ir.etc = d.int()?;
    if fv >= tpxv::PRE96_VERSION79 {
        ir.print_nh_chains = d.bool()?;
    }
    ir.nsttcouple = if fv >= tpxv::PRE96_VERSION71 { d.int()? } else { nstcalcenergy };
    ir.epc = d.int()?;
    ir.epct = d.int()?;
    ir.nstpcouple = if fv >= tpxv::PRE96_VERSION71 { d.int()? } else { nstcalcenergy };
    ir.tau_p = d.real()?;
    ir.ref_p = matrix(d)?;
    ir.compress = matrix(d)?;
    ir.refcoord_scaling = d.int()?;
    let num_posres_com = if fv >= tpxv::REF_SCALE_MULTIPLE_COMS {
        d.count(24, "position restraint centres")?
    } else {
        1
    };
    ir.posres_com = d.rvec_array(num_posres_com)?;
    ir.posres_com_b = d.rvec_array(num_posres_com)?;
    if fv < tpxv::PRE96_VERSION79 {
        ir.andersen_seed = d.int()?;
    }
    ir.shake_tol = d.real()?;
    ir.efep = d.int()?;
    ir.fepvals = do_fepvals(d, fv)?;
    if fv >= tpxv::PRE96_VERSION79 {
        ir.sim_temp = d.bool()?;
    }
    if ir.sim_temp {
        // do_simtempvals
        let mut s = SimTempVals::default();
        if fv >= tpxv::PRE96_VERSION79 {
            s.scale = d.int()?;
            s.high = d.real()?;
            s.low = d.real()?;
            if ir.fepvals.n_lambda > 0 {
                s.temperatures = d.real_array(ir.fepvals.n_lambda as usize)?;
            }
        }
        ir.simtempvals = Some(s);
    }
    if fv >= tpxv::PRE96_VERSION79 {
        ir.expanded = d.bool()?;
    }
    if ir.expanded {
        ir.expandedvals = Some(do_expandedvals(d, &mut ir.fepvals, fv)?);
    }
    ir.e_disre = d.int()?;
    ir.e_disre_weighting = d.int()?;
    ir.disre_mixed = d.bool()?;
    ir.dr_fc = d.real()?;
    ir.dr_tau = d.real()?;
    ir.nstdisreout = d.int()?;
    ir.orires_fc = d.real()?;
    ir.orires_tau = d.real()?;
    ir.nstorireout = d.int()?;
    if fv < tpxv::PRE96_VERSION79 {
        d.real()?;
    }
    ir.em_stepsize = d.real()?;
    ir.em_tol = d.real()?;
    ir.shake_sor = d.bool()?;
    ir.niter = d.int()?;
    ir.fc_stepsize = d.real()?;
    ir.e_constr_alg = d.int()?;
    ir.n_proj_order = d.int()?;
    ir.lincs_warn_angle = d.real()?;
    ir.n_lincs_iter = d.int()?;
    ir.bd_fric = d.real()?;
    ir.ld_seed = if fv >= tpxv::USE64_BIT_RANDOM_SEED { d.int64()? } else { i64::from(d.int()?) };
    ir.deform = matrix(d)?;
    ir.cos_accel = d.real()?;
    for v in &mut ir.userint {
        *v = d.int()?;
    }
    for v in &mut ir.userreal {
        *v = d.real()?;
    }
    // AdResS is no longer supported; its parameters are read and dropped.
    if fv >= tpxv::PRE96_VERSION77 && fv < tpxv::REMOVE_ADRESS {
        ir.adress = d.bool()?;
        if ir.adress {
            d.int()?;
            d.real()?;
            d.real()?;
            d.real()?;
            d.int()?;
            d.int()?;
            d.rvec()?;
            let num_tf_groups = d.int()?;
            d.real()?;
            let num_energy_groups = d.int()?;
            d.int()?;
            if num_tf_groups > 0 {
                d.int_array(num_tf_groups as usize)?;
            }
            if num_energy_groups > 0 {
                d.int_array(num_energy_groups as usize)?;
            }
        }
    }
    if fv >= tpxv::PULL_COORD_TYPE_GEOM {
        ir.pull = d.bool()?;
    } else {
        // 0 was "no pulling" in the old enumeration.
        ir.pull = d.int()? != 0;
    }
    if ir.pull {
        return Err(not_yet("pulling"));
    }
    if fv >= tpxv::ACCELERATED_WEIGHT_HISTOGRAM {
        ir.do_awh = d.bool()?;
        if ir.do_awh {
            return Err(not_yet("the accelerated weight histogram method"));
        }
    }
    if fv >= tpxv::PRE96_VERSION74 {
        ir.rot = d.bool()?;
        if ir.rot {
            return Err(not_yet("enforced rotation"));
        }
    }
    if fv >= tpxv::INTERACTIVE_MOLECULAR_DYNAMICS {
        ir.imd = d.bool()?;
        if ir.imd {
            let nat = d.count(4, "interactive MD atoms")?;
            ir.imd_atoms = d.int_array(nat)?;
        }
    }
    let o = &mut ir.opts;
    o.ngtc = d.int()?;
    o.nhchainlength = if fv >= tpxv::PRE96_VERSION69 { d.int()? } else { 1 };
    let mut num_acceleration = 0;
    if !(tpxv::REMOVED_CONSTANT_ACCELERATION..tpxv::READDED_CONSTANT_ACCELERATION).contains(&fv) {
        num_acceleration = d.count(12, "acceleration groups")?;
    }
    o.ngfrz = d.int()?;
    o.ngener = d.int()?;
    let ngtc = d.check_count(i64::from(o.ngtc), 4, "temperature coupling groups")?;
    let ngfrz = d.check_count(i64::from(o.ngfrz), 12, "freeze groups")?;
    let ngener = usize::try_from(o.ngener)
        .map_err(|_| bad(format!("negative number of energy groups ({})", o.ngener)))?;
    let negp = ngener.checked_mul(ngener).ok_or_else(|| bad("too many energy groups"))?;
    o.nrdf = d.real_array(ngtc)?;
    o.ref_t = d.real_array(ngtc)?;
    o.tau_t = d.real_array(ngtc)?;
    d.check_count(ngfrz as i64, 12, "freeze groups")?;
    for _ in 0..ngfrz {
        o.n_freeze.push([d.int()?, d.int()?, d.int()?]);
    }
    o.acceleration = d.rvec_array(num_acceleration)?;
    ir.use_constant_acceleration =
        ir.opts.acceleration.iter().any(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2] != 0.0);
    let o = &mut ir.opts;
    o.egp_flags = d.int_array(negp)?;
    o.annealing = d.int_array(ngtc)?;
    o.anneal_npoints = d.int_array(ngtc)?;
    for j in 0..ngtc {
        let k = d.check_count(i64::from(o.anneal_npoints[j]), 8, "annealing points")?;
        o.anneal_time.push(d.real_array(k)?);
        o.anneal_temp.push(d.real_array(k)?);
    }
    ir.nwall = d.int()?;
    ir.wall_type = d.int()?;
    ir.wall_r_linpot = d.real()?;
    ir.wall_atomtype = [d.int()?, d.int()?];
    ir.wall_density = [d.real()?, d.real()?];
    ir.wall_ewald_zfac = d.real()?;
    if old_output_control {
        params.properties.push(("output-control".into(), KvtValue::Object(output_control)));
    }
    if fv < tpxv::GENERIC_PARAMS_FOR_ELECTRIC_FIELD {
        params.properties.push(("applied-forces".into(), KvtValue::Object(do_legacy_efield(d)?)));
    }
    if fv >= tpxv::COMPUTATIONAL_ELECTROPHYSIOLOGY {
        ir.e_swap_coords = d.int()?;
        if ir.e_swap_coords != 0 {
            return Err(not_yet("computational electrophysiology"));
        }
    }
    // QM/MM: only the flag and the group count are kept.
    ir.qmmm = d.bool()?;
    d.int()?;
    d.real()?;
    ir.opts.ng_qm = d.int()?;
    if ir.opts.ng_qm > 0 && ir.qmmm {
        let n = d.check_count(i64::from(ir.opts.ng_qm), 4, "QM groups")?;
        d.int_array(4 * n)?;
        for _ in 0..n {
            d.bool()?;
        }
        d.int_array(2 * n)?;
        d.real_array(2 * n)?;
        d.int_array(3 * n)?;
    }
    if fv >= tpxv::GENERIC_PARAMS_FOR_ELECTRIC_FIELD {
        // mergeObject: the stored properties follow the ones built above, in the order of
        // their keys (upstream walks a std::map), not in the order of the file.
        let mut stored = kvt_object(d, 0)?;
        stored.properties.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        for (key, value) in stored.properties {
            if params.get(&key).is_some() {
                return Err(bad(format!(
                    "the run input file stores the parameter group '{key}' twice"
                )));
            }
            params.properties.push((key, value));
        }
    }
    ir.params = params;
    if fv >= tpxv::GENERIC_INTERNAL_PARAMETERS {
        ir.internal_parameters = kvt_object(d, 0)?;
    }
    if fv < tpxv::ENSEMBLE_TEMPERATURE {
        // doSimulatedAnnealing, integratorHasReferenceTemperature
        let annealing = ir.opts.annealing.iter().any(|&a| a != 0);
        let has_reference_temperature = ir.etc != 0 || matches!(ir.e_i, 9 | 3 | 7 | 8);
        ir.ensemble_temperature_setting = if annealing || ir.sim_temp {
            2 // Variable
        } else if has_reference_temperature {
            1 // Constant
        } else {
            0 // NotAvailable
        };
        ir.ensemble_temperature = if ir.ensemble_temperature_setting == 1 {
            // Upstream reads ref_t[0] also when there is no coupling group.
            ir.opts.ref_t.first().copied().ok_or_else(|| {
                bad("a reference temperature is needed but the run input file has no temperature coupling group")
            })?
        } else {
            -1.0
        };
    }
    Ok(ir)
}
