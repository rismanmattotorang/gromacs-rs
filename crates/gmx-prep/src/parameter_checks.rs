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
// Ported from: src/gromacs/gmxpreprocess/readir.cpp @ ee69e670
//! Whether the run parameters go together (`check_ir`), before anything is known of the atoms.
//!
//! Some parameters are changed here: old names for a method, intervals that must be a multiple
//! of another one, and what does not apply to the integrator. `checkMtsRequirements` comes from
//! `mdtypes/multipletimestepping.cpp`, `ir_optimal_nstpcouple` and the questions about the
//! interactions from `mdtypes/inputrec.cpp`, and the check of the density fitting from
//! `applied_forces/densityfitting/densityfittingoptions.cpp`.
//!
//! # Differences from GROMACS
//! * After an error in the set-up of multiple time stepping, GROMACS divides by a factor of 0
//!   or uses the last level of an empty list when there is pressure coupling; here the check is
//!   left out.
//! * `pbc = unset` ends GROMACS with an assertion; here it is an error.
//! * The step at which λ reaches the end of its range is not defined if it does not fit 64 bits,
//!   or with a single λ state and `init-lambda-state = 0`. Here it is the nearest number that
//!   fits, and 0 for that state.

use std::path::Path;

use gmx_core::{GmxError, GmxResult};
use gmx_io::ctext::{fmt_f, format_exp};
use gmx_io::kvt::{KvtObject, KvtValue};
use gmx_io::tpr::{ExpandedVals, FepVals, InputRec};

use crate::bonds_to_constraints::BondConstraints;
use crate::mdp::general;
use crate::run_parameters::{
    BAROSTATS, COULOMB_TYPES, EXPANDED, INTEGRATORS, LAMBDAS, MODIFIERS, PBC_TYPES, PRESSURE_TYPES,
    PreparationOptions, RunParameters, TEMPERATURE, THERMOSTATS, VDW_TYPES, is_dynamics,
};
use crate::warnings::Warnings;

pub(crate) mod integrator {
    pub(crate) const MD: i32 = 0;
    pub(crate) const STEEP: i32 = 1;
    pub(crate) const CG: i32 = 2;
    pub(crate) const BD: i32 = 3;
    pub(crate) const LBFGS: i32 = 6;
    pub(crate) const TPI: i32 = 7;
    pub(crate) const TPIC: i32 = 8;
    pub(crate) const SD: i32 = 9;
    pub(crate) const VV: i32 = 10;
    pub(crate) const VVAK: i32 = 11;
    pub(crate) const MIMIC: i32 = 12;
}
pub(crate) mod coulomb {
    pub(crate) const CUT: i32 = 0;
    pub(crate) const RF: i32 = 1;
    pub(crate) const GRF: i32 = 2;
    pub(crate) const PME: i32 = 3;
    pub(crate) const EWALD: i32 = 4;
    pub(crate) const P3M: i32 = 5;
    pub(crate) const POISSON: i32 = 6;
    pub(crate) const SWITCH: i32 = 7;
    pub(crate) const SHIFT: i32 = 8;
    pub(crate) const USER: i32 = 9;
    pub(crate) const GB: i32 = 10;
    pub(crate) const RF_NEC: i32 = 11;
    pub(crate) const PME_USER: i32 = 13;
    pub(crate) const PME_SWITCH: i32 = 14;
    pub(crate) const PME_USER_SWITCH: i32 = 15;
    pub(crate) const RF_ZERO: i32 = 16;
    pub(crate) const FMM: i32 = 17;
}
pub(crate) mod vdw {
    pub(crate) const CUT: i32 = 0;
    pub(crate) const SWITCH: i32 = 1;
    pub(crate) const SHIFT: i32 = 2;
    pub(crate) const USER: i32 = 3;
    pub(crate) const PME: i32 = 5;
}
pub(crate) mod modifier {
    pub(crate) const SHIFT_VERLET: i32 = 0;
    pub(crate) const SHIFT: i32 = 1;
    pub(crate) const NONE: i32 = 2;
    pub(crate) const SWITCH: i32 = 3;
    pub(crate) const FORCE_SWITCH: i32 = 5;
}
pub(crate) mod thermostat {
    pub(crate) const NO: i32 = 0;
    pub(crate) const BERENDSEN: i32 = 1;
    pub(crate) const NOSE_HOOVER: i32 = 2;
    pub(crate) const YES: i32 = 3;
    pub(crate) const ANDERSEN: i32 = 4;
    pub(crate) const ANDERSEN_MASSIVE: i32 = 5;
}
pub(crate) mod barostat {
    pub(crate) const NO: i32 = 0;
    pub(crate) const BERENDSEN: i32 = 1;
    pub(crate) const PARRINELLO_RAHMAN: i32 = 2;
    pub(crate) const ISOTROPIC: i32 = 3;
    pub(crate) const MTTK: i32 = 4;
    pub(crate) const C_RESCALE: i32 = 5;
}
pub(crate) mod pbc {
    pub(crate) const XYZ: i32 = 0;
    pub(crate) const NO: i32 = 1;
    pub(crate) const XY: i32 = 2;
    pub(crate) const SCREW: i32 = 3;
}
pub(crate) mod com_mode {
    pub(crate) const ANGULAR: i32 = 1;
    pub(crate) const NONE: i32 = 2;
    pub(crate) const LINEAR_ACCELERATION: i32 = 3;
}
const COUL_LAMBDAS: usize = 2;
const VDW_LAMBDAS: usize = 3;
const GAPSYS: i32 = 1;
const ANISOTROPIC: i32 = 2;
const EWALD_GEOMETRIES: [&str; 2] = ["3d", "3dc"];
const THREE_DC: i32 = 1;
/// `LambdaWeightWillReachEquilibrium`
const EQUILIBRIUM: [&str; 7] =
    ["no", "yes", "wl-delta", "number-all-lambda", "number-steps", "number-samples", "count-ratio"];
const WL_DELTA: i32 = 2;
const NUM_AT_LAMBDA: i32 = 3;
const STEPS: i32 = 4;
const SAMPLES: i32 = 5;
const RATIO: i32 = 6;
/// `verlet_buffer_ratio_nodynamics`
pub(crate) const BUFFER_WITHOUT_DYNAMICS: f32 = 0.05;
/// `c_defaultNstPCouple` and `c_defaultNstTCouple`
pub(crate) const COUPLING_INTERVAL: i32 = 100;

/// `usingRF`
pub(crate) fn is_reaction_field(coulomb: i32) -> bool {
    matches!(coulomb, coulomb::RF | coulomb::GRF | coulomb::RF_NEC | coulomb::RF_ZERO)
}

/// `usingPme`
pub(crate) fn is_pme(coulomb: i32) -> bool {
    use coulomb::{P3M, PME, PME_SWITCH, PME_USER, PME_USER_SWITCH};
    matches!(coulomb, PME | PME_SWITCH | PME_USER | PME_USER_SWITCH | P3M)
}

/// `usingFullElectrostatics`
pub(crate) fn is_full_electrostatics(coulomb: i32) -> bool {
    is_pme(coulomb) || matches!(coulomb, coulomb::EWALD | coulomb::POISSON | coulomb::FMM)
}

/// `EI_SD`
pub(crate) fn is_stochastic(integrator: i32) -> bool {
    integrator == integrator::SD
}

/// `EI_VV`
pub(crate) fn is_velocity_verlet(integrator: i32) -> bool {
    matches!(integrator, integrator::VV | integrator::VVAK)
}

/// `EI_TPI`
pub(crate) fn is_insertion(integrator: i32) -> bool {
    matches!(integrator, integrator::TPI | integrator::TPIC)
}

/// `EI_MD`
pub(crate) fn is_molecular_dynamics(integrator: i32) -> bool {
    integrator == integrator::MD
        || integrator == integrator::MIMIC
        || is_velocity_verlet(integrator)
}

/// `EI_STATE_VELOCITY`
pub(crate) fn has_velocities(integrator: i32) -> bool {
    is_molecular_dynamics(integrator) || is_stochastic(integrator)
}

/// `ETC_ANDERSEN`
pub(crate) fn is_andersen(thermostat: i32) -> bool {
    matches!(thermostat, thermostat::ANDERSEN | thermostat::ANDERSEN_MASSIVE)
}

/// `integratorHasReferenceTemperature`
pub(crate) fn has_reference_temperature(ir: &InputRec) -> bool {
    ir.etc != thermostat::NO
        || is_stochastic(ir.e_i)
        || ir.e_i == integrator::BD
        || is_insertion(ir.e_i)
}

/// `inputrec2nboundeddim`
pub(crate) fn bounded_dimensions(ir: &InputRec) -> i32 {
    match ir.pbc_type {
        pbc::XY if ir.nwall == 2 => 3,
        pbc::XYZ | pbc::SCREW => 3,
        pbc::XY => 2,
        _ => 0,
    }
}

/// `ir_haveBoxDeformation`
pub(crate) fn deforms_box(ir: &InputRec) -> bool {
    ir.deform.iter().flatten().any(|v| *v != 0.0)
}

/// `ir_coulomb_switched`
fn coulomb_switched(ir: &InputRec) -> bool {
    use coulomb::{PME_SWITCH, PME_USER_SWITCH, SHIFT, SWITCH};
    matches!(ir.coulombtype, SWITCH | SHIFT | PME_SWITCH | PME_USER_SWITCH)
        || matches!(ir.coulomb_modifier, modifier::SWITCH | modifier::FORCE_SWITCH)
}

/// `ir_vdw_switched`
pub(crate) fn vdw_switched(ir: &InputRec) -> bool {
    matches!(ir.vdwtype, vdw::SWITCH | vdw::SHIFT)
        || matches!(ir.vdw_modifier, modifier::SWITCH | modifier::FORCE_SWITCH)
}

/// `pcouple_min_integration_steps`
fn barostat_steps(barostat: i32) -> i32 {
    match barostat {
        barostat::BERENDSEN | barostat::C_RESCALE | barostat::ISOTROPIC => 25,
        barostat::PARRINELLO_RAHMAN | barostat::MTTK => 200,
        _ => 0,
    }
}

/// The largest number not above `n` that divides the default interval, at least 1.
pub(crate) fn nice_interval(n: i32) -> i32 {
    let mut n = n.clamp(1, COUPLING_INTERVAL);
    while COUPLING_INTERVAL % n != 0 {
        n -= 1;
    }
    n
}

/// The factor between the levels of multiple time stepping, if it is used and can be divided by.
fn slow_factor(ir: &InputRec) -> Option<i32> {
    ir.mts_levels.last().map(|l| l.step_factor).filter(|f| ir.use_mts && *f != 0)
}

/// `ir_optimal_nstpcouple`
fn pressure_coupling_interval(ir: &InputRec) -> i32 {
    let steps = barostat_steps(ir.epc);
    let slow = slow_factor(ir);
    let n = if steps == 0
        || f64::from(COUPLING_INTERVAL) * ir.delta_t <= f64::from(ir.tau_p / steps as f32)
    {
        COUPLING_INTERVAL
    } else {
        let n = (f64::from(ir.tau_p) / (ir.delta_t * f64::from(steps)) + 0.001) as i32;
        // Without multiple time stepping, a number that divides others well.
        slow.map_or_else(|| nice_interval(n), |slow| n.max(slow))
    };
    slow.map_or(n, |slow| n - n.wrapping_rem(slow))
}

/// How often what is written (`OutputControl`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(missing_docs)]
pub struct OutputControl {
    pub nstlog: i32,
    pub nstxout: i32,
    pub nstvout: i32,
    pub nstfout: i32,
    pub nstenergy: i32,
    pub nstxout_compressed: i32,
    pub x_compression_precision: f32,
    pub nstcalcenergy: i32,
}

impl OutputControl {
    /// From the section `output-control` of the parameters of the modules.
    pub(crate) fn of(params: &KvtObject) -> GmxResult<Self> {
        let value = |name: &str| {
            params
                .get_path(&["output-control", name])
                .ok_or_else(|| GmxError::InvalidInput(format!("no parameter {name}")))
        };
        let int = |name: &str| match value(name)? {
            KvtValue::Int(v) => Ok(*v),
            _ => Err(GmxError::InvalidInput(format!("{name} is no integer"))),
        };
        Ok(Self {
            nstlog: int("nstlog")?,
            nstxout: int("nstxout")?,
            nstvout: int("nstvout")?,
            nstfout: int("nstfout")?,
            nstenergy: int("nstenergy")?,
            nstxout_compressed: int("nstxout-compressed")?,
            x_compression_precision: match value("x-compression-precision")? {
                KvtValue::Float(v) => *v,
                KvtValue::Double(v) => *v as f32,
                _ => 0.0,
            },
            nstcalcenergy: int("nstcalcenergy")?,
        })
    }

    /// Puts the section into the parameters, at the end and without the names of groups, as
    /// `gmx_grompp` does.
    pub(crate) fn store(&self, params: &mut KvtObject) {
        let int = |name: &str, v| (name.to_owned(), KvtValue::Int(v));
        params.properties.retain(|(key, _)| key != "output-control");
        let properties = vec![
            int("nstlog", self.nstlog),
            int("nstxout", self.nstxout),
            int("nstvout", self.nstvout),
            int("nstfout", self.nstfout),
            int("nstenergy", self.nstenergy),
            int("nstxout-compressed", self.nstxout_compressed),
            ("x-compression-precision".to_owned(), KvtValue::Float(self.x_compression_precision)),
            int("nstcalcenergy", self.nstcalcenergy),
        ];
        params
            .properties
            .push(("output-control".to_owned(), KvtValue::Object(KvtObject { properties })));
    }
}

/// `check_nst`: rounds `*p` up to a multiple of `nst`.
fn round_up(w: &mut Warnings, name_nst: &str, nst: i32, name: &str, p: &mut i32) {
    if *p > 0 && *p % nst != 0 {
        *p = (*p / nst + 1).wrapping_mul(nst);
        w.warning(format!("{name} should be a multiple of {name_nst}, changing {name} to {p}\n"));
    }
}

fn name<'a>(names: &[&'a str], value: i32) -> &'a str {
    usize::try_from(value).ok().and_then(|i| names.get(i)).copied().unwrap_or("undefined")
}

fn real(v: f32) -> String {
    general(f64::from(v))
}

/// Checks the parameters that were read, and changes some of them. Whether there were errors
/// is seen in `w`.
///
/// # Errors
/// What ends GROMACS at once: the cut-off scheme `group` and `AdResS`.
pub fn check(run: &mut RunParameters, file: &Path, w: &mut Warnings) -> GmxResult<()> {
    w.set_position(file, None);
    let output = OutputControl::of(&run.input.params)?;
    if name(&PBC_TYPES, run.input.pbc_type) == "unset" {
        return Err(w.end("The periodic boundary conditions are not set"));
    }
    let mut c = Checker { ir: &mut run.input, options: &run.options, output, w };
    if is_dynamics(c.ir.e_i) && c.ir.delta_t <= 0.0 {
        c.w.error("dt should be larger than 0");
    }
    c.multiple_time_steps();
    c.cutoffs()?;
    c.integrator();
    if is_dynamics(c.ir.e_i) {
        c.intervals();
    }
    c.continuation();
    c.simulated_tempering();
    c.free_energy();
    c.expanded_ensemble();
    c.periodicity();
    c.center_of_mass();
    c.temperature_coupling();
    c.pressure_coupling();
    c.electrostatics();
    c.interactions();
    c.unsupported()?;
    c.deformation();
    let output = c.output;
    output.store(&mut run.input.params);
    Ok(())
}

struct Checker<'a> {
    ir: &'a mut InputRec,
    options: &'a PreparationOptions,
    output: OutputControl,
    w: &'a mut Warnings,
}

impl Checker<'_> {
    /// `CHECK`: an error if `wrong`.
    fn check(&mut self, wrong: bool, text: impl Into<String>) {
        if wrong {
            self.w.error(text);
        }
    }

    /// `checkMtsRequirements`
    fn multiple_time_steps(&mut self) {
        let &[_, slow] = self.ir.mts_levels.as_slice() else { return };
        if !self.ir.use_mts || slow.step_factor <= 1 {
            return;
        }
        let (long_range, nonbonded) = (1, 2);
        if self.ir.e_i != integrator::MD {
            self.w.error("Multiple time stepping is only supported with integrator md");
        }
        let full = is_full_electrostatics(self.ir.coulombtype) || self.ir.vdwtype == vdw::PME;
        self.check(
            full && slow.force_groups & long_range == 0,
            "With long-range electrostatics and/or LJ treatment, the long-range part has to be \
             part of the mts-level2-forces",
        );
        let o = self.output;
        let mut intervals = Vec::new();
        if o.nstcalcenergy > 0 {
            intervals.push(("nstcalcenergy", o.nstcalcenergy));
        }
        intervals.extend([
            ("nstenergy", o.nstenergy),
            ("nstlog", o.nstlog),
            ("nstfout", o.nstfout),
        ]);
        if self.ir.efep != 0 {
            intervals.push(("nstdhdl", self.ir.fepvals.nstdhdl));
        }
        if slow.force_groups & nonbonded != 0 {
            intervals.push(("nstlist", self.ir.nstlist));
        }
        for (name, value) in intervals {
            self.check(
                value % slow.step_factor != 0,
                format!(
                    "With MTS, {name} = {value} should be a multiple of mts-factor = {}",
                    slow.step_factor
                ),
            );
        }
    }

    fn cutoffs(&mut self) -> GmxResult<()> {
        let ir = &*self.ir;
        let (rcoulomb, rvdw, rlist, nstlist) = (ir.rcoulomb, ir.rvdw, ir.rlist, ir.nstlist);
        let verlet = ir.cutoff_scheme == 0;
        let tolerance = ir.verletbuf_tol;
        self.check(
            ir.coulombtype == coulomb::RF_NEC,
            format!(
                "{} electrostatics is no longer supported",
                name(&COULOMB_TYPES, coulomb::RF_NEC)
            ),
        );
        self.check(rcoulomb < 0.0, "rcoulomb should be >= 0");
        self.check(rvdw < 0.0, "rvdw should be >= 0");
        self.check(
            verlet && rcoulomb == 0.0 && rvdw == 0.0,
            "At least one cutoff radius (rcoulomb or rvdw) should be > 0 when using the Verlet \
             cutoff scheme",
        );
        self.check(rlist < 0.0 && !(verlet && tolerance > 0.0), "rlist should be >= 0");
        self.check(
            nstlist < 0,
            "nstlist can not be smaller than 0. (If you were trying to use the heuristic \
             neighbour-list update scheme for efficient buffering for improved energy \
             conservation, please use the Verlet cut-off scheme instead.)",
        );
        for modifier in [&mut self.ir.coulomb_modifier, &mut self.ir.vdw_modifier] {
            if *modifier == modifier::SHIFT_VERLET {
                *modifier = modifier::SHIFT;
            }
        }
        if !verlet {
            return Err(self.w.end(
                "The group cutoff scheme has been removed since GROMACS 2020. Please use the \
                 Verlet cutoff scheme.",
            ));
        }
        self.verlet_interactions();
        self.check(nstlist <= 0, "With Verlet lists nstlist should be larger than 0");
        if nstlist <= 10 && tolerance <= 0.0 {
            self.w.note(
                "With Verlet lists and no buffer tolerance, the optimal nstlist is >= 10, with \
                 GPUs >= 20. Note that with the Verlet scheme, nstlist has no effect on the \
                 accuracy of your simulation.",
            );
        }
        self.pair_list_buffer();
        Ok(())
    }

    fn verlet_interactions(&mut self) {
        let (coulomb, vdw) = (self.ir.coulombtype, self.ir.vdwtype);
        let bounded = bounded_dimensions(self.ir);
        self.check(
            bounded < 3,
            "With Verlet lists only full pbc or pbc=xy with walls is supported",
        );
        // The exception is for the balancing of the load of PME.
        let twin_range = (is_pme(coulomb) || coulomb == coulomb::EWALD)
            && vdw == vdw::CUT
            && self.ir.rcoulomb > self.ir.rvdw;
        self.check(
            self.ir.rcoulomb != self.ir.rvdw && !twin_range,
            "With Verlet lists rcoulomb!=rvdw is not supported (except for rcoulomb>rvdw with PME \
             electrostatics)",
        );
        if matches!(vdw, vdw::SHIFT | vdw::SWITCH) {
            if matches!(self.ir.vdw_modifier, modifier::NONE | modifier::SHIFT) {
                self.ir.vdw_modifier =
                    if vdw == vdw::SHIFT { modifier::FORCE_SWITCH } else { modifier::SWITCH };
                self.w.note(format!(
                    "Replacing vdwtype={} by the equivalent combination of vdwtype={} and \
                     vdw_modifier={}",
                    name(&VDW_TYPES, vdw),
                    name(&VDW_TYPES, vdw::CUT),
                    name(&MODIFIERS, self.ir.vdw_modifier)
                ));
                self.ir.vdwtype = vdw::CUT;
            } else {
                self.w.error(format!(
                    "Unsupported combination of vdwtype={} and vdw_modifier={}",
                    name(&VDW_TYPES, vdw),
                    name(&MODIFIERS, self.ir.vdw_modifier)
                ));
            }
        }
        self.check(
            !matches!(self.ir.vdwtype, vdw::CUT | vdw::PME),
            "With Verlet lists only cut-off and PME LJ interactions are supported",
        );
        self.check(
            !(matches!(coulomb, coulomb::CUT | coulomb::EWALD | coulomb::FMM)
                || is_reaction_field(coulomb)
                || is_pme(coulomb)),
            "With Verlet lists only cut-off, reaction-field, PME, Ewald, and FMMelectrostatics \
             are supported",
        );
        let modifier = self.ir.coulomb_modifier;
        self.check(
            !matches!(modifier, modifier::NONE | modifier::SHIFT),
            format!("coulomb_modifier={} is not supported", name(&MODIFIERS, modifier)),
        );
        self.check(
            matches!(coulomb, coulomb::USER | coulomb::PME_USER | coulomb::PME_USER_SWITCH),
            format!(
                "Coulomb type {} is not supported with the verlet scheme",
                name(&COULOMB_TYPES, coulomb)
            ),
        );
    }

    fn pair_list_buffer(&mut self) {
        let longest = if self.ir.rvdw < self.ir.rcoulomb { self.ir.rcoulomb } else { self.ir.rvdw };
        let nstlist = self.ir.nstlist;
        if is_insertion(self.ir.e_i) {
            // The size of the inserted molecule is added later.
            self.ir.verletbuf_tol = 0.0;
            self.ir.verlet_buffer_pressure_tolerance = 0.0;
            self.ir.rlist = longest;
        } else if self.ir.verletbuf_tol <= 0.0 {
            self.check(
                self.ir.verletbuf_tol == 0.0,
                "Can not have Verlet buffer tolerance of exactly 0",
            );
            self.check(
                self.ir.rlist < longest,
                "With verlet lists rlist can not be smaller than rvdw or rcoulomb",
            );
            if self.ir.rlist == longest && nstlist > 1 {
                self.w.note(
                    "rlist is equal to rvdw and/or rcoulomb: there is no explicit Verlet buffer. \
                     The cluster pair list does have a buffering effect, but choosing a larger \
                     rlist might be necessary for good energy conservation.",
                );
            }
            if self.ir.verlet_buffer_pressure_tolerance > 0.0 {
                if nstlist > 1 {
                    self.w.note(
                        "verlet-buffer-pressure-tolerance is ignored when verlet-buffer-tolerance \
                         < 0",
                    );
                }
                self.ir.verlet_buffer_pressure_tolerance = -1.0;
            }
        } else {
            self.check(
                self.ir.verlet_buffer_pressure_tolerance == 0.0,
                "verlet-buffer-pressure-tolerance cannot be exactly 0",
            );
            if self.ir.rlist > longest {
                self.w.note(
                    "You have set rlist larger than the interaction cut-off, but you also have \
                     verlet-buffer-tolerance > 0. Will set rlist using verlet-buffer-tolerance.",
                );
            }
            self.ir.rlist = longest;
            if nstlist == 1 {
                return;
            }
            if is_dynamics(self.ir.e_i) {
                // The buffer is added when the atoms are known.
                self.check(
                    bounded_dimensions(self.ir) < 3,
                    "The box volume is required for calculating rlist from the energy drift with \
                     verlet-buffer-tolerance > 0. You are using at least one unbounded dimension, \
                     so no volume can be computed. Either use a finite box, or set rlist yourself \
                     together with verlet-buffer-tolerance = -1.",
                );
            } else {
                self.ir.rlist =
                    ((1.0 + f64::from(BUFFER_WITHOUT_DYNAMICS)) * f64::from(longest)) as f32;
            }
        }
    }

    fn integrator(&mut self) {
        let integrator = self.ir.e_i;
        let this = name(&INTEGRATORS, integrator);
        if !is_molecular_dynamics(integrator) {
            if self.ir.etc != thermostat::NO {
                let thermostat = name(&THERMOSTATS, self.ir.etc);
                self.w.note(if is_stochastic(integrator) || integrator == integrator::BD {
                    format!(
                        "Setting tcoupl from '{thermostat}' to 'no'. {this} handles temperature \
                         coupling implicitly. See the documentation for more information on which \
                         parameters affect temperature for {this}."
                    )
                } else {
                    format!(
                        "Setting tcoupl from '{thermostat}' to 'no'. Temperature coupling does \
                         not apply to {this}."
                    )
                });
            }
            self.ir.etc = thermostat::NO;
        }
        if integrator == integrator::VVAK {
            self.w.note(
                "Integrator method md-vv-avek is implemented primarily for validation purposes; \
                 for molecular dynamics, you should probably be using md or md-vv",
            );
        }
        if !is_dynamics(integrator) {
            if self.ir.epc != barostat::NO {
                self.w.note(format!(
                    "Setting pcoupl from '{}' to 'no'. Pressure coupling does not apply to {this}.",
                    name(&BAROSTATS, self.ir.epc)
                ));
            }
            self.ir.epc = barostat::NO;
        }
    }

    /// The intervals in steps of integrators with dynamics.
    fn intervals(&mut self) {
        let free_energy = self.ir.efep != 0;
        let nstdhdl = self.ir.fepvals.nstdhdl;
        let out = &mut self.output;
        if out.nstcalcenergy < 0 {
            out.nstcalcenergy = 100;
        }
        if (out.nstenergy > 0 && out.nstcalcenergy > out.nstenergy)
            || (free_energy && nstdhdl > 0 && out.nstcalcenergy > nstdhdl)
        {
            let (name, smallest) =
                if free_energy && nstdhdl > 0 && (out.nstenergy == 0 || nstdhdl < out.nstenergy) {
                    ("nstdhdl", nstdhdl)
                } else {
                    ("nstenergy", out.nstenergy)
                };
            self.w.note(format!(
                "Setting nstcalcenergy ({}) equal to {name} ({smallest})",
                out.nstcalcenergy
            ));
            out.nstcalcenergy = smallest;
        }
        if self.ir.epc != barostat::NO {
            if self.ir.nstpcouple < 0 {
                self.ir.nstpcouple = pressure_coupling_interval(self.ir);
            }
            self.check(
                slow_factor(self.ir).is_some_and(|f| self.ir.nstpcouple.wrapping_rem(f) != 0),
                "With multiple time stepping, nstpcouple should be a multiple of mts-factor",
            );
            if self.ir.epc == barostat::PARRINELLO_RAHMAN && self.ir.nstpcouple <= 10 {
                self.w.note(format!(
                    "The Parrinello-Rahman barostat requires frequent pressure calculations: \
                     currently every {} steps. Using the C-rescale barostat will improve \
                     performance.",
                    self.ir.nstpcouple
                ));
            }
        }
        let nst = self.output.nstcalcenergy;
        if nst > 0 {
            let of = "nstcalcenergy";
            if free_energy {
                round_up(self.w, of, nst, "nstdhdl", &mut self.ir.fepvals.nstdhdl);
            }
            if let (true, Some(expanded)) = (self.ir.expanded, &mut self.ir.expandedvals) {
                round_up(self.w, of, nst, "nstexpanded", &mut expanded.nstexpanded);
            }
            // Else the averages would not be exact.
            round_up(self.w, of, nst, "nstenergy", &mut self.output.nstenergy);
        }
        self.density_fitting();
    }

    /// `DensityFittingOptions::checkEnergyCalculationFrequency`
    fn density_fitting(&mut self) {
        let value = |name| {
            let path = ["applied-forces", "density-guided-simulation", name];
            self.ir.params.get_path(&path)
        };
        if value("active") != Some(&KvtValue::Bool(true)) {
            return;
        }
        let every = match value("nst") {
            Some(KvtValue::Int(v)) => i64::from(*v),
            Some(KvtValue::Int64(v)) => *v,
            _ => return,
        };
        let nst = self.output.nstcalcenergy;
        self.check(
            i64::from(nst).checked_rem(every) != Some(0),
            format!(
                "nstcalcenergy ({nst}) is not a multiple of density-guided-simulation-nst \
                 ({every}) ."
            ),
        );
    }

    fn continuation(&mut self) {
        const SEED: &str = "You are doing a continuation with SD or BD, make sure that ld_seed is \
                            different from the previous run (using ld_seed=-1 will ensure this)";
        let ir = &*self.ir;
        if ir.nsteps == 0 && !ir.continuation {
            self.w.note(
                "For a correct single-point energy evaluation with nsteps = 0, use continuation = \
                 yes to avoid constraining the input coordinates.",
            );
        }
        let same_seed = (is_stochastic(ir.e_i) || ir.e_i == integrator::BD)
            && ir.continuation
            && ir.ld_seed != -1;
        if same_seed {
            self.w.note(SEED);
        }
        if is_insertion(ir.e_i) {
            let (pbc_type, nstlist, coulomb) = (ir.pbc_type, ir.nstlist, ir.coulombtype);
            self.check(pbc_type != pbc::XYZ, "TPI only works with pbc = xyz");
            self.check(nstlist <= 0, "with TPI nstlist should be larger than zero");
            self.check(
                is_full_electrostatics(coulomb) && !is_pme(coulomb),
                "TPI does not work with full electrostatics other than PME",
            );
        }
        if self.options.constraints != BondConstraints::None && self.options.morse {
            self.w.warning("Using morse bond-potentials while constraining bonds is useless");
        }
        if same_seed {
            // GROMACS says it twice.
            self.w.note(SEED);
        }
    }

    fn simulated_tempering(&mut self) {
        if !self.ir.sim_temp {
            return;
        }
        let (high, low) = self.ir.simtempvals.as_ref().map_or((0.0, 0.0), |t| (t.high, t.low));
        let what = LAMBDAS[TEMPERATURE];
        let lambdas = self.ir.fepvals.all_lambda[TEMPERATURE].clone();
        for (i, lambda) in lambdas.iter().enumerate() {
            self.check(
                *lambda < 0.0,
                format!(
                    "Entry {i} for {what} must be greater than 0, instead is {}",
                    general(*lambda)
                ),
            );
        }
        if lambdas.iter().any(|v| *v > 1.0) {
            self.w.warning(format!(
                "One or more entries for {what} are greater than 1. Please only use this if you \
                 are aware of what you are doing. Check for inconsistencies with \
                 simulated-tempering-scaling."
            ));
        }
        self.check(
            !lambdas.iter().any(|v| *v > 0.0),
            "if simulated tempering is on, temperature-lambdas may not be all zero",
        );
        self.check(
            self.ir.e_i != integrator::VV,
            "Simulated tempering is currently only compatible with md-vv",
        );
        if self.ir.etc == thermostat::NOSE_HOOVER {
            self.w.note(
                "Nose-Hoover based temperature control such as [Nose-Hoover] my not be entirely \
                 consistent with simulated tempering",
            );
        }
        self.check(
            high <= low,
            format!(
                "Higher simulated tempering temperature ({}) must be >= than the simulated \
                 tempering lower temperature ({})",
                real(high),
                real(low)
            ),
        );
        self.check(
            high <= 0.0,
            format!("Higher simulated tempering temperature ({}) must be >= zero", real(high)),
        );
        self.check(
            low <= 0.0,
            format!("Lower simulated tempering temperature ({}) must be >= zero", real(low)),
        );
    }

    fn free_energy(&mut self) {
        if self.ir.efep == 0 {
            return;
        }
        let fep = self.ir.fepvals.clone();
        let (state, lambda, delta) =
            (fep.init_fep_state, fep.init_lambda_without_states, fep.delta_lambda);
        let expanded = self.ir.efep == EXPANDED;
        self.check(
            fep.sc_alpha != 0.0 && fep.sc_power != 1 && fep.sc_power != 2,
            format!("The soft-core power is {} and can only be 1 or 2", fep.sc_power),
        );
        self.check(
            fep.sc_alpha != 0.0 && fep.sc_r_power != 6.0,
            format!(
                "The soft-core sc-r-power is {} and can only be 6. (sc-r-power 48 is no longer \
                 supported.)",
                fep.sc_r_power as i32
            ),
        );
        self.lambda_range(&fep);
        self.check(
            delta > 0.0 && expanded,
            format!(
                "Can't use positive delta-lambda ({}) with expanded ensemble simulations",
                general(delta)
            ),
        );
        self.check(
            !is_velocity_verlet(self.ir.e_i) && expanded,
            "Can only use expanded ensemble with md-vv (for now)",
        );
        self.check(self.ir.coulombtype == coulomb::EWALD, "Free-energy not implemented for Ewald");
        if fep.n_lambda == 0 {
            self.check(
                state >= 0,
                format!("init-lambda-state set to {state}: no lambda states are defined."),
            );
        } else {
            self.check(
                state >= fep.n_lambda,
                format!(
                    "initial thermodynamic state {state} does not exist, only goes to {}",
                    fep.n_lambda - 1
                ),
            );
        }
        self.check(
            state < 0 && lambda < 0.0,
            "Lambda state must be set, either with init-lambda-state or with init-lambda",
        );
        self.check(
            state >= 0 && lambda >= 0.0,
            format!(
                "init-lambda={} while init-lambda-state={state}. Lambda state must be set either \
                 with init-lambda-state or with init-lambda, but not both",
                general(lambda)
            ),
        );
        if lambda >= 0.0 && delta == 0.0 {
            let terms = fep.separate_dvdl.iter().filter(|v| **v).count();
            if terms > 1 {
                self.w.warning(
                    "If lambda vector states (fep-lambdas, coul-lambdas etc.) are set, don't use \
                     init-lambda to set lambda state (except for slow growth). Use \
                     init-lambda-state instead.",
                );
            }
            if terms < 2 && fep.n_lambda > 0 {
                self.w.note(
                    "init-lambda is deprecated for setting lambda state (except for slow growth). \
                     Use init-lambda-state instead.",
                );
            }
        }
        self.lambda_values(&fep);
        self.soft_core(&fep);
    }

    /// Where λ ends up, and what happens there.
    fn lambda_range(&mut self, fep: &FepVals) {
        let nsteps = self.ir.nsteps;
        let n = fep.n_lambda;
        let (state, lambda, delta) =
            (fep.init_fep_state, fep.init_lambda_without_states, fep.delta_lambda);
        let soft_core = fep.sc_alpha > 0.0 || fep.softcore_function == GAPSYS;
        let step = |v: f64| v.round() as i64;
        if delta < 0.0 && lambda > 1.0 {
            if n > 1 {
                self.w.warning(format!(
                    "With init-lambda = {} and delta_lambda = {}, the lambda components won't \
                     change before step {} of {nsteps} simulation steps in total. Consider setting \
                     init-lambda to a value less or equal to 1.\n",
                    general(lambda),
                    general(delta),
                    step((1.0 - lambda) / delta)
                ));
            } else if n <= 0 && soft_core {
                self.w.error(
                    "You set init-lambda greater than 1 and provided no lambda vector as input. \
                     Therefore, coul-lambdas and vdw-lambdas will (initially) be greater than 1. \
                     This is not compatible with using soft-core potentials.\n",
                );
            }
        }
        if delta == 0.0 {
            return;
        }
        if state >= 0 && state < n {
            let per_step = f64::from(n - 1) * delta;
            let last = if delta > 0.0 { n - 1 - state } else { -state };
            let capped = step(f64::from(last) / per_step);
            if capped < nsteps || nsteps < 0 {
                self.w.warning(format!(
                    "With init-lambda-state = {state} and delta_lambda = {}, the lambda components \
                     won't change anymore after step {capped} until the end of the simulation \
                     after {nsteps} steps.\n",
                    general(delta)
                ));
            }
        } else if lambda >= 0.0 {
            let mut capped = nsteps;
            if delta > 0.0 {
                let end = (1.0 - lambda) / delta;
                capped = step(if end < 0.0 { 0.0 } else { end });
                // Without a list of values, λ goes on beyond 1, but not with a soft core.
                if (capped < nsteps || nsteps < 0) && n <= 0 {
                    if soft_core {
                        self.w.error(format!(
                            "With init-lambda = {} and delta_lambda = {} and no explicit input, \
                             coul-lambdas and vdw-lambdas will be greater than 1 after step \
                             {capped} of in total {nsteps} steps. This is not compatible with \
                             using soft-core potentials.\n",
                            general(lambda),
                            general(delta)
                        ));
                    }
                    capped = nsteps;
                }
            } else if delta < 0.0 {
                capped = step((0.0 - lambda) / delta);
            }
            if capped < nsteps || (nsteps < 0 && !(delta > 0.0 && n <= 0)) {
                self.w.warning(format!(
                    "With init-lambda = {} and delta_lambda = {}, the lambda components won't \
                     change anymore after step {capped} until the end of the simulation after \
                     {nsteps} steps.\n",
                    general(lambda),
                    general(delta)
                ));
            }
        } else if n == 1 {
            self.w.warning(
                "You have set delta-lambda non-zero while using a lambda vector that has one \
                 column. The lambda components will therefore stay the same, and delta-lambda has \
                 no effect.",
            );
        }
    }

    fn lambda_values(&mut self, fep: &FepVals) {
        let soft_core = fep.sc_alpha > 0.0 || fep.softcore_function == GAPSYS;
        for (j, (values, what)) in fep.all_lambda.iter().zip(LAMBDAS).enumerate() {
            let limited = soft_core && matches!(j, COUL_LAMBDAS | VDW_LAMBDAS);
            for (i, value) in values.iter().enumerate() {
                if limited {
                    self.check(
                        *value < 0.0 || *value > 1.0,
                        format!(
                            "As you are using soft-core potentials, entry {i} for {what} must be \
                             between 0 and 1, instead is {}",
                            general(*value)
                        ),
                    );
                } else {
                    self.check(
                        *value < 0.0,
                        format!(
                            "Entry {i} for {what} must be greater than or equal to 0, instead is {}",
                            general(*value)
                        ),
                    );
                }
            }
        }
    }

    fn soft_core(&mut self, fep: &FepVals) {
        let gapsys = fep.softcore_function == GAPSYS;
        let (scale_lj, scale_q) = (fep.sc_gapsys_scale_linpoint_lj, fep.sc_gapsys_scale_linpoint_q);
        // Van der Waals interactions with a soft core, but Coulomb without.
        let hard_coulomb = if gapsys {
            scale_lj > 0.0 && scale_q == 0.0
        } else {
            fep.sc_alpha > 0.0 && !fep.sc_coul
        };
        if hard_coulomb && fep.sc_alpha > 0.0 {
            let between = |v: f64| v > 0.0 && v < 1.0;
            let pairs = fep.all_lambda[VDW_LAMBDAS].iter().zip(&fep.all_lambda[COUL_LAMBDAS]);
            for (i, (vdw, coul)) in pairs.enumerate() {
                self.check(
                    between(*coul) && between(*vdw),
                    format!(
                        "For state {i}, vdw-lambdas ({vdw:.6}) is changing with vdw softcore, \
                         while coul-lambdas ({coul:.6}) is nonzero without coulomb softcore: this \
                         will lead to crashes, and is not supported."
                    ),
                );
            }
        }
        if !gapsys && fep.sc_coul && is_pme(self.ir.coulombtype) {
            let (sigma, lambda) = (0.34_f32, 0.5_f32);
            let r_power = fep.sc_r_power;
            let r_sc = (f64::from(lambda * fep.sc_alpha * (sigma / self.ir.rcoulomb).powf(r_power))
                + 1.0)
                .powf(1.0 / f64::from(r_power)) as f32;
            self.w.note(format!(
                "With PME there is a minor soft core effect present at the cut-off, proportional \
                 to (LJsigma/rcoulomb)^{}. This could have a minor effect on energy conservation, \
                 but usually other effects dominate. With a common sigma value of {} nm the \
                 fraction of the particle-particle potential at the cut-off at lambda={} is \
                 around {}, while ewald-rtol is {}.",
                real(r_power),
                real(sigma),
                real(lambda),
                format_exp(f64::from(r_sc) - 1.0, 1),
                format_exp(f64::from(self.ir.ewald_rtol), 1)
            ));
        }
        if gapsys {
            if scale_q < 0.0 {
                self.w.note(format!(
                    "sc_scale_linpoint_Q_gapsys is equal {} but must be >= 0",
                    real(scale_q)
                ));
            }
            if !(0.0..1.0).contains(&scale_lj) {
                self.w.note(format!(
                    "sc_scale_linpoint_LJ_gapsys is equal {} but must be in [0,1) when used with \
                     sc_function=gapsys.",
                    real(scale_lj)
                ));
            }
        }
    }

    fn expanded_ensemble(&mut self) {
        if !self.ir.sim_temp && self.ir.efep != EXPANDED {
            return;
        }
        let Some(e) = self.ir.expandedvals.clone() else { return };
        self.weights_equilibrium(&e);
        let state = self.ir.fepvals.init_fep_state;
        self.check(
            e.lmc_repeats <= 0,
            format!("lmc-repeats ({}) must be greater than 0", e.lmc_repeats),
        );
        self.check(
            e.minvarmin <= 0,
            format!("minimum-var-min ({}) must be greater than 0", e.minvarmin),
        );
        self.check(
            e.c_range < 0,
            format!("weight-c-range ({}) must be greater or equal to 0", e.c_range),
        );
        self.check(
            state != 0 && e.lmc_forced_nstart > 0 && e.elmcmove != 0,
            format!(
                "init-lambda-state ({state}) must be zero if lmc-forced-nstart ({})> 0 and \
                 lmc-move != 'no'",
                e.lmc_forced_nstart
            ),
        );
        self.check(
            e.lmc_forced_nstart < 0,
            format!("lmc-forced-nstart ({}) must not be negative", e.lmc_forced_nstart),
        );
        self.check(
            state < 0 || state >= self.ir.fepvals.n_lambda,
            format!("init-lambda-state ({state}) must be in the interval [0,number of lambdas)"),
        );
        self.check(
            e.init_wl_delta < 0.0,
            format!("init-wl-delta ({:.6}) must be greater than or equal to 0", e.init_wl_delta),
        );
        self.check(
            e.wl_ratio <= 0.0 || e.wl_ratio >= 1.0,
            format!("wl-ratio ({:.6}) must be between 0 and 1", e.wl_ratio),
        );
        self.check(
            e.wl_scale <= 0.0 || e.wl_scale >= 1.0,
            format!("wl-scale ({:.6}) must be between 0 and 1", e.wl_scale),
        );
        self.check(
            !has_reference_temperature(self.ir) && e.elmcmove != 0 && e.mc_temp <= 0.0,
            "If the system has no reference temperature, and lmc-mcmove!='no', mc_temp must be set \
             to a positive number",
        );
        if e.nst_tij > 0 {
            let nstlog = self.output.nstlog;
            self.check(nstlog == 0, "nstlog must be non-zero");
            self.check(
                nstlog != 0 && e.nst_tij % nstlog != 0,
                format!(
                    "nst-transition-matrix ({}) must be an integer multiple of nstlog ({nstlog})",
                    e.nst_tij
                ),
            );
        }
    }

    /// When the weights of the expanded ensemble are taken to be in equilibrium.
    fn weights_equilibrium(&mut self, e: &ExpandedVals) {
        let when = e.elmceq;
        let ratio = format!("{:.6}", e.equil_ratio);
        // The message on wl-delta has the number of samples.
        let used = [
            (
                "number-all-lambda",
                e.equil_n_at_lam.to_string(),
                e.equil_n_at_lam > 0,
                NUM_AT_LAMBDA,
            ),
            ("number-samples", e.equil_samples.to_string(), e.equil_samples > 0, SAMPLES),
            ("number-steps", e.equil_steps.to_string(), e.equil_steps > 0, STEPS),
            ("wl-delta", e.equil_samples.to_string(), e.equil_wl_delta > 0.0, WL_DELTA),
            ("count-ratio", ratio.clone(), e.equil_ratio > 0.0, RATIO),
        ];
        for (what, value, given, kind) in used {
            self.check(
                given && when != kind,
                format!(
                    "weight-equil-{what} ({value}) is ignored if lmc-weights-equil is not equal to \
                     {}",
                    name(&EQUILIBRIUM, kind)
                ),
            );
        }
        let positive = "must be a positive integer";
        let missing = [
            (
                "number-all-lambda",
                e.equil_n_at_lam.to_string(),
                e.equil_n_at_lam <= 0,
                NUM_AT_LAMBDA,
            ),
            ("number-samples", e.equil_samples.to_string(), e.equil_samples <= 0, SAMPLES),
            ("number-steps", e.equil_steps.to_string(), e.equil_steps <= 0, STEPS),
            ("wl-delta", format!("{:.6}", e.equil_wl_delta), e.equil_wl_delta <= 0.0, WL_DELTA),
            ("count-ratio", ratio, e.equil_ratio <= 0.0, RATIO),
        ];
        for (what, value, missing, kind) in missing {
            let must = if matches!(kind, WL_DELTA | RATIO) { "must be > 0" } else { positive };
            self.check(
                missing && when == kind,
                format!(
                    "weight-equil-{what} ({value}) {must} if lmc-weights-equil={}",
                    name(&EQUILIBRIUM, kind)
                ),
            );
        }
        self.check(
            when == WL_DELTA && !matches!(e.elamstats, 4 | 5),
            "lmc-weights-equil=wl-delta only possible when lmc-stats = wang-landau or lmc-stats \
             weighted-wang-landau",
        );
    }

    fn periodicity(&mut self) {
        let ir = &*self.ir;
        let (pbc_type, epc, coulomb) = (ir.pbc_type, ir.epc, ir.coulombtype);
        let this = name(&PBC_TYPES, pbc_type);
        self.check(ir.nwall != 0 && pbc_type != pbc::XY, "walls only work with pbc=xy");
        if pbc_type != pbc::XYZ && self.ir.nwall != 2 {
            if pbc_type == pbc::NO {
                if epc != barostat::NO {
                    self.w.warning("Turning off pressure coupling for vacuum system");
                    self.ir.epc = barostat::NO;
                }
            } else {
                self.check(
                    epc != barostat::NO,
                    format!("Can not have pressure coupling with pbc={this}"),
                );
            }
            self.check(
                is_full_electrostatics(coulomb),
                format!("Can not have Ewald with pbc={this}"),
            );
            self.check(
                self.ir.e_disp_corr != 0,
                format!("Can not have dispersion correction with pbc={this}"),
            );
        }
        if self.ir.rlist == 0.0 {
            self.check(
                !matches!(coulomb, coulomb::CUT | coulomb::USER)
                    || pbc_type != pbc::NO
                    || self.ir.rcoulomb != 0.0
                    || self.ir.rvdw != 0.0,
                "can only have neighborlist cut-off zero (=infinite)\nwith coulombtype = Cut-off \
                 or coulombtype = User\nwithout periodic boundary conditions (pbc = no) \
                 and\nrcoulomb and rvdw set to zero",
            );
            if self.ir.nstlist > 0 {
                self.w.note(
                    "Simulating without cut-offs can be (slightly) faster with nstlist=0, \
                     nstype=simple and only one MPI rank",
                );
            }
        }
    }

    fn center_of_mass(&mut self) {
        if self.ir.nstcomm == 0 {
            self.ir.comm_mode = com_mode::NONE;
        }
        if self.ir.comm_mode != com_mode::NONE {
            if self.ir.nstcomm < 0 {
                self.w.warning(
                    "If you want to remove the rotation around the center of mass, you should set \
                     comm_mode = Angular instead of setting nstcomm < 0. nstcomm is modified to \
                     its absolute value",
                );
                self.ir.nstcomm = self.ir.nstcomm.wrapping_abs();
            }
            let nstcalcenergy = self.output.nstcalcenergy;
            if nstcalcenergy > 0
                && self.ir.nstcomm < nstcalcenergy
                && self.ir.comm_mode != com_mode::LINEAR_ACCELERATION
            {
                self.w.note(
                    "nstcomm < nstcalcenergy defeats the purpose of nstcalcenergy, consider \
                     setting nstcomm equal to nstcalcenergy for less overhead",
                );
            }
            if self.ir.comm_mode == com_mode::ANGULAR {
                self.check(
                    self.ir.periodic_mols,
                    "Can not remove the rotation around the center of mass with periodic molecules",
                );
                if self.ir.pbc_type != pbc::NO {
                    self.w.warning(
                        "Removing the rotation around the center of mass in a periodic system, \
                         this can lead to artifacts. Only use this on a single (cluster of) \
                         molecules. This cluster should not cross periodic boundaries.",
                    );
                }
            }
        }
        if has_velocities(self.ir.e_i)
            && !is_stochastic(self.ir.e_i)
            && self.ir.pbc_type == pbc::NO
            && self.ir.comm_mode != com_mode::ANGULAR
        {
            self.w.note(
                "Tumbling and flying ice-cubes: We are not removing rotation around center of mass \
                 in a non-periodic system. You should probably set comm_mode = ANGULAR or use \
                 integrator = sd.",
            );
        }
    }

    fn temperature_coupling(&mut self) {
        let integrator = self.ir.e_i;
        if self.ir.etc == thermostat::YES {
            self.ir.etc = thermostat::BERENDSEN;
            self.w.note(
                "Old option for temperature coupling given: changing \"yes\" to \"Berendsen\"\n",
            );
        }
        let etc = self.ir.etc;
        let this = name(&THERMOSTATS, etc);
        if etc == thermostat::NOSE_HOOVER || self.ir.epc == barostat::MTTK {
            let length = &mut self.ir.opts.nhchainlength;
            if *length < 1 {
                self.w.warning(format!(
                    "number of Nose-Hoover chains (currently {length}) cannot be less than 1,reset \
                     to 1\n"
                ));
                *length = 1;
            }
            if etc == thermostat::NOSE_HOOVER && !is_velocity_verlet(integrator) && *length > 1 {
                self.w.note(
                    "leapfrog does not yet support Nose-Hoover chains, nhchainlength reset to 1",
                );
                *length = 1;
            }
        } else {
            self.ir.opts.nhchainlength = 0;
        }
        if etc == thermostat::NOSE_HOOVER {
            self.w.note(
                "With the Nose-Hoover thermostat update cannot run on GPUs. When using GPUs you \
                 will get much better performance when using the V-rescale thermostat.",
            );
        }
        if integrator == integrator::VVAK {
            self.check(
                self.ir.nsttcouple != 1 || self.ir.nstpcouple != 1,
                "md-vv-avek implemented primarily for validation, and requires nsttcouple = 1 and \
                 nstpcouple = 1.",
            );
        }
        if is_andersen(etc) {
            let every_step = etc == thermostat::ANDERSEN;
            let nstcomm = self.ir.nstcomm;
            self.check(
                !is_velocity_verlet(integrator),
                format!(
                    "{this} temperature control not supported for integrator {}.",
                    name(&INTEGRATORS, integrator)
                ),
            );
            if nstcomm > 0 && every_step {
                self.w.note(format!(
                    "Center of mass removal not necessary for {this}.  All velocities of coupled \
                     groups are rerandomized periodically, so flying ice cube errors will not \
                     occur."
                ));
            }
            self.check(
                nstcomm > 1 && every_step,
                format!(
                    "nstcomm must be 1, not {nstcomm} for {this}, as velocities of atoms in \
                     coupled groups are randomized every time step"
                ),
            );
            self.check(
                self.options.constraints != BondConstraints::None && every_step,
                "Andersen temperature control does not work with constraints. Use Andersen-massive \
                 instead",
            );
        }
        if etc == thermostat::BERENDSEN {
            self.w.warning(
                "The Berendsen thermostat does not generate the correct kinetic energy \
                 distribution, and should not be used for new production simulations (in our \
                 opinion). We would recommend the V-rescale thermostat.",
            );
        }
    }

    fn pressure_coupling(&mut self) {
        if self.ir.epc == barostat::BERENDSEN {
            self.w.warning(
                "The Berendsen barostat does not generate any strictly correct ensemble, and \
                 should not be used for new production simulations (in our opinion). We recommend \
                 using the C-rescale barostat instead.",
            );
        }
        if self.ir.epc == barostat::ISOTROPIC {
            self.ir.epc = barostat::BERENDSEN;
            self.w.note(
                "Old option for pressure coupling given: changing \"Isotropic\" to \"Berendsen\"\n",
            );
        }
        let epc = self.ir.epc;
        let this = name(&BAROSTATS, epc);
        self.check(
            epc == barostat::C_RESCALE && self.ir.epct == ANISOTROPIC,
            format!(
                "C-rescale does not support pressure coupling type {} yet\n",
                name(&PRESSURE_TYPES, self.ir.epct)
            ),
        );
        if epc != barostat::NO {
            let interval = (f64::from(self.ir.nstpcouple) * self.ir.delta_t) as f32;
            let tau_p = self.ir.tau_p;
            let steps = barostat_steps(epc);
            self.check(tau_p <= 0.0, format!("tau-p must be > 0 instead of {}\n", real(tau_p)));
            if tau_p / interval < steps as f32 - 10.0 * f32::EPSILON {
                self.w.warning(format!(
                    "For proper integration of the {this} barostat, tau-p ({}) should be at least \
                     {steps} times larger than nstpcouple*dt ({})",
                    real(tau_p),
                    real(interval)
                ));
            }
            let c = self.ir.compress;
            self.check(
                c[0][0] < 0.0
                    || c[1][1] < 0.0
                    || c[2][2] < 0.0
                    || (c[0][0] + c[1][1] + c[2][2] == 0.0
                        && c[1][0] <= 0.0
                        && c[2][0] <= 0.0
                        && c[2][1] <= 0.0),
                format!("compressibility must be > 0 when using pressure coupling {this}\n"),
            );
            if epc == barostat::PARRINELLO_RAHMAN && self.options.generate_velocities {
                self.w.warning(format!(
                    "You are generating velocities so I am assuming you are equilibrating a \
                     system. You are using {this} pressure coupling, but this can be unstable for \
                     equilibration. If your system crashes, try equilibrating first with Berendsen \
                     pressure coupling. If you are not equilibrating the system, you can probably \
                     ignore this warning."
                ));
            }
        }
        self.check(
            !is_velocity_verlet(self.ir.e_i) && epc == barostat::MTTK,
            "MTTK pressure coupling requires a Velocity-verlet integrator",
        );
    }

    fn electrostatics(&mut self) {
        let coulomb = self.ir.coulombtype;
        let this = name(&COULOMB_TYPES, coulomb);
        let reaction_field = is_reaction_field(coulomb);
        if coulomb == coulomb::SWITCH {
            self.w.warning(format!(
                "coulombtype = {this} is only for testing purposes and can lead to serious \
                 artifacts, advice: use coulombtype = {}",
                name(&COULOMB_TYPES, coulomb::RF_ZERO)
            ));
        }
        if reaction_field && self.ir.epsilon_rf == 1.0 && self.ir.epsilon_r != 1.0 {
            self.w.warning(format!(
                "epsilon-r = {} and epsilon-rf = 1 with reaction field, proceeding assuming old \
                 format and exchanging epsilon-r and epsilon-rf",
                real(self.ir.epsilon_r)
            ));
            self.ir.epsilon_rf = self.ir.epsilon_r;
            self.ir.epsilon_r = 1.0;
        }
        let epsilon_r = self.ir.epsilon_r;
        self.check(
            epsilon_r == 0.0 && is_full_electrostatics(coulomb),
            "It is pointless to use long-range electrostatics with infinite relative \
             permittivity.Since you are effectively turning of electrostatics, a plain cutoff will \
             be much faster.",
        );
        self.check(
            epsilon_r < 0.0,
            format!("epsilon-r must be >= 0 instead of {}\n", real(epsilon_r)),
        );
        if reaction_field {
            if coulomb == coulomb::RF_ZERO && self.ir.epsilon_rf != 0.0 {
                self.w.warning(format!(
                    "With coulombtype = {this}, epsilon-rf must be 0, assuming you meant \
                     epsilon_rf=0"
                ));
                self.ir.epsilon_rf = 0.0;
            }
            let epsilon_rf = self.ir.epsilon_rf;
            self.check(
                (epsilon_rf < epsilon_r && epsilon_rf != 0.0) || epsilon_r == 0.0,
                "epsilon-rf must be >= epsilon-r",
            );
            if epsilon_rf == epsilon_r {
                self.w.warning(format!(
                    "Using epsilon-rf = epsilon-r with {this} does not make sense"
                ));
            }
        }
        self.check(
            coulomb_switched(self.ir) && self.ir.rcoulomb_switch >= self.ir.rcoulomb,
            format!(
                "With coulombtype = {this} rcoulomb_switch must be < rcoulomb. Or, better: Use the \
                 potential modifier options!"
            ),
        );
    }

    fn interactions(&mut self) {
        let coulomb = self.ir.coulombtype;
        let this = name(&COULOMB_TYPES, coulomb);
        let vdw = self.ir.vdwtype;
        let full = is_full_electrostatics(coulomb);
        let old_coulomb = matches!(coulomb, coulomb::SWITCH | coulomb::SHIFT);
        let old_vdw = matches!(vdw, vdw::SWITCH | vdw::SHIFT);
        self.check(
            old_coulomb && self.ir.coulomb_modifier != modifier::NONE,
            "Explicit switch/shift coulomb interactions cannot be used in combination with a \
             secondary coulomb-modifier.",
        );
        self.check(
            old_vdw && self.ir.vdw_modifier != modifier::NONE,
            "Explicit switch/shift vdw interactions cannot be used in combination with a secondary \
             vdw-modifier.",
        );
        if old_coulomb || old_vdw {
            self.w.note(
                "The switch/shift interaction settings are just for compatibility; you will get \
                 better performance from applying potential modifiers to your interactions!\n",
            );
        }
        if coulomb == coulomb::PME_SWITCH || self.ir.coulomb_modifier == modifier::SWITCH {
            let (switch, cutoff) = (self.ir.rcoulomb_switch, self.ir.rcoulomb);
            if f64::from(switch / cutoff) < 0.9499 {
                let percentage = 100.0 * (cutoff - switch) / cutoff;
                self.w.warning(format!(
                    "The switching range should be 5% or less (currently {}% using a switching \
                     range of {}-{}) for accurate electrostatic energies, energy conservation will \
                     be good regardless, since ewald_rtol = {}.",
                    fmt_f(f64::from(percentage), 0, 2),
                    fmt_f(f64::from(switch), 4, 6),
                    fmt_f(f64::from(cutoff), 4, 6),
                    real(self.ir.ewald_rtol)
                ));
            }
        }
        if (vdw == vdw::SWITCH || self.ir.vdw_modifier == modifier::SWITCH)
            && self.ir.rvdw_switch == 0.0
        {
            self.w.warning(
                "rvdw-switch is equal 0 even though you are using a switched Lennard-Jones \
                 potential.  This suggests it was not set in the mdp, which can lead to large \
                 energy errors.  In GROMACS, 0.05 to 0.1 nm is often a reasonable vdw switching \
                 range.",
            );
        }
        self.check(
            matches!(coulomb, coulomb::PME_SWITCH | coulomb::PME_USER | coulomb::PME_USER_SWITCH)
                && self.ir.rcoulomb > self.ir.rlist,
            format!("With coulombtype = {this}, rcoulomb must be <= rlist"),
        );
        if is_pme(coulomb) || vdw == vdw::PME {
            let largest = if coulomb == coulomb::P3M { 8 } else { 12 };
            self.check(
                !(3..=largest).contains(&self.ir.pme_order),
                format!("With coulombtype = {this}, you should have 3 <= pme-order <= {largest}"),
            );
        }
        let pbc_type = self.ir.pbc_type;
        let geometry = self.ir.ewald_geometry;
        if self.ir.nwall == 2 && full {
            if geometry == 0 {
                self.w.warning(format!(
                    "With pbc={} you should use ewald-geometry={}",
                    name(&PBC_TYPES, pbc_type),
                    name(&EWALD_GEOMETRIES, THREE_DC)
                ));
            }
            self.check(self.ir.wall_ewald_zfac < 2.0, "wall-ewald-zfac should be >= 2");
        }
        if geometry == THREE_DC && pbc_type != pbc::XY && full {
            self.w.warning(format!(
                "With {this} and ewald_geometry = {} you should use pbc = xy",
                name(&EWALD_GEOMETRIES, THREE_DC)
            ));
        }
        if self.ir.epsilon_surface != 0.0 && full {
            self.check(
                self.ir.periodic_mols,
                "Cannot have periodic molecules with epsilon_surface > 0",
            );
            self.w.note("With epsilon_surface > 0 all molecules should be neutral.");
            self.w.note(
                "With epsilon_surface > 0 you can only use domain decomposition when there are \
                 only small molecules with all bonds constrained (mdrun will check for this).",
            );
        }
        self.van_der_waals();
    }

    fn van_der_waals(&mut self) {
        let ir = &*self.ir;
        let (coulomb, vdw, integrator) = (ir.coulombtype, ir.vdwtype, ir.e_i);
        let (switch, cutoff) = (ir.rvdw_switch, ir.rvdw);
        let modifier = ir.vdw_modifier;
        if vdw_switched(ir) {
            self.check(
                switch >= cutoff,
                "With switched vdw forces or potentials, rvdw-switch must be < rvdw",
            );
            if f64::from(switch) < 0.5 * f64::from(cutoff) {
                self.w.note(format!(
                    "You are applying a switch function to vdw forces or potentials from {} to {} \
                     nm, which is more than half the interaction range, whereas switch functions \
                     are intended to act only close to the cut-off.",
                    real(switch),
                    real(cutoff)
                ));
            }
        }
        self.check(
            vdw == vdw::PME && !matches!(modifier, modifier::NONE | modifier::SHIFT),
            format!(
                "With vdwtype = {}, the only supported modifiers are {} and {}",
                name(&VDW_TYPES, vdw),
                name(&MODIFIERS, modifier::SHIFT),
                name(&MODIFIERS, modifier::NONE)
            ),
        );
        if vdw == vdw::USER && self.ir.e_disp_corr != 0 {
            self.w.note(
                "You have selected user tables with dispersion correction, the dispersion will be \
                 corrected to -C6/r^6 beyond rvdw_switch (the tabulated interaction between \
                 rvdw_switch and rvdw will not be double counted). Make sure that you really want \
                 dispersion correction to -C6/r^6.",
            );
        }
        if integrator == integrator::LBFGS {
            if (coulomb == coulomb::CUT || vdw == vdw::CUT) && cutoff != 0.0 {
                self.w.warning(
                    "For efficient BFGS minimization, use switch/shift/pme instead of cut-off.",
                );
            }
            if self.ir.nbfgscorr <= 0 {
                self.w.warning("Using L-BFGS with nbfgscorr<=0 just gets you steepest descent.");
            }
        }
    }

    fn unsupported(&mut self) -> GmxResult<()> {
        self.check(
            self.ir.coulombtype == coulomb::GB,
            format!("Invalid option {} for coulombtype", name(&COULOMB_TYPES, coulomb::GB)),
        );
        self.check(
            self.ir.qmmm,
            "The QMMM integration you are trying to use is no longer supported",
        );
        if self.ir.adress {
            return Err(self.w.end("AdResS simulations are no longer supported"));
        }
        self.check(
            self.ir.cos_accel != 0.0 && self.ir.e_i != integrator::MD,
            "cos-acceleration is only supported by integrator = md",
        );
        Ok(())
    }

    fn deformation(&mut self) {
        if !deforms_box(self.ir) {
            return;
        }
        let dynamics = is_dynamics(self.ir.e_i);
        if self.options.deform_init_flow {
            if !dynamics {
                self.w.note(format!(
                    "deform-init-flow is ignored with integrator {}, as it does not use velocities",
                    name(&INTEGRATORS, self.ir.e_i)
                ));
            }
        } else if dynamics {
            if self.ir.e_i == integrator::BD {
                if self.options.generate_velocities {
                    self.w.warning(
                        "With integrator bd, the initial velocities are not used, so generated \
                         velocities and deform-init-flow have no effect with box deformation",
                    );
                }
            } else if self.options.generate_velocities {
                self.w.error(
                    "When the box is deformed and velocities are generated, the flow profile \
                     should be initialized by setting deform-init-flow=yes",
                );
            } else if !self.ir.continuation {
                self.w.note(
                    "Unless the velocities in the initial configuration already obey the flow \
                     profile, the flow profile should be initialized by setting \
                     deform-init-flow=yes when using the deform option",
                );
            }
        }
    }
}
