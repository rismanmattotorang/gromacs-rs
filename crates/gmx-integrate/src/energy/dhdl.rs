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
// To help us fund GROMACS development, we humbly ask that you cite
// the research papers on the package. Check out https://www.gromacs.org.
//
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/mdlib/energyoutput.cpp (open_dhdl, print_lambda_vector) @ ee69e670

//! The head of a `dhdl.xvg` file (`open_dhdl`). `gmx bar` reads λ of the run and of the
//! columns from it.

use super::delta_h::{CONSTANT_ENSEMBLE_TEMPERATURE, separate, written_lambdas};
use super::has_lambda_moves;
use gmx_core::units::names;
use gmx_core::{GmxError, GmxResult};
use gmx_io::ctext::format_general;
use gmx_io::tpr::{FepVals, InputRec, NUM_FEP_COMPONENTS};
use gmx_io::xvg::{self, XvgFormat};

const COMPONENT_NAMES: [&str; NUM_FEP_COMPONENTS] = [
    "fep-lambda",
    "mass-lambda",
    "coul-lambda",
    "vdw-lambda",
    "bonded-lambda",
    "restraint-lambda",
    "temperature-lambda",
];
const DHDL: &str = "dH/d\\lambda";
const DELTA_H: &str = "\\DeltaH";
const LAMBDA: &str = "\\lambda";

/// `free-energy`: slow growth and expanded ensemble.
const SLOW_GROWTH: i32 = 3;
const EXPANDED: i32 = 4;

fn vector(items: &[String]) -> String {
    let s = items.join(", ");
    if items.len() > 1 { format!("({s})") } else { s }
}

/// `print_lambda_vector` for state `i`.
fn lambda_vector(fep: &FepVals, i: usize) -> GmxResult<String> {
    let values = separate(fep).map(|j| fep.all_lambda[j].get(i).map(|v| format!("{v:.4}")));
    values
        .collect::<Option<Vec<_>>>()
        .map(|v| vector(&v))
        .ok_or_else(|| GmxError::InvalidInput(format!("there is no lambda state {}", i as i64)))
}

/// The head of the file, with `comment` in place of the information about the program that
/// upstream writes.
///
/// # Errors
/// If the parameters contradict each other.
pub fn dhdl_header(
    ir: &InputRec,
    awh_has_lambda_dimension: bool,
    comment: &str,
    format: XvgFormat,
) -> GmxResult<String> {
    let fep = &ir.fepvals;
    let num_components = separate(fep).count();
    // Files as they were before there were λ states.
    let compatible = fep.init_lambda_without_states >= 0.0 && num_components == 1;
    let lambda_moves = has_lambda_moves(ir, awh_has_lambda_dimension);
    let energy = names::ENERGY;
    let (title, y_label) = if fep.n_lambda == 0 {
        (DHDL.to_owned(), format!("{DHDL} ({energy} [\\lambda]\\S-1\\N)"))
    } else {
        let title = format!("{DHDL} and {DELTA_H}");
        let y_label = format!("{title} ({energy} [\\8l\\4]\\S-1\\N)");
        (title, y_label)
    };
    let mut head = xvg::header(comment, &title, "Time (ps)", &y_label, format)?;

    let state = usize::try_from(fep.init_fep_state);
    let mut subtitle = String::new();
    if !ir.sim_temp && ir.ensemble_temperature_setting == CONSTANT_ENSEMBLE_TEMPERATURE {
        let t = format_general(f64::from(ir.ensemble_temperature), 6, false);
        subtitle += &format!("T = {t} (K) ");
    }
    let awh_moves = ir.do_awh && awh_has_lambda_dimension;
    if ir.efep != SLOW_GROWTH && ir.efep != EXPANDED && !awh_moves {
        if compatible {
            subtitle += &format!("{LAMBDA} = {:.4}", fep.init_lambda_without_states);
        } else {
            let names: Vec<_> = separate(fep).map(|j| COMPONENT_NAMES[j].to_owned()).collect();
            let native = if fep.init_lambda_without_states >= 0.0 {
                let value = format!("{:.4}", fep.init_lambda_without_states);
                vector(&vec![value; num_components])
            } else {
                lambda_vector(fep, state.unwrap_or(usize::MAX))?
            };
            subtitle +=
                &format!("{LAMBDA} state {}: {} = {native}", fep.init_fep_state, vector(&names));
        }
    }
    head += &xvg::subtitle(&subtitle, format)?;
    if fep.n_lambda == 0 {
        return Ok(head);
    }

    let mut columns = Vec::new();
    if lambda_moves {
        columns.push("Thermodynamic state".to_owned());
    }
    match fep.dhdl_print_energy {
        0 => {}
        2 => columns.push(format!("Potential Energy ({energy})")),
        _ => columns.push(format!("Total Energy ({energy})")),
    }
    if fep.dhdl_derivatives == 0 {
        for j in separate(fep) {
            columns.push(if compatible {
                format!("{DHDL} {LAMBDA} {:.4}", fep.init_lambda_without_states)
            } else {
                let initial = if fep.init_lambda_without_states >= 0.0 {
                    Some(fep.init_lambda_without_states)
                } else {
                    state.ok().and_then(|state| fep.all_lambda[j].get(state)).copied()
                };
                let initial = initial
                    .ok_or_else(|| GmxError::InvalidInput("no initial lambda state".into()))?;
                format!("{DHDL} {} = {initial:.4}", COMPONENT_NAMES[j])
            });
        }
    }
    for (column, i) in written_lambdas(fep)?.enumerate() {
        let lambda = lambda_vector(fep, i)?;
        let to = if compatible { "" } else { "to " };
        let mut name = format!("{DELTA_H} {LAMBDA} {to}{lambda}");
        if ir.sim_temp {
            // The column, not the state, as upstream: they are the same with all states.
            let temperatures = ir.simtempvals.as_ref().map(|s| &s.temperatures);
            let t = temperatures.and_then(|t| t.get(column)).ok_or_else(|| {
                GmxError::InvalidInput("too few temperatures for simulated tempering".into())
            })?;
            name += &format!("T = {} (K)", format_general(f64::from(*t), 6, false));
        }
        columns.push(name);
    }
    // Not in the files that must look as before there were states.
    if ir.epc != 0 && fep.init_lambda_without_states < 0.0 {
        columns.push(format!("pV ({energy})"));
    }
    Ok(head + &xvg::legend(&columns, format)?)
}
