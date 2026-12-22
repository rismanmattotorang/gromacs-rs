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
// Ported from: src/gromacs/mdlib/freeenergyparameters.cpp @ ee69e670
// Ported from: src/gromacs/mdtypes/state.cpp @ ee69e670

//! The λ of each component during a run (`currentLambdas`).

use gmx_core::GmxResult;
use gmx_io::tpr::{FepVals, NUM_FEP_COMPONENTS};

use crate::leapfrog::bad;

/// λ of each component, in the order of [`crate::energy::data::LambdaComponent`].
pub type Lambdas = [f32; NUM_FEP_COMPONENTS];

fn at_state(fep: &FepVals, state: i32) -> GmxResult<Lambdas> {
    let mut out = Lambdas::default();
    for (out, of_states) in out.iter_mut().zip(&fep.all_lambda) {
        let value = usize::try_from(state).ok().and_then(|s| of_states.get(s));
        // Upstream goes on with what is in the memory.
        *out = *value.ok_or_else(|| bad(&format!("there is no lambda state {state}")))? as f32;
    }
    Ok(out)
}

/// The λ that a run is prepared with, before its first step (`initialize_lambdas`).
///
/// # Errors
/// `InvalidInput` when the state at the start does not exist.
pub fn initial_lambdas(fep: &FepVals) -> GmxResult<Lambdas> {
    if fep.init_lambda_without_states >= 0.0 {
        return Ok([fep.init_lambda_without_states as f32; NUM_FEP_COMPONENTS]);
    }
    at_state(fep, fep.init_fep_state)
}

/// The λ of a step (`currentLambdas`). `state` is the current λ state, or negative.
///
/// With `delta-lambda` they grow in every step, along the path of the states if there are
/// any, and stay at the ends of it.
///
/// # Errors
/// `InvalidInput` when the state does not exist.
pub fn current_lambdas(step: i64, fep: &FepVals, state: i32) -> GmxResult<Lambdas> {
    if fep.delta_lambda == 0.0 {
        return if state > -1 {
            at_state(fep, state)
        } else if fep.init_fep_state > -1 {
            at_state(fep, fep.init_fep_state)
        } else {
            Ok([fep.init_lambda_without_states as f32; NUM_FEP_COMPONENTS])
        };
    }
    let num_states = fep.all_lambda[0].len();
    if fep.all_lambda.iter().any(|l| l.len() != num_states) {
        return Err(bad("the components of lambda have different numbers of states"));
    }
    let start = if fep.init_fep_state > -1 {
        if num_states > 1 { f64::from(fep.init_fep_state) / (num_states - 1) as f64 } else { 0.0 }
    } else if fep.init_lambda_without_states > -1.0 {
        fep.init_lambda_without_states
    } else {
        0.0
    };
    let change = (step as f64 * fep.delta_lambda) as f32;
    let global = (start + f64::from(change)).max(0.0);
    if num_states == 0 {
        return Ok([global as f32; NUM_FEP_COMPONENTS]);
    }
    let place = global.min(1.0) * (num_states - 1) as f64;
    let left = place.floor() as usize;
    let right = (left + 1).min(num_states - 1);
    let between = place - left as f64;
    Ok(std::array::from_fn(|i| {
        let of_states = &fep.all_lambda[i];
        (of_states[left] + between * (of_states[right] - of_states[left])) as f32
    }))
}
