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
// Ported from: src/gromacs/mdlib/ebin.cpp @ ee69e670

//! Energy terms with their sums since the last energy frame and over the whole simulation
//! (`t_ebin`).

use gmx_core::units::names;
use gmx_core::{GmxError, GmxResult};
use gmx_io::cpt::EnergyHistory;
use gmx_io::ctext::{format_exp, pad_left};
use gmx_io::edr::{Energy, EnergyName};
use gmx_topology::ifunc::{ALL_INTERACTION_FUNCTIONS, InteractionFunction};

/// Which value [`EnergyBins::table`] shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableValue {
    /// The last one.
    Current,
    /// The average over the simulation.
    Average,
}

/// Energy terms and their sums (`t_ebin`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EnergyBins {
    names: Vec<EnergyName>,
    energies: Vec<Energy>,
    num_steps: i64,
    num_sum: i64,
    simulation_sums: Vec<f64>,
    num_steps_simulation: i64,
    num_sum_simulation: i64,
}

/// The unit of a term with the name of an interaction function.
fn unit_of(name: &str) -> &'static str {
    use InteractionFunction as F;
    match ALL_INTERACTION_FUNCTIONS.iter().rfind(|f| f.info().long_name == name) {
        Some(F::DistanceRestraintViolations) => names::LENGTH,
        Some(F::OrientationRestraintDeviations) => "obs",
        Some(F::Temperature) => names::TEMPERATURE,
        Some(F::PressureDispersionCorrection | F::Pressure) => names::PRESSURE,
        _ => names::ENERGY,
    }
}

impl EnergyBins {
    /// Adds terms and returns the index of the first (`getSpace`). Without a unit it
    /// follows from the name, which is that of an interaction function then.
    pub fn add_terms<S: AsRef<str>>(&mut self, names: &[S], unit: Option<&str>) -> usize {
        let index = self.names.len();
        self.names.extend(names.iter().map(|name| {
            let name = name.as_ref();
            EnergyName { name: name.to_owned(), unit: unit.unwrap_or_else(|| unit_of(name)).into() }
        }));
        self.energies.resize(self.names.len(), Energy { e: 0.0, sum_sq_dev: 0.0, esum: 0.0 });
        self.simulation_sums.resize(self.names.len(), 0.0);
        index
    }

    /// Names and units of the terms.
    #[must_use]
    pub fn names(&self) -> &[EnergyName] {
        &self.names
    }

    /// The last values, with the sums since [`Self::reset_sums`].
    #[must_use]
    pub fn energies(&self) -> &[Energy] {
        &self.energies
    }

    /// Steps since [`Self::reset_sums`].
    #[must_use]
    pub fn num_steps(&self) -> i64 {
        self.num_steps
    }

    /// Values in the sums since [`Self::reset_sums`].
    #[must_use]
    pub fn num_sum(&self) -> i64 {
        self.num_sum
    }

    /// Steps of the simulation.
    #[must_use]
    pub fn num_steps_simulation(&self) -> i64 {
        self.num_steps_simulation
    }

    /// Values in the sums over the simulation.
    #[must_use]
    pub fn num_sum_simulation(&self) -> i64 {
        self.num_sum_simulation
    }

    fn range(&self, start: usize, n: usize) -> GmxResult<std::ops::Range<usize>> {
        let end = start.saturating_add(n);
        if end > self.names.len() {
            return Err(GmxError::InvalidInput(format!(
                "energies out of range: {n} from {start} of {}",
                self.names.len()
            )));
        }
        Ok(start..end)
    }

    /// Sets the terms from `start`; with `accumulate` also adds them to the sums
    /// (`addValues`).
    ///
    /// # Errors
    /// If there are not so many terms.
    pub fn add_values(&mut self, start: usize, values: &[f32], accumulate: bool) -> GmxResult<()> {
        // Upstream has the count in an `int`.
        let m = self.num_sum as i32;
        self.add(start, values.iter().copied(), accumulate, |e| f64::from(m) * f64::from(e))
    }

    /// As [`Self::add_values`], for those `values` that are `used` (`addValuesIndexed`).
    /// The deviation from the average is rounded differently there: the product of the
    /// value and the count is in single precision.
    ///
    /// # Errors
    /// If there are not so many terms, or the two lists differ in length.
    pub fn add_used_values(
        &mut self,
        start: usize,
        used: &[bool],
        values: &[f32],
        accumulate: bool,
    ) -> GmxResult<()> {
        if used.len() != values.len() {
            return Err(GmxError::InvalidInput("energies and their selection differ".into()));
        }
        let m = self.num_sum as i32;
        let values = values.iter().zip(used).filter(|(_, used)| **used).map(|(v, _)| *v);
        self.add(start, values, accumulate, |e| f64::from(m as f32 * e))
    }

    fn add(
        &mut self,
        start: usize,
        values: impl Iterator<Item = f32> + Clone,
        accumulate: bool,
        times_count: impl Fn(f32) -> f64,
    ) -> GmxResult<()> {
        let range = self.range(start, values.clone().count())?;
        let m = self.num_sum as i32;
        let invmm = if m == 0 { 0.0 } else { (1.0 / f64::from(m)) / (f64::from(m) + 1.0) };
        let sums = self.simulation_sums[range.clone()].iter_mut();
        for ((energy, sum), value) in self.energies[range].iter_mut().zip(sums).zip(values) {
            let e = f64::from(value);
            energy.e = e;
            if !accumulate {
                continue;
            }
            if m == 0 {
                energy.sum_sq_dev = 0.0;
                energy.esum = e;
            } else {
                let diff = energy.esum - times_count(value);
                energy.sum_sq_dev += diff * diff * invmm;
                energy.esum += e;
            }
            *sum += e;
        }
        Ok(())
    }

    /// Counts a step, and with `accumulated` its values (`incrementCount`).
    pub fn count_step(&mut self, accumulated: bool) {
        self.num_steps += 1;
        self.num_steps_simulation += 1;
        if accumulated {
            self.num_sum += 1;
            self.num_sum_simulation += 1;
        }
    }

    /// Starts new sums, but for those of the simulation, with the next values
    /// (`resetSums`).
    pub fn reset_sums(&mut self) {
        self.num_steps = 0;
        self.num_sum = 0;
    }

    /// The sums as a checkpoint stores them. As upstream, those without a value keep what
    /// `history` has.
    pub fn fill_history(&self, history: &mut EnergyHistory) {
        history.num_steps = self.num_steps;
        history.num_sum = self.num_sum;
        history.num_steps_sim = self.num_steps_simulation;
        history.num_sum_sim = self.num_sum_simulation;
        if self.num_sum > 0 {
            history.sum_sq_dev = self.energies.iter().map(|e| e.sum_sq_dev).collect();
            history.sum = self.energies.iter().map(|e| e.esum).collect();
        }
        if self.num_sum_simulation > 0 {
            history.sum_sim.clone_from(&self.simulation_sums);
        }
    }

    /// Continues with the sums of a checkpoint (`restoreFromEnergyHistory`).
    ///
    /// # Errors
    /// If it has another number of terms.
    pub fn restore(&mut self, history: &EnergyHistory) -> GmxResult<()> {
        let n = self.names.len();
        let sums = [&history.sum, &history.sum_sq_dev];
        if (history.num_sum > 0 && sums.iter().any(|s| s.len() != n))
            || (history.num_sum_sim > 0 && history.sum_sim.len() != n)
        {
            return Err(GmxError::InvalidInput(format!(
                "Mismatch between number of energies in run input ({n}) and checkpoint file \
                 ({} or {}).",
                history.sum.len(),
                history.sum_sim.len()
            )));
        }
        self.num_steps = history.num_steps;
        self.num_sum = history.num_sum;
        self.num_steps_simulation = history.num_steps_sim;
        self.num_sum_simulation = history.num_sum_sim;
        for (i, energy) in self.energies.iter_mut().enumerate() {
            let with = history.num_sum > 0;
            energy.sum_sq_dev = if with { history.sum_sq_dev[i] } else { 0.0 };
            energy.esum = if with { history.sum[i] } else { 0.0 };
            self.simulation_sums[i] =
                if history.num_sum_sim > 0 { history.sum_sim[i] } else { 0.0 };
        }
        Ok(())
    }

    /// `n` terms from `start` as a table for the log file with `per_line` columns
    /// (`pr_ebin`).
    ///
    /// # Errors
    /// If there are not so many terms.
    pub fn table(
        &self,
        start: usize,
        n: usize,
        per_line: usize,
        value: TableValue,
        with_names: bool,
    ) -> GmxResult<String> {
        let mut s = String::new();
        let columns: Vec<usize> = self.range(start, n)?.collect();
        for line in columns.chunks(per_line.max(1)) {
            if with_names {
                for &i in line {
                    let name = &self.names[i].name;
                    s += &if name.starts_with("Pres") {
                        // Not to be taken for an energy.
                        pad_left(&format!("{name} ({})", names::PRESSURE), 15)
                    } else {
                        pad_left(name, 15)
                    };
                }
                s.push('\n');
            }
            for &i in line {
                let v = match value {
                    TableValue::Current => self.energies[i].e,
                    TableValue::Average if self.num_sum_simulation > 0 => {
                        self.simulation_sums[i] / self.num_sum_simulation as f64
                    }
                    TableValue::Average => {
                        s += "    N/A         ";
                        continue;
                    }
                };
                s += "   ";
                s += &pad_left(&format_exp(v, 5), 12);
            }
            s.push('\n');
        }
        Ok(s)
    }
}
