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
// Ported from: src/gromacs/mdlib/mdebin_bar.cpp @ ee69e670

//! Free-energy samples in the energy file, for `dhdl` without a file of its own: raw values
//! or histograms between two energy frames (`t_mde_delta_h_coll`).

use super::output_setting;
use gmx_core::{GmxError, GmxResult};
use gmx_io::cpt::{DeltaHHistory, EnergyHistory};
use gmx_io::edr::{Block, SubBlock, block_id};
use gmx_io::tpr::{FepVals, InputRec, NUM_FEP_COMPONENTS};

/// What the samples are (`dhbtDH` and so on), as the file has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    DeltaH = 0,
    Dhdl = 1,
    Energy = 2,
    PressureVolume = 3,
    Expanded = 4,
}

#[derive(Debug, Clone, PartialEq)]
struct Samples {
    kind: Kind,
    /// Which component of λ, for [`Kind::Dhdl`].
    derivative: i32,
    lambda: Vec<f64>,
    values: Vec<f32>,
    max_values: usize,
    written: bool,
}

/// Bins and their width, when histograms are asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Histogram {
    num_bins: usize,
    width: f64,
}

/// A histogram that starts at `start` times the width of a bin.
struct Bins {
    start: i64,
    counts: Vec<i32>,
    /// All samples are in it: the last possible bin is empty.
    complete: bool,
}

impl Histogram {
    /// `mde_delta_h_make_hist`; `reverse` is that of the values with the opposite sign.
    fn count(self, values: &[f32], reverse: bool) -> GmxResult<Bins> {
        let factor = if reverse { -1.0 } else { 1.0 };
        let value = |v: &f32| factor * f64::from(*v);
        let min = values.iter().map(value).fold(
            f64::from(f32::MAX),
            |min, v| {
                if v < min { v } else { min }
            },
        );
        let n = self.num_bins;
        let last = n - 1;
        // The lowest value contributes most to the free energy, so it has to be in.
        // Beyond the integers it is the largest or smallest one; the conversion is undefined
        // upstream (finding F-73).
        let start = (min / self.width).floor() as i64;
        let low = start as f64 * self.width;
        let high = start.wrapping_add(n as i64).wrapping_add(1) as f64 * self.width;
        // What does not fit goes to the last bin.
        let bin = |v: f64| {
            if v >= low && v <= high { (((v - low) / self.width) as usize).min(last) } else { last }
        };
        let highest = values.iter().map(value).map(bin).max().unwrap_or(0);
        let complete = highest < last;
        // An empty bin at the end tells that all is there.
        let used = if complete { highest + 2 } else { n };
        let mut counts = Vec::new();
        counts
            .try_reserve_exact(used)
            .map_err(|_| GmxError::InvalidInput("dh_hist_size is too large".into()))?;
        counts.resize(used, 0);
        for v in values.iter().map(value) {
            counts[bin(v)] += 1;
        }
        Ok(Bins { start, counts, complete })
    }
}

impl Samples {
    fn new(kind: Kind, derivative: i32, lambda: Vec<f64>, max_values: usize) -> Self {
        Self { kind, derivative, lambda, values: Vec::new(), max_values, written: false }
    }

    fn push(&mut self, value: f64) -> GmxResult<()> {
        if self.values.len() >= self.max_values {
            return Err(GmxError::Internal("delta_h array not big enough!".into()));
        }
        self.values.push(value as f32);
        Ok(())
    }

    /// `mde_delta_h_handle_block`.
    fn block(&mut self, histogram: Option<Histogram>) -> GmxResult<Block> {
        let Some(histogram) = histogram else {
            // One value is enough here, but not for a histogram.
            self.written |= !self.values.is_empty();
            return Ok(Block {
                id: block_id::DH_RAW,
                sub: vec![
                    SubBlock::Int(vec![self.kind as i32, self.derivative]),
                    SubBlock::Double(self.lambda.clone()),
                    SubBlock::Float(self.values.clone()),
                ],
            });
        };
        let mut bins = Vec::new();
        if self.values.len() > 1 {
            bins.push(histogram.count(&self.values, false)?);
            // A second one, from the other side, for derivatives that do not fit. Upstream
            // looks at the index of the derivative: the first component has none.
            if !bins[0].complete && self.derivative != 0 {
                bins.push(histogram.count(&self.values, true)?);
            }
            self.written = true;
        }
        let mut lambda = match self.lambda[..] {
            [lambda] => vec![lambda, histogram.width],
            _ => vec![-1.0, histogram.width],
        };
        if self.lambda.len() > 1 {
            lambda.extend(&self.lambda);
        }
        let mut start = vec![bins.len() as i64, self.kind as i64];
        start.extend(bins.iter().map(|b| b.start));
        start.push(i64::from(self.derivative));
        let mut sub = vec![SubBlock::Double(lambda), SubBlock::Int64(start)];
        sub.extend(bins.into_iter().map(|b| SubBlock::Int(b.counts)));
        Ok(Block { id: block_id::DH_HISTOGRAM, sub })
    }
}

/// The samples since the last energy frame (`t_mde_delta_h_coll`).
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaHCollection {
    samples: Vec<Samples>,
    histogram: Option<Histogram>,
    /// Time of the first sample; without one yet, that of the frame before.
    start_time: f64,
    started: bool,
    delta_time: f64,
    start_lambda: f64,
    delta_lambda: f64,
    temperature: f64,
    native_lambda: Vec<f64>,
    native_components: Vec<i32>,
    lambda_index: i32,
}

/// The values of one step for [`DeltaHCollection::add`].
#[derive(Debug, Clone, Copy)]
pub struct DeltaHSample<'a> {
    /// The current state of an expanded ensemble.
    pub fep_state: i32,
    /// The total energy.
    pub energy: f32,
    /// pV (kJ/mol).
    pub pressure_volume: f32,
    /// dH/dλ of the components that are separate.
    pub dhdl: &'a [f64],
    /// Differences to the foreign λ that are written.
    pub delta_h: &'a [f64],
    /// Time (ps).
    pub time: f64,
}

/// Indices of the components of λ that are separate.
pub(super) fn separate(fep: &FepVals) -> impl Iterator<Item = usize> + '_ {
    (0..NUM_FEP_COMPONENTS).filter(|&i| fep.separate_dvdl[i])
}

/// The foreign λ that are written.
pub(super) fn written_lambdas(fep: &FepVals) -> GmxResult<std::ops::Range<usize>> {
    let range =
        usize::try_from(fep.lambda_start_n).ok().zip(usize::try_from(fep.lambda_stop_n).ok());
    range
        .map(|(start, stop)| start..stop.max(start))
        .filter(|r| r.is_empty() || fep.all_lambda.iter().all(|l| r.end <= l.len()))
        .ok_or_else(|| GmxError::InvalidInput("range of foreign lambda values".into()))
}

impl DeltaHCollection {
    /// For a run with the given parameters.
    ///
    /// # Errors
    /// If they contradict each other.
    pub fn new(ir: &InputRec) -> GmxResult<Self> {
        let fep = &ir.fepvals;
        let (nstenergy, nstcalcenergy) =
            (output_setting(ir, "nstenergy")?, output_setting(ir, "nstcalcenergy")?);
        let per_frame = nstenergy
            .checked_div(nstcalcenergy)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| GmxError::InvalidInput("nstenergy and nstcalcenergy".into()))?;
        let max_values = per_frame + 2;
        let start_lambda = fep.init_lambda_without_states;
        // With an old-style λ its value is all there is to say.
        let has_states = start_lambda < 0.0;
        let native = |component: usize| {
            let state = usize::try_from(fep.init_fep_state).ok();
            state.and_then(|state| fep.all_lambda[component].get(state)).copied().unwrap_or(-1.0)
        };
        let native_components: Vec<usize> =
            if has_states { separate(fep).collect() } else { Vec::new() };
        let expanded = has_states && ir.expandedvals.as_ref().is_some_and(|e| e.elmcmove > 0);
        let energy = has_states && fep.dhdl_print_energy != 0;
        let pressure = has_states && ir.epc > 0;

        // In the order of the columns of dhdl.xvg.
        let mut samples = Vec::new();
        let mut add = |kind: Kind, derivative: i32, lambda: Vec<f64>| {
            samples.push(Samples::new(kind, derivative, lambda, max_values));
        };
        if expanded {
            add(Kind::Expanded, 0, Vec::new());
        }
        if energy {
            add(Kind::Energy, 0, Vec::new());
        }
        if fep.dhdl_derivatives == 0 {
            for (i, _) in separate(fep).enumerate() {
                add(Kind::Dhdl, i as i32, vec![start_lambda]);
            }
        }
        for state in written_lambdas(fep)? {
            add(Kind::DeltaH, 0, separate(fep).map(|j| fep.all_lambda[j][state]).collect());
        }
        if pressure {
            add(Kind::PressureVolume, 0, Vec::new());
        }

        let num_bins = usize::try_from(fep.dh_hist_size).unwrap_or(0);
        let too_narrow = fep.dh_hist_spacing < f64::from(f32::EPSILON * 10.0);
        let nstdhdl = f64::from(fep.nstdhdl);
        Ok(Self {
            samples,
            histogram: (num_bins > 0 && !too_narrow)
                .then_some(Histogram { num_bins, width: fep.dh_hist_spacing }),
            start_time: 0.0,
            started: false,
            delta_time: ir.delta_t * nstdhdl,
            start_lambda,
            delta_lambda: fep.delta_lambda * nstdhdl,
            temperature: if ir.ensemble_temperature_setting == CONSTANT_ENSEMBLE_TEMPERATURE {
                f64::from(ir.ensemble_temperature)
            } else {
                0.0
            },
            native_lambda: native_components.iter().map(|&i| native(i)).collect(),
            native_components: native_components.iter().map(|&i| i as i32).collect(),
            lambda_index: if has_states { fep.init_fep_state } else { -1 },
        })
    }

    /// Adds the values of a step (`mde_delta_h_coll_add_dh`).
    ///
    /// # Errors
    /// If there are more steps than between two energy frames, or not as many values as the
    /// parameters tell.
    pub fn add(&mut self, sample: &DeltaHSample<'_>) -> GmxResult<()> {
        if !self.started {
            self.started = true;
            self.start_time = sample.time;
        }
        let (mut dhdl, mut delta_h) = (sample.dhdl.iter(), sample.delta_h.iter());
        for samples in &mut self.samples {
            let value = match samples.kind {
                Kind::DeltaH => delta_h.next().copied(),
                Kind::Dhdl => dhdl.next().copied(),
                Kind::Energy => Some(f64::from(sample.energy)),
                Kind::PressureVolume => Some(f64::from(sample.pressure_volume)),
                Kind::Expanded => Some(f64::from(sample.fep_state)),
            };
            samples.push(value.ok_or_else(|| {
                GmxError::InvalidInput("too few free-energy values for the energy file".into())
            })?)?;
        }
        Ok(())
    }

    /// The blocks of an energy frame (`mde_delta_h_coll_handle_block`). The samples that
    /// were written are dropped (`mde_delta_h_coll_reset`).
    ///
    /// # Errors
    /// If there is no memory for the histograms.
    pub fn take_blocks(&mut self) -> GmxResult<Vec<Block>> {
        let mut settings = vec![
            self.temperature,
            self.start_time,
            self.delta_time,
            self.start_lambda,
            self.delta_lambda,
        ];
        settings.extend(&self.native_lambda);
        let mut sub = vec![SubBlock::Double(settings)];
        if !self.native_components.is_empty() {
            let mut components = vec![self.lambda_index, self.native_components.len() as i32];
            components.extend(&self.native_components);
            sub.push(SubBlock::Int(components));
        }
        let mut blocks = vec![Block { id: block_id::FREE_ENERGY, sub }];
        for samples in &mut self.samples {
            blocks.push(samples.block(self.histogram)?);
            if samples.written {
                samples.values.clear();
                samples.written = false;
            }
        }
        self.started = false;
        Ok(blocks)
    }

    /// Adds the samples that no energy frame has yet to those of `history`
    /// (`mde_delta_h_coll_update_energyhistory`).
    ///
    /// Upstream keeps one history for the whole run and does not clear it, so that the
    /// second checkpoint also has the samples of the first (finding F-69). Without
    /// `history.delta_h` only the current ones are stored, which is what a restart needs.
    ///
    /// # Errors
    /// If `history` is of a run with other samples.
    pub fn fill_history(&self, history: &mut EnergyHistory) -> GmxResult<()> {
        let stored = history.delta_h.get_or_insert_with(|| DeltaHHistory {
            delta_h: vec![Vec::new(); self.samples.len()],
            ..DeltaHHistory::default()
        });
        if stored.delta_h.len() != self.samples.len() {
            return Err(GmxError::InvalidInput(
                "energy history number of delta_h histograms should match inputrec's number".into(),
            ));
        }
        for (stored, samples) in stored.delta_h.iter_mut().zip(&self.samples) {
            stored.extend_from_slice(&samples.values);
        }
        stored.start_time = self.start_time;
        stored.start_lambda = self.start_lambda;
        Ok(())
    }

    /// Continues with the samples of a checkpoint
    /// (`mde_delta_h_coll_restore_energyhistory`). As upstream, λ at the start remains that
    /// of the parameters.
    ///
    /// # Errors
    /// If the checkpoint has none, or others than the parameters tell.
    pub fn restore(&mut self, history: Option<&DeltaHHistory>) -> GmxResult<()> {
        let history = history
            .filter(|h| h.delta_h.len() == self.samples.len())
            .filter(|h| h.delta_h.iter().zip(&self.samples).all(|(h, s)| h.len() <= s.max_values))
            .ok_or_else(|| {
                GmxError::InvalidInput(
                    "the free-energy samples of the checkpoint do not match the run".into(),
                )
            })?;
        for (samples, values) in self.samples.iter_mut().zip(&history.delta_h) {
            samples.values.clone_from(values);
        }
        self.start_time = history.start_time;
        self.started = history.delta_h.first().is_some_and(|v| !v.is_empty());
        Ok(())
    }
}

/// `EnsembleTemperatureSetting::Constant`.
pub(super) const CONSTANT_ENSEMBLE_TEMPERATURE: i32 = 1;
