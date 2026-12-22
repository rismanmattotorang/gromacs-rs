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
// Ported from: src/gromacs/mdlib/expanded.cpp @ ee69e670
// Ported from: src/gromacs/mdlib/expanded_internal.cpp @ ee69e670
// Ported from: src/gromacs/mdtypes/df_history.cpp @ ee69e670

//! Expanded ensembles: a Monte Carlo walk over λ states or temperatures during a run, with
//! weights that are improved on the way (`expandedEnsembleUpdateLambdaState`).
//!
//! The weights follow from Wang-Landau sampling, or from the free energies between
//! neighbouring states by the Bennett acceptance ratio, with averages for several guesses of
//! the free energy at once (the range of `weight-c-range`).
//!
//! These are as upstream, though they look like mistakes:
//! * the variance of the acceptance towards the next state is always zero, because of a
//!   comparison with the wrong sign (F-136);
//! * weighted Wang-Landau sampling takes the largest logarithm of the weights off only from
//!   the states up to the one that has it (F-137).
//!
//! These cases are errors here, as the results of upstream come from memory that belongs to
//! something else, or it stops:
//! * more guesses of the free energy than states (F-138);
//! * no state is chosen by a Gibbs move, for which rounding suffices (F-139).
//!
//! A walk that goes on from a checkpoint is the same as without interruption, if the
//! lengths of constraints do not depend on λ.

use gmx_core::random::{RandomDomain, ThreeFry2x64, UniformRealDistribution};
use gmx_core::units::BOLTZ;
use gmx_core::{GmxError, GmxResult};
use gmx_io::cpt::FreeEnergyHistory;
use gmx_io::ctext::{fmt_f, format_exp, format_general};
use gmx_io::tpr::{ExpandedVals, FepVals, InputRec, NUM_FEP_COMPONENTS};
use gmx_topology::InteractionFunction;

use crate::energy::data::EnergyData;
use crate::leapfrog::bad;

/// Names of the components, as in the log.
const COMPONENT_NAMES: [&str; NUM_FEP_COMPONENTS] = [
    "fep-lambdas",
    "mass-lambdas",
    "coul-lambdas",
    "vdw-lambdas",
    "bonded-lambdas",
    "restraint-lambdas",
    "temperature-lambdas",
];
const TEMPERATURE: usize = 6;

/// How the weights are calculated (`LambdaWeightCalculation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Weights {
    Constant,
    Metropolis,
    Barker,
    MinimumVariance,
    WangLandau,
    WeightedWangLandau,
}

impl Weights {
    fn from_i32(v: i32) -> GmxResult<Self> {
        Ok(match v {
            0 => Self::Constant,
            1 => Self::Metropolis,
            2 => Self::Barker,
            3 => Self::MinimumVariance,
            4 => Self::WangLandau,
            5 => Self::WeightedWangLandau,
            other => return Err(bad(&format!("weights of an expanded ensemble of type {other}"))),
        })
    }

    /// `EWL`
    fn is_wang_landau(self) -> bool {
        matches!(self, Self::WangLandau | Self::WeightedWangLandau)
    }

    fn uses_acceptance(self) -> bool {
        matches!(self, Self::Metropolis | Self::Barker | Self::MinimumVariance)
    }
}

/// How the next state is chosen (`LambdaMoveCalculation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Move {
    Stay,
    Metropolis,
    Barker,
    Gibbs,
    MetropolizedGibbs,
}

impl Move {
    fn from_i32(v: i32) -> GmxResult<Self> {
        Ok(match v {
            0 => Self::Stay,
            1 => Self::Metropolis,
            2 => Self::Barker,
            3 => Self::Gibbs,
            4 => Self::MetropolizedGibbs,
            other => return Err(bad(&format!("moves of an expanded ensemble of type {other}"))),
        })
    }
}

/// When the weights stop to change (`LambdaWeightWillReachEquilibrium`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Equilibrium {
    Never,
    Always,
    WangLandauDelta,
    SamplesOfEachState,
    Steps,
    Samples,
    Ratio,
}

impl Equilibrium {
    fn from_i32(v: i32) -> GmxResult<Self> {
        Ok(match v {
            0 => Self::Never,
            1 => Self::Always,
            2 => Self::WangLandauDelta,
            3 => Self::SamplesOfEachState,
            4 => Self::Steps,
            5 => Self::Samples,
            6 => Self::Ratio,
            other => {
                return Err(bad(&format!("equilibration of an expanded ensemble of type {other}")));
            }
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Never => "no",
            Self::Always => "yes",
            Self::WangLandauDelta => "wl-delta",
            Self::SamplesOfEachState => "number-all-lambda",
            Self::Steps => "number-steps",
            Self::Samples => "number-samples",
            Self::Ratio => "count-ratio",
        }
    }
}

/// What the walk over the states has collected (`df_history_t`). Matrices are stored by
/// rows, one per state.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExpandedHistory {
    /// The weights no longer change.
    pub is_equilibrated: bool,
    /// Samples of each state since the start or since the weights are fixed.
    pub samples: Vec<i32>,
    /// As `samples`, with those of the run input at the start.
    pub samples_equilibration: Vec<i32>,
    /// Histogram of Wang-Landau sampling.
    pub histogram: Vec<f32>,
    /// What a visit changes a weight by in Wang-Landau sampling.
    pub delta: f32,
    /// Weights (k T).
    pub weights: Vec<f32>,
    /// Free energies (k T).
    pub free_energies: Vec<f32>,
    /// Corrections of the weights for minimum variance.
    pub min_variance: Vec<f32>,
    /// Standard deviations of the free energies.
    pub variance: Vec<f32>,
    /// Sums of the acceptance towards the next state for each guess of the free energy.
    pub accumulated_plus: Vec<f32>,
    /// Sums of the acceptance towards the previous state.
    pub accumulated_minus: Vec<f32>,
    /// Sums of the squares towards the next state.
    pub accumulated_plus_squared: Vec<f32>,
    /// Sums of the squares towards the previous state.
    pub accumulated_minus_squared: Vec<f32>,
    /// Sums of the probabilities of moves between the states.
    pub transitions: Vec<f32>,
    /// Numbers of moves between the states.
    pub empirical_transitions: Vec<f32>,
}

impl ExpandedHistory {
    fn new(n: usize) -> Self {
        let (vector, matrix) = (vec![0.0; n], vec![0.0; n * n]);
        Self {
            samples: vec![0; n],
            samples_equilibration: vec![0; n],
            histogram: vector.clone(),
            weights: vector.clone(),
            free_energies: vector.clone(),
            min_variance: vector.clone(),
            variance: vector,
            accumulated_plus: matrix.clone(),
            accumulated_minus: matrix.clone(),
            accumulated_plus_squared: matrix.clone(),
            accumulated_minus_squared: matrix.clone(),
            transitions: matrix.clone(),
            empirical_transitions: matrix,
            ..Self::default()
        }
    }

    fn check(&self, n: usize) -> GmxResult<()> {
        let vectors = [
            &self.histogram,
            &self.weights,
            &self.free_energies,
            &self.min_variance,
            &self.variance,
        ];
        let matrices = [
            &self.accumulated_plus,
            &self.accumulated_minus,
            &self.accumulated_plus_squared,
            &self.accumulated_minus_squared,
            &self.transitions,
            &self.empirical_transitions,
        ];
        let fits = self.samples.len() == n
            && self.samples_equilibration.len() == n
            && vectors.iter().all(|v| v.len() == n)
            && matrices.iter().all(|m| m.len() == n * n);
        if fits { Ok(()) } else { Err(bad("the history of another number of lambda states")) }
    }
}

/// What a neighbour of the current state gives for the best guess of the free energy.
#[derive(Debug, Clone, Copy, Default)]
struct Estimate {
    /// Difference between the guess and what is known of the free energy.
    mismatch: f32,
    /// Variance of the acceptance from the current state.
    omega: f32,
    free_energy: f32,
    variance: f32,
}

/// `FindMinimum`
fn best(estimates: &[Estimate]) -> Estimate {
    let mut best = estimates.first().copied().unwrap_or_default();
    for e in estimates {
        if e.mismatch < best.mismatch {
            best = *e;
        }
    }
    best
}

/// The weight of a move that changes the energy by `difference` k T
/// (`calculateAcceptanceWeight`).
fn acceptance_weight(metropolis: bool, difference: f32) -> f32 {
    let weight = match (metropolis, difference < 0.0) {
        (false, true) => 1.0 / (1.0 + f64::from(difference.exp())),
        (false, false) => {
            let e = f64::from((-difference).exp());
            e / (1.0 + e)
        }
        (true, true) => 1.0,
        (true, false) => return (-difference).exp(),
    };
    weight as f32
}

/// `<a²>/<a>² - 1`
fn relative_variance(average: f32, average_square: f32) -> f32 {
    (f64::from(average_square / (average * average)) - 1.0) as f32
}

fn square(v: f32) -> f32 {
    v * v
}

fn mean(sum: f32, count: i32) -> f32 {
    sum / count as f32
}

/// `GenerateGibbsProbabilities` for all states of `weights`. Returns the sum, too.
fn gibbs_probabilities(weights: &[f32], p: &mut [f64]) -> f64 {
    let mut largest = weights.first().copied().unwrap_or(0.0);
    for &w in weights {
        if w > largest {
            largest = w;
        }
    }
    let mut sum = 0.0;
    for w in weights {
        sum += f64::from((w - largest).exp());
    }
    for (p, w) in p.iter_mut().zip(weights) {
        *p = f64::from((w - largest).exp()) / sum;
    }
    sum
}

/// `GenerateWeightedGibbsProbabilities`
fn weighted_gibbs_probabilities(weights: &[f32], histogram: &[f32], delta: f32) -> Vec<f64> {
    let mut e: Vec<f32> = weights
        .iter()
        .zip(histogram)
        .map(|(w, &count)| w + if count == 0.0 { (count + delta).ln() } else { count.ln() })
        .collect();
    let mut place = 0;
    for i in 1..e.len() {
        if e[place] < e[i] {
            place = i;
        }
    }
    // The largest is read again for each state, and is zero from its own place on (F-137).
    for i in 0..e.len() {
        e[i] -= e[place];
    }
    let sum = e.iter().fold(0.0, |sum, e| sum + f64::from(e.exp()));
    e.iter().map(|e| f64::from(e.exp()) / sum).collect()
}

/// Whether all numbers are between `ratio` and `1 / ratio` of their mean
/// (`CheckHistogramRatios`).
fn is_flat(histogram: &[f32], ratio: f32) -> bool {
    let mean = histogram.iter().fold(0.0, |sum: f32, v| sum + v);
    if mean == 0.0 {
        return false;
    }
    let mean = mean / histogram.len() as f32;
    histogram.iter().all(|v| {
        let scaled = v / mean;
        f64::from(scaled) < 1.0 / f64::from(ratio) && scaled > ratio
    })
}

/// A walk over λ states, temperatures, or both.
#[derive(Debug, Clone)]
pub struct ExpandedEnsemble {
    num_states: usize,
    settings: ExpandedVals,
    weights: Weights,
    move_: Move,
    equilibrium: Equilibrium,
    /// Reference temperatures of the states in simulated tempering.
    temperatures: Option<Vec<f32>>,
    perturbed: bool,
    fep: FepVals,
    /// What was collected.
    pub history: ExpandedHistory,
}

impl ExpandedEnsemble {
    /// The walk of a run at its start (`init_expanded_ensemble`), or `None` for a run with one
    /// ensemble.
    ///
    /// # Errors
    /// `InvalidInput` for settings that contradict each other.
    pub fn new(ir: &InputRec) -> GmxResult<Option<Self>> {
        if !ir.expanded {
            return Ok(None);
        }
        let settings =
            ir.expandedvals.clone().ok_or_else(|| bad("an expanded ensemble without settings"))?;
        let fep = ir.fepvals.clone();
        let n = usize::try_from(fep.n_lambda).unwrap_or(0);
        let temperatures = match &ir.simtempvals {
            Some(s) if ir.sim_temp => Some(s.temperatures.clone()),
            _ if ir.sim_temp => return Err(bad("simulated tempering without temperatures")),
            _ => None,
        };
        let starts = [
            &settings.init_lambda_weights,
            &settings.init_lambda_counts,
            &settings.init_wl_histogram_counts,
        ];
        if n == 0
            || fep.all_lambda.iter().any(|l| l.len() != n)
            || starts.iter().any(|v| v.len() != n)
            || temperatures.as_ref().is_some_and(|t| t.len() != n)
        {
            return Err(bad("the numbers of lambda states of the ensemble contradict each other"));
        }
        let weights = Weights::from_i32(settings.elamstats)?;
        let guesses = usize::try_from(settings.c_range).map(|c| c.saturating_mul(2));
        if weights.uses_acceptance() && !guesses.is_ok_and(|g| g < n) {
            return Err(bad(&format!(
                "weight-c-range is {}, but twice of it must be less than the number of lambda \
                 states, {n}",
                settings.c_range
            )));
        }
        let mut history = ExpandedHistory::new(n);
        history.delta = settings.init_wl_delta;
        history.weights.clone_from(&settings.init_lambda_weights);
        history.free_energies.clone_from(&settings.init_lambda_weights);
        history.samples_equilibration =
            settings.init_lambda_counts.iter().map(|&c| c as i32).collect();
        history.histogram.clone_from(&settings.init_wl_histogram_counts);
        Ok(Some(Self {
            num_states: n,
            weights,
            move_: Move::from_i32(settings.elmcmove)?,
            equilibrium: Equilibrium::from_i32(settings.elmceq)?,
            settings,
            temperatures,
            perturbed: ir.efep != 0,
            fep,
            history,
        }))
    }

    /// Steps between moves.
    #[must_use]
    pub fn interval(&self) -> i64 {
        i64::from(self.settings.nstexpanded)
    }

    /// The reference temperature of a state, for simulated tempering.
    #[must_use]
    pub fn temperature(&self, state: i32) -> Option<f32> {
        let state = usize::try_from(state).ok()?;
        self.temperatures.as_ref()?.get(state).copied()
    }

    /// The history as checkpoints have it.
    #[must_use]
    pub fn stored_history(&self) -> FreeEnergyHistory {
        let h = &self.history;
        let (acceptance, wang_landau) =
            (self.weights.uses_acceptance(), self.weights.is_wang_landau());
        let sums = |v: &Vec<f32>| acceptance.then(|| v.clone());
        FreeEnergyHistory {
            is_equilibrated: Some(h.is_equilibrated),
            num_samples_statistics: Some(h.samples.clone()),
            num_samples_equilibration: Some(h.samples_equilibration.clone()),
            wang_landau_histogram: wang_landau.then(|| h.histogram.clone()),
            wang_landau_delta: wang_landau.then_some(h.delta),
            weights: Some(h.weights.clone()),
            free_energies: Some(h.free_energies.clone()),
            min_variance: sums(&h.min_variance),
            variance: sums(&h.variance),
            accumulated_plus: sums(&h.accumulated_plus),
            accumulated_minus: sums(&h.accumulated_minus),
            accumulated_plus_squared: sums(&h.accumulated_plus_squared),
            accumulated_minus_squared: sums(&h.accumulated_minus_squared),
            transitions: Some(h.transitions.clone()),
            empirical_transitions: Some(h.empirical_transitions.clone()),
        }
    }

    /// Goes on with the history of a checkpoint. What it does not have is zero, as upstream.
    ///
    /// # Errors
    /// `InvalidInput` when it is of another number of states.
    pub fn restore(&mut self, from: &FreeEnergyHistory) -> GmxResult<()> {
        let mut h = ExpandedHistory::new(self.num_states);
        h.is_equilibrated = from.is_equilibrated.unwrap_or(false);
        h.delta = from.wang_landau_delta.unwrap_or(0.0);
        for (to, from) in [
            (&mut h.samples, &from.num_samples_statistics),
            (&mut h.samples_equilibration, &from.num_samples_equilibration),
        ] {
            if let Some(from) = from {
                to.clone_from(from);
            }
        }
        for (to, from) in [
            (&mut h.histogram, &from.wang_landau_histogram),
            (&mut h.weights, &from.weights),
            (&mut h.free_energies, &from.free_energies),
            (&mut h.min_variance, &from.min_variance),
            (&mut h.variance, &from.variance),
            (&mut h.accumulated_plus, &from.accumulated_plus),
            (&mut h.accumulated_minus, &from.accumulated_minus),
            (&mut h.accumulated_plus_squared, &from.accumulated_plus_squared),
            (&mut h.accumulated_minus_squared, &from.accumulated_minus_squared),
            (&mut h.transitions, &from.transitions),
            (&mut h.empirical_transitions, &from.empirical_transitions),
        ] {
            if let Some(from) = from {
                to.clone_from(from);
            }
        }
        h.check(self.num_states)?;
        self.history = h;
        Ok(())
    }

    /// The energies of the current configuration in all states, in units of their k T and
    /// relative to the current state.
    fn reduced_energies(&self, energies: &EnergyData, state: usize) -> Vec<f32> {
        let potential = f64::from(energies.term[InteractionFunction::PotentialEnergy.index()]);
        let delta_h = |i: usize| energies.foreign.delta_h(i);
        (0..self.num_states)
            .map(|i| {
                let Some(t) = &self.temperatures else {
                    return (delta_h(i) / (f64::from(self.settings.mc_temp) * BOLTZ)) as f32;
                };
                // Without the kinetic energy: masses that change are not taken into account.
                let [t, current] = [t[i], t[state]].map(f64::from);
                let tempering = potential * (1.0 / t - 1.0 / current) / BOLTZ;
                if self.perturbed {
                    (delta_h(i) / (t * BOLTZ) + tempering) as f32
                } else {
                    tempering as f32
                }
            })
            .collect()
    }

    /// Counts a sample of `state`, improves the weights and chooses the state for the next
    /// steps (`expandedEnsembleUpdateLambdaState`). Returns it and text for the log.
    ///
    /// # Errors
    /// `InvalidInput` for a state that does not exist or other numbers of states;
    /// `SimulationInstability` when the probabilities make no sense.
    pub fn update(
        &mut self,
        energies: &EnergyData,
        state: i32,
        step: i64,
    ) -> GmxResult<(i32, String)> {
        let n = self.num_states;
        let current = usize::try_from(state)
            .ok()
            .filter(|&s| s < n)
            .ok_or_else(|| bad(&format!("there is no lambda state {state}")))?;
        if self.perturbed && energies.foreign.num_lambda() != n {
            return Err(bad("too few energies at foreign lambda values"));
        }
        self.history.check(n)?;
        let mut log = String::new();
        for samples in [&mut self.history.samples, &mut self.history.samples_equilibration] {
            samples[current] = samples[current].wrapping_add(1);
        }

        let mut reduced = self.reduced_energies(energies, current);
        let mut weighted: Vec<f32> =
            self.history.weights.iter().zip(&reduced).map(|(w, e)| w - e).collect();
        for values in [&mut reduced, &mut weighted] {
            let mut largest = values[0];
            for &v in &values[1..] {
                if v > largest {
                    largest = v;
                }
            }
            values.iter_mut().for_each(|v| *v -= largest);
        }

        if self.update_weights(current, &reduced, &weighted, step)? {
            log += &format!(
                "\nStep {step}: Weights have equilibrated, using criteria: {}\n",
                self.equilibrium.name()
            );
        }
        let next = self.choose_state(current, &weighted, step)?;
        if self.weights.is_wang_landau() {
            self.reduce_delta(step, &mut log);
        }
        Ok((next as i32, log))
    }

    /// `CheckIfDoneEquilibrating`
    fn is_done_equilibrating(&self, step: i64) -> bool {
        let (s, h) = (&self.settings, &self.history);
        let all_have = |wanted: i32| h.samples_equilibration.iter().all(|&n| n >= wanted);
        if s.lmc_forced_nstart > 0 {
            return all_have(s.lmc_forced_nstart);
        }
        match self.equilibrium {
            Equilibrium::Never => false,
            Equilibrium::Always => true,
            Equilibrium::Steps => step >= i64::from(s.equil_steps),
            Equilibrium::Samples => self.total_samples() >= s.equil_samples,
            Equilibrium::SamplesOfEachState => all_have(s.equil_n_at_lam),
            Equilibrium::WangLandauDelta => {
                !(self.weights.is_wang_landau() && h.delta > s.equil_wl_delta)
            }
            Equilibrium::Ratio => {
                if self.weights.is_wang_landau() || self.weights == Weights::MinimumVariance {
                    return true;
                }
                // `lmc_forced_nstart` is not positive here.
                let free = |&n: &i32| n.wrapping_sub(s.lmc_forced_nstart) as f32;
                let counts: Vec<f32> = h.samples_equilibration.iter().map(free).collect();
                is_flat(&counts, s.equil_ratio)
            }
        }
    }

    fn total_samples(&self) -> i32 {
        self.history.samples_equilibration.iter().fold(0, |sum, &n| sum.wrapping_add(n))
    }

    /// `UpdateWeights`. Returns whether the weights are fixed from now on.
    fn update_weights(
        &mut self,
        state: usize,
        reduced: &[f32],
        weighted: &[f32],
        step: i64,
    ) -> GmxResult<bool> {
        if self.history.is_equilibrated {
            return Ok(false);
        }
        if self.is_done_equilibrating(step) {
            let h = &mut self.history;
            h.is_equilibrated = true;
            h.samples_equilibration.fill(0);
            h.samples.fill(0);
            return Ok(true);
        }
        if self.weights.is_wang_landau() {
            let h = &mut self.history;
            if self.weights == Weights::WangLandau {
                h.weights[state] -= h.delta;
                h.histogram[state] += 1.0;
            } else {
                let mut p = vec![0.0; self.num_states];
                gibbs_probabilities(weighted, &mut p);
                for (count, p) in h.histogram.iter_mut().zip(&p) {
                    *count += *p as f32;
                }
                let p = weighted_gibbs_probabilities(weighted, &h.histogram, h.delta);
                for (weight, p) in h.weights.iter_mut().zip(&p) {
                    *weight -= h.delta * *p as f32;
                }
            }
            let first = h.weights[0];
            h.weights.iter_mut().for_each(|w| *w -= first);
        }
        if self.weights.uses_acceptance() {
            self.update_free_energies(state, reduced)?;
        }
        Ok(false)
    }

    /// Improves the free energies between the current state and its neighbours. The best guess
    /// is the one that comes out again as the free energy.
    fn update_free_energies(&mut self, s: usize, reduced: &[f32]) -> GmxResult<()> {
        let n = self.num_states;
        let h = &mut self.history;
        let metropolis = self.weights == Weights::Metropolis;
        let mut free_energy: Vec<f32> = h.free_energies.windows(2).map(|w| w[1] - w[0]).collect();
        let mut variance: Vec<f32> =
            h.variance.windows(2).map(|w| square(w[1]) - square(w[0])).collect();
        let c_range = self.settings.c_range;
        let (mut lower, mut higher) = (Vec::new(), Vec::new());
        let here = h.samples[s];
        for (column, guess) in (-c_range..=c_range).enumerate() {
            let guess = guess as f32;
            let at = |row: usize| row * n + column;
            if s > 0 {
                let w = acceptance_weight(metropolis, guess - (reduced[s] - reduced[s - 1]));
                h.accumulated_minus[at(s)] += w;
                h.accumulated_minus_squared[at(s)] += w * w;
            }
            if s < n - 1 {
                let w = acceptance_weight(metropolis, -guess + (reduced[s + 1] - reduced[s]));
                h.accumulated_plus[at(s)] += w;
                h.accumulated_plus_squared[at(s)] += w * w;
            }
            // Averages of the acceptance from here and back, and of the squares.
            let averages = |sums: &[f32], squares: &[f32], row: usize, count: i32| {
                if count > 0 {
                    [mean(sums[at(row)], count), mean(squares[at(row)], count)]
                } else {
                    [0.0; 2]
                }
            };
            let minus = |row: usize, count: i32| {
                averages(&h.accumulated_minus, &h.accumulated_minus_squared, row, count)
            };
            let plus = |row: usize, count: i32| {
                averages(&h.accumulated_plus, &h.accumulated_plus_squared, row, count)
            };
            // With the samples of the upper and of the lower state.
            let mismatch = |others: i32, [upper, lower]: [i32; 2], known: f32| {
                if others > 0 {
                    let ratio = f64::from(upper) / f64::from(lower);
                    ((f64::from(guess) + ratio.ln()) - f64::from(known)).abs() as f32
                } else {
                    (guess - known).abs()
                }
            };
            if s > 0 {
                let others = h.samples[s - 1];
                let ([to, to2], [from, from2]) = (minus(s, here), plus(s - 1, others));
                check_acceptance(&[to, to2, from, from2])?;
                let mismatch = mismatch(others, [here, others], free_energy[s - 1]);
                let mut e = Estimate { mismatch, ..Default::default() };
                if here > 0 {
                    if to > 0.0 {
                        e.omega = relative_variance(to, to2);
                    }
                    if others > 0 {
                        let back = if from > 0.0 { relative_variance(from, from2) } else { 0.0 };
                        // Without overlap the energies are too far apart for averages.
                        e.free_energy = if to == 0.0 || from == 0.0 {
                            reduced[s] - reduced[s - 1]
                        } else {
                            (to.ln() - from.ln()) + guess
                        };
                        e.variance = ((1.0 / f64::from(here)) * f64::from(e.omega)
                            + (1.0 / f64::from(others)) * f64::from(back))
                            as f32;
                    }
                }
                lower.push(e);
            }
            if s < n - 1 {
                let others = h.samples[s + 1];
                let ([to, to2], [from, from2]) = (plus(s, here), minus(s + 1, others));
                check_acceptance(&[to, to2, from, from2])?;
                // `omega` stays zero: upstream wants a negative acceptance for it (F-136).
                let mismatch = mismatch(others, [others, here], free_energy[s]);
                let mut e = Estimate { mismatch, ..Default::default() };
                if here > 0 && others > 0 {
                    let back = if from > 0.0 { relative_variance(from, from2) } else { 0.0 };
                    e.free_energy = if from == 0.0 || to == 0.0 {
                        reduced[s + 1] - reduced[s]
                    } else {
                        (from.ln() - to.ln()) + guess
                    };
                    e.variance = ((1.0 / f64::from(others)) * f64::from(back)
                        + (1.0 / f64::from(here)) * f64::from(e.omega))
                        as f32;
                }
                higher.push(e);
            }
        }
        let (lower, higher) = (best(&lower), best(&higher));
        if s > 0 {
            (free_energy[s - 1], variance[s - 1]) = (lower.free_energy, lower.variance);
        }
        if s < n - 1 {
            (free_energy[s], variance[s]) = (higher.free_energy, higher.variance);
        }
        if self.weights == Weights::MinimumVariance
            && h.samples.iter().all(|&count| count >= self.settings.minvarmin)
        {
            let omega = lower.omega + higher.omega;
            let correction = if omega > 0.0 { (0.5 * f64::from(omega.ln())) as f32 } else { 0.0 };
            // Upstream takes off the correction of the first state (`minvar_const`), but as the
            // first state has only a next one, that is zero (F-136).
            h.min_variance[s] = correction;
        }
        h.free_energies[0] = 0.0;
        h.variance[0] = 0.0;
        h.weights[0] = h.free_energies[0] + h.min_variance[0];
        for i in 1..n {
            h.free_energies[i] = free_energy[i - 1] + h.free_energies[i - 1];
            h.variance[i] = (variance[i - 1] + square(h.variance[i - 1])).sqrt();
            h.weights[i] = h.free_energies[i] + h.min_variance[i];
        }
        Ok(())
    }

    /// `ChooseNewLambda`
    fn choose_state(&mut self, start: usize, weighted: &[f32], step: i64) -> GmxResult<usize> {
        let (n, s) = (self.num_states, &self.settings);
        let samples = &self.history.samples_equilibration;
        if !self.weights.is_wang_landau()
            && s.lmc_forced_nstart > 0
            && samples[n - 1] <= s.lmc_forced_nstart
        {
            // Go through the states first, to have some samples of each.
            let enough = samples[start] == s.lmc_forced_nstart;
            return Ok(if enough { (start + 1).min(n - 1) } else { start });
        }
        let mut rng =
            ThreeFry2x64::<0>::new(i64::from(s.lmc_seed) as u64, RandomDomain::ExpandedEnsemble);
        let mut uniform = UniformRealDistribution::<f32>::standard();
        let mut state = start;
        // These two keep their values from one repeat to the next, as upstream. The state after
        // the last, which rounding can lead to, never has a remainder.
        let mut accepted: f32 = 0.0;
        let mut remainder = vec![0.0; n + 1];
        let mut p = vec![0.0; n];
        for repeat in 0..s.lmc_repeats {
            rng.restart(step as u64, i64::from(repeat) as u64)?;
            uniform.reset();
            let (mut propose, mut accept) = (vec![0.0; n], vec![0.0; n]);
            let mut next = state;
            match self.move_ {
                Move::Stay => {}
                Move::Gibbs | Move::MetropolizedGibbs => {
                    let (first, last) = match usize::try_from(s.gibbsdeltalam) {
                        Ok(range) => {
                            (state.saturating_sub(range), state.saturating_add(range).min(n - 1))
                        }
                        Err(_) => (0, n - 1),
                    };
                    let sum = gibbs_probabilities(&weighted[first..=last], &mut p[first..=last]);
                    if self.move_ == Move::Gibbs {
                        propose[first..=last].copy_from_slice(&p[first..=last]);
                        accept[first..=last].fill(1.0);
                        let mut r = uniform.sample(&mut rng)?;
                        next = first;
                        // Nothing is chosen if they are NaN.
                        while next <= last {
                            if f64::from(r) <= p[next] {
                                break;
                            }
                            r = (f64::from(r) - p[next]) as f32;
                            next += 1;
                        }
                    } else {
                        for i in first..=last {
                            remainder[i] = 1.0 - p[i];
                        }
                        // Else the current state is the only one with any probability.
                        if remainder[state] != 0.0 {
                            for i in (first..=last).filter(|&i| i != state) {
                                propose[i] = p[i] / remainder[state];
                            }
                            let mut r = uniform.sample(&mut rng)?;
                            let mut trial = first;
                            while trial <= last {
                                let share = (p[trial] / remainder[state]) as f32;
                                if trial != state {
                                    if r <= share {
                                        break;
                                    }
                                    r -= share;
                                }
                                trial += 1;
                            }
                            accepted = 1.0;
                            let probability = (remainder[state] / remainder[trial]) as f32;
                            if probability < accepted {
                                accepted = probability;
                            }
                            if uniform.sample(&mut rng)? < accepted {
                                next = trial;
                            }
                        }
                        for i in first..=last {
                            let probability = if remainder[i] == 0.0 {
                                1.0
                            } else {
                                (remainder[state] / remainder[i]) as f32
                            };
                            accepted = if probability < 1.0 { probability } else { 1.0 };
                            accept[i] = f64::from(accepted);
                        }
                    }
                    if next > last {
                        if remainder[state] == 0.0 {
                            next = state;
                        } else {
                            return Err(self.no_state(sum, weighted, &p, first..=last));
                        }
                    }
                }
                Move::Metropolis | Move::Barker => {
                    let down = f64::from(uniform.sample(&mut rng)?) < 0.5;
                    let trial = if down { state.saturating_sub(1) } else { (state + 1).min(n - 1) };
                    let change = weighted[trial] - weighted[state];
                    if self.move_ == Move::Metropolis {
                        accepted = if change < 0.0 { change.exp() } else { 1.0 };
                        propose[state] = 0.0;
                        propose[trial] = 1.0;
                        accept[state] = 1.0;
                        accept[trial] = f64::from(accepted);
                    } else {
                        // Without a change, as at the ends, it is still that of the last repeat.
                        if change > 0.0 {
                            accepted = (1.0 / (1.0 + f64::from((-change).exp()))) as f32;
                        } else if change < 0.0 {
                            let e = f64::from(change.exp());
                            accepted = (e / (e + 1.0)) as f32;
                        }
                        propose[state] = f64::from(1.0 - accepted);
                        propose[trial] += f64::from(accepted);
                        accept[state] = 1.0;
                        accept[trial] = 1.0;
                    }
                    if uniform.sample(&mut rng)? < accepted {
                        next = trial;
                    }
                }
            }
            let row = &mut self.history.transitions[state * n..(state + 1) * n];
            for i in 0..n {
                row[i] = (f64::from(row[i]) + propose[i] * accept[i]) as f32;
                row[state] = (f64::from(row[state]) + propose[i] * (1.0 - accept[i])) as f32;
            }
            state = next;
        }
        self.history.empirical_transitions[start * n + state] += 1.0;
        Ok(state)
    }

    /// The error when no state is chosen.
    fn no_state(
        &self,
        sum: f64,
        weighted: &[f32],
        p: &[f64],
        states: std::ops::RangeInclusive<usize>,
    ) -> GmxError {
        let e = |v: f64| format!("{:>16}", format_exp(v, 10));
        let mut text = format!(
            "Something wrong in choosing new lambda state with a Gibbs move -- probably underflow \
             in weight determination.\nDenominator is: {:3} {}\n  i                dE        \
             numerator          weights\n",
            0,
            e(sum)
        );
        for i in states {
            let [de, numerator, weight] =
                [f64::from(weighted[i]), p[i], f64::from(self.history.weights[i])].map(e);
            text += &format!(" {i:2}  {de} {numerator} {weight}\n");
        }
        GmxError::SimulationInstability(text)
    }

    /// Makes the steps of Wang-Landau sampling smaller when all states were visited.
    fn reduce_delta(&mut self, step: i64, log: &mut String) {
        let (total, n) = (f64::from(self.total_samples()), self.num_states);
        let (s, h) = (&self.settings, &mut self.history);
        if s.wl_oneovert {
            let one_over_t = (n as f64 / total) as f32;
            if f64::from(h.delta) <= (total / (total - 1.00001)) * f64::from(one_over_t)
                && h.delta < s.init_wl_delta
            {
                h.delta = one_over_t;
                return;
            }
        }
        if is_flat(&h.histogram, s.wl_ratio) {
            h.histogram.fill(0.0);
            h.delta *= s.wl_scale;
            // Upstream prints 32 bits of the step.
            *log += &format!("\nStep {}: weights are now:", step as i32);
            for &w in &h.weights {
                *log += &format!(" {}", fmt_f(w.into(), 0, 5));
            }
            *log += "\n";
        }
    }

    /// The states with their weights for the log (`PrintFreeEnergyInfoToFile`), in steps that
    /// are a multiple of `interval`, that of the log. `state` is that of the current step.
    #[must_use]
    pub fn log(&self, state: i32, interval: i64, step: i64) -> String {
        // Upstream divides by zero without an interval (F-140).
        if interval == 0 || step % interval != 0 {
            return String::new();
        }
        let (n, h) = (self.num_states, &self.history);
        let moving = self.weights.is_wang_landau() && !h.is_equilibrated;
        let mut s = "             MC-lambda information\n".to_owned();
        if moving {
            let delta = format_general(h.delta.into(), 5, false);
            s += &format!("  Wang-Landau incrementor is: {delta:>11}\n");
        }
        let separate = &self.fep.separate_dvdl;
        s += "  N";
        for (i, name) in COMPONENT_NAMES.iter().enumerate() {
            if separate[i] {
                s += &format!("{name:>7}");
            } else if i == TEMPERATURE && self.temperatures.is_some() {
                s += &format!("{name:>10}");
            }
        }
        s += "    Count   ";
        let minimum_variance = self.weights == Weights::MinimumVariance;
        s += if minimum_variance {
            "W(in kT)   G(in kT)  dG(in kT)  dV(in kT)\n"
        } else {
            "G(in kT)  dG(in kT)\n"
        };
        let f = |v: f32| fmt_f(v.into(), 10, 5);
        for i in 0..n {
            s += &format!(" {:2}", i + 1);
            for (component, lambda) in self.fep.all_lambda.iter().enumerate() {
                if separate[component] {
                    s += &format!(" {}", fmt_f(lambda[i], 6, 3));
                } else if let (TEMPERATURE, Some(t)) = (component, &self.temperatures) {
                    s += &format!(" {}", fmt_f(t[i].into(), 8, 3));
                }
            }
            s += &match (moving, self.weights) {
                (true, Weights::WangLandau) => format!(" {:8}", h.histogram[i] as i32),
                (true, _) => format!(" {}", fmt_f(h.histogram[i].into(), 8, 3)),
                (false, _) => format!(" {:8}", h.samples_equilibration[i]),
            };
            s += &format!(" {}", f(h.weights[i]));
            if minimum_variance {
                s += &format!(" {}", f(h.free_energies[i]));
            }
            if i + 1 == n {
                s += &" ".repeat(if minimum_variance { 22 } else { 11 });
            } else if minimum_variance {
                let change = h.free_energies[i + 1] - h.free_energies[i];
                let variance = (square(h.variance[i + 1]) - square(h.variance[i])).sqrt();
                s += &format!(" {} {}", f(change), f(variance));
            } else {
                s += &format!(" {}", f(h.weights[i + 1] - h.weights[i]));
            }
            s += if usize::try_from(state) == Ok(i) { " <<\n" } else { "   \n" };
        }
        s += "\n";
        let interval = i64::from(self.settings.nst_tij);
        if interval > 0 && step > 0 && step % interval == 0 {
            s += "                     Transition Matrix\n";
            self.log_transitions(&h.transitions, &mut s);
            s += "                  Empirical Transition Matrix\n";
            self.log_transitions(&h.empirical_transitions, &mut s);
        }
        s
    }

    fn log_transitions(&self, matrix: &[f32], s: &mut String) {
        let (n, samples) = (self.num_states, &self.history.samples);
        for i in 1..=n {
            *s += &format!(" {i:11}");
        }
        *s += "\n";
        for i in 0..n {
            for j in 0..n {
                let v = if samples[i] <= 0 {
                    0.0
                } else if self.settings.symmetrized_t_matrix {
                    (matrix[i * n + j] + matrix[j * n + i])
                        / samples[i].wrapping_add(samples[j]) as f32
                } else {
                    matrix[i * n + j] / samples[i] as f32
                };
                *s += &format!(" {}", fmt_f(v.into(), 11, 8));
            }
            *s += &format!(" {:2}\n", i + 1);
        }
    }
}

fn check_acceptance(averages: &[f32]) -> GmxResult<()> {
    if averages.iter().all(|&a| a >= 0.0) {
        return Ok(());
    }
    // An assertion upstream.
    Err(GmxError::SimulationInstability(
        "By definition, the acceptance factors should all be nonnegative.".to_owned(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_of_equal_guesses_is_taken() {
        let guess =
            |mismatch, free_energy| Estimate { mismatch, free_energy, ..Estimate::default() };
        let found = best(&[guess(2.0, 1.0), guess(1.0, 2.0), guess(1.0, 3.0)]);
        assert_eq!(found.free_energy.to_bits(), 2.0_f32.to_bits());
    }
}
