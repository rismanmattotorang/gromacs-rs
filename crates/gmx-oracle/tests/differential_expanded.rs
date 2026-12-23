// SPDX-License-Identifier: LGPL-2.1-or-later
//! Walks over the states of an expanded ensemble, against `expandedEnsembleUpdateLambdaState`
//! and `PrintFreeEnergyInfoToFile` of GROMACS (T0).
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;

use gmx_integrate::energy::data::EnergyData;
use gmx_integrate::expanded::{ExpandedEnsemble, ExpandedHistory};
use gmx_io::tpr::{ExpandedVals, FepVals, InputRec, SimTempVals};
use gmx_oracle::expanded::{ExpandedSettings, update};
use gmx_testkit::Gen;
use gmx_testkit::cmp::assert_bits_eq;
use gmx_topology::InteractionFunction as F;

fn vectors(h: &ExpandedHistory) -> [&Vec<f32>; 11] {
    [
        &h.histogram,
        &h.weights,
        &h.free_energies,
        &h.min_variance,
        &h.variance,
        &h.accumulated_plus,
        &h.accumulated_minus,
        &h.accumulated_plus_squared,
        &h.accumulated_minus_squared,
        &h.transitions,
        &h.empirical_transitions,
    ]
}

/// All numbers in the order of the shim. One NaN is as good as another.
fn reals(h: &ExpandedHistory) -> Vec<f32> {
    let all = vectors(h).into_iter().flatten().copied().chain([h.delta]);
    all.map(|v| if v.is_nan() { f32::NAN } else { v }).collect()
}

fn samples(h: &ExpandedHistory) -> Vec<i32> {
    let all = h.samples.iter().chain(&h.samples_equilibration).copied();
    all.chain([i32::from(h.is_equilibrated)]).collect()
}

fn without_sign_of_nan(log: &str) -> String {
    log.replace("-nan", " nan")
}

#[test]
fn walks_are_those_of_upstream() {
    const WALKS: i32 = 600;
    const MOVES: i64 = 60;
    let mut g = Gen::new(20_270_301);
    let mut seen: BTreeMap<String, i32> = BTreeMap::new();
    let mut count = |what: &str| *seen.entry(what.to_owned()).or_default() += 1;
    for walk in 0..WALKS {
        let n = g.int(2, 9) as usize;
        let weights = g.int(0, 5) as i32;
        let uses_acceptance = (1..=3).contains(&weights);
        let (perturbed, tempering) = g.pick(&[(true, false), (false, true), (true, true)]);
        let interval = g.int(1, 20);
        let equilibrium = g.pick(&[0, 0, 0, 1, 2, 3, 4, 5, 6]);
        let separate: [bool; 7] = std::array::from_fn(|i| i == 0 || g.chance(0.3));
        let temperatures: Vec<f32> = (0..n).map(|i| 280.0 + g.f32(5.0, 12.0) * i as f32).collect();
        let settings = ExpandedVals {
            init_lambda_weights: (0..n)
                .map(|i| if i > 0 && walk % 3 == 0 { g.f32(-3.0, 3.0) } else { 0.0 })
                .collect(),
            init_lambda_counts: (0..n)
                .map(|_| if walk % 4 == 0 { g.int(0, 8) as f32 } else { 0.0 })
                .collect(),
            init_wl_histogram_counts: (0..n)
                .map(|_| if walk % 5 == 0 { g.f32(0.0, 8.0) } else { 0.0 })
                .collect(),
            nstexpanded: interval as i32,
            elmcmove: g.int(0, 4) as i32,
            elamstats: weights,
            lmc_repeats: g.pick(&[1, 1, 2, 5]),
            gibbsdeltalam: g.pick(&[-1, -1, 0, 1, 2, 20]),
            lmc_forced_nstart: g.pick(&[0, 0, 0, 1, 3]),
            lmc_seed: g.int(-100_000, 1 << 30) as i32,
            mc_temp: g.f32(200.0, 400.0),
            symmetrized_t_matrix: g.chance(0.5),
            nst_tij: g.pick(&[-1, 1, 4, 10]) * interval as i32,
            minvarmin: g.pick(&[1, 2, 5]),
            c_range: if uses_acceptance { g.int(0, (n as i64 - 1) / 2) as i32 } else { 7 },
            wl_scale: g.f32(0.3, 0.95),
            wl_ratio: g.f32(0.05, 0.9),
            init_wl_delta: g.pick(&[0.0, 0.3, 1.0, 5.0]),
            wl_oneovert: g.chance(0.5),
            elmceq: if equilibrium == 2 && !(4..=5).contains(&weights) { 0 } else { equilibrium },
            equil_steps: g.int(1, 30 * interval) as i32,
            equil_samples: g.int(1, 50) as i32,
            equil_n_at_lam: g.int(1, 5) as i32,
            equil_wl_delta: g.f32(0.01, 1.0),
            equil_ratio: g.f32(0.05, 0.9),
        };
        let all_lambda: [Vec<f64>; 7] = std::array::from_fn(|_| {
            (0..n).map(|i| (i as f64 + g.f64(0.0, 0.5)) / n as f64).collect()
        });
        let ir = InputRec {
            efep: if perturbed { 4 } else { 0 },
            sim_temp: tempering,
            expanded: true,
            simtempvals: Some(SimTempVals {
                temperatures: temperatures.clone(),
                ..Default::default()
            }),
            fepvals: FepVals {
                n_lambda: n as i32,
                all_lambda: all_lambda.clone(),
                separate_dvdl: separate,
                ..FepVals::default()
            },
            expandedvals: Some(settings.clone()),
            ..InputRec::default()
        };
        let mut ours = ExpandedEnsemble::new(&ir).unwrap().unwrap();
        let mut state = g.int(0, n as i64 - 1) as i32;
        // How far apart the states are: up to where nothing is exchanged.
        let spread = g.pick(&[0.0, 1.0, 5.0, 40.0, 300.0]);
        let first_step = g.pick(&[0, 1 << 33]) * interval;
        for i in 1..=MOVES {
            let step = first_step + i * interval;
            let current = state as usize;
            let delta_h: Vec<f64> = (0..n)
                .map(|i| if i == current { 0.0 } else { g.f64(-0.3, 1.0) * spread })
                .collect();
            let potential = g.f32(-20_000.0, -10_000.0);
            let mut energies = EnergyData::new(1, n);
            energies.term[F::PotentialEnergy.index()] = potential;
            for (i, e) in delta_h.iter().enumerate() {
                energies.foreign.accumulate(1 + i, *e, &[0.0; 7]);
            }
            let s = &settings;
            let mut theirs = ExpandedSettings {
                num_states: n as i32,
                weights,
                move_: s.elmcmove,
                equilibrium: s.elmceq,
                repeats: s.lmc_repeats,
                gibbs_range: s.gibbsdeltalam,
                forced_start: s.lmc_forced_nstart,
                seed: s.lmc_seed,
                min_variance_min: s.minvarmin,
                c_range: s.c_range,
                one_over_t: s.wl_oneovert.into(),
                equilibrium_steps: s.equil_steps,
                equilibrium_samples: s.equil_samples,
                equilibrium_state_samples: s.equil_n_at_lam,
                transition_interval: s.nst_tij,
                symmetrized: s.symmetrized_t_matrix.into(),
                perturbed: perturbed.into(),
                tempering: tempering.into(),
                log_interval: (interval * g.pick(&[1, 1, 3])) as i32,
                state,
                separate: separate.map(i32::from),
                mc_temperature: s.mc_temp,
                scale: s.wl_scale,
                ratio: s.wl_ratio,
                initial_delta: s.init_wl_delta,
                equilibrium_delta: s.equil_wl_delta,
                equilibrium_ratio: s.equil_ratio,
                potential,
                min_variance_constant: 0.0,
                step,
            };
            let (mut their_samples, mut their_reals) =
                (samples(&ours.history), reals(&ours.history));
            // SAFETY: the state exists, there are at most as many guesses as states, the
            // intervals are not zero, and energies are finite.
            let result = unsafe {
                update(
                    &mut theirs,
                    &all_lambda.concat(),
                    &delta_h,
                    &temperatures,
                    &mut their_samples,
                    &mut their_reals,
                )
            }
            .unwrap();
            let what = format!("walk {walk}, move {i}, {settings:?}");
            let (next, text) = match (ours.update(&energies, state, step), result) {
                (Ok((next, mut log)), Some((their_next, their_log))) => {
                    log += &ours.log(state, theirs.log_interval.into(), step);
                    assert_eq!(next, their_next, "{what}");
                    assert_eq!(
                        without_sign_of_nan(&log),
                        without_sign_of_nan(&their_log),
                        "{what}"
                    );
                    (next, log)
                }
                (Err(_), None) => {
                    count("no state is chosen");
                    break;
                }
                // F-139: before upstream finds that no state is chosen, it reads a number behind
                // the end of a list. What is there differs from machine to machine, and with a
                // large number upstream stays in its state instead of stopping. With repeats of
                // the move that is the state at the start of the repeat that fails, which is
                // not seen from here: any state is taken.
                (Err(e), Some(_))
                    if e.to_string().contains("choosing new lambda state with a Gibbs move") =>
                {
                    count("no state is chosen, upstream stays by what is behind its list");
                    break;
                }
                (ours, theirs) => panic!("{what}: {ours:?} instead of {theirs:?}"),
            };
            assert_eq!(samples(&ours.history), their_samples, "{what}");
            their_reals.iter_mut().filter(|v| v.is_nan()).for_each(|v| *v = f32::NAN);
            assert_bits_eq(&reals(&ours.history), &their_reals, &what);
            assert_eq!(theirs.min_variance_constant, 0.0, "{what}");
            count(&format!("weights {weights}, move {}", s.elmcmove));
            if next != state {
                count("other state");
            }
            for part in ["equilibrated", "weights are now", "Empirical", "nan"] {
                if text.contains(part) {
                    count(part);
                }
            }
            // What a checkpoint has is enough to go on.
            if g.chance(0.1) {
                let stored = ours.stored_history();
                let before = reals(&ours.history);
                ours = ExpandedEnsemble::new(&ir).unwrap().unwrap();
                ours.restore(&stored).unwrap();
                if (4..=5).contains(&weights) || uses_acceptance {
                    count("restored");
                    let (h, a) = (5 * n, 4 * n * n);
                    let after = reals(&ours.history);
                    if uses_acceptance {
                        assert_bits_eq(&after[n..h + a], &before[n..h + a], &what);
                    } else {
                        assert_bits_eq(&after[..2 * n], &before[..2 * n], &what);
                    }
                }
            }
            state = next;
        }
    }
    println!("{seen:#?}");
    for weights in 0..=5 {
        for move_ in 0..=4 {
            assert!(seen[&format!("weights {weights}, move {move_}")] > 100);
        }
    }
    for part in ["equilibrated", "weights are now", "Empirical", "other state", "restored"] {
        assert!(seen[part] > 100, "{part}");
    }
}
