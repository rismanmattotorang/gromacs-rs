// SPDX-License-Identifier: LGPL-2.1-or-later
//! The interval between pair searches and the cut-off of the pair list that a run uses,
//! against `increaseNstlist` of GROMACS (T0).
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::panic)]

use gmx_integrate::list_tuning::{
    GPU_CLUSTERS, increase_interval, list_setup, radius_increase, tune_pair_list,
};
use gmx_integrate::verlet_buffer::{ClusterSizes, effective_atom_density};
use gmx_io::tpr;
use gmx_oracle::tuning::{Tuning, tune_pair_list as upstream};
use gmx_testkit::refdata;

const MD: i32 = 0;
const SD: i32 = 9;
const VV: i32 = 10;

fn cases(rlist: f32, efep: i32, gpu: i32) -> Vec<Tuning> {
    let mut out = Vec::new();
    for (integrator, etc) in [(MD, 5), (MD, 0), (SD, 0), (VV, 2), (VV, 0)] {
        for nstlist in [0, 1, 10, 20, 45, 100] {
            for wanted in [0, 1, 60, 400] {
                for (tolerance, pressure_tolerance) in
                    [(0.005, 0.5), (0.005, -1.0), (0.0005, 0.1), (0.1, -1.0), (-1.0, -1.0)]
                {
                    // `mdrun` refuses that before.
                    let without = tolerance < 0.0 && wanted > 0;
                    for box_factor in [1.0, 1.5] {
                        if !without {
                            out.push(Tuning {
                                nstlist,
                                integrator,
                                etc,
                                efep,
                                wanted,
                                gpu,
                                tolerance,
                                pressure_tolerance,
                                rlist,
                                box_factor,
                                ensemble_temperature: [-1.0, 250.0, 400.0][out.len() % 3],
                                ..Tuning::default()
                            });
                        }
                    }
                }
            }
        }
    }
    out
}

#[test]
fn intervals_and_cutoffs_are_those_of_upstream() {
    compare(0);
}

#[test]
fn those_for_graphics_cards_too() {
    compare(1);
}

fn compare(gpu: i32) {
    let (mut pruned, mut not_pruned, mut wide) = (0, 0, 0);
    let (mut longer, mut shorter, mut same, mut errors) = (0, 0, 0, 0);
    // The protein has so many kinds of atoms that each case takes seconds without optimization.
    for (name, every) in [
        ("spc216-pme-npt", 1),
        ("spc-methanol", 1),
        ("nonanol-fep", 3),
        ("alanine-vsite", 1),
        ("villin-pme", 97),
    ] {
        let path = refdata::path(&format!("tpr/{name}.tpr"));
        let input = tpr::read_file(&path).unwrap();
        let (mut ir, mtop) = (input.ir.unwrap(), input.mtop.unwrap());
        let x = input.state.x.unwrap();
        let mut cases: Vec<_> = cases(ir.rlist, ir.efep, gpu).into_iter().step_by(every).collect();
        // SAFETY: the integrators have dynamics, no tolerance is zero, and the boxes are not
        // smaller than those of the files.
        unsafe { upstream(&path, &mut cases) }.unwrap();
        for c in &cases {
            let settings = (name, c);
            let (i, j) = (c.cluster_i as usize, c.cluster_j as usize);
            assert!(i.min(j) >= 4, "larger clusters need no more than those of 4");
            // On a card the increase is that of 4x8, too.
            let clusters = [(4, 4), (4, 8), (8, 8)]
                .map(|(i, j)| ClusterSizes { i, j })
                .into_iter()
                .filter(|s| (*s == GPU_CLUSTERS) == (gpu == 1))
                .find(|&s| radius_increase(s, 1.0) == c.increase)
                .unwrap();
            ir.nstlist = c.nstlist;
            ir.e_i = c.integrator;
            ir.etc = c.etc;
            ir.verletbuf_tol = c.tolerance;
            ir.verlet_buffer_pressure_tolerance = c.pressure_tolerance;
            ir.rlist = c.rlist;
            ir.ensemble_temperature = c.ensemble_temperature;
            ir.ensemble_temperature_setting = i32::from(c.ensemble_temperature >= 0.0);
            let b = input.state.box_.map(|v| v.map(|e| c.box_factor * e));
            let density = effective_atom_density(&x, &b, ir.rcoulomb.max(ir.rvdw)).unwrap();
            assert_eq!(density, c.density, "{settings:?}");

            let wanted = (c.wanted > 0).then_some(c.wanted);
            let mut whole = ir.clone();
            let messages = tune_pair_list(&mut whole, &mtop, &x, &b, wanted, clusters);
            let mut second = ir.clone();
            second.rlist = c.rlist_first;
            let message = increase_interval(&mut second, &mtop, &b, density, wanted, clusters);
            assert_eq!(messages.is_err(), c.error == 1, "{settings:?}");
            assert_eq!(message.is_err(), c.error == 1, "{settings:?}");
            let (Ok(messages), Ok(message)) = (messages, message) else {
                errors += 1;
                continue;
            };
            for ir in [&whole, &second] {
                assert_eq!((ir.nstlist, ir.rlist), (c.nstlist_last, c.rlist_last), "{settings:?}");
            }
            // The inner list of dynamic pruning.
            for k in 0..2 {
                let size = c.size_j[k] as usize;
                if size != 4 && size != 8 {
                    continue;
                }
                let sizes = ClusterSizes { i: if gpu == 1 { 8 } else { 4 }, j: size };
                // The increase of the radius is for the clusters of the build.
                if sizes != clusters {
                    let text = list_setup(&whole, &mtop, density, sizes, true).unwrap().1;
                    assert!(text.contains(&format!("{}x{} pair-list", 4, size)));
                    continue;
                }
                let (pruning, text) = list_setup(&whole, &mtop, density, sizes, true).unwrap();
                let got = pruning.map_or((-1, whole.rlist), |p| (p.interval, p.radius));
                assert_eq!(got, (c.nstlist_prune[k], c.rlist_inner[k]), "{settings:?}");
                let theirs = c.setup_text(k).replace("dynamic, rolling pruning", "dynamic pruning");
                assert_eq!(text.trim(), theirs.trim(), "{settings:?}");
                if pruning.is_some() {
                    pruned += 1
                } else {
                    not_pruned += 1
                }
                wide += usize::from(size == 8);
            }
            assert_eq!(message.clone().unwrap_or_default(), c.message().trim(), "{settings:?}");
            let first = (c.rlist != c.rlist_first).then(|| {
                assert!(messages[0].starts_with("Changing rlist from "), "{settings:?}");
            });
            assert_eq!(messages.len(), first.iter().count() + message.iter().count());
            assert_eq!(messages.last().filter(|_| message.is_some()), message.as_ref());
            *match c.nstlist_last.cmp(&c.nstlist) {
                std::cmp::Ordering::Greater => &mut longer,
                std::cmp::Ordering::Less => &mut shorter,
                std::cmp::Ordering::Equal => &mut same,
            } += 1;
        }
    }
    println!("inner lists: {pruned}, none: {not_pruned}, {wide} with 4x8");
    assert!(pruned > 100 && not_pruned > 100);
    println!("{longer} longer, {shorter} shorter, {same} same, {errors} errors");
    assert!(longer > 1000 && shorter > 300 && same > 1000 && errors > 100);
}
