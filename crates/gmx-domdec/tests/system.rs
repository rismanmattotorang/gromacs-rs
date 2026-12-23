// SPDX-License-Identifier: LGPL-2.1-or-later
//! The reach of interactions between cells and the smallest cell for the branches that the
//! reference runs do not take: options of the user, long bonded interactions, no pair list.
//! The expected values are worked out by hand from `getSystemInfo`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_domdec::bonded_distance::{BondedDistance, BondedDistances};
use gmx_domdec::system::{CUTOFF_INFINITE, Options, SystemInfo, UpdateGroups};
use gmx_io::tpr;
use gmx_testkit::refdata;
use gmx_topology::InteractionFunction as F;

fn distances(two: f32, multi: f32) -> BondedDistances {
    let d = |r, function| Some(BondedDistance { r, function, atoms: [0, 1] });
    BondedDistances { two_body: d(two, None), multi_body: d(multi, Some(F::Angles)) }
}

struct Case {
    options: Options,
    two: f32,
    multi: f32,
    range: f32,
    rlist: Option<f32>,
    groups: bool,
}

impl Default for Case {
    fn default() -> Self {
        Self {
            options: Options::default(),
            two: 0.4,
            multi: 0.5,
            range: 0.3,
            rlist: None,
            groups: false,
        }
    }
}

/// A peptide with constraints and virtual sites; the pair list has a cut-off of 1 nm here.
fn info(case: &Case) -> (SystemInfo, Vec<String>, [bool; 2]) {
    let input = tpr::read_file(refdata::path("tpr/alanine-vsite.tpr")).unwrap();
    let (mut ir, mtop) = (input.ir.unwrap(), input.mtop.unwrap());
    ir.rlist = case.rlist.unwrap_or(1.0);
    assert!(mtop.ftype_count(F::Constraints) > 0);
    let sizes: Vec<Vec<usize>> = mtop.moltype.iter().map(|m| vec![m.atoms.len()]).collect();
    let groups = case.groups.then_some(UpdateGroups { sizes: &sizes, max_radius: 0.1 });
    let mut called = [false; 2];
    let (mut bonded_called, mut range_called) = (false, false);
    let result = SystemInfo::new(
        &mtop,
        &ir,
        groups,
        0.2,
        &case.options,
        &mut || {
            bonded_called = true;
            Ok(distances(case.two, case.multi))
        },
        &mut || {
            range_called = true;
            Ok((case.range, "range".to_owned()))
        },
    )
    .unwrap();
    called[0] = bonded_called;
    called[1] = range_called;
    (result.0, result.1, called)
}

#[test]
fn bonded_interactions_within_the_cut_off() {
    let (info, log, called) = info(&Case::default());
    assert_eq!(called, [true, true]);
    assert!(info.have_inter_domain_bondeds && info.have_inter_domain_multi_body_bondeds);
    assert!(info.may_have_split_constraints && info.may_have_split_settles);
    assert!(!info.molecules_are_always_whole && !info.use_update_groups);
    assert_eq!(info.cutoff, 1.0);
    // 10% more than the longest of several atoms; that of two atoms only counts beyond
    // the cut-off.
    assert_eq!(info.min_cutoff_for_multi_body, 1.1 * 0.5);
    assert!(!info.filter_bonded_communication && info.increase_multi_body_cutoff);
    assert_eq!(info.constraint_communication_range, 0.3);
    assert_eq!(info.cellsize_limit, 1.1 * 0.5);
    assert_eq!(
        log,
        [
            "Minimum cell size due to atom displacement: 0.200 nm",
            "Initial maximum distances in bonded interactions:",
            "    two-body bonded interactions: 0.400 nm, Exclusion, atoms 1 2",
            "  multi-body bonded interactions: 0.500 nm, Angle, atoms 1 2",
            "Minimum cell size due to bonded interactions: 0.550 nm",
            "range",
            "Estimated maximum distance required for P-LINCS: 0.300 nm",
        ]
    );
}

#[test]
fn bonded_interactions_near_and_beyond_the_cut_off() {
    // Just below the cut-off the margin is cut off at it.
    let (near, _, _) = info(&Case { multi: 0.95, ..Case::default() });
    assert_eq!(near.min_cutoff_for_multi_body, 1.0);
    assert!(!near.filter_bonded_communication);
    // One of the two beyond it: 10% more than the longer, and only atoms with bonded
    // interactions are sent beyond the cut-off.
    for (two, multi) in [(2.0, 0.3), (0.3, 2.0)] {
        let (far, _, _) = info(&Case { two, multi, ..Case::default() });
        assert_eq!(far.min_cutoff_for_multi_body, 1.1 * 2.0);
        assert!(far.filter_bonded_communication && far.increase_multi_body_cutoff);
        assert_eq!((far.cutoff, far.cellsize_limit), (1.0, 1.1 * 2.0));
    }
    // Without bonded communication the cut-off itself grows.
    let options = Options { use_bonded_communication: false, ..Options::default() };
    let (all, _, _) = info(&Case { options, two: 2.0, ..Case::default() });
    assert_eq!((all.cutoff, all.min_cutoff_for_multi_body), (1.1 * 2.0, 1.1 * 2.0));
    assert!(!all.filter_bonded_communication && !all.increase_multi_body_cutoff);
    let (short, _, _) = info(&Case { options, ..Case::default() });
    assert_eq!((short.cutoff, short.min_cutoff_for_multi_body), (1.0, 1.1 * 0.5));
}

#[test]
fn distances_of_the_user() {
    // -rdd: the bonded distances are not looked for.
    for (rdd, filter) in [(0.6, false), (1.5, true)] {
        let options = Options { minimum_communication_range: rdd, ..Options::default() };
        let (info, log, called) = info(&Case { options, ..Case::default() });
        assert_eq!(called, [false, true]);
        assert_eq!(info.min_cutoff_for_multi_body, rdd);
        assert_eq!(info.filter_bonded_communication, filter);
        assert!(!info.increase_multi_body_cutoff);
        assert_eq!((info.cutoff, info.cellsize_limit), (1.0, rdd));
        assert_eq!(log[1], format!("Minimum cell size due to bonded interactions: {rdd:.3} nm"));
        let options = Options { use_bonded_communication: false, ..options };
        let (info, _, _) = self::info(&Case { options, ..Case::default() });
        assert_eq!(info.cutoff, rdd.max(1.0));
        assert!(!info.filter_bonded_communication);
    }
    // -rcon: the range of the constraints is not estimated.
    let options = Options { constraint_communication_range: 0.9, ..Options::default() };
    let (info, log, called) = info(&Case { options, ..Case::default() });
    assert_eq!(called, [true, false]);
    assert_eq!((info.constraint_communication_range, info.cellsize_limit), (0.9, 0.9));
    assert_eq!(
        log.last().unwrap(),
        "User supplied maximum distance required for P-LINCS: 0.900 nm"
    );
}

#[test]
fn constraints_that_bound_the_cell() {
    let (info, log, _) = info(&Case { range: 0.8, ..Case::default() });
    assert_eq!(info.cellsize_limit, 0.8);
    assert_eq!(
        log.last().unwrap(),
        "This distance will limit the DD cell size, you can override this with -rcon"
    );
    // Not when another limit is as large.
    let (info, log, _) = self::info(&Case { range: 1.1 * 0.5, ..Case::default() });
    assert_eq!(info.cellsize_limit, 1.1 * 0.5);
    assert!(log.last().unwrap().starts_with("Estimated maximum distance"));
}

#[test]
fn update_groups_and_no_pair_list() {
    // One group for each molecule: nothing is ever cut, and distances between cells are
    // two radii longer than those between atoms.
    let options = Options { minimum_communication_range: 0.6, ..Options::default() };
    let (info, log, called) = info(&Case { groups: true, options, ..Case::default() });
    assert_eq!(called, [false, false]);
    assert!(info.use_update_groups && info.molecules_are_always_whole);
    assert!(!info.have_inter_domain_bondeds && !info.have_inter_domain_multi_body_bondeds);
    assert!(!info.may_have_split_constraints && !info.may_have_split_settles);
    assert_eq!((info.cutoff, info.max_update_group_radius), (1.0 + 2.0 * 0.1, 0.1));
    assert_eq!((info.min_cutoff_for_multi_body, info.cellsize_limit), (0.0, 0.2));
    assert!(log[0].starts_with("Using update groups, nr "), "{log:?}");
    assert!(log[0].ends_with(" atoms, max. radius 0.100 nm\n"), "{log:?}");
    assert_eq!(log.len(), 2);
    // Without a pair list the cut-off never matters.
    let (info, _, _) = self::info(&Case { rlist: Some(0.0), ..Case::default() });
    assert_eq!(info.cutoff, CUTOFF_INFINITE);
    assert_eq!(info.min_cutoff_for_multi_body, 1.1 * 0.5);
}
