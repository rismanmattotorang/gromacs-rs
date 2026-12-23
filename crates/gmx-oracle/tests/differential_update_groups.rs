// SPDX-License-Identifier: LGPL-2.1-or-later
//! Update groups against the pinned GROMACS for the systems of all run inputs of
//! `tests/refdata`: the groups of each molecule type, or the reason why there are none, and
//! their largest radius at several temperatures, bit for bit.

#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use gmx_constraints::update_groups::{
    REASONS, Usage, groupings, has_constraints_or_vsites, max_radius, usable,
};
use gmx_io::tpr;
use gmx_oracle::groups::update_groups;
use gmx_testkit::refdata;

#[test]
fn groups_and_radii_are_those_of_upstream() {
    // Unknown, none (a minimization), and from cold to hot enough that angles open fully.
    let temperatures = [-1.0_f32, 0.0, 1.0, 100.0, 298.15, 300.0, 600.0, 3000.0, 30000.0];
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let (mut files, mut with_groups, mut several, mut radii) = (0, 0, 0, Vec::new());
    for dir in ["tpr", "ranks", "runs"] {
        let mut paths: Vec<_> = std::fs::read_dir(refdata::path(dir))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "tpr"))
            .collect();
        paths.sort();
        for path in paths {
            let what = path.display().to_string();
            let Ok(input) = tpr::read_file(&path) else { continue };
            let Some(mtop) = input.mtop.as_ref() else { continue };
            let theirs = update_groups(&path, &temperatures).expect(&what);
            files += 1;
            assert_eq!(has_constraints_or_vsites(mtop), theirs.constraints_or_vsites, "{what}");
            match (groupings(mtop).unwrap(), &theirs.groups) {
                (Ok(ours), Ok(theirs_groups)) => {
                    assert_eq!(&ours, theirs_groups, "{what}");
                    for (molecule, groups) in mtop.moltype.iter().zip(&ours) {
                        assert_eq!(groups.iter().sum::<usize>(), molecule.atoms.len(), "{what}");
                    }
                    for (t, want) in temperatures.iter().zip(&theirs.radii) {
                        let got = max_radius(mtop, &ours, *t).unwrap();
                        assert_eq!(got.to_bits(), want.to_bits(), "{what} at {t} K: {got} {want}");
                    }
                    with_groups += 1;
                    several += usize::from(ours.iter().flatten().any(|&size| size > 1));
                    radii.push(theirs.radii.clone());
                }
                (Err(ours), Err(theirs)) => {
                    assert_eq!(ours, theirs, "{what}");
                    assert!(REASONS.contains(&ours));
                    *reasons.entry(ours.to_owned()).or_default() += 1;
                }
                (ours, theirs) => panic!("{what}: {ours:?} {theirs:?}"),
            }
        }
    }
    eprintln!("{files} files, {with_groups} with groups, {several} with larger ones; {reasons:?}");
    assert!(files > 100 && with_groups > 50 && several > 30, "{files} {with_groups} {several}");
    assert!(reasons.len() >= 3, "{reasons:?}");
    // The temperature matters for some systems and not for others.
    assert!(radii.iter().any(|r| r[1] != r[5] && r[5] != r[6]));
    assert!(radii.iter().any(|r| r[0] != r[5]));
    assert!(radii.iter().any(|r| r[5] > 0.0 && r.iter().all(|v| *v == r[0])));
}

/// The systems of the reference files changed at random, so that there are groups of all
/// kinds: bonds become constraints, water gets constraints in place of SETTLE, angles go
/// missing or are perturbed, virtual sites get other weights or another construction, and
/// some constraints are flexible.
#[test]
fn groups_of_changed_systems_are_those_of_upstream() {
    use gmx_testkit::Gen;
    use gmx_topology::{IParams, InteractionFunction as F};
    let temperatures = [-1.0_f32, 0.0, 300.0, 2000.0];
    let dir = std::env::temp_dir().join(format!("gmx-update-groups-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("changed.tpr");
    let mut g = Gen::new(0x6202);
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let (mut with_groups, mut by_angles, mut differs) = (0, 0, 0);
    let (mut unused_types, mut refused) = (0, 0);
    let mut sizes: BTreeMap<usize, usize> = BTreeMap::new();
    for name in [
        "tpr/alanine-vsite",
        "tpr/alanine-posres",
        "tpr/glycine-nocons",
        "tpr/villin-pme",
        "tpr/spc-methanol",
        "tpr/tip5p",
        "tpr/spc216-rf-nh",
        "tpr/vsite-test",
        "tpr/nonanol-fep",
        "ranks/lysozyme",
        "runs/em-steep-solute",
    ] {
        let base = tpr::read_file(refdata::path(&format!("{name}.tpr"))).unwrap();
        for round in 0..40 {
            let mut input = base.clone();
            let mtop = input.mtop.as_mut().unwrap();
            let params = &mut mtop.ffparams;
            // A type of constraint for bonds that become one: an own one or a new one.
            let own = params.functype.iter().position(|f| *f == F::Constraints);
            let mut kinds: Vec<i32> = own.into_iter().map(|k| k as i32).collect();
            for _ in 0..2 {
                let d = g.f32(0.09, 0.16);
                let d_b = if g.chance(0.2) { g.f32(0.09, 0.16) } else { d };
                params.functype.push(F::Constraints);
                params.iparams.push(IParams::Constraint { d_a: d, d_b });
                kinds.push(params.iparams.len() as i32 - 1);
            }
            let flexible = g.chance(0.05);
            for p in &mut params.iparams {
                match p {
                    IParams::VirtualSite { a, b, .. } if g.chance(0.9) => {
                        *a = g.pick(&[-0.1, 0.2, 0.3, 0.5, 0.7]);
                        *b = g.pick(&[-0.1, 0.2, 0.3, 0.5, 0.7]);
                    }
                    IParams::Harmonic { r_b, kr_b, .. } if g.chance(0.05) => {
                        if g.chance(0.5) {
                            *r_b += 1.0;
                        } else {
                            *kr_b *= 0.5;
                        }
                    }
                    IParams::Constraint { d_a, d_b } if flexible && g.chance(0.3) => {
                        (*d_a, *d_b) = (0.0, 0.0);
                    }
                    IParams::Settle { doh, dhh } => {
                        (*doh, *dhh) = (g.f32(0.08, 0.12), g.f32(0.1, 0.2));
                    }
                    _ => {}
                }
            }
            let bonds_to_constraints = g.pick(&[0.0, 0.3, 0.6, 1.0]);
            let hydrogens_only = g.chance(0.5);
            let drop_angle = g.pick(&[0.0, 0.0, 0.03]);
            let split_settle = g.chance(0.4);
            let other_sites = g.chance(0.1);
            // Sites of other constructions as plain ones between three atoms, so that
            // water with sites can be a group.
            let plain_sites = !other_sites && g.chance(0.6);
            let one_site = g.chance(0.5);
            for molecule in &mut mtop.moltype {
                let light: Vec<bool> = molecule.atoms.atom.iter().map(|a| a.m < 1.5).collect();
                for f in [F::Bonds, F::Gromos96Bonds, F::MorsePotential] {
                    let all = std::mem::take(&mut molecule.ilist[f].iatoms);
                    for bond in all.chunks(3) {
                        let with_h = light[bond[1] as usize] || light[bond[2] as usize];
                        if (with_h || !hydrogens_only) && g.chance(bonds_to_constraints) {
                            let kind = if with_h { kinds[0] } else { g.pick(&kinds) };
                            molecule.ilist[F::Constraints].iatoms.extend([kind, bond[1], bond[2]]);
                        } else {
                            molecule.ilist[f].iatoms.extend(bond);
                        }
                    }
                }
                let all = std::mem::take(&mut molecule.ilist[F::Angles].iatoms);
                for angle in all.chunks(4) {
                    if !g.chance(drop_angle) {
                        molecule.ilist[F::Angles].iatoms.extend(angle);
                    }
                }
                if split_settle {
                    let all = std::mem::take(&mut molecule.ilist[F::Settle].iatoms);
                    for s in all.chunks(4) {
                        let (oh, hh) = (kinds[0], *kinds.last().unwrap());
                        let pairs = [oh, s[1], s[2], oh, s[1], s[3]];
                        molecule.ilist[F::Constraints].iatoms.extend(pairs);
                        if g.chance(0.5) {
                            molecule.ilist[F::Constraints].iatoms.extend([hh, s[2], s[3]]);
                        }
                    }
                }
                if plain_sites {
                    for f in [F::VirtualSite3FixedDistance, F::VirtualSite3Outside] {
                        let all = std::mem::take(&mut molecule.ilist[f].iatoms);
                        molecule.ilist[F::VirtualSite3].iatoms.extend(all);
                    }
                    // Only one site, which can then be with the group before it.
                    if one_site {
                        molecule.ilist[F::VirtualSite3].iatoms.truncate(5);
                    }
                }
                if other_sites {
                    let all = std::mem::take(&mut molecule.ilist[F::VirtualSite3].iatoms);
                    molecule.ilist[F::VirtualSite3FixedDistance].iatoms.extend(all);
                }
            }
            // A molecule type that no block uses does not count for whether the system has
            // constraints or virtual sites, but its groups are made.
            if g.chance(0.3) {
                let mut unused = mtop.moltype[0].clone();
                if unused.atoms.len() >= 2 {
                    unused.ilist[F::Constraints].iatoms.extend([kinds[0], 0, 1]);
                }
                mtop.moltype.push(unused);
                unused_types += 1;
            }
            tpr::write_file(&path, &input, "test").unwrap();
            let what = format!("{name}, round {round}");
            let mtop = input.mtop.as_ref().unwrap();
            // Two constraints of one pair: upstream ends with a failed assertion.
            let Ok(ours) = groupings(mtop) else {
                refused += 1;
                continue;
            };
            let theirs = update_groups(&path, &temperatures).expect(&what);
            assert_eq!(has_constraints_or_vsites(mtop), theirs.constraints_or_vsites, "{what}");
            match (ours, &theirs.groups) {
                (Ok(ours), Ok(theirs_groups)) => {
                    assert_eq!(&ours, theirs_groups, "{what}");
                    let radius = |t: f32| max_radius(mtop, &ours, t).unwrap();
                    for (t, want) in temperatures.iter().zip(&theirs.radii) {
                        let got = radius(*t);
                        assert_eq!(got.to_bits(), want.to_bits(), "{what} at {t} K: {got} {want}");
                    }
                    with_groups += 1;
                    by_angles += usize::from(radius(300.0) != radius(2000.0));
                    differs += usize::from(radius(0.0) != radius(-1.0));
                    for size in ours.iter().flatten() {
                        *sizes.entry(*size).or_default() += 1;
                    }
                }
                (Err(ours), Err(theirs)) => {
                    assert_eq!(ours, theirs, "{what}");
                    *reasons.entry(ours.to_owned()).or_default() += 1;
                }
                (ours, theirs) => panic!("{what}: {ours:?} {theirs:?}"),
            }
        }
    }
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    eprintln!("{with_groups} with groups, {by_angles} {differs}; {sizes:?}; {reasons:?}");
    assert!(with_groups > 60 && by_angles > 10 && differs > 10, "{with_groups} {by_angles}");
    assert!(unused_types > 50 && refused > 0 && refused < 60, "{unused_types} {refused}");
    // Four of the five reasons occur (the fifth, a virtual site that is partly with a
    // group, is in the reference files), and groups of 2 to 4 atoms.
    assert!(reasons.len() >= 4, "{reasons:?}");
    assert!((2..=4).all(|size| sizes.contains_key(&size)), "{sizes:?}");
}

#[test]
fn groups_are_used_only_where_they_help() {
    let usage = Usage {
        rerun: false,
        domain_decomposition: true,
        constraints_or_vsites: true,
        forbidden: false,
        cutoff_margin: 0.3,
    };
    assert_eq!(usable(0.1, &usage), Ok(()));
    assert_eq!(
        usable(0.15, &usage).unwrap_err(),
        "When checking whether update groups are usable:\n  The combination of rlist and box \
         size prohibits the use of update groups"
    );
    let all = Usage {
        rerun: true,
        domain_decomposition: false,
        constraints_or_vsites: false,
        forbidden: true,
        cutoff_margin: 0.0,
    };
    let text = usable(0.1, &all).unwrap_err();
    assert_eq!(text.lines().count(), 6, "{text}");
    for part in ["Rerun does not", "Domain decomposition is not active", "No constraints or"] {
        assert!(text.contains(part), "{text}");
    }
    assert!(text.contains("GMX_NO_UPDATEGROUPS prohibited"));
}

/// Where upstream ends with a failed assertion or reads atoms that are not there, the port
/// has an error.
#[test]
fn what_upstream_cannot_do_is_an_error() {
    use gmx_topology::{IParams, InteractionFunction as F};
    let base = tpr::read_file(refdata::path("tpr/glycine-nocons.tpr")).unwrap();
    let with = |entries: &[[i32; 3]]| {
        let mut mtop = base.mtop.clone().unwrap();
        mtop.ffparams.functype.push(F::Constraints);
        mtop.ffparams.iparams.push(IParams::Constraint { d_a: 0.1, d_b: 0.1 });
        let kind = mtop.ffparams.iparams.len() as i32 - 1;
        for [_, i, j] in entries {
            mtop.moltype[0].ilist[F::Constraints].iatoms.extend([kind, *i, *j]);
        }
        mtop
    };
    // A sound constraint first.
    assert!(groupings(&with(&[[0, 0, 1]])).unwrap().is_ok());
    // An atom with itself, the same pair twice, an atom that is not there.
    for entries in
        [vec![[0, 0, 0]], vec![[0, 0, 1], [0, 1, 0]], vec![[0, 0, 9999]], vec![[0, -1, 0]]]
    {
        assert!(groupings(&with(&entries)).is_err(), "{entries:?}");
    }
    // Groups that do not fit the molecules.
    let mtop = with(&[[0, 0, 1]]);
    let mut groups = groupings(&mtop).unwrap().unwrap();
    assert!(max_radius(&mtop, &groups, 300.0).is_ok());
    groups[0].push(1);
    assert!(max_radius(&mtop, &groups, 300.0).is_err());
    assert!(max_radius(&mtop, &groups[1..], 300.0).is_err());
}
