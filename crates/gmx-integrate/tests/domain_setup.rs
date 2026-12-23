// SPDX-License-Identifier: LGPL-2.1-or-later
//! The whole way from a run input to the grid of a domain decomposition, against what
//! `gmx mdrun -ntmpi N` of GROMACS wrote to its log for the same input
//! (`tests/refdata/ranks/grids.txt`, made by `grids.sh` there).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use gmx_domdec::grid::{
    GridInput, cell_size_limit, count_bonded_distances, optimize_cells, uses_pme,
};
use gmx_domdec::system::Options;
use gmx_domdec::unit_cell::UnitCell;
use gmx_integrate::domain_setup::domain_system;
use gmx_integrate::list_tuning::tune_pair_list;
use gmx_integrate::verlet_buffer::ClusterSizes;
use gmx_io::tpr;
use gmx_testkit::refdata;

struct Entry {
    tpr: String,
    ranks: i32,
    pme_ranks: i32,
    lines: Vec<String>,
}

fn entries() -> Vec<Entry> {
    let text = std::fs::read_to_string(refdata::path("ranks/grids.txt")).unwrap();
    let mut all: Vec<Entry> = Vec::new();
    for line in text.lines() {
        if let Some(head) = line.strip_prefix("== ") {
            let words: Vec<&str> = head.split_whitespace().collect();
            all.push(Entry {
                tpr: words[0].to_owned(),
                ranks: words[1].parse().unwrap(),
                pme_ranks: words[2].parse().unwrap(),
                lines: Vec::new(),
            });
        } else {
            all.last_mut().unwrap().lines.push(line.to_owned());
        }
    }
    all
}

#[test]
fn the_set_up_is_that_of_upstream() {
    let all = entries();
    assert!(all.len() > 150, "{}", all.len());
    let (mut found, mut none, mut refused) = (0, 0, 0);
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for e in &all {
        let what = format!("{} on {} ranks, {} for PME", e.tpr, e.ranks, e.pme_ranks);
        let input = tpr::read_file(refdata::path(&format!("{}.tpr", e.tpr))).unwrap();
        let mtop = input.mtop.as_ref().unwrap();
        let (b, x) = (input.state.box_, input.state.x.as_deref().unwrap());
        // As in a run, the interval between pair searches is chosen first: it changes the
        // cut-off of the pair list and how far atoms move between two searches. The
        // reference was made by a build with SIMD of 16 numbers, whose lists have
        // clusters of 4 and 8 atoms.
        let mut ir = input.ir.clone().unwrap();
        tune_pair_list(&mut ir, mtop, x, &b, None, ClusterSizes { i: 4, j: 8 }).expect(&what);
        let ir = &ir;
        if !e.lines.iter().any(|l| l.starts_with("Minimum cell size due to atom displacement")) {
            // Refused before the system is looked at.
            assert!(e.lines.iter().any(|l| l.starts_with("Fatal error")), "{what}");
            refused += 1;
            continue;
        }
        let system =
            domain_system(mtop, ir, x, &b, &Options::default(), false, false).expect(&what);
        // The reference has the log from the start of the decomposition on; what is said
        // before about update groups that are not used is not in it.
        let start = system
            .log
            .iter()
            .position(|l| l.starts_with("Using update groups") || l.starts_with("Minimum cell"))
            .unwrap();
        let mut log = system.log[start..].to_vec();
        assert_eq!(start > 0, system.update_groups.is_none(), "{what}");

        let pp = e.ranks - e.pme_ranks;
        let limit =
            cell_size_limit(false, 0.8, ir, system.info.cellsize_limit, pp, &mut log).unwrap();
        let cell = UnitCell::new(ir, &b, None, x).unwrap();
        let bonded_distances = if system.info.have_inter_domain_bondeds {
            (count_bonded_distances(mtop, ir).0 / f64::from(mtop.natoms)) as f32
        } else {
            0.0
        };
        let does_pme = if e.pme_ranks > 0 { e.pme_ranks } else { pp };
        let grid_input = GridInput {
            ir,
            box_: &b,
            cell: &cell,
            natoms: i64::from(mtop.natoms),
            limit,
            cutoff: system.info.cutoff,
            bonded_distances,
            pme_ranks: if uses_pme(ir.coulombtype) { does_pme } else { 0 },
        };
        let grid = optimize_cells(&grid_input, pp, &mut log).unwrap();

        // Every line of ours is in upstream's log, in the same order.
        let mut theirs = e.lines.iter();
        for ours in log.iter().flat_map(|l| l.lines()).filter(|l| !l.trim().is_empty()) {
            assert!(
                theirs.any(|l| l == ours),
                "{what}: {ours:?} is not in the log, or not in this place\n{}",
                e.lines.join("\n")
            );
        }
        // And nothing of upstream's log about the system is missing in ours.
        for (kind, text) in [
            ("groups", "Using update groups"),
            ("bonded", "Minimum cell size due to bonded interactions"),
            ("two-body", "two-body bonded interactions:"),
            ("multi-body", "multi-body bonded interactions:"),
            ("constraints", "Estimated maximum distance required for P-LINCS"),
            ("constraints limit", "This distance will limit the DD cell size"),
            ("pressure", "To account for pressure scaling"),
        ] {
            let count =
                |lines: &mut dyn Iterator<Item = &str>| lines.filter(|l| l.contains(text)).count();
            let theirs = count(&mut e.lines.iter().map(String::as_str));
            let ours = count(&mut log.iter().flat_map(|l| l.lines()));
            assert_eq!(ours, theirs, "{what}: {text}\n{}", log.join("\n"));
            *kinds.entry(kind).or_default() += ours;
        }

        let chosen = e.lines.iter().find_map(|l| {
            let rest = l.strip_prefix("Domain decomposition grid ")?;
            let cells = rest.split(',').next()?;
            let n: Vec<i32> = cells.split(" x ").map(|n| n.trim().parse().unwrap()).collect();
            Some([n[0], n[1], n[2]])
        });
        match chosen {
            Some(theirs) => {
                assert_eq!(grid, theirs, "{what}");
                found += 1;
            }
            None => {
                let told = e.lines.iter().any(|l| l.contains("There is no domain decomposition"));
                assert!(told, "{what}\n{}", e.lines.join("\n"));
                assert_eq!(grid, [0, 0, 0], "{what}");
                none += 1;
            }
        }
    }
    eprintln!("{found} grids, {none} without, {refused} refused; {kinds:?}");
    assert!(found > 100 && none > 5, "{found} {none}");
    assert!(kinds.values().all(|&n| n > 0), "{kinds:?}");
}
