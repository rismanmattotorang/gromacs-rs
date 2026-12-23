// SPDX-License-Identifier: LGPL-2.1-or-later
//! The grid of cells is the one that upstream chooses: `tests/refdata/ranks/grids.txt` has
//! what `gmx mdrun -ntmpi N` says for eleven run inputs and many numbers of ranks, with and
//! without ranks for PME only (made by `grids.sh` there).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use gmx_domdec::grid::{
    GridInput, cell_size_limit, communication_cost, count_bonded_distances, dimensions, factorize,
    optimize_cells, pme_grid_fits, uses_pme,
};
use gmx_domdec::unit_cell::UnitCell;
use gmx_io::tpr;
use gmx_testkit::refdata;

/// One run of upstream: the run input, the ranks, those for PME only, and the lines of the
/// log.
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

/// The number after `before` in the first line that has it.
fn number(lines: &[String], before: &str) -> Option<f32> {
    let line = lines.iter().find(|l| l.contains(before))?;
    let rest = &line[line.find(before)? + before.len()..];
    rest.split_whitespace().next()?.trim_end_matches(',').parse().ok()
}

#[test]
fn the_grid_is_that_of_upstream() {
    let all = entries();
    assert!(all.len() > 150, "{}", all.len());
    // The largest distance of interactions between cells is in the log of the runs that
    // found a grid; it does not depend on the number of ranks.
    let mut cutoffs: BTreeMap<String, f32> = BTreeMap::new();
    for e in &all {
        if let Some(c) = number(&e.lines, "non-bonded interactions") {
            cutoffs.insert(e.tpr.clone(), c);
        }
    }
    let (mut found, mut none, mut pencils) = (0, 0, 0);
    let mut exact = 0;
    let mut shapes = std::collections::BTreeSet::new();
    for e in &all {
        let what = format!("{} on {} ranks, {} for PME", e.tpr, e.ranks, e.pme_ranks);
        let input = tpr::read_file(refdata::path(&format!("{}.tpr", e.tpr))).unwrap();
        let (ir, mtop) = (input.ir.as_ref().unwrap(), input.mtop.as_ref().unwrap());
        let b = input.state.box_;
        let cell = UnitCell::new(ir, &b, None, input.state.x.as_deref().unwrap()).unwrap();
        let Some(limit) = number(&e.lines, "with a minimum initial size of") else {
            // Refused before a grid is looked for.
            assert!(e.lines.iter().any(|l| l.starts_with("Fatal error")), "{what}");
            continue;
        };
        let bondeds = e.lines.iter().any(|l| l.starts_with("Initial maximum distances"));
        let bonded_distances = if bondeds {
            (count_bonded_distances(mtop, ir).0 / f64::from(mtop.natoms)) as f32
        } else {
            0.0
        };
        // Without bonded interactions between cells the log does not have the distance: it
        // is that of the pair list, and with update groups twice their radius more.
        let cutoff = cutoffs
            .get(&e.tpr)
            .copied()
            .unwrap_or_else(|| ir.rlist + 2.0 * number(&e.lines, "max. radius").unwrap_or(0.0));
        let pp = e.ranks - e.pme_ranks;
        let does_pme = if e.pme_ranks > 0 { e.pme_ranks } else { pp };
        let input = GridInput {
            ir,
            box_: &b,
            cell: &cell,
            natoms: i64::from(mtop.natoms),
            limit,
            cutoff,
            bonded_distances,
            pme_ranks: if uses_pme(ir.coulombtype) { does_pme } else { 0 },
        };
        let mut log = Vec::new();
        let grid = optimize_cells(&input, pp, &mut log).unwrap();
        // The texts of the search.
        for ours in &log {
            let most = "The maximum allowed number of cells is:";
            if ours.starts_with(most) {
                // The smallest cell is read with three digits: a number of cells that is
                // nearly whole can be one off.
                let numbers = |l: &str| -> Vec<i32> {
                    l.split_whitespace().filter_map(|w| w.parse().ok()).collect()
                };
                let theirs = e.lines.iter().find(|l| l.starts_with(most)).expect(&what);
                let (a, b) = (numbers(ours), numbers(theirs));
                assert_eq!(a.len(), 3, "{what}");
                assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() <= 1), "{what}: {a:?} {b:?}");
                exact += usize::from(a == b);
                continue;
            }
            assert!(e.lines.contains(ours), "{what}: {ours}\n{}", e.lines.join("\n"));
        }
        // Without a smallest cell there is no line about the most cells.
        assert_eq!(log.len(), if limit > 0.0 { 2 } else { 1 }, "{what}");
        let chosen = e.lines.iter().find_map(|l| {
            let rest = l.strip_prefix("Domain decomposition grid ")?;
            let cells = rest.split(',').next()?;
            let n: Vec<i32> = cells.split(" x ").map(|n| n.trim().parse().unwrap()).collect();
            Some([n[0], n[1], n[2]])
        });
        match chosen {
            Some(theirs) => {
                assert_eq!(grid, theirs, "{what}");
                assert_eq!(grid.iter().product::<i32>(), pp);
                assert!(communication_cost(&input, grid).is_some());
                found += 1;
                shapes.insert(dimensions(grid, false).0);
                if e.pme_ranks > 0 {
                    pencils += 1;
                }
            }
            None => {
                let told = e.lines.iter().any(|l| l.contains("There is no domain decomposition"));
                assert!(told, "{what}\n{}", e.lines.join("\n"));
                assert_eq!(grid, [0, 0, 0], "{what}");
                none += 1;
            }
        }
    }
    // Grids in one, two and three dimensions, numbers of ranks that have no grid, and ranks
    // for PME only.
    assert!(found > 100 && none > 5 && pencils > 5, "{found} {none} {pencils}");
    assert!(exact > 150, "{exact}");
    assert_eq!(shapes.into_iter().collect::<Vec<_>>(), [1, 2, 3]);
}

#[test]
fn the_parts() {
    assert_eq!(factorize(360).unwrap(), (vec![2, 3, 5], vec![3, 2, 1]));
    assert_eq!(factorize(1).unwrap(), (vec![], vec![]));
    assert_eq!(factorize(97).unwrap(), (vec![97], vec![1]));
    assert!(factorize(0).is_err());
    assert_eq!(dimensions([4, 1, 2], false), (2, [0, 2, 0]));
    assert_eq!(dimensions([4, 3, 2], true), (3, [2, 1, 0]));
    assert_eq!(dimensions([1, 1, 1], false), (0, [0, 0, 0]));
    // A grid of 20 lines for order 4: at most 5 ranks along x, or as many that each has 3.
    assert!(pme_grid_fits(4, [20, 20, 20], 5));
    assert!(!pme_grid_fits(4, [20, 20, 20], 6));
    assert!(pme_grid_fits(4, [18, 20, 20], 6));
    assert!(!pme_grid_fits(4, [20, 5, 20], 1));
    assert!(!pme_grid_fits(13, [64, 64, 64], 1));

    let input = tpr::read_file(refdata::path("ranks/water-npt.tpr")).unwrap();
    let ir = input.ir.as_ref().unwrap();
    let mut log = Vec::new();
    // Pressure coupling scales the box: 5 % more. One rank has no limit of its own.
    let limit = cell_size_limit(false, 0.8, ir, 0.4, 4, &mut log).unwrap();
    // In double precision, as upstream's constant.
    assert_eq!(limit, (f64::from(0.4_f32) * 1.05) as f32);
    assert_ne!(limit, 0.4_f32 * 1.05_f32);
    assert_eq!(
        log,
        ["To account for pressure scaling, scaling the initial minimum size with 1.05"]
    );
    assert_eq!(cell_size_limit(false, 0.8, ir, 0.4, 1, &mut log).unwrap(), 0.4);
    let mut log = Vec::new();
    assert_eq!(cell_size_limit(true, 0.8, ir, 0.4, 4, &mut log).unwrap(), 0.4 / 0.8);
    assert_eq!(log, ["Scaling the initial minimum size with 1/0.8 (option -dds) = 1.25"]);
    assert!(cell_size_limit(true, 1.0, ir, 0.4, 4, &mut log).is_err());

    // What the reference runs do not have, with a box of 4 x 5 x 6 nm and a PME grid of 32.
    let mut ir = ir.clone();
    (ir.epc, ir.nkx, ir.nky, ir.nkz, ir.pme_order) = (0, 32, 32, 32, 4);
    let cost = |ir: &gmx_io::tpr::InputRec, size: [f32; 3], nc, pme_ranks, cutoff, natoms| {
        let b = [[size[0], 0.0, 0.0], [0.0, size[1], 0.0], [0.0, 0.0, size[2]]];
        let cell = UnitCell::new(ir, &b, None, &[]).unwrap();
        let input = GridInput {
            ir,
            box_: &b,
            cell: &cell,
            natoms,
            limit: 0.5,
            cutoff,
            bonded_distances: 0.0,
            pme_ranks,
        };
        (communication_cost(&input, nc), gmx_domdec::grid::comm_box_frac(nc, cutoff, &cell))
    };
    let size = [4.0, 5.0, 6.0];
    // The cut-off must fit in all cells but one: 3 x 4 nm against 4 x 2.9 and 4 x 3.1 nm.
    assert!(cost(&ir, size, [4, 1, 1], 4, 2.9, 1000).0.is_some());
    assert!(cost(&ir, size, [4, 1, 1], 4, 3.1, 1000).0.is_none());
    // Cells along y only: PME is cut along y, and the cost is that of the mirrored system.
    let along_y = cost(&ir, size, [1, 4, 1], 4, 1.0, 1000).0.unwrap();
    assert_eq!(along_y, cost(&ir, [5.0, 4.0, 6.0], [4, 1, 1], 4, 1.0, 1000).0.unwrap());
    assert_ne!(along_y, cost(&ir, size, [4, 1, 1], 4, 1.0, 1000).0.unwrap());
    // Three cells and two ranks for PME: a third of the atoms is sent on. The cost grows
    // with the atoms by that and by the part of a cell that goes to its neighbours.
    let (few, part) = cost(&ir, size, [3, 1, 1], 2, 1.0, 1000);
    let (many, _) = cost(&ir, size, [3, 1, 1], 2, 1.0, 101_000);
    let slope = f64::from(many.unwrap() - few.unwrap()) / 300_000.0;
    assert!((slope - f64::from(part) - 1.0 / 3.0).abs() < 1e-4, "{slope} {part}");
    // Five cells and four ranks for PME: half of them.
    let (few, part) = cost(&ir, size, [5, 1, 1], 4, 0.5, 1000);
    let (many, _) = cost(&ir, size, [5, 1, 1], 4, 0.5, 101_000);
    let slope = f64::from(many.unwrap() - few.unwrap()) / 300_000.0;
    assert!((slope - f64::from(part) - 0.5).abs() < 1e-4, "{slope} {part}");
    // A slab with the correction for it is not cut along z.
    assert!(cost(&ir, size, [1, 1, 2], 2, 1.0, 1000).0.is_some());
    ir.ewald_geometry = 1;
    assert!(cost(&ir, size, [1, 1, 2], 2, 1.0, 1000).0.is_none());
    assert!(cost(&ir, size, [2, 1, 1], 2, 1.0, 1000).0.is_some());
    let b = [[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]];
    let cell = UnitCell::new(&ir, &b, None, &[]).unwrap();
    let input = GridInput {
        ir: &ir,
        box_: &b,
        cell: &cell,
        natoms: 1000,
        limit: 0.5,
        cutoff: 1.0,
        bonded_distances: 0.0,
        pme_ranks: 8,
    };
    let mut log = Vec::new();
    let grid = optimize_cells(&input, 8, &mut log).unwrap();
    assert_eq!(grid[2], 1);
    assert_eq!(
        log,
        [
            "Optimizing the DD grid for 8 cells with a minimum initial size of 0.500 nm",
            "Ewald_geometry=3dc: assuming inhomogeneous particle distribution in z, will not \
             decompose in z.",
            "The maximum allowed number of cells is: X 8 Y 10 Z 1"
        ]
    );
}

/// A system without periodicity whose atoms all have the same x has no extent there, and
/// the cost of cutting it along x is not a number. Upstream takes only costs that are at
/// least zero, so the grid is cut along another dimension.
#[test]
fn a_cost_that_is_not_a_number_is_not_chosen() {
    let input = tpr::read_file(refdata::path("ranks/argon.tpr")).unwrap();
    let (mut ir, mtop) = (input.ir.unwrap(), input.mtop.unwrap());
    ir.pbc_type = 1;
    let b = input.state.box_;
    let mut x = input.state.x.unwrap();
    for (i, x) in x.iter_mut().enumerate() {
        x[0] = 0.3;
        // Spread along z more than along y.
        x[2] = i as f32 * 0.01;
    }
    let cell = UnitCell::new(&ir, &b, None, &x).unwrap();
    assert!(cell.box_size[0].is_nan() || cell.box_size[0] == 0.0, "{:?}", cell.box_size);
    let grid_input = GridInput {
        ir: &ir,
        box_: &b,
        cell: &cell,
        natoms: i64::from(mtop.natoms),
        limit: 0.2,
        cutoff: 0.9,
        bonded_distances: 0.0,
        pme_ranks: 0,
    };
    let mut log = Vec::new();
    let grid = optimize_cells(&grid_input, 2, &mut log).unwrap();
    assert_eq!(grid[0], 1, "{grid:?}");
    assert_eq!(grid.iter().product::<i32>(), 2);
}
