// SPDX-License-Identifier: LGPL-2.1-or-later
//! Tables of bonded interactions and of walls from files, against `make_bonded_table` and
//! `make_tables` of GROMACS (T0).
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used)]

use std::fmt::Write;

use gmx_bonded::BondedTable;
use gmx_bonded::table_files::{TableKind, WallTable};
use gmx_io::ctext::format_general;
use gmx_io::xvg;
use gmx_oracle::table::bonded_table;
use gmx_testkit::Gen;
use gmx_testkit::cmp::assert_bits_eq;

/// The rows of a file; for a wall (3) those of three files for bonds with the distances of one.
fn random_rows(g: &mut Gen, angle: i32) -> Vec<Vec<f64>> {
    let mut rows = random_columns(g, angle % 3);
    if angle == 3 {
        for _ in 0..2 {
            let more = random_columns(g, 0);
            for (i, row) in rows.iter_mut().enumerate() {
                let empty = [0.0; 2];
                row.extend(more.get(i).and_then(|r| r.get(1..3)).unwrap_or(&empty));
            }
        }
    }
    rows
}

/// The rows of a file with one potential, most of which are a valid table.
fn random_columns(g: &mut Gen, angle: i32) -> Vec<Vec<f64>> {
    let n = if g.chance(0.1) { g.int(2, 6) } else { g.int(7, 200) } as usize;
    let (first, last) = match angle {
        0 => (0.0, g.f64(0.2, 3.0)),
        1 => (0.0, 180.0),
        _ => (-180.0, 180.0),
    };
    let h = (last - first) / (n - 1) as f64;
    let (a, k, phase) = (g.f64(-50.0, 50.0), g.f64(0.5, 6.0), g.f64(0.0, 6.0));
    let [zeros_before, zeros_after] =
        [0, 1].map(|_| if g.chance(0.5) { 0 } else { g.below(n as u64 / 3 + 1) as usize });
    let v = |x: f64| a * (k * (x - first) / (last - first) + phase).sin();
    let error = match g.below(4) {
        0 => 1.0 + g.f64(-0.5, 2.0),
        _ => 1.0,
    };
    let no_forces = g.chance(0.4);
    let jitter = g.pick(&[0.0, 0.0, 0.002, 0.004, 0.02]);
    let mut rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut x = first + i as f64 * h;
            if i == n - 1 {
                x = last;
            } else if i > 0 {
                x += h * g.f64(-jitter, jitter);
            }
            let zero = i < zeros_before || i + zeros_after >= n;
            let force = -(v(x + 1e-6) - v(x - 1e-6)) / 2e-6 * error;
            vec![x, if zero { 0.0 } else { v(x) }, if zero || no_forces { 0.0 } else { force }]
        })
        .collect();
    match g.below(25) {
        0 => rows[0][0] += 0.01,
        1 => rows[n - 1][0] += 0.5 * h,
        2 => rows[n / 2][1] = g.pick(&[1e37, -1e37, 3e36]),
        3 => rows[n / 2][2] = g.pick(&[1e37, -1e37, 3e36]),
        4 => rows.iter_mut().for_each(|r| r[1..].fill(0.0)),
        5 => rows.iter_mut().for_each(|r| r.truncate(2)),
        6 => rows.iter_mut().for_each(|r| r.push(1.0)),
        7 => rows.iter_mut().for_each(|r| r[1] = 0.0),
        _ => {}
    }
    rows
}

#[test]
fn tables_are_those_of_upstream() {
    let mut g = Gen::new(20_270_131);
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("differential_table_b0.xvg");
    let name = path.to_string_lossy().into_owned();
    let general = |v: f64| format_general(v, 6, false);
    let (mut good, mut bad, mut made, mut warned, mut zero) = (0, 0, [0; 2], 0, 0);
    for case in 0..8000 {
        let angle = g.int(0, 3) as i32;
        let kind = [TableKind::Bond, TableKind::Angle, TableKind::Dihedral, TableKind::Wall]
            [angle as usize];
        let digits = g.pick(&[17, 8, 5]);
        let mut text = String::from("# a table\n@ title \"none\"\n");
        for row in random_rows(&mut g, angle) {
            let row: Vec<String> = row.iter().map(|v| format!("{v:.digits$e}")).collect();
            writeln!(text, " {}", row.join("  ")).unwrap();
        }
        std::fs::write(&path, &text).unwrap();
        let rows = xvg::read(text.as_bytes()).unwrap();
        // SAFETY: forces are missing only for potentials that are not zero, and the coordinates
        // grow.
        let theirs = unsafe { bonded_table(&path, angle, 300) }.unwrap();
        let ours = if kind == TableKind::Wall {
            WallTable::from_rows(&rows, &name)
                .map(|(t, report)| (t.data.len() / 8, t.scale, t.data, report))
        } else {
            BondedTable::from_rows(kind, &rows, &name)
                .map(|(t, report)| (t.n, t.scale, t.data, report))
        };
        let (n, scale, data, report, theirs) = match (ours, theirs) {
            (Ok((n, scale, data, report)), Ok(theirs)) => (n, scale, data, report, theirs),
            (Err(ours), Err(theirs)) => {
                let start: String = theirs.chars().take(20).collect();
                assert!(ours.to_string().contains(&start), "{case}: {ours} instead of {theirs}");
                bad += 1;
                continue;
            }
            (ours, theirs) => unreachable!("{case}: {ours:?} instead of {theirs:?}\n{text}"),
        };
        good += 1;
        assert_eq!((n, scale), (theirs.n, theirs.scale), "{case}");
        assert_bits_eq(&data, &theirs.data, &(case, &text));

        let log = theirs.log;
        assert!(log.contains(&format!("with {} data points", report.points)), "{log}");
        let scale = format!("Tabscale = {} points/nm", general(report.scale));
        assert_eq!(log.contains(&scale), angle % 3 == 0, "{log}");
        assert_eq!(report.forces_made.len(), log.matches("Generating forces").count(), "{log}");
        for &(k, start, end, fitted) in &report.forces_made {
            made[usize::from(fitted)] += 1;
            let what = if fitted { "V'''" } else { "V'=0" };
            let (start, end) = (general(start), general(end));
            let text =
                format!("table {}, boundary conditions: V''' at {start}, {what} at {end}\n", k + 1);
            assert!(log.contains(&text), "{log} {:?}", report.forces_made);
        }
        assert_eq!(report.deviation.len(), log.matches("WARNING").count(), "{log}");
        for (k, n, percent) in &report.deviation {
            warned += 1;
            for text in [
                format!("the {n} non-zero entries for table {k} in"),
                format!("on average {percent}% from"),
            ] {
                assert!(log.contains(&text), "{log}");
            }
        }
        assert_eq!(report.all_zero, log.contains("are zero"), "{log}");
        zero += i32::from(report.all_zero);
    }
    println!("{good} tables, {bad} errors, forces made {made:?}, {warned} warnings, {zero} zero");
    assert!(good > 2000 && bad > 500 && made[0] > 200 && made[1] > 200);
    assert!(warned > 200 && zero > 30);
    std::fs::remove_file(path).unwrap();
}
