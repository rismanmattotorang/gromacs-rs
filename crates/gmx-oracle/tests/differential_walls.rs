// SPDX-License-Identifier: LGPL-2.1-or-later
//! Interactions with walls, against `do_walls` of GROMACS (T0).
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used)]

use gmx_bonded::table_files::WallTable;
use gmx_integrate::walls::{WallOutput, Walls};
use gmx_io::tpr::InputRec;
use gmx_oracle::walls::{WallSettings, do_walls};
use gmx_testkit::Gen;
use gmx_testkit::cmp::assert_bits_eq;

fn random_table(g: &mut Gen) -> WallTable {
    let (n, last) = (g.int(5, 60) as usize, g.f64(0.5, 3.0));
    let powers = [g.f64(1.0, 6.0), g.f64(4.0, 12.0)];
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let r = i as f64 * last / (n - 1) as f64;
            let [d, c] = powers.map(|p| {
                let v = (r + 0.3).powf(-p);
                [v, v * p / (r + 0.3)]
            });
            vec![r, 0.0, 0.0, -d[0], -d[1], c[0], c[1]]
        })
        .collect();
    WallTable::from_rows(&rows, "table").unwrap().0
}

#[test]
fn walls_are_those_of_upstream() {
    let mut g = Gen::new(20_270_201);
    let (mut good, mut beyond, mut linear, mut outside) = ([0; 4], 0, 0, 0);
    for case in 0..4000 {
        let wall_type = g.int(0, 3) as i32;
        let num_walls = g.int(1, 2) as i32;
        let num_atom_groups = g.int(1, 3) as i32;
        let num_groups = num_atom_groups + num_walls;
        let num_types = g.int(1, 4) as i32;
        let n = g.int(1, 30) as usize;
        let height = g.f32(1.0, 5.0);
        let linear_below = g.pick(&[-1.0, 0.0, 0.05, 0.3]);
        let s = WallSettings {
            wall_type,
            num_walls,
            num_groups,
            num_types,
            num_atoms: n as i32,
            num_perturbed: if g.chance(0.4) { 1 } else { 0 },
            atom_type: [0; 2].map(|_| g.int(0, i64::from(num_types) - 1) as i32),
            density: [0; 2].map(|_| g.f32(0.5, 100.0)),
            linear_below,
            lambda: g.pick(&[0.0, 1.0, 0.3, 0.71]),
            box_height: height,
        };
        let nbfp: Vec<f32> = (0..num_types * num_types)
            .flat_map(|_| match g.below(5) {
                0 => [0.0, 0.0],
                1 => [0.0, g.f32(1e-7, 1e-4)],
                2 => [g.f32(1e-3, 6e-2), 0.0],
                _ => [g.f32(1e-3, 6e-2), g.f32(1e-7, 1e-4)],
            })
            .collect();
        let far = g.chance(0.1);
        let x: Vec<[f32; 3]> = (0..n)
            .map(|_| {
                let z = if far || (linear_below > 0.0 && g.chance(0.2)) {
                    g.f32(-0.4, height + 0.4)
                } else {
                    g.f32(0.01, height - 0.01)
                };
                [g.f32(-1.0, 4.0), g.f32(-1.0, 4.0), z]
            })
            .collect();
        let types: [Vec<i32>; 2] =
            [0; 2].map(|_| (0..n).map(|_| g.int(0, i64::from(num_types) - 1) as i32).collect());
        let group: Vec<u16> =
            (0..n).map(|_| g.int(0, i64::from(num_atom_groups) - 1) as u16).collect();
        let tables: Vec<Vec<WallTable>> = if wall_type == 2 {
            (0..num_walls)
                .map(|_| (0..num_atom_groups).map(|_| random_table(&mut g)).collect())
                .collect()
        } else {
            Vec::new()
        };

        let flat: Vec<(f32, &[f32])> =
            tables.iter().flatten().map(|t| (t.scale, &t.data[..])).collect();
        // SAFETY: types and groups are in range, and positions are finite.
        let theirs =
            unsafe { do_walls(&s, &nbfp, &flat, &x, [&types[0], &types[1]], &group) }.unwrap();

        let ir = InputRec {
            nwall: num_walls,
            wall_type,
            wall_r_linpot: linear_below,
            wall_atomtype: s.atom_type,
            wall_density: s.density,
            ..InputRec::default()
        };
        let walls = Walls::new(&ir, &nbfp, num_types as usize, num_groups as usize, tables.clone());
        let walls = walls.unwrap().unwrap();
        let types = types.map(|t| t.into_iter().map(|t| t as u32).collect::<Vec<_>>());
        let mut energies = vec![0.0; (num_groups * num_groups) as usize];
        let mut f = vec![[0.0; 3]; n];
        let out =
            WallOutput { energies: &mut energies, num_groups: num_groups as usize, f: &mut f };
        let b = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, height]];
        let types_b = (s.num_perturbed > 0).then_some(&types[1][..]);
        let ours = walls.calculate(&b, &x, (&types[0], types_b), s.lambda, &group, out);
        let (Some(theirs), Ok((virial, dvdl))) = (&theirs, &ours) else {
            assert!(theirs.is_none() && ours.is_err(), "{case}: {ours:?} instead of {theirs:?}");
            beyond += 1;
            continue;
        };
        good[wall_type as usize] += 1;
        linear += i32::from(x.iter().any(|x| x[2] < linear_below));
        outside += i32::from(wall_type == 2 && height > 3.0);
        assert_bits_eq(&energies, &theirs.energies, &(case, s));
        assert_bits_eq(f.as_flattened(), theirs.f.as_flattened(), &(case, s));
        let mut expected = [[0.0; 3]; 3];
        expected[2][2] += *virial;
        assert_bits_eq(expected.as_flattened(), theirs.virial.as_flattened(), &(case, s));
        assert_bits_eq(&[*dvdl], &[theirs.dvdl], &(case, s));
    }
    println!("{good:?} good, {beyond} with an atom beyond, {linear} linear, {outside} high");
    assert!(good.iter().all(|&n| n > 500) && beyond > 100 && linear > 300 && outside > 200);
}
