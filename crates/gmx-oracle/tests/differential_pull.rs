// SPDX-License-Identifier: LGPL-2.1-or-later
//! Pulling on centres of mass against `init_pull`, `pull_potential`, `pull_apply_forces` and
//! `pull_constraint` of GROMACS (T0).
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::{DVec, GmxError, Matrix3, RVec};
use gmx_integrate::pull::{Pull, PullGeometry};
use gmx_io::tpr::modules::{PullCoord, PullGroup, PullParams};
use gmx_io::tpr::{self, Tpr};
use gmx_oracle::pull::{Action, Previous, PullResult, PullStep, pull};
use gmx_testkit::{Gen, boxes, refdata};

const CYLINDER: i32 = 2;
const RELATIVE: i32 = 4;

fn bits(v: impl IntoIterator<Item = f64>) -> Vec<u64> {
    // One NaN is as good as another.
    v.into_iter().map(|v| if v.is_nan() { f64::NAN } else { v }.to_bits()).collect()
}

fn bits3(v: &[RVec]) -> Vec<u64> {
    bits(v.iter().flatten().map(|&v| f64::from(v)))
}

/// Random groups and coordinates.
fn parameters(g: &mut Gen, num_atoms: usize, constrain: bool) -> PullParams {
    let num_groups = g.int(2, 7) as usize;
    let mut group = vec![PullGroup { pbcatom: -1, ..PullGroup::default() }];
    for _ in 0..num_groups {
        let size = g.pick(&[1, 1, 2, 3, 10, 40, 130]).min(num_atoms / 2);
        let first = g.below((num_atoms - size) as u64) as i32;
        let stride = if g.chance(0.5) { 1 } else { ((num_atoms - size) / size).clamp(1, 7) as i32 };
        let ind: Vec<i32> =
            (0..size as i32).map(|i| (first + i * stride) % num_atoms as i32).collect();
        let weight =
            if g.chance(0.25) { ind.iter().map(|_| g.f32(0.0, 2.0)).collect() } else { Vec::new() };
        let pbcatom = if size == 1 || g.chance(0.04) { -1 } else { ind[size / 2] };
        group.push(PullGroup { ind, weight, pbcatom });
    }
    let coord = (0..g.int(1, 4))
        .map(|_| {
            let e_type = if constrain && g.chance(0.8) { 1 } else { g.pick(&[0, 0, 2, 3, 4]) };
            let e_geom = if e_type == 1 && g.chance(0.97) {
                g.pick(&[0, 0, 1, 3])
            } else {
                g.int(0, 7) as i32
            };
            let count = match e_geom {
                6 => 6,
                4 | 5 => 4,
                _ => 2,
            };
            let mut groups: Vec<i32> =
                (0..count).map(|_| g.int(1, num_groups as i64) as i32).collect();
            if groups[0] == groups[1] {
                groups[0] = groups[1] % num_groups as i32 + 1;
            }
            if g.chance(0.15) {
                groups[0] = 0;
            }
            if g.chance(0.05) {
                let last = count as u64 - 1;
                let other = 1 + g.below(last) as usize;
                // Between two fixed points nothing can be constrained.
                groups[other] = i32::from(groups[0] == 0);
            }
            let mut dim = std::array::from_fn(|_| i32::from(g.chance(0.75)));
            if dim == [0; 3] {
                dim[2] = 1;
            }
            let mut vec: RVec = std::array::from_fn(|d| {
                if g.chance(0.6) { dim[d] as f32 * g.f32(-1.0, 1.0) } else { 0.0 }
            });
            if vec == [0.0; 3] {
                vec = dim.map(|d| d as f32);
            }
            let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
            let init = match e_geom {
                0 => g.f32(0.0, 1.5),
                5 | 7 => g.f32(-2.0, 185.0),
                6 => g.f32(-400.0, 400.0),
                _ => g.f32(-1.0, 1.0),
            };
            let k = if g.chance(0.1) { 0.0 } else { g.f32(-10.0, 1000.0) };
            PullCoord {
                e_type,
                e_geom,
                group: groups,
                dim,
                origin: std::array::from_fn(|_| g.f32(0.0, 2.0)),
                vec: vec.map(|v| v / norm),
                init,
                rate: if g.chance(0.4) { g.f32(-0.2, 0.2) } else { 0.0 },
                k,
                k_b: if g.chance(0.3) { g.f32(0.0, 500.0) } else { k },
                ..PullCoord::default()
            }
        })
        .collect();
    PullParams {
        cylinder_r: g.f32(0.3, 2.0),
        constr_tol: g.pick(&[1e-6, 1e-6, 1e-3, 1e-12]),
        set_pbc_ref_to_prev_step_com: g.chance(0.25),
        group,
        coord,
        nstxout: 1,
        nstfout: 1,
        ..PullParams::default()
    }
}

/// Runs both on one random system; returns what happened.
fn compare(g: &mut Gen, base: &Tpr, path: &std::path::Path, what: &str) -> String {
    let mut tpr = base.clone();
    let mtop = tpr.mtop.clone().unwrap();
    let ir = tpr.ir.as_mut().unwrap();
    let n = mtop.atoms().count();
    let action = match g.below(5) {
        0 | 1 => Action::Constrain(g.int(1, 2) as i32),
        _ => Action::Potential,
    };
    let constrain = matches!(action, Action::Constrain(_));
    ir.pull = true;
    ir.pull_params = Some(parameters(g, n, constrain));
    ir.e_i = g.pick(&[ir.e_i, ir.e_i, 1, 3]);
    if ir.e_i == 3 {
        ir.bd_fric = g.pick(&[0.0, 1500.0]);
        ir.opts.tau_t.iter_mut().for_each(|tau| *tau = g.f32(0.1, 2.0));
    }
    let pbc_type = g.pick(&[PbcType::Xyz, PbcType::Xyz, PbcType::Xyz, PbcType::XY]);
    ir.pbc_type = pbc_type as i32;
    let ir = ir.clone();
    let params = ir.pull_params.clone().unwrap();
    tpr::write_file(path, &tpr, "2027.0").unwrap();

    let mut b: Matrix3 = match g.below(4) {
        0 => boxes::rhombic_dodecahedron(g.f32(3.0, 6.0)),
        1 => boxes::truncated_octahedron(g.f32(3.0, 6.0)),
        _ => boxes::rectangular(g.f32(2.0, 6.0), g.f32(2.0, 6.0), g.f32(2.0, 6.0)),
    };
    if pbc_type == PbcType::XY {
        (b[2][0], b[2][1]) = (0.0, 0.0);
    }
    let pbc = Pbc::new(pbc_type, &b).unwrap();
    // Around a place, so that groups are not too far from each other, in any image.
    let spread = g.pick(&[0.05, 0.1, 0.2, 0.5]);
    let place: RVec = std::array::from_fn(|d| g.f32(0.0, 1.0) * b[d][d]);
    let periodic = if pbc_type == PbcType::XY { 2 } else { 3 };
    let mut x: Vec<RVec> = (0..n)
        .map(|_| {
            let mut x: RVec = std::array::from_fn(|d| place[d] + g.f32(-spread, spread) * b[d][d]);
            for row in &b[..periodic] {
                if g.chance(0.1) {
                    (0..3).for_each(|d| x[d] += row[d]);
                }
            }
            x
        })
        .collect();
    if g.chance(0.02) {
        // All in one place: no direction to act along.
        x.fill(place);
    }
    let mass_lambda = g.f32(0.0, 1.0);
    let mut masses: Vec<f32> = mtop.atoms().map(|a| a.atom.m * g.f32(0.9, 1.1)).collect();
    if !constrain && g.chance(0.1) {
        let massless = params.group.iter().filter(|p| p.ind.len() == 1);
        massless.for_each(|p| masses[p.ind[0] as usize] = 0.0);
    }
    let previous: Vec<DVec> =
        (0..params.group.len()).map(|_| x[g.below(n as u64) as usize].map(f64::from)).collect();
    let from_atoms = g.chance(0.5);
    let previous_step = match (params.set_pbc_ref_to_prev_step_com, from_atoms) {
        (false, _) => Previous::None,
        (true, true) => Previous::ReferenceAtoms,
        (true, false) => Previous::Given(&previous),
    };
    let start = x.iter().map(|x| x.map(|x| x + g.f32(-0.01, 0.01))).collect::<Vec<_>>();
    let v_start: Vec<RVec> = (0..n).map(|_| std::array::from_fn(|_| g.f32(-1.0, 1.0))).collect();
    let f_start: Vec<RVec> =
        (0..n).map(|_| std::array::from_fn(|_| g.f32(-100.0, 100.0))).collect();
    let step = PullStep {
        action,
        previous: previous_step,
        t: g.f64(0.0, 5.0),
        lambda: g.f32(0.0, 1.0),
        mass_lambda,
        box_: b,
        masses: &masses,
        x: &x,
        margins: [g.f32(0.1, 0.9), g.f32(0.1, 0.9)],
    };

    // The port.
    let (mut new, mut v, mut f) = (start.clone(), v_start.clone(), f_start.clone());
    let ours = (|| {
        let mut pull = Pull::new(&ir, &mtop, mass_lambda)?.unwrap();
        match step.previous {
            Previous::None => {}
            Previous::Given(centres) => pull.restore_previous_centres(centres)?,
            Previous::ReferenceAtoms => pull.start_from_reference_atoms(&masses, &pbc, &x)?,
        }
        let mut out = PullResult::default();
        if let Action::Constrain(times) = action {
            pull.clear_forces();
            for _ in 0..times {
                let v = Some(&mut v[..]);
                let virial = Some(&mut out.virial);
                pull.constrain(&masses, &pbc, ir.delta_t, step.t, &x, &mut new, v, virial)?;
            }
        } else {
            out.energy = pull.potential(&masses, &pbc, step.t, step.lambda, &x, &mut out.dvdl)?;
            out.virial = pull.apply_forces(&masses, &mut f)?;
        }
        out.within = (0..params.group.len())
            .map(|i| {
                let used = params
                    .coord
                    .iter()
                    .any(|c| c.group[usize::from(c.e_geom == CYLINDER)..].contains(&(i as i32)));
                step.margins.map(|m| !used || pull.group_obeys_pbc(i, &x, &pbc, m))
            })
            .collect();
        out.log = pull.description().to_owned();
        Ok::<_, GmxError>((out, pull))
    })();

    if let Err(e) = &ours
        && e.to_string().contains("cosine weighting without a periodic dimension")
    {
        // Upstream uses a dimension of -1.
        return "cosine without a dimension".to_owned();
    }
    let (mut new2, mut v2, mut f2) = (start, v_start, f_start);
    let counts = [params.coord.len(), params.group.len()];
    // SAFETY: the run input has these counts and as many atoms as the arrays, no external
    // potentials, and cosine weights only with a dimension.
    let theirs = unsafe { pull(path, counts, &step, &mut new2, &mut v2, &mut f2) }.unwrap();

    let first_other = params.coord.iter().position(|c| c.e_geom != CYLINDER);
    let last_cylinder = params.coord.iter().rposition(|c| c.e_geom == CYLINDER);
    let mixed = first_other.is_some() && last_cylinder > first_other;
    let ((ours, pull), theirs) = match (ours, theirs) {
        (Ok(ours), Some(theirs)) => (ours, theirs),
        (Err(_), None) => return "both stop".to_owned(),
        // F-149
        (Ok(_), None) if mixed => return "cylinder after another geometry".to_owned(),
        (Err(GmxError::SimulationInstability(e)), Some(_))
            if e.contains("cannot be constrained") =>
        {
            assert!(new2.iter().flatten().any(|x| x.is_nan()), "{what}: {e}");
            return "not a number".to_owned();
        }
        (ours, theirs) => {
            panic!("{what}: {:?} but {theirs:?}\n{:?}", ours.err(), params.coord)
        }
    };
    assert_eq!(ours.log, theirs.log, "{what}");
    assert_eq!(ours.within, theirs.within, "{what}");
    for (i, (a, b)) in pull.coordinates().iter().zip(&theirs.coordinates).enumerate() {
        let what = format!("{what}, {:?} {i} {action:?} {:?}", params.coord[i], params.coord.len());
        assert_eq!(
            bits([a.value, a.reference, a.force]),
            bits([b.value, b.reference, b.force]),
            "{what}"
        );
        let pairs = a.groups().len() / 2;
        assert_eq!(bits(a.dr[..pairs].concat()), bits(b.dr[..pairs].concat()), "{what}");
        assert_eq!(bits(a.cylinder_centre().unwrap_or_default()), bits(b.cylinder), "{what}");
    }
    for (i, b) in theirs.groups.iter().enumerate() {
        assert_eq!(bits(pull.centre(i)), bits(b.x), "{what} group {i}");
    }
    assert_eq!(ours.energy.to_bits(), theirs.energy.to_bits(), "{what}");
    assert_eq!(ours.dvdl.to_bits(), theirs.dvdl.to_bits(), "{what}");
    assert_eq!(bits3(&new), bits3(&new2), "{what}");
    assert_eq!(bits3(&v), bits3(&v2), "{what}");
    // Upstream does not set all forces of this geometry (F-148).
    let relative = params.coord.iter().filter(|c| c.e_geom == RELATIVE && c.e_type != 1);
    let unknown: Vec<i32> = relative
        .flat_map(|c| c.group[2..].iter().flat_map(|&g| params.group[g as usize].ind.clone()))
        .collect();
    if constrain || unknown.is_empty() {
        assert_eq!(bits3(&ours.virial), bits3(&theirs.virial), "{what}");
    }
    for &a in &unknown {
        (f[a as usize], f2[a as usize]) = ([0.0; 3], [0.0; 3]);
    }
    assert_eq!(bits3(&f), bits3(&f2), "{what}");
    let kinds = pull.coordinates().iter().map(|c| c.geometry());
    let kinds: Vec<PullGeometry> = kinds.collect();
    format!("{:?} {}", kinds[0], if constrain { "constrained" } else { "potential" })
}

#[test]
fn pulling_is_that_of_upstream() {
    let dir = std::env::temp_dir().join(format!("gmx-rs-pull-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("pull.tpr");
    let mut g = Gen::new(20_270_401);
    let mut seen: BTreeMap<String, i32> = BTreeMap::new();
    for name in ["md-nve", "md-groups", "md-solute", "fep-a-to-b"] {
        let base = tpr::read_file(refdata::path(&format!("runs/{name}.tpr"))).unwrap();
        for round in 0..500 {
            let what = compare(&mut g, &base, &path, &format!("{name} {round}"));
            *seen.entry(what).or_default() += 1;
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
    println!("{seen:#?}");
    assert!(seen.len() >= 14, "{seen:?}");
}
