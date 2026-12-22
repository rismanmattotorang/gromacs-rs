// SPDX-License-Identifier: LGPL-2.1-or-later
//! Differential test of LINCS against `constrain_lincs` of the pinned GROMACS, twice:
//! bit for bit (T0) against upstream's source compiled without SIMD, and within rounding
//! against the SIMD version in the oracle library.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_constraints::{Lincs, LincsOptions, LincsVariable, count_flexible_constraints};
use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::{Matrix3, RVec};
use gmx_oracle::lincs::{self as reference, LincsIn, LincsOut, Variable};
use gmx_testkit::{Gen, boxes, cmp};
use gmx_topology::{Atom, FfParams, IParams, InteractionFunction, MolBlock, MolType, Mtop};

/// Atoms, constraints `type, i, j` and the lengths `(dA, dB)` of each type.
struct Molecule {
    x: Vec<RVec>,
    iatoms: Vec<i32>,
    lengths: Vec<(f32, f32)>,
}

impl Molecule {
    fn atom(&mut self, p: RVec) -> i32 {
        self.x.push(p);
        self.x.len() as i32 - 1
    }

    /// Adds a constraint with the present distance as length at `lambda`.
    fn constrain(&mut self, g: &mut Gen, i: i32, j: i32, lambda: f32, fep: bool, flexible: bool) {
        let (a, b) = (self.x[i as usize], self.x[j as usize]);
        let d = (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f32>().sqrt();
        let lengths = if flexible {
            (0.0, 0.0)
        } else if fep {
            let dd = g.f32(-0.01, 0.01);
            (d - lambda * dd, d - lambda * dd + dd)
        } else {
            (d, d)
        };
        let t = self.lengths.len() as i32;
        self.lengths.push(lengths);
        if g.chance(0.5) {
            self.iatoms.extend_from_slice(&[t, i, j]);
        } else {
            self.iatoms.extend_from_slice(&[t, j, i]);
        }
    }
}

fn step_from(g: &mut Gen, p: RVec, d: f32) -> RVec {
    loop {
        let v = g.point(-1.0, 1.0);
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if n > 0.2 && n < 1.0 {
            return [p[0] + d * v[0] / n, p[1] + d * v[1] / n, p[2] + d * v[2] / n];
        }
    }
}

/// A place at distance `d` from atom `i`: anywhere, or as far as possible from the other
/// atoms, which gives angles like those of real molecules.
fn place(g: &mut Gen, m: &Molecule, i: i32, d: f32, realistic: bool) -> RVec {
    let p = m.x[i as usize];
    let candidates: Vec<RVec> =
        (0..if realistic { 60 } else { 1 }).map(|_| step_from(g, p, d)).collect();
    let nearest = |c: &RVec| {
        m.x.iter()
            .enumerate()
            .filter(|&(k, _)| k != i as usize)
            .map(|(_, a)| (0..3).map(|k| (a[k] - c[k]).powi(2)).sum::<f32>())
            .fold(f32::MAX, f32::min)
    };
    candidates.into_iter().max_by(|a, b| nearest(a).total_cmp(&nearest(b))).unwrap()
}

/// Chains with side atoms, some of them with triangles or flexible constraints.
fn molecule(
    g: &mut Gen,
    realistic: bool,
    triangles: bool,
    flexible: bool,
    lambda: f32,
    fep: bool,
) -> Molecule {
    let mut m = Molecule { x: Vec::new(), iatoms: Vec::new(), lengths: Vec::new() };
    for _ in 0..g.int(1, 8) {
        let p = g.point(0.0, 3.0);
        let mut prev = m.atom(p);
        for _ in 0..g.int(0, 6) {
            let d = g.f32(0.12, 0.16);
            let p = place(g, &m, prev, d, realistic);
            let next = m.atom(p);
            let flex = flexible && g.chance(0.2);
            m.constrain(g, prev, next, lambda, fep, flex);
            for _ in 0..g.int(0, if realistic { 2 } else { 3 }) {
                let p = place(g, &m, next, 0.1, realistic);
                let h = m.atom(p);
                m.constrain(g, next, h, lambda, fep, false);
                // H-X-H angle constraint: a triangle.
                if triangles && g.chance(0.4) {
                    m.constrain(g, prev, h, lambda, fep, false);
                }
            }
            prev = next;
        }
    }
    m
}

fn mtop(m: &Molecule, num_coupled: usize, perturbed_masses: bool) -> Mtop {
    let mut molt = MolType::default();
    molt.atoms.atom = (0..m.x.len())
        .map(|_| Atom { m: 1.0, m_b: if perturbed_masses { 2.0 } else { 1.0 }, ..Atom::default() })
        .collect();
    let (coupled, not_coupled) = m.iatoms.split_at(3 * num_coupled);
    molt.ilist[InteractionFunction::Constraints].iatoms = coupled.to_vec();
    molt.ilist[InteractionFunction::ConstraintsNoCoupling].iatoms = not_coupled.to_vec();
    Mtop {
        ffparams: FfParams { iparams: iparams(m), ..FfParams::default() },
        moltype: vec![molt],
        molblock: vec![MolBlock { type_: 0, nmol: 1, ..MolBlock::default() }],
        natoms: m.x.len() as i32,
        ..Mtop::default()
    }
}

fn iparams(m: &Molecule) -> Vec<IParams> {
    m.lengths.iter().map(|&(d_a, d_b)| IParams::Constraint { d_a, d_b }).collect()
}

fn canon(v: &[RVec]) -> Vec<f32> {
    v.iter().flatten().map(|&c| if c.is_nan() { f32::NAN } else { c }).collect()
}

fn largest_difference(a: &[RVec], b: &[RVec]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0.0, f64::max)
}

fn assert_identical(ours: &LincsOut, want: &LincsOut, case: &str) {
    assert_eq!(ours.ok, want.ok, "success flag, {case}");
    assert_eq!(ours.warn_count, want.warn_count, "warnings, {case}");
    cmp::assert_bits_eq(&canon(&ours.out), &canon(&want.out), &format!("output, {case}"));
    let velocities = |o: &LincsOut| o.v.as_deref().map(canon).unwrap_or_default();
    cmp::assert_bits_eq(&velocities(ours), &velocities(want), &format!("velocities, {case}"));
    let virial = |o: &LincsOut| o.vir.map(|v| canon(&v)).unwrap_or_default();
    cmp::assert_bits_eq(&virial(ours), &virial(want), &format!("virial, {case}"));
    let scalar = |o: &LincsOut| {
        [o.dvdl.unwrap_or(0.0), o.rmsd].map(|v| if v.is_nan() { f32::NAN } else { v })
    };
    cmp::assert_bits_eq(&scalar(ours), &scalar(want), &format!("dvdl and rmsd, {case}"));
}

#[test]
fn lincs_equals_the_reference() {
    let mut g = Gen::new(0x006c_696e_6373);
    let pbcs: Vec<Option<(PbcType, Matrix3)>> = vec![
        None,
        Some((PbcType::Xyz, boxes::rectangular(3.0, 4.0, 5.0))),
        Some((PbcType::XY, boxes::rectangular(3.0, 4.0, 5.0))),
        Some((PbcType::Xyz, [[3.0, 0.0, 0.0], [0.5, 3.0, 0.0], [-0.7, 0.9, 3.0]])),
    ];
    let variables = [
        Variable::Positions,
        Variable::Velocities,
        Variable::Derivative,
        Variable::DerivFlexCon,
        Variable::Force,
        Variable::ForceDispl,
    ];
    let (mut calls, mut constraints, mut warned, mut failed, mut in_triangles) = (0, 0, 0, 0, 0);
    let mut quiet = 0;
    let (mut simd_calls, mut simd_x, mut simd_v, mut simd_vir) = (0, 0.0f64, 0.0f64, 0.0f64);
    for round in 0..6000 {
        let pbc = g.pick(&pbcs);
        let variable = if round % 2 == 0 { Variable::Positions } else { g.pick(&variables) };
        let positions = variable == Variable::Positions;
        let realistic = g.chance(0.5);
        let (triangles, flexible) = (g.chance(0.4), g.chance(0.25));
        let (fep, perturbed_masses) = (g.chance(0.4), g.chance(0.5));
        let dynamics = g.chance(0.8);
        let lambda = g.pick(&[0.0f32, 0.3, 1.0]);
        let m = molecule(&mut g, realistic, triangles, flexible, lambda, fep);
        let n = m.x.len();
        let masses = |g: &mut Gen| -> Vec<f32> { (0..n).map(|_| 1.0 / g.f32(1.0, 16.0)).collect() };
        let mut set_masses = masses(&mut g);
        // Frozen atoms have no inverse mass; no two of them are bonded here.
        if g.chance(0.2) {
            set_masses[0] = 0.0;
        }
        let set_lambda = if g.chance(0.5) { lambda } else { 0.0 };
        let invmass = if fep && perturbed_masses && set_lambda != lambda {
            masses(&mut g)
        } else {
            set_masses.clone()
        };
        // Most rounds are a normal step, some rotate the constraints far.
        let step = if g.chance(0.9) { g.pick(&[1.0e-4f32, 2.0e-3, 6.0e-3]) } else { 0.1 };
        let prime: Vec<RVec> = if positions {
            m.x.iter()
                .map(|p| {
                    let d = g.point(-step, step);
                    [p[0] + d[0], p[1] + d[1], p[2] + d[2]]
                })
                .collect()
        } else {
            (0..n).map(|_| g.point(-2.0, 2.0)).collect()
        };
        let projected: Option<Vec<RVec>> = (!positions).then(|| {
            if g.chance(0.5) { prime.clone() } else { (0..n).map(|_| g.point(-1.0, 1.0)).collect() }
        });
        let v: Option<Vec<RVec>> =
            (positions && g.chance(0.6)).then(|| (0..n).map(|_| g.point(-1.0, 1.0)).collect());
        let vir = g.chance(0.6).then_some([[1.0f32, 2.0, 3.0], [-4.0, 5.0, 6.0], [7.0, -8.0, 9.0]]);
        let dvdl = g.chance(0.7).then_some(g.pick(&[0.0f32, 12.5]));
        let num_coupled = g.int(0, m.iatoms.len() as i64 / 3) as usize;
        let top = mtop(&m, num_coupled, perturbed_masses);
        // None, as upstream has it when the step size of flexible constraints is zero.
        let num_flexible =
            if g.chance(0.2) { 0 } else { count_flexible_constraints(&top).unwrap() };
        let mut input = LincsIn {
            iatoms: &m.iatoms,
            num_coupled,
            num_flexible,
            max_warn: g.pick(&[i32::MAX - 1, i32::MAX]),
            lengths: &m.lengths,
            set_masses: (&set_masses, set_lambda),
            invmass: &invmass,
            mass_perturbed: perturbed_masses,
            n_iter: g.pick(&[0, 1, 1, 2, 4]),
            n_order: g.pick(&[0, 1, 4, 4, 8]),
            dynamics,
            fep,
            delta_t: g.pick(&[0.002, 0.001]),
            warn_angle: g.pick(&[30.0f32, 30.0, 5.0]),
            pbc: pbc.as_ref().map(|(t, b)| (*t, b)),
            lambda,
            dvdl,
            invdt: 500.0,
            variable,
        };
        let run = |plain: bool, input: &LincsIn<'_>| {
            reference::lincs(plain, input, &m.x, &prime, projected.as_deref(), v.as_deref(), vir)
        };
        // The wrapper refuses warnings where no length deviates (finding F-53).
        if run(true, &input).is_err() || run(false, &input).is_err() {
            input.max_warn = i32::MAX;
            quiet += 1;
        }
        let (plain, simd) = (run(true, &input).unwrap(), run(false, &input).unwrap());

        let mut li = Lincs::from_mtop(
            &top,
            input.n_iter as usize,
            input.n_order as usize,
            dynamics,
            num_flexible,
        )
        .unwrap();
        li.set_constraints(&m.iatoms, &iparams(&m), &set_masses, set_lambda, dynamics).unwrap();
        let ours_pbc = pbc.as_ref().map(|(t, b)| Pbc::new(*t, b).unwrap());
        let mut ours = LincsOut {
            ok: true,
            out: projected.clone().unwrap_or_else(|| prime.clone()),
            v: v.clone(),
            vir,
            dvdl,
            warn_count: 0,
            rmsd: 0.0,
        };
        if positions {
            let options = LincsOptions {
                fep,
                delta_t: input.delta_t,
                warn_angle: input.warn_angle,
                max_warn: input.max_warn,
            };
            let report = li
                .constrain_positions(
                    &options,
                    &invmass,
                    &m.x,
                    &mut ours.out,
                    ours_pbc.as_ref(),
                    lambda,
                    ours.dvdl.as_mut(),
                    input.invdt,
                    ours.v.as_deref_mut(),
                    ours.vir.as_mut(),
                    true,
                )
                .unwrap();
            ours.ok = report.ok;
            assert_eq!(li.warn_count() as usize, report.warnings.len());
            warned += usize::from(report.warn);
        } else {
            let econq = match variable {
                Variable::DerivFlexCon => LincsVariable::DerivativeFlexibleOnly,
                Variable::Force => LincsVariable::Force,
                _ => LincsVariable::Derivative,
            };
            let dvdl = if fep { ours.dvdl.as_mut() } else { None };
            li.project(
                econq,
                &invmass,
                &m.x,
                &prime,
                &mut ours.out,
                ours_pbc.as_ref(),
                dvdl,
                ours.vir.as_mut(),
            )
            .unwrap();
        }
        ours.warn_count = li.warn_count();
        ours.rmsd = li.rmsd();
        let case = format!(
            "round {round} {variable:?} pbc {:?} constraints {} triangles {} fep {fep} step {step}",
            pbc.map(|p| p.0),
            li.num_constraints(),
            li.num_triangle_constraints(),
        );
        assert_identical(&ours, &plain, &case);

        // Elsewhere the matrix expansion may diverge, or a constraint may turn by 90
        // degrees; both magnify the rounding differences without bound.
        if realistic && !triangles && step < 0.05 {
            simd_calls += 1;
            assert_eq!(plain.ok, simd.ok, "{case}");
            let dx = largest_difference(&ours.out, &simd.out);
            simd_x = simd_x.max(dx);
            let limit = if positions { 2.0e-6 } else { 1.0e-5 };
            assert!(dx < limit, "difference {dx:e} from the SIMD version, {case}");
            if let (Some(a), Some(b)) = (&ours.v, &simd.v) {
                simd_v = simd_v.max(largest_difference(a, b));
            }
            if let (Some(a), Some(b)) = (&ours.vir, &simd.vir) {
                simd_vir = simd_vir.max(largest_difference(a, b));
            }
        }
        calls += 1;
        constraints += li.num_constraints();
        in_triangles += li.num_triangle_constraints();
        failed += usize::from(!ours.ok);
    }
    // The velocities carry the factor 1/dt = 500.
    assert!(simd_v < 1.0e-3 && simd_vir < 1.0e-5, "{simd_v:e} {simd_vir:e}");
    assert!(warned > 100 && failed > 10 && in_triangles > 1000, "{warned} {failed} {in_triangles}");
    println!(
        "lincs: {calls} calls, {constraints} constraints, {in_triangles} in triangles, {warned} calls with warnings, {failed} failed on both sides: identical to the plain version; largest difference from the SIMD version in {simd_calls} calls {simd_x:.1e}, in velocities {simd_v:.1e}, in the virial {simd_vir:.1e}; {quiet} calls without the list of warnings because no length deviated"
    );
}
