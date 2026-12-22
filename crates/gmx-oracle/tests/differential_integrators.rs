// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of stochastic and Brownian dynamics, velocity Verlet, leap-frog
//! in a deforming box, kinetic energy, removal of centre-of-mass motion, box deformation
//! and virial against the pinned GROMACS.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::{Matrix3, RVec};
use gmx_integrate::com::{ComRemoval, ComRemovalMode, com_dimensions};
use gmx_integrate::coupling::calc_pres;
use gmx_integrate::coupling::pressure::Freeze;
use gmx_integrate::coupling::temperature::TemperatureGroup;
use gmx_integrate::deform::{BoxDeformation, SystemMomentum};
use gmx_integrate::kinetic::{
    FlowProfile, KineticEnergy, KineticInput, PerturbedMasses, compute_kinetic_energy,
    correct_for_flow_momentum, sum_ekin,
};
use gmx_integrate::update::{
    BdStep, BoxVelocity, SdStage, SdStep, UpdateAtoms, finish_update, have_partially_frozen_groups,
    sd_constants, update_bd, update_sd, update_vv_positions, update_vv_velocities,
};
use gmx_integrate::virial::calc_vir;
use gmx_integrate::{
    Acceleration, LeapfrogStep, PressureCoupling, SimdUpdate, TemperatureCoupling,
    positions_for_constraint_virial, update_md,
};
use gmx_oracle::update::{self as oracle, UpdateIn, UpdateKind};
use gmx_testkit::{Gen, cmp};

const PC: [PressureCoupling; 6] = [
    PressureCoupling::No,
    PressureCoupling::Berendsen,
    PressureCoupling::ParrinelloRahman,
    PressureCoupling::Isotropic,
    PressureCoupling::Mttk,
    PressureCoupling::CRescale,
];
const ZERO: Matrix3 = [[0.0; 3]; 3];

fn simd() -> SimdUpdate {
    match gmx_oracle::oracle::simd_update_kind() {
        0 => SimdUpdate::None,
        1 => SimdUpdate::Fused,
        _ => SimdUpdate::Unfused,
    }
}

fn same(ours: &[RVec], theirs: &[RVec], case: &str) {
    cmp::assert_bits_eq(&cmp::flat(ours), &cmp::flat(theirs), &case);
}

fn index(g: &mut Gen, n: usize, ngroups: usize) -> Vec<u16> {
    if ngroups > 1 || g.chance(0.5) {
        (0..n).map(|_| g.below(ngroups as u64) as u16).collect()
    } else {
        vec![]
    }
}

fn general_matrix(g: &mut Gen, size: f32) -> Matrix3 {
    [g.point(-size, size), g.point(-size, size), g.point(-size, size)]
}

fn random_box(g: &mut Gen) -> Matrix3 {
    [
        [g.f32(2.0, 6.0), 0.0, 0.0],
        [g.f32(-1.0, 1.0), g.f32(2.0, 6.0), 0.0],
        [g.f32(-1.0, 1.0), g.f32(-1.0, 1.0), g.f32(2.0, 6.0)],
    ]
}

/// A random system and the options that all updates share.
struct System {
    nrdf: Vec<f32>,
    tau_t: Vec<f32>,
    ref_t: Vec<f32>,
    lambda: Vec<f32>,
    frozen: Vec<[bool; 3]>,
    acceleration: Vec<RVec>,
    c_tc: Vec<u16>,
    c_freeze: Vec<u16>,
    c_acc: Vec<u16>,
    shells: Vec<bool>,
    inv_mass: Vec<f32>,
    inv_mass_per_dim: Vec<RVec>,
    b: Matrix3,
    m: Matrix3,
    epc: usize,
    nstpcouple: i32,
    dt: f64,
    step: i64,
    seed: i64,
    x: Vec<RVec>,
    v: Vec<RVec>,
    f: Vec<RVec>,
}

impl System {
    fn new(g: &mut Gen) -> Self {
        let n = g.int(0, 40) as usize;
        let ngtc = g.pick(&[1usize, 1, 2, 4]);
        let ngacc = g.pick(&[1usize, 1, 3]);
        let frozen = match g.below(4) {
            0 | 1 => vec![[false; 3]],
            2 => vec![[false; 3], [true; 3]],
            _ => vec![[false; 3], [true, false, false], [false, true, true], [true; 3]],
        };
        let with_shells = g.chance(0.3);
        let inv_mass: Vec<f32> = (0..n).map(|_| 1.0 / g.f32(1.0, 40.0)).collect();
        Self {
            nrdf: (0..ngtc).map(|_| g.f32(3.0, 900.0)).collect(),
            tau_t: (0..ngtc).map(|_| g.pick(&[2.0, 0.5, 0.01, 0.0, -1.0])).collect(),
            ref_t: (0..ngtc).map(|_| g.pick(&[300.0, 310.15, 0.0, 1000.0])).collect(),
            lambda: (0..ngtc).map(|_| g.f32(0.9, 1.1)).collect(),
            acceleration: if g.chance(0.5) {
                vec![[0.0; 3]; ngacc]
            } else {
                (0..ngacc).map(|_| g.point(-50.0, 50.0)).collect()
            },
            c_tc: index(g, n, ngtc),
            c_freeze: index(g, n, frozen.len()),
            c_acc: index(g, n, ngacc),
            frozen,
            shells: (0..n).map(|_| with_shells && g.chance(0.2)).collect(),
            inv_mass_per_dim: inv_mass.iter().map(|&m| [m; 3]).collect(),
            inv_mass,
            b: random_box(g),
            m: general_matrix(g, 0.2),
            epc: g.pick(&[0usize, 1, 2, 2, 4, 5]),
            nstpcouple: g.pick(&[1, 10, 0]),
            dt: g.pick(&[0.002, 0.001, 0.0005, 0.004]),
            step: g.pick(&[0i64, 1, 10, 11, 20, 991, 123_456_789_012]),
            seed: g.pick(&[1993i64, -1, 0, 1 << 33 | 5, -987_654_321]),
            x: (0..n).map(|_| g.point(-3.0, 6.0)).collect(),
            v: (0..n).map(|_| g.point(-2.0, 2.0)).collect(),
            f: (0..n).map(|_| g.point(-3000.0, 3000.0)).collect(),
        }
    }

    fn groups(&self) -> Vec<TemperatureGroup> {
        (0..self.nrdf.len())
            .map(|i| TemperatureGroup {
                nrdf: self.nrdf[i],
                tau_t: self.tau_t[i],
                reference_temperature: self.ref_t[i],
                ..Default::default()
            })
            .collect()
    }

    fn freeze(&self) -> Freeze<'_> {
        Freeze { dims: &self.frozen, groups: &self.c_freeze }
    }

    fn atoms(&self) -> UpdateAtoms<'_> {
        UpdateAtoms {
            inv_mass: &self.inv_mass,
            shells: &self.shells,
            freeze: self.freeze(),
            tc_groups: &self.c_tc,
            acceleration_groups: &self.c_acc,
            acceleration: &self.acceleration,
            global_index: &[],
        }
    }

    fn oracle(&self, kind: UpdateKind) -> UpdateIn<'_> {
        UpdateIn {
            kind,
            etc: 0,
            epc: self.epc as i32,
            nstpcouple: self.nstpcouple,
            dt: self.dt,
            step: self.step,
            seed: self.seed,
            bd_fric: 0.0,
            veta: 0.0,
            nrdf: &self.nrdf,
            tau_t: &self.tau_t,
            ref_t: &self.ref_t,
            lambda: &self.lambda,
            freeze: &self.frozen,
            acceleration: &self.acceleration,
            c_tc: &self.c_tc,
            c_freeze: &self.c_freeze,
            c_acc: &self.c_acc,
            shells: &self.shells,
            inv_mass: &self.inv_mass,
            inv_mass_per_dim: &self.inv_mass_per_dim,
            box_: &self.b,
            pr_m: &self.m,
            deform: None,
            finish: None,
            moved: None,
        }
    }

    fn leapfrog(&self) -> LeapfrogStep<'_> {
        LeapfrogStep {
            dt: self.dt as f32,
            step: self.step,
            tcoupl: TemperatureCoupling::No,
            pcoupl: PC[self.epc],
            nsttcouple: 1,
            nstpcouple: self.nstpcouple,
            tc_groups: &self.c_tc,
            tc_lambda: &self.lambda,
            nh_vxi: &[],
            acceleration: Acceleration::None,
            inv_mass: &self.inv_mass,
            inv_mass_per_dim: &self.inv_mass_per_dim,
            box_: &self.b,
            parrinello_rahman_m: &self.m,
            have_partially_frozen_atoms: have_partially_frozen_groups(&self.frozen),
            simd: simd(),
        }
    }
}

#[test]
fn stochastic_dynamics_is_identical() {
    let mut g = Gen::new(0x7364_0001);
    let mut atoms = 0;
    for case in 0..6000 {
        let s = System::new(&mut g);
        atoms += s.x.len();
        let constants = sd_constants(s.dt, &s.groups());
        let p = SdStep {
            dt: s.dt as f32,
            step: s.step,
            seed: s.seed,
            constants: &constants,
            pcoupl: PC[s.epc],
            nstpcouple: s.nstpcouple,
            parrinello_rahman_m: &s.m,
        };
        let two_stages = g.chance(0.5);
        let finish = (!two_stages || !s.c_freeze.is_empty()).then_some(two_stages);
        let kind =
            if two_stages { UpdateKind::StochasticTwoStages } else { UpdateKind::Stochastic };
        let (mut x, mut v, mut xp) = (s.x.clone(), s.v.clone(), vec![[0.0; 3]; s.x.len()]);
        if two_stages {
            update_sd(&p, SdStage::ForcesOnly, &s.atoms(), &x, &mut xp, &mut v, &s.f).unwrap();
            update_sd(&p, SdStage::FrictionAndNoiseOnly, &s.atoms(), &x, &mut xp, &mut v, &[])
                .unwrap();
        } else {
            update_sd(&p, SdStage::Combined, &s.atoms(), &x, &mut xp, &mut v, &s.f).unwrap();
        }
        // Constraints may move atoms along frozen dimensions too.
        let moved: Vec<RVec> = (0..x.len()).map(|_| g.point(-3.0, 6.0)).collect();
        let (mut rx, mut rv) = (s.x.clone(), s.v.clone());
        let rxp = oracle::update(
            &UpdateIn { finish, moved: Some(&moved), ..s.oracle(kind) },
            &mut rx,
            &mut rv,
            &s.f,
        )
        .unwrap();
        same(&v, &rv, &format!("velocities {case} {kind:?}"));
        same(&xp, &rxp, &format!("new positions {case} {kind:?}"));
        if let Some(constraints) = finish {
            finish_update(&s.freeze(), constraints, &moved, &mut x).unwrap();
            same(&x, &rx, &format!("positions {case} {kind:?}"));
        }
    }
    println!("stochastic dynamics: 6000 steps, {atoms} atoms identical");
}

#[test]
fn brownian_dynamics_is_identical() {
    let mut g = Gen::new(0x6264_0002);
    for case in 0..5000 {
        let s = System::new(&mut g);
        let friction = g.pick(&[0.0f32, 1000.0, 55.5]);
        let groups = s.groups();
        let p = BdStep { dt: s.dt, step: s.step, seed: s.seed, friction, groups: &groups };
        let (mut v, mut xp) = (s.v.clone(), vec![[0.0; 3]; s.x.len()]);
        update_bd(&p, &s.atoms(), &s.x, &mut xp, &mut v, &s.f).unwrap();
        let (mut rx, mut rv) = (s.x.clone(), s.v.clone());
        let input = UpdateIn { bd_fric: friction, ..s.oracle(UpdateKind::Brownian) };
        let rxp = oracle::update(&input, &mut rx, &mut rv, &s.f).unwrap();
        same(&v, &rv, &format!("velocities {case} {friction}"));
        same(&xp, &rxp, &format!("new positions {case} {friction}"));
    }
}

#[test]
fn velocity_verlet_is_identical() {
    let mut g = Gen::new(0x7676_0003);
    let mut extended_steps = 0;
    for case in 0..6000 {
        let s = System::new(&mut g);
        let etc = g.pick(&[0, 1, 2, 6]);
        let veta = g.pick(&[0.0f32, 0.3, -0.02, 40.0]);
        let extended = (etc == 2
            || matches!(PC[s.epc], PressureCoupling::ParrinelloRahman | PressureCoupling::Mttk))
        .then_some(BoxVelocity { veta, nrdf: s.nrdf[0] });
        extended_steps += usize::from(extended.is_some());
        let dt = s.dt as f32;
        let input = |kind| UpdateIn { etc, veta, ..s.oracle(kind) };

        let (mut v, mut xp) = (s.v.clone(), vec![[0.0; 3]; s.x.len()]);
        update_vv_velocities(dt, extended, &s.atoms(), &mut v, &s.f).unwrap();
        let (mut rx, mut rv) = (s.x.clone(), s.v.clone());
        oracle::update(&input(UpdateKind::VerletVelocities), &mut rx, &mut rv, &s.f).unwrap();
        same(&v, &rv, &format!("velocities {case} {extended:?}"));

        update_vv_positions(dt, extended, &s.atoms(), &s.x, &mut xp, &v).unwrap();
        let rxp =
            oracle::update(&input(UpdateKind::VerletPositions), &mut rx, &mut rv, &s.f).unwrap();
        same(&xp, &rxp, &format!("new positions {case} {extended:?}"));
        same(&v, &rv, "velocities do not change");
    }
    assert!(extended_steps > 1000);
}

#[test]
fn leapfrog_in_a_deforming_box_and_for_the_constraint_virial_is_identical() {
    let mut g = Gen::new(0x6466_0004);
    for case in 0..6000 {
        let s = System::new(&mut g);
        let p = s.leapfrog();
        let (mut v, mut xp) = (s.v.clone(), vec![[0.0; 3]; s.x.len()]);
        positions_for_constraint_virial(&p, &s.x, &mut xp, &v, &s.f).unwrap();
        let (mut rx, mut rv) = (s.x.clone(), s.v.clone());
        let input = s.oracle(UpdateKind::ConstraintVirial);
        let rxp = oracle::update(&input, &mut rx, &mut rv, &s.f).unwrap();
        same(&xp, &rxp, &format!("constraint virial {case}"));

        let mut deform = ZERO;
        for (i, j) in [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)] {
            if g.chance(0.4) {
                deform[i][j] = g.f32(-0.5, 0.5);
            }
        }
        if deform == ZERO {
            deform[1][0] = 0.25;
        }
        let m = [g.f64(-90.0, 90.0), g.f64(-90.0, 90.0), g.f64(-90.0, 90.0), g.f64(10.0, 900.0)];
        let momentum = SystemMomentum { momentum: [m[0], m[1], m[2]], mass: m[3] };
        let acceleration = Acceleration::Deformation { deform: &deform, momentum };
        let (etc, tcoupl) = g.pick(&[
            (0, TemperatureCoupling::No),
            (1, TemperatureCoupling::Berendsen),
            (2, TemperatureCoupling::NoseHoover),
            (6, TemperatureCoupling::VRescale),
        ]);
        let nh_vxi = vec![0.0; s.nrdf.len()];
        let p = LeapfrogStep { acceleration, tcoupl, nh_vxi: &nh_vxi, ..p };
        update_md(&p, &s.x, &mut xp, &mut v, &s.f).unwrap();
        let input = UpdateIn { etc, deform: Some((&deform, m)), ..s.oracle(UpdateKind::Leapfrog) };
        let rxp = oracle::update(&input, &mut rx, &mut rv, &s.f).unwrap();
        same(&v, &rv, &format!("velocities with deformation {case}"));
        same(&xp, &rxp, &format!("new positions with deformation {case}"));
    }
}

fn momentum4(m: &SystemMomentum) -> [f64; 4] {
    [m.momentum[0], m.momentum[1], m.momentum[2], m.mass]
}

#[test]
fn kinetic_energy_and_temperature_are_identical() {
    let mut g = Gen::new(0x6b65_0005);
    for case in 0..8000 {
        let n = g.int(1, 60) as usize;
        let flow = g.below(3);
        let velocity_verlet = flow != 1 && g.chance(0.4);
        let scale_ekin = g.chance(0.5);
        let read_ekin = g.chance(0.2);
        let full_step = velocity_verlet || read_ekin;
        let ngtc = if flow == 2 { 1 } else { g.pick(&[1usize, 2, 5]) };
        let c_tc = index(&mut g, n, ngtc);
        let mass: Vec<f32> = (0..n).map(|_| g.f32(1.0, 40.0)).collect();
        let mass_b: Vec<f32> = mass.iter().map(|m| m + g.f32(-0.5, 0.5)).collect();
        let perturbed: Vec<bool> = (0..n).map(|_| g.chance(0.3)).collect();
        let perturb = g.chance(0.5);
        let x: Vec<RVec> = (0..n).map(|_| g.point(-3.0, 6.0)).collect();
        let v: Vec<RVec> = (0..n).map(|_| g.point(-2.0, 2.0)).collect();
        let b = random_box(&mut g);
        let deform = general_matrix(&mut g, 0.4);
        let (force_vir, shake_vir) = (general_matrix(&mut g, 90.0), general_matrix(&mut g, 90.0));
        let need_old = g.chance(0.5);

        let mut groups: Vec<TemperatureGroup> = (0..ngtc)
            .map(|_| TemperatureGroup {
                nrdf: g.pick(&[0.0, 3.0, 57.5, 1200.0]),
                ekinh: general_matrix(&mut g, 300.0),
                ekinh_old: general_matrix(&mut g, 300.0),
                ekinf: general_matrix(&mut g, 300.0),
                ekinscalef_nhc: g.f64(0.9, 1.1),
                ekinscaleh_nhc: g.f64(0.9, 1.1),
                ..Default::default()
            })
            .collect();
        let mut momentum = || SystemMomentum {
            momentum: [g.f64(-90.0, 90.0), g.f64(-90.0, 90.0), g.f64(-90.0, 90.0)],
            mass: g.f64(10.0, 900.0),
        };
        let mut total = KineticEnergy {
            momentum_half: momentum(),
            momentum_half_old: momentum(),
            momentum_full: momentum(),
            dekindl: 3.5,
            dekindl_old: -1.25,
            mvcos: 0.75,
            ekin: ZERO,
        };
        let vcos = 0.3f32;
        let flat = |t: &TemperatureGroup| {
            let mut a = [0.0f32; 30];
            a[..3].copy_from_slice(&[t.nrdf, t.temperature, t.temperature_half]);
            a[3..12].copy_from_slice(t.ekinh.as_flattened());
            a[12..21].copy_from_slice(t.ekinh_old.as_flattened());
            a[21..].copy_from_slice(t.ekinf.as_flattened());
            a
        };
        let scales = |t: &TemperatureGroup| [t.ekinscalef_nhc, t.ekinscaleh_nhc];
        let momenta = |t: &KineticEnergy| {
            [&t.momentum_half, &t.momentum_half_old, &t.momentum_full].map(momentum4)
        };
        let mut reference = oracle::GlobalsState {
            groups: groups.iter().map(flat).collect(),
            scale: groups.iter().map(scales).collect(),
            total: [total.dekindl, total.dekindl_old, total.mvcos, vcos, 0.0, 0.0, 0.0, 0.0],
            momenta: momenta(&total),
            ekin: ZERO,
            pres: ZERO,
        };
        oracle::globals(
            &oracle::GlobalsIn {
                velocity_verlet,
                flow: [oracle::Flow::None, oracle::Flow::Cosine, oracle::Flow::Deform(&deform)]
                    [flow as usize],
                scale_ekin,
                read_ekin,
                need_old_reduction: need_old,
                box_: &b,
                c_tc: &c_tc,
                mass: &mass,
                perturbation: perturb.then_some((&mass, &mass_b, &perturbed)),
                x: &x,
                v: &v,
                force_vir: &force_vir,
                shake_vir: &shake_vir,
            },
            &mut reference,
        )
        .unwrap();

        let input = KineticInput {
            mass: &mass,
            tc_groups: &c_tc,
            perturbation: perturb.then_some(PerturbedMasses {
                perturbed: &perturbed,
                mass_a: &mass,
                mass_b: &mass_b,
            }),
            flow: [
                FlowProfile::None,
                FlowProfile::Cosine { vcos },
                FlowProfile::Deformation(&deform),
            ][flow as usize],
            box_: &b,
            x: &x,
            v: &v,
        };
        if !read_ekin {
            compute_kinetic_energy(&input, full_step, &mut groups, &mut total).unwrap();
            if flow == 2 {
                correct_for_flow_momentum(&mut groups, &total, full_step, need_old).unwrap();
            }
        }
        let (t, dvdl) = sum_ekin(&mut groups, &mut total, full_step, scale_ekin);
        let mut virial = ZERO;
        for (sum, (a, c)) in virial
            .iter_mut()
            .flatten()
            .zip(force_vir.as_flattened().iter().zip(shake_vir.as_flattened()))
        {
            *sum = a + c;
        }
        let (pres, scalar) = calc_pres(true, &b, &total.ekin, &virial);

        let name = format!("{case} flow {flow} vv {velocity_verlet}");
        for (ours, theirs) in groups.iter().zip(&reference.groups) {
            cmp::assert_bits_eq(&flat(ours), theirs, &name);
        }
        assert_eq!(groups.iter().map(scales).collect::<Vec<_>>(), reference.scale, "{name}");
        // The amplitude of the profile is the momentum divided by the mass.
        let tmass = mass.iter().fold(0.0f32, |s, m| s + m);
        let e = &total.ekin;
        let ours = [
            total.dekindl,
            total.dekindl_old,
            total.mvcos,
            total.mvcos / tmass,
            t,
            e[0][0] + e[1][1] + e[2][2],
            dvdl,
            scalar,
        ];
        cmp::assert_bits_eq(&ours, &reference.total, &name);
        cmp::assert_bits_eq(e.as_flattened(), reference.ekin.as_flattened(), &name);
        cmp::assert_bits_eq(pres.as_flattened(), reference.pres.as_flattened(), &name);
        if flow == 2 {
            assert_eq!(momenta(&total), reference.momenta, "{name}");
        }
    }
}

#[test]
fn removal_of_centre_of_mass_motion_is_identical() {
    const MODES: [ComRemovalMode; 4] = [
        ComRemovalMode::Linear,
        ComRemovalMode::Angular,
        ComRemovalMode::No,
        ComRemovalMode::LinearAccelerationCorrection,
    ];
    let mut g = Gen::new(0x636f_0006);
    let (mut removed, mut warned) = ([0; 4], [0; 2]);
    for case in 0..10_000 {
        let n = g.int(1, 60) as usize;
        let ngroups = g.int(1, 3) as usize;
        let rest = u64::from(g.chance(0.5));
        let group_of_atom: Vec<u8> = (0..n).map(|_| g.below(ngroups as u64 + rest) as u8).collect();
        let wide: Vec<u16> = group_of_atom.iter().map(|&a| u16::from(a)).collect();
        // As upstream, the index is left out when there is one group.
        let c_vcm = if group_of_atom.iter().all(|&a| a == 0) && g.chance(0.5) {
            vec![]
        } else {
            wide.clone()
        };
        let frozen = vec![[false; 3], [true, false, true], [true; 3]];
        let c_freeze = if g.chance(0.4) { index(&mut g, n, 3) } else { vec![] };
        let mass: Vec<f32> = (0..n).map(|_| g.f32(1.0, 40.0)).collect();
        let mode = g.below(4) as usize;
        let (pbc, nwall) = g.pick(&[(0, 0), (0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (3, 0)]);
        let (nstcomm, dt) = (g.pick(&[1, 100, 10, 0]), g.pick(&[0.002, 0.0015]));
        let give_x = mode == 1 || g.chance(0.7);
        let speed = g.pick(&[0.0f32, 0.1, 2.0]);
        let mut x: Vec<RVec> = (0..n).map(|_| g.point(-2.0, 3.0)).collect();
        let mut v: Vec<RVec> = (0..n)
            .map(|i| {
                let r = g.point(-1.0, 1.0);
                // With a rotation around the origin.
                [r[0] + speed - speed * x[i][1], r[1] + speed * x[i][0], r[2] - speed]
            })
            .collect();
        let (mut rx, mut rv) = (x.clone(), v.clone());
        let input = oracle::ComIn {
            mode: mode as i32,
            pbc_type: pbc,
            nwall,
            nstcomm,
            dt,
            ngroups,
            group_of_atom: &group_of_atom,
            c_vcm: &c_vcm,
            freeze: &frozen,
            c_freeze: &c_freeze,
            mass: &mass,
        };
        let Ok((theirs, counts)) =
            oracle::remove_com_motion(&input, give_x.then_some(&mut rx[..]), &mut rv)
        else {
            continue;
        };
        let name = format!("{case} mode {mode} pbc {pbc} walls {nwall}");
        let ndim = com_dimensions(pbc == 2 && nwall > 0, pbc == 3);
        let mut com = ComRemoval::new(MODES[mode], ndim, nstcomm, dt, ngroups, &wide).unwrap();
        com.accumulate(&mass, &c_vcm, &x, &v).unwrap();
        let warnings = com.process().unwrap();
        let freeze = Freeze { dims: &frozen, groups: &c_freeze };
        com.remove(
            &c_vcm,
            (!c_freeze.is_empty()).then_some(&freeze),
            give_x.then_some(&mut x[..]),
            &mut v,
        )
        .unwrap();
        same(&v, &rv, &name);
        same(&x, &rx, &name);
        let ours = [
            warnings.iter().filter(|w| w.temperature.is_some()).count() as i32,
            warnings.iter().filter(|w| w.rotation.is_some()).count() as i32,
        ];
        assert_eq!(ours, counts, "{name}");
        warned[0] += counts[0];
        warned[1] += counts[1];
        if nstcomm > 0 && mode != 2 {
            removed[mode] += 1;
            assert_eq!(com.groups().len(), ngroups + 1);
            for (o, t) in com.groups().iter().zip(&theirs) {
                let mut a = vec![o.ndf, o.mass];
                a.extend([o.p, o.v, o.x, o.j, o.w].iter().flatten());
                a.extend(o.inertia.as_flattened());
                cmp::assert_bits_eq(&a, t, &name);
            }
        }
    }
    println!("centre-of-mass motion: {removed:?} removals per mode, {warned:?} warnings");
    assert!(removed[0] > 500 && removed[1] > 500 && removed[3] > 500);
    assert!(warned[0] > 100 && warned[1] > 100);
}

#[test]
fn box_deformation_is_identical() {
    let mut g = Gen::new(0x6266_0007);
    let mut moved_back = 0;
    for case in 0..20_000 {
        let mut reference_box = random_box(&mut g);
        let mut deform = ZERO;
        for (i, j) in [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)] {
            if g.chance(0.5) {
                deform[i][j] = g.f32(-0.5, 0.5);
            }
        }
        let initial_step = g.pick(&[0i64, 0, 5000]);
        let step = initial_step + g.int(0, 40_000);
        let dt = g.pick(&[0.002, 0.001]);
        // The box of the step before, or an earlier one.
        let mut b = if g.chance(0.5) { reference_box } else { random_box(&mut g) };
        // Skewed boxes that jump by half a box length, where rounding decides.
        let (mut dt, mut step) = (dt, step);
        if g.chance(0.5) {
            (dt, step) = (1.0, initial_step);
            for (i, j) in [(1, 0), (2, 0), (2, 1)] {
                let length = reference_box[j][j];
                reference_box[i][j] = g.f32(-6.0, 6.0) * length;
                deform[i][j] = g.pick(&[0.5, -0.5, 1.5, -1.5]) * length;
            }
            for d in 0..3 {
                deform[d][d] = 0.0;
            }
            b = reference_box;
        }
        let mut rb = b;
        if oracle::deform_box(dt, initial_step, &deform, &reference_box, &mut rb, step).is_err() {
            continue;
        }
        let p = BoxDeformation { dt, initial_step, deform, reference_box };
        p.apply(&mut b, step).unwrap();
        cmp::assert_bits_eq(b.as_flattened(), rb.as_flattened(), &format!("box {case}"));
        let elapsed = ((step + 1 - initial_step) as f64 * dt) as f32;
        moved_back += usize::from(
            deform[2][1] != 0.0
                && (reference_box[2][1] + elapsed * deform[2][1] - b[2][1]).abs() > 1.0,
        );
    }
    println!("{moved_back} boxes with a vector moved back");
    assert!(moved_back > 100);
}

#[test]
fn virial_is_identical() {
    let mut g = Gen::new(0x7669_0008);
    for case in 0..4000 {
        let n = g.pick(&[0, 1, 7, 45, 300]);
        let x: Vec<RVec> = (0..n).map(|_| g.point(-9.0, 9.0)).collect();
        let f: Vec<RVec> = (0..n).map(|_| g.point(-900.0, 900.0)).collect();
        let b = random_box(&mut g);
        let screw = g.chance(0.5).then_some(&b);
        let mut vir = general_matrix(&mut g, 50.0);
        let mut reference = vir;
        calc_vir(&x, &f, screw, &mut vir).unwrap();
        oracle::calc_vir(&x, &f, screw, &mut reference).unwrap();
        cmp::assert_bits_eq(vir.as_flattened(), reference.as_flattened(), &format!("{case}"));
    }
}
