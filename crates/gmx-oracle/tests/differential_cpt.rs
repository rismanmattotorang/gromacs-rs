// SPDX-License-Identifier: LGPL-2.1-or-later
//! Checkpoints (`gmx_io::cpt`) against `checkpoint.cpp`: files written by the pinned `mdrun`,
//! generated files with every item, and all old versions.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fmt::{Display, Write as _};
use std::path::PathBuf;
use std::sync::Mutex;

use gmx_core::Matrix3;
use gmx_io::XdrWriter;
use gmx_io::cpt::{
    AwhBias, AwhHistory, AwhPoint, Checkpoint, CorrelationBlock, CorrelationGrid, DeltaHHistory,
    EkinState, EnergyHistory, EssentialDynamicsHistory, FreeEnergyHistory, Header, OutputFile,
    PullCoordinateHistory, PullHistory, State, SwapHistory, SwapIonType,
};
use gmx_io::kvt::{KvtObject, KvtValue};
use gmx_oracle::text as oracle;
use gmx_testkit::{Gen, refdata};

/// The tests share the files.
static LOCK: Mutex<()> = Mutex::new(());

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gmx-rs-cpt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// Lines of the form that the shim writes.
#[derive(Default)]
struct Text(String);

impl Text {
    fn line(&mut self, name: &str) -> &mut Self {
        if !self.0.is_empty() {
            self.0.push('\n');
        }
        self.0.push_str(name);
        self
    }
    fn ints<T: Display>(&mut self, v: &[T]) -> &mut Self {
        v.iter().for_each(|v| write!(self.0, " {v}").unwrap());
        self
    }
    fn floats(&mut self, v: &[f32]) -> &mut Self {
        v.iter().for_each(|v| write!(self.0, " {:08x}", v.to_bits()).unwrap());
        self
    }
    fn doubles(&mut self, v: &[f64]) -> &mut Self {
        v.iter().for_each(|v| write!(self.0, " {:016x}", v.to_bits()).unwrap());
        self
    }
    fn strings(&mut self, v: &[&str]) -> &mut Self {
        v.iter().for_each(|v| write!(self.0, " |{v}|").unwrap());
        self
    }
}

fn header_text(t: &mut Text, c: &Checkpoint) {
    let h = &c.header;
    t.line("header").ints(&[h.file_version]);
    t.strings(&[&h.version, &h.build[0], &h.build[1], &h.build[2], &h.program, &h.time_stamp]);
    t.ints(&[
        h.double_precision.map_or(-1, i32::from),
        h.num_atoms,
        h.num_temperature_groups,
        h.nose_hoover_chain_length,
        h.num_barostat_chains,
        h.num_lambda,
        h.integrator,
        h.simulation_part,
    ]);
    t.ints(&[h.step]).doubles(&[h.time]).ints(&[h.num_ranks]).ints(&h.dd_cells);
    t.ints(&[h.num_pme_ranks, i32::from(h.modular_simulator)]);
    for f in &c.output_files {
        t.line("file").strings(&[&f.name]).ints(&[f.offset]).ints(&[f.checksum_size]);
        t.ints(&f.checksum);
    }
}

fn state_text(t: &mut Text, s: &State) {
    let matrix = |t: &mut Text, name: &str, m: &Option<Matrix3>| {
        m.iter().for_each(|m| {
            t.line(name).floats(m.as_flattened());
        });
    };
    let doubles = |t: &mut Text, name: &str, v: &Option<Vec<f64>>| {
        v.iter().for_each(|v| {
            t.line(name).doubles(v);
        });
    };
    let floats = |t: &mut Text, name: &str, v: Option<&[f32]>| {
        v.iter().for_each(|v| {
            t.line(name).floats(v);
        });
    };
    floats(t, "lambda", s.lambda.as_ref().map(|l| &l[..]));
    matrix(t, "box", &s.box_);
    matrix(t, "box_rel", &s.box_rel);
    matrix(t, "boxv", &s.box_velocity);
    matrix(t, "pres_prev", &s.pressure_prev);
    doubles(t, "nosehoover_xi", &s.nose_hoover_xi);
    doubles(t, "therm_integral", &s.thermostat_integral);
    floats(t, "x", s.x.as_deref().map(<[_]>::as_flattened));
    floats(t, "v", s.v.as_deref().map(<[_]>::as_flattened));
    floats(t, "disre_initf", s.disre_init.as_ref().map(std::slice::from_ref));
    floats(t, "disre_rm3tav", s.disre_rm3tav.as_deref());
    floats(t, "orire_initf", s.orire_init.as_ref().map(std::slice::from_ref));
    floats(t, "orire_Dtav", s.orire_dtav.as_deref());
    matrix(t, "svir_prev", &s.shake_virial_prev);
    doubles(t, "nosehoover_vxi", &s.nose_hoover_vxi);
    floats(t, "veta", s.veta.as_ref().map(std::slice::from_ref));
    floats(t, "vol0", s.vol0.as_ref().map(std::slice::from_ref));
    doubles(t, "nhpres_xi", &s.barostat_xi);
    doubles(t, "nhpres_vxi", &s.barostat_vxi);
    matrix(t, "fvir_prev", &s.force_virial_prev);
    s.fep_state.iter().for_each(|&v| {
        t.line("fep_state").ints(&[v]);
    });
    s.barostat_integral.iter().for_each(|&v| {
        t.line("baros_integral").doubles(&[v]);
    });
    let com = s.pull_com_prev_step.iter();
    com.for_each(|v| {
        t.line("pull_com_prev_step").doubles(v.as_flattened());
    });
}

fn histories_text(t: &mut Text, c: &Checkpoint) {
    if let Some(e) = &c.ekin {
        t.line("ekin_n").ints(&[e.num_tensors]);
        for (name, m) in
            [("ekinh", &e.half_step), ("ekinf", &e.full_step), ("ekinh_old", &e.half_step_old)]
        {
            t.line(name).floats(m.as_flattened().as_flattened());
        }
        t.line("ekinscalef_nhc").doubles(&e.scale_full_step);
        t.line("ekinscaleh_nhc").doubles(&e.scale_half_step);
        t.line("vscale_nhc").doubles(&e.velocity_scale);
        t.line("dekindl").floats(&[e.dekin_dlambda]);
        t.line("mvcos").floats(&[e.mvcos]);
        t.line("hasReadEkinState").ints(&[i32::from(e.has_kinetic_energies)]);
    }
    if let Some(e) = &c.energy_history {
        t.line("energy").ints(&[e.num_steps, e.num_sum, e.num_steps_sim, e.num_sum_sim]);
        t.line("ener_sumSqDev").doubles(&e.sum_sq_dev);
        t.line("ener_sum").doubles(&e.sum);
        t.line("ener_sum_sim").doubles(&e.sum_sim);
        if let Some(d) = &e.delta_h {
            t.line("delta_h").doubles(&[d.start_time, d.start_lambda]);
            d.delta_h.iter().for_each(|v| {
                t.line("dh").floats(v);
            });
        }
    }
    if let Some(p) = &c.pull_history {
        t.line("pull").ints(&[p.num_values_in_x_sum, p.num_values_in_f_sum]);
        for c in &p.coordinates {
            t.line("pull_coord").doubles(&[c.value, c.value_ref, c.scalar_force]);
            t.doubles(c.dr.as_flattened()).doubles(&c.dyna_x);
        }
        p.groups.iter().for_each(|g| {
            t.line("pull_group").doubles(g);
        });
    }
    for ed in &c.essential_dynamics {
        t.line("ed_ref").floats(ed.reference.as_flattened());
        t.line("ed_av").floats(ed.average.as_flattened());
    }
    if let Some(s) = &c.swap {
        t.line("swap").ints(&[s.swap_type, s.num_average, s.flux_leak]);
        for i in &s.ion_types {
            t.line("ion").ints(&i.requested).ints(&i.inflow_net).ints(&i.flux_a_to_b);
            i.past.iter().for_each(|p| {
                t.line("past").ints(p);
            });
            t.line("channel_label").ints(&i.channel_label);
            t.line("comp_from").ints(&i.came_from);
        }
        s.channels.iter().for_each(|x| {
            t.line("channel").floats(x.as_flattened());
        });
    }
}

/// Items that a file lacks are zero upstream.
fn free_energy_text(t: &mut Text, f: &FreeEnergyHistory, n: usize) {
    t.line("df").ints(&[i32::from(f.is_equilibrated.unwrap_or_default())]);
    t.floats(&[f.wang_landau_delta.unwrap_or_default()]);
    for (name, v) in
        [("statistics", &f.num_samples_statistics), ("equilibration", &f.num_samples_equilibration)]
    {
        t.line(name).ints(v.as_ref().unwrap_or(&vec![0; n]));
    }
    for (name, v, n) in [
        ("wl_histo", &f.wang_landau_histogram, n),
        ("sum_weights", &f.weights, n),
        ("sum_dg", &f.free_energies, n),
        ("sum_minvar", &f.min_variance, n),
        ("sum_variance", &f.variance, n),
        ("accum_p", &f.accumulated_plus, n * n),
        ("accum_m", &f.accumulated_minus, n * n),
        ("accum_p2", &f.accumulated_plus_squared, n * n),
        ("accum_m2", &f.accumulated_minus_squared, n * n),
        ("Tij", &f.transitions, n * n),
        ("Tij_empirical", &f.empirical_transitions, n * n),
    ] {
        t.line(name).floats(v.as_ref().unwrap_or(&vec![0.0; n]));
    }
}

fn awh_text(t: &mut Text, a: &AwhHistory) {
    t.line("awh").doubles(&[a.potential_offset]);
    for b in &a.biases {
        t.line("bias").ints(&[b.umbrella_grid_point]).ints(&b.update_list);
        t.ints(&[i32::from(b.in_initial), i32::from(b.equilibrate_histogram)]);
        t.doubles(&[b.histogram_size]).doubles(&b.log_scaled_sample_weight);
        t.ints(&[b.num_updates]);
        for p in &b.points {
            t.line("point").doubles(&[
                p.bias,
                p.free_energy,
                p.target,
                p.weight_sum_iteration,
                p.weight_sum_covering,
                p.weight_sum_total,
                p.weight_sum_reference,
            ]);
            t.ints(&[p.last_update_index]);
            t.doubles(&[p.log_pmf_sum, p.visits_iteration, p.visits_total, p.local_weight_sum]);
        }
        t.line("correlation").ints(&b.force_correlation.shape);
        for d in &b.force_correlation.blocks {
            t.line("block").doubles(&[
                d.block_sum_weight,
                d.block_sum_square_weight,
                d.block_sum_weight_x,
                d.block_sum_weight_y,
                d.sum_square_block_weight,
                d.sum_block_square_weight,
                d.sum_block_weight_x,
                d.sum_block_weight_y,
                d.block_length,
            ]);
            t.ints(&[d.previous_block_index]).doubles(&[d.correlation_integral]);
        }
    }
}

fn text(c: &Checkpoint) -> String {
    let mut t = Text::default();
    header_text(&mut t, c);
    state_text(&mut t, &c.state);
    histories_text(&mut t, c);
    if let Some(f) = &c.free_energy_history {
        free_energy_text(&mut t, f, c.header.num_lambda as usize);
    }
    c.awh.iter().for_each(|a| awh_text(&mut t, a));
    for (key, _) in &c.modular_simulator.properties {
        t.line("modular").strings(&[key]);
    }
    t.0
}

fn assert_same(ours: &str, theirs: &str, what: &str) {
    for (a, b) in ours.lines().zip(theirs.lines()) {
        assert!(a == b, "{what}:\nours   {a:.300}\ntheirs {b:.300}");
    }
    assert!(ours == theirs, "{what}: {} and {} bytes", ours.len(), theirs.len());
}

/// Both read `bytes`; then the port and GROMACS write what they read.
fn compare(bytes: &[u8], what: &str) -> Checkpoint {
    let ours = Checkpoint::from_bytes(bytes).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (from, to) = (scratch("from.cpt"), scratch("to.cpt"));
    std::fs::write(&from, bytes).unwrap();
    // SAFETY: the port has read the file; the callers use version 6 or newer, vectors of the
    // lengths that GROMACS expects and sets of flags that it writes.
    let theirs = unsafe { oracle::cpt_read(&from, Some(&to), false) }.unwrap();
    assert_same(&text(&ours), &theirs, what);

    let written = std::fs::read(&to).unwrap();
    let mut expected = ours.clone();
    // The shim cannot hand on the data of the modular simulator, GROMACS writes its own host
    // name, and the expanded ensemble history only for the legacy simulator.
    expected.modular_simulator = KvtObject::default();
    expected.header.modular_simulator = false;
    expected.header.host = Header::from_bytes(&written).unwrap().host;
    if let Some(s) = &mut expected.swap {
        // GROMACS writes the size of the first channel twice (F-67).
        assert_eq!(s.channels[0].len(), s.channels[1].len(), "{what}");
    }
    let expected = expected.to_bytes().unwrap();
    let differs = expected.iter().zip(&written).position(|(a, b)| a != b);
    assert_eq!((differs, expected.len()), (None, written.len()), "{what}: written differently");
    ours
}

#[test]
fn files_of_mdrun_are_read_and_written_identically() {
    let _one = LOCK.lock().unwrap();
    let mut n = 0;
    for entry in std::fs::read_dir(refdata::path("cpt")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "cpt") {
            let bytes = std::fs::read(&path).unwrap();
            let c = compare(&bytes, &path.display().to_string());
            assert!(c.to_bytes().unwrap() == bytes, "{}: written differently", path.display());
            n += 1;
        }
    }
    assert_eq!(n, 11);
}

// ---------------------------------------------------------------- generated files

fn float(g: &mut Gen) -> f32 {
    let special = [0.0, -0.0, f32::MIN_POSITIVE / 8.0, f32::INFINITY, f32::MAX];
    if g.chance(0.05) { g.pick(&special) } else { g.f32(-1e3, 1e3) }
}

fn double(g: &mut Gen) -> f64 {
    if g.chance(0.05) { g.pick(&[0.0, -0.0, f64::NAN, f64::MAX]) } else { g.f64(-1e3, 1e3) }
}

fn small(g: &mut Gen, n: u64) -> usize {
    g.below(n) as usize
}

fn vec<T>(g: &mut Gen, n: usize, f: impl Fn(&mut Gen) -> T) -> Vec<T> {
    (0..n).map(|_| f(g)).collect()
}

fn maybe<T>(g: &mut Gen, f: impl FnOnce(&mut Gen) -> T) -> Option<T> {
    g.chance(0.6).then(|| f(g))
}

fn int(g: &mut Gen) -> i32 {
    g.int(-1000, 1000) as i32
}

fn rvec(g: &mut Gen) -> [f32; 3] {
    [0; 3].map(|_| float(g))
}

fn dvec(g: &mut Gen) -> [f64; 3] {
    [0; 3].map(|_| double(g))
}

fn matrix(g: &mut Gen) -> Matrix3 {
    [0; 3].map(|_| rvec(g))
}

fn string(g: &mut Gen, max: u64) -> String {
    let n = small(g, max);
    vec(g, n, |g| char::from(g.int(33, 126) as u8)).into_iter().filter(|&c| c != '|').collect()
}

fn header(g: &mut Gen) -> Header {
    Header {
        file_version: 23,
        version: string(g, 40),
        build: [0; 3].map(|_| string(g, 6)),
        double_precision: Some(false),
        program: string(g, 1024),
        time_stamp: string(g, 30),
        host: string(g, 255),
        num_atoms: g.below(20) as i32,
        num_temperature_groups: g.below(4) as i32,
        nose_hoover_chain_length: g.below(4) as i32,
        num_barostat_chains: g.below(2) as i32,
        num_lambda: g.int(1, 4) as i32,
        integrator: g.below(13) as i32,
        simulation_part: g.int(1, 9) as i32,
        step: g.pick(&[0, 12, 5_000_000_000, i64::MAX]),
        time: g.f64(-10.0, 1e6),
        num_ranks: g.below(99) as i32,
        dd_cells: [0; 3].map(|_| g.below(9) as i32),
        num_pme_ranks: g.below(9) as i32,
        modular_simulator: false,
    }
}

fn state(g: &mut Gen, h: &Header) -> State {
    let n = h.num_atoms as usize;
    let (nt, nh) = (h.num_temperature_groups as usize, h.nose_hoover_chain_length as usize);
    let np = nh * h.num_barostat_chains as usize;
    State {
        lambda: maybe(g, |g| [0; 7].map(|_| float(g))),
        box_: maybe(g, matrix),
        box_rel: maybe(g, matrix),
        box_velocity: maybe(g, matrix),
        pressure_prev: maybe(g, matrix),
        nose_hoover_xi: maybe(g, |g| vec(g, nt * nh, double)),
        thermostat_integral: maybe(g, |g| vec(g, nt, double)),
        x: maybe(g, |g| vec(g, n, rvec)),
        v: maybe(g, |g| vec(g, n, rvec)),
        disre_init: maybe(g, float),
        disre_rm3tav: maybe(g, |g| vec(g, 5, float)),
        orire_init: maybe(g, float),
        orire_dtav: maybe(g, |g| vec(g, 10, float)),
        shake_virial_prev: maybe(g, matrix),
        nose_hoover_vxi: maybe(g, |g| vec(g, nt * nh, double)),
        veta: maybe(g, float),
        vol0: maybe(g, float),
        barostat_xi: maybe(g, |g| vec(g, np, double)),
        barostat_vxi: maybe(g, |g| vec(g, np, double)),
        force_virial_prev: maybe(g, matrix),
        fep_state: maybe(g, int),
        barostat_integral: maybe(g, double),
        pull_com_prev_step: maybe(g, |g| {
            let n = small(g, 4);
            vec(g, n, dvec)
        }),
    }
}

fn ekin(g: &mut Gen) -> EkinState {
    let n = small(g, 4);
    EkinState {
        num_tensors: n as i32,
        half_step: vec(g, n, matrix),
        full_step: vec(g, n, matrix),
        scale_full_step: vec(g, n, double),
        scale_half_step: vec(g, n, double),
        velocity_scale: vec(g, n, double),
        dekin_dlambda: float(g),
        mvcos: float(g),
        has_kinetic_energies: true,
        ..EkinState::default()
    }
}

/// Sums without values are not in the files.
fn energy_history(g: &mut Gen) -> EnergyHistory {
    let n = small(g, 6);
    let (sum, sim) = g.pick(&[(true, true), (true, false), (false, true)]);
    let doubles = |g: &mut Gen, wanted: bool| vec(g, if wanted { n } else { 0 }, double);
    let mut e = EnergyHistory {
        num_steps: g.int(0, 1 << 40),
        num_sum: if sum { g.int(1, 1 << 40) } else { 0 },
        sum_sq_dev: doubles(g, sum),
        sum: doubles(g, sum),
        num_steps_sim: g.int(0, 1 << 40),
        num_sum_sim: if sim { g.int(1, 1 << 40) } else { 0 },
        sum_sim: doubles(g, sim),
        delta_h: maybe(g, |g| {
            let n = small(g, 4);
            let delta_h = vec(g, n, |g| {
                let n = small(g, 5);
                vec(g, n, float)
            });
            DeltaHHistory { delta_h, start_time: double(g), start_lambda: double(g) }
        }),
    };
    if sum && !sim {
        // Reading takes files without this sum for old ones.
        e.sum_sim.clone_from(&e.sum);
    }
    e
}

fn pull_history(g: &mut Gen) -> PullHistory {
    let (num_coords, num_groups) = (small(g, 4), small(g, 4));
    let (num_x, num_f) = g.pick(&[(1, 0), (0, 3), (7, 8)]);
    PullHistory {
        num_values_in_x_sum: num_x,
        num_values_in_f_sum: num_f,
        coordinates: vec(g, num_coords, |g| PullCoordinateHistory {
            value_ref: double(g),
            value: double(g),
            dr: [0; 3].map(|_| dvec(g)),
            scalar_force: double(g),
            dyna_x: dvec(g),
        }),
        groups: vec(g, num_groups, dvec),
    }
}

fn free_energy_history(g: &mut Gen, n: usize) -> FreeEnergyHistory {
    let kind = g.below(3);
    let mut floats = |wanted: bool, n: usize| wanted.then(|| vec(g, n, float));
    let (wl, bennett) = (kind == 1, kind == 2);
    let mut f = FreeEnergyHistory {
        wang_landau_histogram: floats(wl, n),
        weights: floats(true, n),
        free_energies: floats(true, n),
        min_variance: floats(bennett, n),
        variance: floats(bennett, n),
        accumulated_plus: floats(bennett, n * n),
        accumulated_minus: floats(bennett, n * n),
        accumulated_plus_squared: floats(bennett, n * n),
        accumulated_minus_squared: floats(bennett, n * n),
        transitions: floats(true, n * n),
        empirical_transitions: floats(true, n * n),
        ..FreeEnergyHistory::default()
    };
    f.is_equilibrated = Some(g.chance(0.5));
    f.wang_landau_delta = wl.then(|| float(g));
    f.num_samples_statistics = Some(vec(g, n, int));
    f.num_samples_equilibration = Some(vec(g, n, int));
    f
}

fn awh(g: &mut Gen) -> AwhHistory {
    let n = g.int(1, 3) as usize;
    let biases = vec(g, n, |g| {
        let shape = [0; 3].map(|_| g.below(4) as i32);
        let blocks = shape.iter().product::<i32>() as usize;
        let num_points = small(g, 5);
        AwhBias {
            in_initial: g.chance(0.5),
            equilibrate_histogram: g.chance(0.5),
            histogram_size: double(g),
            points: vec(g, num_points, |g| AwhPoint {
                target: double(g),
                free_energy: double(g),
                bias: double(g),
                weight_sum_iteration: double(g),
                weight_sum_covering: double(g),
                weight_sum_total: double(g),
                weight_sum_reference: double(g),
                last_update_index: g.int(-5, 1 << 40),
                log_pmf_sum: double(g),
                visits_iteration: double(g),
                visits_total: double(g),
                local_weight_sum: double(g),
            }),
            umbrella_grid_point: int(g),
            update_list: [int(g), int(g)],
            log_scaled_sample_weight: [double(g), double(g)],
            num_updates: g.int(0, 1 << 40),
            force_correlation: CorrelationGrid {
                shape,
                blocks: vec(g, blocks, |g| CorrelationBlock {
                    block_sum_weight: double(g),
                    block_sum_square_weight: double(g),
                    block_sum_weight_x: double(g),
                    block_sum_weight_y: double(g),
                    sum_square_block_weight: double(g),
                    sum_block_square_weight: double(g),
                    sum_block_weight_x: double(g),
                    sum_block_weight_y: double(g),
                    block_length: double(g),
                    previous_block_index: int(g),
                    correlation_integral: double(g),
                }),
            },
        }
    });
    AwhHistory { biases, potential_offset: double(g) }
}

fn swap(g: &mut Gen, num_atoms: usize) -> SwapHistory {
    let (num_average, num_types, channel) = (small(g, 4), small(g, 4), small(g, 5));
    SwapHistory {
        swap_type: g.int(1, 3) as i32,
        num_average: num_average as i32,
        ion_types: vec(g, num_types, |g| {
            let n = small(g, num_atoms as u64 + 1);
            // Files hold only the first (F-68).
            let mut first = |max| vec(g, n, |g| g.below(max) as i32);
            let (mut channel_label, mut came_from) = (first(3), first(3));
            channel_label.iter_mut().skip(1).for_each(|v| *v = 0);
            came_from.iter_mut().skip(1).for_each(|v| *v = 0);
            SwapIonType {
                requested: [int(g), int(g)],
                inflow_net: [int(g), int(g)],
                past: [vec(g, num_average, int), vec(g, num_average, int)],
                flux_a_to_b: [int(g), int(g)],
                channel_label,
                came_from,
            }
        }),
        flux_leak: int(g),
        channels: [vec(g, channel, rvec), vec(g, channel, rvec)],
    }
}

fn tree(g: &mut Gen, depth: u32) -> KvtObject {
    fn value(g: &mut Gen, depth: u32) -> KvtValue {
        match g.below(if depth == 0 { 8 } else { 10 }) {
            0 => KvtValue::String(string(g, 9)),
            1 => KvtValue::Bool(g.chance(0.5)),
            2 => KvtValue::Char(g.int(-128, 127) as i8),
            3 => KvtValue::UChar(g.below(256) as u8),
            4 => KvtValue::Int(int(g)),
            5 => KvtValue::Int64(g.int(i64::MIN / 2, i64::MAX / 2)),
            6 => KvtValue::Float(float(g)),
            7 => KvtValue::Double(double(g)),
            8 => KvtValue::Object(tree(g, depth - 1)),
            _ => {
                let n = small(g, 4);
                KvtValue::Array(vec(g, n, |g| value(g, depth - 1)))
            }
        }
    }
    let n = small(g, 5);
    let properties = (0..n).map(|i| (format!("{}{i}", string(g, 5)), value(g, depth))).collect();
    KvtObject { properties }
}

fn checkpoint(g: &mut Gen) -> Checkpoint {
    let header = header(g);
    let state = state(g, &header);
    let (num_ed, num_files) = (small(g, 3), small(g, 4));
    let swap = state.x.is_some() && g.chance(0.5);
    Checkpoint {
        ekin: maybe(g, ekin),
        energy_history: maybe(g, energy_history),
        pull_history: maybe(g, pull_history),
        free_energy_history: maybe(g, |g| free_energy_history(g, header.num_lambda as usize)),
        essential_dynamics: vec(g, num_ed, |g| {
            let n = small(g, 4);
            EssentialDynamicsHistory { reference: vec(g, n, rvec), average: vec(g, n + 1, rvec) }
        }),
        awh: maybe(g, awh),
        swap: swap.then(|| self::swap(g, header.num_atoms as usize)),
        output_files: vec(g, num_files, |g| OutputFile {
            name: string(g, 1024),
            offset: g.pick(&[-1, 0, 77, 0x8000_0000, 0xffff_ffff, 5_000_000_000, 1 << 50]),
            checksum_size: int(g),
            checksum: [0; 16].map(|_| g.below(256) as u8),
        }),
        md_modules: tree(g, 3),
        modular_simulator: KvtObject::default(),
        header,
        state,
    }
}

#[test]
fn generated_files_are_read_and_written_identically() {
    let _one = LOCK.lock().unwrap();
    let mut g = Gen::new(0x6370_7401);
    for case in 0..400 {
        let mut c = checkpoint(&mut g);
        if case % 8 == 0 {
            c.modular_simulator = tree(&mut g, 2);
            c.header.modular_simulator = !c.modular_simulator.properties.is_empty();
            c.free_energy_history = None;
        }
        let bytes = c.to_bytes().unwrap();
        // NaN is not equal to itself; the text and the bytes tell the same.
        let read = compare(&bytes, &format!("case {case}"));
        assert_same(&text(&read), &text(&c), "written and read");
        assert!(read.to_bytes().unwrap() == bytes, "case {case}");
    }
}

/// GROMACS writes the number of atoms of the first channel for both, so that its file cannot
/// be read if they differ (F-67); that of the port can.
#[test]
fn swap_channels_of_different_size_are_read() {
    let _one = LOCK.lock().unwrap();
    let mut g = Gen::new(0x6370_7403);
    let mut swap = swap(&mut g, 0);
    swap.channels = [vec(&mut g, 2, rvec), vec(&mut g, 5, rvec)];
    let c = Checkpoint { swap: Some(swap), ..Checkpoint::default() };
    let (from, to) = (scratch("from.cpt"), scratch("to.cpt"));
    std::fs::write(&from, c.to_bytes().unwrap()).unwrap();
    // SAFETY: a valid file with nothing but the swap history.
    let theirs = unsafe { oracle::cpt_read(&from, Some(&to), false) }.unwrap();
    assert_same(&text(&Checkpoint::read(&from).unwrap()), &theirs, "channels");
    let written = std::fs::read(&to).unwrap();
    assert_eq!(
        written.len(),
        c.to_bytes().unwrap().len()
            + Header::from_bytes(&written).unwrap().host.len().next_multiple_of(4)
    );
    assert!(Checkpoint::from_bytes(&written).is_err());
}

/// The header as version `v` had it. `flags`: state, kinetic energy, energy history, free
/// energy, essential dynamics, swapping, AWH, pulling, modular simulator.
fn old_header(v: i32, h: &Header, flags: [i32; 9]) -> XdrWriter {
    let mut w = XdrWriter::new();
    w.write_i32(171_817);
    for s in [&h.version, &h.build[0], &h.build[1], &h.build[2], &h.program, &h.time_stamp] {
        w.write_string(s.as_bytes()).unwrap();
    }
    w.write_i32(v);
    let mut since = |version: i32, value: i32| {
        if v >= version {
            w.write_i32(value);
        }
    };
    since(13, 0);
    if v >= 12 {
        w.write_string(h.host.as_bytes()).unwrap();
    }
    let mut since = |version: i32, value: i32| {
        if v >= version {
            w.write_i32(value);
        }
    };
    since(0, h.num_atoms);
    since(0, h.num_temperature_groups);
    since(10, h.nose_hoover_chain_length);
    since(11, h.num_barostat_chains);
    since(14, h.num_lambda);
    since(0, h.integrator);
    since(3, h.simulation_part);
    if v >= 5 {
        w.write_i64(h.step);
    } else {
        w.write_i32(h.step as i32);
    }
    w.write_f64(h.time);
    for n in [h.num_ranks, h.dd_cells[0], h.dd_cells[1], h.dd_cells[2], h.num_pme_ranks] {
        w.write_i32(n);
    }
    for (flag, version) in flags.into_iter().zip([0, 4, 4, 14, 15, 16, 17, 18, 22]) {
        if v >= version {
            w.write_i32(flag);
        }
    }
    w
}

/// The items after the header are those of today, apart from the checksums and the trees
/// at the end.
#[test]
fn old_versions_are_read_identically() {
    let _one = LOCK.lock().unwrap();
    let mut g = Gen::new(0x6370_7402);
    for case in 0..220 {
        let v = 1 + case % 22;
        let mut c = checkpoint(&mut g);
        let h = &mut c.header;
        h.step = g.pick(&[0, 7, 1 << 30]);
        // What the versions did not have.
        if v < 14 {
            h.num_lambda = 0;
            c.free_energy_history = None;
        }
        if v < 11 {
            h.num_barostat_chains = 0;
            c.state.barostat_xi = c.state.barostat_xi.map(|_| Vec::new());
            c.state.barostat_vxi = c.state.barostat_vxi.map(|_| Vec::new());
        }
        if v < 10 {
            let n = h.num_temperature_groups as usize;
            h.nose_hoover_chain_length = 1;
            c.state.nose_hoover_xi = c.state.nose_hoover_xi.map(|_| vec(&mut g, n, double));
            c.state.nose_hoover_vxi = c.state.nose_hoover_vxi.map(|_| vec(&mut g, n, double));
        }
        if v < 15 {
            c.essential_dynamics.clear();
        }
        if v < 16 {
            c.swap = None;
        }
        if v < 18 {
            c.pull_history = None;
        }
        if v < 4 {
            c.ekin = None;
            c.energy_history = None;
            // The bits from 17 on had another meaning.
            c.state = State {
                shake_virial_prev: None,
                nose_hoover_vxi: None,
                veta: None,
                vol0: None,
                barostat_xi: None,
                barostat_vxi: None,
                force_virial_prev: None,
                fep_state: None,
                barostat_integral: None,
                pull_com_prev_step: None,
                ..c.state
            };
        }
        if v < 17 {
            c.awh = None;
        }
        // A number of its own marks what versions before 23 lack.
        let marker = f64::from_bits(0x4142_4344_4546_4748);
        for p in c.awh.iter_mut().flat_map(|a| &mut a.biases).flat_map(|b| &mut b.points) {
            p.local_weight_sum = marker;
        }
        c.md_modules = KvtObject::default();
        let files = std::mem::take(&mut c.output_files);

        let now = c.to_bytes().unwrap();
        // The header of today, to find the flags and what follows them.
        let len = old_header(23, &c.header, [0; 9]).len();
        let flags: Vec<i32> =
            now[len - 36..len].as_chunks().0.iter().map(|&b| i32::from_be_bytes(b)).collect();
        let flags = flags.try_into().unwrap();
        assert!(old_header(23, &c.header, flags).as_bytes() == &now[..len], "header of today");

        let mut bytes = old_header(v, &c.header, flags).into_bytes();
        // Without the number of files, two empty trees and the magic number.
        let mut rest = now[len..now.len() - 16].to_vec();
        while let Some(at) = rest.windows(8).position(|w| w == marker.to_be_bytes()) {
            rest.drain(at..at + 8);
        }
        bytes.extend(rest);
        let mut w = XdrWriter::new();
        w.write_i32(files.len() as i32);
        for f in &files {
            w.write_string(f.name.as_bytes()).unwrap();
            w.write_i32((f.offset >> 32) as i32);
            w.write_i32(f.offset as i32);
            if v >= 8 {
                w.write_i32(f.checksum_size);
                f.checksum.iter().for_each(|&b| w.write_i32(i32::from(b)));
            }
        }
        (0..[21, 22].iter().filter(|&&since| v >= since).count()).for_each(|_| w.write_i32(0));
        if v >= 2 {
            w.write_i32(171_819);
        }
        bytes.extend_from_slice(w.as_bytes());

        let what = format!("case {case}, version {v}");
        if v >= 6 {
            compare(&bytes, &what);
        }
        let ours = Checkpoint::from_bytes(&bytes).unwrap_or_else(|e| panic!("{what}: {e}"));
        let path = scratch("old.cpt");
        std::fs::write(&path, &bytes).unwrap();
        // SAFETY: the port has read the file.
        let theirs = unsafe { oracle::cpt_read(&path, None, true) }.unwrap();
        let mut t = Text::default();
        header_text(&mut t, &ours);
        assert_same(&t.0, &theirs, &what);
        assert_eq!(ours.header.file_version, v);
        let mut t = [Text::default(), Text::default()];
        state_text(&mut t[0], &ours.state);
        state_text(&mut t[1], &c.state);
        assert_same(&t[0].0, &t[1].0, &what);
    }
}

/// Kinetic energies and running averages with any of their items.
#[test]
fn partial_histories_are_read_identically() {
    let _one = LOCK.lock().unwrap();
    let mut g = Gen::new(0x6370_7405);
    let mut old_kinetic_energies = 0;
    for case in 0..300 {
        let ekin = g.below(1 << 9) as i32 | 1;
        // Differences need their number.
        let mut energy = g.below(1 << 12) as i32;
        if energy & 1 << 8 == 0 {
            energy &= 0xff;
        }
        let h = Header { num_lambda: 1, ..header(&mut g) };
        let mut w = old_header(23, &h, [0, ekin, energy, 0, 0, 0, 0, 0, 0]);
        let vector = |w: &mut XdrWriter, g: &mut Gen, n: usize| {
            let double = g.chance(0.5);
            w.write_i32(n as i32);
            w.write_i32(if double { 2 } else { 1 });
            for _ in 0..n {
                if double { w.write_f64(self::double(g)) } else { w.write_f32(float(g)) }
            }
        };
        let one_int = |w: &mut XdrWriter, v: i32| [1, 0, v].iter().for_each(|&v| w.write_i32(v));
        let n = small(&mut g, 3);
        for bit in (0..9).filter(|bit| ekin & 1 << bit != 0) {
            match bit {
                0 => one_int(&mut w, n as i32),
                1 | 4 | 5 => {
                    w.write_i32(n as i32);
                    vector(&mut w, &mut g, 9 * n);
                }
                2 | 3 => vector(&mut w, &mut g, 1),
                _ => vector(&mut w, &mut g, n),
            }
        }
        for bit in (0..12).filter(|bit| energy & 1 << bit != 0) {
            match bit {
                0 => one_int(&mut w, n as i32),
                1 | 2 | 4 => vector(&mut w, &mut g, n),
                8 => w.write_i32(2),
                9 => (0..2).for_each(|_| vector(&mut w, &mut g, n)),
                10 | 11 => vector(&mut w, &mut g, 1),
                _ => w.write_i64(g.int(0, 1 << 40)),
            }
        }
        // No output files, two empty trees, the magic number.
        [0, 0, 0, 171_819].into_iter().for_each(|v| w.write_i32(v));
        let what = format!("case {case}: {ekin:#x} and {energy:#x}");
        let ours = Checkpoint::from_bytes(w.as_bytes()).unwrap_or_else(|e| panic!("{what}: {e}"));
        old_kinetic_energies += ours.ekin.as_ref().map_or(0, |e| e.half_step_old.len());
        let path = scratch("partial.cpt");
        std::fs::write(&path, w.as_bytes()).unwrap();
        // SAFETY: the port has read the file; every vector has the length its history tells.
        let theirs = unsafe { oracle::cpt_read(&path, None, false) }.unwrap();
        assert_same(&text(&ours), &theirs, &what);
    }
    assert!(old_kinetic_energies > 100);
}
