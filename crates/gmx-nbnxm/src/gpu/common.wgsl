// SPDX-License-Identifier: LGPL-2.1-or-later
// What the kernels for lists of pairs have in common. The structures are those of
// `super_list.rs`, and the parameters are written by `gpu.rs`.

struct Parameters {
    // The square of the cut-offs, and of the smallest distance.
    rcoulomb2: f32,
    rvdw2: f32,
    min2: f32,
    epsfac: f32,
    // Reaction field.
    k_rf: f32,
    c_rf: f32,
    // Ewald.
    beta: f32,
    ewald_shift: f32,
    // Lennard-Jones: shift of the potential, force switch, potential switch, grid.
    dispersion: vec4<f32>,
    repulsion: vec4<f32>,
    potential_switch: vec4<f32>,
    rvdw_switch: f32,
    lj_beta2: f32,
    lj_beta6_6: f32,
    lj_ewald_shift: f32,
    num_types: u32,
    num_bins: u32,
    // Workgroups in a row.
    width: u32,
    prune2: f32,
}

struct Bin { bin: u32, shift: u32, start: u32, end: u32 }
struct Group {
    clusters: array<u32, 4>,
    pairs: u32,
    exclusions: u32,
    pairs_again: u32,
    exclusions_of_upper: u32,
}

const CLUSTER: u32 = 8u;
const CENTRAL: u32 = 22u;

@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> xq: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> shifts: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bins: array<Bin>;
@group(0) @binding(4) var<storage, read> groups: array<Group>;
