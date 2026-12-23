// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package, and was written for
// gromacs-rs by the Gaussian R&D Team after:
// Ported from: src/gromacs/mdlib/lincs_gpu_internal_sycl.cpp @ ee69e670
// Copyright 1991- The GROMACS Authors
//
// GROMACS is free software; you can redistribute it and/or modify it under the terms of the
// GNU Lesser General Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version. It comes without any
// warranty; see the licence for details.

// LINCS: one invocation for each constraint, or for none at the end of a workgroup. Coupled
// constraints are always in the same workgroup.

// The atoms, one over the root of the sum of their inverse masses, the length.
struct Constraint { i: u32, j: u32, s: f32, length: f32 }
struct Coupled { place: u32, factor: f32 }

@group(0) @binding(1) var<storage, read> constraints: array<Constraint>;
// First and end of the coupled constraints of each.
@group(0) @binding(2) var<storage, read> ranges: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> coupled: array<Coupled>;
@group(0) @binding(4) var<storage, read_write> matrix: array<f32>;
@group(0) @binding(5) var<storage, read> inverse_mass: array<f32>;
@group(0) @binding(6) var<storage, read> x: array<f32>;
@group(0) @binding(7) var<storage, read_write> xprime: array<FLOAT>;
@group(0) @binding(8) var<storage, read_write> velocity: array<FLOAT>;
// Six for each workgroup.
@group(0) @binding(9) var<storage, read_write> virial: array<f32>;

const NONE: u32 = 0xffffffffu;

var<workgroup> directions: array<vec3<f32>, GROUP>;
var<workgroup> rhs: array<array<f32, GROUP>, 2>;
var<workgroup> partial: array<array<f32, 6>, GROUP>;

//FUNCTIONS

fn at(i: u32) -> vec3<f32> { return vec3(x[3u * i], x[3u * i + 1u], x[3u * i + 2u]); }
fn new_at(i: u32) -> vec3<f32> {
    return vec3(load_xprime(3u * i), load_xprime(3u * i + 1u), load_xprime(3u * i + 2u));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) at_group: vec3<u32>, @builtin(local_invocation_index) place: u32) {
    let group = at_group.x + at_group.y * p.width;
    let index = group * GROUP + place;
    // The last row can have more groups than there are.
    let exists = index < p.count;
    var c = constraints[select(0u, index, exists)];
    let there = exists && c.i != NONE;
    var range = vec2(0u);
    if (exists) { range = ranges[index]; }
    var mass_i = 0.0;
    var mass_j = 0.0;
    var r = vec3(0.0);
    if (there) {
        mass_i = inverse_mass[c.i];
        mass_j = inverse_mass[c.j];
        let d = between(at(c.i), at(c.j));
        r = inverseSqrt(dot(d, d)) * d;
    }
    directions[place] = r;
    workgroupBarrier();
    for (var n = range.x; n < range.y; n++) {
        matrix[n] = coupled[n].factor * dot(r, directions[coupled[n].place]);
    }

    // The projection, and then the corrections for the rotation.
    var multiplier = 0.0;
    for (var round_ = 0u; round_ <= p.iterations; round_++) {
        var sol = 0.0;
        if (there) {
            let d = between(new_at(c.i), new_at(c.j));
            if (round_ == 0u) {
                sol = c.s * (dot(r, d) - c.length);
            } else {
                let left = 2.0 * c.length * c.length - dot(d, d);
                var now = 0.0;
                if (left > 0.0) { now = left * inverseSqrt(left); }
                sol = c.s * (c.length - now);
            }
        }
        // Those of others are read above, so that nobody may write before.
        storageBarrier();
        workgroupBarrier();
        rhs[0][place] = sol;
        for (var k = 0u; k < p.order; k++) {
            workgroupBarrier();
            var more = 0.0;
            for (var n = range.x; n < range.y; n++) {
                more += matrix[n] * rhs[k % 2u][coupled[n].place];
            }
            rhs[(k + 1u) % 2u][place] = more;
            sol += more;
        }
        let change = c.s * sol;
        multiplier += change;
        if (there) {
            for (var k = 0u; k < 3u; k++) {
                add_to_xprime(3u * c.i + k, -(r[k] * change) * mass_i);
                add_to_xprime(3u * c.j + k, r[k] * change * mass_j);
            }
        }
        storageBarrier();
        workgroupBarrier();
    }

    if (there) {
        let change = r * p.inverse_dt * multiplier;
        for (var k = 0u; k < 3u; k++) {
            add_to_velocity(3u * c.i + k, -change[k] * mass_i);
            add_to_velocity(3u * c.j + k, change[k] * mass_j);
        }
    }
    if (VIRIAL) {
        let size = select(0.0, c.length * multiplier, there);
        partial[place] = array(
            size * r.x * r.x,
            size * r.x * r.y,
            size * r.x * r.z,
            size * r.y * r.y,
            size * r.y * r.z,
            size * r.z * r.z,
        );
        workgroupBarrier();
        if (place < 6u && exists) {
            var sum = 0.0;
            for (var i = 0u; i < GROUP; i++) { sum += partial[i][place]; }
            virial[6u * group + place] = sum;
        }
    }
}
