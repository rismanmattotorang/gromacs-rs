// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package, and was written for
// gromacs-rs by the Gaussian R&D Team after:
// Ported from: src/gromacs/mdlib/settle_gpu_internal_sycl.cpp @ ee69e670
// Copyright 1991- The GROMACS Authors
//
// GROMACS is free software; you can redistribute it and/or modify it under the terms of the
// GNU Lesser General Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version. It comes without any
// warranty; see the licence for details.

// Rigid water: one invocation for each molecule.

// Oxygen, hydrogen, hydrogen.
@group(0) @binding(1) var<storage, read> waters: array<array<u32, 3>>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> xprime: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
// Six for each workgroup.
@group(0) @binding(5) var<storage, read_write> virial: array<f32>;

var<workgroup> partial: array<array<f32, 6>, GROUP>;

fn at(i: u32) -> vec3<f32> { return vec3(x[3u * i], x[3u * i + 1u], x[3u * i + 2u]); }
fn new_at(i: u32) -> vec3<f32> {
    return vec3(xprime[3u * i], xprime[3u * i + 1u], xprime[3u * i + 2u]);
}

fn move_by(i: u32, old: vec3<f32>, d: vec3<f32>) {
    for (var k = 0u; k < 3u; k++) {
        xprime[3u * i + k] = old[k] + d[k];
        v[3u * i + k] = d[k] * p.inverse_dt + v[3u * i + k];
    }
}

fn settle(water: array<u32, 3>) -> array<f32, 6> {
    let almost_zero = 1e-12;
    let x_o = at(water[0]);
    let new_o = new_at(water[0]);
    let new_h2 = new_at(water[1]);
    let new_h3 = new_at(water[2]);

    let dist21 = between(at(water[1]), x_o);
    let dist31 = between(at(water[2]), x_o);
    let doh2 = between(new_h2, new_o);
    let doh3 = between(new_h3, new_o);

    let a1 = (doh2 + doh3) * (-p.weight_h);
    let b1 = doh2 + a1;
    let c1 = doh3 + a1;

    // The axes of the plane of the old molecule and the new centre of mass.
    let z_axis = cross(dist21, dist31);
    let x_axis = cross(a1, z_axis);
    let y_axis = cross(z_axis, x_axis);
    let ex = x_axis * inverseSqrt(dot(x_axis, x_axis));
    let ey = y_axis * inverseSqrt(dot(y_axis, y_axis));
    let ez = z_axis * inverseSqrt(dot(z_axis, z_axis));

    let b0d = vec2(dot(ex, dist21), dot(ey, dist21));
    let c0d = vec2(dot(ex, dist31), dot(ey, dist31));
    let a1d_z = dot(ez, a1);
    let b1d = vec3(dot(ex, b1), dot(ey, b1), dot(ez, b1));
    let c1d = vec3(dot(ex, c1), dot(ey, c1), dot(ez, c1));

    let sinphi = a1d_z * inverseSqrt(p.ra * p.ra);
    var tmp2 = max(1.0 - sinphi * sinphi, almost_zero);
    let tmp = inverseSqrt(tmp2);
    let cosphi = tmp2 * tmp;
    let sinpsi = (b1d.z - c1d.z) * p.inverse_2rc * tmp;
    tmp2 = 1.0 - sinpsi * sinpsi;
    let cospsi = tmp2 * inverseSqrt(tmp2);

    let a2d_y = p.ra * cosphi;
    let b2d_x = -p.rc * cospsi;
    let t1 = -p.rb * cosphi;
    let t2 = p.rc * sinpsi * sinphi;
    let b2d_y = t1 - t2;
    let c2d_y = t1 + t2;

    let alpha = b2d_x * (b0d.x - c0d.x) + b0d.y * b2d_y + c0d.y * c2d_y;
    let beta = b2d_x * (c0d.y - b0d.y) + b0d.x * b2d_y + c0d.x * c2d_y;
    let gamma = b0d.x * b1d.y - b1d.x * b0d.y + c0d.x * c1d.y - c1d.x * c0d.y;
    let al2be2 = alpha * alpha + beta * beta;
    tmp2 = al2be2 - gamma * gamma;
    let sinthe = (alpha * gamma - beta * tmp2 * inverseSqrt(tmp2)) * inverseSqrt(al2be2 * al2be2);
    tmp2 = 1.0 - sinthe * sinthe;
    let costhe = tmp2 * inverseSqrt(tmp2);

    let a3d = vec3(-a2d_y * sinthe, a2d_y * costhe, a1d_z);
    let b3d = vec3(b2d_x * costhe - b2d_y * sinthe, b2d_x * sinthe + b2d_y * costhe, b1d.z);
    let c3d = vec3(-b2d_x * costhe - c2d_y * sinthe, -b2d_x * sinthe + c2d_y * costhe, c1d.z);

    let axes = mat3x3(ex, ey, ez);
    let d_o = axes * a3d - a1;
    let d_h2 = axes * b3d - b1;
    let d_h3 = axes * c3d - c1;
    move_by(water[0], new_o, d_o);
    move_by(water[1], new_h2, d_h2);
    move_by(water[2], new_h3, d_h3);

    let mdb = p.mass_h * d_h2;
    let mdc = p.mass_h * d_h3;
    let mdo = p.mass_o * d_o + mdb + mdc;
    return array(
        -(x_o.x * mdo.x + dist21.x * mdb.x + dist31.x * mdc.x),
        -(x_o.x * mdo.y + dist21.x * mdb.y + dist31.x * mdc.y),
        -(x_o.x * mdo.z + dist21.x * mdb.z + dist31.x * mdc.z),
        -(x_o.y * mdo.y + dist21.y * mdb.y + dist31.y * mdc.y),
        -(x_o.y * mdo.z + dist21.y * mdb.z + dist31.y * mdc.z),
        -(x_o.z * mdo.z + dist21.z * mdb.z + dist31.z * mdc.z),
    );
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) at: vec3<u32>, @builtin(local_invocation_index) place: u32) {
    let group = at.x + at.y * p.width;
    let index = group * GROUP + place;
    var of_water = array<f32, 6>();
    if (index < p.count) { of_water = settle(waters[index]); }
    if (VIRIAL) {
        partial[place] = of_water;
        workgroupBarrier();
        if (place < 6u && group * GROUP < p.count) {
            var sum = 0.0;
            for (var i = 0u; i < GROUP; i++) { sum += partial[i][place]; }
            virial[6u * group + place] = sum;
        }
    }
}
