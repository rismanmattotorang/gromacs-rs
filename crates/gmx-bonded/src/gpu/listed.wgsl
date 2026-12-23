// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package, and was written for
// gromacs-rs by the Gaussian R&D Team after:
// Ported from: src/gromacs/listed_forces/listed_forces_gpu_internal_shared.h @ ee69e670
// Ported from: src/gromacs/listed_forces/listed_forces_gpu_internal_sycl.cpp @ ee69e670
// Ported from: src/gromacs/pbcutil/include/gromacs/pbcutil/pbc_aiuc.h @ ee69e670
// Copyright 1991- The GROMACS Authors
//
// GROMACS is free software; you can redistribute it and/or modify it under the terms of the
// GNU Lesser General Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version. It comes without any
// warranty; see the licence for details.

// Bonds, angles, dihedrals and 1-4 pairs; one interaction per invocation. `gpu.rs` writes the
// parameters, the type `FLOAT` and the function `add_to_forces`.

struct Parameters {
    // One over the diagonal of the box, zero where it does not repeat.
    inverse_box: vec3<f32>,
    // Of the Coulomb interaction of pairs.
    scale: f32,
    // Box vectors, zero where they do not repeat.
    a: vec3<f32>,
    // Number of interactions.
    count: u32,
    b: vec3<f32>,
    // Workgroups in a row.
    width: u32,
    c: vec3<f32>,
    // Of the first interaction in `list`.
    first: u32,
    // The first row of `sums`.
    row: u32,
}

@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> xq: array<vec4<f32>>;
// For each interaction its parameters and atoms.
@group(0) @binding(2) var<storage, read> list: array<u32>;
@group(0) @binding(3) var<storage, read> parameters: array<array<f32, 6>>;
@group(0) @binding(4) var<storage, read_write> forces: array<FLOAT>;
// For each workgroup the sum of the forces on each image, and that of the energies.
@group(0) @binding(5) var<storage, read_write> sums: array<vec4<f32>>;

const GROUP: u32 = 64u;
const IMAGES: u32 = 45u;
const CENTRAL: u32 = 22u;
const PI: f32 = 3.14159265358979;
const DEGREE: f32 = 0.0174532925199433;
const EPSILON: f32 = 1.1920929e-7;

// What an interaction is: 0 bond, 1 angle, 2 GROMOS-96 angle, 3 Urey-Bradley, 4 proper dihedral,
// 5 Ryckaert-Bellemans dihedral, 6 improper dihedral, 7 pair.
override KIND: u32;
// Whether energies and forces on images are wanted.
override SUMS: bool;

//ADD

// Of each invocation: energies, and up to four forces with the image they act on.
var<workgroup> energy: array<vec2<f32>, 64>;
var<workgroup> on_image: array<vec4<f32>, 256>;
var<workgroup> image: array<u32, 256>;

struct Distance {
    d: vec3<f32>,
    image: u32,
}

fn between(i: u32, j: u32) -> Distance {
    var d = xq[i].xyz - xq[j].xyz;
    let z = round(d.z * p.inverse_box.z);
    d -= z * p.c;
    let y = round(d.y * p.inverse_box.y);
    d -= y * p.b;
    let x = round(d.x * p.inverse_box.x);
    d -= x * p.a;
    return Distance(d, u32(5 * (3 * (1 - i32(z)) + 1 - i32(y)) + 2 - i32(x)));
}

fn add_force(i: u32, f: vec3<f32>) {
    add_to_forces(3u * i, f.x);
    add_to_forces(3u * i + 1u, f.y);
    add_to_forces(3u * i + 2u, f.z);
}

fn keep(slot: u32, on: u32, f: vec3<f32>) {
    if (SUMS) {
        on_image[slot] = vec4(f, 0.0);
        image[slot] = on;
    }
}

// The angle of a vector with the x-axis, for y >= 0. WGSL promises little about its own.
fn angle_of(y: f32, x: f32) -> f32 {
    let ax = abs(x);
    let large = max(y, ax);
    if (large == 0.0) { return 0.0; }
    let small = min(y, ax);
    var t = small / large;
    var r = 0.0;
    if (t > 0.41421356) {
        t = (small - large) / (small + large);
        r = 0.25 * PI;
    }
    let z = t * t;
    r += (((8.05374449538e-2 * z - 1.38776856032e-1) * z + 1.99777106478e-1) * z
        - 3.33329491539e-1) * z * t + t;
    if (y > ax) { r = 0.5 * PI - r; }
    if (x < 0.0) { r = PI - r; }
    return r;
}

fn angle_between(a: vec3<f32>, b: vec3<f32>) -> f32 {
    return angle_of(length(cross(a, b)), dot(a, b));
}

// Sine and cosine, for the same reason.
fn sine_cosine(v: f32) -> vec2<f32> {
    let n = round(v * (2.0 / PI));
    // Half of pi in parts, the first of which have few digits.
    let r = ((v - n * 1.5703125) - n * 4.837512969970703e-4) - n * 7.549789948768648e-8;
    let z = r * r;
    let s = ((-1.9515295891e-4 * z + 8.3321608736e-3) * z - 1.6666654611e-1) * z * r + r;
    let c = ((2.443315711809948e-5 * z - 1.388731625493765e-3) * z + 4.166664568298827e-2) * z * z
        - 0.5 * z + 1.0;
    switch (i32(n) & 3) {
        case 0: { return vec2(s, c); }
        case 1: { return vec2(c, -s); }
        case 2: { return vec2(-s, -c); }
        default: { return vec2(-c, s); }
    }
}

fn cosine_between(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let ipa = dot(a, a);
    let ipb = dot(b, b);
    let ipab = ipa * ipb;
    if (ipab <= 0.0) { return 1.0; }
    return clamp(dot(a, b) * inverseSqrt(ipab), -1.0, 1.0);
}

fn bond(me: u32, t: array<f32, 6>, i: u32, j: u32) {
    let ij = between(i, j);
    let dr2 = dot(ij.d, ij.d);
    let away = sqrt(dr2) - t[0];
    energy[me].x = 0.5 * t[1] * away * away;
    if (dr2 == 0.0) { return; }
    let f = -t[1] * away * inverseSqrt(dr2) * ij.d;
    add_force(i, f);
    add_force(j, -f);
    keep(4u * me, ij.image, f);
    keep(4u * me + 1u, CENTRAL, -f);
}

fn pair(me: u32, t: array<f32, 6>, i: u32, j: u32) {
    let ij = between(i, j);
    let rinv = inverseSqrt(dot(ij.d, ij.d));
    let rinv2 = rinv * rinv;
    let rinv6 = rinv2 * rinv2 * rinv2;
    let coulomb = p.scale * xq[i].w * xq[j].w * rinv;
    let fr = (12.0 * t[1] * rinv6 - 6.0 * t[0]) * rinv6 + coulomb;
    let f = fr * rinv2 * ij.d;
    energy[me] = vec2((t[1] * rinv6 - t[0]) * rinv6, coulomb);
    add_force(i, f);
    add_force(j, -f);
    keep(4u * me, ij.image, f);
    keep(4u * me + 1u, CENTRAL, -f);
}

fn angle(me: u32, t: array<f32, 6>, i: u32, j: u32, k: u32) {
    let ij = between(i, j);
    let kj = between(k, j);
    let cosine = cosine_between(ij.d, kj.d);
    let rij2 = dot(ij.d, ij.d);
    let rkj2 = dot(kj.d, kj.d);
    var fi = vec3(0.0);
    var fk = vec3(0.0);
    if (KIND == 2u) {
        let away = cosine - t[0];
        energy[me].x = 0.5 * t[1] * away * away;
        let g = -t[1] * away;
        let ri = inverseSqrt(rij2);
        let rk = inverseSqrt(rkj2);
        fi = g * (ri * rk * kj.d - ri * ri * cosine * ij.d);
        fk = g * (ri * rk * ij.d - rk * rk * cosine * kj.d);
    } else {
        let away = angle_between(ij.d, kj.d) - t[0] * DEGREE;
        energy[me].x = 0.5 * t[1] * away * away;
        let cosine2 = cosine * cosine;
        if (cosine2 < 1.0) {
            let st = -t[1] * away * inverseSqrt(1.0 - cosine2);
            let sth = st * cosine;
            let cik = st * inverseSqrt(rij2) * inverseSqrt(rkj2);
            fi = sth / rij2 * ij.d - cik * kj.d;
            fk = sth / rkj2 * kj.d - cik * ij.d;
        }
    }
    let fj = -fi - fk;
    keep(4u * me, ij.image, fi);
    keep(4u * me + 1u, kj.image, fk);
    var ends = vec3(0.0);
    if (KIND == 3u) {
        let ik = between(i, k);
        let dr2 = dot(ik.d, ik.d);
        if (dr2 != 0.0) {
            let away = sqrt(dr2) - t[2];
            energy[me].x += 0.5 * t[3] * away * away;
            ends = -t[3] * away * inverseSqrt(dr2) * ik.d;
            keep(4u * me + 2u, ik.image, ends);
        }
    }
    keep(4u * me + 3u, CENTRAL, fj - ends);
    add_force(i, fi + ends);
    add_force(j, fj);
    add_force(k, fk - ends);
}

fn dihedral(me: u32, t: array<f32, 6>, i: u32, j: u32, k: u32, l: u32) {
    let ij = between(i, j);
    let kj = between(k, j);
    let kl = between(k, l);
    let m = cross(ij.d, kj.d);
    let n = cross(kj.d, kl.d);
    let m2 = dot(m, m);
    let n2 = dot(n, n);
    let sign = select(1.0, -1.0, dot(ij.d, n) < 0.0);
    var ddphi = 0.0;
    if (KIND == 5u) {
        // The sine and cosine change their signs for the convention of polymers.
        var cosine = -1.0;
        var minus_sine = 0.0;
        if (m2 * n2 > 0.0) {
            let inverse = inverseSqrt(m2 * n2);
            cosine = -dot(m, n) * inverse;
            minus_sine = sign * length(cross(m, n)) * inverse;
        }
        energy[me].x = t[0]
            + cosine * (t[1] + cosine * (t[2] + cosine * (t[3] + cosine * (t[4] + cosine * t[5]))));
        ddphi = minus_sine * (t[1] + cosine * (2.0 * t[2]
            + cosine * (3.0 * t[3] + cosine * (4.0 * t[4] + cosine * 5.0 * t[5]))));
    } else {
        let phi = sign * angle_between(m, n);
        if (KIND == 4u) {
            let sc = sine_cosine(t[2] * phi - t[0] * DEGREE);
            energy[me].x = t[1] * (1.0 + sc.y);
            ddphi = -t[1] * t[2] * sc.x;
        } else {
            var away = phi - t[0] * DEGREE;
            if (away >= PI) {
                away -= 2.0 * PI;
            } else if (away < -PI) {
                away += 2.0 * PI;
            }
            energy[me].x = 0.5 * t[1] * away * away;
            ddphi = t[1] * away;
        }
    }
    let r2 = dot(kj.d, kj.d);
    if (m2 <= r2 * EPSILON || n2 <= r2 * EPSILON) { return; }
    let r = sqrt(r2);
    let fi = -ddphi * r / m2 * m;
    let fl = ddphi * r / n2 * n;
    let s = dot(ij.d, kj.d) / r2 * fi - dot(kl.d, kj.d) / r2 * fl;
    let fj = s - fi;
    let fk = -fl - s;
    add_force(i, fi);
    add_force(j, fj);
    add_force(k, fk);
    add_force(l, fl);
    if (SUMS) {
        keep(4u * me, ij.image, fi);
        keep(4u * me + 1u, CENTRAL, fj);
        keep(4u * me + 2u, kj.image, fk);
        keep(4u * me + 3u, between(l, j).image, fl);
    }
}

@compute @workgroup_size(64)
fn listed(
    @builtin(workgroup_id) at: vec3<u32>,
    @builtin(local_invocation_index) me: u32,
) {
    if (SUMS) {
        energy[me] = vec2(0.0);
        for (var k = 4u * me; k < 4u * me + 4u; k++) {
            on_image[k] = vec4(0.0);
            image[k] = CENTRAL;
        }
    }
    let group = at.x + at.y * p.width;
    let n = group * GROUP + me;
    if (n < p.count) {
        let atoms = select(select(4u, 3u, KIND < 4u), 2u, KIND == 0u || KIND == 7u);
        let first = p.first + n * (atoms + 1u);
        let t = parameters[list[first]];
        let i = list[first + 1u];
        let j = list[first + 2u];
        if (KIND == 0u) {
            bond(me, t, i, j);
        } else if (KIND == 7u) {
            pair(me, t, i, j);
        } else if (KIND < 4u) {
            angle(me, t, i, j, list[first + 3u]);
        } else {
            dihedral(me, t, i, j, list[first + 3u], list[first + 4u]);
        }
    }
    if (!SUMS) { return; }
    workgroupBarrier();
    // The last row can have more groups than there are.
    if (group * GROUP >= p.count) { return; }
    var sum = vec4(0.0);
    if (me < IMAGES) {
        for (var k = 0u; k < 4u * GROUP; k++) {
            if (image[k] == me) { sum += on_image[k]; }
        }
    } else if (me == IMAGES) {
        for (var k = 0u; k < GROUP; k++) { sum += vec4(energy[k], 0.0, 0.0); }
    } else {
        return;
    }
    sums[p.row + group * (IMAGES + 1u) + me] = sum;
}
