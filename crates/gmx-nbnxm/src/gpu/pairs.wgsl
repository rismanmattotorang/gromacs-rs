// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package, and was written for
// gromacs-rs by the Gaussian R&D Team after:
// Ported from: src/gromacs/nbnxm/cuda/nbnxm_cuda_kernel.cuh @ ee69e670
// Ported from: src/gromacs/nbnxm/cuda/nbnxm_cuda_kernel_utils.cuh @ ee69e670
// Copyright 1991- The GROMACS Authors
//
// GROMACS is free software; you can redistribute it and/or modify it under the terms of the
// GNU Lesser General Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version. It comes without any
// warranty; see the licence for details.

// Short-range forces of a list of pairs. One workgroup takes one bin with its groups of
// clusters. Invocation `i + 8 * j` takes atom i of the clusters in the bin with atom j of the
// others, so that it writes to one place per cluster.

const LJ_CUT: u32 = 0u;
const FORCE_SWITCH: u32 = 1u;
const POTENTIAL_SWITCH: u32 = 2u;
const EWALD_GEOMETRIC: u32 = 3u;
const EWALD_LORENTZ_BERTHELOT: u32 = 4u;

override EWALD: bool;
override LJ: u32;
// Energies and shift forces.
override SUMS: bool;

// The pairs of clusters of each group that are left after pruning.
@group(0) @binding(5) var<storage, read> pairs: array<u32>;
@group(0) @binding(6) var<storage, read> exclusions: array<array<u32, 32>>;
@group(0) @binding(7) var<storage, read> types: array<u32>;
// 6 C6 and 12 C12 of each pair of types, then the two parameters of each type for the grid.
@group(0) @binding(8) var<storage, read> lj: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> forces: array<FLOAT>;
// Of each bin: Coulomb and Lennard-Jones energy, shift force.
@group(0) @binding(10) var<storage, read_write> sums: array<FLOAT>;

// The Ewald correction to the force divided by the distance, for beta = 1 (`pmecorrF`).
fn ewald_force(z2: f32) -> f32 {
    // The approximation ends at z = 4. Beyond, erf(z) is 1.
    if (z2 > 16.0) { return (1.128379167 * exp(-z2) - inverseSqrt(z2)) / z2; }
    let z4 = z2 * z2;
    var d0 = 0.0011193462567257629232 * z4 + 0.11583842382862377919;
    let d1 = 0.014866955030185295499 * z4 + 0.50736591960530292870;
    d0 = d0 * z4 + 1.0;
    d0 = d1 * z2 + d0;
    var n0 = -1.7357322914161492954e-8 * z4 - 0.000053401640219807709149;
    var n1 = 1.4703624142580877519e-6 * z4 + 0.0010054721316683106153;
    n0 = n0 * z4 - 0.019278317264888380590;
    n1 = n1 * z4 + 0.069670166153766424023;
    n0 = n0 * z4 - 0.75225204789749321333;
    n0 = n1 * z2 + n0;
    return n0 / d0;
}

// erf(z) / z.
fn ewald_potential(z2: f32) -> f32 {
    if (z2 > 16.0) { return inverseSqrt(z2); }
    let z4 = z2 * z2;
    let d1 = 0.0066752224023576045451 * z4 + 0.43336185284710920150;
    var d0 = 0.078647795836373922256 * z4 + 1.0;
    d0 = d1 * z2 + d0;
    var n0 = 1.9296833005951166339e-8 * z4 + 0.000041603292906656984871;
    var n1 = -1.4213390571557850962e-6 * z4 - 0.00013134036773265025626;
    n0 = n0 * z4 + 0.038657983986041781264;
    n1 = n1 * z4 + 0.11285044772717598220;
    n0 = n0 * z4 + 1.1283802385263030286;
    n0 = n1 * z2 + n0;
    return n0 / d0;
}

fn grid_c6(ti: u32, tj: u32) -> f32 {
    let first = p.num_types * p.num_types;
    let a = lj[first + ti];
    let b = lj[first + tj];
    if (LJ == EWALD_GEOMETRIC) { return a.x * b.x; }
    let sigma = a.x + b.x;
    let sigma2 = sigma * sigma;
    return a.y * b.y * sigma2 * sigma2 * sigma2;
}

// (1 - exp(-x) (1 + x + x^2 / 2)) / x^3 for x up to 1/2: the sum of (-x)^n / (2 n! (n + 3)).
fn small_grid(x: f32) -> f32 {
    var s = 1.0 / 12960.0 - x / 100800.0;
    s = s * x - 1.0 / 1920.0;
    s = s * x + 1.0 / 336.0;
    s = s * x - 1.0 / 72.0;
    s = s * x + 1.0 / 20.0;
    s = s * x - 1.0 / 8.0;
    return s * x + 1.0 / 6.0;
}

// Force times distance, and energy.
fn lennard_jones(ti: u32, tj: u32, interact: f32, r2: f32, rinv: f32, rinv2: f32) -> vec2<f32> {
    let c = lj[ti * p.num_types + tj];
    let rinv6 = interact * rinv2 * rinv2 * rinv2;
    let f6 = c.x * rinv6;
    let f12 = c.y * rinv6 * rinv6;
    var f = f12 - f6;
    var v = interact
        * ((f12 + c.y * p.repulsion.x) / 12.0 - (f6 + c.x * p.dispersion.x) / 6.0);
    if (LJ == FORCE_SWITCH || LJ == POTENTIAL_SWITCH) {
        let r = r2 * rinv;
        let s = max(r - p.rvdw_switch, 0.0);
        if (LJ == FORCE_SWITCH) {
            let d = p.dispersion;
            let e = p.repulsion;
            // Excluded pairs keep these terms, as upstream (F-158).
            f += s * s * r * (c.y * (e.y + e.z * s) - c.x * (d.y + d.z * s));
            v += s * s * s
                * (c.x * (d.y / 3.0 + d.z / 4.0 * s) - c.y * (e.y / 3.0 + e.z / 4.0 * s));
        } else {
            let k = p.potential_switch;
            let sw = 1.0 + (k.x + (k.y + k.z * s) * s) * s * s * s;
            let dsw = (3.0 * k.x + (4.0 * k.y + 5.0 * k.z * s) * s) * s * s;
            f = f * sw - r * v * dsw;
            v *= sw;
        }
    }
    if (LJ == EWALD_GEOMETRIC || LJ == EWALD_LORENTZ_BERTHELOT) {
        // The grid acts on excluded pairs too.
        let c6 = grid_c6(ti, tj);
        let whole6 = rinv2 * rinv2 * rinv2;
        let cr2 = p.lj_beta2 * r2;
        let e = exp(-cr2);
        // r^-6 (1 - e (1 + cr2 + cr2^2 / 2)). Close to zero, where excluded pairs are, almost
        // nothing is left of the difference, and a series has all digits.
        var left = 6.0 * p.lj_beta6_6 * small_grid(cr2);
        if (cr2 > 0.5) { left = whole6 * (1.0 - e * (1.0 + cr2 + 0.5 * cr2 * cr2)); }
        f += c6 * (left - e * p.lj_beta6_6);
        v += c6 / 6.0 * (left + p.lj_ewald_shift * interact);
    }
    return vec2(f, v);
}

// Coulomb force divided by the distance, and energy.
fn coulomb(qq: f32, interact: f32, r2: f32, rinv: f32, rinv2: f32) -> vec2<f32> {
    if (EWALD) {
        let z2 = p.beta * p.beta * r2;
        let f = interact * rinv2 * rinv + ewald_force(z2) * p.beta * p.beta * p.beta;
        var v = 0.0;
        if (SUMS) { v = interact * (rinv - p.ewald_shift) - p.beta * ewald_potential(z2); }
        return qq * vec2(f, v);
    }
    return qq * vec2(
        interact * rinv2 * rinv - 2.0 * p.k_rf,
        interact * rinv + p.k_rf * r2 - p.c_rf,
    );
}

//ADD

fn add_force(place: u32, f: vec3<f32>) {
    add_to_forces(3u * place, f.x);
    add_to_forces(3u * place + 1u, f.y);
    add_to_forces(3u * place + 2u, f.z);
}

@compute @workgroup_size(64)
fn nonbonded(
    @builtin(workgroup_id) at: vec3<u32>,
    @builtin(local_invocation_index) place: u32,
) {
    let index = at.x + at.y * p.width;
    if (index >= p.num_bins) { return; }
    let bin = bins[index];
    let i = place % CLUSTER;
    let j = place / CLUSTER;
    let shift = shifts[bin.shift].xyz;
    let first = bin.bin * 8u;
    // The atoms of this invocation in the bin.
    var xi: array<vec4<f32>, 8>;
    var ti: array<u32, 8>;
    var fi: array<vec3<f32>, 8>;
    for (var c = 0u; c < 8u; c++) {
        let a = (first + c) * CLUSTER + i;
        let x = xq[a];
        xi[c] = vec4(x.xyz + shift, p.epsfac * x.w);
        ti[c] = types[a];
    }
    var energy = vec2(0.0);

    for (var g = bin.start; g < bin.end; g++) {
        let mask = pairs[g];
        if (mask == 0u) { continue; }
        var half = groups[g].exclusions;
        if (j >= 4u) { half = groups[g].exclusions_of_upper; }
        let interacts = exclusions[half][(j % 4u) * CLUSTER + i];
        for (var m = 0u; m < 4u; m++) {
            let some = (mask >> (8u * m)) & 0xffu;
            if (some == 0u) { continue; }
            let cj = groups[g].clusters[m];
            let aj = cj * CLUSTER + j;
            let xj = xq[aj];
            let tj = types[aj];
            var fj = vec3(0.0);
            for (var c = 0u; c < 8u; c++) {
                if (((some >> c) & 1u) == 0u) { continue; }
                // Each pair inside a cluster once.
                if (bin.shift == CENTRAL && first + c == cj && j <= i) { continue; }
                let d = xi[c].xyz - xj.xyz;
                var r2 = dot(d, d);
                if (r2 >= p.rcoulomb2) { continue; }
                r2 = max(r2, p.min2);
                let interact = f32((interacts >> (8u * m + c)) & 1u);
                let rinv = inverseSqrt(r2);
                let rinv2 = rinv * rinv;
                let fv = coulomb(xi[c].w * xj.w, interact, r2, rinv, rinv2);
                var f = fv.x;
                var v = 0.0;
                if (r2 < p.rvdw2) {
                    let of_lj = lennard_jones(ti[c], tj, interact, r2, rinv, rinv2);
                    f += of_lj.x * rinv2;
                    v = of_lj.y;
                }
                if (SUMS) { energy += vec2(fv.y, v); }
                fi[c] += f * d;
                fj -= f * d;
            }
            add_force(aj, fj);
        }
    }

    var on_bin = vec3(0.0);
    for (var c = 0u; c < 8u; c++) {
        add_force((first + c) * CLUSTER + i, fi[c]);
        on_bin += fi[c];
    }
    if (SUMS) {
        add_to_sums(5u * index, energy.x);
        add_to_sums(5u * index + 1u, energy.y);
        add_to_sums(5u * index + 2u, on_bin.x);
        add_to_sums(5u * index + 3u, on_bin.y);
        add_to_sums(5u * index + 4u, on_bin.z);
    }
}
