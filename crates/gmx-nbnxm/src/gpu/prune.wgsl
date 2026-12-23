// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package, and was written for
// gromacs-rs by the Gaussian R&D Team after:
// Ported from: src/gromacs/nbnxm/cuda/nbnxm_cuda_kernel_pruneonly.cuh @ ee69e670
// Copyright 1991- The GROMACS Authors
//
// GROMACS is free software; you can redistribute it and/or modify it under the terms of the
// GNU Lesser General Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version. It comes without any
// warranty; see the licence for details.

// Leaves only pairs of clusters with atoms inside a radius. The work is divided as in the
// kernel for forces.

@group(0) @binding(5) var<storage, read_write> pairs: array<atomic<u32>>;

fn inside(first: u32, i: u32, j: u32, shift: vec3<f32>, group: u32) -> u32 {
    let all = groups[group].pairs;
    var left = 0u;
    for (var m = 0u; m < 4u; m++) {
        if (((all >> (8u * m)) & 0xffu) == 0u) { continue; }
        let xj = xq[groups[group].clusters[m] * CLUSTER + j].xyz;
        for (var c = 0u; c < 8u; c++) {
            let bit = 1u << (8u * m + c);
            if ((all & bit) == 0u) { continue; }
            let d = xq[(first + c) * CLUSTER + i].xyz + shift - xj;
            if (dot(d, d) < p.prune2) { left |= bit; }
        }
    }
    return left;
}

@compute @workgroup_size(64)
fn prune(
    @builtin(workgroup_id) at: vec3<u32>,
    @builtin(local_invocation_index) place: u32,
) {
    let index = at.x + at.y * p.width;
    if (index >= p.num_bins) { return; }
    let bin = bins[index];
    let shift = shifts[bin.shift].xyz;
    for (var g = bin.start; g < bin.end; g++) {
        let left = inside(bin.bin * 8u, place % CLUSTER, place / CLUSTER, shift, g);
        if (left != 0u) { atomicOr(&pairs[g], left); }
    }
}
