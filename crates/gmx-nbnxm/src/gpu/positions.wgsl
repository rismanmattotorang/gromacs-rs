// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package, and was written for
// gromacs-rs by the Gaussian R&D Team after:
// Ported from: src/gromacs/nbnxm/cuda/nbnxm_gpu_buffer_ops_internal.cu @ ee69e670
// Copyright 1991- The GROMACS Authors
//
// GROMACS is free software; you can redistribute it and/or modify it under the terms of the
// GNU Lesser General Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version. It comes without any
// warranty; see the licence for details.

// Puts positions in the order of the atoms into that of the clusters. Charges, and places
// without an atom, stay as they are.

// Atoms, and workgroups in a row.
@group(0) @binding(0) var<uniform> size: vec4<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> places: array<u32>;
@group(0) @binding(3) var<storage, read_write> xq: array<f32>;

@compute @workgroup_size(64)
fn sort_positions(
    @builtin(workgroup_id) at: vec3<u32>,
    @builtin(local_invocation_index) place: u32,
) {
    let a = (at.x + at.y * size.y) * 64u + place;
    if (a >= size.x) { return; }
    let to = 4u * places[a];
    xq[to] = x[3u * a];
    xq[to + 1u] = x[3u * a + 1u];
    xq[to + 2u] = x[3u * a + 2u];
}
