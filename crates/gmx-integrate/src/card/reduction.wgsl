// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package, and was written for
// gromacs-rs by the Gaussian R&D Team after:
// Ported from: src/gromacs/mdlib/gpuforcereduction_impl_internal_sycl.cpp @ ee69e670
// Copyright 1991- The GROMACS Authors
//
// GROMACS is free software; you can redistribute it and/or modify it under the terms of the
// GNU Lesser General Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version. It comes without any
// warranty; see the licence for details.

// Adds the forces on each atom from where they were computed.

// Atoms, workgroups in a row, whether there are forces of the processor, and of PME.
@group(0) @binding(0) var<uniform> size: vec4<u32>;
@group(0) @binding(1) var<storage, read> places: array<u32>;
// In the order of the clusters.
@group(0) @binding(2) var<storage, read> of_pairs: array<f32>;
@group(0) @binding(3) var<storage, read> of_processor: array<f32>;
@group(0) @binding(4) var<storage, read> of_mesh: array<f32>;
@group(0) @binding(5) var<storage, read_write> total: array<f32>;

@compute @workgroup_size(64)
fn add_forces(@builtin(workgroup_id) at: vec3<u32>, @builtin(local_invocation_index) place: u32) {
    let a = (at.x + at.y * size.y) * 64u + place;
    if (a >= size.x) { return; }
    for (var d = 0u; d < 3u; d++) {
        let i = 3u * a + d;
        var f = of_pairs[3u * places[a] + d];
        if (size.z != 0u) { f += of_processor[i]; }
        if (size.w != 0u) { f += of_mesh[i]; }
        total[i] = f;
    }
}
