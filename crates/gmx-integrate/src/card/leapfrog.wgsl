// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package, and was written for
// gromacs-rs by the Gaussian R&D Team after:
// Ported from: src/gromacs/mdlib/leapfrog_gpu_internal_sycl.cpp @ ee69e670
// Copyright 1991- The GROMACS Authors
//
// GROMACS is free software; you can redistribute it and/or modify it under the terms of the
// GNU Lesser General Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version. It comes without any
// warranty; see the licence for details.

// The leap-frog step of all atoms. Keeps the old positions for the constraints.

struct Parameters {
    // Of Parrinello-Rahman coupling, times its time step. The last numbers of the rows are the
    // time step and nothing.
    m: mat3x4<f32>,
    atoms: u32,
    // Workgroups in a row.
    width: u32,
}

// Inverse mass, and the number of the group for temperature coupling.
struct Atom { inverse_mass: f32, group: u32 }

@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> atoms: array<Atom>;
@group(0) @binding(2) var<storage, read> lambdas: array<f32>;
@group(0) @binding(3) var<storage, read> f: array<f32>;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;
@group(0) @binding(5) var<storage, read_write> old: array<f32>;
@group(0) @binding(6) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(64)
fn leapfrog(@builtin(workgroup_id) at: vec3<u32>, @builtin(local_invocation_index) place: u32) {
    let a = (at.x + at.y * p.width) * 64u + place;
    if (a >= p.atoms) { return; }
    let dt = p.m[0].w;
    let lambda = lambdas[atoms[a].group];
    let v_old = vec3(v[3u * a], v[3u * a + 1u], v[3u * a + 2u]);
    for (var d = 0u; d < 3u; d++) {
        let i = 3u * a + d;
        let v_new = lambda * v_old[d] - dot(p.m[d].xyz, v_old)
            + f[i] * (atoms[a].inverse_mass * dt);
        let x_old = x[i];
        old[i] = x_old;
        v[i] = v_new;
        x[i] = x_old + v_new * dt;
    }
}
