// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package, and was written for
// gromacs-rs by the Gaussian R&D Team after:
// Ported from: src/gromacs/pbcutil/include/gromacs/pbcutil/pbc_aiuc.h @ ee69e670
// Copyright 1991- The GROMACS Authors
//
// GROMACS is free software; you can redistribute it and/or modify it under the terms of the
// GNU Lesser General Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version. It comes without any
// warranty; see the licence for details.

// What the kernels for constraints have in common. The parameters are written by `gpu.rs`.

struct Parameters {
    // One over the diagonal of the box, zero where it does not repeat.
    inverse_box: vec3<f32>,
    inverse_dt: f32,
    // Box vectors, zero where they do not repeat.
    a: vec3<f32>,
    // Number of waters or slots for constraints.
    count: u32,
    b: vec3<f32>,
    // Workgroups in a row.
    width: u32,
    c: vec3<f32>,
    iterations: u32,
    // Of SETTLE.
    mass_o: f32,
    mass_h: f32,
    weight_h: f32,
    ra: f32,
    rb: f32,
    rc: f32,
    inverse_2rc: f32,
    order: u32,
}

@group(0) @binding(0) var<uniform> p: Parameters;

const GROUP: u32 = 256u;

// Whether the virial is wanted.
override VIRIAL: bool;

// The shortest way from an image of `from` to `to`, for a box whose vectors are not too skewed.
fn between(to: vec3<f32>, from_: vec3<f32>) -> vec3<f32> {
    var d = to - from_;
    d -= round(d.z * p.inverse_box.z) * p.c;
    d -= round(d.y * p.inverse_box.y) * p.b;
    d -= round(d.x * p.inverse_box.x) * p.a;
    return d;
}
