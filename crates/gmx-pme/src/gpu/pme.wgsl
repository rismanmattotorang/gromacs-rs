// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package, and was written for
// gromacs-rs by the Gaussian R&D Team after:
// Ported from: src/gromacs/ewald/pme_spread.cu @ ee69e670
// Ported from: src/gromacs/ewald/pme_gather.cu @ ee69e670
// Ported from: src/gromacs/ewald/pme_solve.cu @ ee69e670
// Copyright 1991- The GROMACS Authors
//
// GROMACS is free software; you can redistribute it and/or modify it under the terms of the
// GNU Lesser General Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version. It comes without any
// warranty; see the licence for details.

// What all kernels of PME have in common. The parameters are written by `gpu.rs`.

struct Parameters {
    n: vec3<u32>,
    atoms: u32,
    // Complex numbers along z.
    half: u32,
    // Workgroups in a row.
    width: u32,
    // pi^2 / beta^2, and the prefactor of the potential over pi times the volume.
    gauss: f32,
    scale: f32,
    // The inverse of the box: xx, yx, yy, zx; zy, zz.
    recip: vec4<f32>,
    recip_z: vec4<f32>,
}

@group(0) @binding(0) var<uniform> p: Parameters;

const GROUP: u32 = 64u;

// Weights of the four grid points around an atom in each dimension, and their derivatives.
struct Splines { theta: array<vec3<f32>, 4>, dtheta: array<vec3<f32>, 4> }

fn splines(dr: vec3<f32>) -> Splines {
    let third = 1.0 / 3.0;
    var a = 1.0 - dr;
    var b = dr;
    var c = 0.5 * dr * b;
    b = 0.5 * ((dr + 1.0) * a + (2.0 - dr) * b);
    a = a * (0.5 * (1.0 - dr));
    var s: Splines;
    s.dtheta = array(-a, a - b, b - c, c);
    let d = third * dr * c;
    c = third * ((dr + 1.0) * b + (3.0 - dr) * c);
    b = third * ((dr + 2.0) * a + (2.0 - dr) * b);
    a = a * (third * (1.0 - dr));
    s.theta = array(a, b, c, d);
    return s;
}

// A point of the grid, which goes on periodically.
fn point(first: vec3<u32>, x: u32, y: u32, z: u32) -> u32 {
    let i = first + vec3(x, y, z);
    let at = select(i, i - p.n, i >= p.n);
    return (at.x * p.n.y + at.y) * p.n.z + at.z;
}
