// SPDX-License-Identifier: LGPL-2.1-or-later
// Fourier transforms of the grid, a line per workgroup, and the solver in reciprocal space.
// The licence of `pme.wgsl` holds here too. `gpu.rs` writes the steps of the transforms in
// place of the lines with `//` and a name in capitals, for the size of the grid.

// Roots of one for the lines along x, y and z.
@group(0) @binding(1) var<storage, read> roots: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> spectrum: array<vec2<f32>>;
//BINDINGS

var<workgroup> a: array<vec2<f32>, SIZE>;
var<workgroup> b: array<vec2<f32>, SIZE>;

fn times(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    return vec2(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x);
}

// With the complex conjugate of `y`.
fn over(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    return vec2(x.x * y.x + x.y * y.y, x.y * y.x - x.x * y.y);
}

//KERNEL
