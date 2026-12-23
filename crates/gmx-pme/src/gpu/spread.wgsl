// SPDX-License-Identifier: LGPL-2.1-or-later
// Spreads charges on the grid. The licence of `pme.wgsl` holds here too.

// Coordinates in grid points, and charges.
@group(0) @binding(1) var<storage, read> atoms: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> grid: array<FLOAT>;

//ADD

@compute @workgroup_size(64)
fn spread(@builtin(workgroup_id) at: vec3<u32>, @builtin(local_invocation_index) place: u32) {
    let a = (at.x + at.y * p.width) * GROUP + place;
    if (a >= p.atoms || atoms[a].w == 0.0) { return; }
    let whole = vec3<u32>(atoms[a].xyz);
    let s = splines(atoms[a].xyz - vec3<f32>(whole));
    let first = whole % p.n;
    for (var x = 0u; x < 4u; x++) {
        let vx = atoms[a].w * s.theta[x].x;
        for (var y = 0u; y < 4u; y++) {
            let vxy = vx * s.theta[y].y;
            for (var z = 0u; z < 4u; z++) {
                add_to_grid(point(first, x, y, z), vxy * s.theta[z].z);
            }
        }
    }
}
