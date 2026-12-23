// SPDX-License-Identifier: LGPL-2.1-or-later
// Forces from the potential on the grid. The licence of `pme.wgsl` holds here too.

// Coordinates in grid points, and charges.
@group(0) @binding(1) var<storage, read> atoms: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> grid: array<f32>;
@group(0) @binding(3) var<storage, read_write> forces: array<f32>;

@compute @workgroup_size(64)
fn gather(@builtin(workgroup_id) at: vec3<u32>, @builtin(local_invocation_index) place: u32) {
    let a = (at.x + at.y * p.width) * GROUP + place;
    if (a >= p.atoms) { return; }
    let whole = vec3<u32>(atoms[a].xyz);
    let s = splines(atoms[a].xyz - vec3<f32>(whole));
    let first = whole % p.n;
    var f = vec3(0.0);
    for (var x = 0u; x < 4u; x++) {
        for (var y = 0u; y < 4u; y++) {
            // Along the row: the sum with the weights, and with their derivatives.
            var row = vec2(0.0);
            for (var z = 0u; z < 4u; z++) {
                row += grid[point(first, x, y, z)] * vec2(s.theta[z].z, s.dtheta[z].z);
            }
            f += vec3(
                s.dtheta[x].x * s.theta[y].y * row.x,
                s.theta[x].x * s.dtheta[y].y * row.x,
                s.theta[x].x * s.theta[y].y * row.y,
            );
        }
    }
    f *= -atoms[a].w * vec3<f32>(p.n);
    let r = p.recip;
    forces[3u * a] = f.x * r.x;
    forces[3u * a + 1u] = f.x * r.y + f.y * r.z;
    forces[3u * a + 2u] = f.x * r.w + f.y * p.recip_z.x + f.z * p.recip_z.y;
}
