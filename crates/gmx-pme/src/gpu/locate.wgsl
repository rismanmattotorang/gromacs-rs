// SPDX-License-Identifier: LGPL-2.1-or-later
// Coordinates in grid points of atoms whose positions are on the card. The licence of
// `pme.wgsl` holds here too.

@group(0) @binding(1) var<storage, read> x: array<f32>;
// Coordinates in grid points, and charges, which stay as they are.
@group(0) @binding(2) var<storage, read_write> atoms: array<vec4<f32>>;

// `MAX_CELL_SHIFT`: how many boxes away from the first an atom may be.
const SHIFT: f32 = 2.0;

@compute @workgroup_size(64)
fn locate(@builtin(workgroup_id) at: vec3<u32>, @builtin(local_invocation_index) place: u32) {
    let a = (at.x + at.y * p.width) * GROUP + place;
    if (a >= p.atoms) { return; }
    let d = vec3(x[3u * a], x[3u * a + 1u], x[3u * a + 2u]);
    let r = p.recip;
    let s = vec3(
        d.x * r.x + d.y * r.y + d.z * r.w,
        d.y * r.z + d.z * p.recip_z.x,
        d.z * p.recip_z.y,
    );
    atoms[a] = vec4(vec3<f32>(p.n) * (s + SHIFT), atoms[a].w);
}
