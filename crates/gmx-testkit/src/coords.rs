// SPDX-License-Identifier: LGPL-2.1-or-later
//! Coordinate sets shaped like the things trajectory codecs meet.

use gmx_core::RVec;

use crate::Gen;

/// The shapes [`frame`] can produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// Three-atom molecules (oxygen first, then two hydrogens 0.1 nm away) placed at
    /// random: the case the XTC neighbour swap is made for.
    Water,
    /// Independent uniform points: neighbours are far apart.
    Gas,
    /// A random walk whose step length changes along the chain, which drives the
    /// adaptive "small difference" size up and down.
    Chain,
    /// Points on a fine regular grid with small jitter: tiny, repetitive differences.
    Lattice,
    /// All atoms at (almost) the same point.
    Clump,
    /// A mixture: stretches of each of the above.
    Mixed,
}

/// All shapes.
pub const SHAPES: [Shape; 6] =
    [Shape::Water, Shape::Gas, Shape::Chain, Shape::Lattice, Shape::Clump, Shape::Mixed];

fn fill(g: &mut Gen, shape: Shape, n: usize, extent: f32, out: &mut Vec<RVec>) {
    let centre = extent * 0.5;
    match shape {
        Shape::Water => {
            while out.len() < n {
                let o = g.point(-centre, centre);
                out.push(o);
                for _ in 0..2 {
                    if out.len() < n {
                        let d = g.point(-0.1, 0.1);
                        out.push([o[0] + d[0], o[1] + d[1], o[2] + d[2]]);
                    }
                }
            }
        }
        Shape::Gas => out.extend((0..n).map(|_| g.point(-centre, centre))),
        Shape::Chain => {
            let mut p = g.point(-centre, centre);
            let mut step = 0.05_f32;
            for i in 0..n {
                if i % 7 == 0 {
                    step = g.pick(&[0.002, 0.01, 0.05, 0.3, 2.0, 0.0]) * (1.0 + extent * 0.01);
                }
                let d = g.point(-step, step);
                p = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
                out.push(p);
            }
        }
        Shape::Lattice => {
            let side = (n as f64).cbrt().ceil() as usize + 1;
            let spacing = extent / side as f32;
            for i in 0..n {
                let (a, b, c) = (i % side, (i / side) % side, i / (side * side));
                let j = g.point(-0.002, 0.002);
                out.push([
                    a as f32 * spacing + j[0] - centre,
                    b as f32 * spacing + j[1] - centre,
                    c as f32 * spacing + j[2] - centre,
                ]);
            }
        }
        Shape::Clump => {
            let p = g.point(-centre, centre);
            let exact = g.chance(0.5);
            for _ in 0..n {
                let j = if exact { [0.0; 3] } else { g.point(-0.0004, 0.0004) };
                out.push([p[0] + j[0], p[1] + j[1], p[2] + j[2]]);
            }
        }
        Shape::Mixed => {
            while out.len() < n {
                let part = g.pick(&SHAPES[..5]);
                let len = (g.below(40) as usize + 1).min(n - out.len());
                let target = out.len() + len;
                fill(g, part, target, extent, out);
                out.truncate(target);
            }
        }
    }
}

/// `n` coordinates of the given shape inside a cube of edge `extent` (nm) centred on
/// the origin (shapes with jitter may leave it slightly).
pub fn frame(g: &mut Gen, shape: Shape, n: usize, extent: f32) -> Vec<RVec> {
    let mut out = Vec::with_capacity(n + 2);
    fill(g, shape, n, extent, &mut out);
    out.truncate(n);
    out
}
