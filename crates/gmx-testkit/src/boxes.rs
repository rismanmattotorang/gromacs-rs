// SPDX-License-Identifier: LGPL-2.1-or-later
//! Simulation boxes for tests.

use gmx_core::Matrix3;

use crate::Gen;

/// A named box.
#[derive(Debug, Clone, Copy)]
pub struct NamedBox {
    /// What the box represents.
    pub name: &'static str,
    /// The box matrix; row `i` is box vector `i`.
    pub matrix: Matrix3,
}

/// Rectangular box with the given edge lengths.
#[must_use]
pub fn rectangular(x: f32, y: f32, z: f32) -> Matrix3 {
    [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]]
}

/// Rhombic dodecahedron with a square xy cross-section and image distance `d`
/// (GROMACS manual, table of unit cell types).
#[must_use]
pub fn rhombic_dodecahedron(d: f32) -> Matrix3 {
    let h = 0.5 * d;
    [[d, 0.0, 0.0], [0.0, d, 0.0], [h, h, h * std::f32::consts::SQRT_2]]
}

/// Truncated octahedron with image distance `d` (GROMACS manual).
#[must_use]
pub fn truncated_octahedron(d: f32) -> Matrix3 {
    let s2 = std::f32::consts::SQRT_2;
    let s6 = 6.0_f32.sqrt();
    [[d, 0.0, 0.0], [d / 3.0, 2.0 * s2 / 3.0 * d, 0.0], [-d / 3.0, s2 / 3.0 * d, s6 / 3.0 * d]]
}

/// Boxes GROMACS supports as fully periodic: rectangular and triclinic, including the
/// standard space-filling cells and cells at the edge of the allowed skew.
#[must_use]
pub fn supported() -> Vec<NamedBox> {
    vec![
        NamedBox { name: "cube 3.5", matrix: rectangular(3.5, 3.5, 3.5) },
        NamedBox { name: "brick", matrix: rectangular(2.0, 5.5, 9.25) },
        NamedBox { name: "thin slab", matrix: rectangular(12.0, 12.0, 0.75) },
        NamedBox { name: "rhombic dodecahedron", matrix: rhombic_dodecahedron(5.0) },
        NamedBox { name: "truncated octahedron", matrix: truncated_octahedron(6.2) },
        NamedBox {
            name: "upstream test triclinic",
            matrix: [[3.5, 0.0, 0.0], [0.0, 3.5, 0.0], [1.5, 0.0, 3.5]],
        },
        NamedBox {
            name: "hexagonal prism",
            matrix: [[4.0, 0.0, 0.0], [2.0, 3.464_101_6, 0.0], [0.0, 0.0, 6.0]],
        },
        NamedBox {
            name: "negative skew",
            matrix: [[5.0, 0.0, 0.0], [-2.4, 4.0, 0.0], [2.2, -1.9, 3.0]],
        },
        NamedBox {
            name: "maximum skew",
            matrix: [[4.0, 0.0, 0.0], [2.0, 4.0, 0.0], [2.0, 2.0, 4.0]],
        },
        NamedBox {
            name: "inside warning margin",
            matrix: [[4.0, 0.0, 0.0], [2.008, 4.0, 0.0], [-2.008, 2.008, 4.0]],
        },
    ]
}

/// Boxes GROMACS rejects or treats specially: empty, upper-triangular, too skewed,
/// two-dimensional, with zero or negative diagonal elements.
#[must_use]
pub fn unusual() -> Vec<NamedBox> {
    vec![
        NamedBox { name: "zero", matrix: [[0.0; 3]; 3] },
        NamedBox { name: "xy only", matrix: rectangular(4.0, 5.0, 0.0) },
        NamedBox {
            name: "xy triclinic",
            matrix: [[4.0, 0.0, 0.0], [1.5, 5.0, 0.0], [0.0, 0.0, 0.0]],
        },
        NamedBox {
            name: "xy with z vector",
            matrix: [[4.0, 0.0, 0.0], [1.5, 5.0, 0.0], [0.7, -0.4, 3.0]],
        },
        NamedBox {
            name: "upper triangle set",
            matrix: [[4.0, 0.5, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        },
        NamedBox {
            name: "too skewed yx",
            matrix: [[4.0, 0.0, 0.0], [2.1, 4.0, 0.0], [0.0, 0.0, 4.0]],
        },
        NamedBox {
            name: "too skewed zy",
            matrix: [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, -2.5, 4.0]],
        },
        NamedBox {
            name: "just beyond warning margin",
            matrix: [[4.0, 0.0, 0.0], [2.011, 4.0, 0.0], [0.0, 0.0, 4.0]],
        },
        NamedBox { name: "x only", matrix: rectangular(4.0, 0.0, 0.0) },
        NamedBox { name: "missing y", matrix: rectangular(4.0, 0.0, 4.0) },
        NamedBox { name: "negative diagonal", matrix: rectangular(-4.0, 4.0, 4.0) },
        NamedBox {
            name: "screw with zy",
            matrix: [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 1.0, 4.0]],
        },
        NamedBox {
            name: "screw with x offsets",
            matrix: [[4.0, 0.0, 0.0], [1.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        },
    ]
}

/// A random box with positive diagonal. `skew` scales the off-diagonal elements relative
/// to the largest value GROMACS allows: 1.0 stays supported, larger values do not.
pub fn random(g: &mut Gen, skew: f32) -> Matrix3 {
    let (x, y, z) = (g.f32(0.8, 9.0), g.f32(0.8, 9.0), g.f32(0.8, 9.0));
    let mut b = rectangular(x, y, z);
    if skew > 0.0 {
        if g.chance(0.8) {
            b[1][0] = g.f32(-0.5, 0.5) * skew * x;
        }
        if g.chance(0.8) {
            b[2][0] = g.f32(-0.5, 0.5) * skew * x;
        }
        if g.chance(0.8) {
            b[2][1] = g.f32(-0.5, 0.5) * skew * y;
        }
    }
    b
}

/// A random box whose elements are small multiples of one half.
///
/// Such boxes make squared distances of competing periodic images exactly equal, which
/// exercises the tie-breaking comparisons (`<` against `<=`) that generic random boxes
/// almost never reach.
pub fn random_lattice(g: &mut Gen) -> Matrix3 {
    let x = g.int(2, 8) as f32 * 0.5;
    let y = g.int(2, 8) as f32 * 0.5;
    let z = g.int(2, 8) as f32 * 0.5;
    let half = |g: &mut Gen, lim: f32| {
        let k = (lim / 0.5).floor() as i64;
        g.int(-k, k) as f32 * 0.5
    };
    let mut b = rectangular(x, y, z);
    b[1][0] = half(g, 0.5 * x);
    b[2][0] = half(g, 0.5 * x);
    b[2][1] = half(g, 0.5 * y);
    b
}

/// The next number of `v` away from zero (`up`) or towards it.
fn next(v: f32, up: bool) -> f32 {
    f32::from_bits(if up { v.to_bits() + 1 } else { v.to_bits() - 1 })
}

/// Boxes with off-diagonal elements at the limits of what GROMACS supports (half an edge, and
/// that with its margin of 0.1 %) and one unit in the last place to both sides of them, and
/// boxes with edges of 1e-12 to 1e12.
pub fn limits(g: &mut Gen) -> Vec<Matrix3> {
    let mut out = Vec::new();
    for factor in [0.5, 1.001 * 0.5] {
        for (i, j) in [(1, 0), (2, 0), (2, 1)] {
            for sign in [1.0, -1.0] {
                let start = random(g, 0.5);
                let limit = factor * start[j][j];
                for v in [next(limit, false), limit, next(limit, true)] {
                    let mut b = start;
                    b[i][j] = sign * v;
                    out.push(b);
                }
            }
        }
    }
    for exponent in [-12, -6, -3, 3, 6, 12] {
        for skew in [0.0, 1.0] {
            let scale = 10f32.powi(exponent);
            out.push(random(g, skew).map(|row| row.map(|v| v * scale)));
        }
    }
    out
}
