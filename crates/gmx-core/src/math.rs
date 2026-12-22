// SPDX-License-Identifier: LGPL-2.1-or-later
//
// Derived from GROMACS, Copyright 1991- The GROMACS Authors and the project initiators
// Erik Lindahl, Berk Hess and David van der Spoel; LGPL-2.1-or-later.
// Ported from: src/gromacs/utility/include/gromacs/utility/vec.h @ ee69e670
// Ported from: src/gromacs/utility/include/gromacs/utility/vectypes.h @ ee69e670
//! Small fixed-size vector and matrix helpers.
//!
//! Vectors are plain arrays so that `&[RVec]` has the same memory layout as the
//! `rvec[]` / `gmx::RVec[]` arrays of GROMACS and can cross the oracle FFI unchanged.
//! Every function evaluates in the operand order of `gromacs/utility/vec.h`; Rust never
//! contracts `a * b + c` into a fused multiply-add, so results are reproducible across
//! compilers and equal to an oracle built with `-ffp-contract=off` (ADR 0004).

/// Single-precision 3-vector (`rvec` in a mixed-precision build).
pub type RVec = [f32; 3];
/// Double-precision 3-vector (`dvec`).
pub type DVec = [f64; 3];
/// Integer 3-vector (`ivec`).
pub type IVec = [i32; 3];
/// Row-major 3×3 matrix (`matrix`); for a box, row `i` is box vector `i`.
pub type Matrix3 = [[f32; 3]; 3];

/// Number of spatial dimensions (`DIM`).
pub const DIM: usize = 3;
/// Index of the x component (`XX`).
pub const XX: usize = 0;
/// Index of the y component (`YY`).
pub const YY: usize = 1;
/// Index of the z component (`ZZ`).
pub const ZZ: usize = 2;

/// `a + b` (`rvec_add`).
#[inline]
#[must_use]
pub fn add(a: RVec, b: RVec) -> RVec {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// `a - b` (`rvec_sub`).
#[inline]
#[must_use]
pub fn sub(a: RVec, b: RVec) -> RVec {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `s * a` (`svmul`).
#[inline]
#[must_use]
pub fn scale(s: f32, a: RVec) -> RVec {
    [s * a[0], s * a[1], s * a[2]]
}

/// Inner product (`iprod`), summed left to right.
#[inline]
#[must_use]
pub fn dot(a: RVec, b: RVec) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Determinant (`det`), in the operand order of upstream.
#[must_use]
pub fn det(a: &Matrix3) -> f32 {
    a[0][0] * (a[1][1] * a[2][2] - a[2][1] * a[1][2])
        - a[1][0] * (a[0][1] * a[2][2] - a[2][1] * a[0][2])
        + a[2][0] * (a[0][1] * a[1][2] - a[1][1] * a[0][2])
}

/// Squared norm (`norm2`), summed left to right.
#[inline]
#[must_use]
pub fn norm2(a: RVec) -> f32 {
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

/// Cross product (`cprod`).
#[inline]
#[must_use]
pub fn cross(a: RVec, b: RVec) -> RVec {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// `a - b` in double precision (`dvec_sub`).
#[inline]
#[must_use]
pub fn dsub(a: DVec, b: DVec) -> DVec {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// True if the box has any non-zero off-diagonal element in its lower triangle
/// (the `TRICLINIC` macro).
#[inline]
#[must_use]
pub fn is_triclinic(b: &Matrix3) -> bool {
    b[YY][XX] != 0.0 || b[ZZ][XX] != 0.0 || b[ZZ][YY] != 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_identities() {
        let a = [1.0, 2.0, 3.0];
        let b = [-4.0, 0.5, 2.0];
        assert_eq!(sub(add(a, b), b), a);
        assert_eq!(dot(a, a), norm2(a));
        assert_eq!(dot(cross(a, b), a), 0.0);
        assert_eq!(dot(cross(a, b), b), 0.0);
        assert_eq!(scale(2.0, a), add(a, a));
        assert_eq!(dsub([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]), [0.0, 1.0, 2.0]);
    }

    #[test]
    fn triclinic_looks_only_at_the_lower_triangle() {
        assert!(!is_triclinic(&[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]));
        assert!(is_triclinic(&[[3.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 3.0]]));
        assert!(!is_triclinic(&[[3.0, 1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]));
    }
}
