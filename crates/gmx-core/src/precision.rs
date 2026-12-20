// SPDX-License-Identifier: LGPL-2.1-or-later
//! Precision policy (SPECS §5.3, §6.1; design rule R5).
//!
//! State and forces are single precision; system-wide sums and constraint mathematics
//! are double precision. The policy is a value so that it is recorded in provenance and
//! can be checked, rather than being implied by scattered type choices.

/// Floating-point format of one class of quantity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fp {
    /// IEEE-754 binary32.
    F32,
    /// IEEE-754 binary64.
    F64,
}

impl Fp {
    /// Number of significand bits (`std::numeric_limits<T>::digits`).
    #[must_use]
    pub const fn digits(self) -> u32 {
        match self {
            Self::F32 => f32::MANTISSA_DIGITS,
            Self::F64 => f64::MANTISSA_DIGITS,
        }
    }
}

/// Precision of each class of quantity in a build of the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Precision {
    /// Positions, velocities, box.
    pub state: Fp,
    /// Per-atom forces.
    pub force: Fp,
    /// System-wide accumulators: energies, virial, shift forces, dH/dλ.
    pub accum: Fp,
    /// Constraint mathematics.
    pub constraint: Fp,
}

impl Precision {
    /// The GROMACS mixed-precision build: f32 state and forces, f64 accumulators.
    pub const MIXED: Self =
        Self { state: Fp::F32, force: Fp::F32, accum: Fp::F64, constraint: Fp::F64 };
    /// The GROMACS double-precision build.
    pub const DOUBLE: Self =
        Self { state: Fp::F64, force: Fp::F64, accum: Fp::F64, constraint: Fp::F64 };

    /// True if no system-wide sum is accumulated in single precision (CLAUDE.md rule 4).
    #[must_use]
    pub const fn accumulates_in_double(self) -> bool {
        matches!(self.accum, Fp::F64) && matches!(self.constraint, Fp::F64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_policies_accumulate_in_double() {
        assert!(Precision::MIXED.accumulates_in_double());
        assert!(Precision::DOUBLE.accumulates_in_double());
        assert_eq!(Fp::F32.digits(), 24);
        assert_eq!(Fp::F64.digits(), 53);
    }
}
