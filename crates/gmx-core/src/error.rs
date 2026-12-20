// SPDX-License-Identifier: LGPL-2.1-or-later
//! The library error type.
//!
//! Variants map one-to-one onto the concrete exception classes of
//! `gromacs/utility/exceptions.h` (SPECS §6.9), so that a ported call site keeps the
//! error category of the code it replaces. Libraries return [`GmxResult`]; they never
//! print, abort or exit.

use std::fmt;

/// Result alias used by every gromacs-rs library crate.
pub type GmxResult<T> = Result<T, GmxError>;

/// Error categories, mirroring the GROMACS exception hierarchy.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GmxError {
    /// `gmx::FileIOError`: a file could not be read or written.
    FileIo(String),
    /// `gmx::InvalidInputError`: a single user-provided value is invalid.
    InvalidInput(String),
    /// `gmx::InconsistentInputError`: user-provided values contradict each other.
    InconsistentInput(String),
    /// `gmx::ToleranceError`: an iterative algorithm did not reach its tolerance.
    Tolerance(String),
    /// `gmx::SimulationInstabilityError`: the simulation became unstable.
    SimulationInstability(String),
    /// `gmx::InternalError`: an internal invariant was violated (a bug).
    Internal(String),
    /// `gmx::APIError`: the API was used incorrectly.
    Api(String),
    /// `gmx::RangeError`: a value is outside the supported range.
    Range(String),
    /// `gmx::NotImplementedError`: the requested feature is not implemented.
    NotImplemented(String),
    /// `gmx::ParallelConsistencyError`: ranks or threads disagree.
    ParallelConsistency(String),
    /// `gmx::ModularSimulatorError`: the simulator was composed incorrectly.
    ModularSimulator(String),
    /// `gmx::MDModuleSetupError`: an MD module could not be set up.
    MdModuleSetup(String),
}

impl GmxError {
    /// The message carried by the error.
    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::FileIo(m)
            | Self::InvalidInput(m)
            | Self::InconsistentInput(m)
            | Self::Tolerance(m)
            | Self::SimulationInstability(m)
            | Self::Internal(m)
            | Self::Api(m)
            | Self::Range(m)
            | Self::NotImplemented(m)
            | Self::ParallelConsistency(m)
            | Self::ModularSimulator(m)
            | Self::MdModuleSetup(m) => m,
        }
    }

    /// Name of the corresponding upstream exception class.
    #[must_use]
    pub fn upstream_class(&self) -> &'static str {
        match self {
            Self::FileIo(_) => "FileIOError",
            Self::InvalidInput(_) => "InvalidInputError",
            Self::InconsistentInput(_) => "InconsistentInputError",
            Self::Tolerance(_) => "ToleranceError",
            Self::SimulationInstability(_) => "SimulationInstabilityError",
            Self::Internal(_) => "InternalError",
            Self::Api(_) => "APIError",
            Self::Range(_) => "RangeError",
            Self::NotImplemented(_) => "NotImplementedError",
            Self::ParallelConsistency(_) => "ParallelConsistencyError",
            Self::ModularSimulator(_) => "ModularSimulatorError",
            Self::MdModuleSetup(_) => "MDModuleSetupError",
        }
    }

    /// True for the two classes derived from `gmx::UserInputError`.
    #[must_use]
    pub fn is_user_input(&self) -> bool {
        matches!(self, Self::InvalidInput(_) | Self::InconsistentInput(_))
    }

    /// True for the classes derived from `gmx::APIError` (including itself).
    #[must_use]
    pub fn is_api(&self) -> bool {
        matches!(self, Self::Api(_) | Self::NotImplemented(_) | Self::ParallelConsistency(_))
    }
}

impl fmt::Display for GmxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.upstream_class(), self.message())
    }
}

impl std::error::Error for GmxError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categories_follow_the_upstream_hierarchy() {
        assert!(GmxError::InvalidInput(String::new()).is_user_input());
        assert!(GmxError::InconsistentInput(String::new()).is_user_input());
        assert!(!GmxError::Range(String::new()).is_user_input());
        assert!(GmxError::NotImplemented(String::new()).is_api());
        assert!(GmxError::ParallelConsistency(String::new()).is_api());
        assert!(!GmxError::Internal(String::new()).is_api());
    }

    #[test]
    fn display_names_the_upstream_class() {
        let e = GmxError::Internal("counter exhausted".to_owned());
        assert_eq!(e.to_string(), "InternalError: counter exhausted");
        assert_eq!(e.message(), "counter exhausted");
    }
}
