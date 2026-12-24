// SPDX-License-Identifier: LGPL-2.1-or-later
//! `gmx-oracle` — test-only access to the pinned C++ GROMACS (the oracle).
//!
//! The oracle is GROMACS `release-2027` @ `ee69e670`, built by `cargo xtask oracle build`
//! in mixed precision and without floating-point contraction (ADR 0004). A small C++ shim
//! (`shim/gmxo_shim.cpp`) exposes the functions under test through a C ABI; this crate
//! wraps them in safe functions that take and return `gmx-core` types.
//!
//! If the oracle build is absent the crate still compiles: [`AVAILABLE`] is false, the
//! `oracle` module does not exist and differential tests report that they were skipped.
//! Set `GMX_ORACLE_REQUIRED=1` to turn a missing oracle into a build error (CI does).
//!
//! Some inputs make GROMACS abort the process (`gmx_fatal`, release assertions) or loop
//! forever. The wrappers reject those inputs with an error instead of calling the
//! oracle; each wrapper documents its precondition.

/// True if this crate was built against the oracle.
pub const AVAILABLE: bool = cfg!(gmx_oracle);

/// Branch of the pinned oracle.
pub const PINNED_BRANCH: &str = "release-2027";
/// Commit of the pinned oracle.
pub const PINNED_COMMIT: &str = "ee69e67062ba1b032ab17983e38c2e8109bd6d77";

/// Names of the constants returned by `oracle::units`, in order.
pub const UNIT_NAMES: [&str; 30] = [
    "ANGSTROM",
    "KILO",
    "NANO",
    "PICO",
    "NM2A",
    "CAL2JOULE",
    "ELECTRON_CHARGE",
    "AMU",
    "BOLTZMANN",
    "AVOGADRO",
    "UNIVERSAL_GAS_CONSTANT",
    "BOLTZ",
    "FARADAY",
    "PLANCK1",
    "PLANCK",
    "EPSILON0_SI",
    "EPSILON0",
    "SPEED_OF_LIGHT",
    "RYDBERG",
    "ONE_4PI_EPS0",
    "BAR_MDUNITS",
    "PRESFAC",
    "DEBYE2ENM",
    "ENM2DEBYE",
    "FIELDFAC",
    "HARTREE2KJ",
    "BOHR2NM",
    "HARTREE_BOHR2MD",
    "RAD2DEG",
    "DEG2RAD",
];

/// The same constants from `gmx_core::units`, in the order of [`UNIT_NAMES`].
#[must_use]
pub fn rust_units() -> [f64; 30] {
    use gmx_core::units as u;
    [
        u::ANGSTROM,
        u::KILO,
        u::NANO,
        u::PICO,
        u::NM2A,
        u::CAL2JOULE,
        u::ELECTRON_CHARGE,
        u::AMU,
        u::BOLTZMANN,
        u::AVOGADRO,
        u::UNIVERSAL_GAS_CONSTANT,
        u::BOLTZ,
        u::FARADAY,
        u::PLANCK1,
        u::PLANCK,
        u::EPSILON0_SI,
        u::EPSILON0,
        u::SPEED_OF_LIGHT,
        u::RYDBERG,
        u::ONE_4PI_EPS0,
        u::BAR_MDUNITS,
        u::PRESFAC,
        u::DEBYE2ENM,
        u::ENM2DEBYE,
        u::FIELDFAC,
        u::HARTREE2KJ,
        u::BOHR2NM,
        u::HARTREE_BOHR2MD,
        u::RAD2DEG,
        u::DEG2RAD,
    ]
}

#[cfg(gmx_oracle)]
pub mod clusters;
#[cfg(gmx_oracle)]
pub mod constraints;
#[cfg(gmx_oracle)]
pub mod coupling;
#[cfg(gmx_oracle)]
pub mod energy;
#[cfg(gmx_oracle)]
pub mod engine;
#[cfg(gmx_oracle)]
pub mod expanded;
#[cfg(gmx_oracle)]
mod ffi;
#[cfg(gmx_oracle)]
pub mod groups;
#[cfg(gmx_oracle)]
pub mod lincs;
#[cfg(gmx_oracle)]
pub mod listed;
#[cfg(gmx_oracle)]
pub mod nmr;
#[cfg(gmx_oracle)]
pub mod nonbonded;
#[cfg(gmx_oracle)]
pub mod oracle;
#[cfg(gmx_oracle)]
pub mod pme;
#[cfg(gmx_oracle)]
pub mod prep;
#[cfg(gmx_oracle)]
pub mod pull;
#[cfg(gmx_oracle)]
pub mod random;
#[cfg(gmx_oracle)]
pub mod super_clusters;
#[cfg(gmx_oracle)]
pub mod table;
#[cfg(gmx_oracle)]
pub mod text;
#[cfg(gmx_oracle)]
pub mod tuning;
#[cfg(gmx_oracle)]
pub mod update;
#[cfg(gmx_oracle)]
pub mod vsite;
#[cfg(gmx_oracle)]
pub mod walls;
#[cfg(gmx_oracle)]
pub mod whole;
