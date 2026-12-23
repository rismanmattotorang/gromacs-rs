// SPDX-License-Identifier: LGPL-2.1-or-later
//! Constraint algorithms of gromacs-rs (layer L1, SPECS §5.2).
//!
//! * [`all`] — all constraints of a system in one step.
//! * [`gpu`] — LINCS and SETTLE on graphics cards.
//! * [`lincs`] — LINCS, distance constraints by matrix expansion.
//! * [`settle`] — the analytical SETTLE algorithm for rigid three-site water.
//! * [`shake`] — SHAKE and RATTLE, iterative distance constraints.
//! * [`vsite`] — virtual sites: construction and force spreading.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod all;
pub mod gpu;
pub mod lincs;
pub mod settle;
pub mod shake;
pub mod update_groups;
pub mod vsite;

pub use all::{
    ConstraintAlgorithm, ConstraintReport, ConstraintSettings, ConstraintStep, ConstraintVariable,
    Constraints, OtherConstraints,
};
pub use lincs::{
    Lincs, LincsDeviations, LincsOptions, LincsReport, LincsVariable, LincsWarning, RangeSettings,
    constraint_range, count_flexible_constraints,
};
pub use settle::{SettleData, SettleParameters, csettle, settle_proj};
pub use shake::{ShakeData, ShakeOptions, ShakeVariable, constrain_shake, cshake};
pub use vsite::{
    VirtualSites, VsiteVirial, check_vsite_hierarchy, check_vsite_hierarchy_strict,
    count_inter_update_group_sites, count_inter_update_group_sites_exact, count_nonlinear_vsites,
};
