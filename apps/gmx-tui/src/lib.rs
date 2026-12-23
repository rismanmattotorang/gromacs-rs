// SPDX-License-Identifier: LGPL-2.1-or-later
//! Terminal console for `gmx-control` (SPECS §9.3): a table of jobs, live curves of energy,
//! temperature, pressure and speed, the end of the log, and keys to stop, save and branch runs.
//!
//! [`model`] has what is shown and what keys do, without a terminal; [`view`] draws it. The
//! program feeds the model with answers of the server from threads of its own, so that a slow
//! server does not hold up the keys.

#![forbid(unsafe_code)]

pub mod model;
pub mod view;
