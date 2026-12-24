// SPDX-License-Identifier: LGPL-2.1-or-later
//! The atom selection language of gromacs-rs (layer L1).
//!
//! The grammar and the vocabulary follow Open-Source PyMOL's selection language, which
//! is what people who look at molecules already know: `name CA`, `resi 10-20`,
//! `byres (chain A within 4 of resn LIG)`. None of PyMOL's code is used; the language is
//! described in its documentation and re-implemented here in Rust, over the ported
//! topology ([`gmx_topology`]) and coordinates of a run. See `docs/gui-spec.md` §4.
//!
//! * [`system`] — the per-atom properties a selection is evaluated over.
//! * [`lex`] — words, numbers and punctuation, each with its position in the text.
//! * [`ast`] — the shape of a parsed selection.
//! * [`mod@parse`] — a Pratt parser over the tokens.
//! * [`eval`] — the evaluator: an expression and a system give a set of atoms.
//! * [`vocabulary`] — every keyword, for completion and for documentation.
//!
//! ```
//! use gmx_select::{System, select};
//!
//! let mut system = System::empty();
//! system.push_atom("CA", "ALA", 1, "C");
//! system.push_atom("OW", "SOL", 2, "O");
//! let chosen = select("polymer and name CA", &system).expect("a valid selection");
//! assert_eq!(chosen.indices(), vec![0]);
//! ```
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ast;
pub mod error;
pub mod eval;
pub mod lex;
pub mod parse;
pub mod system;
pub mod vocabulary;

pub use ast::Expr;
pub use error::{SelectError, SelectResult, Span};
pub use eval::{Selection, evaluate};
pub use parse::parse;
pub use system::System;

/// Parses `text` and evaluates it over `system`.
///
/// # Errors
/// If the text is not a selection, or asks for something the system cannot answer (a
/// distance without coordinates, say).
pub fn select(text: &str, system: &System) -> SelectResult<Selection> {
    evaluate(&parse(text)?, system)
}
