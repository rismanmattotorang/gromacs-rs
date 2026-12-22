// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package.
//
// Copyright 1991- The GROMACS Authors
// and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
// Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
//
// GROMACS is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public License
// as published by the Free Software Foundation; either version 2.1
// of the License, or (at your option) any later version.
//
// GROMACS is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with GROMACS; if not, see
// https://www.gnu.org/licenses, or write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
//
// If you want to redistribute modifications to GROMACS, please
// consider that scientific software is very special. Version
// control is crucial - bugs must be traceable. We will be happy to
// consider code for inclusion in the official distribution, but
// derived work must not be called official GROMACS. Details are found
// in the README & COPYING files - if they are missing, get the
// official version at https://www.gromacs.org.
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/fileio/warninp.cpp @ ee69e670
//! Notes, warnings and errors on input files, collected with their place in the files.
//!
//! Upstream prints each message and counts it; the port keeps the messages for the caller
//! to print. What ends the program upstream is an `Err` in the port.

use std::path::{Path, PathBuf};

use gmx_core::{GmxError, GmxResult};

/// How serious a message is (`WarningType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    /// Something to be aware of.
    Note,
    /// Probably a mistake; too many of them end the program.
    Warning,
    /// A mistake.
    Error,
}

/// One message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// How serious it is.
    pub severity: Severity,
    /// The input file, if known.
    pub file: Option<PathBuf>,
    /// The line in the file, if known.
    pub line: Option<usize>,
    /// The text.
    pub text: String,
}

/// The messages so far (`WarningHandler`).
#[derive(Debug, Clone, Default)]
pub struct Warnings {
    messages: Vec<Message>,
    file: Option<PathBuf>,
    line: Option<usize>,
    warnings_are_errors: bool,
}

impl Warnings {
    /// Without messages. With `allow_warnings` false, warnings count as errors.
    #[must_use]
    pub fn new(allow_warnings: bool) -> Self {
        Self { warnings_are_errors: !allow_warnings, ..Self::default() }
    }

    /// The place that the messages from here on refer to (`setFileAndLineNumber`).
    pub fn set_position(&mut self, file: &Path, line: Option<usize>) {
        self.file = Some(file.to_path_buf());
        self.line = line;
    }

    /// No line for the messages from here on (`setFileAndLineNumber` without a file).
    pub(crate) fn clear_line(&mut self) {
        self.line = None;
    }

    fn add(&mut self, severity: Severity, text: String) {
        self.messages.push(Message { severity, file: self.file.clone(), line: self.line, text });
    }

    /// Adds a note.
    pub fn note(&mut self, text: impl Into<String>) {
        self.add(Severity::Note, text.into());
    }

    /// Adds a warning.
    pub fn warning(&mut self, text: impl Into<String>) {
        let severity = if self.warnings_are_errors { Severity::Error } else { Severity::Warning };
        self.add(severity, text.into());
    }

    /// Adds an error; reading goes on.
    pub fn error(&mut self, text: impl Into<String>) {
        self.add(Severity::Error, text.into());
    }

    /// Adds an error and gives it to return with (`warning_error_and_exit`).
    pub fn fatal(&mut self, text: impl Into<String>) -> GmxError {
        let text = text.into();
        self.error(text.clone());
        self.end(text)
    }

    /// An error with the place to return with, that is not among the messages (`gmx_fatal`).
    #[must_use]
    pub fn end(&self, text: impl Into<String>) -> GmxError {
        let place = match (&self.file, self.line) {
            (Some(f), Some(l)) => format!(" [file {}, line {l}]", f.display()),
            (Some(f), None) => format!(" [file {}]", f.display()),
            _ => String::new(),
        };
        GmxError::InvalidInput(text.into() + &place)
    }

    /// The warning `too_few`.
    pub(crate) fn too_few(&mut self) {
        self.warning("Too few parameters on line");
    }

    /// The warning `incorrect_n_param`.
    pub(crate) fn incorrect_number(&mut self) {
        self.warning("Incorrect number of parameters on line");
    }

    /// All messages in the order in which they came.
    #[must_use]
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// The number of messages of a severity.
    #[must_use]
    pub fn count(&self, severity: Severity) -> usize {
        self.messages.iter().filter(|m| m.severity == severity).count()
    }

    /// Whether to go on after reading (`check_warning_error`, `done_warning`).
    ///
    /// # Errors
    /// [`GmxError::InvalidInput`] if there was an error, or more than `max_warnings` warnings.
    pub fn check(&self, max_warnings: usize) -> GmxResult<()> {
        let errors = self.count(Severity::Error);
        let warnings = self.count(Severity::Warning);
        if errors > 0 {
            let (verb, plural) = if errors == 1 { ("was", "") } else { ("were", "s") };
            return Err(GmxError::InvalidInput(format!(
                "There {verb} {errors} error{plural} in input file(s)"
            )));
        }
        if warnings > max_warnings {
            return Err(GmxError::InvalidInput(format!(
                "Too many warnings ({warnings}).\nIf you are sure all warnings are harmless, use \
                 the -maxwarn option."
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_are_counted() {
        let mut w = Warnings::new(true);
        w.note("a");
        w.warning("b");
        assert!(w.check(1).is_ok() && w.check(0).is_err());
        w.set_position(Path::new("x.top"), Some(3));
        assert_eq!(w.fatal("c").message(), "c [file x.top, line 3]");
        assert!(w.check(9).is_err());
        assert_eq!(w.count(Severity::Error), 1);
        let mut w = Warnings::new(false);
        w.warning("b");
        assert_eq!(w.messages()[0].severity, Severity::Error);
    }
}
