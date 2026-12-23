// SPDX-License-Identifier: LGPL-2.1-or-later
//! What goes wrong in a selection, and where in the text it went wrong.

use core::fmt;
use core::ops::Range;

/// Where something is in the selection text, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    /// First byte.
    pub start: usize,
    /// One past the last byte.
    pub end: usize,
}

impl Span {
    /// A span over `range`.
    #[must_use]
    pub fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// The text this span covers, when it is inside `text`.
    #[must_use]
    pub fn of<'a>(&self, text: &'a str) -> &'a str {
        text.get(self.start..self.end).unwrap_or("")
    }

    /// The span as a range.
    #[must_use]
    pub fn range(&self) -> Range<usize> {
        self.start..self.end
    }
}

/// A selection that could not be read or could not be answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectError {
    /// What is wrong, in a sentence.
    pub message: String,
    /// Where in the text it is wrong.
    pub span: Span,
}

impl SelectError {
    /// An error over `span`.
    #[must_use]
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self { message: message.into(), span }
    }

    /// The message with a caret line under the offending text, for a terminal.
    #[must_use]
    pub fn report(&self, text: &str) -> String {
        let start = self.span.start.min(text.len());
        let end = self.span.end.clamp(start, text.len());
        let width = text[start..end].chars().count().max(1);
        let column = text[..start].chars().count();
        format!("{}\n  {}\n  {}{}", self.message, text, " ".repeat(column), "^".repeat(width))
    }
}

impl fmt::Display for SelectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (at {}..{})", self.message, self.span.start, self.span.end)
    }
}

impl core::error::Error for SelectError {}

/// The result of reading or answering a selection.
pub type SelectResult<T> = Result<T, SelectError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_points_at_the_word_that_is_wrong() {
        let text = "name CA and wibble";
        let error = SelectError::new("there is no selector `wibble`", Span::new(12, 18));
        let report = error.report(text);
        let lines: Vec<&str> = report.lines().collect();
        assert_eq!(lines[1], "  name CA and wibble");
        assert_eq!(lines[2], "              ^^^^^^");
    }
}
