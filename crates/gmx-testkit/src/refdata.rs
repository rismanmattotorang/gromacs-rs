// SPDX-License-Identifier: LGPL-2.1-or-later
//! Reader for the XML reference data of the GROMACS test suite.
//!
//! The files are flat enough that no XML parser is needed: a sequence is a list of
//! `<UInt64>`, `<Int>`, `<Real>` or `<Vector>` elements after a `Length` entry. Copies of
//! the upstream files live under `tests/refdata/` in the repository.

use std::path::{Path, PathBuf};

use gmx_core::{GmxError, GmxResult};

/// Path of a file under the repository's `tests/refdata` directory.
#[must_use]
pub fn path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/refdata").join(relative)
}

fn read(relative: &str) -> GmxResult<String> {
    let p = path(relative);
    std::fs::read_to_string(&p).map_err(|e| GmxError::FileIo(format!("{}: {e}", p.display())))
}

/// Text content of every `<tag ...>text</tag>` element, in document order, skipping
/// elements whose `Name` attribute is `Length`.
fn elements(xml: &str, tag: &str) -> Vec<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find(&open) {
        let after = &rest[start + open.len()..];
        // Reject longer tag names with the same prefix, such as <Int64> for <Int>.
        let boundary = after.chars().next();
        let Some(gt) = after.find('>') else { break };
        let Some(end) = after.find(&close) else { break };
        if matches!(boundary, Some('>' | ' '))
            && gt < end
            && !after[..gt].contains("Name=\"Length\"")
        {
            out.push(after[gt + 1..end].trim().to_owned());
        }
        rest = &after[gt + 1..];
    }
    out
}

fn parse<T: std::str::FromStr>(relative: &str, tag: &str) -> GmxResult<Vec<T>> {
    let xml = read(relative)?;
    elements(&xml, tag)
        .iter()
        .map(|s| {
            s.parse::<T>().map_err(|_| {
                GmxError::InvalidInput(format!("{relative}: cannot parse <{tag}> {s:?}"))
            })
        })
        .collect()
}

/// All `<UInt64>` values of a file.
///
/// # Errors
/// [`GmxError::FileIo`] or [`GmxError::InvalidInput`].
pub fn u64s(relative: &str) -> GmxResult<Vec<u64>> {
    parse(relative, "UInt64")
}

/// All `<Int>` values of a file, without `Length` entries.
///
/// # Errors
/// [`GmxError::FileIo`] or [`GmxError::InvalidInput`].
pub fn ints(relative: &str) -> GmxResult<Vec<i64>> {
    parse(relative, "Int")
}

/// All `<Real>` values of a file (vector components appear in X, Y, Z order).
///
/// # Errors
/// [`GmxError::FileIo`] or [`GmxError::InvalidInput`].
pub fn reals(relative: &str) -> GmxResult<Vec<f64>> {
    parse(relative, "Real")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_values_and_skips_length() {
        let xml = r#"<Sequence Name="S"><Int Name="Length">2</Int>
            <UInt64>7</UInt64><UInt64>18446744073709551615</UInt64>
            <Int>-3</Int><Vector><Real Name="X">1.5</Real><Real Name="Y">-2</Real></Vector></Sequence>"#;
        assert_eq!(elements(xml, "UInt64"), ["7", "18446744073709551615"]);
        assert_eq!(elements(xml, "Int"), ["-3"]);
        assert_eq!(elements(xml, "Real"), ["1.5", "-2"]);
    }
}
