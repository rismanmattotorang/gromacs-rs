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
// To help us fund GROMACS development, we humbly ask that you cite
// the research papers on the package. Check out https://www.gromacs.org.
//
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/fileio/xvgr.cpp @ ee69e670

//! Titles, labels and legends of graph files (`.xvg`) for Grace and xmgr.
//!
//! Upstream starts files with comments that name the program, the time and the version;
//! here the caller gives them. Not ported: the parts that analysis tools use (views, boxes,
//! several graphs, reading).

use gmx_core::{GmxError, GmxResult};

/// Which program the codes are for (`XvgFormat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum XvgFormat {
    /// Numbers only.
    None,
    /// Grace, `-xvg xmgrace`.
    #[default]
    Xmgrace,
    /// xmgr, the predecessor of Grace.
    Xmgr,
}

const SYMBOLS: [(&str, char); 11] = [
    ("beta", 'b'),
    ("chi", 'c'),
    ("delta", 'd'),
    ("eta", 'h'),
    ("lambda", 'l'),
    ("mu", 'm'),
    ("omega", 'w'),
    ("phi", 'f'),
    ("psi", 'y'),
    ("rho", 'r'),
    ("theta", 'q'),
];
/// Size of the buffer of upstream (`STRLEN`).
const MAX_LEN: usize = 4096;

/// `xvgrstr`: text with the escapes of GROMACS (`\s`, `\S`, `\N`, `\4`, `\8` and the names
/// of Greek letters) in the codes of `format`, or in plain text for [`XvgFormat::None`].
///
/// # Errors
/// If the result is longer than upstream's buffer.
pub fn escape(text: &str, format: XvgFormat) -> GmxResult<String> {
    let xmgr = format == XvgFormat::Xmgr;
    let plain = format == XvgFormat::None;
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if out.len() + 6 + 1 >= MAX_LEN {
            return Err(GmxError::InvalidInput("a label of a graph is too long".into()));
        }
        let Some(after) = rest.strip_prefix('\\') else {
            out.push(c);
            rest = &rest[c.len_utf8()..];
            continue;
        };
        rest = after;
        match after.as_bytes().first() {
            Some(&code @ (b's' | b'S' | b'N')) if plain => {
                rest = &after[1..];
                match code {
                    b's' => out.push('_'),
                    b'S' => out.push('^'),
                    _ if !rest.starts_with(' ') => out.push(' '),
                    _ => {}
                }
            }
            Some(b'4' | b'8') if plain => rest = &after[1..],
            Some(&code @ (b's' | b'S' | b'N')) => {
                out.push('\\');
                out.push(char::from(code));
                rest = &after[1..];
            }
            Some(b'4') => {
                out.push_str(if xmgr { "\\4" } else { "\\f{}" });
                rest = &after[1..];
            }
            Some(b'8') => {
                out.push_str(if xmgr { "\\8" } else { "\\x" });
                rest = &after[1..];
            }
            _ => {
                let named = |s: &str| {
                    after
                        .as_bytes()
                        .get(..s.len())
                        .is_some_and(|a| a.eq_ignore_ascii_case(s.as_bytes()))
                };
                if let Some(&(name, letter)) = SYMBOLS.iter().find(|(name, _)| named(name)) {
                    rest = &after[name.len()..];
                    if plain {
                        out.push_str(&after[..name.len()]);
                        if !rest.starts_with(' ') {
                            out.push(' ');
                        }
                        continue;
                    }
                    let upper = after.as_bytes()[0].is_ascii_uppercase();
                    let letter = if upper { letter.to_ascii_uppercase() } else { letter };
                    let (start, end) = if xmgr { ("\\8", "\\4") } else { ("\\x", "\\f{}") };
                    out.push_str(start);
                    out.push(letter);
                    out.push_str(end);
                } else {
                    // An unknown escape stays as it is.
                    out.push('\\');
                }
            }
        }
    }
    Ok(out)
}

/// `xvgr_header` for a graph of one x and any number of y, after the lines of comment that
/// `comment` has.
///
/// # Errors
/// As [`escape`].
pub fn header(
    comment: &str,
    title: &str,
    x_label: &str,
    y_label: &str,
    format: XvgFormat,
) -> GmxResult<String> {
    if format == XvgFormat::None {
        return Ok(String::new());
    }
    let mut s: String = comment.lines().map(|line| format!("# {line}\n")).collect();
    s += &format!("@    title \"{}\"\n", escape(title, format)?);
    s += &format!("@    xaxis  label \"{}\"\n", escape(x_label, format)?);
    s += &format!("@    yaxis  label \"{}\"\n", escape(y_label, format)?);
    s += if format == XvgFormat::Xmgr { "@TYPE nxy\n" } else { "@TYPE xy\n" };
    Ok(s)
}

/// `xvgr_subtitle`.
///
/// # Errors
/// As [`escape`].
pub fn subtitle(text: &str, format: XvgFormat) -> GmxResult<String> {
    if format == XvgFormat::None {
        return Ok(String::new());
    }
    Ok(format!("@ subtitle \"{}\"\n", escape(text, format)?))
}

/// `xvgrLegend`: a name for each column; those without one have an empty string.
///
/// # Errors
/// As [`escape`].
pub fn legend(names: &[String], format: XvgFormat) -> GmxResult<String> {
    if format == XvgFormat::None {
        return Ok(String::new());
    }
    let mut s = String::from(
        "@ view 0.15, 0.15, 0.75, 0.85\n@ legend on\n@ legend box on\n@ legend loctype view\n\
         @ legend 0.78, 0.8\n@ legend length 2\n",
    );
    for (i, name) in names.iter().enumerate().filter(|(_, name)| !name.is_empty()) {
        let name = escape(name, format)?;
        s += &if format == XvgFormat::Xmgr {
            format!("@ legend string {i} \"{name}\"\n")
        } else {
            format!("@ s{i} legend \"{name}\"\n")
        };
    }
    Ok(s)
}
