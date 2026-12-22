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
// Ported from: src/gromacs/utility/cstringutil.cpp @ ee69e670
//! Reading fields from a line as `sscanf` does, and the comparison of names.

use gmx_io::ctext::{is_space, scan_float, scan_int, scan_word, skip_space};

/// A `sscanf` call: conversions stop at the first that fails.
#[derive(Debug, Clone)]
pub(crate) struct Scan<'a> {
    rest: &'a [u8],
    count: i32,
    stopped: bool,
    at_end: bool,
}

impl<'a> Scan<'a> {
    pub(crate) fn new(line: &'a [u8]) -> Self {
        Self { rest: line, count: 0, stopped: false, at_end: false }
    }

    fn take<T>(&mut self, convert: impl Fn(&'a [u8]) -> Option<(T, usize)>) -> Option<T> {
        if self.stopped {
            return None;
        }
        let Some((value, used)) = convert(self.rest) else {
            self.stopped = true;
            self.at_end = skip_space(self.rest) == self.rest.len();
            return None;
        };
        self.rest = &self.rest[used..];
        Some(value)
    }

    fn counted<T>(&mut self, value: Option<T>) -> Option<T> {
        self.count += i32::from(value.is_some());
        value
    }

    /// `%s`
    pub(crate) fn word(&mut self) -> Option<String> {
        let word = self.take(|s| scan_word(s, usize::MAX));
        self.counted(word.map(|w| String::from_utf8_lossy(w).into_owned()))
    }

    /// `%d`
    pub(crate) fn int(&mut self) -> Option<i32> {
        let value = self.take(scan_int);
        self.counted(value)
    }

    /// `%lf`
    pub(crate) fn float(&mut self) -> Option<f64> {
        let value = self.take(scan_float);
        self.counted(value)
    }

    /// `%*s`, `n` times
    pub(crate) fn skip_words(mut self, n: usize) -> Self {
        for _ in 0..n {
            self.take(|s| scan_word(s, usize::MAX));
        }
        self
    }

    /// `%lf` for each element of `out`; the others keep their values.
    pub(crate) fn floats(&mut self, out: &mut [f64]) {
        for v in out {
            match self.float() {
                Some(value) => *v = value,
                None => return,
            }
        }
    }

    /// What `sscanf` returns: the number of values, or -1 (`EOF`) if the line ended before
    /// the first.
    pub(crate) fn result(&self) -> i32 {
        if self.count == 0 && self.at_end { -1 } else { self.count }
    }

    /// What has not been read.
    pub(crate) fn rest(&self) -> &'a [u8] {
        self.rest
    }
}

/// Reads words as `std::istringstream >> std::string`.
#[derive(Debug, Clone)]
pub(crate) struct Words<'a> {
    rest: &'a [u8],
    eof: bool,
}

impl<'a> Words<'a> {
    pub(crate) fn new(line: &'a [u8]) -> Self {
        Self { rest: line, eof: false }
    }

    /// Whether a read has reached the end of the line.
    pub(crate) fn eof(&self) -> bool {
        self.eof
    }

    /// The next word. After the end, `None`: the variable read into keeps its value.
    pub(crate) fn next(&mut self) -> Option<&'a [u8]> {
        if self.eof {
            return None;
        }
        let start = skip_space(self.rest);
        let length = self.rest[start..].iter().take_while(|c| !is_space(**c)).count();
        let word = &self.rest[start..start + length];
        self.rest = &self.rest[start + length..];
        self.eof = self.rest.is_empty();
        (length > 0).then_some(word)
    }
}

/// Whether the names are equal without regard to case, `-` and `_`.
pub(crate) fn equal_minimal(a: &str, b: &str) -> bool {
    let normal = |s: &str| -> Vec<u8> {
        s.bytes().filter(|c| !matches!(c, b'-' | b'_')).map(|c| c.to_ascii_uppercase()).collect()
    };
    normal(a) == normal(b)
}

/// `trim`: white space at the beginning, blanks and tabs at the end.
pub(crate) fn trim(s: &[u8]) -> &[u8] {
    let s = &s[skip_space(s)..];
    let end = s.iter().rposition(|c| !matches!(c, b' ' | b'\t')).map_or(0, |n| n + 1);
    &s[..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_are_those_of_sscanf() {
        let mut s = Scan::new(b" CT 12 1.5x");
        assert_eq!((s.word(), s.int(), s.float()), (Some("CT".into()), Some(12), Some(1.5)));
        assert_eq!((s.float(), s.result(), s.rest()), (None, 3, &b"x"[..]));
        let mut s = Scan::new(b"a b ").skip_words(2);
        assert_eq!((s.float(), s.result()), (None, -1));
        let mut s = Scan::new(b"a b c").skip_words(2);
        assert_eq!((s.float(), s.result()), (None, 0));
    }

    #[test]
    fn names_and_blanks() {
        assert!(equal_minimal("Virtual-sites2", "virtual_sites2"));
        assert!(!equal_minimal("bonds", "bond"));
        assert_eq!(trim(b" \x0b a b\t "), b"a b");
        assert_eq!(trim(b"  "), b"");
    }
}
