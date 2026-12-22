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
// Ported from: src/gromacs/fileio/readinp.cpp @ ee69e670
//! Files with run parameters (`.mdp`): lines `name = value`, with comments after `;`.
//!
//! Names are compared without regard to case, `-` and `_`. The parameters are asked for one
//! after the other, and the order in which that is done is the order in the file written:
//! [`Mdp::text`] gives the parameters read with the defaults of the others, and the comments
//! that were put between them.
//!
//! # Differences from GROMACS
//! * Text outside comments that is not UTF-8, or has a NUL, is refused. GROMACS keeps the
//!   bytes, and loses what follows a NUL on the line.
//! * GROMACS copies most texts to buffers of 4,096 bytes without looking at their length;
//!   here they have any length.

use std::path::Path;

use gmx_core::{GmxError, GmxResult};
use gmx_io::ctext::{format_general, is_space, strtod, strtol};

use crate::warnings::Warnings;

/// A line of the file, or a parameter asked for that the file does not have.
#[derive(Debug, Clone)]
struct Entry {
    name: String,
    /// `name` as it is compared.
    key: Vec<u8>,
    value: String,
    /// Place in the text written; 0 until the parameter has been asked for.
    order: usize,
    /// Whether the parameter is known.
    known: bool,
    obsolete: bool,
    /// Whether something else writes the parameter.
    written_elsewhere: bool,
    /// Whether the parameter keeps its place in the text although a module reads it.
    keeps_place: bool,
}

/// The parameters of a file.
#[derive(Debug, Clone, Default)]
pub struct Mdp {
    entries: Vec<Entry>,
    asked: usize,
    log: Vec<String>,
}

/// The text that `gmx_strcasecmp_min` compares.
fn key(name: &str) -> Vec<u8> {
    name.bytes().filter(|c| !matches!(c, b'-' | b'_')).map(|c| c.to_ascii_uppercase()).collect()
}

/// `stripString`
pub(crate) fn strip(s: &str) -> &str {
    s.trim_matches(|c: char| u8::try_from(c).is_ok_and(is_space))
}

/// `splitString`: the words of a text.
pub(crate) fn words(s: &str) -> Vec<&str> {
    s.split(|c: char| u8::try_from(c).is_ok_and(is_space)).filter(|w| !w.is_empty()).collect()
}

/// `printf("%-24s")`
fn pad(name: &str) -> String {
    let mut s = name.to_owned();
    s.extend(std::iter::repeat_n(' ', 24usize.saturating_sub(name.len())));
    s
}

/// A line `name = value`.
pub(crate) fn line(name: &str, value: &str) -> String {
    format!("{} = {value}\n", pad(name))
}

/// `printf("%g")`
pub(crate) fn general(v: f64) -> String {
    format_general(v, 6, false)
}

impl Mdp {
    /// `read_inpfile`: reads the lines of a file. Lines that are no parameters are errors,
    /// and so is a parameter given twice; one without a value is ignored. The position of
    /// `w` is then the line after the last.
    ///
    /// # Errors
    /// The text is not UTF-8, or has a NUL, outside comments.
    pub fn read(text: &[u8], file: &Path, w: &mut Warnings) -> GmxResult<Self> {
        let mut mdp = Self::default();
        let mut number = 0;
        let end = text.strip_suffix(b"\n").unwrap_or(text);
        if !text.is_empty() {
            for bytes in end.split(|c| *c == b'\n') {
                number += 1;
                w.set_position(file, Some(number));
                mdp.read_line(bytes, w)?;
            }
        }
        w.set_position(file, Some(number + 1));
        Ok(mdp)
    }

    fn read_line(&mut self, bytes: &[u8], w: &mut Warnings) -> GmxResult<()> {
        let bytes = bytes.split(|c| *c == b';').next().unwrap_or_default();
        let line = match std::str::from_utf8(bytes) {
            Ok(line) if !line.contains('\0') => line.trim_end_matches([' ', '\t', '\r']),
            _ => return Err(w.end("The text of an .mdp parameter is not UTF-8")),
        };
        if line.is_empty() {
            return Ok(());
        }
        let Some((name, value)) = line.split_once('=') else {
            w.error(format!(
                "No '=' to separate .mdp parameter key and value was found on line:\n'{line}'"
            ));
            return Ok(());
        };
        let (name, value) = (strip(name), strip(value));
        match (name.is_empty(), value.is_empty()) {
            (true, true) => {
                w.error(format!("No .mdp parameter name or value was found on line:\n'{line}'"))
            }
            (true, false) => w.error(format!(
                "No .mdp parameter name was found on the left-hand side of '=' on line:\n'{line}'"
            )),
            (false, true) => {}
            (false, false) => {
                if self.find(name).is_some() {
                    w.error(format!("Parameter \"{name}\" doubly defined\n"));
                } else {
                    self.add(name, value);
                }
            }
        }
        Ok(())
    }

    fn add(&mut self, name: &str, value: &str) {
        self.entries.push(Entry {
            name: name.to_owned(),
            key: key(name),
            value: value.to_owned(),
            order: 0,
            known: false,
            obsolete: false,
            written_elsewhere: false,
            keeps_place: false,
        });
    }

    /// `search_einp`
    fn find(&self, name: &str) -> Option<usize> {
        let key = key(name);
        self.entries.iter().position(|e| e.key == key)
    }

    /// `replace_inp_entry` without a new name: a parameter that no longer has a meaning.
    pub fn ignore(&mut self, name: &str) {
        if let Some(i) = self.find(name) {
            self.log.push(format!("Ignoring obsolete mdp entry '{}'", self.entries[i].name));
            self.entries[i].obsolete = true;
        }
    }

    /// `replace_inp_entry`: a parameter that has a new name.
    ///
    /// # Errors
    /// Both names are given.
    pub fn rename(&mut self, old: &str, new: &str, w: &Warnings) -> GmxResult<()> {
        if let Some(i) = self.find(old) {
            let name = &self.entries[i].name;
            self.log.push(format!("Replacing old mdp entry '{name}' by '{new}'"));
            if let Some(other) = self.find(new) {
                return Err(w.end(format!(
                    "A parameter is present with both the old name '{name}' and the new name \
                     '{}'.",
                    self.entries[other].name
                )));
            }
            new.clone_into(&mut self.entries[i].name);
            self.entries[i].key = key(new);
        }
        Ok(())
    }

    /// What was ignored or renamed.
    #[must_use]
    pub fn log(&self) -> &[String] {
        &self.log
    }

    fn next_place(&mut self) -> usize {
        self.asked += 1;
        self.asked
    }

    /// `get_einp`: the parameter, and whether the file has it. It takes the next place in the
    /// text written.
    fn ask(&mut self, name: &str) -> (usize, bool) {
        let found = self.find(name);
        let i = found.unwrap_or_else(|| {
            self.add(name, "");
            self.entries.len() - 1
        });
        self.entries[i].order = self.next_place();
        self.entries[i].known = true;
        (i, found.is_some())
    }

    /// The value in the file; without one, `default` is written.
    fn value(&mut self, name: &str, default: impl FnOnce() -> String) -> Option<usize> {
        let (i, found) = self.ask(name);
        if !found {
            self.entries[i].value = default();
        }
        found.then_some(i)
    }

    fn not_a(&self, i: usize, what: &str, w: &mut Warnings) {
        let e = &self.entries[i];
        w.error(format!(
            "Right hand side '{}' for parameter '{}' in parameter file is not {what} value\n",
            e.value, e.name
        ));
    }

    /// `get_eint64`: an integer. After an error the digits before it count.
    pub fn int64(&mut self, name: &str, default: i64, w: &mut Warnings) -> i64 {
        let Some(i) = self.value(name, || default.to_string()) else {
            return default;
        };
        let (value, used) = strtol(self.entries[i].value.as_bytes());
        if used < self.entries[i].value.len() {
            self.not_a(i, "an integer", w);
        }
        value
    }

    /// `get_eint`: an integer, of which the 32 lowest bits count.
    #[allow(clippy::cast_possible_truncation)] // as upstream
    pub fn int(&mut self, name: &str, default: i32, w: &mut Warnings) -> i32 {
        self.int64(name, i64::from(default), w) as i32
    }

    /// `get_ereal`: a number.
    pub fn float(&mut self, name: &str, default: f64, w: &mut Warnings) -> f64 {
        let Some(i) = self.value(name, || general(default)) else {
            return default;
        };
        let (value, used) = strtod(self.entries[i].value.as_bytes()).unwrap_or((0.0, 0));
        if used < self.entries[i].value.len() {
            self.not_a(i, "a real", w);
        }
        value
    }

    /// [`Mdp::float`] in single precision.
    #[allow(clippy::cast_possible_truncation)] // as upstream
    pub fn real(&mut self, name: &str, default: f64, w: &mut Warnings) -> f32 {
        self.float(name, default, w) as f32
    }

    /// `get_estr`: a text, by default an empty one.
    pub fn text_value(&mut self, name: &str, default: &str) -> String {
        match self.value(name, || default.to_owned()) {
            Some(i) => self.entries[i].value.clone(),
            None => default.to_owned(),
        }
    }

    /// `getEnum`: the number of the name given among `names`; `default` is the number of the
    /// default, which is also used after an error.
    pub fn choice(&mut self, name: &str, names: &[&str], default: usize, w: &mut Warnings) -> i32 {
        let default_name = names.get(default).copied().unwrap_or_default();
        let mut chosen = default;
        if let Some(i) = self.value(name, || default_name.to_owned()) {
            let given = key(&self.entries[i].value);
            if let Some(n) = names.iter().position(|n| key(n) == given) {
                chosen = n;
            } else {
                // The two functions for this in GROMACS differ in a comma.
                let old = ["pbc", "implicit-solvent", "constraints", "adress"].contains(&name)
                    || name.starts_with("couple-lambda");
                let mut message = format!(
                    "Invalid enum '{}' for variable {name}, using '{default_name}'\nNext time{} \
                     use one of:",
                    self.entries[i].value,
                    if old { "" } else { "," }
                );
                for n in names {
                    message += &format!(" '{n}'");
                }
                w.error(message);
                default_name.clone_into(&mut self.entries[i].value);
            }
        }
        i32::try_from(chosen).unwrap_or_default()
    }

    /// [`Mdp::choice`] of `no` and `yes`.
    pub fn yes(&mut self, name: &str, w: &mut Warnings) -> bool {
        self.choice(name, &["no", "yes"], 0, w) != 0
    }

    /// `printStringNewline`: a comment after an empty line.
    pub fn section(&mut self, line: &str) {
        self.ask(&format!("\n; {line}"));
    }

    /// `printStringNoNewline`: a comment.
    pub fn comment(&mut self, line: &str) {
        self.ask(&format!("; {line}"));
    }

    /// `create_*_output_placeholder`: gives a parameter that a module reads its place.
    pub(crate) fn place(&mut self, name: &str, default: &str) {
        let (i, found) = self.ask(name);
        if !found {
            default.clone_into(&mut self.entries[i].value);
        }
        self.entries[i].keeps_place = true;
    }

    /// `mark_einp_set`: a parameter that a module reads. Unless it has been given a place, the
    /// module writes it.
    pub(crate) fn mark_known(&mut self, name: &str) {
        if let Some(i) = self.find(name) {
            self.entries[i].known = true;
            if !self.entries[i].keeps_place {
                self.entries[i].written_elsewhere = true;
            }
        }
    }

    /// Sets the text written for a parameter.
    pub(crate) fn set(&mut self, name: &str, value: String) {
        if let Some(i) = self.find(name) {
            self.entries[i].value = value;
        }
    }

    /// The number of a parameter and its text, if the file has it or it has been asked for.
    pub(crate) fn given(&self, name: &str) -> Option<(usize, &str)> {
        self.find(name).map(|i| (i, self.entries[i].value.as_str()))
    }

    /// The name of a parameter as the file has it.
    pub(crate) fn name(&self, number: usize) -> &str {
        self.entries.get(number).map_or("", |e| &e.name)
    }

    /// `write_inpfile`: the text with all parameters asked for, without the header. Parameters
    /// that nothing has asked for give a warning.
    ///
    /// # Errors
    /// There have been errors.
    pub fn text(&self, w: &mut Warnings) -> GmxResult<String> {
        let mut entries: Vec<&Entry> = self.entries.iter().collect();
        entries.sort_by_key(|e| if e.known { e.order } else { usize::MAX });
        let mut text = String::new();
        for e in entries {
            if e.written_elsewhere {
                continue;
            }
            if !e.known {
                if !e.obsolete {
                    w.warning(format!("Unknown left-hand '{}' in parameter file\n", e.name));
                }
            } else if e.name.starts_with(';') || e.name.starts_with("\n;") {
                text += &pad(&e.name);
                text.push('\n');
            } else {
                text += &line(&e.name, &e.value);
            }
        }
        w.check(usize::MAX)?;
        Ok(text)
    }
}

/// `fromString<int>` etc.: a whole word as a number.
pub(crate) trait FromWord: Sized {
    /// # Errors
    /// The word is not a number, or outside the range.
    fn from_word(word: &str) -> GmxResult<Self>;
}

fn invalid(word: &str, why: &str) -> GmxError {
    GmxError::InvalidInput(format!("Invalid value: '{word}'; {why}"))
}

impl FromWord for i64 {
    fn from_word(word: &str) -> GmxResult<Self> {
        let (value, used) = strtol(word.as_bytes());
        if (value == Self::MAX || value == Self::MIN) && word[..used].parse::<Self>().is_err() {
            return Err(invalid(word, "it causes an integer overflow"));
        }
        if word.is_empty() || used < word.len() {
            return Err(invalid(word, "expected an integer"));
        }
        Ok(value)
    }
}

impl FromWord for i32 {
    fn from_word(word: &str) -> GmxResult<Self> {
        let value = i64::from_word(word)?;
        Self::try_from(value).map_err(|_| invalid(word, "it causes an integer overflow"))
    }
}

impl FromWord for f32 {
    /// A number is read in double precision; its rounding to zero is no error.
    #[allow(clippy::cast_possible_truncation)]
    fn from_word(word: &str) -> GmxResult<Self> {
        let (value, used) = strtod(word.as_bytes()).unwrap_or((0.0, 0));
        let largest = f64::from(Self::MAX);
        let digits = word[..used].split(['e', 'E', 'p', 'P']).next().unwrap_or_default();
        let hex = digits.contains(['x', 'X']);
        let nonzero = digits
            .bytes()
            .any(|c| matches!(c, b'1'..=b'9') || hex && c.is_ascii_hexdigit() && c != b'0');
        // `strtod` sets `ERANGE` for a result that is subnormal and inexact, or zero.
        let underflow = value.abs() < f64::MIN_POSITIVE && nonzero;
        if underflow || value < -largest || value > largest {
            return Err(invalid(word, "it causes an overflow/underflow"));
        }
        if word.is_empty() || used < word.len() {
            return Err(invalid(word, "expected a number"));
        }
        Ok(value as Self)
    }
}

impl FromWord for bool {
    fn from_word(word: &str) -> GmxResult<Self> {
        let is = |names: [&str; 3]| names.iter().any(|n| word.eq_ignore_ascii_case(n));
        if is(["1", "yes", "true"]) {
            return Ok(true);
        }
        if is(["0", "no", "false"]) {
            return Ok(false);
        }
        Err(GmxError::InvalidInput(format!(
            "Invalid value: '{word}'; supported values are: 1, 0, yes, no, true, false"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::warnings::Severity;

    fn read(text: &str) -> (Mdp, Warnings) {
        let mut w = Warnings::new(true);
        let mdp = Mdp::read(text.as_bytes(), Path::new("a.mdp"), &mut w);
        (mdp.unwrap_or_default(), w)
    }

    #[test]
    fn lines_are_read() {
        let (mut mdp, mut w) =
            read("ns_type = x ; c\n\n define = -DA=B -DC\r\nref-t=\nAb-c = 0x1p2\n");
        assert_eq!(w.messages(), []);
        assert_eq!(mdp.text_value("define", ""), "-DA=B -DC");
        assert_eq!(mdp.text_value("ref_t", "none"), "none");
        assert!((mdp.real("a_BC", 1.0, &mut w) - 4.0).abs() < f32::EPSILON);
        assert_eq!(mdp.int("n", 7, &mut w), 7);
        mdp.section("S");
        mdp.ignore("ns-type");
        let text = mdp.text(&mut w).unwrap_or_default();
        let blanks = " ".repeat(20);
        let expected = format!(
            "{} = -DA=B -DC\n{} = none\nAb-c{blanks} = 0x1p2\n{} = 7\n\n; S{blanks}\n",
            pad("define"),
            pad("ref_t"),
            pad("n")
        );
        assert_eq!(text, expected);
        assert_eq!(w.messages(), []);
    }

    #[test]
    fn mistakes_are_counted() {
        let (mut mdp, mut w) = read("a\n = \n = 2\nb = 1\nB- = 2\nc = 1.5\nd = no\ne=Yess\nf=1\n");
        assert_eq!(w.count(Severity::Error), 4);
        assert_eq!(w.messages()[3].line, Some(5));
        assert_eq!((mdp.int("c", 3, &mut w), w.count(Severity::Error)), (1, 5));
        assert!(!mdp.yes("d", &mut w) && !mdp.yes("e", &mut w));
        assert_eq!(w.count(Severity::Error), 6);
        assert_eq!(w.messages()[5].line, Some(10));
        assert!(mdp.rename("f", "g", &w).is_ok() && mdp.rename("g", "c", &w).is_err());
        assert!(mdp.text(&mut w).is_err());
        assert_eq!(w.count(Severity::Warning), 2);
        assert!(Mdp::read(b"a = \xff", Path::new("a"), &mut w).is_err());
        assert!(Mdp::read(b"a = 1 ; \xff", Path::new("a"), &mut w).is_ok());
    }

    #[test]
    fn words_are_numbers() {
        assert!(matches!(i32::from_word("2147483647"), Ok(i32::MAX)));
        assert!(i32::from_word("2147483648").is_err() && i32::from_word("1.0").is_err());
        assert!(matches!(i64::from_word("9223372036854775807"), Ok(i64::MAX)));
        assert!(i64::from_word("9223372036854775808").is_err());
        assert!(f32::from_word("1e39").is_err() && f32::from_word("1e-320").is_err());
        assert!(f32::from_word("0e-999").is_ok() && f32::from_word("1e-60").is_ok());
        assert!(f32::from_word("1 2").is_err() && f32::from_word("").is_err());
        assert!(matches!(bool::from_word("YES"), Ok(true)) && bool::from_word("on").is_err());
    }
}
