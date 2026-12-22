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
// Ported from: src/gromacs/gmxpreprocess/gmxcpp.cpp @ ee69e670
//! The preprocessor of topology files: `#include`, `#define`, `#undef`, `#ifdef`,
//! `#ifndef`, `#else` and `#endif`, and the replacement of macros in the other lines.
//!
//! It is not the C preprocessor, and the port keeps the differences:
//! * Macros are replaced one after the other, in the order in which they were first
//!   defined and once each. A replacement can bring in the name of a later macro, which is
//!   then replaced, but not that of an earlier one.
//! * The value of a macro is the rest of its line, comments included.
//! * A macro without a value is not replaced.
//! * The search for a name goes on right after a match that was only the beginning of a
//!   longer word, and takes that place for the beginning of a word: with `A` defined as
//!   `x`, `AA` becomes `Ax`.
//! * Each file has its own conditions. One that is open at the end of an included file ends
//!   there, without an error.
//!
//! Upstream changes its working directory to that of each file it reads, so that relative
//! names, those of the `-I` options included, are relative to the file with the
//! `#include`. The port follows the directories without changing that of the process.
//!
//! Where GROMACS has no defined result the port reports an error: `-D=value`, a macro
//! without a name (endless loop), files that include each other without end (until no file
//! can be opened), and a line that outgrows its buffer (abort).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use gmx_core::{GmxError, GmxResult};
use gmx_io::ctext::{is_space, lines, skip_space};

/// Size of the line buffer of upstream's callers (`STRLEN`).
const LINE_SIZE: usize = 4096;
/// The number of nested files at which the port gives up.
const MAX_DEPTH: usize = 200;

/// State of an `#ifdef`, `#ifndef` or `#else`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Condition {
    True,
    False,
    /// Inside a part that is left out.
    Ignore,
}

#[derive(Debug)]
struct Define {
    name: Vec<u8>,
    value: Vec<u8>,
}

/// A file being read.
#[derive(Debug)]
struct OpenFile {
    text: Vec<u8>,
    position: usize,
    /// The directory that relative names refer to; empty for that of the process.
    directory: PathBuf,
    name: PathBuf,
    line: Vec<u8>,
    line_number: usize,
    conditions: Vec<Condition>,
}

/// Reads a topology file and the files it includes, line by line (`CPreProcessor`).
#[derive(Debug)]
pub struct Preprocessor {
    defines: Vec<Define>,
    includes: Vec<PathBuf>,
    library: Vec<PathBuf>,
    unused: BTreeSet<Vec<u8>>,
    /// The file being read is the last one; each includes the next.
    files: Vec<OpenFile>,
    /// The last line that was read, if it was not returned.
    skipped: Option<Vec<u8>>,
}

fn is_word_end(c: Option<&u8>) -> bool {
    !c.is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
}

/// Position of `word` in `text` where it is not part of a longer word (`strstrw`).
fn find_word(text: &[u8], word: &[u8]) -> Option<usize> {
    let mut from = 0;
    loop {
        let at =
            (from..text.len()).find(|i| text[*i] == word[0] && text[*i..].starts_with(word))?;
        if is_word_end(text.get(at + word.len())) && (at == from || is_word_end(text.get(at - 1))) {
            return Some(at);
        }
        from = at + word.len();
    }
}

/// Splits at the first white space, and leaves out all the white space there.
fn split_word(s: &[u8]) -> (&[u8], &[u8]) {
    let (word, rest) = s.split_at(s.iter().take_while(|c| !is_space(**c)).count());
    (word, &rest[skip_space(rest)..])
}

/// The name of a directive and the rest of its line without trailing white space.
fn find_directive(line: &[u8]) -> Option<(&[u8], &[u8])> {
    let after_hash = line[skip_space(line)..].strip_prefix(b"#")?;
    let (name, mut value) = split_word(&after_hash[skip_space(after_hash)..]);
    while let Some((last, rest)) = value.split_last()
        && is_space(*last)
    {
        value = rest;
    }
    Some((name, value))
}

/// The file name of an `#include`: from the first delimiter to the next one, or to the end.
fn include_name(value: &[u8]) -> &[u8] {
    let name = &value[1..];
    let end = name.iter().position(|c| matches!(c, b'"' | b'<' | b'>'));
    &name[..end.unwrap_or(name.len())]
}

fn bytes_to_path(bytes: &[u8]) -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        PathBuf::from(std::ffi::OsStr::from_bytes(bytes))
    }
    #[cfg(not(unix))]
    PathBuf::from(String::from_utf8_lossy(bytes).into_owned())
}

impl Preprocessor {
    /// Opens a file. Of the options, `-Idirectory`, `-Dname` and `-Dname=value` are used.
    /// Files are looked for in the current directory, the directories given with `-I`, and
    /// then in those of `library`.
    ///
    /// # Errors
    /// [`GmxError::FileIo`] if the file is not found or cannot be read;
    /// [`GmxError::InvalidInput`] for `-I` without a directory and `-D=value`.
    pub fn open<S: AsRef<str>>(path: &Path, options: &[S], library: &[PathBuf]) -> GmxResult<Self> {
        let mut this = Self {
            defines: Vec::new(),
            includes: Vec::new(),
            library: library.to_vec(),
            unused: BTreeSet::new(),
            files: Vec::new(),
            skipped: None,
        };
        for option in options {
            let option = option.as_ref();
            if let Some(directory) = option.strip_prefix("-I") {
                if directory.is_empty() {
                    return Err(GmxError::InvalidInput("-I needs a directory".to_owned()));
                }
                let directory = PathBuf::from(directory);
                if !this.includes.iter().any(|i| i.as_os_str() == directory.as_os_str()) {
                    this.includes.push(directory);
                }
            } else if let Some(define) = option.strip_prefix("-D") {
                let (name, value) = define.split_once('=').unwrap_or((define, ""));
                // Without a value it is never looked for.
                if name.is_empty() && !value.is_empty() {
                    return Err(GmxError::InvalidInput(format!(
                        "The option '{option}' defines a macro without a name"
                    )));
                }
                this.add_define(name.as_bytes(), value.as_bytes());
                this.unused.insert(name.as_bytes().to_vec());
            }
        }
        let file = this.open_file(path)?;
        this.files.push(file);
        Ok(this)
    }

    /// Opens a file from the directory of the file being read.
    fn open_file(&self, path: &Path) -> GmxResult<OpenFile> {
        let current = self.files.last().map(|f| f.directory.clone()).unwrap_or_default();
        let found = std::iter::once(PathBuf::new())
            .chain(self.includes.iter().cloned())
            .chain(self.library.iter().cloned())
            .map(|directory| current.join(directory).join(path))
            .find(|p| !path.as_os_str().is_empty() && p.exists())
            .ok_or_else(|| {
                GmxError::FileIo(format!("Topology include file \"{}\" not found", path.display()))
            })?;
        let text = std::fs::read(&found)
            .map_err(|e| GmxError::FileIo(format!("Cannot read {}: {e}", found.display())))?;
        Ok(OpenFile {
            text,
            position: 0,
            directory: found.parent().map(Path::to_path_buf).unwrap_or_default(),
            name: found.file_name().map(PathBuf::from).unwrap_or_default(),
            line: Vec::new(),
            line_number: 0,
            conditions: Vec::new(),
        })
    }

    fn add_define(&mut self, name: &[u8], value: &[u8]) {
        match self.defines.iter_mut().find(|d| d.name == name) {
            Some(define) => define.value = value.to_vec(),
            None => self.defines.push(Define { name: name.to_vec(), value: value.to_vec() }),
        }
    }

    /// The next line of the topology with macros replaced: no directive, and not left out
    /// by a condition. `None` at the end of the file (`cpp_read_line`).
    ///
    /// # Errors
    /// [`GmxError::InvalidInput`] for an unknown or malformed directive or a line that is too
    /// long; [`GmxError::FileIo`] if an included file is not found.
    pub fn next_line(&mut self) -> GmxResult<Option<Vec<u8>>> {
        loop {
            let Some(file) = self.files.last_mut() else {
                return Ok(None);
            };
            let rest = &file.text[file.position..];
            let Some(line) = lines(rest, LINE_SIZE - 1).next() else {
                if self.files.len() == 1 {
                    return Ok(None);
                }
                self.files.pop();
                continue;
            };
            let line = line.map(<[u8]>::to_vec);
            file.position += rest.iter().position(|c| *c == b'\n').map_or(rest.len(), |n| n + 1);
            file.line_number += 1;
            let Some(line) = line else {
                return Err(self.error("Line too long, or with a NUL character"));
            };
            file.line.clone_from(&line);
            self.skipped = Some(line.clone());
            let left_out = file.conditions.last().is_some_and(|c| *c != Condition::True);
            if let Some((name, value)) = find_directive(&line) {
                self.process_directive(name, value, left_out)?;
            } else if !left_out {
                self.skipped = None;
                return self.replace_macros(line).map(Some);
            }
        }
    }

    /// The last line of the text if it was not returned by [`next_line`](Self::next_line): a
    /// directive, or a line that a condition leaves out.
    pub(crate) fn take_skipped(&mut self) -> Option<Vec<u8>> {
        self.skipped.take()
    }

    fn replace_macros(&mut self, mut line: Vec<u8>) -> GmxResult<Vec<u8>> {
        for define in self.defines.iter().filter(|d| !d.value.is_empty()) {
            let mut rest = line.as_slice();
            let mut replaced = Vec::new();
            while let Some(at) = find_word(rest, &define.name) {
                replaced.extend_from_slice(&rest[..at]);
                replaced.extend_from_slice(&define.value);
                rest = &rest[at + define.name.len()..];
            }
            if rest.len() == line.len() {
                continue;
            }
            replaced.extend_from_slice(rest);
            self.unused.remove(&define.name);
            if replaced.len() >= LINE_SIZE {
                return Err(self.error("Line too long after the replacement of macros"));
            }
            line = replaced;
        }
        Ok(line)
    }

    fn process_directive(&mut self, name: &[u8], value: &[u8], left_out: bool) -> GmxResult<()> {
        let syntax = "Syntax error";
        let defined = self.defines.iter().position(|d| d.name == value);
        let Some(file) = self.files.last_mut() else {
            return Ok(());
        };
        let conditions = &mut file.conditions;
        match name {
            b"ifdef" | b"ifndef" if left_out => conditions.push(Condition::Ignore),
            b"ifdef" | b"ifndef" => {
                if value.is_empty() {
                    return Err(self.error(syntax));
                }
                let holds = defined.is_some() == (name == b"ifdef");
                conditions.push(if holds { Condition::True } else { Condition::False });
                if defined.is_some() {
                    self.unused.remove(value);
                }
            }
            b"else" => match conditions.last_mut() {
                Some(c @ Condition::True) => *c = Condition::False,
                Some(c @ Condition::False) => *c = Condition::True,
                Some(Condition::Ignore) => {}
                None => return Err(self.error(syntax)),
            },
            b"endif" => {
                if conditions.pop().is_none() {
                    return Err(self.error(syntax));
                }
            }
            _ if left_out => {}
            b"include" | b"define" | b"undef" if value.is_empty() => {
                return Err(self.error(syntax));
            }
            b"include" => {
                if !matches!(value[0], b'"' | b'<') {
                    return Err(self.error("Invalid delimiter for filename in #include statement"));
                }
                if self.files.len() == MAX_DEPTH {
                    return Err(self.error("Too many nested #include statements"));
                }
                let included = self.open_file(&bytes_to_path(include_name(value)))?;
                self.files.push(included);
            }
            b"define" => {
                let (name, value) = split_word(value);
                self.add_define(name, value);
            }
            b"undef" => {
                if let Some(i) = defined {
                    self.defines.remove(i);
                }
            }
            _ => return Err(self.error(syntax)),
        }
        Ok(())
    }

    /// An error at the current line, in the words of `cpp_error`.
    fn error(&self, what: &str) -> GmxError {
        let line = self.files.last().map(|f| String::from_utf8_lossy(&f.line)).unwrap_or_default();
        GmxError::InvalidInput(format!(
            "{what} - File {}, line {}\nLast line read:\n'{line}'",
            self.current_file().display(),
            self.current_line_number()
        ))
    }

    /// The name, without its directory, of the file being read (`cpp_cur_file`).
    #[must_use]
    pub fn current_file(&self) -> &Path {
        self.files.last().map_or(Path::new("unknown"), |f| &f.name)
    }

    /// The number of the last line read, from 1 (`cpp_cur_linenr`).
    #[must_use]
    pub fn current_line_number(&self) -> usize {
        self.files.last().map_or(0, |f| f.line_number)
    }

    /// The value of a macro, if it is defined (`cpp_find_define`).
    #[must_use]
    pub fn find_define(&self, name: &str) -> Option<&[u8]> {
        self.defines.iter().find(|d| d.name == name.as_bytes()).map(|d| d.value.as_slice())
    }

    /// The warning on macros that were defined by an option and not used, in alphabetical
    /// order where upstream's is unspecified (`checkAndWarnForUnusedDefines`).
    #[must_use]
    pub fn unused_defines_warning(&self) -> Option<String> {
        if self.unused.is_empty() {
            return None;
        }
        let mut s = "The following macros were defined in the 'define' mdp field with the -D \
                     prefix, but were not used in the topology:\n"
            .to_owned();
        for name in &self.unused {
            s += &format!("    {}\n", String::from_utf8_lossy(name));
        }
        s += "If you haven't made a spelling error, either use the macro you defined, or don't \
              define the macro";
        Some(s)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn words_are_found_as_upstream_finds_them() {
        assert_eq!(find_word(b"a AB A", b"A"), Some(5));
        assert_eq!(find_word(b"AA", b"A"), Some(1));
        assert_eq!(find_word(b"BA A_ -A+", b"A"), Some(7));
        assert_eq!(find_word(b"", b"A"), None);
    }

    #[test]
    fn directives_are_split() {
        assert_eq!(
            find_directive(b"  # define  A  1 ; c  "),
            Some((&b"define"[..], &b"A  1 ; c"[..]))
        );
        assert_eq!(find_directive(b"#else"), Some((&b"else"[..], &b""[..])));
        assert_eq!(find_directive(b"[ atoms ]"), None);
        assert_eq!(include_name(b"\"a.itp\" x"), b"a.itp");
        assert_eq!(include_name(b"<a.itp"), b"a.itp");
    }

    #[test]
    fn undefined_cases_are_errors() {
        let dir = std::env::temp_dir().join(format!("gmx-rs-cpp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("self.itp");
        std::fs::write(&file, "#include \"self.itp\"\n").unwrap();
        assert!(Preprocessor::open(&file, &["-D=1"], &[]).is_err());
        assert!(Preprocessor::open(&file, &["-I"], &[]).is_err());
        let error = Preprocessor::open::<&str>(&file, &[], &[]).unwrap().next_line().unwrap_err();
        assert!(error.message().starts_with("Too many nested"), "{error}");
        std::fs::write(&file, format!("#define A {}\nA A\n", "b".repeat(3000))).unwrap();
        let error = Preprocessor::open::<&str>(&file, &[], &[]).unwrap().next_line().unwrap_err();
        assert!(error.message().starts_with("Line too long after"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
