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
// Ported from: src/gromacs/gmxpreprocess/specbond.cpp @ ee69e670

//! Messages to the user, and the answers that are read from the input.

use std::io::{BufRead, Write};

use gmx_core::{GmxError, GmxResult};

use super::invalid;

/// Where questions go and answers come from.
pub struct Dialog<'a> {
    input: &'a mut dyn BufRead,
    messages: &'a mut dyn Write,
}

impl<'a> Dialog<'a> {
    /// Asks on `messages` and reads the answers from `input`.
    pub fn new(input: &'a mut dyn BufRead, messages: &'a mut dyn Write) -> Self {
        Self { input, messages }
    }

    /// Shows a line.
    pub(super) fn say(&mut self, text: &str) -> GmxResult<()> {
        writeln!(self.messages, "{text}").map_err(|e| invalid(format!("Cannot write: {e}")))
    }

    fn byte(&mut self) -> GmxResult<Option<u8>> {
        let bytes =
            self.input.fill_buf().map_err(|e| invalid(format!("Cannot read an answer: {e}")))?;
        Ok(bytes.first().copied())
    }

    fn no_answer() -> GmxError {
        invalid("The input ended before a question was answered")
    }

    /// Reads a line, also the rest of one (`fgets`).
    pub(super) fn line(&mut self) -> GmxResult<Vec<u8>> {
        let mut line = Vec::new();
        self.input
            .read_until(b'\n', &mut line)
            .map_err(|e| invalid(format!("Cannot read an answer: {e}")))?;
        if line.is_empty() { Err(Self::no_answer()) } else { Ok(line) }
    }

    /// Reads whole numbers from lines until one, counted from 1, is among `count` choices.
    pub(super) fn choice(&mut self, count: usize) -> GmxResult<usize> {
        loop {
            let (number, _) = gmx_io::ctext::strtol(&self.line()?);
            if let Ok(i) = usize::try_from(number)
                && (1..=count).contains(&i)
            {
                return Ok(i - 1);
            }
        }
    }

    /// Reads a whole number and leaves what comes after it (`fscanf` with `%d`).
    pub(super) fn number(&mut self) -> GmxResult<i32> {
        let mut text = Vec::new();
        while let Some(b) = self.byte()? {
            let is_part = match b {
                b'+' | b'-' => text.is_empty(),
                _ => b.is_ascii_digit(),
            };
            if !is_part && !(text.is_empty() && gmx_io::ctext::is_space(b)) {
                break;
            }
            if is_part {
                text.push(b);
            }
            self.input.consume(1);
        }
        gmx_io::ctext::scan_int(&text)
            .map(|(n, _)| n)
            .ok_or_else(|| invalid("A number is needed as an answer"))
    }

    /// Reads up to the next `y` or `n` in any case (`yesno`).
    pub(super) fn yes_or_no(&mut self) -> GmxResult<bool> {
        while let Some(b) = self.byte()? {
            self.input.consume(1);
            match b.to_ascii_lowercase() {
                b'y' => return Ok(true),
                b'n' => return Ok(false),
                _ => {}
            }
        }
        Err(Self::no_answer())
    }
}
