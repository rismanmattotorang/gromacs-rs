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
// Ported from: src/gromacs/gmxpreprocess/pdb2gmx.cpp @ ee69e670

//! The names of residues, and which building blocks they get.

use gmx_core::GmxResult;
use gmx_io::ctext::scan_word;

use super::database::Lines;
use super::dialog::Dialog;
use super::histidine::choose_histidines;
use super::invalid;
use super::model::Model;

/// The names that a force field has for a residue (`RtpRename`).
#[derive(Debug, Clone)]
pub(super) struct BlockNames {
    /// The usual name.
    pub usual: String,
    pub middle: String,
    pub start: String,
    pub end: String,
    /// The only residue of a chain.
    pub alone: String,
}

impl BlockNames {
    /// The names other than the usual one.
    pub(super) fn others(&self) -> [&str; 4] {
        [&self.middle, &self.start, &self.end, &self.alone]
    }
}

/// Reads an `.r2b` file (`read_rtprename`): a residue name, and that of its building block, or
/// those for the middle, the start and the end of a chain and for a chain of one.
pub(super) fn read_names(text: &str, file: &str) -> GmxResult<Vec<BlockNames>> {
    // Longer words are cut in parts.
    const MAX_LENGTH: usize = 6;
    let mut lines = Lines::new(text);
    let mut names = Vec::new();
    let mut num_columns = 0;
    while lines.next()? {
        let mut rest = lines.line.as_bytes();
        let mut words: Vec<String> = Vec::new();
        while words.len() < 6
            && let Some((word, n)) = scan_word(rest, MAX_LENGTH)
        {
            words.push(String::from_utf8_lossy(word).into_owned());
            rest = &rest[n..];
        }
        if num_columns == 0 {
            num_columns = words.len();
        }
        if words.len() != num_columns || ![2, 5].contains(&num_columns) {
            return Err(invalid(format!(
                "A line in residue renaming database '{file}' has {} columns instead of 2 or 5, \
                 or not as many as the lines before it",
                words.len()
            )));
        }
        let word = |i: usize| words.get(i).unwrap_or(&words[1]).clone();
        names.push(BlockNames {
            usual: word(0),
            middle: word(1),
            start: word(2),
            end: word(3),
            alone: word(4),
        });
    }
    Ok(names)
}

/// The name of a building block for a residue (`search_resrename`). With `by_middle`,
/// residues are found by the name in the middle of a chain.
///
/// # Errors
/// `InvalidInput` if the force field has none for a residue there.
pub(super) fn find_name<'a>(
    names: &'a [BlockNames],
    name: &str,
    is_start: bool,
    is_end: bool,
    by_middle: bool,
) -> GmxResult<Option<&'a str>> {
    let found = names.iter().find(|n| name == if by_middle { &n.middle } else { &n.usual });
    let Some(found) = found else { return Ok(None) };
    let (new, place) = match (is_start, is_end) {
        (true, true) => (&found.alone, " as a standalone (starting & ending) residue"),
        (true, false) => (&found.start, " as a starting terminus"),
        (false, true) => (&found.end, " as an ending terminus"),
        (false, false) => (&found.middle, ""),
    };
    if new.starts_with('-') {
        return Err(invalid(format!(
            "In the chosen force field there is no residue type for '{name}'{place}"
        )));
    }
    Ok(Some(new))
}

/// Gives residues the building blocks of the force field, which can differ at the termini
/// (`rename_resrtp`). `renames_blocks` also does that for residues at termini with the name of
/// a building block.
pub(super) fn rename_blocks(
    model: &mut Model,
    termini: &[[usize; 2]],
    names: &[BlockNames],
    renames_blocks: bool,
) -> GmxResult<()> {
    for (r, residue) in model.residues.iter_mut().enumerate() {
        let is_start = termini.iter().any(|t| t[0] == r);
        let is_end = termini.iter().any(|t| t[1] == r);
        let old = residue.block_name();
        let mut new = find_name(names, old, is_start, is_end, false)?;
        if renames_blocks && new.is_none() && (is_start || is_end) {
            new = find_name(names, old, is_start, is_end, true)?;
        }
        if let Some(new) = new {
            residue.block = Some(new.to_owned());
        }
    }
    Ok(())
}

/// The states of a kind of residue that differ in hydrogens.
struct Protonation {
    residue: &'static str,
    title: &'static str,
    /// Building blocks, and what they are.
    states: &'static [(&'static str, &'static str)],
}

const LYS: Protonation = Protonation {
    residue: "LYS",
    title: "LYSINE",
    states: &[("LYSN", "Not protonated (charge 0)"), ("LYS", "Protonated (charge +1)")],
};
const ARG: Protonation = Protonation {
    residue: "ARG",
    title: "ARGININE",
    states: &[("ARGN", "Not protonated (charge 0)"), ("ARG", "Protonated (charge +1)")],
};
const GLN: Protonation = Protonation {
    residue: "GLN",
    title: "GLUTAMINE",
    states: &[("GLN", "Not protonated (charge 0)"), ("QLN", "Protonated (charge +1)")],
};
const ASP: Protonation = Protonation {
    residue: "ASP",
    title: "ASPARTIC ACID",
    states: &[("ASP", "Not protonated (charge -1)"), ("ASPH", "Protonated (charge 0)")],
};
const GLU: Protonation = Protonation {
    residue: "GLU",
    title: "GLUTAMIC ACID",
    states: &[("GLU", "Not protonated (charge -1)"), ("GLUH", "Protonated (charge 0)")],
};
const HIS: Protonation = Protonation {
    residue: "HIS",
    title: "HISTIDINE",
    states: &[
        ("HISD", "H on ND1 only"),
        ("HISE", "H on NE2 only"),
        ("HISH", "H on ND1 and NE2"),
        ("HIS1", "Coupled to Heme"),
    ],
};

/// Which residues the user is asked about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct Questions {
    /// Bonds between the sulphurs of cysteines, and other special bonds.
    pub special_bonds: bool,
    /// The termini of chains.
    pub termini: bool,
    /// Lysines.
    pub lys: bool,
    /// Arginines.
    pub arg: bool,
    /// Glutamines.
    pub gln: bool,
    /// Aspartic acids.
    pub asp: bool,
    /// Glutamic acids.
    pub glu: bool,
    /// Histidines, which else get hydrogens by the hydrogen bonds that they can make.
    pub his: bool,
}

fn set_name(model: &mut Model, r: usize, name: &str) {
    let residue = &mut model.residues[r];
    residue.block = Some(name.to_owned());
    name.clone_into(&mut residue.info.name);
}

/// Asks for the state of each residue of a kind (`renameResidueInteractively`).
fn ask(
    model: &mut Model,
    kind: &Protonation,
    names: &[BlockNames],
    dialog: &mut Dialog,
) -> GmxResult<()> {
    for r in 0..model.residues.len() {
        let name = &model.residues[r].info.name;
        let fits = if kind.residue == "HIS" { name == "HIS" } else { name.contains(kind.residue) };
        if !fits {
            continue;
        }
        dialog.say(&format!("Which {} type do you want for residue {}", kind.title, r + 1))?;
        for (i, (block, what)) in kind.states.iter().enumerate() {
            let found = names.iter().find(|n| n.usual.eq_ignore_ascii_case(block));
            let name = found.map_or(*block, |n| &n.middle);
            dialog.say(&format!("{i}. {what} ({name})"))?;
        }
        dialog.say("Type a number:")?;
        let number = dialog.number()?;
        let state = usize::try_from(number).ok().and_then(|n| kind.states.get(n));
        let (block, _) = state.ok_or_else(|| {
            invalid(format!("There is no choice {number} for {} {}", kind.title, r + 1))
        })?;
        set_name(model, r, block);
    }
    Ok(())
}

/// Renames all residues with names that contain `old` (`renameResidue`).
fn rename(model: &mut Model, old: &str, new: &str, dialog: &mut Dialog) -> GmxResult<()> {
    let mut count = 0;
    for r in 0..model.residues.len() {
        if model.residues[r].info.name.contains(old) {
            set_name(model, r, new);
            count += 1;
        }
    }
    if count == 0 {
        return Ok(());
    }
    dialog.say(&format!(
        "Replaced {count} residues named {old} to the default {new}. Use interactive selection \
         of protonated residues if that is what you need."
    ))
}

/// Chooses the building blocks of residues that have several (`process_chain`).
pub(super) fn choose_states(
    model: &mut Model,
    has_united_rings: bool,
    questions: &Questions,
    (min_angle, max_dist): (f32, f32),
    names: &[BlockNames],
    dialog: &mut Dialog,
) -> GmxResult<()> {
    if has_united_rings {
        for (old, new) in [("TYR", "TYRU"), ("TRP", "TRPU"), ("PHE", "PHEU")] {
            rename(model, old, new, dialog)?;
        }
    }
    for (kind, asks, neutral) in [
        (&LYS, questions.lys, None),
        (&ARG, questions.arg, None),
        (&GLN, questions.gln, None),
        (&ASP, questions.asp, Some("ASPH")),
        (&GLU, questions.glu, Some("GLUH")),
        (&HIS, questions.his, None),
    ] {
        if asks {
            ask(model, kind, names, dialog)?;
        } else if let Some(neutral) = neutral {
            rename(model, neutral, kind.residue, dialog)?;
        }
    }
    if !questions.his {
        choose_histidines(model, min_angle, max_dist, dialog)?;
    }
    for residue in &mut model.residues {
        residue.block.get_or_insert_with(|| residue.info.name.clone());
    }
    Ok(())
}
