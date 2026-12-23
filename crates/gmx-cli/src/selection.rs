// SPDX-License-Identifier: LGPL-2.1-or-later
//! `gmx selection`: chooses atoms with the selection language of gromacs-rs.
//!
//! The language is `gmx-select`, a Rust implementation of PyMOL's selection grammar; the
//! Studio front end and the control plane answer selections with the same crate, so what
//! a person writes in the command bar and what they write here mean the same thing.
//!
//! This is not upstream's `gmx select`, whose own selection language belongs to the
//! trajectory-analysis framework and is not ported; the command is named `selection` so
//! that the upstream name stays free for the port.

use std::io::Write;
use std::path::Path;

use gmx_core::{GmxError, GmxResult};
use gmx_io::index::{self, IndexGroup};
use gmx_io::tpr;
use gmx_select::{System, select, vocabulary};
use gmx_topology::mtop::{AtomGroupType, Mtop};

use crate::mdrun::failed;
use crate::options::{Kind, Opt, Options, help, say};

const OPTIONS: [Opt; 7] = [
    Opt { name: "h", kind: Kind::Switch(false), help: "show this text" },
    Opt { name: "s", kind: Kind::Value(Some("topol.tpr")), help: "run input file to select in" },
    Opt { name: "select", kind: Kind::Value(None), help: "the selection, in quotes" },
    Opt { name: "n", kind: Kind::Value(None), help: "write the atoms to this index file" },
    Opt { name: "name", kind: Kind::Value(Some("Selection")), help: "name of the written group" },
    Opt {
        name: "atoms",
        kind: Kind::Value(Some("all")),
        help: "which atoms the numbers count: all, or trajectory",
    },
    Opt {
        name: "vocabulary",
        kind: Kind::Switch(false),
        help: "list every word of the selection language and stop",
    },
];

const SUMMARY: &str = "\
gmx selection chooses atoms of a run input file with the selection language of
gromacs-rs, the one the Studio command bar uses: `protein and name CA`,
`byres (resn LIG around 0.4)`, `resi 10-20`. Distances are in nanometres.

It writes the numbers of the chosen atoms, counted from 1 as an index file counts
them, and with -n writes them as an index group.";

/// Runs `gmx selection`.
///
/// # Errors
/// `InvalidInput` when the options or the selection are wrong, `FileIo` when a file
/// cannot be read or written.
pub fn command(args: &[String], messages: &mut dyn Write) -> GmxResult<()> {
    let options = Options::parse(&OPTIONS, args)?;
    if options.switch("h") {
        return say(messages, &help(SUMMARY, &OPTIONS));
    }
    if options.switch("vocabulary") {
        let mut text = String::new();
        for entry in vocabulary::ENTRIES {
            text.push_str(&format!("{:<10} {}\n", entry.word, entry.help));
        }
        return say(messages, &text);
    }
    let Some(text) = options.value("select") else {
        return Err(GmxError::InvalidInput(
            "gmx selection needs -select, as -select 'protein and name CA'".to_owned(),
        ));
    };
    let path = Path::new(options.value("s").unwrap_or("topol.tpr"));
    let trajectory_only = match options.value("atoms").unwrap_or("all") {
        "all" => false,
        "trajectory" => true,
        other => {
            return Err(GmxError::InvalidInput(format!(
                "-atoms {other}: it is 'all' or 'trajectory'"
            )));
        }
    };
    let bytes = std::fs::read(path).map_err(failed("read", path))?;
    let (system, wanted) = system_of(&bytes, trajectory_only)?;
    let chosen = select(text, &system).map_err(|e| GmxError::InvalidInput(e.report(text)))?;
    for warning in &chosen.warnings {
        say(messages, &format!("Warning: {warning}\n"))?;
    }
    let indices = chosen.indices();
    say(
        messages,
        &format!("Selected {} atoms of {} with '{text}'\n", indices.len(), system.len()),
    )?;
    // The numbers are those of the whole system, whatever set was asked for; an index
    // group holds them counted from 0 and the file it is written to counts from 1.
    let numbers: Vec<i32> = indices
        .iter()
        .filter_map(|i| wanted.get(*i).copied())
        .filter_map(|i| i32::try_from(i).ok())
        .collect();
    match options.value("n") {
        Some(file) => {
            let group = IndexGroup {
                name: options.value("name").unwrap_or("Selection").to_owned(),
                atoms: numbers,
            };
            let path = Path::new(file);
            let text = index::write(std::slice::from_ref(&group), None);
            std::fs::write(path, text).map_err(failed("write", path))?;
            say(messages, &format!("Wrote {}\n", path.display()))
        }
        None => {
            let mut line = String::new();
            for number in &numbers {
                line.push_str(&format!("{} ", number.wrapping_add(1)));
                if line.len() >= 72 {
                    say(messages, &format!("{}\n", line.trim_end()))?;
                    line.clear();
                }
            }
            if !line.is_empty() {
                say(messages, &format!("{}\n", line.trim_end()))?;
            }
            Ok(())
        }
    }
}

/// The system of a run input file, and which atom of the whole system each of its atoms
/// is.
fn system_of(bytes: &[u8], trajectory_only: bool) -> GmxResult<(System, Vec<usize>)> {
    let tpr = tpr::read_without_inputrec(bytes)?;
    let mtop =
        tpr.mtop.ok_or_else(|| GmxError::InvalidInput("the file holds no topology".to_owned()))?;
    let wanted = wanted_atoms(&mtop, trajectory_only);
    let whole = System::from_mtop(&mtop);
    let positions = tpr.state.x.unwrap_or_default();
    if wanted.len() == whole.len() {
        return Ok((whole.with_positions(positions, Some(tpr.state.boxv)), wanted));
    }
    let taken: Vec<[f32; 3]> = wanted.iter().filter_map(|i| positions.get(*i).copied()).collect();
    let part = part_of(&whole, &wanted).with_positions(taken, Some(tpr.state.boxv));
    Ok((part, wanted))
}

/// Which atoms of `mtop` are asked for.
fn wanted_atoms(mtop: &Mtop, trajectory_only: bool) -> Vec<usize> {
    let total = usize::try_from(mtop.natoms.max(0)).unwrap_or(0);
    if !trajectory_only {
        return (0..total).collect();
    }
    (0..total)
        .filter(|i| mtop.groups.group_of(AtomGroupType::CompressedPositionOutput, *i) == 0)
        .collect()
}

/// The atoms of `system` at `wanted`, in that order.
fn part_of(system: &System, wanted: &[usize]) -> System {
    let text = |field: &[String]| -> Vec<String> {
        wanted.iter().map(|i| field.get(*i).cloned().unwrap_or_default()).collect()
    };
    let number = |field: &[i32]| -> Vec<i32> {
        wanted.iter().map(|i| field.get(*i).copied().unwrap_or(0)).collect()
    };
    let real = |field: &[f32]| -> Vec<f32> {
        wanted.iter().map(|i| field.get(*i).copied().unwrap_or(0.0)).collect()
    };
    System {
        names: text(&system.names),
        res_names: text(&system.res_names),
        res_ids: number(&system.res_ids),
        res_index: number(&system.res_index),
        chains: if system.chains.is_empty() { Vec::new() } else { text(&system.chains) },
        elements: text(&system.elements),
        types: text(&system.types),
        charges: real(&system.charges),
        masses: real(&system.masses),
        b_factors: if system.b_factors.is_empty() { Vec::new() } else { real(&system.b_factors) },
        molecules: number(&system.molecules),
        ptypes: wanted.iter().map(|i| system.ptypes.get(*i).copied().unwrap_or_default()).collect(),
        positions: Vec::new(),
        cell: system.cell,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(args: &[&str]) -> (String, Option<String>) {
        let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
        let mut messages = Vec::new();
        let result = command(&args, &mut messages);
        let text = String::from_utf8_lossy(&messages).into_owned();
        (text, result.err().map(|e| e.to_string()))
    }

    #[test]
    fn the_help_names_the_options() {
        let (text, error) = run(&["-h"]);
        assert!(error.is_none(), "{error:?}");
        assert!(text.contains("-select"), "{text}");
    }

    #[test]
    fn the_vocabulary_lists_the_words() {
        let (text, error) = run(&["-vocabulary"]);
        assert!(error.is_none(), "{error:?}");
        assert!(text.contains("byres"), "{text}");
        assert!(text.contains("within"), "{text}");
    }

    #[test]
    fn a_missing_selection_says_what_to_write() {
        let (_, error) = run(&["-s", "topol.tpr"]);
        assert!(error.is_some_and(|e| e.contains("-select")));
    }

    #[test]
    fn an_unknown_set_of_atoms_is_refused() {
        let (_, error) = run(&["-select", "all", "-atoms", "some"]);
        assert!(error.is_some_and(|e| e.contains("'all' or 'trajectory'")));
    }
}
