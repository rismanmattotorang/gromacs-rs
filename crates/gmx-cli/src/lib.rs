// SPDX-License-Identifier: LGPL-2.1-or-later
//! The commands of the `gmx` program. Each takes its arguments without the name of the
//! command, writes its messages to `messages` and returns when it is done.

#![forbid(unsafe_code)]

pub mod editconf;
pub mod genion;
pub mod grompp;
pub mod insert_molecules;
pub mod mdrun;
pub mod options;
pub mod pdb2gmx;
pub mod select;
pub mod selection;
pub mod solvate;

use std::io::Write;

use gmx_core::{GmxError, GmxResult};

/// What `gmx help` shows.
pub const USAGE: &str = "\
usage: gmx <command> [options]

commands:
  editconf          change a structure and its box
  genion            replace solvent by ions
  grompp            make a run input file
  insert-molecules  put molecules into free space
  mdrun             run a simulation of molecular dynamics
  pdb2gmx           make a topology for a structure
  selection         choose atoms with the selection language of gromacs-rs
  solvate           fill a box with solvent
  help              show this text

`gmx <command> -h` shows the options of a command.
";

/// Runs the command that `args` names.
///
/// # Errors
/// `InvalidInput` for an unknown command, and those of the command.
pub fn run(args: &[String], messages: &mut (dyn Write + Send)) -> GmxResult<()> {
    match args.first().map(String::as_str) {
        Some("editconf") => editconf::command(&args[1..], &mut std::io::stdin().lock(), messages),
        Some("genion") => genion::command(&args[1..], &mut std::io::stdin().lock(), messages),
        Some("grompp") => grompp::command(&args[1..], messages),
        Some("insert-molecules") => insert_molecules::command(&args[1..], messages),
        Some("mdrun") => mdrun::command(&args[1..], messages),
        Some("pdb2gmx") => pdb2gmx::command(&args[1..], &mut std::io::stdin().lock(), messages),
        Some("selection") => selection::command(&args[1..], messages),
        Some("solvate") => solvate::command(&args[1..], messages),
        None | Some("help" | "-h" | "-help" | "--help") => options::say(messages, USAGE),
        Some(other) => {
            Err(GmxError::InvalidInput(format!("'{other}' is not a gmx command\n\n{USAGE}")))
        }
    }
}
