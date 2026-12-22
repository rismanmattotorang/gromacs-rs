// SPDX-License-Identifier: LGPL-2.1-or-later
//! The commands of the `gmx` program. Each takes its arguments without the name of the
//! command, writes its messages to `messages` and returns when it is done.

#![forbid(unsafe_code)]

pub mod genion;
pub mod grompp;
pub mod mdrun;
pub mod options;
pub mod select;

use std::io::Write;

use gmx_core::{GmxError, GmxResult};

/// What `gmx help` shows.
pub const USAGE: &str = "\
usage: gmx <command> [options]

commands:
  genion   replace solvent by ions
  grompp   make a run input file
  mdrun    run a simulation of molecular dynamics
  help     show this text

`gmx <command> -h` shows the options of a command.
";

/// Runs the command that `args` names.
///
/// # Errors
/// `InvalidInput` for an unknown command, and those of the command.
pub fn run(args: &[String], messages: &mut dyn Write) -> GmxResult<()> {
    match args.first().map(String::as_str) {
        Some("genion") => genion::command(&args[1..], &mut std::io::stdin().lock(), messages),
        Some("grompp") => grompp::command(&args[1..], messages),
        Some("mdrun") => mdrun::command(&args[1..], messages),
        None | Some("help" | "-h" | "-help" | "--help") => options::say(messages, USAGE),
        Some(other) => {
            Err(GmxError::InvalidInput(format!("'{other}' is not a gmx command\n\n{USAGE}")))
        }
    }
}
