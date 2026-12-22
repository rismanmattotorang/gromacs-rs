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
// Ported from: src/gromacs/gmxpreprocess/grompp.cpp @ ee69e670

//! `gmx grompp`: makes a run input file from run parameters, a topology and a structure.
//!
//! The names of the options and files are those of upstream. The force fields come from the
//! directories in the environment variable `GMXLIB`. What is not ported is in the
//! documentation of [`gmx_prep::grompp`]. The estimate of the load of PME, and with it the note
//! about it, is that of a GROMACS built for AVX2, whatever the processor is.

use std::hash::{BuildHasher, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};

use gmx_core::{GmxError, GmxResult};
use gmx_io::tpr;
use gmx_prep::grompp::{Files, Report, Settings, prepare};
use gmx_prep::warnings::{Message, Severity, Warnings};

use crate::mdrun::{VERSION, back_up, failed};
use crate::options::{Kind, Opt, Options, help, say};
use crate::select::library;

const OPTIONS: [Opt; 20] = [
    Opt { name: "f", kind: Kind::Value(Some("grompp.mdp")), help: "run parameters" },
    Opt { name: "po", kind: Kind::Value(Some("mdout.mdp")), help: "all parameters, as used" },
    Opt { name: "c", kind: Kind::Value(Some("conf.gro")), help: "structure" },
    Opt { name: "r", kind: Kind::Value(Some("restraint.gro")), help: "restraint positions" },
    Opt { name: "rb", kind: Kind::Value(None), help: "restraint positions of state B" },
    Opt { name: "n", kind: Kind::OptionalValue("index.ndx"), help: "groups of atoms" },
    Opt { name: "p", kind: Kind::Value(Some("topol.top")), help: "topology" },
    Opt {
        name: "pp",
        kind: Kind::OptionalValue("processed.top"),
        help: "write the topology with all it includes",
    },
    Opt { name: "o", kind: Kind::Value(Some("topol.tpr")), help: "run input" },
    Opt { name: "t", kind: Kind::OptionalValue("traj.trr"), help: "trajectory to go on from" },
    Opt { name: "e", kind: Kind::OptionalValue("ener.edr"), help: "energies to go on from" },
    Opt {
        name: "imd",
        kind: Kind::Value(Some("imdgroup.gro")),
        help: "structure of the group for interactive simulation",
    },
    Opt { name: "v", kind: Kind::Switch(false), help: "tell more" },
    Opt {
        name: "time",
        kind: Kind::Value(Some("-1")),
        help: "take the frame at or first after this time",
    },
    Opt {
        name: "rmvsbds",
        kind: Kind::Switch(true),
        help: "remove constant bonded interactions with virtual sites",
    },
    Opt { name: "maxwarn", kind: Kind::Value(Some("0")), help: "number of allowed warnings" },
    Opt {
        name: "zero",
        kind: Kind::Switch(false),
        help: "bonded interactions without parameters are zero",
    },
    Opt { name: "renum", kind: Kind::Switch(true), help: "make equal atom types one" },
    Opt { name: "h", kind: Kind::Switch(false), help: "show this text" },
    Opt { name: "quiet", kind: Kind::Switch(false), help: "tell only what is wrong" },
];

/// The value of an option for a file, with the extension that it needs if it has none.
pub(crate) fn file(options: &Options, name: &str, extension: &str) -> Option<PathBuf> {
    let path = PathBuf::from(options.value(name)?);
    Some(if path.extension().is_none() { path.with_extension(extension) } else { path })
}

/// A number that differs from call to call.
pub(crate) fn random_seed() -> u64 {
    // The keys of each state are random.
    std::hash::RandomState::new().build_hasher().finish()
}

fn show(m: &Message, number: usize, messages: &mut dyn Write) -> GmxResult<()> {
    let kind = match m.severity {
        Severity::Note => "NOTE",
        Severity::Warning => "WARNING",
        Severity::Error => "ERROR",
    };
    let place = match (&m.file, m.line) {
        (Some(f), Some(l)) => format!(" [file {}, line {l}]", f.display()),
        (Some(f), None) => format!(" [file {}]", f.display()),
        _ => String::new(),
    };
    let text = m.text.trim_end().replace('\n', "\n  ");
    say(messages, &format!("\n{kind} {number}{place}:\n  {text}\n"))
}

pub(crate) fn write(path: &Path, data: &[u8], messages: &mut dyn Write) -> GmxResult<()> {
    back_up(path, messages)?;
    std::fs::write(path, data).map_err(failed("write", path))
}

/// Runs `gmx grompp` with the arguments after its name.
///
/// # Errors
/// `InvalidInput` for wrong options, and those of [`prepare`] and of writing files.
pub fn command(args: &[String], messages: &mut dyn Write) -> GmxResult<()> {
    let options = Options::parse(&OPTIONS, args)?;
    if options.switch("h") {
        let summary = "gmx grompp: makes a run input file from run parameters, a topology and a \
                       structure\n\nForce fields are looked for in the directories in GMXLIB.";
        return say(messages, &help(summary, &OPTIONS));
    }
    let needed = |name, extension| file(&options, name, extension).unwrap_or_default();
    let files = Files {
        parameters: needed("f", "mdp"),
        structure: needed("c", "gro"),
        topology: needed("p", "top"),
        restraints: needed("r", "gro"),
        restraints_b: file(&options, "rb", "gro"),
        index: file(&options, "n", "ndx"),
        trajectory: file(&options, "t", "trr"),
        energies: file(&options, "e", "edr"),
        library: library(),
    };
    let settings = Settings {
        verbose: options.switch("v"),
        time: options.number("time")?.unwrap_or(-1.0),
        remove_constant: options.switch("rmvsbds"),
        max_warnings: options.number("maxwarn")?.unwrap_or(0),
        zero_missing: options.switch("zero"),
        renumber: options.switch("renum"),
        max_residue_renumber: match std::env::var("GMX_MAXRESRENUM") {
            Err(_) => None,
            Ok(v) => Some(v.trim().parse().map_err(|_| {
                GmxError::InvalidInput(format!("GMX_MAXRESRENUM is no number: '{v}'"))
            })?),
        },
        ..Settings::default()
    };

    let mut report = Report::default();
    let mut warnings = Warnings::new(true);
    let result = prepare(&files, &settings, &mut random_seed, &mut report, &mut warnings);
    if !report.parameters.is_empty() {
        let path = needed("po", "mdp");
        let text = format!(
            ";\n;\tFile '{}' was generated\n;\tBy {VERSION}: gmx grompp\n;\n{}",
            path.display(),
            report.parameters
        );
        write(&path, text.as_bytes(), messages)?;
    }
    if let (Some(path), false) = (file(&options, "pp", "top"), report.topology.is_empty()) {
        write(&path, &report.topology, messages)?;
    }
    if !options.switch("quiet") {
        for line in &report.log {
            say(messages, &format!("{}\n", line.trim_end_matches('\n')))?;
        }
    }
    let mut numbers = [0; 3];
    for m in warnings.messages() {
        let number = &mut numbers[m.severity as usize];
        *number += 1;
        show(m, *number, messages)?;
    }
    for (severity, name) in [(Severity::Note, "note"), (Severity::Warning, "warning")] {
        let n = warnings.count(severity);
        if n > 0 {
            let (verb, plural) = if n == 1 { ("was", "") } else { ("were", "s") };
            say(messages, &format!("\nThere {verb} {n} {name}{plural}\n"))?;
        }
    }
    let prepared = result?;

    let path = needed("o", "tpr");
    write(&path, &tpr::write(&prepared.input, VERSION)?, messages)?;
    if let Some(text) = &prepared.interactive_group {
        write(&needed("imd", "gro"), text.as_bytes(), messages)?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn files_get_their_extensions() {
        let parse = |line: &str| {
            let args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
            Options::parse(&OPTIONS, &args).unwrap()
        };
        let o = parse("-c start -n -o a.b.tpr -pp full");
        let path = |name, extension| file(&o, name, extension);
        assert_eq!(path("c", "gro"), Some("start.gro".into()));
        assert_eq!(path("n", "ndx"), Some("index.ndx".into()));
        assert_eq!(path("o", "tpr"), Some("a.b.tpr".into()));
        assert_eq!(path("pp", "top"), Some("full.top".into()));
        assert_eq!((path("t", "trr"), path("f", "mdp")), (None, Some("grompp.mdp".into())));
        assert_ne!(random_seed(), random_seed());
    }
}
