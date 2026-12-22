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
// Ported from: src/gromacs/gmxpreprocess/genion.cpp @ ee69e670

//! `gmx genion`: replaces molecules of the solvent by ions.
//!
//! # Differences from GROMACS
//! * The topology is changed only if there is room for all ions. GROMACS changes it first and
//!   leaves it without a matching structure if there is not.

use std::io::{BufRead, Write};

use gmx_core::GmxResult;
use gmx_io::tpr;
use gmx_prep::configuration::Configuration;
use gmx_prep::ions::{Ion, Solvent, add_ions, choose_numbers, update_topology};

use crate::grompp::{file, random_seed, write};
use crate::mdrun::failed;
use crate::options::{Kind, Opt, Options, help, say};
use crate::select;

const OPTIONS: [Opt; 16] = [
    Opt { name: "s", kind: Kind::Value(Some("topol.tpr")), help: "run input" },
    Opt { name: "n", kind: Kind::OptionalValue("index.ndx"), help: "groups of atoms" },
    Opt { name: "o", kind: Kind::Value(Some("out.gro")), help: "structure with the ions" },
    Opt { name: "p", kind: Kind::OptionalValue("topol.top"), help: "topology to change" },
    Opt { name: "np", kind: Kind::Value(Some("0")), help: "number of positive ions" },
    Opt { name: "pname", kind: Kind::Value(Some("NA")), help: "name of the positive ion" },
    Opt { name: "pq", kind: Kind::Value(Some("1")), help: "charge of the positive ion" },
    Opt { name: "nn", kind: Kind::Value(Some("0")), help: "number of negative ions" },
    Opt { name: "nname", kind: Kind::Value(Some("CL")), help: "name of the negative ion" },
    Opt { name: "nq", kind: Kind::Value(Some("-1")), help: "charge of the negative ion" },
    Opt {
        name: "rmin",
        kind: Kind::Value(Some("0.6")),
        help: "least distance between ions and all but the solvent (nm)",
    },
    Opt { name: "seed", kind: Kind::Value(Some("0")), help: "random seed, 0 for any" },
    Opt {
        name: "conc",
        kind: Kind::Value(Some("0")),
        help: "concentration of the ions (mol/l), instead of -np and -nn",
    },
    Opt { name: "neutral", kind: Kind::Switch(false), help: "add ions to make it neutral" },
    Opt { name: "h", kind: Kind::Switch(false), help: "show this text" },
    Opt { name: "quiet", kind: Kind::Switch(false), help: "tell only what is wrong" },
];

/// Runs `gmx genion` with the arguments after its name. The group of the solvent is asked for
/// and read from `input`.
///
/// # Errors
/// `InvalidInput` for wrong options and files, and those of [`add_ions`] and of the files.
pub fn command(
    args: &[String],
    input: &mut dyn BufRead,
    messages: &mut dyn Write,
) -> GmxResult<()> {
    let options = Options::parse(&OPTIONS, args)?;
    if options.switch("h") {
        let summary = "gmx genion: replaces molecules of the solvent by ions of one atom\n\n\
                       The atoms of the solvent must follow each other. Without -p the topology \
                       must be changed by hand.\nExisting ions do not count for -conc.";
        return say(messages, &help(summary, &OPTIONS));
    }
    let path = |name, extension| file(&options, name, extension).unwrap_or_default();
    let ion = |name, count, charge| -> GmxResult<Ion> {
        Ok(Ion {
            name: options.value(name).unwrap_or_default().to_owned(),
            count: options.number(count)?.unwrap_or(0),
            charge: options.number(charge)?.unwrap_or(0),
        })
    };
    let (mut positive, mut negative) = (ion("pname", "np", "pq")?, ion("nname", "nn", "nq")?);
    let concentration: f32 = options.number("conc")?.unwrap_or(0.0);
    let distance = options.number("rmin")?.unwrap_or(0.0);
    let seed: i32 = options.number("seed")?.unwrap_or(0);
    if concentration > 0.0 && (positive.count > 0 || negative.count > 0) {
        say(messages, "WARNING: -conc specified, overriding -nn and -np.\n")?;
    }

    let run_input = path("s", "tpr");
    let data = std::fs::read(&run_input).map_err(failed("read", &run_input))?;
    let mut system = Configuration::from_run_input(tpr::read(&data)?)?;
    system.v = None;
    let neutral = options.switch("neutral");
    choose_numbers(&system, concentration, neutral, [&mut positive, &mut negative])?;
    let mut topology = None;
    if positive.count == 0 && negative.count == 0 {
        say(messages, "No ions to add, will just copy input configuration.\n")?;
    } else {
        let text = format!(
            "Will try to add {} {} ions and {} {} ions.\nSelect a continuous group of solvent \
             molecules\n",
            positive.count, positive.name, negative.count, negative.name
        );
        say(messages, &text)?;
        let groups = select::groups(file(&options, "n", "ndx").as_deref(), &system.atoms)?;
        let group = select::select(&groups, input, messages)?;
        let solvent = Solvent::new(&system, group)?;
        let mut log = Vec::new();
        log.push(format!(
            "Number of ({}-atomic) solvent molecules: {}",
            solvent.size, solvent.molecules
        ));
        let ions = [&positive, &negative];
        if let Some(path) = file(&options, "p", "top") {
            let old = std::fs::read(&path).map_err(failed("read", &path))?;
            let name = path.display().to_string();
            topology = Some((path, update_topology(&old, &name, &group.name, ions, &mut log)?));
        }
        let seed = if seed == 0 { random_seed() as i32 } else { seed };
        log.push(format!("Using random seed {seed}."));
        let result = add_ions(&mut system, solvent, ions, distance, seed, &mut log);
        if !options.switch("quiet") {
            log.iter().try_for_each(|line| say(messages, &format!("{line}\n")))?;
        }
        result?;
    }
    let output = path("o", "gro");
    let structure = system.to_file(&output)?;
    if let Some((path, text)) = topology {
        write(&path, &text, messages)?;
    }
    write(&output, &structure, messages)
}
