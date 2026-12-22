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
// Ported from: src/gromacs/gmxpreprocess/solvate.cpp @ ee69e670
//! `gmx solvate`: fills a box with solvent, around a solute or not.
//!
//! The files of the library, `spc216.gro` also, are looked for in the current directory and
//! in those of `GMXLIB`.

use std::io::Write;

use gmx_core::pbc::PbcType;
use gmx_core::{GmxError, GmxResult};
use gmx_io::atom_properties::Property;
use gmx_prep::configuration::Configuration;
use gmx_prep::solvent::{Settings, add_solvent, describe, update_topology};

use crate::grompp::{file, random_seed, write};
use crate::mdrun::failed;
use crate::options::{Kind, Opt, Options, help, say};
use crate::select::{atom_property, library_file, residue_types};

const OPTIONS: [Opt; 12] = [
    Opt { name: "cp", kind: Kind::Value(None), help: "structure of the solute" },
    Opt { name: "cs", kind: Kind::Value(Some("spc216.gro")), help: "structure of the solvent" },
    Opt { name: "o", kind: Kind::Value(Some("out.gro")), help: "structure with the solvent" },
    Opt { name: "p", kind: Kind::OptionalValue("topol.top"), help: "topology to change" },
    Opt { name: "box", kind: Kind::Values(None), help: "edges of the box (nm)" },
    Opt {
        name: "radius",
        kind: Kind::Value(Some("0.105")),
        help: "distance for atoms that have no radius (nm)",
    },
    Opt { name: "scale", kind: Kind::Value(Some("0.57")), help: "factor for the radii" },
    Opt {
        name: "shell",
        kind: Kind::Value(Some("0")),
        help: "thickness of a layer of solvent around the solute (nm), 0 for the full box",
    },
    Opt { name: "maxsol", kind: Kind::Value(Some("0")), help: "most molecules, 0 for any number" },
    Opt { name: "vel", kind: Kind::Switch(false), help: "keep the velocities" },
    Opt { name: "h", kind: Kind::Switch(false), help: "show this text" },
    Opt { name: "quiet", kind: Kind::Switch(false), help: "tell only what is wrong" },
];

/// Runs `gmx solvate` with the arguments after its name.
///
/// # Errors
/// `InvalidInput` for wrong options and files, and those of [`add_solvent`] and of the files.
pub fn command(args: &[String], messages: &mut dyn Write) -> GmxResult<()> {
    let options = Options::parse(&OPTIONS, args)?;
    if options.switch("h") {
        let summary = "gmx solvate: fills a box with solvent, around a solute or not\n\nEach \
                       molecule of the solvent must be one residue, and all molecules whole.\nThe \
                       default solvent is a water of three sites.";
        return say(messages, &help(summary, &OPTIONS));
    }
    let edges = options.vector("box")?;
    let solute = file(&options, "cp", "gro");
    if solute.is_none() && edges.is_none() {
        return Err(GmxError::InvalidInput(
            "When no solute (-cp) is specified, a box size (-box) must be specified".into(),
        ));
    }
    let default = Settings::default();
    let settings = Settings {
        scale: options.number("scale")?.unwrap_or(default.scale),
        default_distance: options.number("radius")?.unwrap_or(default.default_distance),
        shell: options.number("shell")?.unwrap_or(default.shell),
        max_molecules: options.number("maxsol")?.unwrap_or(default.max_molecules),
    };
    let mut log = Vec::new();
    let types = residue_types()?;
    let radii = atom_property(Property::Radius, &types, &mut log)?;
    let masses = atom_property(Property::Mass, &types, &mut log)?;

    let mut system = match &solute {
        Some(path) => Configuration::read_without_chains(path)?,
        None => Configuration::empty(""),
    };
    if system.atoms.is_empty() {
        system.title = "Generated by gmx solvate".into();
        if let Some(path) = &solute {
            log.push(format!("Note: no atoms in {}", path.display()));
        }
    }
    if system.atoms.is_empty() || !options.switch("vel") {
        system.v = None;
    }
    if let Some(edges) = edges {
        system.pbc_type = PbcType::Xyz;
        system.box_ = Default::default();
        (0..3).for_each(|d| system.box_[d][d] = edges[d]);
    }
    let solvent = file(&options, "cs", "gro").unwrap_or_default();
    let solvent = Configuration::read_without_chains(&library_file(&solvent)?)?;
    let first = add_solvent(&mut system, solvent, &radii, &settings, &mut random_seed, &mut log)?;
    log.push(format!(
        "\nOutput configuration contains {} atoms in {} residues",
        system.atoms.len(),
        system.atoms.resinfo.len()
    ));
    log.push(describe(&system, first, &masses)?);

    let output = file(&options, "o", "gro").unwrap_or_default();
    let structure = system.to_file(&output)?;
    let mut topology = None;
    if let Some(path) = file(&options, "p", "top") {
        let old = std::fs::read(&path).map_err(failed("read", &path))?;
        let name = path.display().to_string();
        topology = Some((path, update_topology(&old, &name, &system, first, &mut log)?));
    }
    if !options.switch("quiet") {
        log.iter().try_for_each(|line| say(messages, &format!("{line}\n")))?;
    }
    if let Some((path, text)) = topology {
        write(&path, &text, messages)?;
    }
    write(&output, &structure, messages)
}
