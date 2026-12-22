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
// Ported from: src/gromacs/gmxpreprocess/insert_molecules.cpp @ ee69e670
//! `gmx insert-molecules`: puts molecules into the free space of a system.
//!
//! Of the selections of atoms for `-replace` only the simplest are known: `all`, `resname` and
//! `name` with words that are compared as they are.

use std::io::Write;

use gmx_core::pbc::PbcType;
use gmx_core::{GmxError, GmxResult};
use gmx_io::atom_properties::Property;
use gmx_io::xvg;
use gmx_prep::configuration::Configuration;
use gmx_prep::insertion::{Place, Rotation, Settings, insert, number_for_concentration};

use crate::grompp::{file, random_seed, write};
use crate::mdrun::failed;
use crate::options::{Kind, Opt, Options, help, say};
use crate::select::{atom_property, residue_types};

const OPTIONS: [Opt; 16] = [
    Opt { name: "f", kind: Kind::Value(None), help: "structure to insert into" },
    Opt { name: "ci", kind: Kind::Value(Some("insert.gro")), help: "structure to insert" },
    Opt {
        name: "ip",
        kind: Kind::OptionalValue("positions.dat"),
        help: "table of places, from where the structure is in its file",
    },
    Opt { name: "o", kind: Kind::Value(Some("out.gro")), help: "structure with the molecules" },
    Opt {
        name: "replace",
        kind: Kind::Value(None),
        help: "atoms whose residues can be removed: all, or resname or name with names",
    },
    Opt { name: "box", kind: Kind::Values(None), help: "edges of the box (nm)" },
    Opt { name: "nmol", kind: Kind::Value(Some("0")), help: "number of molecules" },
    Opt {
        name: "conc",
        kind: Kind::Value(None),
        help: "concentration of the molecules (mol/l), instead of -nmol",
    },
    Opt { name: "try", kind: Kind::Value(Some("10")), help: "attempts for each molecule" },
    Opt { name: "seed", kind: Kind::Value(Some("0")), help: "random seed, 0 for any" },
    Opt {
        name: "radius",
        kind: Kind::Value(Some("0.105")),
        help: "distance for atoms that have no radius (nm)",
    },
    Opt { name: "scale", kind: Kind::Value(Some("0.57")), help: "factor for the radii" },
    Opt { name: "dr", kind: Kind::Values(Some("0 0 0")), help: "largest shift from -ip (nm)" },
    Opt { name: "rot", kind: Kind::Value(Some("xyz")), help: "random turns: xyz, z or none" },
    Opt { name: "h", kind: Kind::Switch(false), help: "show this text" },
    Opt { name: "quiet", kind: Kind::Switch(false), help: "tell only what is wrong" },
];

/// The atoms that a selection names.
fn replaceable(selection: &str, system: &Configuration) -> GmxResult<Vec<bool>> {
    let words: Vec<&str> = selection.split_whitespace().collect();
    // Words in lower case can be a part of the language, others with other characters a pattern.
    let is_name = |w: &&str| {
        w.bytes().all(|b| b.is_ascii_alphanumeric()) && w.bytes().any(|b| b.is_ascii_uppercase())
    };
    let of_atoms = match words[..] {
        ["all"] => return Ok(vec![true; system.atoms.len()]),
        ["name" | "atomname", ref names @ ..] if !names.is_empty() => true,
        ["resname", ref names @ ..] if !names.is_empty() => false,
        _ => return Err(not_a_selection(selection)),
    };
    if !words[1..].iter().all(is_name) {
        return Err(not_a_selection(selection));
    }
    let name = |i: usize| -> GmxResult<&str> {
        Ok(if of_atoms { &system.atoms.atomname[i] } else { system.residue_name(i)? })
    };
    let atoms = 0..system.atoms.len();
    let marks: Vec<bool> =
        atoms.map(|i| Ok(words[1..].contains(&name(i)?))).collect::<GmxResult<_>>()?;
    if !marks.contains(&true) {
        let text = format!("Selection '{selection}' never matches any atoms.");
        return Err(GmxError::InvalidInput(text));
    }
    Ok(marks)
}

fn not_a_selection(selection: &str) -> GmxError {
    GmxError::NotImplemented(format!(
        "the selection '{selection}': only 'all', and 'resname' and 'name' with names that have \
         a capital letter"
    ))
}

/// Runs `gmx insert-molecules` with the arguments after its name.
///
/// # Errors
/// `InvalidInput` for wrong options and files, `NotImplemented` for most selections, and those
/// of [`insert`] and of the files.
pub fn command(args: &[String], messages: &mut dyn Write) -> GmxResult<()> {
    let options = Options::parse(&OPTIONS, args)?;
    if options.switch("h") {
        let summary = "gmx insert-molecules: puts molecules into the free space of a system\n\n\
                       The places are random without -ip. Velocities are left out.";
        return say(messages, &help(summary, &OPTIONS));
    }
    let invalid = |text: &str| Err(GmxError::InvalidInput(text.into()));
    let count: i32 = options.number("nmol")?.unwrap_or(0);
    let concentration: Option<f32> = options.number("conc")?;
    let edges = options.vector("box")?;
    let places = file(&options, "ip", "dat");
    let target = file(&options, "f", "gro");
    if count <= 0 && concentration.is_none_or(|c| c <= 0.0) && places.is_none() {
        return invalid(
            "Either -nmol or -conc must be larger than 0, or positions must be given with -ip.",
        );
    }
    if target.is_none() && edges.is_none() {
        return invalid("When no solute (-f) is specified, a box size (-box) must be specified.");
    }
    if target.is_none() && options.is_set("replace") {
        return invalid(
            "Replacement (-replace) only makes sense together with an existing configuration (-f).",
        );
    }
    let rotation = match options.value("rot").unwrap_or_default() {
        "xyz" => Rotation::Xyz,
        "z" => Rotation::Z,
        "none" => Rotation::None,
        _ => return invalid("option '-rot' is xyz, z or none"),
    };
    let mut log = Vec::new();

    let mut system = match &target {
        Some(path) => Configuration::read_without_chains(path)?,
        None => Configuration::empty(""),
    };
    system.v = None;
    let replaceable = match options.value("replace") {
        Some(selection) => replaceable(selection, &system)?,
        None => Vec::new(),
    };
    if let Some(edges) = edges {
        system.pbc_type = PbcType::Xyz;
        system.box_ = Default::default();
        (0..3).for_each(|d| system.box_[d][d] = edges[d]);
    }
    let count = match concentration {
        Some(c) => number_for_concentration(&system, c)?,
        None => count,
    };
    let molecule =
        Configuration::read_without_chains(&file(&options, "ci", "gro").unwrap_or_default())?;
    if target.is_none() {
        system.title.clone_from(&molecule.title);
    }
    let place = match &places {
        Some(path) => {
            let table = xvg::read(&std::fs::read(path).map_err(failed("read", path))?)?;
            let row = |r: Vec<f64>| <[f64; 3]>::try_from(r).ok();
            let Some(list) = table.into_iter().map(row).collect::<Option<Vec<_>>>() else {
                return invalid("Expected 3 columns (x/y/z coordinates) in the file for -ip");
            };
            if list.is_empty() {
                return invalid("No positions in the file for -ip");
            }
            Place::Near(list, options.vector("dr")?.unwrap_or_default())
        }
        None => Place::Random(count),
    };
    let seed = match options.number("seed")?.unwrap_or(0) {
        0 => random_seed() as i32,
        seed => seed,
    };
    log.push(format!("Using random seed {seed}"));
    let settings = Settings {
        place,
        attempts: options.number("try")?.unwrap_or(10),
        seed,
        default_distance: options.number("radius")?.unwrap_or(0.105),
        scale: options.number("scale")?.unwrap_or(0.57),
        rotation,
    };
    let types = residue_types()?;
    let radii = atom_property(Property::Radius, &types, &mut log)?;
    insert(&mut system, &molecule, &replaceable, &radii, &settings, &mut log)?;
    log.push(format!(
        "\nOutput configuration contains {} atoms in {} residues",
        system.atoms.len(),
        system.atoms.resinfo.len()
    ));
    if !options.switch("quiet") {
        log.iter().try_for_each(|line| say(messages, &format!("{line}\n")))?;
    }
    let output = file(&options, "o", "gro").unwrap_or_default();
    write(&output, &system.to_file(&output)?, messages)
}
