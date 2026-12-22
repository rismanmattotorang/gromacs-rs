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
// Ported from: src/gromacs/gmxpreprocess/editconf.cpp @ ee69e670
//! `gmx editconf`: changes a structure and its box, and converts between formats.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use gmx_core::{GmxError, GmxResult};
use gmx_io::atom_properties::{AtomProperties, Property};
use gmx_io::index::IndexGroup;
use gmx_io::pdb::Connections;
use gmx_io::tpr;
use gmx_prep::configuration::Configuration;
use gmx_prep::edit::{self, BoxShape, Changes, Charges, Extras, Format, Radii};

use crate::grompp::{file, write};
use crate::mdrun::failed;
use crate::options::{Kind, Opt, Options, help, say};
use crate::select::{self, atom_property, residue_types};

const OPTIONS: [Opt; 32] = [
    Opt { name: "f", kind: Kind::Value(Some("conf.gro")), help: "structure to change" },
    Opt { name: "n", kind: Kind::OptionalValue("index.ndx"), help: "groups of atoms" },
    Opt { name: "o", kind: Kind::OptionalValue("out.gro"), help: "the changed structure" },
    Opt {
        name: "mead",
        kind: Kind::OptionalValue("mead.pqr"),
        help: "structure with the charges and radii of a run input file, instead of -o",
    },
    Opt { name: "bf", kind: Kind::OptionalValue("bfact.dat"), help: "B-factors for a PDB file" },
    Opt { name: "ndef", kind: Kind::Switch(false), help: "choose from the default groups" },
    Opt {
        name: "visbox",
        kind: Kind::Values(None),
        help: "draw so many boxes in a PDB file, or with -1 write the images of the box",
    },
    Opt {
        name: "bt",
        kind: Kind::Value(Some("triclinic")),
        help: "kind of box: triclinic, cubic, dodecahedron or octahedron",
    },
    Opt { name: "box", kind: Kind::Values(None), help: "edges of the box (nm)" },
    Opt { name: "angles", kind: Kind::Values(None), help: "its angles bc, ac and ab (degrees)" },
    Opt { name: "d", kind: Kind::Value(None), help: "least distance from the box (nm)" },
    Opt { name: "c", kind: Kind::Switch(false), help: "move to the centre; with -box and -d too" },
    Opt { name: "center", kind: Kind::Values(None), help: "another place for the centre (nm)" },
    Opt {
        name: "aligncenter",
        kind: Kind::Values(Some("0 0 0")),
        help: "the point around which -align turns (nm)",
    },
    Opt { name: "align", kind: Kind::Values(None), help: "turn the principal axis to this" },
    Opt { name: "translate", kind: Kind::Values(None), help: "move by this (nm)" },
    Opt { name: "rotate", kind: Kind::Values(None), help: "turn around x, y and z (degrees)" },
    Opt { name: "princ", kind: Kind::Switch(false), help: "turn the principal axes to x, y, z" },
    Opt { name: "scale", kind: Kind::Values(None), help: "factors for positions and box" },
    Opt { name: "density", kind: Kind::Value(None), help: "scale to this density (g/l)" },
    Opt { name: "pbc", kind: Kind::Switch(false), help: "make molecules whole, crudely" },
    Opt { name: "resnr", kind: Kind::Value(None), help: "number for the first residue" },
    Opt {
        name: "grasp",
        kind: Kind::Switch(false),
        help: "charges as B-factors and radii as occupancies, from a run input file",
    },
    Opt { name: "rvdw", kind: Kind::Value(Some("0.12")), help: "radius if none is known (nm)" },
    Opt {
        name: "sig56",
        kind: Kind::Switch(false),
        help: "radii from the minimum of the potential, not its zero",
    },
    Opt { name: "vdwread", kind: Kind::Switch(false), help: "radii from the library" },
    Opt { name: "atom", kind: Kind::Switch(false), help: "B-factors are for atoms, not residues" },
    Opt { name: "legend", kind: Kind::Switch(false), help: "add atoms with a range of B-factors" },
    Opt { name: "label", kind: Kind::Value(None), help: "chain identifier of all residues" },
    Opt { name: "conect", kind: Kind::Switch(false), help: "add the bonds of a run input file" },
    Opt { name: "h", kind: Kind::Switch(false), help: "show this text" },
    Opt { name: "quiet", kind: Kind::Switch(false), help: "tell only what is wrong" },
];

fn invalid(text: &str) -> GmxError {
    GmxError::InvalidInput(text.into())
}

fn changes(options: &Options) -> GmxResult<Changes> {
    let shapes = [
        ("triclinic", BoxShape::Triclinic),
        ("cubic", BoxShape::Cubic),
        ("dodecahedron", BoxShape::Dodecahedron),
        ("octahedron", BoxShape::Octahedron),
    ];
    // The beginning of a name is enough.
    let shape = options.value("bt").unwrap_or_default();
    let shape = shapes.iter().find(|(name, _)| !shape.is_empty() && name.starts_with(shape));
    let shape = shape
        .ok_or_else(|| invalid("option '-bt' is triclinic, cubic, dodecahedron or octahedron"))?;
    let label = options.value("label").map(|l| l.bytes().next().unwrap_or(0));
    let align = options.vector("align")?;
    let pivot = options.vector("aligncenter")?.unwrap_or_default();
    Ok(Changes {
        with_groups: options.value("n").is_some() || options.switch("ndef"),
        make_whole: options.switch("pbc"),
        orient: options.switch("princ"),
        scale: options.vector("scale")?,
        density: options.number("density")?,
        align: align.map(|a| (a, pivot)),
        translate: options.vector("translate")?,
        rotate: options.vector("rotate")?,
        shape: shape.1,
        edges: options.vector("box")?,
        angles: options.vector("angles")?,
        distance: options.number("d")?,
        to_center: options.is_set("c").then(|| options.switch("c")),
        center: options.vector("center")?,
        first_residue: options.number("resnr")?,
        chain: label,
    })
}

/// Runs `gmx editconf` with the arguments after its name. Groups are asked for and read from
/// `input`.
///
/// # Errors
/// `InvalidInput` for wrong options and files, and those of [`edit::change`], [`edit::write`]
/// and of the files.
pub fn command(
    args: &[String],
    input: &mut dyn BufRead,
    messages: &mut dyn Write,
) -> GmxResult<()> {
    let options = Options::parse(&OPTIONS, args)?;
    if options.switch("h") {
        let summary = "gmx editconf: changes a structure and its box, and converts between \
                       formats\n\nWith -n or -ndef groups are asked for. -princ always asks.";
        return say(messages, &help(summary, &OPTIONS));
    }
    let changes = changes(&options)?;
    let extension = |path: &Path| {
        path.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default()
    };
    let structure = file(&options, "f", "gro").unwrap_or_default();
    let mead = file(&options, "mead", "pqr");
    // Of the names that can be written, only that one is for the other option.
    let is_wrong = |name: &str, path: &Option<PathBuf>| {
        path.as_ref().is_some_and(|p| (extension(p) == "pqr") != (name == "mead"))
    };
    for (name, path) in [("mead", &mead), ("o", &file(&options, "o", "gro"))] {
        if is_wrong(name, path) {
            let path = path.clone().unwrap_or_default();
            let path = path.display();
            return Err(GmxError::InvalidInput(format!(
                "The file name {path} cannot be used for -{name}"
            )));
        }
    }
    let charges = match (&mead, options.switch("grasp")) {
        (Some(_), _) => Some(Charges::Occupancy),
        (None, true) => Some(Charges::BFactor),
        (None, false) => None,
    };
    let output = mead.or_else(|| file(&options, "o", "gro"));
    let output = output.unwrap_or_else(|| PathBuf::from("out.gro"));
    let format = match extension(&output).as_str() {
        "pdb" => Format::Pdb,
        "pqr" => Format::Pqr,
        _ => Format::Simple,
    };
    let with_bonds = options.switch("conect");
    if charges == Some(Charges::BFactor) && format != Format::Pdb {
        return Err(invalid("Output file should be a .pdb file when using the -grasp option"));
    }
    if with_bonds && format != Format::Pdb {
        return Err(invalid("Output file should be a .pdb file when using the -conect option"));
    }
    let is_run_input = extension(&structure) == "tpr";
    if (charges.is_some() || with_bonds) && !is_run_input {
        return Err(invalid(
            "Input file should be a .tpr file when using the -mead, -grasp, or -conect options",
        ));
    }

    let mut log = Vec::new();
    if changes.scale.is_some() && changes.density.is_some() {
        log.push("WARNING: setting -density overrides -scale".into());
    }
    let types = residue_types()?;
    let mut data =
        |property| -> GmxResult<AtomProperties> { atom_property(property, &types, &mut log) };
    let mut system = Configuration::read(&structure)?;
    if extension(&structure) == "pdb" {
        system.guess_elements(&data(Property::Element)?);
    }
    let masses = if is_run_input { None } else { Some(data(Property::Mass)?) };
    let mut extras = Extras {
        connections: None,
        charges,
        b_factors: None,
        per_atom: options.switch("atom"),
        legend: options.switch("legend"),
        boxes: None,
    };
    if charges.is_some() || with_bonds {
        let read = std::fs::read(&structure).map_err(failed("read", &structure))?;
        let mtop = tpr::read_without_inputrec(&read)?.mtop;
        let mtop = mtop.ok_or_else(|| invalid("The run input has no topology"))?;
        if let Some(charges) = charges {
            let radii = Radii {
                from_database: options.switch("vdwread"),
                at_minimum: options.switch("sig56"),
                default: options.number("rvdw")?.unwrap_or(0.12),
            };
            edit::set_charges(&mut system, &mtop, charges, radii, &data(Property::Radius)?)?;
        }
        extras.connections = with_bonds.then(|| Connections::from_topology(&mtop));
    }
    if let Some(grid) = options.vector("visbox")? {
        if grid[0] > 0.0 {
            if changes.with_groups {
                return Err(invalid("Sorry, can not visualize box with index groups"));
            }
            if format != Format::Pdb {
                return Err(invalid("Sorry, can only visualize box with a pdb file"));
            }
            extras.boxes = Some(grid);
        } else if grid[0] == -1.0 {
            let path = Path::new("images.pdb");
            let images = edit::images(system.pbc_type, &system.box_)?;
            write(path, &images.to_file(path)?, messages)?;
        }
    }
    if let Some(path) = file(&options, "bf", "dat") {
        extras.b_factors = Some(std::fs::read(&path).map_err(failed("read", &path))?);
    }

    let index = file(&options, "n", "ndx");
    let mut groups: Option<Vec<IndexGroup>> = None;
    let mut choose = |question: &str, system: &Configuration| {
        if groups.is_none() {
            groups = Some(select::groups(index.as_deref(), &system.atoms)?);
        }
        say(messages, &format!("\n{question}\n"))?;
        let group = select::select(groups.as_deref().unwrap_or_default(), input, messages)?;
        let atoms = group.atoms.iter().map(|a| usize::try_from(*a).unwrap_or(usize::MAX));
        let atoms: Vec<usize> = atoms.collect();
        if atoms.iter().any(|a| *a >= system.atoms.len()) {
            return Err(invalid("The group has atoms that the structure does not have"));
        }
        Ok(atoms)
    };
    edit::change(&mut system, &changes, masses.as_ref(), &mut choose, &mut log)?;
    let made = edit::write(&mut system, &output, format, &changes, &extras, &mut choose, &mut log)?;
    if !options.switch("quiet") {
        log.iter().try_for_each(|line| say(messages, &format!("{line}\n")))?;
    }
    write(&output, &made, messages)
}
