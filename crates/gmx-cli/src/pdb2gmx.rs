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

//! `gmx pdb2gmx`: makes a topology for a structure.
//!
//! # Differences from GROMACS
//! * Files are written only if everything succeeds.
//! * `-newrtp`, which writes the building blocks of old force fields in the present format, is
//!   not implemented.

use std::io::{BufRead, Write};
use std::path::Path;

use gmx_core::{GmxError, GmxResult};
use gmx_io::atom_properties::Property;
use gmx_prep::configuration::Configuration;
use gmx_prep::pdb2gmx::dialog::Dialog;
use gmx_prep::pdb2gmx::selection::{choose_force_field, choose_water};
use gmx_prep::pdb2gmx::{
    Library, Merge, Names, Questions, ResidueNames, Settings, Split, VirtualSites, prepare,
};

use crate::grompp::{file, write};
use crate::mdrun::{VERSION, failed};
use crate::options::{Kind, Opt, Options, help, say};
use crate::select::{atom_property, library, library_file, residue_types};

const fn value(name: &'static str, default: &'static str, help: &'static str) -> Opt {
    Opt { name, kind: Kind::Value(Some(default)), help }
}

const fn optional(name: &'static str, default: &'static str, help: &'static str) -> Opt {
    Opt { name, kind: Kind::OptionalValue(default), help }
}

const fn switch(name: &'static str, on: bool, help: &'static str) -> Opt {
    Opt { name, kind: Kind::Switch(on), help }
}

const OPTIONS: [Opt; 36] = [
    value("f", "protein.pdb", "structure"),
    value("o", "conf.gro", "structure with all atoms"),
    value("p", "topol.top", "topology"),
    value("i", "posre.itp", "position restraints"),
    optional("n", "index.ndx", "the old numbers of the atoms in their new order"),
    optional("q", "clean.pdb", "the structure as it is read"),
    value("ff", "select", "force field, asked for by default"),
    value(
        "water",
        "select",
        "water model: select, none, opc, opc3, spc, spce, tip3p, tip4p, tip4pew, tip5p, tips3p",
    ),
    value(
        "chainsep",
        "id_or_ter",
        "where chains begin: id_or_ter, id_and_ter, ter, id, interactive",
    ),
    value("merge", "no", "make chains one molecule: no, all, interactive"),
    switch("inter", false, "ask about all of the next 8"),
    switch("ss", false, "ask about bonds between cysteines"),
    switch("ter", false, "ask about termini"),
    switch("lys", false, "ask about lysines"),
    switch("arg", false, "ask about arginines"),
    switch("asp", false, "ask about aspartic acids"),
    switch("glu", false, "ask about glutamic acids"),
    switch("gln", false, "ask about glutamines"),
    switch("his", false, "ask about histidines, instead of looking at hydrogen bonds"),
    value("angle", "135", "least angle of a hydrogen bond (degrees)"),
    value("dist", "0.3", "longest distance of a hydrogen bond (nm)"),
    value("lb", "0.25", "warn about bonds longer than this (nm)"),
    value("sb", "0.05", "warn about bonds shorter than this (nm)"),
    switch("una", false, "use aromatic rings with united CH atoms"),
    switch("sort", true, "give atoms the order of the force field"),
    switch("ignh", false, "ignore the hydrogens of the structure"),
    switch("missing", false, "go on if atoms are missing, which is dangerous"),
    switch("v", false, "tell more"),
    value("posrefc", "1000", "force constant of the position restraints (kJ/(mol nm^2))"),
    value("vsite", "none", "make atoms virtual sites: none, hydrogens, aromatics"),
    switch("heavyh", false, "make hydrogens four times heavier"),
    switch("deuterate", false, "make hydrogens twice as heavy"),
    switch("cmap", true, "use correction maps"),
    switch("renum", false, "number the residues from 1 on"),
    value("rtpres", "auto", "use the residue names of the force field: auto, no, yes"),
    switch("h", false, "show this text"),
];

/// The choice that an option is for, by the start of a name if no other has that.
fn choose<T: Copy>(options: &Options, name: &str, choices: &[(&str, T)]) -> GmxResult<T> {
    let given = options.value(name).unwrap_or_default();
    let mut found = choices.iter().filter(|c| c.0.starts_with(given));
    let exact = choices.iter().find(|c| c.0 == given);
    match (exact, found.next(), found.next()) {
        (Some(one), ..) | (None, Some(one), None) if !given.is_empty() => Ok(one.1),
        _ => {
            let names: Vec<&str> = choices.iter().map(|c| c.0).collect();
            Err(GmxError::InvalidInput(format!(
                "option '-{name}' is one of {}, not '{given}'",
                names.join(", ")
            )))
        }
    }
}

fn settings(options: &Options) -> GmxResult<Settings> {
    let number = |name| Ok::<f32, GmxError>(options.number(name)?.unwrap_or_default());
    let asks = |name| options.switch("inter") || options.switch(name);
    Ok(Settings {
        split: choose(
            options,
            "chainsep",
            &[
                ("id_or_ter", Split::IdOrTer),
                ("id_and_ter", Split::IdAndTer),
                ("ter", Split::Ter),
                ("id", Split::Id),
                ("interactive", Split::Ask),
            ],
        )?,
        merge: choose(
            options,
            "merge",
            &[("no", Merge::No), ("all", Merge::All), ("interactive", Merge::Ask)],
        )?,
        questions: Questions {
            special_bonds: asks("ss"),
            termini: asks("ter"),
            lys: asks("lys"),
            arg: asks("arg"),
            gln: asks("gln"),
            asp: asks("asp"),
            glu: asks("glu"),
            his: asks("his"),
        },
        min_angle: number("angle")?,
        max_distance: number("dist")?,
        long_bond: number("lb")?,
        short_bond: number("sb")?,
        united_rings: options.switch("una"),
        sort: options.switch("sort"),
        ignore_hydrogens: options.switch("ignh"),
        can_miss: options.switch("missing"),
        verbose: options.switch("v"),
        restraint: number("posrefc")?,
        virtual_sites: choose(
            options,
            "vsite",
            &[
                ("none", VirtualSites::None),
                ("hydrogens", VirtualSites::Hydrogens),
                ("aromatics", VirtualSites::Aromatics),
            ],
        )?,
        heavy_hydrogens: options.switch("heavyh"),
        deuterium: options.switch("deuterate"),
        correction_maps: options.switch("cmap"),
        renumber: options.switch("renum"),
        residue_names: choose(
            options,
            "rtpres",
            &[
                ("auto", ResidueNames::Auto),
                ("no", ResidueNames::Keep),
                ("yes", ResidueNames::Blocks),
            ],
        )?,
        renames_termini: std::env::var_os("GMX_NO_FFRTP_TER_RENAME").is_none(),
    })
}

fn library_text(name: &str) -> GmxResult<String> {
    let path = library_file(Path::new(name))?;
    let data = std::fs::read(&path).map_err(failed("read", &path))?;
    Ok(String::from_utf8_lossy(&data).into_owned())
}

/// Runs `gmx pdb2gmx` with the arguments after its name.
///
/// # Errors
/// `InvalidInput` for wrong options, and those of [`prepare`] and of reading and writing files.
pub fn command(
    args: &[String],
    input: &mut dyn BufRead,
    messages: &mut dyn Write,
) -> GmxResult<()> {
    let options = Options::parse(&OPTIONS, args)?;
    if options.switch("h") {
        let summary = "gmx pdb2gmx: makes a topology for a structure, and adds hydrogens\n\n\
                       Force fields are directories with names in .ff, here or in those that \
                       GMXLIB lists. Each chain gets termini, unless its ends are close enough \
                       to be bonded.";
        return say(messages, &help(summary, &OPTIONS));
    }
    const WATER: [&str; 11] = [
        "select", "none", "opc", "opc3", "spc", "spce", "tip3p", "tip4p", "tip4pew", "tip5p",
        "tips3p",
    ];
    let settings = settings(&options)?;
    let water = choose(&options, "water", &WATER.map(|w| (w, w)))?;
    let path = |name, extension| file(&options, name, extension).unwrap_or_default();
    let (source, topology, restraints) = (path("f", "pdb"), path("p", "top"), path("i", "itp"));
    let output = path("o", "gro");

    let mut log = Vec::new();
    let types = residue_types()?;
    let elements = atom_property(Property::Element, &types, &mut log)?;
    let mut dialog = Dialog::new(input, messages);
    let name = options.value("ff").filter(|n| *n != "select");
    let force_field = choose_force_field(name, &library(), &mut dialog)?;
    let water = choose_water(water, &force_field, &mut dialog)?;
    let library = Library {
        residue_types: types,
        elements,
        atom_names: library_text("xlateat.dat")?,
        special_bonds: library_text("specbond.dat")?,
    };
    let is_pdb = source.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdb"));
    let made = prepare(
        Configuration::read(&source)?,
        is_pdb,
        &force_field,
        water.as_deref(),
        &library,
        &settings,
        Names {
            topology: &topology.display().to_string(),
            restraints: &restraints.display().to_string(),
            made_by: &format!("{VERSION}: gmx pdb2gmx"),
        },
        &mut dialog,
    )?;

    let mut files = vec![(output.clone(), made.structure.to_file(&output)?)];
    if let Some(path) = file(&options, "q", "pdb") {
        let data = made.clean.to_file(&path)?;
        files.push((path, data));
    }
    if let (Some(path), Some(text)) = (file(&options, "n", "ndx"), made.index) {
        files.push((path, text.into_bytes()));
    }
    files.extend(made.files.into_iter().map(|(name, text)| (name.into(), text.into_bytes())));
    for (path, data) in &files {
        write(path, data, messages)?;
    }
    let water = water.map_or(String::new(), |w| format!(" and the {w} water model"));
    say(
        messages,
        &format!(
            "Made a topology from {} with the force field in {}{water}.\n",
            source.display(),
            force_field.dir().display()
        ),
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn choices_can_be_shortened() {
        let read = |line: &str| {
            let args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
            settings(&Options::parse(&OPTIONS, &args).unwrap())
        };
        let made = read("-chainsep id -merge i -vsite h -inter").unwrap();
        assert_eq!((made.split, made.merge), (Split::Id, Merge::Ask));
        assert_eq!(made.virtual_sites, VirtualSites::Hydrogens);
        assert!(made.questions.special_bonds && made.questions.his);
        assert!(read("-chainsep id_").is_err() && read("-merge x").is_err());
        let default = read("").unwrap();
        assert_eq!(default.questions, Questions::default());
        assert_eq!((default.min_angle, default.long_bond), (135.0, 0.25));
    }
}
