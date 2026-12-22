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
// Ported from: src/gromacs/gmxpreprocess/pdb2top.cpp @ ee69e670

//! The force field and the water model that a user wants.

use std::path::{Path, PathBuf};

use gmx_core::GmxResult;

use super::database::{ForceField, Lines, Words, file_names, read_file};
use super::dialog::Dialog;
use super::invalid;

const ENDING: &str = ".ff";

struct Candidate {
    dir: PathBuf,
    name: String,
    description: String,
}

/// Finds a force field by name, or lets the user choose one if there are several
/// (`choose_ff`). Force fields are directories with names in `.ff`, here or in the `library`.
///
/// # Errors
/// `InvalidInput` if there is no such force field, or if it is in several directories of the
/// library.
pub fn choose_force_field(
    name: Option<&str>,
    library: &[PathBuf],
    dialog: &mut Dialog,
) -> GmxResult<ForceField> {
    let here = Path::new(".");
    let mut dirs = vec![here];
    for dir in library {
        if !dirs[1..].contains(&dir.as_path()) {
            dirs.push(dir);
        }
    }
    let mut list = Vec::new();
    for dir in dirs {
        // A directory that is not there has no force fields.
        for file in file_names(dir, ENDING).unwrap_or_default() {
            if dir.join(&file).join("forcefield.itp").exists() {
                let name = file.strip_suffix(ENDING).unwrap_or(&file).to_owned();
                list.push(Candidate { dir: dir.to_owned(), description: name.clone(), name });
            }
        }
    }
    let path = |c: &Candidate| ForceField::new(c.dir.join(format!("{}{ENDING}", c.name)));
    if let Some(name) = name {
        let found: Vec<&Candidate> = list.iter().filter(|c| c.name == name).collect();
        return match found[..] {
            [] => Err(invalid(format!(
                "Could not find force field '{name}' in current directory, install tree or \
                 GMXLIB path."
            ))),
            [one] => Ok(path(one)),
            [first, ..] if first.dir == here => {
                dialog.say(&format!(
                    "Force field '{name}' occurs in {} places. The one in the current directory \
                     is used. Use interactive selection (not the -ff option) if you would prefer \
                     a different one.",
                    found.len()
                ))?;
                Ok(path(first))
            }
            _ => Err(invalid(format!(
                "Force field '{name}' occurs in {} places, but not in the current directory.\n\
                 Run without the -ff switch and select the force field interactively.",
                found.len()
            ))),
        };
    }
    match &list[..] {
        [] => {
            return Err(invalid(
                "No force fields found (files with name 'forcefield.itp' in subdirectories \
                 ending on '.ff')",
            ));
        }
        [one] => return Ok(path(one)),
        _ => {}
    }
    for candidate in &mut list {
        let doc = candidate.dir.join(format!("{}{ENDING}/forcefield.doc", candidate.name));
        if doc.exists() {
            let text = read_file(&doc)?;
            let mut lines = Lines::new(&text);
            lines.next()?;
            candidate.description = lines.line;
        }
    }
    // Those of a directory are in alphabetical order, with deprecated ones at the end.
    let key = |c: &Candidate| {
        (c.description.starts_with('['), c.description.to_ascii_uppercase().into_bytes())
    };
    for i in 0..list.len() {
        for j in i + 1..list.len() {
            if list[i].dir == list[j].dir && key(&list[i]) > key(&list[j]) {
                list.swap(i, j);
            }
        }
    }
    dialog.say("Select the Force Field:")?;
    for (i, candidate) in list.iter().enumerate() {
        if i == 0 || list[i - 1].dir != candidate.dir {
            if candidate.dir == here {
                dialog.say("From current directory:")?;
            } else {
                dialog.say(&format!("From '{}':", candidate.dir.display()))?;
            }
        }
        dialog.say(&format!("{:>2}: {}", i + 1, candidate.description))?;
    }
    let chosen = dialog.choice(list.len())?;
    let name = &list[chosen].name;
    if list[..chosen].iter().any(|c| c.name == *name) {
        return Err(invalid(format!(
            "Can only select the first of multiple force field entries with directory name \
             '{name}{ENDING}' in the list. If you want to use the next entry, run in a different \
             directory, set GMXLIB to point to the desired force field first, and/or rename or \
             move the force field directory present in the current working directory."
        )));
    }
    Ok(path(&list[chosen]))
}

/// The name of a file of a water model.
pub(super) fn water_file(water: &str) -> String {
    Path::new(water).with_extension("itp").display().to_string()
}

/// Finds a water model (`choose_watermodel`): `none`, one with a name, or with `select` one
/// that the user chooses from those that the force field lists.
///
/// # Errors
/// `InvalidInput` if the force field has no topology for it.
pub fn choose_water(
    name: &str,
    force_field: &ForceField,
    dialog: &mut Dialog,
) -> GmxResult<Option<String>> {
    let check = |name: &str| {
        let file = water_file(name);
        if force_field.find(&file).is_some() {
            return Ok(Some(name.to_owned()));
        }
        Err(invalid(format!(
            "The topology file '{}' for the selected water model '{name}' can not be found in \
             the force field directory. Select a different water model.",
            force_field.dir().join(file).display()
        )))
    };
    match name {
        "none" => return Ok(None),
        "select" => {}
        _ => return check(name),
    }
    let Some(file) = force_field.find("watermodels.dat") else {
        dialog.say("No file 'watermodels.dat' found, will not include a water model")?;
        return Ok(None);
    };
    dialog.say("Select the Water Model:")?;
    let text = read_file(&file)?;
    let mut lines = Lines::new(&text);
    let mut models = Vec::new();
    while lines.next()? {
        let mut words = Words::new(&lines.line);
        if let Some(name) = words.next() {
            models.push(name);
            dialog.say(&format!("{:>2}: {}", models.len(), words.rest().trim_start()))?;
        }
    }
    dialog.say(&format!("{:>2}: None", models.len() + 1))?;
    let chosen = dialog.choice(models.len() + 1)?;
    models.get(chosen).map_or(Ok(None), |name| check(name))
}
