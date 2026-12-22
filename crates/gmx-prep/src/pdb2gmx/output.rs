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
// Ported from: src/gromacs/gmxpreprocess/pdb2gmx.cpp @ ee69e670

//! The parts of topology files around the molecules.

use std::fmt::Write;
use std::path::Path;

use gmx_core::GmxResult;
use gmx_io::ctext::format_general;
use gmx_io::pdb::{is_dummy_mass, is_hydrogen};

use super::database::ForceField;
use super::invalid;
use super::model::Model;
use super::selection::water_file;

/// The comment at the top of a file (`print_top_comment`). `made_by` is the program.
pub(super) fn heading(file: &str, is_include: bool, made_by: &str, force_field: &Path) -> String {
    let kind = if is_include { "include" } else { "standalone" };
    let mut out = format!(
        ";\n;\tFile '{file}' was generated\n;\tBy {made_by}\n;\n;\tThis is a {kind} topology \
         file\n;\n"
    );
    if force_field.is_absolute() {
        let dir = force_field.parent().unwrap_or(force_field).display();
        let _ = write!(
            out,
            ";\tForce field data was read from:\n;\t{dir}\n;\n;\tNote:\n;\tThis might be a \
             non-standard force field location. When you use this topology, the\n;\tforce field \
             must either be present in the current directory, or the location\n;\tspecified in \
             the GMXLIB path variable or with the 'include' mdp file option.\n;\n\n"
        );
    } else {
        out.push_str(
            ";\tForce field was read from current directory or a relative path - path added.\n\
             ;\n\n",
        );
    }
    out
}

/// What comes before the molecules in the topology of a system (`print_top_header`).
pub(super) fn parameters(force_field: &ForceField, hydrogen_mass_factor: f32) -> String {
    let heavy = if hydrogen_mass_factor == 2.0 {
        "; Using deuterium instead of hydrogen\n\n"
    } else if hydrogen_mass_factor == 4.0 {
        "#define HEAVY_H\n\n"
    } else {
        ""
    };
    let file = force_field.dir().join("forcefield.itp");
    format!("{heavy}; Include forcefield parameters\n#include \"{}\"\n\n", file.display())
}

/// What comes after the molecules (`print_top_mols`).
pub(super) fn system(
    title: &str,
    force_field: &ForceField,
    water: Option<&str>,
    includes: &[String],
    molecules: &[(String, usize)],
) -> GmxResult<String> {
    let mut out = String::new();
    if !includes.is_empty() {
        out.push_str("; Include chain topologies\n");
        for include in includes {
            let _ = writeln!(out, "#include \"{include}\"");
        }
        out.push('\n');
    }
    if let Some(water) = water {
        let file = force_field.find(&water_file(water)).ok_or_else(|| {
            invalid(format!("There is no topology for the water model '{water}'"))
        })?;
        let _ = write!(
            out,
            "; Include water topology\n#include \"{}\"\n\n#ifdef POSRES_WATER\n; Position \
             restraint for each water oxygen\n[ position_restraints ]\n;  i funct       fcx        \
             fcy        fcz\n   1    1       1000       1000       1000\n#endif\n\n",
            file.display()
        );
        let ions = force_field.find(&format!("ions_{water}.itp"));
        if let Some(ions) = ions.or_else(|| force_field.find("ions.itp")) {
            let ions = ions.display();
            let _ = write!(out, "; Include topology for ions\n#include \"{ions}\"\n\n");
        }
    }
    let title = if title.is_empty() { "Protein" } else { title };
    let _ = write!(out, "[ system ]\n; Name\n{title}\n\n[ molecules ]\n");
    let _ = writeln!(out, "; {:<15} {:>5}", "Compound", "#mols");
    for (name, count) in molecules {
        let _ = writeln!(out, "{name:<15} {count:>5}");
    }
    Ok(out)
}

/// Position restraints for all atoms but hydrogens (`write_posres`).
pub(super) fn position_restraints(model: &Model, force_constant: f32) -> String {
    let mut out = String::from(
        "; In this topology include file, you will find position restraint\n; entries for all \
         the heavy atoms in your original pdb file.\n; This means that all the protons which \
         were added by pdb2gmx are\n; not restrained.\n\n[ position_restraints ]\n; atom  \
         type      fx      fy      fz\n",
    );
    let k = format_general(f64::from(force_constant), 6, false);
    for (i, atom) in model.atoms.iter().enumerate() {
        if !is_hydrogen(&atom.name) && !is_dummy_mass(&atom.name) {
            let _ = writeln!(out, "{:>6}{:>6}  {k}  {k}  {k}", i + 1, 1);
        }
    }
    out
}
