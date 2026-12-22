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
// Ported from: src/gromacs/mdrun/mdmodules.cpp @ ee69e670
//! The run parameters of the MD modules: output control, electric fields, density-guided
//! simulation, QM/MM with CP2K, Colvars, neural network potentials and the fast multipole
//! method. They are kept as a tree, which the run input file has.
//!
//! What each module declares comes from `mdtypes/output_control.cpp`,
//! `applied_forces/electricfield.cpp`, `densityfitting/densityfittingoptions.cpp`,
//! `qmmm/qmmmoptions.cpp`, `colvars/colvarsoptions.cpp`, `nnpot/nnpotoptions.cpp`,
//! `fmm/fmm_mdpoptions.cpp` and `fmm/fmmoptions.cpp`; the conversions from
//! `options/treesupport.cpp` and `options/basicoptions.cpp`.

use gmx_core::{GmxError, GmxResult};
use gmx_io::kvt::{KvtObject, KvtValue};

use crate::mdp::{FromWord, Mdp, general, line, words};
use crate::warnings::Warnings;

/// The type of a parameter with its default value.
#[derive(Debug, Clone, Copy)]
enum Kind {
    Bool(bool),
    Int(i32),
    Int64(i64),
    Real(f32),
    Text(&'static str),
    /// One of the names; the first is the default. The beginning of a name is enough.
    Name(&'static [&'static str]),
    /// This number of real numbers, kept as text, or nothing.
    Vector(usize),
}

/// A parameter of a module.
#[derive(Debug, Clone, Copy)]
struct Parameter {
    /// Its name in the tree.
    name: &'static str,
    kind: Kind,
    /// The comment above it in a parameter file.
    comment: Option<&'static str>,
}

const fn p(name: &'static str, kind: Kind) -> Parameter {
    Parameter { name, kind, comment: None }
}

const fn c(name: &'static str, kind: Kind, comment: &'static str) -> Parameter {
    Parameter { name, kind, comment: Some(comment) }
}

/// A module whose parameters are called `module-name` in a parameter file.
#[derive(Debug, Clone, Copy)]
struct Module {
    name: &'static str,
    title: &'static str,
    /// In the order of the tree.
    parameters: &'static [Parameter],
    /// Those written to a parameter file when the module is active, after the first.
    written: &'static [&'static str],
}

const DENSITY_FITTING: Module = Module {
    name: "density-guided-simulation",
    title: "; Density guided simulation",
    parameters: &[
        p("active", Kind::Bool(false)),
        p("group", Kind::Text("protein")),
        c(
            "similarity-measure",
            Kind::Name(&["inner-product", "relative-entropy", "cross-correlation"]),
            "; Similarity measure between densities: inner-product, relative-entropy, or \
             cross-correlation",
        ),
        c(
            "atom-spreading-weight",
            Kind::Name(&["unity", "mass", "charge"]),
            "; Atom amplitude for spreading onto grid: unity, mass, or charge",
        ),
        p("force-constant", Kind::Real(1e9)),
        p("gaussian-transform-spreading-width", Kind::Real(0.2)),
        p("gaussian-transform-spreading-range-in-multiples-of-width", Kind::Real(4.0)),
        c(
            "reference-density-filename",
            Kind::Text("reference.mrc"),
            "; Reference density file location as absolute path or relative to the gmx mdrun \
             calling location",
        ),
        p("nst", Kind::Int64(1)),
        c(
            "normalize-densities",
            Kind::Bool(true),
            "; Normalize the sum of density voxel values to one",
        ),
        c("adaptive-force-scaling", Kind::Bool(false), "; Apply adaptive force scaling"),
        c(
            "adaptive-force-scaling-time-constant",
            Kind::Real(4.0),
            "; Time constant for adaptive force scaling in ps",
        ),
        p("shift-vector", Kind::Vector(3)),
        p("transformation-matrix", Kind::Vector(9)),
    ],
    written: &[
        "group",
        "similarity-measure",
        "atom-spreading-weight",
        "force-constant",
        "gaussian-transform-spreading-width",
        "gaussian-transform-spreading-range-in-multiples-of-width",
        "reference-density-filename",
        "nst",
        "normalize-densities",
        "adaptive-force-scaling",
        "adaptive-force-scaling-time-constant",
    ],
};

const QMMM: Module = Module {
    name: "qmmm-cp2k",
    title: "; QM/MM with CP2K",
    parameters: &[
        p("active", Kind::Bool(false)),
        c("qmgroup", Kind::Text("System"), "; Index group with QM atoms"),
        c(
            "qmmethod",
            Kind::Name(&[
                "PBE",
                "PBE-D3",
                "BLYP",
                "BLYP-D3",
                "PBE0",
                "PBE0-D3",
                "B3LYP",
                "B3LYP-D3",
                "CAM-B3LYP",
                "CAM-B3LYP-D3",
                "WB97X",
                "WB97X-D3",
                "SCC-DFTB",
                "GFN1-xTB",
                "GFN2-xTB",
                "INPUT",
            ]),
            "; Method for QM calculations",
        ),
        c(
            "dftb-electrostatic-coupling",
            Kind::Name(&["point-charge", "gauss"]),
            "; QM/MM electrostatic coupling scheme for tight-binding methods",
        ),
        c("qmfilenames", Kind::Text(""), "; Names of CP2K files during simulation"),
        c("qmcharge", Kind::Int(0), "; QM charge"),
        c("qmmultiplicity", Kind::Int(1), "; QM multiplicity"),
    ],
    written: &[
        "qmgroup",
        "qmmethod",
        "dftb-electrostatic-coupling",
        "qmcharge",
        "qmmultiplicity",
        "qmfilenames",
    ],
};

const COLVARS: Module = Module {
    name: "colvars",
    title: "; Colvars bias",
    parameters: &[
        p("active", Kind::Bool(false)),
        c("configfile", Kind::Text(""), "; colvars config file"),
        c("seed", Kind::Int(-1), "; Colvars seed"),
    ],
    written: &["configfile", "seed"],
};

const NNPOT: Module = Module {
    name: "nnpot",
    title: "; Neural Network potential",
    parameters: &[
        p("active", Kind::Bool(false)),
        p("modelfile", Kind::Text("model.pt")),
        p("input-group", Kind::Text("System")),
        p("link-type", Kind::Text("H")),
        p("link-distance", Kind::Real(0.1)),
        p("pair-cutoff", Kind::Real(0.0)),
        p("embedding", Kind::Name(&["mechanical", "electrostatic-model"])),
        p("nnp-charge", Kind::Real(0.0)),
    ],
    written: &[
        "modelfile",
        "input-group",
        "link-type",
        "link-distance",
        "pair-cutoff",
        "embedding",
        "nnp-charge",
    ],
};

const FMM_BACKENDS: &[&str] = &["inactive", "exafmm", "fmsolvr"];

const FMM: Module = Module {
    name: "fmm",
    title: "; Fast Multipole Method",
    parameters: &[
        p("backend", Kind::Name(FMM_BACKENDS)),
        p("exafmm-order", Kind::Int(6)),
        p("exafmm-direct-range", Kind::Int(2)),
        p("exafmm-direct-provider", Kind::Name(&["GROMACS", "FMM"])),
        p("exafmm-tree-type", Kind::Name(&["uniform", "adaptive"])),
        p("exafmm-tree-depth", Kind::Int(0)),
        p("exafmm-max-particles-per-cell", Kind::Int(0)),
        p("fmsolvr-order", Kind::Int(8)),
        p("fmsolvr-direct-range", Kind::Int(1)),
        // The default of this one is the second name, see `default_value`.
        p("fmsolvr-direct-provider", Kind::Name(&["GROMACS", "FMM"])),
        p("fmsolvr-dipole-compensation", Kind::Bool(true)),
        p("fmsolvr-tree-depth", Kind::Int(3)),
        p("fmsolvr-sparse", Kind::Bool(false)),
    ],
    written: &[],
};

/// Names in a parameter file, and the parameters they are in the section `output-control`.
const OUTPUT_CONTROL: [(&str, Parameter); 10] = [
    ("nstlog", p("nstlog", Kind::Int(1000))),
    ("nstxout", p("nstxout", Kind::Int(0))),
    ("nstvout", p("nstvout", Kind::Int(0))),
    ("nstfout", p("nstfout", Kind::Int(0))),
    ("nstenergy", p("nstenergy", Kind::Int(1000))),
    ("nstxout-compressed", p("nstxout-compressed", Kind::Int(0))),
    ("compressed-x-precision", p("x-compression-precision", Kind::Real(1000.0))),
    ("nstcalcenergy", p("nstcalcenergy", Kind::Int(100))),
    ("compressed-x-grps", p("compressed-x-groups", Kind::Text(""))),
    ("energygrps", p("energy-groups", Kind::Text(""))),
];

const FIELD_COMMENT: &str = "; Electric fields
; Format for electric-field-x, etc. is: four real variables:
; amplitude (V/nm), frequency omega (1/ps), time for the pulse peak (ps),
; and sigma (ps) width of the pulse. Omega = 0 means static field,
; sigma = 0 means no pulse, leaving the field to be a cosine function.
";
const FIELD_PARAMETERS: [&str; 4] = ["E0", "omega", "t0", "sigma"];

fn invalid(message: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(message.into())
}

fn default_value(parameter: &Parameter) -> KvtValue {
    match parameter.kind {
        Kind::Bool(v) => KvtValue::Bool(v),
        Kind::Int(v) => KvtValue::Int(v),
        Kind::Int64(v) => KvtValue::Int64(v),
        Kind::Real(v) => KvtValue::Float(v),
        Kind::Text(v) => KvtValue::String(v.to_owned()),
        Kind::Vector(_) => KvtValue::String(String::new()),
        Kind::Name(names) => {
            let n = usize::from(parameter.name == "fmsolvr-direct-provider");
            KvtValue::String(names.get(n).copied().unwrap_or_default().to_owned())
        }
    }
}

/// The value of a parameter from its text, as the transformation of parameter files does it.
fn convert(kind: Kind, text: &str) -> GmxResult<KvtValue> {
    Ok(match kind {
        Kind::Bool(_) => KvtValue::Bool(bool::from_word(text)?),
        Kind::Int(_) => KvtValue::Int(i32::from_word(text)?),
        Kind::Int64(_) => KvtValue::Int64(i64::from_word(text)?),
        Kind::Real(_) => KvtValue::Float(f32::from_word(text)?),
        Kind::Text(_) | Kind::Name(_) => KvtValue::String(text.to_owned()),
        Kind::Vector(n) => {
            let values = words(text);
            if !values.is_empty() && values.len() != n {
                return Err(invalid(format!(
                    "Expected empty string or string with {n} elements to convert, but \
                     received {} elements instead.",
                    values.len()
                )));
            }
            for v in values {
                f32::from_word(v)?;
            }
            KvtValue::String(text.to_owned())
        }
    })
}

/// `findEnumValue`: the shortest of the names that begin with `text`.
fn full_name(names: &[&'static str], text: &str) -> GmxResult<&'static str> {
    // `min_by_key` gives the first of equal lengths.
    names.iter().filter(|n| n.starts_with(text)).min_by_key(|n| n.len()).copied().ok_or_else(|| {
        invalid(format!("Invalid value: {text}. Allowed values: {}.", names.join(", ")))
    })
}

/// The value of a parameter that the file has. When its text cannot be converted, that is a
/// message with the number of the parameter, and there is no value.
fn read(mdp: &Mdp, name: &str, kind: Kind, errors: &mut Vec<(usize, String)>) -> Option<KvtValue> {
    let (place, text) = mdp.given(name)?;
    match convert(kind, text) {
        Ok(value) => Some(value),
        Err(e) => {
            let context = match kind {
                Kind::Vector(n) => format!(
                    "Reading {} real values as vector while parsing the .mdp input failed in \
                     density-guided-simulation.\n    ",
                    if n == 3 { "three" } else { "nine" }
                ),
                _ => String::new(),
            };
            errors.push((
                place,
                format!("Error in mdp option \"{}\":\n  {context}{}", mdp.name(place), e.message()),
            ));
            None
        }
    }
}

fn object(properties: Vec<(String, KvtValue)>) -> KvtValue {
    KvtValue::Object(KvtObject { properties })
}

fn field(mdp: &Mdp, dimension: &str, errors: &mut Vec<(usize, String)>) -> Vec<(String, KvtValue)> {
    let mut values = [0.0f32; 4];
    if let Some((place, text)) = mdp.given(&format!("electric-field-{dimension}")) {
        let read = || -> GmxResult<Option<[f32; 4]>> {
            let mut values = [0.0; 4];
            let given = words(text);
            if given.is_empty() {
                return Ok(None);
            }
            if given.len() != 4 {
                return Err(invalid("Please specify E0 omega t0 sigma for electric fields"));
            }
            for (v, word) in values.iter_mut().zip(given) {
                *v = f32::from_word(word)?;
            }
            Ok(Some(values))
        };
        match read() {
            Ok(given) => values = given.unwrap_or_default(),
            Err(e) => errors.push((
                place,
                format!("Error in mdp option \"{}\":\n  {}", mdp.name(place), e.message()),
            )),
        }
    }
    let value = |(name, v): (&str, f32)| (name.to_owned(), KvtValue::Float(v));
    FIELD_PARAMETERS.into_iter().zip(values).map(value).collect()
}

const MODULES: [&Module; 5] = [&DENSITY_FITTING, &QMMM, &COLVARS, &NNPOT, &FMM];

/// `MDModules::initMdpTransform` and `adjustInputrecBasedOnModules`: the parameters of all
/// modules, those not in the file with their defaults. They are marked as known in `mdp`.
///
/// # Errors
/// A name is none of those allowed. Values that cannot be converted are errors in `w`.
pub(crate) fn read_modules(mdp: &mut Mdp, w: &mut Warnings) -> GmxResult<KvtObject> {
    let mut errors = Vec::new();
    let mut sections = Vec::new();
    let mut fields = Vec::new();
    for dimension in ["x", "y", "z"] {
        fields.push((dimension.to_owned(), object(field(mdp, dimension, &mut errors))));
        mdp.mark_known(&format!("electric-field-{dimension}"));
    }
    for module in MODULES {
        let mut values = Vec::new();
        for parameter in module.parameters {
            let name = format!("{}-{}", module.name, parameter.name);
            let value = read(mdp, &name, parameter.kind, &mut errors);
            mdp.mark_known(&name);
            values.push((parameter, value));
        }
        sections.push((module.name, values));
    }
    let mut control = Vec::new();
    for (name, parameter) in &OUTPUT_CONTROL {
        control.push((parameter, read(mdp, name, parameter.kind, &mut errors)));
        mdp.mark_known(name);
    }
    sections.push(("output-control", control));
    // The errors come in the order of the parameters.
    errors.sort_by_key(|(place, _)| *place);
    for (_, message) in errors {
        w.error(message);
    }

    let mut applied = vec![("electric-field".to_owned(), object(fields))];
    let mut others = Vec::new();
    for (name, values) in sections {
        let mut properties = Vec::new();
        for (parameter, value) in values {
            let value = match (value, parameter.kind) {
                (Some(KvtValue::String(text)), Kind::Name(names)) => {
                    let name = full_name(names, &text).map_err(|e| w.end(e.message()))?;
                    KvtValue::String(name.to_owned())
                }
                (Some(value), _) => value,
                (None, _) => default_value(parameter),
            };
            properties.push((parameter.name.to_owned(), value));
        }
        let value = object(properties);
        match name {
            "fmm" => others
                .push(("fast-multipole-method".to_owned(), object(vec![(name.to_owned(), value)]))),
            "output-control" => others.push((name.to_owned(), value)),
            _ => applied.push((name.to_owned(), value)),
        }
    }
    let mut properties = vec![("applied-forces".to_owned(), object(applied))];
    properties.append(&mut others);
    let tree = KvtObject { properties };
    // The places for output control are written with the values as they were understood.
    for (name, parameter) in &OUTPUT_CONTROL {
        match tree.get_path(&["output-control", parameter.name]) {
            Some(KvtValue::String(_)) | None => {}
            Some(value) => mdp.set(name, value_text(value)),
        }
    }
    Ok(tree)
}

/// `simpleValueToString`
fn value_text(value: &KvtValue) -> String {
    match value {
        KvtValue::Bool(v) => v.to_string(),
        KvtValue::Int(v) => v.to_string(),
        KvtValue::Int64(v) => v.to_string(),
        KvtValue::Float(v) => general(f64::from(*v)),
        KvtValue::Double(v) => general(*v),
        KvtValue::String(v) => v.clone(),
        _ => String::new(),
    }
}

/// `MDModules::buildMdpOutput` and `writeKeyValueTreeAsMdp`: the parameters of the modules at
/// the end of a parameter file. Those of a module that is not active are left out.
#[must_use]
pub(crate) fn modules_text(tree: &KvtObject) -> String {
    let mut text = String::from(FIELD_COMMENT);
    for dimension in ["x", "y", "z"] {
        let value = |name| {
            tree.get_path(&["applied-forces", "electric-field", dimension, name])
                .map(value_text)
                .unwrap_or_default()
        };
        text +=
            &line(&format!("electric-field-{dimension}"), &FIELD_PARAMETERS.map(value).join(" "));
    }
    for module in MODULES {
        let section = if module.name == "fmm" { "fast-multipole-method" } else { "applied-forces" };
        let value = |name: &str| {
            tree.get_path(&[section, module.name, name]).map(value_text).unwrap_or_default()
        };
        text += "\n";
        text += module.title;
        text += "\n";
        let mut write = |parameter: &Parameter| {
            if let Some(comment) = parameter.comment {
                text += comment;
                text += "\n";
            }
            text += &line(&format!("{}-{}", module.name, parameter.name), &value(parameter.name));
        };
        let Some((first, others)) = module.parameters.split_first() else {
            continue;
        };
        write(first);
        let active = value(first.name);
        if module.name == "fmm" {
            others.iter().filter(|p| p.name.starts_with(&active)).for_each(&mut write);
        } else if active == "true" {
            for name in module.written {
                others.iter().filter(|p| p.name == *name).for_each(&mut write);
            }
        }
    }
    text
}
