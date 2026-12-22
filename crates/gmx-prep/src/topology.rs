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
// Ported from: src/gromacs/gmxpreprocess/topio.cpp @ ee69e670
//! Reading a topology file (`.top`) with all it includes: the force field, the molecule
//! types, and how many molecules of each the system has.
//!
//! The atoms and interactions are those of the file, with the parameters looked up in the
//! force field, bonds turned into constraints, exclusions generated and a molecule type set
//! up for coupling as the run parameters ask. What needs coordinates or all run parameters
//! comes later in `grompp`.
//!
//! Upstream reads the lines with `sscanf` into buffers of fixed size and goes on with
//! undefined values after some mistakes. The port reports an error there; see
//! `docs/findings.md`. Text outside comments has to be UTF-8, which upstream does not ask for.

use std::path::{Path, PathBuf};

use gmx_core::{GmxError, GmxResult};
use gmx_io::ctext::strtol;
use gmx_topology::ifunc::MAX_FORCE_PARAM;
use gmx_topology::{Atom, Atoms, InteractionFunction, MolBlock, ParticleType};

use crate::bonds_to_constraints::{BondConstraints, make_constraints};
use crate::cpp::Preprocessor;
use crate::directives::{Directive, Seen, interaction_function};
use crate::exclusions;
use crate::force_field::{self, CombinationRule, PairMatrix};
use crate::molecule::{self, Context, Coupling};
use crate::scan::{Scan, trim};
use crate::types::{
    AtomType, AtomTypes, BondTypes, Interaction, InteractionTable, Molecule, SymbolTable,
};
use crate::warnings::Warnings;

/// What the run parameters say about reading the topology.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// The parameter `define`: options `-Dname`.
    pub define: String,
    /// The parameter `include`: options `-Idirectory`.
    pub include: String,
    /// Directories with force fields.
    pub library: Vec<PathBuf>,
    /// Bonds to turn into constraints.
    pub constraints: BondConstraints,
    /// A molecule type to couple with λ.
    pub coupling: Option<Coupling>,
    /// Whether the run perturbs the free energy.
    pub free_energy: bool,
    /// Whether missing parameters are taken to be zero (`-zero`).
    pub zero_missing: bool,
    /// Whether electrostatics has its full range (`usingFullElectrostatics`).
    pub full_electrostatics: bool,
    /// Whether Van der Waals interactions are tabulated by the user.
    pub user_vdw: bool,
}

/// A topology file as read.
#[derive(Debug, Clone)]
pub struct Topology {
    /// The name of the system.
    pub name: String,
    /// The non-bonded function: Lennard-Jones or Buckingham.
    pub nonbonded: InteractionFunction,
    /// The combination rule.
    pub combination_rule: CombinationRule,
    /// Power of the repulsion.
    pub repulsion_power: f64,
    /// Scaling of 1-4 electrostatics.
    pub fudge_qq: f32,
    /// Factor that all charges have been multiplied by.
    pub charge_scaling: f64,
    /// Atom types.
    pub atom_types: AtomTypes,
    /// The names of the types in bonded interactions.
    pub bond_types: BondTypes,
    /// The parameters of the force field.
    pub parameters: InteractionTable,
    /// Molecule types.
    pub molecules: Vec<Molecule>,
    /// Interactions between molecules, with the numbers of atoms in the system.
    pub intermolecular: Option<InteractionTable>,
    /// The blocks of equal molecules in the system.
    pub blocks: Vec<MolBlock>,
    /// Whether the force field was made for constraints of bonds with hydrogen only.
    pub made_for_h_bond_constraints: bool,
    /// All names in the order in which they were met.
    pub symbols: SymbolTable,
    /// The topology without directives of the preprocessor.
    pub preprocessed: Vec<u8>,
    /// What there is to say on the progress.
    pub log: Vec<String>,
}

/// The molecule type that lines refer to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Current {
    None,
    Molecule(usize),
    Intermolecular,
}

struct Reader<'a> {
    options: &'a Options,
    warnings: &'a mut Warnings,
    seen: Seen,
    directive: Option<Directive>,
    /// `None` until there was a line in `[ defaults ]`.
    nonbonded: Option<InteractionFunction>,
    has_defaults: bool,
    combination_rule: CombinationRule,
    generate_pairs: bool,
    fudge_lj: f32,
    fudge_qq: f32,
    repulsion_power: f64,
    charge_scaling: f64,
    types: AtomTypes,
    bond_types: BondTypes,
    nonbonded_given: PairMatrix,
    pairs_given: PairMatrix,
    table: InteractionTable,
    decoupled_type: usize,
    molecules: Vec<Molecule>,
    /// Exclusions given for each molecule type.
    exclusions: Vec<Vec<Vec<i32>>>,
    current: Current,
    intermolecular: Option<(Atoms, InteractionTable)>,
    blocks: Vec<MolBlock>,
    num_coupled: i64,
    warn_copy: bool,
    total_charge: [f64; 2],
    title: Option<String>,
    symbols: SymbolTable,
    log: Vec<String>,
}

/// The options for the preprocessor (`cpp_opts`). Words of one or two characters, on which
/// upstream hangs, are an error.
fn preprocessor_options(options: &Options, warnings: &mut Warnings) -> GmxResult<Vec<String>> {
    let mut out = Vec::new();
    let given = [(&options.define, "-D", "define"), (&options.include, "-I", "include")];
    for (text, flag, name) in given {
        for word in text.split_ascii_whitespace() {
            if word.len() <= 2 {
                return Err(GmxError::InvalidInput(format!("Malformed {name} option {word}")));
            }
            if word.starts_with(flag) {
                out.push(word.to_owned());
            } else {
                warnings.set_position(Path::new("mdp file"), None);
                warnings.warning(format!("Malformed {name} option {word}"));
            }
        }
    }
    Ok(out)
}

/// Removes a backslash at the end of a line, and says if there was one (`continuing`).
fn take_continuation(line: &mut Vec<u8>) -> bool {
    while matches!(line.last(), Some(b' ' | b'\t')) {
        line.pop();
    }
    line.pop_if(|c| *c == b'\\').is_some()
}

/// The line with a backslash at its very end replaced by a blank.
fn without_backslash(line: &[u8]) -> Vec<u8> {
    let mut line = line.to_vec();
    if let Some(last) = line.last_mut().filter(|c| **c == b'\\') {
        *last = b' ';
    }
    line
}

/// Reads a topology file (`do_top`, `read_topol`).
///
/// Messages go to `warnings`; reading goes on after most mistakes, so a result does not mean
/// that there were none.
///
/// # Errors
/// [`GmxError::InvalidInput`] or [`GmxError::FileIo`] where GROMACS ends, or has no defined
/// result.
pub fn read(path: &Path, options: &Options, warnings: &mut Warnings) -> GmxResult<Topology> {
    let cpp_options = preprocessor_options(options, warnings)?;
    let mut input = Preprocessor::open(path, &cpp_options, &options.library)?;
    let mut preprocessed = Vec::new();
    let mut reader = Reader::new(options, warnings);
    let mut done = false;
    while !done {
        let Some(mut line) = input.next_line()? else { break };
        let position = |i: &Preprocessor| (i.current_file().to_path_buf(), i.current_line_number());
        let mut at = position(&input);
        preprocessed.extend_from_slice(&line);
        preprocessed.push(b'\n');
        // One long line from several fragments, as for correction maps.
        let mut whole = without_backslash(&line);
        while take_continuation(&mut line) {
            // At the end of the file, the last line that was read comes again: this one, or a
            // directive or line that was left out after it.
            match input.next_line()? {
                Some(next) => {
                    line = next;
                    preprocessed.extend_from_slice(&line);
                    preprocessed.push(b'\n');
                }
                None => {
                    done = true;
                    line = input.take_skipped().unwrap_or(line);
                }
            }
            at = position(&input);
            whole.extend(without_backslash(&line));
        }
        reader.warnings.set_position(&at.0, Some(at.1));
        let code = whole.split(|c| *c == b';').next().unwrap_or_default();
        let leap = input.find_define("_FF_AMBER_LEAP_ATOM_REORDERING").is_some();
        if std::str::from_utf8(code).is_err() {
            return Err(reader.warnings.fatal("There is text that is not UTF-8"));
        }
        reader.line(trim(code), leap)?;
    }
    reader.finish(&input, preprocessed)
}

impl<'a> Reader<'a> {
    fn new(options: &'a Options, warnings: &'a mut Warnings) -> Self {
        Self {
            options,
            warnings,
            seen: Seen::default(),
            directive: None,
            nonbonded: None,
            has_defaults: false,
            combination_rule: CombinationRule::None,
            generate_pairs: false,
            fudge_lj: -1.0,
            fudge_qq: 1.0,
            repulsion_power: 12.0,
            charge_scaling: 1.0,
            types: AtomTypes::default(),
            bond_types: BondTypes::default(),
            nonbonded_given: PairMatrix::default(),
            pairs_given: PairMatrix::default(),
            table: InteractionTable::default(),
            decoupled_type: 0,
            molecules: Vec::new(),
            exclusions: Vec::new(),
            current: Current::None,
            intermolecular: None,
            blocks: Vec::new(),
            num_coupled: 0,
            warn_copy: options.free_energy,
            total_charge: [0.0; 2],
            title: None,
            symbols: SymbolTable::default(),
            log: Vec::new(),
        }
    }

    /// A line without comments and white space around it.
    fn line(&mut self, line: &[u8], leap_order: bool) -> GmxResult<()> {
        if let Some(name) = line.strip_prefix(b"[") {
            let name = name.split(|c| *c == b']').next().unwrap_or_default();
            return self.new_directive(&String::from_utf8_lossy(trim(name)));
        }
        let Some(d) = self.directive.filter(|_| !line.is_empty()) else {
            return Ok(());
        };
        match d {
            Directive::Defaults => self.defaults(line),
            Directive::AtomTypes => {
                let pairs = self.generate_pairs.then_some(&mut self.pairs_given);
                let matrices = [Some(&mut self.nonbonded_given), pairs];
                let (types, bond_types) = (&mut self.types, &mut self.bond_types);
                force_field::atom_type(
                    line,
                    self.nonbonded,
                    types,
                    bond_types,
                    matrices,
                    self.warnings,
                )
            }
            Directive::BondTypes | Directive::ConstraintTypes | Directive::AngleTypes => {
                let num_atoms = if d == Directive::AngleTypes { 3 } else { 2 };
                let find = |name: &str| self.bond_types.find(name);
                force_field::bonded_type(d, line, num_atoms, find, &mut self.table, self.warnings)
            }
            Directive::PairTypes if self.generate_pairs => force_field::pair_type(
                d,
                line,
                Some(InteractionFunction::LennardJones14),
                &mut self.pairs_given,
                &self.types,
                self.warnings,
            ),
            Directive::PairTypes => {
                let find = |name: &str| self.types.find(name).and_then(|i| i32::try_from(i).ok());
                force_field::bonded_type(d, line, 2, find, &mut self.table, self.warnings)
            }
            Directive::DihedralTypes => {
                let table = &mut self.table;
                force_field::dihedral_type(line, table, &self.bond_types, self.warnings)
            }
            Directive::NonbondParams => force_field::pair_type(
                d,
                line,
                self.nonbonded,
                &mut self.nonbonded_given,
                &self.types,
                self.warnings,
            ),
            Directive::ImplicitGenbornParams | Directive::ImplicitSurfaceParams => Ok(()),
            Directive::CmapTypes => {
                let table = &mut self.table;
                force_field::cmap_type(line, table, &self.bond_types, self.warnings)
            }
            Directive::MoleculeType => {
                if self.molecules.is_empty() {
                    self.finish_force_field()?;
                }
                let symbols = &mut self.symbols;
                molecule::molecule_type(line, &mut self.molecules, symbols, self.warnings)?;
                self.exclusions.push(Vec::new());
                self.current = Current::Molecule(self.molecules.len() - 1);
                Ok(())
            }
            Directive::Atoms => {
                let Current::Molecule(i) = self.current else {
                    return Err(self.misplaced(d));
                };
                molecule::atom(
                    line,
                    &mut self.molecules[i].atoms,
                    &self.types,
                    self.charge_scaling,
                    &mut self.symbols,
                    self.warnings,
                )
            }
            Directive::Exclusions => {
                // Between molecules, they go to the molecule type defined last, which is
                // complete if it is used: they have no effect.
                let num_atoms = match (self.current, &self.intermolecular) {
                    (Current::Molecule(i), _) => self.molecules[i].atoms.len(),
                    (Current::Intermolecular, Some((atoms, _))) => atoms.len(),
                    _ => return Err(self.misplaced(d)),
                };
                let Some(lists) = self.exclusions.last_mut() else {
                    return Err(self.misplaced(d));
                };
                if lists.is_empty() {
                    lists.resize(num_atoms, Vec::new());
                }
                molecule::exclusions(line, lists, self.warnings)
            }
            Directive::System => {
                self.title = Some(self.symbols.put(&String::from_utf8_lossy(line))?);
                Ok(())
            }
            Directive::Molecules => self.molecules_line(line),
            Directive::IntermolecularInteractions => Err(self.warnings.end(format!(
                "Expected a directive after directive '{}', not a line with: '{}'",
                d.name(),
                String::from_utf8_lossy(line)
            ))),
            _ => self.interaction(d, line, leap_order),
        }
    }

    fn misplaced(&mut self, d: Directive) -> GmxError {
        self.warnings.fatal(format!("Directive {} does not belong to a molecule type", d.name()))
    }

    fn new_directive(&mut self, name: &str) -> GmxResult<()> {
        let Some(d) = Directive::from_name(name) else {
            // The lines that follow count for the directive before.
            self.warnings.error(format!("Invalid directive {name}"));
            return Ok(());
        };
        if !self.seen.push(d) {
            return Err(self
                .warnings
                .end(format!("Syntax error\nInvalid order for directive {}", d.name())));
        }
        self.directive = Some(d);
        if d == Directive::IntermolecularInteractions && self.intermolecular.is_none() {
            // A molecule type of the size of the system (`make_atoms_sys`).
            let mut atoms = Atoms::default();
            let size = |b: &MolBlock| {
                let atoms = self.molecules[b.type_ as usize].atoms.len();
                usize::try_from(b.nmol).unwrap_or(0).saturating_mul(atoms)
            };
            let total = self.blocks.iter().fold(0usize, |sum, b| sum.saturating_add(size(b)));
            if i32::try_from(total).is_err() || atoms.atom.try_reserve_exact(total).is_err() {
                return Err(self.warnings.fatal(format!(
                    "A system of {total} atoms is too large for interactions between molecules"
                )));
            }
            for block in &self.blocks {
                let molecule = &self.molecules[block.type_ as usize].atoms.atom;
                for _ in 0..block.nmol {
                    atoms.atom.extend_from_slice(molecule);
                }
            }
            self.intermolecular = Some((atoms, InteractionTable::default()));
            self.current = Current::Intermolecular;
        }
        Ok(())
    }

    /// The line of `[ defaults ]`.
    fn defaults(&mut self, line: &[u8]) -> GmxResult<()> {
        if self.has_defaults {
            return Err(self.warnings.end("Syntax error\nFound a second defaults directive.\n"));
        }
        self.has_defaults = true;
        let mut scan = Scan::new(line);
        let (Some(function), Some(rule)) = (scan.word(), scan.word()) else {
            // Upstream only warns, and goes on with an undefined function.
            return Err(self.warnings.fatal("Too few parameters on line"));
        };
        let generate = scan.word();
        self.fudge_lj = 1.0;
        let mut choose = |word: &str, names: &[&str], what: &str| {
            if let Some(i) = names.iter().position(|n| n.eq_ignore_ascii_case(word)) {
                return i;
            }
            let number = usize::try_from(strtol(word.as_bytes()).0 as i32).unwrap_or(0);
            if (1..names.len()).contains(&number) {
                return number;
            }
            self.warnings.error(format!("Invalid {what} selector '{word}' using {}", names[1]));
            1
        };
        let number = choose(&function, &["None", "LJ", "Buckingham"], "nonbond function");
        let names = ["None", "Geometric", "Arithmetic", "GeomSigEps"];
        self.combination_rule = match choose(&rule, &names, "combination rule") {
            0 => CombinationRule::None,
            2 => CombinationRule::Arithmetic,
            3 => CombinationRule::GeometricSigmaEpsilon,
            _ => CombinationRule::Geometric,
        };
        self.generate_pairs =
            generate.is_some_and(|g| matches!(g.as_bytes().first(), Some(b'y' | b'Y')));
        if self.generate_pairs && number != 1 {
            return Err(self.warnings.end(
                "Generating pair parameters is only supported with LJ non-bonded interactions",
            ));
        }
        if let Some(v) = scan.float() {
            self.fudge_lj = v as f32;
        }
        if let Some(v) = scan.float() {
            self.fudge_qq = v as f32;
        }
        if let Some(v) = scan.float() {
            self.repulsion_power = v;
        }
        if let Some(v) = scan.float() {
            if v.is_finite() && v > 0.0 {
                self.charge_scaling = v;
            } else {
                self.warnings.error(format!(
                    "The charge-scaling-factor in [ defaults ] should be a positive number, not \
                     {v}"
                ));
            }
        }
        // Everything but Lennard-Jones is Buckingham, `None` as well.
        let number = i32::try_from(number).unwrap_or(0);
        self.nonbonded = Some(interaction_function(Directive::NonbondParams, number)?);
        Ok(())
    }

    /// The parameters of all pairs of atom types, before the first molecule type.
    fn finish_force_field(&mut self) -> GmxResult<()> {
        if self.options.coupling.as_ref().is_some_and(Coupling::needs_type) {
            self.decoupled_type = self.types.add(AtomType {
                name: "decoupled".to_owned(),
                mass: 0.0,
                charge: 0.0,
                ptype: ParticleType::Atom,
                params: [0.0; MAX_FORCE_PARAM],
                bond_type: -1,
                atomic_number: 0,
            });
            self.nonbonded_given.resize(self.types.all().len());
            if self.generate_pairs {
                self.pairs_given.resize(self.types.all().len());
            }
        }
        let n = self.types.all().len();
        let f = match self.nonbonded {
            Some(f) if n > 0 => f,
            _ => return Err(self.warnings.fatal("There are no atom types")),
        };
        let mut all =
            force_field::combine_parameters(self.combination_rule, f, &self.types, self.warnings)?;
        let given = self.nonbonded_given.copy_to(f.num_params(), &mut all);
        let total = n * (n + 1) / 2;
        self.log.push(format!(
            "Generated {} of the {total} non-bonded parameter combinations",
            total - given
        ));
        if self.generate_pairs {
            self.log.push(format!("Generating 1-4 interactions: fudge = {}", self.fudge_lj));
            let mut pairs = self.scale_pairs(&all, n);
            let given = self.pairs_given.copy_to(f.num_params(), &mut pairs);
            self.log.push(format!(
                "Generated {} of the {total} 1-4 parameter combinations",
                total - given
            ));
            self.table[InteractionFunction::LennardJones14].list = pairs;
        }
        self.table[f].list = all;
        Ok(())
    }

    /// 1-4 parameters from the non-bonded ones (`gen_pairs`).
    fn scale_pairs(&self, all: &[Interaction], num_types: usize) -> Vec<Interaction> {
        let with_sigma = matches!(
            self.combination_rule,
            CombinationRule::Arithmetic | CombinationRule::GeometricSigmaEpsilon
        );
        let first_scale = if with_sigma { 1.0 } else { self.fudge_lj };
        let scaled = |(i, p): (usize, &Interaction)| {
            let c = [first_scale * p.params[0], self.fudge_lj * p.params[1]];
            let mut params = [0.0; MAX_FORCE_PARAM];
            params[..4].copy_from_slice(&[c[0], c[1], c[0], c[1]]);
            Interaction::new(&[(i / num_types) as i32, (i % num_types) as i32], &params)
        };
        all.iter().enumerate().map(scaled).collect()
    }

    fn interaction(&mut self, d: Directive, line: &[u8], leap_order: bool) -> GmxResult<()> {
        let (atoms, into) = match (self.current, &mut self.intermolecular) {
            (Current::Molecule(i), _) => {
                let molecule = &mut self.molecules[i];
                (&molecule.atoms, &mut molecule.interactions)
            }
            (Current::Intermolecular, Some((atoms, table))) => (&*atoms, table),
            _ => return Err(self.misplaced(d)),
        };
        let mut context = Context {
            table: &mut self.table,
            types: &self.types,
            generate_pairs: self.generate_pairs,
            fudge_qq: self.fudge_qq,
            charge_scaling: self.charge_scaling,
            zero_missing: self.options.zero_missing,
            leap_order,
            warn_copy: &mut self.warn_copy,
            warnings: self.warnings,
        };
        match d {
            Directive::Cmap => molecule::cmap(line, atoms, into, &mut context),
            Directive::VirtualSitesN => {
                molecule::virtual_site_n(line, atoms, into, context.warnings)
            }
            _ => molecule::interaction(d, line, atoms, into, &mut context),
        }
    }

    /// A line of `[ molecules ]`. The first use of a molecule type completes it.
    fn molecules_line(&mut self, line: &[u8]) -> GmxResult<()> {
        let (i, count) = molecule::molecules(line, &self.molecules, self.warnings)?;
        self.current = Current::Molecule(i);
        let type_ = i32::try_from(i).unwrap_or(i32::MAX);
        self.blocks.push(MolBlock { type_, nmol: count, ..MolBlock::default() });
        let molecule = &mut self.molecules[i];
        let coupling =
            self.options.coupling.as_ref().filter(|c| {
                c.molecule.eq_ignore_ascii_case("system") || c.molecule == molecule.name
            });
        if coupling.is_some() {
            self.num_coupled += i64::from(count);
        }
        if molecule.atoms.is_empty() {
            return Err(self
                .warnings
                .end(format!("Molecule type '{}' contains no atoms", molecule.name)));
        }
        self.log.push(format!(
            "Excluding {} bonded neighbours molecule type '{}'",
            molecule.num_excluded_bonds, molecule.name
        ));
        if !molecule.processed {
            let mut lists = exclusions::within_bonds(
                molecule.num_excluded_bonds,
                molecule.atoms.len(),
                &molecule.interactions,
            )?;
            exclusions::merge(&mut lists, &self.exclusions[i])?;
            molecule.exclusions = exclusions::join(&lists)?;
            let names = &molecule.atoms.atomname;
            make_constraints(&mut molecule.interactions, names, self.options.constraints)?;
            if let (Some(coupling), Some(f)) = (coupling, self.nonbonded) {
                molecule::couple(
                    molecule,
                    self.decoupled_type,
                    self.fudge_qq,
                    coupling,
                    f,
                    &self.table[f].list,
                    self.warnings,
                )?;
            }
            molecule.processed = true;
        }
        let atoms = &molecule.atoms.atom;
        let states: [fn(&Atom) -> f32; 2] = [|a| a.q, |a| a.q_b];
        for (total, charge) in self.total_charge.iter_mut().zip(states) {
            *total += f64::from(count) * molecule_charge(atoms, charge, self.charge_scaling);
        }
        Ok(())
    }

    /// The checks at the end of the file, and the result.
    fn finish(mut self, input: &Preprocessor, preprocessed: Vec<u8>) -> GmxResult<Topology> {
        if let Some(warning) = input.unused_defines_warning() {
            self.warnings.warning(warning);
        }
        let defined = |name: &str| input.find_define(name).is_some();
        if defined("_FF_AMBER_LEAP_ATOM_REORDERING") {
            use InteractionFunction as F;
            for f in [
                F::ProperDihedrals,
                F::RyckaertBellemansDihedrals,
                F::ImproperDihedrals,
                F::PeriodicImproperDihedrals,
            ] {
                let t = &self.table[f];
                if !t.leap_types.is_empty() {
                    let name = f.info().long_name;
                    self.log.push(format!(
                        "To match AMBER LEaP ordering, reordered {} and kept {} {name} ordered as \
                         encountered ({} {name} types total)",
                        t.leap_reordered,
                        t.leap_kept,
                        t.leap_types.len()
                    ));
                }
            }
        }
        if defined("_FF_GROMOS96") {
            self.warnings.warning(
                "The GROMOS force fields have been parametrized with a physically incorrect \
                 multiple-time-stepping scheme for a twin-range cut-off. When used with a \
                 single-range cut-off (or a correct Trotter multiple-time-stepping scheme), \
                 physical properties, such as the density, might differ from the intended \
                 values. Since there are researchers actively working on validating GROMOS with \
                 modern integrators we have not yet removed the GROMOS force fields, but you \
                 should be aware of these issues and check if molecules in your system are \
                 affected before proceeding. Further information is available at \
                 https://gitlab.com/gromacs/gromacs/-/issues/2884, and a longer explanation of \
                 our decision to remove physically incorrect algorithms can be found at \
                 https://doi.org/10.26434/chemrxiv.11474583.v1 .",
            );
        }
        if let Some(coupling) = &self.options.coupling {
            let name = &coupling.molecule;
            if self.num_coupled == 0 {
                return Err(GmxError::InvalidInput(format!(
                    "Did not find any molecules of type '{name}' for coupling"
                )));
            }
            self.log
                .push(format!("Coupling {} copies of molecule type '{name}'", self.num_coupled));
        }
        let name = match self.title.take() {
            Some(title) => title,
            None => self.symbols.put("")?,
        };
        self.check_charge();
        if self.combination_rule != CombinationRule::Geometric && self.options.user_vdw {
            self.warnings.warning(
                "Using sigma/epsilon based combination rules with user supplied potential \
                 function may produce unwanted results",
            );
        }
        let made_for_h_bond_constraints =
            ["_FF_AMBER", "_FF_CHARMM", "_FF_OPLSAA"].into_iter().any(defined);
        Ok(Topology {
            name,
            nonbonded: self
                .nonbonded
                .ok_or_else(|| GmxError::InvalidInput("There is no [ defaults ]".to_owned()))?,
            combination_rule: self.combination_rule,
            repulsion_power: self.repulsion_power,
            fudge_qq: self.fudge_qq,
            charge_scaling: self.charge_scaling,
            atom_types: self.types,
            bond_types: self.bond_types,
            parameters: self.table,
            molecules: self.molecules,
            intermolecular: self.intermolecular.map(|(_, table)| table),
            blocks: self.blocks,
            made_for_h_bond_constraints,
            symbols: self.symbols,
            preprocessed,
            log: self.log,
        })
    }

    fn check_charge(&mut self) {
        const TIP: &str = "Total charge should normally be an integer. See\n\
             https://manual.gromacs.org/current/user-guide/floating-point.html\n\
             for discussion on how close it should be to an integer.\n";
        let [a, b] = self.total_charge;
        let close = (b - a).abs() <= 1e-6 * 0.5 * (b.abs() + a.abs());
        if a.abs() > 1e-4 {
            self.warnings.note(format!("System has non-zero total charge: {a:.6}\n{TIP}\n"));
        }
        if b.abs() > 1e-4 && !close {
            self.warnings.note(format!("State B has non-zero total charge: {b:.6}\n{TIP}\n"));
        }
        if self.options.full_electrostatics && (a.abs() > 1e-4 || b.abs() > 1e-4) {
            self.warnings.warning(
                "You are using Ewald electrostatics in a system with net charge. This can lead \
                 to severe artifacts, such as ions moving into regions with low dielectric, due \
                 to the uniform background charge. We suggest to neutralize your system with \
                 counter ions, possibly in combination with a physiological salt concentration.",
            );
        }
    }
}

/// The charge of a molecule in the units of the topology, rounded if it is as good as an
/// integer (`sum_q`, `roundedMoleculeCharge`).
fn molecule_charge(atoms: &[Atom], charge: fn(&Atom) -> f32, scaling: f64) -> f64 {
    let sum: f64 = atoms.iter().map(|a| f64::from(charge(a))).sum::<f64>() / scaling;
    let absolute: f64 = atoms.iter().map(|a| f64::from(charge(a).abs())).sum::<f64>() / scaling;
    let tolerance = (0.5 * f64::from(f32::EPSILON) * absolute).max(1e-6);
    let rounded = sum.round();
    if (sum - rounded).abs() <= tolerance { rounded } else { sum }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::warnings::Severity;

    const TEXT: &str = "[ defaults ]\n1 1 no\n[ atomtypes ]\nA 1 0 A 0 0\n[ angletypes ]\n\
                        [ cmaptypes ]\n[ moleculetype ]\nM 1\n[ atoms ]\n1 A 1 R C 1\n\
                        2 A 1 R C 1\n3 A 1 R C 1\n[ bonds ]\n1 2 1 0.1 1\n[ system ]\nS\n\
                        [ molecules ]\nM 1\n";

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("gmx-prep-{name}-{}.top", std::process::id()))
    }

    fn read_bytes(name: &str, text: &[u8], options: &Options) -> (GmxResult<Topology>, Warnings) {
        let path = scratch(name);
        std::fs::write(&path, text).unwrap();
        let mut warnings = Warnings::new(true);
        let result = read(&path, options, &mut warnings);
        std::fs::remove_file(&path).unwrap();
        (result, warnings)
    }

    /// Reads a topology of three atoms with something replaced.
    fn read_with(
        name: &str,
        change: (&str, &str),
        options: &Options,
    ) -> (GmxResult<Topology>, Warnings) {
        assert!(TEXT.contains(change.0), "{change:?}");
        read_bytes(name, TEXT.replacen(change.0, change.1, 1).as_bytes(), options)
    }

    #[test]
    fn a_topology_without_mistakes() {
        let (result, warnings) = read_with("plain", ("S\n", "My S ; x\n"), &Options::default());
        let t = result.unwrap();
        assert!(warnings.messages().is_empty(), "{warnings:?}");
        assert_eq!((t.name.as_str(), t.molecules[0].atoms.len(), t.blocks[0].nmol), ("My S", 3, 1));
        assert_eq!(t.molecules[0].exclusions.list(0), [0, 1]);
        assert_eq!(t.molecules[0].interactions[InteractionFunction::Bonds].list.len(), 1);
    }

    /// Where GROMACS goes on with undefined values, crashes or never ends (F-84 to F-91).
    #[test]
    fn undefined_cases_are_errors() {
        let changes = [
            ("1 1 no", "1"),
            ("M 1\n[ atoms", "M\n[ atoms"),
            ("[ molecules ]\nM 1", "[ molecules ]\nM"),
            ("[ angletypes ]\n", "[ angletypes ]\nA A A 1\n"),
            ("[ cmaptypes ]\n", "[ cmaptypes ]\nA A A A B 1 1 1 0\n"),
            ("[ cmaptypes ]\n", "[ cmaptypes ]\nA A A A A 1 0 0 0\n"),
            ("[ system ]", "[ cmap ]\n1 2 3 1 2 2\n[ system ]"),
            ("[ system ]", "[ virtual_sitesn ]\n3 1 1 9\n[ system ]"),
            ("[ system ]", "[ exclusions ]\n1 2\n[ atoms ]\n4 A 1 R C 1\n[ system ]"),
            ("[ system ]", "[ maxdirs ]\n[ system ]"),
            (
                "[ molecules ]\nM 1\n",
                "[ molecules ]\nM 2000000000\n[ intermolecular_interactions ]\n",
            ),
        ];
        for change in changes {
            let (result, warnings) = read_with("undefined", change, &Options::default());
            assert!(result.is_err() || warnings.count(Severity::Error) > 0, "{change:?}");
        }
        let angle = ("[ system ]", "[ angles ]\n1 2 3 1 109 1\n[ system ]");
        let options = Options { constraints: BondConstraints::AllAngles, ..Options::default() };
        assert!(read_with("angle", angle, &options).0.is_err());
        let map = "[ cmaptypes ]\nA A A A A 1 1 1 0\n";
        let between = "[ intermolecular_interactions ]\n[ cmap ]\n";
        for (line, is_defined) in [("1 2 3 4 5 1 1", true), ("1 2 3 4 5 1", false)] {
            let text = TEXT.replace("[ cmaptypes ]\n", map);
            let text = text.replace("[ molecules ]\nM 1\n", "[ molecules ]\nM 2\n");
            let text = format!("{text}{between}{line}\n");
            let (result, _) = read_bytes("cmap", text.as_bytes(), &Options::default());
            assert_eq!(result.is_ok(), is_defined, "{line} {:?}", result.err());
        }
        for define in ["x", "-D"] {
            let options = Options { define: define.to_owned(), ..Options::default() };
            assert!(read_with("define", ("S", "S"), &options).0.is_err());
        }
    }

    #[test]
    fn text_that_is_not_utf_8_is_refused() {
        let with = |before: &str, extra: &[u8]| {
            let (a, b) = TEXT.split_once(before).unwrap();
            [a.as_bytes(), extra, before.as_bytes(), b.as_bytes()].concat()
        };
        let read = |text: Vec<u8>| read_bytes("latin", &text, &Options::default()).0;
        assert!(read(with("[ angletypes", b"; Mileti\xe6\n")).is_ok());
        assert!(read(with("[ angletypes", b"C\xe9 1 0 A 0 0\n")).is_err());
    }

    #[test]
    fn a_large_grid_without_points_has_a_limited_number_of_messages() {
        let change = ("[ cmaptypes ]\n", "[ cmaptypes ]\nA A A A A 1 90000 90000 0\n");
        let (_, warnings) = read_with("grid", change, &Options::default());
        assert!((1000..1010).contains(&warnings.count(Severity::Error)));
    }

    #[test]
    fn charges_are_rounded_if_they_are_nearly_integer() {
        let atoms = |q: &[f32]| q.iter().map(|q| Atom { q: *q, ..Atom::default() }).collect();
        let total = |q: &[f32]| {
            let atoms: Vec<Atom> = atoms(q);
            molecule_charge(&atoms, |a| a.q, 1.0)
        };
        assert_eq!(total(&[0.1; 10]), 1.0);
        assert_eq!(total(&[0.999_999_5]), 1.0);
        assert_eq!(total(&[0.999_99]), f64::from(0.999_99f32));
    }
}
