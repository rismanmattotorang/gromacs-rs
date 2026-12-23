// SPDX-License-Identifier: LGPL-2.1-or-later
//! The per-atom properties a selection is evaluated over.
//!
//! A [`System`] is flat: one entry per atom, in the order the engine holds them, so an
//! index of a selection is an index into a trajectory frame. It is built from a ported
//! topology ([`System::from_mtop`]) and, when there are coordinates, given positions
//! ([`System::with_positions`]).
//!
//! A topology carries no chain identifier — GROMACS drops it when it writes a run input
//! — so `chain` selects nothing unless the chains were set from a structure file. The
//! evaluator says so in a warning rather than quietly answering "no atoms".

use gmx_core::math::Matrix3;
use gmx_topology::atoms::{ParticleType, atomic_number_to_element};
use gmx_topology::mtop::Mtop;

/// The properties of every atom of a system.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct System {
    /// Atom names.
    pub names: Vec<String>,
    /// Residue name of each atom.
    pub res_names: Vec<String>,
    /// Residue number of each atom, as a structure file would write it.
    pub res_ids: Vec<i32>,
    /// Index of the residue of each atom in the system, from 0; `byres` works on this.
    pub res_index: Vec<i32>,
    /// Chain of each atom; empty when the topology carries none.
    pub chains: Vec<String>,
    /// Element symbol of each atom; empty strings where it is unknown.
    pub elements: Vec<String>,
    /// Force-field atom type of each atom.
    pub types: Vec<String>,
    /// Partial charge of each atom (e).
    pub charges: Vec<f32>,
    /// Mass of each atom (u).
    pub masses: Vec<f32>,
    /// Temperature factor of each atom; empty when none was read.
    pub b_factors: Vec<f32>,
    /// Index of the molecule of each atom in the system, from 0.
    pub molecules: Vec<i32>,
    /// Kind of particle, so virtual sites can be told apart.
    pub ptypes: Vec<ParticleType>,
    /// Positions (nm); empty when the selection has no coordinates to work with.
    pub positions: Vec<[f32; 3]>,
    /// The periodic box (nm), when there is one.
    pub cell: Option<Matrix3>,
}

impl System {
    /// A system with no atom.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Number of atoms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Whether there is no atom.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Adds one atom, for tests and small systems. Each atom begins a new residue when
    /// its residue number differs from the one before it.
    pub fn push_atom(&mut self, name: &str, res_name: &str, res_id: i32, element: &str) {
        let new_residue = self.res_ids.last() != Some(&res_id)
            || self.res_names.last().map(String::as_str) != Some(res_name);
        let residue = match self.res_index.last() {
            Some(last) if !new_residue => *last,
            Some(last) => last + 1,
            None => 0,
        };
        self.names.push(name.to_string());
        self.res_names.push(res_name.to_string());
        self.res_ids.push(res_id);
        self.res_index.push(residue);
        self.elements.push(element.to_string());
        self.types.push(String::new());
        self.charges.push(0.0);
        self.masses.push(0.0);
        self.molecules.push(residue);
        self.ptypes.push(ParticleType::Atom);
    }

    /// The same system with positions, in nanometres, and the box they were taken with.
    #[must_use]
    pub fn with_positions(mut self, positions: Vec<[f32; 3]>, cell: Option<Matrix3>) -> Self {
        self.positions = positions;
        self.cell = cell;
        self
    }

    /// The same system with a chain identifier per atom, from a structure file.
    #[must_use]
    pub fn with_chains(mut self, chains: Vec<String>) -> Self {
        self.chains = chains;
        self
    }

    /// The same system with a temperature factor per atom, from a structure file.
    #[must_use]
    pub fn with_b_factors(mut self, b_factors: Vec<f32>) -> Self {
        self.b_factors = b_factors;
        self
    }

    /// The properties of every atom of `mtop`, in global order.
    ///
    /// [`Mtop::finalize`] must have been called, as it is after reading a run input;
    /// without it the residue numbering is the one a structure file would show for a
    /// single molecule.
    #[must_use]
    pub fn from_mtop(mtop: &Mtop) -> Self {
        let residues = mtop.residue_of_atoms();
        let total = usize::try_from(mtop.natoms.max(0)).unwrap_or(0);
        let mut out = Self { names: Vec::with_capacity(total), ..Self::default() };
        let mut molecule = 0i32;
        let mut residue_index = -1i32;
        let mut last_residue: Option<(i32, i32)> = None;
        let mut atom_index = 0usize;
        for block in &mtop.molblock {
            let Some(kind) = usize::try_from(block.type_).ok().and_then(|t| mtop.moltype.get(t))
            else {
                continue;
            };
            let atoms = &kind.atoms;
            for _ in 0..block.nmol.max(0) {
                for (i, atom) in atoms.atom.iter().enumerate() {
                    let key = (molecule, atom.resind);
                    if last_residue != Some(key) {
                        residue_index += 1;
                        last_residue = Some(key);
                    }
                    let (res_id, res_name) =
                        residues.get(atom_index).copied().unwrap_or((atom.resind + 1, ""));
                    out.names.push(atoms.atomname.get(i).cloned().unwrap_or_default());
                    out.res_names.push(res_name.to_string());
                    out.res_ids.push(res_id);
                    out.res_index.push(residue_index);
                    out.elements.push(element_of(
                        atom.atomnumber,
                        &atom.elem,
                        &out.names[atom_index],
                    ));
                    out.types.push(atoms.atomtype.get(i).cloned().unwrap_or_default());
                    out.charges.push(atom.q);
                    out.masses.push(atom.m);
                    out.molecules.push(molecule);
                    out.ptypes.push(atom.ptype);
                    atom_index += 1;
                }
                molecule += 1;
            }
        }
        out
    }

    /// Element symbol of atom `i`, as the selection language sees it.
    #[must_use]
    pub fn element(&self, i: usize) -> &str {
        self.elements.get(i).map_or("", String::as_str)
    }

    /// Residue name of atom `i`.
    #[must_use]
    pub fn res_name(&self, i: usize) -> &str {
        self.res_names.get(i).map_or("", String::as_str)
    }

    /// Atom name of atom `i`.
    #[must_use]
    pub fn name(&self, i: usize) -> &str {
        self.names.get(i).map_or("", String::as_str)
    }
}

/// The element of an atom: what the topology says, else what its atomic number says,
/// else what its name begins with. The last is a guess, and it is the guess every
/// viewer makes, because a force field need not name its elements.
#[must_use]
pub fn element_of(atomic_number: i32, declared: &str, name: &str) -> String {
    if !declared.trim().is_empty() {
        return declared.trim().to_string();
    }
    let from_number = atomic_number_to_element(atomic_number);
    if !from_number.is_empty() {
        return from_number.to_string();
    }
    guess_element(name)
}

/// The element a PDB-style atom name suggests.
#[must_use]
pub fn guess_element(name: &str) -> String {
    let trimmed = name.trim_start_matches(|c: char| c.is_ascii_digit());
    let mut chars = trimmed.chars();
    let Some(first) = chars.next() else { return String::new() };
    let first = first.to_ascii_uppercase();
    // Two-letter elements a force field writes as a name: CL, NA, MG, ZN and so on.
    let second = chars.next().map(|c| c.to_ascii_uppercase());
    if let Some(second) = second {
        let pair = format!("{first}{second}");
        if TWO_LETTER.contains(&pair.as_str()) {
            return pair;
        }
    }
    if first.is_ascii_alphabetic() { first.to_string() } else { String::new() }
}

/// Two-letter elements that appear in force-field atom names.
const TWO_LETTER: &[&str] = &[
    "CL", "NA", "MG", "ZN", "FE", "MN", "CA", "CU", "BR", "SE", "SI", "LI", "NI", "CO", "AL", "AG",
    "AU", "PT", "HG", "CD", "BA", "SR", "RB", "CS", "PB", "SN",
];

/// Elements that count as a metal (`metals`).
pub const METALS: &[&str] = &[
    "LI", "BE", "NA", "MG", "AL", "K", "CA", "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU",
    "ZN", "GA", "RB", "SR", "Y", "ZR", "NB", "MO", "RU", "RH", "PD", "AG", "CD", "IN", "SN", "CS",
    "BA", "LA", "W", "PT", "AU", "HG", "TL", "PB",
];

/// Residue names of the twenty amino acids and the forms a force field writes
/// (protonation states, termini, and the common capping groups).
pub const AMINO_ACIDS: &[&str] = &[
    "ALA", "ARG", "ASN", "ASP", "ASH", "CYS", "CYM", "CYX", "CYS2", "GLN", "GLU", "GLH", "GLY",
    "HIS", "HID", "HIE", "HIP", "HISA", "HISB", "HISD", "HISE", "HISH", "HSD", "HSE", "HSP", "ILE",
    "LEU", "LYS", "LYN", "LYSH", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "ACE",
    "NME", "NAC", "NH2", "NHE", "SEC", "PYL", "HYP", "ASX", "GLX",
];

/// Residue names of the nucleotides, in the spellings GROMACS and the PDB use.
pub const NUCLEOTIDES: &[&str] = &[
    "A", "C", "G", "T", "U", "DA", "DC", "DG", "DT", "DU", "RA", "RC", "RG", "RU", "ADE", "CYT",
    "GUA", "THY", "URA", "DA5", "DA3", "DC5", "DC3", "DG5", "DG3", "DT5", "DT3", "RA5", "RA3",
    "RC5", "RC3", "RG5", "RG3", "RU5", "RU3",
];

/// Residue names of water.
pub const WATERS: &[&str] = &[
    "SOL", "HOH", "WAT", "H2O", "TIP", "TIP3", "TIP3P", "TIP4", "TIP4P", "TIP5P", "SPC", "SPCE",
    "T3P", "T4P", "OPC", "OPC3",
];

/// Residue names of the other solvents a formulation study uses.
pub const OTHER_SOLVENTS: &[&str] = &[
    "MEO", "MOH", "ETH", "EOH", "ETOH", "IPA", "ACN", "CH3CN", "DMS", "DMSO", "CHL", "CCL4", "HEX",
    "CYH", "TOL", "BEN", "OCT", "GLY3", "GOL", "PRO2", "URE",
];

/// Residue or atom names of free ions.
pub const IONS: &[&str] = &[
    "NA", "NA+", "CL", "CL-", "K", "K+", "MG", "MG2+", "CA", "CA2+", "ZN", "ZN2+", "FE", "FE2+",
    "FE3+", "LI", "LI+", "RB", "RB+", "CS", "CS+", "BR", "BR-", "I", "I-", "F", "F-", "SOD", "CLA",
    "POT", "CAL", "MGY", "ION", "NA1", "CL1",
];

/// Backbone atom names of a protein and of a nucleic acid.
pub const BACKBONE: &[&str] = &[
    "N", "CA", "C", "O", "OC1", "OC2", "OXT", "O1", "O2", "H", "HA", "HN", "H1", "H2", "H3", "P",
    "OP1", "OP2", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "O2'",
];

/// Van der Waals radii in nanometres, for `gap`. Bondi's values, which is what a viewer
/// draws with; an element that is not here is given 0.17 nm, the radius of carbon.
#[must_use]
pub fn vdw_radius(element: &str) -> f32 {
    match element.to_ascii_uppercase().as_str() {
        "H" => 0.120,
        "C" => 0.170,
        "N" => 0.155,
        "O" => 0.152,
        "F" => 0.147,
        "P" => 0.180,
        "S" => 0.180,
        "CL" => 0.175,
        "BR" => 0.185,
        "I" => 0.198,
        "NA" => 0.227,
        "MG" => 0.173,
        "K" => 0.275,
        "CA" => 0.231,
        "ZN" => 0.139,
        "FE" => 0.152,
        "SI" => 0.210,
        "SE" => 0.190,
        _ => 0.170,
    }
}

/// Whether `name` is in `table`, without regard to case.
#[must_use]
pub fn in_table(table: &[&str], name: &str) -> bool {
    let name = name.trim();
    table.iter().any(|entry| entry.eq_ignore_ascii_case(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_element_comes_from_the_topology_then_the_number_then_the_name() {
        assert_eq!(element_of(0, "Fe", "FE1"), "Fe");
        assert_eq!(element_of(8, "", "OW"), "O");
        assert_eq!(element_of(0, "", "CL1"), "CL");
        assert_eq!(element_of(0, "", "HD21"), "H");
        assert_eq!(element_of(0, "", "1HD2"), "H");
    }

    #[test]
    fn atoms_pushed_by_hand_are_grouped_into_residues() {
        let mut system = System::empty();
        system.push_atom("N", "ALA", 1, "N");
        system.push_atom("CA", "ALA", 1, "C");
        system.push_atom("N", "GLY", 2, "N");
        assert_eq!(system.res_index, [0, 0, 1]);
        assert_eq!(system.len(), 3);
    }

    #[test]
    fn the_tables_are_asked_without_regard_to_case() {
        assert!(in_table(WATERS, "sol"));
        assert!(in_table(AMINO_ACIDS, "Ala"));
        assert!(!in_table(AMINO_ACIDS, "LIG"));
    }
}
