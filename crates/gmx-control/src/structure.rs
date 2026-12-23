// SPDX-License-Identifier: LGPL-2.1-or-later
//! Structures for a viewer, made on the server.
//!
//! A client never parses a run input file: it asks for the structure of a job and gets
//! GRO text, which every molecular viewer reads. The conversion uses the ported
//! `gmx-io` and `gmx-topology`, so what the viewer shows is what the engine reads.

use gmx_io::gro::{self, GroAtom};
use gmx_io::tpr;
use gmx_topology::mtop::AtomGroupType;

use crate::{ControlError, ControlResult};

/// Which atoms of a system a structure holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Atoms {
    /// Every atom.
    #[default]
    All,
    /// Those written to the compressed trajectory, which is the set a viewer must have to
    /// play that trajectory: a run may write only a part of the system to it.
    Trajectory,
}

impl Atoms {
    /// The set this name stands for, as a request asks for it.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "all" => Some(Self::All),
            "trajectory" => Some(Self::Trajectory),
            _ => None,
        }
    }
}

/// What a structure answer carries besides its text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Structure {
    /// The structure as GRO text.
    pub text: String,
    /// Number of atoms.
    pub atoms: usize,
}

/// The starting structure of a run, from the bytes of its run input file.
///
/// # Errors
/// `BadRequest` when the bytes are not a run input file, or when it holds no topology or
/// no coordinates — a file written for a continuation without them cannot be drawn.
pub fn from_tpr(bytes: &[u8], title: &str, which: Atoms) -> ControlResult<Structure> {
    let tpr = tpr::read_without_inputrec(bytes)
        .map_err(|e| ControlError::BadRequest(format!("cannot read the run input file: {e}")))?;
    let mtop = tpr.mtop.ok_or_else(|| {
        ControlError::BadRequest("the run input file holds no topology".to_owned())
    })?;
    let x = tpr.state.x.ok_or_else(|| {
        ControlError::BadRequest("the run input file holds no coordinates".to_owned())
    })?;
    let residues = mtop.residue_of_atoms();
    let names: Vec<&str> = mtop.atoms().map(|atom| atom.name).collect();
    if names.len() != x.len() || residues.len() != x.len() {
        return Err(ControlError::Internal(format!(
            "the run input file has {} coordinates for {} atoms",
            x.len(),
            names.len()
        )));
    }
    // Group 0 of the compressed output is the one that is written; a run that writes the
    // whole system has every atom in it.
    let wanted: Vec<usize> = match which {
        Atoms::All => (0..names.len()).collect(),
        Atoms::Trajectory => (0..names.len())
            .filter(|i| mtop.groups.group_of(AtomGroupType::CompressedPositionOutput, *i) == 0)
            .collect(),
    };
    let atoms: Vec<GroAtom> = wanted
        .iter()
        .map(|i| GroAtom {
            resnr: residues[*i].0,
            resname: residues[*i].1.to_owned(),
            name: names[*i].to_owned(),
        })
        .collect();
    let picked: Vec<_> = wanted.iter().map(|i| x[*i]).collect();
    let mut text = String::with_capacity(atoms.len() * 45 + 64);
    gro::write_conf_of(&mut text, title, &atoms, &wanted, &picked, None, &tpr.state.box_)
        .map_err(|e| ControlError::Internal(format!("cannot write the structure: {e}")))?;
    Ok(Structure { atoms: atoms.len(), text })
}

/// The structure in a file the store holds, by what the file is.
///
/// GRO text is passed through unchanged, so that nothing is lost by a round trip; a run
/// input file is converted; anything else is refused with its first bytes named, rather
/// than handed to the viewer to fail on.
///
/// # Errors
/// `BadRequest` for bytes that are neither.
pub fn from_bytes(bytes: &[u8], title: &str, which: Atoms) -> ControlResult<Structure> {
    // A run input file starts with the magic number of the XDR string "VERSION".
    if bytes.starts_with(&[0, 0, 0, 7]) || tpr::read_header(bytes).is_ok() {
        return from_tpr(bytes, title, which);
    }
    let text = std::str::from_utf8(bytes).map_err(|_| {
        ControlError::BadRequest(
            "this file is neither a run input file nor text that a viewer reads".to_owned(),
        )
    })?;
    let frame = gro::read_conf(text.as_bytes())
        .map_err(|e| ControlError::BadRequest(format!("cannot read the structure: {e}")))?;
    Ok(Structure { atoms: frame.atoms.len(), text: text.to_owned() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gro_text_is_passed_through() {
        let text = "two atoms\n    2\n    1SOL     OW    1   0.230   0.628   0.113\n\
                    \x20   1SOL    HW1    2   0.137   0.626   0.150\n   1.86206   1.86206   1.86206\n";
        let structure = from_bytes(text.as_bytes(), "ignored", Atoms::All).unwrap();
        assert_eq!(structure.atoms, 2);
        assert_eq!(structure.text, text);
    }

    #[test]
    fn a_set_of_atoms_is_named_or_refused() {
        assert_eq!(Atoms::from_name("all"), Some(Atoms::All));
        assert_eq!(Atoms::from_name("trajectory"), Some(Atoms::Trajectory));
        assert_eq!(Atoms::from_name("some"), None);
    }

    #[test]
    fn other_bytes_are_refused_with_a_reason() {
        let error = from_bytes(&[0xff, 0xfe, 0x00, 0x01], "x", Atoms::All).unwrap_err();
        assert!(matches!(error, ControlError::BadRequest(_)), "{error:?}");
    }
}
