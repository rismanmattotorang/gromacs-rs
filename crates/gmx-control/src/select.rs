// SPDX-License-Identifier: LGPL-2.1-or-later
//! Selections over the system of a job, evaluated on the server.
//!
//! The grammar and the evaluator are [`gmx_select`]; this module only builds the system
//! a selection is evaluated over — from a run input file, and from a frame of the
//! trajectory when distances are to be measured on what the run has reached — and turns
//! the answer into what a client reads.
//!
//! Evaluating on the server, and not in the page, keeps one implementation of the
//! language for the front end, the command line and anything else that asks, and keeps
//! a large topology where it already is.

use gmx_io::tpr;
use gmx_select::{System, evaluate, parse};
use gmx_topology::mtop::{AtomGroupType, Mtop};

use crate::api::{NewSelection, Selected, Word};
use crate::structure::Atoms;
use crate::{ControlError, ControlResult};

/// Most indices an answer carries when the request asks for no other number.
const DEFAULT_LIMIT: usize = 100_000;

/// The words of the language, for completion and for help.
#[must_use]
pub fn vocabulary() -> Vec<Word> {
    gmx_select::vocabulary::ENTRIES
        .iter()
        .map(|entry| Word {
            word: entry.word.to_owned(),
            kind: format!("{:?}", entry.kind).to_lowercase(),
            help: entry.help.to_owned(),
        })
        .collect()
}

/// The system of a run input file, and which of its atoms a frame holds.
///
/// # Errors
/// `BadRequest` when the bytes are not a run input file or hold no topology.
pub fn system_of_tpr(bytes: &[u8], which: Atoms) -> ControlResult<(System, Vec<usize>)> {
    let tpr = tpr::read_without_inputrec(bytes)
        .map_err(|e| ControlError::BadRequest(format!("cannot read the run input file: {e}")))?;
    let mtop = tpr.mtop.ok_or_else(|| {
        ControlError::BadRequest("the run input file holds no topology".to_owned())
    })?;
    let wanted = wanted_atoms(&mtop, which);
    let whole = System::from_mtop(&mtop);
    let cell = Some(tpr.state.boxv);
    let positions = tpr.state.x.unwrap_or_default();
    let system = if wanted.len() == whole.len() {
        whole.with_positions(positions, cell)
    } else {
        let part = part_of(&whole, &wanted);
        let positions = wanted.iter().filter_map(|i| positions.get(*i).copied()).collect();
        part.with_positions(positions, cell)
    };
    Ok((system, wanted))
}

/// Which atoms of `mtop` the request asks for.
fn wanted_atoms(mtop: &Mtop, which: Atoms) -> Vec<usize> {
    let total = usize::try_from(mtop.natoms.max(0)).unwrap_or(0);
    match which {
        Atoms::All => (0..total).collect(),
        // Group 0 of the compressed output is the one that is written.
        Atoms::Trajectory => (0..total)
            .filter(|i| mtop.groups.group_of(AtomGroupType::CompressedPositionOutput, *i) == 0)
            .collect(),
    }
}

/// The atoms of `system` at `wanted`, in that order.
fn part_of(system: &System, wanted: &[usize]) -> System {
    let take_text = |field: &Vec<String>| -> Vec<String> {
        wanted.iter().map(|i| field.get(*i).cloned().unwrap_or_default()).collect()
    };
    let take_f32 = |field: &Vec<f32>| -> Vec<f32> {
        wanted.iter().map(|i| field.get(*i).copied().unwrap_or(0.0)).collect()
    };
    // Residue and molecule numbers stay as they are, so `byres` still takes whole
    // residues and a number a person reads is the number the whole system shows.
    System {
        names: take_text(&system.names),
        res_names: take_text(&system.res_names),
        res_ids: wanted.iter().map(|i| system.res_ids.get(*i).copied().unwrap_or(0)).collect(),
        res_index: wanted.iter().map(|i| system.res_index.get(*i).copied().unwrap_or(0)).collect(),
        chains: if system.chains.is_empty() { Vec::new() } else { take_text(&system.chains) },
        elements: take_text(&system.elements),
        types: take_text(&system.types),
        charges: take_f32(&system.charges),
        masses: take_f32(&system.masses),
        b_factors: if system.b_factors.is_empty() {
            Vec::new()
        } else {
            take_f32(&system.b_factors)
        },
        molecules: wanted.iter().map(|i| system.molecules.get(*i).copied().unwrap_or(0)).collect(),
        ptypes: wanted.iter().map(|i| system.ptypes.get(*i).copied().unwrap_or_default()).collect(),
        positions: Vec::new(),
        cell: system.cell,
    }
}

/// The coordinates one frame holds: a position per atom and the box they were taken in.
pub type FramePositions = (Vec<[f32; 3]>, Option<[[f32; 3]; 3]>);

/// The positions and box in one frame as `/v1/jobs/{id}/frames` writes it.
///
/// # Errors
/// `BadRequest` when the bytes are not a frame.
pub fn positions_of_frame(bytes: &[u8]) -> ControlResult<FramePositions> {
    let bad = || ControlError::BadRequest("that is not a frame".to_owned());
    if bytes.len() < 4 + 8 + 8 + 36 + 4 || bytes[..4] != crate::api::FRAME_MAGIC {
        return Err(bad());
    }
    let f32_at = |at: usize| -> ControlResult<f32> {
        let four: [u8; 4] = bytes.get(at..at + 4).ok_or_else(bad)?.try_into().map_err(|_| bad())?;
        Ok(f32::from_le_bytes(four))
    };
    let mut cell = [[0.0f32; 3]; 3];
    for (i, value) in cell.iter_mut().flatten().enumerate() {
        *value = f32_at(20 + 4 * i)?;
    }
    let count: [u8; 4] = bytes.get(56..60).ok_or_else(bad)?.try_into().map_err(|_| bad())?;
    let count = u32::from_le_bytes(count) as usize;
    let mut positions = Vec::with_capacity(count);
    for i in 0..count {
        let at = 60 + 12 * i;
        positions.push([f32_at(at)?, f32_at(at + 4)?, f32_at(at + 8)?]);
    }
    Ok((positions, Some(cell)))
}

/// Evaluates `request` over `system`, whose atoms are `wanted` of the whole system.
///
/// The indices of the answer count the atoms of the set the request asked for, so they
/// index a frame of the trajectory directly when that set is `trajectory`.
#[must_use]
pub fn answer(request: &NewSelection, system: &System) -> Selected {
    let limit = request.limit.map_or(DEFAULT_LIMIT, |l| l as usize);
    let total = u32::try_from(system.len()).unwrap_or(u32::MAX);
    let expr = match parse(&request.text) {
        Ok(expr) => expr,
        Err(e) => return refused(&e, total),
    };
    let selection = match evaluate(&expr, system) {
        Ok(selection) => selection,
        Err(e) => return refused(&e, total),
    };
    let count = u32::try_from(selection.count()).unwrap_or(u32::MAX);
    let indices: Vec<u32> =
        selection.indices().into_iter().take(limit).filter_map(|i| u32::try_from(i).ok()).collect();
    Selected {
        ok: true,
        error: None,
        start: 0,
        end: 0,
        count,
        total,
        truncated: indices.len() < count as usize,
        indices,
        warnings: selection.warnings,
    }
}

/// The answer to a selection that could not be read or could not be answered.
fn refused(error: &gmx_select::SelectError, total: u32) -> Selected {
    Selected {
        ok: false,
        error: Some(error.message.clone()),
        start: u32::try_from(error.span.start).unwrap_or(u32::MAX),
        end: u32::try_from(error.span.end).unwrap_or(u32::MAX),
        count: 0,
        total,
        indices: Vec::new(),
        truncated: false,
        warnings: Vec::new(),
    }
}

/// The set of atoms a request names.
///
/// # Errors
/// `BadRequest` when the name is not one of them.
pub fn which_atoms(name: Option<&str>) -> ControlResult<Atoms> {
    match name {
        None => Ok(Atoms::All),
        Some(name) => Atoms::from_name(name).ok_or_else(|| {
            ControlError::BadRequest(format!("`{name}` is not `all` or `trajectory`"))
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo() -> System {
        let mut system = System::empty();
        system.push_atom("N", "ALA", 1, "N");
        system.push_atom("CA", "ALA", 1, "C");
        system.push_atom("OW", "SOL", 2, "O");
        system
    }

    fn request(text: &str) -> NewSelection {
        NewSelection {
            text: text.to_owned(),
            job: None,
            structure: None,
            atoms: None,
            frame: None,
            limit: None,
        }
    }

    #[test]
    fn a_selection_answers_with_its_atoms() {
        let answer = answer(&request("protein"), &demo());
        assert!(answer.ok);
        assert_eq!(answer.indices, [0, 1]);
        assert_eq!((answer.count, answer.total), (2, 3));
    }

    #[test]
    fn a_selection_that_cannot_be_read_is_not_an_error_of_the_request() {
        let answer = answer(&request("name CA and wibble"), &demo());
        assert!(!answer.ok);
        assert_eq!((answer.start, answer.end), (12, 18));
        assert!(answer.error.is_some_and(|e| e.contains("wibble")));
    }

    #[test]
    fn a_long_answer_is_cut_short_and_says_so() {
        let mut request = request("all");
        request.limit = Some(1);
        let answer = answer(&request, &demo());
        assert_eq!(answer.indices.len(), 1);
        assert_eq!(answer.count, 3);
        assert!(answer.truncated);
    }

    #[test]
    fn the_vocabulary_names_every_word_with_its_kind() {
        let words = vocabulary();
        assert!(words.iter().any(|w| w.word == "byres" && w.kind == "by"));
        assert!(words.iter().all(|w| !w.help.is_empty()));
    }

    #[test]
    fn a_set_of_atoms_is_named_or_refused() {
        assert_eq!(which_atoms(None).expect("the default"), Atoms::All);
        assert_eq!(which_atoms(Some("trajectory")).expect("a name"), Atoms::Trajectory);
        assert!(which_atoms(Some("some")).is_err());
    }

    #[test]
    fn a_frame_is_read_back_into_positions_and_a_box() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&crate::api::FRAME_MAGIC);
        bytes.extend_from_slice(&7i64.to_le_bytes());
        bytes.extend_from_slice(&1.5f64.to_le_bytes());
        for value in [3.0f32, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 3.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend_from_slice(&2u32.to_le_bytes());
        for value in [0.1f32, 0.2, 0.3, 1.1, 1.2, 1.3] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let (positions, cell) = positions_of_frame(&bytes).expect("a frame");
        assert_eq!(positions, [[0.1, 0.2, 0.3], [1.1, 1.2, 1.3]]);
        assert_eq!(cell.expect("a box")[1][1], 3.0);
    }

    #[test]
    fn bytes_that_are_not_a_frame_are_refused() {
        assert!(positions_of_frame(b"not a frame at all, really not").is_err());
    }
}
