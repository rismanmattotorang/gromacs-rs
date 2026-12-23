// SPDX-License-Identifier: LGPL-2.1-or-later
//! Analyses over the trajectory of a job.
//!
//! The measurements themselves are [`gmx_analysis`]; this module reads the frames of a
//! job, turns a selection into a group of atoms with their masses, and gives the answer
//! in the shape a client reads. The notes of an analysis travel with it: what the number
//! is, and what it is not, is part of the answer and not a footnote the page may drop.

use gmx_analysis::{
    Frame, Group, density, deviation, diffusion, hydrogen, size, structure, surface,
};
use gmx_select::System;

use crate::api::{AnalysisAnswer, AnalysisKind, AnalysisSeries, NewAnalysis};
use crate::{ControlError, ControlResult};

/// Most frames one analysis takes, so that a request cannot ask the server to hold a
/// whole long trajectory in memory.
pub const MAX_FRAMES: usize = 5_000;

/// What can be measured, and what each needs to be told.
#[must_use]
pub fn kinds() -> Vec<AnalysisKind> {
    let kind = |id: &str, title: &str, summary: &str, uses: &[&str]| AnalysisKind {
        id: id.to_owned(),
        title: title.to_owned(),
        summary: summary.to_owned(),
        uses: uses.iter().map(|u| (*u).to_owned()).collect(),
    };
    vec![
        kind(
            "rmsd",
            "RMSD",
            "How far the atoms have moved from the first frame, after fitting it away.",
            &[],
        ),
        kind("rmsf", "RMSF", "How much each atom moves about its own average place.", &[]),
        kind("gyrate", "Radius of gyration", "How spread out the atoms are.", &[]),
        kind(
            "msd",
            "Mean squared displacement",
            "How far the atoms wander, and the slope that follows from it.",
            &[],
        ),
        kind(
            "density",
            "Density profile",
            "Where the mass is along one axis of the box.",
            &["axis", "bins"],
        ),
        kind(
            "rdf",
            "Radial distribution function",
            "How many neighbours there are at each distance, against an even spread.",
            &["second", "cutoff", "bins"],
        ),
        kind(
            "sasa",
            "Solvent-accessible surface area",
            "How much of the selection a water-sized probe can touch.",
            &[],
        ),
        kind(
            "hbond",
            "Hydrogen bonds",
            "How many donor-acceptor pairs meet the usual geometric criterion.",
            &["second"],
        ),
    ]
}

/// Measures what `request` asks for over `frames`, whose atoms are those of `system`.
///
/// # Errors
/// `BadRequest` when the kind is not one of [`kinds`], when a selection chooses nothing
/// or cannot be read, or when the analysis itself refuses the numbers it was given.
pub fn measure(
    request: &NewAnalysis,
    system: &System,
    frames: &[Frame],
) -> ControlResult<AnalysisAnswer> {
    if frames.is_empty() {
        return Err(ControlError::BadRequest(
            "that job has written no frame in this range yet".to_owned(),
        ));
    }
    let (group, mut warnings) = group_of(&request.selection, "the selection", system)?;
    let bins = request.bins.unwrap_or(100) as usize;
    let cutoff = request.cutoff.unwrap_or(1.0);
    let Some(first) = frames.first() else {
        return Err(ControlError::BadRequest("there is no frame".to_owned()));
    };
    let answer = match request.kind.as_str() {
        "rmsd" => deviation::rmsd(first, frames, &group),
        "rmsf" => deviation::rmsf(first, frames, &group),
        "gyrate" => size::gyrate(frames, &group),
        "msd" => diffusion::msd(frames, &group),
        "density" => {
            let axis = axis_of(request.axis.as_deref())?;
            density::density(frames, std::slice::from_ref(&group), axis, bins)
        }
        "rdf" => {
            let (second, more) = second_of(request, system, &group)?;
            warnings.extend(more);
            structure::rdf(frames, &group, &second, cutoff, bins)
        }
        "sasa" => {
            let radii = radii_of(system);
            surface::sasa(frames, &group, &group, &radii, surface::PROBE, surface::POINTS)
        }
        "hbond" => {
            let (second, more) = second_of(request, system, &group)?;
            warnings.extend(more);
            let (donors, acceptors, note) = donors_and_acceptors(system, &group, &second, first);
            if let Some(note) = note {
                warnings.push(note);
            }
            hydrogen::bonds(frames, &donors, &acceptors, hydrogen::DISTANCE, hydrogen::ANGLE)
        }
        other => {
            let known: Vec<String> = kinds().into_iter().map(|k| k.id).collect();
            return Err(ControlError::BadRequest(format!(
                "`{other}` is not something this build measures; it measures {}",
                known.join(", ")
            )));
        }
    };
    let answer = answer.map_err(|e| ControlError::BadRequest(e.message))?;
    Ok(AnalysisAnswer {
        id: answer.id,
        title: answer.title,
        x_name: answer.x_name,
        x_unit: answer.x_unit,
        series: answer
            .series
            .into_iter()
            .map(|s| AnalysisSeries { name: s.name, unit: s.unit, points: s.points })
            .collect(),
        notes: answer.notes,
        frames: u32::try_from(frames.len()).unwrap_or(u32::MAX),
        atoms: u32::try_from(group.len()).unwrap_or(u32::MAX),
        warnings,
    })
}

/// The group a selection chooses, with the masses of its atoms as weights.
fn group_of(text: &str, what: &str, system: &System) -> ControlResult<(Group, Vec<String>)> {
    let expr = gmx_select::parse(text)
        .map_err(|e| ControlError::BadRequest(format!("{what} cannot be read: {}", e.message)))?;
    let selection = gmx_select::evaluate(&expr, system)
        .map_err(|e| ControlError::BadRequest(format!("{what}: {}", e.message)))?;
    let atoms = selection.indices();
    if atoms.is_empty() {
        return Err(ControlError::BadRequest(format!("{what} chose no atom")));
    }
    let weights: Vec<f32> = atoms.iter().map(|i| mass_of(system, *i)).collect();
    let group = Group::new(text, atoms).weighted(weights);
    Ok((group, selection.warnings))
}

/// The second group of an analysis that needs two; the first group again when the
/// request names none.
fn second_of(
    request: &NewAnalysis,
    system: &System,
    first: &Group,
) -> ControlResult<(Group, Vec<String>)> {
    match request.second.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
        Some(text) => group_of(text, "the second selection", system),
        None => Ok((first.clone(), Vec::new())),
    }
}

/// The mass of an atom in u, or 1 where the topology gives none.
fn mass_of(system: &System, i: usize) -> f32 {
    match system.masses.get(i) {
        Some(mass) if *mass > 0.0 => *mass,
        _ => 1.0,
    }
}

/// A van der Waals radius in nm for every atom of the system.
fn radii_of(system: &System) -> Vec<f64> {
    (0..system.len())
        .map(|i| {
            let element = system.elements.get(i).map_or("", String::as_str);
            f64::from(gmx_select::system::vdw_radius(element))
        })
        .collect()
}

/// The axis a profile is taken along.
fn axis_of(name: Option<&str>) -> ControlResult<density::Axis> {
    let name = name.unwrap_or("z");
    density::Axis::from_name(name)
        .ok_or_else(|| ControlError::BadRequest(format!("`{name}` is not `x`, `y` or `z`")))
}

/// Which atoms donate and which accept, worked out from the first frame.
///
/// Nothing here reads the bonds of the topology: a hydrogen belongs to the nearest heavy
/// atom that can donate, within 0.13 nm. That is how a hydrogen sits, but a structure
/// whose hydrogens are far from their own atom gives the wrong pairs, and the answer
/// says so.
fn donors_and_acceptors(
    system: &System,
    donors_in: &Group,
    acceptors_in: &Group,
    frame: &Frame,
) -> (Vec<hydrogen::Donor>, Vec<usize>, Option<String>) {
    const BOND: f64 = 0.13;
    let can_bond = |i: usize| {
        let element = system.elements.get(i).map_or("", String::as_str);
        matches!(element, "N" | "O" | "S" | "F")
    };
    let is_hydrogen = |i: usize| system.elements.get(i).map_or("", String::as_str) == "H";
    let heavy: Vec<usize> = donors_in.atoms.iter().copied().filter(|i| can_bond(*i)).collect();
    let mut donors = Vec::new();
    // A hydrogen anywhere in the system may belong to a heavy atom of the group.
    for h in 0..system.len() {
        if !is_hydrogen(h) {
            continue;
        }
        let Some(x) = frame.at(h) else { continue };
        let mut nearest: Option<(usize, f64)> = None;
        for i in &heavy {
            let Some(y) = frame.at(*i) else { continue };
            let d = frame.distance(x, y);
            if d < BOND && nearest.is_none_or(|(_, best)| d < best) {
                nearest = Some((*i, d));
            }
        }
        if let Some((i, _)) = nearest {
            donors.push(hydrogen::Donor::new(i, h));
        }
    }
    let acceptors: Vec<usize> =
        acceptors_in.atoms.iter().copied().filter(|i| can_bond(*i)).collect();
    let note = if donors.is_empty() {
        Some(
            "No hydrogen of the frame sits within 0.13 nm of a nitrogen, oxygen, sulphur \
             or fluorine of the selection: either the model has no hydrogens of its own, \
             as a united-atom force field does, or the elements are not known. There are \
             no bonds to count."
                .to_owned(),
        )
    } else {
        Some(format!(
            "{} donors and {} acceptors, worked out from the first frame by distance and \
             not from the bonds of the topology.",
            donors.len(),
            acceptors.len()
        ))
    };
    (donors, acceptors, note)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmx_core::Matrix3;

    fn cell(length: f32) -> Matrix3 {
        [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]
    }

    /// Two waters, far enough apart to be seen as two.
    fn water() -> (System, Vec<Frame>) {
        let mut system = System::empty();
        for _ in 0..2 {
            system.push_atom("OW", "SOL", 1, "OW");
            system.push_atom("HW1", "SOL", 1, "HW");
            system.push_atom("HW2", "SOL", 1, "HW");
        }
        system.res_ids = vec![1, 1, 1, 2, 2, 2];
        system.res_index = vec![0, 0, 0, 1, 1, 1];
        system.elements = ["O", "H", "H", "O", "H", "H"].iter().map(|e| (*e).to_owned()).collect();
        system.masses = vec![16.0, 1.0, 1.0, 16.0, 1.0, 1.0];
        let one = Frame::new(
            0,
            0.0,
            cell(4.0),
            vec![
                [1.0, 1.0, 1.0],
                [1.1, 1.0, 1.0],
                [1.0, 1.1, 1.0],
                [1.28, 1.0, 1.0],
                [1.38, 1.0, 1.0],
                [1.28, 1.1, 1.0],
            ],
        );
        let mut two = one.clone();
        two.step = 100;
        two.time = 1.0;
        (system, vec![one, two])
    }

    fn request(kind: &str, selection: &str) -> NewAnalysis {
        NewAnalysis {
            job: 1,
            kind: kind.to_owned(),
            selection: selection.to_owned(),
            second: None,
            from: None,
            to: None,
            stride: None,
            axis: None,
            bins: None,
            cutoff: None,
        }
    }

    #[test]
    fn a_structure_that_did_not_move_deviates_by_nothing() {
        let (system, frames) = water();
        let answer = measure(&request("rmsd", "all"), &system, &frames).expect("an answer");
        assert_eq!(answer.id, "rmsd");
        assert_eq!(answer.frames, 2);
        assert_eq!(answer.atoms, 6);
        assert!(answer.series[0].points.iter().all(|p| p[1] < 1e-6));
    }

    #[test]
    fn the_notes_of_the_analysis_travel_with_the_answer() {
        let (system, frames) = water();
        let answer = measure(&request("msd", "all"), &system, &frames).expect("an answer");
        assert!(!answer.notes.is_empty());
    }

    #[test]
    fn an_analysis_that_needs_two_groups_takes_the_first_again_when_given_one() {
        let (system, frames) = water();
        let mut ask = request("rdf", "element O");
        ask.cutoff = Some(1.0);
        ask.bins = Some(10);
        let answer = measure(&ask, &system, &frames).expect("an answer");
        assert_eq!(answer.id, "rdf");
        assert_eq!(answer.atoms, 2);
    }

    #[test]
    fn hydrogen_bonds_are_counted_between_the_two_selections() {
        let (system, frames) = water();
        let mut ask = request("hbond", "resid 1");
        ask.second = Some("resid 2".to_owned());
        let answer = measure(&ask, &system, &frames).expect("an answer");
        assert_eq!(answer.id, "hbond");
        assert_eq!(answer.series[0].points[0][1], 1.0);
        assert!(answer.warnings.iter().any(|w| w.contains("donors")));
    }

    #[test]
    fn a_selection_that_chooses_nothing_is_refused_with_a_reason() {
        let (system, frames) = water();
        let error = measure(&request("rmsd", "protein"), &system, &frames).expect_err("no atom");
        assert!(format!("{error}").contains("chose no atom"), "{error}");
    }

    #[test]
    fn a_selection_that_cannot_be_read_is_refused_at_the_word() {
        let (system, frames) = water();
        let error =
            measure(&request("rmsd", "protein and"), &system, &frames).expect_err("half typed");
        assert!(format!("{error}").contains("cannot be read"), "{error}");
    }

    #[test]
    fn an_unknown_analysis_says_what_this_build_measures() {
        let (system, frames) = water();
        let error = measure(&request("entropy", "all"), &system, &frames).expect_err("unknown");
        let text = format!("{error}");
        assert!(text.contains("rmsd") && text.contains("sasa"), "{text}");
    }

    #[test]
    fn an_axis_that_is_not_an_axis_is_refused() {
        let (system, frames) = water();
        let mut ask = request("density", "all");
        ask.axis = Some("w".to_owned());
        let error = measure(&ask, &system, &frames).expect_err("no such axis");
        assert!(format!("{error}").contains("`x`, `y` or `z`"), "{error}");
    }

    #[test]
    fn every_kind_that_is_offered_can_be_run() {
        let (system, frames) = water();
        for kind in kinds() {
            let mut ask = request(&kind.id, "all");
            ask.bins = Some(10);
            ask.cutoff = Some(1.0);
            let answer = measure(&ask, &system, &frames)
                .unwrap_or_else(|e| panic!("{} should run: {e}", kind.id));
            assert!(!answer.id.is_empty(), "{}", kind.id);
        }
    }
}
