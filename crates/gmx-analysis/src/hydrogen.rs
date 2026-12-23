// SPDX-License-Identifier: LGPL-2.1-or-later
//! Hydrogen bonds, counted by geometry.
//!
//! A hydrogen bond is counted here when the donor and the acceptor are no further apart
//! than `distance` nanometres and the angle at the hydrogen, between the donor and the
//! acceptor, is no further from straight than `angle` degrees. That is a geometric
//! criterion, not an energy: it is the one `gmx hbond` uses, with the same defaults.

use crate::frame::Frame;
use crate::{AnalysisError, AnalysisResult, Answer, Series};

/// The default donor-acceptor distance, in nanometres.
pub const DISTANCE: f64 = 0.35;

/// The default departure from a straight angle, in degrees.
pub const ANGLE: f64 = 30.0;

/// A donor: the heavy atom and one hydrogen bound to it, counted from 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Donor {
    /// The heavy atom.
    pub heavy: usize,
    /// The hydrogen on it.
    pub hydrogen: usize,
}

impl Donor {
    /// A donor of these two atoms.
    #[must_use]
    pub fn new(heavy: usize, hydrogen: usize) -> Self {
        Self { heavy, hydrogen }
    }
}

/// How many hydrogen bonds there are between `donors` and `acceptors` in each frame.
///
/// # Errors
/// When there are no donors, no acceptors or no frames, when the distance or the angle
/// is not positive, or when an atom is not in a frame.
pub fn bonds(
    frames: &[Frame],
    donors: &[Donor],
    acceptors: &[usize],
    distance: f64,
    angle: f64,
) -> AnalysisResult<Answer> {
    if donors.is_empty() || acceptors.is_empty() {
        return Err(AnalysisError::new("there must be a donor and an acceptor"));
    }
    if frames.is_empty() {
        return Err(AnalysisError::new("there is no frame to measure"));
    }
    if distance <= 0.0 || angle <= 0.0 {
        return Err(AnalysisError::new("the distance and the angle must be positive"));
    }
    let smallest = (angle.to_radians()).cos();
    let mut count = Series::new("hydrogen bonds", "");
    for frame in frames {
        let mut found = 0.0f64;
        for donor in donors {
            let (Some(heavy), Some(hydrogen)) = (frame.at(donor.heavy), frame.at(donor.hydrogen))
            else {
                return Err(AnalysisError::new(format!(
                    "atom {} or {} is not in the frame, which holds {} atoms",
                    donor.heavy + 1,
                    donor.hydrogen + 1,
                    frame.x.len()
                )));
            };
            for acceptor in acceptors {
                if *acceptor == donor.heavy || *acceptor == donor.hydrogen {
                    continue;
                }
                let Some(target) = frame.at(*acceptor) else {
                    return Err(AnalysisError::new(format!(
                        "atom {} is not in the frame, which holds {} atoms",
                        acceptor + 1,
                        frame.x.len()
                    )));
                };
                if frame.distance(heavy, target) > distance {
                    continue;
                }
                // The angle at the hydrogen, between where it came from and where it points.
                let back = frame.shortest(hydrogen, heavy);
                let on = frame.shortest(hydrogen, target);
                let Some(cosine) = angle_between(back, on) else { continue };
                // Straight through the hydrogen is 180°, which is a cosine of −1.
                if -cosine >= smallest {
                    found += 1.0;
                }
            }
        }
        count.points.push([frame.time, found]);
    }
    let mean = count.mean().unwrap_or(0.0);
    Ok(Answer::new(
        "hbond",
        "Hydrogen bonds",
        "time",
        "ps",
        vec![count],
        &[
            &format!(
                "A bond is counted when the donor and the acceptor are within \
                 {distance} nm and the angle at the hydrogen is within {angle}° of \
                 straight. That is geometry, not an energy, and a different criterion \
                 gives a different number."
            ),
            "The donors and the acceptors are the ones given. Nothing here decides which \
             atom can donate or accept, so a list that misses a group misses its bonds.",
            &format!("{mean:.2} bonds on average over these frames."),
        ],
    ))
}

/// The cosine of the angle between two vectors, when both have a length.
fn angle_between(a: [f64; 3], b: [f64; 3]) -> Option<f64> {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let la = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let lb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    if la <= 0.0 || lb <= 0.0 {
        return None;
    }
    Some(dot / (la * lb))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmx_core::{Matrix3, RVec};

    fn cell(length: f32) -> Matrix3 {
        [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]
    }

    /// O-H … O, straight, 0.28 nm between the two oxygens.
    fn straight() -> Vec<RVec> {
        vec![[1.0, 1.0, 1.0], [1.1, 1.0, 1.0], [1.28, 1.0, 1.0]]
    }

    #[test]
    fn a_straight_bond_within_reach_is_counted() {
        let frame = Frame::new(0, 0.0, cell(5.0), straight());
        let answer = bonds(&[frame], &[Donor::new(0, 1)], &[2], DISTANCE, ANGLE).expect("a count");
        assert_eq!(answer.series[0].points[0][1], 1.0);
    }

    #[test]
    fn an_acceptor_too_far_away_is_not_counted() {
        let x = vec![[1.0, 1.0, 1.0], [1.1, 1.0, 1.0], [1.5, 1.0, 1.0]];
        let frame = Frame::new(0, 0.0, cell(5.0), x);
        let answer = bonds(&[frame], &[Donor::new(0, 1)], &[2], DISTANCE, ANGLE).expect("a count");
        assert_eq!(answer.series[0].points[0][1], 0.0);
    }

    #[test]
    fn a_bent_bond_is_not_counted() {
        // The hydrogen points away from the acceptor: the angle at it is about 90°.
        let x = vec![[1.0, 1.0, 1.0], [1.0, 1.1, 1.0], [1.28, 1.0, 1.0]];
        let frame = Frame::new(0, 0.0, cell(5.0), x);
        let answer = bonds(&[frame], &[Donor::new(0, 1)], &[2], DISTANCE, ANGLE).expect("a count");
        assert_eq!(answer.series[0].points[0][1], 0.0);
    }

    #[test]
    fn a_wider_angle_counts_what_a_narrow_one_does_not() {
        let x = vec![[1.0, 1.0, 1.0], [1.08, 1.03, 1.0], [1.28, 1.0, 1.0]];
        let frame = Frame::new(0, 0.0, cell(5.0), x);
        let narrow = bonds(std::slice::from_ref(&frame), &[Donor::new(0, 1)], &[2], DISTANCE, 5.0)
            .expect("narrow");
        let wide = bonds(&[frame], &[Donor::new(0, 1)], &[2], DISTANCE, 60.0).expect("wide");
        assert_eq!(narrow.series[0].points[0][1], 0.0);
        assert_eq!(wide.series[0].points[0][1], 1.0);
    }

    #[test]
    fn a_bond_across_the_boundary_is_counted() {
        let x = vec![[1.95, 1.0, 1.0], [0.05, 1.0, 1.0], [0.23, 1.0, 1.0]];
        let frame = Frame::new(0, 0.0, cell(2.0), x);
        let answer = bonds(&[frame], &[Donor::new(0, 1)], &[2], DISTANCE, ANGLE).expect("a count");
        assert_eq!(answer.series[0].points[0][1], 1.0);
    }

    #[test]
    fn the_donor_is_not_its_own_acceptor() {
        let frame = Frame::new(0, 0.0, cell(5.0), straight());
        let answer =
            bonds(&[frame], &[Donor::new(0, 1)], &[0, 1, 2], DISTANCE, ANGLE).expect("a count");
        assert_eq!(answer.series[0].points[0][1], 1.0);
    }

    #[test]
    fn the_notes_say_the_criterion_that_was_used() {
        let frame = Frame::new(0, 0.0, cell(5.0), straight());
        let answer = bonds(&[frame], &[Donor::new(0, 1)], &[2], 0.3, 20.0).expect("a count");
        assert!(answer.notes.iter().any(|n| n.contains("0.3 nm") && n.contains("20°")));
    }

    #[test]
    fn no_acceptor_is_refused_with_a_reason() {
        let frame = Frame::new(0, 0.0, cell(5.0), straight());
        let error =
            bonds(&[frame], &[Donor::new(0, 1)], &[], DISTANCE, ANGLE).expect_err("no acceptor");
        assert!(error.message.contains("acceptor"), "{}", error.message);
    }
}
