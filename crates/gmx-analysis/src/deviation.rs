// SPDX-License-Identifier: LGPL-2.1-or-later
//! How far a structure has moved: the deviation of a whole group over time (RMSD), and
//! the fluctuation of each atom around its own average (RMSF).

use gmx_core::fit::fit_rotation;
use gmx_core::{Matrix3, RVec};

use crate::frame::{Frame, Group};
use crate::{AnalysisError, AnalysisResult, Answer, Series};

/// The root-mean-square deviation of `group` in each frame from the same group in
/// `reference`, after the rotation and translation that fit one onto the other.
///
/// The fit is the least-squares fit GROMACS uses (`gmx rms`): both are moved so that
/// their weighted centres are at the origin, and the rotation that minimises the
/// weighted sum of squared distances is applied.
///
/// # Errors
/// When the group is empty, or an atom of it is not in a frame.
pub fn rmsd(reference: &Frame, frames: &[Frame], group: &Group) -> AnalysisResult<Answer> {
    if group.is_empty() {
        return Err(AnalysisError::new("the group has no atom to measure"));
    }
    let weights: Vec<f32> = (0..group.len()).map(|i| group.weight(i)).collect();
    let centred_reference = centred(reference, group)?;
    let mut points = Vec::with_capacity(frames.len());
    for frame in frames {
        let moved = centred(frame, group)?;
        let rotation = fit_rotation(&weights, &centred_reference, &moved)
            .map_err(|e| AnalysisError::new(format!("the fit failed: {e}")))?;
        let mut sum = 0.0f64;
        let mut total = 0.0f64;
        for (i, x) in moved.iter().enumerate() {
            let turned = turn(rotation, *x);
            let Some(r) = centred_reference.get(i) else { continue };
            let weight = f64::from(weights.get(i).copied().unwrap_or(1.0));
            let mut squared = 0.0f64;
            for d in 0..3 {
                let dx = f64::from(turned[d]) - f64::from(r[d]);
                squared += dx * dx;
            }
            sum += weight * squared;
            total += weight;
        }
        let value = if total > 0.0 { (sum / total).sqrt() } else { 0.0 };
        points.push([frame.time, value]);
    }
    Ok(Answer::new(
        "rmsd",
        &format!("Deviation of {}", group.name),
        "time",
        "ps",
        vec![Series::new(format!("RMSD of {}", group.name), "nm").with(points)],
        &[
            "The deviation is taken after fitting each frame onto the reference, so it is \
             shape and not position: a molecule that drifts across the box has a deviation \
             of zero.",
            "A deviation that rises and then flattens says the structure settled; one that \
             is still rising says the run is not finished, not that the structure is bad.",
        ],
    ))
}

/// The root-mean-square fluctuation of each atom of `group` around its own average
/// position, over `frames`, after fitting each frame onto `reference`.
///
/// # Errors
/// When the group is empty, when there are fewer than two frames, or when an atom of the
/// group is not in a frame.
pub fn rmsf(reference: &Frame, frames: &[Frame], group: &Group) -> AnalysisResult<Answer> {
    if group.is_empty() {
        return Err(AnalysisError::new("the group has no atom to measure"));
    }
    if frames.len() < 2 {
        return Err(AnalysisError::new(
            "a fluctuation needs at least two frames; one frame has none",
        ));
    }
    let weights: Vec<f32> = (0..group.len()).map(|i| group.weight(i)).collect();
    let centred_reference = centred(reference, group)?;
    // Each frame is fitted, then averaged; the fluctuation is around that average.
    let mut fitted: Vec<Vec<RVec>> = Vec::with_capacity(frames.len());
    for frame in frames {
        let moved = centred(frame, group)?;
        let rotation = fit_rotation(&weights, &centred_reference, &moved)
            .map_err(|e| AnalysisError::new(format!("the fit failed: {e}")))?;
        fitted.push(moved.iter().map(|x| turn(rotation, *x)).collect());
    }
    let count = fitted.len() as f64;
    let mut points = Vec::with_capacity(group.len());
    for i in 0..group.len() {
        let mut mean = [0.0f64; 3];
        for frame in &fitted {
            let Some(x) = frame.get(i) else { continue };
            for d in 0..3 {
                mean[d] += f64::from(x[d]) / count;
            }
        }
        let mut squared = 0.0f64;
        for frame in &fitted {
            let Some(x) = frame.get(i) else { continue };
            for d in 0..3 {
                let dx = f64::from(x[d]) - mean[d];
                squared += dx * dx;
            }
        }
        let atom = group.atoms.get(i).copied().unwrap_or(i);
        points.push([(atom + 1) as f64, (squared / count).sqrt()]);
    }
    Ok(Answer::new(
        "rmsf",
        &format!("Fluctuation per atom of {}", group.name),
        "atom",
        "",
        vec![Series::new(format!("RMSF of {}", group.name), "nm").with(points)],
        &[
            "The fluctuation is around each atom's own average over these frames, after \
             fitting: it says which parts move, not how far the whole moved.",
            "A short trajectory gives a small fluctuation for everything, because nothing \
             has had time to move. Compare runs of the same length.",
        ],
    ))
}

/// The positions of `group` with its weighted centre at the origin.
fn centred(frame: &Frame, group: &Group) -> AnalysisResult<Vec<RVec>> {
    let centre = group.centre(frame);
    let mut out = Vec::with_capacity(group.len());
    for atom in &group.atoms {
        let x = frame.at(*atom).ok_or_else(|| {
            AnalysisError::new(format!(
                "atom {} is not in the frame, which holds {} atoms",
                atom + 1,
                frame.x.len()
            ))
        })?;
        out.push([
            (f64::from(x[0]) - centre[0]) as f32,
            (f64::from(x[1]) - centre[1]) as f32,
            (f64::from(x[2]) - centre[2]) as f32,
        ]);
    }
    Ok(out)
}

/// `x` turned by `rotation`.
fn turn(rotation: Matrix3, x: RVec) -> RVec {
    let mut out = [0.0f32; 3];
    for r in 0..3 {
        let mut sum = 0.0f64;
        for c in 0..3 {
            sum += f64::from(rotation[r][c]) * f64::from(x[c]);
        }
        out[r] = sum as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell() -> Matrix3 {
        [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    }

    /// Four atoms that are not in a line or a plane, so a fit is well determined.
    fn shape() -> Vec<RVec> {
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }

    fn group() -> Group {
        Group::new("all", vec![0, 1, 2, 3])
    }

    #[test]
    fn a_structure_against_itself_deviates_by_nothing() {
        let frame = Frame::new(0, 0.0, cell(), shape());
        let answer = rmsd(&frame, std::slice::from_ref(&frame), &group()).expect("a deviation");
        assert!(answer.series[0].points[0][1] < 1e-6);
    }

    #[test]
    fn a_structure_that_only_moved_deviates_by_nothing() {
        let reference = Frame::new(0, 0.0, cell(), shape());
        let moved: Vec<RVec> =
            shape().into_iter().map(|x| [x[0] + 2.5, x[1] - 1.0, x[2] + 0.5]).collect();
        let frame = Frame::new(1, 1.0, cell(), moved);
        let answer = rmsd(&reference, &[frame], &group()).expect("a deviation");
        assert!(answer.series[0].points[0][1] < 1e-5, "{:?}", answer.series[0].points);
    }

    #[test]
    fn a_structure_that_only_turned_deviates_by_nothing() {
        let reference = Frame::new(0, 0.0, cell(), shape());
        // A quarter turn about z.
        let turned: Vec<RVec> = shape().into_iter().map(|x| [-x[1], x[0], x[2]]).collect();
        let frame = Frame::new(1, 1.0, cell(), turned);
        let answer = rmsd(&reference, &[frame], &group()).expect("a deviation");
        assert!(answer.series[0].points[0][1] < 1e-5, "{:?}", answer.series[0].points);
    }

    #[test]
    fn a_structure_that_changed_shape_deviates_by_what_it_changed() {
        let reference = Frame::new(0, 0.0, cell(), shape());
        // One atom moves 0.4 nm; the other three do not. The centre moves with it, so
        // the deviation is not simply 0.4/2, and the test asks only that it is in the
        // range a single atom moving that far can give.
        let mut moved = shape();
        moved[1][0] += 0.4;
        let frame = Frame::new(1, 1.0, cell(), moved);
        let answer = rmsd(&reference, &[frame], &group()).expect("a deviation");
        let value = answer.series[0].points[0][1];
        assert!(value > 0.05 && value < 0.4, "{value}");
    }

    #[test]
    fn the_deviation_carries_the_time_of_each_frame() {
        let reference = Frame::new(0, 0.0, cell(), shape());
        let frames: Vec<Frame> =
            (1..4).map(|i| Frame::new(i, f64::from(i as u32) * 2.0, cell(), shape())).collect();
        let answer = rmsd(&reference, &frames, &group()).expect("a deviation");
        let times: Vec<f64> = answer.series[0].points.iter().map(|p| p[0]).collect();
        assert_eq!(times, [2.0, 4.0, 6.0]);
    }

    #[test]
    fn an_atom_that_does_not_move_does_not_fluctuate() {
        let reference = Frame::new(0, 0.0, cell(), shape());
        let frames: Vec<Frame> = (0..4).map(|i| Frame::new(i, i as f64, cell(), shape())).collect();
        let answer = rmsf(&reference, &frames, &group()).expect("a fluctuation");
        assert!(answer.series[0].points.iter().all(|p| p[1] < 1e-6));
    }

    #[test]
    fn an_atom_that_moves_back_and_forth_fluctuates_by_half_its_swing() {
        let reference = Frame::new(0, 0.0, cell(), shape());
        let mut frames = Vec::new();
        for (i, offset) in [0.1f32, -0.1, 0.1, -0.1].into_iter().enumerate() {
            let mut x = shape();
            // Move the first atom, which is at the origin of the shape.
            x[0][2] += offset;
            frames.push(Frame::new(i as i64, i as f64, cell(), x));
        }
        let answer = rmsf(&reference, &frames, &group()).expect("a fluctuation");
        let first = answer.series[0].points[0][1];
        assert!(first > 0.05, "the atom that moves should fluctuate: {first}");
        let others: Vec<f64> = answer.series[0].points[1..].iter().map(|p| p[1]).collect();
        assert!(others.iter().all(|v| *v < first), "{others:?}");
    }

    #[test]
    fn a_fluctuation_of_one_frame_is_refused_with_a_reason() {
        let frame = Frame::new(0, 0.0, cell(), shape());
        let error = rmsf(&frame, std::slice::from_ref(&frame), &group()).expect_err("one frame");
        assert!(error.message.contains("two frames"), "{}", error.message);
    }

    #[test]
    fn an_empty_group_is_refused() {
        let frame = Frame::new(0, 0.0, cell(), shape());
        assert!(rmsd(&frame, &[], &Group::new("none", vec![])).is_err());
    }

    #[test]
    fn an_atom_that_is_not_in_the_frame_is_refused_with_its_number() {
        let frame = Frame::new(0, 0.0, cell(), shape());
        let group = Group::new("too many", vec![0, 99]);
        let error = rmsd(&frame, std::slice::from_ref(&frame), &group).expect_err("no atom 100");
        assert!(error.message.contains("100"), "{}", error.message);
    }
}
