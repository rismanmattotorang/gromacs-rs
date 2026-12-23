// SPDX-License-Identifier: LGPL-2.1-or-later
//! How far things travel: the mean squared displacement, and the slope that is called a
//! diffusion coefficient.

use crate::frame::{Frame, Group};
use crate::{AnalysisError, AnalysisResult, Answer, Series};

/// The mean squared displacement of the atoms of `group` against the time between
/// frames, averaged over every pair of frames that far apart.
///
/// The displacement is taken from positions that are **not** wrapped into the box: a
/// trajectory whose molecules jump across the boundary gives a flat curve at the size of
/// the box. The frames are unwrapped here, frame by frame, which works while nothing
/// moves more than half a box between two frames — and says so in a note.
///
/// # Errors
/// When the group is empty or there are fewer than two frames.
pub fn msd(frames: &[Frame], group: &Group) -> AnalysisResult<Answer> {
    if group.is_empty() {
        return Err(AnalysisError::new("the group has no atom to follow"));
    }
    if frames.len() < 2 {
        return Err(AnalysisError::new(
            "a displacement needs at least two frames; one frame has none",
        ));
    }
    let tracks = unwrapped(frames, group)?;
    let count = frames.len();
    // Every pair of frames that are `gap` apart, averaged: the usual estimator, which
    // uses the long trajectory for the short gaps and has little for the long ones.
    let mut points = Vec::with_capacity(count);
    for gap in 0..count {
        let pairs = count - gap;
        let mut sum = 0.0f64;
        for start in 0..pairs {
            for atom in 0..group.len() {
                let a = tracks[start][atom];
                let b = tracks[start + gap][atom];
                let mut squared = 0.0f64;
                for d in 0..3 {
                    let dx = b[d] - a[d];
                    squared += dx * dx;
                }
                sum += squared;
            }
        }
        let mean = sum / (pairs * group.len()) as f64;
        let delta = frames[gap].time - frames[0].time;
        points.push([delta, mean]);
    }
    let fitted = slope(&points);
    let mut notes = vec![
        "The displacement is averaged over every pair of frames that far apart, so the \
         short times rest on many pairs and the long times on few: the right-hand end of \
         this curve is the noisiest part of it."
            .to_owned(),
        "Positions are unwrapped frame by frame. That is right while nothing travels more \
         than half a box between two frames; a trajectory written rarely breaks it."
            .to_owned(),
    ];
    if let Some((coefficient, from, to)) = fitted {
        notes.push(format!(
            "A straight line through the middle of the curve ({from:.1} to {to:.1} ps) has a \
             slope of {:.4e} cm²/s as a diffusion coefficient. It is a slope, not a \
             measurement: it depends on the range fitted, on the size of the box, and on \
             whether the curve is straight there at all.",
            coefficient
        ));
    }
    Ok(Answer::new(
        "msd",
        &format!("Displacement of {}", group.name),
        "time between frames",
        "ps",
        vec![Series::new(format!("MSD of {}", group.name), "nm²").with(points)],
        &notes.iter().map(String::as_str).collect::<Vec<_>>(),
    ))
}

/// The positions of the group in each frame, unwrapped against the frame before it.
fn unwrapped(frames: &[Frame], group: &Group) -> AnalysisResult<Vec<Vec<[f64; 3]>>> {
    let mut out: Vec<Vec<[f64; 3]>> = Vec::with_capacity(frames.len());
    for (f, frame) in frames.iter().enumerate() {
        let mut here = Vec::with_capacity(group.len());
        for (place, atom) in group.atoms.iter().enumerate() {
            let x = frame.at(*atom).ok_or_else(|| {
                AnalysisError::new(format!(
                    "atom {} is not in the frame, which holds {} atoms",
                    atom + 1,
                    frame.x.len()
                ))
            })?;
            let value = [f64::from(x[0]), f64::from(x[1]), f64::from(x[2])];
            if f == 0 {
                here.push(value);
                continue;
            }
            let before = out[f - 1][place];
            let lengths = frame.lengths();
            let rectangular = frame.rectangular();
            let mut moved = [0.0f64; 3];
            for d in 0..3 {
                let length = f64::from(lengths[d]);
                if rectangular && length > 0.0 {
                    // Where the atom was, brought into the box; then the shortest step
                    // from there to where it is now, added to where it was.
                    let step = value[d] - wrapped(before[d], length);
                    moved[d] = before[d] + step - (step / length).round() * length;
                } else {
                    moved[d] = value[d];
                }
            }
            here.push(moved);
        }
        out.push(here);
    }
    Ok(out)
}

/// `x` brought into `[0, length)`.
fn wrapped(x: f64, length: f64) -> f64 {
    if length <= 0.0 {
        return x;
    }
    x - (x / length).floor() * length
}

/// The slope of the middle half of the curve, as a diffusion coefficient in cm²/s, with
/// the range it was taken over.
///
/// Einstein's relation in three dimensions: MSD = 6 D t. The units here are nm² and ps,
/// and 1 nm²/ps is 10⁻⁵ cm²/s.
fn slope(points: &[[f64; 2]]) -> Option<(f64, f64, f64)> {
    if points.len() < 8 {
        return None;
    }
    let from = points.len() / 4;
    let to = points.len() - points.len() / 4;
    let part = &points[from..to];
    let n = part.len() as f64;
    let mean_x = part.iter().map(|p| p[0]).sum::<f64>() / n;
    let mean_y = part.iter().map(|p| p[1]).sum::<f64>() / n;
    let mut top = 0.0;
    let mut bottom = 0.0;
    for point in part {
        top += (point[0] - mean_x) * (point[1] - mean_y);
        bottom += (point[0] - mean_x) * (point[0] - mean_x);
    }
    if bottom <= 0.0 {
        return None;
    }
    let per_ps = top / bottom;
    let coefficient = per_ps / 6.0 * 1e-5;
    Some((coefficient, part.first()?[0], part.last()?[0]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmx_core::{Matrix3, RVec};

    fn cell(length: f32) -> Matrix3 {
        [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]
    }

    /// One atom moving at a steady speed along x, wrapped into the box.
    fn walking(count: usize, step: f32, length: f32) -> Vec<Frame> {
        (0..count)
            .map(|i| {
                let x = (i as f32) * step;
                let wrapped = x - (x / length).floor() * length;
                let position: Vec<RVec> = vec![[wrapped, 0.0, 0.0]];
                Frame::new(i as i64, i as f64, cell(length), position)
            })
            .collect()
    }

    #[test]
    fn an_atom_that_does_not_move_has_no_displacement() {
        let frames: Vec<Frame> =
            (0..5).map(|i| Frame::new(i, i as f64, cell(5.0), vec![[1.0, 1.0, 1.0]])).collect();
        let answer = msd(&frames, &Group::new("one", vec![0])).expect("a displacement");
        assert!(answer.series[0].points.iter().all(|p| p[1] < 1e-9));
    }

    #[test]
    fn an_atom_at_a_steady_speed_has_a_displacement_that_goes_as_the_square_of_the_time() {
        let frames = walking(10, 0.1, 5.0);
        let answer = msd(&frames, &Group::new("one", vec![0])).expect("a displacement");
        let points = &answer.series[0].points;
        // At a gap of n frames the atom moved 0.1 n nm, so the squared displacement is
        // 0.01 n².
        for (gap, point) in points.iter().enumerate() {
            let expected = 0.01 * (gap * gap) as f64;
            assert!((point[1] - expected).abs() < 1e-6, "gap {gap}: {point:?}");
        }
    }

    #[test]
    fn an_atom_that_crosses_the_boundary_is_followed_through_it() {
        // Steps of 0.4 nm in a box 1 nm across: the atom wraps several times.
        let frames = walking(8, 0.4, 1.0);
        let answer = msd(&frames, &Group::new("one", vec![0])).expect("a displacement");
        let last = answer.series[0].points.last().expect("a point");
        // Seven steps of 0.4 nm is 2.8 nm, squared is 7.84 nm² — far beyond the box.
        assert!((last[1] - 7.84).abs() < 1e-6, "{last:?}");
    }

    #[test]
    fn the_notes_give_the_slope_as_a_slope_and_not_as_a_measurement() {
        let frames = walking(16, 0.1, 10.0);
        let answer = msd(&frames, &Group::new("one", vec![0])).expect("a displacement");
        let note = answer.notes.iter().find(|n| n.contains("cm²/s")).expect("a slope");
        assert!(note.contains("not a"), "{note}");
    }

    #[test]
    fn a_displacement_of_one_frame_is_refused_with_a_reason() {
        let frames = walking(1, 0.1, 5.0);
        let error = msd(&frames, &Group::new("one", vec![0])).expect_err("one frame");
        assert!(error.message.contains("two frames"), "{}", error.message);
    }
}
