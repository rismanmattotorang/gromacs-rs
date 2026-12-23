// SPDX-License-Identifier: LGPL-2.1-or-later
//! How big a group is: the radius of gyration, and its parts along the principal axes.

use crate::frame::{Frame, Group};
use crate::{AnalysisError, AnalysisResult, Answer, Series};

/// The radius of gyration of `group` in each frame, and its three components around the
/// axes of the box.
///
/// # Errors
/// When the group is empty or weighs nothing.
pub fn gyrate(frames: &[Frame], group: &Group) -> AnalysisResult<Answer> {
    if group.is_empty() {
        return Err(AnalysisError::new("the group has no atom to measure"));
    }
    if group.total_weight() <= 0.0 {
        return Err(AnalysisError::new("the group weighs nothing: give it masses or no weights"));
    }
    let mut total = Vec::with_capacity(frames.len());
    let mut about = [Vec::new(), Vec::new(), Vec::new()];
    for frame in frames {
        let centre = group.centre(frame);
        let mut squared = [0.0f64; 3];
        let mut weight_sum = 0.0f64;
        for (place, atom) in group.atoms.iter().enumerate() {
            let Some(x) = frame.at(*atom) else {
                return Err(AnalysisError::new(format!(
                    "atom {} is not in the frame, which holds {} atoms",
                    atom + 1,
                    frame.x.len()
                )));
            };
            let weight = f64::from(group.weight(place));
            for d in 0..3 {
                let dx = f64::from(x[d]) - centre[d];
                squared[d] += weight * dx * dx;
            }
            weight_sum += weight;
        }
        if weight_sum <= 0.0 {
            return Err(AnalysisError::new("the group weighs nothing in this frame"));
        }
        let rg = ((squared[0] + squared[1] + squared[2]) / weight_sum).sqrt();
        total.push([frame.time, rg]);
        // The part about one axis leaves that axis out, as `gmx gyrate` writes it.
        for d in 0..3 {
            let other = (squared[(d + 1) % 3] + squared[(d + 2) % 3]) / weight_sum;
            about[d].push([frame.time, other.sqrt()]);
        }
    }
    let [x, y, z] = about;
    Ok(Answer::new(
        "gyrate",
        &format!("Radius of gyration of {}", group.name),
        "time",
        "ps",
        vec![
            Series::new("Rg", "nm").with(total),
            Series::new("Rg about x", "nm").with(x),
            Series::new("Rg about y", "nm").with(y),
            Series::new("Rg about z", "nm").with(z),
        ],
        &[
            "The positions are taken as they stand: a molecule broken over the boundary \
             gives a radius that is the size of the box, not of the molecule. Make the \
             molecules whole before this.",
            "The three components are about the axes of the box, not about the principal \
             axes of the molecule: they only mean something while the molecule keeps its \
             orientation.",
        ],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmx_core::{Matrix3, RVec};

    fn cell() -> Matrix3 {
        [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    }

    #[test]
    fn two_atoms_a_distance_apart_have_half_that_as_their_radius() {
        // Two equal masses at ±d/2 give Rg = d/2.
        let x: Vec<RVec> = vec![[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
        let frame = Frame::new(0, 0.0, cell(), x);
        let group = Group::new("pair", vec![0, 1]);
        let answer = gyrate(&[frame], &group).expect("a radius");
        assert!((answer.series[0].points[0][1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_shape_spread_along_one_axis_has_nothing_about_that_axis() {
        let x: Vec<RVec> = vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
        let frame = Frame::new(0, 0.0, cell(), x);
        let group = Group::new("line", vec![0, 1]);
        let answer = gyrate(&[frame], &group).expect("a radius");
        let about_z = answer.series.iter().find(|s| s.name == "Rg about z").expect("about z");
        assert!(about_z.points[0][1] < 1e-6, "{:?}", about_z.points);
        let about_x = answer.series.iter().find(|s| s.name == "Rg about x").expect("about x");
        assert!((about_x.points[0][1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_heavy_atom_pulls_the_centre_and_shrinks_the_radius() {
        let x: Vec<RVec> = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let frame = Frame::new(0, 0.0, cell(), x);
        let even =
            gyrate(std::slice::from_ref(&frame), &Group::new("pair", vec![0, 1])).expect("even");
        let uneven = gyrate(&[frame], &Group::new("pair", vec![0, 1]).weighted(vec![10.0, 1.0]))
            .expect("uneven");
        assert!(uneven.series[0].points[0][1] < even.series[0].points[0][1]);
    }

    #[test]
    fn a_group_that_weighs_nothing_is_refused_with_a_reason() {
        let frame = Frame::new(0, 0.0, cell(), vec![[0.0, 0.0, 0.0]]);
        let group = Group::new("massless", vec![0]).weighted(vec![0.0]);
        let error = gyrate(&[frame], &group).expect_err("no weight");
        assert!(error.message.contains("weighs nothing"), "{}", error.message);
    }
}
