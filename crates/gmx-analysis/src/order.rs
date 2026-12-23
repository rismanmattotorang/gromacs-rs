// SPDX-License-Identifier: LGPL-2.1-or-later
//! How ordered the bonds of a chain are: the order parameter of a vector against an axis.
//!
//! For a lipid tail this is what is called S_CD when the vector is a carbon-hydrogen
//! bond and the axis is the bilayer normal. The definition is the same whatever the
//! vector is: S = ⟨3 cos²θ − 1⟩ / 2, averaged over the frames and over every pair given.

use crate::density::Axis;
use crate::frame::Frame;
use crate::{AnalysisError, AnalysisResult, Answer, Series};

/// One place along a chain: what it is called, and the bond vectors that belong to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bond {
    /// What this place is called: `C2`, or the number of the carbon.
    pub name: String,
    /// The pairs of atoms whose vector is measured, counted from 0.
    pub pairs: Vec<(usize, usize)>,
}

impl Bond {
    /// A place with these pairs.
    #[must_use]
    pub fn new(name: &str, pairs: Vec<(usize, usize)>) -> Self {
        Self { name: name.to_owned(), pairs }
    }
}

/// The order parameter of each bond against `axis`, averaged over the frames.
///
/// # Errors
/// When there are no bonds or no frames, or an atom of a pair is not in a frame.
pub fn order(frames: &[Frame], bonds: &[Bond], axis: Axis) -> AnalysisResult<Answer> {
    if bonds.is_empty() {
        return Err(AnalysisError::new("there is no bond to measure"));
    }
    if frames.is_empty() {
        return Err(AnalysisError::new("there is no frame to measure"));
    }
    let d = match axis {
        Axis::X => 0,
        Axis::Y => 1,
        Axis::Z => 2,
    };
    let mut points = Vec::with_capacity(bonds.len());
    for (place, bond) in bonds.iter().enumerate() {
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for frame in frames {
            for (a, b) in &bond.pairs {
                let (Some(x), Some(y)) = (frame.at(*a), frame.at(*b)) else {
                    return Err(AnalysisError::new(format!(
                        "atom {} or {} is not in the frame, which holds {} atoms",
                        a + 1,
                        b + 1,
                        frame.x.len()
                    )));
                };
                let v = frame.shortest(y, x);
                let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if length <= 0.0 {
                    continue;
                }
                let cosine = v[d] / length;
                sum += 0.5 * (3.0 * cosine * cosine - 1.0);
                count += 1;
            }
        }
        let value = if count > 0 { sum / count as f64 } else { f64::NAN };
        points.push([(place + 1) as f64, value]);
    }
    let names: Vec<&str> = bonds.iter().map(|b| b.name.as_str()).collect();
    Ok(Answer::new(
        "order",
        "Order parameter along the chain",
        "place along the chain",
        "",
        vec![
            Series::new(format!("S against {} ({})", axis_letter(axis), names.join(", ")), "")
                .with(points),
        ],
        &[
            "S is 1 for a bond along the axis, −0.5 for one across it, and 0 for one that \
             points anywhere: it measures order, not length and not tilt on its own.",
            "This is the order parameter of the vectors given. It is S_CD only when those \
             vectors are carbon-hydrogen bonds and the axis is the bilayer normal; with \
             united-atom lipids the hydrogens have to be reconstructed first, and this \
             does not do that.",
            "The axis is an axis of the box. A bilayer that is not perpendicular to it, or \
             that undulates, gives an order parameter that is too low for that reason \
             alone.",
        ],
    ))
}

fn axis_letter(axis: Axis) -> &'static str {
    match axis {
        Axis::X => "x",
        Axis::Y => "y",
        Axis::Z => "z",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmx_core::{Matrix3, RVec};

    fn cell(length: f32) -> Matrix3 {
        [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]
    }

    fn frame_of(x: Vec<RVec>) -> Frame {
        Frame::new(0, 0.0, cell(10.0), x)
    }

    #[test]
    fn a_bond_along_the_axis_is_fully_ordered() {
        let frame = frame_of(vec![[1.0, 1.0, 1.0], [1.0, 1.0, 1.1]]);
        let bonds = [Bond::new("C1", vec![(0, 1)])];
        let answer = order(&[frame], &bonds, Axis::Z).expect("an order parameter");
        assert!((answer.series[0].points[0][1] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_bond_across_the_axis_is_as_ordered_as_it_can_be_the_other_way() {
        let frame = frame_of(vec![[1.0, 1.0, 1.0], [1.1, 1.0, 1.0]]);
        let bonds = [Bond::new("C1", vec![(0, 1)])];
        let answer = order(&[frame], &bonds, Axis::Z).expect("an order parameter");
        assert!((answer.series[0].points[0][1] + 0.5).abs() < 1e-9);
    }

    #[test]
    fn the_magic_angle_gives_nothing() {
        // cos²θ = 1/3.
        let c = (1.0f32 / 3.0).sqrt();
        let s = (1.0f32 - 1.0 / 3.0).sqrt();
        let frame = frame_of(vec![[1.0, 1.0, 1.0], [1.0 + s * 0.1, 1.0, 1.0 + c * 0.1]]);
        let bonds = [Bond::new("C1", vec![(0, 1)])];
        let answer = order(&[frame], &bonds, Axis::Z).expect("an order parameter");
        assert!(answer.series[0].points[0][1].abs() < 1e-5, "{:?}", answer.series[0].points);
    }

    #[test]
    fn the_direction_of_the_bond_does_not_matter() {
        let one = frame_of(vec![[1.0, 1.0, 1.0], [1.0, 1.0, 1.1]]);
        let other = frame_of(vec![[1.0, 1.0, 1.1], [1.0, 1.0, 1.0]]);
        let bonds = [Bond::new("C1", vec![(0, 1)])];
        let a = order(&[one], &bonds, Axis::Z).expect("one");
        let b = order(&[other], &bonds, Axis::Z).expect("the other");
        assert_eq!(a.series[0].points[0][1], b.series[0].points[0][1]);
    }

    #[test]
    fn a_bond_across_the_boundary_is_measured_through_it() {
        let frame = Frame::new(0, 0.0, cell(2.0), vec![[1.0, 1.0, 0.05], [1.0, 1.0, 1.95]]);
        let bonds = [Bond::new("C1", vec![(0, 1)])];
        let answer = order(&[frame], &bonds, Axis::Z).expect("an order parameter");
        // Through the boundary the bond is 0.1 nm along z: fully ordered.
        assert!((answer.series[0].points[0][1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn every_place_of_the_chain_gets_its_own_value() {
        let frame = frame_of(vec![[1.0, 1.0, 1.0], [1.0, 1.0, 1.1], [1.0, 1.1, 1.1]]);
        let bonds = [Bond::new("C1", vec![(0, 1)]), Bond::new("C2", vec![(1, 2)])];
        let answer = order(&[frame], &bonds, Axis::Z).expect("an order parameter");
        assert_eq!(answer.series[0].points.len(), 2);
        assert!(answer.series[0].points[0][1] > answer.series[0].points[1][1]);
    }

    #[test]
    fn no_bond_is_refused_with_a_reason() {
        let frame = frame_of(vec![[0.0, 0.0, 0.0]]);
        let error = order(&[frame], &[], Axis::Z).expect_err("no bond");
        assert!(error.message.contains("no bond"), "{}", error.message);
    }
}
