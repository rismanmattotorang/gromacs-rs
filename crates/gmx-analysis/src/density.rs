// SPDX-License-Identifier: LGPL-2.1-or-later
//! Where the mass is: a profile along one axis of the box.

use crate::frame::{Frame, Group};
use crate::{AnalysisError, AnalysisResult, Answer, Series};

/// Which axis a profile is taken along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    /// Along x.
    X,
    /// Along y.
    Y,
    /// Along z, which is the one a bilayer or a slab is built along.
    Z,
}

impl Axis {
    /// The axis this letter names.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "x" => Some(Self::X),
            "y" => Some(Self::Y),
            "z" => Some(Self::Z),
            _ => None,
        }
    }

    fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    fn letter(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }
}

/// The density of each group along `axis`, averaged over the frames, in kg/m³ when the
/// groups carry masses in u and in atoms per nm³ when they do not.
///
/// # Errors
/// When there are no frames, no groups, no bins, or the box has no length along the
/// axis.
pub fn density(
    frames: &[Frame],
    groups: &[Group],
    axis: Axis,
    bins: usize,
) -> AnalysisResult<Answer> {
    if frames.is_empty() {
        return Err(AnalysisError::new("there is no frame to take a profile from"));
    }
    if groups.is_empty() {
        return Err(AnalysisError::new("there is no group to take a profile of"));
    }
    if bins == 0 {
        return Err(AnalysisError::new("a profile needs at least one bin"));
    }
    let d = axis.index();
    let weighted = groups.iter().any(|g| !g.weights.is_empty());
    let mut sums: Vec<Vec<f64>> = vec![vec![0.0; bins]; groups.len()];
    let mut length_sum = 0.0f64;
    for frame in frames {
        let length = f64::from(frame.lengths()[d]);
        if length <= 0.0 {
            return Err(AnalysisError::new(format!(
                "the box has no length along {}",
                axis.letter()
            )));
        }
        length_sum += length;
        let area = frame.volume() / length;
        let width = length / bins as f64;
        for (g, group) in groups.iter().enumerate() {
            for (place, atom) in group.atoms.iter().enumerate() {
                let Some(x) = frame.at(*atom) else {
                    return Err(AnalysisError::new(format!(
                        "atom {} is not in the frame, which holds {} atoms",
                        atom + 1,
                        frame.x.len()
                    )));
                };
                let mut position = f64::from(x[d]);
                position -= (position / length).floor() * length;
                let bin = ((position / width) as usize).min(bins - 1);
                let weight = f64::from(group.weight(place));
                // Per volume of the slab, so that a profile of a box that breathes under
                // pressure coupling is still a density.
                sums[g][bin] += weight / (area * width);
            }
        }
    }
    let count = frames.len() as f64;
    let mean_length = length_sum / count;
    let width = mean_length / bins as f64;
    // 1 u/nm³ is 1.660 539 kg/m³.
    let to_si = if weighted { 1.660_539_066_6 } else { 1.0 };
    let unit = if weighted { "kg/m³" } else { "atoms/nm³" };
    let series = groups
        .iter()
        .zip(sums)
        .map(|(group, sum)| {
            let points = sum
                .into_iter()
                .enumerate()
                .map(|(bin, value)| [(bin as f64 + 0.5) * width, value / count * to_si])
                .collect();
            Series::new(group.name.clone(), unit).with(points)
        })
        .collect();
    Ok(Answer::new(
        "density",
        &format!("Density along {}", axis.letter()),
        axis.letter(),
        "nm",
        series,
        &[
            "The profile is against the box, not against the system: a bilayer that moves \
             through the box smears its own profile. Centre the system on what is being \
             profiled first.",
            "The bins are of the average box length; under pressure coupling the box moves, \
             and each frame is binned against its own length before that average is taken.",
        ],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmx_core::{Matrix3, RVec};

    fn cell(length: f32) -> Matrix3 {
        [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]
    }

    #[test]
    fn atoms_spread_evenly_give_a_flat_profile() {
        // Ten atoms, evenly spaced along z in a box of 1 nm³ per unit.
        let x: Vec<RVec> = (0..10).map(|i| [0.5, 0.5, 0.05 + i as f32 * 0.1]).collect();
        let frame = Frame::new(0, 0.0, cell(1.0), x);
        let group = Group::new("all", (0..10).collect());
        let answer = density(&[frame], &[group], Axis::Z, 10).expect("a profile");
        let values: Vec<f64> = answer.series[0].points.iter().map(|p| p[1]).collect();
        // One atom per bin, each bin 0.1 nm thick over an area of 1 nm²: 10 per nm³.
        assert!(values.iter().all(|v| (v - 10.0).abs() < 1e-6), "{values:?}");
    }

    #[test]
    fn atoms_in_one_half_leave_the_other_half_empty() {
        let x: Vec<RVec> = (0..5).map(|i| [0.5, 0.5, 0.05 + i as f32 * 0.1]).collect();
        let frame = Frame::new(0, 0.0, cell(1.0), x);
        let group = Group::new("half", (0..5).collect());
        let answer = density(&[frame], &[group], Axis::Z, 10).expect("a profile");
        let values: Vec<f64> = answer.series[0].points.iter().map(|p| p[1]).collect();
        assert!(values[..5].iter().all(|v| *v > 0.0), "{values:?}");
        assert!(values[5..].iter().all(|v| *v == 0.0), "{values:?}");
    }

    #[test]
    fn masses_turn_the_profile_into_a_density_in_si_units() {
        // One atom of 18 u in a box of 1 nm³, in one bin of the whole box.
        let frame = Frame::new(0, 0.0, cell(1.0), vec![[0.5, 0.5, 0.5]]);
        let group = Group::new("water", vec![0]).weighted(vec![18.0]);
        let answer = density(&[frame], &[group], Axis::Z, 1).expect("a profile");
        let value = answer.series[0].points[0][1];
        assert!((value - 18.0 * 1.660_539_066_6).abs() < 1e-3, "{value}");
        assert_eq!(answer.series[0].unit, "kg/m³");
    }

    #[test]
    fn an_atom_outside_the_box_is_brought_into_it() {
        let frame = Frame::new(0, 0.0, cell(1.0), vec![[0.5, 0.5, 1.25]]);
        let group = Group::new("one", vec![0]);
        let answer = density(&[frame], &[group], Axis::Z, 4).expect("a profile");
        let values: Vec<f64> = answer.series[0].points.iter().map(|p| p[1]).collect();
        // 1.25 nm in a box of 1 nm is 0.25 nm: the second bin of four.
        assert!(values[1] > 0.0, "{values:?}");
    }

    #[test]
    fn a_profile_of_no_frames_is_refused_with_a_reason() {
        let error = density(&[], &[Group::new("x", vec![0])], Axis::Z, 10).expect_err("no frames");
        assert!(error.message.contains("no frame"), "{}", error.message);
    }
}
