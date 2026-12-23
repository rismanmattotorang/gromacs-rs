// SPDX-License-Identifier: LGPL-2.1-or-later
//! How much of a molecule the solvent can touch: the solvent-accessible surface area.
//!
//! The method is Shrake and Rupley's: points are spread over a sphere of the atom's
//! radius plus the probe's, and a point counts when no other such sphere covers it.

use crate::frame::{Frame, Group};
use crate::{AnalysisError, AnalysisResult, Answer, Series};

/// The radius of the water probe in nanometres.
pub const PROBE: f64 = 0.14;

/// How many points are spread over each atom by default.
pub const POINTS: usize = 240;

/// The solvent-accessible surface area of `group` in each frame, in nm².
///
/// `radii` gives a radius in nanometres for every atom of the system, and the atoms of
/// `against` are the ones that may block the probe — pass the same atoms as `group` for
/// the area of the group on its own, or the whole molecule for the area the group keeps
/// inside it.
///
/// # Errors
/// When the group is empty, there are no frames, `points` is zero, or an atom has no
/// radius.
pub fn sasa(
    frames: &[Frame],
    group: &Group,
    against: &Group,
    radii: &[f64],
    probe: f64,
    points: usize,
) -> AnalysisResult<Answer> {
    if group.is_empty() {
        return Err(AnalysisError::new("the group has no atom"));
    }
    if frames.is_empty() {
        return Err(AnalysisError::new("there is no frame to measure"));
    }
    if points == 0 {
        return Err(AnalysisError::new("there must be at least one point on each atom"));
    }
    let sphere = fibonacci(points);
    let mut series = Series::new(format!("area of {}", group.name), "nm²");
    let mut per_atom = vec![0.0f64; group.len()];
    for frame in frames {
        let mut total = 0.0;
        for (place, i) in group.atoms.iter().enumerate() {
            let Some(x) = frame.at(*i) else {
                return Err(AnalysisError::new(format!(
                    "atom {} is not in the frame, which holds {} atoms",
                    i + 1,
                    frame.x.len()
                )));
            };
            let Some(radius) = radii.get(*i) else {
                return Err(AnalysisError::new(format!("atom {} has no radius", i + 1)));
            };
            let reach = radius + probe;
            // Only atoms whose own sphere can meet this one matter.
            let mut near = Vec::new();
            for j in &against.atoms {
                if j == i {
                    continue;
                }
                let Some(y) = frame.at(*j) else { continue };
                let Some(other) = radii.get(*j) else {
                    return Err(AnalysisError::new(format!("atom {} has no radius", j + 1)));
                };
                let span = reach + other + probe;
                if frame.distance(x, y) < span {
                    near.push((frame.shortest(x, y), other + probe));
                }
            }
            let mut free = 0usize;
            for point in &sphere {
                let p = [point[0] * reach, point[1] * reach, point[2] * reach];
                let covered = near.iter().any(|(d, span)| {
                    let dx = p[0] - d[0];
                    let dy = p[1] - d[1];
                    let dz = p[2] - d[2];
                    dx * dx + dy * dy + dz * dz < span * span
                });
                if !covered {
                    free += 1;
                }
            }
            let area = 4.0 * core::f64::consts::PI * reach * reach * free as f64 / points as f64;
            per_atom[place] += area;
            total += area;
        }
        series.points.push([frame.time, total]);
    }
    let count = frames.len() as f64;
    let largest = per_atom
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(place, area)| (group.atoms[place] + 1, area / count));
    let mut notes = vec![
        "The area is what a sphere the size of a water molecule can touch, not the \
         surface of the atoms themselves."
            .to_owned(),
        format!(
            "Probe {probe} nm, {points} points on each atom: the area is that \
             approximation, and a coarser point count gives a smaller number."
        ),
        "Periodic images are taken through the shortest distance, so an area measured \
         across the boundary is the area in the periodic system, not of an isolated \
         molecule."
            .to_owned(),
    ];
    if let Some((atom, area)) = largest {
        notes.push(format!("Atom {atom} is the most exposed, at {area:.4} nm² on average."));
    }
    let notes: Vec<&str> = notes.iter().map(String::as_str).collect();
    Ok(Answer::new("sasa", "Solvent-accessible surface area", "time", "ps", vec![series], &notes))
}

/// `n` points spread evenly over the unit sphere.
fn fibonacci(n: usize) -> Vec<[f64; 3]> {
    let golden = core::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    (0..n)
        .map(|i| {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let a = golden * i as f64;
            [r * a.cos(), r * a.sin(), z]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gmx_core::Matrix3;

    fn cell(length: f32) -> Matrix3 {
        [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]
    }

    #[test]
    fn one_atom_has_the_area_of_its_sphere() {
        let frame = Frame::new(0, 0.0, cell(10.0), vec![[5.0, 5.0, 5.0]]);
        let group = Group::new("one", vec![0]);
        let answer = sasa(&[frame], &group, &group, &[0.15], PROBE, POINTS).expect("an area");
        let expected = 4.0 * core::f64::consts::PI * (0.15 + PROBE).powi(2);
        let got = answer.series[0].points[0][1];
        assert!((got - expected).abs() < 1e-9, "{got} against {expected}");
    }

    #[test]
    fn an_atom_buried_in_another_has_no_area() {
        let frame = Frame::new(0, 0.0, cell(10.0), vec![[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]);
        let one = Group::new("inner", vec![0]);
        let both = Group::new("both", vec![0, 1]);
        let answer = sasa(&[frame], &one, &both, &[0.1, 0.4], PROBE, POINTS).expect("an area");
        assert_eq!(answer.series[0].points[0][1], 0.0);
    }

    #[test]
    fn two_atoms_that_touch_have_less_area_than_two_apart() {
        let far = Frame::new(0, 0.0, cell(10.0), vec![[2.0, 5.0, 5.0], [8.0, 5.0, 5.0]]);
        let close = Frame::new(0, 0.0, cell(10.0), vec![[5.0, 5.0, 5.0], [5.2, 5.0, 5.0]]);
        let both = Group::new("both", vec![0, 1]);
        let radii = [0.15, 0.15];
        let apart = sasa(&[far], &both, &both, &radii, PROBE, POINTS).expect("apart");
        let together = sasa(&[close], &both, &both, &radii, PROBE, POINTS).expect("together");
        assert!(together.series[0].points[0][1] < apart.series[0].points[0][1]);
    }

    #[test]
    fn the_area_is_given_for_every_frame_with_its_time() {
        let one = Frame::new(0, 0.0, cell(10.0), vec![[5.0, 5.0, 5.0]]);
        let two = Frame::new(1, 2.0, cell(10.0), vec![[5.0, 5.0, 5.0]]);
        let group = Group::new("one", vec![0]);
        let answer = sasa(&[one, two], &group, &group, &[0.15], PROBE, 60).expect("an area");
        assert_eq!(answer.series[0].points.len(), 2);
        assert_eq!(answer.series[0].points[1][0], 2.0);
    }

    #[test]
    fn an_atom_without_a_radius_is_refused_with_its_number() {
        let frame = Frame::new(0, 0.0, cell(10.0), vec![[5.0, 5.0, 5.0], [6.0, 5.0, 5.0]]);
        let group = Group::new("both", vec![0, 1]);
        let error = sasa(&[frame], &group, &group, &[0.15], PROBE, 60).expect_err("no radius");
        assert!(error.message.contains("atom 2"), "{}", error.message);
    }

    #[test]
    fn the_points_are_spread_over_the_whole_sphere() {
        let points = fibonacci(200);
        let sum =
            points.iter().fold([0.0, 0.0, 0.0], |a, p| [a[0] + p[0], a[1] + p[1], a[2] + p[2]]);
        for value in sum {
            let mean = value / points.len() as f64;
            assert!(mean.abs() < 0.01, "{sum:?} should average about the centre");
        }
    }
}
