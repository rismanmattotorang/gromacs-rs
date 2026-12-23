// SPDX-License-Identifier: LGPL-2.1-or-later
//! What sits next to what: the radial distribution function.

use crate::frame::{Frame, Group};
use crate::{AnalysisError, AnalysisResult, Answer, Series};

/// The radial distribution function between the atoms of `a` and those of `b`, out to
/// `cutoff` nanometres, in `bins` bins, averaged over the frames.
///
/// `g(r)` is the number of atoms of `b` in a shell at `r` around an atom of `a`, divided
/// by what an even spread at the same average density would have put there. An ideal gas
/// gives 1 everywhere.
///
/// # Errors
/// When a group is empty, there are no frames or no bins, the cut-off is not positive,
/// or a frame's box is smaller than twice the cut-off.
pub fn rdf(
    frames: &[Frame],
    a: &Group,
    b: &Group,
    cutoff: f64,
    bins: usize,
) -> AnalysisResult<Answer> {
    if a.is_empty() || b.is_empty() {
        return Err(AnalysisError::new("both groups need atoms"));
    }
    if frames.is_empty() {
        return Err(AnalysisError::new("there is no frame to measure"));
    }
    if bins == 0 || cutoff <= 0.0 {
        return Err(AnalysisError::new("the cut-off and the number of bins must be positive"));
    }
    let width = cutoff / bins as f64;
    let mut counts = vec![0.0f64; bins];
    let mut density_sum = 0.0f64;
    let same = a.atoms == b.atoms;
    for frame in frames {
        let volume = frame.volume();
        if volume <= 0.0 {
            return Err(AnalysisError::new("the box of a frame has no volume"));
        }
        let shortest = frame.lengths().iter().fold(f32::MAX, |m, l| m.min(*l));
        if frame.rectangular() && f64::from(shortest) < 2.0 * cutoff {
            return Err(AnalysisError::new(format!(
                "the cut-off {cutoff} nm is more than half the shortest box vector \
                 ({shortest} nm): beyond that an atom would be counted twice"
            )));
        }
        for i in &a.atoms {
            let Some(x) = frame.at(*i) else {
                return Err(AnalysisError::new(format!(
                    "atom {} is not in the frame, which holds {} atoms",
                    i + 1,
                    frame.x.len()
                )));
            };
            for j in &b.atoms {
                if same && i == j {
                    continue;
                }
                let Some(y) = frame.at(*j) else { continue };
                let r = frame.distance(x, y);
                if r >= cutoff {
                    continue;
                }
                let bin = ((r / width) as usize).min(bins - 1);
                counts[bin] += 1.0;
            }
        }
        density_sum += b.len() as f64 / volume;
    }
    let count = frames.len() as f64;
    let mean_density = density_sum / count;
    let points = counts
        .into_iter()
        .enumerate()
        .map(|(bin, number)| {
            let inner = bin as f64 * width;
            let outer = inner + width;
            let shell = 4.0 / 3.0 * core::f64::consts::PI * (outer.powi(3) - inner.powi(3));
            let expected = shell * mean_density * a.len() as f64 * count;
            let value = if expected > 0.0 { number / expected } else { 0.0 };
            [inner + width / 2.0, value]
        })
        .collect();
    Ok(Answer::new(
        "rdf",
        &format!("{} around {}", b.name, a.name),
        "distance",
        "nm",
        vec![Series::new(format!("g(r), {} around {}", b.name, a.name), "").with(points)],
        &[
            "g(r) is against an even spread at the same average density: 1 means as many \
             neighbours as chance would give, and the first peak is the first shell.",
            "The cut-off cannot exceed half the shortest box vector, and this refuses to \
             measure beyond it rather than counting an atom and its own image.",
            "Atoms of the same molecule are counted like any other pair here: a peak at a \
             bond length is that, not structure.",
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

    /// Atoms on a regular grid: an even spread, which must give g(r) near 1.
    fn grid(side: usize, length: f32) -> Vec<RVec> {
        let step = length / side as f32;
        let mut out = Vec::new();
        for i in 0..side {
            for j in 0..side {
                for k in 0..side {
                    out.push([
                        (i as f32 + 0.5) * step,
                        (j as f32 + 0.5) * step,
                        (k as f32 + 0.5) * step,
                    ]);
                }
            }
        }
        out
    }

    #[test]
    fn an_even_spread_gives_about_one_everywhere_beyond_the_first_shell() {
        let x = grid(8, 4.0);
        let group = Group::new("all", (0..x.len()).collect());
        let frame = Frame::new(0, 0.0, cell(4.0), x);
        let answer = rdf(&[frame], &group, &group, 1.6, 16).expect("a function");
        // A grid has structure at short range; past about 1 nm it averages out.
        let far: Vec<f64> =
            answer.series[0].points.iter().filter(|p| p[0] > 1.0).map(|p| p[1]).collect();
        let mean = far.iter().sum::<f64>() / far.len() as f64;
        assert!((mean - 1.0).abs() < 0.2, "{mean} from {far:?}");
    }

    #[test]
    fn a_pair_at_a_fixed_distance_puts_everything_in_one_bin() {
        let x: Vec<RVec> = vec![[1.0, 1.0, 1.0], [1.5, 1.0, 1.0]];
        let frame = Frame::new(0, 0.0, cell(4.0), x);
        let a = Group::new("first", vec![0]);
        let b = Group::new("second", vec![1]);
        let answer = rdf(&[frame], &a, &b, 1.0, 10).expect("a function");
        let filled: Vec<usize> = answer.series[0]
            .points
            .iter()
            .enumerate()
            .filter(|(_, p)| p[1] > 0.0)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(filled, [5], "0.5 nm in bins of 0.1 nm is the sixth bin");
    }

    #[test]
    fn a_distance_across_the_boundary_is_measured_through_it() {
        let x: Vec<RVec> = vec![[0.1, 1.0, 1.0], [3.9, 1.0, 1.0]];
        let frame = Frame::new(0, 0.0, cell(4.0), x);
        let a = Group::new("first", vec![0]);
        let b = Group::new("second", vec![1]);
        let answer = rdf(&[frame], &a, &b, 1.0, 10).expect("a function");
        let filled: Vec<usize> = answer.series[0]
            .points
            .iter()
            .enumerate()
            .filter(|(_, p)| p[1] > 0.0)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(filled, [1], "0.2 nm across the boundary is the second bin");
    }

    #[test]
    fn a_cutoff_beyond_half_the_box_is_refused_with_a_reason() {
        let frame = Frame::new(0, 0.0, cell(2.0), vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        let group = Group::new("both", vec![0, 1]);
        let error = rdf(&[frame], &group, &group, 1.5, 10).expect_err("too far");
        assert!(error.message.contains("half the shortest box vector"), "{}", error.message);
    }

    #[test]
    fn an_atom_is_not_its_own_neighbour() {
        let x: Vec<RVec> = vec![[1.0, 1.0, 1.0], [1.5, 1.0, 1.0]];
        let frame = Frame::new(0, 0.0, cell(4.0), x);
        let group = Group::new("both", vec![0, 1]);
        let answer = rdf(&[frame], &group, &group, 1.0, 10).expect("a function");
        assert_eq!(answer.series[0].points[0][1], 0.0, "no pair at zero distance");
    }
}
