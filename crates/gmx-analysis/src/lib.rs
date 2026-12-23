// SPDX-License-Identifier: LGPL-2.1-or-later
//! Analyses over a trajectory (layer L2).
//!
//! Each analysis takes frames and gives [`Series`]: numbers with their units and the
//! name of what they are, ready for a chart and for a CSV. Nothing here reads a file —
//! the frames are given — so the same code serves the control plane, the command line
//! and a test.
//!
//! Every analysis carries **notes**: what the number is, and what it is not. A diffusion
//! coefficient from a fit over a short trajectory is a slope, and saying so beside it is
//! part of the result, not a footnote.
//!
//! * [`frame`] — what a frame is here.
//! * [`deviation`] — RMSD after a least-squares fit, and RMSF per atom.
//! * [`size`] — radius of gyration.
//! * [`diffusion`] — mean squared displacement, and the slope of it.
//! * [`density`] — a profile along an axis.
//! * [`structure`] — radial distribution function.
//! * [`order`] — order parameters of bond vectors against an axis.
//! * [`surface`] — solvent-accessible surface area.
//! * [`hydrogen`] — hydrogen bonds, counted by geometry.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod density;
pub mod deviation;
pub mod diffusion;
pub mod frame;
pub mod hydrogen;
pub mod order;
pub mod size;
pub mod structure;
pub mod surface;

pub use frame::{Frame, Group};

/// One line of a chart, or one column of a table.
#[derive(Debug, Clone, PartialEq)]
pub struct Series {
    /// What it is: `RMSD`, `g(r)`, `density of SOL`.
    pub name: String,
    /// The unit of its values: `nm`, `kg/m³`, or empty where there is none.
    pub unit: String,
    /// The values, as pairs of x and y.
    pub points: Vec<[f64; 2]>,
}

impl Series {
    /// A series of `name` in `unit`.
    #[must_use]
    pub fn new(name: impl Into<String>, unit: impl Into<String>) -> Self {
        Self { name: name.into(), unit: unit.into(), points: Vec::new() }
    }

    /// The series with these points.
    #[must_use]
    pub fn with(mut self, points: Vec<[f64; 2]>) -> Self {
        self.points = points;
        self
    }

    /// The mean of the values, when there is one.
    #[must_use]
    pub fn mean(&self) -> Option<f64> {
        if self.points.is_empty() {
            return None;
        }
        let sum: f64 = self.points.iter().map(|p| p[1]).sum();
        Some(sum / self.points.len() as f64)
    }
}

/// The whole answer of one analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    /// What was measured: `rmsd`, `rdf`.
    pub id: String,
    /// What it is called on a screen.
    pub title: String,
    /// What the x axis is: `time`, `distance`, `atom`.
    pub x_name: String,
    /// Its unit: `ps`, `nm`, or empty.
    pub x_unit: String,
    /// The lines.
    pub series: Vec<Series>,
    /// What the numbers are, and what they are not.
    pub notes: Vec<String>,
}

impl Answer {
    /// An answer of `id`.
    #[must_use]
    pub fn new(
        id: &str,
        title: &str,
        x_name: &str,
        x_unit: &str,
        series: Vec<Series>,
        notes: &[&str],
    ) -> Self {
        Self {
            id: id.to_owned(),
            title: title.to_owned(),
            x_name: x_name.to_owned(),
            x_unit: x_unit.to_owned(),
            series,
            notes: notes.iter().map(|n| (*n).to_owned()).collect(),
        }
    }

    /// The answer as comma-separated values: one row per x, one column per series.
    ///
    /// Series that do not share their x values are written one after the other, because
    /// putting them in one table would invent values that were never measured.
    #[must_use]
    pub fn csv(&self) -> String {
        let mut out = String::new();
        let shared = self.series.windows(2).all(|pair| {
            pair[0].points.len() == pair[1].points.len()
                && pair[0]
                    .points
                    .iter()
                    .zip(&pair[1].points)
                    .all(|(a, b)| (a[0] - b[0]).abs() < 1e-9)
        });
        if shared && !self.series.is_empty() {
            out.push_str(&self.x_label());
            for series in &self.series {
                out.push(',');
                out.push_str(&label(series));
            }
            out.push('\n');
            let Some(first) = self.series.first() else { return out };
            for (row, point) in first.points.iter().enumerate() {
                out.push_str(&format!("{}", point[0]));
                for series in &self.series {
                    let value = series.points.get(row).map_or(f64::NAN, |p| p[1]);
                    out.push_str(&format!(",{value}"));
                }
                out.push('\n');
            }
            return out;
        }
        for series in &self.series {
            out.push_str(&format!("{},{}\n", self.x_label(), label(series)));
            for point in &series.points {
                out.push_str(&format!("{},{}\n", point[0], point[1]));
            }
            out.push('\n');
        }
        out
    }

    fn x_label(&self) -> String {
        if self.x_unit.is_empty() {
            self.x_name.clone()
        } else {
            format!("{} ({})", self.x_name, self.x_unit)
        }
    }
}

fn label(series: &Series) -> String {
    if series.unit.is_empty() {
        series.name.clone()
    } else {
        format!("{} ({})", series.name, series.unit)
    }
}

/// What an analysis could not do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalysisError {
    /// What is wrong, in a sentence.
    pub message: String,
}

impl AnalysisError {
    /// An error with this message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }
}

impl core::fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.message)
    }
}

impl core::error::Error for AnalysisError {}

/// What an analysis gives.
pub type AnalysisResult<T> = Result<T, AnalysisError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_that_share_their_x_become_one_table() {
        let answer = Answer::new(
            "t",
            "Test",
            "time",
            "ps",
            vec![
                Series::new("a", "nm").with(vec![[0.0, 1.0], [1.0, 2.0]]),
                Series::new("b", "nm").with(vec![[0.0, 3.0], [1.0, 4.0]]),
            ],
            &[],
        );
        let csv = answer.csv();
        assert_eq!(csv.lines().next(), Some("time (ps),a (nm),b (nm)"));
        assert_eq!(csv.lines().nth(1), Some("0,1,3"));
    }

    #[test]
    fn series_that_do_not_share_their_x_are_written_one_after_the_other() {
        let answer = Answer::new(
            "t",
            "Test",
            "time",
            "ps",
            vec![
                Series::new("a", "").with(vec![[0.0, 1.0]]),
                Series::new("b", "").with(vec![[0.0, 1.0], [1.0, 2.0]]),
            ],
            &[],
        );
        let csv = answer.csv();
        assert_eq!(csv.matches("time (ps)").count(), 2);
    }

    #[test]
    fn the_mean_of_a_series_is_the_mean_of_its_values() {
        let series = Series::new("a", "nm").with(vec![[0.0, 1.0], [1.0, 3.0]]);
        assert_eq!(series.mean(), Some(2.0));
        assert_eq!(Series::new("b", "").mean(), None);
    }
}
