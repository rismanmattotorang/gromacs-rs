// SPDX-License-Identifier: LGPL-2.1-or-later
//! What a frame is here, and what a group of atoms is.

use gmx_core::{Matrix3, RVec};

/// One frame of a trajectory.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// The step it was written at.
    pub step: i64,
    /// Its time (ps).
    pub time: f64,
    /// The box (nm), one vector per row.
    pub cell: Matrix3,
    /// The positions (nm).
    pub x: Vec<RVec>,
}

impl Frame {
    /// A frame at `time` with these positions and box.
    #[must_use]
    pub fn new(step: i64, time: f64, cell: Matrix3, x: Vec<RVec>) -> Self {
        Self { step, time, cell, x }
    }

    /// The position of atom `i`, when the frame has one.
    #[must_use]
    pub fn at(&self, i: usize) -> Option<RVec> {
        self.x.get(i).copied()
    }

    /// Whether the box is rectangular, which is what the distance searches here need to
    /// wrap exactly.
    #[must_use]
    pub fn rectangular(&self) -> bool {
        let c = self.cell;
        c[0][1].abs()
            + c[0][2].abs()
            + c[1][0].abs()
            + c[1][2].abs()
            + c[2][0].abs()
            + c[2][1].abs()
            < 1e-6
    }

    /// The box lengths along x, y and z (nm).
    #[must_use]
    pub fn lengths(&self) -> [f32; 3] {
        [self.cell[0][0], self.cell[1][1], self.cell[2][2]]
    }

    /// The volume of the box (nm³), for a rectangular box.
    #[must_use]
    pub fn volume(&self) -> f64 {
        let [a, b, c] = self.lengths();
        f64::from(a) * f64::from(b) * f64::from(c)
    }

    /// The shortest vector from `b` to `a`, over the periodic images of a rectangular
    /// box. A box that is not rectangular is treated as no box at all, and the caller is
    /// told that in a note.
    #[must_use]
    pub fn shortest(&self, a: RVec, b: RVec) -> [f64; 3] {
        let lengths = self.lengths();
        let rectangular = self.rectangular();
        let mut out = [0.0f64; 3];
        for d in 0..3 {
            let mut dx = f64::from(a[d]) - f64::from(b[d]);
            let length = f64::from(lengths[d]);
            if rectangular && length > 0.0 {
                dx -= (dx / length).round() * length;
            }
            out[d] = dx;
        }
        out
    }

    /// The distance between two atoms over the shortest image (nm).
    #[must_use]
    pub fn distance(&self, a: RVec, b: RVec) -> f64 {
        let d = self.shortest(a, b);
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    }
}

/// A group of atoms, as an analysis takes it: the indices, and a weight for each.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    /// What it is called, for the name of a series.
    pub name: String,
    /// The atoms, counted from 0, in the order of the system.
    pub atoms: Vec<usize>,
    /// A weight per atom — a mass, usually. Empty means every atom counts the same.
    pub weights: Vec<f32>,
}

impl Group {
    /// A group of these atoms, each counting the same.
    #[must_use]
    pub fn new(name: &str, atoms: Vec<usize>) -> Self {
        Self { name: name.to_owned(), atoms, weights: Vec::new() }
    }

    /// The same group, weighted.
    #[must_use]
    pub fn weighted(mut self, weights: Vec<f32>) -> Self {
        self.weights = weights;
        self
    }

    /// How many atoms are in it.
    #[must_use]
    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    /// Whether it is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// The weight of the atom at place `i` of the group; 1 where there are no weights.
    #[must_use]
    pub fn weight(&self, i: usize) -> f32 {
        if self.weights.is_empty() { 1.0 } else { self.weights.get(i).copied().unwrap_or(0.0) }
    }

    /// The sum of the weights.
    #[must_use]
    pub fn total_weight(&self) -> f64 {
        (0..self.len()).map(|i| f64::from(self.weight(i))).sum()
    }

    /// The positions of the group's atoms in `frame`, in the group's order.
    #[must_use]
    pub fn positions(&self, frame: &Frame) -> Vec<RVec> {
        self.atoms.iter().filter_map(|i| frame.at(*i)).collect()
    }

    /// The weighted centre of the group in `frame`.
    ///
    /// The centre is taken as the positions stand: a molecule broken over the boundary
    /// gives a centre that is not where the molecule is. Making molecules whole is the
    /// caller's job, and the analyses that need it say so.
    #[must_use]
    pub fn centre(&self, frame: &Frame) -> [f64; 3] {
        let mut sum = [0.0f64; 3];
        let mut total = 0.0f64;
        for (place, atom) in self.atoms.iter().enumerate() {
            let Some(x) = frame.at(*atom) else { continue };
            let weight = f64::from(self.weight(place));
            for d in 0..3 {
                sum[d] += weight * f64::from(x[d]);
            }
            total += weight;
        }
        if total > 0.0 {
            for value in &mut sum {
                *value /= total;
            }
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_of(length: f32) -> Matrix3 {
        [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]
    }

    #[test]
    fn a_distance_takes_the_shortest_image() {
        let frame = Frame::new(0, 0.0, box_of(3.0), vec![[0.1, 0.0, 0.0], [2.9, 0.0, 0.0]]);
        assert!((frame.distance([0.1, 0.0, 0.0], [2.9, 0.0, 0.0]) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn a_box_that_is_not_rectangular_is_known_to_be_so() {
        let mut frame = Frame::new(0, 0.0, box_of(3.0), vec![]);
        assert!(frame.rectangular());
        frame.cell[2][0] = 1.5;
        assert!(!frame.rectangular());
        // Without a rectangular box the distance is the plain one.
        assert!((frame.distance([0.1, 0.0, 0.0], [2.9, 0.0, 0.0]) - 2.8).abs() < 1e-6);
    }

    #[test]
    fn a_weighted_centre_leans_towards_the_heavy_atom() {
        let frame = Frame::new(0, 0.0, box_of(10.0), vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        let group = Group::new("two", vec![0, 1]).weighted(vec![1.0, 3.0]);
        let centre = group.centre(&frame);
        assert!((centre[0] - 0.75).abs() < 1e-9);
    }

    #[test]
    fn a_group_without_weights_counts_every_atom_once() {
        let frame = Frame::new(0, 0.0, box_of(10.0), vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        let group = Group::new("two", vec![0, 1]);
        assert!((group.centre(&frame)[0] - 0.5).abs() < 1e-9);
        assert_eq!(group.total_weight(), 2.0);
    }
}
