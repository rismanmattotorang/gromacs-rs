//
// This file is part of the GROMACS molecular simulation package.
//
// Copyright 2015- The GROMACS Authors
// and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
// Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
//
// GROMACS is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public License
// as published by the Free Software Foundation; either version 2.1
// of the License, or (at your option) any later version.
//
// GROMACS is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with GROMACS; if not, see
// https://www.gnu.org/licenses, or write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
//
// If you want to redistribute modifications to GROMACS, please
// consider that scientific software is very special. Version
// control is crucial - bugs must be traceable. We will be happy to
// consider code for inclusion in the official distribution, but
// derived work must not be called official GROMACS. Details are found
// in the README & COPYING files - if they are missing, get the
// official version at https://www.gromacs.org.
//
// To help us fund GROMACS development, we humbly ask that you cite
// the research papers on the package. Check out https://www.gromacs.org.
//
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/random/tabulatednormaldistribution.h @ ee69e670

use std::sync::OnceLock;

use super::RandomEngine;
use crate::erfinv::erfinv;
use crate::error::GmxResult;

const BITS: u32 = 14;
const SIZE: usize = 1 << BITS;

/// Normal distribution from a table of 2¹⁴ values (`gmx::TabulatedNormalDistribution<real>`),
/// limited to about four standard deviations.
///
/// Every engine value gives four samples; [`Self::reset`] discards the bits left over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TabulatedNormalDistribution {
    mean: f32,
    stddev: f32,
    bits: u64,
    bits_left: u32,
}

impl TabulatedNormalDistribution {
    /// Create the distribution. Parameters are not validated, as upstream.
    #[must_use]
    pub fn new(mean: f32, stddev: f32) -> Self {
        Self { mean, stddev, bits: 0, bits_left: 0 }
    }

    /// Discard the saved random bits.
    pub fn reset(&mut self) {
        self.bits_left = 0;
    }

    /// The table: ascending, and with variance 1.
    #[must_use]
    pub fn table() -> &'static [f32] {
        static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
        TABLE.get_or_init(make_table)
    }

    /// Draw one sample.
    ///
    /// # Errors
    /// Propagates engine exhaustion.
    #[inline]
    pub fn sample<G: RandomEngine + ?Sized>(&mut self, rng: &mut G) -> GmxResult<f32> {
        if self.bits_left < BITS {
            self.bits = rng.next_u64()?;
            self.bits_left = u64::BITS;
        }
        let value = Self::table()[self.bits as usize & (SIZE - 1)];
        self.bits >>= BITS;
        self.bits_left -= BITS;
        Ok(self.mean + value * self.stddev)
    }
}

fn make_table() -> Vec<f32> {
    let half = SIZE / 2;
    let mut table = vec![0.0_f32; SIZE];
    for i in 0..half - 1 {
        let r = (i as f64 + 0.5) * (1.0 / half as f64);
        let x = std::f64::consts::SQRT_2 * erfinv(r);
        table[half - 1 - i] = -x as f32;
        table[half + i] = x as f32;
    }
    // The two extremal values make up the variance that is missing from 1.
    let sum: f64 = table[1..half].iter().fold(0.0, |s, &v| s + f64::from(v) * f64::from(v));
    let missing = 1.0 - 2.0 * sum / SIZE as f64;
    let extremal = (0.5 * missing * SIZE as f64).sqrt();
    table[0] = -extremal as f32;
    table[SIZE - 1] = extremal as f32;
    table
}
