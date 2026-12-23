// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package.
//
// Copyright 1991- The GROMACS Authors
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
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/simd/include/gromacs/simd/simd_math.h @ ee69e670

//! Numbers for code that is written once for one element and for a vector of them.
//!
//! [`Vector`] applies the operators to each element and never fuses a product and a sum, so
//! that such code gives bit for bit the same with `f32` and with vectors of any width (T0),
//! except where a function of [`Vector`] says otherwise.

use std::ops::{Add, Div, Mul, Neg, Sub};

use pulp::Simd;

/// Longest vector of `f32` that there is a level for.
pub const MAX_WIDTH: usize = 16;

/// One number, or one for each element of a vector.
pub trait Real:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// This value for all elements.
    #[must_use]
    fn splat(self, value: f32) -> Self;
    /// Square root.
    #[must_use]
    fn sqrt(self) -> Self;
    /// `min` where the value is less, as `std::max`: a NaN stays.
    #[must_use]
    fn at_least(self, min: Self) -> Self;
}

#[allow(clippy::inline_always)]
impl Real for f32 {
    #[inline(always)]
    fn splat(self, value: f32) -> Self {
        value
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    #[inline(always)]
    fn at_least(self, min: Self) -> Self {
        if self < min { min } else { self }
    }
}

/// A vector with operators. The functions are inlined into a kernel, which a
/// [`crate::Level`] compiles for its instructions.
#[derive(Debug, Clone, Copy)]
pub struct Vector<S: Simd>(S, S::f32s);

macro_rules! operator {
    ($trait:ident, $name:ident, $function:ident) => {
        #[allow(clippy::inline_always)]
        impl<S: Simd> $trait for Vector<S> {
            type Output = Self;
            #[inline(always)]
            fn $name(self, other: Self) -> Self {
                Self(self.0, self.0.$function(self.1, other.1))
            }
        }
    };
}
operator!(Add, add, add_f32s);
operator!(Sub, sub, sub_f32s);
operator!(Mul, mul, mul_f32s);
operator!(Div, div, div_f32s);

#[allow(clippy::inline_always)]
impl<S: Simd> Neg for Vector<S> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(self.0, self.0.neg_f32s(self.1))
    }
}

#[allow(clippy::inline_always)]
impl<S: Simd> Real for Vector<S> {
    #[inline(always)]
    fn splat(self, value: f32) -> Self {
        Self::new(self.0, value)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(self.0, self.0.sqrt_f32s(self.1))
    }
    #[inline(always)]
    fn at_least(self, min: Self) -> Self {
        let s = self.0;
        Self(s, s.select_f32s(s.less_than_f32s(self.1, min.1), min.1, self.1))
    }
}

#[allow(clippy::inline_always)]
impl<S: Simd> Vector<S> {
    /// Number of elements.
    pub const WIDTH: usize = S::F32_LANES;

    /// The same value everywhere.
    #[inline(always)]
    pub fn new(s: S, value: f32) -> Self {
        Self(s, s.splat_f32s(value))
    }

    /// The first [`Self::WIDTH`] values.
    #[inline(always)]
    pub fn load(s: S, values: &[f32; MAX_WIDTH]) -> Self {
        Self(s, s.partial_load_f32s(&values[..Self::WIDTH.min(MAX_WIDTH)]))
    }

    /// Element by element.
    #[inline(always)]
    pub fn from_fn(s: S, mut value: impl FnMut(usize) -> f32) -> Self {
        let mut values = [0.0; MAX_WIDTH];
        for (i, v) in values.iter_mut().enumerate().take(Self::WIDTH) {
            *v = value(i);
        }
        Self::load(s, &values)
    }

    /// The elements, and zeros after them.
    #[inline(always)]
    pub fn to_array(self) -> [f32; MAX_WIDTH] {
        let mut values = [0.0; MAX_WIDTH];
        self.0.partial_store_f32s(&mut values[..Self::WIDTH.min(MAX_WIDTH)], self.1);
        values
    }

    /// Whether all elements are less than the other ones. False with a NaN.
    #[inline(always)]
    pub fn all_less_than(self, other: Self) -> bool {
        let s = self.0;
        s.first_true_m32s(s.not_m32s(s.less_than_f32s(self.1, other.1))) >= Self::WIDTH
    }

    /// The exponential function (`exp`), T1: within one unit in the last place of the exact
    /// value for arguments from -87 to 88. Arguments below are taken as -87, where the result
    /// is about 1e-38; no argument may be larger. All levels give the same bits.
    #[inline(always)]
    #[allow(clippy::excessive_precision)]
    pub fn exp(self) -> Self {
        let c = |v: f32| self.splat(v);
        let x = self.at_least(c(-87.0));
        // Adding this number rounds to an integer, which is in the lowest bits then.
        let round = c(12_582_912.0);
        let y = x * c(std::f32::consts::LOG2_E) + round;
        let whole = y - round;
        let s = self.0;
        let bits = s.add_u32s(s.transmute_u32s_f32s(y.1), s.splat_u32s(127));
        let power = s.transmute_f32s_u32s(s.wrapping_dyn_shl_u32s(bits, s.splat_u32s(23)));
        let x = x + c(-0.693_145_751_953_125) * whole;
        let x = x + c(-1.428_606_765_330_187_045e-6) * whole;
        // The series, whose rest is below 5e-9. The shorter polynomial of upstream is made for
        // fused operations.
        let p = c(1.0 / 5040.0) * x + c(1.0 / 720.0);
        let p = p * x + c(1.0 / 120.0);
        let p = p * x + c(1.0 / 24.0);
        let p = p * x + c(1.0 / 6.0);
        let p = p * x + c(0.5);
        let p = x * x * p + x;
        let power = Self(s, power);
        p * power + power
    }
}
