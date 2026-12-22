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
// Ported from: src/gromacs/random/gammadistribution.h @ ee69e670
// Ported from: src/gromacs/random/exponentialdistribution.h @ ee69e670
//
// The workaround implementation for the broken std::gamma_distribution in the
// gcc-4.6 headers has been modified from the LLVM libcxx headers, distributed
// under the MIT license:
//
// Copyright (c) The LLVM compiler infrastructure
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

use super::{NormalDistribution, RandomEngine, UniformRealDistribution, generate_canonical};
use crate::error::{GmxError, GmxResult};

/// Exponential distribution with density `λ exp(-λ x)` (`gmx::ExponentialDistribution<real>`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExponentialDistribution {
    lambda: f32,
}

impl ExponentialDistribution {
    /// Create the distribution. The parameter is not validated, as upstream.
    #[must_use]
    pub fn new(lambda: f32) -> Self {
        Self { lambda }
    }

    /// Draw one sample.
    ///
    /// # Errors
    /// Propagates engine exhaustion.
    pub fn sample<G: RandomEngine + ?Sized>(&mut self, rng: &mut G) -> GmxResult<f32> {
        let r = generate_canonical::<f32, G>(rng, f32::MANTISSA_DIGITS)?;
        Ok(-(1.0 - r).ln() / self.lambda)
    }
}

/// Gamma distribution with shape `alpha` and scale `theta` (`gmx::GammaDistribution<real>`),
/// by the rejection method of Marsaglia and Tsang (2000).
///
/// A sample takes an unlimited number of engine values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GammaDistribution {
    alpha: f32,
    theta: f32,
}

impl GammaDistribution {
    /// Create the distribution.
    ///
    /// # Errors
    /// [`GmxError::InvalidInput`] unless both parameters are positive. Upstream lets
    /// not-a-number pass and then draws until the engine is exhausted.
    pub fn new(alpha: f32, theta: f32) -> GmxResult<Self> {
        if alpha > 0.0 && theta > 0.0 {
            Ok(Self { alpha, theta })
        } else {
            Err(GmxError::InvalidInput(
                "Both parameters in the gamma distribution must be >0.".to_owned(),
            ))
        }
    }

    /// Draw one sample.
    ///
    /// # Errors
    /// Propagates engine exhaustion.
    pub fn sample<G: RandomEngine + ?Sized>(&mut self, rng: &mut G) -> GmxResult<f32> {
        // The lower bound keeps the logarithm finite.
        let mut uniform = UniformRealDistribution::<f32>::new(f32::MIN_POSITIVE, 1.0)?;
        if self.alpha == 1.0 {
            return Ok(ExponentialDistribution::new(1.0).sample(rng)? * self.theta);
        }
        if self.alpha < 1.0 {
            let x = Self { alpha: self.alpha + 1.0, theta: self.theta }.sample(rng)?;
            return Ok(x * uniform.sample(rng)?.powf(1.0 / self.alpha));
        }
        let mut normal = NormalDistribution::<f32>::new(0.0, 1.0);
        loop {
            let d = self.alpha - 1.0 / 3.0;
            let c = 1.0 / 3.0 * (1.0 / d.sqrt());
            let (x, v) = loop {
                let x = normal.sample(rng)?;
                let v = 1.0 + c * x;
                if v > 0.0 {
                    break (x, v);
                }
            };
            let v = v * v * v;
            let u = uniform.sample(rng)?;
            let y = x * x;
            // The cheap test accepts most samples; the exact one needs two logarithms.
            if u < 1.0 - 0.0331 * y * y || u.ln() < 0.5 * y + d * (1.0 - v + v.ln()) {
                return Ok(d * v * self.theta);
            }
        }
    }
}
