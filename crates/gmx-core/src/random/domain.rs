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
// Ported from: src/gromacs/random/seed.h @ ee69e670

/// Fixed part of the random key (`gmx::RandomDomain`).
///
/// A Threefry key is two 64-bit words. The first is the user seed; the second is one of
/// these constants, so that different uses of random numbers in one simulation draw from
/// different streams without the user providing several seeds. The numeric values are
/// part of the stream definition and must never change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum RandomDomain {
    /// Generic: stream uniqueness is not important.
    Other = 0x0000_0000,
    /// Velocity assignment from a Maxwell distribution.
    MaxwellVelocities = 0x0000_1000,
    /// Test particle insertion.
    TestParticleInsertion = 0x0000_2000,
    /// Particle integrators.
    UpdateCoordinates = 0x0000_3000,
    /// Second integrator step for constraints.
    UpdateConstraints = 0x0000_4000,
    /// Stochastic temperature coupling.
    Thermostat = 0x0000_5000,
    /// Stochastic pressure coupling.
    Barostat = 0x0000_6000,
    /// Replica exchange Metropolis moves.
    ReplicaExchange = 0x0000_7000,
    /// Expanded ensemble lambda moves.
    ExpandedEnsemble = 0x0000_8000,
    /// AWH biasing reference value moves.
    AwhBiasing = 0x0000_9000,
}

impl RandomDomain {
    /// All domains, in upstream declaration order.
    pub const ALL: [Self; 10] = [
        Self::Other,
        Self::MaxwellVelocities,
        Self::TestParticleInsertion,
        Self::UpdateCoordinates,
        Self::UpdateConstraints,
        Self::Thermostat,
        Self::Barostat,
        Self::ReplicaExchange,
        Self::ExpandedEnsemble,
        Self::AwhBiasing,
    ];

    /// The second key word for this domain.
    #[must_use]
    pub const fn key(self) -> u64 {
        self as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_the_upstream_constants() {
        let expected: [u64; 10] =
            [0x0, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000, 0x9000];
        for (d, e) in RandomDomain::ALL.iter().zip(expected) {
            assert_eq!(d.key(), e);
        }
    }
}
