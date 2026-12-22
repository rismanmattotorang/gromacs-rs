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
// Ported from: src/gromacs/mdtypes/interaction_const.h @ ee69e670

//! Parameters of soft-core interactions, shared by the listed and the non-bonded kernels.

/// Form of the soft-core interaction (`SoftcoreType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftcoreType {
    /// Beutler et al. 1994.
    Beutler,
    /// Gapsys et al. 2012.
    Gapsys,
}

/// Soft-core parameters (`interaction_const_t::SoftCoreParameters`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftCoreParameters {
    /// Soft-core strength for Van der Waals.
    pub alpha_vdw: f32,
    /// Soft-core strength for Coulomb.
    pub alpha_coulomb: f32,
    /// Power of λ in the soft-core term (1 or 2).
    pub lambda_power: i32,
    /// σ⁶ of pairs with C6 or C12 zero.
    pub sigma6_with_invalid_sigma: f32,
    /// Lower bound of σ⁶.
    pub sigma6_minimum: f32,
    /// Which soft-core function.
    pub softcore_type: SoftcoreType,
    /// Gapsys: scaling of the linearisation point, Van der Waals.
    pub gapsys_scale_linpoint_vdw: f32,
    /// Gapsys: scaling of the linearisation point, Coulomb.
    pub gapsys_scale_linpoint_coul: f32,
    /// Gapsys: σ⁶ of pairs with C6 or C12 zero.
    pub gapsys_sigma6_vdw: f32,
}
