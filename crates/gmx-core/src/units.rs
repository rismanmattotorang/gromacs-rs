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
// To help us fund GROMACS development, we humbly ask that you cite
// the research papers on the package. Check out https://www.gromacs.org.
//
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/math/include/gromacs/math/units.h @ ee69e670

//! Physical constants and unit conversions in GROMACS units (nm, ps, u, kJ/mol, K, e, bar).
//!
//! Values are the 2018 CODATA set used upstream. Derived constants are written with the
//! same expression and operand order as `units.h`, so every constant is bit-identical to
//! the C++ `constexpr double` of the same name (tolerance class T0).

use std::f64::consts::PI;

/// One ångström in metres.
pub const ANGSTROM: f64 = 1e-10;
/// SI prefix kilo.
pub const KILO: f64 = 1e3;
/// SI prefix nano.
pub const NANO: f64 = 1e-9;
/// SI prefix pico.
pub const PICO: f64 = 1e-12;
/// Nanometres to ångströms.
pub const NM2A: f64 = NANO / ANGSTROM;
/// Calories to joules (exact definition).
pub const CAL2JOULE: f64 = 4.184;
/// Elementary charge in coulomb (exact).
pub const ELECTRON_CHARGE: f64 = 1.602176634e-19;
/// Atomic mass unit in kg.
pub const AMU: f64 = 1.66053906660e-27;
/// Boltzmann constant in J/K (exact).
pub const BOLTZMANN: f64 = 1.380649e-23;
/// Avogadro constant in 1/mol (exact).
pub const AVOGADRO: f64 = 6.02214076e23;
/// Universal gas constant in J/(mol K).
pub const UNIVERSAL_GAS_CONSTANT: f64 = BOLTZMANN * AVOGADRO;
/// Boltzmann constant in kJ/(mol K): `c_boltz`.
pub const BOLTZ: f64 = UNIVERSAL_GAS_CONSTANT / KILO;
/// Faraday constant in C/mol.
pub const FARADAY: f64 = ELECTRON_CHARGE * AVOGADRO;
/// Planck constant in J/Hz (exact).
pub const PLANCK1: f64 = 6.62607015e-34;
/// Planck constant in (kJ/mol) ps.
pub const PLANCK: f64 = PLANCK1 * AVOGADRO / (PICO * KILO);
/// Vacuum permittivity in F/m.
pub const EPSILON0_SI: f64 = 8.8541878128e-12;
/// Vacuum permittivity in GROMACS units.
pub const EPSILON0: f64 =
    (EPSILON0_SI * NANO * KILO) / (ELECTRON_CHARGE * ELECTRON_CHARGE * AVOGADRO);
/// Speed of light in nm/ps (exact).
pub const SPEED_OF_LIGHT: f64 = 2.99792458e05;
/// Rydberg constant in 1/nm.
pub const RYDBERG: f64 = 1.0973731568160e-02;
/// Coulomb conversion factor 1/(4 π ε0) in kJ nm/(mol e²).
pub const ONE_4PI_EPS0: f64 = 1.0 / (4.0 * PI * EPSILON0);
/// One bar in GROMACS pressure units.
pub const BAR_MDUNITS: f64 = 1e5 * NANO * PICO * PICO / AMU;
/// GROMACS pressure units to bar: `c_presfac`.
pub const PRESFAC: f64 = 1.0 / BAR_MDUNITS;
/// Debye to e nm.
pub const DEBYE2ENM: f64 = 1e-15 / (SPEED_OF_LIGHT * ELECTRON_CHARGE);
/// e nm to Debye.
pub const ENM2DEBYE: f64 = 1.0 / DEBYE2ENM;
/// Electric field conversion factor.
pub const FIELDFAC: f64 = FARADAY / KILO;
/// Hartree to kJ (per particle).
pub const HARTREE2KJ: f64 = (2.0 * RYDBERG * PLANCK * SPEED_OF_LIGHT) / AVOGADRO;
/// Bohr radius in nm.
pub const BOHR2NM: f64 = 0.0529177210903;
/// Hartree/Bohr to kJ/(mol nm).
pub const HARTREE_BOHR2MD: f64 = HARTREE2KJ * AVOGADRO / BOHR2NM;
/// Radians to degrees.
pub const RAD2DEG: f64 = 180.0 / PI;
/// Degrees to radians.
pub const DEG2RAD: f64 = PI / 180.0;

/// Unit names used in GROMACS output.
pub mod names {
    /// Length.
    pub const LENGTH: &str = "nm";
    /// Time.
    pub const TIME: &str = "ps";
    /// Mass.
    pub const MASS: &str = "u";
    /// Energy.
    pub const ENERGY: &str = "kJ/mol";
    /// Temperature.
    pub const TEMPERATURE: &str = "K";
    /// Charge.
    pub const CHARGE: &str = "e";
    /// Pressure.
    pub const PRESSURE: &str = "bar";
    /// Dipole.
    pub const DIPOLE: &str = "D";
    /// Velocity.
    pub const VELOCITY: &str = "nm/ps";
    /// Volume.
    pub const VOLUME: &str = "nm^3";
    /// Inverse time.
    pub const INV_TIME: &str = "1/ps";
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent check against the values printed in the GROMACS reference manual
    // ("Definitions and Units"), which are rounded; the oracle test checks the bits.
    #[test]
    fn constants_match_the_reference_manual() {
        assert!((BOLTZ - 0.008_314_462_618).abs() < 1e-12);
        assert!((ONE_4PI_EPS0 - 138.935_458).abs() < 1e-6);
        assert!((PRESFAC - 16.605_390_666).abs() < 1e-8);
        assert!((FARADAY - 96_485.332_12).abs() < 1e-4);
        assert!((PLANCK - 0.399_031_271).abs() < 1e-9);
        assert_eq!(NM2A, 10.0);
    }
}
