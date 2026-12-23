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
// Ported from: src/gromacs/pbcutil/pbc.cpp @ ee69e670
// Ported from: src/gromacs/pbcutil/include/gromacs/pbcutil/pbc.h @ ee69e670
// Ported from: src/gromacs/pbcutil/include/gromacs/pbcutil/ishift.h @ ee69e670

//! Periodic boundary conditions.
//!
//! Box convention (GROMACS): row `i` of the box matrix is box vector `i`; the first
//! vector lies along x, the second in the xy plane, so only the lower triangle may be
//! non-zero.
//!
//! All arithmetic is single precision in the operand order of `pbc.cpp`. Against an
//! oracle built without floating-point contraction (ADR 0004) every function here is
//! tolerance class **T0** (bitwise), except [`box_from_lengths_and_angles`], which calls
//! `sinf`/`cosf` and is T0 only on a host whose libm equals the oracle's.
//!
//! # Deviations from upstream, all for inputs on which upstream does not terminate normally
//!
//! * Upstream prints warnings to `stderr` and calls `gmx_fatal`; here problems are
//!   returned ([`Pbc::box_problem`], [`GmxError`]).
//! * [`Pbc::dx`], [`Pbc::dx_f64`] and [`put_atoms_in_triclinic_unitcell`] reduce with
//!   `while` loops, as upstream. The upstream loop never ends for a periodic dimension
//!   with a non-positive box diagonal, and whenever adding the box vector no longer
//!   changes the coordinate (infinite values, or finite ones beyond about 2^25 box
//!   lengths in `f32`, 2^54 in `f64`). Here the loop stops and the component keeps its
//!   last value. Just below that limit the loops take O(distance / box length) steps,
//!   as upstream: these routines are not meant for coordinates far from the box.
//! * [`Pbc::dx`] and [`Pbc::dx_f64`] have no one-dimensional case; upstream calls
//!   `gmx_fatal` for a structure from [`Pbc::new_dd`] with one periodic dimension. Here
//!   the plain difference is returned; use [`Pbc::dx_aiuc`] for such structures.
//! * `do_pbc_mtop` and `do_pbc_first_mtop` need the molecule graph and are in
//!   `gmx_topology::whole`.
//!
//! One upstream quirk is preserved deliberately: in the screw case of `pbc_dx` and
//! `pbc_dx_d` the lower-bound loop on x adds the *y* box length (`fbox_diag[YY]`).

// Index loops mirror the upstream loops over dimensions; negated comparisons keep the
// upstream behaviour for NaN.
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

use crate::error::{GmxError, GmxResult};
use crate::math::{DIM, DVec, IVec, Matrix3, RVec, XX, YY, ZZ, add, is_triclinic, norm2, sub};

/// Type of periodic boundary conditions (`PbcType`); discriminants are the upstream values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum PbcType {
    /// Periodic in all three dimensions.
    Xyz = 0,
    /// Not periodic.
    No = 1,
    /// Periodic in x and y only.
    XY = 2,
    /// Screw axis along x.
    Screw = 3,
    /// Not set; resolved with [`guess_pbc_type`].
    Unset = 4,
}

impl PbcType {
    /// Name used in mdp files and output (`c_pbcTypeNames`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Xyz => "xyz",
            Self::No => "no",
            Self::XY => "xy",
            Self::Screw => "screw",
            Self::Unset => "unset",
        }
    }
}

/// How distance vectors are computed for a box (the `epbcdx*` enumeration).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum PbcDx {
    /// Rectangular box, three periodic dimensions.
    Rectangular = 1,
    /// Triclinic box, three periodic dimensions.
    Triclinic = 2,
    /// Rectangular, two periodic dimensions.
    Rect2D = 3,
    /// Triclinic, two periodic dimensions.
    Tric2D = 4,
    /// Rectangular, one periodic dimension.
    Rect1D = 5,
    /// Triclinic, one periodic dimension.
    Tric1D = 6,
    /// Screw, rectangular box.
    ScrewRect = 7,
    /// Screw, triclinic box (not implemented upstream; never selected).
    ScrewTric = 8,
    /// No periodicity.
    NoPbc = 9,
    /// The box cannot be handled; distances are plain differences.
    Unsupported = 10,
}

/// Maximum number of triclinic correction vectors (`MAX_NTRICVEC`).
pub const MAX_NTRICVEC: usize = 12;
/// Largest box shift along z used in shift indices (`c_dBoxZ`).
pub const D_BOX_Z: i32 = 1;
/// Largest box shift along y (`c_dBoxY`).
pub const D_BOX_Y: i32 = 1;
/// Largest box shift along x (`c_dBoxX`).
pub const D_BOX_X: i32 = 2;
const N_BOX_Z: i32 = 2 * D_BOX_Z + 1;
const N_BOX_Y: i32 = 2 * D_BOX_Y + 1;
const N_BOX_X: i32 = 2 * D_BOX_X + 1;
/// Number of shift vectors (`c_numShiftVectors`), 45.
pub const NUM_SHIFT_VECTORS: usize = (N_BOX_Z * N_BOX_Y * N_BOX_X) as usize;
/// Index of the zero shift (`c_centralShiftIndex`), 22.
pub const CENTRAL_SHIFT_INDEX: usize = NUM_SHIFT_VECTORS / 2;
/// Number of triclinic images (`NTRICIMG`).
pub const NTRICIMG: usize = 14;
/// Number of vertices of the compact unit cell (`NCUCVERT`).
pub const NCUCVERT: usize = 24;
/// Number of edges of the compact unit cell (`NCUCEDGE`).
pub const NCUCEDGE: usize = 36;

/// Margin for correction when the box is too skewed (`sc_skewnessMargin`).
const SKEWNESS_MARGIN: f32 = 1.001;
/// `sc_boxSkewnessMarginForWarning`: upstream adds a `double` literal to the `real`
/// margin and converts the sum back to `real`.
const SKEWNESS_MARGIN_FOR_WARNING: f32 = (SKEWNESS_MARGIN as f64 + 0.004) as f32;

/// Shift index of a triple of box shifts (`xyzToShiftIndex`).
#[inline]
#[must_use]
pub const fn xyz_to_shift_index(x: i32, y: i32, z: i32) -> i32 {
    N_BOX_X * (N_BOX_Y * (z + D_BOX_Z) + y + D_BOX_Y) + x + D_BOX_X
}

/// Shift index of an integer shift vector (`ivecToShiftIndex`).
#[inline]
#[must_use]
pub const fn ivec_to_shift_index(iv: IVec) -> i32 {
    xyz_to_shift_index(iv[XX], iv[YY], iv[ZZ])
}

/// Box shifts of a shift index (`shiftIndexToXYZ`).
#[inline]
#[must_use]
pub const fn shift_index_to_xyz(shift_index: i32) -> IVec {
    let div_z = shift_index / (N_BOX_Y * N_BOX_X);
    let rem = shift_index - div_z * (N_BOX_Y * N_BOX_X);
    let div_y = rem / N_BOX_X;
    let rem = rem - div_y * N_BOX_X;
    [rem - D_BOX_X, div_y - D_BOX_Y, div_z - D_BOX_Z]
}

/// x shift of a shift index (`shiftIndexToXDim`).
#[inline]
#[must_use]
pub const fn shift_index_to_x_dim(shift_index: i32) -> i32 {
    (shift_index % N_BOX_X) - D_BOX_X
}

/// Number of periodic dimensions of a PBC type (`numPbcDimensions`).
///
/// # Errors
/// [`GmxError::Internal`] for [`PbcType::Unset`] (upstream asserts).
pub fn num_pbc_dimensions(pbc_type: PbcType) -> GmxResult<i32> {
    match pbc_type {
        PbcType::Xyz | PbcType::Screw => Ok(3),
        PbcType::XY => Ok(2),
        PbcType::No => Ok(0),
        PbcType::Unset => Err(GmxError::Internal(
            "Number of PBC dimensions was requested before the PBC type set.".to_owned(),
        )),
    }
}

/// Guess the PBC type from the box diagonal (`guessPbcType`).
///
/// A diagonal that fits no type yields [`PbcType::No`]; upstream additionally prints a
/// warning once per process.
#[must_use]
pub fn guess_pbc_type(b: &Matrix3) -> PbcType {
    if b[XX][XX] > 0.0 && b[YY][YY] > 0.0 && b[ZZ][ZZ] > 0.0 {
        PbcType::Xyz
    } else if b[XX][XX] > 0.0 && b[YY][YY] > 0.0 && b[ZZ][ZZ] == 0.0 {
        PbcType::XY
    } else {
        PbcType::No
    }
}

/// Check that a box is supported; returns the problem, if any (`check_box`).
#[must_use]
pub fn check_box(pbc_type: PbcType, b: &Matrix3) -> Option<&'static str> {
    let pbc_type = if pbc_type == PbcType::Unset { guess_pbc_type(b) } else { pbc_type };
    if pbc_type == PbcType::No {
        return None;
    }
    let w = SKEWNESS_MARGIN_FOR_WARNING;
    if pbc_type == PbcType::Xyz && b[XX][XX] == 0.0 && b[YY][YY] == 0.0 && b[ZZ][ZZ] == 0.0 {
        Some("Empty diagonal for a 3-dimensional periodic box")
    } else if pbc_type == PbcType::XY && b[XX][XX] == 0.0 && b[YY][YY] == 0.0 {
        Some("Empty diagonal for a 2-dimensional periodic box")
    } else if b[XX][YY] != 0.0 || b[XX][ZZ] != 0.0 || b[YY][ZZ] != 0.0 {
        Some(
            "Only triclinic boxes with the first vector parallel to the x-axis and the second \
             vector in the xy-plane are supported.",
        )
    } else if pbc_type == PbcType::Screw && (b[YY][XX] != 0.0 || b[ZZ][XX] != 0.0) {
        Some("The unit cell can not have off-diagonal x-components with screw pbc")
    } else if b[YY][XX].abs() > w * 0.5 * b[XX][XX]
        || (pbc_type != PbcType::XY
            && (b[ZZ][XX].abs() > w * 0.5 * b[XX][XX] || b[ZZ][YY].abs() > w * 0.5 * b[YY][YY]))
    {
        Some("Triclinic box is too skewed.")
    } else {
        None
    }
}

/// Build a box from vector lengths and angles in degrees (`matrix_convert`).
///
/// `angles_deg` are (α, β, γ): the angles between vectors (b, c), (a, c) and (a, b).
/// Elements upstream leaves untouched are zero in the result.
#[must_use]
pub fn box_from_lengths_and_angles(lengths: RVec, angles_deg: RVec) -> Matrix3 {
    let d2r = crate::units::DEG2RAD as f32;
    let angle = [d2r * angles_deg[XX], d2r * angles_deg[YY], d2r * angles_deg[ZZ]];
    let mut b = [[0.0_f32; 3]; 3];
    b[XX][XX] = lengths[XX];
    b[YY][XX] = lengths[YY] * angle[ZZ].cos();
    b[YY][YY] = lengths[YY] * angle[ZZ].sin();
    b[ZZ][XX] = lengths[ZZ] * angle[YY].cos();
    b[ZZ][YY] =
        lengths[ZZ] * (angle[XX].cos() - angle[YY].cos() * angle[ZZ].cos()) / angle[ZZ].sin();
    b[ZZ][ZZ] = (lengths[ZZ] * lengths[ZZ] - b[ZZ][XX] * b[ZZ][XX] - b[ZZ][YY] * b[ZZ][YY]).sqrt();
    b
}

/// Square of the largest cut-off for which the minimum image is unique (`max_cutoff2`).
#[must_use]
pub fn max_cutoff2(pbc_type: PbcType, b: &Matrix3) -> f32 {
    let one_fourth = 0.25_f32;
    // Physical limitation of the cut-off by half the length of the shortest box vector.
    let mut min_hv2 = one_fourth * cmin(norm2(b[XX]), norm2(b[YY]));
    if pbc_type != PbcType::XY {
        min_hv2 = cmin(min_hv2, one_fourth * norm2(b[ZZ]));
    }
    // Limitation to the smallest diagonal element due to optimizations: checking only
    // linear combinations of single box vectors (2 in x) in the grid search and pbc_dx
    // is a lot faster than checking all possible combinations.
    let min_ss = if pbc_type == PbcType::XY {
        cmin(b[XX][XX], b[YY][YY])
    } else {
        cmin(b[XX][XX], cmin(b[YY][YY] - b[ZZ][YY].abs(), b[ZZ][ZZ]))
    };
    cmin(min_hv2, min_ss * min_ss)
}

/// `std::min` for floats: returns `b` only if `b < a`.
///
/// `f32::min` differs from `std::min` for NaN and signed zeros, so the ported code uses
/// this where the distinction could reach the result.
#[inline]
fn cmin(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// `std::max` for floats: returns `b` only if `a < b`.
#[inline]
fn cmax(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

fn correct_box_elem(b: &mut Matrix3, v: usize, d: usize) -> GmxResult<i32> {
    const MAX_SHIFT: i32 = 10;
    let too_many = || {
        GmxError::SimulationInstability(format!(
            "Box was shifted at least {MAX_SHIFT} times. Please see log-file."
        ))
    };
    let mut shift = 0;
    while b[v][d] > SKEWNESS_MARGIN * 0.5 * b[d][d] {
        for k in 0..DIM {
            b[v][k] -= b[d][k];
        }
        shift -= 1;
        if shift <= -MAX_SHIFT {
            return Err(too_many());
        }
    }
    while b[v][d] < -SKEWNESS_MARGIN * 0.5 * b[d][d] {
        for k in 0..DIM {
            b[v][k] += b[d][k];
        }
        shift += 1;
        if shift >= MAX_SHIFT {
            return Err(too_many());
        }
    }
    Ok(shift)
}

/// Bring a box that became too skewed back within the supported range (`correct_box`).
///
/// Returns true if the box was changed.
///
/// # Errors
/// [`GmxError::SimulationInstability`] if an element needs ten or more shifts
/// (`gmx_fatal` upstream). The box is left partially corrected in that case.
pub fn correct_box(b: &mut Matrix3) -> GmxResult<bool> {
    let zy = correct_box_elem(b, ZZ, YY)?;
    let zx = correct_box_elem(b, ZZ, XX)?;
    let yx = correct_box_elem(b, YY, XX)?;
    Ok(zy != 0 || zx != 0 || yx != 0)
}

/// Precomputed data for minimum-image distance vectors (`t_pbc`). The fields can only be read,
/// because distances rely on them fitting together.
#[derive(Debug, Clone, PartialEq)]
pub struct Pbc {
    /// The PBC type the structure was set up for.
    pub(crate) pbc_type: PbcType,
    /// Number of periodic dimensions of `pbc_type` (`ndim_ePBC`).
    pub(crate) ndim_epbc: i32,
    /// The algorithm selected for distance vectors (`pbcTypeDX`).
    pub(crate) dx_kind: PbcDx,
    /// With two periodic dimensions the non-periodic one, with one the periodic one;
    /// -1 otherwise.
    pub(crate) dim: i32,
    /// The box.
    pub(crate) box_: Matrix3,
    /// Box diagonal.
    pub(crate) fbox_diag: RVec,
    /// Half the box diagonal.
    pub(crate) hbox_diag: RVec,
    /// Minus half the box diagonal.
    pub(crate) mhbox_diag: RVec,
    /// Square of the largest distance for which the first reduction is sufficient.
    pub(crate) max_cutoff2: f32,
    /// Number of triclinic correction vectors in use.
    pub(crate) ntric_vec: usize,
    /// Box shifts of the correction vectors.
    pub(crate) tric_shift: [IVec; MAX_NTRICVEC],
    /// The correction vectors.
    pub(crate) tric_vec: [RVec; MAX_NTRICVEC],
    /// Problem reported by [`check_box`], if any; `dx_kind` is then
    /// [`PbcDx::Unsupported`] (upstream prints it as a warning).
    pub(crate) box_problem: Option<&'static str>,
    /// True if more than [`MAX_NTRICVEC`] correction vectors were found and the excess
    /// was ignored (upstream prints a warning).
    pub(crate) tric_vec_overflow: bool,
}

macro_rules! getters {
    ($($(#[$doc:meta])* $name:ident: $type:ty;)*) => {
        impl Pbc {
            $($(#[$doc])* #[must_use] pub const fn $name(&self) -> $type { self.$name })*
        }
    };
}

getters! {
    /// The PBC type the structure was set up for.
    pbc_type: PbcType;
    /// Number of periodic dimensions of `pbc_type` (`ndim_ePBC`).
    ndim_epbc: i32;
    /// The algorithm selected for distance vectors (`pbcTypeDX`).
    dx_kind: PbcDx;
    /// With two periodic dimensions the non-periodic one, with one the periodic one;
    /// -1 otherwise.
    dim: i32;
    /// The box.
    box_: Matrix3;
    /// Box diagonal.
    fbox_diag: RVec;
    /// Half the box diagonal.
    hbox_diag: RVec;
    /// Minus half the box diagonal.
    mhbox_diag: RVec;
    /// Square of the largest distance for which the first reduction is sufficient.
    max_cutoff2: f32;
    /// Number of triclinic correction vectors in use.
    ntric_vec: usize;
    /// Box shifts of the correction vectors.
    tric_shift: [IVec; MAX_NTRICVEC];
    /// The correction vectors.
    tric_vec: [RVec; MAX_NTRICVEC];
    /// Problem reported by [`check_box`], if any; `dx_kind` is then
    /// [`PbcDx::Unsupported`] (upstream prints it as a warning).
    box_problem: Option<&'static str>;
    /// True if more than [`MAX_NTRICVEC`] correction vectors were found and the excess
    /// was ignored (upstream prints a warning).
    tric_vec_overflow: bool;
}

impl Pbc {
    fn empty(pbc_type: PbcType) -> Self {
        Self {
            pbc_type,
            ndim_epbc: 0,
            dx_kind: PbcDx::NoPbc,
            dim: -1,
            box_: [[0.0; 3]; 3],
            fbox_diag: [0.0; 3],
            hbox_diag: [0.0; 3],
            mhbox_diag: [0.0; 3],
            max_cutoff2: 0.0,
            ntric_vec: 0,
            tric_shift: [[0; 3]; MAX_NTRICVEC],
            tric_vec: [[0.0; 3]; MAX_NTRICVEC],
            box_problem: None,
            tric_vec_overflow: false,
        }
    }

    /// Set up PBC data for a box (`set_pbc`). [`PbcType::Unset`] is resolved with
    /// [`guess_pbc_type`].
    ///
    /// # Errors
    /// Does not fail for any input; the `Result` carries internal-consistency errors
    /// shared with [`Pbc::new_dd`].
    pub fn new(pbc_type: PbcType, b: &Matrix3) -> GmxResult<Self> {
        let pbc_type = if pbc_type == PbcType::Unset { guess_pbc_type(b) } else { pbc_type };
        Self::low_set(pbc_type, None, b)
    }

    /// Set up PBC data for use with domain decomposition (`set_pbc_dd`).
    ///
    /// `domdec_cells` is the number of cells per dimension, or `None` without domain
    /// decomposition. Periodicity is only needed in dimensions with at most two cells
    /// (one if `single_dir`). Returns `None` when no periodic treatment is needed, as
    /// upstream returns a null pointer.
    ///
    /// # Errors
    /// [`GmxError::Internal`] for screw PBC combined with a decomposition.
    pub fn new_dd(
        pbc_type: PbcType,
        domdec_cells: Option<IVec>,
        single_dir: bool,
        b: &Matrix3,
    ) -> GmxResult<Option<Self>> {
        if pbc_type == PbcType::No {
            return Ok(None);
        }
        let pbc = match domdec_cells {
            None => Self::low_set(pbc_type, None, b)?,
            Some(cells) => {
                let pbc_type = if pbc_type == PbcType::Screw && cells[XX] > 1 {
                    // The rotation has been taken care of during coordinate
                    // communication.
                    PbcType::Xyz
                } else {
                    pbc_type
                };
                let mut use_pbc = [0; 3];
                let mut npbcdim = 0;
                for i in 0..DIM {
                    if cells[i] <= (if single_dir { 1 } else { 2 })
                        && !(pbc_type == PbcType::XY && i == ZZ)
                    {
                        use_pbc[i] = 1;
                        npbcdim += 1;
                    }
                }
                if npbcdim > 0 {
                    Self::low_set(pbc_type, Some(use_pbc), b)?
                } else {
                    // We need no PBC.
                    Self::empty(PbcType::No)
                }
            }
        };
        Ok(if pbc.pbc_type == PbcType::No { None } else { Some(pbc) })
    }

    /// `low_set_pbc`: the arithmetic behind [`Pbc::new`] and [`Pbc::new_dd`].
    fn low_set(pbc_type: PbcType, dd_pbc: Option<IVec>, b: &Matrix3) -> GmxResult<Self> {
        const ORDER: [i32; 3] = [0, -1, 1];
        let mut pbc = Self::empty(pbc_type);
        pbc.ndim_epbc = num_pbc_dimensions(pbc_type)?;
        if pbc_type == PbcType::No {
            pbc.dx_kind = PbcDx::NoPbc;
            return Ok(pbc);
        }
        pbc.box_ = *b;
        for i in 0..DIM {
            pbc.fbox_diag[i] = b[i][i];
            pbc.hbox_diag[i] = pbc.fbox_diag[i] * 0.5;
            pbc.mhbox_diag[i] = -pbc.hbox_diag[i];
        }
        if let Some(problem) = check_box(pbc_type, b) {
            pbc.box_problem = Some(problem);
            pbc.dx_kind = PbcDx::Unsupported;
            return Ok(pbc);
        }
        if pbc_type == PbcType::Screw && dd_pbc.is_some() {
            return Err(GmxError::Internal(
                "low_set_pbc called with screw pbc and dd_nc != NULL".to_owned(),
            ));
        }
        let mut is_pbc = [false; 3];
        let mut npbcdim = 0;
        for i in 0..DIM {
            let off = dd_pbc.is_some_and(|dd| dd[i] == 0) || (pbc_type == PbcType::XY && i == ZZ);
            if !off {
                is_pbc[i] = true;
                npbcdim += 1;
            }
        }
        match npbcdim {
            1 => {
                // 1D pbc is not an mdp option and it is therefore only used with
                // single shifts.
                pbc.dx_kind = PbcDx::Rect1D;
                for (i, &p) in is_pbc.iter().enumerate() {
                    if p {
                        pbc.dim = i as i32;
                    }
                }
                for i in 0..pbc.dim as usize {
                    if pbc.box_[pbc.dim as usize][i] != 0.0 {
                        pbc.dx_kind = PbcDx::Tric1D;
                    }
                }
            }
            2 => {
                pbc.dx_kind = PbcDx::Rect2D;
                for (i, &p) in is_pbc.iter().enumerate() {
                    if !p {
                        pbc.dim = i as i32;
                    }
                }
                for i in 0..DIM {
                    if is_pbc[i] {
                        for j in 0..i {
                            if pbc.box_[i][j] != 0.0 {
                                pbc.dx_kind = PbcDx::Tric2D;
                            }
                        }
                    }
                }
            }
            3 => {
                if pbc_type != PbcType::Screw {
                    pbc.dx_kind =
                        if is_triclinic(b) { PbcDx::Triclinic } else { PbcDx::Rectangular };
                } else if b[ZZ][YY] == 0.0 {
                    pbc.dx_kind = PbcDx::ScrewRect;
                } else {
                    // "Screw pbc is not yet implemented for triclinic boxes."
                    pbc.box_problem = Some("Screw pbc is not yet implemented for triclinic boxes.");
                    pbc.dx_kind = PbcDx::Unsupported;
                }
            }
            n => {
                return Err(GmxError::Internal(format!(
                    "Incorrect number of pbc dimensions with DD: {n}"
                )));
            }
        }
        pbc.max_cutoff2 = max_cutoff2(pbc_type, b);

        if matches!(pbc.dx_kind, PbcDx::Triclinic | PbcDx::Tric2D) {
            // We will only need single shifts here.
            for &k in &ORDER {
                if !is_pbc[ZZ] && k != 0 {
                    continue;
                }
                for &j in &ORDER {
                    if !is_pbc[YY] && j != 0 {
                        continue;
                    }
                    for &i in &ORDER {
                        if !is_pbc[XX] && i != 0 {
                            continue;
                        }
                        // A shift is only useful when it is triclinic.
                        if j != 0 || k != 0 {
                            pbc.try_tric_vec(b, [i, j, k]);
                        }
                    }
                }
            }
        }
        Ok(pbc)
    }

    /// Test one candidate triclinic correction vector and store it if it can shorten a
    /// distance that the first reduction left longer than necessary.
    fn try_tric_vec(&mut self, b: &Matrix3, ijk: IVec) {
        let [i, j, k] = ijk;
        let mut trial = [0.0_f32; 3];
        let mut pos = [0.0_f32; 3];
        let mut d2old = 0.0_f32;
        let mut d2new = 0.0_f32;
        for d in 0..DIM {
            trial[d] = i as f32 * b[XX][d] + j as f32 * b[YY][d] + k as f32 * b[ZZ][d];
            // Choose the vector within the brick around 0,0,0 that will become the
            // shortest due to shift trial.
            if d as i32 == self.dim {
                trial[d] = 0.0;
                pos[d] = 0.0;
            } else if trial[d] < 0.0 {
                pos[d] = cmin(self.hbox_diag[d], -trial[d]);
            } else {
                pos[d] = cmax(-self.hbox_diag[d], -trial[d]);
            }
            d2old += pos[d] * pos[d];
            d2new += (pos[d] + trial[d]) * (pos[d] + trial[d]);
        }
        if !(SKEWNESS_MARGIN * d2new < d2old) {
            return;
        }
        // Check if shifts with one box vector less do better.
        let mut usable = true;
        for dd in 0..DIM {
            let shift = ijk[dd];
            if shift != 0 {
                let mut d2new_c = 0.0_f32;
                for d in 0..DIM {
                    let c = pos[d] + trial[d] - shift as f32 * b[dd][d];
                    d2new_c += c * c;
                }
                if d2new_c <= SKEWNESS_MARGIN * d2new {
                    usable = false;
                }
            }
        }
        if usable {
            // Accept this shift vector.
            if self.ntric_vec >= MAX_NTRICVEC {
                self.tric_vec_overflow = true;
            } else {
                self.tric_vec[self.ntric_vec] = trial;
                self.tric_shift[self.ntric_vec] = ijk;
                self.ntric_vec += 1;
            }
        }
    }

    /// Search the triclinic correction vectors for a shorter image of `dx`.
    ///
    /// `skip` is the non-periodic dimension excluded from the trial length, if any.
    /// Returns the index of the last accepted correction vector.
    #[inline]
    fn tric_search(&self, dx: &mut RVec, mut d2min: f32, skip: i32) -> Option<usize> {
        let dx_start = *dx;
        let mut chosen = None;
        let mut i = 0;
        while d2min > self.max_cutoff2 && i < self.ntric_vec {
            let trial = add(dx_start, self.tric_vec[i]);
            let d2trial = if skip < 0 {
                norm2(trial)
            } else {
                let mut s = 0.0_f32;
                for (j, t) in trial.iter().enumerate() {
                    if j as i32 != skip {
                        s += t * t;
                    }
                }
                s
            };
            if d2trial < d2min {
                *dx = trial;
                d2min = d2trial;
                chosen = Some(i);
            }
            i += 1;
        }
        chosen
    }

    /// Reduce component `i` of `dx` into `(-h, h]` by whole box lengths.
    #[inline]
    fn wrap_rect(&self, dx: &mut RVec, i: usize) {
        let (h, mh, f) = (self.hbox_diag[i], self.mhbox_diag[i], self.fbox_diag[i]);
        if !(f > 0.0) {
            return; // upstream does not terminate
        }
        while dx[i] > h {
            let before = dx[i];
            dx[i] -= f;
            if dx[i] == before {
                break; // stalled: upstream does not terminate
            }
        }
        while dx[i] <= mh {
            let before = dx[i];
            dx[i] += f;
            if dx[i] == before {
                break;
            }
        }
    }

    /// Reduce component `i` of `dx` into `(-h, h]` by whole box vectors.
    #[inline]
    fn wrap_tric(&self, dx: &mut RVec, i: usize) {
        if !(self.fbox_diag[i] > 0.0) {
            return; // upstream does not terminate
        }
        while dx[i] > self.hbox_diag[i] {
            let before = *dx;
            for j in (0..=i).rev() {
                dx[j] -= self.box_[i][j];
            }
            if dx[i] == before[i] {
                *dx = before;
                break; // stalled: upstream does not terminate
            }
        }
        while dx[i] <= self.mhbox_diag[i] {
            let before = *dx;
            for j in (0..=i).rev() {
                dx[j] += self.box_[i][j];
            }
            if dx[i] == before[i] {
                *dx = before;
                break;
            }
        }
    }

    /// Minimum-image vector `x1 - x2` for arbitrarily distant points (`pbc_dx`).
    ///
    /// For triclinic boxes the result is the shortest image only if its length is below
    /// `sqrt(max_cutoff2)`.
    #[must_use]
    pub fn dx(&self, x1: RVec, x2: RVec) -> RVec {
        let mut dx = sub(x1, x2);
        match self.dx_kind {
            PbcDx::Rectangular => {
                for i in 0..DIM {
                    self.wrap_rect(&mut dx, i);
                }
            }
            PbcDx::Triclinic => {
                for i in (0..DIM).rev() {
                    self.wrap_tric(&mut dx, i);
                }
                // dx is the distance in a rectangular box; check if another image is
                // closer.
                let d2min = norm2(dx);
                if d2min > self.max_cutoff2 {
                    self.tric_search(&mut dx, d2min, -1);
                }
            }
            PbcDx::Rect2D => {
                for i in 0..DIM {
                    if i as i32 != self.dim {
                        self.wrap_rect(&mut dx, i);
                    }
                }
            }
            PbcDx::Tric2D => {
                let mut d2min = 0.0_f32;
                for i in (0..DIM).rev() {
                    if i as i32 != self.dim {
                        self.wrap_tric(&mut dx, i);
                        d2min += dx[i] * dx[i];
                    }
                }
                if d2min > self.max_cutoff2 {
                    // Upstream restarts the search from the full squared norm here.
                    let d2full = norm2(dx);
                    self.tric_search(&mut dx, d2full, self.dim);
                }
            }
            PbcDx::ScrewRect => {
                let mut rotated = false;
                let (h, mh) = (self.hbox_diag[XX], self.mhbox_diag[XX]);
                if self.fbox_diag[XX] > 0.0 && self.fbox_diag[YY] > 0.0 {
                    while dx[XX] > h {
                        let before = dx[XX];
                        dx[XX] -= self.fbox_diag[XX];
                        if dx[XX] == before {
                            break; // stalled: upstream does not terminate
                        }
                        rotated = !rotated;
                    }
                    while dx[XX] <= mh {
                        let before = dx[XX];
                        // Upstream adds the y box length here; preserved.
                        dx[XX] += self.fbox_diag[YY];
                        if dx[XX] == before {
                            break;
                        }
                        rotated = !rotated;
                    }
                }
                if rotated {
                    // Rotate around the x-axis in the middle of the box.
                    dx[YY] = self.box_[YY][YY] - x1[YY] - x2[YY];
                    dx[ZZ] = self.box_[ZZ][ZZ] - x1[ZZ] - x2[ZZ];
                }
                // Normal pbc for y and z.
                for i in YY..=ZZ {
                    self.wrap_rect(&mut dx, i);
                }
            }
            PbcDx::Rect1D
            | PbcDx::Tric1D
            | PbcDx::ScrewTric
            | PbcDx::NoPbc
            | PbcDx::Unsupported => {}
        }
        dx
    }

    /// A squared length: [`Pbc::dx_aiuc`] returns differences that are shorter unchanged, with
    /// the central shift. Zero when no length is safe.
    #[must_use]
    pub fn unshifted_length2(&self) -> f32 {
        let half = self.hbox_diag.iter().copied().fold(f32::INFINITY, f32::min);
        // The margin covers the rounding of a squared length.
        let safe = 0.99 * (half * half).min(self.max_cutoff2);
        if half > 0.0 && safe > 0.0 { safe } else { 0.0 }
    }

    /// Minimum-image vector `x1 - x2` and its shift index, for points that are at most
    /// one box image apart, two along x (`pbc_dx_aiuc`).
    ///
    /// The shift index refers to the vectors of [`calc_shifts`]; it is such that
    /// `x1 + shift = x2 + dx`.
    #[must_use]
    pub fn dx_aiuc(&self, x1: RVec, x2: RVec) -> (RVec, i32) {
        let mut dx = sub(x1, x2);
        let mut ishift: IVec = [0; 3];
        let single = |dx: &mut RVec, ishift: &mut IVec, i: usize| {
            if dx[i] > self.hbox_diag[i] {
                dx[i] -= self.fbox_diag[i];
                ishift[i] -= 1;
            } else if dx[i] <= self.mhbox_diag[i] {
                dx[i] += self.fbox_diag[i];
                ishift[i] += 1;
            }
        };
        let single_tric = |dx: &mut RVec, ishift: &mut IVec, i: usize| {
            if dx[i] > self.hbox_diag[i] {
                for j in (0..=i).rev() {
                    dx[j] -= self.box_[i][j];
                }
                ishift[i] -= 1;
            } else if dx[i] <= self.mhbox_diag[i] {
                for j in (0..=i).rev() {
                    dx[j] += self.box_[i][j];
                }
                ishift[i] += 1;
            }
        };
        // Allow 2 shifts in x.
        let double_x = |dx: &mut RVec, ishift: &mut IVec| {
            if dx[XX] > self.hbox_diag[XX] {
                dx[XX] -= self.fbox_diag[XX];
                ishift[XX] -= 1;
                if dx[XX] > self.hbox_diag[XX] {
                    dx[XX] -= self.fbox_diag[XX];
                    ishift[XX] -= 1;
                }
            } else if dx[XX] <= self.mhbox_diag[XX] {
                dx[XX] += self.fbox_diag[XX];
                ishift[XX] += 1;
                if dx[XX] <= self.mhbox_diag[XX] {
                    dx[XX] += self.fbox_diag[XX];
                    ishift[XX] += 1;
                }
            }
        };
        match self.dx_kind {
            PbcDx::Rectangular => {
                for i in 0..DIM {
                    single(&mut dx, &mut ishift, i);
                }
            }
            PbcDx::Triclinic => {
                // For triclinic boxes the performance difference between if/else if
                // and two while loops is negligible; but the while version can cause
                // extreme delays before a simulation crashes due to large forces.
                for i in (1..DIM).rev() {
                    single_tric(&mut dx, &mut ishift, i);
                }
                double_x(&mut dx, &mut ishift);
                // dx is the distance in a rectangular box; check if another image is
                // closer.
                let d2min = norm2(dx);
                if d2min > self.max_cutoff2 {
                    let start = ishift;
                    if let Some(i) = self.tric_search(&mut dx, d2min, -1) {
                        for d in 0..DIM {
                            ishift[d] = start[d] + self.tric_shift[i][d];
                        }
                    }
                }
            }
            PbcDx::Rect2D => {
                for i in 0..DIM {
                    if i as i32 != self.dim {
                        single(&mut dx, &mut ishift, i);
                    }
                }
            }
            PbcDx::Tric2D => {
                let mut d2min = 0.0_f32;
                for i in (1..DIM).rev() {
                    if i as i32 != self.dim {
                        single_tric(&mut dx, &mut ishift, i);
                        d2min += dx[i] * dx[i];
                    }
                }
                if self.dim != XX as i32 {
                    double_x(&mut dx, &mut ishift);
                    d2min += dx[XX] * dx[XX];
                }
                if d2min > self.max_cutoff2 {
                    let start = ishift;
                    if let Some(i) = self.tric_search(&mut dx, d2min, self.dim) {
                        for d in 0..DIM {
                            ishift[d] = start[d] + self.tric_shift[i][d];
                        }
                    }
                }
            }
            PbcDx::Rect1D => {
                if let Ok(i) = usize::try_from(self.dim) {
                    single(&mut dx, &mut ishift, i);
                }
            }
            PbcDx::Tric1D => {
                if let Ok(i) = usize::try_from(self.dim) {
                    if dx[i] > self.hbox_diag[i] {
                        for j in 0..DIM {
                            dx[j] -= self.box_[i][j];
                        }
                        ishift[i] -= 1;
                    } else if dx[i] <= self.mhbox_diag[i] {
                        for j in 0..DIM {
                            dx[j] += self.box_[i][j];
                        }
                        ishift[i] += 1;
                    }
                }
            }
            PbcDx::ScrewRect => {
                single(&mut dx, &mut ishift, XX);
                if ishift[XX] == 1 || ishift[XX] == -1 {
                    // Rotate around the x-axis in the middle of the box.
                    dx[YY] = self.box_[YY][YY] - x1[YY] - x2[YY];
                    dx[ZZ] = self.box_[ZZ][ZZ] - x1[ZZ] - x2[ZZ];
                }
                // Normal pbc for y and z.
                for i in YY..=ZZ {
                    single(&mut dx, &mut ishift, i);
                }
            }
            PbcDx::ScrewTric | PbcDx::NoPbc | PbcDx::Unsupported => {}
        }
        (dx, ivec_to_shift_index(ishift))
    }

    /// Minimum-image vector `x1 - x2` in double precision (`pbc_dx_d`).
    ///
    /// The box data are the single-precision values of this structure, promoted.
    #[must_use]
    pub fn dx_f64(&self, x1: DVec, x2: DVec) -> DVec {
        let mut dx = crate::math::dsub(x1, x2);
        let h = |i: usize| f64::from(self.hbox_diag[i]);
        let mh = |i: usize| f64::from(self.mhbox_diag[i]);
        let f = |i: usize| f64::from(self.fbox_diag[i]);
        // As in `dx`: a non-positive diagonal or a step that no longer changes the
        // value means that upstream does not terminate.
        let ok = |i: usize| self.fbox_diag[i] > 0.0;
        let wrap_rect = |dx: &mut DVec, i: usize| {
            if !ok(i) {
                return;
            }
            while dx[i] > h(i) {
                let before = dx[i];
                dx[i] -= f(i);
                if dx[i] == before {
                    break;
                }
            }
            while dx[i] <= mh(i) {
                let before = dx[i];
                dx[i] += f(i);
                if dx[i] == before {
                    break;
                }
            }
        };
        match self.dx_kind {
            PbcDx::Rectangular | PbcDx::Rect2D => {
                for i in 0..DIM {
                    if i as i32 != self.dim {
                        wrap_rect(&mut dx, i);
                    }
                }
            }
            PbcDx::Triclinic | PbcDx::Tric2D => {
                let mut d2min = 0.0_f64;
                for i in (0..DIM).rev() {
                    if i as i32 != self.dim {
                        if ok(i) {
                            while dx[i] > h(i) {
                                let before = dx;
                                for j in (0..=i).rev() {
                                    dx[j] -= f64::from(self.box_[i][j]);
                                }
                                if dx[i] == before[i] {
                                    dx = before;
                                    break;
                                }
                            }
                            while dx[i] <= mh(i) {
                                let before = dx;
                                for j in (0..=i).rev() {
                                    dx[j] += f64::from(self.box_[i][j]);
                                }
                                if dx[i] == before[i] {
                                    dx = before;
                                    break;
                                }
                            }
                        }
                        d2min += dx[i] * dx[i];
                    }
                }
                let max_cutoff2 = f64::from(self.max_cutoff2);
                if d2min > max_cutoff2 {
                    let dx_start = dx;
                    let mut i = 0;
                    while d2min > max_cutoff2 && i < self.ntric_vec {
                        let mut trial = [0.0_f64; 3];
                        let mut d2trial = 0.0_f64;
                        for j in 0..DIM {
                            trial[j] = dx_start[j] + f64::from(self.tric_vec[i][j]);
                        }
                        for (j, t) in trial.iter().enumerate() {
                            if j as i32 != self.dim {
                                d2trial += t * t;
                            }
                        }
                        if d2trial < d2min {
                            dx = trial;
                            d2min = d2trial;
                        }
                        i += 1;
                    }
                }
            }
            PbcDx::ScrewRect => {
                let mut rotated = false;
                if self.fbox_diag[XX] > 0.0 && self.fbox_diag[YY] > 0.0 {
                    while dx[XX] > h(XX) {
                        let before = dx[XX];
                        dx[XX] -= f(XX);
                        if dx[XX] == before {
                            break;
                        }
                        rotated = !rotated;
                    }
                    while dx[XX] <= mh(XX) {
                        let before = dx[XX];
                        // Upstream adds the y box length here; preserved.
                        dx[XX] += f(YY);
                        if dx[XX] == before {
                            break;
                        }
                        rotated = !rotated;
                    }
                }
                if rotated {
                    dx[YY] = f64::from(self.box_[YY][YY]) - x1[YY] - x2[YY];
                    dx[ZZ] = f64::from(self.box_[ZZ][ZZ]) - x1[ZZ] - x2[ZZ];
                }
                for i in YY..=ZZ {
                    wrap_rect(&mut dx, i);
                }
            }
            PbcDx::Rect1D
            | PbcDx::Tric1D
            | PbcDx::ScrewTric
            | PbcDx::NoPbc
            | PbcDx::Unsupported => {}
        }
        dx
    }
}

/// The 45 shift vectors of a box, indexed by shift index (`calc_shifts`).
#[must_use]
pub fn calc_shifts(b: &Matrix3) -> [RVec; NUM_SHIFT_VECTORS] {
    let mut shift_vec = [[0.0_f32; 3]; NUM_SHIFT_VECTORS];
    let mut n = 0;
    for m in -D_BOX_Z..=D_BOX_Z {
        for l in -D_BOX_Y..=D_BOX_Y {
            for k in -D_BOX_X..=D_BOX_X {
                for d in 0..DIM {
                    shift_vec[n][d] =
                        k as f32 * b[XX][d] + l as f32 * b[YY][d] + m as f32 * b[ZZ][d];
                }
                n += 1;
            }
        }
    }
    shift_vec
}

/// Which point is the centre of the unit cell (`ecenter*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum BoxCenter {
    /// Half the sum of the box vectors (`ecenterTRIC`, the default).
    Tric = 0,
    /// Half the box diagonal (`ecenterRECT`).
    Rect = 1,
    /// The origin (`ecenterZERO`).
    Zero = 2,
}

/// Centre of the box (`calc_box_center`).
#[must_use]
pub fn calc_box_center(center: BoxCenter, b: &Matrix3) -> RVec {
    let mut c = [0.0_f32; 3];
    match center {
        BoxCenter::Tric => {
            for row in b {
                for d in 0..DIM {
                    c[d] += 0.5 * row[d];
                }
            }
        }
        BoxCenter::Rect => {
            for d in 0..DIM {
                c[d] = 0.5 * b[d][d];
            }
        }
        BoxCenter::Zero => {}
    }
    c
}

/// The 14 lattice vectors to the neighbouring cells of a triclinic box
/// (`calc_triclinic_images`).
#[must_use]
pub fn calc_triclinic_images(b: &Matrix3) -> [RVec; NTRICIMG] {
    let neg = |v: RVec| [-v[0], -v[1], -v[2]];
    let mut img = [[0.0_f32; 3]; NTRICIMG];
    // Calculate 3 adjacent images in the xy-plane.
    img[0] = b[0];
    img[1] = b[1];
    if img[1][XX] < 0.0 {
        img[1] = neg(img[1]);
    }
    img[2] = sub(img[1], img[0]);
    // Get the next 3 in the xy-plane as mirror images.
    for i in 0..3 {
        img[3 + i] = neg(img[i]);
    }
    // Calculate the first 4 out of xy-plane images.
    img[6] = b[2];
    if img[6][XX] < 0.0 {
        img[6] = neg(img[6]);
    }
    for i in 0..3 {
        img[7 + i] = add(img[6], img[i + 1]);
    }
    // Mirror the last 4 from the previous in opposite rotation.
    for i in 0..4 {
        img[10 + i] = neg(img[6 + (2 + i) % 4]);
    }
    img
}

/// The 24 vertices of the compact (rhombic-dodecahedron-like) unit cell
/// (`calc_compact_unitcell_vertices`).
#[must_use]
pub fn calc_compact_unitcell_vertices(center: BoxCenter, b: &Matrix3) -> [RVec; NCUCVERT] {
    let img = calc_triclinic_images(b);
    let mut vert = [[0.0_f32; 3]; NCUCVERT];
    let mut n = 0;
    let mut face = |i: usize, tmp: [usize; 4]| {
        for j in 0..4 {
            for d in 0..DIM {
                vert[n][d] = img[i][d] + img[tmp[j]][d] + img[tmp[(j + 1) % 4]][d];
            }
            n += 1;
        }
    };
    for i in [2usize, 5] {
        let t1 = if i == 2 { 8 } else { 6 };
        face(i, [i - 1, t1, (i + 1) % 6, t1 + 4]);
    }
    for i in [7usize, 13] {
        let t0 = (i - 7) / 2;
        face(i, [t0, t0 + 1, if i == 7 { 8 } else { 10 }, i - 1]);
    }
    for i in [9usize, 11] {
        let t0 = if i == 9 { 3 } else { 0 };
        face(i, [t0, t0 + 1, if i == 9 { 6 } else { 12 }, i - 1]);
    }
    let box_center = calc_box_center(center, b);
    for v in &mut vert {
        for d in 0..DIM {
            v[d] = v[d] * 0.25 + box_center[d];
        }
    }
    vert
}

/// Vertex index pairs of the 36 edges of the compact unit cell (`compact_unitcell_edges`).
#[must_use]
pub fn compact_unitcell_edges() -> [usize; 2 * NCUCEDGE] {
    const HEXCON: [usize; 24] =
        [0, 9, 1, 19, 2, 15, 3, 21, 4, 17, 5, 11, 6, 23, 7, 13, 8, 20, 10, 18, 12, 16, 14, 22];
    let mut edge = [0usize; 2 * NCUCEDGE];
    let mut e = 0;
    for i in 0..6 {
        for j in 0..4 {
            edge[e] = 4 * i + j;
            edge[e + 1] = 4 * i + (j + 1) % 4;
            e += 2;
        }
    }
    edge[e..].copy_from_slice(&HEXCON);
    edge
}

/// Rate of box deformation relative to the box (`setBoxDeformationRate`).
#[must_use]
pub fn box_deformation_rate(box_deformation: &Matrix3, b: &Matrix3) -> Matrix3 {
    let mut rate = [[0.0_f32; 3]; 3];
    for d1 in 0..DIM {
        for d2 in 0..=d1 {
            if b[d1][d1] > 0.0 {
                rate[d1][d2] = box_deformation[d1][d2] / b[d1][d1];
            }
        }
    }
    rate
}

/// Correct a velocity for a displacement under box deformation
/// (`correctVelocityForDisplacement<invertDisplacement>`).
#[inline]
pub fn correct_velocity_for_displacement(
    invert_displacement: bool,
    box_deformation_rate: &Matrix3,
    v: &mut RVec,
    displacement: RVec,
) {
    for d1 in 0..DIM {
        for d2 in 0..=d1 {
            let dv = box_deformation_rate[d1][d2] * displacement[d1];
            if invert_displacement {
                v[d2] -= dv;
            } else {
                v[d2] += dv;
            }
        }
    }
}

/// Put all atoms in the unit cell `0 <= x_d < box_dd` (`put_atoms_in_box`).
///
/// With `deformation = Some((box_deformation, v))` the velocities are corrected for the
/// flow field of a deforming box, as `put_atoms_in_box_omp` does with
/// `haveBoxDeformation`. The result does not depend on how the atom range is split
/// over threads, because atoms are independent.
///
/// # Errors
/// [`GmxError::NotImplemented`] for screw PBC (`gmx_fatal` upstream);
/// [`GmxError::Api`] if the velocity slice has a different length than `x`.
pub fn put_atoms_in_box(
    pbc_type: PbcType,
    b: &Matrix3,
    x: &mut [RVec],
    deformation: Option<(&Matrix3, &mut [RVec])>,
) -> GmxResult<()> {
    if pbc_type == PbcType::Screw {
        return Err(GmxError::NotImplemented(format!(
            "Sorry, {} pbc is not yet supported",
            pbc_type.name()
        )));
    }
    let npbcdim = if pbc_type == PbcType::XY { 2 } else { 3 };
    let mut inv_box = [0.0_f32; 3];
    for m in 0..npbcdim {
        inv_box[m] = 1.0 / b[m][m];
    }
    let (deform, mut v): (Option<&Matrix3>, Option<&mut [RVec]>) = match deformation {
        Some((d, v)) => {
            if v.len() != x.len() {
                return Err(GmxError::Api("Need velocities for box deformation".to_owned()));
            }
            (Some(d), Some(v))
        }
        None => (None, None),
    };
    if is_triclinic(b) {
        for (i, xi) in x.iter_mut().enumerate() {
            for m in (0..npbcdim).rev() {
                let shift = (xi[m] * inv_box[m]).floor();
                for d in 0..=m {
                    xi[d] -= shift * b[m][d];
                    if let (Some(def), Some(v)) = (deform, v.as_deref_mut()) {
                        v[i][d] -= shift * def[m][d];
                    }
                }
            }
        }
    } else {
        for (i, xi) in x.iter_mut().enumerate() {
            for d in 0..npbcdim {
                let shift = (xi[d] * inv_box[d]).floor();
                xi[d] -= shift * b[d][d];
                if let (Some(def), Some(v)) = (deform, v.as_deref_mut()) {
                    for d2 in 0..=d {
                        v[i][d2] -= shift * def[d][d2];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Put all atoms in the triclinic unit cell centred as requested
/// (`put_atoms_in_triclinic_unitcell`).
///
/// Atoms with a non-finite coordinate, and all atoms if a box diagonal element is not
/// positive, are left unchanged (upstream does not terminate).
pub fn put_atoms_in_triclinic_unitcell(center: BoxCenter, b: &Matrix3, x: &mut [RVec]) {
    let box_center = calc_box_center(center, b);
    // The product of matrix shm with a coordinate gives the shift vector which is
    // required to determine the periodic cell position.
    let shm01 = b[1][0] / b[1][1];
    let shm02 = (b[1][1] * b[2][0] - b[2][1] * b[1][0]) / (b[1][1] * b[2][2]);
    let shm12 = b[2][1] / b[2][2];

    let mut shift_center = [0.0_f32; 3];
    for row in b {
        shift_center = add(shift_center, *row);
    }
    shift_center = [0.5 * shift_center[0], 0.5 * shift_center[1], 0.5 * shift_center[2]];
    shift_center = sub(box_center, shift_center);

    shift_center[0] = shm01 * shift_center[1] + shm02 * shift_center[2];
    shift_center[1] = shm12 * shift_center[2];
    shift_center[2] = 0.0;

    for xi in x.iter_mut() {
        for m in (0..DIM).rev() {
            if b[m][m] <= 0.0 {
                continue; // upstream does not terminate in this dimension
            }
            let mut shift = shift_center[m];
            if m == 0 {
                shift += shm01 * xi[1] + shm02 * xi[2];
            } else if m == 1 {
                shift += shm12 * xi[2];
            }
            while xi[m] - shift < 0.0 {
                let before = *xi;
                for d in 0..=m {
                    xi[d] += b[m][d];
                }
                if xi[m] == before[m] {
                    *xi = before;
                    break; // stalled: upstream does not terminate
                }
            }
            while xi[m] - shift >= b[m][m] {
                let before = *xi;
                for d in 0..=m {
                    xi[d] -= b[m][d];
                }
                if xi[m] == before[m] {
                    *xi = before;
                    break;
                }
            }
        }
    }
}

/// Put all atoms at the image closest to the box centre
/// (`put_atoms_in_compact_unitcell`).
///
/// # Errors
/// [`GmxError::InvalidInput`] if the box is not supported (`gmx_fatal` upstream).
pub fn put_atoms_in_compact_unitcell(
    pbc_type: PbcType,
    center: BoxCenter,
    b: &Matrix3,
    x: &mut [RVec],
) -> GmxResult<()> {
    let pbc = Pbc::new(pbc_type, b)?;
    if pbc.dx_kind == PbcDx::Unsupported {
        return Err(GmxError::InvalidInput(
            "Can not put atoms in compact unitcell with unsupported PBC".to_owned(),
        ));
    }
    let box_center = calc_box_center(center, b);
    for xi in x.iter_mut() {
        let dx = pbc.dx(*xi, box_center);
        *xi = add(box_center, dx);
    }
    Ok(())
}
