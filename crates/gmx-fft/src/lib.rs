// SPDX-License-Identifier: LGPL-2.1-or-later
//! Fourier transforms of real three-dimensional grids (layer L1, SPECS §5.2, ADR 0009).
//!
//! Not a port: GROMACS calls FFTW, MKL or FFTPACK, whose results differ in the last bits
//! from each other. Conventions are those GROMACS uses: exponent `-2πi` forward, `+2πi`
//! backward, and no normalisation, so both together multiply a grid by its number of points.
//!
//! The real grid is `[x][y][z]`; the complex one is `[y][z][x]` with `nz/2 + 1` values in z,
//! the order in which the solver of PME runs over it.
//!
//! * [`FastFft`] — `rustfft` in single precision, with the vector instructions of the
//!   processor. For runs.
//! * [`ReferenceFft`] — in double precision, rounded once. What the other is compared with (T1).
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod fast;
mod reference;

use gmx_core::{GmxError, GmxResult};
pub use rustfft::num_complex::Complex32 as Complex;

pub use fast::FastFft;
pub use reference::ReferenceFft;

/// Transforms of real grids of one size.
pub trait Fft3d: std::fmt::Debug + Send + Sync {
    /// Points in x, y and z.
    fn size(&self) -> [usize; 3];

    /// Real to complex.
    ///
    /// # Errors
    /// `InconsistentInput` when a grid has another size.
    fn forward(&self, real: &[f32], complex: &mut [Complex]) -> GmxResult<()>;

    /// Complex to real. The half of the complex grid that is not stored is taken to be the
    /// complex conjugate of the other half.
    ///
    /// # Errors
    /// `InconsistentInput` when a grid has another size.
    fn backward(&self, complex: &[Complex], real: &mut [f32]) -> GmxResult<()>;

    /// Number of values of the real grid.
    fn real_len(&self) -> usize {
        self.size().iter().product()
    }

    /// Number of values of the complex grid.
    fn complex_len(&self) -> usize {
        let [nx, ny, nz] = self.size();
        nx * ny * (nz / 2 + 1)
    }
}

/// Whether there can be a grid of this size.
fn check_size(n: [usize; 3]) -> GmxResult<()> {
    let size = n.iter().try_fold(1_usize, |a, &b| a.checked_mul(b));
    if !size.is_some_and(|s| s > 0 && s <= 1 << 31) {
        return Err(GmxError::InvalidInput(format!("no Fourier transform of {n:?} points")));
    }
    Ok(())
}

fn check_grids(fft: &dyn Fft3d, real: usize, complex: usize) -> GmxResult<()> {
    if real != fft.real_len() || complex != fft.complex_len() {
        return Err(GmxError::InconsistentInput(format!(
            "Fourier transform of {:?} points: grids of {real} and {complex} values",
            fft.size()
        )));
    }
    Ok(())
}
