// SPDX-License-Identifier: LGPL-2.1-or-later
//! Transforms with `rustfft`.

use std::sync::Arc;

use gmx_core::{GmxError, GmxResult};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};

use crate::{Complex, Fft3d, check_grids, check_size};

/// Lines that are written together where the order of the dimensions changes: the values of
/// one cache line.
const BLOCK: usize = 8;

/// Transforms of real grids of one size with `rustfft`, in single precision.
///
/// The instructions are chosen for the processor (AVX, SSE, NEON), so that the last bits
/// depend on it, as they do with the libraries that GROMACS uses.
#[derive(Clone)]
pub struct FastFft {
    n: [usize; 3],
    forward: [Arc<dyn Fft<f32>>; 2],
    backward: [Arc<dyn Fft<f32>>; 2],
    to_complex: Arc<dyn RealToComplex<f32>>,
    to_real: Arc<dyn ComplexToReal<f32>>,
}

impl std::fmt::Debug for FastFft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastFft").field("n", &self.n).finish_non_exhaustive()
    }
}

fn failed(e: impl std::fmt::Display) -> GmxError {
    GmxError::InconsistentInput(format!("Fourier transform: {e}"))
}

impl FastFft {
    /// Prepares transforms of a grid with `n` points in x, y and z.
    ///
    /// # Errors
    /// `InvalidInput` when a dimension is zero, or the grid has more than 2³¹ points.
    pub fn new(n: [usize; 3]) -> GmxResult<Self> {
        check_size(n)?;
        let (mut complex, mut real) = (FftPlanner::new(), RealFftPlanner::new());
        Ok(Self {
            n,
            forward: [complex.plan_fft_forward(n[0]), complex.plan_fft_forward(n[1])],
            backward: [complex.plan_fft_inverse(n[0]), complex.plan_fft_inverse(n[1])],
            to_complex: real.plan_fft_forward(n[2]),
            to_real: real.plan_fft_inverse(n[2]),
        })
    }
}

impl Fft3d for FastFft {
    fn size(&self) -> [usize; 3] {
        self.n
    }

    fn forward(&self, real: &[f32], complex: &mut [Complex]) -> GmxResult<()> {
        check_grids(self, real.len(), complex.len())?;
        let [nx, ny, nz] = self.n;
        let nzc = nz / 2 + 1;
        let [along_x, along_y] = &self.forward;
        let mut line = vec![0.0; nz];
        let mut rows = vec![Complex::default(); BLOCK * nzc];
        // Planes of constant x, as [z][y].
        let mut planes = vec![Complex::default(); BLOCK * nzc * ny];
        let mut work = vec![
            Complex::default();
            (self.to_complex.get_scratch_len())
                .max(along_x.get_inplace_scratch_len())
                .max(along_y.get_inplace_scratch_len())
        ];
        for (block, real) in real.chunks(BLOCK * ny * nz).enumerate() {
            for (plane, real) in planes.chunks_exact_mut(nzc * ny).zip(real.chunks_exact(ny * nz)) {
                for (b, real) in real.chunks(BLOCK * nz).enumerate() {
                    for (row, real) in rows.chunks_exact_mut(nzc).zip(real.chunks_exact(nz)) {
                        line.copy_from_slice(real);
                        self.to_complex
                            .process_with_scratch(&mut line, row, &mut work)
                            .map_err(failed)?;
                    }
                    let count = real.len() / nz;
                    for (z, to) in plane.chunks_exact_mut(ny).enumerate() {
                        let to = &mut to[b * BLOCK..][..count];
                        for (to, row) in to.iter_mut().zip(rows.chunks_exact(nzc)) {
                            *to = row[z];
                        }
                    }
                }
                along_y.process_with_scratch(plane, &mut work);
            }
            let count = real.len() / (ny * nz);
            for z in 0..nzc {
                for y in 0..ny {
                    let to = &mut complex[(y * nzc + z) * nx + block * BLOCK..][..count];
                    for (to, plane) in to.iter_mut().zip(planes.chunks_exact(nzc * ny)) {
                        *to = plane[z * ny + y];
                    }
                }
            }
        }
        along_x.process_with_scratch(complex, &mut work);
        Ok(())
    }

    fn backward(&self, complex: &[Complex], real: &mut [f32]) -> GmxResult<()> {
        check_grids(self, real.len(), complex.len())?;
        let [nx, ny, nz] = self.n;
        let nzc = nz / 2 + 1;
        let [along_x, along_y] = &self.backward;
        let mut rows = vec![Complex::default(); BLOCK * nzc];
        let mut planes = vec![Complex::default(); BLOCK * nzc * ny];
        let mut work = vec![
            Complex::default();
            (self.to_real.get_scratch_len())
                .max(along_x.get_inplace_scratch_len())
                .max(along_y.get_inplace_scratch_len())
        ];
        let mut complex = complex.to_vec();
        along_x.process_with_scratch(&mut complex, &mut work);
        for (block, real) in real.chunks_mut(BLOCK * ny * nz).enumerate() {
            let count = real.len() / (ny * nz);
            for z in 0..nzc {
                for y in 0..ny {
                    let from = &complex[(y * nzc + z) * nx + block * BLOCK..][..count];
                    for (from, plane) in from.iter().zip(planes.chunks_exact_mut(nzc * ny)) {
                        plane[z * ny + y] = *from;
                    }
                }
            }
            for (plane, real) in
                planes.chunks_exact_mut(nzc * ny).zip(real.chunks_exact_mut(ny * nz))
            {
                along_y.process_with_scratch(plane, &mut work);
                for (b, real) in real.chunks_mut(BLOCK * nz).enumerate() {
                    let count = real.len() / nz;
                    for (z, from) in plane.chunks_exact(ny).enumerate() {
                        let from = &from[b * BLOCK..][..count];
                        for (from, row) in from.iter().zip(rows.chunks_exact_mut(nzc)) {
                            row[z] = *from;
                        }
                    }
                    for (row, real) in rows.chunks_exact_mut(nzc).zip(real.chunks_exact_mut(nz)) {
                        // The parts that would make the result complex.
                        row[0].im = 0.0;
                        if nz.is_multiple_of(2) {
                            row[nzc - 1].im = 0.0;
                        }
                        self.to_real.process_with_scratch(row, real, &mut work).map_err(failed)?;
                    }
                }
            }
        }
        Ok(())
    }
}
