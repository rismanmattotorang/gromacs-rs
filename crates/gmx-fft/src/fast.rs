// SPDX-License-Identifier: LGPL-2.1-or-later
//! Transforms with `rustfft`.

use std::sync::{Arc, Mutex, PoisonError};

use gmx_core::{GmxError, GmxResult};
use gmx_parallel::Team;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};

use crate::{Complex, Fft3d, check_grids, check_size};

/// Lines that are written together where the order of the dimensions changes: the values of
/// one cache line.
const BLOCK: usize = 8;

/// Transforms of real grids of one size with `rustfft`, in single precision.
///
/// The instructions are chosen for the processor (AVX, SSE, NEON), so that the last bits
/// depend on it, as they do with the libraries that GROMACS uses. They do not depend on the
/// number of threads.
#[derive(Clone)]
pub struct FastFft {
    n: [usize; 3],
    team: Arc<Team>,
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
            team: Arc::default(),
            forward: [complex.plan_fft_forward(n[0]), complex.plan_fft_forward(n[1])],
            backward: [complex.plan_fft_inverse(n[0]), complex.plan_fft_inverse(n[1])],
            to_complex: real.plan_fft_forward(n[2]),
            to_real: real.plan_fft_inverse(n[2]),
        })
    }

    /// The same with several threads.
    #[must_use]
    pub fn with_team(mut self, team: Arc<Team>) -> Self {
        self.team = team;
        self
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
        // Planes of constant x, as [z][y].
        let mut planes = self.team.scratch::<Complex>(nx * nzc * ny);
        let to_complex = &self.to_complex;
        let memory = || {
            let work =
                scratch([to_complex.get_scratch_len(), along_y.get_inplace_scratch_len(), 0]);
            (vec![0.0; nz], vec![Complex::default(); BLOCK * nzc], work)
        };
        let failure = Mutex::new(None);
        let items = planes.chunks_exact_mut(nzc * ny).zip(real.chunks_exact(ny * nz)).collect();
        self.team.for_each_with(items, memory, |(line, rows, work), (plane, real)| {
            for (b, real) in real.chunks(BLOCK * nz).enumerate() {
                for (row, real) in rows.chunks_exact_mut(nzc).zip(real.chunks_exact(nz)) {
                    line.copy_from_slice(real);
                    if let Err(e) = to_complex.process_with_scratch(line, row, work) {
                        note(&failure, e);
                    }
                }
                let count = real.len() / nz;
                for (z, to) in plane.chunks_exact_mut(ny).enumerate() {
                    let to = &mut to[b * BLOCK..][..count];
                    for (to, row) in to.iter_mut().zip(rows.chunks_exact(nzc)) {
                        *to = row[z];
                    }
                }
            }
            along_y.process_with_scratch(plane, work);
        });
        let memory = || scratch([along_x.get_inplace_scratch_len(), 0, 0]);
        let items = complex.chunks_mut(BLOCK * nzc * nx).enumerate().collect();
        self.team.for_each_with(items, memory, |work, (block, complex)| {
            for (x, plane) in planes.chunks_exact(nzc * ny).enumerate() {
                for (z, from) in plane.chunks_exact(ny).enumerate() {
                    let rows = complex.chunks_exact_mut(nzc * nx);
                    for (row, from) in rows.zip(&from[block * BLOCK..]) {
                        row[z * nx + x] = *from;
                    }
                }
            }
            along_x.process_with_scratch(complex, work);
        });
        self.team.recycle(planes);
        result(failure)
    }

    fn backward(&self, complex: &[Complex], real: &mut [f32]) -> GmxResult<()> {
        let mut copy = self.team.scratch(complex.len());
        copy.copy_from_slice(complex);
        self.backward_in_place(&mut copy, real)?;
        self.team.recycle(copy);
        Ok(())
    }
}

impl FastFft {
    /// [`Fft3d::backward`] without a copy: `complex` has intermediate values afterwards.
    ///
    /// # Errors
    /// As [`Fft3d::backward`].
    pub fn backward_in_place(&self, complex: &mut [Complex], real: &mut [f32]) -> GmxResult<()> {
        check_grids(self, real.len(), complex.len())?;
        let [nx, ny, nz] = self.n;
        let nzc = nz / 2 + 1;
        let [along_x, along_y] = &self.backward;
        let memory = || scratch([along_x.get_inplace_scratch_len(), 0, 0]);
        let items = complex.chunks_mut(BLOCK * nzc * nx).collect();
        self.team.for_each_with(items, memory, |work, rows: &mut [Complex]| {
            along_x.process_with_scratch(rows, work);
        });
        let to_real = &self.to_real;
        let memory = || {
            let work = scratch([to_real.get_scratch_len(), along_y.get_inplace_scratch_len(), 0]);
            let planes = vec![Complex::default(); BLOCK * nzc * ny];
            (planes, vec![Complex::default(); BLOCK * nzc], work)
        };
        let failure = Mutex::new(None);
        let items = real.chunks_mut(BLOCK * ny * nz).enumerate().collect();
        self.team.for_each_with(items, memory, |(planes, rows, work), (block, real)| {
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
                along_y.process_with_scratch(plane, work);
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
                        if let Err(e) = to_real.process_with_scratch(row, real, work) {
                            note(&failure, e);
                        }
                    }
                }
            }
        });
        result(failure)
    }
}

/// Memory for the longest of some transforms.
fn scratch(lengths: [usize; 3]) -> Vec<Complex> {
    vec![Complex::default(); lengths.into_iter().max().unwrap_or(0)]
}

type Failure = Mutex<Option<GmxError>>;

fn note(failure: &Failure, e: impl std::fmt::Display) {
    let error = GmxError::InconsistentInput(format!("Fourier transform: {e}"));
    *failure.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
}

fn result(failure: Failure) -> GmxResult<()> {
    failure.into_inner().unwrap_or_else(PoisonError::into_inner).map_or(Ok(()), Err)
}
