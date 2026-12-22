// SPDX-License-Identifier: LGPL-2.1-or-later
//! Fourier transform of real three-dimensional grids.
//!
//! Not a port: GROMACS calls FFTW, MKL or FFTPACK, whose results differ in the last bits
//! from each other. This transform computes in double precision and rounds the result once.
//! Conventions are those GROMACS uses: exponent `-2πi` forward, `+2πi` backward, and no
//! normalisation, so both together multiply a grid by its number of points.

use gmx_core::{GmxError, GmxResult};

/// A complex number of a grid.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex {
    /// Real part.
    pub re: f32,
    /// Imaginary part.
    pub im: f32,
}

type C64 = [f64; 2];

fn mul(a: C64, b: C64) -> C64 {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// Transform of one length.
#[derive(Debug, Clone)]
struct Line {
    n: usize,
    factors: Vec<usize>,
    /// `exp(-2πi k/n)`.
    roots: Vec<C64>,
}

impl Line {
    fn new(n: usize) -> Self {
        let mut factors = Vec::new();
        let (mut rest, mut p) = (n, 2);
        while rest > 1 {
            if rest % p == 0 {
                factors.push(p);
                rest /= p;
            } else {
                p += 1;
            }
        }
        // By octants, so that symmetric roots are exactly symmetric.
        let roots = (0..n)
            .map(|k| {
                let eighth = 8 * k / n;
                let angle = |num: usize| std::f64::consts::TAU * num as f64 / (8 * n) as f64;
                // Distance to the nearest multiple of a quarter turn, in units of 1/(8n).
                let quarter = eighth.div_ceil(2);
                let (s, c) = if eighth.is_multiple_of(2) {
                    let (s, c) = angle(8 * k - 2 * n * quarter).sin_cos();
                    (s, c)
                } else {
                    let (s, c) = angle(2 * n * quarter - 8 * k).sin_cos();
                    (-s, c)
                };
                let (c, s) = match quarter % 4 {
                    0 => (c, s),
                    1 => (-s, c),
                    2 => (-c, -s),
                    _ => (s, -c),
                };
                [c, -s]
            })
            .collect();
        Self { n, factors, roots }
    }

    /// Transforms `width` interleaved sequences, `a[k * width + s]`, with the forward sign.
    /// `work` has the size of `a`.
    fn forward(&self, a: &mut Vec<C64>, work: &mut Vec<C64>, width: usize) {
        // After the factors with product l, entry (k * n/l + j) is term k of the transform
        // of the l points j, j + n/l, j + 2 n/l, …
        let mut l = 1;
        for &p in &self.factors {
            let m = self.n / (l * p);
            for k in 0..l {
                for s in 0..p {
                    let to = (k + l * s) * m * width;
                    let out = &mut work[to..to + m * width];
                    let first = k * m * p * width;
                    out.copy_from_slice(&a[first..first + m * width]);
                    for q in 1..p {
                        let w = self.roots[q * (k + l * s) * m % self.n];
                        let from = first + q * m * width;
                        for (o, &v) in out.iter_mut().zip(&a[from..from + m * width]) {
                            let t = mul(w, v);
                            o[0] += t[0];
                            o[1] += t[1];
                        }
                    }
                }
            }
            std::mem::swap(a, work);
            l *= p;
        }
    }
}

/// Transform of real grids of one size. The real grid is `[x][y][z]`; the complex one is
/// `[y][z][x]` with `nz/2 + 1` values in z, the order in which the solver runs over it.
#[derive(Debug, Clone)]
pub struct Fft3d {
    n: [usize; 3],
    lines: [Line; 3],
}

impl Fft3d {
    /// Prepares transforms of a grid with `n` points in x, y and z.
    ///
    /// # Errors
    /// `InvalidInput` when a dimension is zero, or the grid has more than 2³¹ points.
    pub fn new(n: [usize; 3]) -> GmxResult<Self> {
        let size = n.iter().try_fold(1_usize, |a, &b| a.checked_mul(b));
        if !size.is_some_and(|s| s > 0 && s <= 1 << 31) {
            return Err(GmxError::InvalidInput(format!("no Fourier transform of {n:?} points")));
        }
        Ok(Self { n, lines: n.map(Line::new) })
    }

    /// Number of values of the real grid.
    #[must_use]
    pub fn real_len(&self) -> usize {
        self.n.iter().product()
    }

    /// Number of values of the complex grid.
    #[must_use]
    pub fn complex_len(&self) -> usize {
        self.n[0] * self.n[1] * (self.n[2] / 2 + 1)
    }

    fn check(&self, real: usize, complex: usize) -> GmxResult<()> {
        if real != self.real_len() || complex != self.complex_len() {
            return Err(GmxError::InconsistentInput(format!(
                "Fourier transform of {:?} points: grids of {real} and {complex} values",
                self.n
            )));
        }
        Ok(())
    }

    /// Real to complex.
    ///
    /// # Errors
    /// `InconsistentInput` when a grid has another size.
    pub fn forward(&self, real: &[f32], complex: &mut [Complex]) -> GmxResult<()> {
        self.check(real.len(), complex.len())?;
        let [nx, ny, nz] = self.n;
        let nzc = nz / 2 + 1;
        let mut work = Vec::new();
        // Lines along z, kept as [z][x][y].
        let mut a: Vec<C64> = vec![[0.0; 2]; nx * ny * nz];
        for (i, line) in real.chunks_exact(nz).enumerate() {
            for (k, &v) in line.iter().enumerate() {
                a[k * nx * ny + i] = [f64::from(v), 0.0];
            }
        }
        work.resize(a.len(), [0.0; 2]);
        self.lines[2].forward(&mut a, &mut work, nx * ny);
        for kz in 0..nzc {
            let plane = &a[kz * nx * ny..][..nx * ny];
            let mut px: Vec<C64> = plane.to_vec();
            let mut w = vec![[0.0; 2]; px.len()];
            self.lines[0].forward(&mut px, &mut w, ny);
            let mut py = transposed(&px, nx, ny);
            self.lines[1].forward(&mut py, &mut w, nx);
            for ky in 0..ny {
                let out = &mut complex[(ky * nzc + kz) * nx..][..nx];
                for (o, v) in out.iter_mut().zip(&py[ky * nx..]) {
                    *o = Complex { re: v[0] as f32, im: v[1] as f32 };
                }
            }
        }
        Ok(())
    }

    /// Complex to real. The half of the complex grid that is not stored is taken to be the
    /// complex conjugate of the other half.
    ///
    /// # Errors
    /// `InconsistentInput` when a grid has another size.
    pub fn backward(&self, complex: &[Complex], real: &mut [f32]) -> GmxResult<()> {
        self.check(real.len(), complex.len())?;
        let [nx, ny, nz] = self.n;
        let nzc = nz / 2 + 1;
        // The backward transform of a is the conjugate of the forward one of conj(a).
        let mut a: Vec<C64> = vec![[0.0; 2]; nx * ny * nz];
        for kz in 0..nzc {
            let mut py: Vec<C64> = Vec::with_capacity(nx * ny);
            for ky in 0..ny {
                let line = &complex[(ky * nzc + kz) * nx..][..nx];
                py.extend(line.iter().map(|v| [f64::from(v.re), -f64::from(v.im)]));
            }
            let mut w = vec![[0.0; 2]; py.len()];
            self.lines[1].forward(&mut py, &mut w, nx);
            let mut px = transposed(&py, ny, nx);
            self.lines[0].forward(&mut px, &mut w, ny);
            // Only the real part of the end is used. Twice the value stands for the pair
            // kz and nz - kz.
            let factor = if kz == 0 || 2 * kz == nz { 1.0 } else { 2.0 };
            for (o, v) in a[kz * nx * ny..][..nx * ny].iter_mut().zip(&px) {
                *o = [factor * v[0], factor * v[1]];
            }
        }
        let mut work = vec![[0.0; 2]; a.len()];
        self.lines[2].forward(&mut a, &mut work, nx * ny);
        for (i, line) in real.chunks_exact_mut(nz).enumerate() {
            for (k, v) in line.iter_mut().enumerate() {
                *v = a[k * nx * ny + i][0] as f32;
            }
        }
        Ok(())
    }
}

/// `[rows][columns]` to `[columns][rows]`.
fn transposed(a: &[C64], rows: usize, columns: usize) -> Vec<C64> {
    let mut out = Vec::with_capacity(a.len());
    for c in 0..columns {
        out.extend((0..rows).map(|r| a[r * columns + c]));
    }
    out
}
