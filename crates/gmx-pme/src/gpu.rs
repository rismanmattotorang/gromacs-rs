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
// Ported from: src/gromacs/ewald/pme_spread.cu, src/gromacs/ewald/pme_gather.cu,
//   src/gromacs/ewald/pme_solve.cu, src/gromacs/ewald/pme_gpu_internal.cpp @ ee69e670

//! PME for charges on a graphics card.
//!
//! [`GpuPme::start`] sends the atoms and returns while the card spreads charges, transforms the
//! grid, solves and gathers forces; [`Running::finish`] waits and adds the results.
//!
//! Tolerance class **T1** against [`Pme::coulomb`]. Charges are added to the grid in the order
//! in which the card comes to them, so that two runs on the same card can differ in the last
//! bits, as upstream.
//!
//! # Differences from upstream
//!
//! * One source in WGSL (ADR 0012). The transforms are written here for the size of the grid,
//!   instead of a library for each kind of card: one workgroup transforms a line of the grid in
//!   its own memory, with radices 2 to 5, 7, 11 and 13,
//!   which are in the grids that `grompp` chooses. Two real lines along z are transformed as
//!   one complex line.
//! * The lines along x are transformed, solved and transformed back in one kernel.
//! * The processor computes the coordinates of the atoms in grid points, and refuses atoms too
//!   far from the box, which upstream does not notice.
//! * Splines are computed again for the forces instead of being stored.
//! * Energy and virial are summed per line on the card, and in double precision afterwards.
//! * P3M works, too: only the moduli differ.

use std::f64::consts::{PI, TAU};
use std::fmt::Write;

use gmx_accel::{Access, Buffer, Device, Event, Kernel, Readback, Stream};
use gmx_core::units::ONE_4PI_EPS0;
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};

use crate::grid::{UnitCell, coordinates};
use crate::pme::Pme;
use crate::solve::{MeshOutput, Sums};

const COMMON: &str = include_str!("gpu/pme.wgsl");
const SPREAD: &str = include_str!("gpu/spread.wgsl");
const TRANSFORM: &str = include_str!("gpu/transform.wgsl");
const LOCATE: &str = include_str!("gpu/locate.wgsl");
const GATHER: &str = include_str!("gpu/gather.wgsl");

/// Invocations of a workgroup.
const GROUP: usize = 64;
/// The interpolation order of the kernels.
const ORDER: usize = 4;
/// The longest line that fits into the memory of a workgroup, which is 16 kB at least.
const LONGEST: usize = 900;
/// Sums per line: energy and virial.
const SUMS: usize = 7;
/// Words of `Parameters` in the kernels.
const PARAMETERS: usize = 16;

fn bad<T>(what: impl std::fmt::Display) -> GmxResult<T> {
    Err(GmxError::InvalidInput(format!("PME on graphics cards: {what}")))
}

/// Factors of a number for the steps of a transform; none if one above 13 is in it.
fn radices(mut n: usize) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for r in [4, 2, 3, 5, 7, 11, 13] {
        while n > 1 && n.is_multiple_of(r) {
            out.push(r);
            n /= r;
        }
    }
    (n == 1).then_some(out)
}

/// The transform of `u0` to `u{r-1}` into `v0` to `v{r-1}`, with the sign of the exponent.
fn butterfly(r: usize, sign: f64) -> String {
    // The product of `sign` times i with a number.
    let turned = |of: &str| {
        if sign < 0.0 { format!("vec2({of}.y, -{of}.x)") } else { format!("vec2(-{of}.y, {of}.x)") }
    };
    match r {
        2 => "let v0 = u0 + u1; let v1 = u0 - u1;\n".to_owned(),
        4 => format!(
            "let p0 = u0 + u2; let p1 = u0 - u2; let p2 = u1 + u3; let p3 = u1 - u3;
            let q3 = {};
            let v0 = p0 + p2; let v1 = p1 + q3; let v2 = p0 - p2; let v3 = p1 - q3;\n",
            turned("p3")
        ),
        _ => {
            let half = r / 2;
            let mut out = String::new();
            let mut all = "u0".to_owned();
            for j in 1..=half {
                let k = r - j;
                let _ = writeln!(out, "let s{j} = u{j} + u{k}; let d{j} = u{j} - u{k};");
                let _ = write!(all, " + s{j}");
            }
            let _ = writeln!(out, "let v0 = {all};");
            for l in 1..=half {
                let mut even = "u0".to_owned();
                let mut odd = "vec2(0.0)".to_owned();
                for j in 1..=half {
                    let angle = TAU * (j * l % r) as f64 / r as f64;
                    let _ = write!(even, " + {:e} * s{j}", angle.cos() as f32);
                    let _ = write!(odd, " + {:e} * d{j}", angle.sin() as f32);
                }
                let turned = turned(&format!("o{l}"));
                let _ = writeln!(out, "let e{l} = {even}; let o{l} = {odd}; let t{l} = {turned};");
                let _ = writeln!(out, "let v{l} = e{l} + t{l}; let v{} = e{l} - t{l};", r - l);
            }
            out
        }
    }
}

/// The steps that transform the `n` numbers in the array `from`, and the array where they are
/// afterwards (Stockham's order, so that nothing has to be sorted). The roots of one start at
/// `first`.
fn steps(n: usize, first: usize, sign: f64, from: &'static str) -> (String, &'static str) {
    let (mut out, mut now, mut done) = (String::new(), from, 1);
    for r in radices(n).unwrap_or_default() {
        let next = if now == "a" { "b" } else { "a" };
        let (of_each, turn) = (n / r, n / (done * r));
        let _ = writeln!(
            out,
            "for (var i = place; i < {of_each}u; i += GROUP) {{
            let k = i % {done}u;
            let to = (i - k) * {r}u + k;
            let u0 = {now}[i];"
        );
        for j in 1..r {
            let value = format!("{now}[i + {}u]", j * of_each);
            let _ = if done == 1 {
                writeln!(out, "let u{j} = {value};")
            } else {
                let how = if sign < 0.0 { "times" } else { "over" };
                writeln!(out, "let u{j} = {how}({value}, roots[{first}u + k * {}u]);", j * turn)
            };
        }
        out += &butterfly(r, sign);
        for j in 0..r {
            let _ = writeln!(out, "{next}[to + {}u] = v{j};", j * done);
        }
        out += "}\nworkgroupBarrier();\n";
        now = next;
        done *= r;
    }
    (out, now)
}

const START: &str = "@builtin(workgroup_id) at: vec3<u32>,
    @builtin(local_invocation_index) place: u32,
) {
    let line = at.x + at.y * p.width;\n";

/// The kernels for the transforms.
struct Sources {
    n: [usize; 3],
    half: usize,
}

impl Sources {
    fn new(n: [usize; 3]) -> Self {
        Self { n, half: n[2] / 2 + 1 }
    }

    /// Where the roots of one for a dimension start.
    fn first_root(&self, d: usize) -> usize {
        self.n[..d].iter().sum()
    }

    fn all(&self, d: usize, bindings: &str, kernel: &str) -> String {
        [COMMON, TRANSFORM]
            .concat()
            .replace("SIZE", &format!("{}u", self.n[d]))
            .replace("//BINDINGS", bindings)
            .replace("//KERNEL", kernel)
    }

    /// From the real grid to complex numbers, two lines at a time.
    fn z_forward(&self) -> String {
        let ([nx, ny, nz], half) = (self.n, self.half);
        let lines = nx * ny;
        let (steps, now) = steps(nz, self.first_root(2), -1.0, "a");
        let kernel = format!(
            "@compute @workgroup_size(64)
            fn z_forward({START}
            if (2u * line >= {lines}u) {{ return; }}
            let two = 2u * line + 1u < {lines}u;
            for (var i = place; i < {nz}u; i += GROUP) {{
                var second = 0.0;
                if (two) {{ second = real[(2u * line + 1u) * {nz}u + i]; }}
                a[i] = vec2(real[2u * line * {nz}u + i], second);
            }}
            workgroupBarrier();
            {steps}
            for (var k = place; k < {half}u; k += GROUP) {{
                let c = {now}[k];
                let d = {now}[({nz}u - k) % {nz}u];
                spectrum[2u * line * {half}u + k] = 0.5 * vec2(c.x + d.x, c.y - d.y);
                if (two) {{
                    spectrum[(2u * line + 1u) * {half}u + k] = 0.5 * vec2(c.y + d.y, d.x - c.x);
                }}
            }}
            }}"
        );
        let real = "@group(0) @binding(3) var<storage, read> real: array<f32>;";
        self.all(2, real, &kernel)
    }

    fn z_backward(&self) -> String {
        let ([nx, ny, nz], half) = (self.n, self.half);
        let lines = nx * ny;
        let (steps, now) = steps(nz, self.first_root(2), 1.0, "a");
        let kernel = format!(
            "@compute @workgroup_size(64)
            fn z_backward({START}
            if (2u * line >= {lines}u) {{ return; }}
            let two = 2u * line + 1u < {lines}u;
            for (var i = place; i < {nz}u; i += GROUP) {{
                let k = min(i, {nz}u - i);
                var c = spectrum[2u * line * {half}u + k];
                var d = vec2(0.0);
                if (two) {{ d = spectrum[(2u * line + 1u) * {half}u + k]; }}
                // These are real but for rounding.
                if (k == 0u || 2u * k == {nz}u) {{ c.y = 0.0; d.y = 0.0; }}
                if (i != k) {{ c.y = -c.y; d.y = -d.y; }}
                a[i] = vec2(c.x - d.y, c.y + d.x);
            }}
            workgroupBarrier();
            {steps}
            for (var i = place; i < {nz}u; i += GROUP) {{
                real[2u * line * {nz}u + i] = {now}[i].x;
                if (two) {{ real[(2u * line + 1u) * {nz}u + i] = {now}[i].y; }}
            }}
            }}"
        );
        let real = "@group(0) @binding(3) var<storage, read_write> real: array<f32>;";
        self.all(2, real, &kernel)
    }

    fn y(&self, name: &str, sign: f64) -> String {
        let ([nx, ny, _], half) = (self.n, self.half);
        let (steps, now) = steps(ny, self.first_root(1), sign, "a");
        let kernel = format!(
            "@compute @workgroup_size(64)
            fn {name}({START}
            if (line >= {lines}u) {{ return; }}
            let first = line / {half}u * {plane}u + line % {half}u;
            for (var i = place; i < {ny}u; i += GROUP) {{ a[i] = spectrum[first + i * {half}u]; }}
            workgroupBarrier();
            {steps}
            for (var i = place; i < {ny}u; i += GROUP) {{ spectrum[first + i * {half}u] = {now}[i]; }}
            }}",
            lines = nx * half,
            plane = ny * half,
        );
        self.all(1, "", &kernel)
    }

    /// Along x and back, with the solver in between (`solveCoulombYZX`).
    fn solve(&self, sums: bool) -> String {
        let ([nx, ny, nz], half) = (self.n, self.half);
        let plane = ny * half;
        let (forward, middle) = steps(nx, 0, -1.0, "a");
        let (backward, now) = steps(nx, 0, 1.0, middle);
        let (add, write) = if sums {
            (
                "let v = corner * term * 2.0 * dot(c, c);
                let more = (p.gauss * m2 + 1.0) * 2.0 / m2 * v;
                energy += v;
                diagonal += more * m * m - v;
                others += more * vec3(m.x * m.y, m.x * m.z, m.y * m.z);",
                "partial[place] = energy;
                for (var d = 0u; d < 3u; d++) {
                    partial[(1u + d) * GROUP + place] = diagonal[d];
                    partial[(4u + d) * GROUP + place] = others[d];
                }
                workgroupBarrier();
                if (place < 7u) {
                    var sum = 0.0;
                    for (var i = 0u; i < GROUP; i++) { sum += partial[place * GROUP + i]; }
                    sums[7u * line + place] = sum;
                }",
            )
        } else {
            ("", "")
        };
        let kernel = format!(
            "@compute @workgroup_size(64)
            fn solve({START}
            if (line >= {plane}u) {{ return; }}
            for (var i = place; i < {nx}u; i += GROUP) {{ a[i] = spectrum[line + i * {plane}u]; }}
            workgroupBarrier();
            {forward}
            let ky = line / {half}u;
            let kz = line % {half}u;
            let my = f32(ky) - select(0.0, {ny}.0, ky >= {over_y}u);
            let corner = select(1.0, 0.5, kz == 0u || kz == {over_z}u);
            let modulus = moduli[{nx}u + ky] * moduli[{nx}u + {ny}u + kz];
            var energy = 0.0;
            var diagonal = vec3(0.0);
            var others = vec3(0.0);
            for (var kx = place; kx < {nx}u; kx += GROUP) {{
                // No potential from the mean charge.
                if (kx == 0u && line == 0u) {{ {middle}[0] = vec2(0.0); continue; }}
                let mx = f32(kx) - select(0.0, {nx}.0, kx >= {over_x}u);
                let r = p.recip;
                let m = vec3(
                    mx * r.x,
                    mx * r.y + my * r.z,
                    mx * r.w + my * p.recip_z.x + f32(kz) * p.recip_z.y,
                );
                let m2 = dot(m, m);
                let term = p.scale * exp(-p.gauss * m2) / (m2 * modulus * moduli[kx]);
                let c = {middle}[kx];
                {add}
                {middle}[kx] = c * term;
            }}
            workgroupBarrier();
            {write}
            {backward}
            for (var i = place; i < {nx}u; i += GROUP) {{ spectrum[line + i * {plane}u] = {now}[i]; }}
            }}",
            over_x = nx.div_ceil(2),
            over_y = ny.div_ceil(2),
            over_z = nz.div_ceil(2),
        );
        let mut bindings =
            "@group(0) @binding(3) var<storage, read> moduli: array<f32>;\n".to_owned();
        if sums {
            bindings += "@group(0) @binding(4) var<storage, read_write> sums: array<f32>;
                var<workgroup> partial: array<f32, 448>;";
        }
        self.all(0, &bindings, &kernel)
    }
}

/// PME on a card.
#[derive(Debug)]
pub struct GpuPme {
    device: Device,
    n: [usize; 3],
    locate: Kernel,
    spread: Kernel,
    z_forward: Kernel,
    y_forward: Kernel,
    solve: Kernel,
    solve_with_sums: Kernel,
    y_backward: Kernel,
    z_backward: Kernel,
    gather: Kernel,
    parameters: Buffer<u32>,
    roots: Buffer<[f32; 2]>,
    moduli: Buffer<f32>,
    grid: Buffer<f32>,
    spectrum: Buffer<[f32; 2]>,
    sums: Buffer<[f32; SUMS]>,
    /// For as many atoms as there were last.
    atoms: Option<Atoms>,
}

/// Memory for atoms.
#[derive(Debug)]
struct Atoms {
    /// Coordinates in grid points, and charges.
    place: Buffer<[f32; 4]>,
    f: Buffer<[f32; 3]>,
}

impl GpuPme {
    /// Prepares what `pme` does with charges for a card.
    ///
    /// # Errors
    /// * `InvalidInput` for splines of another order than 4, and for a grid with a number of
    ///   points that has a prime factor above 13 or is larger than 900.
    /// * `Internal` when the card or its driver fails, or has too little memory.
    pub fn new(device: &Device, pme: &Pme) -> GmxResult<Self> {
        Self::with_additions(device, pme, device.adds_floats())
    }

    /// As [`Self::new`], for tests of the way in which cards without `atomic<f32>` add.
    ///
    /// # Errors
    /// See [`Self::new`].
    pub fn with_additions(device: &Device, pme: &Pme, native: bool) -> GmxResult<Self> {
        let (n, order, moduli) = pme.setup();
        if order != ORDER {
            return bad(format!("interpolation of order {order}; only {ORDER} is possible"));
        }
        if n.iter().any(|&n| n > LONGEST || radices(n).is_none()) {
            return bad(format!(
                "a grid of {n:?} points; numbers up to {LONGEST} with prime factors up to 13 are \
                 possible"
            ));
        }
        let of = Sources::new(n);
        let points = n[0] * n[1];
        let (whole, half) = (points * n[2], points * of.half);
        let [mut roots, mut factors] = [Vec::new(), Vec::new()].map(|v: Vec<f32>| v);
        for d in 0..3 {
            for k in 0..n[d] {
                let angle = -TAU * k as f64 / n[d] as f64;
                roots.extend([angle.cos() as f32, angle.sin() as f32]);
            }
            factors.extend_from_slice(&moduli[d]);
        }
        let roots: Vec<[f32; 2]> = roots.chunks_exact(2).map(|r| [r[0], r[1]]).collect();
        let (constants, read, write) = (Access::Constants, Access::Read, Access::Write);
        let line = |name: &str, source: &str, more: &[Access]| {
            let access = [&[constants, read, write], more].concat();
            device.kernel(source, name, &access, &[])
        };
        let float = if native { "atomic<f32>" } else { "atomic<u32>" };
        let spread = [COMMON, SPREAD]
            .concat()
            .replace("FLOAT", float)
            .replace("//ADD", &gmx_accel::addition("grid", native));
        let gather = [COMMON, GATHER].concat();
        let sent = |label: &str, len: usize| device.buffer(label, len);
        let out = Self {
            n,
            locate: device.kernel(
                &[COMMON, LOCATE].concat(),
                "locate",
                &[constants, read, write],
                &[],
            )?,
            spread: device.kernel(&spread, "spread", &[constants, read, write], &[])?,
            z_forward: line("z_forward", &of.z_forward(), &[read])?,
            y_forward: line("y_forward", &of.y("y_forward", -1.0), &[])?,
            solve: line("solve", &of.solve(false), &[read])?,
            solve_with_sums: line("solve", &of.solve(true), &[read, write])?,
            y_backward: line("y_backward", &of.y("y_backward", 1.0), &[])?,
            z_backward: line("z_backward", &of.z_backward(), &[write])?,
            gather: device.kernel(&gather, "gather", &[constants, read, read, write], &[])?,
            parameters: device.constants("PME parameters", &[0; PARAMETERS])?,
            roots: device.buffer("roots of one", roots.len())?,
            moduli: sent("moduli", factors.len())?,
            grid: sent("grid", whole)?,
            spectrum: device.buffer("transformed grid", half)?,
            sums: device.buffer("energy and virial", n[1] * of.half)?,
            atoms: None,
            device: device.clone(),
        };
        device.upload(&out.roots, &roots)?;
        device.upload(&out.moduli, &factors)?;
        Ok(out)
    }

    /// Starts the computation for charges at `x` in the box `b`; see [`Pme::coulomb`].
    ///
    /// # Errors
    /// `InvalidInput` for a box, an Ewald coefficient or a permittivity that PME cannot use,
    /// `InconsistentInput` when there are not as many charges as positions, `Range` for atoms
    /// too far from the box, and `Internal` when the card fails.
    pub fn start(
        &mut self,
        x: &[RVec],
        charge: &[f32],
        b: &Matrix3,
        ewald_coefficient: f32,
        epsilon_r: f32,
        energy: bool,
    ) -> GmxResult<Running<'_>> {
        if x.len() != charge.len() {
            return Err(GmxError::InconsistentInput(format!(
                "{} charges for {} atoms",
                charge.len(),
                x.len()
            )));
        }
        let cell = UnitCell::new(b)?;
        let places = coordinates(x, charge, &cell, self.n)?;
        let d = &self.device;
        let atoms = match self.atoms.take().filter(|old| old.f.len() == x.len()) {
            Some(old) => old,
            None => Atoms {
                place: d.buffer("charges on the grid", x.len())?,
                f: d.buffer("PME forces", x.len())?,
            },
        };
        d.upload(&self.atoms.insert(atoms).place, &places)?;
        self.set(&cell, x.len(), [ewald_coefficient, epsilon_r])?;
        let mut stream = self.device.stream();
        self.add_to(&mut stream, energy)?;
        self.read(stream, energy)
    }

    /// As [`Self::start`], for positions that are on the card and the charges of the last call
    /// of [`Self::start`]. Atoms too far from the box are not found.
    ///
    /// # Errors
    /// `InvalidInput` as for [`Self::start`], and without an earlier call for as many atoms;
    /// `Internal` when the card fails.
    pub fn start_at(
        &mut self,
        x: &Buffer<[f32; 3]>,
        b: &Matrix3,
        ewald_coefficient: f32,
        epsilon_r: f32,
        energy: bool,
    ) -> GmxResult<Running<'_>> {
        let stream = self.at(x, b, [ewald_coefficient, epsilon_r], energy)?;
        self.read(stream, energy)
    }

    /// As [`Self::start_at`], without energies. The forces stay in [`Self::forces`].
    ///
    /// # Errors
    /// See [`Self::start_at`].
    pub fn launch(
        &mut self,
        x: &Buffer<[f32; 3]>,
        b: &Matrix3,
        ewald_coefficient: f32,
        epsilon_r: f32,
    ) -> GmxResult<()> {
        self.at(x, b, [ewald_coefficient, epsilon_r], false)?.submit().map(drop)
    }

    /// The last forces, in the order of the atoms.
    #[must_use]
    pub fn forces(&self) -> Option<&Buffer<[f32; 3]>> {
        self.atoms.as_ref().map(|a| &a.f)
    }

    fn at(
        &self,
        x: &Buffer<[f32; 3]>,
        b: &Matrix3,
        settings: [f32; 2],
        energy: bool,
    ) -> GmxResult<Stream<'_>> {
        let Some(atoms) = self.atoms.as_ref().filter(|a| a.f.len() == x.len()) else {
            return bad("there are no charges for these positions");
        };
        self.set(&UnitCell::new(b)?, x.len(), settings)?;
        let mut stream = self.device.stream();
        let args = [self.parameters.arg(), x.arg(), atoms.place.arg()];
        stream.run(&self.locate, &args, self.groups(x.len().div_ceil(GROUP)))?;
        self.add_to(&mut stream, energy)?;
        Ok(stream)
    }

    fn groups(&self, n: usize) -> [u32; 3] {
        let most = self.device.most_groups() as usize;
        [n.min(most) as u32, n.div_ceil(most) as u32, 1]
    }

    fn read(&self, mut stream: Stream<'_>, energy: bool) -> GmxResult<Running<'_>> {
        let Some(atoms) = &self.atoms else {
            return bad("there are no charges");
        };
        let forces = stream.read(&atoms.f)?;
        let sums = if energy { Some(stream.read(&self.sums)?) } else { None };
        Ok(Running { forces, sums, event: stream.submit()?, of: std::marker::PhantomData })
    }

    /// Sends the parameters.
    fn set(
        &self,
        cell: &UnitCell,
        atoms: usize,
        [ewald_coefficient, epsilon_r]: [f32; 2],
    ) -> GmxResult<()> {
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if !positive(ewald_coefficient) || !positive(epsilon_r) {
            return bad(format!(
                "Ewald coefficient {ewald_coefficient}, relative permittivity {epsilon_r}"
            ));
        }
        let d = &self.device;
        let most = d.most_groups() as usize;
        let r = &cell.recip;
        let gauss = PI * PI / f64::from(ewald_coefficient * ewald_coefficient);
        let volume = PI * f64::from(cell.volume);
        let scale = ONE_4PI_EPS0 / f64::from(epsilon_r) / volume;
        let whole = |v: usize| v as u32;
        let values: [u32; PARAMETERS] = [
            whole(self.n[0]),
            whole(self.n[1]),
            whole(self.n[2]),
            whole(atoms),
            whole(self.n[2] / 2 + 1),
            whole(most),
            (gauss as f32).to_bits(),
            (scale as f32).to_bits(),
            r[0][0].to_bits(),
            r[1][0].to_bits(),
            r[1][1].to_bits(),
            r[2][0].to_bits(),
            r[2][1].to_bits(),
            r[2][2].to_bits(),
            0,
            0,
        ];
        d.upload(&self.parameters, &values)
    }

    /// From the coordinates in grid points to forces.
    fn add_to(&self, stream: &mut Stream<'_>, energy: bool) -> GmxResult<()> {
        let Some(Atoms { place, f }) = &self.atoms else {
            return bad("there are no charges");
        };
        let groups = |n| self.groups(n);
        let of_atoms = groups(f.len().div_ceil(GROUP));
        let [nx, ny, nz] = self.n;
        let half = nz / 2 + 1;
        let line = [self.parameters.arg(), self.roots.arg(), self.spectrum.arg()];
        stream.clear(&self.grid);
        let args = [self.parameters.arg(), place.arg(), self.grid.arg()];
        stream.run(&self.spread, &args, of_atoms)?;
        let pairs = groups((nx * ny).div_ceil(2));
        stream.run(&self.z_forward, &[&line[..], &[self.grid.arg()]].concat(), pairs)?;
        stream.run(&self.y_forward, &line, groups(nx * half))?;
        let of_solver = groups(ny * half);
        if energy {
            let args = [&line[..], &[self.moduli.arg(), self.sums.arg()]].concat();
            stream.run(&self.solve_with_sums, &args, of_solver)?;
        } else {
            stream.run(&self.solve, &[&line[..], &[self.moduli.arg()]].concat(), of_solver)?;
        }
        stream.run(&self.y_backward, &line, groups(nx * half))?;
        stream.run(&self.z_backward, &[&line[..], &[self.grid.arg()]].concat(), pairs)?;
        let args = [self.parameters.arg(), place.arg(), self.grid.arg(), f.arg()];
        stream.run(&self.gather, &args, of_atoms)
    }
}

/// PME that a card is computing.
#[derive(Debug)]
pub struct Running<'a> {
    forces: Readback<[f32; 3]>,
    sums: Option<Readback<[f32; SUMS]>>,
    event: Event,
    /// Nothing else may start before the results are there.
    of: std::marker::PhantomData<&'a mut GpuPme>,
}

impl Running<'_> {
    /// Waits for the card and adds the forces to `f`. Returns energy and virial if they were
    /// asked for.
    ///
    /// # Errors
    /// `InconsistentInput` for another number of forces; `Internal` when the card fails.
    pub fn finish(self, f: &mut [RVec]) -> GmxResult<Option<MeshOutput>> {
        let forces = self.forces.wait(&self.event)?;
        let sums = self.sums.map(|s| s.wait(&self.event)).transpose()?;
        if f.len() != forces.len() {
            return Err(GmxError::InconsistentInput("PME forces of another size".to_owned()));
        }
        for (f, more) in f.iter_mut().zip(forces) {
            (0..3).for_each(|d| f[d] += more[d]);
        }
        Ok(sums.map(|lines| {
            let mut total = Sums::default();
            for [energy, xx, yy, zz, xy, xz, yz] in lines {
                total.energy += f64::from(energy);
                let more = [xx, xy, xz, yy, yz, zz];
                total.virial.iter_mut().zip(more).for_each(|(a, b)| *a += f64::from(b));
            }
            total.output()
        }))
    }
}
