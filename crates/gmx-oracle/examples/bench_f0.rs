// SPDX-License-Identifier: LGPL-2.1-or-later
//! Benchmark set F0: the Phase-1 substrate kernels, Rust against the pinned oracle.
//!
//! Run through `cargo xtask bench F0`. Each kernel is timed on one batch (one FFI call
//! for the oracle, rule R12), best of several repetitions. The oracle is the *strict*
//! build (`-ffp-contract=off`), the one differential tests use, not a tuned production
//! build; the numbers say whether the port is in the same class, nothing more.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    clippy::needless_range_loop
)]

#[cfg(gmx_oracle)]
mod bench {
    use std::hint::black_box;
    use std::time::Instant;

    use gmx_core::pbc::{Pbc, PbcType};
    use gmx_core::random::{RandomDomain, ThreeFry2x64General};
    use gmx_core::{Matrix3, RVec};
    use gmx_io::xdr::{XdrReader, XdrWriter};
    use gmx_io::xdr3d::{XtcMagic, read_compressed_coords, write_compressed_coords};
    use gmx_oracle::oracle;
    use gmx_testkit::coords::{self, Shape};
    use gmx_testkit::{Gen, boxes};

    const REPEATS: usize = 9;

    /// Best wall time of `REPEATS` runs, in nanoseconds per item.
    fn best<T>(items: usize, mut f: impl FnMut() -> T) -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..REPEATS {
            let t = Instant::now();
            black_box(f());
            best = best.min(t.elapsed().as_secs_f64());
        }
        best * 1e9 / items as f64
    }

    fn row(name: &str, rust: f64, cxx: f64) {
        println!("| {name:<34} | {rust:>8.2} | {cxx:>8.2} | {:>5.2} |", rust / cxx);
    }

    fn threefry<const R: u32>(name: &str) {
        const N: usize = 4_000_000;
        let key = [20_270_000, RandomDomain::Other.key()];
        let rust = best(N, || {
            let mut rng = ThreeFry2x64General::<R, 64>::from_key(key[0], key[1]);
            let mut out = vec![0u64; N];
            for v in &mut out {
                *v = rng.next_u64().unwrap();
            }
            out
        });
        // The shim applies the domain to the key the same way `from_key` does not: pass the
        // raw key words and let both sides reserve the 64 counter bits.
        let cxx = best(N, || oracle::threefry(R, 64, key, [0, 0], 0, N).unwrap());
        row(name, rust, cxx);
    }

    fn pbc_dx(name: &str, b: &Matrix3) {
        const N: usize = 2_000_000;
        let mut g = Gen::new(0xbe7c_0001);
        let x1: Vec<RVec> = (0..N).map(|_| g.point(-8.0, 8.0)).collect();
        let x2: Vec<RVec> = (0..N).map(|_| g.point(-8.0, 8.0)).collect();
        let p = Pbc::new(PbcType::Xyz, b).unwrap();
        let rust = best(N, || {
            let mut dx = vec![[0.0f32; 3]; N];
            for i in 0..N {
                dx[i] = p.dx(x1[i], x2[i]);
            }
            dx
        });
        let cxx = best(N, || oracle::pbc_dx(PbcType::Xyz, b, &x1, &x2).unwrap());
        row(name, rust, cxx);
    }

    /// Per atom, on one large frame. The C++ side goes through `xdrstdio` on an
    /// anonymous temporary file (the only XDR back end GROMACS exports), as GROMACS
    /// itself does when it writes a trajectory; the Rust side works in memory.
    fn xtc(name: &str, shape: Shape, extent: f32) {
        const N: usize = 99_999;
        let mut g = Gen::new(11);
        let x = coords::frame(&mut g, shape, N, extent);
        let Ok(bytes) = oracle::xdr3dfcoord_encode(&x, 1000.0, 1995) else {
            println!("| {name:<34} | (frame outside the oracle's defined range) |");
            return;
        };
        let rust = best(N, || {
            let mut w = XdrWriter::with_capacity(bytes.len());
            write_compressed_coords(&mut w, &x, 1000.0, XtcMagic::V1995).map(|()| w.len())
        });
        let cxx = best(N, || oracle::xdr3dfcoord_encode(&x, 1000.0, 1995).map(|b| b.len()));
        row(&format!("xtc encode, {name}"), rust, cxx);
        let rust = best(N, || {
            read_compressed_coords(&mut XdrReader::new(&bytes), Some(N), XtcMagic::V1995)
                .map(|(x, _)| x.len())
        });
        let cxx = best(N, || {
            // SAFETY: GROMACS wrote `bytes` above, for N atoms.
            unsafe { oracle::xdr3dfcoord_decode(&bytes, N, 1995) }.map(|d| d.x.len())
        });
        row(&format!("xtc decode, {name}"), rust, cxx);
    }

    pub(super) fn run() {
        println!("oracle: {} (strict build, -ffp-contract=off)", oracle::version());
        println!("| kernel                             | Rust ns  | C++ ns   | ratio |");
        println!("|------------------------------------|----------|----------|-------|");
        threefry::<13>("Threefry2x64-13, 64-bit counter");
        threefry::<20>("Threefry2x64-20, 64-bit counter");
        pbc_dx("pbc_dx rectangular", &boxes::rectangular(4.0, 5.0, 6.0));
        pbc_dx("pbc_dx rhombic dodecahedron", &boxes::rhombic_dodecahedron(5.0));
        pbc_dx("pbc_dx truncated octahedron", &boxes::truncated_octahedron(5.0));
        xtc("water", Shape::Water, 10.0);
        xtc("chain", Shape::Chain, 10.0);
        xtc("mixed", Shape::Mixed, 10.0);
    }
}

#[cfg(gmx_oracle)]
fn main() {
    bench::run();
}

#[cfg(not(gmx_oracle))]
fn main() {
    println!("oracle not built: run `cargo xtask oracle build` first");
}
