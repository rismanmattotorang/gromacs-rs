# ADR 0004 — The oracle is built without floating-point contraction

Status: accepted (Phase 0) · Date: 2026-12-20

## Context
Differential tests compare Rust results with the pinned C++ GROMACS. Clang and GCC may
contract `a*b + c` into one fused multiply-add (`-ffp-contract=on` by default at the
language level for Clang, `fast` for GCC). Rust never contracts. With contraction on,
scalar C++ results differ from a faithful port in the last bit, in ways that depend on
the compiler version and on inlining, and a bitwise comparison becomes impossible.

## Decision
- The differential oracle is built with `-ffp-contract=off` for C and C++
  (`cargo xtask oracle build`; the full option list is in `xtask/src/oracle.rs`).
  `cargo xtask oracle status` reports whether a build is strict; `validate F0` refuses
  one that is not. The shim is compiled with the same flag.
- Scalar, non-transcendental code is therefore compared at **T0 (bitwise)**. Code that
  calls libm (`log`, `exp`, …) is T0 on one host and T1 across hosts. Explicit SIMD
  kernels use FMA intrinsics on both sides and will be compared per instruction set.
- Performance comparisons against a tuned GROMACS need a second, *production* oracle
  build (default flags, OpenMP, FFTW). Until that exists, benchmark output says that it
  is measured against the strict build.
- Benchmarks compile the Rust side with `-C target-cpu=native`, because the oracle's
  CMake build selects the host instruction set. Measured effect (Intel i3-8100):
  Threefry2x64-20 is 1.23× the C++ time at baseline x86-64 and 0.92× with native
  features.

## Consequences
A T0 mismatch is a porting error or an upstream undefined behaviour, never "rounding":
this is what lets rule "never loosen a tolerance" work in practice. The cost is a
second oracle build for performance work in Phase 4.
