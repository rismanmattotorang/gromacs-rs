# ADR 0009 — Fourier transforms with `rustfft`

Status: accepted (Phase 4) · Date: 2026-12-22 · Rules: CLAUDE.md 2, 3 and 8, SPECS §5.2

| Crate | Version | Licence | Used by | Why |
|---|---|---|---|---|
| `rustfft` | 6.4 | MIT OR Apache-2.0 | `gmx-fft` | transforms of any length with AVX, SSE and NEON, chosen at run time |
| `realfft` | 3.5 | MIT | `gmx-fft` | transforms of real lines, on top of `rustfft` |

They bring `num-complex`, `num-integer`, `num-traits`, `primal-check`, `strength_reduce` and
`transpose` (all MIT OR Apache-2.0).

## Context
- The transform of Phase 3 works in double precision, value by value, and rounds once. It took
  14 of the 38 ms of a step of 21,000 atoms, ten times as long as FFTW in GROMACS.
- GROMACS does not have one result either: FFTW, MKL and FFTPACK differ in the last bits, and
  FFTW can choose another algorithm for the same length on another day.
- SPECS names `rustfft` for `gmx-fft`, with a trait for libraries of vendors later.

## Decision
`gmx-fft` holds the trait `Fft3d`, `FastFft` with `rustfft` for one-dimensional lines, and
`ReferenceFft`, the transform of Phase 3. `gmx-pme` uses the fast one. The order of the
dimensions, and the copies between them, are code of this project.

## Consequences
- The mesh forces of PME are T1 as before; the last bits depend on the instructions of the
  processor, as the plan of `rustfft` does. On one processor they are always the same.
- `rustfft` has `unsafe` code for its vector instructions. It is widely used, and the test
  against the reference covers each length that matters.
- The slab decomposition over threads and ranks (Phases 4 and 6) builds on the same lines.
