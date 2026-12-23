# ADR 0007 — Vector code with `pulp`

Status: accepted (Phase 2) · Date: 2026-12-22 · Rules: CLAUDE.md 2, 3 and 8

| Crate | Version | Licence | Used by | Why |
|---|---|---|---|---|
| `pulp` | 0.22 (`std`, `x86-v3`, `x86-v4`) | MIT | `gmx-simd` | vector types and operations of any width, and the choice of instructions at run time |

## Context
- SPECS D6 names `pulp` with `core::arch`; `std::simd` needs a nightly compiler.
- GROMACS fixes the instruction set when it is compiled (`GMX_SIMD`). One program for all
  processors has to choose when it starts.
- Functions with `#[target_feature]` are `unsafe` to call where the compiler cannot see
  that the feature is there. `pulp` hides that check behind a safe interface.

## Decision
`gmx-simd` is the only crate that depends on `pulp`, and re-exports what kernels need. A
kernel is written once for any width and runs at a `Level`: scalar, which is the reference, or
that of the processor. Each kernel states how its levels compare; the first ones are bit for
bit the same. The features for AVX-512 (`x86-v4`, on since the addition below), wasm and macros stay off until something
needs them.

## Consequences
- Kernels for which `pulp` has no operation use `core::arch` in `gmx-simd`, with a
  `// SAFETY:` comment and human approval (CLAUDE.md rule 2). There are none yet.
- The pair kernel (Phase 4) has j-clusters as long as a vector (4×M): 128 and 256 bits. For
  512 bits it needs the second layout of clusters (2×MM).

## Addition of 2026-12-22: AVX-512
The pair kernel needs it, so `x86-v4` is on. `Level::native` stays at 256 bits, where every
width-independent kernel was tested, and `Level::widest` has 512 bits where the processor has
them. The 2×MM layout treats the halves of a vector differently, which the interface for all
widths cannot say; `Level::wide` gives a kernel the safe AVX-512 operations of `pulp` for that.
There is still no `unsafe` code.
