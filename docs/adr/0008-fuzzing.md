# ADR 0008 — Fuzzing with libFuzzer and the stable compiler

Status: accepted (Phase 2) · Date: 2026-12-22 · Rules: CLAUDE.md 2 and 8, SPECS G8

| Crate | Version | Licence | Used by | Why |
|---|---|---|---|---|
| `libfuzzer-sys` | 0.4 | (MIT OR Apache-2.0) AND NCSA | `gmx-fuzz`, only with its feature `libfuzzer` | libFuzzer: changes inputs, led by the code they reach |

## Context
SPECS §12 asks for `cargo-fuzz` targets. `cargo-fuzz` needs a nightly compiler, which D5
excludes, for the address sanitizer. The coverage instrumentation itself is a pass of LLVM
that the stable compiler runs too, with `-Cpasses=sancov-module`.

## Decision
- `gmx-fuzz` (test-only, no `unsafe`) holds one function for each reader. `cargo xtask fuzz`
  builds them with the flags of `cargo-fuzz` but no sanitizer, with overflow checks and
  debug assertions, and runs them. A panic, 20 s for one input, or 2 GB of memory is a failure.
- The readers and everything below them forbid `unsafe`, so the address sanitizer would only
  look at dependencies.
- An ordinary test, `mutations`, runs a fixed set of changed files through the same
  functions, so that every gate has a part of it. It needs no extra dependency.
- An input that breaks a reader goes to `crates/gmx-fuzz/found/<target>/` with the fix.

## Consequences
- libFuzzer (C++) is compiled on the machine that fuzzes, never for users.
- The flags are options of LLVM passes and may change with the compiler; `xtask` holds them
  in one place.
- The release gate of 24 hours is a matter of running `cargo xtask fuzz all 86400`.
