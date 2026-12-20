---
name: port-unit
description: Port one unit of C++ GROMACS (≤ ~2 kLOC) to Rust in gromacs-rs with the full verification loop — contract, oracle shim, reference-data + differential + property tests, mutation check, benchmark, PORTING.toml. Use when asked to port, translate or add a GROMACS module, function or file.
---

# Port one unit

Arguments: the upstream path or symbol (for example `src/gromacs/math/functions.h`) and
the target crate. Read `CLAUDE.md` and `docs/porting.md` first; they are binding.

## Before writing Rust

1. `cargo xtask oracle status` must say the oracle is built and strict. If not:
   `cargo xtask vendors fetch && cargo xtask oracle build` (about 25 minutes, once).
2. Read the upstream file(s), their `tests/` directory and at least two callers
   (`grep -rn '<symbol>' vendors/gromacs/src`). Note every `GMX_THROW`, `gmx_fatal`,
   assert, `real` vs `double` intermediate, and loop that may not terminate.
3. Write the behavioural contract (inputs, outputs, units, precision, edge cases,
   tolerance class T0–T5, design rule R1–R14). Keep it for the PR description.
4. Check the target crate's layer (SPECS §5.2). No new dependency without an ADR.

## Order of work (do not reorder)

1. Shim: `crates/gmx-oracle/shim/gmxo_shim.cpp` → `src/ffi.rs` → `src/oracle.rs`
   (batch calls only; `// SAFETY:` on every block; guard inputs GROMACS cannot handle).
2. Differential test `crates/gmx-oracle/tests/differential_<unit>.rs`, written against
   the Rust API you intend. Use `gmx_testkit::{Gen, boxes, cmp}`; fixed seeds.
3. Copy upstream `refdata/*.xml` to `tests/refdata/<module>/`; write `tests/refdata.rs`.
4. Translate. Keep floating-point operand order. Upstream header + `// Ported from:`.
   Libraries return `GmxResult`; no `unwrap`, `panic!`, printing or `process::exit`.
5. Property tests in the crate's `tests/properties.rs`.
6. Mutation check: at least six plausible mutations, each must fail a test. Record
   the count and any equivalent mutant in the PR description.
7. `cargo xtask bench F0`-style comparison for hot code (extend
   `crates/gmx-oracle/examples/`); above 3 % slower blocks the merge.
8. `PORTING.toml`, `docs/parity.md`, `docs/findings.md` (if upstream surprised you).
9. `cargo xtask validate F0` must pass.
10. Ask for review with the `port-reviewer` agent; it must not be the session that
    wrote the code.

## When the oracle and the port disagree

Never loosen the tolerance. In this order, check: operand order and parenthesisation;
an intermediate held in `f64` upstream (`double` literals promote!) or in `f32`;
integer width and signedness of shifts; `std::min/max` NaN semantics; a libm call;
undefined behaviour upstream (then document a deviation). Reduce to one failing input
and print bits on both sides.

## Commit

`feat(<crate>): port <unit>` with the trailer `Ported-from: <upstream path>@ee69e670`.
One unit per PR.
