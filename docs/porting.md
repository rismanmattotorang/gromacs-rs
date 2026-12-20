# Porting playbook

How one unit of GROMACS becomes Rust in this repository. It is the long form of the
"Port-unit workflow" in `CLAUDE.md`; the agent skill `.claude/skills/port-unit` drives
the same steps.

## The loop

```
contract → shim → record → translate → diff (T0…T5) → properties → mutate → bench → ledger → review
```

1. **Read** the upstream source, its tests (`*/tests/*.cpp`, `refdata/*.xml`) and its
   callers in `vendors/gromacs`. Unit size: at most about 2 kLOC of upstream code.
2. **Contract.** Write down inputs, outputs, units, precision (`f32` state, `f64`
   sums), edge cases, error paths (`GMX_THROW`, `gmx_fatal`, asserts), the tolerance
   class and the design rule (R1–R14) that applies. It goes in the PR description.
3. **Shim first.** Add `gmxo_<unit>_*` functions to
   `crates/gmx-oracle/shim/gmxo_shim.cpp`: plain C ABI, **one call per batch** (rule
   R12), no ownership crossing the boundary, C++ exceptions caught and returned as a
   status. Add the declaration to `ffi.rs` and a safe wrapper with a `// SAFETY:`
   comment to `oracle.rs`. The wrapper must refuse inputs on which GROMACS aborts or
   does not terminate.
4. **Record the original before porting**: write the differential test against the
   shim and see it fail to compile or fail. Copy the upstream `refdata` XML into
   `tests/refdata/` unchanged.
5. **Translate** to idiomatic Rust, not line by line; keep the *operand order* of
   floating-point expressions and the kick/drift and constraint structure (rule 5).
   Keep the upstream licence header and add `// Ported from: <path> @ ee69e670`.
6. **Test** — all three kinds, or the unit is not done:
   - reference data (`crates/<crate>/tests/refdata.rs`);
   - differential (`crates/gmx-oracle/tests/differential_<unit>.rs`), stating the
     tolerance class of every comparison;
   - properties (`tests/properties.rs`): Σf = 0, translation / rotation /
     periodic-image invariance, plus the R-rule of the unit.
7. **Mutation check.** Change the port in a handful of plausible ways (comparison
   operator, sign, index, constant, precision of an intermediate) and confirm that a
   test fails each time. A surviving mutant is either an equivalent mutant (say why) or
   a missing test (add it). Inputs that produce exact ties (`boxes::random_lattice`)
   are what catches `<` against `<=`.
8. **Benchmark** against the oracle (`cargo xtask bench`); a regression above 3 %
   blocks the merge.
9. **Ledger.** Add the item to `PORTING.toml`; update `docs/parity.md`; record any
   upstream oddity in `docs/findings.md`.
10. **Review** by a session or person that did not write the code
    (`.claude/agents/port-reviewer.md`). Then set `status = "reviewed"`.

## Rules that decide arguments

- A difference from the oracle is never fixed by loosening a tolerance. Find the cause:
  operand order, an intermediate in the wrong precision, contraction (ADR 0004), a
  different libm, undefined behaviour upstream.
- Where upstream has undefined behaviour, aborts or loops forever, the port defines the
  behaviour, documents it in the module docs and in `docs/findings.md`, and the oracle
  wrapper excludes those inputs.
- A guard must cover *exactly* the inputs on which upstream fails. Work out, per branch,
  what upstream does with NaN, infinity, zero, negative and very large values; a guard
  that is wider ("skip anything non-finite") silently changes defined results, and an
  equally wide oracle wrapper hides it. Prefer detecting the failure itself (a loop
  step that no longer changes the value) to classifying inputs.
- Upstream quirks that produce defined results are preserved (parity first).

## `PORTING.toml` schema

```toml
[upstream]
commit = "<full hash, equal to vendors/vendors.toml>"

[[item]]
rust      = "crates/<crate>/src/<file>.rs"   # has the `Ported from:` header
upstream  = ["src/gromacs/<module>/<file>"]   # must exist at the pinned commit
symbols   = ["<upstream symbols covered>"]
tolerance = "T0".."T5"                        # class of the differential comparison
status    = "ported" | "verified" | "reviewed"
tests     = ["<test files>"]                  # required unless status = "ported"
note      = "<optional>"
```

`cargo xtask check porting` fails if a file with a `Ported from:` header is missing
from the ledger, or a listed path does not exist.

## Where rust-anything fits

See ADR 0003. Short version: it cannot read C++, so C++ units use the oracle shim; its
whole-program recorder (`rust-anything app record -- gmx …`) becomes a second gate on
command-line tools from Phase 2; its Python bridge is for `gmxapi` in Phase 9.
