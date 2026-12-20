# ADR 0002 — Dependencies of the foundation phases

Status: accepted (Phase 0) · Date: 2026-12-20 · Rule: CLAUDE.md 8

| Crate | Version | Licence | Used by | Why |
|---|---|---|---|---|
| `cc` | 1.15 | MIT OR Apache-2.0 | `gmx-oracle` (build) | compile the C++ shim against the pinned GROMACS |
| `toml` | 1.2 | MIT OR Apache-2.0 | `xtask` | read `vendors.toml`, `PORTING.toml`, crate metadata |
| `serde` | 1.0 | MIT OR Apache-2.0 | `xtask` | typed deserialisation of the above |

All three exist on crates.io and were resolved by Cargo (see `Cargo.lock`); the licences
are compatible with LGPL-2.1-or-later.

## Decision
- **`gmx-core` (L0) has no dependencies.** The RNG, PBC, units and summation code is
  self-contained; test helpers come from the in-repo `gmx-testkit`.
- No property-testing or benchmarking framework yet. `gmx-testkit::Gen` is a
  deterministic generator built on the ported Threefry engine: failures reproduce from a
  seed in the source, with no shrinking state on disk. `proptest` and `criterion` are
  deferred until a unit needs shrinking or statistical benchmark analysis; each needs
  its own ADR.
- Nothing in the product depends on `gmx-oracle`, `gmx-testkit` or `xtask`
  (enforced by `check layers`).
