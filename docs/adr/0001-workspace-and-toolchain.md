# ADR 0001 — Workspace, toolchain and lint policy

Status: accepted (Phase 0) · Date: 2026-12-20

## Context
The port will be written largely by coding agents in many small units. The compiler and
the linter must enforce the hard rules of `CLAUDE.md`, so that a rule violation is a
build failure and not a review comment.

## Decision
- One Cargo workspace, resolver 3, edition 2024, MSRV 1.95. The toolchain is pinned in
  `rust-toolchain.toml` (stable only, rule 3) and raised deliberately, by PR.
- Workspace lints (`Cargo.toml`): all of `clippy::all` denied; `unwrap_used`,
  `expect_used`, `panic`, `exit`, `todo`, `unimplemented`, `dbg_macro` and
  `undocumented_unsafe_blocks` denied (rules 2 and 9). Tests may unwrap (`clippy.toml`).
- Every crate declares its layer in `[package.metadata.gromacs-rs] layer`;
  `cargo xtask check layers` enforces the dependency direction, the L0–L2 dependency
  deny-list and `#![forbid(unsafe_code)]` outside the six `unsafe` crates (rules 1–2).
- Orchestration lives in `xtask` (plain Rust, no shell scripts), so that the same
  commands run locally, in CI and from an agent.

## Consequences
A new crate that forgets its layer or the `forbid` attribute fails `check layers`. Lints
are strict enough that ported code needs explicit `#[allow]` with a reason where the
upstream structure is kept on purpose (for example index loops in `pbc.rs`).
