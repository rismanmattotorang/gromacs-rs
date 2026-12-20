# ADR 0003 — Use of rust-anything in the port

Status: accepted (Phase 0) · Date: 2026-12-20

## Context
[rust-anything](https://github.com/erkamyaman/rust-anything) (MIT, v6.3.0 at commit
`f78a9d9f`) ports applications to Rust one verified unit at a time: it records what the
original returns, replays the recording against the port, and gates the result
(`analyze → bridge → record → port → build → diff → gate`). It was installed to
`tools/.install/` (`cargo install --path tools/rust-anything --locked`, Rust ≥ 1.97)
and run against the pinned GROMACS tree.

## What was measured (2026-12-20, this repository)
- `rust-anything analyze vendors/gromacs` refuses the tree: 2,149 C++ files and 77 C
  files; **the tool has no C++ adapter** (its issue #200). GROMACS's own code is C++17.
- `analyze src/external/tng_io` (C): 22 files, 24,312 lines, 4 units, 2 "ready", but 11
  files with parse errors and no callable export found.
- `analyze python_packaging/gmxapi` (Python): 1 unit, 8,654 lines, blocked (hash
  iteration order, NumPy array parameters).

## Decision
1. **C++ units (almost everything) do not go through rust-anything.** They go through
   `gmx-oracle`: a C-ABI shim over the pinned GROMACS, compared in-process with the Rust
   port (`docs/porting.md`). This is the same record/replay/gate idea, built for C++.
2. **The tool's discipline is adopted for every unit**, whatever the bridge:
   record the original first; never edit the expected values; gate on a fixed
   definition of done; run a mutation check (a deliberately wrong port must fail);
   keep held-out inputs that the porting session did not see.
3. **rust-anything is used where it fits:**
   - *whole-program black box* (`app record` / `app replay`): from Phase 2, record the
     `gmx` command line (the oracle build now produces `bin/gmx`) on tool invocations
     — `gmx grompp`, `gmx dump`, `gmx check`, `gmx energy` — and replay the Rust
     binaries against the recording. This is an independent second gate on file
     formats and CLI behaviour;
   - *Python* (`analyze`, `worth-it`, PyO3 bridge): the `gmxapi` compatibility layer
     in Phase 9;
   - *plain C externals*: only if we decide to port one (TNG is planned as FFI or a
     format reimplementation, SPECS §6).
4. The MCP server (`rust-anything mcp`) is registered in `.mcp.json` for agent
   sessions; the binary is not a build dependency and CI does not need it.

## Consequences
The acceleration for C++ comes from our own harness and the port-unit skill, not from
the tool's automation. If rust-anything gains a C++ adapter, revisit item 1 for leaf
utilities with plain-data signatures.
