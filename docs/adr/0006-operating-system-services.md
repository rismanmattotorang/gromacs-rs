# ADR 0006 — Operating system services of the program `gmx`

Status: accepted (Phase 3) · Date: 2026-12-22 · Rule: CLAUDE.md 8

| Crate | Version | Licence | Used by | Why |
|---|---|---|---|---|
| `rustix` | 1.1 (`fs`, `process`) | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | `gmx-cli`, on Unix | lock of the log file with `fcntl(F_SETLK)` |
| `signal-hook` | 0.4 (no features) | MIT OR Apache-2.0 | `gmx-cli`, on Unix | SIGINT and SIGTERM end a run with a checkpoint |

## Context
- `mdrun` locks its log file so that no other run appends to the same files. GROMACS does
  it with `fcntl`. `std::fs::File::try_lock` is `flock` on Linux, and neither kind of lock
  sees the other: `gmx mdrun` and the port, started in the same directory, both wrote to
  the same files and destroyed them.
- Queueing systems end jobs with SIGTERM. Without a handler everything since the last
  checkpoint is lost.
- The standard library has neither, and calling the C library needs `unsafe`, which only
  `gmx-oracle` may use.

## Decision
Only the program, `gmx-cli`, uses the two crates; libraries do not lock files or handle
signals. Handlers do nothing but set a flag that the step loop reads. Other systems than
Unix use the lock of the standard library and have no signals.
