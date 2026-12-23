# ADR 0011 — Control plane with `axum`, SQLite and a process for each run

Status: accepted (Phase 4) · Date: 2026-12-23 · Rules: CLAUDE.md 8, SPECS §9

| Crate | Version | Licence | Used by | Why |
|---|---|---|---|---|
| `axum` | 0.8 | MIT | `gmx-control` | HTTP server (named in SPECS §5.2) |
| `tokio`, `tokio-stream` | 1, 0.1 | MIT | `gmx-control` | runtime of `axum`, child processes, streams (SPECS §5.2) |
| `rusqlite` | 0.37 (`bundled`) | MIT | `gmx-control` | table of jobs (SPECS §5.2); compiles SQLite, which is in the public domain |
| `blake3` | 1.8 (`pure`) | CC0-1.0 OR Apache-2.0 | `gmx-control` | names of files by content (SPECS §8) |
| `getrandom` | 0.3 | MIT OR Apache-2.0 | `gmx-control` | the token |
| `serde`, `serde_json` | 1 | MIT OR Apache-2.0 | `gmx-control` | JSON; `float_roundtrip` so that energies arrive as the same bits |
| `ureq` | 3 (no features) | MIT OR Apache-2.0 | `gmx-control::client` | small HTTP client that waits; no TLS, as it speaks to this machine only |
| `rustix` | 1.1 | as in ADR 0006 | `gmx-control`, on Unix | SIGTERM, and the lock that `mdrun` holds |
| `ratatui` | 0.30 (`crossterm`) | MIT | `gmx-tui` | terminal interface (SPECS §9.3) |

None of them is used by a crate of layers 0 to 3, which `cargo xtask check layers` enforces for
network and runtime crates.

## Decision
- **A run is a process** (`gmx mdrun` in a directory of its own) and not a thread of the server.
  A fault of either does not reach the other. A server that starts again finds runs of the one
  before it by the lock of their log, and follows them.
- **The files of a run are its events.** The server reads energies and log while they grow and
  has no other record, so a client that connects late, or after a restart, gets the same events.
  `mdrun` therefore writes each compressed frame out at once.
- **A checkpoint on request is a stop and a new start.** SIGTERM makes `mdrun` write a checkpoint
  at the next pair search, and going on from it does not change a bit. A second way into the
  program for the same purpose is not needed.
- **A fork** copies the checkpoint and what was written up to then, so that its files are those
  of one run from the start.
- **Only this machine.** The server refuses addresses that other devices can reach, since there
  is no encryption yet, and points to `ssh -L`. SPECS asks for a token beyond the loopback device
  only; here every request needs it, because on a login node other users reach that device too.
  The token and the store can be read by their owner only.
- **Other users of the machine** can connect as well. Those who have not shown the token get 32
  connections of at most 10 seconds, so that they cannot use up the files that the server may
  have open. A client first asks the server to prove that it knows the token
  (`/v1/hello/<challenge>`), since anyone can take the address while the server is down. A store
  that others can read, or with a token that they can, is refused.
- **What a run was asked for is in the table**, so that a new server goes on with it. The process
  of a run is known by the lock on its log and by its command, which names the job; the number
  of the process alone is never trusted.
- **Failures of the server do not end a run.** A shortage of files, memory or space leaves a job
  in the queue, and the end of a run is noted as soon as the table can be written, with a remark
  if its files could not be kept. One server uses a store at a time.
- **Events say what is taken back.** Going on from a checkpoint cuts the files. The server
  compares what it read last with the file and sends `cut` for energies and `again` for the log,
  so that a client has what the files have.
- Clients send files and never paths, so a request cannot reach files outside the store.

## Consequences
- `/v1/models`, `/v1/budget`, `/v1/audit` and `/mcp` come with the crates that need them
  (`gmx-ml`, `gmx-agent`, Phase 8). Until then they do not exist, and answer 404.
- Without signals (Windows) a run cannot be stopped, and the server says so.
- The speed that is shown is measured from the energies that arrive; times of tasks come with the
  log at the end of a run.
