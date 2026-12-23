# ADR 0013 — Ranks as threads behind one interface

Status: accepted (Phase 6) · Date: 2026-12-23 · Rules: SPECS §15, R6, C6

No new dependency: `std::thread` and `std::sync::mpsc`.

## Context

A run on several ranks gives each rank a part of the box, and the ranks exchange atoms,
positions, forces and sums. GROMACS does this with MPI, or with its own thread-MPI, where the
ranks are threads of one process. Real MPI needs a system library, a crate that wraps it and
more than one machine to be of use; none of that is needed to write and verify the domain
decomposition.

## Decision

- **`gmx-parallel::ranks`** has what a run needs and nothing else: `send` and `receive` by
  sender and tag, `sum` and `reduce` over all ranks, `broadcast`, `barrier`. The first and so
  far only implementation runs each rank on a thread and moves values between them without
  copies or serialization. MPI comes behind the same functions when a cluster is there; then
  the messages need a format, which is decided with it.
- **Sums are taken on rank 0 in the order of the ranks**, in double precision where they are
  numbers. The same run gives the same bits every time, whichever thread is faster. The
  result depends on the number of ranks, as upstream's does (`docs/phase6-plan.md`, 6-0).
- **An error on one rank ends all.** A rank that waits for a message looks every 5 ms whether
  another one failed. `ranks::run` returns the error of the failing rank, not those of the
  ranks that it stopped. Upstream ends the program with `MPI_Abort`; a library cannot.
- **Ranks that do not agree are told.** A rank that waits for a message of a rank that has
  ended gets an error, and a message that no rank received is an error of the run. With MPI
  the first waits for ever and the second is lost.
- **Threads within a rank** stay with `Team` (ADR 0010): each rank has its own.

## Consequences

- A message can carry any type, and a receiver that expects another one gets an error. With
  MPI the types that cross ranks will need a common form; they are few (lists of numbers).
- Ranks on one machine share its memory bus: this implementation is for correctness and for
  machines with many cores, not for the scaling gate.
