# ADR 0010 — Threads with `rayon`, and results that do not depend on them

Status: accepted (Phase 4) · Date: 2026-12-22 · Rules: CLAUDE.md 2, 3 and 8, SPECS R6, C6

| Crate | Version | Licence | Used by | Why |
|---|---|---|---|---|
| `rayon` | 1.11 | MIT OR Apache-2.0 | `gmx-parallel` | a pool of threads that shares pieces of work, without `unsafe` code in this project |

It brings `rayon-core`, `crossbeam-deque`, `crossbeam-epoch`, `crossbeam-utils` and `either`
(all MIT OR Apache-2.0).

## Context
- GROMACS gives each thread its own pair list and its own array of forces. The order of the
  sums follows the number of threads, and so do the last bits of the forces.
- C6 asks for the same bits for 1 to N threads.
- SPECS puts `rayon` into `gmx-runtime` (L2). The kernels that need threads are in L1.

## Decision
- The crate `gmx-parallel` (L0) has one type, `Team`, that works on the pieces of a list, and
  keeps memory from one step to the next. It is the only crate that uses `rayon`.
- The code that uses it cuts its work into pieces whose number depends on the system and never
  on the team. Each piece writes to its own memory; sums over pieces are taken in their order.
  - Pair lists and forces: up to 32 parts of 256 clusters or more, each with its own forces,
    which are added block by block.
  - Spreading on the grid: slabs in x as wide as a spline reaches, first the even ones and
    then the odd ones, all on the same grid.
  - Fourier transforms, solving, gathering, SETTLE, LINCS: no sums between pieces, or sums in order.
- One thread takes the same way as many, so there is no separate mode for reproducible runs
  (`--reproducible` in the plan) and none for fast ones.

- A step runs inside `Team::enter`, which keeps idle threads awake as OpenMP does. Waking one up
  took 25 µs for each piece of work and takes 1 µs so. All threads wait before there is work:
  one that begins to wait on top of an unfinished piece would never finish it.
- Work on atoms and planes of the PME grid is given out by place (`Team::for_each_in_place`),
  so that one processor core computes the splines of a slab, spreads and gathers.

## Consequences
- Forces of large systems differ in the last bits from those of the single list of before.
  Both are T1.
- `gmx-runtime` will plan the tasks of a step (Phase 6) on top of this crate.
