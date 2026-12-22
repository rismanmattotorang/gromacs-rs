# Phase 3 execution plan: the reference engine

Status: plan of 2026-12-21. SPECS §15 defines the phase and its exit gate (C1–C3, C8,
forces T1, energies T2, NVE drift T5, the tolerance calibration report). This file orders
the work into port units and says how each one is verified. It is a plan, not a record:
`docs/parity.md` and `PORTING.toml` say what exists.

## What Phase 3 can build on

| Need | State |
|---|---|
| Run input (topology, coordinates, parameters) | `gmx-io::tpr` reads GROMACS-written files, T0. Since 2026-12-22 `gmx grompp` prepares inputs, too, byte for byte as the pinned GROMACS does; AWH and enforced rotation are open |
| Trajectory output and comparison | XTC, TRR, GRO read and write, T0 |
| Energy file, checkpoint | files read and written; energy bookkeeping open (unit 3-12) |
| PBC, RNG, units | `gmx-core`, T0 |
| Pull, AWH, rotation, swap parameters | read; runs with pulling are done, the others are refused |

## Progress (2026-12-22)

| Unit | State |
|---|---|
| 3-1, 3-2, 3-4, 3-5 | done, T0. Gate G3a is met for every reference `.tpr` |
| 3-3 | done, T0; dihedral restraints are in 3-1. Averages of restraints over several simulations are open |
| 3-6 | done |
| 3-10 | done, T0, for one thread: SETTLE, SHAKE, LINCS, virtual sites, and the constraints of a whole system together (`constr.cpp`) |
| 3-11 | done, T0, for one thread: leap-frog, velocity Verlet, SD, BD, all of temperature and pressure coupling, kinetic energy, COM removal, box deformation, virial |
| 3-7 | pair search done (exact pair set); size of the Verlet buffer done, T0 in `grompp` and, with the choice of `nstlist`, in `mdrun`; lists for perturbed atoms done |
| 3-8 | done, T0, perturbed atoms with soft cores included. Gate G3b holds for water and argon. A protein in vacuum at an energy minimum exceeds T1 by the rounding explained in F-41, as builds of GROMACS among themselves do (3-14) |
| 3-9 | done: PME for Coulomb and Lennard-Jones, plain Ewald sum, corrections. Gate G3c holds. Between two walls the cell is longer, as upstream. P3M done, its influence function T0 |
| 3-12 | done, T0: energy files, checkpoints, energy bookkeeping and output |
| 3-13 | the forces of a step (`do_force`) done, T1 against `mdrun`; the loop done for `md`, `sd`, `bd`, `md-vv` and `md-vv-avek`: 99 short runs agree with `mdrun` to rounding, 38 of them with free-energy perturbation and 13 with pulling. Systems between two walls (`pbc = xy`, `nwall = 2`) done; `grompp` accepts no other box without full periodicity. Checkpoints done, 17 runs. The command (`gmx-cli`) done for one thread: files, restarts and `-append` work both ways with `gmx mdrun`. Expanded ensembles and simulated tempering done. Pulling done, without transformation coordinates. AWH is open |
| 3-14 | done: [tolerance-calibration.md](tolerance-calibration.md), 14 systems with four builds or kernels of GROMACS and this port |

## Two oracles

1. **Function level (T0).** The shim calls one upstream function per batch, as in
   Phases 1 and 2. The scalar flavours of the bonded kernels
   (`calculateSimpleBond` with `ForcesAndVirialAndEnergy` and `ForcesNoSimd`), SETTLE,
   LINCS, SHAKE, the update functions and the PME pieces are all reachable this way.
   Target: bitwise equality, because the port keeps the operand order.
2. **Run level (T1/T2).** `gmx mdrun` of the oracle build on a `.tpr` with
   `nstfout = nstcalcenergy = 1` gives forces (TRR) and energies for whole systems. The
   oracle build uses SIMD kernels and FFTPACK, so its summation order differs from a
   scalar reference: these comparisons are T1 (forces) and T2 (energies), with tolerances
   taken from the calibration (C++ scalar-vs-SIMD, C++ run-to-run), never chosen by hand.
   Two more builds serve that calibration: `cargo xtask oracle build none` (no SIMD) and
   `cargo xtask oracle build double`, about 25 minutes each, once.

A unit is done only with a function-level differential test where one exists.

## Units, in dependency order

| # | Unit | Upstream | Crate | Verification | Size |
|---|---|---|---|---|---|
| 3-1 | Scalar bonded kernels: bonds, G96/Morse/cubic/FENE/restraint bonds, angles (harmonic, G96, linear, quartic, cross terms, Urey-Bradley), proper/improper/RB/Fourier dihedrals, restricted and CBT, CMAP, polarisation | `listed_forces/bonded.cpp`, `restcbt.cpp` | `gmx-bonded` | T0 against `calculateSimpleBond` per function type, random geometries, all PBC types, both flavours; ΣF = 0, invariances; dV/dλ | 4.6 kLOC |
| 3-2 | 1-4 pairs and listed LJ/Coulomb | `listed_forces/pairs.cpp` | `gmx-bonded` | T0 against `do_pairs` | 1.1 kLOC |
| 3-3 | Position, distance, orientation, dihedral restraints | `position_restraints.cpp`, `disre.cpp`, `orires.cpp` | `gmx-bonded` | T0 against the upstream entry points | 2.0 kLOC |
| 3-4 | Local topology: molecule blocks to global interaction lists and exclusions; `mtop` atom loops and lookups | `topology/mtop_util.cpp`, `domdec/localtopology.cpp` (serial path) | `gmx-topology` | T0 against `gmx_mtop_generate_local_top` | 2.5 kLOC |
| 3-5 | Listed-forces driver: dispatch over function types, energy groups, shift forces, virial | `listed_forces/listed_forces.cpp` | `gmx-bonded` | T0 per term against `calc_listed`; T2 for sums | 0.9 kLOC |
| 3-6 | Force-field setup: non-bonded parameter matrix, Ewald coefficients, reaction field, potential shifts, dispersion correction | `mdlib/forcerec.cpp`, `ewald/ewald_utils.cpp`, `mdlib/dispersioncorrection.cpp` | `gmx-nbnxm` | T0 on derived constants | 3 kLOC |
| 3-7 | Pair search: grid, clusters, pair list with exclusions, Verlet buffer | `nbnxm/grid.cpp`, `gridset.cpp`, `pairlist.cpp`, `mdlib/calc_verletbuf.cpp` | `gmx-nbnxm` | the pair *set* inside the cut-off equals a brute-force O(N²) search (exact); buffer size T0 against `calcVerletBufferSize` | 9 kLOC |
| 3-8 | Plain-C reference kernel: LJ (cut, shift, switch), Coulomb (RF, Ewald tabulated and analytical) | `nbnxm/kernels_reference/` | `gmx-nbnxm` | T0 against the reference kernel through the shim; T1 against `mdrun` | 2 kLOC |
| 3-9 | PME reference: B-splines, spread, solve, gather; plain Ewald; LJ-PME | `ewald/pme*.cpp` | `gmx-pme` | splines and spread T0; solve/gather T1 (FFT order); energy T2; Ewald sum as an independent check | 8 kLOC |
| 3-10 | Constraints: SETTLE, LINCS, SHAKE; virtual sites | `mdlib/settle.cpp`, `lincs.cpp`, `shake.cpp`, `vsite.cpp` | `gmx-constraints` | T0 against the upstream functions; constraint residuals; virial | 9 kLOC |
| 3-11 | Update: leap-frog, velocity Verlet, SD, BD; Berendsen, v-rescale, Nosé-Hoover; Berendsen, C-rescale, Parrinello-Rahman; COM removal | `mdlib/update.cpp`, `coupling.cpp`, `vcm.cpp` | `gmx-integrate` | T0 against the update functions (same RNG stream, rule 6); conserved quantity | 6 kLOC |
| 3-12 | Energy bookkeeping, energy file, checkpoint | `mdlib/energyoutput.cpp`, `fileio/enxio.cpp`, `checkpoint.cpp` | `gmx-io`, `gmx-integrate` | files read by `gmx energy`/`gmx check`; restart equals continuous run (C8) | 7 kLOC |
| 3-13 | `mdrun`, single rank: the step loop in upstream order (rule 5) | `mdrun/md.cpp`, `mdlib/sim_util.cpp` | `gmx-integrate`, `gmx-cli` | C1–C3: step-0 forces T1, energies T2 on every reference `.tpr`; 20-step trajectories T3; NVE drift T5 | 6 kLOC |
| 3-14 | Tolerance calibration report | — | `xtask` | measured from C++-vs-C++ runs (scalar vs SIMD, run to run), SPECS §13 | — |

About 62 kLOC of upstream code. Units 3-1 to 3-5 give all listed forces; 3-6 to 3-9 the
non-bonded forces; with 3-13 that is a first end-to-end comparison (step-0 forces) before
any dynamics exist.

## Order of execution and intermediate gates

1. **G3a, listed forces:** 3-1, 3-2, 3-4, 3-5. Gate: for every reference `.tpr`, each
   listed energy term and the listed forces equal upstream (T0 per function, T2 sums).
2. **G3b, short-range non-bonded:** 3-6, 3-7, 3-8. Gate: argon and reaction-field water
   systems: step-0 forces T1 and energies T2 against `mdrun`.
3. **G3c, long-range:** 3-9. Gate: PME water and protein systems, step-0 forces T1.
4. **G3d, dynamics:** 3-10, 3-11, 3-13. Gate: C1–C3 trajectories, NVE drift.
5. **G3e, files and restart:** 3-12, 3-3. Gate: C8.
6. 3-14 runs alongside from G3b on; its numbers replace every provisional tolerance.

## Rules that bind this phase

- Precision (rule 4): forces and coordinates `f32`; energies, virial, shift-force sums and
  dV/dλ accumulate in `f64`. Upstream accumulates some of these in `real` inside a kernel
  and converts outside; the port keeps upstream's type where a value is compared at T0 and
  says so in the unit's contract. The listed-forces driver does this for its energies and
  dV/dλ of one evaluation (one thread, one step).
- The kick/drift structure and the position of constraints and coupling stay as upstream
  (rule 5).
- No new dependency without an ADR (rule 8). The reference PME uses an in-house FFT;
  `rustfft` enters with `gmx-fft` in Phase 4 and its own ADR.
- `unsafe` is not needed in any Phase 3 crate.

## Known risks

- The calibration was made on one machine (Linux x86-64). Other processors and C libraries
  may need another look.
- Pair search is not a function-by-function port in a first pass: what must equal is the
  set of interacting pairs and the buffer, not the cluster layout. The cluster layout
  matters for Phase 4 (SIMD kernels) and is ported then.
- The reference inputs still come from the pinned GROMACS. `grompp`, `editconf`,
  `solvate`, `genion` and `pdb2gmx` are ported. The Phase 2 gate stays open for 24 hours of
  fuzzing (`cargo xtask fuzz all 86400`; short runs of all 13 targets found nothing), for
  what `grompp` refuses (AWH, enforced rotation, MiMiC and the modules with special
  forces), and for a replay with the agent tooling, which does not exist yet.
