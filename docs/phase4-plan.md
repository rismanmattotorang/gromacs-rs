# Phase 4 execution plan: performance on the CPU, and the start of Phase 5

Status: plan of 2026-12-22. SPECS §15 defines the phase and its exit gate: at least 0.97×
the speed of the production build of GROMACS on P1, bitwise reproducible forces across
thread counts (C6), and a published value of p (R10). As in
[phase3-plan.md](phase3-plan.md), this file orders the work and says how each unit is
verified; `docs/parity.md` and `PORTING.toml` say what exists.

## Where the time goes

The log of `gmx mdrun` ends with the table of times of GROMACS (`gmx_core::timing`). First
measurement, 2026-12-22: 21,087 atoms of water (TIP3P, PME, cut-offs 1.0 nm, grid spacing
0.12 nm, 2 fs, `nstlist = 20`), one thread, Intel Xeon 2.1 GHz with AVX-512. The machine
was busy with other work, so the numbers give the order of size and no more.

| Activity | Port, ms per step | Strict C++, ms per step |
|---|---:|---:|
| Pair search | 166 | 1.3 |
| Short-range forces | 107 | 8.4 |
| PME mesh | 32 | 6.1 |
| of it Fourier transforms | 22 | 4.5 |
| Constraints, update, rest | 1.3 | 0.4 |
| **Whole step** | **307** | **16.2** |

Two causes explain the first two rows. The pair list of the port is one of single atoms.
Its kernel is scalar, and without the clusters around the atoms the buffer of the list is
too short for the lifetime that the Verlet buffer allows, so that the port searches every
second step and not every twentieth. Pair clusters come first for that reason.

With units 4-1 and 4-2 (first parts) on the same day, same input and machine, again next to
other work, with the production build in the last column:

| Activity | Port | Strict C++ | Production C++ |
|---|---:|---:|---:|
| Pair search | 0.7 | 0.6 | 0.6 |
| Short-range forces | 16.5 | 9.2 | 8.9 |
| PME mesh | 19.9 | 6.7 | 3.1 |
| of it Fourier transforms | 14.1 | 5.0 | 1.3 |
| **Whole step, ms** | **38.1** | **16.9** | **13.0** |

The port with its reference kernel takes 159 ms per step under the same conditions. What is
left in the kernel: upstream shortens the list between searches (dynamic pruning), uses
vectors of 512 bits, and refines an estimate of the inverse square root.

With units 4-3 and 4-4 in the evening of the same day, on an idle machine: 23.8 ms per step
(short-range forces 16.2, spreading 2.2, gathering 1.3, Fourier transforms 1.7, solving 0.6,
pair search 0.7, constraints 0.8), and 11.2 ms for the production build of GROMACS. With
dynamic pruning, which upstream uses with the same settings here, 20.9 ms (short-range forces
12.9). GROMACS has vectors of 512 bits in its kernel and in PME; the port had 256 in both.

With threads (unit 4-6, first part), same input and machine, four cores, idle, ms per step:

| Threads | Port | Production C++ |
|---:|---:|---:|
| 1 | 19.2 | 11.3 |
| 2 | about 12 | 5.8 |
| 4 | 7.5 | 3.2 |

Large arrays that were made anew in every step took 1 ms of a step with one thread and 3 ms
with four, because the system hands them out page by page; the team of threads keeps them now.
With four threads the short-range forces take 3.9 ms, PME 2.6, SETTLE 0.5 and all that is not
yet divided 0.3.

With the kernel for vectors of 512 bits (2×MM), measured alternately with the one for 256 bits:
16.4 ms per step instead of 20.0 with one thread (short-range forces 9.2 instead of 12.7), and
6.7 instead of 7.8 with four (3.0 instead of 4.0). A square root and a division of 16 numbers
take as long as two of 8, so the gain is less than two. An estimate with one step of Newton
and Raphson, as upstream, gained no more than 3% and was left out.

On 2026-12-23, ms per step, idle machine, measured alternately:

| | 1 thread | before | C++ | 4 threads | before | C++ |
|---|---:|---:|---:|---:|---:|---:|
| Short-range forces | 8.9 | 9.0 | 7.3 | 2.8 | 2.9 | 1.9 |
| Splines and spreading | 1.2 | 1.3 | 0.75 | 0.5 | 0.9 | 0.23 |
| Fourier transforms | 1.7 | 1.7 | 1.1 | 0.64 | 0.83 | 0.36 |
| Solving | 0.23 | 0.68 | 0.13 | 0.07 | 0.27 | 0.04 |
| Gathering | 1.4 | 1.4 | 0.57 | 0.50 | 0.55 | 0.18 |
| Constraints | 0.44 | 0.94 | 0.12 | 0.25 | 0.46 | 0.03 |
| **Whole step** | **15.0** | **16.2** | **11.3** | **5.3** | **6.5** | **3.3** |

Splines, the solver and SETTLE work on several atoms, grid points or molecules at a time, with
the same operations for each as before: splines and SETTLE stay T0. The team of threads stays
awake during a step, and atoms are sorted by slabs of the grid (ADR 0010).

With `cargo xtask bench`, which runs both programs in turn and takes the fastest of three runs.
GROMACS runs with one rank and with one rank per core, and the faster one counts. The systems are
the water above (21,087 atoms) and a small protein in water (4,684 atoms, bonds to hydrogen
constrained). 2026-12-23, Intel Xeon 2.1 GHz with AVX-512, four cores:

| System | Threads | Port, ms per step | Production C++ | Speed | p |
|---|---:|---:|---:|---:|---:|
| water | 1 | 15.6 | 11.7 | 0.75× | 0.93 |
| water | 2 | 9.1 | 6.2 | 0.69× | 0.92 |
| water | 4 | 5.2 | 3.1 | 0.60× | 0.91 |
| protein | 1 | 3.68 | 3.00 | 0.81× | 0.92 |
| protein | 4 | 1.93 | 0.97 | 0.50× | 0.91 |

p is the share of the time of GROMACS in arithmetic that the port can at best equal (forces, mesh,
virtual sites, update, constraints, kinetic energy). With p between 0.91 and 0.93, a program that
needed no time for all the rest would be at most 1.10 times as fast, so on one machine without a
graphics card a claim beyond that is ruled out (R10). P1 to P3 themselves have not been run: their
input files are published by the Max Planck Institute for Multidisciplinary Sciences and are
expected in `target/bench/systems`.

Later that day LINCS was divided among the threads, by groups of constraints that share no atom,
and bonded forces were put next to the short-range ones. In the two systems above this changes
nothing that can be measured (protein, four threads: 1.32 instead of 1.34 ms per step in one
measurement; water, which has neither: the same): both have few atoms with bonds. A system with
many constraints or bonds, such as a membrane, has not been measured.

## Units

| # | Unit | Upstream | Crate | Verification |
|---|---|---|---|---|
| 4-0 | Table of times; production build of the oracle (`cargo xtask oracle build production`) | `timing/wallcycle.cpp`, `gmxlib/nrnb.cpp` (`print_perf`) | `gmx-core`, `xtask` | format of the table; **done** |
| 4-1 | Grid of clusters and cluster pair list, 4×4 first, then 4×8 and 2×(4+4); exclusions; pruning (**done**) | `nbnxm/grid.cpp`, `gridset.cpp`, `pairlist.cpp`, `atomdata.cpp`, `boundingbox*.h` | `gmx-nbnxm` | order of atoms and lists T0 against upstream; the pairs inside the cut-off equal those of the search by atoms |
| 4-2 | Vector kernels 4×M and 2×MM for every electrostatics and Lennard-Jones form; energy groups; pruning kernel (**done**) | `nbnxm/simd_*.h`, `kernels_simd_*` | `gmx-simd`, `gmx-nbnxm` | T1 against the reference kernel, which is T0; whole runs against `gmx mdrun`; mutation check |
| 4-3 | Fourier transforms: `rustfft` behind `gmx-fft`, ADR 0009 (**done**) | `fft/fft5d.cpp` (serial) | `gmx-fft`, `gmx-pme` | T1 against the transforms of Phase 3, which stay as reference |
| 4-4 | Vector code for spreading, solving and gathering (**done** for spreading and gathering, with code that the compiler turns into vectors, and for the solver) | `ewald/pme_spread.cpp`, `pme_solve.cpp`, `pme_gather.cpp`, `pme_simd4.h` | `gmx-simd`, `gmx-pme` | T1 against Phase 3 |
| 4-5 | Vector code for bonds, angles, dihedrals; LINCS, SETTLE (**done** for SETTLE) | `listed_forces/bonded.cpp`, `mdlib/lincs.cpp`, `settle.cpp` | `gmx-simd`, `gmx-bonded`, `gmx-constraints` | T1 against Phase 3; residuals of constraints |
| 4-6 | Threads: tasks of a step, balanced pair lists, force buffers, reductions; `-ntomp`; always reproducible, ADR 0010 (**done** for pair lists, short-range forces, PME, SETTLE and LINCS; bonded forces run on one thread while the others work on short-range forces; open: update) | `nbnxm/pairlist.cpp` (balancing), `mdlib/threaded_force_reduction`, `mdlib/lincs.cpp` | `gmx-parallel` | C6: the same bits for 1 to N threads |
| 4-7 | Benchmarks P0, P1–P3 as `cargo xtask bench`; value of p (command **done**; the input files of P1 to P3 are missing) | — | `xtask` | an idle machine; the build is named |
| 4-8 | Control plane v1 and terminal interface, ADR 0011 (**done**) | — | `gmx-control`, `gmx-tui` | SPECS §9; runs that are stopped, branched and followed give the same bits |

Order: 4-1 and 4-2 together (nine tenths of the time), then 4-3 and 4-4, then 4-6, then
4-5. 4-7 runs after every unit; 4-8 does not depend on the others.

## Rules that bind this phase

- The reference engine of Phase 3 stays, as the scalar path and the oracle of every fast
  one. A fast path is chosen in one place and can be switched off (`GMX_DISABLE_SIMD_KERNELS`
  as upstream).
- `unsafe` only in `gmx-simd`, with a `// SAFETY:` comment and the approval of a person. The
  safe interface of `pulp` comes first.
- A comparison of speed names the build of GROMACS, the processor, and the commit. Numbers
  from a busy machine are marked as such.

## How Phase 5 starts

1. **Decide the kernel language again** (SPECS D1): the pair kernel for clusters of 8×8×8
   in CubeCL against the same kernel in CUDA, on one NVIDIA and one AMD card. CubeCL stays
   if it reaches 0.95× of the C++ kernel. This needs machines with such cards; neither the
   development machine nor CI has one.
2. **List for GPUs:** the super-cluster layout of `pairlist.cpp` on top of unit 4-1, T0.
   This and the CPU reference of the GPU kernel (`kernel_gpu_ref`) need no card.
3. **`gmx-accel`:** the `Device` trait with a device for the CPU, so that everything but the
   speed can be tested without a card.
4. **Short-range forces on the card**, then PME, then bonded forces, then update and
   constraints: each step gives a usable program, as in the history of GROMACS.
5. Studio v1 and Mol\* build on the control plane of unit 4-8.
