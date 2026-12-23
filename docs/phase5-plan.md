# Phase 5 execution plan: graphics cards

Status: plan of 2026-12-23. SPECS §15 defines the phase and its exit gate: at least 0.95× the
speed of GROMACS on P1 and P3-h on cards of NVIDIA and AMD. **The gate needs machines with such
cards; none has been available.** Units that need no card are done first, so that a card is only
needed to run, check and tune kernels.

## What upstream does

A step with a card: the processor sorts atoms and makes the list of pairs (every 100 steps or
so); the card shortens the list, computes short-range forces, and as far as settings allow
PME, bonded forces, constraints and the update as well, so that positions stay on it between
searches. Each of these exists for CUDA, HIP and SYCL in sources of its own. The port has one
interface, `gmx-accel::Device`, and one source per kernel (SPECS §7).

## Units

| # | Unit | Upstream | Crate | Verification | Needs a card |
|---|---|---|---|---|---|
| 5-1 | Clusters of clusters and the list of pairs (**done**) | `nbnxm/grid.cpp`, `pairlist.cpp` | `gmx-nbnxm` | T0 | no |
| 5-2 | Plain kernel for this list, the reference of 5-4 (**done**) | `kernels_reference/kernel_gpu_ref.cpp` | `gmx-nbnxm` | T0 | no |
| 5-3 | `Device`, `Stream`, `Event`, `Buffer`, capability classes (**done**, on `wgpu`; the device that is the processor is Mesa's) | `gpu_utils/`, `hardware/device_management*` | `gmx-accel` | order of work on streams, transfers, errors; on the processor | no |
| 5-4 | Short-range kernel with pruning, all forms of Coulomb and Lennard-Jones interactions (**done** for the portable class; speed not measured) | `nbnxm/cuda/nbnxm_cuda_kernel.cuh` and the like | `gmx-nbnxm`, `gmx-accel` | T1 against 5-2 and `kernel_ref`; T2 between devices | to run |
| 5-5 | PME: spreading, transforms, solving, gathering (**done** for charges, all in WGSL; speed not measured) | `ewald/pme_gpu_*`, `fft/gpu_3dfft*` | `gmx-pme` | T1 against the PME of the processor | to run |
| 5-6 | Bonded forces, LINCS, SETTLE, leap-frog; positions that stay on the card (**done**, speed not measured) | `listed_forces/listed_forces_gpu*`, `mdlib/*_gpu*` | `gmx-bonded`, `gmx-constraints`, `gmx-integrate` | T1 for a step; whole runs as in Phase 3 | to run |
| 5-7 | Division of the work between processor and card (`-nb`, `-pme`, `-bonded`, `-update`) and its errors (**done**: `-nb`, `-pme`, `-bonded`, `-update` and `-gpu_id`) | `taskassignment/` | `gmx-integrate`, `gmx-cli` | the same decisions as upstream for the same input | no |
| 5-8 | Studio v1 with Mol* | — | `gmx-control`, web | SPECS §9 | no |
| 5-9 | Benchmarks P1 and P3-h (**the command is there**: `cargo xtask gpu` lists the cards, runs all tests of kernels on those of one maker and times runs with each division of the work, also next to GROMACS; docs/gpu-testing.md. Not yet run on a card) | — | `xtask` | the gate | yes |

Order: 5-8 next. `auto` stays with the processor until it is known on which cards
`gpu` is faster; upstream takes a card whenever there is one. All run on the
software device without a card (ADR 0012); speed needs one.

## Decisions to make on the first card

- The language of the kernels for the class K (D1 in SPECS): CubeCL is the first choice. It is to
  be measured against the kernel in WGSL and one by hand on the first card, with the list of 5-1 and the checks of 5-2, before
  more kernels are written. A new dependency needs a decision record.
- Which cards count for the gate, and who runs them. Rented machines are enough.
