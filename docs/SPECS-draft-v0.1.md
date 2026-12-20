# gromacs-rs — Technical Specification

| | |
|---|---|
| **Document status** | Draft v0.1 — for review by the gromacs-rs core team |
| **Baseline analysed** | `github.com/gromacs/gromacs`, `main` @ `05a553da` (1 Dec 2026), development version 2028.0, LGPL-2.1 |
| **Target** | A Rust re-implementation of the GROMACS MD engine, preparation tools and analysis stack |
| **Porting method** | AI-assisted port (Claude Fable / Claude Opus) under a differential-validation harness (§9–§11) |

---

## 0. Executive summary

GROMACS is ~1.0 M lines of C++/CUDA/SYCL/HIP/OpenCL in `src/gromacs`, organised as ~50 modules. Performance comes from five things: (1) the **NBNXM** cluster-pair non-bonded algorithm with SIMD and GPU kernels, (2) **PME** with a separate-rank / GPU path, (3) **neutral-territory domain decomposition** with dynamic load balancing, (4) a **GPU-resident step** (update, constraints, force reduction, halo exchange without host round-trips), and (5) a large body of validation (unit tests, regression tests, physical validation).

gromacs-rs does **not** try to beat GROMACS by rewriting its algorithms from scratch. It keeps the algorithms and numerical contracts and changes the *engineering substrate*:

1. **Memory- and thread-safety by construction** for the ~330 files that still use raw `snew/sfree/malloc`, the ~160 using `reinterpret_cast`, and the ~70 with hand-rolled threading.
2. **One GPU kernel source** instead of the current four (CUDA, HIP, SYCL, OpenCL) that duplicate every nonbonded/PME/update kernel.
3. **A task-graph runtime** that replaces the hand-ordered `do_force()` / `md.cpp` control flow (≈2.7 k + 2.2 k lines) and subsumes today's two simulators (`LegacySimulator`, `ModularSimulator`).
4. **A typed, versioned, signed state & model interface** for machine-learned interatomic potentials (MLIPs) and agents, replacing the Torch-only `NNPot` hook and the MPI-global `gmxapi` surface.
5. **Hermetic builds and a verifiable supply chain** (Cargo, vendored crates, SBOM) in place of a CMake build with ~70 options and ~15 vendored external libraries.

**What stays in C/C++ (§5):** vendor GPU libraries (cuFFT/cuFFTMp, NVSHMEM, rocFFT, oneMKL), MPI implementations, the PLUMED/Colvars plug-in ecosystem, libtorch, and (initially) the hand-tuned SIMD nonbonded micro-kernels until Rust matches them in CI. Everything else is a porting target.

**Non-negotiable acceptance criterion:** on the benchmark pipelines in §11, gromacs-rs must (a) reproduce GROMACS observables within published tolerances, (b) match or exceed GROMACS throughput (ns/day) on the same hardware, and (c) pass the physical-validation suite.

---

## 1. Source-level architecture of GROMACS (what we are porting)

### 1.1 Module inventory

Size = C/C++/CUDA/header LOC from `src/gromacs/<module>` at the analysed commit.

| Module | LOC | Role | Port class |
|---|---:|---|---|
| `nbnxm` | 74.8 k | Verlet cluster-pair lists, grid search, SIMD (4xM, 2xMM) / reference / CUDA / HIP / SYCL / OpenCL non-bonded kernels, free-energy (`nbfe`) kernels, pair-list pruning, dynamic pruning, benchmark harness | **Rewrite (core)** |
| `mdlib` | 64.5 k | Force driver glue, update/leap-frog, LINCS/SETTLE/SHAKE, virtual sites, coupling, energy output, GPU update-constrain, GPU force reduction, CUDA/SYCL graphs (`mdgraph_gpu`), checkpoint handling | **Rewrite (core)** |
| `gmxana` | 64.4 k | The ~100 legacy `gmx` analysis tools (rms, rdf, hbond, msd, covar, …) | Port gradually; Python/Rust analysis API first |
| `fileio` | 59.7 k | TPR, TRR, XTC, TNG, H5MD, GRO, PDB, mmCIF, CPT, EDR, XVG, MRC, … + vendored XDR, TNG, molfile | **Rewrite** (high safety value) |
| `linearalgebra` | 50.3 k | Eigensolvers, sparse/dense LA (mostly LAPACK/ARPACK-derived) | Replace with `faer` / `nalgebra`; keep BLAS/LAPACK FFI as fallback |
| `gmxpreprocess` | 49.0 k | `grompp`, `pdb2gmx`, `solvate`, `genion`, `insert-molecules`, topology & `.mdp` parsing | **Rewrite** (parser-heavy; strong Rust fit) |
| `simd` | 42.1 k | Portable SIMD abstraction with backends: SSE2, SSE4.1, AVX, AVX2 (128/256), AVX-512, NEON/ASIMD, SVE, VSX, reference | Replace with `core::simd` / `pulp` / arch intrinsics |
| `selection` | 41.2 k | Flex/bison-derived selection language, `gmx select` | Rewrite with `winnow`/`pest`; low priority |
| `ewald` | 36.9 k | PME (CPU + GPU: CUDA, HIP, SYCL, OpenCL), spread / solve / gather, Ewald, LJ-PME, long-range correction | **Rewrite (core)** |
| `utility` | 35.0 k | Containers, `ArrayRef`, logging, exceptions, allocators, MPI wrappers | Replaced by Rust std + crates |
| `applied_forces` | 33.1 k | AWH, Colvars, PLUMED, density fitting, electric field, QM/MM (CP2K), **NNPot** (TorchScript) | Port AWH/E-field/density fitting; FFI for PLUMED/Colvars/Torch |
| `domdec` | 30.4 k | Neutral-territory DD, DLB, halo exchange (CPU + GPU, fused GPU halo), reverse topology, ga2la hash map, vsite/constraint comm | **Rewrite (core)** |
| `trajectoryanalysis`, `analysisdata`, `correlationfunctions`, `coordinateio`, `energyanalysis`, `options`, `commandline`, `onlinehelp`, `tools` | ~100 k combined | Analysis framework, CLI machinery, option system, `gmx check/trjconv/trjcat/eneconv/…` | Port in later phases; `clap` for CLI |
| `mdrun` | 19.9 k | `runner.cpp` (3.1 k lines), `md.cpp` (2.2 k lines), minimiser, rerun, TPI, replica exchange, `SimulatorBuilder`, `ISimulator` | **Rewrite (core)** |
| `mdtypes` | 18.8 k | `t_inputrec`, `t_state`, `t_forcerec`, `t_mdatoms`, `ForceBuffers`, `IForceProvider`, `StatePropagatorDataGpu`, `SimulationWorkload` | **Rewrite** as typed Rust structs |
| `modularsimulator` | 17.7 k | Element-based simulator (propagators, thermostats, barostats incl. MTTK, trajectory elements, signallers) | Becomes the *only* simulator in Rust (§4.4) |
| `gpu_utils` | 17.5 k | Device streams/events/buffers, `GpuEventSynchronizer`, pinned allocators, NVSHMEM manager, OpenCL JIT cache | **Rewrite** behind a `Device` trait |
| `listed_forces` | 16.1 k | Bonds, angles, dihedrals, UB, CMAP, pairs, restraints (pos/dist/orientation), CPU SIMD + GPU kernels | **Rewrite** |
| `topology`, `pbcutil`, `math`, `tables`, `random` | ~40 k | Topology data, PBC, vector math, interpolation tables, Threefry/ReplicaExchange RNG | **Rewrite**; RNG must be bit-compatible (Threefry2x64 + `uniform_real` conventions) |
| `fft` | 12.1 k | FFTW/MKL/fftpack CPU backends; cuFFT, cuFFTMp, heFFTe, rocFFT, VkFFT, oneMKL, bbFFT GPU backends | Trait + FFI (§5) |
| `pulling` | 10.3 k | Pull code (umbrella, constraint, flat-bottom, AWH link, rotation) | **Rewrite** |
| `hardware`, `taskassignment`, `timing`, `imd`, `swap`, `mimic`, `restraint`, `essentialdynamics`, `fmm`, `serialization` | ~35 k | Hardware detection (hwloc), GPU/PME task assignment, cycle counters, IMD, computational electrophysiology, MiMiC QM/MM, ED sampling, FMM, KVT serialization | Port, in this order: hardware → taskassignment → timing; others defer |

Top-level: `api/` holds `gmxapi` (C++ API for Python, MPI-aware), `nblib` (stand-alone non-bonded library, with its own tests/samples), and `legacy` (installed public headers). `python_packaging/` holds the `gmxapi` Python wheel and a sample restraint plug-in. `src/external/` vendors `boost`, `clFFT`, `colvars`, `fftpack`, `googletest`, `lepton`, `lmfit`, `mmcif-dict-suite`, `muparser`, `plumed`, `rpc_xdr`, `scope_guard`, `sz3`, `thread_mpi`, `tinyxml2`, `tng_io`, `vkfft`, `vmd_molfile`.

### 1.2 Execution architecture of one MD step

```
gmx mdrun  (programs/mdrun/mdrun.cpp → legacymdrunoptions → runner.cpp)
 │  hardware detect (hwloc) → thread-MPI/MPI → GPU/PME task assignment
 │  SimulationContext, MDModules (IForceProvider plug-ins: E-field, AWH, Colvars, PLUMED, NNPot, QM/MM)
 ▼
SimulatorBuilder → LegacySimulator::run()  or  ModularSimulator (opt-in, subset of features)
 │   md.cpp : do_md()                    minimize.cpp   rerun.cpp   tpi.cpp   replicaexchange.cpp
 ▼
do_force()  [mdlib/sim_util.cpp, ~2.7 k lines]
 ├─ DD repartition (every nstlist steps) → NBNXM grid search, pair-list build (CPU) + dynamic pruning (GPU)
 ├─ launch GPU: coordinates H2D / halo exchange → NB kernel, PME spread/FFT/solve/gather, bonded kernels
 ├─ CPU: bonded, free-energy kernel, special forces (IForceProvider: pull, E-field, AWH, NNPot, …)
 ├─ CPU PME (or separate PME ranks, MPMD) with SIMD spline/spread/gather
 ├─ force reduction (CPU threaded buffers or GPU `GpuForceReduction`), virial, energy
 └─ [GPU-resident]: update (leap-frog / SD), LINCS, SETTLE, vsite spread — all on device, with
       CUDA / SYCL graph capture (`mdgraph_gpu`) to cut launch latency
 ▼
update / constraints / coupling (T: v-rescale, NH, Berendsen, Andersen; P: C-rescale, PR, MTTK, Berendsen)
 ▼
trajectory & energy output (TRR/XTC/TNG/H5MD/EDR/CPT), checkpoints, signals, SIGTERM handling, reset-counters
```

Key architectural facts relevant to the port:

* **Work is partitioned by locality, not by device.** `SimulationWorkload`, `StepWorkload` and `DomainLifetimeWorkload` encode "what runs where this step". This is effectively a hand-written scheduler and the best candidate for replacement by an explicit task graph (§4.4).
* **Two-level nonbonded design.** NBNXM builds i-clusters of 4 (CPU, SIMD 4xM/2xMM) or 8 (GPU) atoms; the pair list is the source of truth for CPU and GPU kernels, so the data layout (`Grid`, `GridSet`, `PairlistSet`, `nbnxn_atomdata_t`) must be ported *before* any kernel.
* **PME is a separate subsystem with its own comm and DD.** It can run on dedicated ranks (MPMD), on GPU in-rank, or with distributed 3D FFT (cuFFTMp, heFFTe, distributed rocFFT).
* **GPU feature matrix is large:** CUDA, HIP, SYCL (oneAPI / AdaptiveCpp), OpenCL (legacy) × NB, NBFE, PME, listed forces, update, LINCS, SETTLE, vsite, SD, force reduction, halo exchange, mdgraph. Four code paths per feature is the dominant maintenance cost.
* **Mixed precision is the default** (`GMX_DOUBLE=OFF`): single-precision forces with double accumulation in sensitive places (virial, energies, constraint, shift forces). `docs/user-guide/floating-point.rst` is normative.
* **Build-time variability** (`GMX_SIMD`, `GMX_GPU={CUDA,HIP,SYCL,OpenCL}`, `GMX_MPI`/thread-MPI, `GMX_FFT_LIBRARY`, `GMX_USE_*`) leaks into code via `#if`; in Rust this becomes Cargo features + runtime dispatch.
* **Test assets** are first-class: unit tests with XML reference data (`src/testutils/refdata`), `mdrun` module tests, `simulationdatabase`, external *regressiontests* package, and `tests/physicalvalidation` (integrator, ensemble, kinetic-MB tests across ~20 water/argon systems).

### 1.3 Observed code-health indicators (grep census of `src/gromacs`)

| Pattern | Files | Implication for Rust |
|---|---:|---|
| `snew`/`sfree`/`malloc` | ~334 | Ownership/`Vec`/arena types remove an entire bug class |
| `reinterpret_cast` | ~163 | Typed views (`bytemuck`, `zerocopy`) |
| `memcpy` | ~33 | Slices / `copy_from_slice` |
| manual threading (`omp parallel`, `std::mutex`) | ~67 | `rayon` + `Send/Sync` proofs; no data races |
| raw MPI calls | ~76 | Typed MPI wrapper with checked buffers |
| inline asm / intrinsics | ~49 | `core::arch` behind safe SIMD wrapper; `unsafe` isolated |

---

## 2. Design goals and measurable targets

| Goal | Concrete, testable requirement | Primary mechanism |
|---|---|---|
| **Higher performance** | ≥ 1.0× GROMACS ns/day on every benchmark in §11 at Phase 3 exit; ≥ 1.15× on GPU-resident and multi-GPU cases at Phase 5 exit | Single-source GPU kernels, task graph with explicit overlap, fused kernels, allocation-free hot loops |
| **CPU- and GPU-ready** | Runs correctly on x86-64 (AVX2, AVX-512), AArch64 (NEON, SVE), and NVIDIA + AMD GPUs from day one; Intel/Vulkan via the same backend trait | `Device` trait; runtime SIMD dispatch; CubeCL/cuda-oxide/HIP backends (§4.5) |
| **Scalable** | Strong-scaling efficiency within 5 % of GROMACS for benchPEP up to 64 GPUs; weak scaling ≥ 90 % | Port NT-DD + DLB faithfully; GPU-aware MPI / NVSHMEM; decoupled PME/ML domain layer |
| **Secure** | Zero `unsafe` outside designated crates; no memory-safety CVE class; all input parsers fuzzed ≥ 24 h per release; reproducible, signed builds with SBOM | Rust ownership, `#![forbid(unsafe_code)]` in ≥ 85 % of crates, `cargo-fuzz`, `cargo-vet`/`cargo-deny` |
| **Agentic-ready** | Every simulation is drivable through a typed, schema-described API (gRPC + MCP + Python) with resumable state, structured provenance, and resource budgets | `gmx-agent` crate (§7) |
| **Foundation-model-ready** | Load any exported MLIP (MACE, UMA, AIMNet2, NequIP, Allegro, DeePMD, Orb) as a force provider, in pure MLIP, ML/MM (ligand in MLIP, rest in MM) and ΔML modes, domain-decomposed across GPUs | `gmx-ml` crate with `MlPotential` trait; ONNX/TensorRT/AOTInductor/Torch backends (§7) |

---

## 3. Where Rust gives the largest improvement

Ranked by expected value = (risk removed + performance headroom + maintenance savings) ÷ porting effort.

### 3.1 File I/O and parsers (highest safety value, lowest risk)
`fileio` (59.7 k LOC), `gmxpreprocess` topology/`.mdp`/`.itp` parsing, selection language, vendored XDR/TNG/molfile. These parse untrusted external files with C-style buffers.
* Use `nom`/`winnow` combinators; `zerocopy` for binary layouts; `memmap2` for TRR/XTC/TNG random access.
* Streaming, `async`-capable trajectory readers for analysis at scale; Parquet/Zarr/H5MD-2 exporters for ML pipelines.
* Mandatory `cargo-fuzz` targets: TPR, TRR, XTC, TNG, CPT, EDR, GRO, PDB, mmCIF, TOP/ITP, MDP.
* Format compatibility is **bit-exact** for write (TPR/TRR/XTC/EDR/CPT) so GROMACS can read gromacs-rs outputs and vice versa.

### 3.2 Safe, single-source GPU programming (largest maintenance saving)
GROMACS carries parallel implementations in `.cu`, `*_hip.cpp`, `*_sycl.cpp`, `.clh` for: NBNXM (+FE kernels), PME spline/spread/solve/gather, bonded, SETTLE, LINCS, leap-frog, SD, vsite, force reduction and halo exchange. Rust options (state as of Sep 2026):
* **cuda-oxide** (NVlabs, early alpha, nightly-pinned) and **cutile-rs** (stable Rust 1.89+, CUDA 13.3): native Rust → PTX for NVIDIA.
* **CubeCL** (`#[cube]` DSL → CUDA / ROCm-HIP / WGSL), **wgpu**, **rust-gpu** (SPIR-V) for portability.
* **cudarc** for host-side CUDA driver/NVRTC/cuBLAS/cuFFT bindings.

Decision (see §4.5): kernels are written **once** in a restricted Rust kernel subset behind our own `gmx-kernel` macro layer; backends are CubeCL (CUDA+HIP+WGSL) first, with a `cuda-oxide` fast-path for NVIDIA hot kernels once it leaves alpha. Hand-written CUDA/HIP C++ is allowed **only** as a fallback `--cfg gmx_vendor_kernel` for kernels where Rust is >5 % slower (initially expected: NB prune and PME spread on Hopper/Blackwell).

### 3.3 Concurrency: data-race freedom in the force pipeline
`ThreadedForceBuffer`, bonded threading, OpenMP reductions of per-thread force buffers, thread-MPI, and DD halo buffers are historically the source of subtle bugs. In Rust: `rayon` scopes with disjoint `&mut [T]` splits (`split_at_mut`, `chunks_mut`), `crossbeam` for the thread-MPI replacement, and typed `Send/Sync` boundaries. Force-buffer reductions become `par_chunks_mut` + `reduce` with deterministic ordering available as a mode (`--reproducible`).

### 3.4 Task-graph runtime replacing hand-ordered step logic
`do_force()` and `do_md()` encode dependencies implicitly via event synchronisers (`GpuEventSynchronizer`), flags (`StepWorkload`), and ordering. A static DAG per `(step-type, nstlist-phase, workload)` with typed resources (`Coords`, `Forces`, `Virial`, `Pairlist`, `Grid`) makes overlap, GPU graph capture, and verification explicit and lets the scheduler prove "no read of Forces before the reduction". Rust's ownership model maps well: a task *consumes* a `&mut` resource token.

### 3.5 Type-safe physical quantities and numerics
Units (`nm`, `ps`, `kJ/mol`, `e`) as newtype wrappers in debug builds (zero-cost in release); precision as a generic parameter `Real: Float` (f32/f64/mixed policy struct) replacing the global `real` + `GMX_DOUBLE`. Const-generic cluster sizes (`NbnxmGeometry<const I: usize, const J: usize>`) replace the template/macros combinatorics in `nbnxm/kernels_simd_*` and `kernel_file_generator`.

### 3.5b Portable CPU SIMD
Replace ~42 k LOC of `simd` backends with `core::simd` (nightly) / `pulp` / `wide` plus `std::arch` in a single `gmx-simd` crate with runtime ISA dispatch (`multiversion`-style) — removing the compile-time `GMX_SIMD` build matrix and permitting a single binary to run on AVX2, AVX-512, NEON, and SVE.

### 3.6 Build, supply chain and reproducibility
Cargo workspace replaces CMake (≈ 70 `GMX_*` options, ~60 `cmake/*.cmake` modules, vendored libs). Benefits: hermetic builds, `cargo vendor`, `cargo-deny`, SBOM (CycloneDX), reproducible builds, simple cross-compilation, WASM target for the analysis/I-O crates.

### 3.7 Programmatic API and agent surface
`gmxapi` is MPI-global, C++-ABI-fragile, built through pybind11 and a separate wheel. A Rust core exposes: a stable C ABI (`cbindgen`), PyO3 bindings (zero-copy NumPy/DLPack), gRPC/Protobuf service, and an MCP server (§7).

### 3.8 Things Rust will **not** speed up (set expectations)
The NBNXM inner loop, PME FFT, and halo-exchange bandwidth are memory/latency-bound and already heavily tuned. Rust yields *parity* there; the gain is correctness, portability and maintainability. Performance wins come from the runtime (§3.4), fusion, graph capture, and better overlap—not from the language.

---

## 4. Target architecture

### 4.1 Workspace layout

```
gromacs-rs/
├─ crates/
│  ├─ gmx-core        units, Real/precision policy, vectors, boxes, PBC, errors, RNG (Threefry2x64 compat)
│  ├─ gmx-topology    atoms, molecules, force-field tables, exclusions, reverse topology
│  ├─ gmx-io          TPR/TRR/XTC/TNG/H5MD/GRO/PDB/mmCIF/CPT/EDR/XVG/MRC + fuzz targets
│  ├─ gmx-simd        runtime-dispatched SIMD (AVX2/AVX-512/NEON/SVE) + scalar reference
│  ├─ gmx-device      Device/Stream/Event/Buffer traits; backends: cpu, cuda, hip, wgpu, (sycl-ffi)
│  ├─ gmx-kernel      single-source kernel macros + vendor-kernel escape hatch
│  ├─ gmx-nbnxm       grid, pairlist, atom data, CPU SIMD kernels, GPU kernels, FE kernels
│  ├─ gmx-pme         spline/spread/solve/gather (CPU+GPU), Ewald, LJ-PME; FFT trait
│  ├─ gmx-fft         trait + backends: rustfft/FFTW-ffi/MKL-ffi (CPU), cuFFT/cuFFTMp/rocFFT/VkFFT (GPU)
│  ├─ gmx-bonded      listed interactions + restraints (CPU SIMD + GPU)
│  ├─ gmx-constraints LINCS, SETTLE, SHAKE, vsites (CPU + GPU)
│  ├─ gmx-integrate   leap-frog, md-vv, SD/BD, thermostats, barostats (incl. MTTK), MTS
│  ├─ gmx-domdec      NT-DD, DLB, halo exchange, GPU-aware comm, NVSHMEM/NCCL bindings
│  ├─ gmx-comm        typed MPI wrapper + intra-node thread comm (thread-MPI replacement)
│  ├─ gmx-runtime     task graph, scheduler, workload planner, hardware/task assignment
│  ├─ gmx-forces      ForceProvider trait: pull, AWH, E-field, density fitting, QM/MM, ML
│  ├─ gmx-ml          MlPotential trait, model loaders, ML/MM embedding, ML-DD
│  ├─ gmx-prep        grompp, pdb2gmx, solvate, genion, insert-molecules
│  ├─ gmx-analysis    trajectory analysis framework + ported tools
│  ├─ gmx-agent       schema, gRPC, MCP server, provenance, policy engine
│  ├─ gmx-ffi         C ABI (cbindgen), legacy-C++ adapters (PLUMED, Colvars, libtorch, cuFFTMp)
│  ├─ gmx-py          PyO3 bindings
│  └─ gmx-cli         `gmx` multiplexer (clap) with GROMACS-compatible subcommands/flags
├─ tests/  { unit, refdata, regression, physval, bench, fuzz }
├─ xtask/  build/bench/validate orchestration
└─ third_party/ (vendored, audited)  gromacs-c++ (pinned submodule used as oracle)
```

### 4.2 Core data model
* `State { x, v, box, cg_state, lambda, thermostat_xi, barostat_vir… }` as plain-old-data SoA slabs (`AlignedVec<[f32;3]>` / SoA `x,y,z`) with `bytemuck::Pod`.
* `Grid`/`GridSet` and `PairlistSet` ported structurally 1:1 first (for diffability against C++), optimised after validation.
* Device-resident mirror `DeviceState` owning buffers; `StatePropagatorData` equivalent decides host/device authority per step phase.
* `Precision` policy struct `{ pos: f32, force: f32, acc: f64, virial: f64, constraint: f64 }` with presets `Mixed` (default), `Double`, `Single`.

### 4.3 Forces as plug-ins
`trait ForceProvider { fn compute(&mut self, ctx: &StepContext, f: &mut ForceOut) -> Result<Energies>; fn requirements(&self) -> Requirements; fn state(&self) -> ProviderState }`
Built-in: pull, AWH, E-field, density fitting, FE perturbation, position restraints. FFI-adapted: PLUMED, Colvars (stay C++), CP2K QM/MM. Native: ML potentials (§7). `Requirements` declares atoms needed, halo, GPU-residence and cadence so the planner can schedule it.

### 4.4 One simulator: task-graph "ModularSimulator-first"
GROMACS has `LegacySimulator` (feature-complete) and `ModularSimulator` (clean, partial). gromacs-rs implements the *Modular* design (propagator / thermostat / barostat / trajectory elements, signallers) as the sole simulator, compiled to a per-phase DAG. Legacy-only features (TPI, normal modes, rerun, REMD, EM variants, shell FC, MiMiC) are separate `Runner` implementations over the same element library. Parity matrix is tracked in `docs/parity.md` (§10).

### 4.5 Device abstraction and GPU strategy
```rust
trait Device { type Buf<T>; type Stream; type Event;
  fn alloc<T: Pod>(&self, n: usize, kind: MemKind) -> Self::Buf<T>;
  fn launch<K: Kernel>(&self, s: &Self::Stream, k: K, grid: Grid, args: K::Args) -> Self::Event;
  fn record(&self, s: &Self::Stream) -> Self::Event;  fn wait(&self, s: &Self::Stream, e: &Self::Event);
  fn graph_capture<R>(&self, s: &Self::Stream, f: impl FnOnce() -> R) -> (R, Self::Graph); }
```
* Backends in priority order: **CUDA** (cudarc + cuda-oxide/CubeCL), **HIP/ROCm** (CubeCL + hip bindings), **CPU** (rayon+SIMD, doubles as correctness oracle), **wgpu/Vulkan** (portable, Intel/Apple), **SYCL** via FFI only if Intel PVC performance requires it.
* GPU-resident step (update, constraints, vsites, force reduction) is Phase 4; CUDA/HIP graph capture (`mdgraph`) is Phase 5.
* **Risk control:** kernel parity is checked against the C++ kernels using NBNXM `nonbonded_bench` and PME unit tests before any kernel is declared done.

### 4.6 Parallelism and communication
* Intra-node: `gmx-comm` thread ranks (thread-MPI semantics) so single-node runs need no MPI; NUMA pinning via `hwloc` (FFI) with a pure-Rust fallback.
* Inter-node: `mpi` crate (FFI to system MPI), GPU-aware MPI, NCCL/RCCL and NVSHMEM bindings.
* NT-DD with DLB ported structurally; PME on separate ranks retained (MPMD); distributed 3D FFT via cuFFTMp/heFFTe FFI.

---

## 5. Components that should stay in C/C++ (or remain foreign code)

"Stay" means: not rewritten in Rust; consumed through a narrow, audited FFI boundary in `gmx-ffi` with the C code sandboxed behind a trait so that it can be swapped later.

| Component | Why it stays | Boundary / mitigation | Revisit when |
|---|---|---|---|
| **Vendor GPU math & comm libraries**: cuFFT, cuFFTMp, NVSHMEM, NCCL, rocFFT/RCCL, oneMKL, heFFTe, VkFFT, clFFT | Closed-source or vendor-tuned; no credible Rust equivalent; PME performance and multi-GPU scaling depend on them | `gmx-fft`/`gmx-comm` traits; `bindgen`+safe wrappers; runtime `dlopen` so binaries run without them | A pure-Rust distributed 3D FFT matches cuFFTMp within 5 % |
| **MPI implementations** (OpenMPI, MPICH, Cray MPICH, Intel MPI) and GPU-aware MPI | Site-specific, tuned for interconnects | `mpi` crate / custom thin binding; never reimplemented | Never |
| **CUDA/HIP/Level-Zero drivers, NVRTC, ROCm runtime** | OS/vendor-supplied | cudarc / hip bindings | Never |
| **PLUMED** (`applied_forces/plumed`, `src/external/plumed`) | Large, community-maintained C++ with its own plug-in ecosystem and user input language | Stable C ABI via PLUMED's own interface; kept as optional plug-in process or `dlopen` | Only if upstream ships a Rust/C-ABI core |
| **Colvars** (`src/external/colvars`) | Same: large C++ codebase shared with NAMD/LAMMPS, own expression engine | `ColvarProxy` adapter over C ABI | Same |
| **libtorch / TorchScript runtime** (NNPot) | Many foundation models ship as TorchScript/AOTInductor; no feasible reimplementation | `MlBackend::Torch` via `tch`/C-ABI shim; **also** ONNX Runtime, TensorRT, and native Rust (`burn`/`candle`) backends | Native backends cover top models at equal speed |
| **CP2K / MiMiC QM engines** | External scientific codes | Process-level or C-API coupling | Never |
| **BLAS/LAPACK/ARPACK-class dense eigensolvers** used by normal modes/covar | Decades-tuned, vendor-optimised (MKL, OpenBLAS) | `faer` for new code; FFI to LAPACK for large cases | `faer` parity on target sizes |
| **FFTW / MKL CPU FFT** | Best-in-class planners and AVX-512 code | `FftBackend` trait; `rustfft` as default pure-Rust fallback | `rustfft`/`realfft` within 10 % for PME grid sizes |
| **hwloc** | Portable NUMA/topology discovery | FFI, optional | Low priority |
| **Hand-tuned SIMD NBNXM microkernels** (`nbnxm/kernels_simd_4xm`, `kernels_simd_2xmm`) — *temporary* | They define the CPU performance baseline; ISA-specific tricks (AVX-512 masks, SVE predicates, exclusion/imask handling) are hard to match immediately | Initially call the C++ kernels through FFI **as the perf oracle and fallback**; ship the Rust kernels once ≥ 0.97× on all benchmark CPUs | Phase 3 exit (§10) |
| **Vendored third-party formats libs**: `vmd_molfile` plug-ins, TNG library, SZ3 compression, `tinyxml2` | Reference implementations for external formats, with their own validation | Use Rust-native crates where they exist (`tng`-compatible reader we write ourselves; `quick-xml`), otherwise FFI; fuzzed either way | Per-format, post Phase 2 |
| **Unmodified GROMACS C++ as validation oracle** | It is the ground truth for every comparison | Pinned git submodule, built in CI, never shipped | Permanent (test-only) |
| **CUDA/HIP C++ "vendor kernels"** (escape hatch) | Rare kernels where Rust codegen is measurably slower | Behind `gmx_vendor_kernel` cfg; each requires a tracking issue and expiry | Quarterly review |

Not blockers for Rust: SIMD abstraction, listed forces, constraints, integrators, DD, file I/O, parsers, AWH, pulling, analysis tools — all pure computation or logic.

---

## 6. Numerical and behavioural contracts the port must preserve

1. **Mixed precision semantics** identical to GROMACS (`floating-point.rst`): float forces/positions, double accumulation for energies, virial and shift forces; the `Precision` policy encodes this per kernel.
2. **Verlet buffer** logic (`calc_verletbuf`), `nstlist` tuning, dynamic pruning, and the **energy-drift tolerance** (`verlet-buffer-tolerance`, default 0.005 kJ/mol/ps per particle) are preserved.
3. **RNG**: Threefry2x64-based streams keyed by `(seed, RandomDomain, step, atom)` must reproduce GROMACS draws bit-for-bit for stochastic integrators and Andersen/v-rescale, enabling step-by-step equivalence tests.
4. **Constraint accuracy** (LINCS order/iterations, SETTLE analytic) and virial from constraints.
5. **PME accuracy**: B-spline order, `fourier-spacing`, `ewald-rtol`; grid/spline moduli computed identically. Differences vs GROMACS must be ≤ pair-force RMS tolerances in §11.2.
6. **Reproducibility**: `--reproducible` mode with fixed reduction order; non-reproducible default for speed. Trajectories are chaotic: validation uses (a) *single-step force/energy equality*, (b) *short deterministic trajectories* (≤ 20 steps) and (c) *statistical observables* — never long-trajectory bit equality.
7. **File compatibility**: `.tpr` produced by GROMACS `grompp` runs in gromacs-rs and vice versa (gromacs-rs reads TPR versions ≥ the current `tpxv` minus N; writes the current one). Checkpoints (`.cpt`) round-trip, including continuation across implementations (flagged "cross-engine restart" and allowed to differ only in non-reproducible RNG state).
8. **CLI compatibility**: `gmx mdrun/grompp/…` flags and `.mdp` keys are source-compatible, with the existing deprecation policy (`docs/user-guide/deprecation-policy.rst`).

---

## 7. Foundation-model and agentic readiness

### 7.1 Molecular foundation models (MLIPs)
GROMACS today offers `NNPot` (TorchScript model via libtorch, ML region embedded in MM, `LinkFrontierAtom` for covalent boundaries) and an experimental DeePMD coupling with a separate domain decomposition layer reaching ~66 % strong-scaling efficiency at 16 GPUs in a recent study. Foundation models of interest: MACE-OFF/MACE-OMOL/MACELES-OFF, UMA (small/medium), AIMNet2, Egret, Orb-v3, AceFF, NequIP/Allegro, DeePMD (DPA).

`gmx-ml` design:
```rust
trait MlPotential: Send {
    fn spec(&self) -> ModelSpec;          // elements, cutoff, charge/spin support, theory level, precision, units, receptive field
    fn evaluate(&mut self, req: &MlRequest, out: &mut MlResult) -> Result<()>; // E, F, (virial), (charges/dipole)
    fn evaluate_async(&mut self, req: MlRequest, s: &dyn Stream) -> MlFuture;  // overlap with MM
}
enum Embedding { Mechanical, Electrostatic /* ML region sees MM point charges */, Delta /* ΔML on top of MM */ }
```
* **Backends:** `torch` (FFI), `onnx` (ORT / TensorRT), `native` (Burn/Candle + our CubeCL kernels), `remote` (gRPC to an inference server) — selected at run time.
* **Zero-copy GPU handoff** via DLPack so positions/forces never leave the device when the model runs on the same GPU.
* **Neighbour lists for ML**: reuse NBNXM pairs for MLIP radius graphs (conversion kernel `pairlist → edge_index`) to avoid a second neighbour search.
* **Domain-decomposed ML:** ML-DD layer decoupled from the MD DD (as in the KTH DeePMD work) with halo width = model receptive field (cutoff × message-passing layers); required for >10⁴-atom ML regions.
* **Modes:** (i) pure-MLIP MD; (ii) ML/MM (ligand or active site ML, rest MM) with electrostatic or mechanical embedding; (iii) ΔML / MLIP-corrected FE (alchemical λ-coupling of ML region with soft-core on MM side); (iv) MLIP-as-reweighting for free-energy end-state corrections.
* **Model registry & integrity:** each model is a signed bundle `{weights, spec.json, license, provenance, hash}`; runs record model hash in the TPR/CPT and EDR metadata.
* **Safety checks:** out-of-domain detector (element/charge/density), energy-conservation monitor, and automatic fall-back to MM with a warning.

### 7.2 Agent-ready runtime (`gmx-agent`)
* **Tool surface** (MCP + gRPC + Python): `prepare_system`, `validate_topology`, `plan_run` (returns workload plan + cost estimate), `submit`, `status`, `checkpoint`, `fork_from_checkpoint`, `modify_run` (change thermostat/λ/restraints at checkpoint), `analyze`, `compare_to_reference`, `register_model`.
* **JSON-Schema-described inputs** for every operation (generated from Rust types with `schemars`), including `.mdp` ↔ typed `RunConfig` bi-directional conversion with validation and explanatory errors that an LLM can act on.
* **Resumability and idempotency:** content-addressed runs (`blake3` of TPR+model+binary) enable caching, dedup and exact re-execution.
* **Provenance:** every output carries a W3C-PROV-style record (inputs, hashes, versions, hardware, seeds, git commit).
* **Policy / safety layer:** resource budgets (GPU-hours, wall time, disk), allow-lists for models and file paths, sandboxed file access (capability-based, `cap-std`), rate limits, audit log. Agents can never exec arbitrary code; plug-ins load only from signed bundles.
* **Streaming observables:** live energies, RMSD, drift, temperature, ML-uncertainty as structured events (Arrow/NDJSON) for adaptive-sampling agents; hook points for **adaptive workflows** (AWH bias updates, replica launch/kill, MLIP active learning triggers when ensemble disagreement exceeds a threshold).
* **Determinism contract** exposed to agents: each run states whether it is bitwise reproducible, statistically reproducible, or neither.

### 7.3 Python and ML-ecosystem interop
PyO3 bindings with zero-copy NumPy/DLPack trajectories; `MDAnalysis`/`MDTraj`-compatible readers; ASE `Calculator` and OpenMM-ML-style interfaces so MLIPs developed for those tools run unchanged; export of training frames in `extxyz`/Parquet for active learning.

---

## 8. Security and reliability engineering

* **Memory safety:** `#![forbid(unsafe_code)]` in all crates except `gmx-simd`, `gmx-device*`, `gmx-ffi`, `gmx-kernel`; every `unsafe` block carries a `// SAFETY:` justification and is exercised by Miri (CPU crates) and sanitizers (FFI crates).
* **Input hardening:** fuzz corpus seeded from GROMACS tests and public PDB/mmCIF files; size/limit checks on every length field in TPR/TRR/XTC/TNG; decompression-bomb limits for XTC/TNG/SZ3.
* **Supply chain:** `cargo vet`, `cargo deny` (licenses/advisories), vendored dependencies with checksums, SBOM per release, sigstore/cosign-signed artifacts, reproducible builds verified by two independent CI runners.
* **Licence:** gromacs-rs is a derivative work of LGPL-2.1 code; keep LGPL-2.1+ (or compatible) and preserve headers/attributions in ported files; track each ported file's upstream commit in `PORTING.toml`.
* **Runtime isolation:** agent mode runs the engine under seccomp/landlock profile (Linux) with scoped filesystem capabilities.
* **Error model:** no `exit()`/`abort()` in library code; all errors are typed (`thiserror`) and carry context; GROMACS' exception categories (`InconsistentInputError`, `RangeError`, …) map 1:1.
* **Numerical safety net:** NaN/Inf sentinels in force kernels (debug/validation builds), LINCS-warning parity, energy-drift watchdog.

---

## 9. Porting methodology with Claude Fable and Claude Opus

The port is a verification-driven, oracle-based process. The model writes code; **the C++ GROMACS binary and tests decide whether it is right.**

### 9.1 Roles
| Role | Model | Responsibilities |
|---|---|---|
| **Architect / planner** | Claude Fable | Per-module port plans, API design, cross-crate dependency decisions, review of numerical contracts (§6), GPU kernel strategy |
| **Implementer** | Claude Opus (parallel sessions) | File/function-level translation, test generation, fuzz targets, benchmarks |
| **Reviewer** | A *different* session (Fable or Opus) with no authoring context | Adversarial review: unsafe audit, numerical-contract diff, perf-regression triage |
| **Human maintainers** | GROMACS domain experts | Sign off numerics/physics, approve every `unsafe`, merge gates |

### 9.2 Port-unit lifecycle (applies to every function/class group)
1. **Extract:** script slices the upstream unit + its tests + callers (via `clang`/`tree-sitter` call graph) into a *port packet* (source, doc comments, header contracts, test data, upstream commit hash).
2. **Contract:** the model writes a one-page *behavioural contract* (inputs/outputs/units/precision/edge cases) reviewed against the C++ before coding.
3. **Translate:** idiomatic Rust (not line-by-line C), keeping a structural map in `PORTING.toml` (`rust_item → upstream_file:symbol@commit`).
4. **Oracle tests (mandatory before merge):**
   * *Golden-data tests:* reuse GROMACS `refdata` XML (`src/testutils/refdata`) through a converter; same inputs → same outputs within the tolerance class below.
   * *Differential tests:* the C++ implementation is called via FFI (`gmx-oracle` crate) with randomized inputs (`proptest`), comparing results.
   * *Property tests:* conservation, symmetry (Newton's 3rd law Σf = 0), translation/rotation invariance, periodic-image invariance.
5. **Perf gate:** microbenchmark vs the C++ oracle (`criterion`), regression > 3 % fails CI.
6. **Review & merge.**

### 9.3 Guard-rails against model failure modes
* **Silent semantic drift:** reject any port unit without a differential test; require the model to state tolerance class and *why* it is sufficient.
* **Hallucinated APIs/crates:** CI uses a locked `Cargo.lock` + `cargo deny`; any new dependency requires a human-approved ADR.
* **Over-translation of unsafe C idioms:** lint ban on `transmute`, `get_unchecked` outside `gmx-simd`/`gmx-device`.
* **Context limits:** port units ≤ ~2 k LOC upstream; large files (`sim_util.cpp`, `runner.cpp`, `grompp.cpp`, `md.cpp`) are decomposed *first* by an architect pass into a dependency-ordered list of units.
* **Provenance:** every AI-authored commit carries `Ported-by:` model tag and the oracle test IDs it passes.
* **Golden-master snapshots** of full-pipeline outputs (§11) pinned per upstream commit to detect upstream drift; a bot re-syncs `gromacs` submodule weekly and reports diffs touching ported files.

### 9.4 Tolerance classes (proposed starting values; to be confirmed by domain experts)
| Class | Quantity | Compare | Tolerance |
|---|---|---|---|
| **T0 exact** | file bytes (TPR/GRO/XTC header), integer topology, RNG streams, index/pair lists (set equality), box/PBC shifts | bitwise | 0 |
| **T1 kernel** | single-step per-atom force, mixed precision | vs C++ mixed-precision | rel. RMS ≤ 1e-5; max abs ≤ 1e-3 kJ/mol/nm for |f|<1e3; vs C++ *double* ref: not worse than C++ mixed |
| **T2 energy** | single-step potential components, virial, pressure | vs C++ mixed | rel. ≤ 1e-6 (double-accumulated components); ≤ 1e-4 for PME recip with identical grid |
| **T3 short trajectory** | 20 steps, deterministic (no thermostat noise) | positions RMSD | ≤ 1e-4 nm after 20 steps (chaos horizon is far longer) |
| **T4 statistical** | long runs: ⟨T⟩, ⟨P⟩, ⟨ρ⟩, ⟨E_pot⟩, RDF, diffusion, RMSD/RMSF, ΔG | vs C++ ensemble (≥ 5 independent seeds each) | within 2 standard errors / Welch t-test p>0.01 per observable; ΔG within 0.3 kcal/mol (published reproducibility level) |
| **T5 conservation** | NVE drift | slope | not worse than C++ + 10 % |

---

## 10. Phased roadmap and exit gates

| Phase | Scope | Exit gate |
|---|---|---|
| **0 — Foundations** (4–6 wks) | Workspace, CI, oracle harness (`gmx-oracle`), `gmx-core`, units, RNG, PBC, `PORTING.toml`, parity tracker, benchmark harness | Oracle builds C++ GROMACS in CI; Threefry bit-exact; all §11 inputs generated & archived |
| **1 — I/O & preparation** | `gmx-io`, `gmx-topology`, `gmx-prep` (`grompp`, `pdb2gmx`, `solvate`, `genion`) | TPR produced by gromacs-rs `grompp` is byte-identical (modulo timestamps/version strings) to GROMACS' on all benchmark inputs; fuzzing ≥ 24 h clean |
| **2 — CPU engine, single node** | `gmx-simd`, NBNXM (grid, pairlist, reference kernels), PME CPU, bonded, constraints, leap-frog/md-vv, thermostats/barostats, EDR/TRR/XTC/CPT output | T1–T3 pass for all §11.1 systems; physical-validation suite passes; NVE drift ≤ C++ + 10 % |
| **3 — CPU performance** | SIMD kernels (AVX2/512, NEON), threading, DLB-less DD within node, task graph v1 | ≥ 0.97× GROMACS ns/day on benchMEM, benchRIB (CPU); C++ microkernel FFI removed |
| **4 — GPU** | `gmx-device`, NB + PME + bonded GPU kernels, GPU-resident update/constraints/vsite/force-reduction, GPU halo exchange (single node) | benchMEM/benchPEP-h GPU-resident ≥ 0.95× GROMACS on A100/H100 **and** MI250X/MI300 |
| **5 — Scale-out** | NT-DD, DLB, PME ranks, cuFFTMp/heFFTe, NCCL/NVSHMEM, graph capture, REMD/multisim | benchPEP 16–64 GPUs within 5 % of GROMACS scaling; T4 passes |
| **6 — Features** | Free energy (NBFE kernels, expanded ensemble), AWH, pulling, E-field, density fitting, SD/BD, MTS, EM variants | FE benchmarks (§11.1-F) ΔG within 0.3 kcal/mol; AWH PMF within 1 kT |
| **7 — ML & agent** | `gmx-ml`, ML/MM, ML-DD, `gmx-agent`, MCP/gRPC/PyO3 | §11.3 pipelines pass; agent harness completes end-to-end tasks unattended |
| **8 — Analysis & long tail** | `gmx-analysis`, selection language, remaining `gmx` tools, TPI, normal modes, QM/MM bridges | Parity ≥ 95 % of commands used in published workflows; rest explicitly deferred |

Parity tracker: auto-generated table of every `gmx` subcommand, `.mdp` key and `mdrun` flag with state `{native, ffi, unsupported-with-error, deferred}`.

---

## 11. Validation and benchmark pipelines against original GROMACS

All pipelines run **both engines on the same hardware, same inputs, same build flags class** (mixed precision, same cut-offs/PME settings). Outputs are compared per §9.4. `xtask bench` emits a single JSON + HTML report (throughput, scaling, observables, drift, verdict).

### 11.1 Performance benchmarks (throughput, scaling)

| ID | System | Size / settings | Hardware matrix | Metrics |
|---|---|---|---|---|
| **P1 benchMEM** | Aquaporin tetramer in lipid membrane, water, ions (Max Planck / Kutzner set) | ~82 k atoms (81,743), 2 fs, PME, 1.0 nm cut-off | 1× CPU node (AVX2, AVX-512, ARM), 1× A100/H100, 1× MI250X/MI300 | ns/day, µs/step per phase, GPU util |
| **P2 benchRIB** | Ribosome in water | ~2.1 M atoms, 4 fs (vsites/constraints), 1.0 nm | CPU nodes 1–32; 1–16 GPUs | strong scaling, PME-rank tuning |
| **P3 benchPEP / benchPEP-h** | Peptides in water | ~12.5 M atoms, 2 fs, 1.2 nm; `-h` = H-bond constraints for GPU-resident run (`-pme gpu -update gpu -bonded gpu`) | 8–64 GPUs, multi-node CPU | strong/weak scaling, parallel efficiency |
| **P4 STMV / JAC-DHFR / ApoA1** | Classic MD-engine benchmarks (satellite tobacco mosaic virus ≈1.07 M atoms; DHFR ≈ 23.5 k; ApoA1 ≈ 92 k) | PME, 2 fs | CPU + GPU | cross-engine comparability with literature |
| **P5 Nonbonded microbench** | NBNXM isolated (`gmx nonbonded-benchmark`; `nblib`) | 1k–1M atoms, LJ+RF/Ewald, 4xM / 2xMM, GPU | all CPUs/GPUs | GFlops, pairs/s, kernel time |
| **P6 PME microbench** | PME CPU/GPU in isolation (`pmetest`) | grids 32³–512³, order 4/5 | all | µs/step, FFT share |
| **P7 Free-energy benchmarks** | Bromosporine solvation (**S**) and binding to bromodomain (**B**); modes TI const-λ (nstcalcenergy 1 / 100) and FEP 20-λ (from the Max Planck FE benchmark suite) | `-nsteps 10000 -resethway` | CPU, GPU | ns/day per λ-window, dH/dλ cost |
| **P8 Many-small-runs (HTC)** | 6 k–25 k-atom ensemble (e.g., 1000 independent jobs/GPU via MPS/MIG) | | A100/H100 | aggregate ns/day/$ |
| **P9 Launch-latency stress** | Tiny systems (≤ 5 k atoms) at ≥ 10⁵ steps/s-class | graph capture on/off | GPU | step latency (µs), tail jitter |
| **P10 Memory/startup** | grompp + mdrun start of benchPEP | | | wall s, peak RSS |

Standard run command (both engines): `mdrun -s X.tpr -nsteps N -resethway -noconfout -pin on [-ntomp t -ntmpi r -npme p -nb/-pme/-bonded/-update gpu]`; sweep ranks×threads per Kutzner et al.; report best of sweep **and** default-settings result.

Pass criteria: ≥ 1.0× GROMACS (best-of-sweep) at Phase 3 (CPU) / Phase 4–5 (GPU); no step-time regression > 3 % between commits (nightly tracked).

### 11.2 Correctness pipelines (engine equivalence)

| ID | Pipeline | What is compared | Tolerance |
|---|---|---|---|
| **C1 Unit/refdata suite** | Port of GROMACS unit tests with XML reference data (`src/testutils/refdata`): bonded, pairlist, nbnxm, PME, constraints, math, random, tables | each unit | per test (T0–T2) |
| **C2 Single-point force/energy** | All of: benchMEM, DHFR, lysozyme-in-water, DPPC membrane, ionic liquid, triclinic box, vsites (4 fs), CMAP, position restraints, pull, free-energy λ≠0 | per-atom forces, E components, virial, pressure on frame 0 | T1/T2 |
| **C3 Short deterministic trajectories** | md, md-vv, sd (shared Threefry), Berendsen/v-rescale/NH/PR/C-rescale/MTTK, 20–1000 steps | positions, EDR time series | T3 (20 steps) then divergence-rate curve vs C++ self-divergence |
| **C4 Module tests from `mdrun/tests`** | `simple_mdrun`, `checkpoint`, `exactcontinuation`, `domain_decomposition`, `multisim`, `replicaexchange`, `freeenergy`, `awh`, `pull`, `swapcoords`, `energycomparison`, `tabulated_bonded`, `termination` | full-program behaviour | as defined in those tests |
| **C5 Cross-engine restart** | Run N steps in GROMACS → checkpoint → continue in gromacs-rs and vice-versa | energy continuity at the join | |ΔE|/E < 1e-5; drift unchanged |
| **C6 Reproducibility** | Same TPR, same seed, 2× runs, `--reproducible` | bitwise equality of trajectory | T0 (within engine) |
| **C7 Tool-chain equivalence** | `pdb2gmx`→`editconf`→`solvate`→`genion`→`grompp` on lysozyme (1AKI), T4-lysozyme, GB1, a membrane protein (e.g., aquaporin 1J4N), a DNA duplex | `.top`, `.gro`, `.tpr` content | T0 for topology; T2 for generated coordinates (solvation RNG) |

### 11.3 Scientific end-to-end pipelines ("real-world workflows")

| ID | Pipeline | Steps | Observables vs GROMACS (≥ 5 seeds each) |
|---|---|---|---|
| **W1 Lysozyme tutorial** (Lemkul) | prep → EM → NVT (100 ps) → NPT (100 ps) → 10–100 ns production | T, P, ρ, ⟨E_pot⟩ ; Rg, RMSD, RMSF, SASA, H-bond count, secondary structure (DSSP) | T4 |
| **W2 Liquid water/bulk properties** | SPC/E, TIP3P, TIP4P/2005 boxes (216–50 k molecules), NVE/NVT/NPT | density, ε (dielectric), self-diffusion D (finite-size corrected), RDF g_OO, ΔH_vap, NVE drift | T4/T5 |
| **W3 Membrane protein** | CHARMM-GUI-built POPC/POPE + protein (KcsA or aquaporin) in CHARMM36m/Slipids; semi-isotropic NPT | area/lipid, thickness, order parameters S_CD, lateral diffusion | T4 |
| **W4 Protein folding / conformational ensemble** | Chignolin, Trp-cage, villin HP35, WW domain (CHARMM22*/a99SB-disp, 300 K, 20–100 µs aggregate from many short runs) | free-energy landscape in TICA space (MSM), folded fraction, relaxation timescales | Jensen–Shannon divergence of FES < 0.05; MSM timescales within CI |
| **W5 Alchemical free energy — solvation** | Hydration free energy of small molecules (FreeSolv subset, 20 molecules, GAFF2/OpenFF) via TI/MBAR (20 λ) | ΔG_hyd | ≤ 0.3 kcal/mol per molecule vs GROMACS; MAE vs experiment unchanged |
| **W6 Alchemical free energy — binding (RBFE)** | Relative binding FE for protein–ligand benchmark sets (e.g., the widely used TYK2 / JNK1 / P38 / MCL1 / BACE series from the Schrödinger/OpenFE benchmark sets) with `pmx` or `OpenFE` driving mdrun, hybrid topologies, soft-core | ΔΔG per edge, MAE, overlap matrices | edge-wise |ΔΔG(rs) − ΔΔG(C++)| ≤ 0.5 kcal/mol; MAE within 0.1 |
| **W7 Enhanced sampling — AWH** | Alanine dipeptide φ/ψ PMF (explicit solvent), umbrella pulling along a protein–ligand dissociation coordinate; compare against umbrella sampling + WHAM / pull code | PMF, convergence time, bias sharing across multisim | PMF RMS diff < 1 kT; same convergence-rate |
| **W8 REMD / multisim** | T-REMD (alanine dipeptide or Trp-cage, 24–32 replicas), H-REMD | swap acceptance, round trips, populations | acceptance rates within 5 % abs |
| **W9 Constant-pH / ion conduction (E-field, CompEL)** | KcsA ion conduction with applied voltage; `swap` computational electrophysiology | current, ion occupancy | T4 |
| **W10 Large system scalability** | benchRIB / benchPEP full 10 ns runs | stability, energy conservation under DD+DLB, no lost atoms/LINCS warnings | zero-warning parity |
| **W11 Cryo-EM density fitting** | Map-restrained refinement (density-guided simulation) of a protein into a synthetic map | cross-correlation, RMSD to target | ± 0.02 CC |
| **W12 Materials/soft matter** | Polymer melt (PE 1k chains), ionic liquid (BMIM/BF4), coarse-grained Martini 3 membrane at 20 fs | density, Rg, diffusion, area/lipid | T4 |

### 11.4 Physical-validation pipeline (statistical correctness)
Reuse GROMACS `tests/physicalvalidation` (physical-validation Python package; systems `int_*` (integrator convergence ∝ Δt²), `ens_*` (ensemble distribution checks for NVT/NPT incl. Berendsen-free methods) and kinetic-energy Maxwell–Boltzmann tests; water and argon, SETTLE, v-rescale, NH/MTTK, PR, C-rescale). **Pass = identical pass/fail verdicts and test-statistics within 1σ of GROMACS's.** This is the strongest gate against subtle integrator/thermostat bugs.

### 11.5 ML-potential pipelines
| ID | Pipeline | Compare against | Metric |
|---|---|---|---|
| **M1 Model parity** | Evaluate MACE-OFF / AIMNet2 / UMA-s on SPICE and rMD17 frames through `gmx-ml` vs reference framework (PyTorch/ASE) | E, F per frame | |ΔE|<1e-4 eV (fp32), |ΔF|<1e-3 eV/Å |
| **M2 ML/MM ligand** | Protein–ligand (e.g., TYK2 ligand set) with ligand in MLIP, rest MM; 1 ns NVT | GROMACS NNPot (TorchScript) vs gromacs-rs ML/MM | torsion profile of ligand, ⟨E_ML⟩, throughput (ns/day) |
| **M3 Pure-MLIP small system** | 64–512 waters with MACE-OFF; NVE drift & RDF vs ASE-MD | RDF, D, drift | RDF max abs diff < 0.05; drift ≤ ASE |
| **M4 ML-DD scaling** | Protein (15 k atoms) fully in a DeePMD/DPA model on 1–32 GPUs | GROMACS+DeePMD (arXiv 2604.07276 setup) | strong-scaling efficiency ≥ GROMACS's 66 %@16 / 40%@32 |
| **M5 Active-learning loop (agentic)** | Agent runs MD, detects high ensemble-uncertainty frames, requests DFT labels (mock), triggers fine-tune, resumes run | end-to-end agent test | loop completes unattended; provenance complete |

### 11.6 Agentic-readiness tests
* **A1 Zero-shot setup:** an LLM agent given only the MCP tool schema prepares and runs the lysozyme tutorial (W1) from a PDB ID; success if resulting observables pass T4.
* **A2 Error recovery:** inject LINCS failure/NaN/GPU-OOM/timeout; agent must diagnose via structured error and recover (reduce dt, restart from checkpoint).
* **A3 Budget & policy:** attempt over-budget, path-escape, unsigned-model, and prompt-injected-topology scenarios; all must be refused and logged.
* **A4 Reproduction from provenance:** re-run a record from its provenance JSON on a different machine; result must satisfy declared determinism class.

### 11.7 Robustness & security CI
Fuzzing (§3.1) nightly; sanitizers on FFI crates; Miri on CPU crates; long-run soak (72 h benchPEP-h) for leaks and NaNs; chaos tests (kill -9 mid-write → checkpoint integrity); hostile-topology corpus (huge counts, cyclic `#include`, negative indices).

### 11.8 Reporting
Each CI run publishes: (i) a parity dashboard (§10), (ii) speed-ratio table (rs / GROMACS) per hardware, (iii) observable comparison with uncertainty bars, (iv) failures with minimal reproducer (TPR + step + atom index of first divergence). A release is "green" only if C1–C7, physical validation, and all P-targets for the current phase pass.

---

## 12. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Rust GPU toolchains immature (cuda-oxide alpha, nightly pins; CubeCL restricted DSL) | High | High | Backend trait + vendor-kernel escape hatch; CPU oracle; CI on pinned toolchains; prioritise CUDA+HIP only |
| Rust SIMD kernels trail hand-tuned C++ | Medium | High | FFI to C++ kernels until ≥ 0.97× ; AVX-512/SVE-specific `std::arch` paths allowed |
| Subtle numerical drift introduced by AI translation | Medium | Very high | Oracle differential tests, tolerance classes, physical-validation gate, human physics sign-off |
| Upstream GROMACS moves (2028 dev branch) | Certain | Medium | Pin + weekly sync bot; port per release branch, not `main`, once stable |
| Performance of generic task graph overhead on tiny systems | Medium | Medium | Static DAG compiled once per phase; CUDA/HIP graph capture; P9 benchmark |
| Scope explosion (~100 analysis tools, QM/MM, MiMiC, TPI) | High | Medium | Explicit parity tracker, defer long tail, keep GROMACS binary interoperable via file formats |
| ML-model licensing and safety (e.g., non-commercial weights) | Medium | Medium | Model bundle manifests with licence checks; no weights shipped |
| LGPL compliance for derivative code | Low | High | Legal review, header preservation, `PORTING.toml` provenance |
| Agent misuse (unsafe commands, resource exhaustion) | Medium | High | Capability-sandbox, budgets, signed plug-ins, audit log |

---

## 13. Open decisions (need owner sign-off)

1. **Rust GPU kernel language:** CubeCL (portable, restricted) vs cuda-oxide + HIP-C++ shim (fast on NVIDIA, immature). *Recommendation:* CubeCL baseline + vendor-kernel escape hatch; re-benchmark at Phase 4 start.
2. **Release baseline:** port from the current 2028.0 development tree vs the latest stable release branch (2026.x). *Recommendation:* latest stable (less churn), sync later.
3. **Double-precision GPU support:** required for PME/NB on GPU? *Recommendation:* CPU-only double at first; GPU mixed only.
4. **Python API compatibility:** keep `gmxapi` surface or replace? *Recommendation:* provide a compatibility shim, new API primary.
5. **Minimum Rust toolchain:** stable (1.89+) for all crates except `gmx-simd` and `gmx-kernel` (nightly pinned if `portable_simd`/cuda-oxide needed).

---

## Appendix A — Evidence base

* GROMACS source tree, commit `05a553da`, analysed locally: module LOC, GPU-backend file lists (`nbnxm/{cuda,hip,sycl,opencl}`, `ewald/pme_gpu_*`, `mdlib/*_gpu_*`), `simd/include/gromacs/simd/impl_*`, `applied_forces/nnpot`, `fft/gpu_3dfft_*`, `domdec/gpuhaloexchange*`, `api/{gmxapi,nblib}`, `tests/physicalvalidation`, `src/programs/mdrun/tests`, CMake options in `CMakeLists.txt`/`cmake/*.cmake`.
* Max Planck Institute for Multidisciplinary Sciences, "A free GROMACS benchmark set" (benchMEM, benchRIB, benchPEP, benchPEP-h; free-energy benchmarks; Kutzner et al., J. Comput. Chem. 2015, 2019).
* Hess et al., *GROMACS 4: Algorithms for Highly Efficient, Load-Balanced, and Scalable Molecular Simulation*, JCTC 4 (2008) — domain decomposition design.
* Pennati et al., *Making Room for AI: Multi-GPU Molecular Dynamics with Deep Potentials in GROMACS*, arXiv:2604.07276 (2026) — NNPot + DeePMD, ML-DD, scaling numbers.
* NVIDIA, *Introducing CUDA Rust* (Sep 2026) and the cuda-oxide / cutile-rs / CubeCL / rust-gpu ecosystem notes — state of Rust GPU programming.
* *Accuracy and Efficiency Benchmarks of Pretrained ML Potentials for Molecular Simulations*, arXiv:2601.16331 — candidate foundation-model list (MACE-OFF/OMOL, UMA, AIMNet2, Orb, Egret, AceFF).

> **Caveat:** numerical tolerances (§9.4), performance multipliers (§2, §10) and system sizes for non-Max-Planck benchmarks (P4, W-series) are *proposals* to be calibrated in Phase 0 by measuring GROMACS-vs-GROMACS run-to-run variation; the tolerance should never be tighter than the oracle's own variability.
