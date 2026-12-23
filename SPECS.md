# gromacs-rs — Technical Specification

| | |
|---|---|
| **Status** | v1.1 — in development; Phases 0 and 1 complete (2026-12-20). v1.0 was the release candidate; draft v0.1 is kept in `docs/SPECS-draft-v0.1.md` |
| **Owner** | Gaussian R&D Team |
| **Baseline** | `gitlab.com/gromacs/gromacs`, branch `release-2027` @ `ee69e670` (2026-12-20), version 2027.0, LGPL-2.1; checked out in `vendors/gromacs`. First audited on `main` @ `05a553da`; every `[M]` value was re-measured on the release branch |
| **Companion** | `paper/gromacs-rs.pdf` (proofs and rationale), `CLAUDE.md` (development rules), `vendors/README.md` (reference sources), `docs/porting.md` (playbook), `docs/parity.md` (status), `docs/findings.md` (upstream findings), `docs/adr/` (decisions) |

**Evidence labels used throughout.** `[M]` measured on the baseline tree · `[D]` stated in GROMACS documentation in the tree · `[P n]` / `[T 1]` proved as Proposition *n* / Theorem 1 in the paper (§IV) · `[C]` cited literature · `[U]` unverified, to be measured (see §18). A requirement without a label is a design decision of this document.

---

## 0. What changed from the draft

| # | Draft v0.1 | Finding | v1.0 |
|---|---|---|---|
| 1 | Baseline on GitHub | Canonical repository is GitLab `[M]`; baseline moved to `release-2027` by owner decision (D2) | URL corrected |
| 2 | "~1.0 M lines" in `src/gromacs` | 868 k lines of C/C++/CUDA/OpenCL incl. tests; 757 k without `tests/` `[M]` | Corrected |
| 3 | `snew/sfree/malloc` in ~334 files; raw MPI in ~76 | 258 and 62 files `[M]`; `reinterpret_cast` 168, `memcpy` 33, OpenMP/mutex 65 `[M]` | Corrected |
| 4 | "~70 `GMX_*` options, ~60 cmake modules" | 77 `cmake/*.cmake` files `[M]`; option count depends on counting rule | Stated as measured |
| 5 | RNG contract "Threefry2x64" | Two variants: `ThreeFry2x64` (20 rounds) and `ThreeFry2x64Fast` (13 rounds, = `DefaultRandomEngine`); 10 `RandomDomain` values `[M]` | Both are T0 contracts (§6.3) |
| 6 | Pair lists must be set-equal to C++ (T0) | Any complete list gives the same pair contributions `[P 1]` | Superset contract; equality only in diff mode (§6.2) |
| 7 | Target ≥ 1.15× GROMACS throughput | Bounded by 1/p where p is the time share of parity components `[P 9]`; p not measured | Binding target is parity ≥ 0.97×; gains conditional on measured p (§2) |
| 8 | T4: pass if Welch p > 0.01 per observable | 26 % false alarms at 30 observables; non-rejection is not equivalence `[P 12]` | TOST equivalence + Bonferroni (§13.3) |
| 9 | "Foundation-model-ready" = MLIPs only | Smiley Core serves GGUF *language* models on CPU, not graph potentials `[M]` | Two model planes: language (Smiley) and potential (`gmx-ml`) (§8) |
| 10 | No UI, visualization or domain scope | Required by design goals | §9–§11 added |
| 11 | `gmx-device` targets CUDA/HIP/wgpu | "TPU/XPU" need an honest capability model | Capability classes K/I/H (§7) |
| 12 | cuda-oxide + cutile-rs as near-term backends | Both exist in `NVIDIA/cuda-rust`, self-described "early-stage research project" | Reference only; CubeCL primary (§7.2) |
| 13 | Pure-Rust TPR assumed available | `minitpr` reads topology only, cannot write `[M]` | Full TPR reader/writer is new work in `gmx-io` |
| 14 | β (Ewald) implicitly T0 | Bisection on `erfc`; last bit depends on libm `[M]` | ≤ 2 ulp, or shared libm in oracle mode (§6.5) |

### 0.1 Review of v1.0 before the first sprint (v1.1)

v1.0 was assessed against the first two phases of real work. What held, and what changed:

| # | v1.0 | Assessment | v1.1 |
|---|---|---|---|
| R1 | Phase 0 mixed process, code, P0 cycle accounting and T1–T5 calibration | Calibration and cycle accounting need a running engine pair; they cannot gate the first sprint | Phase 0 = tooling and process; Phase 1 = substrate code; calibration moved to the phases that produce forces and trajectories (§15) |
| R2 | Phase 1 = all of `gmx-io`, `gmx-topology`, `gmx-prep` with TPR parity | About 150 kLOC upstream behind one gate: not a phase, a programme | Split into Phase 2 (formats, topology, TPR read/write) and the `grompp` pipeline inside it with staged gates (§15) |
| R3 | Oracle "pinned C++ build" | Default compiler FMA contraction makes scalar results differ in the last bit from any faithful port `[M]` | Strict oracle without contraction; scalar code is T0 (§13.4, ADR 0004) |
| R4 | No test-support crate | Every unit needs the same generators, boxes and comparisons | `gmx-testkit` added (§5.2) |
| R5 | Port lifecycle: translate, then test | The original must be recorded before the port exists, and tests must be shown to detect wrong ports | Shim-first order and mutation check added (§13.1) |
| R6 | "Parity" undefined where upstream is undefined | Found: UB, non-terminating loops, a typo-like quirk, a minimum-image gap (`docs/findings.md`) | Rule: parity first, repair second, never silently (§13.5) |
| R7 | RNG contract described from the 2024 sources | 2027 changed `generateCanonical` and the float normal transform `[M]` | §6 contract is "as the pinned commit"; verified T0 |
| R8 | Benchmarks "against the oracle" | The strict oracle is not a tuned build; ISA must match on both sides `[M]` | Two oracle builds; `-C target-cpu=native` for benchmarks (§13.4) |
| R9 | rust-anything not considered | Evaluated: no C++ adapter `[M]`; useful for whole-program recording and Python | ADR 0003 |

---

## 1. Scope

gromacs-rs is a Rust implementation of the GROMACS MD engine, preparation tools and analysis stack that (i) keeps GROMACS algorithms, file formats and numerical contracts, (ii) replaces the engineering substrate, and (iii) adds an AI and control layer that GROMACS does not have.

**In scope:** `mdrun` (md, md-vv, sd, bd, EM), `grompp`, `pdb2gmx`, `solvate`, `genion`, `editconf`, `insert-molecules`, core analysis tools, all trajectory/energy/checkpoint formats, free energy, AWH, pulling, density fitting, NNP/MM, control plane, front ends, agent interface.

**Out of scope (interoperate through files or FFI):** PLUMED, Colvars, CP2K/MiMiC QM engines, vendor FFT/communication libraries, MPI implementations, libtorch.

**Not a goal:** new physics; bitwise trajectory identity with GROMACS over long runs (impossible, `[P 11]`).

## 2. Goals and acceptance criteria

| # | Goal | Binding criterion | Stretch (conditional) |
|---|---|---|---|
| G1 | High performance | ≥ 0.97× GROMACS ns/day on P1–P3 (§14.1) per hardware class, same inputs and settings | > 1.0× only where Phase-0 cycle accounting shows a non-kernel share 1−p that permits it `[P 9]` |
| G2 | Hardware acceleration | One binary runs on x86-64 (AVX2, AVX-512) and AArch64 (NEON); kernel class on NVIDIA and AMD GPUs; portable class on Vulkan/Metal; inference class through ONNX Runtime providers | SVE, Intel GPU kernels |
| G3 | Agentic AI | Every operation reachable through typed MCP tools and HTTP; budget invariant holds `[P 13]`; A1–A4 (§14.5) pass | — |
| G4 | Admin & control | Web, desktop and terminal clients over one API; no client-only functionality | — |
| G5 | Visualization | Trajectory playback of a 100 k-atom XTC at interactive rate in the web view `[U]` | Native viewer |
| G6 | Ecosystem reuse | Every third-party crate has an entry in `vendors/README.md` with licence and decision | — |
| G7 | Domain packs | Healthcare and cosmetics workflows H1–H4, B1–B4 (§11) run end to end and pass their observable checks | — |
| G8 | Safety | No `unsafe` outside the five designated crates; parsers fuzzed ≥ 24 h per release | — |

---

## 3. Baseline audit (what is being ported)

Line counts are C/C++/CUDA/OpenCL sources and headers per `src/gromacs/<module>`, tests included `[M]`.

| Module | kLOC | Role | Port class |
|---|---:|---|---|
| `nbnxm` | 75.4 | Cluster pair search, pair lists, SIMD 4xM/2xMM, reference, CUDA/HIP/SYCL/OpenCL kernels, FE kernel | Rewrite (core) |
| `mdlib` | 64.7 | Force driver, update, LINCS/SETTLE/SHAKE, vsites, coupling, GPU update/force reduction/graphs | Rewrite (core) |
| `gmxana` | 64.4 | Legacy analysis tools | Port gradually |
| `fileio` | 60.1 | TPR, TRR, XTC, TNG, H5MD, GRO, PDB, CPT, EDR, MRC | Rewrite (first) |
| `linearalgebra` | 50.3 | LAPACK/ARPACK-derived solvers | Replace (`faer`) |
| `gmxpreprocess` | 50.1 | `grompp`, `pdb2gmx`, `solvate`, topology and mdp parsing | Rewrite |
| `simd` | 42.1 | SIMD layer: SSE2, SSE4.1, AVX-128-FMA, AVX-256, AVX2-128/256, AVX-512, NEON/ASIMD, SVE, VSX, reference | Replace (`pulp` + `core::arch`) |
| `selection` | 41.2 | Selection language | Rewrite, late |
| `ewald` | 37.3 | PME CPU + GPU, Ewald, LJ-PME | Rewrite (core) |
| `utility` | 35.0 | Containers, logging, errors | Replaced by std + crates |
| `applied_forces` | 33.3 | AWH, Colvars, PLUMED, density fitting, E-field, QM/MM, NNPot | Port AWH/E-field/density; FFI for the rest |
| `domdec` | 30.4 | Eighth-shell DD `[D]`, DLB, CPU/GPU halo exchange | Rewrite (core) |
| `trajectoryanalysis`, `analysisdata`, `options`, `commandline`, `tools`, others | ~95 | Analysis framework, CLI | Port late; `clap` |
| `mdrun` | 19.9 | Runner, `md.cpp`, minimisers, rerun, TPI, REMD | Rewrite (core) |
| `mdtypes` | 18.8 | `t_inputrec`, `t_state`, `t_forcerec`, workload flags | Rewrite as typed structs |
| `modularsimulator` | 17.7 | Element-based simulator | Design basis of the Rust simulator |
| `gpu_utils` | 17.5 | Device streams, events, buffers | Rewrite behind `Device` |
| `listed_forces` | 16.1 | Bonded interactions, restraints | Rewrite |
| `topology`, `pbcutil`, `math`, `tables`, `random` | ~39 | Topology, PBC, math, tables, Threefry | Rewrite; RNG bit-exact |
| `fft` | 12.1 | FFTW/MKL/fftpack; cuFFT, cuFFTMp, heFFTe, rocFFT, VkFFT, oneMKL, bbFFT | Trait + FFI |
| `pulling` | 10.3 | Pull code | Rewrite |
| `hardware`, `taskassignment`, `timing`, `imd`, `swap`, `fmm`, `mimic`, … | ~35 | Detection, assignment, IMD, CompEL, FMM hook | Port hardware → taskassignment → timing; defer rest |

Facts that constrain the design `[M]`/`[D]`:

- **Four GPU source trees.** `nbnxm/{cuda,hip,sycl,opencl}` hold 24/20/22/14 files; PME, LINCS, SETTLE, leap-frog, SD, vsite, force reduction and halo exchange each exist as `.cu`, `_hip.cpp` and `_sycl.cpp` variants.
- **NBNXM geometry.** GPU i-cluster size is 8 atoms by default (`c_nbnxmGpuClusterSize`, overridable at build time); j-group size is `32 / clusters-per-super-cluster`; CPU kernels use j-cluster size equal to, or twice, the i-cluster size.
- **Defaults.** `nstlist` 10, `verlet-buffer-tolerance` 0.005 kJ mol⁻¹ ps⁻¹, `verlet-buffer-pressure-tolerance` 0.5 bar, `rcoulomb`/`rvdw` 1 nm, `pme-order` 4, `ewald-rtol` 1e-5, `lincs-order` 4, `lincs-iter` 1, `nstcalcenergy` 100.
- **MD modules registered** in `mdrun/mdmodules.cpp`: density fitting, electric field, IMD, QM/MM, swap, Colvars, PLUMED, NNPot, FMM, output control.
- **NNPot** accepts only TorchScript models via LibTorch ≥ 2.0; mechanical embedding with link atoms; since 2027 the model takes a dictionary of tensors.
- **Security posture of upstream.** `docs/user-guide/security.rst` advises treating run input files from outside sources "with the same caution as an executable" — the strongest in-tree argument for memory-safe parsers.
- **Validation assets.** 27 physical-validation systems (16 `int_*`, 11 `ens_*`), 52 test sources in `src/programs/mdrun/tests`, XML reference data under `src/testutils`.

---

## 4. Design rules derived from proofs

Each rule cites the proposition in the paper (§IV) that justifies it and the test that enforces it.

| Rule | Statement | Basis | Enforced by |
|---|---|---|---|
| R1 | A pair list is correct iff it is a superset of all pairs within the list radius at build time; ordering is free | `[P 1]` | Property test vs O(N²) search |
| R2 | The integrator keeps the kick/drift factorisation; no merged or reordered update | `[P 2]` | `int_*` physical validation: fluctuation ratio ≈ 4 on halving dt |
| R3 | LINCS keeps expansion order and iteration count as parameters and fails typed when the coupling matrix has spectral radius ≥ 1 | `[P 3]` | Residual-vs-bound property test |
| R4 | Ewald β is computed by the upstream bisection; ≤ 2 ulp difference allowed | `[P 4]` | Unit test over (r_c, rtol) grid |
| R5 | System-wide sums (energies, virial, shift forces, dH/dλ) accumulate in f64 | `[P 5]`, `[D]` | Lint on accumulator types in kernels |
| R6 | `--reproducible` reduces along a fixed-shape tree with fixed chunk size | `[P 6]` | Bitwise equality across thread counts (C6) |
| R7 | Random variates are keyed by (seed, domain, step, global atom index) only | `[P 7]` | T0 stream tests vs oracle |
| R8 | Step tasks declare read/write resources by borrow; conflicting tasks must be ordered | `[T 1]` | Compiler; graph validator at plan time |
| R9 | Foreign code is called only at whole-kernel granularity | `[P 8]` | Review rule; FFI call counter in debug builds |
| R10 | No throughput claim above parity without measured p | `[P 9]` | Phase-0 report |
| R11 | ML domain halo = T·r_m with reverse force communication; `ModelSpec` declares T and r_m | `[P 10]` | Planner check; M4 |
| R12 | Trajectory equality is tested only within the calibrated horizon | `[P 11]` | Harness calibrates Λ from oracle self-divergence |
| R13 | Statistical acceptance uses equivalence tests with family-wise control | `[P 12]` | §13.3 |
| R14 | Agent operations are admitted against a budget by declared ceiling | `[P 13]` | Control-plane unit tests; A3 |

---

## 5. Architecture

### 5.1 Layers

```
L6  Clients        gmx-studio (Tauri 2 + React + Nivo + Mol*) · gmx-tui (Ratatui) · gmx CLI · Python
L5  Control plane  gmx-control (jobs, events, artefacts, provenance) · gmx-agent (MCP/HTTP tools, policy)
L4  Intelligence   gmx-smiley (language / chemical-language models) · gmx-ml (interatomic potentials)
L3  Workflows      gmx-prep · gmx-analysis · gmx-workflows (healthcare, cosmetics packs)
L2  Engine         gmx-runtime (task graph) · gmx-integrate · gmx-forces · gmx-domdec · gmx-comm
L1  Kernels        gmx-nbnxm · gmx-pme · gmx-bonded · gmx-constraints · gmx-fft
L0  Substrate      gmx-core · gmx-topology · gmx-io · gmx-simd · gmx-accel · gmx-kernel · gmx-ffi
```

A crate may depend only on its own layer or lower layers. L0–L2 have no network, no async runtime and no UI dependency.

### 5.2 Workspace

```
gromacs-rs/
├─ crates/            (table below)
├─ apps/
│  ├─ gmx-studio/     Tauri 2 shell (src-tauri) + React front end (ui/)
│  └─ gmx-tui/        Ratatui terminal console
├─ packs/             healthcare/ · cosmetics/   (workflow templates, validation data)
├─ tests/             refdata · regression · physval · bench
├─ xtask/             build / bench / validate orchestration
├─ vendors/           reference sources (not built by default)
├─ docs/              ADRs, parity.md, PORTING.toml schema
└─ paper/             technical report
```

| Crate | Layer | Responsibility | `unsafe` | Key dependencies |
|---|---|---|---|---|
| `gmx-core` | L0 | Units, `Real`/`Precision`, vectors, box, PBC, errors, Threefry (13- and 20-round) | no | — |
| `gmx-topology` | L0 | Atoms, molecule types, interaction lists, exclusions, reverse topology | no | gmx-core |
| `gmx-io` | L0 | TPR (read+write), TRR, XTC, TNG, H5MD, GRO, PDB, mmCIF, CPT, EDR, XVG, MRC, TOP/ITP, MDP | no | quick-xml (XTC codec is in-house, ADR 0005) |
| `gmx-simd` | L0 | Runtime-dispatched SIMD, scalar reference | **yes** | pulp, core::arch |
| `gmx-accel` | L0 | `Device`, `Stream`, `Event`, `Buffer`, capability classes | **yes** | cubecl, cudarc, wgpu |
| `gmx-kernel` | L0 | Single-source kernel layer, vendor-kernel escape hatch | **yes** | cubecl |
| `gmx-ffi` | L0 | C ABI out (cbindgen); adapters in (FFTW, MKL, cuFFTMp, PLUMED, Colvars, libtorch, hwloc) | **yes** | — |
| `gmx-fft` | L1 | `Fft3d` trait; RustFFT default; FFI backends | no | rustfft, gmx-ffi |
| `gmx-nbnxm` | L1 | Grid, pair search, pair lists, atom data, CPU and GPU kernels, FE kernel | no | gmx-simd, gmx-kernel |
| `gmx-parallel` | L0 | Teams of threads whose number does not change results (ADR 0010) | no | rayon |
| `gmx-pme` | L1 | Spline, spread, solve, gather; Ewald; LJ-PME | no | gmx-fft |
| `gmx-bonded` | L1 | Listed interactions and restraints | no | gmx-simd |
| `gmx-constraints` | L1 | LINCS, P-LINCS, SETTLE, SHAKE, vsites | no | — |
| `gmx-integrate` | L2 | Leap-frog, md-vv, SD, BD, thermostats, barostats, MTS, energy output | no | — |
| `gmx-forces` | L2 | `ForceProvider`: pull, AWH, E-field, density fitting, restraints | no | — |
| `gmx-comm` | L2 | Typed MPI wrapper; in-process ranks | **yes** | mpi (rsmpi) |
| `gmx-domdec` | L2 | Eighth-shell DD, DLB, halo exchange, PME ranks | no | gmx-comm |
| `gmx-runtime` | L2 | Task graph, scheduler, workload planner, hardware detection | no | rayon |
| `gmx-prep` | L3 | grompp, pdb2gmx, solvate, genion, editconf, insert-molecules | no | — |
| `gmx-analysis` | L3 | Selections, trajectory analysis framework, ported tools | no | faer |
| `gmx-workflows` | L3 | Declarative workflows and domain packs | no | — |
| `gmx-ml` | L4 | `MlPotential`, model bundles, ML/MM embedding, ML-DD | no | ort; tch optional |
| `gmx-smiley` | L4 | Smiley Core client (HTTP) and optional in-process engine | no | smiley-core optional |
| `gmx-control` | L5 | Job store, scheduler front, live events, artefact store, provenance (ADR 0011) | no | axum, tokio, rusqlite |
| `gmx-agent` | L5 | MCP server, tool schemas, policy and budget engine | no | rmcp, schemars |
| `gmx-py` | L6 | PyO3 bindings | no | pyo3 |
| `gmx-cli` | L6 | `gmx` multiplexer, GROMACS-compatible flags | no | clap |
| `gmx-oracle` | test | FFI to the pinned C++ GROMACS build (C-ABI shim, batch calls) | **yes** | cc (build) |
| `gmx-testkit` | test | Deterministic generators, standard boxes, bit/ulp comparisons, refdata reader | no | — |
| `xtask` | tool | `vendors`, `oracle`, `check`, `validate`, `bench` | no | toml, serde |

### 5.3 Core types (normative signatures)

```rust
pub trait Real: Copy + Send + Sync + num_traits::Float + bytemuck::Pod {}
pub struct Precision { pub state: Fp, pub force: Fp, pub accum: Fp, pub constraint: Fp }
impl Precision { pub const MIXED: Self; pub const DOUBLE: Self; }      // MIXED: f32/f32/f64/f64

pub struct State { pub x: AlignedVec<[f32; 3]>, pub v: AlignedVec<[f32; 3]>, pub box_: Matrix3,
                   pub lambda: Lambdas, pub thermo: ThermostatState, pub baro: BarostatState }

pub trait ForceProvider: Send {
    fn requirements(&self) -> Requirements;                 // atoms, halo, cadence, device residence
    fn compute(&mut self, cx: &StepContext, out: &mut ForceOut) -> Result<Energies, GmxError>;
}

pub trait Task { type Reads; type Writes;                   // borrow-typed resources (R8)
    fn run(&mut self, r: Self::Reads, w: Self::Writes, cx: &TaskCx) -> Result<(), GmxError>; }
```

### 5.4 Simulator

One simulator, built from the element design of `modularsimulator` (propagators, thermostats, barostats, trajectory elements, signallers) and compiled per `(step kind, search step?, workload)` into a static task graph. `LegacySimulator`-only features (TPI, normal modes, rerun, shell MD, MiMiC) are separate runners over the same elements. Parity is tracked in `docs/parity.md` per `gmx` subcommand, mdp key and `mdrun` flag with states `native | ffi | unsupported-with-error | deferred`.

---

## 6. Numerical and behavioural contracts

| # | Contract | Class |
|---|---|---|
| 6.1 | Mixed precision: state and forces f32; energies, virial, shift forces, constraint math f64 `[D]` `[P 5]` | T1/T2 |
| 6.2 | Pair list complete at list radius; Verlet buffer estimator (`calc_verletbuf`) ported exactly; dynamic pruning preserved `[P 1]` | superset + T2 on r_list |
| 6.3 | Threefry2x64 with 13 and 20 rounds, 64-bit internal counter convention, 10 `RandomDomain` constants, integer→real conversion | T0 |
| 6.4 | LINCS order/iterations, SETTLE analytic solution, constraint virial `[P 3]` | T1/T2 |
| 6.5 | PME: spline order, grid selection, moduli, β by bisection `[P 4]` | T0 grid; β ≤ 2 ulp; T2 energies |
| 6.6 | `--reproducible`: fixed-tree reductions, fixed chunk size 4096 `[P 6]` | T0 within engine |
| 6.7 | Files: read every TPR version the baseline reads; write the baseline version; TRR/XTC/EDR/CPT round-trip with GROMACS | T0 payload |
| 6.8 | CLI: flags and mdp keys source-compatible; unknown keys are errors with a suggested fix | behavioural |
| 6.9 | Errors: GROMACS exception categories map 1:1 to `GmxError` variants; no `exit`/`abort` in libraries | behavioural |

---

## 7. Hardware acceleration

### 7.1 Capability classes

"Supports accelerator X" is defined per workload, not per device name.

| Class | Meaning | Runs | Devices |
|---|---|---|---|
| **K** — kernel | Programmable; runs gromacs-rs kernels with device-resident state | Non-bonded, PME, bonded, update, constraints, halo | NVIDIA (CUDA), AMD (HIP), CPU SIMD |
| **P** — portable kernel | Programmable through a portable shading/compute path; no vendor FFT | Non-bonded, bonded, update; PME with VkFFT or CPU FFT | Intel/Apple/other via Vulkan, Metal, WebGPU |
| **I** — inference | Runs a fixed neural-network graph only | MLIP evaluation, language-model inference | TPU, NPU, and any ONNX Runtime execution provider |
| **H** — host | Orchestration only | Search, DD bookkeeping, I/O | every CPU |

Consequences stated plainly:

- **TPU** is class I. There is no public path to compile an MD cluster kernel to a TPU; a TPU can serve gromacs-rs only by evaluating a model graph (`gmx-ml` remote or ONNX backend) `[U: provider availability]`.
- **"XPU"** is treated as the union of classes: the planner assigns each task to the best available class and falls back K → P → CPU.
- Smiley Core is CPU-only (AVX2) today `[M]`; it occupies host cores and must be budgeted against `mdrun` threads.

### 7.2 Backends

| Backend | Class | Kernel source | Status of dependency |
|---|---|---|---|
| CPU SIMD | K | `gmx-simd` (pulp, runtime dispatch) + scalar reference | Stable Rust; `std::simd` not used (nightly-only) |
| CUDA | K | CubeCL `#[cube]` → PTX; cudarc for driver and cuFFT | CubeCL 0.12 pre-release `[M]` |
| HIP/ROCm | K | CubeCL HIP backend; rocFFT via FFI | as above |
| Vulkan / Metal / WebGPU | P | CubeCL SPIR-V/WGSL/MSL via wgpu | wgpu 31 `[M]` |
| cuda-oxide / cutile-rs | K | Rust → PTX (NVIDIA only) | "early-stage research project": reference only, re-evaluate at Phase 5 |
| Vendor C++ kernel | K | Hand-written CUDA/HIP behind `cfg(gmx_vendor_kernel)` | Allowed only when the Rust kernel is > 5 % slower; needs tracking issue with expiry |
| SYCL | K | FFI to upstream kernels | Only if Intel GPU class-P performance is insufficient |

```rust
pub trait Device { type Buf<T: Pod>; type Stream; type Event;
    fn caps(&self) -> Caps;                                         // class, memory, FFT, f64 support
    fn alloc<T: Pod>(&self, n: usize, kind: MemKind) -> Self::Buf<T>;
    fn launch<K: Kernel>(&self, s: &Self::Stream, k: &K, args: K::Args<'_, Self>) -> Self::Event;
    fn wait(&self, e: &Self::Event); }
```

Double precision on GPUs: not supported in v1; `Precision::DOUBLE` runs on CPU.

---

## 8. AI integration

Two model planes with different numerics, interfaces and safety properties.

### 8.1 Language plane — Smiley Core (`gmx-smiley`)

Facts `[M]`: Smiley Core is a Rust crate (`smiley-core`, one dependency `memmap2`), CPU-only, loading GGUF weights for Llama/Qwen-family architectures, exposing `POST /v1/chat/completions`, `/v1/completions` and `GET /v1/models` on `127.0.0.1:8787`; Apache-2.0.

| Use | How | Notes |
|---|---|---|
| Agent reasoning (plan, diagnose, explain) | OpenAI-compatible chat API; tools executed by `gmx-agent`, never by the model | Local, private; no data leaves the host |
| Chemical language models (SMILES/SELFIES generation, property prompts) | Decoder-only models converted to GGUF with a supported architecture | Encoder-only models (BERT-style) are **not** servable by Smiley Core today `[M]` |
| Natural-language front end in `gmx-studio`/`gmx-tui` | Same endpoint | — |

Integration modes: **service** (default; HTTP to a running Smiley) and **embedded** (`smiley-core` linked in-process behind feature `smiley-embedded`). Requested upstream extensions, tracked as issues and not assumed: an embeddings endpoint and constrained (JSON-schema) decoding for tool arguments.

Language-model output is **untrusted input**: every tool call is validated against its JSON Schema, checked by the policy engine and admitted against the budget (R14).

### 8.2 Potential plane — `gmx-ml`

```rust
pub struct ModelSpec { pub elements: Vec<u8>, pub cutoff_nm: f32, pub layers: u8,      // T and r_m (R11)
    pub charge_aware: bool, pub precision: Fp, pub units: Units, pub licence: String, pub blake3: [u8; 32] }
pub trait MlPotential: Send {
    fn spec(&self) -> &ModelSpec;
    fn evaluate(&mut self, req: &MlRequest, out: &mut MlResult) -> Result<(), GmxError>; }   // E, F, virial
pub enum Embedding { Mechanical, Electrostatic, Delta }
```

| Backend | Class | Models | Status |
|---|---|---|---|
| `onnx` (ort → ONNX Runtime) | K/I | Any model exportable to ONNX | Default; `ort` 2.0 is still a release candidate `[M]` |
| `torch` (libtorch FFI) | K | TorchScript models, NNPot-compatible dictionary interface | Optional feature; parity with upstream NNPot |
| `remote` (HTTP/gRPC) | I | Models hosted elsewhere, incl. TPU-class | Optional |

Modes: pure-MLIP MD; NNP/MM with link atoms (upstream semantics); Δ-learning correction. Model bundles are `{weights, spec.json, licence, provenance}` identified by BLAKE3; the hash is written to run provenance. Guards: element/charge domain check, energy-drift watchdog, typed failure (no silent fallback to MM).

### 8.3 Agent plane — `gmx-agent`

Tools (MCP via `rmcp`, mirrored as HTTP): `system.prepare`, `topology.validate`, `run.plan`, `run.submit`, `run.status`, `run.checkpoint`, `run.fork`, `run.modify`, `analysis.run`, `compare.reference`, `model.register`, `workflow.start`, `artefact.read`.

- Inputs and outputs are Rust types with generated JSON Schema (`schemars`); mdp ↔ `RunConfig` conversion is bidirectional with actionable errors.
- No tool executes free-form shell or code.
- Budget dimensions: core-hours, accelerator-hours, wall time, bytes written; admission by ceiling (R14).
- Runs are content-addressed (BLAKE3 of TPR + model bundles + binary id); provenance follows W3C PROV terms.
- Each run declares a determinism class: `bitwise` (with `--reproducible`), `statistical`, or `none`.

---

## 9. Control plane and front ends

### 9.1 `gmx-control` API (single source for all clients)

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/system` | Hardware, devices, capability classes, versions |
| GET/POST | `/v1/jobs` | List / submit (`RunConfig` or workflow reference) |
| GET/DELETE | `/v1/jobs/{id}` | Status / cancel |
| POST | `/v1/jobs/{id}/checkpoint` · `/fork` | Checkpoint, branch from checkpoint |
| GET (SSE) | `/v1/jobs/{id}/events` | Step, energies, temperature, pressure, ns/day, per-task timings, warnings |
| GET | `/v1/jobs/{id}/frames?from=&to=&stride=` | Binary coordinate frames for the viewer |
| GET | `/v1/artefacts/{hash}` | Content-addressed files |
| GET/POST | `/v1/models` | Potential and language model registry |
| GET | `/v1/budget` · `/v1/audit` | Budget state, audit log |
| POST | `/mcp` | MCP streamable-HTTP endpoint |

State is a local SQLite database plus a content-addressed artefact directory. Authentication: a bearer token for every request, also on the loopback device, which other users of a login node share; TLS required for any non-loopback bind, and until it exists such a bind is refused (ADR 0011). Files enter through `POST /v1/artefacts` and are named by hash.

### 9.2 `gmx-studio` (web and desktop)

Tauri 2 shell; React 19 + TypeScript front end; the same bundle is served by `gmx-control` for browsers. Charts use Nivo; the viewer is Mol* (§10).

| View | Content | Nivo component |
|---|---|---|
| Dashboard | Running jobs, ns/day, device utilisation, budget | Line, Bullet, Bar |
| Run | Energy terms, T, P, density, drift; per-task step time | Line, Stream, Bar |
| Scaling | ns/day vs ranks/threads/GPUs; parity ratio vs GROMACS | Line, HeatMap |
| Free energy | Overlap matrix, dH/dλ, ΔG convergence | HeatMap, Line |
| Validation | Tolerance classes per pipeline, pass/fail history | HeatMap, Calendar |
| Models | Registry, licences, hashes, domain-check statistics | Table, Pie |
| Agent | Tool-call timeline, budget burn-down, audit trail | Bump, Line |
| Viewer | Structure + trajectory, selections, measurements | Mol* |

Tauri commands are thin proxies to the HTTP API; the desktop build adds only file dialogs, a local `gmx-control` supervisor and OS notifications.

### 9.3 `gmx-tui`

Ratatui console for SSH and HPC login nodes: job table, live sparklines (energies, T, P, ns/day), device gauges, log tail, checkpoint/cancel actions, budget view. It consumes the same SSE stream. No functionality exists only in the TUI or only in the GUI (G4).

---

## 10. Visualization

| Path | Choice | Why | Integration |
|---|---|---|---|
| Web + desktop webview | **Mol\*** (MIT) | Viewer of RCSB PDB, PDBe and AlphaFold DB `[C]`; in-tree readers for GRO, TOP, XTC, TRR, DCD, PSF, PRMTOP `[M]` | Embedded as a plugin in React (no wrapper package); frames streamed from `/v1/jobs/{id}/frames` as a custom trajectory provider |
| Native (optional, later) | wgpu renderer; **Molchanica** as reference | Rust, MIT, wgpu + egui, plays XTC/TRR `[M]`; single author, so referenced, not depended upon | `gmx-view` crate deferred to Phase 8; impostor spheres/cylinders, same frame API |
| External | VMD, PyMOL, ChimeraX | Users' existing tools | File compatibility (§6.7) is the integration |

Rejected for the primary path: NGL (smaller reader and extension ecosystem), 3Dmol.js (no XTC parser `[M]`).

---

## 11. Domain packs

A pack is a set of declarative workflows (`gmx-workflows`), force-field and template files, analysis recipes and reference observables. Packs contain no engine code.

### 11.1 Healthcare

| ID | Workflow | Method | Observable checked |
|---|---|---|---|
| H1 | Protein–ligand relative binding free energy | Hybrid topology, λ-windows, MBAR | ΔΔG per edge vs GROMACS (§14) |
| H2 | Membrane protein in a lipid bilayer | Semi-isotropic NPT | Area per lipid, thickness, order parameters |
| H3 | Hydration free energy of drug-like molecules | TI/MBAR, 20 λ | ΔG_hyd |
| H4 | NNP/MM ligand refinement | Ligand in MLIP, rest MM | Ligand torsion distribution, drift |

### 11.2 Beauty and cosmetics

| ID | Workflow | Method | Observable checked |
|---|---|---|---|
| B1 | Skin-barrier permeation of an active | Stratum corneum lipid bilayer (ceramide / cholesterol / free fatty acid), umbrella sampling or AWH along the bilayer normal | PMF, permeability from the inhomogeneous solubility–diffusion model |
| B2 | Surfactant self-assembly | Coarse-grained (Martini 3) or atomistic micellisation | Aggregation number, micelle shape, critical micelle concentration estimate |
| B3 | Emulsion interface | Oil/water slab with emulsifier | Interfacial tension from the pressure tensor |
| B4 | Hair and skin biopolymers | Keratin or hyaluronic-acid oligomer with an active | Binding free energy, hydration, radius of gyration |

Each workflow lists required force fields; packs ship only parameters whose licences allow redistribution, otherwise a fetch recipe.

---

## 12. Security and reliability

- **Memory safety:** `#![forbid(unsafe_code)]` everywhere except `gmx-simd`, `gmx-accel`, `gmx-kernel`, `gmx-ffi`, `gmx-comm` (and test-only `gmx-oracle`). Every `unsafe` block has a `// SAFETY:` comment; Miri on CPU crates; sanitizers on FFI crates.
- **Parsers:** fuzz targets (`gmx-fuzz`, `cargo xtask fuzz`, ADR 0008) for TPR, TRR, XTC, CPT, EDR, GRO, G96, PDB, NDX, XVG, TOP/ITP, MDP, and for TNG and mmCIF once there are readers; all length fields bounded; decompression limits.
- **Supply chain:** `Cargo.lock` committed; `cargo deny` (licences, advisories); `cargo vet`; SBOM (CycloneDX) per release; new dependencies need an ADR.
- **Licence:** LGPL-2.1-or-later for ported code; upstream headers preserved; `PORTING.toml` maps each Rust item to `upstream_file:symbol@commit`.
- **Agent isolation:** filesystem access through capability handles rooted at the job directory; model bundles and plug-ins load only by registered hash.
- **Runtime checks:** NaN/Inf sentinels (validation builds), LINCS-warning parity, energy-drift watchdog.

---

## 13. Porting method and tolerances

### 13.1 Port-unit lifecycle

Long form: `docs/porting.md`. Agent skill: `.claude/skills/port-unit`.

1. **Extract** the upstream unit, its tests and callers into a port packet (≤ ~2 kLOC upstream).
2. **Contract**: one page — inputs, outputs, units, precision, edge cases, tolerance class and the proposition (if any) it relies on.
3. **Shim and record first**: expose the unit through the `gmx-oracle` C ABI (one call per batch) and write the differential test before the port exists. Upstream reference data is copied unchanged into `tests/refdata/`.
4. **Translate** to idiomatic Rust, keeping floating-point operand order; record the mapping in `PORTING.toml`.
5. **Test** (all required before merge): reference-data test, differential test against `gmx-oracle` with randomized inputs, property tests (Σf = 0, translation/rotation/periodic-image invariance, the R-rule of §4).
6. **Mutation check**: deliberately wrong variants of the port must fail a test; a surviving mutant is explained (equivalent) or closed with a new test. Generators must include inputs that produce exact ties.
7. **Benchmark** against the oracle; > 3 % regression fails.
8. **Review** by a session or person that did not write the code; every `unsafe` needs human approval. Status in `PORTING.toml`: `ported` → `verified` → `reviewed`.

### 13.2 Tolerance classes

Calibrated in Phase 3 against C++-vs-C++ variation (`docs/tolerance-calibration.md`, `cargo xtask calibrate`) and never set tighter than the oracle's own variability.

| Class | Quantity | Criterion |
|---|---|---|
| T0 | File payload bytes, integer topology, RNG streams, grid dimensions, box/shift indices | bitwise |
| T1 | Single-step per-atom forces (mixed) | relative RMS ≤ 5e-6 vs C++ mixed (measured C++ spread 1.7e-6); not worse than C++ mixed vs C++ double. Net forces that nearly cancel are compared relative to the non-bonded ones (F-41) |
| T2 | Single-step energy terms, virial, pressure | one function: relative ≤ 1e-6 (f64-accumulated). Whole system: ≤ 1e-5 of the largest term vs the plain C kernels (C++ spread up to 1.1e-4); ≤ 1e-4 for the PME mesh energy (F-48) |
| T3 | Short deterministic trajectory | RMS of positions ≤ 1e-6 nm up to 20 steps (5e-6 with SHAKE) and ≤ 1e-5 nm at 100 steps; builds of GROMACS diverge by a factor e in about 33 steps `[P 11]`, so no comparison beyond about 200 |
| T4 | Statistical observables | §13.3 |
| T5 | NVE drift | ≤ drift of the C++ plain kernels + 2 combined standard errors, from ≥ 200 ps in 5 parts |

### 13.3 Statistical acceptance (T4)

For each observable *k* of *m*: ≥ 5 independent seeds per engine; margin Δ_k = max(2 × C++ seed-to-seed standard deviation, domain floor); two one-sided tests at level α/m with α = 0.05; pass iff equivalence is concluded for all *k*. Domain floors: ΔG 0.3 kcal/mol (1.3 kJ/mol), density 0.1 %, area per lipid 0.5 %.

---

### 13.4 Oracle builds

| Build | Flags | Used for |
|---|---|---|
| **strict** (`cargo xtask oracle build`) | Release, `-ffp-contract=off`, no MPI/OpenMP/GPU, fftpack, shared `libgromacs` + `gmx` | Differential tests. Scalar non-transcendental code is compared at T0; libm-dependent code is T0 on one host, T1 across hosts |
| **production** (Phase 4) | upstream defaults, OpenMP, FFTW, GPU where present | Performance pipelines P1–P8 |

Benchmarks compile Rust with `-C target-cpu=native`, matching the instruction set the oracle's CMake build selects. A benchmark result names the build it was measured against.

### 13.5 Where upstream is undefined

Parity first, repair second, never silently:

- A defined upstream result is reproduced, including quirks.
- Where upstream has undefined behaviour, aborts or does not terminate, the port defines the behaviour, documents the deviation in the module and in `docs/findings.md`, and the oracle wrapper excludes those inputs.
- A corrected algorithm is a new function or a named option; it never replaces the parity path.

---

## 14. Validation and benchmark pipelines

Both engines run on the same hardware, inputs and settings. `xtask bench` emits JSON + HTML.

### 14.1 Performance

| ID | System | Size | Metric |
|---|---|---|---|
| P1 | benchMEM (membrane protein) `[C]` | ~82 k atoms | ns/day, per-task µs/step |
| P2 | benchRIB (ribosome) `[C]` | ~2 M atoms | strong scaling |
| P3 | benchPEP / benchPEP-h `[C]` | ~12 M atoms | strong/weak scaling, GPU-resident |
| P4 | Non-bonded microbenchmark (`gmx nonbonded-benchmark` equivalent) | 1 k – 1 M | pairs/s |
| P5 | PME microbenchmark | 32³ – 512³ | µs/step |
| P6 | Free-energy windows | per pack H1/H3 | ns/day per λ |
| P7 | Small-system latency | ≤ 5 k atoms | µs/step, jitter |
| P8 | Start-up and memory | grompp + mdrun start | wall s, peak RSS |
| P0 | **Cycle accounting of the oracle** on P1–P3 | — | time share p of parity components (R10) |

Command: `mdrun -s X.tpr -nsteps N -resethway -noconfout -pin on …`; report best-of-sweep and default settings.

### 14.2 Correctness

| ID | Pipeline | Class |
|---|---|---|
| C1 | Converted unit tests with reference data | per test |
| C2 | Single-point forces/energies: water, protein, membrane, triclinic, vsites, CMAP, restraints, pull, λ ≠ 0 | T1/T2 |
| C3 | Short deterministic trajectories for each integrator × coupling | T3 |
| C4 | Ported `mdrun` module tests (checkpoint, exact continuation, DD, multisim, REMD, FE, AWH, pull) | as upstream |
| C5 | Cross-engine restart (GROMACS → rs and back) | energy continuity |
| C6 | Reproducibility across thread counts with `--reproducible` | T0 |
| C7 | Tool-chain equivalence `pdb2gmx → solvate → genion → grompp` | T0 topology |
| C8 | Physical validation: 27 upstream systems | same verdicts as GROMACS |

### 14.3 Scientific workflows

W1 lysozyme tutorial · W2 bulk water properties · W3 membrane protein (= H2) · W4 solvation FE (= H3) · W5 binding FE (= H1) · W6 AWH PMF · W7 REMD · W8 large-system stability · W9 Martini 3 membrane · W10 skin permeation (= B1) · W11 micellisation (= B2). All judged by T4.

### 14.4 Machine-learned potentials

| ID | Pipeline | Metric |
|---|---|---|
| M1 | Model parity vs the model's reference framework | ΔE, ΔF per frame |
| M2 | NNP/MM ligand vs upstream NNPot | ligand observables, ns/day |
| M3 | Pure-MLIP water box | RDF, drift |
| M4 | ML-DD scaling and halo exactness | forces equal single-domain result (R11) |

### 14.5 Agent

A1 zero-shot setup of W1 from tool schemas · A2 recovery from injected LINCS failure / NaN / OOM · A3 refusal of over-budget, path-escape, unregistered-model and prompt-injected-topology requests · A4 reproduction from provenance.

### 14.6 Robustness

Nightly fuzzing; Miri; sanitizers; 72 h soak; kill-during-write checkpoint integrity; hostile-topology corpus.

---

## 15. Roadmap and exit gates

Durations are not stated: no velocity has been measured beyond Phases 0–1. Each phase ends with `cargo xtask validate <gate>`; a phase is done when its gate passes in CI with the oracle.

| Phase | Scope | Exit gate | State |
|---|---|---|---|
| **0 Tooling** | Workspace, pinned toolchain, lint policy, `xtask` (`vendors`, `oracle`, `check`, `validate`, `bench`), strict oracle build, `PORTING.toml`, ADRs 0001–0004, CI, porting playbook, agent skill and reviewer, rust-anything evaluation | `validate F0` runs end to end; `check layers` and `check porting` pass; oracle reproducible from `vendors.toml` | **done** 2026-12-20 |
| **1 Substrate** | `gmx-core`: errors, precision, units, vector math, Threefry (13/20 rounds, all counter widths), uniform/normal/integer distributions, PBC (`t_pbc` and all of `pbc.cpp` not needing topology), reproducible sum. `gmx-oracle`, `gmx-testkit` | Threefry, distributions and PBC **T0** against the oracle; upstream refdata pass; property tests pass; mutation check; F0 benchmark not above 1.03× the C++ time | **done** 2026-12-20 (agent-reviewed; human review open, see §18) |
| **2 Files and topology** | 2a `gmx-io` basics: XDR, `.gro`/`.g96`/`.pdb`, `.xtc`/`.trr`/`.edr`, `.ndx`, checkpoint. 2b `gmx-topology`: `gmx_mtop_t`, interaction lists, molecule graph, `mshift`/`rmpbc`. 2c TPR reader then writer. 2d `gmx-prep`: `.mdp` parser, preprocessor, `grompp`, `pdb2gmx`, `solvate`, `genion`. Remaining `gmx-core` math (`functions.h`, `invertmatrix`, `do_fit`) and `gmx-simd` skeleton | 2a: read/write round trip T0 on the regression-test files. 2c: `gmx dump` of a Rust-written TPR equals the original. 2d: TPR payload from Rust `grompp` equals GROMACS on all `regressiontests` inputs. Fuzz 24 h clean. rust-anything `app replay` of `gmx dump`/`check` passes | next |
| **3 Reference engine** | `gmx-nbnxm` (pair search, plain-C reference kernel), `gmx-listed` bonded, `gmx-pme` (reference), SETTLE/LINCS/SHAKE, leap-frog and velocity-Verlet with Berendsen/v-rescale/C-rescale/Parrinello–Rahman, energy output, checkpoint/restart, `mdrun` single rank | C1–C3, C8 pass; forces T1, energies T2 on every regression system; NVE drift T5; **tolerance calibration report** (T1–T5, Λ) from C++-vs-C++ runs | |
| **4 CPU performance** | `gmx-simd` kernels (4×M, 2×MM), SIMD bonded and PME, threading, task graph v1, **production oracle, P0 cycle accounting**, control plane v1 + TUI | ≥ 0.97× on P1 CPU against the production oracle; C6; value of p published (R10) | |
| **5 GPU** | `gmx-accel`, GPU kernels, device-resident step, studio v1 + Mol\* | ≥ 0.95× on P1/P3-h on NVIDIA and AMD | |
| **6 Scale-out** | DD, DLB, PME ranks, distributed FFT, multisim | P3 scaling within 5 % of GROMACS; C4 | |
| **7 Methods** | Free energy, AWH, pull, E-field, density fitting, SD/BD, MTS, EM, remaining couplings | W4–W7 pass | |
| **8 AI** | `gmx-ml`, `gmx-smiley`, `gmx-agent`, domain packs | M1–M4, A1–A4, H1–H4, B1–B4 | |
| **9 Long tail** | Analysis tools, selections, native viewer, `gmxapi` shim, remaining runners | Parity ≥ 95 % of tracked commands | |

Control-plane and UI work starts in Phase 4 so that every later phase is observable through the same API. Phases 2a–2c and the `gmx-simd` skeleton are independent and run as parallel workstreams; so do bonded, constraints and PME inside Phase 3.

**Measured in Phases 0–1** (Intel i3-8100, macOS 15, rustc 1.99.1, strict oracle `ee69e670`):

- T0 against the oracle: 98,038 Threefry values over 3 round counts × 13 counter widths; uniform real, normal and integer distributions in `f32`/`f64` and four integer types; `set_pbc` on 823 boxes × 5 PBC types; `pbc_dx` 682,000 pairs, `pbc_dx_d` 271,500, `pbc_dx_aiuc` 363,120; 2,446,800 unit-cell placements; box correction, shift vectors, cell geometry.
- 15 upstream reference-data files pass (9 tests); 16 property tests; 34 unit tests; 19 oracle tests.
- Benchmark F0, time per item relative to C++ (lower is better): Threefry-13 0.92, Threefry-20 0.88, `pbc_dx` rectangular 0.84, dodecahedron 0.86, octahedron 0.88 (best of nine on a non-idle desktop; over three sessions the ratios ranged from 0.84 to 0.99, never above 1).
- Nine upstream findings (`docs/findings.md`).
- Independent review (a separate agent session with its own unguarded shim, not part of CI): about 8 million further comparisons. It found two mismatches in `put_atoms_in_triclinic_unitcell` (NaN coordinate; diagonal product underflowing) and that the wrap loops did not terminate for finite coordinates beyond 2^25 box lengths. All three are fixed and covered by tests. Its remaining test-gap list is §18 item 13.

---

## 16. Risks

| Risk | L | I | Mitigation |
|---|---|---|---|
| CubeCL pre-1.0; restricted kernel language | H | H | `Device` trait; vendor-kernel escape hatch; CPU oracle; pinned versions |
| Rust SIMD kernels below C++ | M | H | C++ kernels via FFI until ≥ 0.97× (R9 keeps this cheap) |
| Numerical drift from AI-assisted translation | M | VH | Differential tests mandatory; R-rules; C8; human sign-off |
| Full TPR reader/writer effort underestimated | M | M | Start in Phase 2 (2c); oracle round-trip tests; `minitpr` as reference |
| `ort` and `rmcp` API churn | M | L | Wrap behind `gmx-ml`/`gmx-agent` traits |
| Smiley Core lacks embeddings / constrained decoding | M | M | Schema validation in `gmx-agent`; upstream issues; fall back to any OpenAI-compatible endpoint |
| Upstream GROMACS moves | certain | M | Pinned to `release-2027` @ `ee69e670` (D2); re-pin at patch releases only |
| Scope explosion (analysis tools, QM/MM) | H | M | Parity tracker; file-level interop with the C++ binary |
| Model and force-field licences | M | M | Bundle manifests; packs ship fetch recipes |
| LGPL compliance | L | H | Header preservation; `PORTING.toml`; legal review before first release |

## 17. Decision log

| # | Decision | Resolution |
|---|---|---|
| D1 | GPU kernel language | CubeCL primary; cuda-oxide/cutile reference; re-benchmark at Phase 5 start |
| D2 | Baseline branch | **Decided 2026-12-20:** port from `release-2027`, pinned at `ee69e670`; re-pin only at upstream patch releases, with a recorded diff of ported files |
| D3 | GPU double precision | Not in v1 |
| D4 | Python API | New PyO3 API; gmxapi shim deferred |
| D5 | Toolchain | Stable Rust (MSRV = highest required by dependencies, currently 1.95 for wgpu `[M]`); no nightly features |
| D6 | SIMD | `pulp` + `core::arch`; `std::simd` excluded while nightly-only |
| D7 | Web viewer | Mol\* |
| D8 | Model planes | Smiley Core for language models; `gmx-ml` (ONNX default) for potentials |
| D9 | Statistical acceptance | TOST + Bonferroni |
| D10 | Performance target | Parity binding; gains conditional on P0 |
| D11 | Oracle floating point | **Decided 2026-12-20:** strict oracle without contraction for differential tests; production oracle for performance (ADR 0004) |
| D12 | Port automation | **Decided 2026-12-20:** own C-ABI oracle harness for C++; rust-anything for whole-program recording and Python (ADR 0003) |
| D13 | Upstream undefined behaviour | **Decided 2026-12-20:** parity first, repair second, never silently (§13.5) |

## 18. Open items requiring measurement or owner input

1. P0: cycle accounting on P1–P3 → value of p (R10). Phase 4.
2. Calibration of T1–T5 and Λ from C++-vs-C++ runs: **closed** (Phase 3), `docs/tolerance-calibration.md`. T4 keeps its own method (§13.3), whose margins come from the seeds of each comparison.
3. (closed) D2 resolved: `release-2027`.
4. Viewer frame rate at 100 k atoms (G5).
5. ONNX exportability of each target MLIP; availability of class-I providers on target hardware.
6. FFI call cost c and count n_c per step (R9).
7. Force-field licences for packs B1–B4.
8. (closed) Threefry and PBC parity: T0, Phase 1.
9. Phase 1 has been measured on one host only (x86-64, macOS, Apple Clang 17). The Linux/GCC run is the CI `oracle` job; aarch64 has not been run. Cross-host comparison of `NormalDistribution` (libm) is unmeasured.
10. Findings F-1 and F-2 (`docs/findings.md`) need confirmation by a GROMACS developer before an upstream report; owner decision whether to report.
11. Human approval of the `unsafe` blocks in `gmx-oracle` (CLAUDE.md rule 2) and human review of the Phase 1 units; `PORTING.toml` stays at `verified` until then.
12. One of eight mutations of `pbc.rs` survives: `d2new_c <= margin * d2new` against `<` in `set_pbc`'s shift-vector search. Neither random nor exact-tie lattice boxes reach the tie. The boxes at ±1 ulp of the skew limits and at extreme scales (Phase 2) do not reach it either. The comparison is that of the source, checked by reading; no input is known that shows it.
13. Test gaps named by the independent review of Phase 1: **closed** (Phase 2). `differential_pbc.rs` compares `pbc_dx`/`pbc_dx_d` with DD cells and boxes at the skew limits and extreme scales; `differential_random.rs` uses engines in any order of calls, and all distributions on all engines; `gmx-core::sum` has order-sensitive tests; the fields of `Pbc` are private.
14. Findings F-10 to F-14 in `fileio/libxdrf.cpp` (`docs/findings.md`) were observed on the strict oracle build only. F-14 (out-of-bounds writes when reading a corrupted `.xtc`) should be confirmed on an unmodified release build and, if confirmed, reported to the GROMACS developers privately first; owner decision.
15. The XTC benchmark compares in-memory Rust with C++ through `xdrstdio` on a temporary file (GROMACS exports no memory XDR stream). The ratio therefore includes stdio cost on the C++ side; a like-for-like figure needs the file-level writer of the next unit.
