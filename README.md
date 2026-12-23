<div align="center">

# gromacs-rs

### Molecular dynamics you can prove, in Rust.

A ground-up Rust port of [GROMACS](https://www.gromacs.org), verified **bit for bit** against the C++ original,<br/>
built for GPUs, AI potentials and autonomous agents.

**by the [Gaussian](https://gaussian.id) R&D Team**

[![ci](https://github.com/rismanmattotorang/gromacs-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/rismanmattotorang/gromacs-rs/actions/workflows/ci.yml)
![status](https://img.shields.io/badge/status-Phase%201%20of%209%20complete-0b7285)
![baseline](https://img.shields.io/badge/baseline-GROMACS%202027.0-1c7ed6)
![rust](https://img.shields.io/badge/rust-stable%20only-e8590c)
![unsafe](https://img.shields.io/badge/unsafe-forbidden%20in%20core-2f9e44)
![licence](https://img.shields.io/badge/licence-LGPL--2.1--or--later-495057)

[Specification](SPECS.md) · [Technical report](paper/gromacs-rs.pdf) · [Roadmap](#roadmap) · [Parity status](docs/parity.md) · [Upstream findings](docs/findings.md)

</div>

---

> [!IMPORTANT]
> **This is an engine under construction, not a replacement for GROMACS yet.** Today it
> prepares and runs simulations on one rank, on processors and on graphics cards, and
> every ported unit is checked against the C++ original (`PORTING.toml`,
> `docs/parity.md`). Runs on several ranks and several of the special methods are not
> ported yet (`docs/phase6-plan.md`, `docs/phase7-plan.md`), and speed is behind GROMACS
> (`docs/phase4-plan.md`). Every number on this page was measured; where something is
> planned, it says so.

## Why

GROMACS is one of the fastest and most trusted molecular dynamics engines in the world:
about 870,000 lines of C and C++, three decades of numerical care. It is also hard to extend
safely, hard to drive from software agents, and tied to a build matrix that predates
today's accelerators and AI models.

**gromacs-rs keeps the physics and replaces the substrate.**

| | |
|---|---|
| **Parity is measured, not claimed** | Every ported unit is compared against the pinned C++ build on hundreds of thousands of inputs. Scalar code must match in every bit. |
| **Proof-guided design** | Fourteen design rules derived from the propositions in the [technical report](paper/gromacs-rs.pdf): what must be exact, what may differ, and by how much. |
| **Memory safety by construction** | `unsafe` is forbidden outside six named crates; the compiler, not a reviewer, enforces layering and error handling. |
| **One kernel source for every GPU** | Planned: kernels written once and compiled for CUDA, ROCm, Metal, Vulkan and WebGPU. |
| **Built for AI** | Planned: machine-learned potentials inside the engine, language models served locally by Smiley Core, and a typed, budgeted tool surface for agents. No tool can run free-form code. |

## Where it stands

<div align="center">

| **3.8 million** | **79 / 79** | **0.84 – 0.92×** | **9** |
|:---:|:---:|:---:|:---:|
| values compared with C++ GROMACS,<br/>all **bit-identical** | tests passing<br/>in the foundation gate | time per item relative to C++<br/>(lower is faster) | findings about<br/>upstream behaviour |

</div>

<sub>Measured 2026-12-20 on an Intel Core i3-8100, macOS 15, rustc 1.99.1, against GROMACS
`release-2027` @ `ee69e670` built without floating-point contraction. One host only;
Linux runs in CI. Reproduce with `cargo xtask validate F0` and `cargo xtask bench F0`.</sub>

### What is verified today

| Component | Upstream | Agreement with C++ | Evidence |
|---|---|---|---|
| Threefry2x64 random engine, 13 / 20 / 40 rounds, 13 counter widths | `random/threefry.h` | bitwise | 98,038 values + upstream known answers |
| Uniform real, normal, uniform integer distributions (`f32`/`f64`, 4 integer types) | `random/*distribution.h` | bitwise | upstream reference data + oracle |
| Periodic boundaries: `set_pbc`, `pbc_dx`, `pbc_dx_aiuc`, shift vectors, unit-cell placement, box checks and correction | `pbcutil/pbc.cpp` | bitwise | 1.3 M distance vectors, 2.4 M placements, 823 boxes × 5 boundary types |
| Physical constants and units | `math/units.h` | bitwise | 30 constants |
| Reproducible `f64` summation (fixed reduction shape) | new | — | property tests |

### Speed of the first kernels

Time per item, Rust ÷ C++, both compiled for the host instruction set:

| Kernel | Rust (ns) | C++ (ns) | Ratio |
|---|---:|---:|---:|
| Threefry2x64, 13 rounds | 3.48 | 3.78 | 0.92 |
| Threefry2x64, 20 rounds | 5.88 | 6.66 | 0.88 |
| `pbc_dx`, rectangular box | 40.7 | 48.7 | 0.84 |
| `pbc_dx`, rhombic dodecahedron | 57.3 | 66.2 | 0.86 |
| `pbc_dx`, truncated octahedron | 65.4 | 74.4 | 0.88 |

Best of nine runs each, on a desktop that was not idle: across three sessions the
ratios ranged from 0.84 to 0.99, never above 1. These are small
scalar kernels against the *strict* oracle build. They show that
bit-exact Rust is not slower than the C++ it replaces. They say nothing yet about
whole-simulation throughput, which the specification targets at ≥ 0.97× of GROMACS on
CPU and which has not been measured.

### What the port found in GROMACS

Porting against an oracle is also an audit. Nine findings so far, each reproduced by a
test ([details](docs/findings.md)); none has been confirmed by the GROMACS developers yet.

- **Minimum image gap.** For some triclinic boxes that pass the box check, `pbc_dx`
  returns a vector below the documented cut-off bound that is not the nearest image
  (87 of 440,249 sampled pairs; standard cells are not affected).
- **Undefined behaviour** in the 64-bit integer distribution for ranges of 2⁶³ or more.
- **Loops that never end** for infinite or very distant coordinates, or a negative box
  diagonal.
- **An out-of-bounds write** in the random engine when it is configured without an
  internal counter (the configuration the integrators use) and drawn from three times.
- A y-for-x slip in the screw-axis branch, an aliasing shift index, and two changes in
  the 2027 random-number code that differ from older descriptions.

The rule: **parity first, repair second, never silently.** Defined upstream results are
reproduced exactly, quirks included; undefined ones get a documented, tested definition.

## How a unit gets ported

```mermaid
flowchart LR
    A[Read upstream<br/>code, tests, callers] --> B[Contract<br/>units, precision,<br/>tolerance class]
    B --> C[C-ABI shim<br/>over pinned GROMACS]
    C --> D[Record the original<br/>before porting]
    D --> E[Translate to<br/>idiomatic Rust]
    E --> F{Differential test<br/>T0 … T5}
    F -- mismatch --> E
    F -- match --> G[Property tests<br/>+ mutation check]
    G --> H[Benchmark<br/>≤ 3 % regression]
    H --> I[Ledger +<br/>independent review]
```

- **The oracle is the judge.** The pinned C++ GROMACS is built from source and called
  in-process, one batch per call. A difference is never fixed by loosening a tolerance.
- **Tests must be able to fail.** Each unit is mutated on purpose; a wrong port has to
  be caught.
- **Nobody reviews their own port.** An independent review of Phase 1 ran 8 million
  further comparisons and found two real mismatches on degenerate inputs (a NaN
  coordinate, boxes of 10⁻³⁰ nm). Both are fixed and are now regression tests.
- **Everything is on the record.** [`PORTING.toml`](PORTING.toml) maps every Rust file
  to its upstream file, symbols, tolerance class and tests, and CI checks it.
- **Made for coding agents.** The loop is packaged as a Claude skill
  ([`.claude/skills/port-unit`](.claude/skills/port-unit/SKILL.md)) with a separate
  reviewer agent, so that units can be ported in parallel under the same gate.

## Architecture

```mermaid
flowchart TB
    subgraph L6["L6 · clients"]
        cli[gmx-cli] ~~~ py[gmx-py] ~~~ studio[Studio · web + desktop] ~~~ tui[terminal console]
    end
    subgraph L5["L5 · control plane"]
        control[gmx-control · HTTP/SSE] ~~~ agent[gmx-agent · typed tools, budgets]
    end
    subgraph L4["L4 · AI"]
        ml[gmx-ml · learned potentials] ~~~ smiley[gmx-smiley · language models]
    end
    subgraph L3["L3 · engine"]
        mdrun[gmx-mdrun · task graph] ~~~ prep[gmx-prep] ~~~ analysis[gmx-analysis]
    end
    subgraph L2["L2 · physics"]
        nbnxm[non-bonded] ~~~ pme[PME] ~~~ listed[bonded] ~~~ constr[constraints]
    end
    subgraph L1["L1 · hardware"]
        simd[gmx-simd] ~~~ accel[gmx-accel · GPU] ~~~ comm[gmx-comm · MPI]
    end
    subgraph L0["L0 · substrate — built and verified"]
        core[gmx-core · RNG, PBC, units, sums]
    end
    L6 --> L5 --> L4 --> L3 --> L2 --> L1 --> L0
    oracle[(gmx-oracle<br/>pinned C++ GROMACS)] -. differential tests .-> L0
    style L0 fill:#d3f9d8,stroke:#2f9e44
    style oracle fill:#e7f5ff,stroke:#1c7ed6
```

Only the green layer exists. A crate may depend on its own layer or below; `cargo xtask
check layers` enforces it. The full design, with contracts and acceptance criteria, is
in [`SPECS.md`](SPECS.md).

## Quick start

Requirements: Rust (the pinned toolchain installs itself via `rustup`), and for the
oracle CMake ≥ 3.28, Ninja and a C++17 compiler.

```bash
git clone https://github.com/rismanmattotorang/gromacs-rs.git
```

```bash
cd gromacs-rs && cargo test --workspace
```

That runs unit, reference-data and property tests. To verify against C++ GROMACS, fetch
the pinned source and build the oracle (about 25 minutes, once):

```bash
cargo xtask vendors fetch
```

```bash
cargo xtask oracle build
```

```bash
cargo xtask validate F0
```

```bash
cargo xtask bench F0
```

A run input file that GROMACS wrote can be simulated on one thread, and an interrupted run
goes on from its checkpoint:

```bash
cargo build --release -p gmx-cli
target/release/gmx mdrun -s topol.tpr -deffnm run
target/release/gmx mdrun -s topol.tpr -deffnm run -cpi
```

This is a reference engine: correct, not fast.

### Watching a run: GROMACS-RS Studio

`gmx-control` is the control plane: it holds the runs, their files and their events.
Built with the feature `studio` it also serves the Studio front end, a page that lists the
runs, draws the energies while they are written, shows the molecules and their
trajectories, and takes selections in PyMOL's language.

```bash
cargo xtask ui build                                   # the front end's bundle
cargo build --release -p gmx-control --features studio
target/release/gmx-control --store ~/.gmx-store        # prints the address and the token
```

The page is served at that address; the token is in the link it prints and never leaves
the machine. Everything the page can do is a request of the same API, so the terminal
console, the command line and an agent can do it too. `gmx selection -s topol.tpr -select
'protein and name CA'` answers from the same crate the page asks.

`cargo xtask ui dev` runs it against a server you started yourself, `cargo xtask ui gate`
is its whole check, and `cargo xtask validate G0` … `G7` are the gates of its phases.
Specification: `docs/gui-spec.md`. Plan: `docs/gui-plan.md`.

Using the substrate (`cargo run -p gmx-core --example readme`):

```rust
use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::random::{RandomDomain, ThreeFry2x64, UniformRealDistribution};

// Minimum-image distance in a rhombic-dodecahedron-like triclinic box (nm).
let cell = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [2.5, 2.5, 3.535_534]];
let pbc = Pbc::new(PbcType::Xyz, &cell)?;
let dx = pbc.dx([0.1, 0.2, 0.3], [4.9, 4.8, 3.4]);

// A per-atom random stream: same numbers on any number of ranks, threads or devices.
let mut rng = ThreeFry2x64::<8>::new(2027, RandomDomain::Thermostat);
rng.restart(/* step */ 1000, /* global atom index */ 42)?;
let u: f32 = UniformRealDistribution::standard().sample(&mut rng)?;
```

## Roadmap

Each phase ends with a gate that runs in CI against the oracle. Details and exit
criteria: [`SPECS.md` §15](SPECS.md#15-roadmap-and-exit-gates).

| | Phase | Delivers | Gate |
|:---:|---|---|---|
| ✅ | **0 Tooling** | Workspace, lint policy, `xtask`, strict oracle build, porting ledger, CI, agent skill | foundation gate runs end to end |
| ✅ | **1 Substrate** | `gmx-core`: RNG, distributions, PBC, units, reproducible sums; oracle harness; test kit | bitwise against C++ |
| ⏭ | **2 Files and topology** | Trajectory and structure formats, topology, TPR read/write, `grompp` | TPR from Rust `grompp` equals GROMACS |
| | **3 Reference engine** | Pair search, non-bonded, PME, bonded, constraints, integrators, `mdrun` | forces, energies, 27 physical-validation systems |
| | **4 CPU performance** | SIMD kernels, threading, task graph, control plane, terminal console | ≥ 0.97× of GROMACS on CPU |
| | **5 GPU** | Portable GPU kernels, device-resident step, Studio with Mol\* | ≥ 0.95× on NVIDIA and AMD |
| | **6 Scale-out** | Domain decomposition, PME ranks, multi-simulation | scaling within 5 % |
| | **7 Methods** | Free energy, AWH, pulling, enhanced sampling | equivalence tests |
| | **8 AI** | Learned potentials, Smiley Core, agent tools, healthcare and cosmetics packs | potential parity, agent safety tests |
| | **9 Long tail** | Analysis tools, selections, native viewer | ≥ 95 % of tracked commands |

## Repository

```
crates/gmx-core      L0 substrate: errors, units, math, Threefry, distributions, PBC, sums
crates/gmx-topology  L0 topology data model, local topology
crates/gmx-io        L0 file formats: XDR, XTC, TRR, EDR, checkpoints, GRO, G96, PDB, index files, run input files
crates/gmx-simd      L0 vector code chosen at run time, scalar reference (skeleton)
crates/gmx-bonded    L1 bonded forces, listed pairs, position restraints (scalar)
crates/gmx-nbnxm     L1 non-bonded parameters, tables, pair search, reference and vector kernels, kernel for perturbed atoms
crates/gmx-pme       L1 PME, plain Ewald sum, long-range corrections
crates/gmx-constraints L1 SETTLE, SHAKE, RATTLE, LINCS, virtual sites
crates/gmx-integrate L2 leap-frog, velocity Verlet, SD, BD, coupling, COM removal, the step loop, energy output
crates/gmx-prep      L3 preparation of runs: pdb2gmx, topologies, parameters, grompp
crates/gmx-cli       L6 the program gmx: pdb2gmx, editconf, solvate, insert-molecules, grompp, genion, mdrun
crates/gmx-oracle    C-ABI shim over the pinned C++ GROMACS, differential tests
crates/gmx-testkit   deterministic generators, standard boxes, bit and ulp comparisons
crates/gmx-fuzz      fuzz targets for the file readers (`cargo xtask fuzz all 60`)
xtask/               vendors · oracle · check · validate · bench
tests/refdata/       reference data from the GROMACS test suite, unchanged
docs/                ADRs, porting playbook, parity status, upstream findings
paper/               technical report with the proofs behind the design rules
SPECS.md             the normative specification
PORTING.toml         ledger: Rust file → upstream file, symbols, tolerance, tests
```

## Documents

| | |
|---|---|
| [`SPECS.md`](SPECS.md) | Scope, architecture, numerical contracts, validation pipelines, roadmap |
| [`paper/gromacs-rs.pdf`](paper/gromacs-rs.pdf) | Technical report: thirteen propositions and one theorem behind the design rules |
| [`docs/porting.md`](docs/porting.md) | The porting playbook |
| [`docs/parity.md`](docs/parity.md) | What is ported, at which tolerance class |
| [`docs/findings.md`](docs/findings.md) | What the port found in upstream |
| [`docs/adr/`](docs/adr) | Decision records: toolchain, dependencies, rust-anything, strict oracle |
| [`CLAUDE.md`](CLAUDE.md) | Rules for humans and agents working in this repository |

## Licence and attribution

gromacs-rs is free software under the **GNU Lesser General Public License, version 2.1
or later** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Files translated from GROMACS
keep the upstream copyright header. GROMACS is the work of the GROMACS development
teams; if you use results that depend on its algorithms, cite GROMACS.

gromacs-rs is an independent project. It is **not affiliated with or endorsed by the
GROMACS project**, and results produced with it must not be reported as GROMACS results.

<div align="center">
<br/>

Built by the **Gaussian R&D Team** · [gaussian.id](https://gaussian.id)

</div>
