<div align="center">

<img src="docs/assets/hero.svg" alt="gromacs-rs: molecular dynamics you can verify. GROMACS rebuilt in Rust and checked against the C++ original." width="100%">

<br/>

[![ci](https://github.com/rismanmattotorang/gromacs-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/rismanmattotorang/gromacs-rs/actions/workflows/ci.yml)
![release](https://img.shields.io/badge/release-0.1.0%20pre--release-b7791f)
![baseline](https://img.shields.io/badge/baseline-GROMACS%202027.0-1d4ed8)
![rust](https://img.shields.io/badge/rust-stable-0b2a6f)
![licence](https://img.shields.io/badge/licence-LGPL--2.1--or--later-52607b)

**[Website](https://rismanmattotorang.github.io/gromacs-rs/)** &nbsp;·&nbsp;
**[Quick start](#quick-start)** &nbsp;·&nbsp;
**[Technical report](paper/gromacs-rs.pdf)** &nbsp;·&nbsp;
**[Specification](SPECS.md)** &nbsp;·&nbsp;
**[Status](#status-and-roadmap)**

</div>

<br/>

[GROMACS](https://www.gromacs.org) is one of the most trusted engines for simulating how
molecules move, in drug discovery, materials and life science. **gromacs-rs keeps its
physics, file formats and commands, and rebuilds what is underneath in Rust**: memory
safety from the compiler, results that do not depend on the thread count, and a typed
control plane that people and software can drive.

> [!IMPORTANT]
> **Pre-release.** For production science, use GROMACS. gromacs-rs is slower today and
> parts of it are still in progress; see [status](#status-and-roadmap).

<div align="center">

| **174 / 174** | **T0** | **1 = 4** | **7** |
|:---:|:---:|:---:|:---:|
| ported items in the ledger<br/>marked verified | bit-for-bit agreement wherever<br/>exact agreement is possible | threads write the same<br/>trajectory, byte for byte <sup>1</sup> | familiar <code>gmx</code><br/>commands |

</div>

## Why gromacs-rs

<table>
<tr>
<td width="33%" valign="top">

### Verified

The C++ GROMACS is built from source and called next to the Rust code on the same inputs.
It is the judge. A mismatch is traced to its cause, never hidden behind a looser tolerance.

</td>
<td width="33%" valign="top">

### Reproducible

Work is divided by the size of the system, never by the number of threads, and random
numbers are keyed by seed, step and atom. On the CPU there is no separate slow
"reproducible mode".

</td>
<td width="33%" valign="top">

### Safe to change

`unsafe` is confined to six named crates. Layering is checked automatically. Physics
lives in small crates with their own tests, so a change shows what it breaks.

</td>
</tr>
<tr>
<td width="33%" valign="top">

### Compatible

Reads and writes TPR, XTC, TRR, EDR, CPT, GRO, G96 and PDB. `pdb2gmx`, `editconf`,
`solvate`, `insert-molecules`, `genion`, `grompp` and `mdrun` keep their names and options.

</td>
<td width="33%" valign="top">

### Traceable

Every run on the control server has a manifest that names its inputs and outputs by hash,
and can be submitted again from that manifest.

</td>
<td width="33%" valign="top">

### Grounded in proof

Thirteen propositions and one theorem in the [technical report](paper/gromacs-rs.pdf)
settle what must be exact, what may differ and by how much.

</td>
</tr>
</table>

## What works today

| Area | Included |
|---|---|
| **Dynamics** | Leap-frog, two forms of velocity Verlet, stochastic and Brownian dynamics |
| **Minimisation** | Steepest descent, conjugate gradients, L-BFGS |
| **Forces** | Cluster pair lists with vector kernels, PME and plain Ewald, bonded terms, restraints |
| **Constraints** | SETTLE, SHAKE, RATTLE, LINCS, virtual sites |
| **Ensembles and methods** | Temperature and pressure coupling, pulling, free-energy perturbation |
| **Analysis** | RMSD, RMSF, radius of gyration, MSD, density, RDF, SASA, hydrogen bonds, order parameters |
| **Interfaces** | `gmx` command line, terminal console, Studio for the browser, HTTP/SSE control API |
| **Graphics cards** | Kernels written with `wgpu`; still to be tested on NVIDIA and AMD hardware |

## Studio

Watch a run while it happens: live energies, a 3D viewer built on Mol\*, selections in
PyMOL's language, trajectory analyses and a report for every run. Building the front end
needs Node.js.

<div align="center">
<img src="site/img/studio-viewer-1400.webp" alt="GROMACS-RS Studio showing a molecule in its 3D viewer, with a selection command line and a trajectory player" width="92%">
</div>

```bash
cargo xtask ui build
```

```bash
cargo run --release -p gmx-control --features studio -- --store ~/.gmx-store
```

The program prints the address and the access token.

## Quick start

You need Git, a C linker and Rust through [`rustup`](https://rustup.rs). The pinned
toolchain installs itself. No GROMACS installation is needed for the first run.

```bash
git clone https://github.com/rismanmattotorang/gromacs-rs.git
```

```bash
cd gromacs-rs
```

```bash
cargo build --release -p gmx-cli
```

Simulate the included box of 5,184 water atoms; the end of `target/water.log` shows the
speed:

```bash
target/release/gmx mdrun -s tests/refdata/ranks/water.tpr -deffnm target/water -nsteps 2000
```

<details>
<summary><b>Prepare your own system</b></summary>

<br/>

Force fields are data files of GROMACS. Fetch its source, or point `GMXLIB` at the `top`
folder of an installed GROMACS.

```bash
cargo xtask vendors fetch gromacs
```

```bash
export GMXLIB="$PWD/vendors/gromacs/share/top"
```

```bash
target/release/gmx grompp -f grompp.mdp -c conf.gro -p topol.top -o topol.tpr
```

```bash
target/release/gmx mdrun -s topol.tpr -deffnm run
```

Continue an interrupted run from its checkpoint:

```bash
target/release/gmx mdrun -s topol.tpr -deffnm run -cpi
```

</details>

<details>
<summary><b>Check it against C++ GROMACS</b></summary>

<br/>

Needs CMake 3.28 or later, Ninja and a C++17 compiler. The build takes about 25 minutes,
once; the comparison can take an hour or more.

```bash
cargo xtask vendors fetch
```

```bash
cargo xtask oracle build
```

```bash
cargo xtask validate F0
```

</details>

<details>
<summary><b>Use it as a library</b></summary>

<br/>

```rust
use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::random::{RandomDomain, ThreeFry2x64, UniformRealDistribution};

// Minimum-image distance in a triclinic box (nm).
let cell = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [2.5, 2.5, 3.535_534]];
let pbc = Pbc::new(PbcType::Xyz, &cell)?;
let dx = pbc.dx([0.1, 0.2, 0.3], [4.9, 4.8, 3.4]);

// A per-atom random stream, independent of how the work is divided.
let mut rng = ThreeFry2x64::<8>::new(2027, RandomDomain::Thermostat);
rng.restart(/* step */ 1000, /* global atom index */ 42)?;
let u: f32 = UniformRealDistribution::standard().sample(&mut rng)?;
```

```bash
cargo run -p gmx-core --example readme
```

</details>

## Verification

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/verification-dark.svg">
  <img src="docs/assets/verification-light.svg" alt="Seven steps: read upstream, write the contract, record the C++ behaviour, port, compare, attack with property tests and planted faults, sign off." width="100%">
</picture>

Not every comparison can be exact, so each one has a declared class:

| Class | What is compared | Has to be |
|:---:|---|---|
| **T0** | File contents, random numbers, grid sizes, single functions | Equal in every bit |
| **T1** | Forces on all atoms, one step | Within 5 × 10⁻⁶, relative RMS |
| **T2** | Energies and virial | Within 10⁻⁵ of the largest term (10⁻⁴ for PME mesh energy) |
| **T3** | Positions in a short run | Within a calibrated envelope |
| **T4** | Averages over long runs | Statistically equivalent |
| **T5** | Energy drift | No worse than GROMACS, within error |

[`PORTING.toml`](PORTING.toml) maps every ported item to its C++ source, tolerance and
tests. Porting is also an audit: odd or undefined upstream behaviour is written down in
[`docs/findings.md`](docs/findings.md). The GROMACS developers have not confirmed these
findings.

## Performance

The goal on the CPU is **at least 0.97×** the speed of a production build of GROMACS.
**It is not met yet.**

| System | Threads | gromacs-rs, ms/step | GROMACS, ms/step | Relative speed |
|---|:---:|---:|---:|---:|
| Water, 21,087 atoms | 1 | 15.6 | 11.7 | 0.75× |
| Water, 21,087 atoms | 2 | 9.1 | 6.2 | 0.69× |
| Water, 21,087 atoms | 4 | 5.2 | 3.1 | 0.60× |
| Protein in water, 4,684 atoms | 1 | 3.68 | 3.00 | 0.81× |
| Protein in water, 4,684 atoms | 4 | 1.93 | 0.97 | 0.50× |

<sub>Fastest of three runs, 2026-12-23, Intel Xeon 2.1 GHz with AVX-512, four cores,
against the production build of GROMACS 2027.0. The standard public benchmarks have not
been run. Method and analysis: <a href="docs/phase4-plan.md">docs/phase4-plan.md</a>.</sub>

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" alt="Seven layers from top to bottom: clients, control, intelligence, preparation, engine, kernels and substrate, with the C++ GROMACS checking the three lowest." width="100%">
</picture>

A crate may use its own layer or those below, never those above, and
`cargo xtask check layers` enforces it. Contracts and acceptance criteria are in
[`SPECS.md`](SPECS.md). The test crates, `xtask` and the fuzz targets are left out of the
picture.

## Status and roadmap

A phase counts as done only when its test gate passes. Several are in progress at once.

| Phase | State | What is there, and what is missing |
|---|:---:|---|
| **0** Tooling | ✅ Done | Pinned toolchain, C++ comparison build, ledger, automatic checks |
| **1** Substrate | ✅ Done | Random numbers, periodic boxes and units equal to C++ in every bit |
| **2** Files and topology | 🔷 In progress | Formats and preparation work. Open: long fuzzing, settings `grompp` still refuses |
| **3** Reference engine | 🔷 In progress | Whole runs agree with GROMACS to rounding. Open: physics checks |
| **4** CPU performance | 🔷 In progress | Vector kernels, threads, control plane, terminal console. Speed gate open |
| **5** Graphics cards | 🔷 In progress | Kernels and Studio written. Needs testing on NVIDIA and AMD |
| **6** Several ranks | 🔷 In progress | Message passing and cell choice done. Atom exchange next |
| **7** Methods | 🔷 In progress | Free energy and pulling work. Open: AWH, enforced rotation, multiple time stepping |
| **8** AI and packs | ⚪ Planned | Learned potentials, local language models, budgeted agent tools |
| **9** Long tail | ⚪ Planned | Remaining analysis tools and commands, native viewer |

Eleven [workflow packs](packs/) for healthcare and cosmetics, such as membrane proteins
and skin permeation, are drafted. Most need steps this build cannot run yet, and the
planner says which.

## Documentation

| | |
|---|---|
| [Technical report](paper/gromacs-rs.pdf) | Source audit, proofs, architecture and roadmap. It predates most of the engine |
| [Specification](SPECS.md) | Scope, numerical contracts and test gates |
| [Parity status](docs/parity.md) | What is ported, and how closely it matches |
| [Porting playbook](docs/porting.md) | How a unit moves from C++ to Rust |
| [Studio specification](docs/gui-spec.md) | The browser and desktop interface |
| [Decision records](docs/adr) | Why each dependency and design was chosen |
| [Repository rules](CLAUDE.md) | For people and agents working on the code |

## Citation, licence and attribution

```bibtex
@techreport{gromacsrs2026,
  title       = {gromacs-rs: A Proof-Guided Rust Port of GROMACS with Heterogeneous
                 Acceleration, Local AI Integration and a Modern Control Plane},
  author      = {{Gaussian R\&D Team}},
  institution = {Gaussian.id},
  type        = {Technical Report},
  year        = {2026},
  month       = dec,
  url         = {https://github.com/rismanmattotorang/gromacs-rs}
}
```

gromacs-rs is free software under the **GNU LGPL, version 2.1 or later**
([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Files translated from GROMACS keep the
upstream copyright header. If your results depend on its algorithms, cite GROMACS.

gromacs-rs is an independent project, **not affiliated with or endorsed by the GROMACS
project**. Do not report its results as GROMACS results.

<sub><sup>1</sup> On the CPU. Results on a graphics card are not reproducible to the last
bit. See <a href="docs/adr/">ADR 0010 and 0012</a>.</sub>

<div align="center">
<br/>

Built by the **Gaussian R&D Team** &nbsp;·&nbsp; [gaussian.id](https://gaussian.id) &nbsp;·&nbsp; Indonesia

</div>
