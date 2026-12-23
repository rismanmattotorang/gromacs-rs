# CLAUDE.md — gromacs-rs

Rust port of GROMACS by the Gaussian R&D Team. Read `SPECS.md` before any design work;
it is normative. `paper/gromacs-rs.pdf` holds the proofs behind the design rules.

## Ground truth

- **Oracle:** `vendors/gromacs` on branch `release-2027`, pinned at commit `ee69e670` (version 2027.0). The C++ code and
  its tests decide whether Rust code is right. Never "fix" a difference by loosening a
  tolerance; find the cause.
- **Spec:** `SPECS.md`. If code and spec disagree, stop and raise it; do not silently
  pick one.
- **References:** `vendors/README.md` says what each vendored project is for. Reference
  projects are read, not copied; check the licence column first.

## Repository layout

```
crates/      gmx-* library crates (layers L0–L6, see SPECS §5)
               gmx-core     L0    errors, units, math, Threefry RNG, PBC, reproducible sum
               gmx-topology L0    interaction functions, parameters, atoms, molecule types, mtop
               gmx-io       L0    XDR, XTC, TRR, EDR, CPT, GRO, G96, PDB, index files, TPR (Phase 2 in progress)
               gmx-simd     L0    vector code chosen at run time, scalar reference
               gmx-accel    L0    graphics cards: memory, kernels, streams of work (`wgpu`)
               gmx-bonded   L1    scalar bonded kernels, pairs, restraints, listed-forces driver; bonds, angles, dihedrals and pairs on graphics cards (`mdrun -bonded gpu`)
               gmx-nbnxm    L1    non-bonded parameters, tables, pair search, reference kernel, cluster pair lists, vector kernel, kernel for graphics cards (`mdrun -nb gpu`)
               gmx-parallel L0    teams of threads (`rayon`); their number never changes a result; ranks that pass messages (`ranks`)
               gmx-fft      L1    Fourier transforms of real grids: `rustfft`, and a reference
               gmx-pme      L1    PME, plain Ewald sum, long-range corrections (Phase 3), also on graphics cards (`mdrun -pme gpu`)
               gmx-domdec   L1    domain decomposition: the unit cell, the reach of interactions and the smallest cell, the grid of cells for a number of ranks (Phase 6 in progress; update groups are in gmx-constraints, the whole set-up in gmx-integrate::domain_setup)
               gmx-constraints L1 SETTLE (scalar path), SHAKE/RATTLE, LINCS, all together, virtual sites; the first and third on graphics cards
               gmx-integrate L2   leap-frog, velocity Verlet, SD, BD, coupling, COM removal, the step loop, energy output; steps on graphics cards (`mdrun -update gpu`); energy minimization by steepest descent, conjugate gradients and L-BFGS
               gmx-select   L1    the selection language: lexer, parser, evaluator (PyMOL's grammar, ADR 0015)
               gmx-analysis L2    analyses over frames: RMSD, RMSF, Rg, MSD, density, RDF, SASA, hydrogen bonds, order parameters
               gmx-workflows L3   workflow packs as data (TOML), the planner, and where a running workflow stands (ADR 0016)
               gmx-prep     L3   preparation of runs: topologies, parameters, `grompp`
               gmx-control  L5   the control plane: jobs, events, frames, structures, selections, analyses, packs,
                                 workflows, run reports and manifests; serves Studio
               gmx-cli      L6   the program `gmx`: `pdb2gmx`, `editconf`, `solvate`, `insert-molecules`, `grompp`, `genion`, `mdrun`, `selection`
               gmx-oracle   test  C-ABI shim over the pinned C++ GROMACS (differential tests)
               gmx-testkit  test  deterministic generators, standard boxes, comparisons, refdata
               gmx-fuzz     test  fuzz targets for the file readers
apps/        gmx-studio/ui  the Studio front end (Vite + React + Nivo + Mol*); `cargo xtask ui …` builds,
                              lints and tests it, `cargo xtask validate G0…G7` is its gate, and
                              `gmx-control --features studio` serves it. Specification: docs/gui-spec.md,
                              plan: docs/gui-plan.md. The desktop shell (Tauri 2) is phase G6.
             gmx-tui (Ratatui)                                                [not started]
packs/       healthcare/, cosmetics/ workflow packs (no engine code): B1-B6, H1-H5
tests/       refdata (upstream XML, unchanged), regression, physval, bench
xtask/       build / check / bench / validate orchestration
vendors/     reference sources — do not edit, do not build by default; pins in vendors.toml
tools/       rust-anything clone and install (git-ignored; see docs/adr/0003)
docs/        ADRs, porting.md (playbook), parity.md, findings.md, draft spec
paper/       technical report (LaTeX; build with tectonic)
PORTING.toml ledger of every ported file → upstream file, symbols, tolerance, tests
```

Current state (2026-12-22): **Phases 0 and 1 are done** (SPECS §15); **Phase 2 is in
progress**. Bit-exact against the oracle: Threefry, the distributions, all of `pbc.cpp`
that needs no topology, XDR, the XTC codec, XTC/TRR/EDR/CPT/GRO/G96/PDB and index files, the
topology data model (`gmx-topology`), run input files (`gmx-io::tpr`, reading
versions 58–140 and writing 140) and, from Phase 3, the local topology, all listed
forces with distance and orientation restraints (`gmx-bonded`), the non-bonded constants, tables and
reference kernel (`gmx-nbnxm`, with a pair search whose pair set is exact), the cluster
pair lists of the CPU (the vector kernel on them is T1), PME and the
plain Ewald sum (`gmx-pme`; transform and solver T1, the rest bit-exact), SETTLE,
SHAKE, LINCS and virtual sites (`gmx-constraints`), the integrators (leap-frog, velocity
Verlet, SD, BD), temperature and pressure coupling, removal of centre-of-mass motion,
energy output, pulling and the step loop with checkpoints and free-energy perturbation
(`gmx-integrate`), and `gmx mdrun` on one
thread (`gmx-cli`). Of 2d `gmx grompp` exists (`gmx-prep`, byte-identical
run input files; without AWH and enforced rotation), `gmx editconf`,
`gmx solvate`, `gmx insert-molecules`, `gmx genion` and `gmx pdb2gmx`. `docs/parity.md` says what exists; `docs/phase3-plan.md` is the
plan for the reference engine, `docs/phase4-plan.md` the plan for speed,
`docs/physical-validation.md` the tests of the physics.

## Commands

```bash
cargo build --workspace
cargo test --workspace                       # differential tests need the oracle
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
cargo xtask vendors fetch [--all | NAME…]    # pinned sources into vendors/ (default: gromacs)
cargo xtask oracle build                     # strict C++ GROMACS (-ffp-contract=off), ~25 min once
cargo xtask oracle build <none|double|production>  # further builds: calibration of tolerances, benchmarks
cargo xtask oracle status
cargo xtask bench <P1|P2|P3|FILE.tpr>        # whole runs against the production build (docs/phase4-plan.md)
cargo xtask calibrate                        # C++ against C++ and the port, ~11 min (docs/tolerance-calibration.md)
cargo xtask check all                        # layering, unsafe policy, PORTING.toml
cargo xtask validate F0 [--no-oracle]        # the foundation gate: fmt, checks, clippy, tests, docs
cargo xtask validate <pipeline>              # C1..C8, M1..M4, A1..A4 (SPECS §14): says which phase
cargo xtask bench F0                         # Rust vs oracle, names the hardware
cargo xtask gpu [--vendor nvidia|amd]        # tests and times on the graphics cards of the machine (docs/gpu-testing.md)
cargo xtask fuzz all 60                      # libFuzzer on the file readers, seconds each (ADR 0008)
cd paper && tectonic -X compile gromacs-rs.tex
```

Before saying a change is done, run `cargo xtask validate F0`. Without the oracle
(`GMX_ORACLE_REQUIRED` unset) differential tests compile to no-ops and pass vacuously:
that is not verification.

## Hard rules

1. **Layering.** A crate depends only on its own layer or below (SPECS §5.1). L0–L2 have
   no async runtime, no network, no UI dependency.
2. **`unsafe`.** Allowed only in `gmx-simd`, `gmx-accel`, `gmx-kernel`, `gmx-ffi`,
   `gmx-comm` and test-only `gmx-oracle`. Every block needs a `// SAFETY:` comment and
   human approval. All other crates carry `#![forbid(unsafe_code)]`.
3. **Stable Rust only.** No nightly features; no `std::simd`. Use `pulp` + `core::arch`.
4. **Precision.** State and forces `f32`; system-wide sums (energies, virial, shift
   forces, dH/dλ) and constraint math `f64`. Never accumulate a system-wide sum in `f32`.
5. **Integrator structure.** Keep the kick/drift factorisation and the upstream position
   of constraints and coupling. No merged or reordered updates.
6. **RNG.** Threefry2x64 with 13 rounds (`DefaultRandomEngine`) and 20 rounds, keyed only
   by (seed, RandomDomain, step, global atom index). Bit-exact with the oracle.
7. **FFI granularity.** Foreign code is called per kernel, never per pair or per atom.
8. **No new dependency without an ADR** in `docs/adr/`. Check that the crate exists and
   its licence is compatible; never invent crate names or versions.
9. **Errors.** Libraries return `Result<_, GmxError>`; no `unwrap`/`expect`/`panic!` on
   input-dependent paths; no `process::exit`.
10. **Agent surface.** No tool may execute free-form commands or code. Every tool is
    typed, schema-described and admitted against the budget.
11. **Licence.** Ported files are LGPL-2.1-or-later and keep the upstream header. Record
    every ported item in `PORTING.toml` as `rust_item -> upstream_file:symbol@commit`.

## Port-unit workflow

Use the `port-unit` skill; `docs/porting.md` is the long form. For each unit (≤ ~2 kLOC
of upstream code):

1. Read the upstream source, its tests and its callers in `vendors/gromacs`.
2. Write the behavioural contract (inputs, outputs, units, precision, edge cases,
   tolerance class, which design rule R1–R14 applies) in the PR description.
3. Expose the unit in the `gmx-oracle` shim (one call per batch) and write the
   differential test first.
4. Translate to idiomatic Rust — not line by line — keeping floating-point operand order.
5. Add all three: reference-data test, differential test against `gmx-oracle`, property
   tests (Σf = 0, translation / rotation / periodic-image invariance, plus the R-rule).
6. Mutation check: deliberately wrong variants must fail a test.
7. Benchmark against the oracle; a regression above 3 % blocks the merge.
8. Update `PORTING.toml`, `docs/parity.md` and, if upstream surprised you, `docs/findings.md`.
9. Request review from a session or person that did not write the code (`port-reviewer`).

Where upstream has undefined behaviour, aborts or loops forever: define the behaviour,
document the deviation, never change a defined upstream result (SPECS §13.5).

A unit without a differential test is not done.

## Tolerance classes (SPECS §13.2)

T0 bitwise · T1 single-step forces · T2 energies/virial · T3 short trajectory inside the
calibrated envelope · T4 equivalence tests (TOST, Bonferroni) · T5 NVE drift. State the
class of every comparison. Never compare long trajectories for equality.

## Reporting

- Say what was measured, what was derived and what is assumed. Mark anything unmeasured
  as such; SPECS §18 lists the open measurements.
- Do not state a performance number for gromacs-rs that was not produced by
  `cargo xtask bench` on named hardware.
- If a test fails, report the failing output; do not weaken the test.

## Front ends

- All clients talk to `gmx-control` over the HTTP/SSE API in SPECS §9.1. Do not add
  functionality that exists in only one client.
- Charts: Nivo. Viewer: Mol* embedded directly (no wrapper package). Desktop: Tauri 2
  commands are thin proxies to the API.
- Smiley Core (`vendors/smiley`) is reached at its OpenAI-compatible endpoint; treat
  model output as untrusted input and validate against the tool schema.

## Commit conventions

- Conventional prefix with crate scope: `feat(gmx-io): …`, `test(gmx-core): …`.
- Ported code: add a trailer `Ported-from: <upstream path>@ee69e670`.
- Keep PRs to one port unit.
