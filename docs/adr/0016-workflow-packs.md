# ADR 0016 — Workflow packs are data, in TOML

Status: accepted (Phase G4) · Date: 2026-12-23 · Rules: SPECS §5, CLAUDE.md rules 1, 4

New dependencies of `crates/gmx-workflows` (L3): `toml` 1.2 (already pinned in `xtask`)
and `serde` 1 with `derive` (already a dependency of `gmx-control`). Nothing new enters
the workspace's dependency tree.

## Context

The work this project is built for — skin barrier and permeation, emulsions, film
formation, hair, UV filters, and the healthcare bindings behind them — is not one
simulation. It is a sequence: build a system, equilibrate it, run windows or rounds,
analyse, report. Today a person assembles that sequence by hand from `grompp`, `mdrun` and
a pile of shell, and the knowledge of what order and what settings lives in the person.

The sequence could be written as Rust (a function per workflow), as a script language, or
as data.

## Decision

- **A pack is data.** `packs/<domain>/<id>.toml` holds the metadata, a typed parameter
  schema, the steps and their order, what each step needs, what it costs, what it
  produces, and **what the result does not mean**. `crates/gmx-workflows` reads and
  validates it; `gmx-control` serves it; the Studio wizard is generated from the schema.
  No pack ships engine code.
- **TOML, with `serde`.** It is the format the repository already reads (`PORTING.toml`,
  `vendors.toml`, `Cargo.toml`), a person can edit it without a tool, and a diff of it is
  readable in a review — which matters, because a pack encodes scientific choices that
  have to be reviewable.
- **A pack says what it cannot do.** Every workflow carries `caveats`: B1's permeability
  is model-dependent, H5's MM/PBSA is a ranking and not a measurement. The wizard shows
  them before the run, not in a footnote after it. A pack also names the `reference`
  observable that was used to check the pack itself.
- **Every step declares its `needs`.** A step that needs PLUMED, an MLIP, a docking
  program or an analysis this build does not have says so by name. The planner then
  answers, per step, whether this build can run it — rather than starting a graph that
  fails three hours in.
- **Validation is part of loading.** Unknown step ids in `after`, cycles, a parameter
  referenced by a step but not declared, a default outside its own bounds: each is an
  error with the pack's file and the offending name, at load, not at run.

## Consequences

- A new workflow is a file, and a change to one is a diff a scientist can read. It does
  not need a Rust compiler, and it cannot crash the control plane.
- A pack can describe more than this build can run. That is deliberate: the packs
  describe the field's real workflows, and the planner is honest about which steps this
  engine can execute today. The alternative — shipping only what runs — would hide the
  roadmap from the people who need it.
- TOML has no loops or conditions. A step may `repeat` a parameter's number of times
  (which is what solvent evaporation and λ windows need) and nothing more. Anything more
  complicated belongs in a crate, not in a pack.

## Running a workflow, and where that state lives

Added when G4 was finished. Planning a workflow and running one are kept apart on
purpose, and the second was built so that it cannot quietly do more than the first
showed.

- **The state machine is in `gmx-workflows` (`progress.rs`), not in the control plane.**
  `Progress` is a plan plus where each step stands, and it is plain data: serialising it
  and reading it back *is* resumption. The control plane keeps it in the store as one
  piece of JSON, so a server that restarts takes up what the last one left running by
  reading it and asking the jobs how they ended. Nothing of a workflow lives only in a
  running task, which is the failure that makes a "resume" button a lie.
- **Deciding what may run next is not running it.** `Progress::ready` says which steps
  may start; who submits them is the caller's. That is what lets the same machine be
  driven by the control plane, by a test, or by a person working by hand.
- **A failed step takes what waited for it.** Each affected step is marked skipped with
  the step it was waiting for named. The alternative — leaving them waiting for ever —
  reads on a screen as "still working".
- **The conductor (`gmx-control/src/conductor.rs`) submits only what the plan allowed.**
  This build has no `grompp`, so it makes no run input files: a step that is to run must
  be given one by hash, and a step with no file is written down as not run, with that
  reason. A step a file *was* given for does not wait for the steps that would have made
  it, and the step says so in words. This is how the packs are actually used: the
  preparation happens elsewhere and the run input file is handed over.
- **The planner was tightened to match.** A step is now blocked by what its kind needs
  (`build`, `grompp`, `mdrun`, `report`) as well as by what it declares in `needs`. Before
  this, a `build` step with no `needs` looked runnable, which was not true of any build.
- **`-maxwarn` is refused in the server.** Past zero it takes a written reason of at least
  twenty characters; above ten it is refused whatever the reason. The page shows the
  reason field only when the number is raised — but the page is not where this is
  enforced, because a client can be rewritten and the server cannot be talked round.
- **`serde_json` as a dev-dependency of `gmx-workflows`.** Only the tests need it, to
  check that a workflow is taken up again from what was written down; the crate itself
  chooses no format. It is already a workspace dependency of `gmx-control`, so nothing new
  enters the build.
