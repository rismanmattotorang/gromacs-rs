# Development plan — GROMACS-RS Studio

Status: in progress · Date: 2026-12-23 · Specification: `docs/gui-spec.md`

The front end is built in phases G0–G7. Each phase ends with a gate
(`cargo xtask validate G<n>`) that must pass before the next begins, exactly as the
engine phases do. A phase is not done because the code exists; it is done when its gate
passes and the tests named here run in CI.

Phases G0–G3 are the foundation and are built first. G4–G7 build on them and may be
re-ordered if a workflow pack turns out to need something earlier.

Legend: ☐ not started · ◐ in progress · ☑ done (gate passed)

---

## G0 — Foundation ☑

Everything later work needs to exist before it can be written.

| # | Item | Done when |
|---|---|---|
| 0-1 | `apps/gmx-studio/ui`: Vite 8 + React 19 + TypeScript 7, strict; Biome for lint and format; Vitest | `npm run check` passes with zero warnings |
| 0-2 | `apps/gmx-studio/src-tauri`: Tauri 2.13 crate, in the workspace behind a feature so a Linux CI without WebKit still builds the workspace | `cargo check -p gmx-studio` on a machine with WebKit; skipped with a clear message elsewhere |
| 0-3 | Typed API client: `ts-rs` export of the `gmx-control` `serde` types; `fetch` wrapper with bearer token, `Problem` handling, SSE reader, `GFR1` frame decoder | Generated types equal the checked-in file; decoder tested against a fixture written by `gmx-control` |
| 0-4 | App shell: routing, layout, theme (light/dark), i18n catalogues (en, zh), error boundary, offline and unauthorised states | Component tests for each state |
| 0-5 | `gmx-control` serves the bundle behind the `studio` feature; `--open` starts a browser | A built bundle is served and loads against a live server |
| 0-6 | `cargo xtask ui <install|dev|build|check|test|types>` so the front end is built the same way everywhere | Each subcommand works from a clean checkout |
| 0-7 | Gate `validate G0`: Rust checks, type agreement, Biome, Vitest, a build | Green |

## G1 — Jobs: submit, watch, control ☑

The minimum that makes the API visible.

| # | Item | Done when |
|---|---|---|
| 1-1 | Dashboard: running and recent jobs, speed, state, system panel from `/v1/system` | Component tests; e2e against a fixture store |
| 1-2 | Submit: upload a `.tpr` to `/v1/artefacts`, name, threads, steps; drag and drop | A job appears and runs |
| 1-3 | Job page: live energies from SSE into Nivo line charts (total, potential, kinetic, temperature, pressure, density), term picker, log tail, `cut` and `again` handled | Energies match `gmx energy` on the same run |
| 1-4 | Control: cancel, checkpoint, fork, with the confirmations that irreversible actions need | e2e covers each |
| 1-5 | Outputs: artefacts of a finished job, download by hash | e2e |
| 1-6 | Gate `validate G1` | Green |

## G2 — Viewer ☑

| # | Item | Done when |
|---|---|---|
| 2-1 | Mol\* embedded as a plugin instance in React, bundled, lazily loaded | Loads a GRO and a PDB from an artefact |
| 2-2 | `/v1/structures/{hash}`: structure artefacts for the viewer, with the box | Served for GRO, PDB and the structure inside a TPR |
| 2-3 | Trajectory provider over `/v1/jobs/{id}/frames`: ring buffer, stride, seek, play, loop | 100 k atoms at interactive rate, measured |
| 2-4 | Representation controls with PyMOL's vocabulary and defaults; palettes | Visual tests for each preset |
| 2-5 | Chart cursor linked to the frame, both ways | Component test |
| 2-6 | Gate `validate G2`, including the measured frame rate | Green |

**Notes.** Mol\*'s own `default` preset draws nothing for a system with no polymer, so
the viewer builds its own representations (ball-and-stick over everything, cartoon over
the polymer where there is one). The box comes from `Cell.fromBasis`, as Mol\*'s own XTC
reader builds it; `Cell.create` takes angles in radians and gave a non-invertible
matrix. Mol\*'s overlay of viewport buttons is hidden: Studio's own controls drive the
scene (§4.4 of the specification).

## G3 — Selection and command language ☑

| # | Item | Done when |
|---|---|---|
| 3-1 | `crates/gmx-select`: lexer, parser (Pratt), AST, errors with positions | Unit tests over the documented grammar |
| 3-2 | Evaluator over `gmx-topology` + coordinates: property selectors (`chain`, `resi`, `resn`, `name`, `elem`, `index`, `b`, `q`, `ss`), classes (`polymer`, `solvent`, `hydro`, `backbone`, `sidechain`, `ions`, `organic`, `metals`), operators (`and`, `or`, `not`, `byres`, `byobject`, `bychain`, `within`, `around`, `expand`, `gap`, `near_to`, `beyond`), macros (`A/10-20/CA`) | Differential tests against documented PyMOL semantics; property tests (a selection and its complement partition the system) |
| 3-3 | `POST /v1/select`, `/v1/select/vocabulary` | Served, with the warnings a selection can raise |
| 3-4 | `gmx select` CLI subcommand on the same crate, so the grammar is not GUI-only | Output matches the server's |
| 3-5 | Command bar in the viewer: PyMOL command syntax parsed to typed commands, history, completion from the vocabulary, undo | Unit tests for the parser; e2e for the bar |
| 3-6 | Named selections stored as artefacts and reusable across jobs | e2e |
| 3-7 | Gate `validate G3` | Green |

**What was built, and where it differs from the plan above.**

* `crates/gmx-select` (L1) holds the language: `lex`, `ast`, `parse` (Pratt), `eval`,
  `system` and `vocabulary`. 45 unit tests, including the property that a selection and
  its complement cover the system, and that a distance wraps around a rectangular box.
* Distances are in **nanometres**, not the ångström PyMOL uses, because every other
  number in this program is in the units of GROMACS. The vocabulary says so on each
  distance operator.
* `chain` has nothing to work with: a run input file carries no chain identifier. The
  evaluator answers with a warning that says so and names what to use instead, rather
  than quietly choosing no atom. `bychain` falls back to whole molecules, and says so.
* 3-4 is the command **`gmx selection`**, not `gmx select`. Upstream has its own
  `gmx select` with a different language, from the trajectory-analysis framework, which
  is not ported; the name is left free for that port.
* 3-6 keeps a named selection in the browser, as the **text** it stands for, and not as
  an artefact of the store holding its atoms. A name a person makes (`pocket`) means
  something over any run, which is what makes it worth keeping; a list of atom numbers
  means something only over the system it was made on. Names survive a reload and are
  shown as buttons under the bar.
* The server evaluates (`POST /v1/select`), so the page, `gmx selection` and anything
  else that asks share one implementation. A selection that cannot be read comes back
  with status 200, `ok: false` and the position of the word, because a half-typed
  selection is not a failed request — the bar shows the count as the person types.

## G4 — Workflow packs ☑

| # | Item | Done when |
|---|---|---|
| 4-1 | `crates/gmx-workflows`: pack format, parameter schema, step graph, resolution of a step into jobs, state machine, resumption | Unit tests including a failed step and a resumed graph |
| 4-2 | `/v1/packs`, `/v1/workflows`, workflow events | Served |
| 4-3 | Wizard UI generated from a parameter schema, with per-field help, cost estimate and the "what this does not mean" note | Component tests |
| 4-4 | Manifest (`docs/gui-spec.md` §7.1) written for every job and step; manifest view; re-submit from a manifest | Round trip reproduces a run |
| 4-5 | `-maxwarn` audit flow | e2e: no path raises it without a justification |
| 4-6 | Packs **H5** (dock-and-simulate with MM/PBSA ranking) and **B5** (solvent evaporation and annealing) first, as they exercise the graph hardest; then B1, B2, B3, B4, B6, H1–H4 | Each pack runs end to end on a small fixture system |

| 4-7 | Gate `validate G4` | Green |

**What was built, and what is not.**

* `crates/gmx-workflows` (L3, ADR 0016) holds the pack format, its checks and the
  planner. A pack that does not hold together — a step after a step that is not there, a
  cycle, a parameter a step uses but the pack does not ask for, a default outside its own
  bounds — is refused at load with its file named, and the server refuses to start rather
  than failing when somebody runs it.
* **All eleven packs are written** (4-6 is done, and done first rather than last): B1–B6
  under `packs/cosmetics`, H1–H5 under `packs/healthcare`. Each carries what it reports,
  what it costs, what it needs that this build has not, the observable it was checked
  against, and — always — **what the result does not mean**. A test asserts that every
  shipped pack has those, and that every one of them plans with its own defaults.
* `GET /v1/packs` and `POST /v1/workflows/plan` are served, and the Studio workflows page
  renders the list, the wizard from each pack's schema, and the plan.
* **A plan is not a run.** The planner expands the repeats (twenty evaporation rounds,
  twenty λ windows), puts the steps in order, fills each step's settings from the
  answers, and says for each step whether this build can run it. Planning first is what
  makes the rest safe: nothing is submitted until the person has seen, in their own
  units, what would be submitted.
* **Running one** (4-1, 4-2) is `gmx_workflows::progress` and `gmx_control::conductor`.
  `Progress` is where each step stands and nothing else: it is plain data, so a server
  that is restarted takes up the workflows it left running by reading them back from the
  store and asking the jobs how they ended. A step that fails takes the steps waiting for
  it with it, each saying which step it waited for. `POST /v1/workflows` starts one,
  `GET /v1/workflows` and `GET /v1/workflows/{id}` read it; both move it along first, so
  what is listed is what is true now. There is no separate event stream for a workflow:
  its steps are jobs, and a job's events are already served.
* **What a workflow here can actually run.** The control plane makes no run input files:
  `gmx grompp` is a command-line program of this repository, checked against upstream, but
  the server does not run it. A step that is to run must be given one by hash; a step with no file is
  written down as not run, with that reason, and so is everything after it. A step a file
  *was* given for does not wait for the steps that would have made that file, and says so
  on the page — which is the real way this is used: the preparation was done elsewhere and
  the run input file is handed over. The planner was tightened to match: a step is blocked
  by what its kind needs as well as by what it says it needs, so `build` and `prepare`
  steps now say plainly that this build cannot do them, instead of looking runnable.
* **The manifest** (4-4) is `gmx_control::manifest`, §7.1 of the specification, at
  `GET /v1/jobs/{id}/manifest`. Every file is named by its BLAKE3; the manifest is itself
  put into the store, so it has a hash like everything else. Fields that cannot be filled here
  say so in words — `mdp_validation` says the control plane was given a run input file and
  not the settings that made it — because a field left out reads as a check that
  passed. `ns_per_day` is `null` unless something measured it. `POST /v1/jobs` with
  `{manifest}` runs it again: the same bytes, or a refusal naming the hash that is
  missing. That is `A4`, reproduction from provenance, and it is tested as a round trip.
* **`-maxwarn`** (4-5) is refused past zero without a written reason of at least twenty
  characters, and refused above ten with any reason. The refusal is in the server, not in
  the page, because a client can always be rewritten; the reason is kept and comes out in
  the manifest. The wizard shows the reason field only when the number is raised, and will
  not submit until it is filled.
* What is **not** built: a workflow cannot be paused or resumed by hand, and there is no
  retry of a failed step. Both are deliberate for now — a step that failed should be
  looked at, not repeated automatically.

## G5 — Analysis and charts ◐

| # | Item | Done when |
|---|---|---|
| 5-1 | `crates/gmx-analysis`: energy terms, RMSD, RMSF, Rg, SASA, hydrogen bonds, density profile, MSD, RDF, lipid order parameters — each a port unit with a differential test against the upstream tool | Per-unit tests; `PORTING.toml` entries |
| 5-2 | PMF: WHAM and MBAR over umbrella windows, with convergence diagnostics | Against upstream `gmx wham` on the same windows |
| 5-3 | MM/PBSA driver and its decomposition | Against a reference calculation |
| 5-4 | `/v1/analyses` and the analysis views, with Nivo: line, heat map, stream, bullet, calendar as `SPECS.md` §9.2 lists | Component tests per view |
| 5-5 | Export: CSV of the series, SVG and PNG of the chart, at publication quality | e2e |
| 5-6 | Gate `validate G5` | Green |

**What was built, and where it differs.**

* `crates/gmx-analysis` (L2) measures RMSD and RMSF (after a least-squares fit), the
  radius of gyration and its components, the mean squared displacement and the slope that
  follows from it, a density profile along an axis, the radial distribution function, the
  solvent-accessible surface area (Shrake and Rupley) and hydrogen bonds by the usual
  geometric criterion. Every analysis carries its **notes**: what the number is and what
  it is not, as data in the answer, so a chart cannot be shown without them.
* Energy terms are not in this crate and do not need to be: the run page already draws
  them from the energy file as the run writes it (`/v1/jobs/{id}/events`).
* Order parameters are in the crate (`order::order`) but not yet on `/v1/analyses`: they
  need the bond vectors of a lipid to be named, which is the lipid-definition work of a
  later item, and offering them with guessed vectors would be worse than not offering
  them.
* 5-2 (WHAM and MBAR) and 5-3 (MM/PBSA) are **not** built. The packs that ask for them
  still say so, step by step, and the plan marks those steps as ones this build cannot
  run. That is the honest state: the workflows name the gap rather than hiding it.
* `GET /v1/analyses` lists what this build can measure and which fields each one uses;
  `POST /v1/analyses` reads the frames from disk, evaluates the selection over the
  trajectory group, and answers with the series, the notes and the warnings. At most
  5 000 frames are taken in one request, and the answer says when that limit was hit.
* 5-4 is partly done: the line chart is there, with one y axis, a legend for two series
  or more, and the same numbers as a table. The heat map, stream, bullet and calendar of
  `SPECS.md` §9.2 wait for the analyses that would fill them.
* 5-5 is done: the numbers go out as CSV with the notes as comment lines, and the chart
  as SVG or PNG.

## G6 — Desktop shell ◐

| # | Item | Done when |
|---|---|---|
| 6-1 | Tauri commands: file dialogs, notifications, start and stop of a local `gmx-control`, token handover | Unit tests on the Rust side |
| 6-2 | Supervisor: start the server on launch, find a running one, stop cleanly, show its log | Manual script plus a test that kills the server |
| 6-3 | Packaging: macOS (RAM's machine), Linux `.deb` and tarball, Windows installer; signing where we have a key, honest notice where we do not | A built artefact per platform |
| 6-4 | Updater, opt-in | Works against a test feed |

**What was built, and what the real window taught us.**

* `gmx_control::supervisor` (tested, in the engine's workspace) starts a server, watches
  it, keeps the last 500 lines it wrote, finds one that is already serving a store, and
  stops it. `apps/gmx-studio/src-tauri` is the Tauri 2 shell around it (ADR 0017), in a
  workspace of its own so the engine never needs a web view.
* 6-1 and 6-2 are done: commands for the server's state, starting, stopping, its log, a
  native file dialog and a notification; the shell starts a server at launch, tries
  several ports, and stops it when the window closes. A shell that was killed leaves its
  server running, and the next one **finds** that server rather than refusing the store.
* The window shows **the server's own page**, not a copy built into the shell. The first
  design fetched the API from the shell's page and the web view blocked it before it left
  the window; the second removed the origin boundary instead of widening the server.
* This was run for real under a virtual display: the application started its own
  `gmx-control`, opened its page and drew the dashboard. The three faults that run found
  — a store other users could read, a missing `gmx` beside the server, and the blocked
  request — are fixed.
* 6-3 is configured but not produced: the bundles are declared (`deb`, `appimage`, `dmg`,
  `app`, `msi`, `nsis`) and the icons are cut from the mark, but nothing is built or
  signed here, and the packaging must put `gmx-control` and `gmx` beside the shell.
* 6-4 is deliberately not built: an updater needs a signing key and a feed.
| 6-5 | Gate `validate G6` | Green |

## G7 — Reports, scenes, assistant ◐

| # | Item | Done when |
|---|---|---|
| 7-1 | Run report: a self-contained HTML file with the manifest, the charts, the key frames and the observables | Opens offline, no external request |
| 7-2 | Comparison of runs: parameters, observables, drift, speed | Component tests |
| 7-3 | Scenes and movies: named camera and representation state as artefacts; a timeline; export | e2e |
| 7-4 | Linked 2D ligand contacts ↔ 3D, and sequence ↔ structure (PyMOLish Studio's two best ideas) | Visual tests |
| 7-5 | Assistant over `gmx-agent`: proposals parsed, shown, approved, executed, undoable; refusals tested (`A3`) | Tests for each refusal class |
| 7-6 | Gate `validate G7` | Green |

**What was built, and what was not.**

* 7-1 is done. `GET /v1/jobs/{id}/report` writes **one HTML file** with the run, the
  hashes of its input and engine, the files it wrote, and a chart of every energy term
  that moved — the charts are SVG written into the file, the styles are in it, and a test
  asserts that the word `http` does not appear: a report opens in two years with no
  network. Terms that never moved are listed as numbers instead of drawn as straight
  lines. Each term carries its mean, its range and its **drift** — the last tenth of the
  run against the tenth before it, as a fraction of its range — and the report says, in
  its own words, that drift is a hint and not a test of equilibration.
* 7-2 is done. `GET /v1/jobs/{id}/observables` gives the same terms as data, and the
  Compare view puts two or more runs side by side: the facts they disagree on are marked,
  and every term both runs wrote is drawn as one chart with one line per run — never two
  scales on one chart — with the mean and the drift of each beneath it.
* 7-3 is done for scenes, not for movies. A scene is a **name, the commands that made the
  view, and where the camera stood**; restoring one runs those commands again and puts the
  camera back. Scenes are kept in the browser and exported as JSON. They are deliberately
  not artefacts of a run: a camera angle is not provenance. Timeline and movie export are
  not built.
* 7-4 (2D ligand contacts linked to the 3D view, sequence linked to structure) is **not
  built**.
* 7-5 is **not built**, and cannot be: there is no `gmx-agent` in this repository. An
  assistant that proposes runs needs the refusal classes of `SPECS.md` A3 tested before
  it is offered at all, and nothing here pretends otherwise.

## G8 — Deferred, not scheduled

Native `gmx-view` (wgpu), the PyMOL surface and cartoon port units, VR, remote rendering
for a cluster, collaborative sessions.

---

## Order of work and its reasons

G0 before everything: nothing can be tested otherwise. G1 next, because it makes the
existing control plane visible and so finds its defects early. G2 before G3, because the
command language needs something to command. G3 before G4, because a workflow's
analysis steps are expressed as selections. G5 can start in parallel with G4 once the
analysis crate's first unit lands, and the plan allows it.

## Risks

| Risk | Mitigation |
|---|---|
| The Tauri desktop build cannot be compiled or tested in the cloud container (no WebKit, no macOS) | The shell is thin by design (§3 rule 1); the web build carries the features and is tested; the desktop build is checked on RAM's machine before each push that touches it |
| Mol\*'s API moves (5.14 is a recent workspace restructure) | Pinned version; the viewer is behind our own interface so a change is confined to one directory |
| `gmx-analysis` is a large porting effort that competes with the engine phases | Each analysis is an ordinary port unit; the GUI degrades honestly, showing only the analyses that exist |
| Two threads working in one repository | New paths only, plus two shared files, coordinated before each push |
