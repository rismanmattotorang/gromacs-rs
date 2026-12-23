# Technical specification — GROMACS-RS Studio (web and desktop)

Status: draft for review · Date: 2026-12-23 · Normative parent: `SPECS.md` §5, §9, §10, §11
· Plan: `docs/gui-plan.md` · Decisions: `docs/adr/0014-studio-front-end.md`,
`docs/adr/0015-selection-language.md`

This document specifies the front end of gromacs-rs: one application delivered as a
desktop program (Tauri 2) and as a web application served by `gmx-control`, with charts
from Nivo, a molecular viewer built on Mol\*, and a PyMOL-compatible selection and
command language implemented in Rust.

It is subordinate to `SPECS.md`. Where this document and `SPECS.md` disagree, `SPECS.md`
wins and the disagreement is a defect in this document.

---

## 1. Why a front end at all, and what it must not become

GROMACS is a command-line program, and its users are productive in a shell. A graphical
front end earns its place only if it does things a shell does not:

| It must | Because |
|---|---|
| Make a run **reproducible by construction** — every job carries the hashes of its inputs, the engine binary, the parameters and the person's choices | A shell session is not a record. Upstream users reconstruct protocols from memory and `.bash_history`. |
| Make a run **auditable** — what was changed, when, by whom, and which warnings were overridden with what justification | `grompp -maxwarn` is the single most common way a published simulation goes wrong. GROMACS-GUI's zero-skip `-maxwarn` policy is the right precedent and is adopted here (§7.3). |
| Make a run **observable while it runs** — energies, temperature, pressure, drift, speed, and the structure itself, live | The alternative is `tail -f` and `gmx energy` after the fact. |
| Make **analysis one step from the run that produced it** | Analysis separated from provenance is how irreproducible figures are made. |
| Give **domain workflows**, not just a form over `mdp` options | A formulator who wants a permeation PMF should not have to know that it is 24 umbrella windows and a WHAM. |

It must **not** become:

- A second implementation of anything. Every action in the GUI is an action of the API
  (`SPECS.md` G4). The TUI, the CLI and the agent can do everything the GUI can do.
- A place where scientific judgement is replaced by a green tick. The GUI checks what is
  mechanically checkable and says plainly that the rest is the scientist's. The warning
  that GROMACS-GUI puts in its README is adopted verbatim in spirit (§7.4).
- A fork of PyMOL. See §4.

---

## 2. Research: what the reference projects actually give us

Clones taken 2026-12-23, read, not copied, except where §4 says otherwise.

| Project | Commit | Licence | What it is | What we take |
|---|---|---|---|---|
| [PyMOL Open Source](https://github.com/schrodinger/pymol-open-source) | `5c448d7` (2026-12-20) | Open-Source PyMOL licence (permissive, non-OSI, trademark-encumbered) | 213 kLOC C++ over an OpenGL renderer, driven by an embedded Python 3 interpreter; `layer3/Selector.cpp` is 11 kLOC of selection algebra, `layer1/Ray.cpp` 7.8 kLOC of ray tracer, `layer2/RepSurface.cpp` 5.2 kLOC of molecular surface | The **selection language** (ported, §4.2), the **representation and preset vocabulary**, the **default colour conventions**, the surface and isosurface **algorithms** as a later port unit. Not the code as a dependency (§4.1). |
| [PyMOLish](https://github.com/adrian-jasinski/pymolish) | `b970e67` (2026-11-06) | MIT | 51 PyMOL commands in Python: batch load into groups, multi-align with RMSDs, ligand clustering, palette colouring, UniProt and AlphaFold fetching | The **command set as a requirements list** for batch work on many structures — exactly what a docking-and-simulate study needs. Ported to Rust and TypeScript as Studio actions, never as Python. |
| [PyMOLish Studio](https://github.com/adrian-jasinski/pymolish-studio) | `4a830a4` (2026-12-18) | PyMOL licence + MIT | An independent fork of PyMOL 3.1 with a modern PySide6 interface: scalable panels, ligand 2D diagram linked to 3D, sequence alignment linked to structure, scene timeline and movie export, property table, structure and ligand preparation, structure prediction tasks, an LLM chat bound to the session | The **interaction design**, feature for feature: linked 2D/3D ligand view, linked sequence/structure selection, scenes on a timeline, a sortable property table, presets and palettes as first-class buttons, and an assistant that acts through approved commands. This is the single most valuable reference for what Studio's viewer should feel like. |
| [GROMACS-GUI](https://github.com/yangdw2024/GROMACS-GUI) | `be81e9d` (2026-12-22) | MIT (binaries GPL-3.0 through PyQt5) | PyQt5 workbench over the GROMACS CLI: 12-step MD pipeline, solvent-evaporation annealing loop, umbrella/WHAM/PLUMED, MM/PBSA, trajectory preprocessing, publication plotting, `simulation_manifest.json` with SHA-256 of every input, zero-skip `-maxwarn` policy, cross-platform engine probe | The **reproducibility manifest**, the **`-maxwarn` audit policy**, the **pipeline decomposition** and the **solvent-evaporation loop** as a workflow pack (`B5`, §6). Its domain is organic photovoltaics; ours is beauty and healthcare, and the loop is the same machinery. |
| [Mol\*](https://github.com/molstar/molstar) | `51e6032` (2026-12-21), npm 5.14.0 | MIT | The viewer of RCSB PDB, PDBe and AlphaFold DB. Readers for GRO, PDB, mmCIF, TOP, XTC, TRR, DCD, PSF, PRMTOP; WebGL2 renderer with impostor spheres and cylinders, cartoon, molecular surface, volume rendering | **Adopted as the renderer**, as `SPECS.md` §10 already decided. We add a trajectory provider that streams `/v1/jobs/{id}/frames`, and a PyMOL-compatible command and selection layer on top. |

Also read, no change to the earlier decisions in `vendors/README.md`: Molchanica (native
wgpu viewer, reference for Phase 8), NGL and 3Dmol.js (rejected: Mol\* has the broader MD
reader set).

### 2.1 What none of them has

No reference project has all four of: a reproducibility manifest, live observation of a
running simulation, a first-class molecular viewer, and domain workflow packs.
GROMACS-GUI has the first and the fourth and shells out for the rest; PyMOLish Studio has
the third and nothing of the engine. Studio's claim to be superior is exactly this union,
plus the thing none of them can have: the viewer, the charts and the engine share one
process boundary and one provenance record.

---

## 3. Architecture

```
┌─ Desktop (Tauri 2) ──────────────┐      ┌─ Browser ───────────────────┐
│  WebView: the same React bundle  │      │  the same React bundle       │
│  + file dialogs                  │      │  served by gmx-control       │
│  + local gmx-control supervisor  │      │                              │
│  + OS notifications              │      │                              │
└──────────────┬───────────────────┘      └──────────────┬──────────────┘
               │  HTTP + SSE, bearer token, one API       │
               └───────────────┬──────────────────────────┘
                               ▼
                      gmx-control (L5, axum)
          jobs · events · artefacts · frames · selections · packs · reports
                               │ process per run
                               ▼
                        gmx mdrun / gmx grompp …          (L0–L3 crates)
```

Rules that follow from `SPECS.md` and are binding here:

1. **One API.** A Tauri command may do exactly three things: open a file dialog, start or
   stop the local server, and raise a notification. Everything else goes over HTTP to
   `gmx-control`, in both builds. A feature that exists only in the desktop build is a
   defect.
2. **No engine code in the client.** The front end never parses a TPR, never computes a
   selection, never computes an analysis. It asks the server, which uses the ported
   crates. This is what makes the TUI and the agent equal citizens.
3. **Layering.** New Rust code lives at L1 (`gmx-select`, which needs only the topology),
   L3 (`gmx-analysis`, `gmx-workflows`) or L5 (`gmx-control` routes). `apps/gmx-studio/src-tauri` is L6.
   `cargo xtask check layers` enforces it.
4. **No client-only state that matters.** Scenes, workflow parameters and
   report definitions are stored by the server as artefacts, so a session survives a
   reload, a different machine and a different client. One exception, taken knowingly: a
   **named selection** is the line of the selection language a person wrote, kept in
   their browser. It means the same thing over any run, so it belongs to the person and
   not to a job's files; losing it loses one line of text, not a result.

### 3.1 New and changed components

| Component | Layer | New? | Responsibility |
|---|---|---|---|
| `crates/gmx-select` | L1 | **built** | PyMOL-compatible selection language: lexer, Pratt parser, evaluator over `gmx-topology` + coordinates. Behind it: the `gmx selection` CLI subcommand (not `gmx select`, whose name is kept for the port of upstream's own, different, selection language) and the `/v1/select` route. It needs only `gmx-core` and `gmx-topology`, so L1 and not L3. |
| `crates/gmx-analysis` | **L2** | **built** (Phase G5) | RMSD, RMSF, Rg, MSD, density profiles, RDF, SASA, hydrogen bonds and order parameters, each giving series with their units and the notes that say what the number is not. It takes frames and gives numbers — nothing in it reads a file — so it needs only `gmx-core` and `gmx-topology`, which makes it L2 and not L3. PMF/WHAM and the MM/PBSA driver are not built; the packs that need them say so, step by step. |
| `crates/gmx-workflows` | L3 | **built** (Phase G4) | Declarative workflow packs: a workflow is data (TOML), executed as a graph of jobs by the control plane. |
| `crates/gmx-control` | L5 | extended | New routes (§5.2): structures, selections, analyses, packs, workflows, reports, the static bundle. |
| `apps/gmx-studio/ui` | L6 | new | React 19 + TypeScript 7 + Vite 8; Nivo charts; Mol\* viewer; the command bar. |
| `apps/gmx-studio/src-tauri` | L6 | new | Tauri 2.13 shell: dialogs, supervisor, notifications, updater. |
| `packs/cosmetics`, `packs/healthcare` | — | new | Workflow definitions, templates, reference observables. No engine code. |

---

## 4. Visualization: what "PyMOL-based" means here, precisely

The request is a GUI with PyMOL-based visualization, reusing PyMOL's C/C++ and porting
its Python to Rust. Taken literally — link PyMOL's C++ into gromacs-rs — that is the
wrong engineering decision, and saying so plainly is more useful than doing it:

### 4.1 Why PyMOL's C++ is not linked

1. **It is not a library.** PyMOL's C++ is a program: `PyMOLGlobals` is passed to almost
   every function, `layer1/P.cpp` embeds a CPython interpreter, and `layer3/Executive.cpp`
   (17.8 kLOC) is the application object. Every rendering path writes into a fixed OpenGL
   pipeline (`data/shaders`, `layer0/ShaderMgr.cpp`). There is no seam at which a Rust
   program can call "draw this molecule".
2. **It would bring Python back.** Linking the renderer means linking `P.cpp`, which means
   an embedded CPython in a program whose entire thesis is a memory-safe, dependency-light
   Rust stack. Our port exists to *remove* that class of risk.
3. **Licence and trademark.** The Open-Source PyMOL licence permits use, copying and
   modification with notice, so it is *usable*; but it is non-OSI, the PyMOL trademark
   restricts how derived software may be described, and mixing it into an
   LGPL-2.1-or-later work means a combined distribution we would have to justify to every
   downstream user. `vendors/README.md` already records reference-only use.
4. **The target is a browser.** Studio's viewer must run in a WebView and in a browser
   tab. PyMOL's OpenGL renderer does not; Mol\*'s WebGL2 renderer does, and is the viewer
   of the wwPDB and AlphaFold DB.

### 4.2 What we do take from PyMOL, and how

| Taken | How | Where |
|---|---|---|
| **The selection language** — `chain A and resi 10-20 and not solvent`, `byres`, `within`, `expand`, `polymer`, `backbone`, macros `10/CA`, `A/10-20/` | **Ported to Rust** (built) in `gmx-select`: a lexer, a Pratt parser and an evaluator over `gmx-topology`. The grammar is the documented PyMOL grammar; the implementation is new code, tested against the documented semantics and against upstream GROMACS selections where they overlap. | `crates/gmx-select` (ADR 0015) |
| **The command language** — `show cartoon, polymer`, `color element, resn LIG`, `select pocket, …` | **Built**, as a TypeScript parser into typed commands plus an executor over Mol\*. A command is a typed structure, never a string eval; everything that chooses atoms goes to `/v1/select`, so the verb is the only part that is not shared with the command line. Presets run through the same parser, so a preset can do nothing a person could not type. | `ui/src/viewer/commands.ts`, `ui/src/viewer/run.ts` |
| **Representation vocabulary** — lines, sticks, spheres, ribbon, cartoon, surface, mesh, dots, cell, labels | Mapped onto Mol\* representations with PyMOL's names and PyMOL's defaults. | `ui/src/viewer/representations.ts` |
| **Colour conventions** — the element colours, `chainbows`, `spectrum`, the named palettes, carbon-green as the default for ligands | Reimplemented as data tables with PyMOL's values, each entry attributed. | `ui/src/viewer/palettes.ts` |
| **Presets** — `preset.ligand_sites`, `preset.publication`, the PyMOLish Studio preset collection | Declarative preset files (TOML, stored as artefacts) that expand to command sequences. | `packs/presets/` |
| **Algorithms**, later: solvent-excluded surface (`RepSurface.cpp`), marching cubes (`layer0/marching_cubes.cpp`), sphere tessellation (`SphereData.h`), cartoon geometry (`RepCartoon.cpp`) | Candidate **port units** under the ordinary rules of `docs/porting.md`: read the C++, write the contract, port to Rust, test. Only if Mol\*'s own implementations prove insufficient; Mol\* already has all four. Tracked as G8 in the plan, not scheduled. | `crates/gmx-view` (deferred) |

PyMOL's **Python** is where its usability lives (`modules/pymol/*.py`: selection helpers,
preset logic, movie and scene handling, exporting). That is what we port to Rust and
TypeScript, which is also what the request asks for. PyMOLish's 51 commands are the
curated version of the same thing and are the backlog for Studio's batch actions.

### 4.3 Attribution

Any file whose behaviour is derived from PyMOL carries a header naming the upstream file
and commit, as `PORTING.toml` already requires for GROMACS. `NOTICE` gains a section for
the Open-Source PyMOL licence and the trademark notice. Studio is never described as
PyMOL, as a PyMOL product or as endorsed by Schrödinger.

### 4.4 The viewer in Studio

Mol\* is embedded directly as a plugin instance in React — no wrapper package, as
`SPECS.md` §10 requires. On top of it:

- **A trajectory provider** that streams frames from `/v1/jobs/{id}/frames` (the
  `GFR1` binary format already implemented in `gmx-control::watch`) and plays them with a
  ring buffer, so a 100 k-atom XTC plays at interactive rate (`SPECS.md` G5).
- **A command bar** with PyMOL syntax, history, and tab completion from the server's
  selection vocabulary.
- **Linked views**: sequence ↔ structure, 2D ligand contacts ↔ 3D, chart cursor ↔ frame.
  All three are PyMOLish Studio's strongest ideas.
- **Scenes and movies**: a scene is a named camera + representation state, stored as an
  artefact; a movie is a list of scenes with transitions, rendered by stepping the viewer.

---

## 5. The API additions

Existing routes are unchanged (`crates/gmx-control/src/api.rs`). Added:

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/structures/{hash}` | A structure artefact converted for the viewer: PDB or GRO text, with the box. |
| POST | `/v1/select` | `NewSelection` → `Selected`: the atoms a selection holds, with warnings. Built: the selection language is `gmx-select`, evaluated on the server so that the page, `gmx selection` and any other client share one implementation. A selection that cannot be read answers 200 with `ok: false` and the position of the word, because a half-typed selection is not a failed request. |
| GET | `/v1/select/vocabulary` | `Word[]`: every keyword with its kind and one line of help, for completion. |
| GET | `/v1/analyses` | **Built**: `AnalysisKind[]` — what this build can measure (RMSD, RMSF, Rg, MSD, density, RDF, SASA, hydrogen bonds), each with the fields it uses. |
| POST | `/v1/analyses` | **Built**: `NewAnalysis` → `AnalysisAnswer` — the frames are read from disk, the selection is evaluated over the trajectory group, and the answer carries the series, the notes (what the number is not) and the warnings. An analysis is a question asked of what is on disk, not a job: there is no id to poll, and asking again over a longer run gives a longer answer. At most 5 000 frames are taken in one request, and the answer says when that limit was hit. |
| GET | `/v1/packs` | Installed workflow packs and their workflows, with parameter schemas. |
| POST | `/v1/workflows` | Start a workflow: a graph of jobs with dependencies. |
| GET | `/v1/workflows/{id}` | State of every step, with links to the jobs. |
| GET (SSE) | `/v1/workflows/{id}/events` | Step transitions, merged job events. |
| GET | `/v1/jobs/{id}/manifest` | The reproducibility manifest (§7.1). |
| GET | `/v1/jobs/{id}/report` | **Built**: a self-contained HTML report of the run — the hashes of its input and engine, the files it wrote, a chart of every term that moved, and what the report does not say. Nothing is fetched when it is opened. |
| POST | `/v1/workflows` | **Built**: starts a workflow from a pack, the answers, and a run input file for each step that is to run (`NewWorkflow` → `WorkflowDetail`). Refuses `-maxwarn` above zero without a written reason. |
| GET | `/v1/workflows` | **Built**: every workflow, newest first, each moved along first. |
| GET | `/v1/workflows/{id}` | **Built**: one workflow with its steps, where each stands, and why a step did not run. |
| GET | `/v1/jobs/{id}/manifest` | **Built**: the manifest of §7.1. Also kept in the store, so it has a hash of its own. |
| POST | `/v1/jobs` with `{manifest}` | **Built**: runs again exactly what a manifest describes, or says which bytes are missing. |
| GET | `/v1/jobs/{id}/observables` | **Built**: the same terms as data (`ObservedTerm[]`), with each one's mean, drift and whether it moved. This is what the Compare view reads. |
| GET | `/` and `/assets/*` | The Studio bundle, when the server was built with the feature `studio`. |

All of them keep the existing rules: bearer token on every request, loopback only,
`Problem` on error, files by hash and never by path.

### 5.1 Types

Rust is the source of truth. `cargo xtask ui types` generates
`apps/gmx-studio/ui/src/api/types.ts` from the `serde` types with `ts-rs`, and
`cargo xtask ui check` fails if the checked-in file differs — so a change to a Rust type
that the front end does not follow breaks the build rather than the user's screen.

---

## 6. Domain packs: the beauty and healthcare workflows

A pack is data: `packs/<domain>/<id>.toml` with metadata, a parameter schema, the steps,
the analyses to run, and the observables to report. `gmx-workflows` executes it;
`gmx-control` exposes it; Studio renders a wizard from the schema. Packs ship no engine
code and no force field whose licence forbids redistribution — those get a fetch recipe.

### 6.1 Beauty and cosmetics

| ID | Workflow | Machinery | Reported observable |
|---|---|---|---|
| **B1** | **Skin barrier and permeation** — an active or penetration enhancer crossing a stratum corneum bilayer | Ceramide / cholesterol / free-fatty-acid bilayer builder, equilibration, umbrella sampling along the bilayer normal or AWH; PLUMED optional for metadynamics | PMF across the membrane, partition coefficient, permeability from the inhomogeneous solubility–diffusion model, with the convergence of the PMF shown |
| **B2** | **Formulation: surfactant self-assembly** | Martini 3 or atomistic micellisation from a random start, several seeds | Aggregation number distribution, micelle shape (eccentricity), CMC estimate |
| **B3** | **Formulation: emulsion interface** | Oil/water slab with emulsifier, semi-isotropic NPT | Interfacial tension from the pressure tensor, interfacial coverage, thickness |
| **B4** | **Hair and keratin** | Keratin fragment or hyaluronic-acid oligomer with a conditioning agent or dye | Binding free energy, contacts per residue, hydration, radius of gyration |
| **B5** | **Film formation by solvent evaporation** | Iterative removal of solvent molecules from the top of the box with NPT between rounds, then annealing — the loop GROMACS-GUI implements for OPV films, applied to sunscreens, nail lacquers and hair sprays | Density profile per round, film thickness, free volume, glass-transition-like signature from the annealing schedule, per-round checkpoint provenance |
| **B6** | **UV filters** | Aggregation of filter molecules in a formulation or on a surface; conformer populations | Cluster-size distribution, RDF, dihedral populations relevant to photostability, interaction energies with the matrix |

### 6.2 Healthcare

| ID | Workflow | Machinery | Reported observable |
|---|---|---|---|
| **H1** | Protein–ligand relative binding free energy | Hybrid topology, λ windows, MBAR | ΔΔG per edge with its uncertainty, overlap matrix |
| **H2** | Membrane protein in a bilayer | Semi-isotropic NPT | Area per lipid, thickness, order parameters |
| **H3** | Hydration free energy | TI/MBAR, 20 λ | ΔG_hyd |
| **H4** | NNP/MM ligand refinement | Ligand in an MLIP, rest MM | Ligand torsion distribution, energy drift |
| **H5** | **Dock-and-simulate binding** of a peptide or small molecule against a named target — tyrosinase, collagenase, elastase, MMPs, inflammatory targets | Import of poses (PDB/SDF), batch preparation, short equilibration per pose, MM/PBSA ranking | Binding free energy per pose with its decomposition, contact maps, pose stability (RMSD vs time) — the table PyMOLish's batch commands are built for |

Each pack declares, per workflow: force fields required, approximate cost, what the
result does **not** mean (B1's permeability is model-dependent; H5's MM/PBSA is a ranking,
not a measurement), and the reference observable used to check the pack itself.

---

## 7. Reproducibility, audit and honesty

### 7.1 Manifest

Every job and every workflow step writes a manifest artefact:

```
schema, gromacs_rs_version, engine_blake3, platform, simd, devices,
inputs:  [{name, role, blake3, bytes}]          # tpr, mdp, top, gro, ndx, plumed
params:  RunConfig as given, and as resolved
checks:  {mdp_validation: {status, issues}, structure: {...}, post_run: {...}}
maxwarn_overrides: [{warning, justification, who, when}]
workflow: {pack, id, version, step, parameters}
produced: [{name, blake3, bytes}]
timing:  {started, ended, ns_per_day, steps}
```

It is content-addressed, so a result can be traced back to exactly the bytes that made
it. `gmx-control` can re-submit a job from a manifest alone (`POST /v1/jobs` with
`{manifest}`), which is how `A4` (reproduction from provenance) is tested.

### 7.2 Pre-run checks

Ported from the equivalent of GROMACS-GUI's `validate_mdp_parameters` but driven by
`gmx-prep`, which already knows the real rules: cut-off consistency,
`rlist ≥ max(rcoulomb, rvdw)` for Verlet, timestep against constraints, thermostat and
barostat consistency, `tc-grps` coverage, monotonic annealing schedules, and for the
packs their own guards (B5: not removing more solvent than exists, warning above 30 % per
round).

### 7.3 `-maxwarn` policy

Default `0`. Raising it in the GUI shows the actual warnings, requires typed
justification, and writes an entry into the manifest. There is no way to raise it
silently, in any client.

### 7.4 What the GUI says about itself

A line on the run page, not buried in a help file: *a graphical interface lowers the
friction of the command line and enforces mechanical checks; it does not supply
scientific judgement. Force-field choice, box size, ensemble, equilibration and
convergence remain yours.*

And, per `CLAUDE.md`: no performance number is shown that was not measured; a chart of a
quantity that is an estimate says so on the axis.

---

## 8. Security

- The token is never put in `localStorage`. The browser build gets it from the server's
  own page load (same origin, served by the same process) and keeps it in memory; the
  desktop build gets it from the Tauri shell, which reads the store file.
- The command bar never evaluates text. A command is parsed into a typed structure, in
  Rust for anything that touches files, in TypeScript for anything that touches the
  viewer; an unknown command is an error, not a passthrough.
- Content Security Policy forbids `unsafe-eval` and any external origin; Mol\*, Nivo and
  the fonts are bundled. The desktop build sets the same CSP in `tauri.conf.json`.
- Files leave the browser as uploads to `/v1/artefacts` and come back by hash. The client
  never sends a path, so no request can reach outside the store.
- Assistant output (`SPECS.md` §8.3) is untrusted input: every proposed command is parsed
  and validated, shown to the person, and executed only on approval.

---

## 9. Accessibility, internationalisation, performance

- Keyboard-first: every action reachable without a mouse; the command bar is the
  accelerator for everything.
- Contrast and colour: charts and representations pass WCAG AA; no information is carried
  by hue alone (shape and label carry it too). A colour-vision-safe palette is the
  default for series.
- Light and dark, following the system, overridable.
- English and Chinese strings from the start (GROMACS-GUI's audience is a real one), as
  plain JSON catalogues.
- Budgets: first paint under 1.5 s on a cold load of the bundle; a 100 k-atom frame
  rendered under 16 ms after the first; chart updates at 10 Hz from SSE without dropping
  frames; the bundle under 6 MB gzipped with Mol\* lazily loaded.

---

## 10. Testing

| Level | What | Tool |
|---|---|---|
| Rust unit and differential | `gmx-select` against documented PyMOL semantics and against upstream `gmx select` where the grammars overlap; manifest round trip; workflow graph execution | `cargo test`, `gmx-oracle` where an oracle exists |
| Type agreement | Generated TypeScript equals the checked-in file | `cargo xtask ui check` |
| Front-end unit | Reducers, command parser, chart data shaping, frame decoder | Vitest |
| Component | Each view against a mocked API | Vitest + Testing Library |
| End to end | A real `gmx-control` with a fixture store: submit, watch, cancel, fork, analyse, report | Playwright against the built bundle |
| Visual | Viewer screenshots for the representation presets, compared with a tolerance | Playwright screenshots |
| Performance | Frame rate with a 100 k-atom trajectory; chart update under load | Playwright traces, recorded, never estimated |

`cargo xtask validate G0` … `G7` run the gate of each phase, as the engine phases do.

---

## 11. Open questions

1. Does Mol\*'s molecular surface satisfy the figure quality that PyMOL users expect, or
   do we need the `RepSurface.cpp` port (§4.2, G8)? To be answered with pictures, not
   opinions.
2. Can the Tauri build be produced for macOS from CI we control, or does it need RAM's
   machine? Affects how G6 is tested.
3. Which force fields may the packs ship? CHARMM36 and Martini 3 redistribution terms
   need reading before B1, B2 and B5 can ship parameters rather than a fetch recipe.
4. PLUMED is needed for B1's metadynamics path. `gmx-ffi` has no PLUMED adapter yet; until
   it does, B1 ships the umbrella-sampling and AWH paths only.
