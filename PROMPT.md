# gromacs-rs — Revised Research & Specification Prompt (v2)

This is the hardened version of the original request. It was executed to produce
`SPECS.md`, `CLAUDE.md`, `paper/gromacs-rs.tex` / `.pdf`, and `vendors/`.

## 1. Mission

Produce the release-ready technical specification for **gromacs-rs**, a Rust port of the
GROMACS molecular dynamics package maintained by the Gaussian R&D Team, together with an
IEEE-format technical report that justifies every design decision.

## 2. Inputs (treat as evidence, in this priority order)

1. GROMACS source: `https://gitlab.com/gromacs/gromacs.git` — clone to `vendors/gromacs`,
   record the commit hash and version; this commit is the *baseline*.
2. GROMACS documentation: the in-tree `docs/` (reference manual, user guide, dev manual,
   release notes) and `https://www.gromacs.org/`.
3. Smiley Core: `https://gitlab.com/risman.adnan/smiley` — clone to `vendors/smiley`; read
   its engine crate and API before specifying any integration.
4. The draft `SPECS.md` — a hypothesis to be tested, not a source of truth.
5. Peer-reviewed literature and primary project repositories (2022–2026 preferred).

## 3. Rules of evidence

- **No speculation.** Every factual claim is one of: (a) *measured* on the baseline tree
  (give the command or path), (b) *cited* to a verifiable reference, (c) *proved* in the
  report, or (d) explicitly labelled **unverified / to be measured in Phase 0**.
- Every number carried over from the draft is re-measured; discrepancies are listed.
- A reference is used only if its bibliographic details were confirmed; no invented
  citations, crate names, versions or benchmark figures.
- Where a goal cannot be met as stated (e.g. a hardware class with no programmable
  kernel path), say so and specify the closest achievable design.

## 4. Method: decisions as mathematics

For each architectural decision:

1. State it as a **problem** (objects, constraints, objective).
2. State the **hypothesis** as a theorem or proposition with explicit assumptions.
3. **Prove** it, or reduce it to a cited result; mark anything empirical as a
   *measurable acceptance criterion* rather than a theorem.
4. Derive the **design consequence** and the **test** that checks it in CI.

Minimum coverage: pair-list completeness; integrator structure; constraint convergence;
Ewald parameter well-posedness; mixed-precision accumulation; deterministic parallel
reduction; counter-based RNG invariance; task-graph determinacy; FFI-boundary cost and the
attainable speed-up bound; ML halo width under domain decomposition; trajectory-comparison
horizon; statistical acceptance testing; agent resource bounds.

## 5. Design goals to satisfy

| Goal | Requirement |
|---|---|
| High performance | Keep the best C/C++ components behind FFI; port the rest; state a provable bound on achievable gain. |
| Hardware acceleration | CPU (x86-64, AArch64), GPU (NVIDIA, AMD, Intel, Apple), and inference-class accelerators (TPU/NPU/"XPU"); state honestly which workloads each class can run. |
| Agentic AI | Typed tool surface (MCP + HTTP), language and chemical-language models served by Smiley Core; ML interatomic potentials through a separate model backend. |
| Admin & control | Web + desktop (Tauri 2, React, Nivo) and terminal (Ratatui) front ends over one control-plane API. |
| Visualization | Select one best-in-class web viewer and one native path, with justification. |
| Rust ecosystem | Survey Rust GROMACS-adjacent projects; adopt, reference or reject each with a reason. |
| Domains | Healthcare (drug discovery, membranes, free energy) and beauty/cosmetics (skin barrier, surfactants, hair, actives): each with a concrete workflow and validation observable. |

## 6. Deliverables

1. `vendors/` — shallow clones of GROMACS, Smiley and the selected reference projects,
   plus `vendors/README.md` (URL, commit, licence, role, adopt/reference decision).
2. `SPECS.md` — final specification: scope, architecture, crate map, numerical contracts,
   interfaces, validation plan, roadmap with exit gates, risks, decision log.
3. `CLAUDE.md` — operating rules for AI-assisted development of the port.
4. `paper/gromacs-rs.tex`, `paper/references.bib`, `paper/gromacs-rs.pdf` — IEEEtran,
   compiled with `tectonic`; author *Gaussian R&D Team*; TikZ figures; balanced prose,
   lists, tables and diagrams; appendix with technical specifications and roadmap.

## 7. Quality gates before delivery

- LaTeX compiles with no errors, no undefined references or citations, and no overfull
  boxes large enough to leave the column.
- Every figure and table fits its column or the text width.
- Every theorem has a proof or a citation; every proof was re-read for hidden assumptions.
- `SPECS.md`, `CLAUDE.md` and the paper agree on crate names, phases and tolerances.
- A closing list states what was verified, what was not, and what remains to be measured.
