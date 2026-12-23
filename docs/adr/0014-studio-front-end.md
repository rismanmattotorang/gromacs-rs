# ADR 0014 — The Studio front end, and what it is built from

Status: accepted (Phase G, front end) · Date: 2026-12-23 · Rules: SPECS §9, §10, CLAUDE.md rule 4

New dependencies, all of them of the front end (`apps/gmx-studio/ui`), none of them of a
Rust library crate: Vite, React, TypeScript, Biome, Vitest, `@nivo/*`, Mol\*, Playwright
(development only), and `ts-rs` as a **development** dependency of `gmx-control`.

## Context

`gmx-control` (ADR 0011) is a control plane with no face: a person submits a run with
`curl` or the TUI, and watches it by reading a log. The work it drives — molecular
dynamics for skin, formulation, hair, UV filters and the healthcare targets behind them —
is work people look at: a bilayer that forms, a profile that converges, a ligand that
stays or leaves. A front end is not decoration here; it is how a run is observed while it
runs, and how what it produced is shown to the person who has to decide what to run next.

The alternative is no front end, or a desktop program in Rust alone (`egui`, `iced`). The
second loses the molecular viewer: the one piece of this that nobody should write again is
a molecular renderer, and the mature one that runs anywhere is Mol\*, which is TypeScript
and WebGL.

## Decision

- **One page, two shells.** The front end is a static bundle. The browser shell is the
  same bundle `gmx-control` serves at `/` when it is built with the feature `studio`; the
  desktop shell (G6) is Tauri 2 around the same files. There is no second implementation
  of a view.
- **React 19 + TypeScript 5.9, strict**, with `noUncheckedIndexedAccess`. Vite builds it.
  The viewer is a lazily loaded chunk, so a page that only watches a run never downloads
  Mol\*.
- **Mol\* for the molecules** (`molstar`), imported directly and used behind an interface
  of ours (`ui/src/viewer/plugin.ts`), so a change in Mol\* is confined to one file. No
  wrapper package.
- **Nivo for the charts** (`@nivo/line` and the themes), because it draws SVG that is
  readable, themed and accessible, and because one chart has one axis (see
  `docs/gui-spec.md` §9).
- **Biome** for formatting and linting, **Vitest** for unit and component tests,
  **Playwright** for the end-to-end checks against a real `gmx-control`. All pinned.
- **`ts-rs` as a development dependency of `gmx-control`** generates
  `ui/src/api/types.ts` from the `serde` types. The generated file is checked in, and
  `cargo xtask ui check` fails when it differs from what the Rust types generate: a change
  to a Rust type that the front end does not follow breaks the build, not the user's
  screen. `ts-rs` is in `[dev-dependencies]`, so nothing of it is in the program that
  runs.
- **The page holds no secret and no policy.** The token comes from the address or from
  `window.__GMX_TOKEN__`, is taken out of the address bar, and is kept in
  `sessionStorage`, never `localStorage`. The page's Content-Security-Policy is
  `default-src 'self'`, with no `unsafe-eval`. Every rule about who may do what stays in
  `gmx-control`.
- **The front end computes nothing a result depends on.** It decodes frames, draws and
  asks; every number it shows came from the server. That is what keeps the TUI, the
  command line and an agent equal citizens of the same API.

## Consequences

- A JavaScript toolchain is needed to build the Studio bundle and to run its tests. The
  Rust build does not need it: `gmx-control` without the feature `studio` builds and runs
  exactly as before, and the feature only embeds a directory that is already built.
- Mol\* is large (about 1 MB gzipped). It is a separate chunk, loaded when a viewer is
  opened, and never on the dashboard.
- The front end's dependencies move faster than this repository does. They are pinned to
  exact versions, and `cargo xtask ui gate` is what says whether an update is safe.
- A browser is now part of the test gate for the front end (Playwright). It is not part of
  the engine's gate (`validate F0`), which stays as it was.
