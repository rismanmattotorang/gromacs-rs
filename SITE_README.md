# The website

`site/` is the website of gromacs-rs: plain HTML, CSS and JavaScript, with no build step and
no outside dependency. `.github/workflows/pages.yml` publishes it to
<https://rismanmattotorang.github.io/gromacs-rs/> on every push to `main`.

## Turn it on (once)

In the repository on GitHub: **Settings > Pages > Build and deployment > Source: GitHub
Actions**. Without this setting the workflow runs but its deploy job fails and no site appears.
Then start the workflow `pages` by hand under **Actions**, or push again.

## Preview

```bash
python3 -m http.server -d site
```

Open <http://localhost:8000>. All links are relative, so the site works under any path.

## What is where

| File | Content |
|---|---|
| `site/index.html` | the page; each part is a `<section>` with an `id` |
| `site/404.html` | shown for missing addresses; has the repository name in its `<base>` |
| `site/css/site.css` | all styles; colours and fonts are variables at the top |
| `site/js/site.js` | theme button, menu, tabs, copy buttons; the page can be read without it |
| `site/paper/gromacs-rs.pdf` | copy of `paper/gromacs-rs.pdf` for previews; the workflow replaces it with the current one |
| `site/fonts/`, `site/img/` | fonts (SIL Open Font License), logo, screenshots, sharing image |

## Change something

- **Text:** edit `site/index.html`. Update the table below when a number changes.
- **Colours:** edit the variables at the top of `site.css`. Light is in `:root`. Dark is there
  twice, for the system setting and for the button; keep the two blocks equal. Text needs a
  contrast of at least 4.5 to 1.
- **Architecture diagram:** it is inline SVG, once for wide screens (`arch-wide`) and once for
  narrow ones (`arch-narrow`); change both. The class of a crate sets its look: `chip built`,
  `chip part` (in progress) or `chip plan` (planned). Also change `aria-label`, which describes
  the diagram to screen readers.
- **Diagram of a step:** inline SVG with the class `step-svg`.
- **Speed chart:** the width of each `.fill` is the speed in percent of GROMACS. Change the
  number in the bar, `data-tip` and the table below the chart with it.
- **Address:** if the repository moves, change `canonical`, the `og:` and `twitter:` lines in
  `index.html`, the `<base>` in `404.html`, `robots.txt` and `sitemap.xml`.

## Where each claim comes from

| Claim | Source |
|---|---|
| 868,000 lines; four kernel dialects; step ordered by hand; caution about input files | paper, sections I and II |
| No Rust engine of similar scope | paper, section III |
| Thirteen propositions, one theorem | paper, section IV |
| Fourteen design rules | `SPECS.md` §4 |
| Six crates may use `unsafe` | `SPECS.md` §12 |
| Same trajectory for one and four threads (first screen) | run on 2026-12-24 with `tests/refdata/ranks/water.tpr`; design: `docs/adr/0010-threads.md` |
| Seven commands | `crates/gmx-cli/src/lib.rs` |
| File formats, integrators, minimisers, methods | `docs/parity.md` |
| 174 items, all verified | `PORTING.toml` |
| 172 findings, unconfirmed upstream | `docs/findings.md` |
| Studio, eight analyses, reports, manifest, eleven packs and their limits | `docs/gui-plan.md`, `packs/` |
| Control server: this machine only, token, files by hash | `docs/adr/0011-control-plane.md` |
| Layers and crates | `Cargo.toml` of each crate; planned ones: paper, appendix A |
| Tolerance classes | `SPECS.md` §13.2 |
| 13 of 14 systems; growth of differences between builds | `docs/tolerance-calibration.md` |
| Speed 0.50 to 0.81; 91% to 93% | `docs/phase4-plan.md` |
| Small kernels 0.84 to 0.92 | paper, appendix B |
| 10 of 15 physics checks | `docs/physical-validation.md` |
| Graphics cards: software device only | `docs/gpu-testing.md`, `docs/adr/0012-graphics-cards.md` |
| 213 reference cases for the grid of cells | `docs/phase6-plan.md` |
| 13 fuzz targets; 24-hour run open | `docs/phase3-plan.md` |
| State of the phases | `docs/phase3-plan.md` to `docs/phase7-plan.md`, `docs/gui-plan.md`, `SPECS.md` §15 |
| Build and run times in the quick start | measured on 2026-12-24 on a Linux machine with four cores |
| 25 minutes for the C++ build; tools it needs | `README.md` |
