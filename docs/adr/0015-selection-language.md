# ADR 0015 — PyMOL's selection language, re-implemented in Rust

Status: accepted (Phase G3) · Date: 2026-12-23 · Rules: SPECS §5, §9, CLAUDE.md rules 1, 3, 4

No new dependency: `gmx-select` needs `gmx-core` and `gmx-topology`, both of layer L0.

## Context

Everything a person does to a molecular system begins by choosing part of it: the lipid
tails, the ligand, the residues within 0.4 nm of it, the water in the head-group region.
Three languages were candidates.

1. **Upstream GROMACS' own selection language**, from the trajectory-analysis framework.
   It is the language this project will eventually have to port for `gmx select`,
   `gmx trajectory` and the rest.
2. **PyMOL's.** It is what the people who look at molecules have in their fingers, and the
   front end is PyMOL-flavoured throughout (`show cartoon`, `color element`).
3. **Neither**: a form with drop-downs.

Open-Source PyMOL's C code is not used anywhere in this project, and this is not a case
where it could be: the language lives inside PyMOL's object layer, PyMOL is a program and
not a library, its licence is not an OSI licence, and the target here is a browser. What
is taken is the *documented grammar*, which is a description, not code.

## Decision

- **`crates/gmx-select` (L1)** implements the language in Rust: a lexer, a Pratt parser, a
  typed AST and an evaluator over a flat `System` built from `gmx-topology`'s `Mtop` and,
  where there are coordinates, the positions of a frame. It is new code throughout.
- **The grammar is PyMOL's**: classes (`polymer`, `solvent`, `backbone`, `organic`, …),
  property selectors (`name`, `resn`, `resi`, `chain`, `elem`, `index`, `molecule`),
  comparisons (`b < 30`), the operators `and`, `or`, `not`, the whole-unit operators
  (`byres`, `bychain`, `bymol`) and the distance operators (`within … of`, `near_to`,
  `beyond`, `around`, `expand`, `gap`), with PyMOL's precedence and its macros
  (`A/10-20/CA`).
- **Distances are in nanometres**, not PyMOL's ångström. Every other number in this
  program is in the units of GROMACS, and a selection whose unit differs from the box it
  is written beside is a trap. The vocabulary says the unit on every distance operator.
- **What cannot be answered is said, not hidden.** A run input file carries no chain
  identifier, so `chain` answers no atom *with a warning that says why and what to use
  instead*; a triclinic box is searched without periodic images, with a warning; a
  distance without coordinates is an error with that sentence. An empty answer and an
  unanswerable question are different things, and a person reading a screen has to be able
  to tell them apart.
- **One implementation, every client.** `POST /v1/select` evaluates on the server, and the
  command bar, `gmx selection` and anything else ask it. A selection that cannot be read
  answers 200 with `ok: false` and the span of the offending word, because a half-typed
  selection is not a failed request: the bar shows the count as the person types.
- **The command-line name is `gmx selection`, not `gmx select`.** Upstream's `gmx select`
  takes the other language; that name is kept free for its port.

## Consequences

- When upstream's own language is ported, this project will have two selection languages.
  That is the cost of the choice, and it is the cost of serving the two audiences: a
  person at the viewer, and a script that mirrors upstream.
- The classes are tables of residue and atom names (amino acids, nucleotides, waters, the
  solvents a formulation study uses, ions, metals). A force field that names things
  otherwise will not be recognised; the warning when a class chooses nothing says exactly
  that, and the tables are one `const` to extend.
- `gap` needs van der Waals radii. Bondi's values are used, which is what a viewer draws
  with; they are a table in `system.rs` and not a force-field property.
- The evaluator is O(n) over atoms, and the distance operators use a cell grid over the
  reference set, so `within` over a solvated system is a search over neighbouring cells
  and not over the box.
