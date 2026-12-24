# Phase 7 execution plan: methods

Status: plan of 2026-12-23. SPECS §15 names the scope: free energy, AWH, pulling, electric
fields, density fitting, SD and BD, multiple time stepping, energy minimization, remaining
couplings. Exit gate: the workflows W4 to W7 pass (solvation and binding free energies, a
potential of mean force with AWH, replica exchange), judged by T4.

## What is there already

Phase 3 brought more of this scope than its plan asked for, each part verified against
`gmx mdrun`: free-energy perturbation with soft-core interactions, expanded ensembles and
simulated tempering; pulling (without transformation coordinates); electric fields; SD and BD;
velocity Verlet with MTTK; all thermostats and barostats; walls; NMR restraints. See
`docs/parity.md`.

## Units

All can be verified here with the strict oracle on one rank; none needs special hardware.

| # | Unit | Upstream | Crate | Verification |
|---|---|---|---|---|
| 7-1 | Energy minimization: steepest descent, conjugate gradients, L-BFGS; `-c` with the lowest energy; the end messages | `mdrun/minimize.cpp` (3,600 lines) | `gmx-integrate::minimize`, `gmx-cli` | steepest descent T0 for step sizes and accepted steps, energies T1 per step against `mdrun`; the others T2 for the path and the final energy within the tolerance of forces; with constraints, virtual sites, frozen atoms, position restraints |
| 7-2 | Multiple time stepping: which forces at which step, combined forces, the virial, checks of the settings in `grompp` | `mdtypes/multipletimestepping.cpp`, `sim_util.cpp`, `update.cpp` | `gmx-integrate`, `gmx-prep` | whole runs as in Phase 3 for each group of slow forces; the errors of `grompp` |
| 7-3 | AWH: grid of the bias, coordinate state, updates of the free energy, histogram size, target distributions, covering check, output to the energy file, checkpoint; reading its parameters in `grompp` | `applied_forces/awh/` (8,000 lines) | new `gmx-awh`, `gmx-prep`, `gmx-integrate` | the module's own tests ported (refdata); bias and free energy per update T1 against `mdrun` with pull coordinates and with λ as a dimension; restart exact |
| 7-4 | Sharing a bias between simulations | `biassharing.cpp` | `gmx-awh` | after 6-11 |
| 7-5 | Enforced rotation, all potentials (iso, pm, rm, rm2, flex, flex2 and their variants) | `pulling/pull_rotation.cpp` (4,100 lines) | `gmx-integrate::rotation`, `gmx-prep` | energies and torques per step T1; output files |
| 7-6 | Density-guided simulation | `applied_forces/densityfitting/`, `math/densityfit.cpp`, `fileio/mrcdensitymap.cpp` | `gmx-integrate`, `gmx-io` (MRC maps) | similarity measures T1 against upstream's tests; forces of a step T1 |
| 7-7 | Pull transformation coordinates | `pulling/transformationcoordinate.cpp`, `muparser` | `gmx-integrate::pull` | an expression parser is needed: its own unit, verified against upstream's for the grammar it accepts |
| 7-8 | Remaining: computational electrophysiology (swapping), interactive MD, essential dynamics; each decided when reached, since few use them | `swap/`, `imd/`, `essentialdynamics/` | — | — |
| 7-9 | Workflows W4 to W7 | — | `tests/physval` | T4: free energies and a PMF within the statistical error of GROMACS's own; W7 after 6-11 |

State of 7-1: steepest descent is done (`gmx mdrun` with `integrator = steep`, `-c` with the
lowest energy, `-v` with a line for each step). In nine reference runs it accepts the same steps
with the same step sizes as GROMACS and tells the same texts; energies agree to 5e-6 of the
largest term and forces to 1e-3 after 30 steps. An independent review found five
points (dV/dλ in the output of a free-energy minimization, a missing text, the step growth in
single precision, a printed atom number, F-166 and F-167); all are fixed and in the reference
runs. Conjugate gradients are done (`integrator = cg`): in nine reference runs the same steps, texts and numbers of evaluations as GROMACS, with numbers inside what three builds of GROMACS differ by (flexible water after 25 steps: 0.6 kJ/mol of 9,700 and 1.5e-2 of the forces); F-171 lists what is odd upstream. L-BFGS is done (`integrator = l-bfgs`): in ten reference runs the same steps, texts, frames and numbers of evaluations as GROMACS, with numbers inside what three builds of GROMACS differ by; F-172 lists what is odd upstream. The whole path of a search is compared on Linux only, where the reference runs were written: on macOS GROMACS itself, built with the same strict settings, does not reproduce them (`em-lbfgs-reset` takes 70 energy evaluations there for 58 and ends at another energy), so there the tests compare the start of each run only. An independent review of both found two faults (the slopes in L-BFGS's line search, and an energy that is not a number taken as convergence), which are fixed and in the reference runs. Open:
minimization with shells; cards; `-c` with another format than `.gro`; walls, pulling and
distance restraints in a minimization are untested.

Order: 7-1 first (every workflow starts with a minimization, and until now inputs had to be
minimized with GROMACS); then 7-2, 7-3, 7-5, 7-6, 7-7. 7-9 runs long and is started as soon as
7-1 and 7-3 are done.

## Risks

- Minimizers other than steepest descent amplify rounding: after some ten steps two builds of
  GROMACS differ, too. The tolerance is calibrated from C++ against C++ before the port is
  judged, as in `docs/tolerance-calibration.md`.
- AWH keeps much state in double precision and writes it into checkpoints and energy files;
  both formats are read already (`gmx-io`), the reader of its parameters in the run input too.
