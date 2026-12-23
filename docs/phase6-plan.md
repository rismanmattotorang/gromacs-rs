# Phase 6 execution plan: more than one rank

Status: plan of 2026-12-23. SPECS §15 defines the phase: domain decomposition, dynamic load
balancing, ranks for PME, distributed Fourier transforms, several simulations at once. Exit
gate: scaling on P3 within 5 % of GROMACS, and the module tests of C4. **The gate needs a
cluster; none has been available.** As in Phase 5, what needs no such machine comes first.

## What upstream does

A run on N ranks cuts the box into a grid of cells (`domdec/`), one per rank. Each rank has
the atoms of its cell ("home atoms") and, for forces, copies of those in a layer around it that
neighbours send each step (halo exchange). At a pair search atoms that left a cell move to the
next rank, and each rank builds its own topology from a reverse topology of the molecules.
Constraints and virtual sites that cross a border need atoms of their own from neighbours.
With dynamic load balancing the borders move so that ranks take equally long. PME runs on
ranks of its own, which get positions and return forces, or on all ranks with a transform that
is cut into pencils (`fft/fft5d.cpp`).

The strict oracle is built with thread-MPI, so `gmx mdrun -ntmpi N` of GROMACS gives reference
runs for any number of ranks on one machine, with `-dd`, `-rdd`, `-dlb no` fixing the grid.

## Decisions

- **Ranks are an interface, `gmx-parallel::Ranks`.** Its first implementation runs ranks as
  threads of one process and passes messages through channels, as thread-MPI does. Real MPI
  comes behind the same interface (the crate `mpi` needs a decision record and a system
  library; it is the only way to more than one machine). All units below are written and
  verified against the first one.
- **The result must not depend on the number of ranks more than upstream's does.** A sum over
  ranks is done in double precision in a fixed order of ranks. Tolerance for whole runs is
  that of Phase 3 between two numbers of ranks of GROMACS itself, measured first (6-0).
- **No DLB before everything else is verified with fixed cells**, since it makes runs differ
  from one machine to the next.

## Units

| # | Unit | Upstream | Crate | Verification | Needs a cluster |
|---|---|---|---|---|---|
| 6-0 | Reference runs with 2, 3, 4 and 8 ranks, and how far GROMACS differs from itself between them | — | `tests/refdata/ranks` | the tolerance of the rest | no |
| 6-1 | `Ranks`: ranks as threads, messages, sums in a fixed order, errors on one rank that end all | `mpi`, thread-MPI | `gmx-parallel` | order of messages, no deadlock in tests with a time limit, C6 for sums | no |
| 6-2 | The grid of cells: how many in each dimension, smallest cell, limits from bonded interactions and constraints | `domdec_setup.cpp`, `cellsizes.cpp`, `makebondedlinks.cpp`, `computemultibodycutoffs.cpp` | new `gmx-domdec` | T0: the grid, the limits and the error messages of `mdrun -ntmpi N` for the regression systems | no |
| 6-3 | Atoms to cells, and moving them at a search; global to local numbers | `distribute.cpp`, `redistribute.cpp`, `ga2la.cpp`, `collect.cpp` | `gmx-domdec` | T0 for the home atoms of each rank against a dump of the oracle | no |
| 6-4 | Zones and the halo: which atoms a rank gets from which neighbour; sending positions, returning forces and shift forces | `domdec_zones.cpp`, `haloexchangesetup.cpp`, `haloexchange.cpp`, `domdec.cpp` | `gmx-domdec` | T0 for the lists; forces of a step T1 against one rank | no |
| 6-5 | Pair search over zones | `nbnxm/pairsearch.cpp`, `gridset.cpp` | `gmx-nbnxm` | the pairs of all ranks together are those of one rank | no |
| 6-6 | Local topologies from the reverse topology; the check that no interaction is missing | `reversetopology.cpp`, `localtopology.cpp`, `localtopologychecker.cpp` | `gmx-domdec` | T0 for the lists of each rank; upstream's error for a missing interaction | no |
| 6-7 | Constraints and virtual sites across borders | `domdec_constraints.cpp`, `domdec_vsite.cpp`, `domdec_specatomcomm.cpp`, `lincs.cpp` (parallel part) | `gmx-domdec`, `gmx-constraints` | T1 against one rank | no |
| 6-8 | The step loop on ranks: energies, virial, kinetic energy, coupling, COM removal, output from all ranks, checkpoints that any number of ranks can read | `md.cpp`, `md_support.cpp`, `mdoutf.cpp` | `gmx-integrate`, `gmx-cli` (`-ntmpi`, `-dd`, `-rdd`, `-npme`) | whole runs as in Phase 3 for 2 to 8 ranks; restart with another number | no |
| 6-9 | PME on its own ranks, and on all with pencils | `pme_pp.cpp`, `pme_only.cpp`, `pme_redistribute.cpp`, `fft5d.cpp`, `parallel_3dfft.cpp` | `gmx-pme`, `gmx-fft` | T1 against PME on one rank | no |
| 6-10 | Dynamic load balancing | `dlb.cpp`, `dlbtiming.cpp`, `cellsizes.cpp` | `gmx-domdec` | cell sizes T0 for given timings; runs within the tolerance of 6-0 | to tune |
| 6-11 | Several simulations and replica exchange | `multisim.cpp`, `replicaexchange.cpp` | `gmx-integrate`, `gmx-cli` (`-multidir`, `-replex`) | the exchanges of upstream for the same seed, T0 for the decisions | no |
| 6-12 | Real MPI behind `Ranks`; halo exchange and PME between cards | `domdec_network.cpp`, `gpuhaloexchange*` | `gmx-parallel`, `gmx-accel` | the tests of 6-1 on two machines | yes |
| 6-13 | Scaling on P3 | — | `xtask` | the gate | yes |

State of 6-0 (done, 2026-12-23): `tests/refdata/ranks` has runs of GROMACS on 1, 2, 3, 4 and 8
ranks for water (5184 atoms; rigid, flexible, and with pressure coupling), argon (5832 atoms)
and a peptide with constraints, with the grids that it chose, and `differences.txt` with what
was measured. After 20 steps positions differ by up to 2e-6 nm and velocities by 4e-4 nm/ps
between any two numbers of ranks: rounding, as between two kernels. The potential energy of
water differs by 3 to 4 kJ/mol of 65,000 (5e-5 of the sum of the sizes of its terms), in every
step and for every number of ranks above one, in the short-range Coulomb term only. It is
not an error of the decomposition: each rank adds up a million pair energies of both signs
in single precision, and sums of other parts round otherwise; with reaction field the sign of
the difference is the other one, and without charges it is 3e-6. Consequences: energies of
runs on ranks are compared with a tolerance of 6e-5 of that sum against GROMACS, and the port
keeps its sums over ranks in double precision, so that its own numbers of ranks agree with
each other more closely than those of GROMACS. The port on one rank is within 7e-6 for these
systems (`gmx-integrate/tests/ranks.rs`).

State of 6-1 (done, 2026-12-23): `gmx-parallel::ranks` (ADR 0013). Ranks are threads;
`send`/`receive` by sender and tag, `sum`, `reduce`, `broadcast`, `barrier`; an error or a panic
on one rank ends the others; a rank that waits for a rank that has ended gets an error, and
messages that nobody received are an error of the run (both found by the independent review).
Tests with a time limit: order of messages, sums that give the same bits whichever rank is
first, errors of every function, a ring of 7 ranks over 200 steps.

State of 6-2 (first part done, 2026-12-23): new crate `gmx-domdec` with the unit cell
(`box.cpp`) and the choice of the grid (`domdec_setup.cpp`): for a smallest cell and a cut-off
it finds the grid that GROMACS chooses for all reference cases (`tests/refdata/ranks/grids.txt`).
The update groups (`mdlib/updategroups.cpp`) are in `gmx-constraints::update_groups` and
agree bit for bit with GROMACS, radius included.
The limit of the cell from the displacement of atoms (`minCellSizeForAtomDisplacement`) is in
`gmx-integrate::verlet_buffer` and the range of P-LINCS (`constr_r_max`) in
`gmx-constraints::constraint_range`, and the longest distances in bonded interactions
(`dd_bonded_cg_distance`) in `gmx-domdec::bonded_distance`, all also bit for bit.
Open: putting these limits together to the smallest cell and the cut-off (`DDSystemInfo`), the
number of ranks for PME when it is not given (`guess_npme`), and the sizes of the cells with
the number of pulses (`cellsizes.cpp`).

Order: 6-0, 6-1, 6-2, 6-3, 6-4 with 6-5, 6-6, 6-8 for systems without constraints, 6-7, 6-9,
6-11, 6-10. 6-11 depends only on 6-1 and can be done at any time.

## Risks

- Upstream's domain decomposition is 21,500 lines whose order of atoms on each rank decides the
  order of sums. Bitwise agreement of forces with GROMACS on several ranks is not a goal;
  agreement of lists (T0) and of forces within rounding (T1) is.
- Threads as ranks share one memory bus: scaling measured on one machine says little about a
  cluster.
