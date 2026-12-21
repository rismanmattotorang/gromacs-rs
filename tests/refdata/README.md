# Reference data

XML reference data copied unchanged from the GROMACS test suite at the pinned commit
(`ee69e670`, branch `release-2027`), LGPL-2.1-or-later.

| Directory | Upstream location |
|---|---|
| `random/` | `src/gromacs/random/tests/refdata/` |
| `pbcutil/` | `src/gromacs/pbcutil/tests/refdata/` |
| `fileio/` | `src/gromacs/fileio/tests/refdata/` (XML); `src/testutils/simulationdatabase/` and `src/gromacs/trajectoryanalysis/tests/` (`.xtc`, `.trr` and `.gro` files) |

Do not edit these files. To add data, copy the upstream file and name it in the test
that reads it (`gmx_testkit::refdata`). Real values were written by a double-precision
build with 17 significant digits; tests state the tolerance they compare with.
