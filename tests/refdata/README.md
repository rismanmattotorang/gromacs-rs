# Reference data

XML reference data copied unchanged from the GROMACS test suite at the pinned commit
(`ee69e670`, branch `release-2027`), LGPL-2.1-or-later.

| Directory | Upstream location |
|---|---|
| `random/` | `src/gromacs/random/tests/refdata/` |
| `pbcutil/` | `src/gromacs/pbcutil/tests/refdata/` |
| `fileio/` | `src/gromacs/fileio/tests/refdata/` (XML); `src/testutils/simulationdatabase/` and `src/gromacs/trajectoryanalysis/tests/` (`.xtc`, `.trr` and `.gro` files); `src/gromacs/energyanalysis/tests/` (`.edr` files, `EnergyTest_*.xml`) |
| `gmxpreprocess/` | `src/gromacs/gmxpreprocess/tests/` (10 of the `.pdb` files); its `refdata/` (`GetIrTest_*.xml`) |
| `listed_forces/` | `src/gromacs/listed_forces/tests/refdata/` (listed pairs and position restraints) |
| `mdlib/` | `src/gromacs/mdlib/tests/refdata/` (48 of the 672 files of Parrinello-Rahman coupling; stochastic dynamics; virial) |
| `nbnxm/` | `src/gromacs/nbnxm/tests/refdata/` (the kernel for perturbed pairs) |
| `cpt/` | written here by the pinned GROMACS (`gmx mdrun`) from the same systems; `generate.sh` holds the inputs. The files have the time they were written, so new ones differ |
| `tpr/` | written here by the pinned GROMACS (`gmx grompp`) from `src/testutils/simulationdatabase/` systems; `generate.sh` holds the inputs and regenerates the files byte for byte |

Do not edit these files. To add data, copy the upstream file and name it in the test
that reads it (`gmx_testkit::refdata`). Real values were written by a double-precision
build with 17 significant digits; tests state the tolerance they compare with.
