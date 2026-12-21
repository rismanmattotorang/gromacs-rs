# Parity with GROMACS 2027.0 (`release-2027` @ `ee69e670`)

Status of each upstream module. "Verified" means reference-data, differential (oracle)
and property tests pass at the stated tolerance class (SPECS §13.2). The ledger of
files is `PORTING.toml`; this page is the human summary. Last updated 2026-12-21.

| Upstream module | Rust location | Status | Class | Notes |
|---|---|---|---|---|
| `random/threefry.h` | `gmx-core::random::threefry` | verified | T0 | 13, 20 and 40 rounds; 13 counter widths from 1 to 128 against the oracle, width 0 by known answers; deviations F-8, F-9 |
| `random/seed.h` (`RandomDomain`) | `gmx-core::random::domain` | verified | T0 | `makeRandomSeed` (entropy) not ported |
| `random/uniformrealdistribution.h` | `gmx-core::random::uniform_real` | verified | T0 | |
| `random/uniformintdistribution.h` | `gmx-core::random::uniform_int` | verified | T0 | deviation F-3 |
| `random/normaldistribution.h` | `gmx-core::random::normal` | verified | T0 same host | libm `log` |
| `random/tabulatednormaldistribution.h` | — | Phase 3 | | needs `erfinv`; with the integrators |
| `random/gammadistribution.h`, `exponentialdistribution.h` | — | Phase 5 | | with v-rescale / Andersen |
| `math/units.h` | `gmx-core::units` | verified | T0 | 30 constants |
| `pbcutil/pbc.cpp`, `pbc.h`, `ishift.h` | `gmx-core::pbc` | verified | T0 | findings F-1, F-2, F-4–F-6; `pbc_dx` after `set_pbc_dd` not in CI yet |
| `pbcutil/pbc_simd.h`, `pbc_aiuc.h` | — | Phase 3 | | with `gmx-simd` |
| `pbcutil/mshift.cpp`, `rmpbc.cpp`, `do_pbc_mtop` | — | Phase 2 | | need the molecule graph |
| `pbcutil/boxutilities.cpp` | — | Phase 5 | | with pressure coupling |
| `utility/vec.h`, `vectypes.h` | `gmx-core::math` | partial | T0 | only what `pbc` needs |
| `fileio/libxdrf.cpp` (`xdr3dfcoord`) | `gmx-io::xdr3d` | verified | T0 | both directions; 2,095 generated frames (575,000 atoms) and 45 frames of 7 upstream `.xtc` files byte-identical; deviations F-10–F-14 |
| XDR primitives (`external/rpc_xdr`, `fileio/xdrd.cpp`) | `gmx-io::xdr` | verified | T0 | written from RFC 4506, not ported (ADR 0005); int, int64, float, double, opaque, string, float vector |
| `fileio/xtcio.cpp` | `gmx-io::xtc` | verified | T0 | files written by both identical (30 files, 115 frames), 45 frames of upstream files read identically; frame index by headers instead of upstream's heuristic search |
| `fileio/trrio.cpp` | `gmx-io::trr` | verified | T0 | 40 generated files (113 frames) identical; 37 frames of 6 upstream files, single and double precision |
| `fileio/groio.cpp` | `gmx-io::gro` | verified | T0 | 36 upstream files (41,513 atoms) and 21 unusual hand-made files read identically; 120 generated files written byte-identically; C text parsing (`strtod`, `sscanf`, `fgets2`, `%f`) in `gmx-io::ctext` |
| `topology/ifunc.h`, `idef.h`, `atoms.h`, `topology.h/.cpp` (data model) | `gmx-topology` | verified | T0 | interaction function table (95 rows) equal to the oracle; `t_iparams` as an enum with the C union image for comparison; `gmx_mtop_t`, molecule types and blocks, groups, `finalize` (block indices, residue renumbering limits). Not yet: `mtop_util` atom loops and lookups, local topology, `topsort`, symbol table as such, exclusion generation |
| `fileio/tpxio.cpp` (reading), `serialization/inmemoryserializer.cpp`, `serialization/keyvaluetreeserializer.cpp` | `gmx-io::tpr` | verified (reader) | T0 | 26 run input files, versions 73, 110 (double), 111, 129 and 140: header, box, coordinates, velocities, full topology and all simulation parameters equal to `read_tpx_state` (1.55 MB of content, byte for byte), with and without parameters. Not ported: writing; pull, AWH, rotation and swap parameters (`NotImplemented`); version branches without a test file are transcribed only (versions below 73 and 74–109; mutation check: 31 mutants, 21 killed, the 10 survivors are all in such branches) |
| `listed_forces/bonded.cpp` (scalar kernels) | `gmx-bonded::kernels` | verified | T0 | `calculateSimpleBond` for 26 function types (bonds, G96, Morse, cubic, FENE, restraint bonds; angles, G96, linear, quartic, Urey-Bradley, cross terms; proper, improper, RB, Fourier dihedrals; polarisation, water polarisation, Thole; angle and dihedral restraints): energy, dV/dλ, forces and shift forces bit for bit, three flavours, with and without PBC in 13 box set-ups, 6,552 random lists (143,614 interactions), 360 degenerate ones, lists with repeated atoms, λ outside [0, 1] and empty lists (5,399 interactions), FENE lists refused by both sides, and atoms too many images apart for a shift vector (an error here, out-of-bounds upstream). Review findings applied; no reference-data test yet. Mutation check: 35 mutants, 27 killed; the 8 survivors are equivalent (exact factors of 0.5 and 4, branch points where the potential is continuous) or change a double intermediate below single-precision resolution. Not ported: restricted bending/torsion and CBT (`restcbt.cpp`), CMAP, tabulated interactions, the SIMD flavour. Not benchmarked |
| `mdlib/settle.cpp` (scalar path) | `gmx-constraints::settle` | verified | T0 | `settleParameters`, `SettleData::setConstraints`, `csettle` and `settle_proj`: parameters, constrained positions, corrected velocities, virial and the distorted-molecule flag bit for bit (NaN compared by class) on 3,264 `csettle` calls (40,578 waters, 17 water models, with and without PBC, molecules split over box boundaries, 797 calls with a distorted molecule) and 1,632 `settle_proj` calls. Mutation check: 18 mutants, 15 killed; the 3 survivors are equivalent for finite input (`-a + b` against `b - a`; `max` on a value that is never NaN without the result being NaN anyway; the flag threshold between 0 and 1e-12, which no generated case lands in). Not covered: the SIMD path, `getSettleTopologyData` against the reference (property tests only). Not benchmarked |
| `mdlib/update.cpp` (leap-frog) | `gmx-integrate::leapfrog` | verified | T0 | `do_update_md` with its three kernels (general: Nosé-Hoover, anisotropic Parrinello-Rahman, group and cosine acceleration; simple: several T-scaling groups, diagonal Parrinello-Rahman, partially frozen atoms; SIMD: reproduced with a scalar fused multiply-add): new positions and velocities bit for bit on 3,024 calls (108,551 atoms) over all 7 × 6 coupling settings, three kinds of acceleration, steps on and off the coupling periods. Mutation check: 21 mutants, 20 killed, 1 equivalent (a matrix multiplied by a zero time step). Verified against a reference with fused SIMD only. Not ported: box-deformation flow, `finish_update`, velocity Verlet, SD, BD. Not benchmarked |
| `fileio/g96io.cpp`, `pdbio.cpp`, `enxio.cpp`, `checkpoint.cpp`, index files | — | Phase 2a | | not on the path to the reference engine; after TPR reading |
| everything else | — | not started | | see SPECS §15 |

New in gromacs-rs (no upstream counterpart): `gmx-core::sum` (reproducible fixed-shape
`f64` reduction, rule R6), `gmx-core::error`, `gmx-core::precision`.
