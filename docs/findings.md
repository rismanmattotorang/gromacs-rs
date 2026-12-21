# Findings about upstream behaviour

Things the port brought to light in GROMACS `release-2027` @ `ee69e670`. Each is
reproduced by a test. The intent is that the port matches upstream **bit for bit**
wherever upstream terminates normally, and deviates only where upstream has undefined
behaviour, aborts or does not terminate. That is tested, not proved: an independent
review found two violations on degenerate inputs (fixed 2026-12-20, see the end). None has been reported upstream yet; each needs
independent confirmation first.

| ID | Where | Finding | Port behaviour | Test |
|---|---|---|---|---|
| F-1 | `pbc_dx`, `max_cutoff2` | For some boxes that `check_box` accepts, `pbc_dx` returns a vector shorter than `sqrt(max_cutoff2)` that is **not** the minimum image. `max_cutoff2` bounds the cut-off by half the shortest *box vector*, but the shortest *lattice* vector can be a sum of box vectors. Example: box rows (5,0,0), (−2.4,4,0), (2.2,−1.9,3); b+c = (−0.2,2.1,3) has length 3.67 nm, shorter than every box vector; for d = (0.1,−1.4,−1.45), `pbc_dx` returns d (2.018 nm) although d+b+c is 1.704 nm; `sqrt(max_cutoff2)` = 2.089 nm. Measured: 87 of 440,249 random in-cell pairs over 610 boxes (9 boxes affected). Rectangular boxes and the standard dodecahedron/octahedron cells are not affected. | identical to upstream (T0) | `properties.rs::upstream_minimum_image_gap_is_preserved` |
| F-2 | `pbc_dx_aiuc` | The returned shift index is documented as valid when in `[0, 45)`. For a box whose second vector is short, the nearest image can need two y-shifts; the index then aliases to an in-range value that does not reconstruct `dx`. | identical to upstream (T0) | `properties.rs::dx_aiuc_shift_index_reconstructs_dx` |
| F-3 | `UniformIntDistribution<uint64_t>` | For a range of 2^63 or more the bit-count computation shifts a 64-bit value by 64: undefined behaviour in C++. | defined result (full 64-bit draw with rejection); documented deviation | `differential_random.rs` (guarded), unit tests |
| F-4 | `pbc_dx`, `pbc_dx_d`, `put_atoms_in_triclinic_unitcell`, `put_atoms_in_compact_unitcell` | The reduction `while` loops do not terminate for an infinite coordinate, for a finite one beyond about 2^25 box lengths (`f32`; 2^54 in `f64`), where adding the box no longer changes the value, or for a non-positive box diagonal in a periodic dimension (a negative z diagonal passes `check_box`). A NaN coordinate does terminate. Just below the limit the loops take O(distance / box) steps. | the loop stops when a step no longer changes the value; the component keeps its last value | `properties.rs::non_terminating_upstream_inputs_return` |
| F-5 | `pbc_dx`, `pbc_dx_d`, screw case | The lower-bound loop on x adds the **y** box length (`fbox_diag[YY]`). Looks like a typo; it changes results only when x and y lengths differ. | preserved (T0) | `differential_pbc.rs` |
| F-6 | `pbc_dx` after `set_pbc_dd` | No one-dimensional case: `gmx_fatal`. | plain difference returned; documented | module docs of `gmx_core::pbc` |
| F-7 | `generateCanonical`, `NormalDistribution<float>` | 2027 computes `float(u64) / 2^64` with a 1.0 → 0.0 replacement, and the float normal transform in double. Both differ from the 2024-era description in the first draft of the spec. | as 2027 (T0) | `refdata.rs`, `differential_random.rs` |
| F-8 | `ThreeFry2x64General<R, 0>` | With no internal counter bits, the third draw makes `increment` write `ctr[2]`, one past the array: undefined behaviour. In the oracle build the first block repeats without an error. This is the configuration the integrators use (`update.cpp`, `coupling.cpp`), where at most two values are drawn per restart. | the third draw is an error ("exhausted"), as for every other width | unit tests in `threefry.rs`; not compared with the oracle beyond two draws |
| F-9 | `ThreeFry2x64General::restart` | A refused `restart` (reserved counter bits set) throws before regenerating the block, leaving the old block and index in place. | the engine is reset before the error is returned, so later draws differ from upstream until the next successful restart | rustdoc of `restart`; not compared |
| F-10 | `xdr3dfcoord` (encode), `magicints` | The loop `while (smallidx < LASTIDX && magicints[smallidx] < mindiff)` can leave `smallidx` at 73, one past the table, and `maxidx = min(LASTIDX, smallidx + 8)` reads `magicints[73]` already from `smallidx` 65 (all neighbouring atoms more than 2,642,245 units apart): out-of-bounds reads, undefined behaviour. | index limited to the last entry (72); frames stay readable by GROMACS; documented deviation | `properties.rs::far_apart_atoms_use_the_last_table_entry` |
| F-11 | `xdr3dfcoord` (encode) | `SQR(dx) + SQR(dy) + SQR(dz) >= smaller * smaller` is computed in `int`. Inside a run each difference is below `smallnum`, so the sum overflows once `smallnum` exceeds 26,754 (from table entry 48, where it is 32,768), and `smaller * smaller` overflows from entry 52 (`smaller` ≥ 46,341). The size index can rise eight entries above its start, so frames whose closest neighbours are more than 8,192 units apart (start above entry 39) can reach this: undefined behaviour. In the oracle build the bytes written differ from both the wrapped and the exact evaluation. | exact (64-bit) evaluation; the stream is valid either way, only the size adaptation differs; documented deviation | `differential_xdr.rs` (guarded: the oracle is asked only when the smallest neighbour distance is at most 8,192 units or no run of close atoms can occur); `properties.rs` round trips beyond |
| F-12 | `sendBits`, `receiveBits`, `sizeOfInt` | (a) `sendInts` pads with up to 63 zero bits in one `sendBits` call, which shifts an `int` by 32 or more: undefined. It needs a packed field of at least 48 bits and an atom at the exact minimum in x and y, so it is uncommon (9 of 960 generated frames in the review) but occurs in valid data. (b) `receiveBits` computes the mask `(1 << 32) - 1` for a 32-bit field: undefined; reached when an extent is 2^30 units or more, because (c) `sizeOfInt` shifts a signed `1` past bit 30 and so reports 32 bits where 31 suffice. | (a) zero, as every compiler produces; (b) all 32 bits; (c) the 32 preserved, since it fixes the layout | `differential_xdr.rs` (a: matches; b: guarded, extents below 2^30), `xdr3d.rs` unit tests |
| F-13 | `xdr3dfcoord` (encode), unrepresentable input | A scaled coordinate beyond ±2,147,483,520, or NaN, is converted to `int` anyway (undefined), the frame is written, and only then 0 is returned. A frame whose extent overflows returns 0 after the header was written. | nothing is written, `GmxError::Range` | `properties.rs::unrepresentable_coordinates_are_refused_and_nothing_is_written` |
| F-14 | `xdr3dfcoord` (decode), corrupted input | No validation of the stream: `smallidx` from the file indexes `magicints` unchecked (and is moved by ±1 per atom without a bound); a run length of up to 30 values is read into 30 `int`s and written to the output without checking the atom count (heap overflow by up to 9 atoms); the stored byte count is passed to `xdr_opaque` even if larger than the buffer allocated from the atom count; an atom count that differs from the caller's only prints a warning and continues into the caller's buffer. | every case is `GmxError::InvalidInput`, `FileIo` or `InconsistentInput` (a count *below* the caller's is accepted, as upstream); allocation is bounded by the bytes present | `properties.rs::corrupted_input_never_panics` (36,000 damaged frames), `absurd_headers_do_not_allocate`, `wrong_atom_count_and_truncation_are_errors` |

## Consequences for gromacs-rs

- F-1 and F-2 matter for analysis tools and bonded interactions on unusual triclinic
  boxes, not for the pair search (which uses its own grid shifts). They are kept, because
  the port's first duty is parity. A correct minimum-image routine (lattice reduction
  first) can be offered later under a different name; it must not replace `Pbc::dx`.
- Design rule: **parity first, repair second, never silently.** A repaired behaviour is a
  new function or a named option, recorded here and in `docs/parity.md`.

## Corrections after independent review (2026-12-20)

A reviewer session with its own unguarded shim found two places where the first version
of the port did *not* match a defined upstream result. Both were guards that were wider
than "upstream does not terminate":

1. `put_atoms_in_triclinic_unitcell` skipped any atom with a non-finite coordinate.
   Upstream terminates for NaN and still wraps the other components.
   Example: cube 3.5, x = (NaN, −1.9035206, 5.809883) → upstream (NaN, 1.5964794, 2.309883).
2. The same function returned early when the shear terms were not finite. For a box so
   small that `box[1][1]*box[2][2]` underflows (10⁻³⁰ nm), upstream still wraps y and z.

Both are fixed; `differential_pbc.rs::triclinic_unit_cell_with_nan_coordinates_and_tiny_boxes_is_bit_identical`
compares 106,200 such atoms with the oracle. The lesson is in `docs/porting.md`: a guard
in the port must be exactly the set of inputs on which upstream fails, and the oracle
wrapper must not hide the rest.

## Phase 2a, unit 1: XDR and compressed coordinates (2026-12-21)

F-10 to F-14 are all in `fileio/libxdrf.cpp`. Two of them were found the hard way: the
first differential run disagreed on 2 of about 1,200 frames, and both reductions led to
undefined behaviour upstream (F-11, then F-12a as a debug-build panic in the port),
not to a porting error. The oracle wrapper now asks GROMACS only where its `int`
arithmetic is defined (`xtc_encode_is_defined` in `crates/gmx-oracle/src/oracle.rs`,
written independently of the port in 64-bit arithmetic) and the port's behaviour outside
that set is covered by round-trip properties instead.

F-14 is the one with consequences outside this project: a crafted `.xtc` file can make
GROMACS write past a heap buffer. It has not been reported upstream; it needs
confirmation on an unmodified release build first (SPECS §18).

The independent review (2026-12-21) found no defect in the port after 70,000 frames of
its own and 400,000 corrupted streams against a literal translation of the upstream
reader. It found the oracle guard one too wide at an extent of exactly 2^30 − 1 units
(GROMACS then decodes its own output wrongly: F-12b), found the guard far narrower than
necessary elsewhere, and corrected three statements above. The first version of the port
also turned "fewer atoms in the file than the caller expects" into an error, which
upstream accepts; that is restored.

## Phase 2b/2c: topology and run input files (2026-12-21)

| # | Where | What upstream does | What gromacs-rs does | Test |
|---|---|---|---|---|
| F-15 | `readTpxBody` (`tpxio.cpp`) | After reading the parameters, the body is serialised again in the *current* format (to keep it for checkpoints). The writing pass runs the same `do_inputrec` and changes the object it writes: `tpxFileVersion` becomes the current version (140) whatever the file was; `andersen_seed`, `useTwinRange` and `bAdress` are reset by the `else` branches for removed features; the window `lambda_start_n`/`lambda_stop_n` is derived again from `lambda_neighbors`. So `ir.tpxFileVersion` never tells the version of the file that was read, and `useTwinRange` computed three lines earlier is always false. | the same values, set in one documented function (`reserialisation_effects`); the file version is in the header | `differential_tpr.rs` (files of versions 73, 110, 111) |
| F-16 | `do_fepvals`, versions ≥ 79 | The array of seven `separate_dvdl` flags is written inside the loop over the seven components: 49 booleans instead of 7. | read the same way | `differential_tpr.rs` (`nonanol-fep`, `nonanol-expanded`, `dhdl.tpr`) |
| F-17 | `do_tpxheader`, `do_mtop`, … on damaged files | Counts from the file size allocations and loops unchecked (`snew(atoms->atom, nr)`, `resize(numTypes)`), symbol indices go through `gmx_fatal`, a function type outside the enumeration indexes `interaction_function` out of bounds. | every count is checked against the bytes that are left before allocating; all failures are `InvalidInput` or `FileIo` | `tpr.rs::random_damage_never_panics` (16,000 damaged files), `damaged_headers_are_errors` |
| F-18 | `gmx_mtop_t::finalize` | Reads the environment variable `GMX_MAXRESRENUM` with `sscanf` inside a data-structure method. | the value is an argument of `Mtop::finalize`; the reader passes `None` | `differential_tpr.rs` (derived block indices) |

## Phase 3: listed forces (2026-12-21)

| # | Where | What upstream does | What gromacs-rs does | Test |
|---|---|---|---|---|
| F-19 | `bonded.cpp`, all scalar kernels | Intermediate precision depends on how a literal is written. `0.5 * k * drh2` (restraint bonds, linear angles, improper dihedrals, dihedral restraints, G96 bond energy) is evaluated in double and rounded once; `half * kk * dx2` with `const real half` (harmonic) in single. `1.0 - lambda` is a double subtraction, `one - lambda` (Morse) a single one. Angles in degrees are converted with the double constant and then rounded. The same formula therefore rounds differently from kernel to kernel. | each expression in the precision upstream evaluates it in; documented in the module | `differential_bonded.rs`; mutants that move one expression to single precision are killed |
| F-20 | `bonds`, `restraint_bonds`, `polarize`, `urey_bradley` | dV/dλ is added before the `dr2 == 0` test that skips energy and force, so coincident atoms contribute to dV/dλ but not to the energy. `morse_bonds`, `g96angles` and the cross terms have no such test and give NaN for coincident atoms. | the same | `degenerate_geometries_equal_the_reference` |
| F-21 | `pdihs` | The proper-dihedral kernel is the only scalar kernel that honours the flavour for energies: with `ForcesNoSimd` it returns 0 and leaves dV/dλ alone; all other kernels compute both regardless. | the same | `differential_bonded.rs` (all three flavours) |
| F-22 | `FENE_bonds`, `water_pol` | `gmx_fatal` (process exit) for a FENE bond at or beyond `bm`, and for a water-polarisation list whose entries do not all have the first entry's type; forces of earlier entries are already added. | `SimulationInstability` and `InvalidInput`; the force array is left partly updated as upstream leaves it (that partial state is not compared: the shim refuses before calling the kernel) | `properties.rs::bad_input_is_an_error_not_a_panic`; `differential_bonded.rs::fene_refusals_agree_with_the_reference` (same lists refused, including a bond of exactly `bm`) |
| F-23 | elementary functions | `acos`, `sin`, `cos`, `exp`, `log`, `atan2`, `cbrt` come from the C library. Bitwise equality of bonded forces therefore holds between two programs on one machine, not between machines or C libraries. | calls the same library functions through `std`; stated as the scope of the T0 claim | — |
| F-24 | `settle_proj` | `calcvir_atom_end *= DIM` and then `ow1 < calcvir_atom_end` with `ow1` an atom index: a leftover from flat-array offsets. Waters whose oxygen index is below three times the bound add to the virial. The only caller passes 0 or the number of home atoms, so it is harmless there. | the same bound, documented on the function | `differential_settle.rs` (a bound of half the atoms) |
| F-25 | `invertMatrix` | The determinant test `fc <= 1e-24 \|\| fc >= 1e24` is false for NaN, so zero distances or masses give a NaN projection matrix instead of the fatal error. For a determinant out of range the process exits. | NaN passes as upstream; out of range is `InvalidInput` | `properties.rs` |
| F-26 | `settleTemplate` | A molecule too distorted to settle sets a flag and the loop continues with a clamped value; positions of that molecule can be NaN, and the sign bit of the NaN depends on compiler operand order. The virial of one call is summed in single precision before it is added to the caller's tensor. | the same; the test compares NaN by class, everything else by bits | `differential_settle.rs` (797 flagged calls) |
| F-27 | `pbc_dx_aiuc` with `spreadBondForces` | In a triclinic box two bonded atoms several images apart get a shift with a component beyond the shift-vector table (the source comments on it); with the virial flavour `fshift[shiftIndex]` is then written out of bounds. Found by the independent review. | `InvalidInput` with the virial flavour; other flavours do not use the shift and agree bit for bit | `differential_bonded.rs::a_shift_without_a_shift_vector_is_refused` (the shim runs the kernel on a guarded copy) |
| F-28 | SPECS.md | Names the listed-forces crate `gmx-listed` in one place and `gmx-bonded` (with a `gmx-simd` dependency) in another. | not resolved: raised for the owner of the spec; the crate is `gmx-bonded` without SIMD so far | — |
| F-29 | `do_update_md` | Which leap-frog kernel runs depends on the build and the step: with SIMD, no partially frozen atoms and at most one T-scaling value, the SIMD kernel computes `fma(f * invMass, dt, v)` and `fma(v, dt, x)`, fused on hardware with FMA; otherwise the simple kernel computes `lambda * v + f * invMassPerDim * dt` and `x + v * dt`. The two round differently, so a trajectory depends on the SIMD flavour of the build and switches kernel on coupling steps. | `SimdUpdate` names the flavour to reproduce (`None`, `Fused`, `Unfused`); the fused one is a scalar `mul_add` | `differential_update.rs`; `properties.rs` shows fused and unfused differ |
| F-30 | `t_inputrec` destructor, `gmx_stochd_t` | `done_inputrec` indexes `anneal_time[i]` for every T-coupling group and the Andersen branch reads `tau_t` and `ref_t` without checking that they were allocated: a default-constructed input record with `ngtc > 0` crashes. | not applicable to the port (slices); the shim allocates them | — |

