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
