# ADR 0005 — The XTC coordinate codec and XDR primitives are ported, not imported

Status: accepted (Phase 2a) · Date: 2026-12-21

## Context
SPECS §5.2 (v1.1) listed the `molly` crate as the XTC reader of `gmx-io`. Phase 2a
needs XDR primitives (used by XTC, TRR, EDR, TPR and checkpoint files) and the
compressed coordinate block of XTC (`xdr3dfcoord` in `fileio/libxdrf.cpp`).

The gate of Phase 2a is a **bitwise** (T0) read/write round trip. That needs a writer
whose bytes equal those of GROMACS, including which atoms are swapped and how the
adaptive size index moves. `molly` is a reader; it cannot provide the writer, and a
reader from one code base with a writer from another would have two definitions of the
format to keep in step.

## Decision
- `gmx-io::xdr` implements the XDR items GROMACS uses on in-memory byte buffers, written
  from RFC 4506 (it is not a translation of the Sun RPC sources GROMACS bundles) and
  compared byte for byte with them through the oracle.
- `gmx-io::xdr3d` is a port of `xdr3dfcoord`, both directions, LGPL-2.1-or-later with the
  upstream header, recorded in `PORTING.toml`.
- **No new dependency.** `molly` leaves the dependency list of SPECS §5.2; it stays a
  reference project to read (`vendors/README.md`), not a dependency.
- The decoder may use a different algorithm from upstream where the result is provably
  the same (a word-wise bit reader and one machine division for packed triples of at
  most 56 bits, the upstream byte-wise long division otherwise). A unit test compares
  the two paths on 200,000 random inputs; the oracle compares the whole decoder.

## Consequences
`gmx-io` depends only on `gmx-core`. All behaviour on corrupted files is ours to define:
upstream reads and writes out of bounds there (findings F-13, F-14), the port returns
errors. Measured on the reference host, decoding is 3 to 4 times faster than the oracle's
`xdr3dfcoord` and encoding about 1.5 to 2 times (`cargo xtask bench F0`; the C++ side
includes stdio on a temporary file, see `docs/parity.md`).
