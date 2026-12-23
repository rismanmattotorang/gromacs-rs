# ADR 0012 — Portable kernels for graphics cards in WGSL with `wgpu`

Status: accepted (Phase 5) · Date: 2026-12-23 · Rules: CLAUDE.md 8, SPECS §7, D1

| Crate | Version | Licence | Used by | Why |
|---|---|---|---|---|
| `wgpu` | 31.0.1 (`std`, `wgsl`, `vulkan`, `metal`) | MIT OR Apache-2.0 | `gmx-accel` | Vulkan and Metal behind one interface without `unsafe` (named in SPECS §5.2 and §7.2) |
| `bytemuck` | 1 | Zlib OR Apache-2.0 OR MIT | `gmx-accel`, `gmx-nbnxm` | numbers as bytes and back; already used by `wgpu` and `pulp` |
| `pollster` | 0.4 | Apache-2.0 OR MIT | `gmx-accel` | waits for the few calls of `wgpu` that are asynchronous; no runtime |

`wgpu` brings about 80 crates and half a minute of building. `cargo xtask check layers` lets
`gmx-accel` use it and no other crate of the layers 0 to 2.

## Context

SPECS plans kernels in CubeCL for NVIDIA and AMD cards (class K) and the same source over
`wgpu` elsewhere (class P). What CubeCL costs against CUDA has to be measured on such cards
(D1), and there is none for this project so far. Kernels for class P can be written, run and
checked without one: Mesa has an implementation of Vulkan that runs on the processor, and Macs
have Metal.

## Decision
- **Class P first**, with kernels in WGSL by hand. They are small, the checks around them (list,
  plain kernel, formulas in double precision) are the same for every later kernel, and they are
  what CubeCL is measured against when a card is there. D1 stays open for class K.
- **One device type and no trait for now.** SPECS §7.2 sketches a trait; with one implementation
  it would only be guessed. The names are those of the sketch.
- **Forces are added with atomic operations** on numbers in `f32` where the card has them
  (an extension of Vulkan and Metal), and with compare-and-exchange elsewhere. Both are tested.
- **All faults are errors.** A driver that reports one gives `GmxError::Internal`, as upstream;
  nothing ends the program. `wgpu` panics when it waits for a card that was lost; that is caught,
  and the device gives errors from then on.
- Tests run on every device that they find, and pass with a remark where there is none.
  `GMX_ACCEL_REQUIRED=1` makes that a failure, as in the continuous integration.

## Consequences
- Results on a card depend in the last bits on the order in which it adds. They are of class T1
  and not reproducible bit by bit, as upstream. Runs that must be (C6) use the processor.
- The software device says nothing about speed. The gate of Phase 5 still needs cards.
