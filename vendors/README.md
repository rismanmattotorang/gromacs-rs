# vendors/ — reference sources for gromacs-rs

Shallow clones taken on 2026-12-20. The directories are not committed: `vendors.toml`
records each URL and full commit, and `cargo xtask vendors fetch [--all | NAME…]`
recreates them (default: `gromacs` only; `smiley` is private and never fetched by `--all`). Nothing here is built into gromacs-rs
automatically; each entry has an explicit role. **Adopt** = becomes a Cargo/npm
dependency. **Reference** = read for design or used as a test oracle, not linked.
**Port source** = the code being ported.

| Directory | Upstream | Commit (date) | Licence | Role | Decision |
|---|---|---|---|---|---|
| `gromacs` | gitlab.com/gromacs/gromacs | branch `release-2027` @ `ee69e67` (2026-12-20), version 2027.0; detached checkout, `main` @ `05a553d` also present | LGPL-2.1 | The baseline: port source and permanent validation oracle | Port source |
| `smiley` | gitlab.com/risman.adnan/smiley (private) | `60cb890` (2026-12-18) | Apache-2.0 | Smiley Core: CPU inference engine for GGUF language models, OpenAI-compatible API | Adopt (service + optional in-process crate) |
| `minitpr` | github.com/Ladme/minitpr | `bd030c7` (2026-03-19) | MIT OR Apache-2.0 | Pure-Rust TPR reader (topology/structure only, read-only) | Reference for `gmx-io` TPR; not sufficient alone |
| `molly` | github.com/ma3ke/molly | `da06147` (2026-09-16) | MIT | Pure-Rust XTC reader/writer | Adopt behind the `gmx-io` trait, after differential test against GROMACS |
| `tng-rs` | github.com/chem-william/tng-rs | `3867948` (2026-12-17) | BSD-3-Clause | Rust port of the TNG library | Reference; very new |
| `groan_rs` | github.com/Ladme/groan_rs | `41715c4` (2026-04-18) | MIT | GROMACS analysis library (selections, GRO/XTC/TRR/TPR via minitpr) | Reference for `gmx-analysis` API |
| `molar` | github.com/yesint/molar | `6b95e2b` (2026-12-13) | Artistic-2.0 | MD analysis with VMD-like selections | Reference only (licence differs) |
| `chemfiles.rs` | github.com/chemfiles/chemfiles.rs | `1185474` (2024-02-15) | BSD-3-Clause | Bindings to the C++ chemfiles multi-format library | Test oracle for file formats (dev-dependency) |
| `dynamics` | github.com/David-OConnor/dynamics | `254e508` (2026-12-19) | MIT | Only active Rust biomolecular MD engine (single author; SPME, CUDA) | Reference; not a base for the port |
| `cubecl` | github.com/tracel-ai/cubecl | `dc5195f` (2026-12-19), 0.12.0-pre.3 | MIT OR Apache-2.0 | Single-source GPU kernels: CUDA, HIP, Metal, Vulkan/SPIR-V, WGSL, CPU | Adopt as primary kernel backend |
| `cuda-rust` | github.com/NVIDIA/cuda-rust | `42786cc` (2026-12-19) | Apache-2.0 | cuda-oxide (Rust→PTX) and cutile-rs; "early-stage research project" | Reference; re-evaluate at Phase 4 |
| `cudarc` | github.com/coreylowman/cudarc | `ec1cac7` (2026-09-24), 0.19.10 | MIT OR Apache-2.0 | Host-side CUDA driver / cuFFT bindings | Adopt for cuFFT and driver calls |
| `wgpu` | github.com/gfx-rs/wgpu | `cf742e1` (2026-12-19), 31.0.0 | MIT OR Apache-2.0 | Vulkan/Metal/D3D12/WebGPU | Adopt (portable GPU backend via CubeCL; native viewer) |
| `pulp` | github.com/sarah-quinones/pulp | `601de0c` (2026-09-08) | MIT | Stable-Rust SIMD with runtime dispatch | Adopt in `gmx-simd` |
| `faer-rs` | github.com/sarah-quinones/faer-rs | `0ecd846` (2026-10-17), 0.24.4 | MIT | Dense/sparse linear algebra | Adopt (replaces `linearalgebra`) |
| `RustFFT` | github.com/ejmahler/RustFFT | `02ef21d` (2026-11-23), 6.4.1 | MIT OR Apache-2.0 | Pure-Rust FFT | Adopt as default CPU FFT; FFTW/MKL stay optional via FFI |
| `rayon` | github.com/rayon-rs/rayon | `599425d` (2026-10-27), 1.12.0 | MIT OR Apache-2.0 | Data-parallel thread pool | Adopt |
| `rsmpi` | github.com/rsmpi/rsmpi | `0c71d34` (2026-07-08), 0.8.2 | MIT OR Apache-2.0 | MPI bindings | Adopt in `gmx-comm` |
| `pymol-open-source` | github.com/schrodinger/pymol-open-source | `5c448d7` (2026-12-20) | Open-Source PyMOL licence (Schrödinger; not an OSI licence, with a trademark clause) | The selection language, the command language, the representation vocabulary and the presets the Studio front end follows | **Reference only — never linked, never copied.** See ADR 0015 and `docs/gui-spec.md` §4 |
| `pymolish` | github.com/adrian-jasinski/pymolish | `b970e67` (2026-11-06) | MIT | A Rust/WebGPU molecular viewer: how a viewer of this kind is laid out in Rust | Reference |
| `pymolish-studio` | github.com/adrian-jasinski/pymolish-studio | `4a830a4` (2026-12-18) | MIT with an Open-Source PyMOL base (fork) | A fork of Open-Source PyMOL with a modern shell: what a PyMOL-like front end needs | Reference |
| `GROMACS-GUI` | github.com/yangdw2024/GROMACS-GUI | `be81e9d` (2026-12-22) | MIT | A GUI over GROMACS: which steps of a workflow a person wants on a screen | Reference |
| `ort` | github.com/pykeio/ort | `bcf76e3` (2026-12-19), 2.0.0-rc.15 | MIT OR Apache-2.0 | ONNX Runtime bindings (execution providers incl. CUDA, CoreML, NPU-class) | Adopt as default MLIP backend |
| `rust-sdk` | github.com/modelcontextprotocol/rust-sdk | `eff3ff9` (2026-12-19), rmcp 3.16.0 | Apache-2.0 | Official Rust MCP SDK | Adopt in `gmx-agent` |
| `tauri` | github.com/tauri-apps/tauri | `edad298` (2026-12-19), 2.13.1 | Apache-2.0 OR MIT | Desktop shell | Adopt in `gmx-studio` |
| `ratatui` | github.com/ratatui/ratatui | `87dd4e3` (2026-12-16) | MIT | Terminal UI | Adopt in `gmx-tui` |
| `nivo` | github.com/plouc/nivo | `0dae2c3` (2026-07-21), 0.99.0 | MIT | React charts | Adopt in `gmx-studio` |
| `molstar` | github.com/molstar/molstar | `1e6fa68` (2026-12-19) | MIT | Web molecular viewer; readers for GRO, TOP, XTC, TRR, DCD, PSF, PRMTOP | Adopt as the web/desktop-webview viewer |
| `molchanica` | github.com/David-OConnor/molchanica | `555f61e` (2026-12-19) | MIT | Rust-native viewer (wgpu + egui), plays XTC/TRR | Reference for the native viewer path |

## Evaluated and not vendored

| Project | Reason |
|---|---|
| lumol | Archived; crate is a 0.0.0 placeholder |
| xdrfile crate | LGPL-3.0, stale since 2021, wraps C; superseded by molly |
| Rust-CUDA (`cust`) | No crates.io release since 2022 |
| NGL, 3Dmol.js | Mol* is the wwPDB/AlphaFold DB viewer and has the broader MD reader set; 3Dmol.js has no XTC parser |
| VMD 2.0 | Alpha, Linux-only, non-OSI licence; remains an external tool users may run |
| `std::simd` | Still nightly-only (`portable_simd`); use pulp on stable |
| hwlocality | Alpha only; hwloc via optional FFI with a pure-Rust fallback |

## Notes

- `smiley` requires SSH access (`git@gitlab.com:risman.adnan/smiley.git`); the HTTPS URL is not public.
- Licence compatibility: gromacs-rs is a derivative of LGPL-2.1 code. All **Adopt** entries are MIT/Apache-2.0/BSD and may be linked. `molar` (Artistic-2.0) is read-only reference.
- To refresh: `git -C vendors/<dir> pull --depth 1`, then update the commit column.
