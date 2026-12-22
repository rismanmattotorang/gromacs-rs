# Tolerance calibration

Closes unit 3-14 and SPECS §18 item 2. How far may gromacs-rs be from GROMACS? Not further
than GROMACS is from itself: the same source, built for other hardware or run with another
kernel, gives other digits. This report measures that, and where gromacs-rs stands.

`cargo xtask calibrate` makes the tables below in about 11 minutes, after
`cargo xtask oracle build none` and `cargo xtask oracle build double`. All programs run one
thread on the same `.tpr`, on Linux x86-64 with glibc.

| Name | Program |
|---|---|
| plain | the oracle (mixed precision, AVX2) with its plain C kernels |
| simd | the same with its SIMD kernels |
| none | a build without any SIMD code (`GMX_SIMD=None`) |
| double | a double-precision build, as the measure of the exact result |
| port | `gmx` of this repository |

The forces of the first step and the energies are written in every step, the pair list is
renewed in every step but for the drift, and positions are written uncompressed.

## Results

The same program gave the same positions, forces and energies, bit for bit, in 14 of 14 runs that were repeated.

### Forces of the first step (T1)

Root mean square difference, relative to the forces.

| Run | System | C++, largest difference | ours, nearest C++ | ours, farthest C++ | C++ to double | ours to double |
|---|---|---|---|---|---|---|
| `md-nve` | water, PME | 1.4e-6 | 4.5e-7 | 1.5e-6 | 2.5e-6 | 2.2e-6 |
| `md-nosehoover` | water, PME, Nosé–Hoover, Parrinello–Rahman | 1.4e-6 | 4.5e-7 | 1.5e-6 | 2.5e-6 | 2.2e-6 |
| `sd-flexible` | flexible water, SD | 7.7e-7 | 5.7e-7 | 8.6e-7 | 4.5e-6 | 4.6e-6 |
| `vv-nve` | water, PME, velocity Verlet | 1.4e-6 | 4.5e-7 | 1.5e-6 | 2.5e-6 | 2.2e-6 |
| `vv-mttk` | flexible water, MTTK | 7.7e-7 | 5.7e-7 | 8.6e-7 | 4.5e-6 | 4.6e-6 |
| `avek-nosehoover` | water, average kinetic energies | 8.9e-7 | 5.3e-7 | 9.4e-7 | 1.4e-6 | 1.4e-6 |
| `md-shake` | peptide in water, SHAKE | 1.0e-6 | 7.0e-7 | 1.1e-6 | 3.3e-6 | 3.4e-6 |
| `md-solute` | peptide in water, virtual sites, position restraints | 1.6e-6 | 6.3e-7 | 1.7e-6 | 3.9e-6 | 3.7e-6 |
| `md-nmr` | protein fragment, distance and orientation restraints | 1.7e-6 | 7.7e-8 | 1.7e-6 | 3.5e-5 | 3.5e-5 |
| `spc216-ljpme` | water, LJ-PME | 1.5e-6 | 5.6e-7 | 1.6e-6 | 2.0e-6 | 1.6e-6 |
| `spc216-ewald` | water, plain Ewald sum | 1.5e-6 | 5.6e-7 | 1.6e-6 | 1.5e-6 | 8.3e-7 |
| `methanol-pme` | methanol, PME | 7.2e-7 | 1.4e-7 | 6.9e-7 | 1.2e-5 | 1.2e-5 |
| `alanine-field` | peptide in water, electric field | 1.3e-6 | 5.7e-7 | 1.4e-6 | 2.5e-6 | 2.3e-6 |
| `villin-pme` | protein in vacuum at an energy minimum, PME | 1.3e-3 | 2.3e-3 | 2.6e-3 | 4.2e-1 | 4.2e-1 |

### Energies and virial of the first step (T2)

Largest difference of any term, relative to the largest term.

| Run | Terms | C++, largest difference | ours, nearest C++ | ours, farthest C++ | C++ to double | ours to double |
|---|---|---|---|---|---|---|
| `md-nve` | energies | 9.6e-6 | 2.0e-6 | 6.7e-6 | 1.4e-5 | 7.0e-6 |
| `md-nve` | virial | 3.1e-6 | 7.1e-7 | 3.8e-6 | 3.7e-6 | 2.2e-6 |
| `md-nosehoover` | energies | 9.6e-6 | 2.1e-6 | 6.7e-6 | 2.9e-5 | 2.9e-5 |
| `md-nosehoover` | virial | 3.1e-6 | 7.1e-7 | 3.8e-6 | 1.8e-5 | 1.7e-5 |
| `sd-flexible` | energies | 7.4e-7 | 4.2e-7 | 1.2e-6 | 3.3e-6 | 3.7e-6 |
| `sd-flexible` | virial | 5.7e-7 | 2.1e-7 | 6.2e-7 | 7.6e-7 | 6.8e-7 |
| `vv-nve` | energies | 9.6e-6 | 2.0e-6 | 6.7e-6 | 1.4e-5 | 6.9e-6 |
| `vv-nve` | virial | 4.3e-6 | 1.1e-6 | 4.1e-6 | 7.1e-6 | 6.3e-6 |
| `vv-mttk` | energies | 7.4e-7 | 4.2e-7 | 1.2e-6 | 3.3e-5 | 3.3e-5 |
| `vv-mttk` | virial | 5.7e-7 | 2.1e-7 | 6.2e-7 | 7.6e-7 | 6.8e-7 |
| `avek-nosehoover` | energies | 1.4e-6 | 2.1e-7 | 1.6e-6 | 3.9e-6 | 4.1e-6 |
| `avek-nosehoover` | virial | 3.0e-6 | 7.5e-7 | 2.9e-6 | 6.5e-6 | 6.3e-6 |
| `md-shake` | energies | 1.4e-6 | 1.3e-7 | 1.2e-6 | 4.0e-6 | 2.8e-6 |
| `md-shake` | virial | 1.6e-6 | 5.4e-7 | 2.0e-6 | 6.8e-6 | 7.2e-6 |
| `md-solute` | energies | 5.1e-5 | 1.7e-6 | 5.3e-5 | 5.7e-5 | 3.6e-6 |
| `md-solute` | virial | 4.8e-6 | 8.8e-7 | 4.4e-6 | 5.9e-6 | 5.2e-6 |
| `md-nmr` | energies | 1.5e-7 | 1.1e-6 | 1.2e-6 | 5.5e-7 | 1.0e-6 |
| `md-nmr` | virial | 2.8e-6 | 3.7e-7 | 2.5e-6 | 5.7e-6 | 4.2e-6 |
| `spc216-ljpme` | energies | 3.6e-6 | 2.0e-6 | 2.4e-6 | 5.6e-6 | 4.5e-6 |
| `spc216-ljpme` | virial | 1.8e-5 | 2.2e-6 | 1.8e-5 | 1.7e-5 | 1.8e-5 |
| `spc216-ewald` | energies | 3.6e-6 | 1.4e-6 | 2.0e-6 | 5.6e-6 | 3.7e-6 |
| `spc216-ewald` | virial | 1.3e-5 | 1.6e-6 | 1.3e-5 | 1.3e-5 | 6.1e-6 |
| `methanol-pme` | energies | 3.8e-6 | 4.2e-7 | 4.2e-6 | 3.3e-6 | 1.1e-6 |
| `methanol-pme` | virial | 1.1e-4 | 3.5e-7 | 1.1e-4 | 2.8e-4 | 1.7e-4 |
| `alanine-field` | energies | 7.6e-6 | 6.4e-8 | 7.6e-6 | 4.8e-6 | 4.8e-6 |
| `alanine-field` | virial | 1.6e-5 | 1.5e-6 | 1.6e-5 | 1.8e-5 | 1.7e-5 |
| `villin-pme` | energies | 1.7e-6 | 4.2e-5 | 4.3e-5 | 4.4e-5 | 4.6e-7 |
| `villin-pme` | virial | 1.1e-6 | 2.6e-6 | 3.3e-6 | 3.7e-6 | 5.9e-6 |

### Positions (T3)

Root mean square difference in nm after some steps: largest between builds of the C++ GROMACS / ours from the nearest of them.

| Run | 1 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|
| `md-nve` | 4e-8 / 6e-9 | 2e-7 / 1e-7 | 3e-7 / 2e-7 | 9e-7 / 7e-7 | 4e-6 / 4e-6 | 8e-5 / 5e-5 |
| `md-nosehoover` | 4e-8 / 6e-9 | 2e-7 / 1e-7 | 3e-7 / 2e-7 | 8e-7 / 5e-7 | 3e-6 / 2e-6 | 3e-5 / 2e-5 |
| `sd-flexible` | 1e-9 / 1e-9 | 2e-8 / 1e-8 | 4e-8 / 3e-8 | 1e-7 / 1e-7 | 4e-7 / 3e-7 | 8e-7 / 6e-7 |
| `vv-nve` | 4e-8 / 9e-9 | 1e-7 / 8e-8 | 3e-7 / 2e-7 | 8e-7 / 5e-7 | 4e-6 / 2e-6 | 4e-5 / 2e-5 |
| `vv-mttk` | 2e-9 / 0e0 | 2e-8 / 1e-8 | 4e-8 / 3e-8 | 1e-7 / 1e-7 | 9e-7 / 4e-7 | 2e-6 / 9e-7 |
| `avek-nosehoover` | 5e-8 / 1e-8 | 1e-7 / 9e-8 | 2e-7 / 2e-7 | 6e-7 / 5e-7 | 3e-6 / 2e-6 | 1e-4 / 3e-5 |
| `md-shake` | 6e-8 / 2e-8 | 2e-7 / 1e-7 | 5e-7 / 3e-7 | 1e-6 / 7e-7 | 4e-6 / 5e-6 | 4e-5 / 7e-5 |
| `md-solute` | 7e-8 / 1e-8 | 2e-7 / 1e-7 | 4e-7 / 3e-7 | 9e-7 / 6e-7 | 3e-6 / 2e-6 | 1e-4 / 4e-5 |
| `md-nmr` | 5e-8 / 0e0 | 4e-7 / 4e-8 | 6e-7 / 2e-7 | 1e-6 / 9e-7 | 2e-6 / 2e-6 | 6e-6 / 5e-6 |
| `spc216-ljpme` | 3e-8 / 4e-9 | 2e-7 / 7e-8 | 3e-7 / 2e-7 | 6e-7 / 5e-7 | 1e-6 / 2e-6 | 9e-6 / 9e-6 |
| `spc216-ewald` | 3e-8 / 5e-9 | 2e-7 / 7e-8 | 3e-7 / 2e-7 | 7e-7 / 5e-7 | 2e-6 / 1e-6 | 9e-6 / 5e-6 |
| `methanol-pme` | 0e0 / 0e0 | 3e-7 / 0e0 | 4e-7 / 0e0 | 1e-6 / 0e0 | 2e-6 / 9e-7 | 4e-6 / 1e-6 |
| `alanine-field` | 5e-8 / 4e-9 | 2e-7 / 8e-8 | 3e-7 / 2e-7 | 7e-7 / 5e-7 | 2e-6 / 1e-6 | 1e-5 / 5e-6 |
| `villin-pme` | 6e-11 / 1e-10 | 9e-8 / 8e-8 | 2e-7 / 2e-7 | 1e-6 / 1e-6 | 4e-6 / 4e-6 | 7e-6 / 7e-6 |

### Drift of the total energy at constant energy (T5)

200 ps with the pair list of the input, in 1e-6 kJ/mol/ps per atom: mean and standard error of 5 parts.

| Run | plain | simd | none | double | port |
|---|---|---|---|---|---|
| `md-nve` | 11.5 ± 1.9 | -7.6 ± 2.5 | 10.6 ± 3.8 | -0.8 ± 2.3 | 4.1 ± 1.9 |
| `vv-nve` | 12.1 ± 0.7 | 1.1 ± 1.6 | 11.2 ± 1.5 | -0.1 ± 1.6 | 12.9 ± 2.5 |

## What follows

- **Forces (T1).** Three builds of GROMACS differ by up to 1.7e-6. gromacs-rs is within
  1.7e-6 of all of them and within 7e-7 of the nearest, and it is as far from double
  precision as they are. The bound of 1e-5 was loose; it is now **5e-6**. The one exception
  is a protein in vacuum at an energy minimum (`villin-pme`): its net forces are what is left
  after large ones cancel, the C++ builds differ by 1.3e-3 there and every one of them is 0.42
  off double precision. A relative error means nothing for it, and its test compares with the
  non-bonded forces instead (F-41).
- **Energies and virial (T2).** GROMACS differs from itself by up to 1.1e-4 of the largest
  term: `md-solute` (5e-5) because the SIMD kernels have an analytical Ewald correction
  where the plain ones have a table (F-41c), `methanol-pme` (1.1e-4) in its virial. The old
  bound of 1e-6 for whole systems was tighter than that, which SPECS §13.2 forbids.
  gromacs-rs is within 2.2e-6 of the nearest build. The exception is `villin-pme` with 4.2e-5:
  GROMACS adds its mesh energy in single precision and is 4.4e-5 off double precision there,
  gromacs-rs 4.6e-7 (F-48). The bound is **1e-5** of the largest term against the plain C
  kernels, with F-48 as the named exception; 1e-6 stays for single functions.
- **Positions (T3) and Λ (rule R12).** The builds of GROMACS drift apart by a factor of e in
  about 33 steps in liquid water, so Λ is about 0.03 per step. gromacs-rs stays within the same envelope: at most 3e-7 nm at 20 steps
  where they have 6e-7, and 7e-5 at 200 steps where they have 1e-4. The bound is
  **1e-6 nm RMS up to 20 steps** (5e-6 with SHAKE, whose tolerance is larger than rounding) and
  **1e-5 nm at 100 steps**. Beyond some 200 steps a comparison of positions says nothing, and
  statistics (T4) take over.
- **Drift (T5).** Over 200 ps gromacs-rs gains 4.1 ± 1.9 with leap-frog, where GROMACS with
  its plain kernels gains 11.5 ± 1.9, and 12.9 ± 2.5 with velocity Verlet, where GROMACS
  gains 12.1 ± 0.7 (1e-6 kJ/mol/ps per atom). In double precision there is no drift within
  the error, so what is left is rounding, not the integrator. The errors are 10 to 50 % of
  the values: "10 % above the C++ drift" cannot be decided with runs of affordable length.
  The bound is therefore the drift of the plain C kernels plus **twice the combined standard
  error** of the two runs. gromacs-rs passes for both integrators.

What this does not cover: other processors and C libraries, several threads or ranks, GPUs,
and free-energy runs. The statistics of T4 have their own method (SPECS §13.3).
