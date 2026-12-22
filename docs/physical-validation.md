# Physical validation (C8)

GROMACS comes with 27 systems that test the physics of a run rather than its numbers
(`tests/physicalvalidation`): 15 for single precision (`systems.json`) and 26, 14 of them the
same, for double precision (`systems_d.json`), which the port does not have. The fluctuation of
the conserved energy must fall with the square of the time step, kinetic energies must follow
the Maxwell-Boltzmann distribution, and the ratio of the distributions at two temperatures or
pressures must be the one of statistical mechanics. The analysis is the script of GROMACS with
its package `physical_validation`, unchanged. `gmx energy` and `gmx dump` for the analysis are
those of the pinned GROMACS, which read the files of the port; every `.tpr` and every run is
made by the port.

State of 2026-12-22, runs with the reference kernel on one thread, commit `20ab199`:

| System | Test | Verdict |
|---|---|---|
| `int_water_md_none_pme_pme` | convergence of the integrator | passed, deviation 0.067 of 0.25 allowed |
| `int_water_md_none_pme_switch` | convergence of the integrator | passed, 0.086 |
| `int_water_md-vv_none_pme_pme` | convergence of the integrator | passed, 0.018 |
| `int_water_md-vv_none_pme_switch` | convergence of the integrator | passed, 0.018 |
| `ens_argon_md_pme_vr` | ensemble (NVT, v-rescale) | passed, 0.4 of 4 standard deviations; kinetic energy p = 0.85 |
| `ens_argon_md_pme_vr_pr` | ensemble (NPT, Parrinello-Rahman) | passed, at most 1.3; p = 0.41 |
| `ens_argon_md_pme_vr_cr` | ensemble (NPT, C-rescale) | passed, at most 1.8; p = 0.54 |
| `ens_argon_md-vv_pme_vr` | ensemble (NVT, v-rescale) | passed, 0.8; p = 0.22 |
| `ens_argon_md-vv_pme_nh_mttk` | ensemble (NPT, Nosé-Hoover, MTTK) | passed, at most 1.2; p = 0.34 |
| `ens_water_md-vv_none_pme_nh_mttk` | ensemble (NPT, Nosé-Hoover, MTTK) | passed, at most 2.4; p = 0.86 |
| five other systems `ens_water_*` | ensemble | open: 5 of 16 runs of 500,000 to 750,000 steps are done |

The gate C8 asks for the verdicts of GROMACS. All of them are expected to be "passed"; the
runs were not repeated with GROMACS itself.
