// SPDX-License-Identifier: LGPL-2.1-or-later
//! Interaction constants and tables of GROMACS in the types of the port, for the tests of
//! the kernels.
#![allow(clippy::unwrap_used, dead_code)]

use gmx_nbnxm::constants::{
    CoulombConstants, CoulombType, InteractionConstants, Modifier, ShiftConstants, SwitchConstants,
    VdwConstants, VdwType,
};
use gmx_nbnxm::tables::EwaldCorrectionTable;
use gmx_oracle::nonbonded::Table;

pub(crate) fn constants(types: [i32; 4], v: &[f32; 18]) -> InteractionConstants {
    let shift = |k: usize| ShiftConstants { c2: v[k], c3: v[k + 1], cpot: v[k + 2] };
    InteractionConstants {
        vdw: VdwConstants {
            type_: VdwType::from_i32(types[2]).unwrap(),
            modifier: Modifier::from_i32(types[3]).unwrap(),
            cutoff: v[0],
            // Set by the caller.
            switch_distance: 0.0,
            dispersion_shift: shift(1),
            repulsion_shift: shift(4),
            switch: SwitchConstants { c3: v[7], c4: v[8], c5: v[9] },
            ewald_coeff: v[10],
            ewald_shift: v[11],
        },
        coulomb: CoulombConstants {
            type_: CoulombType::from_i32(types[0]).unwrap(),
            modifier: Modifier::from_i32(types[1]).unwrap(),
            cutoff: v[12],
            epsfac: v[13],
            rf_coefficient: v[14],
            rf_shift: v[15],
            ewald_coeff: v[16],
            ewald_shift: v[17],
        },
    }
}

pub(crate) fn table(t: &Table) -> Option<EwaldCorrectionTable> {
    (!t.f.is_empty()).then(|| EwaldCorrectionTable {
        scale: t.scale,
        f: t.f.clone(),
        v: t.v.clone(),
        fdv0: t.fdv0.clone(),
    })
}
