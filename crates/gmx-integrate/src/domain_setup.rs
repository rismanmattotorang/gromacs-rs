// SPDX-License-Identifier: LGPL-2.1-or-later
//! What a run finds out about its system before it cuts the box into cells for the ranks:
//! whether update groups are used, and with them the reach of interactions between cells
//! and the smallest cell (the part of `Mdrunner::mdrunner` and of
//! `DomainDecompositionBuilder` before the grid is chosen).

use gmx_constraints::update_groups::{
    Usage, groupings, has_constraints_or_vsites, max_radius, usable,
};
use gmx_constraints::{RangeSettings, VirtualSites, constraint_range};
use gmx_core::pbc::max_cutoff2;
use gmx_core::{GmxResult, Matrix3, RVec};
use gmx_domdec::bonded_distance::bonded_distances;
use gmx_domdec::system::{Options, SystemInfo, UpdateGroups};
use gmx_io::tpr::InputRec;
use gmx_topology::Mtop;

use crate::energy::integrator;
use crate::list_tuning::pbc_type;
use crate::verlet_buffer::min_cell_size_for_atom_displacement;

/// The chance that an atom moves beyond the next cell between two decompositions, for the
/// whole system (`c_chanceThatAtomMovesBeyondDomain`).
const CHANCE_BEYOND_DOMAIN: f32 = 1e-12;

/// The highest reference temperature: 0 without dynamics, negative if the energy is
/// constant (`maxReferenceTemperature`).
fn max_reference_temperature(ir: &InputRec) -> f32 {
    if !integrator::is_dynamics(ir.e_i) && !matches!(ir.e_i, integrator::TPI | integrator::TPIC) {
        return 0.0;
    }
    if integrator::is_md(ir.e_i) && ir.etc == 0 {
        return -1.0;
    }
    let coupled = ir.opts.ref_t.iter().zip(&ir.opts.tau_t).filter(|(_, tau)| **tau >= 0.0);
    coupled.fold(0.0, |max, (&t, _)| if max < t { t } else { max })
}

/// The system as a domain decomposition sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct DomainSystem {
    /// The reach of interactions and the smallest cell.
    pub info: SystemInfo,
    /// The numbers of atoms of the update groups of each molecule type, if groups are used.
    pub update_groups: Option<Vec<Vec<usize>>>,
    /// What the log says, line by line.
    pub log: Vec<String>,
}

/// Looks at the system of a run that is to be decomposed: `x` are the positions at the
/// start in the box `b`, `rerun` says that the run computes a trajectory again.
///
/// # Errors
/// [`gmx_core::GmxError::InvalidInput`] for a topology that does not fit its parameters or
/// positions, and what making molecules whole returns for a molecule that does not fit the
/// box.
pub fn domain_system(
    mtop: &Mtop,
    ir: &InputRec,
    x: &[RVec],
    b: &Matrix3,
    options: &Options,
    rerun: bool,
) -> GmxResult<DomainSystem> {
    let mut log = Vec::new();
    // Update groups are decided early: they change the distances between cells.
    let mut used = None;
    match groupings(mtop) {
        Err(reason) => {
            log.push(format!("Update groups can not be used for this system because {reason}"));
        }
        Ok(sizes) => {
            let radius = max_radius(mtop, &sizes, max_reference_temperature(ir));
            let usage = Usage {
                rerun,
                domain_decomposition: true,
                constraints_or_vsites: has_constraints_or_vsites(mtop),
                forbidden: false,
                cutoff_margin: max_cutoff2(pbc_type(ir)?, b).sqrt() - ir.rlist,
            };
            match usable(radius, &usage) {
                Ok(()) => used = Some((sizes, radius)),
                Err(text) => log.extend(text.lines().map(str::to_owned)),
            }
        }
    }
    let no_groups = Vec::new();
    let sizes = used.as_ref().map_or(&no_groups, |(sizes, _)| sizes);
    let displacement =
        min_cell_size_for_atom_displacement(mtop, ir, sizes, CHANCE_BEYOND_DOMAIN, false)?;
    let mut bonded = || {
        let mut sites = |kind: usize, x: &mut [RVec]| {
            let molt = &mtop.moltype[kind];
            VirtualSites::new(&molt.ilist, &mtop.ffparams.iparams, x.len())?
                .construct_positions(x, None)
        };
        bonded_distances(mtop, ir, x, b, true, &mut sites)
    };
    let mut constraints = || {
        let settings = RangeSettings {
            order: ir.n_proj_order,
            dynamics: integrator::is_dynamics(ir.e_i),
            perturbed: ir.efep != 0,
            init_lambda: ir.fepvals.init_lambda_without_states,
            delta_lambda: ir.fepvals.delta_lambda,
            init_step: ir.init_step,
            nsteps: ir.nsteps,
        };
        let range = constraint_range(mtop, &settings)?;
        let text = format!(
            "Maximum distance for {} constraints, at 120 deg. angles, all-trans: {range:.3} nm",
            ir.n_proj_order.wrapping_add(1)
        );
        Ok((range, text))
    };
    let groups = used.as_ref().map(|(sizes, radius)| UpdateGroups { sizes, max_radius: *radius });
    let (info, lines) =
        SystemInfo::new(mtop, ir, groups, displacement, options, &mut bonded, &mut constraints)?;
    log.extend(lines);
    Ok(DomainSystem { info, update_groups: used.map(|(sizes, _)| sizes), log })
}
