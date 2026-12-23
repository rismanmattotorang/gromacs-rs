// SPDX-License-Identifier: LGPL-2.1-or-later
//! Short-range forces of a step on a graphics card.
//!
//! The processor searches for pairs, and does everything else while the card computes. The
//! card gets positions at the start of a step and gives forces at its end.
//!
//! With dynamic pruning, the whole list is pruned at once after some steps. Upstream prunes a
//! part of it every second step, so that this fits between the kernels of two steps.

use gmx_accel::Device;
use gmx_core::pbc::{PbcType, calc_shifts};
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_nbnxm::constants::InteractionConstants;
use gmx_nbnxm::gpu::{GpuKernel, Running};
use gmx_nbnxm::kernel_ref::{KernelOutput, LjParameters};
use gmx_nbnxm::super_grid::SuperClusterGrid;
use gmx_nbnxm::super_list::{SuperClusterPairList, super_cluster_pair_list};
use gmx_parallel::Team;
use gmx_pme::Pme;
use gmx_pme::gpu::{GpuPme, Running as RunningPme};
use gmx_topology::ListOfLists;

use crate::list_tuning::Pruning;

/// The number of parts in which the search is done. The list depends on it, so it does not
/// follow the number of threads.
const PARTS: usize = 8;
/// Entries of a list for small systems, so that a card can divide the work
/// (`gpu_min_ci_balanced`, for a card of 24 compute units).
const MIN_ENTRIES: usize = 1056;

/// The short-range forces on a card.
#[derive(Debug)]
pub(super) struct GpuPath {
    kernel: GpuKernel,
    pub(super) pruning: Option<Pruning>,
    /// The type of places without an atom.
    filler: u32,
    list: SuperClusterPairList,
    /// None before the first search. The number says how many steps the list has been used for.
    grid: Option<(SuperClusterGrid, i32)>,
    /// PME for the charges, if it runs on the card too.
    pub(super) pme: Option<GpuPme>,
}

/// The parameters with one more type, which has no interactions.
fn with_filler(lj: &LjParameters) -> GmxResult<LjParameters> {
    let n = lj.num_types();
    let mut matrix = Vec::with_capacity(2 * (n + 1) * (n + 1));
    for row in lj.matrix().chunks_exact(2 * n.max(1)) {
        matrix.extend_from_slice(row);
        matrix.extend([0.0; 2]);
    }
    matrix.resize(2 * (n + 1) * (n + 1), 0.0);
    LjParameters::new(matrix, lj.pme_rule())
}

impl GpuPath {
    pub(super) fn new(
        device: &Device,
        constants: &InteractionConstants,
        lj: &LjParameters,
    ) -> GmxResult<Self> {
        Ok(Self {
            kernel: GpuKernel::new(device, constants, &with_filler(lj)?)?,
            pruning: None,
            filler: lj.num_types() as u32,
            list: SuperClusterPairList::default(),
            grid: None,
            pme: None,
        })
    }

    pub(super) fn use_pme(&mut self, device: &Device, pme: &Pme) -> GmxResult<()> {
        self.pme = Some(GpuPme::new(device, pme)?);
        Ok(())
    }

    /// Makes a search necessary.
    pub(super) fn forget(&mut self) {
        self.grid = None;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn search(
        &mut self,
        x: &[RVec],
        (pbc_type, b, radius): (PbcType, &Matrix3, f32),
        (charge, atom_type): (&[f32], &[u32]),
        exclusions: &ListOfLists,
        team: &Team,
    ) -> GmxResult<()> {
        self.grid = None;
        let grid = SuperClusterGrid::new(x, charge, b)?;
        let size = (PARTS, MIN_ENTRIES);
        let list = &mut self.list;
        super_cluster_pair_list(&grid, pbc_type, b, radius, exclusions, size, team, list)?;
        self.kernel.set_list(list, &grid, &grid.sorted(atom_type, self.filler))?;
        self.grid = Some((grid, 0));
        Ok(())
    }

    /// Lets the card begin.
    pub(super) fn start(
        &mut self,
        x: &[RVec],
        b: &Matrix3,
        sums: bool,
        charges: &Charges<'_>,
    ) -> GmxResult<(OnCard<'_>, Option<RunningPme<'_>>)> {
        let (grid, age) = self.grid.as_mut().ok_or_else(|| {
            GmxError::InconsistentInput("the first step needs a pair search".to_owned())
        })?;
        grid.set_positions(x)?;
        let shifts = calc_shifts(b);
        if let Some(pruning) = self.pruning {
            if *age % pruning.interval == 0 {
                let radius = pruning.radius.min(self.list.radius());
                self.kernel.prune(grid.xq(), &shifts, radius)?;
            }
            *age += 1;
        }
        let running = self.kernel.start(grid.xq(), &shifts, sums)?;
        let Charges { q, b, beta, epsilon_r } = *charges;
        let pme = self.pme.as_mut().map(|pme| pme.start(x, q, &b, beta, epsilon_r, sums));
        Ok((OnCard { running, grid }, pme.transpose()?))
    }
}

/// What PME needs next to the positions.
pub(super) struct Charges<'a> {
    pub(super) q: &'a [f32],
    /// The box, longer than that of the atoms between walls.
    pub(super) b: Matrix3,
    pub(super) beta: f32,
    pub(super) epsilon_r: f32,
}

/// Forces that are on their way.
#[derive(Debug)]
pub(super) struct OnCard<'a> {
    running: Running<'a>,
    grid: &'a SuperClusterGrid,
}

impl OnCard<'_> {
    /// Waits for them and adds them to `out`, in the order of the atoms.
    pub(super) fn finish(self, out: &mut KernelOutput) -> GmxResult<()> {
        let mut sorted = KernelOutput::new(self.grid.xq().len(), 1);
        self.running.finish(&mut sorted)?;
        for (f, &place) in out.f.iter_mut().zip(self.grid.places()) {
            let from = &sorted.f[place as usize];
            (0..3).for_each(|d| f[d] += from[d]);
        }
        super::add(&mut out.fshift, &sorted.fshift);
        out.coulomb[0] += sorted.coulomb[0];
        out.vdw[0] += sorted.vdw[0];
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn the_filler_has_no_interactions() {
        let lj = LjParameters::new((1..=8).map(|v| v as f32).collect(), None).unwrap();
        let want = [1., 2., 3., 4., 0., 0., 5., 6., 7., 8., 0., 0., 0., 0., 0., 0., 0., 0.];
        assert_eq!(with_filler(&lj).unwrap().matrix(), want);
    }
}
