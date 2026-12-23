// SPDX-License-Identifier: LGPL-2.1-or-later
//! Short-range forces of a step on a graphics card.
//!
//! The processor searches for pairs, and does everything else while the card computes. The
//! card gets positions at the start of a step and gives forces at its end.
//!
//! When the card does the update as well, positions can come from there and forces stay
//! ([`CardForces`]).
//!
//! With dynamic pruning, the whole list is pruned at once after some steps. Upstream prunes a
//! part of it every second step, so that this fits between the kernels of two steps.

use gmx_accel::{Buffer, Device, Stream};
use gmx_bonded::gpu::{GpuListed, ListedSums};
use gmx_bonded::listed::ListedOutput;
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
use gmx_topology::{FfParams, InteractionFunction, LocalTopology};

use crate::card::ForcesThere;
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
    /// Listed interactions, if some of them run on the card too.
    listed: Option<(GpuListed, Vec<InteractionFunction>)>,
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
            listed: None,
        })
    }

    pub(super) fn use_pme(&mut self, device: &Device, pme: &Pme) -> GmxResult<()> {
        self.pme = Some(GpuPme::new(device, pme)?);
        Ok(())
    }

    pub(super) fn use_listed(
        &mut self,
        device: &Device,
        ffparams: &FfParams,
        epsfac: f32,
        functions: Vec<InteractionFunction>,
    ) -> GmxResult<()> {
        self.listed = Some((GpuListed::new(device, ffparams, epsfac)?, functions));
        self.forget();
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
        top: &LocalTopology,
        team: &Team,
    ) -> GmxResult<()> {
        self.grid = None;
        let grid = SuperClusterGrid::new(x, charge, b)?;
        let size = (PARTS, MIN_ENTRIES);
        let list = &mut self.list;
        super_cluster_pair_list(&grid, pbc_type, b, radius, &top.excls, size, team, list)?;
        self.kernel.set_list(list, &grid, &grid.sorted(atom_type, self.filler))?;
        if let Some((listed, functions)) = &mut self.listed {
            listed.set_lists(top, functions, grid.places(), grid.xq().len())?;
        }
        self.grid = Some((grid, 0));
        Ok(())
    }

    /// Lets the card begin. The positions are `x`, or those that `card` brings; forces that
    /// stay on the card are not among what is returned.
    pub(super) fn start(
        &mut self,
        x: &[RVec],
        card: CardForces<'_>,
        (pbc_type, b): (PbcType, &Matrix3),
        sums: bool,
        charges: &Charges<'_>,
    ) -> GmxResult<(Option<OnCard<'_>>, Option<RunningPme<'_>>)> {
        let (grid, age) = self.grid.as_mut().ok_or_else(|| {
            GmxError::InconsistentInput("the first step needs a pair search".to_owned())
        })?;
        let shifts = calc_shifts(b);
        // The first step with a list brings the charges.
        let there = card.x.filter(|_| *age > 0);
        match there {
            Some(x) => self.kernel.take_positions(x, &shifts)?,
            None => {
                grid.set_positions(x)?;
                self.kernel.send_positions(grid.xq(), &shifts)?;
            }
        }
        if let Some(pruning) = self.pruning
            && *age % pruning.interval == 0
        {
            self.kernel.prune_there(pruning.radius.min(self.list.radius()))?;
        }
        *age += 1;
        let mut listed_sums = None;
        let listed = &mut self.listed;
        let on_way = &mut listed_sums;
        let bonded = |stream: &mut Stream<'_>, xq: &Buffer<[f32; 4]>, f: &Buffer<RVec>| {
            if let Some((listed, _)) = listed {
                listed.run(stream, (pbc_type, b), xq, f, sums)?;
                *on_way = if sums { Some(listed.read_sums(stream)?) } else { None };
            }
            Ok(())
        };
        let running = if card.stay {
            self.kernel.launch_with(bonded)?;
            None
        } else {
            let running = self.kernel.start_with(sums, bonded)?;
            Some(OnCard { running, grid, listed: listed_sums })
        };
        let Charges { q, b, beta, epsilon_r } = *charges;
        let Some(pme) = &mut self.pme else { return Ok((running, None)) };
        let pme = match (there, card.stay) {
            (Some(x), false) => Some(pme.start_at(x, &b, beta, epsilon_r, sums)?),
            (Some(x), true) => {
                pme.launch(x, &b, beta, epsilon_r)?;
                None
            }
            // What is not read stays.
            (None, stay) => {
                let running = pme.start(x, q, &b, beta, epsilon_r, sums)?;
                (!stay).then_some(running)
            }
        };
        Ok((running, pme))
    }

    /// The forces of the last step.
    pub(super) fn forces(&self) -> GmxResult<ForcesThere<'_>> {
        let (pairs, places) = self.kernel.forces()?;
        Ok(ForcesThere { pairs, places, mesh: self.pme.as_ref().and_then(GpuPme::forces) })
    }
}

/// What a step has and leaves on the card.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CardForces<'a> {
    /// The positions, in the order of the atoms. Not in a step with a pair search.
    pub(crate) x: Option<&'a Buffer<RVec>>,
    /// Forces computed there are not read. Such a step has no energies and no virial.
    pub(crate) stay: bool,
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
    listed: Option<ListedSums>,
}

impl OnCard<'_> {
    /// Waits for them and adds them to `out`, in the order of the atoms. The energies of listed
    /// interactions and their forces on images go to `listed`.
    pub(super) fn finish(self, out: &mut KernelOutput, listed: &mut ListedOutput) -> GmxResult<()> {
        if let Some(sums) = self.listed {
            sums.wait(self.running.event(), listed)?;
        }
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
