// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrapper over `shim/gmxo_super.cpp`: the pair search for graphics cards, and the plain
//! kernel that upstream checks theirs with.

use std::ffi::c_int;
use std::ptr::null;

use gmx_core::{GmxResult, Matrix3, RVec};

use crate::nonbonded::check_parameters;
use crate::oracle::{api, serial};

mod sys {
    use std::ffi::c_int;
    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_super_pairs(
            pbc_type: c_int,
            box9: *const f32,
            n: c_int,
            x: *const f32,
            q: *const f32,
            excl_ranges: *const c_int,
            excl_elements: *const c_int,
            radius: f32,
            threads2: *const c_int,
            caps4: *const c_int,
            counts5: *mut c_int,
            atom_of_place: *mut c_int,
            entries4: *mut c_int,
            groups8: *mut u32,
            excl32: *mut u32,
            energy: c_int,
            types4: *const c_int,
            in9: *const f32,
            num_types: c_int,
            nbfp: *const f32,
            type_: *const c_int,
            f: *mut f32,
            fshift: *mut f32,
            energies2: *mut f32,
        ) -> c_int;
    }
}

/// What to search in.
#[derive(Debug, Clone, Copy)]
pub struct SearchIn<'a> {
    /// `PbcType`.
    pub pbc_type: i32,
    /// The box.
    pub b: &'a Matrix3,
    /// Positions in the box.
    pub x: &'a [RVec],
    /// Ranges and elements of the exclusions.
    pub exclusions: (&'a [i32], &'a [i32]),
    /// Radius of the list.
    pub radius: f32,
    /// Number of threads.
    pub threads: usize,
    /// Smallest number of entries that is wanted, or 0.
    pub min_entries: usize,
}

/// What the kernel needs besides.
#[derive(Debug, Clone, Copy)]
pub struct KernelIn<'a> {
    /// As for [`crate::nonbonded::interaction_constants`].
    pub types: [i32; 4],
    /// Likewise.
    pub reals: [f32; 9],
    /// Two values per pair of types.
    pub nbfp: &'a [f32],
    /// Number of types; one for places without an atom is added.
    pub num_types: usize,
    /// Per atom.
    pub charge: &'a [f32],
    /// Per atom.
    pub atom_type: &'a [i32],
    /// Whether to compute energies.
    pub energy: bool,
}

/// The list and what the kernel gives.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Out {
    /// The atom of each place, or -1.
    pub atoms: Vec<i32>,
    /// Bin, shift, start and end.
    pub entries: Vec<[i32; 4]>,
    /// Four clusters, and for each half the pairs and the index of the exclusions.
    pub groups: Vec<[u32; 8]>,
    /// Interaction bits.
    pub exclusions: Vec<[u32; 32]>,
    /// Number of pairs of clusters.
    pub num_pairs: usize,
    /// Forces per place.
    pub f: Vec<RVec>,
    /// Shift forces.
    pub fshift: Vec<RVec>,
    /// Coulomb and Lennard-Jones energy.
    pub energies: [f32; 2],
}

/// Searches pairs, and runs the kernel on them.
///
/// # Errors
/// `Api` for arrays that do not fit together and when upstream throws.
pub fn pairs(s: &SearchIn<'_>, kernel: Option<&KernelIn<'_>>) -> GmxResult<Out> {
    let n = s.x.len();
    let below = |v: i32, max: usize| usize::try_from(v).is_ok_and(|v| v < max);
    let (ranges, elements) = s.exclusions;
    let fits = n > 0
        && ranges.len() == n + 1
        && ranges[0] == 0
        && ranges.windows(2).all(|w| w[0] <= w[1])
        && ranges[n] as usize == elements.len()
        && elements.iter().all(|&e| below(e, n))
        && s.x.iter().flatten().all(|v| v.is_finite())
        && (1..=64).contains(&s.threads);
    if !fits {
        return Err(api("the arrays do not fit together"));
    }
    if let Some(k) = kernel {
        check_parameters(k.types, k.reals)?;
        let types = k.num_types;
        if types == 0
            || k.nbfp.len() != 2 * types * types
            || k.charge.len() != n
            || k.atom_type.len() != n
            || !k.atom_type.iter().all(|&t| below(t, types))
        {
            return Err(api("the arrays do not fit together"));
        }
    }
    let int = |v: usize| c_int::try_from(v).map_err(|_| api("too many entries"));
    let one_type = [0.0_f32; 2];
    let threads = [int(s.threads)?, int(s.min_entries)?];
    let mut caps = [64 * (n + 1), 45 * n + 64, 64 * n + 64, 64 * n + 64];
    loop {
        let caps4 = [int(caps[0])?, int(caps[1])?, int(caps[2])?, int(caps[3])?];
        let mut counts = [0; 5];
        let mut out = Out {
            atoms: vec![0; caps[0]],
            entries: vec![[0; 4]; caps[1]],
            groups: vec![[0; 8]; caps[2]],
            exclusions: vec![[0; 32]; caps[3]],
            num_pairs: 0,
            f: vec![[0.0; 3]; caps[0]],
            fshift: vec![[0.0; 3]; 45],
            energies: [0.0; 2],
        };
        let status = {
            let _lock = serial();
            // SAFETY: the inputs have the lengths that the shim reads, checked above, and it
            // writes no more than the capacities that it is told. Without a kernel it reads
            // the parameters of one type only.
            unsafe {
                sys::gmxo_super_pairs(
                    s.pbc_type,
                    s.b.as_flattened().as_ptr(),
                    int(n)?,
                    s.x.as_flattened().as_ptr(),
                    kernel.map_or(null(), |k| k.charge.as_ptr()),
                    ranges.as_ptr(),
                    elements.as_ptr(),
                    s.radius,
                    threads.as_ptr(),
                    caps4.as_ptr(),
                    counts.as_mut_ptr(),
                    out.atoms.as_mut_ptr(),
                    out.entries.as_flattened_mut().as_mut_ptr(),
                    out.groups.as_flattened_mut().as_mut_ptr(),
                    out.exclusions.as_flattened_mut().as_mut_ptr(),
                    kernel.map_or(-1, |k| c_int::from(k.energy)),
                    kernel.map_or(null(), |k| k.types.as_ptr()),
                    kernel.map_or(null(), |k| k.reals.as_ptr()),
                    int(kernel.map_or(1, |k| k.num_types))?,
                    kernel.map_or(one_type.as_ptr(), |k| k.nbfp.as_ptr()),
                    kernel.map_or(null(), |k| k.atom_type.as_ptr()),
                    out.f.as_flattened_mut().as_mut_ptr(),
                    out.fshift.as_flattened_mut().as_mut_ptr(),
                    out.energies.as_mut_ptr(),
                )
            }
        };
        let [places, entries, groups, exclusions, num_pairs] = counts.map(|c| c as usize);
        match status {
            0 => {
                out.atoms.truncate(places);
                out.entries.truncate(entries);
                out.groups.truncate(groups);
                out.exclusions.truncate(exclusions);
                out.f.truncate(places);
                out.num_pairs = num_pairs;
                return Ok(out);
            }
            -3 => {
                for (cap, count) in caps.iter_mut().zip([places, entries, groups, exclusions]) {
                    *cap = count.max(*cap);
                }
            }
            _ => return Err(api("the pair search threw")),
        }
    }
}
