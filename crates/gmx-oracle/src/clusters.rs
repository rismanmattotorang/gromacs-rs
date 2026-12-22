// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrapper over `shim/gmxo_clusters.cpp`: the pair search with clusters.

use std::ffi::c_int;

use gmx_core::{GmxResult, Matrix3, RVec};

use crate::oracle::{api, serial};

mod sys {
    use std::ffi::c_int;
    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn gmxo_cluster_pairs(
            kernel: c_int,
            pbc_type: c_int,
            box9: *const f32,
            n: c_int,
            x: *const f32,
            flags: *const c_int,
            excl_ranges: *const c_int,
            excl_elements: *const c_int,
            radius: f32,
            radius_inner: f32,
            x_moved: *const f32,
            caps3: *const c_int,
            counts4: *mut c_int,
            atom_of_place: *mut c_int,
            boxes6: *mut f32,
            i4: *mut c_int,
            j2: *mut u32,
        ) -> c_int;
    }
}

/// The kernel that the list is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Kernel {
    /// Plain C++ with clusters of 4 and 4 atoms.
    Plain = 0,
    /// Vector instructions with j-clusters of their width.
    Simd4xN = 1,
    /// Vector instructions with j-clusters of half their width.
    Simd2xNN = 2,
}

/// Clusters and pairs of clusters.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Clusters {
    /// Atoms of a j-cluster.
    pub j_size: usize,
    /// The atom of each place, or -1.
    pub atoms: Vec<i32>,
    /// Lower and upper corner of each cluster of 4; without a meaning when it has no atom.
    pub boxes: Vec<[f32; 6]>,
    /// Cluster, shift with flags, start and end.
    pub i: Vec<[i32; 4]>,
    /// Cluster and interaction bits.
    pub j: Vec<[u32; 2]>,
}

/// Sorts atoms into clusters and searches pairs; `None` when the build lacks the kernel.
/// `flags` has bit 0 for Lennard-Jones interactions and bit 1 for a charge. With `inner`, a
/// radius and new positions, the list is pruned.
///
/// # Errors
/// `Api` for arrays that do not fit together and when upstream throws.
#[allow(clippy::too_many_arguments)]
pub fn pairs(
    kernel: Kernel,
    pbc_type: i32,
    b: &Matrix3,
    x: &[RVec],
    flags: &[i32],
    exclusions: (&[i32], &[i32]),
    radius: f32,
    inner: Option<(f32, &[RVec])>,
) -> GmxResult<Option<Clusters>> {
    let n = x.len();
    let (ranges, elements) = exclusions;
    let ranges_fit = ranges.len() == n + 1
        && ranges[0] == 0
        && ranges.windows(2).all(|w| w[0] <= w[1])
        && ranges[n] as usize == elements.len()
        && elements.iter().all(|&e| usize::try_from(e).is_ok_and(|e| e < n));
    if n == 0 || flags.len() != n || !ranges_fit || !x.iter().flatten().all(|v| v.is_finite()) {
        return Err(api("the arrays do not fit together"));
    }
    let (radius_inner, x_moved) = inner.unwrap_or((0.0, x));
    if x_moved.len() != n {
        return Err(api("the arrays do not fit together"));
    }
    let mut caps = [16 * n + 64, 64 * n + 64, 256 * n + 64];
    loop {
        let int = |v: usize| c_int::try_from(v).map_err(|_| api("too many entries"));
        let caps3 = [int(caps[0])?, int(caps[1])?, int(caps[2])?];
        let mut counts = [0; 4];
        let mut out = Clusters {
            j_size: 0,
            atoms: vec![0; caps[0]],
            boxes: vec![[0.0; 6]; caps[0] / 4],
            i: vec![[0; 4]; caps[1]],
            j: vec![[0; 2]; caps[2]],
        };
        let status = {
            let _lock = serial();
            // SAFETY: the inputs have the lengths that the shim reads, checked above, and it
            // writes no more than the capacities that it is told.
            unsafe {
                sys::gmxo_cluster_pairs(
                    kernel as c_int,
                    pbc_type,
                    b.as_flattened().as_ptr(),
                    int(n)?,
                    x.as_flattened().as_ptr(),
                    flags.as_ptr(),
                    ranges.as_ptr(),
                    elements.as_ptr(),
                    radius,
                    radius_inner,
                    x_moved.as_flattened().as_ptr(),
                    caps3.as_ptr(),
                    counts.as_mut_ptr(),
                    out.atoms.as_mut_ptr(),
                    out.boxes.as_flattened_mut().as_mut_ptr(),
                    out.i.as_flattened_mut().as_mut_ptr(),
                    out.j.as_flattened_mut().as_mut_ptr(),
                )
            }
        };
        let [places, num_i, num_j, j_size] = counts.map(|c| c as usize);
        match status {
            0 => {
                out.atoms.truncate(places);
                out.boxes.truncate(places / 4);
                out.i.truncate(num_i);
                out.j.truncate(num_j);
                out.j_size = j_size;
                return Ok(Some(out));
            }
            -4 => return Ok(None),
            -3 => caps = [places.max(caps[0]), num_i.max(caps[1]), num_j.max(caps[2])],
            _ => return Err(api("the pair search threw")),
        }
    }
}
