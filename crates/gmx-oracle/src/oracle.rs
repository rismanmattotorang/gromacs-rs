// SPDX-License-Identifier: LGPL-2.1-or-later
//! Safe wrappers over the shim. One call processes a whole batch (CLAUDE.md rule 7).
//!
//! Thread safety: the wrapped GROMACS functions are pure, with one exception.
//! `guessPbcType` writes an unsynchronised global flag (`bWarnedGuess`), and every
//! function that takes a `PbcType` can reach it. Those wrappers therefore hold a
//! process-wide lock for the duration of the call, so that the safe API cannot cause a
//! data race in C++ when tests run in parallel.

use std::ffi::{CStr, c_int};

use gmx_core::pbc::{
    BoxCenter, MAX_NTRICVEC, NCUCEDGE, NCUCVERT, NTRICIMG, NUM_SHIFT_VECTORS, PbcType,
};
use gmx_core::{DVec, GmxError, GmxResult, IVec, Matrix3, RVec};

use crate::ffi;

/// Holds the process-wide oracle lock unless this thread already holds it (wrappers
/// call each other).
struct Serial(Option<std::sync::MutexGuard<'static, ()>>);

thread_local! {
    static HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Drop for Serial {
    fn drop(&mut self) {
        if self.0.is_some() {
            HELD.with(|h| h.set(false));
        }
    }
}

/// Serialises the calls that can reach `guessPbcType` (see the module docs).
fn serial() -> Serial {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if HELD.with(std::cell::Cell::get) {
        return Serial(None);
    }
    let guard = LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    HELD.with(|h| h.set(true));
    Serial(Some(guard))
}

fn api(msg: &str) -> GmxError {
    GmxError::Api(format!("gmx-oracle precondition: {msg}"))
}

fn box_ptr(b: &Matrix3) -> *const f32 {
    b.as_ptr().cast()
}

fn all_finite(b: &Matrix3) -> bool {
    b.iter().flatten().all(|v| v.is_finite())
}

/// True if a reduction loop of GROMACS terminates quickly for coordinate `v` in box
/// `b`: `v` is finite and within 2^16 lengths of the shortest positive box diagonal.
/// Beyond about 2^25 lengths adding the box no longer changes an `f32` and the
/// upstream loops never end.
fn in_reach(b: &Matrix3, v: f64) -> bool {
    let shortest = (0..3).map(|i| b[i][i]).filter(|d| *d > 0.0).fold(f32::INFINITY, f32::min);
    v.is_finite() && v.abs() <= 65536.0 * f64::from(shortest)
}

/// GROMACS version string of the oracle build.
#[must_use]
pub fn version() -> String {
    // SAFETY: gmxo_version returns a pointer to a static NUL-terminated string.
    unsafe { CStr::from_ptr(ffi::gmxo_version()) }.to_string_lossy().into_owned()
}

/// True if the oracle is a double-precision build (it must not be).
#[must_use]
pub fn is_double() -> bool {
    // SAFETY: no arguments, no side effects.
    unsafe { ffi::gmxo_is_double() != 0 }
}

/// Outcome of a Threefry stream request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreefryStream {
    /// Values produced before any exception.
    pub values: Vec<u64>,
    /// True if GROMACS threw `InternalError` (reserved counter bits or exhaustion).
    pub internal_error: bool,
}

/// Counter widths the shim instantiates.
pub const THREEFRY_BITS: [u32; 13] = [1, 2, 3, 8, 10, 16, 32, 63, 64, 65, 66, 127, 128];
/// Round counts the shim instantiates.
pub const THREEFRY_ROUNDS: [u32; 3] = [13, 20, 40];

/// `ThreeFry2x64General<rounds, bits>(key0, key1)`, `restart(ctr0, ctr1)`,
/// `discard(discard)`, then `n` draws.
///
/// # Errors
/// [`GmxError::Api`] for a `(rounds, bits)` pair the shim does not instantiate.
pub fn threefry(
    rounds: u32,
    bits: u32,
    key: [u64; 2],
    ctr: [u64; 2],
    discard: u64,
    n: usize,
) -> GmxResult<ThreefryStream> {
    let mut values = vec![0u64; n];
    let mut produced = 0usize;
    // SAFETY: `values` has room for `n` elements and `produced` is a valid out pointer;
    // the shim writes at most `n` values and catches all C++ exceptions.
    let status = unsafe {
        ffi::gmxo_threefry(
            rounds,
            bits,
            key[0],
            key[1],
            ctr[0],
            ctr[1],
            discard,
            values.as_mut_ptr(),
            n,
            &raw mut produced,
        )
    };
    values.truncate(produced);
    match status {
        0 => Ok(ThreefryStream { values, internal_error: false }),
        1 => Ok(ThreefryStream { values, internal_error: true }),
        3 => Err(api("unsupported (rounds, bits) pair")),
        _ => Err(GmxError::Internal("unexpected C++ exception in gmxo_threefry".to_owned())),
    }
}

macro_rules! dist_wrapper {
    ($(#[$doc:meta])* $name:ident, $ffi:ident, $t:ty, $p1:ident, $p2:ident, $guard:expr) => {
        $(#[$doc])*
        ///
        /// The engine is `ThreeFry2x64<64>(key[0], key[1])`.
        ///
        /// # Errors
        /// [`GmxError::Api`] if the parameters would make GROMACS abort.
        pub fn $name(key: [u64; 2], $p1: $t, $p2: $t, n: usize) -> GmxResult<Vec<$t>> {
            let guard: fn($t, $t) -> bool = $guard;
            if !guard($p1, $p2) {
                return Err(api("distribution parameters rejected"));
            }
            let mut out = vec![<$t>::default(); n];
            // SAFETY: `out` has room for `n` elements; the shim writes exactly `n` on
            // success and catches all C++ exceptions.
            let status = unsafe { ffi::$ffi(key[0], key[1], $p1, $p2, out.as_mut_ptr(), n) };
            if status == 0 {
                Ok(out)
            } else {
                Err(GmxError::Internal(concat!("C++ exception in ", stringify!($ffi)).to_owned()))
            }
        }
    };
}

dist_wrapper!(
    /// `UniformRealDistribution<float>(a, b)`; requires `a < b`.
    uniform_real_f32, gmxo_uniform_real_f32, f32, a, b, |a, b| a < b
);
dist_wrapper!(
    /// `UniformRealDistribution<double>(a, b)`; requires `a < b`.
    uniform_real_f64, gmxo_uniform_real_f64, f64, a, b, |a, b| a < b
);
dist_wrapper!(
    /// `NormalDistribution<float>(mean, stddev)`.
    normal_f32, gmxo_normal_f32, f32, mean, stddev, |_, _| true
);
dist_wrapper!(
    /// `NormalDistribution<double>(mean, stddev)`.
    normal_f64, gmxo_normal_f64, f64, mean, stddev, |_, _| true
);
dist_wrapper!(
    /// `UniformIntDistribution<int32_t>(a, b)`; requires `a <= b` without overflow of `b - a`.
    uniform_int_i32, gmxo_uniform_int_i32, i32, a, b, |a, b| a <= b && b.checked_sub(a).is_some()
);
dist_wrapper!(
    /// `UniformIntDistribution<int64_t>(a, b)`; requires `a <= b` without overflow of `b - a`.
    uniform_int_i64, gmxo_uniform_int_i64, i64, a, b, |a, b| a <= b && b.checked_sub(a).is_some()
);
dist_wrapper!(
    /// `UniformIntDistribution<uint32_t>(a, b)`; requires `a <= b`.
    uniform_int_u32, gmxo_uniform_int_u32, u32, a, b, |a, b| a <= b
);
dist_wrapper!(
    /// `UniformIntDistribution<uint64_t>(a, b)`; requires `a <= b` and `b - a < 2^63`.
    /// A wider range needs all 64 random bits, for which GROMACS shifts a 64-bit value
    /// by 64, which is undefined behaviour in C++; such ranges have no oracle.
    uniform_int_u64, gmxo_uniform_int_u64, u64, a, b, |a, b| a <= b && b - a < (1 << 63)
);

/// `generateCanonical<float, bits>` for `bits` 16 or 24.
///
/// # Errors
/// [`GmxError::Api`] for other values of `bits`.
pub fn canonical_f32(key: [u64; 2], bits: u32, n: usize) -> GmxResult<Vec<f32>> {
    let mut out = vec![0.0f32; n];
    // SAFETY: `out` has room for `n` elements.
    let status = unsafe { ffi::gmxo_canonical_f32(key[0], key[1], bits, out.as_mut_ptr(), n) };
    if status == 0 { Ok(out) } else { Err(api("unsupported bits")) }
}

/// `generateCanonical<double, bits>` for `bits` 32 or 53.
///
/// # Errors
/// [`GmxError::Api`] for other values of `bits`.
pub fn canonical_f64(key: [u64; 2], bits: u32, n: usize) -> GmxResult<Vec<f64>> {
    let mut out = vec![0.0f64; n];
    // SAFETY: `out` has room for `n` elements.
    let status = unsafe { ffi::gmxo_canonical_f64(key[0], key[1], bits, out.as_mut_ptr(), n) };
    if status == 0 { Ok(out) } else { Err(api("unsupported bits")) }
}

/// The ten `RandomDomain` values in declaration order.
#[must_use]
pub fn random_domains() -> [u64; 10] {
    let mut out = [0u64; 10];
    // SAFETY: the shim writes exactly ten values.
    unsafe { ffi::gmxo_random_domains(out.as_mut_ptr()) };
    out
}

/// The constants of `math/units.h`, in the order of [`crate::UNIT_NAMES`].
#[must_use]
pub fn units() -> [f64; 30] {
    let mut out = [0f64; 30];
    // SAFETY: the shim writes exactly thirty values.
    unsafe { ffi::gmxo_units(out.as_mut_ptr()) };
    out
}

/// The fields of `t_pbc` after `set_pbc` or `set_pbc_dd`.
#[derive(Debug, Clone, PartialEq)]
pub struct OraclePbc {
    /// `pbcType` as its integer value.
    pub pbc_type: i32,
    /// `ndim_ePBC`.
    pub ndim_epbc: i32,
    /// `pbcTypeDX` as its integer value.
    pub dx_kind: i32,
    /// `dim`.
    pub dim: i32,
    /// `box`.
    pub box_: Matrix3,
    /// `fbox_diag`.
    pub fbox_diag: RVec,
    /// `hbox_diag`.
    pub hbox_diag: RVec,
    /// `mhbox_diag`.
    pub mhbox_diag: RVec,
    /// `max_cutoff2`.
    pub max_cutoff2: f32,
    /// `tric_shift[0..ntric_vec]`.
    pub tric_shift: Vec<IVec>,
    /// `tric_vec[0..ntric_vec]`.
    pub tric_vec: Vec<RVec>,
}

fn cells_ptr(cells: Option<&IVec>) -> *const c_int {
    cells.map_or(std::ptr::null(), |c| c.as_ptr())
}

/// `set_pbc` (`cells == None`) or `set_pbc_dd`. Returns `None` where `set_pbc_dd`
/// returns a null pointer.
///
/// GROMACS prints a warning to stderr for boxes it does not support.
///
/// # Errors
/// [`GmxError::Api`] for a non-finite box, `PbcType::Unset` with cells, or screw PBC
/// with cells (GROMACS aborts).
pub fn set_pbc(
    pbc_type: PbcType,
    cells: Option<IVec>,
    single_dir: bool,
    b: &Matrix3,
) -> GmxResult<Option<OraclePbc>> {
    let _serial = serial();
    if !all_finite(b) {
        return Err(api("box must be finite"));
    }
    if cells.is_some() && matches!(pbc_type, PbcType::Screw | PbcType::Unset) {
        return Err(api("screw or unset PBC cannot be combined with domain decomposition cells"));
    }
    let mut raw = ffi::GmxoPbc {
        pbc_type: 0,
        ndim_epbc: 0,
        pbc_type_dx: 0,
        dim: 0,
        box_: [0.0; 9],
        fbox_diag: [0.0; 3],
        hbox_diag: [0.0; 3],
        mhbox_diag: [0.0; 3],
        max_cutoff2: 0.0,
        ntric_vec: 0,
        tric_shift: [0; 3 * MAX_NTRICVEC],
        tric_vec: [0.0; 3 * MAX_NTRICVEC],
    };
    // SAFETY: `b` points to nine floats, `cells` is null or points to three ints, and
    // `raw` is a valid `GmxoPbc` with the layout the shim expects (`#[repr(C)]`).
    let used = unsafe {
        ffi::gmxo_set_pbc(
            pbc_type as c_int,
            cells_ptr(cells.as_ref()),
            c_int::from(single_dir),
            box_ptr(b),
            &raw mut raw,
        )
    };
    if used == 0 {
        return Ok(None);
    }
    let n = usize::try_from(raw.ntric_vec).unwrap_or(0).min(MAX_NTRICVEC);
    let m = |i: usize| [raw.box_[3 * i], raw.box_[3 * i + 1], raw.box_[3 * i + 2]];
    Ok(Some(OraclePbc {
        pbc_type: raw.pbc_type,
        ndim_epbc: raw.ndim_epbc,
        dx_kind: raw.pbc_type_dx,
        dim: raw.dim,
        box_: [m(0), m(1), m(2)],
        fbox_diag: raw.fbox_diag,
        hbox_diag: raw.hbox_diag,
        mhbox_diag: raw.mhbox_diag,
        max_cutoff2: raw.max_cutoff2,
        tric_shift: (0..n)
            .map(|i| [raw.tric_shift[3 * i], raw.tric_shift[3 * i + 1], raw.tric_shift[3 * i + 2]])
            .collect(),
        tric_vec: (0..n)
            .map(|i| [raw.tric_vec[3 * i], raw.tric_vec[3 * i + 1], raw.tric_vec[3 * i + 2]])
            .collect(),
    }))
}

/// Check that `pbc_dx`-family loops terminate in GROMACS for this setup: finite inputs
/// and a positive box diagonal in every dimension the selected algorithm reduces.
fn dx_guard(pbc_type: PbcType, b: &Matrix3, finite_points: bool, allow_1d: bool) -> GmxResult<()> {
    if !finite_points {
        return Err(api("coordinates must be finite and within reach of the box"));
    }
    let Some(pbc) = set_pbc(pbc_type, None, false, b)? else {
        return Ok(());
    };
    // epbcdx values: 5 and 6 are the one-dimensional algorithms, 9 and 10 do nothing.
    if !allow_1d && (pbc.dx_kind == 5 || pbc.dx_kind == 6) {
        return Err(api("pbc_dx has no one-dimensional case (gmx_fatal)"));
    }
    // With two periodic dimensions `dim` is the non-periodic one and is not reduced.
    let two_d = pbc.dx_kind == 3 || pbc.dx_kind == 4;
    let reduced = |i: usize| !(two_d && usize::try_from(pbc.dim) == Ok(i));
    // Negated so that NaN counts as bad.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    let bad_diag = (0..3).any(|i| reduced(i) && !(pbc.fbox_diag[i] > 0.0));
    if pbc.dx_kind != 9 && pbc.dx_kind != 10 && bad_diag {
        return Err(api("box diagonal must be positive for a periodic reduction"));
    }
    Ok(())
}

fn same_len<A, B>(a: &[A], b: &[B]) -> GmxResult<()> {
    if a.len() == b.len() { Ok(()) } else { Err(api("slices must have the same length")) }
}

/// `pbc_dx` for each pair `(x1[i], x2[i])` after `set_pbc(pbc_type, box)`.
///
/// # Errors
/// [`GmxError::Api`] for inputs on which GROMACS aborts or does not terminate.
pub fn pbc_dx(pbc_type: PbcType, b: &Matrix3, x1: &[RVec], x2: &[RVec]) -> GmxResult<Vec<RVec>> {
    let _serial = serial();
    same_len(x1, x2)?;
    let finite = x1.iter().chain(x2).flatten().all(|v| in_reach(b, f64::from(*v)));
    dx_guard(pbc_type, b, finite, false)?;
    let mut dx = vec![[0.0f32; 3]; x1.len()];
    // SAFETY: all three slices hold `x1.len()` vectors of three floats; `b` holds nine.
    unsafe {
        ffi::gmxo_pbc_dx(
            pbc_type as c_int,
            box_ptr(b),
            x1.as_ptr().cast(),
            x2.as_ptr().cast(),
            x1.len(),
            dx.as_mut_ptr().cast(),
        );
    }
    Ok(dx)
}

/// `pbc_dx_d` for each pair.
///
/// # Errors
/// [`GmxError::Api`] for inputs on which GROMACS aborts or does not terminate.
pub fn pbc_dx_d(pbc_type: PbcType, b: &Matrix3, x1: &[DVec], x2: &[DVec]) -> GmxResult<Vec<DVec>> {
    let _serial = serial();
    same_len(x1, x2)?;
    let finite = x1.iter().chain(x2).flatten().all(|v| in_reach(b, *v));
    dx_guard(pbc_type, b, finite, false)?;
    let mut dx = vec![[0.0f64; 3]; x1.len()];
    // SAFETY: all three slices hold `x1.len()` vectors of three doubles; `b` holds nine floats.
    unsafe {
        ffi::gmxo_pbc_dx_d(
            pbc_type as c_int,
            box_ptr(b),
            x1.as_ptr().cast(),
            x2.as_ptr().cast(),
            x1.len(),
            dx.as_mut_ptr().cast(),
        );
    }
    Ok(dx)
}

/// `pbc_dx_aiuc` for each pair, after `set_pbc` (`cells == None`) or `set_pbc_dd`.
/// Where `set_pbc_dd` reports that no PBC is needed, the plain difference and the
/// central shift index are returned.
///
/// # Errors
/// [`GmxError::Api`] for a non-finite box or a forbidden PBC/cells combination.
pub fn pbc_dx_aiuc(
    pbc_type: PbcType,
    cells: Option<IVec>,
    single_dir: bool,
    b: &Matrix3,
    x1: &[RVec],
    x2: &[RVec],
) -> GmxResult<(Vec<RVec>, Vec<i32>)> {
    let _serial = serial();
    same_len(x1, x2)?;
    // Runs the same precondition checks as the call below.
    set_pbc(pbc_type, cells, single_dir, b)?;
    let mut dx = vec![[0.0f32; 3]; x1.len()];
    let mut is = vec![0 as c_int; x1.len()];
    // SAFETY: `x1`, `x2` and `dx` hold `x1.len()` vectors of three floats, `is` holds
    // `x1.len()` ints, `b` holds nine floats, `cells` is null or three ints.
    // pbc_dx_aiuc has no loops, so it terminates for any finite or non-finite input.
    unsafe {
        ffi::gmxo_pbc_dx_aiuc(
            pbc_type as c_int,
            cells_ptr(cells.as_ref()),
            c_int::from(single_dir),
            box_ptr(b),
            x1.as_ptr().cast(),
            x2.as_ptr().cast(),
            x1.len(),
            dx.as_mut_ptr().cast(),
            is.as_mut_ptr(),
        );
    }
    Ok((dx, is))
}

/// `check_box`: the problem with a box, if any.
#[must_use]
pub fn check_box(pbc_type: PbcType, b: &Matrix3) -> Option<String> {
    let _serial = serial();
    // SAFETY: `b` holds nine floats; the result is null or a static NUL-terminated string.
    let p = unsafe { ffi::gmxo_check_box(pbc_type as c_int, box_ptr(b)) };
    if p.is_null() {
        None
    } else {
        // SAFETY: non-null, static, NUL-terminated (see above).
        Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }
}

/// `max_cutoff2`.
#[must_use]
pub fn max_cutoff2(pbc_type: PbcType, b: &Matrix3) -> f32 {
    let _serial = serial();
    // SAFETY: `b` holds nine floats.
    unsafe { ffi::gmxo_max_cutoff2(pbc_type as c_int, box_ptr(b)) }
}

/// `guessPbcType`, as the integer value of the result.
#[must_use]
pub fn guess_pbc_type(b: &Matrix3) -> i32 {
    let _serial = serial();
    // SAFETY: `b` holds nine floats.
    unsafe { ffi::gmxo_guess_pbc_type(box_ptr(b)) }
}

/// `correct_box`; returns the corrected box and whether it changed.
///
/// # Errors
/// [`GmxError::Api`] if an element could need ten or more shifts (GROMACS aborts), or
/// for a non-finite box or non-positive x or y diagonal (GROMACS does not terminate).
pub fn correct_box(b: &Matrix3) -> GmxResult<(Matrix3, bool)> {
    let safe = all_finite(b)
        && b[0][0] > 0.0
        && b[1][1] > 0.0
        && b[2][1].abs() < 8.0 * b[1][1]
        && b[2][0].abs() + 8.0 * b[1][0].abs() < 8.0 * b[0][0]
        && b[1][0].abs() < 8.0 * b[0][0];
    if !safe {
        return Err(api("box too skewed or degenerate for correct_box"));
    }
    let mut out = *b;
    // SAFETY: `out` holds nine floats.
    let changed = unsafe { ffi::gmxo_correct_box(out.as_mut_ptr().cast()) };
    Ok((out, changed != 0))
}

/// `calc_shifts`.
#[must_use]
pub fn calc_shifts(b: &Matrix3) -> [RVec; NUM_SHIFT_VECTORS] {
    let mut out = [[0.0f32; 3]; NUM_SHIFT_VECTORS];
    // SAFETY: `out` holds 45 vectors of three floats, as the shim writes.
    unsafe { ffi::gmxo_calc_shifts(box_ptr(b), out.as_mut_ptr().cast()) };
    out
}

/// `calc_box_center`.
#[must_use]
pub fn calc_box_center(center: BoxCenter, b: &Matrix3) -> RVec {
    let mut out = [0.0f32; 3];
    // SAFETY: `out` holds three floats.
    unsafe { ffi::gmxo_calc_box_center(center as c_int, box_ptr(b), out.as_mut_ptr()) };
    out
}

/// `calc_triclinic_images`.
#[must_use]
pub fn calc_triclinic_images(b: &Matrix3) -> [RVec; NTRICIMG] {
    let mut out = [[0.0f32; 3]; NTRICIMG];
    // SAFETY: `out` holds 14 vectors of three floats.
    unsafe { ffi::gmxo_calc_triclinic_images(box_ptr(b), out.as_mut_ptr().cast()) };
    out
}

/// `calc_compact_unitcell_vertices`.
#[must_use]
pub fn calc_compact_unitcell_vertices(center: BoxCenter, b: &Matrix3) -> [RVec; NCUCVERT] {
    let mut out = [[0.0f32; 3]; NCUCVERT];
    // SAFETY: `out` holds 24 vectors of three floats.
    unsafe {
        ffi::gmxo_calc_compact_unitcell_vertices(
            center as c_int,
            box_ptr(b),
            out.as_mut_ptr().cast(),
        );
    }
    out
}

/// `compact_unitcell_edges`.
#[must_use]
pub fn compact_unitcell_edges() -> [i32; 2 * NCUCEDGE] {
    let mut out = [0 as c_int; 2 * NCUCEDGE];
    // SAFETY: `out` holds 72 ints.
    unsafe { ffi::gmxo_compact_unitcell_edges(out.as_mut_ptr()) };
    out
}

/// `put_atoms_in_box`.
///
/// # Errors
/// [`GmxError::Api`] for screw PBC (GROMACS aborts).
pub fn put_atoms_in_box(pbc_type: PbcType, b: &Matrix3, x: &mut [RVec]) -> GmxResult<()> {
    let _serial = serial();
    if pbc_type == PbcType::Screw {
        return Err(api("put_atoms_in_box does not support screw PBC"));
    }
    // SAFETY: `x` holds `x.len()` vectors of three floats; `b` holds nine.
    unsafe {
        ffi::gmxo_put_atoms_in_box(pbc_type as c_int, box_ptr(b), x.as_mut_ptr().cast(), x.len());
    }
    Ok(())
}

/// `put_atoms_in_box_omp` with box deformation, on one thread.
///
/// # Errors
/// [`GmxError::Api`] for screw PBC or mismatched lengths.
pub fn put_atoms_in_box_deform(
    pbc_type: PbcType,
    b: &Matrix3,
    deform: &Matrix3,
    x: &mut [RVec],
    v: &mut [RVec],
) -> GmxResult<()> {
    let _serial = serial();
    if pbc_type == PbcType::Screw {
        return Err(api("put_atoms_in_box does not support screw PBC"));
    }
    same_len(x, v)?;
    // SAFETY: `x` and `v` hold `x.len()` vectors of three floats; `b` and `deform` nine each.
    unsafe {
        ffi::gmxo_put_atoms_in_box_deform(
            pbc_type as c_int,
            box_ptr(b),
            box_ptr(deform),
            x.as_mut_ptr().cast(),
            v.as_mut_ptr().cast(),
            x.len(),
        );
    }
    Ok(())
}

/// `put_atoms_in_triclinic_unitcell`.
///
/// # Errors
/// [`GmxError::Api`] for inputs on which GROMACS does not terminate.
pub fn put_atoms_in_triclinic_unitcell(
    center: BoxCenter,
    b: &Matrix3,
    x: &mut [RVec],
) -> GmxResult<()> {
    // A NaN coordinate ends the upstream loops and is allowed; infinite or very distant
    // ones do not.
    let reachable = x.iter().flatten().all(|v| v.is_nan() || in_reach(b, f64::from(*v)));
    if !all_finite(b) || !reachable || !(b[0][0] > 0.0 && b[1][1] > 0.0 && b[2][2] > 0.0) {
        return Err(api("coordinates within reach and a positive box diagonal are required"));
    }
    // SAFETY: `x` holds `x.len()` vectors of three floats; `b` holds nine.
    unsafe {
        ffi::gmxo_put_atoms_in_triclinic_unitcell(
            center as c_int,
            box_ptr(b),
            x.as_mut_ptr().cast(),
            x.len(),
        );
    }
    Ok(())
}

/// `put_atoms_in_compact_unitcell`.
///
/// # Errors
/// [`GmxError::Api`] for an unsupported box (GROMACS aborts) or inputs on which it does
/// not terminate.
pub fn put_atoms_in_compact_unitcell(
    pbc_type: PbcType,
    center: BoxCenter,
    b: &Matrix3,
    x: &mut [RVec],
) -> GmxResult<()> {
    let _serial = serial();
    let finite = x.iter().flatten().all(|v| in_reach(b, f64::from(*v)));
    dx_guard(pbc_type, b, finite, false)?;
    if set_pbc(pbc_type, None, false, b)?.is_some_and(|p| p.dx_kind == 10) {
        return Err(api("unsupported box"));
    }
    // SAFETY: `x` holds `x.len()` vectors of three floats; `b` holds nine.
    unsafe {
        ffi::gmxo_put_atoms_in_compact_unitcell(
            pbc_type as c_int,
            center as c_int,
            box_ptr(b),
            x.as_mut_ptr().cast(),
            x.len(),
        );
    }
    Ok(())
}

/// `matrix_convert`, starting from a zero matrix.
#[must_use]
pub fn matrix_convert(lengths: RVec, angles_deg: RVec) -> Matrix3 {
    let mut out = [[0.0f32; 3]; 3];
    // SAFETY: both inputs hold three floats, `out` holds nine.
    unsafe {
        ffi::gmxo_matrix_convert(lengths.as_ptr(), angles_deg.as_ptr(), out.as_mut_ptr().cast())
    };
    out
}

/// `setBoxDeformationRate`.
#[must_use]
pub fn box_deformation_rate(deform: &Matrix3, b: &Matrix3) -> Matrix3 {
    let mut out = [[0.0f32; 3]; 3];
    // SAFETY: all three matrices hold nine floats.
    unsafe {
        ffi::gmxo_set_box_deformation_rate(box_ptr(deform), box_ptr(b), out.as_mut_ptr().cast())
    };
    out
}

/// `correctVelocityForDisplacement<invert>`; returns the corrected velocity.
#[must_use]
pub fn correct_velocity_for_displacement(
    invert: bool,
    rate: &Matrix3,
    v: RVec,
    displacement: RVec,
) -> RVec {
    let mut out = v;
    // SAFETY: `rate` holds nine floats, `out` and `displacement` three each.
    unsafe {
        ffi::gmxo_correct_velocity_for_displacement(
            c_int::from(invert),
            box_ptr(rate),
            out.as_mut_ptr(),
            displacement.as_ptr(),
        );
    }
    out
}

/// `numPbcDimensions`.
///
/// # Errors
/// [`GmxError::Api`] for `PbcType::Unset` (GROMACS aborts).
pub fn num_pbc_dimensions(pbc_type: PbcType) -> GmxResult<i32> {
    let _serial = serial();
    if pbc_type == PbcType::Unset {
        return Err(api("numPbcDimensions asserts on Unset"));
    }
    // SAFETY: plain value call.
    Ok(unsafe { ffi::gmxo_num_pbc_dimensions(pbc_type as c_int) })
}

/// `xyzToShiftIndex`.
#[must_use]
pub fn xyz_to_shift_index(x: i32, y: i32, z: i32) -> i32 {
    // SAFETY: plain value call.
    unsafe { ffi::gmxo_xyz_to_shift_index(x, y, z) }
}

/// `shiftIndexToXYZ`.
#[must_use]
pub fn shift_index_to_xyz(shift_index: i32) -> IVec {
    let mut out = [0 as c_int; 3];
    // SAFETY: `out` holds three ints.
    unsafe { ffi::gmxo_shift_index_to_xyz(shift_index, out.as_mut_ptr()) };
    out
}

/// `shiftIndexToXDim`.
#[must_use]
pub fn shift_index_to_x_dim(shift_index: i32) -> i32 {
    // SAFETY: plain value call.
    unsafe { ffi::gmxo_shift_index_to_x_dim(shift_index) }
}
