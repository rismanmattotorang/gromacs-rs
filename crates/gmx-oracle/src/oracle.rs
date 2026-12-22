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
pub(crate) struct Serial(Option<std::sync::MutexGuard<'static, ()>>);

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
pub(crate) fn serial() -> Serial {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if HELD.with(std::cell::Cell::get) {
        return Serial(None);
    }
    let guard = LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    HELD.with(|h| h.set(true));
    Serial(Some(guard))
}

pub(crate) fn api(msg: &str) -> GmxError {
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
    /// `GammaDistribution<float>(alpha, theta)`; requires finite, positive parameters.
    gamma_f32, gmxo_gamma_f32, f32, alpha, theta,
    |a, t| a > 0.0 && t > 0.0 && a.is_finite() && t.is_finite()
);
dist_wrapper!(
    /// `TabulatedNormalDistribution<float>(mean, stddev)`.
    tabulated_normal_f32, gmxo_tabulated_normal_f32, f32, mean, stddev, |_, _| true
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
/// with one cell in x (GROMACS aborts).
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
    // With more than one cell in x the screw is left to the communication of coordinates.
    let screw = pbc_type == PbcType::Screw && cells.is_some_and(|c| c[0] <= 1);
    if screw || cells.is_some() && pbc_type == PbcType::Unset {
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
fn dx_guard(
    pbc_type: PbcType,
    cells: Option<IVec>,
    single_dir: bool,
    b: &Matrix3,
    finite_points: bool,
) -> GmxResult<()> {
    if !finite_points {
        return Err(api("coordinates must be finite and within reach of the box"));
    }
    let Some(pbc) = set_pbc(pbc_type, cells, single_dir, b)? else {
        return Err(api("no periodic boundary conditions are needed"));
    };
    // epbcdx values: 5 and 6 are the one-dimensional algorithms, 9 and 10 do nothing.
    if pbc.dx_kind == 5 || pbc.dx_kind == 6 {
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
    pbc_dx_dd(pbc_type, None, false, b, x1, x2)
}

/// `pbc_dx` for each pair after `set_pbc` (`cells == None`) or `set_pbc_dd`.
///
/// # Errors
/// As for [`pbc_dx`], and where `set_pbc_dd` reports that no PBC is needed.
pub fn pbc_dx_dd(
    pbc_type: PbcType,
    cells: Option<IVec>,
    single_dir: bool,
    b: &Matrix3,
    x1: &[RVec],
    x2: &[RVec],
) -> GmxResult<Vec<RVec>> {
    let _serial = serial();
    same_len(x1, x2)?;
    let finite = x1.iter().chain(x2).flatten().all(|v| in_reach(b, f64::from(*v)));
    dx_guard(pbc_type, cells, single_dir, b, finite)?;
    let mut dx = vec![[0.0f32; 3]; x1.len()];
    // SAFETY: all three slices hold `x1.len()` vectors of three floats; `b` holds nine;
    // `cells` is null or points to three ints.
    unsafe {
        ffi::gmxo_pbc_dx(
            pbc_type as c_int,
            cells_ptr(cells.as_ref()),
            c_int::from(single_dir),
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
    pbc_dx_d_dd(pbc_type, None, false, b, x1, x2)
}

/// `pbc_dx_d` for each pair after `set_pbc` (`cells == None`) or `set_pbc_dd`.
///
/// # Errors
/// As for [`pbc_dx_dd`].
pub fn pbc_dx_d_dd(
    pbc_type: PbcType,
    cells: Option<IVec>,
    single_dir: bool,
    b: &Matrix3,
    x1: &[DVec],
    x2: &[DVec],
) -> GmxResult<Vec<DVec>> {
    let _serial = serial();
    same_len(x1, x2)?;
    let finite = x1.iter().chain(x2).flatten().all(|v| in_reach(b, *v));
    dx_guard(pbc_type, cells, single_dir, b, finite)?;
    let mut dx = vec![[0.0f64; 3]; x1.len()];
    // SAFETY: all three slices hold `x1.len()` vectors of three doubles; `b` holds nine floats;
    // `cells` is null or points to three ints.
    unsafe {
        ffi::gmxo_pbc_dx_d(
            pbc_type as c_int,
            cells_ptr(cells.as_ref()),
            c_int::from(single_dir),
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
    dx_guard(pbc_type, None, false, b, finite)?;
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

// ---------------------------------------------------------------------------
// XDR primitives and compressed coordinates.

fn xdr_status(rc: c_int, what: &str) -> GmxResult<bool> {
    match rc {
        1 => Ok(true),
        0 => Ok(false),
        _ => Err(GmxError::Internal(format!("gmx-oracle shim failure {rc} in {what}"))),
    }
}

/// The bytes GROMACS writes for `xdr_int(i)`, `xdr_float(f)`, `xdr_double(d)`,
/// `xdr_int64(l)`, `xdr_string(s)`, `xdr_opaque(opaque)` and `xdr_vector(vec)` of
/// floats, in this order.
///
/// # Errors
/// [`GmxError::Api`] if `s` contains a NUL byte or a length exceeds `u32`.
pub fn xdr_primitives(
    i: i32,
    f: f32,
    d: f64,
    l: i64,
    s: &[u8],
    opaque: &[u8],
    vec: &[f32],
) -> GmxResult<Vec<u8>> {
    let s = std::ffi::CString::new(s).map_err(|_| api("string must not contain NUL"))?;
    let n_opaque = u32::try_from(opaque.len()).map_err(|_| api("opaque data too long"))?;
    let n_vec = u32::try_from(vec.len()).map_err(|_| api("vector too long"))?;
    let mut out = vec![0u8; 64 + s.as_bytes().len() + opaque.len() + 4 * vec.len()];
    let mut len = 0usize;
    // SAFETY: `s` is NUL-terminated; `opaque` and `vec` hold the stated numbers of
    // elements; the shim writes at most `out.len()` bytes and reports the count.
    let rc = unsafe {
        ffi::gmxo_xdr_primitives(
            i,
            f,
            d,
            l,
            s.as_ptr(),
            opaque.as_ptr(),
            n_opaque,
            vec.as_ptr(),
            n_vec,
            out.as_mut_ptr(),
            out.len(),
            &raw mut len,
        )
    };
    if !xdr_status(rc, "xdr_primitives")? {
        return Err(GmxError::Internal("GROMACS failed to write XDR primitives".to_owned()));
    }
    out.truncate(len);
    Ok(out)
}

/// XTC magic numbers GROMACS accepts.
pub const XTC_MAGICS: [i32; 2] = [1995, 2023];
const XTC_1995_MAX_NATOMS: usize = 298_261_617;
/// Copy of `magicints` from libxdrf.cpp (entries 9 to 72), kept apart from the port's.
const XTC_MAGICINTS: [i64; 64] = [
    8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80, 101, 128, 161, 203, 256, 322, 406, 512, 645, 812,
    1024, 1290, 1625, 2048, 2580, 3250, 4096, 5060, 6501, 8192, 10321, 13003, 16384, 20642, 26007,
    32768, 41285, 52015, 65536, 82570, 104_031, 131_072, 165_140, 208_063, 262_144, 330_280,
    416_127, 524_287, 660_561, 832_255, 1_048_576, 1_321_122, 1_664_510, 2_097_152, 2_642_245,
    3_329_021, 4_194_304, 5_284_491, 6_658_042, 8_388_607, 10_568_983, 13_316_085, 16_777_216,
];

/// True if `xdr3dfcoord` has defined behaviour when encoding `x`. Written independently
/// of the port, in `f64` and `i64`. The conditions:
///
/// * every scaled coordinate fits an `int`, and neither the extent of the frame nor a
///   sum of neighbour differences overflows;
/// * the extent plus one is below 2^30 (from there `sizeOfInt` reports 32 bits and
///   `receiveBits` shifts by 32);
/// * the starting size index (the first table entry not below the smallest neighbour
///   distance) is at most 64: from 65 GROMACS reads past the end of the table;
/// * the `int` expression `dx^2 + dy^2 + dz^2 >= smaller^2` cannot overflow. It is
///   evaluated only inside a run of close atoms. Either the starting entry is at most
///   8192 (index 39), which bounds every difference in a run by 26007 and `smaller` by
///   20642; or no two consecutive atoms are ever close enough to start a run, whatever
///   the size index (at most eight entries above the start) may become.
fn xtc_encode_is_defined(x: &[RVec], precision: f32) -> bool {
    const MAX_ABSOLUTE_INT: f32 = 2_147_483_520.0;
    if x.len() <= 9 {
        return true;
    }
    let mut ints: Vec<[i64; 3]> = Vec::with_capacity(x.len());
    let mut lo = [i64::MAX; 3];
    let mut hi = [i64::MIN; 3];
    let mut mindiff = i64::MAX;
    let mut old = [0i64; 3];
    for (atom, xi) in x.iter().enumerate() {
        let mut cur = [0i64; 3];
        for d in 0..3 {
            let half = if xi[d] >= 0.0 { 0.5 } else { -0.5 };
            let lf = (f64::from(xi[d] * precision) + half) as f32;
            if lf.is_nan() || lf.abs() > MAX_ABSOLUTE_INT {
                return false;
            }
            cur[d] = i64::from(lf as i32);
            lo[d] = lo[d].min(cur[d]);
            hi[d] = hi[d].max(cur[d]);
        }
        let diff: i64 = (0..3).map(|d| (old[d] - cur[d]).abs()).sum();
        // Upstream sums in `int`; a sum that overflows is undefined.
        if diff > i64::from(i32::MAX) {
            return false;
        }
        if atom > 0 {
            mindiff = mindiff.min(diff);
        }
        old = cur;
        ints.push(cur);
    }
    if !(0..3)
        .all(|d| (hi[d] as f32 - lo[d] as f32) < MAX_ABSOLUTE_INT && hi[d] - lo[d] + 1 < (1 << 30))
    {
        return false;
    }
    let Some(start) = XTC_MAGICINTS.iter().position(|m| *m >= mindiff) else {
        return false; // index 73: beyond the table
    };
    if start + 9 > 64 {
        return false; // reads magicints[73]
    }
    if mindiff <= 8192 {
        return true;
    }
    // No run can start: no consecutive pair is closer than the largest "small" size.
    let largest = XTC_MAGICINTS[(start + 8).min(63)] / 2;
    ints.windows(2).all(|w| (0..3).any(|d| (w[0][d] - w[1][d]).abs() >= largest))
}

/// `xdr3dfcoord` in encoding mode: the bytes of one coordinate block.
///
/// # Errors
/// [`GmxError::Api`] for inputs on which GROMACS aborts or has undefined behaviour
/// (unknown magic number, too many atoms for the magic number, coordinates that do not
/// fit, extents of 2^30 or more, far-apart atoms that make an `int` expression overflow).
pub fn xdr3dfcoord_encode(x: &[RVec], precision: f32, magic: i32) -> GmxResult<Vec<u8>> {
    if !XTC_MAGICS.contains(&magic) {
        return Err(api("magic number must be 1995 or 2023 (release assertion)"));
    }
    let natoms = c_int::try_from(x.len()).map_err(|_| api("too many atoms"))?;
    if x.len() > XTC_1995_MAX_NATOMS && magic != 2023 {
        return Err(api("too many atoms for the 1995 format (release assertion)"));
    }
    if !xtc_encode_is_defined(x, precision) {
        return Err(api("xdr3dfcoord is undefined for these coordinates"));
    }
    let mut out = vec![0u8; 128 + 20 * x.len()];
    let mut len = 0usize;
    // SAFETY: `x` holds `natoms` vectors of three floats; the shim writes at most
    // `out.len()` bytes; the checks above exclude the inputs on which GROMACS aborts.
    let rc = unsafe {
        ffi::gmxo_xdr3dfcoord_encode(
            x.as_ptr().cast(),
            natoms,
            precision,
            magic,
            out.as_mut_ptr(),
            out.len(),
            &raw mut len,
        )
    };
    if !xdr_status(rc, "xdr3dfcoord (encode)")? {
        return Err(GmxError::Internal("GROMACS reported failure while encoding".to_owned()));
    }
    out.truncate(len);
    Ok(out)
}

/// What `xdr3dfcoord` returned in decoding mode.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedCoords {
    /// The coordinates.
    pub x: Vec<RVec>,
    /// The precision stored in the stream (`-1` for an uncompressed frame).
    pub precision: f32,
    /// Bytes of the stream that GROMACS consumed.
    pub consumed: usize,
}

/// `xdr3dfcoord` in decoding mode on `stream`, expecting `natoms` atoms.
///
/// # Safety
/// `stream` must begin with a coordinate block that GROMACS wrote (through
/// [`xdr3dfcoord_encode`] or in a trajectory file). GROMACS does not validate the
/// block: for corrupted data it reads and writes outside its buffers.
///
/// # Errors
/// [`GmxError::Api`] for an unknown magic number, or if the block does not start with
/// `natoms`; [`GmxError::FileIo`] if GROMACS reports failure.
pub unsafe fn xdr3dfcoord_decode(
    stream: &[u8],
    natoms: usize,
    magic: i32,
) -> GmxResult<DecodedCoords> {
    if !XTC_MAGICS.contains(&magic) {
        return Err(api("magic number must be 1995 or 2023 (release assertion)"));
    }
    let n = c_int::try_from(natoms).map_err(|_| api("too many atoms"))?;
    if stream.len() < 4 || stream[..4] != n.to_be_bytes() {
        return Err(api("the block does not start with the expected atom count"));
    }
    let mut x = vec![[0.0f32; 3]; natoms];
    let mut precision = 0.0f32;
    let mut consumed = 0usize;
    // SAFETY: `x` has room for `natoms` atoms and the block is for `natoms` atoms; the
    // caller guarantees that GROMACS wrote it, so GROMACS stays inside its buffers.
    let rc = unsafe {
        ffi::gmxo_xdr3dfcoord_decode(
            stream.as_ptr(),
            stream.len(),
            n,
            magic,
            x.as_mut_ptr().cast(),
            &raw mut precision,
            &raw mut consumed,
        )
    };
    if !xdr_status(rc, "xdr3dfcoord (decode)")? {
        return Err(GmxError::FileIo("GROMACS reported failure while decoding".to_owned()));
    }
    Ok(DecodedCoords { x, precision, consumed })
}

/// Encode `x` with GROMACS and decode the result with GROMACS.
///
/// # Errors
/// As [`xdr3dfcoord_encode`].
pub fn xdr3dfcoord_roundtrip(
    x: &[RVec],
    precision: f32,
    magic: i32,
) -> GmxResult<(Vec<u8>, DecodedCoords)> {
    let bytes = xdr3dfcoord_encode(x, precision, magic)?;
    // SAFETY: GROMACS wrote `bytes` a moment ago, for `x.len()` atoms.
    let decoded = unsafe { xdr3dfcoord_decode(&bytes, x.len(), magic)? };
    Ok((bytes, decoded))
}

// ---------------------------------------------------------------------------
// XTC files.

/// A frame as GROMACS passes it to `write_xtc` or returns it from `read_next_xtc`.
#[derive(Debug, Clone, PartialEq)]
pub struct OracleXtcFrame {
    /// MD step.
    pub step: i64,
    /// Time in ps.
    pub time: f32,
    /// Box.
    pub box_: Matrix3,
    /// Coordinates.
    pub x: Vec<RVec>,
    /// Precision.
    pub precision: f32,
}

fn c_path(path: &std::path::Path) -> GmxResult<std::ffi::CString> {
    let s = path.to_str().ok_or_else(|| api("path must be UTF-8"))?;
    std::ffi::CString::new(s).map_err(|_| api("path must not contain NUL"))
}

/// `open_xtc(path, "w")`, `write_xtc` per frame, `close_xtc`.
///
/// # Errors
/// [`GmxError::Api`] if `path` exists (GROMACS would rename it to a backup), the frames
/// differ in size, or a frame is outside the defined range of `xdr3dfcoord`.
pub fn xtc_write_file(path: &std::path::Path, frames: &[OracleXtcFrame]) -> GmxResult<()> {
    if path.exists() {
        return Err(api("refusing to overwrite: GROMACS would make a backup"));
    }
    let natoms = frames.first().map_or(0, |f| f.x.len());
    if natoms > XTC_1995_MAX_NATOMS {
        return Err(api("too many atoms for this wrapper"));
    }
    let mut steps = Vec::new();
    let mut times = Vec::new();
    let mut boxes = Vec::new();
    let mut x = Vec::new();
    let mut precisions = Vec::new();
    for f in frames {
        if f.x.len() != natoms {
            return Err(api("all frames must have the same number of atoms"));
        }
        if !xtc_encode_is_defined(&f.x, f.precision) {
            return Err(api("xdr3dfcoord is undefined for these coordinates"));
        }
        steps.push(f.step);
        times.push(f.time);
        boxes.extend_from_slice(f.box_.as_flattened());
        x.extend_from_slice(f.x.as_flattened());
        precisions.push(f.precision);
    }
    let cpath = c_path(path)?;
    let nframes = c_int::try_from(frames.len()).map_err(|_| api("too many frames"))?;
    let natoms = c_int::try_from(natoms).map_err(|_| api("too many atoms"))?;
    let _guard = serial();
    // SAFETY: every array holds `nframes` entries (times 9 for boxes, times 3 natoms
    // for x); the path is NUL-terminated and does not exist; inputs are in the defined
    // range of xdr3dfcoord.
    let rc = unsafe {
        ffi::gmxo_xtc_write_file(
            cpath.as_ptr(),
            nframes,
            natoms,
            steps.as_ptr(),
            times.as_ptr(),
            boxes.as_ptr(),
            x.as_ptr(),
            precisions.as_ptr(),
        )
    };
    if !xdr_status(rc, "write_xtc")? {
        return Err(GmxError::FileIo("write_xtc reported failure".to_owned()));
    }
    Ok(())
}

/// `read_first_xtc` and `read_next_xtc` until the end of the file.
///
/// # Safety
/// `path` must be an XTC file written by GROMACS (or bitwise equal to one) in which
/// every frame has `natoms` atoms: GROMACS aborts the process on a wrong magic number
/// and writes out of bounds on corrupted coordinate data.
///
/// # Errors
/// [`GmxError::Api`] if the file does not exist or is not a whole number of frames by
/// its own headers; [`GmxError::FileIo`] if GROMACS reports failure.
pub unsafe fn xtc_read_file(
    path: &std::path::Path,
    natoms: usize,
    max_frames: usize,
) -> GmxResult<Vec<OracleXtcFrame>> {
    let bytes = std::fs::read(path).map_err(|e| api(&format!("cannot read file: {e}")))?;
    if bytes.len() < 8
        || !XTC_MAGICS.contains(&i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    {
        return Err(api("not an XTC file (GROMACS would abort)"));
    }
    let cpath = c_path(path)?;
    let n = c_int::try_from(natoms).map_err(|_| api("too many atoms"))?;
    let maxf = c_int::try_from(max_frames).map_err(|_| api("too many frames"))?;
    let mut steps = vec![0i64; max_frames];
    let mut times = vec![0f32; max_frames];
    let mut precisions = vec![0f32; max_frames];
    let mut boxes = vec![0f32; 9 * max_frames];
    let mut x = vec![0f32; 3 * natoms * max_frames];
    let mut nframes: c_int = 0;
    let _guard = serial();
    // SAFETY: the output arrays hold `max_frames` frames of `natoms` atoms; the caller
    // guarantees a well-formed file with that atom count.
    let rc = unsafe {
        ffi::gmxo_xtc_read_file(
            cpath.as_ptr(),
            n,
            maxf,
            steps.as_mut_ptr(),
            times.as_mut_ptr(),
            boxes.as_mut_ptr(),
            x.as_mut_ptr(),
            precisions.as_mut_ptr(),
            &raw mut nframes,
        )
    };
    if !xdr_status(rc, "read_xtc")? {
        return Err(GmxError::FileIo("GROMACS reported failure while reading".to_owned()));
    }
    let mut out = Vec::new();
    for f in 0..nframes as usize {
        let mut box_ = [[0.0f32; 3]; 3];
        box_.as_flattened_mut().copy_from_slice(&boxes[9 * f..9 * f + 9]);
        let xs = x[3 * natoms * f..3 * natoms * (f + 1)].as_chunks::<3>().0.to_vec();
        out.push(OracleXtcFrame {
            step: steps[f],
            time: times[f],
            box_,
            x: xs,
            precision: precisions[f],
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// TRR files.

/// A TRR frame as a mixed-precision GROMACS writes or returns it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OracleTrrFrame {
    /// MD step.
    pub step: i64,
    /// Time in ps.
    pub time: f32,
    /// Lambda.
    pub lambda: f32,
    /// True if the file stored this frame in double precision (reading only).
    pub double: bool,
    /// Box.
    pub box_: Option<Matrix3>,
    /// Coordinates.
    pub x: Option<Vec<RVec>>,
    /// Velocities.
    pub v: Option<Vec<RVec>>,
    /// Forces.
    pub f: Option<Vec<RVec>>,
}

fn flat_or_zero(v: Option<&Vec<RVec>>, natoms: usize, out: &mut Vec<f32>) -> GmxResult<()> {
    match v {
        Some(v) if v.len() == natoms => out.extend_from_slice(v.as_flattened()),
        Some(_) => return Err(api("vector count differs from natoms")),
        None => out.resize(out.len() + 3 * natoms, 0.0),
    }
    Ok(())
}

/// `gmx_trr_open(path, "w")`, `gmx_trr_write_frame` per frame, `gmx_trr_close`.
///
/// # Errors
/// [`GmxError::Api`] if `path` exists, a vector set has the wrong length, or a frame
/// has neither box nor vectors (GROMACS could not read it back).
pub fn trr_write_file(
    path: &std::path::Path,
    natoms: usize,
    frames: &[OracleTrrFrame],
) -> GmxResult<()> {
    if path.exists() {
        return Err(api("refusing to overwrite: GROMACS would make a backup"));
    }
    if natoms >= (u32::MAX / 3) as usize {
        return Err(api("too many atoms (release assertion)"));
    }
    for fr in frames {
        let vectors = fr.x.is_some() || fr.v.is_some() || fr.f.is_some();
        if fr.box_.is_none() && (!vectors || natoms == 0) {
            return Err(api(
                "GROMACS cannot determine the precision of this frame (fatal error or division by zero)",
            ));
        }
    }
    let (mut steps, mut times, mut lambdas, mut flags) = (vec![], vec![], vec![], vec![]);
    let (mut boxes, mut x, mut v, mut f) = (vec![], vec![], vec![], vec![]);
    for fr in frames {
        steps.push(fr.step);
        times.push(fr.time);
        lambdas.push(fr.lambda);
        flags.push(
            c_int::from(fr.box_.is_some())
                | (c_int::from(fr.x.is_some()) << 1)
                | (c_int::from(fr.v.is_some()) << 2)
                | (c_int::from(fr.f.is_some()) << 3),
        );
        boxes.extend_from_slice(fr.box_.unwrap_or_default().as_flattened());
        flat_or_zero(fr.x.as_ref(), natoms, &mut x)?;
        flat_or_zero(fr.v.as_ref(), natoms, &mut v)?;
        flat_or_zero(fr.f.as_ref(), natoms, &mut f)?;
    }
    let cpath = c_path(path)?;
    let nframes = c_int::try_from(frames.len()).map_err(|_| api("too many frames"))?;
    let n = c_int::try_from(natoms).map_err(|_| api("too many atoms"))?;
    let _guard = serial();
    // SAFETY: all arrays hold `nframes` entries of the stated shapes; the path is
    // NUL-terminated and new.
    let rc = unsafe {
        ffi::gmxo_trr_write_file(
            cpath.as_ptr(),
            nframes,
            n,
            steps.as_ptr(),
            times.as_ptr(),
            lambdas.as_ptr(),
            flags.as_ptr(),
            boxes.as_ptr(),
            x.as_ptr(),
            v.as_ptr(),
            f.as_ptr(),
        )
    };
    if !xdr_status(rc, "gmx_trr_write_frame")? {
        return Err(GmxError::FileIo("gmx_trr_write_frame reported failure".to_owned()));
    }
    Ok(())
}

/// `gmx_trr_read_frame_header` and `gmx_trr_read_frame_data` until the end of the file.
///
/// # Safety
/// `path` must be a well-formed TRR file in which every frame has `natoms` atoms and
/// no legacy blocks: GROMACS aborts the process on a wrong magic number or legacy
/// content and reads `natoms` vectors whatever the sizes say.
///
/// # Errors
/// [`GmxError::Api`] if the file cannot be read or does not start with the TRR magic
/// number; [`GmxError::FileIo`] if GROMACS reports failure.
pub unsafe fn trr_read_file(
    path: &std::path::Path,
    natoms: usize,
    max_frames: usize,
) -> GmxResult<Vec<OracleTrrFrame>> {
    let bytes = std::fs::read(path).map_err(|e| api(&format!("cannot read file: {e}")))?;
    if bytes.len() < 4 || bytes[..4] != 1993_i32.to_be_bytes() {
        return Err(api("not a TRR file (GROMACS would abort)"));
    }
    let cpath = c_path(path)?;
    let n = c_int::try_from(natoms).map_err(|_| api("too many atoms"))?;
    let maxf = c_int::try_from(max_frames).map_err(|_| api("too many frames"))?;
    let mut steps = vec![0i64; max_frames];
    let mut times = vec![0f32; max_frames];
    let mut lambdas = vec![0f32; max_frames];
    let mut flags = vec![0 as c_int; max_frames];
    let mut is_double = vec![0 as c_int; max_frames];
    let mut boxes = vec![0f32; 9 * max_frames];
    let mut x = vec![0f32; 3 * natoms * max_frames];
    let mut v = x.clone();
    let mut f = x.clone();
    let mut nframes: c_int = 0;
    let _guard = serial();
    // SAFETY: the output arrays hold `max_frames` frames of `natoms` atoms; the caller
    // guarantees a well-formed file with that atom count.
    let rc = unsafe {
        ffi::gmxo_trr_read_file(
            cpath.as_ptr(),
            n,
            maxf,
            steps.as_mut_ptr(),
            times.as_mut_ptr(),
            lambdas.as_mut_ptr(),
            flags.as_mut_ptr(),
            is_double.as_mut_ptr(),
            boxes.as_mut_ptr(),
            x.as_mut_ptr(),
            v.as_mut_ptr(),
            f.as_mut_ptr(),
            &raw mut nframes,
        )
    };
    if !xdr_status(rc, "gmx_trr_read_frame")? {
        return Err(GmxError::FileIo("GROMACS reported failure while reading".to_owned()));
    }
    let take = |src: &[f32], i: usize, present: bool| {
        present.then(|| src[3 * natoms * i..3 * natoms * (i + 1)].as_chunks::<3>().0.to_vec())
    };
    let mut out = Vec::new();
    for i in 0..nframes as usize {
        let box_ = (flags[i] & 1 != 0).then(|| {
            let mut b = [[0.0f32; 3]; 3];
            b.as_flattened_mut().copy_from_slice(&boxes[9 * i..9 * i + 9]);
            b
        });
        out.push(OracleTrrFrame {
            step: steps[i],
            time: times[i],
            lambda: lambdas[i],
            double: is_double[i] != 0,
            box_,
            x: take(&x, i, flags[i] & 2 != 0),
            v: take(&v, i, flags[i] & 4 != 0),
            f: take(&f, i, flags[i] & 8 != 0),
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// GRO files.

/// A structure as `gmx_gro_read_conf` returns it or `write_conf_p` takes it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OracleConf {
    /// Title.
    pub title: String,
    /// Residue number of each atom's residue.
    pub resnr: Vec<i32>,
    /// Residue index of each atom.
    pub resind: Vec<i32>,
    /// Residue name of each atom's residue.
    pub resnames: Vec<String>,
    /// Atom names.
    pub names: Vec<String>,
    /// Coordinates.
    pub x: Vec<RVec>,
    /// Velocities (zeros if the file had none; `None` when writing without).
    pub v: Option<Vec<RVec>>,
    /// Box.
    pub box_: Matrix3,
    /// Number of residues.
    pub nres: i32,
}

fn cells8(names: &[String]) -> GmxResult<Vec<std::ffi::c_char>> {
    let mut out = vec![0 as std::ffi::c_char; 8 * names.len()];
    for (i, n) in names.iter().enumerate() {
        let b = n.as_bytes();
        if b.len() > 7 || b.contains(&0) {
            return Err(api("names are limited to 7 bytes without NUL"));
        }
        for (k, c) in b.iter().enumerate() {
            out[8 * i + k] = *c as std::ffi::c_char;
        }
    }
    Ok(out)
}

fn from_cells8(cells: &[std::ffi::c_char]) -> Vec<String> {
    cells
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| {
            let bytes: Vec<u8> = c.iter().take_while(|b| **b != 0).map(|b| *b as u8).collect();
            String::from_utf8_lossy(&bytes).into_owned()
        })
        .collect()
}

/// `gmx_gro_read_conf` on the first frame of a `.gro` file.
///
/// # Safety
/// The file must be a well-formed GRO file with at least one frame: GROMACS aborts the
/// process on malformed input. Residue and atom names must be shorter than 8 bytes.
///
/// # Errors
/// [`GmxError::Api`] if the file cannot be read.
pub unsafe fn gro_read(path: &std::path::Path) -> GmxResult<OracleConf> {
    if !path.is_file() {
        return Err(api("no such file (GROMACS would abort)"));
    }
    let cpath = c_path(path)?;
    let _guard = serial();
    // SAFETY: the caller guarantees a well-formed file.
    let n = unsafe { ffi::gmxo_gro_natoms(cpath.as_ptr()) };
    let natoms = usize::try_from(n).map_err(|_| api("cannot read the atom count"))?;
    let mut title = vec![0 as std::ffi::c_char; 4200];
    let mut resnr = vec![0 as c_int; natoms];
    let mut resind = vec![0 as c_int; natoms];
    let mut resnames = vec![0 as std::ffi::c_char; 8 * natoms];
    let mut names = vec![0 as std::ffi::c_char; 8 * natoms];
    let mut x = vec![[0f32; 3]; natoms];
    let mut v = vec![[0f32; 3]; natoms];
    let mut box_ = [[0f32; 3]; 3];
    let mut nres: c_int = 0;
    // SAFETY: all arrays hold `natoms` entries as the shim expects; the caller
    // guarantees a well-formed file.
    let rc = unsafe {
        ffi::gmxo_gro_read(
            cpath.as_ptr(),
            n,
            title.as_mut_ptr(),
            title.len(),
            resnr.as_mut_ptr(),
            resind.as_mut_ptr(),
            resnames.as_mut_ptr(),
            names.as_mut_ptr(),
            x.as_mut_ptr().cast(),
            v.as_mut_ptr().cast(),
            box_.as_mut_ptr().cast(),
            &raw mut nres,
        )
    };
    if !xdr_status(rc, "gmx_gro_read_conf")? {
        return Err(GmxError::FileIo("gmx_gro_read_conf failed".to_owned()));
    }
    let title_bytes: Vec<u8> = title.iter().take_while(|b| **b != 0).map(|b| *b as u8).collect();
    Ok(OracleConf {
        title: String::from_utf8_lossy(&title_bytes).into_owned(),
        resnr,
        resind,
        resnames: from_cells8(&resnames),
        names: from_cells8(&names),
        x,
        v: Some(v),
        box_,
        nres,
    })
}

/// `write_conf_p` to a new file.
///
/// # Errors
/// [`GmxError::Api`] if `path` exists, the title is empty (GROMACS writes a random
/// quotation) or contains NUL, the arrays differ in length, a residue index is out of
/// order, or a name is too long for the shim.
pub fn gro_write(path: &std::path::Path, conf: &OracleConf) -> GmxResult<()> {
    if path.exists() {
        return Err(api("refusing to overwrite: GROMACS would make a backup"));
    }
    let n = conf.x.len();
    if conf.title.is_empty() {
        return Err(api("empty title: GROMACS writes a random quotation"));
    }
    if [conf.resnr.len(), conf.resind.len(), conf.resnames.len(), conf.names.len()]
        .iter()
        .any(|l| *l != n)
        || conf.v.as_ref().is_some_and(|v| v.len() != n)
    {
        return Err(api("arrays differ in length"));
    }
    let mut last = -1;
    for r in &conf.resind {
        if *r != last && *r != last + 1 {
            return Err(api("residue indices must start at 0 and rise by at most one"));
        }
        last = *r;
    }
    let title = std::ffi::CString::new(conf.title.as_str()).map_err(|_| api("NUL in title"))?;
    let resnames = cells8(&conf.resnames)?;
    let names = cells8(&conf.names)?;
    let cpath = c_path(path)?;
    let natoms = c_int::try_from(n).map_err(|_| api("too many atoms"))?;
    let _guard = serial();
    // SAFETY: all arrays hold `natoms` entries (names in cells of 8 bytes, each
    // NUL-terminated); residue indices are within 0..natoms; `v` is null or holds
    // `natoms` vectors.
    let rc = unsafe {
        ffi::gmxo_gro_write(
            cpath.as_ptr(),
            title.as_ptr(),
            natoms,
            conf.resnr.as_ptr(),
            conf.resind.as_ptr(),
            resnames.as_ptr(),
            names.as_ptr(),
            conf.x.as_ptr().cast(),
            conf.v.as_ref().map_or(std::ptr::null(), |v| v.as_ptr().cast()),
            conf.box_.as_ptr().cast(),
        )
    };
    if !xdr_status(rc, "write_conf_p")? {
        return Err(GmxError::FileIo("write_conf_p failed".to_owned()));
    }
    Ok(())
}

/// Fetches the dump the shim made last; `size` is what the dumping call returned.
fn take_dump(size: i64, what: &str) -> GmxResult<Vec<u8>> {
    let n =
        usize::try_from(size).map_err(|_| GmxError::FileIo(format!("{what} failed in GROMACS")))?;
    let mut buf = vec![0u8; n];
    // SAFETY: `buf` holds `n` bytes, the size the shim reported for its dump.
    let copied = unsafe { ffi::gmxo_out_copy(buf.as_mut_ptr().cast(), n) };
    if copied != size {
        return Err(api("the shim's dump changed size"));
    }
    Ok(buf)
}

/// The table `interaction_function` as a canonical dump: the count, then per function
/// name, long name, atom count, A and B parameter counts, category flags and
/// `IS_RESTRAINT_TYPE`. Integers are native 32-bit, strings a length and the bytes.
///
/// # Errors
/// [`GmxError::Api`] if the shim misbehaves.
pub fn ifunc_dump() -> GmxResult<Vec<u8>> {
    let _guard = serial();
    // SAFETY: no arguments; the shim fills its own buffer.
    let size = unsafe { ffi::gmxo_ifunc_dump() };
    take_dump(size, "the interaction function dump")
}

/// `read_tpx_state` as a canonical dump of everything read (see the shim for the item
/// order); with `with_ir` false the simulation parameters are not read.
///
/// # Safety
/// The file must be a run input file GROMACS reads without a fatal error: a damaged
/// file makes GROMACS abort the process or read out of bounds.
///
/// # Errors
/// [`GmxError::Api`] if the file does not exist, [`GmxError::FileIo`] if GROMACS threw.
pub unsafe fn tpr_dump(path: &std::path::Path, with_ir: bool) -> GmxResult<Vec<u8>> {
    if !path.is_file() {
        return Err(api("no such file (GROMACS would abort)"));
    }
    let cpath = c_path(path)?;
    let _guard = serial();
    // SAFETY: a NUL-terminated path; the caller guarantees a well-formed file.
    let size = unsafe { ffi::gmxo_tpr_dump(cpath.as_ptr(), c_int::from(with_ir)) };
    take_dump(size, "read_tpx_state")
}

/// Reads `input` with `read_tpx_state` and writes it to `output` with `write_tpx_state`.
///
/// # Safety
/// As [`tpr_dump`].
///
/// # Errors
/// [`GmxError::Api`] if the file does not exist or GROMACS threw.
pub unsafe fn tpr_rewrite(input: &std::path::Path, output: &std::path::Path) -> GmxResult<()> {
    if !input.is_file() {
        return Err(api("no such file (GROMACS would abort)"));
    }
    let (input, output) = (c_path(input)?, c_path(output)?);
    let _guard = serial();
    // SAFETY: NUL-terminated paths; the caller guarantees a well-formed file.
    match unsafe { ffi::gmxo_tpr_rewrite(input.as_ptr(), output.as_ptr()) } {
        0 => Ok(()),
        _ => Err(api("write_tpx_state failed")),
    }
}

/// What `calculateSimpleBond` returned and accumulated.
#[derive(Debug, Clone, PartialEq)]
pub struct BondedOut {
    /// The returned potential energy.
    pub energy: f32,
    /// dV/dλ after the call.
    pub dvdl: f32,
    /// Forces after the call (the initial forces plus the interactions).
    pub f: Vec<RVec>,
    /// Shift forces (45 vectors), zero before the call.
    pub fshift: Vec<RVec>,
}

/// Function types whose upstream kernel is a plain bond, angle or dihedral kernel that
/// needs no table and no restraint data.
const SIMPLE_BONDED: [(i32, usize); 29] = [
    (0, 2),
    (1, 2),
    (2, 2),
    (3, 2),
    (5, 2),
    (6, 2),
    (9, 2),
    (10, 3),
    (11, 3),
    (13, 3),
    (14, 3),
    (15, 3),
    (16, 3),
    (12, 3),
    (17, 3),
    (21, 4),
    (22, 4),
    (19, 4),
    (20, 4),
    (23, 4),
    (24, 4),
    (25, 4),
    (48, 2),
    (49, 5),
    (50, 4),
    (51, 2),
    (58, 4),
    (59, 2),
    (60, 4),
];

/// `calculateSimpleBond` for one function type (by its number) and one interaction list
/// `type, atoms…`; `iparam_cells` are the images of `t_iparams`. `flavor`: 1 forces only,
/// 2 forces, virial and energy, 3 forces and energy. `pbc`: `None` passes a null pointer.
///
/// # Errors
/// [`GmxError::Api`] for a function type outside the supported set, a list that does not
/// fit the arrays or a non-finite box; [`GmxError::SimulationInstability`] for a FENE bond
/// beyond its maximum length (GROMACS would exit).
#[allow(clippy::too_many_arguments)]
pub fn bonded(
    ftype: i32,
    iatoms: &[i32],
    iparam_cells: &[[u32; 12]],
    x: &[RVec],
    charge: &[f32],
    f0: &[RVec],
    pbc: Option<(PbcType, &Matrix3)>,
    lambda: f32,
    dvdl0: f32,
    flavor: i32,
) -> GmxResult<BondedOut> {
    let _serial = serial();
    let api = |m: &str| GmxError::Api(m.to_owned());
    // The function type with its number of atoms (NRAL).
    let Some(&(_, nral)) = SIMPLE_BONDED.iter().find(|k| k.0 == ftype) else {
        return Err(api("function type without a simple bonded kernel"));
    };
    let stride = nral + 1;
    if !iatoms.len().is_multiple_of(stride) || x.len() != f0.len() || x.len() != charge.len() {
        return Err(api("inconsistent array lengths"));
    }
    // Water polarization exits when the types of a list differ.
    if ftype == 49 && iatoms.chunks_exact(stride).any(|e| e[0] != iatoms[0]) {
        return Err(api("water polarization needs one type"));
    }
    for e in iatoms.chunks_exact(stride) {
        if e[0] < 0 || e[0] as usize >= iparam_cells.len() {
            return Err(api("interaction type out of range"));
        }
        if e[1..].iter().any(|&a| a < 0 || a as usize >= x.len()) {
            return Err(api("atom index out of range"));
        }
    }
    if !(1..=3).contains(&flavor) {
        return Err(api("unknown kernel flavour"));
    }
    let (pbc_type, b) = match pbc {
        Some((t, b)) => {
            // Runs the precondition checks of set_pbc.
            set_pbc(t, None, false, b)?;
            (t as c_int, *b)
        }
        None => (-1, [[0.0; 3]; 3]),
    };
    let n = |v: usize| c_int::try_from(v).map_err(|_| api("too many entries"));
    let mut f = f0.to_vec();
    let mut fshift = vec![[0.0f32; 3]; 45];
    let mut dvdl = dvdl0;
    let mut energy = 0.0f32;
    // SAFETY: every pointer refers to a live buffer of the length passed with it: `iatoms`
    // has `iatoms.len()` ints, `iparam_cells` has 12 u32 per type, `x`, `charge` and `f`
    // have `x.len()` entries, `fshift` has 45 shift vectors (the shim calls the kernel on a copy with guard
    // vectors on both sides, because the kernel can index outside the 45), `b` nine
    // floats. All type and atom indices were checked above, the function type has a kernel
    // that uses none of the null pointers, and the two inputs on which a kernel would
    // exit are screened: FENE bonds in the shim, mixed water-polarization types above.
    let rc = unsafe {
        ffi::gmxo_bonded(
            ftype,
            n(iatoms.len())?,
            iatoms.as_ptr(),
            iparam_cells.as_ptr().cast(),
            n(iparam_cells.len())?,
            x.as_ptr().cast(),
            charge.as_ptr(),
            f.as_mut_ptr().cast(),
            n(x.len())?,
            fshift.as_mut_ptr().cast(),
            pbc_type,
            box_ptr(&b),
            lambda,
            &raw mut dvdl,
            flavor,
            &raw mut energy,
        )
    };
    match rc {
        0 => Ok(BondedOut { energy, dvdl, f, fshift }),
        -3 => Err(GmxError::SimulationInstability("FENE bond beyond its maximum length".into())),
        -4 => Err(GmxError::InvalidInput("shift force written outside the shift vectors".into())),
        _ => Err(api("calculateSimpleBond failed in GROMACS")),
    }
}

/// What `csettle` produced.
#[derive(Debug, Clone, PartialEq)]
pub struct SettleOut {
    /// Constrained positions.
    pub xprime: Vec<RVec>,
    /// Corrected velocities, when velocities were given.
    pub v: Option<Vec<RVec>>,
    /// The virial tensor after the call.
    pub vir: Matrix3,
    /// `bErrorHasOccurred`.
    pub error: bool,
    /// Mass-weighted parameters: 13 scalars in the order of `SettleParameters`, then the
    /// 3×3 matrix.
    pub params_mass_weighted: [f32; 22],
    /// The same for unit masses.
    pub params_all_masses1: [f32; 22],
}

/// Checks a SETTLE set-up the reference can run without exiting or throwing: a list of
/// whole entries with atoms in range, positive finite masses and distances with
/// `d_hh < 2 d_oh`, equal hydrogen masses in the first water.
fn check_settle(
    d_oh: f32,
    d_hh: f32,
    iatoms: &[i32],
    natoms: usize,
    masses: &[f32],
    invmasses: &[f32],
    pbc: Option<(PbcType, &Matrix3)>,
) -> GmxResult<(c_int, Matrix3)> {
    let api = |m: &str| GmxError::Api(m.to_owned());
    if iatoms.is_empty() || !iatoms.len().is_multiple_of(4) {
        return Err(api("SETTLE list must hold whole, and at least one, entries"));
    }
    if masses.len() != natoms || invmasses.len() != natoms {
        return Err(api("inconsistent array lengths"));
    }
    if iatoms.chunks_exact(4).any(|e| e[1..].iter().any(|&a| a < 0 || a as usize >= natoms)) {
        return Err(api("atom index out of range"));
    }
    let ok = |v: f32| v.is_finite() && v > 0.0;
    if !(ok(d_oh) && ok(d_hh) && d_hh < 2.0 * d_oh)
        || !masses.iter().chain(invmasses).all(|&m| ok(m))
    {
        return Err(api("masses and distances must be positive and finite"));
    }
    if masses[iatoms[2] as usize] != masses[iatoms[3] as usize] {
        return Err(api("hydrogen masses differ"));
    }
    match pbc {
        Some((t, b)) => {
            set_pbc(t, None, false, b)?;
            Ok((t as c_int, *b))
        }
        None => Ok((-1, [[0.0; 3]; 3])),
    }
}

/// `csettle` on the scalar path for the waters of `iatoms` (`type, O, H, H` each).
///
/// # Errors
/// [`GmxError::Api`] for a set-up the reference cannot run (see the checks in the source).
#[allow(clippy::too_many_arguments)]
pub fn settle(
    d_oh: f32,
    d_hh: f32,
    iatoms: &[i32],
    masses: &[f32],
    invmasses: &[f32],
    num_home_atoms: usize,
    pbc: Option<(PbcType, &Matrix3)>,
    x: &[RVec],
    xprime: &[RVec],
    invdt: f32,
    v: Option<&[RVec]>,
    vir: Option<Matrix3>,
) -> GmxResult<SettleOut> {
    let _serial = serial();
    let api = |m: &str| GmxError::Api(m.to_owned());
    let natoms = x.len();
    if xprime.len() != natoms || v.is_some_and(|v| v.len() != natoms) {
        return Err(api("inconsistent array lengths"));
    }
    let (pbc_type, b) = check_settle(d_oh, d_hh, iatoms, natoms, masses, invmasses, pbc)?;
    let n = |v: usize| c_int::try_from(v).map_err(|_| api("too many entries"));
    let mut xp = xprime.to_vec();
    let mut vv = v.map(<[RVec]>::to_vec);
    let mut tensor = vir.unwrap_or([[0.0; 3]; 3]);
    let mut params = [0.0f32; 44];
    // SAFETY: all arrays hold `natoms` entries (checked above), `iatoms` holds whole
    // entries with atom indices below `natoms`, `tensor` nine floats, `params` 44, `b`
    // nine. `check_settle` rules out the inputs on which the reference exits (a matrix
    // that cannot be inverted) or throws (unequal hydrogen masses). The velocity pointer
    // is null or a buffer of `natoms` vectors.
    let rc = unsafe {
        ffi::gmxo_settle(
            d_oh,
            d_hh,
            n(iatoms.len() / 4)?,
            iatoms.as_ptr(),
            n(natoms)?,
            masses.as_ptr(),
            invmasses.as_ptr(),
            n(num_home_atoms)?,
            pbc_type,
            box_ptr(&b),
            x.as_ptr().cast(),
            xp.as_mut_ptr().cast(),
            invdt,
            vv.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr().cast()),
            c_int::from(vir.is_some()),
            tensor.as_mut_ptr().cast(),
            params.as_mut_ptr(),
        )
    };
    if rc < 0 {
        return Err(api("csettle failed in GROMACS"));
    }
    let mut mw = [0.0f32; 22];
    let mut m1 = [0.0f32; 22];
    mw.copy_from_slice(&params[..22]);
    m1.copy_from_slice(&params[22..]);
    Ok(SettleOut {
        xprime: xp,
        v: vv,
        vir: tensor,
        error: rc == 1,
        params_mass_weighted: mw,
        params_all_masses1: m1,
    })
}

/// `settle_proj`: returns the corrected derivative and the virial tensor after the call.
/// `derp0` is the array the correction is subtracted from.
///
/// # Errors
/// As [`settle`].
#[allow(clippy::too_many_arguments)]
pub fn settle_proj(
    d_oh: f32,
    d_hh: f32,
    iatoms: &[i32],
    masses: &[f32],
    invmasses: &[f32],
    for_force: bool,
    pbc: Option<(PbcType, &Matrix3)>,
    x: &[RVec],
    der: &[RVec],
    derp0: &[RVec],
    calcvir_atom_end: usize,
    vir: Matrix3,
) -> GmxResult<(Vec<RVec>, Matrix3)> {
    let _serial = serial();
    let api = |m: &str| GmxError::Api(m.to_owned());
    let natoms = x.len();
    if der.len() != natoms || derp0.len() != natoms {
        return Err(api("inconsistent array lengths"));
    }
    let (pbc_type, b) = check_settle(d_oh, d_hh, iatoms, natoms, masses, invmasses, pbc)?;
    let n = |v: usize| c_int::try_from(v).map_err(|_| api("too many entries"));
    let mut derp = derp0.to_vec();
    let mut tensor = vir;
    // SAFETY: as in `settle`: every array holds `natoms` entries, the list holds whole
    // entries with indices in range, the tensor nine floats, and `check_settle` rules
    // out the inputs on which the reference exits or throws.
    let rc = unsafe {
        ffi::gmxo_settle_proj(
            d_oh,
            d_hh,
            n(iatoms.len() / 4)?,
            iatoms.as_ptr(),
            n(natoms)?,
            masses.as_ptr(),
            invmasses.as_ptr(),
            c_int::from(for_force),
            pbc_type,
            box_ptr(&b),
            x.as_ptr().cast(),
            der.as_ptr().cast(),
            derp.as_mut_ptr().cast(),
            n(calcvir_atom_end)?,
            tensor.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return Err(api("settle_proj failed in GROMACS"));
    }
    Ok((derp, tensor))
}

/// Input of [`update_md`], mirroring what `Update::update_coords` reads for
/// `integrator = md`.
#[derive(Debug, Clone)]
pub struct UpdateMdIn<'a> {
    /// Time step.
    pub dt: f32,
    /// Step number.
    pub step: i64,
    /// `TemperatureCoupling` as its integer (0 to 6).
    pub etc: i32,
    /// `PressureCoupling` as its integer (0 to 5).
    pub epc: i32,
    /// `nsttcouple`.
    pub nsttcouple: i32,
    /// `nstpcouple`.
    pub nstpcouple: i32,
    /// `tcstat[].lambda`, one per temperature coupling group (at least one).
    pub lambda: &'a [f32],
    /// Nosé-Hoover velocities, one per group.
    pub nh_vxi: &'a [f64],
    /// Group of every atom, or empty.
    pub tc_groups: &'a [u16],
    /// Group accelerations; `Some` selects constant acceleration.
    pub acceleration: Option<(&'a [RVec], &'a [u16])>,
    /// `(cos_accel, vcos)`; `Some` selects cosine acceleration, `cos_accel` must not be 0.
    pub cosine: Option<(f32, f32)>,
    /// Declares partially frozen atoms (selects the kernel with per-dimension masses).
    pub partially_frozen: bool,
    /// The box.
    pub box_: &'a Matrix3,
    /// Parrinello-Rahman matrix M.
    pub pr_m: &'a Matrix3,
    /// Inverse masses.
    pub inv_mass: &'a [f32],
    /// Inverse masses per dimension.
    pub inv_mass_per_dim: &'a [RVec],
}

/// The leap-frog update of the reference: returns `(xprime, v)`.
///
/// # Errors
/// [`GmxError::Api`] for inconsistent array lengths or group indices, enumeration values
/// outside their range, both kinds of acceleration at once, or a zero cosine amplitude.
pub fn update_md(
    p: &UpdateMdIn<'_>,
    x: &[RVec],
    v: &[RVec],
    f: &[RVec],
) -> GmxResult<(Vec<RVec>, Vec<RVec>)> {
    let _serial = serial();
    let api = |m: &str| GmxError::Api(m.to_owned());
    let n = x.len();
    let ngtc = p.lambda.len();
    if v.len() != n || f.len() != n || p.inv_mass.len() != n || p.inv_mass_per_dim.len() != n {
        return Err(api("inconsistent array lengths"));
    }
    if ngtc == 0 || p.nh_vxi.len() != ngtc || !(0..=6).contains(&p.etc) || !(0..=5).contains(&p.epc)
    {
        return Err(api("bad coupling set-up"));
    }
    let groups_ok = |g: &[u16], count: usize| {
        g.is_empty() || (g.len() == n && g.iter().all(|&i| usize::from(i) < count))
    };
    if !groups_ok(p.tc_groups, ngtc) || (p.tc_groups.is_empty() && ngtc > 1) {
        return Err(api("bad temperature coupling groups"));
    }
    let (accel_kind, ngacc, acc_ptr, cacc): (c_int, usize, *const f32, &[u16]) =
        match (p.acceleration, p.cosine) {
            (Some(_), Some(_)) => return Err(api("two kinds of acceleration")),
            (Some((a, g)), None) => {
                if a.is_empty() || !groups_ok(g, a.len()) {
                    return Err(api("bad acceleration groups"));
                }
                (1, a.len(), a.as_ptr().cast(), g)
            }
            (None, Some((cos_accel, _))) => {
                if cos_accel == 0.0 {
                    return Err(api("cosine acceleration of zero selects no acceleration"));
                }
                (2, 0, std::ptr::null(), &[])
            }
            (None, None) => (0, 0, std::ptr::null(), &[]),
        };
    let c = |v: usize| c_int::try_from(v).map_err(|_| api("too many entries"));
    let mut vv = v.to_vec();
    let mut xp = vec![[0.0f32; 3]; n];
    let (cos_accel, vcos) = p.cosine.unwrap_or((0.0, 0.0));
    let ptr16 = |g: &[u16]| if g.is_empty() { std::ptr::null() } else { g.as_ptr() };
    // SAFETY: every per-atom array holds `n` entries and every per-group array `ngtc`
    // (or `ngacc`) entries, checked above; group indices are in range; the matrices hold
    // nine floats; null group pointers mean "all atoms in group 0", which the shim maps
    // to empty views. The shim copies positions, velocities, forces and inverse masses
    // into padded buffers before the kernel, which may read whole SIMD registers.
    let rc = unsafe {
        ffi::gmxo_update_md(
            c(n)?,
            p.dt,
            p.step,
            p.etc,
            p.epc,
            p.nsttcouple,
            p.nstpcouple,
            c(ngtc)?,
            p.lambda.as_ptr(),
            p.nh_vxi.as_ptr(),
            ptr16(p.tc_groups),
            accel_kind,
            c(ngacc)?,
            acc_ptr,
            ptr16(cacc),
            cos_accel,
            vcos,
            c_int::from(p.partially_frozen),
            box_ptr(p.box_),
            box_ptr(p.pr_m),
            p.inv_mass.as_ptr(),
            p.inv_mass_per_dim.as_ptr().cast(),
            x.as_ptr().cast(),
            vv.as_mut_ptr().cast(),
            f.as_ptr().cast(),
            xp.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return Err(api("update_coords failed in GROMACS"));
    }
    Ok((xp, vv))
}

/// What the SIMD kernel of the reference's update does in this build: 0 no SIMD,
/// 1 a fused multiply-add, 2 a product and a sum.
#[must_use]
pub fn simd_update_kind() -> i32 {
    // SAFETY: no arguments, returns a compile-time constant of the shim.
    unsafe { ffi::gmxo_simd_update_kind() }
}

/// Input of [`shake`].
#[derive(Debug, Clone)]
pub struct ShakeIn<'a> {
    /// Constraints `type, i, j`.
    pub iatoms: &'a [i32],
    /// Constraint lengths `(dA, dB)` per type.
    pub lengths: &'a [(f32, f32)],
    /// Block boundaries in constraints, from 0 to the number of constraints.
    pub sblock: &'a [i32],
    /// Inverse masses.
    pub invmass: &'a [f32],
    /// `shake_tol`.
    pub shake_tol: f32,
    /// Free-energy perturbation on.
    pub fep: bool,
    /// `delta_t`.
    pub delta_t: f64,
    /// `bShakeSOR`.
    pub sor: bool,
    /// ω, δ, γ of the over-relaxation.
    pub sor_state: [f32; 3],
    /// Periodic boundary conditions, or none.
    pub pbc: Option<(PbcType, &'a Matrix3)>,
    /// λ.
    pub lambda: f32,
    /// dH/dλ before the call.
    pub dvdl: f32,
    /// 1/Δt.
    pub invdt: f32,
    /// Constrain velocities (RATTLE) instead of positions.
    pub velocities: bool,
}

/// What `constrain_shake` produced.
#[derive(Debug, Clone, PartialEq)]
pub struct ShakeOut {
    /// Whether SHAKE succeeded.
    pub ok: bool,
    /// The constrained array.
    pub prime: Vec<RVec>,
    /// Corrected velocities, when given.
    pub v: Option<Vec<RVec>>,
    /// The virial tensor after the call.
    pub vir: Matrix3,
    /// dH/dλ after the call.
    pub dvdl: f32,
    /// ω, δ, γ after the call.
    pub sor_state: [f32; 3],
    /// Lagrange multipliers.
    pub lagr: Vec<f32>,
}

/// `constrain_shake` of the reference.
///
/// # Errors
/// [`GmxError::Api`] for lists, blocks or arrays that do not fit together.
pub fn shake(
    p: &ShakeIn<'_>,
    x: &[RVec],
    prime: &[RVec],
    v: Option<&[RVec]>,
    vir: Option<Matrix3>,
) -> GmxResult<ShakeOut> {
    let _serial = serial();
    let api = |m: &str| GmxError::Api(m.to_owned());
    let n = x.len();
    let ncon = p.iatoms.len() / 3;
    if prime.len() != n
        || p.invmass.len() != n
        || v.is_some_and(|v| v.len() != n)
        || !p.iatoms.len().is_multiple_of(3)
    {
        return Err(api("inconsistent array lengths"));
    }
    if p.iatoms.chunks_exact(3).any(|e| {
        e[0] < 0
            || e[0] as usize >= p.lengths.len()
            || e[1..].iter().any(|&a| a < 0 || a as usize >= n)
    }) {
        return Err(api("constraint type or atom out of range"));
    }
    if p.sblock.len() < 2
        || p.sblock[0] != 0
        || p.sblock.windows(2).any(|w| w[0] > w[1])
        || p.sblock.last().is_some_and(|&l| l as usize != ncon)
    {
        return Err(api("bad block boundaries"));
    }
    let (pbc_type, b) = match p.pbc {
        Some((t, b)) => {
            set_pbc(t, None, false, b)?;
            (t as c_int, *b)
        }
        None => (-1, [[0.0; 3]; 3]),
    };
    let c = |v: usize| c_int::try_from(v).map_err(|_| api("too many entries"));
    let d_a: Vec<f32> = p.lengths.iter().map(|l| l.0).collect();
    let d_b: Vec<f32> = p.lengths.iter().map(|l| l.1).collect();
    let mut out_prime = prime.to_vec();
    let mut vv = v.map(<[RVec]>::to_vec);
    let mut tensor = vir.unwrap_or([[0.0; 3]; 3]);
    let mut sor_state = p.sor_state;
    let mut dvdl = p.dvdl;
    let mut lagr = vec![0.0f32; ncon];
    // SAFETY: per-atom arrays hold `n` entries, the list whole entries with types below
    // `lengths.len()` and atoms below `n`, the block boundaries are non-decreasing from
    // 0 to `ncon` (all checked above); `lagr` holds `ncon` floats, `sor_state` three,
    // the tensor nine. The velocity pointer is null or `n` vectors. No path of
    // `constrain_shake` exits for these inputs.
    let rc = unsafe {
        ffi::gmxo_shake(
            c(ncon)?,
            p.iatoms.as_ptr(),
            c(p.lengths.len())?,
            d_a.as_ptr(),
            d_b.as_ptr(),
            c(p.sblock.len() - 1)?,
            p.sblock.as_ptr(),
            c(n)?,
            p.invmass.as_ptr(),
            p.shake_tol,
            c_int::from(p.fep),
            p.delta_t,
            c_int::from(p.sor),
            sor_state.as_mut_ptr(),
            pbc_type,
            box_ptr(&b),
            x.as_ptr().cast(),
            out_prime.as_mut_ptr().cast(),
            p.lambda,
            &mut dvdl,
            p.invdt,
            vv.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr().cast()),
            c_int::from(vir.is_some()),
            tensor.as_mut_ptr().cast(),
            c_int::from(p.velocities),
            lagr.as_mut_ptr(),
        )
    };
    if rc < 0 {
        return Err(api("constrain_shake failed in GROMACS"));
    }
    Ok(ShakeOut { ok: rc == 1, prime: out_prime, v: vv, vir: tensor, dvdl, sor_state, lagr })
}
