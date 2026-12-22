// SPDX-License-Identifier: LGPL-2.1-or-later
//! Raw declarations of the shim's C ABI (`shim/gmxo_shim.cpp`). Keep the two in step.
#![allow(missing_docs)]

use std::ffi::{c_char, c_int, c_uint};

pub(crate) const MAX_NTRICVEC: usize = 12;

/// Flat copy of `t_pbc`, as filled by the shim.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GmxoPbc {
    pub(crate) pbc_type: i32,
    pub(crate) ndim_epbc: i32,
    pub(crate) pbc_type_dx: i32,
    pub(crate) dim: i32,
    pub(crate) box_: [f32; 9],
    pub(crate) fbox_diag: [f32; 3],
    pub(crate) hbox_diag: [f32; 3],
    pub(crate) mhbox_diag: [f32; 3],
    pub(crate) max_cutoff2: f32,
    pub(crate) ntric_vec: i32,
    pub(crate) tric_shift: [i32; 3 * MAX_NTRICVEC],
    pub(crate) tric_vec: [f32; 3 * MAX_NTRICVEC],
}

unsafe extern "C" {
    pub(crate) fn gmxo_version() -> *const c_char;
    pub(crate) fn gmxo_is_double() -> c_int;
    pub(crate) fn gmxo_threefry(
        rounds: c_uint,
        bits: c_uint,
        k0: u64,
        k1: u64,
        c0: u64,
        c1: u64,
        discard: u64,
        out: *mut u64,
        n: usize,
        produced: *mut usize,
    ) -> c_int;
    pub(crate) fn gmxo_uniform_real_f32(
        k0: u64,
        k1: u64,
        a: f32,
        b: f32,
        out: *mut f32,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_uniform_real_f64(
        k0: u64,
        k1: u64,
        a: f64,
        b: f64,
        out: *mut f64,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_normal_f32(
        k0: u64,
        k1: u64,
        mean: f32,
        stddev: f32,
        out: *mut f32,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_normal_f64(
        k0: u64,
        k1: u64,
        mean: f64,
        stddev: f64,
        out: *mut f64,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_gamma_f32(
        k0: u64,
        k1: u64,
        alpha: f32,
        theta: f32,
        out: *mut f32,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_tabulated_normal_f32(
        k0: u64,
        k1: u64,
        mean: f32,
        stddev: f32,
        out: *mut f32,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_uniform_int_i32(
        k0: u64,
        k1: u64,
        a: i32,
        b: i32,
        out: *mut i32,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_uniform_int_i64(
        k0: u64,
        k1: u64,
        a: i64,
        b: i64,
        out: *mut i64,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_uniform_int_u32(
        k0: u64,
        k1: u64,
        a: u32,
        b: u32,
        out: *mut u32,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_uniform_int_u64(
        k0: u64,
        k1: u64,
        a: u64,
        b: u64,
        out: *mut u64,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_canonical_f32(
        k0: u64,
        k1: u64,
        bits: c_uint,
        out: *mut f32,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_canonical_f64(
        k0: u64,
        k1: u64,
        bits: c_uint,
        out: *mut f64,
        n: usize,
    ) -> c_int;
    pub(crate) fn gmxo_random_domains(out10: *mut u64);
    pub(crate) fn gmxo_units(out: *mut f64);

    pub(crate) fn gmxo_set_pbc(
        pbc_type: c_int,
        cells: *const c_int,
        single_dir: c_int,
        box9: *const f32,
        out: *mut GmxoPbc,
    ) -> c_int;
    pub(crate) fn gmxo_pbc_dx(
        pbc_type: c_int,
        cells: *const c_int,
        single_dir: c_int,
        box9: *const f32,
        x1: *const f32,
        x2: *const f32,
        n: usize,
        dx: *mut f32,
    );
    pub(crate) fn gmxo_pbc_dx_d(
        pbc_type: c_int,
        cells: *const c_int,
        single_dir: c_int,
        box9: *const f32,
        x1: *const f64,
        x2: *const f64,
        n: usize,
        dx: *mut f64,
    );
    pub(crate) fn gmxo_pbc_dx_aiuc(
        pbc_type: c_int,
        cells: *const c_int,
        single_dir: c_int,
        box9: *const f32,
        x1: *const f32,
        x2: *const f32,
        n: usize,
        dx: *mut f32,
        shift_index: *mut c_int,
    );
    pub(crate) fn gmxo_check_box(pbc_type: c_int, box9: *const f32) -> *const c_char;
    pub(crate) fn gmxo_max_cutoff2(pbc_type: c_int, box9: *const f32) -> f32;
    pub(crate) fn gmxo_guess_pbc_type(box9: *const f32) -> c_int;
    pub(crate) fn gmxo_correct_box(box9: *mut f32) -> c_int;
    pub(crate) fn gmxo_calc_shifts(box9: *const f32, out: *mut f32);
    pub(crate) fn gmxo_calc_box_center(ecenter: c_int, box9: *const f32, out3: *mut f32);
    pub(crate) fn gmxo_calc_triclinic_images(box9: *const f32, out: *mut f32);
    pub(crate) fn gmxo_calc_compact_unitcell_vertices(
        ecenter: c_int,
        box9: *const f32,
        out: *mut f32,
    );
    pub(crate) fn gmxo_compact_unitcell_edges(out: *mut c_int);
    pub(crate) fn gmxo_put_atoms_in_box(pbc_type: c_int, box9: *const f32, x: *mut f32, n: usize);
    pub(crate) fn gmxo_put_atoms_in_box_deform(
        pbc_type: c_int,
        box9: *const f32,
        deform9: *const f32,
        x: *mut f32,
        v: *mut f32,
        n: usize,
    );
    pub(crate) fn gmxo_put_atoms_in_triclinic_unitcell(
        ecenter: c_int,
        box9: *const f32,
        x: *mut f32,
        n: usize,
    );
    pub(crate) fn gmxo_put_atoms_in_compact_unitcell(
        pbc_type: c_int,
        ecenter: c_int,
        box9: *const f32,
        x: *mut f32,
        n: usize,
    );
    pub(crate) fn gmxo_matrix_convert(
        lengths3: *const f32,
        angles_deg3: *const f32,
        box9: *mut f32,
    );
    pub(crate) fn gmxo_set_box_deformation_rate(
        deform9: *const f32,
        box9: *const f32,
        out9: *mut f32,
    );
    pub(crate) fn gmxo_correct_velocity_for_displacement(
        invert: c_int,
        rate9: *const f32,
        v3: *mut f32,
        displacement3: *const f32,
    );
    pub(crate) fn gmxo_num_pbc_dimensions(pbc_type: c_int) -> c_int;
    pub(crate) fn gmxo_xyz_to_shift_index(x: c_int, y: c_int, z: c_int) -> c_int;
    pub(crate) fn gmxo_shift_index_to_xyz(shift_index: c_int, out3: *mut c_int);
    pub(crate) fn gmxo_shift_index_to_x_dim(shift_index: c_int) -> c_int;
    pub(crate) fn gmxo_xdr_primitives(
        i: c_int,
        f: f32,
        d: f64,
        l: i64,
        str_: *const c_char,
        opaque: *const u8,
        n_opaque: c_uint,
        vec: *const f32,
        n_vec: c_uint,
        out: *mut u8,
        cap: usize,
        len: *mut usize,
    ) -> c_int;
    pub(crate) fn gmxo_xdr3dfcoord_encode(
        x: *const f32,
        natoms: c_int,
        precision: f32,
        magic: c_int,
        out: *mut u8,
        cap: usize,
        len: *mut usize,
    ) -> c_int;
    pub(crate) fn gmxo_xdr3dfcoord_decode(
        input: *const u8,
        len: usize,
        natoms: c_int,
        magic: c_int,
        x: *mut f32,
        precision: *mut f32,
        consumed: *mut usize,
    ) -> c_int;
    pub(crate) fn gmxo_xtc_write_file(
        path: *const c_char,
        nframes: c_int,
        natoms: c_int,
        steps: *const i64,
        times: *const f32,
        boxes9: *const f32,
        x: *const f32,
        precisions: *const f32,
    ) -> c_int;
    pub(crate) fn gmxo_xtc_read_file(
        path: *const c_char,
        natoms: c_int,
        max_frames: c_int,
        steps: *mut i64,
        times: *mut f32,
        boxes9: *mut f32,
        x: *mut f32,
        precisions: *mut f32,
        nframes: *mut c_int,
    ) -> c_int;
    pub(crate) fn gmxo_trr_write_file(
        path: *const c_char,
        nframes: c_int,
        natoms: c_int,
        steps: *const i64,
        times: *const f32,
        lambdas: *const f32,
        flags: *const c_int,
        boxes9: *const f32,
        x: *const f32,
        v: *const f32,
        f: *const f32,
    ) -> c_int;
    pub(crate) fn gmxo_trr_read_file(
        path: *const c_char,
        natoms: c_int,
        max_frames: c_int,
        steps: *mut i64,
        times: *mut f32,
        lambdas: *mut f32,
        flags: *mut c_int,
        is_double: *mut c_int,
        boxes9: *mut f32,
        x: *mut f32,
        v: *mut f32,
        f: *mut f32,
        nframes: *mut c_int,
    ) -> c_int;
    pub(crate) fn gmxo_gro_natoms(path: *const c_char) -> c_int;
    pub(crate) fn gmxo_gro_read(
        path: *const c_char,
        natoms: c_int,
        title: *mut c_char,
        title_cap: usize,
        resnr: *mut c_int,
        resind: *mut c_int,
        resnames8: *mut c_char,
        names8: *mut c_char,
        x: *mut f32,
        v: *mut f32,
        box9: *mut f32,
        nres: *mut c_int,
    ) -> c_int;
    pub(crate) fn gmxo_gro_write(
        path: *const c_char,
        title: *const c_char,
        natoms: c_int,
        resnr: *const c_int,
        resind: *const c_int,
        resnames8: *const c_char,
        names8: *const c_char,
        x: *const f32,
        v: *const f32,
        box9: *const f32,
    ) -> c_int;
    pub(crate) fn gmxo_out_copy(buf: *mut c_char, cap: usize) -> i64;
    pub(crate) fn gmxo_ifunc_dump() -> i64;
    pub(crate) fn gmxo_tpr_rewrite(input: *const c_char, output: *const c_char) -> c_int;
    pub(crate) fn gmxo_tpr_dump(path: *const c_char, with_ir: c_int) -> i64;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gmxo_bonded(
        ftype: c_int,
        nbonds: c_int,
        iatoms: *const c_int,
        iparam_cells: *const u32,
        ntypes: c_int,
        x: *const f32,
        charge: *const f32,
        f: *mut f32,
        natoms: c_int,
        fshift: *mut f32,
        pbc_type: c_int,
        box9: *const f32,
        lambda: f32,
        dvdl: *mut f32,
        flavor: c_int,
        energy: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gmxo_settle(
        d_oh: f32,
        d_hh: f32,
        nsettle: c_int,
        iatoms: *const c_int,
        natoms: c_int,
        masses: *const f32,
        invmasses: *const f32,
        num_home_atoms: c_int,
        pbc_type: c_int,
        box9: *const f32,
        x: *const f32,
        xprime: *mut f32,
        invdt: f32,
        v: *mut f32,
        calc_virial: c_int,
        vir9: *mut f32,
        params22x2: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gmxo_settle_proj(
        d_oh: f32,
        d_hh: f32,
        nsettle: c_int,
        iatoms: *const c_int,
        natoms: c_int,
        masses: *const f32,
        invmasses: *const f32,
        for_force: c_int,
        pbc_type: c_int,
        box9: *const f32,
        x: *const f32,
        der: *const f32,
        derp: *mut f32,
        calcvir_atom_end: c_int,
        vir9: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gmxo_update_md(
        natoms: c_int,
        dt: f32,
        step: i64,
        etc: c_int,
        epc: c_int,
        nsttcouple: c_int,
        nstpcouple: c_int,
        ngtc: c_int,
        lambda: *const f32,
        nh_vxi: *const f64,
        ctc: *const u16,
        accel_kind: c_int,
        ngacc: c_int,
        acceleration: *const f32,
        cacc: *const u16,
        cos_accel: f32,
        vcos: f32,
        partially_frozen: c_int,
        box9: *const f32,
        pr_m9: *const f32,
        inv_mass: *const f32,
        inv_mass_per_dim: *const f32,
        x: *const f32,
        v: *mut f32,
        f: *const f32,
        xprime: *mut f32,
    ) -> c_int;
    pub(crate) fn gmxo_simd_update_kind() -> c_int;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gmxo_shake(
        ncon: c_int,
        iatoms: *const c_int,
        ntypes: c_int,
        d_a: *const f32,
        d_b: *const f32,
        nblocks: c_int,
        sblock: *const c_int,
        natoms: c_int,
        invmass: *const f32,
        shake_tol: f32,
        fep: c_int,
        delta_t: f64,
        sor: c_int,
        sor3: *mut f32,
        pbc_type: c_int,
        box9: *const f32,
        x: *const f32,
        prime: *mut f32,
        lambda: f32,
        dvdl: *mut f32,
        invdt: f32,
        v: *mut f32,
        calc_vir: c_int,
        vir9: *mut f32,
        econq: c_int,
        lagr: *mut f32,
    ) -> c_int;
}
