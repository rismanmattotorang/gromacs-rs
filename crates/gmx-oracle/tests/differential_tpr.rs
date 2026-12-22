// SPDX-License-Identifier: LGPL-2.1-or-later
//! Differential tests of the topology data model and the run input file reader against
//! the pinned GROMACS (tolerance class T0).
//!
//! The shim dumps everything `read_tpx_state` produced as a flat stream of labelled
//! items; the same stream is built here from what the port read and compared byte for
//! byte.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_io::tpr::{self, InputRec, KvtObject, KvtValue, Tpr};
use gmx_oracle::oracle;
use gmx_topology::ifunc::ALL_INTERACTION_FUNCTIONS;
use gmx_topology::{InteractionLists, Mtop};
use std::path::{Path, PathBuf};

/// The stream the shim writes, built from the port's data.
#[derive(Default)]
struct Dump {
    bytes: Vec<u8>,
    labels: Vec<(usize, String)>,
}

impl Dump {
    fn i(&mut self, v: i32) {
        self.bytes.extend_from_slice(&v.to_ne_bytes());
    }
    fn l(&mut self, v: i64) {
        self.bytes.extend_from_slice(&v.to_ne_bytes());
    }
    fn f(&mut self, v: f32) {
        self.bytes.extend_from_slice(&v.to_ne_bytes());
    }
    fn d(&mut self, v: f64) {
        self.bytes.extend_from_slice(&v.to_ne_bytes());
    }
    fn b(&mut self, v: bool) {
        self.i(i32::from(v));
    }
    fn s(&mut self, v: &str) {
        self.i(v.len() as i32);
        self.bytes.extend_from_slice(v.as_bytes());
    }
    fn label(&mut self, name: &str) {
        self.labels.push((self.bytes.len(), name.to_owned()));
        self.i(-0x4c41_424c);
        self.s(name);
    }
    fn ia(&mut self, a: &[i32]) {
        self.i(a.len() as i32);
        a.iter().for_each(|&v| self.i(v));
    }
    fn fa(&mut self, a: &[f32]) {
        self.i(a.len() as i32);
        a.iter().for_each(|&v| self.f(v));
    }
    fn rvecs(&mut self, a: &[[f32; 3]]) {
        self.i(a.len() as i32);
        a.iter().flatten().for_each(|&v| self.f(v));
    }
    fn matrix(&mut self, m: &[[f32; 3]; 3]) {
        m.iter().flatten().for_each(|&v| self.f(v));
    }
    fn ilists(&mut self, il: &InteractionLists) {
        for (_, list) in il.iter() {
            self.ia(&list.iatoms);
        }
    }
    fn kvt_object(&mut self, o: &KvtObject) {
        self.i(o.properties.len() as i32);
        for (key, value) in &o.properties {
            self.s(key);
            self.kvt_value(value);
        }
    }
    fn kvt_value(&mut self, v: &KvtValue) {
        match v {
            KvtValue::Object(o) => {
                self.i(i32::from(b'O'));
                self.kvt_object(o);
            }
            KvtValue::Array(a) => {
                self.i(i32::from(b'A'));
                self.i(a.len() as i32);
                a.iter().for_each(|x| self.kvt_value(x));
            }
            KvtValue::String(s) => {
                self.i(i32::from(b's'));
                self.s(s);
            }
            KvtValue::Bool(x) => {
                self.i(i32::from(b'b'));
                self.b(*x);
            }
            KvtValue::Char(x) => {
                self.i(i32::from(b'c'));
                self.i(i32::from(*x));
            }
            KvtValue::UChar(x) => {
                self.i(i32::from(b'u'));
                self.i(i32::from(*x));
            }
            KvtValue::Int(x) => {
                self.i(i32::from(b'i'));
                self.i(*x);
            }
            KvtValue::Int64(x) => {
                self.i(i32::from(b'l'));
                self.l(*x);
            }
            KvtValue::Float(x) => {
                self.i(i32::from(b'f'));
                self.f(*x);
            }
            KvtValue::Double(x) => {
                self.i(i32::from(b'd'));
                self.d(*x);
            }
        }
    }

    fn mtop(&mut self, m: &Mtop) {
        self.label("mtop");
        self.s(&m.name);
        self.i(m.natoms);
        self.label("ffparams");
        let ff = &m.ffparams;
        self.i(ff.atnr);
        self.i(ff.num_types() as i32);
        self.d(ff.reppow);
        self.f(ff.fudge_qq);
        for (f, p) in ff.functype.iter().zip(&ff.iparams) {
            self.i(f.index() as i32);
            for cell in p.union_cells() {
                self.bytes.extend_from_slice(&cell.to_ne_bytes());
            }
        }
        self.label("cmap");
        self.i(ff.cmap_grids.len() as i32);
        for g in &ff.cmap_grids {
            self.i(g.extent as i32);
            g.points.iter().flatten().for_each(|&v| self.f(v));
        }
        self.i(m.moltype.len() as i32);
        for mt in &m.moltype {
            self.label("moltype");
            self.s(&mt.name);
            let a = &mt.atoms;
            self.i(a.len() as i32);
            self.i(a.resinfo.len() as i32);
            for (i, at) in a.atom.iter().enumerate() {
                self.f(at.m);
                self.f(at.q);
                self.f(at.m_b);
                self.f(at.q_b);
                self.i(i32::from(at.type_));
                self.i(i32::from(at.type_b));
                self.i(at.ptype as i32);
                self.i(at.resind);
                self.i(at.atomnumber);
                self.s(&at.elem);
                self.s(&a.atomname[i]);
                self.s(&a.atomtype[i]);
                self.s(&a.atomtype_b[i]);
            }
            for r in &a.resinfo {
                self.s(&r.name);
                self.i(r.nr);
                self.i(i32::from(r.ic));
            }
            self.label("ilist");
            self.ilists(&mt.ilist);
            self.label("excls");
            self.ia(&mt.excls.ranges);
            self.ia(&mt.excls.elements);
        }
        self.label("molblock");
        self.i(m.molblock.len() as i32);
        for b in &m.molblock {
            self.i(b.type_);
            self.i(b.nmol);
            self.rvecs(&b.posres_xa);
            self.rvecs(&b.posres_xb);
        }
        self.label("intermolecular");
        self.b(m.intermolecular_ilist.is_some());
        if let Some(il) = &m.intermolecular_ilist {
            self.ilists(il);
        }
        self.label("groups");
        for g in &m.groups.groups {
            self.ia(g);
        }
        self.i(m.groups.group_names.len() as i32);
        for n in &m.groups.group_names {
            self.s(n);
        }
        for g in &m.groups.group_numbers {
            self.i(g.len() as i32);
            self.bytes.extend_from_slice(g);
        }
        self.ia(&m.intermolecular_exclusion_group);
        self.label("derived");
        self.i(m.max_residues_per_molecule_to_trigger_renumber);
        self.i(m.max_res_number_not_renumbered);
        for ind in &m.molecule_block_indices {
            self.i(ind.num_atoms_per_molecule);
            self.i(ind.global_atom_start);
            self.i(ind.global_atom_end);
            self.i(ind.global_residue_start);
            self.i(ind.residue_number_start);
            self.i(ind.molecule_index_start);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn inputrec(&mut self, ir: &InputRec) {
        self.label("ir");
        self.i(ir.tpx_file_version);
        self.i(ir.e_i);
        self.l(ir.nsteps);
        self.l(ir.init_step);
        self.i(ir.simulation_part);
        self.b(ir.use_mts);
        self.i(ir.mts_levels.len() as i32);
        for l in &ir.mts_levels {
            self.i(l.force_groups);
            self.i(l.step_factor);
        }
        self.f(ir.mass_repartition_factor);
        self.i(ir.ensemble_temperature_setting);
        self.f(ir.ensemble_temperature);
        self.i(ir.cutoff_scheme);
        self.i(ir.nstlist);
        self.f(ir.rtpi);
        self.i(ir.nstcomm);
        self.i(ir.comm_mode);
        self.i(ir.nstcgsteep);
        self.i(ir.nbfgscorr);
        self.d(ir.init_t);
        self.d(ir.delta_t);
        self.f(ir.verletbuf_tol);
        self.f(ir.verlet_buffer_pressure_tolerance);
        self.f(ir.rlist);
        self.b(ir.use_twin_range);
        self.label("ir-nonbonded");
        self.i(ir.coulombtype);
        self.i(ir.coulomb_modifier);
        self.f(ir.rcoulomb_switch);
        self.f(ir.rcoulomb);
        self.i(ir.vdwtype);
        self.i(ir.vdw_modifier);
        self.f(ir.rvdw_switch);
        self.f(ir.rvdw);
        self.i(ir.e_disp_corr);
        self.f(ir.epsilon_r);
        self.f(ir.epsilon_rf);
        self.f(ir.tabext);
        self.b(ir.implicit_solvent);
        self.f(ir.fourier_spacing);
        self.i(ir.nkx);
        self.i(ir.nky);
        self.i(ir.nkz);
        self.i(ir.pme_order);
        self.f(ir.ewald_rtol);
        self.f(ir.ewald_rtol_lj);
        self.i(ir.ewald_geometry);
        self.f(ir.epsilon_surface);
        self.i(ir.ljpme_combination_rule);
        self.label("ir-coupling");
        self.b(ir.continuation);
        self.i(ir.etc);
        self.b(ir.print_nh_chains);
        self.i(ir.nsttcouple);
        self.i(ir.epc);
        self.i(ir.epct);
        self.i(ir.nstpcouple);
        self.f(ir.tau_p);
        self.matrix(&ir.ref_p);
        self.matrix(&ir.compress);
        self.i(ir.refcoord_scaling);
        self.rvecs(&ir.posres_com);
        self.rvecs(&ir.posres_com_b);
        self.i(ir.andersen_seed);
        self.f(ir.shake_tol);
        self.label("ir-fep");
        self.i(ir.efep);
        let f = &ir.fepvals;
        self.i(f.init_fep_state);
        self.d(f.init_lambda_without_states);
        self.d(f.delta_lambda);
        self.i(f.n_lambda);
        for g in 0..tpr::NUM_FEP_COMPONENTS {
            self.i(f.all_lambda[g].len() as i32);
            f.all_lambda[g].iter().for_each(|&v| self.d(v));
            self.b(f.separate_dvdl[g]);
        }
        self.f(f.sc_alpha);
        self.i(f.sc_power);
        self.f(f.sc_r_power);
        self.f(f.sc_sigma);
        self.f(f.sc_sigma_min);
        self.b(f.sc_coul);
        self.i(f.nstdhdl);
        self.i(f.separate_dhdl_file);
        self.i(f.dhdl_derivatives);
        self.i(f.dh_hist_size);
        self.d(f.dh_hist_spacing);
        self.i(f.dhdl_print_energy);
        self.i(f.softcore_function);
        self.f(f.sc_gapsys_scale_linpoint_lj);
        self.f(f.sc_gapsys_scale_linpoint_q);
        self.f(f.sc_gapsys_sigma_lj);
        self.i(f.lambda_neighbors);
        self.i(f.lambda_start_n);
        self.i(f.lambda_stop_n);
        self.label("ir-simtemp");
        self.b(ir.sim_temp);
        if let Some(s) = &ir.simtempvals {
            self.i(s.scale);
            self.f(s.high);
            self.f(s.low);
            self.fa(&s.temperatures);
        }
        self.label("ir-expanded");
        self.b(ir.expanded);
        if let Some(e) = &ir.expandedvals {
            self.fa(&e.init_lambda_weights);
            self.i(e.nstexpanded);
            self.i(e.elmcmove);
            self.i(e.elamstats);
            self.i(e.lmc_repeats);
            self.i(e.gibbsdeltalam);
            self.i(e.lmc_forced_nstart);
            self.i(e.lmc_seed);
            self.f(e.mc_temp);
            self.b(e.symmetrized_t_matrix);
            self.i(e.nst_tij);
            self.i(e.minvarmin);
            self.i(e.c_range);
            self.f(e.wl_scale);
            self.f(e.wl_ratio);
            self.f(e.init_wl_delta);
            self.b(e.wl_oneovert);
            self.i(e.elmceq);
            self.i(e.equil_steps);
            self.i(e.equil_samples);
            self.i(e.equil_n_at_lam);
            self.f(e.equil_wl_delta);
            self.f(e.equil_ratio);
            self.fa(&e.init_lambda_counts);
            self.fa(&e.init_wl_histogram_counts);
        }
        self.label("ir-restraints");
        self.i(ir.e_disre);
        self.i(ir.e_disre_weighting);
        self.b(ir.disre_mixed);
        self.f(ir.dr_fc);
        self.f(ir.dr_tau);
        self.i(ir.nstdisreout);
        self.f(ir.orires_fc);
        self.f(ir.orires_tau);
        self.i(ir.nstorireout);
        self.f(ir.em_stepsize);
        self.f(ir.em_tol);
        self.b(ir.shake_sor);
        self.i(ir.niter);
        self.f(ir.fc_stepsize);
        self.i(ir.e_constr_alg);
        self.i(ir.n_proj_order);
        self.f(ir.lincs_warn_angle);
        self.i(ir.n_lincs_iter);
        self.f(ir.bd_fric);
        self.l(ir.ld_seed);
        self.matrix(&ir.deform);
        self.f(ir.cos_accel);
        ir.userint.iter().for_each(|&v| self.i(v));
        ir.userreal.iter().for_each(|&v| self.f(v));
        self.b(ir.adress);
        self.b(ir.pull);
        self.b(ir.do_awh);
        self.b(ir.rot);
        self.b(ir.imd);
        if ir.imd {
            self.ia(&ir.imd_atoms);
        }
        self.label("ir-opts");
        let o = &ir.opts;
        self.i(o.ngtc);
        self.i(o.nhchainlength);
        self.i(o.ngfrz);
        self.i(o.ngener);
        self.fa(&o.nrdf);
        self.fa(&o.ref_t);
        self.fa(&o.tau_t);
        self.i(3 * o.n_freeze.len() as i32);
        o.n_freeze.iter().flatten().for_each(|&v| self.i(v));
        self.rvecs(&o.acceleration);
        self.ia(&o.egp_flags);
        for i in 0..o.annealing.len() {
            self.i(o.annealing[i]);
            self.i(o.anneal_npoints[i]);
            self.fa(&o.anneal_time[i]);
            self.fa(&o.anneal_temp[i]);
        }
        self.i(o.ng_qm);
        self.b(ir.use_constant_acceleration);
        self.label("ir-walls");
        self.i(ir.nwall);
        self.i(ir.wall_type);
        self.f(ir.wall_r_linpot);
        self.i(ir.wall_atomtype[0]);
        self.i(ir.wall_atomtype[1]);
        self.f(ir.wall_density[0]);
        self.f(ir.wall_density[1]);
        self.f(ir.wall_ewald_zfac);
        self.i(ir.e_swap_coords);
        self.b(ir.qmmm);
        self.label("ir-params");
        self.kvt_object(&ir.params);
        self.label("ir-internal");
        self.kvt_object(&ir.internal_parameters);
        self.label("ir-pbc");
        self.i(ir.pbc_type);
        self.b(ir.periodic_mols);
    }

    fn tpr(t: &Tpr) -> Self {
        let mut d = Self::default();
        let h = &t.header;
        d.label("header");
        d.i(h.natoms);
        d.i(h.ngtc);
        d.i(h.fep_state);
        d.f(h.lambda);
        d.b(h.has_inputrec);
        d.b(h.has_topology);
        d.b(h.has_x);
        d.b(h.has_v);
        d.b(h.has_f);
        d.b(h.has_box);
        d.i(h.file_version);
        d.i(h.file_generation);
        d.b(h.is_double);
        d.l(h.body_size);
        d.label("state");
        d.matrix(&t.state.box_);
        d.matrix(&t.state.box_rel);
        d.matrix(&t.state.boxv);
        d.b(t.state.x.is_some());
        d.b(t.state.v.is_some());
        if let Some(x) = &t.state.x {
            d.rvecs(x);
        }
        if let Some(v) = &t.state.v {
            d.rvecs(v);
        }
        d.mtop(t.mtop.as_ref().expect("the test files have a topology"));
        if let Some(ir) = &t.ir {
            d.inputrec(ir);
        }
        d.label("end");
        d
    }
}

fn assert_same(path: &Path, ours: &Dump, theirs: &[u8]) {
    if ours.bytes == theirs {
        return;
    }
    let at = ours
        .bytes
        .iter()
        .zip(theirs)
        .position(|(a, b)| a != b)
        .unwrap_or(ours.bytes.len().min(theirs.len()));
    let section = ours.labels.iter().rev().find(|(o, _)| *o <= at).map_or("?", |(_, n)| n.as_str());
    let section_start = ours.labels.iter().rev().find(|(o, _)| *o <= at).map_or(0, |(o, _)| *o);
    let lo = at.saturating_sub(16);
    panic!(
        "{}: differs at byte {at} ({} bytes into section '{section}'), sizes {} and {}\n  port:   {:02x?}\n  oracle: {:02x?}",
        path.display(),
        at - section_start,
        ours.bytes.len(),
        theirs.len(),
        &ours.bytes[lo..(at + 16).min(ours.bytes.len())],
        &theirs[lo..(at + 16).min(theirs.len())],
    );
}

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tpr_files() -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(repo().join("tests/refdata/tpr"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "tpr"))
        .collect();
    for rel in [
        "energyanalysis/tests/dhdl.tpr",
        "energyanalysis/tests/orires.tpr",
        "trajectoryanalysis/tests/freevolume.tpr",
        "trajectoryanalysis/tests/trpcage.tpr",
        "trajectoryanalysis/tests/clustsize.tpr",
    ] {
        files.push(repo().join("vendors/gromacs/src/gromacs").join(rel));
    }
    files.sort();
    files
}

#[test]
fn interaction_function_table_matches() {
    let mut d = Dump::default();
    d.i(ALL_INTERACTION_FUNCTIONS.len() as i32);
    for f in ALL_INTERACTION_FUNCTIONS {
        let info = f.info();
        d.s(info.name);
        d.s(info.long_name);
        d.i(info.num_atoms as i32);
        d.i(info.num_params_a as i32);
        d.i(info.num_params_b as i32);
        d.i(info.categories as i32);
        d.b(f.is_restraint());
    }
    assert_eq!(d.bytes, oracle::ifunc_dump().unwrap());
}

#[test]
fn run_input_files_read_identically() {
    let files = tpr_files();
    assert!(files.len() >= 26, "{}", files.len());
    let (mut atoms, mut types, mut bytes) = (0, 0, 0);
    let mut versions = std::collections::BTreeSet::new();
    for path in &files {
        let data = std::fs::read(path).unwrap();
        let ours = tpr::read(&data).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        // SAFETY: files written by GROMACS, which reads them without a fatal error.
        let theirs = unsafe { oracle::tpr_dump(path, true) }.unwrap();
        let dump = Dump::tpr(&ours);
        assert_same(path, &dump, &theirs);
        // Without the parameters the rest is the same.
        let ours = tpr::read_without_inputrec(&data).unwrap();
        assert!(ours.ir.is_none());
        // SAFETY: as above.
        let theirs = unsafe { oracle::tpr_dump(path, false) }.unwrap();
        assert_same(path, &Dump::tpr(&ours), &theirs);
        atoms += ours.header.natoms;
        types += ours.mtop.as_ref().unwrap().ffparams.num_types();
        bytes += dump.bytes.len();
        versions.insert(ours.header.file_version);
    }
    // The old formats are covered only as long as these files are found.
    for v in [73, 110, 111, 129, 140] {
        assert!(versions.contains(&v), "no file of version {v}");
    }
    println!(
        "tpr: {} files of versions {versions:?}, {atoms} atoms, {types} interaction types, {bytes} bytes of content identical",
        files.len()
    );
}

/// What the port reads and writes is, byte for byte, what GROMACS reads and writes. Files of
/// the current version come out as they were.
#[test]
fn run_input_files_are_written_identically() {
    let files = tpr_files();
    let runs = std::fs::read_dir(repo().join("tests/refdata/runs")).unwrap();
    let runs = runs.map(|e| e.unwrap().path());
    let runs = runs.filter(|p| p.extension().is_some_and(|e| e == "tpr"));
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("rewritten.tpr");
    let (mut unchanged, mut bytes) = (0, 0);
    let mut modules = [0; 4];
    for path in files.into_iter().chain(runs) {
        let data = std::fs::read(&path).unwrap();
        let ours = tpr::read(&data).unwrap();
        let ir = ours.ir.as_ref().unwrap();
        let used = [ir.pull, ir.do_awh, ir.rot, ir.e_swap_coords != 0];
        modules.iter_mut().zip(used).for_each(|(n, used)| *n += i32::from(used));
        // SAFETY: files written by GROMACS, which reads them without a fatal error.
        unsafe { oracle::tpr_rewrite(&path, &out) }.unwrap();
        let theirs = std::fs::read(&out).unwrap();
        let write_as = |tpr: &Tpr, version: &str| {
            tpr::write(tpr, version.strip_prefix("VERSION ").unwrap()).unwrap()
        };
        let current = ours.header.file_version == tpr::version::TPX_VERSION;
        let copy = write_as(&ours, &ours.header.version_string);
        assert!(!current || copy == data, "{}", path.display());
        unchanged += usize::from(current);
        // Reading leaves the lambda state of the header out of the state, from which
        // GROMACS writes it.
        let mut plain = ours.clone();
        (plain.header.fep_state, plain.header.lambda) = (0, 0.0);
        let written = write_as(&plain, &tpr::read_header(&theirs).unwrap().version_string);
        let at = written.iter().zip(&theirs).position(|(a, b)| a != b);
        let part = |b: &[u8]| at.map(|a| b[a.saturating_sub(12)..(a + 24).min(b.len())].to_vec());
        let shown = (part(&written), part(&theirs));
        assert_eq!((written.len(), at), (theirs.len(), None), "{}: {shown:02x?}", path.display());
        let again = tpr::read(&written).unwrap();
        assert!(again.state == ours.state && again.mtop == ours.mtop, "{}", path.display());
        // The groups of parameters that are made up for old files are sorted in new ones.
        let sorted = |t: &Tpr| {
            let mut ir = t.ir.clone().unwrap();
            ir.params.properties.sort_by(|a, b| a.0.cmp(&b.0));
            ir
        };
        assert!(sorted(&again) == sorted(&ours), "{}", path.display());
        bytes += written.len();
    }
    std::fs::remove_file(&out).unwrap();
    assert!(modules.iter().all(|&n| n > 0), "{modules:?}");
    println!("tpr: {bytes} bytes written identically, {unchanged} files as they were");
    assert!(unchanged > 60, "{unchanged}");
}
