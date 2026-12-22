// SPDX-License-Identifier: LGPL-2.1-or-later
//! T1 tests of the short-range and listed forces of whole systems against `gmx mdrun`.
//!
//! The reference files (`tests/refdata/mdrun`) were written by the pinned GROMACS with its
//! own pair search and the plain 4x4 kernel, so the port differs by the rounding of another
//! order of summation. No oracle is needed.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use gmx_bonded::listed::{ListedOutput, ListedSetup, coupling};
use gmx_bonded::pairs::PairTable;
use gmx_bonded::{BondedTables, Flavor};
use gmx_core::RVec;
use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc, PbcType, calc_shifts, put_atoms_in_box};
use gmx_core::units::ENM2DEBYE;
use gmx_io::xdr::XdrReader;
use gmx_io::{tpr, trr};
use gmx_nbnxm::constants::{
    CoulombType, LjPmeCombination, Modifier, NonbondedSettings, VdwType, nonbonded_parameters,
};
use gmx_nbnxm::kernel_ref::{
    IEntry, JEntry, KernelAtoms, KernelOutput, LjParameters, PairList, ReferenceKernel,
};
use gmx_nbnxm::pairlist::{SearchAtoms, atom_pair_list};
use gmx_nbnxm::{EwaldTables, InteractionConstants};
// Links the C library wrapper that the build script asks for (F-31).
use gmx_oracle as _;
use gmx_pme::ewald::{DipoleSettings, Geometry, charge_correction, dipole_correction};
use gmx_pme::pme::{Pme, lj_coefficients};
use gmx_testkit::refdata;
use gmx_topology::mtop::AtomGroupType;
use gmx_topology::{InteractionFunction as F, LocalTopology};

/// Energies as `gmx dump -e` writes them, six significant digits.
fn energies(name: &str) -> BTreeMap<String, f64> {
    std::fs::read_to_string(refdata::path(&format!("mdrun/{name}.energies")))
        .unwrap()
        .lines()
        .map(|l| {
            let (term, value) = l.trim().rsplit_once(char::is_whitespace).unwrap();
            (term.trim().to_owned(), value.parse().unwrap())
        })
        .collect()
}

struct Forces {
    f: Vec<RVec>,
    /// The non-bonded forces with the two atoms of every pair in swapped roles.
    swapped: Vec<RVec>,
    nonbonded: KernelOutput,
    listed: ListedOutput,
    /// Long-range energies: Coulomb with its corrections, Lennard-Jones.
    recip: [f64; 2],
    pairs: usize,
    entries: usize,
}

fn size(f: RVec) -> f64 {
    f.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt()
}

fn largest_difference(a: &[RVec], b: &[RVec]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| size(std::array::from_fn(|d| a[d] - b[d]))).fold(0.0, f64::max)
}

/// Root of the sum of squared differences.
fn norm_of_difference(a: &[RVec], b: &[RVec]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| size(std::array::from_fn(|d| a[d] - b[d])).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The same pairs with the other atom shifted.
fn swapped(list: &PairList) -> PairList {
    let mut out = PairList { cluster_size: 1, i: Vec::new(), j: Vec::new() };
    for e in &list.i {
        for j in &list.j[e.j_start as usize..e.j_end as usize] {
            let at = out.j.len() as u32;
            out.i.push(IEntry {
                cluster: j.cluster,
                shift: NUM_SHIFT_VECTORS as u32 - 1 - e.shift,
                do_lj: true,
                half_lj: false,
                do_coulomb: true,
                j_start: at,
                j_end: at + 1,
            });
            out.j.push(JEntry { cluster: e.cluster, interacts: j.interacts });
        }
    }
    out
}

/// Listed and short-range forces of the coordinates in a run input file.
fn evaluate(path: &str) -> Forces {
    let tpr = tpr::read(&std::fs::read(refdata::path(path)).unwrap()).unwrap();
    let (ir, mtop, state) = (tpr.ir.unwrap(), tpr.mtop.unwrap(), tpr.state);
    let pbc_type = [PbcType::Xyz, PbcType::No, PbcType::XY][ir.pbc_type as usize];
    let b = state.box_;
    let mut x = state.x.unwrap();
    let n = x.len();
    if pbc_type != PbcType::No {
        put_atoms_in_box(pbc_type, &b, &mut x, None).unwrap();
    }
    let top = LocalTopology::generate(&mtop, false).unwrap();
    let charge: Vec<f32> = mtop.atoms().map(|a| a.atom.q).collect();
    let atom_type: Vec<u32> = mtop.atoms().map(|a| u32::from(a.atom.type_)).collect();
    let group: Vec<u16> =
        (0..n).map(|i| u16::from(mtop.groups.group_of(AtomGroupType::EnergyOutput, i))).collect();
    let num_groups = mtop.groups.groups[AtomGroupType::EnergyOutput as usize].len();

    let ic = InteractionConstants::new(&NonbondedSettings {
        coulomb_type: CoulombType::from_i32(ir.coulombtype).unwrap(),
        coulomb_modifier: Modifier::from_i32(ir.coulomb_modifier).unwrap(),
        rcoulomb: ir.rcoulomb,
        epsilon_r: ir.epsilon_r,
        epsilon_rf: ir.epsilon_rf,
        ewald_rtol: ir.ewald_rtol,
        vdw_type: VdwType::from_i32(ir.vdwtype).unwrap(),
        vdw_modifier: Modifier::from_i32(ir.vdw_modifier).unwrap(),
        rvdw: ir.rvdw,
        rvdw_switch: ir.rvdw_switch,
        ewald_rtol_lj: ir.ewald_rtol_lj,
    })
    .unwrap();
    let tables = EwaldTables::new(&ic, ir.rlist, ir.tabext, false).unwrap();
    let num_types = mtop.ffparams.atnr as usize;
    let nbfp = nonbonded_parameters(num_types, false, &mtop.ffparams.iparams).unwrap();
    let has_lj: Vec<bool> = atom_type
        .iter()
        .map(|&t| nbfp[2 * num_types * t as usize..][..2 * num_types].iter().any(|&c| c != 0.0))
        .collect();
    let has_charge: Vec<bool> = charge.iter().map(|&q| q != 0.0).collect();
    let rule = if ir.ljpme_combination_rule == 1 {
        LjPmeCombination::LorentzBerthelot
    } else {
        LjPmeCombination::Geometric
    };
    let lj = LjParameters::new(nbfp, (ic.vdw.type_ == VdwType::Pme).then_some(rule)).unwrap();
    let kernel = ReferenceKernel::new(&ic, &tables, &lj).unwrap();
    let search = SearchAtoms { has_lj: &has_lj, has_charge: &has_charge, exclusions: &top.excls };
    let list = atom_pair_list(&x, pbc_type, &b, ir.rlist, &search).unwrap();
    let mut nonbonded = KernelOutput::new(n, num_groups);
    let atoms = KernelAtoms { x: &x, charge: &charge, atom_type: &atom_type, energy_group: &group };
    let shifts = calc_shifts(&b);
    kernel.run(&list, &atoms, &shifts, true, &mut nonbonded).unwrap();
    let mut other = KernelOutput::new(n, num_groups);
    kernel.run(&swapped(&list), &atoms, &shifts, false, &mut other).unwrap();

    let pbc = Pbc::new(pbc_type, &b).unwrap();
    let table = PairTable::plain(ir.rlist + ir.tabext, 12.0).unwrap();
    let mut listed = ListedOutput::new(n, num_groups);
    ListedSetup {
        ffparams: &mtop.ffparams,
        top: &top,
        charge: &charge,
        energy_group: &group,
        num_energy_groups: num_groups,
        pair_table: Some(&table),
        tables: &BondedTables::default(),
        epsfac: ic.coulomb.epsfac,
        perturbation: None,
    }
    .calculate(&x, Some(&pbc), None, &[0.0; coupling::COUNT], Flavor::ForcesAndEnergy, &mut listed)
    .unwrap();
    let mut f: Vec<RVec> = nonbonded
        .f
        .iter()
        .zip(&listed.f)
        .map(|(a, b)| std::array::from_fn(|d| a[d] + b[d]))
        .collect();
    let mut recip = [0.0; 2];
    if ic.coulomb.type_ == CoulombType::Ewald || ic.vdw.type_ == VdwType::Pme {
        let grid = [ir.nkx, ir.nky, ir.nkz].map(|n| n as usize);
        let pme = Pme::new(grid, ir.pme_order as usize).unwrap();
        let atoms = pme.place(&x, &b).unwrap();
        if ic.coulomb.type_ == CoulombType::Ewald {
            let (beta, eps) = (ic.coulomb.ewald_coeff, ir.epsilon_r);
            let mesh = pme.coulomb(&atoms, &charge, beta, eps, true, 1.0, &mut f).unwrap();
            let total: f64 = charge.iter().map(|&q| f64::from(q)).sum();
            let dipole = std::array::from_fn(|d| {
                let m = x.iter().zip(&charge).map(|(x, &q)| f64::from(x[d]) * f64::from(q));
                (m.sum::<f64>() * ENM2DEBYE) as f32
            });
            let settings = DipoleSettings {
                geometry: [Geometry::ThreeD, Geometry::ThreeDC][ir.ewald_geometry as usize],
                epsilon_r: eps,
                epsilon_surface: ir.epsilon_surface,
            };
            let surface =
                dipole_correction(&x, &charge, total, dipole, &b, &settings, 1.0, &mut f).unwrap();
            let net = charge_correction(total, &b, beta, eps).unwrap();
            recip[0] = mesh.unwrap().energy + f64::from(surface.0) + f64::from(net.0);
        }
        if ic.vdw.type_ == VdwType::Pme {
            let beta = ic.vdw.ewald_coeff;
            let (c6, sigma): (Vec<f32>, Vec<f32>) = atom_type
                .iter()
                .map(|&t| {
                    let p = &mtop.ffparams.iparams[t as usize * (num_types + 1)];
                    let gmx_topology::IParams::Lj { c6, c12 } = p else { panic!() };
                    lj_coefficients(*c6, *c12)
                })
                .unzip();
            let out = match rule {
                LjPmeCombination::Geometric => {
                    pme.lennard_jones_geometric(&atoms, &c6, beta, true, 1.0, &mut f)
                }
                LjPmeCombination::LorentzBerthelot => pme
                    .lennard_jones_lorentz_berthelot(&atoms, &c6, &sigma, beta, true, 1.0, &mut f),
            };
            recip[1] = out.unwrap().unwrap().energy;
        }
    }
    Forces {
        f,
        swapped: other.f,
        nonbonded,
        listed,
        recip,
        pairs: list.j.len() - n,
        entries: list.i.len(),
    }
}

fn sum(v: &[f32]) -> f64 {
    v.iter().map(|&v| f64::from(v)).sum()
}

/// Compares with an energy printed with six digits. Both programs add `additions` numbers
/// in single precision, in another order: each addition is off by up to half a unit in the
/// last place of the sum, or of `scale` when larger terms cancel. The errors mostly cancel;
/// four times the square root of their number is allowed, not their sum, which would hide
/// a missing atom.
fn assert_energy(name: &str, term: &str, ours: f64, theirs: f64, additions: usize, scale: f64) {
    let digits = 5e-6 * theirs.abs();
    let half_ulp = 0.5 * f64::from(f32::EPSILON) * theirs.abs().max(scale);
    let bound = digits + 4.0 * (additions as f64).sqrt() * half_ulp;
    println!(
        "{name:16} {term:24} {ours:14.6} {theirs:14.6} difference {:8.1e}, bound {bound:7.1e}",
        ours - theirs
    );
    assert!((ours - theirs).abs() <= bound, "{name} {term}: {ours} instead of {theirs}");
}

#[test]
fn forces_and_energies_match_mdrun() {
    for name in [
        "villin-rf",
        "spc216-rf",
        "spc216-pme",
        "villin-pme",
        "spc216-3dc",
        "spc216-ljpme",
        "spc216-ljpme-lb",
    ] {
        let ours = evaluate(&format!("mdrun/{name}.tpr"));
        let data = std::fs::read(refdata::path(&format!("mdrun/{name}.trr"))).unwrap();
        let frame = trr::read_frame(&mut XdrReader::new(&data)).unwrap().unwrap();
        let theirs = frame.f.unwrap().to_f32();
        let largest = theirs.iter().map(|&f| size(f)).fold(0.0, f64::max);
        let zero = vec![[0.0; 3]; theirs.len()];
        // The structure of villin is a minimum of the energy with PME: bonded and other
        // forces cancel to at most 1.4. There the bonded ones are the measure.
        let norm = match name {
            "villin-pme" => norm_of_difference(&ours.listed.f, &zero),
            _ => norm_of_difference(&theirs, &zero),
        };
        let worst = largest_difference(&ours.f, &theirs);
        let rms = norm_of_difference(&ours.f, &theirs) / norm;
        let worst_swap = largest_difference(&ours.nonbonded.f, &ours.swapped);
        let rms_swap = norm_of_difference(&ours.nonbonded.f, &ours.swapped) / norm;
        println!(
            "{name}: {} atoms, {} pairs, largest force {largest:.1}, norm {norm:.1}. Largest difference \
             {worst:.1e}, relative RMS {rms:.1e}. When the atoms of the pairs swap: \
             {worst_swap:.1e}, {rms_swap:.1e}",
            theirs.len(),
            ours.pairs,
        );
        // GROMACS shifts the other atom of some pairs. Close to the box edge that changes
        // distances by one unit in the last place, which steep repulsion amplifies. The
        // same change made here is therefore the measure; where it is small, the T1 bound
        // of SPECS §13 (1e-5) holds. It does not for villin in vacuum (F-41).
        assert!(worst < 1.5 * worst_swap, "{name}: {worst}");
        assert!(rms <= 1e-5_f64.max(1.5 * rms_swap), "{name}: {rms}");
        assert!(rms_swap < 2.5e-5, "{name}: {rms_swap}");

        let mut want = energies(name);
        if name == "villin-pme" {
            // GROMACS loses 0.265 of the sum over the large grid to single precision (F-48,
            // `energy_of_a_large_grid` in `differential_pme.rs` shows both sums).
            for term in ["Coul. recip.", "Potential"] {
                *want.get_mut(term).unwrap() += 749.296 - 749.031;
            }
        }
        let e = &ours.listed;
        let term = |f: F| f64::from(e.term[f.index()]);
        let terms = [
            ("LJ (SR)", sum(&ours.nonbonded.vdw)),
            ("Coulomb (SR)", sum(&ours.nonbonded.coulomb)),
            ("Coul. recip.", ours.recip[0]),
            ("LJ recip.", ours.recip[1]),
            ("LJ-14", sum(&e.vdw_14)),
            ("Coulomb-14", sum(&e.coulomb_14)),
            ("Bond", term(F::Bonds)),
            ("U-B", term(F::UreyBradleyPotential)),
            ("Proper Dih.", term(F::ProperDihedrals)),
            ("Improper Dih.", term(F::ImproperDihedrals)),
            ("CMAP Dih.", term(F::DihedralEnergyCorrectionMap)),
        ];
        let largest = terms.iter().map(|t| t.1.abs()).fold(0.0, f64::max);
        let mut potential = 0.0;
        let entries = ours.entries;
        for (term, ours) in terms {
            // A term GROMACS does not print has no interactions.
            assert_energy(name, term, ours, want.get(term).copied().unwrap_or(0.0), entries, 0.0);
            potential += ours;
        }
        assert_energy(name, "Potential", potential, want["Potential"], entries, largest);
    }
}

#[test]
fn short_range_energies_with_pme_match_mdrun() {
    let ours = evaluate("mdrun/methanol-pme.tpr");
    let want = energies("methanol-pme");
    let (c, v) = (&ours.nonbonded.coulomb, &ours.nonbonded.vdw);
    assert_eq!(c.len(), 4);
    // The energies of single pairs and the self-energies are of this size and cancel.
    let scale = 100.0;
    for (term, e) in [
        ("Coulomb (SR)", sum(c)),
        ("LJ (SR)", sum(v)),
        ("Coul-SR:Methanol-Methanol", f64::from(c[0])),
        ("LJ-SR:Methanol-Methanol", f64::from(v[0])),
        ("Coul-SR:Methanol-SOL", f64::from(c[1]) + f64::from(c[2])),
        ("LJ-SR:Methanol-SOL", f64::from(v[1]) + f64::from(v[2])),
        ("Coul-SR:SOL-SOL", f64::from(c[3])),
        ("LJ-SR:SOL-SOL", f64::from(v[3])),
    ] {
        assert_energy("methanol-pme", term, e, want[term], ours.entries, scale);
    }

    let ours = evaluate("tpr/argon5832-ljpme.tpr");
    let want = energies("argon5832-ljpme");
    let lj = sum(&ours.nonbonded.vdw);
    assert_energy("argon5832-ljpme", "LJ (SR)", lj, want["LJ (SR)"], ours.entries, 0.0);
    assert_energy("argon5832-ljpme", "Coulomb (SR)", sum(&ours.nonbonded.coulomb), 0.0, 0, 0.0);
}
