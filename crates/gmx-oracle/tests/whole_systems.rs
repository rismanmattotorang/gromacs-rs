// SPDX-License-Identifier: LGPL-2.1-or-later
//! T1 tests of the short-range and listed forces of whole systems against `gmx mdrun`.
//!
//! The reference files (`tests/refdata/mdrun`) were written by the pinned GROMACS with its
//! own pair search and the plain 4x4 kernel, so the port differs by the rounding of another
//! order of summation. No oracle is needed.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use gmx_core::RVec;
use gmx_core::pbc::{NUM_SHIFT_VECTORS, Pbc, PbcType, calc_shifts};
use gmx_integrate::energy::data::{EnergyData, PairEnergy};
use gmx_integrate::forces::{ForceCalculator, ForceStep, StepForces, check_potential_energy};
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
use gmx_testkit::refdata;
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
    step: StepForces,
    energies: EnergyData,
    /// The non-bonded forces, and the same with the two atoms of every pair in swapped roles.
    nonbonded: [Vec<RVec>; 2],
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

/// The first step of a run input file.
fn evaluate(path: &str) -> Forces {
    let tpr = tpr::read(&std::fs::read(refdata::path(path)).unwrap()).unwrap();
    let (ir, mtop, state) = (tpr.ir.unwrap(), tpr.mtop.unwrap(), tpr.state);
    let b = state.box_;
    let mut x = state.x.unwrap();
    let n = x.len();
    let mut calculator = ForceCalculator::new(&ir, &mtop, &x).unwrap();
    // `mdrun` places the virtual sites before the forces.
    let pbc_type = [PbcType::Xyz, PbcType::No, PbcType::XY][ir.pbc_type as usize];
    let pbc = Pbc::new(pbc_type, &b).unwrap();
    calculator.virtual_sites().construct_positions(&mut x, Some(&pbc)).unwrap();
    let mut energies = EnergyData::new(calculator.num_energy_groups(), 0);
    let mut step = StepForces::default();
    let all = ForceStep { search: true, virial: true, energy: true };
    calculator.calculate(all, 0.0, &b, &mut x, None, &mut energies, &mut step).unwrap();
    check_potential_energy(0, true, &energies, &ir).unwrap();

    // The non-bonded forces alone, twice.
    let top = LocalTopology::generate(&mtop, false).unwrap();
    let charge: Vec<f32> = mtop.atoms().map(|a| a.atom.q).collect();
    let atom_type: Vec<u32> = mtop.atoms().map(|a| u32::from(a.atom.type_)).collect();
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
    let rule = if ir.ljpme_combination_rule == 1 {
        LjPmeCombination::LorentzBerthelot
    } else {
        LjPmeCombination::Geometric
    };
    let lj = LjParameters::new(nbfp, (ic.vdw.type_ == VdwType::Pme).then_some(rule)).unwrap();
    let kernel = ReferenceKernel::new(&ic, &tables, &lj).unwrap();
    let search =
        SearchAtoms { has_lj: &vec![true; n], has_charge: &vec![true; n], exclusions: &top.excls };
    let list = atom_pair_list(&x, pbc_type, &b, ir.rlist, &search).unwrap();
    let atoms =
        KernelAtoms { x: &x, charge: &charge, atom_type: &atom_type, energy_group: &vec![0; n] };
    let run = |list: &PairList| {
        let mut out = KernelOutput::new(n, 1);
        kernel.run(list, &atoms, &calc_shifts(&b), false, &mut out).unwrap();
        out.f
    };
    let nonbonded = [run(&list), run(&swapped(&list))];
    let norm = norm_of_difference(&nonbonded[0], &vec![[0.0; 3]; n]);
    without_virial(&mut calculator, &b, &x, &energies, &step, norm);
    Forces { step, energies, nonbonded, pairs: list.j.len() - n, entries: list.i.len() }
}

/// Leaving out the virial or the energies changes nothing else but the last bits, from
/// another order of summation and, without energies, another kernel for dihedrals.
fn without_virial(
    calculator: &mut ForceCalculator,
    b: &[RVec; 3],
    x: &[RVec],
    energies: &EnergyData,
    all: &StepForces,
    norm: f64,
) {
    for step in [ForceStep { energy: true, ..ForceStep::default() }, ForceStep::default()] {
        let mut e = EnergyData::new(calculator.num_energy_groups(), 0);
        let mut out = StepForces::default();
        let mut same = x.to_vec();
        calculator.calculate(step, 0.0, b, &mut same, None, &mut e, &mut out).unwrap();
        assert_eq!(same, x);
        assert_eq!((out.virial, out.dipole), ([[0.0; 3]; 3], all.dipole));
        let difference = norm_of_difference(&out.f, &all.f) / norm;
        assert!(difference < 5e-6, "{difference}");
        let potential = F::PotentialEnergy.index();
        assert_eq!(e.term[potential], if step.energy { energies.term[potential] } else { 0.0 });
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
        "alanine-field",
        "spc216-ewald",
    ] {
        let ours = evaluate(&format!("mdrun/{name}.tpr"));
        let data = std::fs::read(refdata::path(&format!("mdrun/{name}.trr"))).unwrap();
        let frame = trr::read_frame(&mut XdrReader::new(&data)).unwrap().unwrap();
        let theirs = frame.f.unwrap().to_f32();
        let largest = theirs.iter().map(|&f| size(f)).fold(0.0, f64::max);
        let zero = vec![[0.0; 3]; theirs.len()];
        // The structure of villin is a minimum of the energy with PME: bonded and other
        // forces cancel to at most 1.4. There the non-bonded ones are the measure.
        let norm = match name {
            "villin-pme" => norm_of_difference(&ours.nonbonded[0], &zero),
            _ => norm_of_difference(&theirs, &zero),
        };
        let worst = largest_difference(&ours.step.f, &theirs);
        let rms = norm_of_difference(&ours.step.f, &theirs) / norm;
        let worst_swap = largest_difference(&ours.nonbonded[0], &ours.nonbonded[1]);
        let rms_swap = norm_of_difference(&ours.nonbonded[0], &ours.nonbonded[1]) / norm;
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
        // of SPECS §13 (5e-6) holds. It does not for villin in vacuum (F-41).
        assert!(worst < 1.5 * worst_swap, "{name}: {worst}");
        assert!(rms <= 5e-6_f64.max(1.5 * rms_swap), "{name}: {rms}");
        assert!(rms_swap < 2.5e-5, "{name}: {rms_swap}");

        let mut want = energies(name);
        if name == "villin-pme" {
            // GROMACS loses 0.265 of the sum over the large grid to single precision (F-48,
            // `energy_of_a_large_grid` in `differential_pme.rs` shows both sums).
            for term in ["Coul. recip.", "Potential"] {
                *want.get_mut(term).unwrap() += 749.296 - 749.031;
            }
        }
        let term = |f: F| f64::from(ours.energies.term[f.index()]);
        let terms = [
            ("LJ (SR)", F::LennardJonesShortRange),
            ("Coulomb (SR)", F::CoulombShortRange),
            ("Coul. recip.", F::CoulombReciprocalSpace),
            ("LJ recip.", F::LennardJonesReciprocalSpace),
            ("LJ-14", F::LennardJones14),
            ("Coulomb-14", F::Coulomb14),
            ("Bond", F::Bonds),
            ("Angle", F::Angles),
            ("U-B", F::UreyBradleyPotential),
            ("Proper Dih.", F::ProperDihedrals),
            ("Per. Imp. Dih.", F::PeriodicImproperDihedrals),
            ("Improper Dih.", F::ImproperDihedrals),
            ("CMAP Dih.", F::DihedralEnergyCorrectionMap),
            ("Position Rest.", F::PositionRestraints),
        ]
        .map(|(name, f)| (name, term(f)));
        let largest = terms.iter().map(|t| t.1.abs()).fold(0.0, f64::max);
        let mut potential = 0.0;
        let entries = ours.entries;
        for (term, ours) in terms {
            // A term GROMACS does not print has no interactions.
            assert_energy(name, term, ours, want.get(term).copied().unwrap_or(0.0), entries, 0.0);
            potential += ours;
        }
        assert!((potential - term(F::PotentialEnergy)).abs() < 2e-6 * largest);
        assert_energy(name, "Potential", potential, want["Potential"], entries, largest);
    }
}

#[test]
fn short_range_energies_with_pme_match_mdrun() {
    let ours = evaluate("mdrun/methanol-pme.tpr");
    let want = energies("methanol-pme");
    let pair = |p: PairEnergy| &ours.energies.group_pairs[p as usize];
    let (c, v) = (pair(PairEnergy::CoulombShortRange), pair(PairEnergy::LennardJonesShortRange));
    assert_eq!(c.len(), 4);
    // The energies of single pairs and the self-energies are of this size and cancel.
    let scale = 100.0;
    for (term, e) in [
        ("Coulomb (SR)", sum(c)),
        ("LJ (SR)", sum(v)),
        ("Coul-SR:Methanol-Methanol", f64::from(c[0])),
        ("LJ-SR:Methanol-Methanol", f64::from(v[0])),
        ("Coul-SR:Methanol-SOL", f64::from(c[1])),
        ("LJ-SR:Methanol-SOL", f64::from(v[1])),
        ("Coul-SR:SOL-SOL", f64::from(c[3])),
        ("LJ-SR:SOL-SOL", f64::from(v[3])),
    ] {
        assert_energy("methanol-pme", term, e, want[term], ours.entries, scale);
    }

    let ours = evaluate("tpr/argon5832-ljpme.tpr");
    let want = energies("argon5832-ljpme");
    let term = |f: F| f64::from(ours.energies.term[f.index()]);
    let lj = term(F::LennardJonesShortRange);
    assert_energy("argon5832-ljpme", "LJ (SR)", lj, want["LJ (SR)"], ours.entries, 0.0);
    assert_energy("argon5832-ljpme", "Coulomb (SR)", term(F::CoulombShortRange), 0.0, 0, 0.0);
}

/// The virial of the systems without constraints, whose part `mdrun` adds.
#[test]
fn virials_match_mdrun() {
    for name in ["villin-rf", "villin-pme", "villin-disp"] {
        let ours = evaluate(&format!("mdrun/{name}.tpr"));
        let want = energies(name);
        // The contributions of the non-bonded pairs and the bonds are of this size.
        let scale = 3000.0;
        for (i, a) in ["X", "Y", "Z"].into_iter().enumerate() {
            for (j, b) in ["X", "Y", "Z"].into_iter().enumerate() {
                let term = format!("Vir-{a}{b}");
                let v = f64::from(ours.step.virial[i][j]);
                assert_energy(name, &term, v, want[&term], ours.entries, scale);
            }
        }
        let correction = want.get("Disper. corr.").copied().unwrap_or(0.0);
        let term = |f: F| f64::from(ours.energies.term[f.index()]);
        assert_energy(name, "Disper. corr.", term(F::DispersionCorrection), correction, 0, 0.0);
        let pressure = want.get("Pres. DC").copied().unwrap_or(0.0);
        let ours = term(F::PressureDispersionCorrection);
        assert_energy(name, "Pres. DC", ours, pressure, 0, 0.0);
    }
}
