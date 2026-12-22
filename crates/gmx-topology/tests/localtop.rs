// SPDX-License-Identifier: LGPL-2.1-or-later
//! The local topology of small hand-made systems.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::GmxError;
use gmx_topology::localtop::is_perturbed;
use gmx_topology::{
    Atom, FfParams, IParams, InteractionFunction as F, InteractionLists, ListOfLists,
    LocalTopology, MolBlock, MolType, Mtop,
};

fn harmonic(r_b: f32) -> IParams {
    IParams::Harmonic { r_a: 0.1, kr_a: 5.0, r_b, kr_b: 5.0 }
}

fn posres(fc_b: f32) -> IParams {
    IParams::PositionRestraint {
        pos0_a: [0.0; 3],
        fc_a: [1.0; 3],
        pos0_b: [0.0; 3],
        fc_b: [fc_b; 3],
    }
}

/// Two molecules of three atoms and one single atom.
fn system() -> Mtop {
    let mut chain = MolType::default();
    chain.atoms.atom = vec![Atom { q: 0.5, q_b: 0.5, ..Default::default() }; 3];
    chain.ilist[F::Bonds].push(1, &[0, 1]);
    chain.ilist[F::Bonds].push(0, &[1, 2]);
    chain.ilist[F::Constraints].push(3, &[0, 1]);
    chain.ilist[F::ConstraintsNoCoupling].push(4, &[0, 2]);
    chain.ilist[F::PositionRestraints].push(2, &[2]);
    chain.excls = ListOfLists::new(vec![0, 2, 3, 3], vec![1, 0, 0]).unwrap();
    let mut ion = MolType::default();
    ion.atoms.atom = vec![Atom::default()];
    ion.excls = ListOfLists::new(vec![0, 1], vec![0]).unwrap();
    let constraint = IParams::Constraint { d_a: 0.1, d_b: 0.1 };
    Mtop {
        ffparams: FfParams {
            iparams: vec![harmonic(0.1), harmonic(0.2), posres(1.0), constraint, constraint],
            functype: vec![
                F::Bonds,
                F::Bonds,
                F::PositionRestraints,
                F::Constraints,
                F::ConstraintsNoCoupling,
            ],
            ..Default::default()
        },
        moltype: vec![chain, ion],
        molblock: vec![
            MolBlock {
                type_: 0,
                nmol: 2,
                posres_xa: (0..6).map(|i| [i as f32; 3]).collect(),
                posres_xb: vec![],
            },
            MolBlock { type_: 1, nmol: 1, ..Default::default() },
        ],
        natoms: 7,
        ..Default::default()
    }
}

#[test]
fn molecules_are_expanded_with_global_indices() {
    let top = LocalTopology::generate(&system(), false).unwrap();
    assert_eq!(top.il[F::Bonds].iatoms, [1, 0, 1, 0, 1, 2, 1, 3, 4, 0, 4, 5]);
    // Both kinds of constraints, molecule by molecule.
    assert_eq!(top.il[F::Constraints].iatoms, [3, 0, 1, 4, 0, 2, 3, 3, 4, 4, 3, 5]);
    assert!(top.il[F::ConstraintsNoCoupling].is_empty());
    // Every position restraint has parameters of its own.
    assert_eq!(top.il[F::PositionRestraints].iatoms, [0, 2, 1, 5]);
    let IParams::PositionRestraint { pos0_a, pos0_b, fc_a, .. } = top.iparams_posres[1] else {
        panic!("{:?}", top.iparams_posres);
    };
    assert_eq!((pos0_a, pos0_b, fc_a), ([5.0; 3], [5.0; 3], [1.0; 3]));
    assert_eq!(top.excls.ranges, [0, 2, 3, 3, 5, 6, 6, 7]);
    assert_eq!(top.excls.elements, [1, 0, 0, 4, 3, 3, 6]);
    assert!(top.perturbed.is_none() && !top.has_perturbed(F::Bonds));
}

#[test]
fn perturbed_interactions_go_to_the_end() {
    let mut mtop = system();
    let top = LocalTopology::generate(&mtop, true).unwrap();
    assert_eq!(top.il[F::Bonds].iatoms, [0, 1, 2, 0, 4, 5, 1, 0, 1, 1, 3, 4]);
    let sorting = top.perturbed.as_ref().unwrap();
    assert!(sorting.any);
    assert_eq!(sorting.num_nonperturbed[F::Bonds.index()], 6);
    assert!(top.has_perturbed(F::Bonds) && !top.has_perturbed(F::PositionRestraints));
    // Restraints are judged by their own parameters (F-32).
    mtop.molblock[0].posres_xb = mtop.molblock[0].posres_xa.clone();
    mtop.molblock[0].posres_xb[5][1] += 0.5;
    let top = LocalTopology::generate(&mtop, true).unwrap();
    assert_eq!(top.il[F::PositionRestraints].iatoms, [0, 2, 1, 5]);
    assert_eq!(top.perturbed.unwrap().num_nonperturbed[F::PositionRestraints.index()], 2);
    // A perturbed charge moves a 1-4 pair with equal parameters.
    let lj = IParams::Lj14 { c6_a: 1.0, c12_a: 1.0, c6_b: 1.0, c12_b: 1.0 };
    mtop.ffparams.iparams.push(lj);
    mtop.ffparams.functype.push(F::LennardJones14);
    mtop.moltype[0].ilist[F::LennardJones14].push(5, &[0, 1]);
    mtop.moltype[0].ilist[F::LennardJones14].push(5, &[1, 2]);
    mtop.moltype[0].atoms.atom[0].q_b = 0.0;
    let top = LocalTopology::generate(&mtop, true).unwrap();
    assert_eq!(top.il[F::LennardJones14].iatoms, [5, 1, 2, 5, 4, 5, 5, 0, 1, 5, 3, 4]);
}

#[test]
fn an_exclusion_group_excludes_all_its_atoms_from_each_other() {
    let mut mtop = system();
    mtop.intermolecular_exclusion_group = vec![0, 4, 6];
    let top = LocalTopology::generate(&mtop, false).unwrap();
    let lists: Vec<_> = (0..7).map(|i| top.excls.list(i).to_vec()).collect();
    assert_eq!(
        lists,
        [vec![0, 1, 4, 6], vec![0], vec![], vec![3, 4], vec![0, 3, 4, 6], vec![], vec![0, 4, 6]]
    );
    for bad in [vec![4, 0], vec![0, 0], vec![0, 7], vec![-1, 2]] {
        mtop.intermolecular_exclusion_group = bad;
        let r = LocalTopology::generate(&mtop, false);
        assert!(matches!(r, Err(GmxError::InvalidInput(_))));
    }
}

#[test]
fn inconsistent_topologies_are_errors() {
    let refused = |change: &dyn Fn(&mut Mtop)| {
        let mut m = system();
        change(&mut m);
        let r = LocalTopology::generate(&m, true);
        assert!(matches!(r, Err(GmxError::InvalidInput(_))), "{r:?}");
    };
    refused(&|m| m.molblock[0].type_ = 9);
    refused(&|m| m.molblock[0].type_ = -1);
    refused(&|m| m.moltype[0].ilist[F::Bonds].push(0, &[0, 3]));
    refused(&|m| m.moltype[0].ilist[F::Bonds].push(99, &[0, 1]));
    refused(&|m| m.moltype[0].ilist[F::Bonds].iatoms.push(0));
    refused(&|m| m.molblock[0].posres_xa.clear());
    refused(&|m| m.molblock[1].nmol = i32::MAX);
    refused(&|m| m.ffparams.iparams[2] = harmonic(0.1));
    refused(&|m| m.molblock[0].nmol = -1);
    // Position restraints between molecules have no reference positions.
    for ftype in [F::PositionRestraints, F::FlatBottomedPositionRestraints] {
        refused(&|m| {
            let mut inter = InteractionLists::default();
            inter[ftype].push(2, &[4]);
            m.intermolecular_ilist = Some(inter);
        });
    }
    // Exclusions of atoms that do not exist, or not one list per atom.
    refused(&|m| m.moltype[0].excls.elements[0] = 3);
    refused(&|m| m.moltype[0].excls.elements[0] = i32::MAX);
    refused(&|m| m.moltype[0].excls = ListOfLists::default());
    refused(&|m| m.moltype[0].excls.ranges.clear());
    refused(&|m| m.moltype[0].excls.ranges[1] = 9);
    let mut torsion =
        IParams::ProperDihedral { phi_a: 1.0, cp_a: 1.0, mult: 1, phi_b: 1.0, cp_b: 1.0 };
    assert!(!is_perturbed(F::RestrictedTorsionPotential, &torsion).unwrap());
    if let IParams::ProperDihedral { cp_b, .. } = &mut torsion {
        *cp_b = 2.0;
    }
    assert!(is_perturbed(F::RestrictedTorsionPotential, &torsion).is_err());
    assert!(is_perturbed(F::ProperDihedrals, &torsion).unwrap());
}
