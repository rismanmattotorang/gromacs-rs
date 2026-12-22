// SPDX-License-Identifier: LGPL-2.1-or-later
//! Tests of PDB files (`gmx_io::pdb`); no oracle needed.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::GmxError;
use gmx_core::pbc::PbcType;
use gmx_io::pdb::{self, AtomRecord, PdbWriteOptions};
use gmx_testkit::{Gen, refdata};

const WATER: &str = "\
TITLE     Water
REMARK    THIS IS A SIMULATION BOX
CRYST1   18.621   20.000   30.000  90.00  90.00  60.00 P 1           1
MODEL        1
ATOM      1  OW  SOL A   1       2.300   6.280   1.130  1.00  0.00           O  \n\
ATOM      2  HW1 SOL A   1       1.370   6.260   1.500  1.00  0.00           H  \n\
HETATM    3 CL   CL  A   2A     -4.000   5.000   6.000  0.50 12.34          Cl1-
TER
ENDMDL
CONECT    1    2
CONECT    2    1    3
";

#[test]
fn fields_are_read_from_their_columns() {
    let m = pdb::read_conf(WATER.as_bytes()).unwrap();
    assert_eq!((m.title.as_str(), m.model, m.pbc_type), ("Water", Some(1), PbcType::Xyz));
    assert_eq!(m.x[1], [0.137, 0.626, 0.15]);
    assert!((m.box_[1][0] - 1.0).abs() < 1e-6 && (m.box_[1][1] - 3f32.sqrt()).abs() < 1e-6);
    assert_eq!(m.residues.len(), 2);
    assert_eq!((m.residues[1].number, m.residues[1].insertion_code), (2, b'A'));
    let ion = &m.atoms[2];
    assert_eq!((ion.record, ion.serial, ion.residue), (AtomRecord::Hetatm, 3, 1));
    assert_eq!((ion.name.as_str(), ion.column_name.as_str()), ("CL", "CL"));
    assert_eq!((ion.occupancy, ion.b_factor), (0.5, 12.34));
    // One column off, as in GROMACS (F-62).
    assert_eq!(ion.element, "l1");
    // The connections come after the model.
    assert!(m.connections.pairs().is_empty());
}

#[test]
fn connections_are_kept_once() {
    let text = WATER.replace("ENDMDL\n", "") + "CONECT    2    3 x   4\nCONECT\nCONECT    5\n";
    let c = pdb::read_conf(text.as_bytes()).unwrap().connections;
    assert_eq!(c.pairs(), [(0, 1), (1, 2)]);
    assert!(c.contains(2, 1) && c.contains(1, 2) && !c.contains(0, 2));
}

#[test]
fn anisotropic_displacements_go_to_the_last_atom_with_the_number() {
    let atom = WATER.lines().nth(4).unwrap();
    let good = "ANISOU    1  OW  SOL A   1       10     20     30     -4     -5     -6";
    let text = format!("{atom}\n{atom}\n{good}\n");
    let m = pdb::read_conf(text.as_bytes()).unwrap();
    assert_eq!(m.atoms[0].anisotropic, None);
    assert_eq!(m.atoms[1].anisotropic, Some([10, 20, 30, -4, -5, -6]));
    // A later record that cannot be read takes them away again.
    let m = pdb::read_conf(format!("{text}{}\n", &good[..50]).as_bytes()).unwrap();
    assert_eq!(m.atoms[1].anisotropic, None);
}

#[test]
fn short_lines_have_empty_fields() {
    let text = format!("{}\nATOM      5  N\n", &WATER.lines().nth(4).unwrap()[..54]);
    let m = pdb::read_conf(text.as_bytes()).unwrap();
    assert_eq!((m.atoms[0].occupancy, m.atoms[0].b_factor), (0.0, 0.0));
    assert_eq!((m.atoms[0].element.as_str(), m.atoms[1].name.as_str()), ("", "N"));
    assert_eq!(m.x[1], [0.0; 3]);
}

#[test]
fn unit_cells_without_enough_numbers_are_errors() {
    for line in [
        "CRYST1   10.000   10.000   10.000  90.00  90.00",
        "CRYST1 100.0001000.000   10.000  90.00  90.00  90.00",
        "CRYST1 10 10 10 x 90 90",
    ] {
        let line = format!("{line:<55}P 1");
        assert!(
            matches!(pdb::read_conf(line.as_bytes()), Err(GmxError::InvalidInput(_))),
            "{line}"
        );
    }
    // Without a space group nothing is used.
    let m = pdb::read_conf(b"CRYST1   10.000\nATOM  \n").unwrap();
    assert_eq!((m.pbc_type, m.box_), (PbcType::Unset, [[0.0; 3]; 3]));
}

/// Writing and reading again keeps coordinates, names and residues of upstream's files.
#[test]
fn structures_survive_a_round_trip() {
    let mut atoms = 0;
    for name in ["A", "E", "chainTer", "cyc-prot", "popc", "spc216", "tip4p"] {
        let bytes = std::fs::read(refdata::path(&format!("gmxpreprocess/{name}.pdb"))).unwrap();
        let m = pdb::read_conf(&bytes).unwrap();
        let mut out = Vec::new();
        pdb::write_model(&mut out, &m, &PdbWriteOptions::default()).unwrap();
        let back = pdb::read_conf(&out).unwrap();
        assert_eq!(back.x, m.x, "{name}");
        assert_eq!(back.title, m.title, "{name}");
        assert_eq!(back.residues.len(), m.residues.len(), "{name}");
        for (a, b) in back.atoms.iter().zip(&m.atoms) {
            assert_eq!((&a.name, a.residue, a.record), (&b.name, b.residue, b.record), "{name}");
            assert_eq!((a.occupancy, a.b_factor), (b.occupancy, b.b_factor), "{name}");
        }
        // A second round changes nothing any more.
        let mut again = Vec::new();
        pdb::write_model(&mut again, &back, &PdbWriteOptions::default()).unwrap();
        let third = pdb::read_conf(&again).unwrap();
        assert_eq!(third.x, back.x);
        atoms += m.atoms.len();
    }
    assert!(atoms > 1500, "{atoms}");
}

#[test]
fn models_are_read_one_after_another() {
    let text = WATER.repeat(3) + "END\n";
    let models = pdb::read_models(text.as_bytes()).unwrap();
    assert_eq!(models.len(), 3);
    assert_eq!(models[2].x, models[0].x);
    // These follow the previous model.
    assert_eq!(models[1].connections.pairs(), [(0, 1), (1, 2)]);
    assert!(pdb::read_models(b"END\n").unwrap().is_empty());
}

#[test]
fn bad_indices_are_refused() {
    let mut m = pdb::read_conf(WATER.as_bytes()).unwrap();
    let mut out = Vec::new();
    let options = PdbWriteOptions { atoms: Some(&[3]), ..PdbWriteOptions::default() };
    assert!(pdb::write_model(&mut out, &m, &options).is_err());
    m.atoms[0].residue = 2;
    assert!(pdb::write_model(&mut out, &m, &PdbWriteOptions::default()).is_err());
    m.atoms[0].residue = 0;
    m.x.pop();
    assert!(pdb::write_model(&mut out, &m, &PdbWriteOptions::default()).is_err());
    assert!(out.is_empty());
}

#[test]
fn damaged_files_do_not_panic() {
    let mut g = Gen::new(0x7064_7201);
    for _ in 0..20_000 {
        let mut data = WATER.as_bytes().to_vec();
        for _ in 0..=g.below(6) {
            let at = g.below(data.len() as u64) as usize;
            if g.chance(0.3) {
                data.truncate(at + 1);
            } else {
                data[at] = g.pick(b"\n\n \0\xff9-.;:MA");
            }
        }
        if let Ok(models) = pdb::read_models(&data) {
            for m in models {
                let mut out = Vec::new();
                pdb::write_model(&mut out, &m, &PdbWriteOptions::default()).unwrap();
            }
        }
    }
}

#[test]
fn hydrogens_and_dummy_masses_are_known_by_name() {
    let hydrogen = ["H", " HW1", "1HB", "H1'"];
    assert!(hydrogen.iter().all(|n| pdb::is_hydrogen(n)));
    assert!(["OH", "", "11H", "CH"].iter().all(|n| !pdb::is_hydrogen(n)));
    assert!(pdb::is_dummy_mass("MW1 ") && pdb::is_dummy_mass("M2"));
    assert!(!pdb::is_dummy_mass("MG") && !pdb::is_dummy_mass("CM1") && !pdb::is_dummy_mass(""));
}

#[test]
fn many_anisotropic_records_take_linear_time() {
    let atoms = "ATOM\n".repeat(200_000);
    let text = atoms + &"ANISOU    5\n".repeat(200_000);
    let start = std::time::Instant::now();
    assert_eq!(pdb::read_conf(text.as_bytes()).unwrap().atoms.len(), 200_000);
    assert!(start.elapsed().as_secs() < 20);
}

#[test]
fn residues_are_compared_by_their_bytes() {
    let line = |c: u8| {
        let mut l = WATER.lines().nth(4).unwrap().as_bytes().to_vec();
        l[17] = c;
        l.push(b'\n');
        l
    };
    let m = pdb::read_conf(&[line(0xe9), line(0xe8), line(0xe8)].concat()).unwrap();
    assert_eq!(m.residues.len(), 2);
}

#[test]
fn what_is_written_from_short_lines_can_be_read() {
    let m = pdb::read_conf(b"TITLE     x\nATOM      5  N\n").unwrap();
    let mut out = Vec::new();
    pdb::write_model(&mut out, &m, &PdbWriteOptions::default()).unwrap();
    assert_eq!(pdb::read_conf(&out).unwrap().residues, m.residues);
}

#[test]
fn a_file_without_atoms_keeps_title_and_cell() {
    let text: String = WATER.lines().take(3).map(|l| format!("{l}\n")).collect();
    let m = pdb::read_conf(text.as_bytes()).unwrap();
    assert_eq!((m.title.as_str(), m.pbc_type), ("Water", PbcType::Xyz));
    // The angles do not matter for the cell that stands for no periodicity.
    let line = format!("{:<55}P 1", "CRYST1    1.000    1.000    1.000");
    assert_eq!(pdb::read_conf(line.as_bytes()).unwrap().pbc_type, PbcType::No);
}
