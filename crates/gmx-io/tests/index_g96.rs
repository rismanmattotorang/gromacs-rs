// SPDX-License-Identifier: LGPL-2.1-or-later
//! Index files and GROMOS-96 files without the oracle: refused input, and what the port
//! does where GROMACS reads or writes wrong data.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use gmx_core::{GmxError, GmxResult};
use gmx_io::g96::{self, G96Frame, G96Reader};
use gmx_io::gro::GroAtom;
use gmx_io::index::{self, IndexGroup, ResidueTypes};
use gmx_testkit::Gen;
use gmx_topology::Atoms;
use gmx_topology::atoms::{Atom, ResInfo};

fn is_invalid<T>(r: GmxResult<T>) -> bool {
    matches!(r, Err(GmxError::InvalidInput(_)))
}

#[test]
fn malformed_index_files_are_errors() {
    for text in ["1 2 3\n[ a ]\n", "[ a \n1 2\n", "[ ]\n1\n"] {
        assert!(is_invalid(index::read(text.as_bytes())), "{text:?}");
    }
    let line = |n: usize| format!("[ a ]\n{:>n$}\n", 7);
    assert_eq!(index::read(line(4095).as_bytes()).unwrap()[0].atoms, [6]);
    assert!(is_invalid(index::read(line(4096).as_bytes())));
    assert_eq!(index::read(b"").unwrap(), []);
    assert_eq!(index::read(b"; only a comment").unwrap(), []);

    let group = |atoms: &[i32]| IndexGroup { name: "g".into(), atoms: atoms.to_vec() };
    assert!(group(&[0, 4]).check(5).is_ok());
    assert!(is_invalid(group(&[0, 5]).check(5)));
    assert!(is_invalid(group(&[-1]).check(5)));
}

#[test]
fn residue_types_and_group_names() {
    let types = ResidueTypes::parse(b"ALA Protein ; comment\nALA Water\n\nSOL\tWater\n").unwrap();
    assert_eq!(types.type_of("ALA"), "Protein");
    assert_eq!((types.type_of("SOL"), types.type_of("sol")), ("Water", "Other"));
    assert!(is_invalid(ResidueTypes::parse(b"ALA\n")));
    assert!(is_invalid(ResidueTypes::parse(b"ALA Protein x\n")));

    let names = ["Protein", "Protein-H", "SOL", "non-Water", "Water"];
    let find = |name| index::find_group(name, &names).unwrap();
    assert_eq!(find("protein"), Some(0));
    assert_eq!(find("PROTEIN_h"), Some(1));
    assert_eq!(find("so"), Some(2));
    assert_eq!(find("n-w"), Some(3));
    assert_eq!(find("lipid"), None);
    // Several begin with it.
    assert!(is_invalid(index::find_group("prot", &names)));

    let mut atoms = Atoms { atom: vec![Atom::default()], ..Atoms::default() };
    assert_eq!(index::default_groups(&atoms, &types).unwrap().len(), 1);
    atoms.resinfo.push(Default::default());
    assert!(is_invalid(index::default_groups(&atoms, &types)));
    atoms.atomname.push("X".into());
    assert!(index::default_groups(&atoms, &types).is_ok());
    // Two other kinds of residues: only the first gets a group of its kind, then every
    // residue name gets one.
    let types = ResidueTypes::parse(b"LIP Lipid\nGLC Sugar\n").unwrap();
    let mut two = Atoms::default();
    for (r, name) in ["LIP", "GLC"].into_iter().enumerate() {
        two.atom.push(Atom { resind: r as i32, ..Atom::default() });
        two.atomname.push("C1".into());
        two.resinfo.push(ResInfo { name: name.into(), nr: 1, ic: b' ' });
    }
    let groups = index::default_groups(&two, &types).unwrap();
    let names: Vec<&str> = groups.iter().map(|g| g.name.as_str()).collect();
    assert_eq!(names, ["System", "Lipid", "LIP", "GLC"]);

    atoms.atom[0].resind = 1;
    assert!(is_invalid(index::default_groups(&atoms, &types)));
}

const LINE: &str = "    1 SOL   OW         1    0.100000000    0.200000000    0.300000000\n";

fn file(blocks: &str) -> String {
    format!("TITLE\nwater\nsecond line\nEND\n{blocks}")
}

#[test]
fn malformed_g96_files_are_errors() {
    let read = |blocks: &str| g96::read_conf(file(blocks).as_bytes());
    let (title, frame) = read(&format!("POSITION\n{LINE}{LINE}END\n")).unwrap();
    assert_eq!((title.as_str(), frame.x.len(), frame.v), ("water", 2, None));
    for blocks in [
        String::new(),
        "POSITION\nEND\n".to_owned(),
        // GROMACS reads the coordinates of the first atom again for the second.
        format!("POSITION\n{LINE}    1 SOL\nEND\n"),
        format!("POSITION\n{LINE}\nEND\n"),
        format!("POSITION\n{LINE}    1 SOL   HW1        2    0.1    0.2\nEND\n"),
        "POSITIONRED\n0.1 0.2 x\nEND\n".to_owned(),
        "TIMESTEP\nEND\n".to_owned(),
        "TIMESTEP\n 12\nEND\n".to_owned(),
        "TIMESTEP\n# only a comment\n".to_owned(),
        "POSITIONRED\n1 2 3\nEND\nVELOCITYRED\n1 2 3\n4 5 6\nEND\n".to_owned(),
        "POSITIONRED\n1 2 3\nEND\nBOX\n1 2\nEND\n".to_owned(),
        "POSITIONRED\n1 2 3\n4 5 6\nEND\nVELOCITYRED\n1 2 3\nEND\nBOX\n1 1 1\nEND\n".to_owned(),
        "POSITIONRED\n1 2 3\nEND\nVELOCITYRED\nEND\n".to_owned(),
        "POSITIONRED\n1 2 0x\nEND\n".to_owned(),
        "POSITIONRED\n1 2 3\0\nEND\n".to_owned(),
        format!("POSITIONRED\n{:>4095}\nEND\n", "1 2 3"),
        format!("POSITIONRED\n1 2 3\r{:>4095}\nEND\n", ""),
    ] {
        assert!(is_invalid(read(&blocks)), "{blocks:?}");
    }
    assert!(is_invalid(g96::read_conf(b"POSITIONRED\n1 2 3\nEND\n")), "no title");
}

#[test]
fn frames_end_where_the_next_begins() {
    let text = file(
        "TIMESTEP\n 1 0.5\nEND\nPOSITIONRED\n1 2 3\nEND\nTIMESTEP\n 2 1.0\nEND\n\
         POSITIONRED\n4 5 6\nEND\nPOSITIONRED\n7 8 9\nEND\nBOX\n1 1 1\nEND\n",
    );
    let mut r = G96Reader::new(text.as_bytes()).unwrap();
    let mut next = || r.read_frame().unwrap().map(|f| (f.step_time, f.x[0][0], f.box_.is_some()));
    assert_eq!(next(), Some((Some((1, 0.5)), 1.0, false)));
    assert_eq!(next(), Some((Some((2, 1.0)), 4.0, false)));
    assert_eq!(next(), Some((None, 7.0, true)));
    assert_eq!(next(), None);
}

#[test]
fn velocities_after_the_last_box_are_an_error() {
    let text = file("POSITIONRED\n1 2 3\nEND\nBOX\n1 1 1\nEND\nVELOCITYRED\n1 2 3\nEND\n");
    let mut r = G96Reader::new(text.as_bytes()).unwrap();
    assert!(r.read_frame().unwrap().is_some());
    assert!(is_invalid(r.read_frame()));
}

#[test]
fn long_names_keep_the_velocities_in_their_columns() {
    let atom = GroAtom { resnr: 1, resname: "LONGNAME".into(), name: "ATOMNAME".into() };
    let frame = G96Frame {
        atoms: Some(vec![atom]),
        x: vec![[1.0, 2.0, 3.0]],
        v: Some(vec![[4.0, 5.0, 6.0]]),
        ..G96Frame::default()
    };
    let mut text = String::new();
    g96::write_conf(&mut text, "t", &frame).unwrap();
    let (_, back) = g96::read_conf(text.as_bytes()).unwrap();
    assert_eq!((back.x, back.v), (frame.x.clone(), frame.v.clone()));
    // Residue numbers have five digits.
    let mut large = frame.clone();
    large.atoms.as_mut().unwrap()[0].resnr = 1_234_567;
    text.clear();
    g96::write_conf(&mut text, "t", &large).unwrap();
    assert!(text.contains("\n34567 LONGN ATOMN      1    1.000000000"), "{text}");
    let bad = G96Frame { v: Some(vec![]), ..frame };
    let r = g96::write_conf(&mut text, "t", &bad);
    assert!(matches!(r, Err(GmxError::InconsistentInput(_))));
}

#[test]
fn random_damage_never_panics() {
    let mut g = Gen::new(0x2e05);
    let g96 = file(&format!(
        "TIMESTEP\n              1       0.500000\nEND\nPOSITION\n{LINE}{LINE}END\n\
         VELOCITY\n{LINE}{LINE}END\nBOX\n    1.0 1.0 1.0\nEND\n"
    ));
    let ndx = "[ System ]\n   1    2    3\n   4\n[ Water ]\n   5 ; comment\n";
    let (mut good, mut bad) = (0, 0);
    for source in [g96.as_bytes(), ndx.as_bytes()] {
        for _ in 0..20_000 {
            let mut text = source.to_vec();
            for _ in 0..1 + g.below(4) {
                let at = g.below(text.len() as u64) as usize;
                match g.below(4) {
                    0 => text[at] = g.u64() as u8,
                    1 => text.truncate(at.max(1)),
                    2 => {
                        text.remove(at);
                    }
                    _ => text.insert(at, g.pick(b"\n \r#[];0-9.e\xc3")),
                }
                if text.is_empty() {
                    text.push(b' ');
                }
            }
            let ok = G96Reader::new(&text).and_then(|mut r| {
                while r.read_frame()?.is_some() {}
                Ok(())
            });
            let ok = ok.is_ok() && index::read(&text).is_ok();
            let _ = ResidueTypes::parse(&text);
            good += usize::from(ok);
            bad += usize::from(!ok);
        }
    }
    println!("{good} damaged texts still read, {bad} refused");
}

/// Fields of a box have 15 characters, so a long number can be cut in its exponent. What is
/// left is read as glibc does, on every platform (F-46): 1, then 05 as the next number.
#[test]
fn box_number_cut_in_its_exponent() {
    let text =
        "TITLE\nt\nEND\nPOSITIONRED\n1 2 3\nEND\nBOX\n1 2 3 1.00000000000e+05 6 7 8 9\nEND\n";
    let frame = G96Reader::new(text.as_bytes()).unwrap().read_frame().unwrap().unwrap();
    assert_eq!(frame.box_, Some([[1.0, 1.0, 5.0], [6.0, 2.0, 7.0], [8.0, 9.0, 3.0]]));
}
