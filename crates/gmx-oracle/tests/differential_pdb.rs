// SPDX-License-Identifier: LGPL-2.1-or-later
//! PDB files (`gmx_io::pdb`) against `pdbio.cpp`: files shipped with GROMACS, generated
//! records, and output in all formats.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fmt::Write as _;
use std::path::PathBuf;

use gmx_core::pbc::PbcType;
use gmx_io::pdb::{self, AtomRecord, Connections, PdbAtom, PdbModel, PdbResidue, PdbWriteOptions};
use gmx_io::tpr;
use gmx_oracle::text::{self as oracle, PdbAtomIn, PdbOptions};
use gmx_testkit::{Gen, boxes, refdata};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gmx-rs-pdb-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn connections_text(c: &Connections) -> String {
    let pairs: String = c.pairs().iter().map(|(i, j)| format!(" {i} {j}")).collect();
    format!("conect{pairs}\n")
}

/// The port's result as the shim writes it.
fn text(models: &[PdbModel]) -> String {
    let mut s = String::new();
    let bits = |v: f32| format!(" {:08x}", v.to_bits());
    for m in models {
        writeln!(s, "title {}", m.title).unwrap();
        write!(s, "model {} {}\nbox", m.model.unwrap_or(0), m.pbc_type as i32).unwrap();
        m.box_.as_flattened().iter().for_each(|&c| s.push_str(&bits(c)));
        s.push('\n');
        for (a, x) in m.atoms.iter().zip(&m.x) {
            let record = if a.record == AtomRecord::Atom { "atom" } else { "hetatm" };
            write!(s, "{record} {} [{}] [{}] [{}]", a.serial, a.name, a.column_name, a.element)
                .unwrap();
            write!(s, " {} {}", a.altloc, a.residue).unwrap();
            [a.occupancy, a.b_factor, x[0], x[1], x[2]].iter().for_each(|&v| s.push_str(&bits(v)));
            for u in a.anisotropic.iter().flatten() {
                write!(s, " {u}").unwrap();
            }
            s.push('\n');
        }
        for r in &m.residues {
            let (ic, chain) = (r.insertion_code, r.chain_id);
            writeln!(s, "residue [{}] {} {ic} {chain} {}", r.name, r.number, r.chain_number)
                .unwrap();
        }
        s.push_str(&connections_text(&m.connections));
    }
    s
}

fn first_difference(a: &str, b: &str) -> String {
    let at = a.lines().zip(b.lines()).position(|(x, y)| x != y);
    let line = at.unwrap_or_else(|| a.lines().count().min(b.lines().count()));
    format!("line {line}\n ours {:?}\n them {:?}", a.lines().nth(line), b.lines().nth(line))
}

fn random_options(g: &mut Gen, conect: bool) -> PdbOptions {
    PdbOptions {
        chain: i32::from(g.pick(b"  AZ")),
        every: g.pick(&[1, 1, 2, 7]),
        pqr: i32::from(g.chance(0.3)),
        standard: i32::from(g.chance(0.3)),
        conect: i32::from(conect && g.chance(0.7)),
    }
}

fn write(models: &[PdbModel], o: &PdbOptions) -> Vec<u8> {
    let mut out = Vec::new();
    for m in models {
        let atoms: Vec<usize> = (0..m.atoms.len()).step_by(o.every as usize).collect();
        let options = PdbWriteOptions {
            chain_id: Some(o.chain as u8),
            atoms: (o.every > 1).then_some(&atoms),
            connections: o.conect != 0,
            pqr: o.pqr != 0,
            standard_compliant: o.standard != 0,
        };
        pdb::write_model(&mut out, m, &options).unwrap();
    }
    out
}

/// Both read `bytes` and write what they have read. `name` keeps the tests apart.
fn compare(bytes: &[u8], options: &PdbOptions, name: &str, what: &str) -> Vec<PdbModel> {
    let ours = pdb::read_models(bytes).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (from, to) = (scratch(&format!("{name}-from.pdb")), scratch(&format!("{name}-to.pdb")));
    std::fs::write(&from, bytes).unwrap();
    // SAFETY: the callers pass files with complete lines and fewer atoms than lines.
    let theirs = unsafe {
        let lines = bytes.iter().filter(|&&b| b == b'\n').count() + 2;
        oracle::pdb_read(&from, Some(&to), options, lines)
    }
    .unwrap();
    let ours_text = text(&ours);
    assert!(ours_text == theirs, "{what}: read: {}", first_difference(&ours_text, &theirs));
    let (a, b) = (write(&ours, options), std::fs::read(&to).unwrap());
    let (a_text, b_text) = (String::from_utf8_lossy(&a), String::from_utf8_lossy(&b));
    assert!(a == b, "{what} {options:?}: written: {}", first_difference(&a_text, &b_text));
    ours
}

#[test]
fn upstream_files_are_identical() {
    let mut g = Gen::new(0x7064_0001);
    let mut files: Vec<_> = std::fs::read_dir(refdata::path("gmxpreprocess"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "pdb"))
        .collect();
    files.sort();
    let (mut atoms, mut anisotropic, mut bonds) = (0, 0, 0);
    for path in &files {
        let bytes = std::fs::read(path).unwrap();
        for _ in 0..6 {
            let options = random_options(&mut g, true);
            let models = compare(&bytes, &options, "upstream", &path.display().to_string());
            atoms += models.iter().map(|m| m.atoms.len()).sum::<usize>();
            let all = models.iter().flat_map(|m| &m.atoms);
            anisotropic += all.filter(|a| a.anisotropic.is_some()).count();
            bonds += models.iter().map(|m| m.connections.pairs().len()).sum::<usize>();
        }
    }
    println!("{} files, {atoms} atoms, {anisotropic} anisotropic, {bonds} bonds", files.len());
    assert!(files.len() >= 10 && atoms > 20_000);
}

fn put(line: &mut [u8], at: usize, s: &str) {
    line[at..at + s.len()].copy_from_slice(s.as_bytes());
}

fn atom_line(g: &mut Gen, serial: i32, residue: i32) -> String {
    let mut line = [b' '; 80];
    put(&mut line, 0, g.pick(&["ATOM  ", "ATOM  ", "HETATM"]));
    put(&mut line, 6, &format!("{:5}", serial % 100_000));
    put(&mut line, 12, g.pick(&[" CA ", " N  ", "HG12", "1HB ", "CL  ", "   O", " C A", "    "]));
    put(&mut line, 16, g.pick(&[" ", " ", "A", "1", "."]));
    put(&mut line, 17, g.pick(&["ALA ", "ALA ", "SOL ", " DA ", "HISD", "   U"]));
    put(&mut line, 21, g.pick(&[" ", "A", "B", "9"]));
    put(&mut line, 22, &format!("{:4}", residue));
    put(&mut line, 26, g.pick(&[" ", " ", " ", "A", "b"]));
    for k in 0..3 {
        let v = g.f64(-999.0, 999.0);
        let field = match g.below(12) {
            0 => format!("{v:8.1}"),
            1 => format!("{:<8}", format!("{v:.2}")),
            2 => format!("{:8.1e}", v * 1e-3),
            3 => "        ".to_owned(),
            4 => "   x.yz ".to_owned(),
            _ => format!("{v:8.3}"),
        };
        put(&mut line, 30 + 8 * k, &field);
    }
    put(&mut line, 54, g.pick(&["  1.00", "  0.00", "  0.50", "      ", "100.00"]));
    let b = format!("{:6.2}", g.f64(-20.0, 200.0));
    put(&mut line, 60, g.pick(&[&b, "      ", "1234.56"]));
    put(&mut line, 76, g.pick(&[" C", "CL", "Na", "  ", " H"]));
    put(&mut line, 78, g.pick(&["  ", "1+", "2-"]));
    let end = g.pick(&[78, 79, 80]);
    String::from_utf8(line[..end].to_vec()).unwrap()
}

fn cell_line(g: &mut Gen) -> String {
    let l: [f64; 3] = std::array::from_fn(|_| g.f64(5.0, 900.0));
    let angles = match g.below(3) {
        0 => [90.0; 3],
        1 => [90.0, 90.0, g.f64(60.0, 120.0)],
        _ => std::array::from_fn(|_| g.f64(70.0, 110.0)),
    };
    let c = g.pick(&[l[2], l[2], 0.0]);
    let l = if g.chance(0.1) { [1.0; 3] } else { [l[0], l[1], c] };
    let group = g.pick(&["P 1", "P 1", "P 1 1 1", "P 21 1 1", "P 21 21 21", "C 1 2 1", "", "P 2"]);
    let [a, b, c] = l;
    let [alpha, beta, gamma] = angles;
    format!("CRYST1{a:9.3}{b:9.3}{c:9.3}{alpha:7.2}{beta:7.2}{gamma:7.2} {group:<11}   1")
}

#[test]
fn generated_files_are_identical() {
    let mut g = Gen::new(0x7064_0002);
    let (mut atoms, mut kinds) = (0, [0; 5]);
    for case in 0..1500 {
        let mut s = String::new();
        for _ in 0..1 + g.below(3) {
            let title = g.pick(&[
                "TITLE     A title      cut here",
                "TITLE A title",
                "HEADER    PROTEIN                                 01-JAN-00   1ABC",
                "TITLE     ",
                "TITLE",
                "REMARK 3 nothing",
                "COMPND    MOL_ID: 1;",
            ]);
            writeln!(s, "{title}").unwrap();
            for _ in 0..g.below(4) {
                let compound = g.pick(&[
                    "COMPND    MOL_ID: 1;",
                    "COMPND   2 MOLECULE: LYSOZYME;;   ",
                    "COMPND   2 MOLECULE: OTHER; CHAIN: A",
                    "COMPND    CRAMBIN   x",
                    "COMPND   3 CHAIN: A;",
                ]);
                writeln!(s, "{compound}").unwrap();
            }
            if g.chance(0.6) {
                writeln!(s, "{}", cell_line(&mut g)).unwrap();
            }
            if g.chance(0.5) {
                writeln!(s, "MODEL {:8}", g.pick(&[1, 7, -2, 12_345_678])).unwrap();
            }
            let n = 1 + g.below(25) as i32;
            let mut residue = g.pick(&[1, -5, 9990]);
            let mut last = String::new();
            for i in 0..n {
                if g.chance(0.4) {
                    residue += 1;
                }
                last = atom_line(&mut g, i + 1, residue);
                writeln!(s, "{last}").unwrap();
                if g.chance(0.2) {
                    let name = g.pick(&[&last[12..16], " CA ", "NONE"]);
                    let values =
                        g.pick(&["    100   -200    300      4      5      6", "  1  2 x"]);
                    writeln!(s, "ANISOU{:5} {name}{} {values}", i + 1, &last[16..27]).unwrap();
                }
                if g.chance(0.1) {
                    let ter = g.pick(&["TER", "TER   ", "TER      5", "  TER "]);
                    writeln!(s, "{ter}").unwrap();
                }
            }
            assert!(!last.is_empty());
            for _ in 0..g.below(6) {
                write!(s, "CONECT").unwrap();
                for _ in 0..g.below(5) {
                    write!(s, "{:5}", g.int(1, i64::from(2 * n))).unwrap();
                }
                s.push_str(g.pick(&["\n", " \n", " x 3\n"]));
            }
            s.push_str(g.pick(&["ENDMDL\n", "ENDMDL   \n", "ENDMDL\r\n"]));
        }
        s.push_str(g.pick(&["END\n", "", "END"]));
        let options = random_options(&mut g, true);
        let models = compare(s.as_bytes(), &options, "generated", &format!("case {case}\n{s}"));
        for m in &models {
            atoms += m.atoms.len();
            kinds[m.pbc_type as usize] += 1;
        }
    }
    println!("{atoms} atoms, periodicities {kinds:?}");
    assert!(atoms > 20_000 && kinds.iter().all(|&k| k > 40));
}

/// Atoms as other parts of the program make them: long names, unusual characters.
#[test]
fn written_atoms_are_identical() {
    let mut g = Gen::new(0x7064_0003);
    let mut atoms = 0;
    for case in 0..1500 {
        let n = g.below(30) as usize;
        let no_occupancy = g.chance(0.3);
        let mut model = PdbModel {
            title: "t".to_owned(),
            model: Some(g.pick(&[-1, 0, 1, 99])),
            pbc_type: g.pick(&[
                PbcType::Xyz,
                PbcType::No,
                PbcType::XY,
                PbcType::Screw,
                PbcType::Unset,
            ]),
            box_: match g.below(4) {
                0 => [[0.0; 3]; 3],
                1 => boxes::truncated_octahedron(g.f32(0.5, 99.0)),
                2 => boxes::rectangular(g.f32(0.1, 9.0), g.f32(0.1, 999.0), 0.0),
                _ => boxes::rhombic_dodecahedron(g.f32(1.0, 20.0)),
            },
            ..PdbModel::default()
        };
        let mut given = Vec::new();
        for i in 0..n {
            let name = g.pick(&["CA", "Cl1", "CLONG", "O", "HO5''", "", "NA", "1HB", "ABCDEFGH"]);
            let resname = g.pick(&["ALA", "SOL", "U", "HIPPO", "", "DA5", "LONGER"]);
            let elem = g.pick(&["", "C", "Cl", "Na", "NA", "Uuo"]);
            let chain = g.pick(b" AB\0");
            let resnr = g.pick(&[1, 9999, 10_000, 123_456, -3, -99_999]);
            let ic = g.pick(b"  Ax");
            let altloc = g.pick(b" A7.\0");
            let hetatm = g.chance(0.3);
            let uij = g.chance(0.2).then(|| std::array::from_fn(|_| g.int(-999_999, 9999) as i32));
            let occup = if no_occupancy { 0.0 } else { g.pick(&[0.0, 1.0, 0.33, 1234.5]) };
            let bfac = g.f32(-150.0, 2000.0);
            let range = g.pick(&[5.0f32, 5000.0]);
            let x = [g.f32(-range, range), g.f32(-1.0, 1.0), f32::from(i as u8) * 0.5];
            fn fixed<const N: usize>(s: &str) -> [u8; N] {
                std::array::from_fn(|k| s.as_bytes().get(k).copied().unwrap_or(0))
            }
            given.push(PdbAtomIn {
                name: fixed(name),
                resname: fixed(resname),
                elem: fixed(elem),
                hetatm: i32::from(hetatm),
                altloc: i32::from(altloc),
                resnr,
                ic: i32::from(ic),
                chain: i32::from(chain),
                anisotropic: i32::from(uij.is_some()),
                uij: uij.unwrap_or_default(),
                occup,
                bfac,
                x,
            });
            model.atoms.push(PdbAtom {
                record: if hetatm { AtomRecord::Hetatm } else { AtomRecord::Atom },
                name: name.to_owned(),
                altloc,
                residue: i,
                element: elem.to_owned(),
                occupancy: occup,
                b_factor: bfac,
                anisotropic: uij,
                ..PdbAtom::default()
            });
            model.residues.push(PdbResidue {
                name: resname.to_owned(),
                number: resnr,
                insertion_code: ic,
                chain_id: chain,
                chain_number: 0,
            });
            model.x.push(x);
        }
        let options = random_options(&mut g, false);
        let path = scratch("written.pdb");
        let (nr, pbc) = (model.model.unwrap(), model.pbc_type as u8);
        oracle::pdb_write(&path, "t", nr, pbc, &model.box_, &given, &options).unwrap();
        let theirs = std::fs::read(&path).unwrap();
        let ours = write(std::slice::from_ref(&model), &options);
        let difference =
            first_difference(&String::from_utf8_lossy(&ours), &String::from_utf8_lossy(&theirs));
        assert!(ours == theirs, "case {case} {options:?} {difference}");
        atoms += n;
    }
    println!("{atoms} atoms");
}

#[test]
fn connections_of_a_topology_are_identical() {
    let mut pairs = 0;
    for name in ["villin-pme", "alanine-vsite", "spc216-rf-nh", "nonanol-fep", "sw-dimer"] {
        let path = refdata::path(&format!("tpr/{name}.tpr"));
        let ours =
            Connections::from_topology(tpr::read_file(&path).unwrap().mtop.as_ref().unwrap());
        // SAFETY: a file written by the pinned GROMACS.
        let theirs = unsafe { oracle::pdb_connections(&path) }.unwrap();
        assert!(connections_text(&ours) == theirs, "{name} {} {theirs}", connections_text(&ours));
        pairs += ours.pairs().len();
    }
    println!("{pairs} connections");
    assert!(pairs > 300);
}
