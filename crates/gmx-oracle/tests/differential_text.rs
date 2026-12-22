// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of index files, default index groups and GROMOS-96 files against
//! the pinned GROMACS.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use gmx_core::RVec;
use gmx_io::g96::{self, G96Frame, G96Reader};
use gmx_io::gro::GroAtom;
use gmx_io::index::{self, IndexGroup, ResidueTypes};
use gmx_io::tpr;
use gmx_oracle::text as oracle;
use gmx_testkit::Gen;
use gmx_topology::atoms::{Atom, ResInfo};
use gmx_topology::{Atoms, Mtop};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gmx-rs-text-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn files_with(dir: &Path, extension: &str, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files_with(&path, extension, out);
        } else if path.extension().is_some_and(|e| e == extension) {
            out.push(path);
        }
    }
    out.sort();
}

fn groups_text(groups: &[IndexGroup]) -> String {
    let mut s = String::new();
    for g in groups {
        write!(s, "[{}]", g.name).unwrap();
        for a in &g.atoms {
            write!(s, " {a}").unwrap();
        }
        s.push('\n');
    }
    s
}

/// Reads with both, writes with both, with and without a copy.
fn check_index(path: &Path) -> Vec<IndexGroup> {
    let groups = index::read(&std::fs::read(path).unwrap()).unwrap();
    // SAFETY: the port has read the file and refuses what GROMACS exits on.
    let theirs = unsafe { oracle::index_read(path) }.unwrap();
    assert_eq!(groups_text(&groups), theirs, "{}", path.display());
    let to = scratch("rewritten.ndx");
    for copy_after in [None, Some(1000)] {
        // SAFETY: as above.
        unsafe { oracle::index_rewrite(path, &to, copy_after) }.unwrap();
        let written = std::fs::read_to_string(&to).unwrap();
        assert_eq!(index::write(&groups, copy_after), written, "{}", path.display());
    }
    groups
}

#[test]
fn index_files_are_read_and_written_identically() {
    let mut files = Vec::new();
    files_with(&repo().join("vendors/gromacs/src"), "ndx", &mut files);
    let mut atoms = 0;
    for path in &files {
        atoms += check_index(path).iter().map(|g| g.atoms.len()).sum::<usize>();
    }
    println!("index: {} upstream files, {atoms} atoms", files.len());
    assert!(files.len() > 30);

    // Everything the parser distinguishes.
    let mut g = Gen::new(0x2e01);
    let words = ["1", "22", "-3", "0", "+7", "abc", "12x", "99999999999", "4294967297", "007"];
    let space = [" ", "  ", "\t", "\r", " \x0b"];
    let path = scratch("generated.ndx");
    for _ in 0..400 {
        let mut text = String::new();
        for _ in 0..g.below(3) {
            text += g.pick(&["\n", "; comment [ x\n", "   \n", "\t;\n"]);
        }
        for _ in 0..1 + g.below(5) {
            text += g.pick(&[
                "[ A ]",
                "[Protein]",
                "[ two words ]",
                "x [ B ] 5 6",
                "[ C-1 ] ; [",
                " [ D_é ]",
            ]);
            text += g.pick(&["\n", "\r\n", " \n"]);
            for _ in 0..g.below(4) {
                for _ in 0..g.below(20) {
                    text += g.pick(&words);
                    text += g.pick(&space);
                }
                text += g.pick(&["\n", "\r\n", "; 5 6\n", "\n\n"]);
            }
        }
        if g.chance(0.2) {
            text += "[ last ]\n1 2 3";
        }
        if g.chance(0.1) {
            // The longest line that is read completely.
            text += "\n[ long ]\n";
            text += &format!("{:>4095}\n", 17);
        }
        std::fs::write(&path, text).unwrap();
        check_index(&path);
    }
}

#[test]
fn groups_are_found_by_name_identically() {
    let mut g = Gen::new(0x2e02);
    let path = scratch("names.ndx");
    let pieces = ["Pro", "pro", "tein", "-", "_", "H", "CA", "ca", "Water", "and", "ions", "1"];
    let word = |g: &mut Gen, most: u64| -> String {
        (0..1 + g.below(most)).map(|_| g.pick(&pieces)).collect()
    };
    let (mut hits, mut misses) = (0, 0);
    for _ in 0..500 {
        let names: Vec<String> = (0..1 + g.below(12)).map(|_| word(&mut g, 4)).collect();
        let groups: Vec<IndexGroup> =
            names.iter().map(|n| IndexGroup { name: n.clone(), atoms: vec![0] }).collect();
        std::fs::write(&path, index::write(&groups, None)).unwrap();
        let mut keys: Vec<String> = (0..20).map(|_| word(&mut g, 3)).collect();
        keys.extend([String::new(), "-".to_owned(), "zzz".to_owned()]);
        let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
        // SAFETY: a file of the form GROMACS writes, and short names.
        let theirs = unsafe { oracle::find_group(&path, &keys) }.unwrap();
        for (key, theirs) in keys.iter().zip(theirs) {
            let ours = index::find_group(key, &names).ok().flatten();
            assert_eq!(ours.map_or(-1, |i| i as i32), theirs, "{key:?} in {names:?}");
            hits += usize::from(ours.is_some());
            misses += usize::from(ours.is_none());
        }
    }
    println!("find_group: {hits} names found, {misses} not or several times");
    assert!(hits > 1000 && misses > 1000);
}

/// All atoms of a system, residues of repeated molecules counted on.
fn global_atoms(mtop: &Mtop) -> Atoms {
    let mut all = Atoms::default();
    for block in &mtop.molblock {
        let atoms = &mtop.moltype[block.type_ as usize].atoms;
        for _ in 0..block.nmol {
            let first = all.resinfo.len() as i32;
            all.atom
                .extend(atoms.atom.iter().map(|a| Atom { resind: a.resind + first, ..a.clone() }));
            all.atomname.extend(atoms.atomname.iter().cloned());
            all.resinfo.extend(atoms.resinfo.iter().cloned());
        }
    }
    all
}

#[test]
fn default_groups_are_identical() {
    let lib = repo().join("vendors/gromacs/share/top");
    let types = ResidueTypes::parse(&std::fs::read(lib.join("residuetypes.dat")).unwrap()).unwrap();
    let mut files = Vec::new();
    files_with(&repo().join("tests/refdata"), "tpr", &mut files);
    for name in ["trpcage", "freevolume"] {
        let dir = repo().join("vendors/gromacs/src/gromacs/trajectoryanalysis/tests");
        files.push(dir.join(format!("{name}.tpr")));
    }
    for path in &files {
        let mtop = tpr::read(&std::fs::read(path).unwrap()).unwrap().mtop.unwrap();
        let ours = index::default_groups(&global_atoms(&mtop), &types).unwrap();
        // SAFETY: files GROMACS has written, and its own database.
        let theirs = unsafe { oracle::default_groups(&lib, path) }.unwrap();
        assert_eq!(groups_text(&ours), theirs, "{}", path.display());
    }

    let mut g = Gen::new(0x2e03);
    let residues = ["ALA", "GLY", "SOL", "HOH", "NA", "CL", "DA", "A", "LIG", "XYZ", "ala", "Ion"];
    let names = [
        "N", "CA", "C", "O", "H", "HN", "1HB", "H1", "H2", "h3", "HA", "CB", "OXT", "MN1", "mcb2",
        "O1", "OW", "12", "HNX", "OC1", "",
    ];
    let mut groups = 0;
    for _ in 0..600 {
        let kinds = 1 + g.below(residues.len() as u64) as usize;
        let from = g.below(residues.len() as u64) as usize;
        let mut atoms = Atoms::default();
        for r in 0..g.below(12) {
            let name = residues[(from + g.below(kinds as u64) as usize) % residues.len()];
            atoms.resinfo.push(ResInfo { name: name.to_owned(), nr: r as i32, ic: b' ' });
            for _ in 0..g.below(6) {
                atoms.atom.push(Atom { resind: r as i32, ..Atom::default() });
                atoms.atomname.push(g.pick(&names).to_owned());
            }
        }
        let ours = index::default_groups(&atoms, &types).unwrap();
        let resind: Vec<i32> = atoms.atom.iter().map(|a| a.resind).collect();
        let atom_names: Vec<&str> = atoms.atomname.iter().map(String::as_str).collect();
        let res_names: Vec<&str> = atoms.resinfo.iter().map(|r| r.name.as_str()).collect();
        // SAFETY: the database is GROMACS's own.
        let theirs =
            unsafe { oracle::default_groups_of(&lib, &resind, &atom_names, &res_names) }.unwrap();
        assert_eq!(groups_text(&ours), theirs, "{res_names:?}");
        groups += ours.len();
    }
    println!(
        "default groups: {} run input files, 600 random systems, {groups} groups",
        files.len()
    );
}

/// The form the shim gives all frames of a file.
fn frames_text(text: &[u8]) -> (String, Vec<G96Frame>) {
    let mut reader = G96Reader::new(text).unwrap();
    let mut s = format!("title {}\n", reader.title());
    let mut frames = Vec::new();
    while let Some(f) = reader.read_frame().unwrap() {
        writeln!(s, "frame {}", f.x.len()).unwrap();
        if let Some((step, time)) = f.step_time {
            writeln!(s, "step {step} {:016x}", time.to_bits()).unwrap();
        }
        for a in f.atoms.iter().flatten() {
            writeln!(s, "{} {} {}", a.resnr, a.resname, a.name).unwrap();
        }
        let mut vectors = |what: &str, v: &[RVec]| {
            s += what;
            for c in v.iter().flatten() {
                write!(s, " {:08x}", c.to_bits()).unwrap();
            }
            s.push('\n');
        };
        vectors("x", &f.x);
        if let Some(v) = &f.v {
            vectors("v", v);
        }
        if let Some(b) = &f.box_ {
            vectors("box", b);
        }
        frames.push(f);
    }
    (s, frames)
}

/// Reads with both, then writes the frames read with both.
fn check_g96(path: &Path) -> Vec<G96Frame> {
    let bytes = std::fs::read(path).unwrap();
    let (ours, frames) = frames_text(&bytes);
    let to = scratch("rewritten.g96");
    // SAFETY: the port has read the file and refuses what is not safe upstream.
    let theirs = unsafe { oracle::g96_read(path, Some(&to)) }.unwrap();
    assert_eq!(ours, theirs, "{}", path.display());
    let title = G96Reader::new(&bytes).unwrap().title().to_owned();
    let mut written = String::new();
    for f in &frames {
        g96::write_conf(&mut written, &title, f).unwrap();
    }
    assert_eq!(written, std::fs::read_to_string(&to).unwrap(), "{}", path.display());
    frames
}

#[test]
fn g96_files_are_read_and_written_identically() {
    let mut files = Vec::new();
    files_with(&repo().join("vendors/gromacs/src"), "g96", &mut files);
    let (mut atoms, mut count) = (0, 0);
    for path in &files {
        let frames = check_g96(path);
        assert!(!frames.is_empty(), "{}", path.display());
        count += frames.len();
        atoms += frames.iter().map(|f| f.x.len()).sum::<usize>();
    }
    println!("g96: {} upstream files, {count} frames, {atoms} atoms", files.len());
    assert!(files.len() >= 7);

    let mut g = Gen::new(0x2e04);
    let path = scratch("generated.g96");
    for _ in 0..300 {
        let n = 1 + g.below(12) as usize;
        let with_atoms = g.chance(0.5);
        let with_v = g.chance(0.5);
        let mut text = String::new();
        let mut frame_text = String::new();
        for k in 0..1 + g.below(3) {
            let size = g.pick(&[1.0_f32, 100.0, 9000.0, 99_000.0]);
            // From 10,000 on there is no space left between the columns.
            let vectors =
                |g: &mut Gen| (0..n).map(|_| g.point(-size.min(9000.0), size)).collect::<Vec<_>>();
            let first = g.pick(&[-3, 5000, 99_997]);
            let mut resnr = g.int(first, first + 8) as i32;
            let mut atoms = Vec::new();
            for _ in 0..n {
                if g.chance(0.3) {
                    resnr += 1;
                }
                atoms.push(GroAtom {
                    resnr,
                    resname: format!("R{}", resnr.rem_euclid(1000)),
                    name: g.pick(&["CA", "OW", "HW1", "ABCDE"]).to_owned(),
                });
            }
            let mut box_ = [[0.0; 3]; 3];
            for d in 0..3 {
                box_[d][d] = g.f32(1.0, 20.0);
            }
            if g.chance(0.5) {
                box_[1][0] = g.f32(-1.0, 1.0);
                box_[2][1] = g.f32(-1.0, 1.0);
            }
            let frame = G96Frame {
                step_time: g.chance(0.7).then(|| (g.int(0, 1_000_000), g.f64(0.0, 9e6))),
                atoms: with_atoms.then_some(atoms),
                x: vectors(&mut g),
                v: with_v.then(|| vectors(&mut g)),
                box_: (k > 0 || g.chance(0.8)).then_some(box_),
            };
            frame_text.clear();
            g96::write_conf(&mut frame_text, "generated frame", &frame).unwrap();
            if k == 0 {
                text += &frame_text;
            } else {
                // One title for the whole trajectory.
                text += &frame_text["TITLE\ngenerated frame\nEND\n".len()..];
            }
        }
        // Comments, blank columns, other line ends, unknown blocks.
        if g.chance(0.3) {
            text = text.replace("POSITION\n", "POSITION\n# a comment\n");
        }
        if g.chance(0.2) {
            text = text.replace('\n', "\r\n");
        }
        if g.chance(0.2) {
            text = format!("# before the title\n{text}");
        }
        if g.chance(0.2) {
            text = text.replace("BOX\n", "FORCERED\n1 2 3\nEND\nBOX\n");
        }
        if g.chance(0.5) {
            // Whatever `scanf` makes of the numbers after the diagonal.
            let mut odd = vec![
                "0x1.8p1",
                "inf",
                "infinity",
                "1..2",
                "-",
                "0x1p-1060",
                "3",
                "-4.5",
                "7e-3x",
                ".5",
                "+6",
            ];
            if cfg!(target_env = "gnu") {
                // C libraries disagree on these; the port does what glibc does (F-46).
                // The first is cut to `1.00000000000e+` by the width of the field.
                odd.extend(["1.00000000000e+05", "8e", "1e+", "0x", "0x1p", "nan(1)", "infi"]);
            }
            let mut line = "BOX\n1 2 3".to_owned();
            for _ in 0..6 {
                line += g.pick(&[" ", "  ", "\t"]);
                line += g.pick(&odd);
            }
            text = text.replace("BOX\n", &format!("{line}\n"));
        }
        if g.chance(0.3) && with_atoms {
            // Names that cannot be read: the coordinates still are.
            text = text.replace(" OW   ", "      ");
        }
        if with_atoms && !text.contains('\r') {
            // Another name inside a residue, and columns that cannot be read.
            let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
            for line in lines.iter_mut().filter(|l| (69..100).contains(&l.len())) {
                if g.chance(0.1) {
                    line.replace_range(6..11, "OTHER");
                } else if g.chance(0.1) {
                    line.replace_range(..24, &"?".repeat(24));
                }
            }
            text = lines.join("\n") + "\n";
        }
        std::fs::write(&path, &text).unwrap();
        count += check_g96(&path).len();
    }
    println!("g96: {count} frames in all");
}
