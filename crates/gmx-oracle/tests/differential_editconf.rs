// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of changing structures: `gmx editconf` of the pinned GROMACS and of
//! the port get the same options, and must write the same structure and messages, or both
//! refuse.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};
use std::sync::Once;

use gmx_oracle as _; // for its `cbrt`, see finding F-31
use gmx_testkit::Gen;

mod program;
use program::{gmx, repo};

fn words(line: &str) -> Vec<String> {
    line.split_whitespace().map(str::to_owned).collect()
}

/// A directory with the files of the library, which is the current one from then on: the port
/// looks for them there.
fn library() -> PathBuf {
    static ONCE: Once = Once::new();
    let dir = std::env::temp_dir().join(format!("gmx-rs-editconf-{}", std::process::id()));
    ONCE.call_once(|| {
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["residuetypes.dat", "atommass.dat", "vdwradii.dat", "elements.dat"] {
            let from = repo().join("vendors/gromacs/share/top").join(name);
            std::fs::copy(from, dir.join(name)).unwrap();
        }
        std::env::set_current_dir(&dir).unwrap();
    });
    dir
}

/// Whether both made a structure; none if GROMACS does something undefined.
fn compare(dir: &Path, args: &str, input: &str, output: &str) -> Option<bool> {
    let [ours, theirs] = ["ours", "theirs"].map(|n| dir.join(format!("{n}.{output}")));
    let option = if output == "pqr" { "-mead" } else { "-o" };
    let line = |to: &Path| words(&format!("{args} {option} {}", to.display()));
    let what = format!("{args} -> {output} {input:?}");
    for name in [&ours, &theirs] {
        let _ = std::fs::remove_file(name);
    }
    let mut messages = Vec::new();
    let made = gmx_cli::editconf::command(&line(&ours), &mut input.as_bytes(), &mut messages);
    if let Err(e) = &made {
        let m = e.to_string();
        // GROMACS writes to unknown places or never ends.
        if m.contains("B-factor for atom") || m.contains("B-factors are") {
            return None;
        }
    }
    let command = [vec!["editconf".to_owned()], line(&theirs)].concat();
    let (done, printed) = gmx(dir, &command, input);
    assert_eq!(done, made.is_ok(), "{what}: {:?}\n{printed}", made.err());
    if !done {
        return Some(false);
    }
    // An empty group has no centre. The sign of what is no number is not compared.
    let unsigned = |s: &str| s.replace("-nan", " nan");
    let messages = String::from_utf8(messages).unwrap();
    let printed = unsigned(&printed);
    for line in messages.lines().filter(|l| !l.is_empty() && !l.starts_with("Back Off!")) {
        // The question is on standard error, the answer is not.
        let line = line.trim_start_matches("Select a group: ");
        let is_there = printed.contains(line);
        assert!(is_there, "{what}\n{line}\n{messages}\n----\n{printed}");
    }
    let [ours, theirs] = [ours, theirs].map(|f| std::fs::read(f).unwrap());
    let text = |b: &[u8]| unsigned(&String::from_utf8_lossy(b));
    for (a, b) in text(&ours).lines().zip(text(&theirs).lines()) {
        assert_eq!(a, b, "{what}");
    }
    assert_eq!(text(&ours).len(), text(&theirs).len(), "{what}");
    Some(true)
}

fn tests() -> PathBuf {
    repo().join("vendors/gromacs/src/gromacs/gmxpreprocess/tests")
}

fn database() -> PathBuf {
    repo().join("vendors/gromacs/src/testutils/simulationdatabase")
}

/// Run input files of these systems.
fn run_inputs(dir: &Path, systems: &[&str]) -> Vec<PathBuf> {
    let mdp = "verlet-buffer-tolerance = -1\nrcoulomb = 0.5\nrvdw = 0.5\nrlist = 0.5\n";
    std::fs::write(dir.join("a.mdp"), mdp).unwrap();
    let make = |name: &&str| {
        let (base, out) = (database().join(name), dir.join(format!("{name}.tpr")));
        let (base, to) = (base.display(), out.display());
        let args =
            format!("grompp -maxwarn 9 -f a.mdp -c {base}.gro -r {base}.gro -p {base}.top -o {to}");
        let (done, printed) = gmx(dir, &words(&args), "");
        assert!(done, "{printed}");
        out
    };
    systems.iter().map(make).collect()
}

#[test]
fn the_cases_of_upstream_are_the_same() {
    let dir = library().join("files");
    std::fs::create_dir_all(&dir).unwrap();
    for from in ["A.pdb", "A.gro", "A.g96"] {
        let from = tests().join(from);
        let index = tests().join("A.ndx");
        for output in ["pdb", "gro", "g96"] {
            for more in ["", "-c", "-c -d 2.0", "-noc -d 1.5"] {
                let args = format!("-f {} {more}", from.display());
                assert_eq!(compare(&dir, &args, "", output), Some(true));
            }
            let args = format!("-f {} -n {}", from.display(), index.display());
            assert_eq!(compare(&dir, &args, "0\n", output), Some(true));
        }
    }
    let system = &run_inputs(&dir, &["spc-and-methanol"])[0];
    let index = database().join("spc-and-methanol.ndx");
    for (options, output) in [
        ("-conect", "pdb"),
        ("", "pqr"),
        ("-vdwread", "pqr"),
        ("-grasp", "pdb"),
        ("-grasp -vdwread", "pdb"),
    ] {
        let args = format!("-f {} {options}", system.display());
        assert_eq!(compare(&dir, &args, "", output), Some(true));
        for group in ["Methanol", "Methanol-alcohol", "SOL"] {
            let args = format!("{args} -n {}", index.display());
            assert_eq!(compare(&dir, &args, group, output), Some(true));
        }
    }
}

#[test]
fn boxes_are_drawn() {
    let dir = library().join("boxes");
    std::fs::create_dir_all(&dir).unwrap();
    let system = tests().join("A.pdb");
    for (more, images) in [
        ("-visbox 1", false),
        ("-visbox 2 1 3 -bt o -box 4", false),
        ("-visbox 1 2 1 -bt d -d 1 -legend", false),
        ("-visbox -1 -bt o -d 1", true),
    ] {
        let args = format!("-f {} {more}", system.display());
        assert_eq!(compare(&dir, &args, "", "pdb"), Some(true));
        if images {
            let read = |dir: &Path| std::fs::read_to_string(dir.join("images.pdb")).unwrap();
            assert_eq!(read(&library()), read(&dir));
        }
    }
    let slanted = database().join("alanine_vsite_solvated.gro");
    let args = format!("-f {} -visbox -1", slanted.display());
    assert_eq!(compare(&dir, &args, "", "pdb"), Some(true));
}

#[test]
fn principal_axes_are_the_same() {
    let mut g = Gen::new(6);
    let bits = |m: &[[f64; 3]; 3]| m.as_flattened().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for case in 0..20_000 {
        let mut a = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..=i {
                // Small elements outside of the diagonal, and equal ones on it, are special.
                let scale = if i == j { 1.0 } else { g.pick(&[1.0, 1e-3, 1e-8, 0.0]) };
                a[i][j] = scale * f64::from(g.f32(-5.0, 5.0));
                a[j][i] = a[i][j];
            }
        }
        if g.chance(0.3) {
            a[1][1] = a[0][0];
        }
        if g.chance(0.2) {
            a[2][2] = a[1][1];
        }
        let (values, vectors) = gmx_core::eigen::jacobi(a).unwrap();
        let theirs = gmx_oracle::prep::jacobi(a).unwrap();
        assert_eq!(values.map(f64::to_bits), theirs.0.map(f64::to_bits), "{case} {a:?}");
        assert_eq!(bits(&vectors), bits(&theirs.1), "{case} {a:?}");
    }
    for case in 0..20_000 {
        // Nearly symmetric groups, whose moments differ in the last bits.
        let size = g.f32(0.1, 3.0);
        let mut x: Vec<[f32; 3]> = Vec::new();
        for i in 0..3 {
            for sign in [-1.0, 1.0] {
                let mut to = g.point(-1e-7, 1e-7).map(|v| v * size);
                to[i] += sign * size;
                x.push(to);
            }
        }
        if g.chance(0.3) {
            x.push(g.point(-1.0, 1.0));
        }
        let masses = vec![g.pick(&[1.0, 1.008, 12.011]); x.len()];
        let atoms: Vec<_> =
            masses.iter().map(|&m| gmx_topology::Atom { m, ..Default::default() }).collect();
        let group: Vec<usize> = (0..x.len()).collect();
        let ours = gmx_prep::principal_axes::principal_axes(&group, &atoms, &x).unwrap();
        let theirs = gmx_oracle::prep::principal_axes(&masses, &x).unwrap();
        let bits = |m: &[[f32; 3]; 3]| m.map(|row| row.map(f32::to_bits));
        assert_eq!(bits(&ours), bits(&theirs), "{case} {x:?}");
    }
}

fn random_vector(g: &mut Gen, low: f32, high: f32) -> String {
    if g.chance(0.2) {
        return format!("{}", g.f32(low, high));
    }
    let [a, b, c] = g.point(low, high);
    format!("{a} {b} {c}")
}

fn random_options(g: &mut Gen, is_run_input: bool, dir: &Path) -> (String, &'static str) {
    let mut out = String::new();
    let mut output = g.pick(&["gro", "pdb", "pdb", "g96"]);
    let mut add = |g: &mut Gen, chance: f64, text: &dyn Fn(&mut Gen) -> String| {
        if g.chance(chance) {
            out += &text(g);
            out.push(' ');
        }
    };
    add(g, 0.2, &|_| "-ndef".into());
    add(g, 0.5, &|g| format!("-bt {}", g.pick(&["triclinic", "c", "dodeca", "o", "octahedron"])));
    add(g, 0.25, &|g| format!("-box {}", random_vector(g, 1.0, 9.0)));
    add(g, 0.25, &|g| format!("-angles {}", random_vector(g, 60.0, 120.0)));
    add(g, 0.25, &|g| format!("-d {}", g.f32(-0.1, 2.0)));
    add(g, 0.25, &|g| g.pick(&["-c", "-noc"]).into());
    add(g, 0.15, &|g| format!("-center {}", random_vector(g, -5.0, 5.0)));
    add(g, 0.2, &|g| format!("-align {}", random_vector(g, -1.0, 1.0)));
    add(g, 0.1, &|g| format!("-aligncenter {}", random_vector(g, -5.0, 5.0)));
    add(g, 0.2, &|g| format!("-translate {}", random_vector(g, -5.0, 5.0)));
    add(g, 0.2, &|g| format!("-rotate {}", random_vector(g, -180.0, 180.0)));
    add(g, 0.2, &|_| "-princ".into());
    add(g, 0.15, &|g| format!("-scale {}", random_vector(g, -1.5, 1.5)));
    add(g, 0.15, &|g| format!("-density {}", g.f32(10.0, 2000.0)));
    add(g, 0.15, &|_| "-pbc".into());
    add(g, 0.15, &|g| format!("-resnr {}", g.pick(&[-3, 0, 1, 9_990, 99_990])));
    add(g, 0.2, &|g| format!("-label {}", g.pick(&["B", "xyz", "7"])));
    add(g, 0.1, &|_| "-legend".into());
    add(g, 0.15, &|g| {
        let count = g.int(0, 30);
        let mut text = format!("{}\n", if g.chance(0.05) { count + 1 } else { count });
        let size = g.pick(&[0.05, 0.5, 5.0, 1e4]);
        for i in 0..count {
            let number = if g.chance(0.8) { i + 1 } else { g.int(1, 40) };
            text += &match g.below(20) {
                0 => format!("{number}\n"),
                1 => "x\n".into(),
                _ => format!("{number} {} more\n", g.f32(-size, size)),
            };
        }
        std::fs::write(dir.join("b.dat"), text).unwrap();
        let more = if g.chance(0.3) { " -atom" } else { "" };
        format!("-bf {}{more}", dir.join("b.dat").display())
    });
    if is_run_input {
        add(g, 0.4, &|_| "-vdwread".into());
        add(g, 0.4, &|_| "-sig56".into());
        add(g, 0.4, &|g| format!("-rvdw {}", g.f32(0.0, 0.3)));
        add(g, 0.4, &|_| "-conect".into());
        add(g, 0.4, &|_| "-grasp".into());
        if g.chance(0.3) {
            output = "pqr";
        }
    }
    (out, output)
}

fn random_changes(seed: u64, count: usize) -> [usize; 3] {
    let dir = library().join(format!("random-{seed}"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut files: Vec<PathBuf> =
        ["A.pdb", "A.gro", "A.g96", "B.pdb", "cyc-rna.pdb", "x2.gro", "popc.pdb", "tip4p.pdb"]
            .map(|n| tests().join(n))
            .into();
    let more = ["alanine_vsite_solvated.gro", "alanine_vsite_solvated.pdb", "argon12.gro"];
    files.extend(more.map(|n| database().join(n)));
    let inputs = ["spc-and-methanol", "alanine_vsite_vacuo", "OctaneSandwich"];
    files.extend(run_inputs(&dir, &inputs));
    let mut g = Gen::new(seed);
    let mut counts = [0; 3];
    for _ in 0..count {
        let file = &files[g.below(files.len() as u64) as usize];
        let is_run_input = file.extension().is_some_and(|e| e == "tpr");
        let (options, output) = random_options(&mut g, is_run_input, &dir);
        let input: String = (0..5).map(|_| format!("{}\n", g.int(0, 4))).collect();
        let args = format!("-f {} {options}", file.display());
        let result = compare(&dir, &args, &input, output);
        counts[result.map_or(2, usize::from)] += 1;
    }
    counts
}

#[test]
fn random_changes_are_the_same() {
    let part = |i| std::thread::spawn(move || random_changes(i, 250));
    let parts: Vec<_> = (0..4).map(part).collect();
    let mut counts = [0; 3];
    for part in parts {
        let part = part.join().unwrap();
        (0..3).for_each(|i| counts[i] += part[i]);
    }
    let [refused, made, skipped] = counts;
    println!("{made} made, {refused} refused, {skipped} skipped");
    assert!(made >= 700, "{made} {refused} {skipped}");
}
