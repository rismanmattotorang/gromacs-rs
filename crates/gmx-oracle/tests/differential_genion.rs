// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of replacing solvent by ions: `gmx genion` of the pinned GROMACS and
//! the port must write the same structure and topology, or both refuse. The order of the
//! molecules is that of the GNU C++ library (finding F-104), hence only on Linux.
#![cfg(all(gmx_oracle, target_os = "linux"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use gmx_core::{GmxError, GmxResult};
use gmx_io::index::{ResidueTypes, default_groups};
use gmx_io::tpr;
use gmx_oracle as _; // for its `cbrt`, see finding F-31
use gmx_prep::configuration::Configuration;
use gmx_prep::ions::{Ion, Solvent, add_ions, choose_numbers, update_topology};
use gmx_testkit::Gen;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

/// Runs the pinned GROMACS with a text as its input, and gives whether it was successful.
fn gmx(dir: &Path, args: &[String], input: &str) -> bool {
    let build = std::env::var_os("GMX_ORACLE_BUILD_DIR")
        .map_or_else(|| repo().join("target/oracle/build"), PathBuf::from);
    let mut child = Command::new(build.join("bin/gmx"))
        .current_dir(dir)
        .env("GMXLIB", repo().join("vendors/gromacs/share/top"))
        .env("GMX_MAXBACKUP", "-1")
        .arg("-quiet")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // It may end before it reads anything.
    let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
    child.wait().unwrap().success()
}

/// What to do.
#[derive(Debug)]
struct Case {
    ions: [Ion; 2],
    concentration: f32,
    neutral: bool,
    distance: f32,
    seed: i32,
    group: String,
    output: &'static str,
}

const TOPOLOGY: &str = "#include \"a.itp\"\n[ system ]\nx\n[ molecules ]\n; Water\nSOL 100\n\
                        MOL 2\nsol 5000 ; more\nWater 300\nIN 4\n";

fn ours(file: &Path, case: &mut Case) -> GmxResult<(Vec<u8>, Vec<u8>)> {
    let input = tpr::read(&std::fs::read(file).unwrap()).unwrap();
    let mut system = Configuration::from_run_input(input)?;
    system.v = None;
    let [p, n] = &mut case.ions;
    choose_numbers(&system, case.concentration, case.neutral, [&mut *p, &mut *n])?;
    let mut topology = TOPOLOGY.as_bytes().to_vec();
    if p.count > 0 || n.count > 0 {
        let types = repo().join("vendors/gromacs/share/top/residuetypes.dat");
        let types = ResidueTypes::parse(&std::fs::read(types).unwrap())?;
        let groups = default_groups(&system.atoms, &types)?;
        let group = groups.iter().find(|g| g.name == case.group);
        let group = group.ok_or_else(|| GmxError::InvalidInput("no group".into()))?;
        let solvent = Solvent::new(&system, group)?;
        let log = &mut Vec::new();
        topology = update_topology(&topology, "a.top", &group.name, [p, n], log)?;
        add_ions(&mut system, solvent, [p, n], case.distance, case.seed, log)?;
    }
    Ok((system.to_file(Path::new(case.output))?, topology))
}

/// Whether both made a structure; none if GROMACS does something undefined.
fn compare(dir: &Path, file: &Path, mut case: Case) -> Option<bool> {
    let [p, n] = &case.ions;
    let mut args = format!(
        "genion -s {} -o {} -p a.top -np {} -pname {} -pq {} -nn {} -nname {} -nq {} -rmin {} \
         -seed {} -conc {}",
        file.display(),
        case.output,
        p.count,
        p.name,
        p.charge,
        n.count,
        n.name,
        n.charge,
        case.distance,
        case.seed,
        case.concentration
    );
    if case.neutral {
        args += " -neutral";
    }
    let what = format!("{} {case:?}", file.display());
    let ours = ours(file, &mut case);
    if let Err(GmxError::InvalidInput(m)) = &ours {
        // GROMACS reads outside of its lists or never ends.
        let endless = m.starts_with("Can't neutralize");
        if m.contains("No more replaceable") || endless && case.ions[0].charge != 1 {
            return None;
        }
    }
    std::fs::write(dir.join("a.top"), TOPOLOGY).unwrap();
    let _ = std::fs::remove_file(dir.join(case.output));
    let args: Vec<String> = args.split_whitespace().map(str::to_owned).collect();
    let done = gmx(dir, &args, &format!("{}\n", case.group));
    assert_eq!(done, ours.is_ok(), "{what}: {:?}", ours.err());
    let Ok((structure, topology)) = ours else { return Some(false) };
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let theirs = std::fs::read(dir.join(case.output)).unwrap();
    for (a, b) in text(&structure).lines().zip(text(&theirs).lines()) {
        assert_eq!(a, b, "{what}");
    }
    assert_eq!(structure.len(), theirs.len(), "{what}");
    assert_eq!(text(&topology), text(&std::fs::read(dir.join("a.top")).unwrap()), "{what}");
    Some(true)
}

fn random_case(g: &mut Gen) -> Case {
    let ion = |g: &mut Gen, names: &[&str], sign: i32| Ion {
        name: g.pick(names).to_owned(),
        count: if g.chance(0.02) { -1 } else { g.int(0, 12) as i32 },
        charge: sign * g.pick(&[1, 1, 1, 2, 3]),
    };
    Case {
        ions: [ion(g, &["NA", "K", "CU2+", "NH4+"], 1), ion(g, &["CL", "BR-", "SO4-2"], -1)],
        concentration: if g.chance(0.4) { g.f32(0.05, 3.0) } else { 0.0 },
        neutral: g.chance(0.3),
        distance: g.pick(&[0.6, 0.6, 0.0, 0.3, 1.0]),
        seed: g.int(1, 1 << 30) as i32,
        group: g.pick(&["Water", "Water", "Water", "SOL", "SOL", "Other", "System"]).to_owned(),
        output: g.pick(&["out.gro", "out.gro", "out.g96", "out.pdb"]),
    }
}

#[test]
fn ions_replace_the_same_molecules() {
    let dir = std::env::temp_dir().join(format!("gmx-rs-genion-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let database = repo().join("vendors/gromacs/src/testutils/simulationdatabase");
    let mut files = Vec::new();
    for system in ["spc216_with_methane", "spc216", "alanine_vsite_solvated", "tip3p5", "lysozyme"]
    {
        let mdp = "verlet-buffer-tolerance = -1\nrcoulomb = 0.5\nrvdw = 0.5\nrlist = 0.5\n";
        std::fs::write(dir.join("a.mdp"), mdp).unwrap();
        let (base, out) = (database.join(system), dir.join(format!("{system}.tpr")));
        let args = format!(
            "grompp -maxwarn 9 -f a.mdp -c {0}.gro -p {0}.top -o {1}",
            base.display(),
            out.display()
        );
        let args: Vec<String> = args.split_whitespace().map(str::to_owned).collect();
        assert!(gmx(&dir, &args, ""), "{system}");
        files.push(out);
    }

    // The test of upstream.
    let ion = |name: &str, charge| Ion { name: name.into(), count: 0, charge };
    let case = Case {
        ions: [ion("NA", 1), ion("CL", -1)],
        concentration: 1.0,
        neutral: false,
        distance: 0.6,
        seed: 1997,
        group: "Water".into(),
        output: "out.gro",
    };
    assert_eq!(compare(&dir, &files[0], case), Some(true));

    let mut g = Gen::new(8);
    let mut counts = [0; 3];
    for _ in 0..500 {
        let case = random_case(&mut g);
        let file = &files[g.below(files.len() as u64) as usize];
        counts[compare(&dir, file, case).map_or(2, usize::from)] += 1;
    }
    let [refused, made, skipped] = counts;
    println!("{made} made, {refused} refused, {skipped} skipped");
    assert!(made >= 110, "{made} {refused} {skipped}");
    std::fs::remove_dir_all(&dir).unwrap();
}
