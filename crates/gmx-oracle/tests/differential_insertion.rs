// SPDX-License-Identifier: LGPL-2.1-or-later
//! T0 differential tests of inserting molecules: `gmx insert-molecules` of the pinned GROMACS
//! and the port must write the same structure, or both refuse.
#![cfg(gmx_oracle)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use gmx_core::pbc::PbcType;
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_io::atom_properties::{AtomProperties, Property};
use gmx_io::index::ResidueTypes;
use gmx_io::xvg;
use gmx_oracle as _; // for its `cbrt`, see finding F-31
use gmx_prep::configuration::Configuration;
use gmx_prep::insertion::{Place, Rotation, Settings, insert, number_for_concentration};
use gmx_testkit::{Gen, boxes};

mod program;
use program::{gmx, repo};

/// What to do.
#[derive(Debug, Clone)]
struct Case {
    system: Option<PathBuf>,
    molecule: PathBuf,
    edges: Option<RVec>,
    concentration: Option<f32>,
    /// The text of a file with places, and the distance from them.
    places: Option<(String, RVec)>,
    /// The name of residues that can be replaced, or all.
    replace: Option<&'static str>,
    settings: Settings,
    output: &'static str,
}

fn ours(case: &Case) -> GmxResult<(Vec<u8>, Vec<String>)> {
    let read = |name: &str| std::fs::read(repo().join("vendors/gromacs/share/top").join(name));
    let types = ResidueTypes::parse(&read("residuetypes.dat").unwrap())?;
    let log = &mut Vec::new();
    let radii =
        AtomProperties::parse(Property::Radius, &read("vdwradii.dat").unwrap(), &types, log)?;
    let mut system = match &case.system {
        Some(path) => Configuration::read_without_chains(path)?,
        None => Configuration::empty(""),
    };
    system.v = None;
    let can_go = |i: usize| match case.replace {
        Some("all") => true,
        Some(name) => name.split_whitespace().any(|n| system.residue_name(i).unwrap() == n),
        None => false,
    };
    let replaceable: Vec<bool> = (0..system.atoms.len()).map(can_go).collect();
    if case.replace.is_some() && !replaceable.contains(&true) {
        return Err(GmxError::InvalidInput("the selection never matches".into()));
    }
    if let Some(edges) = case.edges {
        system.pbc_type = PbcType::Xyz;
        system.box_ = boxes::rectangular(edges[0], edges[1], edges[2]);
    }
    let mut settings = case.settings.clone();
    if let Some(c) = case.concentration {
        settings.place = Place::Random(number_for_concentration(&system, c)?);
    }
    if let Some((text, range)) = &case.places {
        let rows = xvg::read(text.as_bytes())?;
        settings.place =
            Place::Near(rows.iter().map(|r| r[..].try_into().unwrap()).collect(), *range);
    }
    let molecule = Configuration::read_without_chains(&case.molecule)?;
    if case.system.is_none() {
        system.title.clone_from(&molecule.title);
    }
    let mut log = Vec::new();
    insert(&mut system, &molecule, &replaceable, &radii, &settings, &mut log)?;
    Ok((system.to_file(Path::new(case.output))?, log))
}

/// Whether both made a structure.
fn compare(dir: &Path, case: &Case) -> bool {
    let s = &case.settings;
    let mut args = format!(
        "insert-molecules -ci {} -o {} -try {} -seed {} -radius {} -scale {}",
        case.molecule.display(),
        case.output,
        s.attempts,
        s.seed,
        s.default_distance,
        s.scale
    );
    args += match s.rotation {
        Rotation::Xyz => "",
        Rotation::Z => " -rot z",
        Rotation::None => " -rot none",
    };
    if let Place::Random(count) = s.place {
        args += &format!(" -nmol {count}");
    }
    if let Some(system) = &case.system {
        args += &format!(" -f {}", system.display());
    }
    if let Some([a, b, c]) = case.edges {
        args += &format!(" -box {a} {b} {c}");
    }
    if let Some(c) = case.concentration {
        args += &format!(" -conc {c}");
    }
    if let Some((text, [a, b, c])) = &case.places {
        std::fs::write(dir.join("places.dat"), text).unwrap();
        args += &format!(" -ip places.dat -dr {a} {b} {c}");
    }
    let mut args: Vec<String> = args.split_whitespace().map(str::to_owned).collect();
    if let Some(replace) = case.replace {
        let all = replace == "all";
        let selection = if all { replace.to_owned() } else { format!("resname {replace}") };
        args.extend(["-replace".to_owned(), selection]);
    }
    let _ = std::fs::remove_file(dir.join(case.output));
    let ours = ours(case);
    let (done, printed) = gmx(dir, &args, "");
    assert_eq!(done, ours.is_ok(), "{case:?}: {:?}\n{printed}", ours.err());
    let Ok((structure, log)) = ours else { return false };
    for line in &log {
        assert!(printed.contains(line), "{case:?}: {line}\n{printed}");
    }
    let theirs = std::fs::read(dir.join(case.output)).unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    for (a, b) in text(&structure).lines().zip(text(&theirs).lines()) {
        assert_eq!(a, b, "{case:?}");
    }
    assert_eq!(structure.len(), theirs.len(), "{case:?}");
    true
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gmx-rs-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn base(molecule: &str) -> Case {
    Case {
        system: None,
        molecule: tests().join(molecule),
        edges: None,
        concentration: None,
        places: None,
        replace: None,
        settings: Settings {
            place: Place::Random(1),
            attempts: 10,
            seed: 1997,
            default_distance: 0.105,
            scale: 0.57,
            rotation: Rotation::Xyz,
        },
        output: "out.gro",
    }
}

fn tests() -> PathBuf {
    repo().join("vendors/gromacs/src/gromacs/gmxpreprocess/tests")
}

fn database() -> PathBuf {
    repo().join("vendors/gromacs/src/testutils/simulationdatabase")
}

/// A run input file of three equal molecules, each large enough to be a chain.
fn chains(dir: &Path) -> PathBuf {
    let one = repo().join("vendors/gromacs/src/testutils/simulationdatabase/alanine_vsite_vacuo");
    let one = one.display().to_string();
    let run = |args: &str| {
        let args: Vec<String> = args.split_whitespace().map(str::to_owned).collect();
        let (done, printed) = gmx(dir, &args, "");
        assert!(done, "{printed}");
    };
    run(&format!("insert-molecules -ci {one}.gro -nmol 3 -box 4 -seed 1 -o chains.gro"));
    let topology = std::fs::read_to_string(format!("{one}.top")).unwrap();
    let (start, last) = topology.trim_end().rsplit_once('\n').unwrap();
    let name = last.split_whitespace().next().unwrap();
    std::fs::write(dir.join("chains.top"), format!("{start}\n{name} 3\n")).unwrap();
    let mdp = "rcoulomb = 0.5\nrvdw = 0.5\nrlist = 0.5\nverlet-buffer-tolerance = -1\n";
    let include = Path::new(&one).parent().unwrap().display().to_string();
    std::fs::write(dir.join("chains.mdp"), format!("{mdp}include = -I{include}\n")).unwrap();
    run("grompp -maxwarn 9 -f chains.mdp -c chains.gro -p chains.top -o chains.tpr");
    dir.join("chains.tpr")
}

#[test]
fn the_cases_of_upstream_are_the_same() {
    let dir = scratch("insertion-files");
    let several = |n: i32, case: Case| Case {
        settings: Settings { place: Place::Random(n), ..case.settings },
        ..case
    };
    let methanol = Some(database().join("spc-and-methanol.gro"));
    let empty = Case { edges: Some([4.0; 3]), ..base("x2.gro") };
    let places = "0.0  0.0  0.0\n1.0  2.0  3.0\n0.99 2.01 3.0\n2.0  1.0  2.0\n".to_owned();
    // The molecules get no letters of chains.
    let chains = chains(&dir);
    let cases = [
        Case { system: Some(chains.clone()), output: "out.pdb", ..base("x2.gro") },
        Case { molecule: chains, edges: Some([5.0; 3]), output: "out.pdb", ..base("x2.gro") },
        Case { system: methanol.clone(), ..base("x2.gro") },
        several(5, empty.clone()),
        several(8, Case { concentration: Some(0.130), ..empty.clone() }),
        several(2, Case { system: methanol, molecule: tests().join("x.gro"), ..empty.clone() }),
        several(
            4,
            Case {
                system: Some(database().join("spc216.gro")),
                replace: Some("all"),
                ..base("x.gro")
            },
        ),
        Case { places: Some((places, [0.0; 3])), molecule: tests().join("x0.gro"), ..empty },
    ];
    for case in &cases {
        assert!(compare(&dir, case), "{case:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

fn random_places(g: &mut Gen) -> (String, RVec) {
    let mut text = String::from("# places\n@ title\n");
    for _ in 0..g.int(1, 12) {
        let x = g.point(-0.5, 3.0);
        text += &match g.below(12) {
            0 => format!("{} {}\n", x[0], x[1]),
            1 => format!("{} x {}\n", x[0], x[1]),
            2 => format!("{}a {} {} 7\n", x[0], x[1], x[2]),
            _ => format!(" {}\t{}  {}\n", x[0], x[1], x[2]),
        };
    }
    // The first line gives the number of columns.
    text.insert_str(0, "1 1.5 0.2\n");
    text += "0 0 0";
    (text, g.point(0.0, 0.4))
}

fn random_cases(seed: u64, count: usize) -> [usize; 2] {
    let dir = scratch(&format!("insertion-{seed}"));
    let mut g = Gen::new(seed);
    let mut counts = [0; 2];
    let systems = ["spc216.gro", "spc-and-methanol.gro", "alanine_vacuo.gro", "lysozyme.pdb"];
    let molecules = ["x.gro", "x2.gro", "x0.gro", "mixed_solvent.gro", "tip4p.pdb", "A.pdb"];
    for _ in 0..count {
        let system = g.chance(0.6).then(|| database().join(g.pick(&systems)));
        let edges = [g.f32(1.0, 5.0), g.f32(1.0, 5.0), g.f32(1.0, 5.0)];
        let edges = (system.is_none() || g.chance(0.4)).then_some(edges);
        let edges = if g.chance(0.02) { Some([0.0; 3]) } else { edges };
        let replace = g.pick(&[None, None, Some("all"), Some("SOL"), Some("SOL ALA LYS")]);
        let concentration = [0.05, 0.3, -1.0, 1e-6][g.pick(&[0, 0, 0, 1, 1, 1, 1, 2, 3])];
        let case = Case {
            replace: replace.filter(|_| system.is_some()),
            system,
            edges,
            concentration: g.chance(0.2).then_some(concentration),
            places: g.chance(0.25).then(|| random_places(&mut g)),
            settings: Settings {
                place: Place::Random(g.int(1, 25) as i32),
                attempts: g.int(1, 15) as i32,
                seed: g.int(-(1 << 31) + 1, (1 << 31) - 1) as i32,
                default_distance: g.pick(&[0.105, 0.3]),
                scale: g.pick(&[0.57, 0.57, 0.2, 1.0]),
                rotation: g.pick(&[Rotation::Xyz, Rotation::Xyz, Rotation::Z, Rotation::None]),
            },
            output: g.pick(&["out.gro", "out.gro", "out.g96", "out.pdb"]),
            ..base(g.pick(&molecules))
        };
        if case.settings.seed != 0 {
            counts[usize::from(compare(&dir, &case))] += 1;
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
    counts
}

#[test]
fn random_insertions_are_the_same() {
    let parts: Vec<_> = (0..4).map(|i| std::thread::spawn(move || random_cases(i, 100))).collect();
    let mut counts = [0; 2];
    for part in parts {
        let part = part.join().unwrap();
        (0..2).for_each(|i| counts[i] += part[i]);
    }
    let [refused, made] = counts;
    println!("{made} made, {refused} refused");
    assert!(made >= 300, "{made} {refused}");
}
