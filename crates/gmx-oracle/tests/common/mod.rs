// SPDX-License-Identifier: LGPL-2.1-or-later
//! Random topologies for the differential tests of the preparation of runs.

use std::fmt::Write as _;

use gmx_prep::directives::{Directive, interaction_function};
use gmx_testkit::Gen;

/// Parts of the messages of the port where GROMACS goes on with undefined values, hangs, or
/// does not check what the port does.
pub(crate) const UNDEFINED: [&str; 10] = [
    "Not enough parameters: there are none",
    "Unknown bond_atomtype for",
    "Expected a molecule type name and nrexcl",
    "Too few parameters on line",
    "Cannot constrain the angle",
    "in virtual_sitesn out of bounds",
    "Exclusions were given before the last atom",
    "does not belong to a molecule type",
    "Invalid cmap-type grid extent",
    "Invalid function type for cmap torsion",
];

/// A number as in a topology.
fn number(g: &mut Gen) -> String {
    match g.below(12) {
        0 => "0".to_owned(),
        1 => format!("-{:.3}", g.f64(0.0, 9.0)),
        2 => format!("{:.4e}", g.f64(0.0, 1e-3)),
        3 => g.int(1, 9).to_string(),
        _ => format!("{:.5}", g.f64(0.05, 200.0)),
    }
}

fn random_defaults(g: &mut Gen) -> String {
    let last = if g.chance(0.02) { 13 } else { 12 };
    g.pick(
        &[
            "1 1 no",
            "1 1 yes 0.5 0.5",
            "1 2 yes 0.5 0.8333",
            "1 2 yes 0.5 0.8333 12 1.2",
            "1 3 yes 0.5 0.5 9.1",
            "LJ GeomSigEps y",
            "lj arithmetic",
            "2 1 no 1.0 0.7",
            "Buckingham none no",
            "none 1 no",
            "1 0 yes",
            "7 x yes 1 1 12 0",
            "2 2 yes",
        ][..last],
    )
    .to_owned()
}

/// The atom types of the random topologies.
const TYPES: [&str; 6] = ["CT", "HC", "OW", "N1", "MW", "c2"];

fn random_atom_type(g: &mut Gen, name: &str) -> String {
    let bond_type = if g.chance(0.02) { "B1" } else { g.pick(&["", name]) };
    let atomic_number = if bond_type.is_empty() { g.pick(&["", "6"]) } else { g.pick(&["", "8"]) };
    let ptype = g.pick(&["A", "A", "A", "V", "D", "S", "a"]);
    let params: Vec<String> = (0..if g.chance(0.01) { 2 } else { 3 }).map(|_| number(g)).collect();
    let mass = number(g);
    let params = params.join(" ");
    format!("{name} {bond_type} {atomic_number} {mass} {:.3} {ptype} {params}", g.f64(-1.0, 1.0))
}

/// Function numbers of a directive with their numbers of parameters in state A and in all.
fn functions(d: Directive) -> Vec<(i32, usize, usize)> {
    let one = |n: i32| {
        let f = interaction_function(d, n).ok()?;
        Some((n, f.info().num_params_a, f.num_params()))
    };
    (1..15).filter_map(one).collect()
}

/// A type number and parameters, mostly as many as there have to be.
fn random_params(g: &mut Gen, d: Directive, may_lack: bool) -> String {
    let all = functions(d);
    let (n, a, both) = all[g.below(all.len() as u64) as usize];
    let count = match g.below(if may_lack { 12 } else { 6 }) {
        0..=2 => a,
        3 | 4 => both,
        5 if g.chance(0.05) => 1 + g.below(14) as usize,
        5 => both,
        _ => 0,
    };
    let mut params: Vec<String> = (0..count).map(|_| number(g)).collect();
    // Multiplicities and table numbers may not differ between the states.
    if a >= 1 && count == both && both == 2 * a && g.chance(0.8) {
        params[2 * a - 1] = params[a - 1].clone();
    }
    format!("{n} {}", params.join(" "))
}

fn names(g: &mut Gen, n: usize, wildcard: bool) -> String {
    let one = |g: &mut Gen| {
        if wildcard && g.chance(0.3) { "X" } else { g.pick(&TYPES[..4]) }
    };
    (0..n).map(|_| one(g)).collect::<Vec<_>>().join(" ")
}

fn random_type_line(g: &mut Gen, d: Directive) -> String {
    match d {
        Directive::DihedralTypes => {
            let atoms = if g.chance(0.3) { 2 } else { 4 };
            format!("{} {}", names(g, atoms, true), random_params(g, d, false))
        }
        Directive::NonbondParams => {
            let params: Vec<String> = (0..g.pick(&[2, 2, 2, 3])).map(|_| number(g)).collect();
            format!("{} {} {}", names(g, 2, false), g.pick(&[1, 1, 2]), params.join(" "))
        }
        Directive::AngleTypes => {
            format!("{} {}", names(g, 3, false), random_params(g, d, false))
        }
        Directive::CmapTypes => {
            let residue = g.pick(&["", "", "-*", "-ALA"]);
            let atoms: Vec<String> =
                (0..5).map(|_| format!("{}{residue}", g.pick(&TYPES[..3]))).collect();
            let grid: Vec<String> = (0..4).map(|_| number(g)).collect();
            let name = g.pick(&["", "map1", "map2"]);
            format!("{} 1 2 2 {name}\\\n{}", atoms.join(" "), grid.join(" "))
        }
        _ => format!("{} {}", names(g, 2, false), random_params(g, d, false)),
    }
}

fn random_atoms(g: &mut Gen, n: usize, text: &mut String) {
    *text += "[ atoms ]\n";
    let mut residue = 1;
    let perturbed = g.chance(0.25);
    for i in 1..=n {
        residue += i32::from(g.chance(0.2));
        let insertion = g.pick(&["", "", "", "A"]);
        let name = g.pick(&["C1", "H1", "H2", "OW", "HW1", "1HB", "N"]);
        let residue_name = g.pick(&["ALA", "SOL"]);
        write!(text, "{i} {} {residue}{insertion} {residue_name} {name} {i}", names(g, 1, false))
            .unwrap();
        if g.chance(0.8) {
            write!(text, " {:.3}", g.f64(-1.0, 1.0)).unwrap();
            if g.chance(0.8) {
                write!(text, " {:.3}", g.f64(1.0, 20.0)).unwrap();
                if perturbed && g.chance(0.5) {
                    write!(text, " {}", names(g, 1, false)).unwrap();
                    for _ in 0..g.below(3) {
                        write!(text, " {:.2}", g.f64(0.0, 2.0)).unwrap();
                    }
                }
            }
        }
        *text += "\n";
    }
}

/// Directives of molecule types with their numbers of atoms.
const INTERACTIONS: [(Directive, usize); 21] = [
    (Directive::Bonds, 2),
    (Directive::Bonds, 2),
    (Directive::Pairs, 2),
    (Directive::PairsNb, 2),
    (Directive::Angles, 3),
    (Directive::Angles, 3),
    (Directive::Dihedrals, 4),
    (Directive::Dihedrals, 4),
    (Directive::Constraints, 2),
    (Directive::Settles, 1),
    (Directive::VirtualSites1, 2),
    (Directive::VirtualSites2, 3),
    (Directive::VirtualSites3, 4),
    (Directive::VirtualSites4, 5),
    (Directive::Polarization, 2),
    (Directive::WaterPolarization, 5),
    (Directive::TholePolarization, 4),
    (Directive::PositionRestraints, 1),
    (Directive::AngleRestraints, 4),
    (Directive::DistanceRestraints, 2),
    (Directive::DihedralRestraints, 4),
];

fn random_atom_numbers(g: &mut Gen, count: usize, num_atoms: usize) -> String {
    // Mostly different atoms.
    let first = g.below(num_atoms as u64) as usize;
    let mut out = String::new();
    for i in 0..count {
        let n = if g.chance(0.002) { g.int(-1, 12) } else { ((first + i) % num_atoms + 1) as i64 };
        write!(out, "{n} ").unwrap();
    }
    out
}

fn random_interactions(g: &mut Gen, num_atoms: usize, sections: u64, text: &mut String) {
    for _ in 0..sections {
        if g.chance(0.05) {
            *text += "[ cmap ]\n";
            for _ in 0..g.below(3) {
                let maps = g.pick(&["1", "1", "1 1", "1 2", "", "map1", "1 map1"]);
                writeln!(text, "{} 1 {maps}", random_atom_numbers(g, 5, num_atoms)).unwrap();
            }
        }
        if g.chance(0.12) {
            *text += "[ virtual_sitesn ]\n";
            let (site, number) = (g.below(num_atoms as u64) + 1, g.int(1, 3));
            write!(text, "{site} {number}").unwrap();
            for _ in 0..if g.chance(0.02) { 0 } else { g.pick(&[1, 2, 2, 3]) } {
                write!(text, " {}", g.below(num_atoms as u64) + 1).unwrap();
                if number == 3 {
                    write!(text, " {:.2}", g.f64(0.0, 1.0)).unwrap();
                }
            }
            *text += "\n";
        }
        let (d, atoms) = g.pick(&INTERACTIONS);
        if d == Directive::Settles && g.chance(0.95) {
            if num_atoms >= 3 {
                *text += "[ settles ]\n1 1 0.1 0.16\n";
            }
            continue;
        }
        writeln!(text, "[ {} ]", d.name()).unwrap();
        for _ in 0..g.below(4) {
            let atoms = random_atom_numbers(g, atoms, num_atoms);
            let params = if g.chance(0.05) { String::new() } else { random_params(g, d, true) };
            writeln!(text, "{atoms} {params}").unwrap();
        }
    }
}

pub(crate) fn random_topology(g: &mut Gen) -> String {
    let mut text = String::new();
    if g.chance(0.15) {
        text += "#define _FF_AMBER_LEAP_ATOM_REORDERING\n";
    }
    writeln!(text, "[ defaults ]\n{}\n[ atomtypes ]", random_defaults(g)).unwrap();
    for name in TYPES {
        text += &random_atom_type(g, name);
        text += "\n";
    }
    if g.chance(0.1) {
        text += &random_atom_type(g, "CT");
        text += "\n";
    }
    let of_types = [
        Directive::BondTypes,
        Directive::ConstraintTypes,
        Directive::PairTypes,
        Directive::AngleTypes,
        Directive::DihedralTypes,
        Directive::DihedralTypes,
        Directive::NonbondParams,
        Directive::CmapTypes,
    ];
    for d in of_types.into_iter().filter(|_| g.chance(0.7)).collect::<Vec<_>>() {
        writeln!(text, "[ {} ]", d.name()).unwrap();
        for _ in 0..g.below(8) {
            let line = random_type_line(g, d);
            for _ in 0..g.pick(&[1, 1, 1, 2]) {
                text += &line;
                text += "\n";
            }
            if d == Directive::DihedralTypes && g.chance(0.5) {
                // The terms of one dihedral, of which any but the first may differ.
                let atoms = names(g, 4, true);
                for n in 1..2 + g.below(4) {
                    writeln!(text, "{atoms} 9 {} {} {n}", number(g), number(g)).unwrap();
                }
            }
        }
    }
    if g.chance(0.5) {
        text += "[ dihedraltypes ]\nX X X X 4 180 1 2\n";
    }
    let sizes = [3 + g.below(6) as usize, 1 + g.below(4) as usize];
    for (name, n) in ["one", "Two"].into_iter().zip(sizes) {
        writeln!(text, "[ moleculetype ]\n{name} {}", g.below(4)).unwrap();
        random_atoms(g, n, &mut text);
        if g.chance(0.3) {
            // A chain with all its angles, which can be constrained.
            let bond = g.pick(&[1, 1, 1, 2, 6]);
            text += "[ bonds ]\n";
            for i in 1..n {
                writeln!(text, "{i} {} {bond} 0.1{} 1000", i + 1, g.below(9)).unwrap();
            }
            text += "[ angles ]\n";
            for i in 1..n.saturating_sub(1) {
                writeln!(text, "{i} {} {} 1 10{} 50", i + 1, i + 2, g.below(9)).unwrap();
            }
        }
        if g.chance(0.3) && n > 3 {
            // Impropers that LEaP orders, with the same atoms in both molecule types.
            text += "[ dihedrals ]\n1 2 3 4 4\n2 1 3 4 4\n4 1 3 2 4\n";
        }
        if g.chance(0.3) && n > 3 {
            writeln!(text, "[ dihedrals ]\n1 2 3 4 9\n4 3 2 1 9").unwrap();
        }
        let sections = g.below(7);
        random_interactions(g, n, sections, &mut text);
        if g.chance(0.3) {
            text += "[ bonds ]\n[ exclusions ]\n";
            for _ in 0..g.below(3) {
                text += &random_atom_numbers(g, 3, n);
                text += "\n";
            }
        }
    }
    text += g.pick(&["[ system ]\na system\n", "[ system ]\n", "[ System ]\nx\ny  z ; c\n"]);
    text += g.pick(&["[ molecules ]\none 1\n", "[ molecules ]\ntwo 2\none 3\nTwo 1\n"]);
    if g.chance(0.2) {
        text += "[ intermolecular_interactions ]\n";
        let total = sizes[0];
        let (d, atoms) = g.pick(&[(Directive::Bonds, 2), (Directive::Angles, 3)]);
        writeln!(text, "[ {} ]", d.name()).unwrap();
        for _ in 0..g.below(3) {
            let atoms = random_atom_numbers(g, atoms, total);
            writeln!(text, "{atoms} {}", random_params(g, d, false)).unwrap();
        }
    }
    text
}

/// The atoms of a chain with one hydrogen for each heavy atom, some of them virtual sites.
struct Chain {
    heavy: usize,
    /// The kind of virtual site that a hydrogen is.
    sites: Vec<Option<(Directive, i32)>>,
}

/// Function numbers of `[ virtual_sites2 ]` to `[ virtual_sitesn ]`, with those that can go
/// without parameters first.
const SITES: [(Directive, i32); 10] = [
    (Directive::VirtualSites3, 1),
    (Directive::VirtualSites3, 2),
    (Directive::VirtualSites3, 3),
    (Directive::VirtualSites3, 4),
    (Directive::VirtualSites2, 1),
    (Directive::VirtualSites4, 2),
    (Directive::VirtualSites2, 2),
    (Directive::VirtualSites1, 1),
    (Directive::VirtualSitesN, 1),
    (Directive::VirtualSitesN, 2),
];

/// Interactions that can be between any atoms, with their numbers of atoms.
const ANYWHERE: [(Directive, usize); 12] = [
    (Directive::Bonds, 2),
    (Directive::Bonds, 2),
    (Directive::Constraints, 2),
    (Directive::Pairs, 2),
    (Directive::PairsNb, 2),
    (Directive::Angles, 3),
    (Directive::Angles, 3),
    (Directive::Dihedrals, 4),
    (Directive::Dihedrals, 4),
    (Directive::PositionRestraints, 1),
    (Directive::DihedralRestraints, 4),
    (Directive::AngleRestraints, 4),
];

/// Different atoms, counted from 1.
fn different(g: &mut Gen, count: usize, among: &[usize]) -> Vec<usize> {
    let mut left = among.to_vec();
    (0..count).map(|_| left.swap_remove(g.below(left.len() as u64) as usize)).collect()
}

fn joined(atoms: &[usize]) -> String {
    atoms.iter().map(|a| format!("{a} ")).collect()
}

fn site(g: &mut Gen, i: usize, chain: &Chain, text: &mut String) {
    let Some((d, function)) = chain.sites[i] else { return };
    // The hydrogen follows its heavy atom; the neighbours of that come next.
    let own = 2 * i + 1;
    let mut from = vec![own];
    for distance in 1..chain.heavy {
        from.extend((i >= distance).then(|| own - 2 * distance));
        from.extend((i + distance < chain.heavy).then_some(own + 2 * distance));
    }
    let count = match d {
        Directive::VirtualSites1 => 1,
        Directive::VirtualSites2 => 2,
        Directive::VirtualSites3 => 3,
        _ => 4,
    };
    from.truncate(count);
    writeln!(text, "[ {} ]", d.name()).unwrap();
    if d == Directive::VirtualSitesN {
        writeln!(text, "{} {function} {}", own + 1, joined(&from)).unwrap();
        return;
    }
    let mut params = String::new();
    if g.chance(0.85) {
        let n = interaction_function(d, function).unwrap().info().num_params_a;
        let value = |g: &mut Gen| {
            let angle = d == Directive::VirtualSites3 && function == 3;
            if angle { g.f64(90.0, 130.0) } else { g.f64(0.05, 0.4) }
        };
        params = (0..n).map(|_| format!(" {:.4}", value(g))).collect();
    }
    writeln!(text, "{} {} {function}{params}", own + 1, joined(&from)).unwrap();
}

/// A molecule type without mistakes.
fn sound_molecule(g: &mut Gen, name: &str, text: &mut String) {
    let heavy = 4 + g.below(4) as usize;
    let sites = (0..heavy).map(|_| g.chance(0.2).then(|| g.pick(&SITES))).collect();
    let chain = Chain { heavy, sites };
    writeln!(text, "[ moleculetype ]\n{name} {}\n[ atoms ]", g.below(4)).unwrap();
    let perturbed = g.chance(0.3);
    for i in 0..heavy {
        let is_site = chain.sites[i].is_some();
        let kind = g.pick(&["CT", "CT", "CX", "N1", "OW"]);
        let charge = g.pick(&["0", "0.3", "-0.4"]);
        write!(text, "{} {kind} {} RES X {} {charge}", 2 * i + 1, 1 + i / 3, 1 + i / 2).unwrap();
        if g.chance(0.2) {
            text.push_str(" 14");
            if perturbed && g.chance(0.7) {
                write!(text, " {} {charge} {}", g.pick(&["CT", "OW"]), g.pick(&[14, 14, 15]))
                    .unwrap();
            }
        }
        let (kind, mass) = if is_site { (g.pick(&["MW", "HC"]), "0") } else { ("HC", "1.008") };
        writeln!(text, "\n{} {kind} {} RES H {} 0.1 {mass}", 2 * i + 2, 1 + i / 3, 1 + i / 2)
            .unwrap();
    }
    *text += "[ bonds ]\n";
    for i in 0..heavy {
        // A virtual site can't be in a constraint, which bonds may become.
        if chain.sites[i].is_none() || g.chance(0.1) {
            writeln!(text, "{} {} 1", 2 * i + 1, 2 * i + 2).unwrap();
        }
        if i > 0 {
            let params = g.pick(&["1", "1", "1", "1 0.15 2000", "1 0.15 2000 0.16 3000"]);
            writeln!(text, "{} {} {params}", 2 * i - 1, 2 * i + 1).unwrap();
        }
    }
    *text += "[ angles ]\n";
    let lacks_angle = g.chance(0.1);
    for i in 1..heavy {
        writeln!(text, "{} {} {} 1", 2 * i - 1, 2 * i + 1, 2 * i + 2).unwrap();
        if !lacks_angle {
            writeln!(text, "{} {} {} 1", 2 * i + 1, 2 * i - 1, 2 * i).unwrap();
        }
        if i + 1 < heavy {
            writeln!(text, "{} {} {} 1", 2 * i - 1, 2 * i + 1, 2 * i + 3).unwrap();
        }
    }
    *text += "[ dihedrals ]\n";
    for i in 2..heavy - 1 {
        let kind = g.pick(&["9", "9", "3", "1 180 2 3", "1 0 5 0", "2 30 50"]);
        writeln!(text, "{} {} {} {} {kind}", 2 * i - 3, 2 * i - 1, 2 * i + 1, 2 * i + 3).unwrap();
    }
    for i in 0..heavy {
        site(g, i, &chain, text);
    }
    if g.chance(0.5) {
        writeln!(text, "[ pairs ]\n1 {} 1\n2 {} 1", 2 * heavy - 1, 2 * heavy).unwrap();
    }
    let real: Vec<usize> = (0..2 * heavy)
        .filter(|a| a % 2 == 0 || chain.sites[a / 2].is_none())
        .map(|a| a + 1)
        .collect();
    let all: Vec<usize> = (1..=2 * heavy).collect();
    for _ in 0..g.below(5) {
        let (d, count) = g.pick(&ANYWHERE);
        let known: Vec<_> = functions(d);
        let (function, for_a, for_both) = g.pick(&known);
        let (d_name, count) = (d.name(), if d == Directive::AngleRestraints { 4 } else { count });
        let among = if g.chance(0.8) { &real } else { &all };
        let atoms = different(g, count, among);
        let mut params: Vec<String> =
            (0..for_a).map(|_| format!("{:.3}", g.f64(0.05, 3.0))).collect();
        // Multiplicities and numbers of tables are integers, the same in both states.
        params.iter_mut().skip(if count == 4 { 2 } else { 0 }).step_by(9).for_each(|p| {
            if count == 4 || g.chance(0.2) {
                *p = g.pick(&["1", "2", "0", "3"]).to_owned();
            }
        });
        if for_both == 2 * for_a && g.chance(0.3) {
            params.extend_from_within(..);
        }
        writeln!(text, "[ {d_name} ]\n{}{function} {}", joined(&atoms), params.join(" ")).unwrap();
    }
    if g.chance(0.2) {
        writeln!(text, "[ exclusions ]\n1 {} {}", heavy, 2 * heavy).unwrap();
    }
}

/// A topology that can be simulated in most cases.
pub(crate) fn sound_topology(g: &mut Gen) -> String {
    let rule = g.pick(&["1 1 yes 0.5 0.5", "1 2 yes 0.5 0.8333", "1 3 yes 1 1", "1 2 yes 0.7 0.7"]);
    let (first, second) = if rule.starts_with("1 1") { (2e-3, 3e-6) } else { (0.3, 0.4) };
    let mut text = format!("[ defaults ]\n{rule}\n[ atomtypes ]\n");
    let scale = g.f64(0.8, 1.1);
    for (name, number, mass, ptype, factor) in [
        ("CT", 6, 12.011, "A", 1.0),
        // The same, which makes them one.
        ("CX", 6, 12.011, "A", 1.0),
        ("HC", 1, 1.008, "A", 0.5),
        ("N1", 7, 14.007, "A", scale),
        ("OW", 8, 15.999, "A", 0.9),
        ("MW", 0, 0.0, "V", 0.0),
    ] {
        let (a, b) = (first * factor, second * factor);
        writeln!(text, "{name} {number} {mass} 0 {ptype} {a:.6e} {b:.6e}").unwrap();
    }
    if g.chance(0.3) {
        writeln!(text, "[ nonbond_params ]\nCT OW 1 {:.6e} {second:.6e}", first * 1.1).unwrap();
    }
    text += "[ bondtypes ]\n";
    let names = ["CT", "CX", "N1", "OW", "HC", "MW"];
    for (i, a) in names.iter().enumerate() {
        for b in &names[i..] {
            let length = if ["HC", "MW"].contains(b) { 0.1 } else { 0.14 };
            writeln!(text, "{a} {b} 1 {length} 300000").unwrap();
        }
    }
    text += "[ angletypes ]\n";
    for middle in &names[..4] {
        for (i, a) in names.iter().enumerate() {
            for b in &names[i..] {
                writeln!(text, "{a} {middle} {b} 1 {} 400", 105 + i).unwrap();
            }
        }
    }
    text += "[ dihedraltypes ]\nX X X X 9 180 2 2\nX X X X 9 0 1 3\nX X X X 3 1 2 -3 0 0 0\n";
    for name in ["one", "two"] {
        sound_molecule(g, name, &mut text);
    }
    text += g.pick(&[
        "[ system ]\nrandom\n[ molecules ]\none 1\n",
        "[ system ]\nrandom\n[ molecules ]\ntwo 2\none 3\ntwo 1\ntwo 1\n",
    ]);
    if g.chance(0.1) {
        text += "[ intermolecular_interactions ]\n[ bonds ]\n1 5 6 0.2 1000\n";
    }
    text
}
