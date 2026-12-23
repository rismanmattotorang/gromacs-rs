// SPDX-License-Identifier: LGPL-2.1-or-later
//! The evaluator: an expression and a system give a set of atoms.
//!
//! A selection is a mask over the atoms, in the engine's own order, so the answer can be
//! used to index a trajectory frame without a second lookup. Everything a selection
//! cannot answer exactly — a chain the topology does not carry, a triclinic box the
//! distance search does not wrap — comes back as a warning beside the answer rather than
//! as a silent empty set.

use crate::ast::{By, Class, CompareOp, Expr, Number, Pattern, Property, Proximity, Spread};
use crate::error::{SelectError, SelectResult, Span};
use crate::system::{
    AMINO_ACIDS, BACKBONE, IONS, METALS, NUCLEOTIDES, OTHER_SOLVENTS, System, WATERS, in_table,
    vdw_radius,
};
use gmx_topology::atoms::ParticleType;

/// The atoms an expression chose.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Selection {
    /// One entry per atom: whether it is in the selection.
    pub mask: Vec<bool>,
    /// What the evaluator could not answer exactly.
    pub warnings: Vec<String>,
}

impl Selection {
    /// A selection of nothing, over `len` atoms.
    #[must_use]
    pub fn empty(len: usize) -> Self {
        Self { mask: vec![false; len], warnings: Vec::new() }
    }

    /// The indices of the chosen atoms, from 0, in order.
    #[must_use]
    pub fn indices(&self) -> Vec<usize> {
        self.mask.iter().enumerate().filter(|(_, on)| **on).map(|(i, _)| i).collect()
    }

    /// How many atoms are chosen.
    #[must_use]
    pub fn count(&self) -> usize {
        self.mask.iter().filter(|on| **on).count()
    }

    /// Whether atom `i` is chosen.
    #[must_use]
    pub fn has(&self, i: usize) -> bool {
        self.mask.get(i).copied().unwrap_or(false)
    }
}

/// Evaluates `expr` over `system`.
///
/// # Errors
/// If the expression asks for something the system cannot answer, such as a distance
/// without coordinates.
pub fn evaluate(expr: &Expr, system: &System) -> SelectResult<Selection> {
    let mut state = State { system, warnings: Vec::new() };
    let mask = state.run(expr)?;
    Ok(Selection { mask, warnings: state.warnings })
}

struct State<'a> {
    system: &'a System,
    warnings: Vec<String>,
}

impl State<'_> {
    fn warn(&mut self, message: impl Into<String>) {
        let message = message.into();
        if !self.warnings.contains(&message) {
            self.warnings.push(message);
        }
    }

    fn run(&mut self, expr: &Expr) -> SelectResult<Vec<bool>> {
        let n = self.system.len();
        Ok(match expr {
            Expr::All => vec![true; n],
            Expr::None => vec![false; n],
            Expr::Class(class, span) => self.class(*class, *span)?,
            Expr::Property { property, values, span } => self.property(*property, values, *span),
            Expr::Compare { property, op, value, span } => {
                self.compare(*property, *op, *value, *span)?
            }
            Expr::Not(inner) => {
                let mut mask = self.run(inner)?;
                for on in &mut mask {
                    *on = !*on;
                }
                mask
            }
            Expr::And(a, b) => {
                let (a, b) = (self.run(a)?, self.run(b)?);
                a.iter().zip(&b).map(|(x, y)| *x && *y).collect()
            }
            Expr::Or(a, b) => {
                let (a, b) = (self.run(a)?, self.run(b)?);
                a.iter().zip(&b).map(|(x, y)| *x || *y).collect()
            }
            Expr::By(by, inner, span) => {
                let mask = self.run(inner)?;
                self.by(*by, &mask, *span)
            }
            Expr::Proximity { op, lhs, distance, rhs, span } => {
                let (lhs, rhs) = (self.run(lhs)?, self.run(rhs)?);
                self.proximity(*op, &lhs, *distance, &rhs, *span)?
            }
            Expr::Spread { op, arg, distance, span } => {
                let arg = self.run(arg)?;
                self.spread(*op, &arg, *distance, *span)?
            }
        })
    }

    fn class(&mut self, class: Class, span: Span) -> SelectResult<Vec<bool>> {
        let system = self.system;
        let n = system.len();
        let mut mask = vec![false; n];
        for (i, on) in mask.iter_mut().enumerate() {
            let res = system.res_name(i);
            let name = system.name(i);
            let element = system.element(i);
            let protein = in_table(AMINO_ACIDS, res);
            let nucleic = in_table(NUCLEOTIDES, res);
            let water = in_table(WATERS, res);
            let solvent = water || in_table(OTHER_SOLVENTS, res);
            let ion = !protein
                && !nucleic
                && (in_table(IONS, res) || (in_table(IONS, name) && res.len() <= 4 && !solvent));
            *on = match class {
                Class::Protein => protein,
                Class::Nucleic => nucleic,
                Class::Polymer => protein || nucleic,
                Class::Water => water,
                Class::Solvent => solvent,
                Class::Ions => ion,
                Class::Hydro => element.eq_ignore_ascii_case("H"),
                Class::Heavy => !element.eq_ignore_ascii_case("H"),
                Class::Backbone => (protein || nucleic) && in_table(BACKBONE, name),
                Class::Sidechain => (protein || nucleic) && !in_table(BACKBONE, name),
                Class::Organic => !protein && !nucleic && !solvent && !ion && has_carbon(element),
                Class::Metals => in_table(METALS, element),
                Class::Virtual => !matches!(
                    system.ptypes.get(i).copied().unwrap_or(ParticleType::Atom),
                    ParticleType::Atom
                ),
            };
        }
        if mask.iter().all(|on| !on) && n > 0 {
            self.warn(format!(
                "`{}` chose no atom: the residue names of this system are not the ones it knows",
                class_word(class)
            ));
            let _ = span;
        }
        Ok(mask)
    }

    fn property(&mut self, property: Property, values: &[Pattern], span: Span) -> Vec<bool> {
        let system = self.system;
        let n = system.len();
        if property == Property::Chain && system.chains.is_empty() {
            self.warn(
                "this system carries no chain identifier (a run input drops it), so `chain` \
                 chooses no atom; select by `molecule` or by residue number instead",
            );
            let _ = span;
            return vec![false; n];
        }
        let mut mask = vec![false; n];
        for (i, on) in mask.iter_mut().enumerate() {
            *on = match property {
                Property::Name => values.iter().any(|p| p.matches_text(system.name(i))),
                Property::ResName => values.iter().any(|p| p.matches_text(system.res_name(i))),
                Property::Element => values.iter().any(|p| p.matches_text(system.element(i))),
                Property::Type => values
                    .iter()
                    .any(|p| p.matches_text(system.types.get(i).map_or("", String::as_str))),
                Property::Chain => values
                    .iter()
                    .any(|p| p.matches_text(system.chains.get(i).map_or("", String::as_str))),
                Property::ResId => {
                    let id = i64::from(system.res_ids.get(i).copied().unwrap_or(0));
                    values.iter().any(|p| p.matches_number(id))
                }
                Property::Index => {
                    let index = i64::try_from(i).unwrap_or(i64::MAX).saturating_add(1);
                    values.iter().any(|p| p.matches_number(index))
                }
                Property::Molecule => {
                    let molecule =
                        i64::from(system.molecules.get(i).copied().unwrap_or(0)).saturating_add(1);
                    values.iter().any(|p| p.matches_number(molecule))
                }
            };
        }
        mask
    }

    fn compare(
        &mut self,
        property: Number,
        op: CompareOp,
        value: f64,
        span: Span,
    ) -> SelectResult<Vec<bool>> {
        let system = self.system;
        let n = system.len();
        let needs_positions = matches!(property, Number::X | Number::Y | Number::Z);
        if needs_positions && system.positions.len() < n {
            return Err(SelectError::new(
                "a position can only be compared when the selection has coordinates",
                span,
            ));
        }
        if property == Number::B && system.b_factors.is_empty() {
            self.warn("this system carries no temperature factor, so `b` is 0 for every atom");
        }
        let mut mask = vec![false; n];
        for (i, on) in mask.iter_mut().enumerate() {
            let held = match property {
                Number::B => f64::from(system.b_factors.get(i).copied().unwrap_or(0.0)),
                Number::Charge => f64::from(system.charges.get(i).copied().unwrap_or(0.0)),
                Number::Mass => f64::from(system.masses.get(i).copied().unwrap_or(0.0)),
                Number::Index => (i as f64) + 1.0,
                Number::ResId => f64::from(system.res_ids.get(i).copied().unwrap_or(0)),
                Number::X | Number::Y | Number::Z => {
                    let d = match property {
                        Number::X => 0,
                        Number::Y => 1,
                        _ => 2,
                    };
                    f64::from(system.positions.get(i).map_or(0.0, |p| p[d]))
                }
            };
            *on = match op {
                CompareOp::Less => held < value,
                CompareOp::LessEqual => held <= value,
                CompareOp::Greater => held > value,
                CompareOp::GreaterEqual => held >= value,
                // A float is compared with the tolerance a typed number deserves.
                CompareOp::Equal => (held - value).abs() <= 1e-6 * value.abs().max(1.0),
                CompareOp::NotEqual => (held - value).abs() > 1e-6 * value.abs().max(1.0),
            };
        }
        Ok(mask)
    }

    fn by(&mut self, by: By, mask: &[bool], span: Span) -> Vec<bool> {
        let system = self.system;
        let keys: &[i32] = match by {
            By::Residue => &system.res_index,
            By::Molecule => &system.molecules,
            By::Chain => {
                if system.chains.is_empty() {
                    self.warn(
                        "this system carries no chain identifier, so `bychain` takes whole \
                         molecules instead",
                    );
                    let _ = span;
                    &system.molecules
                } else {
                    return self.by_chain(mask);
                }
            }
        };
        let mut chosen: Vec<i32> = mask
            .iter()
            .enumerate()
            .filter(|(_, on)| **on)
            .filter_map(|(i, _)| keys.get(i).copied())
            .collect();
        chosen.sort_unstable();
        chosen.dedup();
        keys.iter().map(|k| chosen.binary_search(k).is_ok()).collect()
    }

    fn by_chain(&self, mask: &[bool]) -> Vec<bool> {
        let chains = &self.system.chains;
        let mut chosen: Vec<&str> = mask
            .iter()
            .enumerate()
            .filter(|(_, on)| **on)
            .filter_map(|(i, _)| chains.get(i).map(String::as_str))
            .collect();
        chosen.sort_unstable();
        chosen.dedup();
        chains.iter().map(|c| chosen.binary_search(&c.as_str()).is_ok()).collect()
    }

    fn proximity(
        &mut self,
        op: Proximity,
        lhs: &[bool],
        distance: f64,
        rhs: &[bool],
        span: Span,
    ) -> SelectResult<Vec<bool>> {
        let grid = self.grid(rhs, distance, span)?;
        let near = grid.near(self.system, distance as f32);
        Ok(lhs
            .iter()
            .enumerate()
            .map(|(i, on)| match op {
                Proximity::Within => *on && near[i],
                Proximity::NearTo => *on && near[i] && !rhs[i],
                Proximity::Beyond => *on && !near[i],
            })
            .collect())
    }

    fn spread(
        &mut self,
        op: Spread,
        arg: &[bool],
        distance: f64,
        span: Span,
    ) -> SelectResult<Vec<bool>> {
        if op == Spread::Gap {
            return self.gap(arg, distance, span);
        }
        let grid = self.grid(arg, distance, span)?;
        let near = grid.near(self.system, distance as f32);
        Ok(arg
            .iter()
            .enumerate()
            .map(|(i, on)| match op {
                Spread::Around => near[i] && !*on,
                Spread::Expand => near[i] || *on,
                Spread::Gap => false,
            })
            .collect())
    }

    /// `x gap d`: atoms whose van der Waals surface clears the surface of every atom of
    /// `x` by at least `d`. The atoms of `x` are not in the answer.
    fn gap(&mut self, arg: &[bool], distance: f64, span: Span) -> SelectResult<Vec<bool>> {
        let system = self.system;
        let largest =
            system.elements.iter().map(|e| vdw_radius(e)).fold(0.0f32, f32::max).max(0.17);
        let reach = distance + 2.0 * f64::from(largest);
        let grid = self.grid(arg, reach, span)?;
        let mut out = vec![false; system.len()];
        for (i, on) in out.iter_mut().enumerate() {
            if arg.get(i).copied().unwrap_or(false) {
                continue;
            }
            let Some(&position) = system.positions.get(i) else { continue };
            let radius = vdw_radius(system.element(i));
            let clears = grid.clearance(system, position, radius, reach as f32);
            *on = clears >= distance as f32;
        }
        Ok(out)
    }

    /// A grid over the atoms of `mask`, for a search out to `cutoff` nanometres.
    fn grid(&mut self, mask: &[bool], cutoff: f64, span: Span) -> SelectResult<Grid> {
        let system = self.system;
        if system.positions.len() < system.len() {
            return Err(SelectError::new(
                "a distance can only be measured when the selection has coordinates: open a run \
                 that has written frames, or give a structure",
                span,
            ));
        }
        let mut periodic = None;
        if let Some(cell) = system.cell {
            let orthorhombic = cell[0][1].abs()
                + cell[0][2].abs()
                + cell[1][0].abs()
                + cell[1][2].abs()
                + cell[2][0].abs()
                + cell[2][1].abs()
                < 1e-6;
            if orthorhombic && cell[0][0] > 0.0 && cell[1][1] > 0.0 && cell[2][2] > 0.0 {
                periodic = Some([cell[0][0], cell[1][1], cell[2][2]]);
            } else {
                self.warn(
                    "the box of this system is not rectangular, so distances are measured \
                     without periodic images",
                );
            }
        }
        Ok(Grid::build(system, mask, cutoff as f32, periodic))
    }
}

/// Whether an element can make an organic molecule.
fn has_carbon(element: &str) -> bool {
    element.eq_ignore_ascii_case("C")
        || element.eq_ignore_ascii_case("H")
        || element.eq_ignore_ascii_case("N")
        || element.eq_ignore_ascii_case("O")
        || element.eq_ignore_ascii_case("S")
        || element.eq_ignore_ascii_case("P")
        || element.eq_ignore_ascii_case("F")
        || element.eq_ignore_ascii_case("Cl")
        || element.eq_ignore_ascii_case("Br")
        || element.eq_ignore_ascii_case("I")
        || element.eq_ignore_ascii_case("Si")
}

/// The word that names a class, for a warning.
fn class_word(class: Class) -> &'static str {
    match class {
        Class::Protein => "protein",
        Class::Nucleic => "nucleic",
        Class::Polymer => "polymer",
        Class::Solvent => "solvent",
        Class::Water => "water",
        Class::Ions => "ions",
        Class::Hydro => "hydro",
        Class::Heavy => "heavy",
        Class::Backbone => "backbone",
        Class::Sidechain => "sidechain",
        Class::Organic => "organic",
        Class::Metals => "metals",
        Class::Virtual => "virtual",
    }
}

/// A grid of cells over the atoms a distance is measured to, so the search is over the
/// neighbouring cells and not over the whole system.
struct Grid {
    /// Number of cells along each axis.
    n: [usize; 3],
    /// Length of a cell along each axis (nm).
    size: [f32; 3],
    /// Corner of the grid (nm).
    origin: [f32; 3],
    /// Box lengths when the search wraps around the box.
    periodic: Option<[f32; 3]>,
    /// The atoms in each cell.
    buckets: Vec<Vec<u32>>,
}

impl Grid {
    fn build(system: &System, mask: &[bool], cutoff: f32, periodic: Option<[f32; 3]>) -> Self {
        let cutoff = cutoff.max(1e-4);
        let chosen: Vec<u32> = mask
            .iter()
            .enumerate()
            .filter(|(_, on)| **on)
            .filter_map(|(i, _)| u32::try_from(i).ok())
            .collect();
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for &i in &chosen {
            let Some(p) = system.positions.get(i as usize) else { continue };
            for d in 0..3 {
                lo[d] = lo[d].min(p[d]);
                hi[d] = hi[d].max(p[d]);
            }
        }
        let (origin, extent) = match periodic {
            Some(lengths) => ([0.0, 0.0, 0.0], lengths),
            None if chosen.is_empty() => ([0.0; 3], [cutoff; 3]),
            None => (lo, [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]),
        };
        let mut n = [1usize; 3];
        let mut size = [cutoff; 3];
        for d in 0..3 {
            let count = (extent[d] / cutoff).floor().max(1.0);
            // A grid wider than the system is a waste of memory and gains nothing.
            n[d] = (count as usize).clamp(1, 512);
            size[d] = (extent[d] / n[d] as f32).max(cutoff.min(extent[d].max(cutoff)));
            if size[d] <= 0.0 {
                size[d] = cutoff;
            }
        }
        let mut grid =
            Self { n, size, origin, periodic, buckets: vec![Vec::new(); n[0] * n[1] * n[2]] };
        for &i in &chosen {
            let Some(p) = system.positions.get(i as usize) else { continue };
            let cell = grid.cell_of(*p);
            let at = grid.index(cell);
            if let Some(bucket) = grid.buckets.get_mut(at) {
                bucket.push(i);
            }
        }
        grid
    }

    fn cell_of(&self, p: [f32; 3]) -> [usize; 3] {
        let mut out = [0usize; 3];
        for d in 0..3 {
            let mut x = p[d] - self.origin[d];
            if let Some(lengths) = self.periodic {
                let length = lengths[d];
                if length > 0.0 {
                    x -= (x / length).floor() * length;
                }
            }
            let i = (x / self.size[d]).floor();
            let i = if i.is_finite() { i as isize } else { 0 };
            out[d] = i.clamp(0, self.n[d] as isize - 1) as usize;
        }
        out
    }

    fn index(&self, cell: [usize; 3]) -> usize {
        (cell[0] * self.n[1] + cell[1]) * self.n[2] + cell[2]
    }

    /// The cells to look in along axis `d` around cell `c`.
    fn around(&self, d: usize, c: usize) -> Vec<usize> {
        let n = self.n[d];
        if n <= 3 {
            return (0..n).collect();
        }
        let mut out = Vec::with_capacity(3);
        for delta in -1isize..=1 {
            let mut i = c as isize + delta;
            if self.periodic.is_some() {
                i = i.rem_euclid(n as isize);
            } else if i < 0 || i >= n as isize {
                continue;
            }
            let i = i as usize;
            if !out.contains(&i) {
                out.push(i);
            }
        }
        out
    }

    /// The square of the distance between two positions, over the shortest image.
    fn distance2(&self, a: [f32; 3], b: [f32; 3]) -> f32 {
        let mut sum = 0.0f32;
        for d in 0..3 {
            let mut dx = a[d] - b[d];
            if let Some(lengths) = self.periodic {
                let length = lengths[d];
                if length > 0.0 {
                    dx -= (dx / length).round() * length;
                }
            }
            sum += dx * dx;
        }
        sum
    }

    /// Whether each atom of the system is within `cutoff` of an atom of the grid.
    fn near(&self, system: &System, cutoff: f32) -> Vec<bool> {
        let cutoff2 = cutoff * cutoff;
        let mut out = vec![false; system.len()];
        for (i, on) in out.iter_mut().enumerate() {
            let Some(&p) = system.positions.get(i) else { continue };
            *on = self.any_within(system, p, cutoff2);
        }
        out
    }

    fn any_within(&self, system: &System, p: [f32; 3], cutoff2: f32) -> bool {
        let cell = self.cell_of(p);
        for &x in &self.around(0, cell[0]) {
            for &y in &self.around(1, cell[1]) {
                for &z in &self.around(2, cell[2]) {
                    let Some(bucket) = self.buckets.get(self.index([x, y, z])) else { continue };
                    for &j in bucket {
                        let Some(&q) = system.positions.get(j as usize) else { continue };
                        if self.distance2(p, q) <= cutoff2 {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// The smallest gap between the surface of an atom at `p` with radius `radius` and
    /// the surfaces of the atoms of the grid; `reach` when there is none within reach.
    fn clearance(&self, system: &System, p: [f32; 3], radius: f32, reach: f32) -> f32 {
        let mut best = reach;
        let cell = self.cell_of(p);
        for &x in &self.around(0, cell[0]) {
            for &y in &self.around(1, cell[1]) {
                for &z in &self.around(2, cell[2]) {
                    let Some(bucket) = self.buckets.get(self.index([x, y, z])) else { continue };
                    for &j in bucket {
                        let j = j as usize;
                        let Some(&q) = system.positions.get(j) else { continue };
                        let gap =
                            self.distance2(p, q).sqrt() - radius - vdw_radius(system.element(j));
                        best = best.min(gap);
                    }
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse;

    /// Two alanines, a ligand, two waters and a sodium, in a 3 nm box.
    fn demo() -> System {
        let mut system = System::empty();
        for (name, res, id, element) in [
            ("N", "ALA", 1, "N"),
            ("CA", "ALA", 1, "C"),
            ("CB", "ALA", 1, "C"),
            ("C", "ALA", 1, "C"),
            ("O", "ALA", 1, "O"),
            ("N", "GLY", 2, "N"),
            ("CA", "GLY", 2, "C"),
            ("C", "GLY", 2, "C"),
            ("O", "GLY", 2, "O"),
            ("C1", "LIG", 3, "C"),
            ("O1", "LIG", 3, "O"),
            ("OW", "SOL", 4, "O"),
            ("HW1", "SOL", 4, "H"),
            ("OW", "SOL", 5, "O"),
            ("HW1", "SOL", 5, "H"),
            ("NA", "NA", 6, "Na"),
        ] {
            system.push_atom(name, res, id, element);
        }
        let positions: Vec<[f32; 3]> =
            (0..system.len()).map(|i| [i as f32 * 0.1, 0.0, 0.0]).collect();
        let cell = Some([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]);
        system.with_positions(positions, cell)
    }

    fn chosen(text: &str) -> Vec<usize> {
        let system = demo();
        let expr = match parse(text) {
            Ok(expr) => expr,
            Err(e) => panic!("{}", e.report(text)),
        };
        match evaluate(&expr, &system) {
            Ok(selection) => selection.indices(),
            Err(e) => panic!("{}", e.report(text)),
        }
    }

    #[test]
    fn all_and_none_are_everything_and_nothing() {
        assert_eq!(chosen("all").len(), 16);
        assert_eq!(chosen("none").len(), 0);
    }

    #[test]
    fn a_class_knows_the_residues_of_this_system() {
        assert_eq!(chosen("protein").len(), 9);
        assert_eq!(chosen("water").len(), 4);
        assert_eq!(chosen("ions"), [15]);
        assert_eq!(chosen("organic"), [9, 10]);
        assert_eq!(chosen("hydro"), [12, 14]);
    }

    #[test]
    fn backbone_and_sidechain_divide_the_polymer() {
        let backbone = chosen("backbone");
        let sidechain = chosen("sidechain");
        assert_eq!(backbone.len() + sidechain.len(), chosen("polymer").len());
        assert_eq!(sidechain, [2]);
    }

    #[test]
    fn a_selection_and_its_complement_cover_the_system() {
        for text in ["protein", "name CA", "resi 1-3", "water or ions", "elem C"] {
            let yes = chosen(text).len();
            let no = chosen(&format!("not ({text})")).len();
            assert_eq!(yes + no, 16, "{text}");
        }
    }

    #[test]
    fn a_name_list_chooses_each_of_its_names() {
        assert_eq!(chosen("name CA+CB"), [1, 2, 6]);
    }

    #[test]
    fn a_residue_range_chooses_its_residues() {
        assert_eq!(chosen("resi 1-2").len(), 9);
    }

    #[test]
    fn byres_takes_the_rest_of_each_residue() {
        assert_eq!(chosen("byres name CB"), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn within_measures_to_the_second_selection() {
        // Atoms sit 0.1 nm apart along x; the ligand is at 0.9 and 1.0 nm.
        assert_eq!(chosen("protein within 0.15 of resn LIG"), [8]);
        assert_eq!(chosen("resn LIG around 0.15"), [8, 11]);
        assert_eq!(chosen("protein beyond 0.15 of resn LIG").len(), 8);
    }

    #[test]
    fn near_to_drops_the_atoms_of_the_second_selection() {
        assert_eq!(chosen("all within 0.05 of resn LIG"), [9, 10]);
        assert_eq!(chosen("all near_to 0.05 of resn LIG"), []);
    }

    #[test]
    fn expand_keeps_the_selection_and_adds_its_shell() {
        assert_eq!(chosen("resn LIG expand 0.15"), [8, 9, 10, 11]);
    }

    #[test]
    fn a_distance_wraps_around_a_rectangular_box() {
        let mut system = System::empty();
        system.push_atom("C1", "LIG", 1, "C");
        system.push_atom("C2", "LIG", 2, "C");
        let system = system.with_positions(
            vec![[0.05, 0.0, 0.0], [2.95, 0.0, 0.0]],
            Some([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]),
        );
        let expr = parse("resi 1 within 0.2 of resi 2").expect("a valid selection");
        let selection = evaluate(&expr, &system).expect("coordinates are there");
        assert_eq!(selection.indices(), [0], "0.1 nm apart across the boundary");
    }

    #[test]
    fn a_distance_without_coordinates_is_refused_with_a_reason() {
        let mut system = System::empty();
        system.push_atom("CA", "ALA", 1, "C");
        let expr = parse("all within 0.5 of all").expect("a valid selection");
        let error = evaluate(&expr, &system).expect_err("there are no positions");
        assert!(error.message.contains("coordinates"), "{}", error.message);
    }

    #[test]
    fn a_chain_without_chains_warns_instead_of_answering_nothing_quietly() {
        let system = demo();
        let expr = parse("chain A").expect("a valid selection");
        let selection = evaluate(&expr, &system).expect("this is not an error");
        assert_eq!(selection.count(), 0);
        assert!(selection.warnings.iter().any(|w| w.contains("chain")), "{:?}", selection.warnings);
    }

    #[test]
    fn a_comparison_reads_the_numbers_of_the_system() {
        let mut system = demo();
        system.charges[0] = -0.5;
        system.charges[1] = 0.5;
        let expr = parse("q < -0.1").expect("a valid selection");
        assert_eq!(evaluate(&expr, &system).expect("ok").indices(), [0]);
        let expr = parse("x > 1.4").expect("a valid selection");
        assert_eq!(evaluate(&expr, &system).expect("ok").indices(), [15]);
    }

    #[test]
    fn gap_finds_the_atoms_whose_surfaces_clear_the_selection() {
        // Carbon radius is 0.17 nm, so neighbouring atoms 0.1 nm apart overlap.
        let far = chosen("all gap 0.5");
        assert!(far.iter().all(|i| *i < 4 || *i > 11), "{far:?}");
        assert!(!far.contains(&9));
    }

    #[test]
    fn a_selection_over_a_system_without_atoms_is_empty() {
        let system = System::empty();
        let expr = parse("protein and name CA").expect("a valid selection");
        assert_eq!(evaluate(&expr, &system).expect("ok").count(), 0);
    }
}
