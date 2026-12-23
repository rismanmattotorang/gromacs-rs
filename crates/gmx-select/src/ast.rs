// SPDX-License-Identifier: LGPL-2.1-or-later
//! The shape of a parsed selection.

use crate::error::Span;

/// A parsed selection.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Every atom (`all`).
    All,
    /// No atom (`none`).
    None,
    /// A class of atom: `polymer`, `solvent`, `backbone` and the rest.
    Class(Class, Span),
    /// A property that must match one of the given patterns: `name CA+CB`.
    Property {
        /// Which property.
        property: Property,
        /// The patterns it may match; one match is enough.
        values: Vec<Pattern>,
        /// Where the whole selector is.
        span: Span,
    },
    /// A number compared with a property: `b < 30`.
    Compare {
        /// Which number.
        property: Number,
        /// How it is compared.
        op: CompareOp,
        /// What it is compared with.
        value: f64,
        /// Where the whole comparison is.
        span: Span,
    },
    /// `not x`.
    Not(Box<Expr>),
    /// `x and y`.
    And(Box<Expr>, Box<Expr>),
    /// `x or y`.
    Or(Box<Expr>, Box<Expr>),
    /// `byres x` and its siblings: every atom of each residue, chain or molecule that
    /// `x` touches.
    By(By, Box<Expr>, Span),
    /// `x within 4 of y` and its siblings: the atoms of `x` placed by their distance to
    /// the atoms of `y`.
    Proximity {
        /// Which comparison of distances.
        op: Proximity,
        /// The atoms that are kept or dropped.
        lhs: Box<Expr>,
        /// The distance, in nanometres.
        distance: f64,
        /// The atoms the distance is measured to.
        rhs: Box<Expr>,
        /// Where the whole expression is.
        span: Span,
    },
    /// `x around 4` and its siblings: atoms placed by their distance to `x`.
    Spread {
        /// Which of them.
        op: Spread,
        /// The atoms the distance is measured to.
        arg: Box<Expr>,
        /// The distance, in nanometres.
        distance: f64,
        /// Where the whole expression is.
        span: Span,
    },
}

/// A class of atom, named by one word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// An amino-acid residue.
    Protein,
    /// A nucleotide.
    Nucleic,
    /// Protein or nucleic.
    Polymer,
    /// Water and the other solvents.
    Solvent,
    /// Water only.
    Water,
    /// A free ion.
    Ions,
    /// Hydrogen.
    Hydro,
    /// Everything but hydrogen.
    Heavy,
    /// The polymer backbone.
    Backbone,
    /// The polymer side chains.
    Sidechain,
    /// A small molecule that is not solvent, ion or polymer.
    Organic,
    /// A metal atom.
    Metals,
    /// A particle that is not an atom: a virtual site or a shell.
    Virtual,
}

/// A property that holds text or a whole number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Property {
    /// Atom name (`name`).
    Name,
    /// Residue name (`resn`).
    ResName,
    /// Residue number (`resi`).
    ResId,
    /// Chain identifier (`chain`).
    Chain,
    /// Element symbol (`elem`).
    Element,
    /// Atom type of the force field (`type`).
    Type,
    /// Index of the atom in the system, from 1 (`index`).
    Index,
    /// Index of the molecule in the system, from 1 (`molecule`).
    Molecule,
}

/// A property that holds a number a comparison can be made with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Number {
    /// Temperature factor, when the structure brought one (`b`).
    B,
    /// Partial charge (`q`, `charge`).
    Charge,
    /// Mass (`mass`).
    Mass,
    /// Index of the atom, from 1 (`index`).
    Index,
    /// Residue number (`resi`).
    ResId,
    /// Position along x, in nanometres (`x`).
    X,
    /// Position along y, in nanometres (`y`).
    Y,
    /// Position along z, in nanometres (`z`).
    Z,
}

/// How a number is compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOp {
    /// `<`.
    Less,
    /// `<=`.
    LessEqual,
    /// `>`.
    Greater,
    /// `>=`.
    GreaterEqual,
    /// `=` or `==`.
    Equal,
    /// `!=`.
    NotEqual,
}

/// What a whole residue, chain or molecule is taken by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum By {
    /// Whole residues (`byres`).
    Residue,
    /// Whole chains (`bychain`).
    Chain,
    /// Whole molecules (`bymol`, `byobject`).
    Molecule,
}

/// A comparison of distances between two sets of atoms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Proximity {
    /// `x within d of y`: the atoms of `x` that are within `d` of an atom of `y`.
    Within,
    /// `x near_to d of y`: as `within`, but an atom that is in `y` is dropped.
    NearTo,
    /// `x beyond d of y`: the atoms of `x` that are further than `d` from every atom
    /// of `y`.
    Beyond,
}

/// A comparison of distances to one set of atoms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spread {
    /// `x around d`: the atoms within `d` of `x` that are not in `x`.
    Around,
    /// `x expand d`: `x` and the atoms within `d` of it.
    Expand,
    /// `x gap d`: the atoms whose van der Waals surface is at least `d` from the
    /// surface of every atom of `x`.
    Gap,
}

/// What one value of a property selector may match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pattern {
    /// Text, matched without regard to case; `*` and `?` stand for any text and any one
    /// character.
    Text(String),
    /// A whole number.
    Number(i64),
    /// A range of whole numbers, both ends included.
    Range(i64, i64),
    /// Anything (an empty field of a macro).
    Any,
}

impl Pattern {
    /// Whether `value` matches.
    #[must_use]
    pub fn matches_text(&self, value: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Text(pattern) => wildcard(pattern, value),
            Self::Number(n) => value.trim().parse::<i64>().is_ok_and(|v| v == *n),
            Self::Range(lo, hi) => value.trim().parse::<i64>().is_ok_and(|v| v >= *lo && v <= *hi),
        }
    }

    /// Whether the whole number `value` matches.
    #[must_use]
    pub fn matches_number(&self, value: i64) -> bool {
        match self {
            Self::Any => true,
            Self::Number(n) => value == *n,
            Self::Range(lo, hi) => value >= *lo && value <= *hi,
            Self::Text(pattern) => wildcard(pattern, &value.to_string()),
        }
    }
}

/// Whether `value` matches `pattern`, where `*` stands for any text and `?` for any one
/// character. Case is ignored, as PyMOL ignores it for names.
#[must_use]
pub fn wildcard(pattern: &str, value: &str) -> bool {
    let p: Vec<char> = pattern.chars().flat_map(char::to_lowercase).collect();
    let v: Vec<char> = value.trim().chars().flat_map(char::to_lowercase).collect();
    // The usual two-cursor walk with one point of return for the last `*`.
    let (mut pi, mut vi) = (0usize, 0usize);
    let (mut star, mut mark) = (None, 0usize);
    while vi < v.len() {
        match p.get(pi) {
            Some('*') => {
                star = Some(pi);
                mark = vi;
                pi += 1;
            }
            Some('?') => {
                pi += 1;
                vi += 1;
            }
            Some(c) if *c == v[vi] => {
                pi += 1;
                vi += 1;
            }
            _ => match star {
                Some(s) => {
                    pi = s + 1;
                    mark += 1;
                    vi = mark;
                }
                None => return false,
            },
        }
    }
    p[pi..].iter().all(|c| *c == '*')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_matches_without_regard_to_case() {
        assert!(Pattern::Text("ca".into()).matches_text("CA"));
        assert!(!Pattern::Text("CA".into()).matches_text("CB"));
    }

    #[test]
    fn a_star_stands_for_any_text() {
        assert!(wildcard("C*", "CA"));
        assert!(wildcard("*", ""));
        assert!(wildcard("H?1", "HD1"));
        assert!(!wildcard("H?1", "HD12"));
        assert!(wildcard("*1*", "HD12"));
        assert!(!wildcard("C*", "N"));
    }

    #[test]
    fn a_range_takes_both_of_its_ends() {
        let range = Pattern::Range(10, 20);
        assert!(range.matches_number(10));
        assert!(range.matches_number(20));
        assert!(!range.matches_number(21));
    }
}
