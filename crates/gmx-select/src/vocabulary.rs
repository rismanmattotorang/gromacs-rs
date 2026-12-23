// SPDX-License-Identifier: LGPL-2.1-or-later
//! Every word the selection language knows.
//!
//! The parser looks words up here, and so does the command bar of the front end, so a
//! word that completes is a word that parses. Each entry carries one line of help, which
//! is what the bar shows beside the word.

use crate::ast::{By, Class, CompareOp, Number, Property, Proximity, Spread};

/// What kind of word an entry is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A class of atom, used on its own: `polymer`.
    Class,
    /// A property that takes values: `name CA+CB`.
    Property,
    /// A number that is compared: `b < 30`.
    Number,
    /// `and`, `or`, `not`.
    Operator,
    /// `byres` and its siblings.
    By,
    /// `within`, `around` and their siblings.
    Distance,
    /// `all` and `none`.
    Everything,
}

/// One word of the language.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    /// The word itself.
    pub word: &'static str,
    /// What kind of word it is.
    pub kind: Kind,
    /// One line on what it selects.
    pub help: &'static str,
}

/// Every word, in the order the documentation lists them.
pub const ENTRIES: &[Entry] = &[
    Entry { word: "all", kind: Kind::Everything, help: "every atom of the system" },
    Entry { word: "none", kind: Kind::Everything, help: "no atom" },
    Entry { word: "protein", kind: Kind::Class, help: "atoms of amino-acid residues" },
    Entry { word: "nucleic", kind: Kind::Class, help: "atoms of nucleotides" },
    Entry { word: "polymer", kind: Kind::Class, help: "protein or nucleic" },
    Entry { word: "solvent", kind: Kind::Class, help: "water and the other solvents" },
    Entry { word: "water", kind: Kind::Class, help: "water only" },
    Entry { word: "ions", kind: Kind::Class, help: "free ions, such as NA and CL" },
    Entry { word: "hydro", kind: Kind::Class, help: "hydrogen atoms" },
    Entry { word: "heavy", kind: Kind::Class, help: "everything but hydrogen" },
    Entry { word: "backbone", kind: Kind::Class, help: "the backbone of the polymer" },
    Entry { word: "sidechain", kind: Kind::Class, help: "the side chains of the polymer" },
    Entry {
        word: "organic",
        kind: Kind::Class,
        help: "small molecules that are not solvent, ion or polymer",
    },
    Entry { word: "metals", kind: Kind::Class, help: "metal atoms" },
    Entry {
        word: "virtual",
        kind: Kind::Class,
        help: "particles that are not atoms: virtual sites and shells",
    },
    Entry { word: "name", kind: Kind::Property, help: "atom name, as `name CA+CB`" },
    Entry { word: "resn", kind: Kind::Property, help: "residue name, as `resn ALA+GLY`" },
    Entry { word: "resi", kind: Kind::Property, help: "residue number, as `resi 10-20`" },
    Entry { word: "chain", kind: Kind::Property, help: "chain identifier, as `chain A`" },
    Entry { word: "elem", kind: Kind::Property, help: "element symbol, as `elem C+N`" },
    Entry { word: "type", kind: Kind::Property, help: "atom type of the force field" },
    Entry { word: "index", kind: Kind::Property, help: "atom number in the system, from 1" },
    Entry { word: "molecule", kind: Kind::Property, help: "molecule number in the system, from 1" },
    Entry { word: "b", kind: Kind::Number, help: "temperature factor, as `b < 30`" },
    Entry { word: "q", kind: Kind::Number, help: "partial charge, as `q > 0.5`" },
    Entry { word: "charge", kind: Kind::Number, help: "partial charge, as `charge < -0.5`" },
    Entry { word: "mass", kind: Kind::Number, help: "mass in u, as `mass > 12`" },
    Entry { word: "x", kind: Kind::Number, help: "position along x in nm, as `x > 2.5`" },
    Entry { word: "y", kind: Kind::Number, help: "position along y in nm" },
    Entry { word: "z", kind: Kind::Number, help: "position along z in nm" },
    Entry { word: "and", kind: Kind::Operator, help: "atoms in both selections" },
    Entry { word: "or", kind: Kind::Operator, help: "atoms in either selection" },
    Entry { word: "not", kind: Kind::Operator, help: "atoms that are not in the selection" },
    Entry { word: "byres", kind: Kind::By, help: "whole residues the selection touches" },
    Entry { word: "bychain", kind: Kind::By, help: "whole chains the selection touches" },
    Entry { word: "bymol", kind: Kind::By, help: "whole molecules the selection touches" },
    Entry { word: "byobject", kind: Kind::By, help: "whole molecules the selection touches" },
    Entry {
        word: "within",
        kind: Kind::Distance,
        help: "`x within 0.4 of y`: atoms of x near y, in nm",
    },
    Entry {
        word: "near_to",
        kind: Kind::Distance,
        help: "as `within`, but atoms of y themselves are dropped",
    },
    Entry {
        word: "beyond",
        kind: Kind::Distance,
        help: "`x beyond 0.4 of y`: atoms of x far from all of y",
    },
    Entry { word: "around", kind: Kind::Distance, help: "`x around 0.4`: the shell around x" },
    Entry { word: "expand", kind: Kind::Distance, help: "`x expand 0.4`: x and its shell" },
    Entry {
        word: "gap",
        kind: Kind::Distance,
        help: "`x gap 0.1`: atoms whose van der Waals surface clears x by this much",
    },
];

/// The class a word names.
#[must_use]
pub fn class_of(word: &str) -> Option<Class> {
    Some(match word {
        "protein" => Class::Protein,
        "nucleic" => Class::Nucleic,
        "polymer" => Class::Polymer,
        "solvent" => Class::Solvent,
        "water" => Class::Water,
        "ions" | "ion" => Class::Ions,
        "hydro" | "hydrogen" => Class::Hydro,
        "heavy" => Class::Heavy,
        "backbone" => Class::Backbone,
        "sidechain" => Class::Sidechain,
        "organic" => Class::Organic,
        "metals" | "metal" => Class::Metals,
        "virtual" => Class::Virtual,
        _ => return None,
    })
}

/// The property a word names.
#[must_use]
pub fn property_of(word: &str) -> Option<Property> {
    Some(match word {
        "name" | "n" => Property::Name,
        "resn" | "resname" => Property::ResName,
        "resi" | "resid" | "residue" => Property::ResId,
        "chain" => Property::Chain,
        "elem" | "element" => Property::Element,
        "type" => Property::Type,
        "index" | "id" => Property::Index,
        "molecule" | "mol" => Property::Molecule,
        _ => return None,
    })
}

/// The number a word names.
#[must_use]
pub fn number_of(word: &str) -> Option<Number> {
    Some(match word {
        "b" | "bfactor" => Number::B,
        "q" | "charge" => Number::Charge,
        "mass" => Number::Mass,
        "index" | "id" => Number::Index,
        "resi" | "resid" => Number::ResId,
        "x" => Number::X,
        "y" => Number::Y,
        "z" => Number::Z,
        _ => return None,
    })
}

/// The way of taking whole residues a word names.
#[must_use]
pub fn by_of(word: &str) -> Option<By> {
    Some(match word {
        "byres" | "br." => By::Residue,
        "bychain" => By::Chain,
        "bymol" | "byobject" | "bm." => By::Molecule,
        _ => return None,
    })
}

/// The comparison of distances to a second selection a word names.
#[must_use]
pub fn proximity_of(word: &str) -> Option<Proximity> {
    Some(match word {
        "within" | "w." => Proximity::Within,
        "near_to" | "nto." => Proximity::NearTo,
        "beyond" | "be." => Proximity::Beyond,
        _ => return None,
    })
}

/// The comparison of distances to the selection itself a word names.
#[must_use]
pub fn spread_of(word: &str) -> Option<Spread> {
    Some(match word {
        "around" | "a." => Spread::Around,
        "expand" | "x." => Spread::Expand,
        "gap" => Spread::Gap,
        _ => return None,
    })
}

/// The comparison a piece of punctuation names.
#[must_use]
pub fn compare_of(text: &str) -> Option<CompareOp> {
    Some(match text {
        "<" => CompareOp::Less,
        "<=" => CompareOp::LessEqual,
        ">" => CompareOp::Greater,
        ">=" => CompareOp::GreaterEqual,
        "=" | "==" => CompareOp::Equal,
        "!=" => CompareOp::NotEqual,
        _ => return None,
    })
}

/// Whether `word` is one of the operators that joins two selections.
#[must_use]
pub fn is_join(word: &str) -> bool {
    matches!(word, "and" | "or" | "&" | "|")
}

/// The words of the vocabulary that begin with `prefix`, for completion.
#[must_use]
pub fn completions(prefix: &str) -> Vec<Entry> {
    let prefix = prefix.to_lowercase();
    ENTRIES.iter().filter(|e| e.word.starts_with(&prefix)).copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_is_a_word_the_parser_knows() {
        for entry in ENTRIES {
            let known = class_of(entry.word).is_some()
                || property_of(entry.word).is_some()
                || number_of(entry.word).is_some()
                || by_of(entry.word).is_some()
                || proximity_of(entry.word).is_some()
                || spread_of(entry.word).is_some()
                || is_join(entry.word)
                || matches!(entry.word, "not" | "all" | "none");
            assert!(known, "the parser does not know `{}`", entry.word);
        }
    }

    #[test]
    fn completion_is_by_prefix() {
        let words: Vec<&str> = completions("by").iter().map(|e| e.word).collect();
        assert_eq!(words, ["byres", "bychain", "bymol", "byobject"]);
    }
}
