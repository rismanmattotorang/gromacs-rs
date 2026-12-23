// SPDX-License-Identifier: LGPL-2.1-or-later
//! A Pratt parser over the tokens of a selection.
//!
//! Binding, from loosest to tightest: `or`, `and`, the distance operators (`within`,
//! `around` and their siblings), the prefix operators (`not`, `byres`), then the
//! selectors themselves. That is the order PyMOL documents, so a selection written
//! there reads the same here.
//!
//! One difference is deliberate and is stated wherever a distance is taken: **distances
//! are in nanometres**, the unit of GROMACS, not in the ångström PyMOL uses.

use crate::ast::{Expr, Number, Pattern, Property};
use crate::error::{SelectError, SelectResult, Span};
use crate::lex::{Token, TokenKind, lex};
use crate::vocabulary;

/// Reads `text` as a selection.
///
/// # Errors
/// If a word is not part of the language, a bracket is not closed, or an operator has
/// nothing to work on.
pub fn parse(text: &str) -> SelectResult<Expr> {
    let tokens = lex(text);
    let end = Span::new(text.len(), text.len());
    let mut parser = Parser { tokens: &tokens, at: 0, end };
    let expr = parser.expression(0)?;
    match parser.peek() {
        Some(token) => Err(SelectError::new(
            format!("`{}` is left over at the end of the selection", token.text),
            token.span,
        )),
        None => Ok(expr),
    }
}

struct Parser<'a> {
    tokens: &'a [Token],
    at: usize,
    end: Span,
}

/// How tightly each operator binds.
const OR: u8 = 1;
const AND: u8 = 2;
const DISTANCE: u8 = 3;
const PREFIX: u8 = 4;

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.at)
    }

    fn next(&mut self) -> Option<&'a Token> {
        let token = self.tokens.get(self.at);
        if token.is_some() {
            self.at += 1;
        }
        token
    }

    fn span_here(&self) -> Span {
        self.peek().map_or(self.end, |t| t.span)
    }

    /// The word at the cursor, lowercased, when there is one.
    fn word(&self) -> Option<String> {
        self.peek().filter(|t| t.kind == TokenKind::Word).map(|t| t.text.to_lowercase())
    }

    fn expression(&mut self, min: u8) -> SelectResult<Expr> {
        let mut left = self.prefix()?;
        while let Some(word) = self.word() {
            let start = self.span_here();
            match word.as_str() {
                "or" | "|" if min <= OR => {
                    self.at += 1;
                    let right = self.expression(OR + 1)?;
                    left = Expr::Or(Box::new(left), Box::new(right));
                }
                "and" | "&" if min <= AND => {
                    self.at += 1;
                    let right = self.expression(AND + 1)?;
                    left = Expr::And(Box::new(left), Box::new(right));
                }
                _ if min <= DISTANCE && vocabulary::proximity_of(&word).is_some() => {
                    let Some(op) = vocabulary::proximity_of(&word) else { break };
                    self.at += 1;
                    let distance = self.distance(&word)?;
                    self.keyword("of", &word)?;
                    let right = self.expression(DISTANCE + 1)?;
                    let span = Span::new(start.start, self.previous_end());
                    left = Expr::Proximity {
                        op,
                        lhs: Box::new(left),
                        distance,
                        rhs: Box::new(right),
                        span,
                    };
                }
                _ if min <= DISTANCE && vocabulary::spread_of(&word).is_some() => {
                    let Some(op) = vocabulary::spread_of(&word) else { break };
                    self.at += 1;
                    let distance = self.distance(&word)?;
                    let span = Span::new(start.start, self.previous_end());
                    left = Expr::Spread { op, arg: Box::new(left), distance, span };
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn previous_end(&self) -> usize {
        self.at.checked_sub(1).and_then(|i| self.tokens.get(i)).map_or(self.end.end, |t| t.span.end)
    }

    /// The number of nanometres a distance operator takes.
    fn distance(&mut self, operator: &str) -> SelectResult<f64> {
        let span = self.span_here();
        let Some(token) = self.peek().filter(|t| t.kind == TokenKind::Word) else {
            return Err(SelectError::new(
                format!("`{operator}` needs a distance in nanometres after it"),
                span,
            ));
        };
        let Ok(value) = token.text.parse::<f64>() else {
            return Err(SelectError::new(
                format!("`{}` is not a distance in nanometres", token.text),
                token.span,
            ));
        };
        if !(value.is_finite() && value >= 0.0) {
            return Err(SelectError::new("a distance cannot be negative", token.span));
        }
        self.at += 1;
        Ok(value)
    }

    fn keyword(&mut self, want: &str, operator: &str) -> SelectResult<()> {
        if self.word().as_deref() == Some(want) {
            self.at += 1;
            return Ok(());
        }
        Err(SelectError::new(
            format!("`{operator}` is written `{operator} <distance> {want} <selection>`"),
            self.span_here(),
        ))
    }

    fn prefix(&mut self) -> SelectResult<Expr> {
        let span = self.span_here();
        let Some(token) = self.peek() else {
            return Err(SelectError::new("the selection is empty", span));
        };
        match token.kind {
            TokenKind::Open => {
                self.at += 1;
                let inner = self.expression(0)?;
                match self.peek() {
                    Some(t) if t.kind == TokenKind::Close => {
                        self.at += 1;
                        Ok(inner)
                    }
                    _ => Err(SelectError::new("this bracket is never closed", span)),
                }
            }
            TokenKind::Close => Err(SelectError::new("this bracket closes nothing", span)),
            TokenKind::Compare => Err(SelectError::new(
                format!("`{}` needs a property before it, as `b < 30`", token.text),
                span,
            )),
            TokenKind::Word => {
                let word = token.text.to_lowercase();
                if word == "not" || word == "!" {
                    self.at += 1;
                    let inner = self.expression(PREFIX)?;
                    return Ok(Expr::Not(Box::new(inner)));
                }
                if let Some(by) = vocabulary::by_of(&word) {
                    self.at += 1;
                    let inner = self.expression(PREFIX)?;
                    let whole = Span::new(span.start, self.previous_end());
                    return Ok(Expr::By(by, Box::new(inner), whole));
                }
                self.primary()
            }
        }
    }

    fn primary(&mut self) -> SelectResult<Expr> {
        let Some(token) = self.next() else {
            return Err(SelectError::new("the selection ends too early", self.end));
        };
        let word = token.text.to_lowercase();
        let span = token.span;
        if word == "all" || word == "*" {
            return Ok(Expr::All);
        }
        if word == "none" {
            return Ok(Expr::None);
        }
        if let Some(class) = vocabulary::class_of(&word) {
            return Ok(Expr::Class(class, span));
        }
        // A number keyword followed by a comparison is a comparison; `index 1-5` is not.
        if let Some(number) = vocabulary::number_of(&word)
            && self.peek().is_some_and(|t| t.kind == TokenKind::Compare)
        {
            return self.comparison(number, span);
        }
        if let Some(property) = vocabulary::property_of(&word) {
            return self.property(property, span);
        }
        if word.contains('/') {
            return macro_of(&token.text, span);
        }
        Err(SelectError::new(
            format!("`{}` is not part of the selection language", token.text),
            span,
        ))
    }

    fn comparison(&mut self, property: Number, start: Span) -> SelectResult<Expr> {
        let Some(token) = self.next() else {
            return Err(SelectError::new("the comparison ends too early", start));
        };
        let Some(op) = vocabulary::compare_of(&token.text) else {
            return Err(SelectError::new(
                format!("`{}` is not a comparison", token.text),
                token.span,
            ));
        };
        let Some(value_token) = self.peek().filter(|t| t.kind == TokenKind::Word) else {
            return Err(SelectError::new("a comparison needs a number", self.span_here()));
        };
        let Ok(value) = value_token.text.parse::<f64>() else {
            return Err(SelectError::new(
                format!("`{}` is not a number", value_token.text),
                value_token.span,
            ));
        };
        self.at += 1;
        let span = Span::new(start.start, self.previous_end());
        Ok(Expr::Compare { property, op, value, span })
    }

    fn property(&mut self, property: Property, start: Span) -> SelectResult<Expr> {
        let mut values = Vec::new();
        while let Some(token) = self.peek() {
            if token.kind != TokenKind::Word {
                break;
            }
            let word = token.text.to_lowercase();
            // An operator ends the list; a bare name, even one that reads like a
            // keyword (`name N`), does not.
            let is_operator = vocabulary::is_join(&word)
                || word == "not"
                || vocabulary::by_of(&word).is_some()
                || vocabulary::proximity_of(&word).is_some()
                || vocabulary::spread_of(&word).is_some()
                || (word == "of" && !values.is_empty());
            if is_operator && !values.is_empty() {
                break;
            }
            if is_operator && values.is_empty() {
                break;
            }
            values.extend(patterns(&token.text));
            self.at += 1;
        }
        if values.is_empty() {
            return Err(SelectError::new(
                "this selector needs a value after it, as `name CA+CB`",
                start,
            ));
        }
        let span = Span::new(start.start, self.previous_end());
        Ok(Expr::Property { property, values, span })
    }
}

/// The values a word of a property selector holds: `CA+CB`, `10-20,30`.
fn patterns(text: &str) -> Vec<Pattern> {
    text.split(['+', ',']).filter(|piece| !piece.is_empty()).map(pattern).collect()
}

/// One value of a property selector.
fn pattern(text: &str) -> Pattern {
    if text == "*" {
        return Pattern::Any;
    }
    if let Ok(n) = text.parse::<i64>() {
        return Pattern::Number(n);
    }
    // `10-20` is a range; `NA-` and `-3` are names and numbers.
    if let Some(at) = text[1..].find('-').map(|i| i + 1)
        && let (Ok(lo), Ok(hi)) = (text[..at].parse::<i64>(), text[at + 1..].parse::<i64>())
    {
        return Pattern::Range(lo.min(hi), lo.max(hi));
    }
    Pattern::Text(text.to_string())
}

/// A macro: `A/10-20/CA`, PyMOL's shorthand. Its fields are the last of
/// `object/segment/chain/residue/name`, so three fields are chain, residue and name. An
/// empty field matches anything.
fn macro_of(text: &str, span: Span) -> SelectResult<Expr> {
    let fields: Vec<&str> = text.trim_start_matches('/').split('/').collect();
    if fields.len() > 5 {
        return Err(SelectError::new(
            "a macro has at most five fields: object/segment/chain/residue/name",
            span,
        ));
    }
    let order =
        [Property::Molecule, Property::Chain, Property::Chain, Property::ResId, Property::Name];
    let first = order.len() - fields.len();
    let mut parts: Vec<Expr> = Vec::new();
    for (i, field) in fields.iter().enumerate() {
        if field.is_empty() {
            continue;
        }
        let Some(property) = order.get(first + i).copied() else { continue };
        parts.push(Expr::Property { property, values: patterns(field), span });
    }
    Ok(parts.into_iter().reduce(|a, b| Expr::And(Box::new(a), Box::new(b))).unwrap_or(Expr::All))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{By, Class, CompareOp, Proximity, Spread};

    fn ok(text: &str) -> Expr {
        match parse(text) {
            Ok(expr) => expr,
            Err(e) => panic!("{}", e.report(text)),
        }
    }

    #[test]
    fn a_class_stands_on_its_own() {
        assert_eq!(ok("polymer"), Expr::Class(Class::Polymer, Span::new(0, 7)));
        assert_eq!(ok("all"), Expr::All);
    }

    #[test]
    fn a_property_takes_a_list_of_values() {
        let Expr::Property { property, values, .. } = ok("name CA+CB,CG") else {
            panic!("not a property");
        };
        assert_eq!(property, Property::Name);
        assert_eq!(
            values,
            [Pattern::Text("CA".into()), Pattern::Text("CB".into()), Pattern::Text("CG".into())]
        );
    }

    #[test]
    fn a_residue_range_is_a_range() {
        let Expr::Property { values, .. } = ok("resi 10-20") else { panic!("not a property") };
        assert_eq!(values, [Pattern::Range(10, 20)]);
    }

    #[test]
    fn and_binds_more_tightly_than_or() {
        let Expr::Or(left, right) = ok("water or protein and name CA") else {
            panic!("not an or");
        };
        assert_eq!(*left, Expr::Class(Class::Water, Span::new(0, 5)));
        assert!(matches!(*right, Expr::And(..)));
    }

    #[test]
    fn brackets_change_the_order() {
        assert!(matches!(ok("(water or protein) and name CA"), Expr::And(..)));
    }

    #[test]
    fn not_binds_more_tightly_than_and() {
        let Expr::And(left, _) = ok("not water and name OW") else { panic!("not an and") };
        assert!(matches!(*left, Expr::Not(_)));
    }

    #[test]
    fn a_distance_operator_takes_its_second_selection() {
        let Expr::Proximity { op, distance, .. } = ok("protein within 0.4 of resn LIG") else {
            panic!("not a proximity");
        };
        assert_eq!(op, Proximity::Within);
        assert!((distance - 0.4).abs() < 1e-12);
    }

    #[test]
    fn a_spread_operator_takes_only_a_distance() {
        let Expr::Spread { op, distance, .. } = ok("resn LIG around 0.5") else {
            panic!("not a spread");
        };
        assert_eq!(op, Spread::Around);
        assert!((distance - 0.5).abs() < 1e-12);
    }

    #[test]
    fn byres_takes_the_selection_after_it() {
        let Expr::By(by, inner, _) = ok("byres name CA") else { panic!("not a by") };
        assert_eq!(by, By::Residue);
        assert!(matches!(*inner, Expr::Property { .. }));
    }

    #[test]
    fn a_comparison_reads_as_a_comparison() {
        let Expr::Compare { property, op, value, .. } = ok("b < 30") else {
            panic!("not a comparison");
        };
        assert_eq!((property, op), (Number::B, CompareOp::Less));
        assert!((value - 30.0).abs() < 1e-12);
    }

    #[test]
    fn index_is_a_list_without_a_comparison_and_a_number_with_one() {
        assert!(matches!(ok("index 1-5"), Expr::Property { .. }));
        assert!(matches!(ok("index > 5"), Expr::Compare { .. }));
    }

    #[test]
    fn a_name_that_reads_like_a_keyword_is_still_a_name() {
        let Expr::Property { values, .. } = ok("name N") else { panic!("not a property") };
        assert_eq!(values, [Pattern::Text("N".into())]);
    }

    #[test]
    fn a_macro_is_chain_residue_and_name() {
        let parsed = ok("A/10-20/CA");
        let Expr::And(first, last) = parsed else { panic!("not an and") };
        let Expr::And(chain, residue) = *first else { panic!("not an and") };
        assert!(matches!(*chain, Expr::Property { property: Property::Chain, .. }));
        assert!(matches!(*residue, Expr::Property { property: Property::ResId, .. }));
        assert!(matches!(*last, Expr::Property { property: Property::Name, .. }));
    }

    #[test]
    fn an_unknown_word_says_where_it_is() {
        let error = parse("name CA and wibble").expect_err("wibble is not a word");
        assert_eq!(error.span.of("name CA and wibble"), "wibble");
    }

    #[test]
    fn an_unclosed_bracket_is_refused() {
        assert!(parse("(name CA").is_err());
        assert!(parse("name CA)").is_err());
    }

    #[test]
    fn a_distance_without_a_number_is_refused() {
        let error = parse("protein within of water").expect_err("no distance");
        assert!(error.message.contains("nanometres"), "{}", error.message);
    }
}
