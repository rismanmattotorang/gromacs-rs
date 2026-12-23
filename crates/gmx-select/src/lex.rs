// SPDX-License-Identifier: LGPL-2.1-or-later
//! The words of a selection.
//!
//! A selection is written by hand, so the lexer is forgiving: a word may hold the
//! characters a residue or atom name holds (`C5'`, `HD1`, `NA+`), a list is written with
//! `+` or `,` between its parts (`name CA+CB`), a range with `-` (`resi 10-20`), and a
//! macro with `/` (`A/10-20/CA`). Every token keeps where it came from, so an error can
//! point at it.

use crate::error::Span;

/// One word, number or piece of punctuation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    /// What it is.
    pub kind: TokenKind,
    /// Its text, as written.
    pub text: String,
    /// Where it is in the selection.
    pub span: Span,
}

/// The kind of a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    /// A bare word: a keyword, a name, a number, a range or a macro.
    Word,
    /// `(`.
    Open,
    /// `)`.
    Close,
    /// A comparison: `<`, `<=`, `>`, `>=`, `=`, `==`, `!=`.
    Compare,
}

/// Whether `c` can be part of a word.
///
/// Atom and residue names carry primes, stars, plus and minus signs and digits, and a
/// macro carries slashes, so only whitespace, brackets and comparisons end a word.
fn is_word(c: char) -> bool {
    !c.is_whitespace() && !matches!(c, '(' | ')' | '<' | '>' | '=' | '!')
}

/// Splits `text` into tokens.
///
/// The lexer never fails: anything it does not know becomes a word, and the parser says
/// what is wrong with it, which gives a better message than "unexpected character".
#[must_use]
pub fn lex(text: &str) -> Vec<Token> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let rest = &text[i..];
        let Some(c) = rest.chars().next() else { break };
        if c.is_whitespace() {
            i += c.len_utf8();
            continue;
        }
        if c == '(' || c == ')' {
            let kind = if c == '(' { TokenKind::Open } else { TokenKind::Close };
            out.push(Token { kind, text: c.to_string(), span: Span::new(i, i + 1) });
            i += 1;
            continue;
        }
        if matches!(c, '<' | '>' | '=' | '!') {
            let two = rest.starts_with("<=")
                || rest.starts_with(">=")
                || rest.starts_with("==")
                || rest.starts_with("!=");
            let len = if two { 2 } else { 1 };
            out.push(Token {
                kind: TokenKind::Compare,
                text: rest[..len].to_string(),
                span: Span::new(i, i + len),
            });
            i += len;
            continue;
        }
        let mut end = i;
        for ch in rest.chars() {
            if !is_word(ch) {
                break;
            }
            end += ch.len_utf8();
        }
        out.push(Token {
            kind: TokenKind::Word,
            text: text[i..end].to_string(),
            span: Span::new(i, end),
        });
        i = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> Vec<String> {
        lex(text).into_iter().map(|t| t.text).collect()
    }

    #[test]
    fn a_selection_is_split_into_its_words() {
        assert_eq!(words("name CA and resi 10-20"), ["name", "CA", "and", "resi", "10-20"]);
    }

    #[test]
    fn brackets_and_comparisons_stand_alone() {
        assert_eq!(words("(b<30)"), ["(", "b", "<", "30", ")"]);
        assert_eq!(words("b >= 30"), ["b", ">=", "30"]);
    }

    #[test]
    fn a_name_keeps_the_characters_a_name_has() {
        assert_eq!(words("name C5'+O3* and resn NA+"), ["name", "C5'+O3*", "and", "resn", "NA+"]);
    }

    #[test]
    fn every_token_points_back_at_its_text() {
        let text = "byres name CA";
        for token in lex(text) {
            assert_eq!(token.span.of(text), token.text);
        }
    }
}
