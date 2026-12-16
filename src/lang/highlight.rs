//! Token classes for syntax highlighting. It runs the real lexer, so what's
//! coloured is exactly what the parser sees; the gaps between tokens are
//! whitespace, comments or characters the lexer rejected.

use std::ops::Range;

use super::lexer::{self, Tok};
use super::span::FileId;

/// For completion.
pub const KEYWORDS: &[&str] = &["data", "type", "let", "in", "if", "then", "else", "case", "of", "where", "otherwise", "class", "instance"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Plain,
    Keyword,
    /// A name being defined: a lowercase name at the start of a line.
    Definition,
    /// Types and constructors (capitalised names).
    Upper,
    Number,
    String,
    Comment,
    Operator,
    Punctuation,
}

/// Byte ranges and their classes, covering all of `src` in order.
pub fn classify(src: &str) -> Vec<(Range<usize>, Class)> {
    let mut ignored = Vec::new();
    let toks = lexer::lex(src, FileId::User, &mut ignored);
    let mut out: Vec<(Range<usize>, Class)> = Vec::new();
    let mut push = |range: Range<usize>, class: Class| {
        if range.is_empty() {
            return;
        }
        match out.last_mut() {
            Some((last, c)) if *c == class && last.end == range.start => last.end = range.end,
            _ => out.push((range, class)),
        }
    };
    let mut at = 0;
    for t in &toks {
        let (start, end) = (t.span.start as usize, t.span.end as usize);
        gap(src, at, start, &mut push);
        at = start;
        let class = match &t.tok {
            Tok::Eof => break,
            Tok::Int(_) | Tok::Float(_) => Class::Number,
            Tok::Str(_) | Tok::Char(_) => Class::String,
            Tok::Upper(_) => Class::Upper,
            Tok::Lower(_) if t.first_on_line && t.col == 1 => Class::Definition,
            Tok::Lower(_) => Class::Plain,
            Tok::KwData
            | Tok::KwLet
            | Tok::KwIn
            | Tok::KwPrimitive
            | Tok::KwIf
            | Tok::KwThen
            | Tok::KwElse
            | Tok::KwCase
            | Tok::KwOf
            | Tok::KwWhere
            | Tok::KwType
            | Tok::KwClass
            | Tok::KwInstance
            | Tok::Underscore => Class::Keyword,
            Tok::Comma
            | Tok::Semi
            | Tok::LParen
            | Tok::RParen
            | Tok::LBracket
            | Tok::RBracket
            | Tok::LBrace
            | Tok::RBrace
            | Tok::Dot => Class::Punctuation,
            _ => Class::Operator,
        };
        push(start..end, class);
        at = end;
    }
    gap(src, at, src.len(), &mut push);
    out
}

/// Text the lexer skipped: comments run from `--` to the end of the line.
fn gap(src: &str, from: usize, to: usize, push: &mut impl FnMut(Range<usize>, Class)) {
    let text = &src[from..to];
    let mut i = 0;
    while i < text.len() {
        match text[i..].find("--") {
            Some(c) => {
                push(from + i..from + i + c, Class::Plain);
                let end = text[i + c..].find('\n').map_or(text.len(), |n| i + c + n);
                push(from + i + c..from + end, Class::Comment);
                i = end;
            }
            None => {
                push(from + i..to, Class::Plain);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classes(src: &str) -> Vec<(&str, Class)> {
        classify(src).into_iter().map(|(r, c)| (&src[r], c)).filter(|(s, _)| !s.trim().is_empty()).collect()
    }

    #[test]
    fn classifies_tokens_and_comments() {
        let src = "f x = case x of -- note\n  Just 1 -> \"a\" ++ y\n";
        let got = classes(src);
        assert!(got.contains(&("f", Class::Definition)));
        assert!(got.contains(&("x", Class::Plain)) || got.iter().any(|(s, c)| s.contains('x') && *c == Class::Plain));
        assert!(got.contains(&("case", Class::Keyword)));
        assert!(got.contains(&("-- note", Class::Comment)));
        assert!(got.contains(&("Just", Class::Upper)));
        assert!(got.contains(&("1", Class::Number)));
        assert!(got.contains(&("\"a\"", Class::String)));
        assert!(got.contains(&("++", Class::Operator)));
    }

    #[test]
    fn covers_the_whole_text_even_when_broken() {
        for src in ["", "x = \"unterminated\n-- c", "a = @ # 1.5 `", "é = 1 -- ünïcode"] {
            let ranges = classify(src);
            let mut at = 0;
            for (r, _) in &ranges {
                assert_eq!(r.start, at, "{src:?}");
                at = r.end;
            }
            assert_eq!(at, src.len(), "{src:?}");
        }
    }
}
