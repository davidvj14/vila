//! Turns source text into tokens. Each token remembers its column and whether
//! it starts a line, which is all the parser needs for the layout rule.

use super::span::{Diagnostic, FileId, Span};

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Int(u64),
    Float(f64),
    Str(String),
    Char(char),
    Lower(String),
    Upper(String),
    KwData,
    KwLet,
    KwIn,
    KwPrimitive,
    KwIf,
    KwThen,
    KwElse,
    KwCase,
    KwOf,
    KwWhere,
    KwType,
    KwClass,
    KwInstance,
    /// `=>`, after a class context.
    FatArrow,
    /// `_`, the wildcard pattern.
    Underscore,
    /// A function used as an operator: `` `mod` ``.
    Infix(String),
    Eq,
    DColon,
    Arrow,
    Backslash,
    Comma,
    Semi,
    Pipe,
    Dot,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Plus,
    Minus,
    Star,
    Slash,
    PlusPlus,
    Colon,
    EqEq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Dollar,
    Eof,
}

impl Tok {
    pub fn describe(&self) -> String {
        match self {
            Tok::Int(n) => format!("number `{n}`"),
            Tok::Float(x) => format!("number `{x}`"),
            Tok::Str(_) => "a string".into(),
            Tok::Char(_) => "a character".into(),
            Tok::Lower(s) | Tok::Upper(s) => format!("`{s}`"),
            Tok::KwData => "`data`".into(),
            Tok::KwLet => "`let`".into(),
            Tok::KwIn => "`in`".into(),
            Tok::KwPrimitive => "`primitive`".into(),
            Tok::KwIf => "`if`".into(),
            Tok::KwThen => "`then`".into(),
            Tok::KwElse => "`else`".into(),
            Tok::KwCase => "`case`".into(),
            Tok::KwOf => "`of`".into(),
            Tok::KwWhere => "`where`".into(),
            Tok::KwType => "`type`".into(),
            Tok::KwClass => "`class`".into(),
            Tok::KwInstance => "`instance`".into(),
            Tok::FatArrow => "`=>`".into(),
            Tok::Underscore => "`_`".into(),
            Tok::Infix(s) => format!("`` `{s}` ``"),
            Tok::Eq => "`=`".into(),
            Tok::DColon => "`::`".into(),
            Tok::Arrow => "`->`".into(),
            Tok::Backslash => "`\\`".into(),
            Tok::Comma => "`,`".into(),
            Tok::Semi => "`;`".into(),
            Tok::Pipe => "`|`".into(),
            Tok::Dot => "`.`".into(),
            Tok::LParen => "`(`".into(),
            Tok::RParen => "`)`".into(),
            Tok::LBracket => "`[`".into(),
            Tok::RBracket => "`]`".into(),
            Tok::LBrace => "`{`".into(),
            Tok::RBrace => "`}`".into(),
            Tok::Plus => "`+`".into(),
            Tok::Minus => "`-`".into(),
            Tok::Star => "`*`".into(),
            Tok::Slash => "`/`".into(),
            Tok::PlusPlus => "`++`".into(),
            Tok::Colon => "`:`".into(),
            Tok::EqEq => "`==`".into(),
            Tok::NotEq => "`/=`".into(),
            Tok::Lt => "`<`".into(),
            Tok::Le => "`<=`".into(),
            Tok::Gt => "`>`".into(),
            Tok::Ge => "`>=`".into(),
            Tok::AndAnd => "`&&`".into(),
            Tok::OrOr => "`||`".into(),
            Tok::Dollar => "`$`".into(),
            Tok::Eof => "the end of the file".into(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Token {
    pub tok: Tok,
    pub span: Span,
    /// 1-based column of the first character.
    pub col: u32,
    /// True if no other token comes before it on its line.
    pub first_on_line: bool,
}

pub fn lex(src: &str, file: FileId, diags: &mut Vec<Diagnostic>) -> Vec<Token> {
    let bytes = src.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0;
    let mut line_start = 0;
    let mut first_on_line = true;

    while i < bytes.len() {
        let c = bytes[i];

        // Whitespace and newlines.
        if c == b'\n' {
            i += 1;
            line_start = i;
            first_on_line = true;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comments.
        if c == b'-' && bytes.get(i + 1) == Some(&b'-') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        let start = i;
        let col = src[line_start..start].chars().count() as u32 + 1;
        let tok = if c.is_ascii_digit() {
            lex_number(src, &mut i, file, diags)
        } else if c.is_ascii_alphabetic() || c == b'_' {
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'\'')
            {
                i += 1;
            }
            let word = &src[start..i];
            match word {
                "data" => Tok::KwData,
                "let" => Tok::KwLet,
                "in" => Tok::KwIn,
                "primitive" => Tok::KwPrimitive,
                "if" => Tok::KwIf,
                "then" => Tok::KwThen,
                "else" => Tok::KwElse,
                "case" => Tok::KwCase,
                "of" => Tok::KwOf,
                "where" => Tok::KwWhere,
                "type" => Tok::KwType,
                "class" => Tok::KwClass,
                "instance" => Tok::KwInstance,
                "_" => Tok::Underscore,
                _ if word.starts_with(|c: char| c.is_ascii_uppercase()) => Tok::Upper(word.into()),
                _ => Tok::Lower(word.into()),
            }
        } else if c == b'"' {
            lex_string(src, &mut i, file, diags)
        } else if c == b'\'' {
            lex_char(src, &mut i, file, diags)
        } else if c == b'`' {
            // `` `name` ``: a function used as an infix operator.
            let name_start = i + 1;
            let mut j = name_start;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'\'') {
                j += 1;
            }
            if j > name_start && bytes.get(j) == Some(&b'`') && bytes[name_start].is_ascii_lowercase() {
                i = j + 1;
                Tok::Infix(src[name_start..j].to_string())
            } else {
                diags.push(Diagnostic::new(Span::new(file, i, i + 1), "expected a function name between backticks, like `mod`"));
                i += 1;
                continue;
            }
        } else {
            let two = bytes.get(i + 1).copied();
            let (tok, len) = match (c, two) {
                (b':', Some(b':')) => (Tok::DColon, 2),
                (b'-', Some(b'>')) => (Tok::Arrow, 2),
                (b'+', Some(b'+')) => (Tok::PlusPlus, 2),
                (b'=', Some(b'=')) => (Tok::EqEq, 2),
                (b'=', Some(b'>')) => (Tok::FatArrow, 2),
                (b'/', Some(b'=')) => (Tok::NotEq, 2),
                (b'<', Some(b'=')) => (Tok::Le, 2),
                (b'>', Some(b'=')) => (Tok::Ge, 2),
                (b'&', Some(b'&')) => (Tok::AndAnd, 2),
                (b'|', Some(b'|')) => (Tok::OrOr, 2),
                (b'<', _) => (Tok::Lt, 1),
                (b'>', _) => (Tok::Gt, 1),
                (b':', _) => (Tok::Colon, 1),
                (b'$', _) => (Tok::Dollar, 1),
                (b'=', _) => (Tok::Eq, 1),
                (b'\\', _) => (Tok::Backslash, 1),
                (b',', _) => (Tok::Comma, 1),
                (b';', _) => (Tok::Semi, 1),
                (b'|', _) => (Tok::Pipe, 1),
                (b'.', _) => (Tok::Dot, 1),
                (b'(', _) => (Tok::LParen, 1),
                (b')', _) => (Tok::RParen, 1),
                (b'[', _) => (Tok::LBracket, 1),
                (b']', _) => (Tok::RBracket, 1),
                (b'{', _) => (Tok::LBrace, 1),
                (b'}', _) => (Tok::RBrace, 1),
                (b'+', _) => (Tok::Plus, 1),
                (b'-', _) => (Tok::Minus, 1),
                (b'*', _) => (Tok::Star, 1),
                (b'/', _) => (Tok::Slash, 1),
                _ => {
                    let ch = src[i..].chars().next().unwrap();
                    diags.push(Diagnostic::new(
                        Span::new(file, i, i + ch.len_utf8()),
                        format!("unexpected character `{ch}`"),
                    ));
                    i += ch.len_utf8();
                    continue;
                }
            };
            i += len;
            tok
        };

        toks.push(Token { tok, span: Span::new(file, start, i), col, first_on_line });
        first_on_line = false;
    }

    let end = src.len();
    toks.push(Token { tok: Tok::Eof, span: Span::new(file, end, end), col: 1, first_on_line: true });
    toks
}

fn lex_number(src: &str, i: &mut usize, file: FileId, diags: &mut Vec<Diagnostic>) -> Tok {
    let bytes = src.as_bytes();
    let start = *i;
    while *i < bytes.len() && bytes[*i].is_ascii_digit() {
        *i += 1;
    }
    let mut is_float = false;
    // `1.5` is a float, but `x.field` must not be eaten: require a digit after the dot.
    if *i + 1 < bytes.len() && bytes[*i] == b'.' && bytes[*i + 1].is_ascii_digit() {
        is_float = true;
        *i += 1;
        while *i < bytes.len() && bytes[*i].is_ascii_digit() {
            *i += 1;
        }
    }
    if *i < bytes.len() && (bytes[*i] == b'e' || bytes[*i] == b'E') {
        let mut j = *i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        if j < bytes.len() && bytes[j].is_ascii_digit() {
            is_float = true;
            *i = j;
            while *i < bytes.len() && bytes[*i].is_ascii_digit() {
                *i += 1;
            }
        }
    }
    let text = &src[start..*i];
    if is_float {
        Tok::Float(text.parse().unwrap_or(0.0))
    } else {
        match text.parse::<u64>() {
            Ok(n) => Tok::Int(n),
            Err(_) => {
                diags.push(Diagnostic::new(Span::new(file, start, *i), "number is too large"));
                Tok::Int(0)
            }
        }
    }
}

/// `'a'`, `'\n'`, `'\''`. (A `'` inside a name, as in `x'`, never gets here:
/// it's part of the name.)
fn lex_char(src: &str, i: &mut usize, file: FileId, diags: &mut Vec<Diagnostic>) -> Tok {
    let start = *i;
    let mut chars = src[start + 1..].chars();
    let (c, len) = match chars.next() {
        Some('\\') => match chars.next() {
            Some('n') => ('\n', 2),
            Some('t') => ('\t', 2),
            Some(c) => (c, 1 + c.len_utf8()),
            None => ('\0', 1),
        },
        Some(c) if c != '\n' && c != '\'' => (c, c.len_utf8()),
        _ => ('\0', 0),
    };
    if len > 0 && src[start + 1 + len..].starts_with('\'') {
        *i = start + 1 + len + 1;
        return Tok::Char(c);
    }
    let end = src[start..].find('\n').map_or(src.len(), |n| start + n).min(start + 1 + len.max(1));
    diags.push(Diagnostic::new(Span::new(file, start, end), "a character is one letter in single quotes, like 'a' or '\\n'"));
    *i = end.max(start + 1);
    Tok::Char(c)
}

fn lex_string(src: &str, i: &mut usize, file: FileId, diags: &mut Vec<Diagnostic>) -> Tok {
    let start = *i;
    *i += 1; // opening quote
    let mut out = String::new();
    let mut chars = src[*i..].char_indices();
    loop {
        match chars.next() {
            None => {
                diags.push(Diagnostic::new(Span::new(file, start, src.len()), "unterminated string"));
                *i = src.len();
                return Tok::Str(out);
            }
            Some((off, '"')) => {
                *i += off + 1;
                return Tok::Str(out);
            }
            Some((off, '\n')) => {
                diags.push(Diagnostic::new(Span::new(file, start, *i + off), "unterminated string"));
                *i += off;
                return Tok::Str(out);
            }
            Some((_, '\\')) => match chars.next() {
                Some((_, 'n')) => out.push('\n'),
                Some((_, 't')) => out.push('\t'),
                Some((_, c)) => out.push(c),
                None => {}
            },
            Some((_, c)) => out.push(c),
        }
    }
}
