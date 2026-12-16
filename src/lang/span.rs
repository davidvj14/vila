//! Source locations and diagnostics.

use std::fmt;

/// Which source a span points into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FileId {
    Prelude,
    User,
}

/// A byte range in one source file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    pub file: FileId,
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub fn new(file: FileId, start: usize, end: usize) -> Self {
        Span { file, start: start as u32, end: end as u32 }
    }

    /// The smallest span covering both `self` and `other`.
    pub fn to(self, other: Span) -> Span {
        Span { file: self.file, start: self.start.min(other.start), end: self.end.max(other.end) }
    }
}

/// An error or warning attached to a place in the source. Errors stop the
/// program from running; warnings (like a `case` that misses a constructor)
/// are only shown.
#[derive(Clone, Debug)]
pub struct Diagnostic {
    pub span: Span,
    pub message: String,
    pub warning: bool,
}

impl Diagnostic {
    pub fn new(span: Span, message: impl Into<String>) -> Self {
        Diagnostic { span, message: message.into(), warning: false }
    }

    pub fn warning(span: Span, message: impl Into<String>) -> Self {
        Diagnostic { span, message: message.into(), warning: true }
    }
}

/// Both sources, so diagnostics can be shown as `file:line:col`.
pub struct Sources<'a> {
    pub prelude: &'a str,
    pub user: &'a str,
}

impl Sources<'_> {
    pub fn text(&self, file: FileId) -> &str {
        match file {
            FileId::Prelude => self.prelude,
            FileId::User => self.user,
        }
    }

    /// 1-based line and column of a byte offset.
    pub fn line_col(&self, file: FileId, offset: u32) -> (usize, usize) {
        let text = self.text(file);
        let offset = (offset as usize).min(text.len());
        let before = &text[..offset];
        let line = before.matches('\n').count() + 1;
        let col = before.rsplit('\n').next().map_or(0, |l| l.chars().count()) + 1;
        (line, col)
    }

    pub fn render(&self, d: &Diagnostic) -> RenderedDiagnostic {
        let (line, col) = self.line_col(d.span.file, d.span.start);
        RenderedDiagnostic {
            file: d.span.file,
            line,
            col,
            span: Some((d.span.start as usize, d.span.end as usize)),
            message: d.message.clone(),
            warning: d.warning,
            runtime: false,
        }
    }

    /// A runtime error, located if the evaluator knows where it happened.
    pub fn render_runtime(&self, span: Option<Span>, message: String) -> RenderedDiagnostic {
        match span {
            Some(span) => RenderedDiagnostic { runtime: true, ..self.render(&Diagnostic::new(span, message)) },
            None => RenderedDiagnostic::unlocated(message, true),
        }
    }
}

/// A diagnostic with its position worked out, ready to print.
#[derive(Clone, Debug)]
pub struct RenderedDiagnostic {
    pub file: FileId,
    pub line: usize,
    pub col: usize,
    /// Byte range in its file, for marking it in the editor.
    pub span: Option<(usize, usize)>,
    pub message: String,
    pub warning: bool,
    /// Happened while running the program, not while compiling it.
    pub runtime: bool,
}

impl RenderedDiagnostic {
    pub fn unlocated(message: String, runtime: bool) -> Self {
        RenderedDiagnostic { file: FileId::User, line: 0, col: 0, span: None, message, warning: false, runtime }
    }

    /// The byte range in the user's program, if it is in there.
    pub fn user_span(&self) -> Option<(usize, usize)> {
        if self.file == FileId::User { self.span } else { None }
    }
}

impl fmt::Display for RenderedDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let file = match self.file {
            FileId::Prelude => "prelude",
            FileId::User => "line",
        };
        match (self.span, self.runtime) {
            (None, true) => write!(f, "runtime error: {}", self.message),
            (None, false) => write!(f, "{}", self.message),
            (Some(_), true) => write!(f, "runtime error at {file} {}:{}: {}", self.line, self.col, self.message),
            (Some(_), false) => {
                let kind = if self.warning { "warning: " } else { "" };
                write!(f, "{file} {}:{}: {kind}{}", self.line, self.col, self.message)
            }
        }
    }
}
