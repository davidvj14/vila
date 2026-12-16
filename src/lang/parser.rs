//! Hand-written recursive-descent parser with a Pratt loop for operators.
//!
//! Layout ("offside rule"), simplified:
//! * A token that starts a line at column 1 begins a new top-level declaration.
//! * Inside `let`, `where` and `case ... of`, a token that starts a line at the
//!   column of the block's first item begins the next item; one further left
//!   ends the block.
//! * Inside brackets, line starts only matter at column 1.
//!
//! Desugaring done here, so the later phases have fewer forms to handle:
//! * Equations `f p1 p2 = ...` (with patterns, guards, `where`) become a lambda
//!   over fresh parameters whose body is a `Match`.
//! * Operator sections `(+ 1)`, `(2 *)`, `(+)` become lambdas.
//! * `` a `f` b `` and `f $ x` become applications.
//!
//! Error recovery: when a declaration fails to parse, the error is recorded and
//! the parser skips to the next declaration, so one typo produces one error and
//! the rest of the file is still checked.

use std::cell::Cell;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use super::ast::*;
use super::lexer::{Tok, Token};
use super::span::{Diagnostic, Span};

pub struct ParseResult {
    pub decls: Vec<Decl>,
    /// Names of bindings that failed to parse. The checker stays quiet about
    /// references to them instead of reporting "unknown variable".
    pub broken: Vec<String>,
}

/// Tuples go up to this many parts.
pub const MAX_TUPLE: usize = 4;

/// The constructor (and type) name of an n-tuple: `(,)`, `(,,)`, ...
pub fn tuple_name(n: usize) -> String {
    format!("({})", ",".repeat(n - 1))
}

pub fn parse(toks: Vec<Token>, diags: &mut Vec<Diagnostic>) -> ParseResult {
    let mut p = Parser { toks, pos: 0, layout: vec![1], diags, fresh: 0, item_start: None };
    let mut items: Vec<(Item, u64)> = Vec::new();
    let mut broken = Vec::new();

    while p.peek() != &Tok::Eof {
        let start = p.pos;
        if !p.cur().first_on_line || p.cur().col != 1 {
            let span = p.cur().span;
            p.diags.push(Diagnostic::new(span, "a declaration must start at the beginning of a line"));
            p.skip_to_next_decl(start);
            continue;
        }
        match p.decl() {
            Ok(item) => {
                let fp = p.fingerprint(start, p.pos);
                items.push((item, fp));
            }
            Err(()) => {
                if let Tok::Lower(name) = &p.toks[start].tok {
                    broken.push(name.clone());
                }
                p.layout.truncate(1);
                p.skip_to_next_decl(start);
            }
        }
    }

    // A definition with one broken equation is dropped whole: keeping the
    // others would report misleading "missing case" or "defined twice" errors.
    items.retain(|(item, _)| !matches!(item, Item::Clause(c) if broken.contains(&c.name)));

    let mut decls = Vec::new();
    let mut i = 0;
    while i < items.len() {
        match &items[i].0 {
            Item::Clause(first) => {
                let name = first.name.clone();
                let mut j = i;
                let mut fp = DefaultHasher::new();
                while j < items.len() && matches!(&items[j].0, Item::Clause(c) if c.name == name) {
                    items[j].1.hash(&mut fp);
                    j += 1;
                }
                let clauses: Vec<Clause> = items
                    .drain(i..j)
                    .map(|(item, _)| match item {
                        Item::Clause(c) => c,
                        Item::Decl(_) | Item::Done => unreachable!(),
                    })
                    .collect();
                items.insert(i, (Item::Done, 0));
                match p.clauses_to_binding(clauses, fp.finish()) {
                    Ok(b) => decls.push(Decl::Bind(b)),
                    Err(()) => broken.push(name),
                }
            }
            Item::Decl(_) => {
                let (item, fp) = std::mem::replace(&mut items[i], (Item::Done, 0));
                if let Item::Decl(mut d) = item {
                    match &mut d {
                        Decl::Data(dd) => dd.fingerprint = fp,
                        Decl::Class(cd) => cd.fingerprint = fp,
                        Decl::Instance(id) => id.fingerprint = fp,
                        _ => {}
                    }
                    decls.push(d);
                }
            }
            Item::Done => {}
        }
        i += 1;
    }
    ParseResult { decls, broken }
}

type PResult<T> = Result<T, ()>;

/// One equation: `name pats | guard = e ... where ...`.
struct Clause {
    name: String,
    span: Span,
    pats: Vec<Pat>,
    rhs: Rhs,
    wheres: Option<Rc<LetGroup>>,
    end: Span,
}

enum Item {
    Decl(Decl),
    Clause(Clause),
    Done,
}

/// An infix operator, as parsed.
#[derive(Clone)]
enum Op {
    Bin(BinOp),
    /// `` `name` ``
    Infix(String),
    /// `$`
    Apply,
}

struct Parser<'a> {
    toks: Vec<Token>,
    pos: usize,
    /// Stack of layout columns; 0 means "inside brackets: no layout".
    layout: Vec<u32>,
    diags: &'a mut Vec<Diagnostic>,
    /// Counter for names the parser invents (they can't clash: `%` isn't a name character).
    fresh: u32,
    /// The token that starts the current item of a block. It sits at the
    /// block's column, which would otherwise count as the end of the block.
    item_start: Option<usize>,
}

impl Parser<'_> {
    // ---- token helpers -------------------------------------------------

    fn cur(&self) -> &Token {
        &self.toks[self.pos]
    }

    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }

    fn peek_at(&self, offset: usize) -> &Tok {
        &self.toks[(self.pos + offset).min(self.toks.len() - 1)].tok
    }

    fn bump(&mut self) -> Token {
        let t = self.toks[self.pos].clone();
        if t.tok != Tok::Eof {
            self.pos += 1;
        }
        t
    }

    fn prev_span(&self) -> Span {
        self.toks[self.pos.saturating_sub(1)].span
    }

    /// Does the current token end the current layout block?
    fn at_boundary(&self) -> bool {
        let t = self.cur();
        if t.tok == Tok::Eof {
            return true;
        }
        // A line starting at column 1 always begins a new declaration, even
        // inside unclosed brackets: that's what lets a half-typed line fail
        // on its own without swallowing the definitions below it.
        if t.first_on_line && t.col == 1 {
            return true;
        }
        if self.item_start == Some(self.pos) {
            return false;
        }
        let col = *self.layout.last().unwrap();
        col > 0 && t.first_on_line && t.col <= col
    }

    fn error<T>(&mut self, expected: &str) -> PResult<T> {
        let t = self.cur();
        let (span, msg) = if self.at_boundary() && self.pos > 0 {
            // Typically a half-written line: point at where it stopped.
            let prev = self.prev_span();
            let end = Span { start: prev.end, ..prev };
            let what = if t.tok == Tok::Eof { "the file" } else { "the line" };
            (end, format!("expected {expected}, but {what} ended"))
        } else {
            (t.span, format!("expected {expected}, found {}", t.tok.describe()))
        };
        self.diags.push(Diagnostic::new(span, msg));
        Err(())
    }

    fn error_at<T>(&mut self, span: Span, msg: impl Into<String>) -> PResult<T> {
        self.diags.push(Diagnostic::new(span, msg));
        Err(())
    }

    /// Take the token if it's `tok`.
    fn eat(&mut self, tok: Tok) -> bool {
        if *self.peek() == tok && !self.at_boundary() {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, tok: Tok) -> PResult<Token> {
        if *self.peek() == tok && !self.at_boundary() {
            Ok(self.bump())
        } else {
            self.error(&tok.describe())
        }
    }

    fn lower(&mut self) -> PResult<(String, Span)> {
        if let Tok::Lower(s) = self.peek().clone() {
            if !self.at_boundary() {
                let t = self.bump();
                return Ok((s, t.span));
            }
        }
        self.error("a name")
    }

    fn upper(&mut self) -> PResult<(String, Span)> {
        if let Tok::Upper(s) = self.peek().clone() {
            if !self.at_boundary() {
                let t = self.bump();
                return Ok((s, t.span));
            }
        }
        self.error("a capitalized name")
    }

    /// Skip past the declaration that began at token `start`. The error may
    /// already have stopped at the next declaration, so check before skipping.
    fn skip_to_next_decl(&mut self, start: usize) {
        loop {
            let t = self.cur();
            if t.tok == Tok::Eof || (self.pos > start && t.first_on_line && t.col == 1) {
                return;
            }
            self.bump();
        }
    }

    /// Hash of the tokens in `from..to`. Line-start columns are included
    /// because layout gives them meaning.
    fn fingerprint(&self, from: usize, to: usize) -> u64 {
        let mut h = DefaultHasher::new();
        for t in &self.toks[from..to] {
            std::mem::discriminant(&t.tok).hash(&mut h);
            match &t.tok {
                Tok::Int(n) => n.hash(&mut h),
                Tok::Float(x) => x.to_bits().hash(&mut h),
                Tok::Char(c) => c.hash(&mut h),
                Tok::Str(s) | Tok::Lower(s) | Tok::Upper(s) | Tok::Infix(s) => s.hash(&mut h),
                _ => {}
            }
            if t.first_on_line {
                t.col.hash(&mut h);
            }
        }
        h.finish()
    }

    fn mk(&mut self, span: Span, kind: ExprKind) -> Expr {
        Expr { span, kind }
    }

    fn fresh_name(&mut self) -> String {
        self.fresh += 1;
        format!("%{}", self.fresh)
    }

    fn lit() -> LitType {
        Rc::new(Cell::new(Scalar::I32))
    }

    /// Run `f` with layout switched off (inside brackets).
    fn bracketed<T>(&mut self, f: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<T> {
        self.layout.push(0);
        let r = f(self);
        self.layout.pop();
        r
    }

    /// Run `f` inside a layout block whose items start at `col`.
    fn with_layout<T>(&mut self, col: u32, f: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<T> {
        self.layout.push(col);
        let r = f(self);
        self.layout.pop();
        r
    }

    /// After an item of a block that starts at `col`: is there another item?
    fn next_item(&mut self, col: u32) -> bool {
        if *self.peek() == Tok::Semi {
            self.bump();
            return !matches!(self.peek(), Tok::KwIn | Tok::Eof);
        }
        let t = self.cur();
        t.tok != Tok::Eof && t.first_on_line && t.col == col && t.col != 1
    }

    // ---- declarations --------------------------------------------------

    fn decl(&mut self) -> PResult<Item> {
        match self.peek().clone() {
            Tok::KwData => self.data_decl().map(|d| Item::Decl(Decl::Data(d))),
            Tok::KwType => self.alias_decl().map(|d| Item::Decl(Decl::Alias(d))),
            Tok::KwClass => self.class_decl().map(|d| Item::Decl(Decl::Class(d))),
            Tok::KwInstance => self.instance_decl().map(|d| Item::Decl(Decl::Instance(d))),
            Tok::KwPrimitive => {
                self.bump();
                let (name, span) = self.lower()?;
                self.expect(Tok::DColon)?;
                let (context, ty) = self.qual_ty()?;
                self.end_of_decl()?;
                Ok(Item::Decl(Decl::Sig { name, span, context, ty, primitive: true }))
            }
            Tok::Lower(name) => {
                // The name sits at column 1, which is a layout boundary, so take it directly.
                let span = self.bump().span;
                if *self.peek() == Tok::DColon {
                    self.bump();
                    let (context, ty) = self.qual_ty()?;
                    self.end_of_decl()?;
                    return Ok(Item::Decl(Decl::Sig { name, span, context, ty, primitive: false }));
                }
                let clause = self.clause(name, span)?;
                self.end_of_decl()?;
                Ok(Item::Clause(clause))
            }
            _ => self.error("a declaration (`name = ...`, `name :: Type`, `data`, `type`, `class` or `instance`)"),
        }
    }

    fn end_of_decl(&mut self) -> PResult<()> {
        if self.at_boundary() { Ok(()) } else { self.error("the end of the declaration") }
    }

    /// After the name: `pats = e`, or `pats | guard = e ...`, then maybe `where`.
    fn clause(&mut self, name: String, span: Span) -> PResult<Clause> {
        let mut pats = Vec::new();
        while self.starts_apat() {
            pats.push(self.apat()?);
        }
        let rhs = self.rhs(Tok::Eq)?;
        let wheres = self.where_block()?;
        Ok(Clause { name, span, pats, rhs, wheres, end: self.prev_span() })
    }

    /// `= e`, or guards `| cond = e | cond = e` (with `->` in `case`).
    fn rhs(&mut self, sep: Tok) -> PResult<Rhs> {
        if *self.peek() == Tok::Pipe && !self.at_boundary() {
            let mut guards = Vec::new();
            while *self.peek() == Tok::Pipe && !self.at_boundary() {
                self.bump();
                let cond = self.expr()?;
                self.expect(sep.clone())?;
                let body = self.expr()?;
                guards.push((cond, body));
            }
            return Ok(Rhs::Guarded(guards));
        }
        self.expect(sep)?;
        Ok(Rhs::Plain(self.expr()?))
    }

    fn where_block(&mut self) -> PResult<Option<Rc<LetGroup>>> {
        if *self.peek() != Tok::KwWhere || self.at_boundary() {
            return Ok(None);
        }
        self.bump();
        Ok(Some(Rc::new(self.block()?)))
    }

    /// The bindings of a `let` or `where`: equations and signatures, one per
    /// line at the same column (or separated by `;`).
    fn block(&mut self) -> PResult<LetGroup> {
        if self.at_boundary() {
            return self.error("a binding");
        }
        let col = self.cur().col;
        let (clauses, sigs) = self.with_layout(col, |p| {
            let mut clauses = Vec::new();
            let mut sigs = Vec::new();
            loop {
                let Tok::Lower(name) = p.peek().clone() else {
                    return p.error("a binding name");
                };
                let span = p.bump().span;
                if *p.peek() == Tok::DColon && !p.at_boundary() {
                    p.bump();
                    let (context, ty) = p.qual_ty()?;
                    sigs.push(Signature { name, span, context, ty });
                } else {
                    clauses.push(p.clause(name, span)?);
                }
                if !p.next_item(col) {
                    return Ok((clauses, sigs));
                }
            }
        })?;
        // Group consecutive equations of the same name.
        let mut bindings = Vec::new();
        let mut clauses = clauses.into_iter().peekable();
        while let Some(first) = clauses.next() {
            let mut group = vec![first];
            while clauses.peek().is_some_and(|c| c.name == group[0].name) {
                group.push(clauses.next().unwrap());
            }
            bindings.push(self.clauses_to_binding(group, 0)?);
        }
        Ok(LetGroup { bindings, sigs })
    }

    /// Turn a function's equations into one binding.
    fn clauses_to_binding(&mut self, clauses: Vec<Clause>, fingerprint: u64) -> PResult<Binding> {
        let name = clauses[0].name.clone();
        let span = clauses[0].span;
        let arity = clauses[0].pats.len();
        for c in &clauses[1..] {
            if arity == 0 {
                return self.error_at(c.span, format!("`{name}` is defined twice"));
            }
            if c.pats.len() != arity {
                return self.error_at(
                    c.span,
                    format!("this equation for `{name}` has {} parameter(s), but the first one has {arity}", c.pats.len()),
                );
            }
        }
        let full = span.to(clauses.last().unwrap().end);

        // The common case stays simple: `f x y = body`.
        let simple = clauses.len() == 1
            && clauses[0].wheres.is_none()
            && matches!(clauses[0].rhs, Rhs::Plain(_))
            && clauses[0].pats.iter().all(|p| matches!(p.kind, PatKind::Var(_)));
        if simple {
            let c = clauses.into_iter().next().unwrap();
            let Rhs::Plain(body) = c.rhs else { unreachable!() };
            let expr = if arity == 0 {
                body
            } else {
                let params = c
                    .pats
                    .into_iter()
                    .map(|p| match p.kind {
                        PatKind::Var(n) => (n, p.span),
                        _ => unreachable!(),
                    })
                    .collect();
                self.mk(full, ExprKind::Lam(Rc::new(Lambda { params, body })))
            };
            return Ok(Binding { name, span, expr: Rc::new(expr), fingerprint });
        }

        let params: Vec<(String, Span)> = (0..arity).map(|_| (self.fresh_name(), span)).collect();
        let scrutinees = params.iter().map(|(n, s)| self.mk(*s, ExprKind::Var(n.clone(), Default::default()))).collect();
        let alts = clauses
            .into_iter()
            .map(|c| Alt { span: c.span.to(c.end), pats: c.pats, wheres: c.wheres, rhs: c.rhs })
            .collect();
        let kind = if arity == 0 { MatchKind::Guards } else { MatchKind::Function };
        let m = Match { kind, name: Some(name.clone()), span: full, scrutinees, alts };
        let body = self.mk(full, ExprKind::Match(Rc::new(m)));
        let expr = if arity == 0 { body } else { self.mk(full, ExprKind::Lam(Rc::new(Lambda { params, body }))) };
        Ok(Binding { name, span, expr: Rc::new(expr), fingerprint })
    }

    fn data_decl(&mut self) -> PResult<DataDecl> {
        self.bump(); // data
        let (name, span) = self.upper()?;
        let params = self.type_params()?;
        self.expect(Tok::Eq)?;
        let mut ctors = vec![self.ctor_decl()?];
        while *self.peek() == Tok::Pipe && !self.at_boundary() {
            self.bump();
            ctors.push(self.ctor_decl()?);
        }
        self.end_of_decl()?;
        Ok(DataDecl { name, span, params, ctors, fingerprint: 0 })
    }

    /// `class Shape a where` and the methods' signatures, with default
    /// implementations if any.
    fn class_decl(&mut self) -> PResult<ClassDecl> {
        self.bump(); // class
        let (supers, head) = self.qual_ty()?;
        let (name, var, span) = match head {
            TypeExpr::Con(name, args, span) => match args.as_slice() {
                [TypeExpr::Var(v, _)] => (name, v.clone(), span),
                _ => return self.error_at(span, "a class has one type parameter: `class Name a where ...`"),
            },
            other => return self.error_at(other.span(), "expected a class name, like `class Shape a where ...`"),
        };
        let group = self.where_block()?;
        self.end_of_decl()?;
        let (methods, defaults) = match group {
            Some(g) => {
                let g = Rc::try_unwrap(g).unwrap_or_else(|_| unreachable!());
                let defaults = g
                    .bindings
                    .into_iter()
                    .map(|mut b| {
                        let method = std::mem::replace(&mut b.name, String::new());
                        b.name = default_name(&name, &method);
                        (method, b)
                    })
                    .collect();
                (g.sigs, defaults)
            }
            None => (Vec::new(), Vec::new()),
        };
        if let Some(c) = supers.iter().find(|c| c.var != var) {
            return self.error_at(c.span, format!("a superclass constrains the class's own type variable: `{} {var}`", c.class));
        }
        Ok(ClassDecl { name, span, var, supers, methods, defaults, fingerprint: 0 })
    }

    /// `instance Show a => Show (Maybe a) where show x = ...`
    fn instance_decl(&mut self) -> PResult<InstanceDecl> {
        let kw = self.bump().span; // instance
        let (context, head) = self.qual_ty()?;
        let (class, ty) = match head {
            TypeExpr::Con(class, mut args, _) if args.len() == 1 => (class, args.pop().unwrap()),
            other => return self.error_at(other.span(), "expected `instance Class Type where ...`"),
        };
        let span = kw.to(ty.span());
        let group = self.where_block()?;
        self.end_of_decl()?;
        let head = head_name(&ty);
        let mut methods = Vec::new();
        if let Some(g) = group {
            let g = Rc::try_unwrap(g).unwrap_or_else(|_| unreachable!());
            if let Some(s) = g.sigs.first() {
                return self.error_at(s.span, "an instance doesn't need type signatures: the class gives the methods' types");
            }
            for mut b in g.bindings {
                let method = std::mem::replace(&mut b.name, String::new());
                b.name = method_name(&class, &head, &method);
                methods.push((method, b));
            }
        }
        Ok(InstanceDecl { class, span, context, ty, methods, fingerprint: 0 })
    }

    fn alias_decl(&mut self) -> PResult<AliasDecl> {
        self.bump(); // type
        let (name, span) = self.upper()?;
        let params = self.type_params()?;
        self.expect(Tok::Eq)?;
        let ty = self.ty()?;
        self.end_of_decl()?;
        Ok(AliasDecl { name, span, params, ty })
    }

    fn type_params(&mut self) -> PResult<Vec<String>> {
        let mut params = Vec::new();
        while let Tok::Lower(_) = self.peek() {
            if self.at_boundary() {
                break;
            }
            params.push(self.lower()?.0);
        }
        Ok(params)
    }

    fn ctor_decl(&mut self) -> PResult<CtorDecl> {
        let (name, span) = self.upper()?;
        if *self.peek() == Tok::LBrace && !self.at_boundary() {
            self.bump();
            let fields = self.bracketed(|p| {
                let mut fields = Vec::new();
                loop {
                    let (fname, fspan) = p.lower()?;
                    p.expect(Tok::DColon)?;
                    let t = p.ty()?;
                    fields.push((fname, fspan, t));
                    if *p.peek() == Tok::Comma {
                        p.bump();
                    } else {
                        break;
                    }
                }
                p.expect(Tok::RBrace)?;
                Ok(fields)
            })?;
            return Ok(CtorDecl { name, span, fields: CtorFields::Record(fields) });
        }
        let mut args = Vec::new();
        while self.starts_atype() {
            args.push(self.atype()?);
        }
        Ok(CtorDecl { name, span, fields: CtorFields::Positional(args) })
    }

    // ---- types -----------------------------------------------------------

    fn starts_atype(&self) -> bool {
        !self.at_boundary()
            && matches!(self.peek(), Tok::Upper(_) | Tok::Lower(_) | Tok::LParen | Tok::LBracket)
    }

    /// A type, maybe after a context: `(Show a, Eq b) => a -> b -> String`.
    fn qual_ty(&mut self) -> PResult<(Vec<Ctx>, TypeExpr)> {
        let t = self.ty()?;
        if *self.peek() != Tok::FatArrow || self.at_boundary() {
            return Ok((Vec::new(), t));
        }
        self.bump();
        let parts = match t {
            TypeExpr::Con(name, args, _) if name.starts_with('(') => args,
            other => vec![other],
        };
        let mut context = Vec::new();
        for part in parts {
            match part {
                TypeExpr::Con(class, args, span) => match args.as_slice() {
                    [TypeExpr::Var(var, _)] => context.push(Ctx { class, var: var.clone(), span }),
                    _ => return self.error_at(span, "a constraint is a class and a type variable, like `Show a`"),
                },
                other => return self.error_at(other.span(), "a constraint is a class and a type variable, like `Show a`"),
            }
        }
        Ok((context, self.ty()?))
    }

    fn ty(&mut self) -> PResult<TypeExpr> {
        let lhs = self.btype()?;
        if *self.peek() == Tok::Arrow && !self.at_boundary() {
            self.bump();
            let rhs = self.ty()?;
            return Ok(TypeExpr::Fun(Box::new(lhs), Box::new(rhs)));
        }
        Ok(lhs)
    }

    fn btype(&mut self) -> PResult<TypeExpr> {
        if let Tok::Upper(_) = self.peek() {
            let (name, span) = self.upper()?;
            let mut args = Vec::new();
            while self.starts_atype() {
                args.push(self.atype()?);
            }
            let span = args.last().map_or(span, |a| span.to(a.span()));
            return Ok(TypeExpr::Con(name, args, span));
        }
        self.atype()
    }

    fn atype(&mut self) -> PResult<TypeExpr> {
        match self.peek().clone() {
            Tok::Upper(_) => {
                let (name, span) = self.upper()?;
                Ok(TypeExpr::Con(name, Vec::new(), span))
            }
            Tok::Lower(_) => {
                let (name, span) = self.lower()?;
                Ok(TypeExpr::Var(name, span))
            }
            Tok::LParen => {
                let open = self.bump().span;
                self.bracketed(|p| {
                    let mut ts = vec![p.ty()?];
                    while p.eat(Tok::Comma) {
                        ts.push(p.ty()?);
                    }
                    p.expect(Tok::RParen)?;
                    if ts.len() == 1 {
                        return Ok(ts.pop().unwrap());
                    }
                    let span = open.to(p.prev_span());
                    let name = p.tuple_name(ts.len(), span)?;
                    Ok(TypeExpr::Con(name, ts, span))
                })
            }
            Tok::LBracket => {
                let open = self.bump().span;
                let t = self.bracketed(|p| {
                    let t = p.ty()?;
                    p.expect(Tok::RBracket)?;
                    Ok(t)
                })?;
                Ok(TypeExpr::List(Box::new(t), open.to(self.prev_span())))
            }
            _ => self.error("a type"),
        }
    }

    // ---- patterns --------------------------------------------------------

    /// A full pattern: `Just x`, `x : xs`, `[a, b]`, ...
    fn pattern(&mut self) -> PResult<Pat> {
        let head = match self.peek().clone() {
            Tok::Upper(name) if *self.peek_at(1) != Tok::LBrace && !self.at_boundary() => {
                let span = self.bump().span;
                let mut args = Vec::new();
                while self.starts_apat() {
                    args.push(self.apat()?);
                }
                let span = args.last().map_or(span, |a| span.to(a.span));
                Pat { span, kind: PatKind::Ctor(name, args) }
            }
            _ => self.apat()?,
        };
        if *self.peek() == Tok::Colon && !self.at_boundary() {
            self.bump();
            let tail = self.pattern()?;
            let span = head.span.to(tail.span);
            return Ok(Pat { span, kind: PatKind::Cons(Box::new(head), Box::new(tail)) });
        }
        Ok(head)
    }

    /// Patterns that can appear as arguments without parentheses.
    fn starts_apat(&self) -> bool {
        !self.at_boundary()
            && matches!(
                self.peek(),
                Tok::Underscore
                    | Tok::Lower(_)
                    | Tok::Upper(_)
                    | Tok::Int(_)
                    | Tok::Float(_)
                    | Tok::Str(_)
                    | Tok::Char(_)
                    | Tok::LParen
                    | Tok::LBracket
            )
    }

    fn apat(&mut self) -> PResult<Pat> {
        if self.at_boundary() {
            return self.error("a pattern");
        }
        let t = self.cur().clone();
        let kind = match t.tok {
            Tok::Underscore => {
                self.bump();
                PatKind::Wild
            }
            Tok::Lower(name) => {
                self.bump();
                PatKind::Var(name)
            }
            Tok::Upper(name) => {
                self.bump();
                if *self.peek() == Tok::LBrace && !self.at_boundary() {
                    return self.record_pattern(name, t.span);
                }
                PatKind::Ctor(name, Vec::new())
            }
            Tok::Int(n) => {
                self.bump();
                PatKind::Int(n.min(i64::MAX as u64) as i64, Self::lit())
            }
            Tok::Float(x) => {
                self.bump();
                PatKind::Float(x)
            }
            Tok::Minus => {
                self.bump();
                match self.peek().clone() {
                    Tok::Int(n) => {
                        let end = self.bump().span;
                        return Ok(Pat { span: t.span.to(end), kind: PatKind::Int(-(n.min(i64::MAX as u64) as i64), Self::lit()) });
                    }
                    Tok::Float(x) => {
                        let end = self.bump().span;
                        return Ok(Pat { span: t.span.to(end), kind: PatKind::Float(-x) });
                    }
                    _ => return self.error("a number"),
                }
            }
            Tok::Str(s) => {
                self.bump();
                PatKind::Str(s.into())
            }
            Tok::Char(c) => {
                self.bump();
                PatKind::Char(c)
            }
            Tok::LParen => {
                self.bump();
                let mut p = self.bracketed(|p| {
                    let mut pats = vec![p.pattern()?];
                    while p.eat(Tok::Comma) {
                        pats.push(p.pattern()?);
                    }
                    p.expect(Tok::RParen)?;
                    if pats.len() == 1 {
                        return Ok(pats.pop().unwrap());
                    }
                    let span = t.span.to(p.prev_span());
                    let name = p.tuple_name(pats.len(), span)?;
                    Ok(Pat { span, kind: PatKind::Ctor(name, pats) })
                })?;
                p.span = t.span.to(self.prev_span());
                return Ok(p);
            }
            Tok::LBracket => {
                self.bump();
                let items = self.bracketed(|p| {
                    let mut items = Vec::new();
                    if *p.peek() == Tok::RBracket {
                        p.bump();
                        return Ok(items);
                    }
                    loop {
                        items.push(p.pattern()?);
                        if *p.peek() == Tok::Comma {
                            p.bump();
                        } else {
                            break;
                        }
                    }
                    p.expect(Tok::RBracket)?;
                    Ok(items)
                })?;
                return Ok(Pat { span: t.span.to(self.prev_span()), kind: PatKind::List(items) });
            }
            _ => return self.error("a pattern"),
        };
        Ok(Pat { span: t.span, kind })
    }

    /// `Camera { eye = e, up }`
    fn record_pattern(&mut self, name: String, start: Span) -> PResult<Pat> {
        self.bump(); // {
        let fields = self.bracketed(|p| {
            let mut fields = Vec::new();
            if *p.peek() == Tok::RBrace {
                p.bump();
                return Ok(fields);
            }
            loop {
                let (fname, fspan) = p.lower()?;
                let pat = if *p.peek() == Tok::Eq {
                    p.bump();
                    p.pattern()?
                } else {
                    Pat { span: fspan, kind: PatKind::Var(fname.clone()) }
                };
                fields.push((fname, fspan, pat));
                if *p.peek() == Tok::Comma {
                    p.bump();
                } else {
                    break;
                }
            }
            p.expect(Tok::RBrace)?;
            Ok(fields)
        })?;
        Ok(Pat { span: start.to(self.prev_span()), kind: PatKind::Record(name, fields) })
    }

    // ---- expressions -----------------------------------------------------

    fn expr(&mut self) -> PResult<Expr> {
        if self.at_boundary() {
            return self.error("an expression");
        }
        match self.peek() {
            Tok::Backslash => self.lambda(),
            Tok::KwLet => self.let_expr(),
            Tok::KwIf => self.if_expr(),
            Tok::KwCase => self.case_expr(),
            _ => self.expr_bp(0),
        }
    }

    fn lambda(&mut self) -> PResult<Expr> {
        let start = self.bump().span;
        let mut pats = Vec::new();
        while self.starts_apat() {
            pats.push(self.apat()?);
        }
        if pats.is_empty() {
            return self.error("a parameter");
        }
        self.expect(Tok::Arrow)?;
        let body = self.expr()?;
        let span = start.to(body.span);
        if pats.iter().all(|p| matches!(p.kind, PatKind::Var(_))) {
            let params = pats
                .into_iter()
                .map(|p| match p.kind {
                    PatKind::Var(n) => (n, p.span),
                    _ => unreachable!(),
                })
                .collect();
            return Ok(self.mk(span, ExprKind::Lam(Rc::new(Lambda { params, body }))));
        }
        // `\(Vertex p _) -> p`: match the arguments against the patterns.
        let params: Vec<(String, Span)> = pats.iter().map(|p| (self.fresh_name(), p.span)).collect();
        let scrutinees = params.iter().map(|(n, s)| self.mk(*s, ExprKind::Var(n.clone(), Default::default()))).collect();
        let alt = Alt { span, pats, wheres: None, rhs: Rhs::Plain(body) };
        let m = Match { kind: MatchKind::Lambda, name: None, span, scrutinees, alts: vec![alt] };
        let body = self.mk(span, ExprKind::Match(Rc::new(m)));
        Ok(self.mk(span, ExprKind::Lam(Rc::new(Lambda { params, body }))))
    }

    fn let_expr(&mut self) -> PResult<Expr> {
        let start = self.bump().span;
        let group = self.block()?;
        if *self.peek() != Tok::KwIn {
            return self.error("`in`");
        }
        self.bump();
        let body = self.expr()?;
        let span = start.to(body.span);
        Ok(self.mk(span, ExprKind::Let(Rc::new(group), Box::new(body))))
    }

    fn if_expr(&mut self) -> PResult<Expr> {
        let start = self.bump().span;
        let cond = self.expr()?;
        self.expect(Tok::KwThen)?;
        let then = self.expr()?;
        self.expect(Tok::KwElse)?;
        let els = self.expr()?;
        let span = start.to(els.span);
        Ok(self.mk(span, ExprKind::If(Box::new(cond), Box::new(then), Box::new(els))))
    }

    fn case_expr(&mut self) -> PResult<Expr> {
        let start = self.bump().span;
        let scrutinee = self.expr()?;
        self.expect(Tok::KwOf)?;
        if self.at_boundary() {
            return self.error("the alternatives of the `case`");
        }
        let col = self.cur().col;
        let alts = self.with_layout(col, |p| {
            let mut alts = Vec::new();
            loop {
                p.item_start = Some(p.pos);
                let pat = p.pattern()?;
                let rhs = p.rhs(Tok::Arrow)?;
                let wheres = p.where_block()?;
                alts.push(Alt { span: pat.span.to(p.prev_span()), pats: vec![pat], wheres, rhs });
                if !p.next_item(col) {
                    return Ok(alts);
                }
            }
        })?;
        let span = start.to(self.prev_span());
        let m = Match { kind: MatchKind::Case, name: None, span, scrutinees: vec![scrutinee], alts };
        Ok(self.mk(span, ExprKind::Match(Rc::new(m))))
    }

    /// The operator at token `pos`, with (left, right) binding powers.
    fn op_at(&self, pos: usize) -> Option<(Op, u8, u8)> {
        let tok = &self.toks[pos.min(self.toks.len() - 1)].tok;
        let bin = |op| Op::Bin(op);
        Some(match tok {
            Tok::Dollar => (Op::Apply, 2, 1), // right-associative, loosest
            Tok::OrOr => (bin(BinOp::Or), 4, 3),
            Tok::AndAnd => (bin(BinOp::And), 6, 5),
            Tok::EqEq => (bin(BinOp::Eq), 8, 9),
            Tok::NotEq => (bin(BinOp::Ne), 8, 9),
            Tok::Lt => (bin(BinOp::Lt), 8, 9),
            Tok::Le => (bin(BinOp::Le), 8, 9),
            Tok::Gt => (bin(BinOp::Gt), 8, 9),
            Tok::Ge => (bin(BinOp::Ge), 8, 9),
            Tok::PlusPlus => (bin(BinOp::Concat), 11, 10),
            Tok::Colon => (bin(BinOp::Cons), 11, 10),
            Tok::Plus => (bin(BinOp::Add), 13, 14),
            Tok::Minus => (bin(BinOp::Sub), 13, 14),
            Tok::Star => (bin(BinOp::Mul), 15, 16),
            Tok::Slash => (bin(BinOp::Div), 15, 16),
            Tok::Infix(name) => (Op::Infix(name.clone()), 15, 16),
            _ => return None,
        })
    }

    fn binop(&self) -> Option<(Op, u8, u8)> {
        if self.at_boundary() { None } else { self.op_at(self.pos) }
    }

    fn mk_op(&mut self, op: Op, op_span: Span, lhs: Expr, rhs: Expr) -> Expr {
        let span = lhs.span.to(rhs.span);
        match op {
            Op::Bin(b) => self.mk(span, ExprKind::Bin(b, Box::new(lhs), Box::new(rhs))),
            Op::Apply => self.mk(span, ExprKind::App(Box::new(lhs), Box::new(rhs))),
            Op::Infix(name) => {
                let f = self.mk(op_span, ExprKind::Var(name, Default::default()));
                let partial = self.mk(lhs.span.to(op_span), ExprKind::App(Box::new(f), Box::new(lhs)));
                self.mk(span, ExprKind::App(Box::new(partial), Box::new(rhs)))
            }
        }
    }

    fn expr_bp(&mut self, min_bp: u8) -> PResult<Expr> {
        let mut lhs = if *self.peek() == Tok::Minus {
            let start = self.bump().span;
            let operand = self.expr_bp(14)?;
            let span = start.to(operand.span);
            self.mk(span, ExprKind::Neg(Box::new(operand)))
        } else {
            self.application()?
        };

        let mut prev_comparison = false;
        while let Some((op, l_bp, r_bp)) = self.binop() {
            if l_bp < min_bp {
                break;
            }
            // `(x +)`: a left section; the caller builds it.
            if *self.peek_at(1) == Tok::RParen {
                break;
            }
            let comparison = matches!(op, Op::Bin(b) if l_bp == 8 && !b.is_arith());
            if comparison && prev_comparison {
                let span = self.cur().span;
                return self.error_at(span, "comparisons can't be chained; add parentheses or use `&&`");
            }
            let op_span = self.bump().span;
            let rhs = match self.peek() {
                // Allow `f x ++ \y -> ...`, `x + if ...`, and so on.
                Tok::Backslash | Tok::KwLet | Tok::KwIf | Tok::KwCase => self.expr()?,
                _ => self.expr_bp(r_bp)?,
            };
            lhs = self.mk_op(op, op_span, lhs, rhs);
            prev_comparison = comparison;
        }
        Ok(lhs)
    }

    fn starts_atom(&self) -> bool {
        !self.at_boundary()
            && matches!(
                self.peek(),
                Tok::Int(_) | Tok::Float(_) | Tok::Str(_) | Tok::Char(_) | Tok::Lower(_) | Tok::Upper(_) | Tok::LParen | Tok::LBracket
            )
    }

    /// Function application by juxtaposition: `f x y`. It binds tighter than
    /// every operator. A trailing lambda is allowed as the last argument:
    /// `map (\x -> x) xs` needs the parentheses, but `apply f \x -> x` works.
    fn application(&mut self) -> PResult<Expr> {
        let mut f = self.postfix()?;
        while self.starts_atom() {
            let arg = self.postfix()?;
            let span = f.span.to(arg.span);
            f = self.mk(span, ExprKind::App(Box::new(f), Box::new(arg)));
        }
        if *self.peek() == Tok::Backslash && !self.at_boundary() {
            let arg = self.lambda()?;
            let span = f.span.to(arg.span);
            f = self.mk(span, ExprKind::App(Box::new(f), Box::new(arg)));
        }
        Ok(f)
    }

    /// An atom followed by `.field` accesses and `{ field = ... }` updates.
    fn postfix(&mut self) -> PResult<Expr> {
        let mut e = self.atom()?;
        loop {
            match self.peek() {
                Tok::Dot if !self.at_boundary() => {
                    self.bump();
                    let (field, fspan) = self.lower()?;
                    let span = e.span.to(fspan);
                    e = self.mk(span, ExprKind::Field(Box::new(e), field));
                }
                Tok::LBrace if !self.at_boundary() => {
                    let inits = self.field_inits()?;
                    let span = e.span.to(self.prev_span());
                    e = match e.kind {
                        ExprKind::Ctor(name) => self.mk(span, ExprKind::Record(name, inits)),
                        _ => self.mk(span, ExprKind::Update(Box::new(e), inits)),
                    };
                }
                _ => return Ok(e),
            }
        }
    }

    fn field_inits(&mut self) -> PResult<Vec<FieldInit>> {
        self.bump(); // {
        self.bracketed(|p| {
            let mut inits = Vec::new();
            if *p.peek() == Tok::RBrace {
                p.bump();
                return Ok(inits);
            }
            loop {
                let (name, span) = p.lower()?;
                p.expect(Tok::Eq)?;
                let value = p.expr()?;
                inits.push(FieldInit { name, span, value });
                if *p.peek() == Tok::Comma {
                    p.bump();
                } else {
                    break;
                }
            }
            p.expect(Tok::RBrace)?;
            Ok(inits)
        })
    }

    /// `\a b -> a op b`, `\a -> a op rhs` or `\b -> lhs op b`.
    fn section(&mut self, op: Op, op_span: Span, lhs: Option<Expr>, rhs: Option<Expr>, span: Span) -> Expr {
        let mut params = Vec::new();
        let mut side = |p: &mut Self, given: Option<Expr>| match given {
            Some(e) => e,
            None => {
                let name = p.fresh_name();
                params.push((name.clone(), op_span));
                p.mk(op_span, ExprKind::Var(name, Default::default()))
            }
        };
        let l = side(self, lhs);
        let r = side(self, rhs);
        let mut body = self.mk_op(op, op_span, l, r);
        body.span = span;
        self.mk(span, ExprKind::Lam(Rc::new(Lambda { params, body })))
    }

    fn paren(&mut self, open: Span) -> PResult<Expr> {
        // `(,)`, `(,,)`: the tuple constructor as a function.
        if *self.peek() == Tok::Comma {
            let mut n = 1;
            while self.eat(Tok::Comma) {
                n += 1;
            }
            self.expect(Tok::RParen)?;
            let span = open.to(self.prev_span());
            let name = self.tuple_name(n, span)?;
            return Ok(self.mk(span, ExprKind::Ctor(name)));
        }
        // `(+)`, `(:)`, `(`mod`)`: an operator as a function.
        if let Some((op, _, _)) = self.op_at(self.pos) {
            if *self.peek_at(1) == Tok::RParen {
                let op_span = self.bump().span;
                let close = self.bump().span;
                return Ok(match op {
                    Op::Infix(name) => self.mk(op_span, ExprKind::Var(name, Default::default())),
                    op => self.section(op, op_span, None, None, open.to(close)),
                });
            }
            // `(+ 1)`, `(`div` 2)`: a right section. `(- 1)` is negation, as in Haskell.
            if !matches!(op, Op::Bin(BinOp::Sub)) {
                let op_span = self.bump().span;
                let rhs = self.bracketed(|p| {
                    let e = p.expr()?;
                    p.expect(Tok::RParen)?;
                    Ok(e)
                })?;
                let span = open.to(self.prev_span());
                return Ok(self.section(op, op_span, None, Some(rhs), span));
            }
        }
        let e = self.bracketed(|p| {
            let e = p.expr()?;
            // `(x +)`: a left section.
            if let Some((op, _, _)) = p.op_at(p.pos) {
                if *p.peek_at(1) == Tok::RParen && !p.at_boundary() {
                    let op_span = p.bump().span;
                    p.bump();
                    let span = open.to(p.prev_span());
                    return Ok(p.section(op, op_span, Some(e), None, span));
                }
            }
            // `(a, b)`: a tuple.
            if *p.peek() == Tok::Comma {
                let mut parts = vec![e];
                while p.eat(Tok::Comma) {
                    parts.push(p.expr()?);
                }
                p.expect(Tok::RParen)?;
                let span = open.to(p.prev_span());
                let name = p.tuple_name(parts.len(), span)?;
                let mut tuple = p.mk(span, ExprKind::Ctor(name));
                for part in parts {
                    tuple = p.mk(span, ExprKind::App(Box::new(tuple), Box::new(part)));
                }
                return Ok(tuple);
            }
            p.expect(Tok::RParen)?;
            Ok(e)
        })?;
        let mut e = e;
        e.span = open.to(self.prev_span());
        Ok(e)
    }

    /// `(,)` for pairs, `(,,)` for triples, ...
    fn tuple_name(&mut self, n: usize, span: Span) -> PResult<String> {
        if n > MAX_TUPLE {
            return self.error_at(span, format!("tuples have at most {MAX_TUPLE} parts; use a record for more"));
        }
        Ok(tuple_name(n))
    }

    fn atom(&mut self) -> PResult<Expr> {
        if self.at_boundary() {
            return self.error("an expression");
        }
        let t = self.cur().clone();
        match t.tok {
            Tok::Int(n) => {
                self.bump();
                Ok(self.mk(t.span, ExprKind::Int(n, Self::lit())))
            }
            Tok::Float(x) => {
                self.bump();
                Ok(self.mk(t.span, ExprKind::Float(x)))
            }
            Tok::Str(s) => {
                self.bump();
                Ok(self.mk(t.span, ExprKind::Str(s.into())))
            }
            Tok::Char(c) => {
                self.bump();
                Ok(self.mk(t.span, ExprKind::Char(c)))
            }
            Tok::Lower(name) => {
                self.bump();
                Ok(self.mk(t.span, ExprKind::Var(name, Default::default())))
            }
            Tok::Upper(name) => {
                self.bump();
                Ok(self.mk(t.span, ExprKind::Ctor(name)))
            }
            Tok::LParen => {
                self.bump();
                self.paren(t.span)
            }
            Tok::LBracket => {
                self.bump();
                let items = self.bracketed(|p| {
                    let mut items = Vec::new();
                    if *p.peek() == Tok::RBracket {
                        p.bump();
                        return Ok(items);
                    }
                    loop {
                        items.push(p.expr()?);
                        if *p.peek() == Tok::Comma {
                            p.bump();
                        } else {
                            break;
                        }
                    }
                    p.expect(Tok::RBracket)?;
                    Ok(items)
                })?;
                let span = t.span.to(self.prev_span());
                Ok(self.mk(span, ExprKind::List(items)))
            }
            Tok::Underscore => self.error_at(t.span, "`_` can only be used in patterns"),
            _ => self.error("an expression"),
        }
    }
}
