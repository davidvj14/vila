//! The syntax tree the parser produces.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use super::span::Span;

/// The concrete type a whole-number literal ended up with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scalar {
    I32,
    U32,
    F32,
}

/// Set by the type checker. It lives on the node (not in a side table keyed by
/// id) so that values kept from an earlier compile still know their literals.
pub type LitType = Rc<Cell<Scalar>>;

/// The dictionaries a use of an overloaded name is applied to (one per class
/// constraint of its type), filled in by the type checker. Like `LitType`, it
/// lives on the node so values kept across recompiles still have it.
pub type Dicts = Rc<RefCell<Vec<Dict>>>;

/// Where a class dictionary comes from.
#[derive(Debug, Clone)]
pub enum Dict {
    /// An instance's, built from the dictionaries its context needs:
    /// `Show (Maybe a)` from the one for `Show a`.
    /// Then the dictionaries of the class's superclasses for the same type
    /// (`Eq (Maybe a)` inside `Ord (Maybe a)`).
    Inst(Rc<InstanceRt>, Vec<Dict>, Vec<Dict>),
    /// A dictionary parameter of the enclosing definition.
    Param(Rc<str>),
    /// The dictionary of the `n`th superclass, from inside another one:
    /// `Eq a` from a given `Ord a`.
    Super(Box<Dict>, usize),
}

/// What the evaluator needs to know about an instance: where each method's
/// implementation is (in class order).
#[derive(Debug)]
pub struct InstanceRt {
    /// `Shape Circle`, for messages.
    pub name: String,
    /// The global holding the method, and whether it's the class's default
    /// (which takes this dictionary) rather than the instance's own (which
    /// takes the dictionaries of the instance's context).
    pub methods: Vec<(Rc<str>, bool)>,
}

/// `Show a` in a context: the class and the type variable.
#[derive(Debug, Clone)]
pub struct Ctx {
    pub class: String,
    pub var: String,
    pub span: Span,
}

#[derive(Debug)]
pub struct Expr {
    pub span: Span,
    pub kind: ExprKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Concat,
    Cons,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

impl BinOp {
    pub fn symbol(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Concat => "++",
            BinOp::Cons => ":",
            BinOp::Eq => "==",
            BinOp::Ne => "/=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::And => "&&",
            BinOp::Or => "||",
        }
    }

    pub fn is_arith(self) -> bool {
        matches!(self, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div)
    }

    pub fn is_ordering(self) -> bool {
        matches!(self, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge)
    }
}

#[derive(Debug)]
pub enum ExprKind {
    Int(u64, LitType),
    Float(f64),
    Str(Rc<str>),
    Char(char),
    Var(String, Dicts),
    Ctor(String),
    App(Box<Expr>, Box<Expr>),
    Lam(Rc<Lambda>),
    /// `let ... in body`. The bindings may refer to each other (and themselves).
    Let(Rc<LetGroup>, Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    List(Vec<Expr>),
    /// `Camera { eye = ..., up = ... }`
    Record(String, Vec<FieldInit>),
    /// `cam { eye = ... }`
    Update(Box<Expr>, Vec<FieldInit>),
    /// `cam.eye`
    Field(Box<Expr>, String),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    /// `case`, functions defined by several equations, patterns in lambdas,
    /// guards and `where`: all of them become one of these.
    Match(Rc<Match>),
}

#[derive(Debug)]
pub struct Lambda {
    pub params: Vec<(String, Span)>,
    pub body: Expr,
}

#[derive(Debug)]
pub struct FieldInit {
    pub name: String,
    pub span: Span,
    pub value: Expr,
}

#[derive(Debug)]
pub struct Binding {
    pub name: String,
    pub span: Span,
    pub expr: Rc<Expr>,
    /// Hash of the definition's tokens (whitespace and comments excluded),
    /// used to keep values across recompiles. Only set for top-level ones.
    pub fingerprint: u64,
}

/// `name :: Type`
#[derive(Debug)]
pub struct Signature {
    pub name: String,
    pub span: Span,
    pub context: Vec<Ctx>,
    pub ty: TypeExpr,
}

/// The bindings of a `let` or `where`, with their optional signatures.
#[derive(Debug, Default)]
pub struct LetGroup {
    pub bindings: Vec<Binding>,
    pub sigs: Vec<Signature>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchKind {
    /// `case e of ...`
    Case,
    /// `f p1 p2 = ...`, possibly several equations.
    Function,
    /// `\(Vertex p _) -> ...`
    Lambda,
    /// `x | cond = ... | otherwise = ...`, or `x = ... where ...`.
    Guards,
}

#[derive(Debug)]
pub struct Match {
    pub kind: MatchKind,
    /// For error messages: the function's name, if any.
    pub name: Option<String>,
    pub span: Span,
    pub scrutinees: Vec<Expr>,
    pub alts: Vec<Alt>,
}

#[derive(Debug)]
pub struct Alt {
    pub span: Span,
    /// One pattern per scrutinee.
    pub pats: Vec<Pat>,
    pub wheres: Option<Rc<LetGroup>>,
    pub rhs: Rhs,
}

#[derive(Debug)]
pub enum Rhs {
    Plain(Expr),
    /// `| cond = e`: tried in order; if none holds, the next alternative is tried.
    Guarded(Vec<(Expr, Expr)>),
}

#[derive(Debug)]
pub struct Pat {
    pub span: Span,
    pub kind: PatKind,
}

#[derive(Debug)]
pub enum PatKind {
    Wild,
    Var(String),
    Int(i64, LitType),
    Float(f64),
    Str(Rc<str>),
    Char(char),
    /// `Just x`, `True`
    Ctor(String, Vec<Pat>),
    /// `Camera { eye = e, up }` (a bare field name binds a variable of that name).
    Record(String, Vec<(String, Span, Pat)>),
    /// `[a, b]`
    List(Vec<Pat>),
    /// `x : xs`
    Cons(Box<Pat>, Box<Pat>),
}

impl Pat {
    /// Variables the pattern binds, in order.
    pub fn vars<'a>(&'a self, out: &mut Vec<(&'a str, Span)>) {
        match &self.kind {
            PatKind::Var(n) => out.push((n, self.span)),
            PatKind::Wild | PatKind::Int(..) | PatKind::Float(_) | PatKind::Str(_) | PatKind::Char(_) => {}
            PatKind::Ctor(_, ps) | PatKind::List(ps) => ps.iter().for_each(|p| p.vars(out)),
            PatKind::Record(_, fs) => fs.iter().for_each(|(_, _, p)| p.vars(out)),
            PatKind::Cons(a, b) => {
                a.vars(out);
                b.vars(out);
            }
        }
    }
}

/// Types as written in the source, before the checker resolves the names.
#[derive(Debug, Clone)]
pub enum TypeExpr {
    Con(String, Vec<TypeExpr>, Span),
    Var(String, Span),
    List(Box<TypeExpr>, Span),
    Fun(Box<TypeExpr>, Box<TypeExpr>),
}

impl TypeExpr {
    pub fn span(&self) -> Span {
        match self {
            TypeExpr::Con(_, _, s) | TypeExpr::Var(_, s) | TypeExpr::List(_, s) => *s,
            TypeExpr::Fun(a, b) => a.span().to(b.span()),
        }
    }
}

#[derive(Debug)]
pub struct DataDecl {
    pub name: String,
    pub span: Span,
    pub params: Vec<String>,
    pub ctors: Vec<CtorDecl>,
    pub fingerprint: u64,
}

#[derive(Debug)]
pub struct CtorDecl {
    pub name: String,
    pub span: Span,
    pub fields: CtorFields,
}

#[derive(Debug)]
pub enum CtorFields {
    /// `Textured Image`
    Positional(Vec<TypeExpr>),
    /// `Camera { eye :: Vec3, ... }`
    Record(Vec<(String, Span, TypeExpr)>),
}

/// `type Color = Vec4`
#[derive(Debug)]
pub struct AliasDecl {
    pub name: String,
    pub span: Span,
    pub params: Vec<String>,
    pub ty: TypeExpr,
}

#[derive(Debug)]
pub enum Decl {
    Data(DataDecl),
    Alias(AliasDecl),
    /// `name :: Type`, or `primitive name :: Type` for a function implemented in Rust.
    Sig { name: String, span: Span, context: Vec<Ctx>, ty: TypeExpr, primitive: bool },
    Bind(Binding),
    Class(ClassDecl),
    Instance(InstanceDecl),
}

/// `class Shape a where area :: a -> F32 ...`
#[derive(Debug)]
pub struct ClassDecl {
    pub name: String,
    pub span: Span,
    pub var: String,
    /// `class (Eq a, Show a) => Ord a`: every instance of the class must be
    /// an instance of these too, and a given `Ord a` gives `Eq a`.
    pub supers: Vec<Ctx>,
    pub methods: Vec<Signature>,
    /// Default implementations: the method's name, and the binding, named
    /// as the global it becomes (see `default_name`).
    pub defaults: Vec<(String, Binding)>,
    pub fingerprint: u64,
}

/// `instance Show a => Show (Maybe a) where show m = ...`
#[derive(Debug)]
pub struct InstanceDecl {
    pub class: String,
    pub span: Span,
    pub context: Vec<Ctx>,
    pub ty: TypeExpr,
    /// The method's name, and its implementation named as the global it
    /// becomes (see `method_name`).
    pub methods: Vec<(String, Binding)>,
    pub fingerprint: u64,
}

/// The global an instance's method implementation is stored under.
pub fn method_name(class: &str, head: &str, method: &str) -> String {
    format!("%{class}.{head}.{method}")
}

/// The global a class's default method is stored under.
pub fn default_name(class: &str, method: &str) -> String {
    format!("%{class}.default.{method}")
}

/// The type constructor an instance is for, as written: `Maybe`, `[]`, `->`.
pub fn head_name(t: &TypeExpr) -> String {
    match t {
        TypeExpr::Con(n, _, _) => n.clone(),
        TypeExpr::List(..) => "[]".into(),
        TypeExpr::Fun(..) => "->".into(),
        TypeExpr::Var(v, _) => v.clone(),
    }
}
