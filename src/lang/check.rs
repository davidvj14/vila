//! Hindley–Milner type inference.
//!
//! This is Algorithm W's close cousin, Algorithm J: instead of returning and
//! composing substitutions, unification updates one mutable substitution
//! (`subst`). The inferred types are the same; it is just simpler in Rust.
//!
//! On top of plain HM, a few things are solved as *deferred constraints*,
//! because their answer depends on types that may only be known later:
//! * numeric literals: `2` may be `I32`, `U32` or `F32`; `2.5` must be `F32`.
//! * overloaded operators: `Vec3 * F32`, `Mat4 * Mat4`, `F32 + F32`, ...
//! * field access `x.eye`, when the type of `x` isn't known yet.
//!
//! * comparisons: `==` works on most types, `<` only on numbers and strings.
//!
//! Constraints are retried as types become known. Whatever is still open when
//! a definition is generalized (or at the end) gets a default: `F32` for
//! arithmetic, `I32` for whole-number literals.
//!
//! The checker also looks at every pattern match for missing and unreachable
//! cases (see `exhaust.rs`); those are warnings, not errors.
//!
//! Type classes are compiled to dictionary passing. A use of an overloaded
//! name (a method, or a function whose type has a context) creates a *wanted*
//! constraint, `Shape t`, tied to a slot on the `Var` node. When a top-level
//! definition is generalized, each wanted is solved: by an instance if `t` is
//! known (`Shape Circle`), or by a new dictionary parameter of the definition
//! if `t` is one of its type variables (it then has type `Shape a => ...`).
//! The evaluator applies each name to the dictionaries in its slot. Local
//! definitions never take dictionaries: a type variable with a class
//! constraint on it isn't generalized there, so the constraint moves out to
//! the top-level definition around it.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::ast::*;
use super::exhaust::{self, P};
use super::span::{Diagnostic, FileId, Span};
use super::types::{Printer, Scheme, TVar, Type};

/// A class constraint waiting for its dictionary.
struct Wanted {
    class: Rc<str>,
    ty: Type,
    span: Span,
    /// The name whose use needs it, for messages.
    name: String,
    /// Where the dictionary goes: slot `index` of a `Var` node's dictionaries.
    cell: Dicts,
    index: usize,
}

struct ClassInfo {
    /// The class's type variable in the method types.
    var: TVar,
    /// Methods in order, with their types and the variables quantified in them.
    methods: Vec<(String, Type, Vec<TVar>)>,
    defaults: Vec<String>,
    /// Superclasses, in the order the dictionary keeps them.
    supers: Vec<Rc<str>>,
}

struct InstInfo {
    /// `Shape (Box a)`, for messages.
    name: String,
    /// The head's type variables, and the head itself.
    params: Vec<TVar>,
    head: Type,
    /// `Show a =>`: the class, and which of `params` it's on.
    context: Vec<(Rc<str>, TVar)>,
    rt: Rc<InstanceRt>,
}

/// The type a definition must have: from a signature, or from its class for
/// an instance method.
#[derive(Clone)]
enum Ann<'a> {
    Written { ty: &'a TypeExpr, context: &'a [Ctx], span: Span },
    /// An instance's implementation of `method` (or the class's default, with
    /// `inst` None).
    Method { class: String, method: String, inst: Option<Rc<InstInfo>>, span: Span },
}

struct Expected {
    ty: Type,
    /// Variables that must stay distinct and general.
    rigid: Vec<Type>,
    /// Constraints the definition may assume (its dictionary parameters).
    givens: Vec<(Rc<str>, Type)>,
    span: Span,
    /// "the signature `f :: a -> a`", for messages.
    what: String,
}

enum Entail {
    Solved(Dict),
    /// Depends on a type that isn't known yet.
    Defer,
    Failed,
}

/// How a top-level group's constraints become dictionary parameters.
struct Givens {
    /// The group's generalized type variables.
    general: HashSet<TVar>,
    params: Vec<(Rc<str>, TVar, Rc<str>)>,
    /// Given by signatures: no parameter may be added.
    fixed: bool,
    /// The end of the program: nothing can be deferred any more.
    end: bool,
}

/// What the evaluator needs to know about a constructor.
#[derive(Debug)]
pub struct CtorShape {
    pub name: Rc<str>,
    /// Field names for record constructors; empty for positional ones.
    pub fields: Vec<Rc<str>>,
    pub arity: usize,
}

/// What incremental re-evaluation needs to know about a top-level definition.
#[derive(Debug)]
pub struct GlobalInfo {
    pub name: String,
    /// Other top-level definitions it refers to.
    pub deps: Vec<String>,
    /// Data types whose constructors it uses.
    pub data_types: Vec<String>,
    /// Its inferred type, printed.
    pub ty: String,
    /// Definitions in the same group refer to each other.
    pub group: usize,
    /// Classes whose methods it uses (their instances affect its value).
    pub classes: Vec<String>,
}

pub struct CheckOutput {
    pub ctors: HashMap<String, Rc<CtorShape>>,
    /// Inferred types of the user's top-level definitions, for the console.
    pub user_types: Vec<(String, String)>,
    /// Every top-level definition, dependencies first.
    pub globals: Vec<GlobalInfo>,
    /// For the editor: the type of each name in the user's program, where it
    /// appears (byte range, `name :: type`).
    pub hovers: Vec<(usize, usize, String)>,
    /// For completion: every top-level name and constructor, with its type.
    pub names: Vec<(String, String)>,
    /// The dictionary parameters of definitions with class constraints.
    pub dict_params: HashMap<String, Vec<Rc<str>>>,
    /// Class methods, with their position in the class's dictionary.
    pub methods: Vec<(String, usize)>,
}

/// Types every vertex field may have (they map onto wgpu vertex formats).
pub const VERTEX_FIELD_TYPES: &[&str] = &["F32", "I32", "U32", "Vec2", "Vec3", "Vec4"];
/// Types a field of a shader's uniform record may have.
pub const UNIFORM_FIELD_TYPES: &[&str] = &["F32", "I32", "U32", "Vec2", "Vec3", "Vec4", "Mat4"];

const BUILTIN_TYPES: &[(&str, usize)] = &[
    ("I32", 0),
    ("U32", 0),
    ("F32", 0),
    ("String", 0),
    ("Char", 0),
    ("Vec2", 0),
    ("Vec3", 0),
    ("Vec4", 0),
    ("Mat4", 0),
    ("Image", 0),
    ("DrawCall", 0),
    ("Shader", 0),
    ("Uniforms", 0),
    ("Mesh", 1),
    ("Solid", 0),
    ("Sketch", 0),
];

pub fn check(prelude: &[Decl], user: &[Decl], broken: &[String], diags: &mut Vec<Diagnostic>) -> CheckOutput {
    let mut c = Checker {
        subst: Vec::new(),
        lit_kind: HashMap::new(),
        diags,
        type_arity: BUILTIN_TYPES.iter().map(|(n, a)| (n.to_string(), *a)).collect(),
        datas: HashMap::new(),
        ctors: HashMap::new(),
        aliases: HashMap::new(),
        expanding: Vec::new(),
        field_owners: HashMap::new(),
        globals: HashMap::new(),
        locals: Vec::new(),
        pending: Vec::new(),
        literals: Vec::new(),
        mesh_sites: Vec::new(),
        uniform_sites: Vec::new(),
        instance_sites: Vec::new(),
        broken: broken.iter().cloned().collect(),
        shapes: HashMap::new(),
        occurrences: Vec::new(),
        classes: HashMap::new(),
        instances: HashMap::new(),
        method_of: HashMap::new(),
        wanted: Vec::new(),
        in_progress: HashSet::new(),
        group_uses: Vec::new(),
        dict_params: HashMap::new(),
        dict_counter: 0,
    };
    c.program(prelude, user)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LitKind {
    Int,
    Float,
}

struct DataDef {
    ctors: Vec<String>,
}

struct CtorDef {
    type_name: Rc<str>,
    /// The data type's parameters, as the variables used in `fields`.
    params: Vec<TVar>,
    fields: Vec<(Option<String>, Type)>,
}

enum Constraint {
    Bin { op: BinOp, a: Type, b: Type, r: Type, span: Span },
    Neg { a: Type, span: Span },
    /// `a == b`: anything but functions and GPU handles.
    Eq { a: Type, span: Span },
    /// `a < b`: numbers and strings.
    Ord { a: Type, span: Span },
    Field { rec: Type, field: String, ty: Type, span: Span },
    /// `a ++ b`: lists or strings (a list if nothing else says).
    Concat { a: Type, span: Span },
}

enum Progress {
    Done,
    Pending,
}

/// How a type looks right now, for operator resolution.
enum Shape {
    Named(Rc<str>),
    Var(TVar),
    Other,
}

struct Checker<'d> {
    subst: Vec<Option<Type>>,
    /// Variables that stand for a numeric literal (kept on the representative).
    lit_kind: HashMap<TVar, LitKind>,
    diags: &'d mut Vec<Diagnostic>,
    type_arity: HashMap<String, usize>,
    datas: HashMap<String, DataDef>,
    ctors: HashMap<String, Rc<CtorDef>>,
    aliases: HashMap<String, (Vec<String>, TypeExpr)>,
    /// Aliases being expanded right now, to catch `type A = [A]`.
    expanding: Vec<String>,
    field_owners: HashMap<String, Vec<String>>,
    globals: HashMap<String, Scheme>,
    locals: Vec<(String, Scheme)>,
    pending: Vec<Constraint>,
    /// Every numeric literal (in expressions and patterns); whole numbers carry
    /// the cell their final type is written to.
    literals: Vec<(Option<LitType>, Type, LitKind, Span)>,
    /// Each use of `mesh`, with the vertex type it was instantiated at.
    mesh_sites: Vec<(Type, Span)>,
    /// Each use of `uniforms`, with its argument type.
    uniform_sites: Vec<(Type, Span)>,
    /// Each use of `instanced`, with the instance record type.
    instance_sites: Vec<(Type, Span)>,
    broken: HashSet<String>,
    shapes: HashMap<String, Rc<CtorShape>>,
    /// Names in the user's program and their types, for hover.
    occurrences: Vec<(Span, String, Type, Vec<(Rc<str>, Type)>)>,
    classes: HashMap<String, ClassInfo>,
    /// By class and type constructor (`->` for functions).
    instances: HashMap<(String, String), Rc<InstInfo>>,
    /// Method name → class and position.
    method_of: HashMap<String, (String, usize)>,
    wanted: Vec<Wanted>,
    /// The top-level group being inferred: uses of its members inside it are
    /// monomorphic, and pass on the group's own dictionaries.
    in_progress: HashSet<String>,
    group_uses: Vec<Dicts>,
    dict_params: HashMap<String, Vec<Rc<str>>>,
    dict_counter: u32,
}

impl Checker<'_> {
    // ---- substitution ----------------------------------------------------

    fn fresh(&mut self) -> Type {
        self.subst.push(None);
        Type::Var(self.subst.len() as TVar - 1)
    }

    /// Follow variable bindings at the top of a type.
    fn prune(&self, t: &Type) -> Type {
        let mut t = t.clone();
        while let Type::Var(v) = t {
            match &self.subst[v as usize] {
                Some(next) => t = next.clone(),
                None => break,
            }
        }
        t
    }

    /// Apply the substitution everywhere in a type.
    fn zonk(&self, t: &Type) -> Type {
        match self.prune(t) {
            Type::Var(v) => Type::Var(v),
            Type::Con(n, args) => Type::Con(n, args.iter().map(|a| self.zonk(a)).collect()),
            Type::Fun(a, b) => Type::fun(self.zonk(&a), self.zonk(&b)),
        }
    }

    fn occurs(&self, v: TVar, t: &Type) -> bool {
        match self.prune(t) {
            Type::Var(w) => v == w,
            Type::Con(_, args) => args.iter().any(|a| self.occurs(v, a)),
            Type::Fun(a, b) => self.occurs(v, &a) || self.occurs(v, &b),
        }
    }

    fn bind(&mut self, v: TVar, t: Type) {
        // Literal-ness moves to the variable that now represents both.
        if let (Some(kind), Type::Var(w)) = (self.lit_kind.get(&v).copied(), &t) {
            let merged = match self.lit_kind.get(w) {
                Some(LitKind::Float) => LitKind::Float,
                _ => kind,
            };
            self.lit_kind.insert(*w, merged);
        }
        self.subst[v as usize] = Some(t);
    }

    fn unify_inner(&mut self, a: &Type, b: &Type) -> Result<(), ()> {
        let (a, b) = (self.prune(a), self.prune(b));
        match (a, b) {
            (Type::Var(x), Type::Var(y)) if x == y => Ok(()),
            (Type::Var(x), t) | (t, Type::Var(x)) => {
                if self.occurs(x, &t) {
                    return Err(());
                }
                self.bind(x, t);
                Ok(())
            }
            (Type::Con(n1, a1), Type::Con(n2, a2)) if n1 == n2 && a1.len() == a2.len() => {
                for (x, y) in a1.iter().zip(&a2) {
                    self.unify_inner(x, y)?;
                }
                Ok(())
            }
            (Type::Fun(a1, r1), Type::Fun(a2, r2)) => {
                self.unify_inner(&a1, &a2)?;
                self.unify_inner(&r1, &r2)
            }
            _ => Err(()),
        }
    }

    /// Unify, reporting `expected X, found Y` at `span` on failure.
    fn unify(&mut self, expected: &Type, actual: &Type, span: Span) -> bool {
        if self.unify_inner(expected, actual).is_ok() {
            return true;
        }
        let mut p = Printer::default();
        let (e, a) = (p.show(&self.zonk(expected)), p.show(&self.zonk(actual)));
        let msg = if self.occurs_somewhere(expected, actual) {
            format!("this would need an infinite type (`{e}` = `{a}`)")
        } else {
            format!("type mismatch: expected `{e}`, found `{a}`")
        };
        self.diags.push(Diagnostic::new(span, msg));
        false
    }

    fn occurs_somewhere(&self, a: &Type, b: &Type) -> bool {
        match (self.zonk(a), self.zonk(b)) {
            (Type::Var(v), t) | (t, Type::Var(v)) => !matches!(t, Type::Var(_)) && self.occurs(v, &t),
            _ => false,
        }
    }

    fn note_type(&mut self, span: Span, name: &str, t: &Type) {
        self.note_scheme(span, name, t, &[]);
    }

    fn note_scheme(&mut self, span: Span, name: &str, t: &Type, preds: &[(Rc<str>, Type)]) {
        if span.file == FileId::User && !name.starts_with('%') {
            self.occurrences.push((span, name.to_string(), t.clone(), preds.to_vec()));
        }
    }

    fn show_scheme(&self, s: &Scheme) -> String {
        let preds: Vec<(Rc<str>, Type)> = s.preds.iter().map(|(c, t)| (c.clone(), self.zonk(t))).collect();
        Printer::default().scheme(&preds, &self.zonk(&s.ty))
    }

    fn error(&mut self, span: Span, msg: impl Into<String>) {
        self.diags.push(Diagnostic::new(span, msg));
    }

    fn warn(&mut self, span: Span, msg: impl Into<String>) {
        self.diags.push(Diagnostic::warning(span, msg));
    }

    fn show(&self, t: &Type) -> String {
        Printer::default().show(&self.zonk(t))
    }

    // ---- schemes ---------------------------------------------------------

    fn instantiate(&mut self, s: &Scheme) -> Type {
        self.instantiate_preds(s).0
    }

    fn instantiate_preds(&mut self, s: &Scheme) -> (Type, Vec<(Rc<str>, Type)>) {
        if s.vars.is_empty() {
            return (s.ty.clone(), s.preds.clone());
        }
        let map: HashMap<TVar, Type> = s.vars.iter().map(|v| (*v, self.fresh())).collect();
        let preds = s.preds.iter().map(|(c, t)| (c.clone(), t.substitute(&map))).collect();
        (s.ty.substitute(&map), preds)
    }

    fn env_ftv(&self) -> HashSet<TVar> {
        let mut out = Vec::new();
        for s in self.globals.values().chain(self.locals.iter().map(|(_, s)| s)) {
            let mut vs = Vec::new();
            self.zonk(&s.ty).ftv(&mut vs);
            out.extend(vs.into_iter().filter(|v| !s.vars.contains(v)));
        }
        out.into_iter().collect()
    }

    /// Quantify over the variables not fixed by the environment. Non-functions
    /// stay monomorphic (like Haskell's monomorphism restriction), so that e.g.
    /// `h = 0.5` can still be resolved by how it is used later.
    fn generalize(&mut self, t: &Type, polymorphic: bool, local: bool) -> Scheme {
        if !polymorphic {
            return Scheme::mono(t.clone());
        }
        let mut env = self.env_ftv();
        if local {
            // Local definitions take no dictionaries: what a class constraint
            // is on stays fixed here and is solved further out.
            for w in &self.wanted {
                let mut vs = Vec::new();
                self.zonk(&w.ty).ftv(&mut vs);
                env.extend(vs);
            }
        }
        let mut vs = Vec::new();
        self.zonk(t).ftv(&mut vs);
        let candidates: HashSet<TVar> = vs.into_iter().filter(|v| !env.contains(v)).collect();
        self.apply_defaults(Some(&candidates));

        let ty = self.zonk(t);
        let mut vs = Vec::new();
        ty.ftv(&mut vs);
        Scheme::poly(vs.into_iter().filter(|v| !env.contains(v)).collect(), ty)
    }

    // ---- declarations ----------------------------------------------------

    fn program(&mut self, prelude: &[Decl], user: &[Decl]) -> CheckOutput {
        let all: Vec<(&Decl, bool)> =
            prelude.iter().map(|d| (d, false)).chain(user.iter().map(|d| (d, true))).collect();

        // 1. Type names first, so data types can refer to each other in any order.
        for (d, _) in &all {
            match d {
                Decl::Data(dd) => {
                    if self.type_arity.contains_key(&dd.name) || self.aliases.contains_key(&dd.name) {
                        self.error(dd.span, format!("the type `{}` is defined twice", dd.name));
                    } else {
                        self.type_arity.insert(dd.name.clone(), dd.params.len());
                    }
                }
                Decl::Alias(ad) => {
                    if self.type_arity.contains_key(&ad.name) || self.aliases.contains_key(&ad.name) {
                        self.error(ad.span, format!("the type `{}` is defined twice", ad.name));
                    } else {
                        self.aliases.insert(ad.name.clone(), (ad.params.clone(), ad.ty.clone()));
                    }
                }
                _ => {}
            }
        }
        // 2. Constructors and fields.
        for (d, _) in &all {
            if let Decl::Data(dd) = d {
                self.data_decl(dd);
            }
        }
        // 2b. Classes (their methods become globals), then instances.
        // A class comes after its superclasses, wherever it's written.
        let mut accepted_classes: HashSet<Span> = HashSet::new();
        let mut pending: Vec<&ClassDecl> =
            all.iter().filter_map(|(d, _)| if let Decl::Class(cd) = d { Some(cd) } else { None }).collect();
        while !pending.is_empty() {
            let waiting: HashSet<&str> = pending.iter().map(|cd| cd.name.as_str()).collect();
            // Ready when no superclass is still waiting (an unknown one is
            // reported by `class_decl`).
            let (now, later): (Vec<&ClassDecl>, Vec<&ClassDecl>) = pending
                .iter()
                .partition(|cd| cd.supers.iter().all(|s| s.class == cd.name || !waiting.contains(s.class.as_str())));
            if now.is_empty() {
                for cd in &later {
                    self.error(cd.span, format!("the superclasses of `{}` go round in a circle", cd.name));
                }
                break;
            }
            for cd in now {
                if self.class_decl(cd) {
                    accepted_classes.insert(cd.span);
                }
            }
            pending = later;
        }
        let mut accepted_instances: HashMap<Span, Rc<InstInfo>> = HashMap::new();
        for (d, _) in &all {
            if let Decl::Instance(id) = d {
                if let Some(info) = self.instance_decl(id) {
                    accepted_instances.insert(id.span, info);
                }
            }
        }
        // Every instance of a class with superclasses needs theirs too.
        for (d, _) in &all {
            if let Decl::Instance(id) = d {
                let Some(info) = accepted_instances.get(&id.span) else { continue };
                let key = match &info.head {
                    Type::Con(n, _) => n.to_string(),
                    _ => "->".to_string(),
                };
                for s in self.classes[&id.class].supers.clone() {
                    if !self.instances.contains_key(&(s.to_string(), key.clone())) {
                        let message = format!(
                            "`instance {}` needs an `instance {}` too, since `{s}` is a superclass of `{}`",
                            info.name,
                            Self::instance_family(&s, &key),
                            id.class
                        );
                        self.error(id.span, message);
                    }
                }
            }
        }
        // 3. Signatures: primitives get their scheme, others are checked against definitions.
        let mut annotations: HashMap<String, Ann> = HashMap::new();
        for (d, _) in &all {
            if let Decl::Sig { name, span, context, ty, primitive } = d {
                if *primitive {
                    if !context.is_empty() {
                        self.error(*span, "primitives can't have class constraints");
                    }
                    let mut vars = HashMap::new();
                    let t = self.convert(ty, &mut vars, true);
                    let mut vs = Vec::new();
                    t.ftv(&mut vs);
                    self.globals.insert(name.clone(), Scheme::poly(vs, t));
                } else if annotations.insert(name.clone(), Ann::Written { ty, context, span: *span }).is_some() {
                    self.error(*span, format!("`{name}` has two type signatures"));
                }
            }
        }
        // 4. Bindings, in dependency order. Instance methods and class
        //    defaults are bindings too, with the type their class gives them.
        let mut candidates: Vec<(&Binding, bool, Option<Ann>)> = Vec::new();
        for (d, is_user) in &all {
            match d {
                Decl::Bind(b) => candidates.push((b, *is_user, None)),
                Decl::Class(cd) if accepted_classes.contains(&cd.span) => {
                    for (m, b) in &cd.defaults {
                        if self.classes[&cd.name].methods.iter().any(|(n, ..)| n == m) {
                            let ann = Ann::Method { class: cd.name.clone(), method: m.clone(), inst: None, span: b.span };
                            candidates.push((b, *is_user, Some(ann)));
                        }
                    }
                }
                Decl::Instance(id) => {
                    let Some(info) = accepted_instances.get(&id.span) else { continue };
                    for (m, b) in &id.methods {
                        if self.classes[&id.class].methods.iter().any(|(n, ..)| n == m) {
                            let ann =
                                Ann::Method { class: id.class.clone(), method: m.clone(), inst: Some(info.clone()), span: b.span };
                            candidates.push((b, *is_user, Some(ann)));
                        }
                    }
                }
                _ => {}
            }
        }
        let mut bindings: Vec<(&Binding, bool)> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        for (b, is_user, ann) in candidates {
            if index.contains_key(&b.name) || self.globals.contains_key(&b.name) {
                // (Repeated instance methods were reported already.)
                if ann.is_none() {
                    self.error(b.span, format!("`{}` is defined twice", b.name));
                }
                continue;
            }
            index.insert(b.name.clone(), bindings.len());
            bindings.push((b, is_user));
            if let Some(ann) = ann {
                annotations.insert(b.name.clone(), ann);
            }
        }
        for (name, ann) in &annotations {
            if let Ann::Written { span, .. } = ann {
                if !index.contains_key(name) {
                    self.error(*span, format!("the type signature for `{name}` has no definition"));
                }
            }
        }

        let refs: Vec<Refs> = bindings
            .iter()
            .map(|(b, _)| {
                let mut r = Refs::default();
                collect_refs(&b.expr, &mut Vec::new(), &mut r);
                r
            })
            .collect();
        let deps: Vec<Vec<usize>> = refs
            .iter()
            .map(|r| {
                let mut ds: Vec<usize> = r.vars.iter().filter_map(|n| index.get(n).copied()).collect();
                ds.sort();
                ds
            })
            .collect();

        let groups = sccs(&deps);
        for group in &groups {
            let members: Vec<&Binding> = group.iter().map(|&i| bindings[i].0).collect();
            let schemes = self.infer_group(&members, &annotations, false);
            for (b, s) in members.iter().zip(schemes) {
                self.globals.insert(b.name.clone(), s);
            }
        }

        // 5. Settle everything that is still open.
        self.apply_defaults(None);
        let rest = std::mem::take(&mut self.wanted);
        let mut end = Givens { general: HashSet::new(), params: Vec::new(), fixed: true, end: true };
        for w in rest {
            self.resolve(w, &mut end);
        }
        let leftovers = std::mem::take(&mut self.pending);
        for c in leftovers {
            if let Constraint::Field { field, span, .. } = c {
                let what = if swizzle_type("Vec4", &field).is_some() && !self.field_owners.contains_key(&field) {
                    format!("can't tell which vector `.{field}` is taken from here; add a type signature")
                } else {
                    format!("can't tell which record type has the field `{field}` here; add a type signature")
                };
                self.error(span, what);
            }
        }
        self.write_literal_types();
        self.check_record_sites();
        self.check_scene(&bindings);

        let mut user_types = Vec::new();
        for (b, is_user) in &bindings {
            if *is_user && !b.name.starts_with('%') {
                if let Some(s) = self.globals.get(&b.name) {
                    user_types.push((b.name.clone(), self.show_scheme(s)));
                }
            }
        }
        let mut globals = Vec::new();
        for (g, group) in groups.iter().enumerate() {
            for &i in group {
                let b = bindings[i].0;
                let r = &refs[i];
                let mut deps: Vec<String> = r.vars.iter().filter(|n| index.contains_key(*n)).cloned().collect();
                deps.sort();
                let mut data_types: Vec<String> =
                    r.ctors.iter().filter_map(|c| self.ctors.get(c).map(|d| d.type_name.to_string())).collect();
                data_types.sort();
                data_types.dedup();
                let ty = self.globals.get(&b.name).map(|s| self.show_scheme(s)).unwrap_or_default();
                let mut classes: Vec<String> =
                    r.vars.iter().filter_map(|n| self.method_of.get(n).map(|(c, _)| c.clone())).collect();
                classes.sort();
                classes.dedup();
                globals.push(GlobalInfo { name: b.name.clone(), deps, data_types, ty, group: g, classes });
            }
        }
        let mut hovers: Vec<(usize, usize, String)> = std::mem::take(&mut self.occurrences)
            .into_iter()
            .map(|(span, name, t, preds)| {
                let s = Scheme { vars: Vec::new(), preds, ty: t };
                (span.start as usize, span.end as usize, format!("{name} :: {}", self.show_scheme(&s)))
            })
            .collect();
        hovers.sort();
        hovers.dedup();
        let mut names: Vec<(String, String)> = self
            .globals
            .iter()
            .filter(|(n, _)| !n.starts_with('%'))
            .map(|(n, s)| (n.clone(), self.show_scheme(s)))
            .collect();
        names.sort();
        let mut methods: Vec<(String, usize)> = self.method_of.iter().map(|(m, (_, i))| (m.clone(), *i)).collect();
        methods.sort();
        CheckOutput {
            ctors: std::mem::take(&mut self.shapes),
            user_types,
            globals,
            hovers,
            names,
            dict_params: std::mem::take(&mut self.dict_params),
            methods,
        }
    }

    // ---- classes ---------------------------------------------------------

    /// Returns whether the class was accepted.
    fn class_decl(&mut self, cd: &ClassDecl) -> bool {
        if self.classes.contains_key(&cd.name) {
            self.error(cd.span, format!("the class `{}` is defined twice", cd.name));
            return false;
        }
        if self.type_arity.contains_key(&cd.name) || self.aliases.contains_key(&cd.name) {
            self.error(cd.span, format!("`{}` is already the name of a type", cd.name));
            return false;
        }
        let mut supers: Vec<Rc<str>> = Vec::new();
        for s in &cd.supers {
            if !self.classes.contains_key(&s.class) {
                self.error(s.span, format!("unknown class `{}`", s.class));
            } else if s.class == cd.name || supers.iter().any(|x| **x == *s.class) {
                self.error(s.span, format!("`{}` is listed twice", s.class));
            } else {
                supers.push(s.class.as_str().into());
            }
        }
        let cv = self.fresh();
        let Type::Var(var) = cv else { unreachable!() };
        let class: Rc<str> = cd.name.as_str().into();
        let mut methods: Vec<(String, Type, Vec<TVar>)> = Vec::new();
        for sig in &cd.methods {
            if !sig.context.is_empty() {
                self.error(sig.span, "a method can't have constraints of its own; only the class's");
            }
            if self.globals.contains_key(&sig.name) || methods.iter().any(|(n, ..)| *n == sig.name) {
                self.error(sig.span, format!("`{}` is defined twice", sig.name));
                continue;
            }
            let mut vars = HashMap::from([(cd.var.clone(), cv.clone())]);
            let t = self.convert(&sig.ty, &mut vars, true);
            let mut vs = Vec::new();
            t.ftv(&mut vs);
            if !vs.contains(&var) {
                self.error(
                    sig.span,
                    format!("the type of `{}` must mention `{}`, or no instance could be picked for it", sig.name, cd.var),
                );
                continue;
            }
            let mut quantified = vec![var];
            quantified.extend(vs.into_iter().filter(|v| *v != var));
            let scheme = Scheme { vars: quantified.clone(), preds: vec![(class.clone(), cv.clone())], ty: t.clone() };
            self.note_scheme(sig.span, &sig.name, &t, &scheme.preds);
            self.globals.insert(sig.name.clone(), scheme);
            self.method_of.insert(sig.name.clone(), (cd.name.clone(), methods.len()));
            methods.push((sig.name.clone(), t, quantified));
        }
        let mut defaults = Vec::new();
        for (m, b) in &cd.defaults {
            if !methods.iter().any(|(n, ..)| n == m) {
                self.error(b.span, format!("`{m}` isn't a method of `{}`; declare its type in the class first", cd.name));
            } else if defaults.contains(m) {
                self.error(b.span, format!("`{m}` has two default definitions"));
            } else {
                defaults.push(m.clone());
            }
        }
        self.classes.insert(cd.name.clone(), ClassInfo { var, methods, defaults, supers });
        true
    }

    /// Register an instance; None if it can't be used.
    fn instance_decl(&mut self, id: &InstanceDecl) -> Option<Rc<InstInfo>> {
        let Some(class) = self.classes.get(&id.class) else {
            self.error(id.span, format!("unknown class `{}`", id.class));
            return None;
        };
        let class_methods: Vec<String> = class.methods.iter().map(|(n, ..)| n.clone()).collect();
        let class_defaults = class.defaults.clone();
        let mut vars = HashMap::new();
        let head = self.convert(&id.ty, &mut vars, true);
        let (key, args) = match &head {
            Type::Con(n, args) => (n.to_string(), args.clone()),
            Type::Fun(a, b) => ("->".to_string(), vec![(**a).clone(), (**b).clone()]),
            Type::Var(_) => {
                self.error(id.ty.span(), "an instance is for a type, like `instance Show Circle` or `instance Show (Maybe a)`");
                return None;
            }
        };
        let mut params = Vec::new();
        for a in &args {
            match a {
                Type::Var(v) if !params.contains(v) => params.push(*v),
                _ => {
                    self.error(
                        id.ty.span(),
                        "the type's arguments must be distinct type variables, like `(Maybe a)` or `(a, b)`",
                    );
                    return None;
                }
            }
        }
        let mut context = Vec::new();
        for c in &id.context {
            if !self.classes.contains_key(&c.class) {
                self.error(c.span, format!("unknown class `{}`", c.class));
                return None;
            }
            match vars.get(&c.var) {
                Some(Type::Var(v)) => context.push((Rc::from(c.class.as_str()), *v)),
                _ => {
                    self.error(c.span, format!("`{}` isn't a type variable of the instance's type", c.var));
                    return None;
                }
            }
        }
        let name = format!("{} {}", id.class, Printer::default().arg(&head));
        if self.instances.contains_key(&(id.class.clone(), key.clone())) {
            self.error(id.span, format!("there's already an `instance {}`", Self::instance_family(&id.class, &key)));
            return None;
        }
        let mut seen: Vec<&str> = Vec::new();
        for (m, b) in &id.methods {
            if !class_methods.contains(m) {
                self.error(b.span, format!("`{m}` isn't a method of `{}`", id.class));
            } else if seen.contains(&m.as_str()) {
                self.error(b.span, format!("`{m}` is defined twice in this instance"));
            }
            seen.push(m);
        }
        let head_name = head_name(&id.ty);
        let mut methods = Vec::new();
        for m in &class_methods {
            if id.methods.iter().any(|(n, _)| n == m) {
                methods.push((Rc::from(method_name(&id.class, &head_name, m)), false));
            } else if class_defaults.contains(m) {
                methods.push((Rc::from(default_name(&id.class, m)), true));
            } else {
                self.error(id.span, format!("`instance {name}` doesn't define `{m}`, and the class has no default for it"));
                methods.push((Rc::from(""), false));
            }
        }
        let rt = Rc::new(InstanceRt { name: name.clone(), methods });
        let info = Rc::new(InstInfo { name, params, head, context, rt });
        self.instances.insert((id.class.clone(), key), info.clone());
        Some(info)
    }

    /// `Show (Maybe a)` for messages about an instance by its key.
    fn instance_family(class: &str, key: &str) -> String {
        match key {
            "[]" => format!("{class} [a]"),
            "->" => format!("{class} (a -> b)"),
            k if k.starts_with('(') => {
                let parts: Vec<String> = (0..k.len() - 1).map(|i| ((b'a' + i as u8) as char).to_string()).collect();
                format!("{class} ({})", parts.join(", "))
            }
            k => format!("{class} {k}"),
        }
    }

    /// How to reach `to` from a dictionary of `from`: the superclass index
    /// at each step (empty if they're the same class), or None.
    fn super_path(&self, from: &str, to: &str) -> Option<Vec<usize>> {
        if from == to {
            return Some(Vec::new());
        }
        let info = self.classes.get(from)?;
        info.supers.iter().enumerate().find_map(|(i, s)| {
            self.super_path(s, to).map(|mut rest| {
                rest.insert(0, i);
                rest
            })
        })
    }

    fn dict_param(&mut self, class: &str) -> Rc<str> {
        self.dict_counter += 1;
        format!("%dict{}.{class}", self.dict_counter).into()
    }

    /// The type a definition must have, from its annotation.
    fn expected(&mut self, name: &str, ann: &Ann, local: bool) -> Expected {
        match ann {
            Ann::Written { ty, context, span } => {
                let mut vars = HashMap::new();
                let t = self.convert(ty, &mut vars, true);
                let mut givens = Vec::new();
                for c in context.iter() {
                    if !self.classes.contains_key(&c.class) {
                        self.error(c.span, format!("unknown class `{}`", c.class));
                    } else if local {
                        self.error(c.span, "local definitions can't have class constraints; move it to the top level");
                    } else {
                        match vars.get(&c.var) {
                            Some(v) => givens.push((Rc::from(c.class.as_str()), v.clone())),
                            None => self.error(c.span, format!("`{}` doesn't appear in the type", c.var)),
                        }
                    }
                }
                let written = Printer::default().scheme(&givens, &t);
                Expected {
                    ty: t,
                    rigid: vars.into_values().collect(),
                    givens,
                    span: *span,
                    what: format!("the signature `{name}` :: `{written}`"),
                }
            }
            Ann::Method { class, method, inst, span } => {
                let info = &self.classes[class];
                let cv = info.var;
                let (_, mty, mvars) = info.methods.iter().find(|(n, ..)| n == method).unwrap().clone();
                let mut map: HashMap<TVar, Type> = HashMap::new();
                let mut rigid = Vec::new();
                for v in mvars.iter().filter(|v| **v != cv) {
                    let f = self.fresh();
                    rigid.push(f.clone());
                    map.insert(*v, f);
                }
                let class_rc: Rc<str> = class.as_str().into();
                let (givens, what) = match inst {
                    Some(inst) => {
                        let pmap: HashMap<TVar, Type> = inst.params.iter().map(|p| (*p, self.fresh())).collect();
                        rigid.extend(pmap.values().cloned());
                        map.insert(cv, inst.head.substitute(&pmap));
                        let givens = inst.context.iter().map(|(c, p)| (c.clone(), pmap[p].clone())).collect();
                        (givens, format!("`{method}` in `instance {}`", inst.name))
                    }
                    None => {
                        let a = self.fresh();
                        rigid.push(a.clone());
                        map.insert(cv, a.clone());
                        (vec![(class_rc, a)], format!("the default `{method}` of `{class}`"))
                    }
                };
                let ty = mty.substitute(&map);
                let shown = Printer::default().show(&ty);
                Expected { ty, rigid, givens, span: *span, what: format!("{what}, of type `{shown}`,") }
            }
        }
    }

    /// Solve a wanted constraint, or keep it for later.
    fn resolve(&mut self, w: Wanted, g: &mut Givens) {
        let (class, ty) = (w.class.clone(), w.ty.clone());
        match self.entail(&class, &ty, &w, g) {
            Entail::Solved(d) => w.cell.borrow_mut()[w.index] = d,
            Entail::Defer => self.wanted.push(w),
            Entail::Failed => {}
        }
    }

    fn entail(&mut self, class: &Rc<str>, ty: &Type, w: &Wanted, g: &mut Givens) -> Entail {
        match self.zonk(ty) {
            Type::Var(v) => {
                if let Some((_, _, n)) = g.params.iter().find(|(c, pv, _)| c == class && *pv == v) {
                    return Entail::Solved(Dict::Param(n.clone()));
                }
                // From inside a given dictionary of a subclass.
                let from_super = g.params.iter().filter(|(_, pv, _)| *pv == v).find_map(|(c, _, n)| {
                    self.super_path(c, class).map(|path| {
                        path.into_iter().fold(Dict::Param(n.clone()), |d, i| Dict::Super(Box::new(d), i))
                    })
                });
                if let Some(d) = from_super {
                    return Entail::Solved(d);
                }
                if g.general.contains(&v) {
                    if g.fixed {
                        let whole = self.show(&w.ty);
                        self.error(
                            w.span,
                            format!(
                                "`{}` needs `{class}` for the type variable in `{whole}`, but the signature doesn't say so; add the constraint to it",
                                w.name
                            ),
                        );
                        return Entail::Failed;
                    }
                    let n = self.dict_param(class);
                    g.params.push((class.clone(), v, n.clone()));
                    return Entail::Solved(Dict::Param(n));
                }
                if g.end {
                    self.error(
                        w.span,
                        format!("can't tell which `{class}` instance `{}` should use here; add a type signature", w.name),
                    );
                    return Entail::Failed;
                }
                Entail::Defer
            }
            t => {
                let key = match &t {
                    Type::Con(n, _) => n.to_string(),
                    _ => "->".to_string(),
                };
                let Some(inst) = self.instances.get(&(class.to_string(), key)).cloned() else {
                    let shown = Printer::default().arg(&t);
                    self.error(w.span, format!("there's no `instance {class} {shown}`, which `{}` needs here", w.name));
                    return Entail::Failed;
                };
                let map: HashMap<TVar, Type> = inst.params.iter().map(|p| (*p, self.fresh())).collect();
                let head = inst.head.substitute(&map);
                let _ = self.unify_inner(&head, &t);
                let mut subs = Vec::new();
                let mut defer = false;
                for (c, p) in &inst.context {
                    match self.entail(c, &map[p], w, g) {
                        Entail::Solved(d) => subs.push(d),
                        Entail::Defer => defer = true,
                        Entail::Failed => return Entail::Failed,
                    }
                }
                if defer {
                    return Entail::Defer;
                }
                let mut supers = Vec::new();
                for s in self.classes[&**class].supers.clone() {
                    match self.entail(&s, &t, w, g) {
                        Entail::Solved(d) => supers.push(d),
                        Entail::Defer => return Entail::Defer,
                        Entail::Failed => return Entail::Failed,
                    }
                }
                Entail::Solved(Dict::Inst(inst.rt.clone(), subs, supers))
            }
        }
    }

    fn data_decl(&mut self, dd: &DataDecl) {
        let mut vars: HashMap<String, Type> = HashMap::new();
        let mut params = Vec::new();
        for p in &dd.params {
            let t = self.fresh();
            if let Type::Var(v) = t {
                params.push(v);
            }
            vars.insert(p.clone(), t);
        }
        let result = Type::Con(dd.name.as_str().into(), params.iter().map(|v| Type::Var(*v)).collect());
        let mut ctor_names = Vec::new();

        for cd in &dd.ctors {
            if self.ctors.contains_key(&cd.name) {
                self.error(cd.span, format!("the constructor `{}` is defined twice", cd.name));
                continue;
            }
            let mut fields: Vec<(Option<String>, Type)> = Vec::new();
            match &cd.fields {
                CtorFields::Positional(ts) => {
                    for te in ts {
                        let t = self.convert(te, &mut vars, false);
                        fields.push((None, t));
                    }
                }
                CtorFields::Record(fs) => {
                    for (fname, fspan, te) in fs {
                        if fields.iter().any(|(n, _)| n.as_deref() == Some(fname)) {
                            self.error(*fspan, format!("the field `{fname}` appears twice"));
                            continue;
                        }
                        let t = self.convert(te, &mut vars, false);
                        fields.push((Some(fname.clone()), t));
                        let owners = self.field_owners.entry(fname.clone()).or_default();
                        if !owners.contains(&dd.name) {
                            owners.push(dd.name.clone());
                        }
                    }
                }
            }
            // The constructor is also a curried function of its fields.
            let fn_ty = fields.iter().rev().fold(result.clone(), |acc, (_, t)| Type::fun(t.clone(), acc));
            self.globals.insert(cd.name.clone(), Scheme::poly(params.clone(), fn_ty));
            self.shapes.insert(
                cd.name.clone(),
                Rc::new(CtorShape {
                    name: cd.name.as_str().into(),
                    fields: fields.iter().filter_map(|(n, _)| n.as_deref().map(Rc::from)).collect(),
                    arity: fields.len(),
                }),
            );
            self.ctors.insert(
                cd.name.clone(),
                Rc::new(CtorDef { type_name: dd.name.as_str().into(), params: params.clone(), fields }),
            );
            ctor_names.push(cd.name.clone());
        }
        self.datas.insert(dd.name.clone(), DataDef { ctors: ctor_names });
    }

    /// Resolve a written type. `new_vars` allows introducing type variables.
    fn convert(&mut self, te: &TypeExpr, vars: &mut HashMap<String, Type>, new_vars: bool) -> Type {
        match te {
            TypeExpr::Con(name, args, span) => {
                if let Some((params, body)) = self.aliases.get(name).cloned() {
                    if self.expanding.contains(name) {
                        self.error(*span, format!("the type alias `{name}` refers to itself"));
                        return self.fresh();
                    }
                    if params.len() != args.len() {
                        self.error(*span, format!("`{name}` takes {} type argument(s), but got {}", params.len(), args.len()));
                        return self.fresh();
                    }
                    let mut inner: HashMap<String, Type> = HashMap::new();
                    for (p, a) in params.iter().zip(args) {
                        let t = self.convert(a, vars, new_vars);
                        inner.insert(p.clone(), t);
                    }
                    self.expanding.push(name.clone());
                    let t = self.convert(&body, &mut inner, false);
                    self.expanding.pop();
                    return t;
                }
                let Some(&arity) = self.type_arity.get(name) else {
                    self.error(*span, format!("unknown type `{name}`"));
                    return self.fresh();
                };
                if arity != args.len() {
                    self.error(*span, format!("`{name}` takes {arity} type argument(s), but got {}", args.len()));
                    return self.fresh();
                }
                let args = args.iter().map(|a| self.convert(a, vars, new_vars)).collect();
                Type::Con(name.as_str().into(), args)
            }
            TypeExpr::Var(name, span) => {
                if let Some(t) = vars.get(name) {
                    return t.clone();
                }
                if !new_vars {
                    self.error(*span, format!("the type variable `{name}` isn't a parameter of this type"));
                }
                let t = self.fresh();
                vars.insert(name.clone(), t.clone());
                t
            }
            TypeExpr::List(t, _) => Type::list(self.convert(t, vars, new_vars)),
            TypeExpr::Fun(a, b) => {
                let a = self.convert(a, vars, new_vars);
                Type::fun(a, self.convert(b, vars, new_vars))
            }
        }
    }

    /// Infer a group of mutually recursive bindings together, top-level
    /// (`local == false`) or in a `let`/`where`. Returns their schemes; the
    /// caller puts them in scope.
    fn infer_group(&mut self, members: &[&Binding], annotations: &HashMap<String, Ann>, local: bool) -> Vec<Scheme> {
        let base = self.locals.len();
        let wanted_start = self.wanted.len();
        let mut tys = Vec::new();
        let mut expected: Vec<Option<Expected>> = Vec::new();
        for b in members {
            let t = self.fresh();
            if local {
                self.locals.push((b.name.clone(), Scheme::mono(t.clone())));
            } else {
                self.globals.insert(b.name.clone(), Scheme::mono(t.clone()));
            }
            if let Some(ann) = annotations.get(&b.name) {
                let e = self.expected(&b.name, ann, local);
                self.unify(&e.ty, &t, e.span);
                expected.push(Some(e));
            } else {
                expected.push(None);
            }
            tys.push(t);
        }
        let outer_progress = if local {
            None
        } else {
            Some(std::mem::replace(&mut self.in_progress, members.iter().map(|b| b.name.clone()).collect()))
        };
        for (b, t) in members.iter().zip(&tys) {
            let bt = self.infer_against(&b.expr, t);
            self.unify(t, &bt, b.expr.span);
        }
        if let Some(p) = outer_progress {
            self.in_progress = p;
        }
        if local {
            self.locals.truncate(base);
        } else {
            for b in members {
                self.globals.remove(&b.name);
            }
        }
        let mut schemes = Vec::new();
        for (k, b) in members.iter().enumerate() {
            let polymorphic = matches!(b.expr.kind, ExprKind::Lam(_)) || expected[k].is_some();
            let scheme = self.generalize(&tys[k], polymorphic, local);

            // A signature may not claim more generality than the definition has:
            // each of its type variables must still be a distinct, free variable.
            if let Some(e) = &expected[k] {
                let mut seen = HashSet::new();
                let ok = e.rigid.iter().all(|t| match self.zonk(t) {
                    Type::Var(v) => seen.insert(v) && scheme.vars.contains(&v),
                    _ => false,
                });
                if !ok {
                    let inferred = Printer::default().show(&scheme.ty);
                    self.error(e.span, format!("{} is more general than the definition, which has type `{inferred}`", e.what));
                }
            }
            schemes.push(scheme);
        }
        if !local {
            self.solve_group(members, &mut schemes, &expected, wanted_start);
        }
        for (b, s) in members.iter().zip(&schemes) {
            self.note_scheme(b.span, &b.name, &s.ty, &s.preds);
        }
        schemes
    }

    /// After a top-level group is generalized: give each of its class
    /// constraints a dictionary, from an instance or a new parameter.
    fn solve_group(&mut self, members: &[&Binding], schemes: &mut [Scheme], expected: &[Option<Expected>], wanted_start: usize) {
        let general: HashSet<TVar> = schemes.iter().flat_map(|s| s.vars.iter().copied()).collect();
        let mut params: Vec<(Rc<str>, TVar, Rc<str>)> = Vec::new();
        for e in expected.iter().flatten() {
            for (c, t) in &e.givens {
                if let Type::Var(v) = self.zonk(t) {
                    if !params.iter().any(|(pc, pv, _)| pc == c && *pv == v) {
                        let n = self.dict_param(c);
                        params.push((c.clone(), v, n));
                    }
                }
            }
        }
        let fixed = expected.iter().any(|e| e.is_some());
        let mut g = Givens { general, params, fixed, end: false };
        let wanted: Vec<Wanted> = self.wanted.drain(wanted_start..).collect();
        for w in wanted {
            self.resolve(w, &mut g);
        }
        // Uses of the group's own members inside it pass its dictionaries on.
        let dicts: Vec<Dict> = g.params.iter().map(|(_, _, n)| Dict::Param(n.clone())).collect();
        for cell in std::mem::take(&mut self.group_uses) {
            *cell.borrow_mut() = dicts.clone();
        }
        if g.params.is_empty() {
            return;
        }
        let preds: Vec<(Rc<str>, Type)> = g.params.iter().map(|(c, v, _)| (c.clone(), Type::Var(*v))).collect();
        let names: Vec<Rc<str>> = g.params.iter().map(|(_, _, n)| n.clone()).collect();
        for (b, s) in members.iter().zip(schemes.iter_mut()) {
            s.preds = preds.clone();
            self.dict_params.insert(b.name.clone(), names.clone());
        }
    }

    /// Put the bindings of a `let`/`where` in scope (as locals), returning how
    /// many were pushed. They may refer to each other in any order.
    fn local_group(&mut self, group: &LetGroup) -> usize {
        let mut index: HashMap<&str, usize> = HashMap::new();
        let mut unique: Vec<&Binding> = Vec::new();
        for b in &group.bindings {
            if index.contains_key(b.name.as_str()) {
                self.error(b.span, format!("`{}` is defined twice", b.name));
                continue;
            }
            index.insert(&b.name, unique.len());
            unique.push(b);
        }
        let mut annotations: HashMap<String, Ann> = HashMap::new();
        for s in &group.sigs {
            if !index.contains_key(s.name.as_str()) {
                self.error(s.span, format!("the type signature for `{}` has no definition here", s.name));
            } else if annotations.insert(s.name.clone(), Ann::Written { ty: &s.ty, context: &s.context, span: s.span }).is_some() {
                self.error(s.span, format!("`{}` has two type signatures", s.name));
            }
        }
        let deps: Vec<Vec<usize>> = unique
            .iter()
            .map(|b| {
                let mut r = Refs::default();
                collect_refs(&b.expr, &mut Vec::new(), &mut r);
                let mut ds: Vec<usize> = r.vars.iter().filter_map(|n| index.get(n.as_str()).copied()).collect();
                ds.sort();
                ds
            })
            .collect();
        for scc in sccs(&deps) {
            let members: Vec<&Binding> = scc.iter().map(|&i| unique[i]).collect();
            let schemes = self.infer_group(&members, &annotations, true);
            for (b, s) in members.iter().zip(schemes) {
                self.locals.push((b.name.clone(), s));
            }
        }
        unique.len()
    }

    // ---- expressions -----------------------------------------------------

    fn lookup(&self, name: &str) -> Option<(Scheme, bool)> {
        if let Some((_, s)) = self.locals.iter().rev().find(|(n, _)| n == name) {
            return Some((s.clone(), true));
        }
        self.globals.get(name).map(|s| (s.clone(), false))
    }

    fn infer(&mut self, e: &Expr) -> Type {
        match &e.kind {
            ExprKind::Int(_, cell) => self.literal(Some(cell.clone()), LitKind::Int, e.span),
            ExprKind::Float(_) => self.literal(None, LitKind::Float, e.span),
            ExprKind::Str(_) => Type::con("String"),
            ExprKind::Char(_) => Type::con("Char"),
            ExprKind::Var(name, cell) => match self.lookup(name) {
                Some((s, is_local)) => {
                    let (t, preds) = self.instantiate_preds(&s);
                    if !preds.is_empty() {
                        *cell.borrow_mut() = vec![Dict::Param("".into()); preds.len()];
                        for (index, (class, ty)) in preds.into_iter().enumerate() {
                            let name = name.clone();
                            self.wanted.push(Wanted { class, ty, span: e.span, name, cell: cell.clone(), index });
                        }
                    } else if !is_local && self.in_progress.contains(name) {
                        self.group_uses.push(cell.clone());
                    }
                    if name == "mesh" && !is_local {
                        if let Some(v) = mesh_vertex_type(&t) {
                            self.mesh_sites.push((v, e.span));
                        }
                    }
                    if name == "uniforms" && !is_local {
                        if let Type::Fun(arg, _) = &t {
                            self.uniform_sites.push(((**arg).clone(), e.span));
                        }
                    }
                    if name == "instanced" && !is_local {
                        if let Type::Fun(arg, _) = &t {
                            if let Type::Con(_, args) = &**arg {
                                self.instance_sites.push((args[0].clone(), e.span));
                            }
                        }
                    }
                    self.note_type(e.span, name, &t);
                    t
                }
                None => {
                    if !self.broken.contains(name) {
                        self.error(e.span, format!("unknown name `{name}`"));
                    }
                    self.fresh()
                }
            },
            ExprKind::Ctor(name) => match self.globals.get(name).cloned() {
                Some(s) => {
                    let t = self.instantiate(&s);
                    self.note_type(e.span, name, &t);
                    t
                }
                None => {
                    self.error(e.span, format!("unknown constructor `{name}`"));
                    self.fresh()
                }
            },
            ExprKind::App(f, x) => {
                let tf = self.infer(f);
                let tx = self.infer(x);
                match self.prune(&tf) {
                    Type::Fun(param, ret) => {
                        self.unify(&param, &tx, x.span);
                        *ret
                    }
                    Type::Var(_) => {
                        let r = self.fresh();
                        self.unify(&tf, &Type::fun(tx, r.clone()), f.span);
                        r
                    }
                    other => {
                        let shown = self.show(&other);
                        self.error(f.span, format!("this has type `{shown}`, which is not a function (too many arguments?)"));
                        self.fresh()
                    }
                }
            }
            ExprKind::Lam(lam) => {
                self.distinct_params(lam);
                let mut param_tys = Vec::new();
                for (p, span) in &lam.params {
                    let t = self.fresh();
                    self.note_type(*span, p, &t);
                    self.locals.push((p.clone(), Scheme::mono(t.clone())));
                    param_tys.push(t);
                }
                let body = self.infer(&lam.body);
                self.locals.truncate(self.locals.len() - lam.params.len());
                param_tys.into_iter().rev().fold(body, |acc, p| Type::fun(p, acc))
            }
            ExprKind::Let(group, body) => {
                let base = self.locals.len();
                self.local_group(group);
                let t = self.infer(body);
                self.locals.truncate(base);
                t
            }
            ExprKind::If(c, a, b) => {
                let tc = self.infer(c);
                self.unify(&Type::con("Bool"), &tc, c.span);
                let ta = self.infer(a);
                let tb = self.infer(b);
                self.unify(&ta, &tb, b.span);
                ta
            }
            ExprKind::Match(m) => self.infer_match(m),
            ExprKind::Bin(BinOp::Cons, a, b) => {
                let ta = self.infer(a);
                let tb = self.infer(b);
                let l = Type::list(ta);
                self.unify(&l, &tb, b.span);
                l
            }
            ExprKind::Bin(BinOp::And | BinOp::Or, a, b) => {
                let bool_t = Type::con("Bool");
                let ta = self.infer(a);
                self.unify(&bool_t, &ta, a.span);
                let tb = self.infer(b);
                self.unify(&bool_t, &tb, b.span);
                bool_t
            }
            ExprKind::Bin(op, a, b) if op.is_ordering() || matches!(op, BinOp::Eq | BinOp::Ne) => {
                // Comparisons: both sides alike, the result a Bool.
                let ta = self.infer(a);
                let tb = self.infer(b);
                self.unify(&ta, &tb, b.span);
                let c = if op.is_ordering() {
                    Constraint::Ord { a: ta, span: e.span }
                } else {
                    Constraint::Eq { a: ta, span: e.span }
                };
                self.constrain(c);
                Type::con("Bool")
            }
            ExprKind::Bin(BinOp::Concat, a, b) => {
                let ta = self.infer(a);
                let tb = self.infer(b);
                self.unify(&ta, &tb, b.span);
                self.constrain(Constraint::Concat { a: ta.clone(), span: e.span });
                ta
            }
            ExprKind::Bin(op, a, b) => {
                let ta = self.infer(a);
                let tb = self.infer(b);
                let r = self.fresh();
                self.constrain(Constraint::Bin { op: *op, a: ta, b: tb, r: r.clone(), span: e.span });
                r
            }
            ExprKind::Neg(a) => {
                let ta = self.infer(a);
                self.constrain(Constraint::Neg { a: ta.clone(), span: e.span });
                ta
            }
            ExprKind::List(items) => {
                let elem = self.fresh();
                for item in items {
                    let t = self.infer(item);
                    self.unify(&elem, &t, item.span);
                }
                Type::list(elem)
            }
            ExprKind::Record(cname, inits) => self.record(e, cname, inits),
            ExprKind::Update(base, inits) => {
                let tb = self.infer(base);
                let Some(first) = inits.first() else { return tb };
                let Some((tname, args)) = self.record_type_for(&tb, &first.name, first.span) else {
                    for init in inits {
                        self.infer(&init.value);
                    }
                    return tb;
                };
                for init in inits {
                    let tv = self.infer(&init.value);
                    match self.field_type(&tname, &args, &init.name) {
                        Some(ft) => {
                            self.unify(&ft, &tv, init.value.span);
                        }
                        None => self.error(init.span, format!("`{tname}` has no field `{}`", init.name)),
                    }
                }
                tb
            }
            ExprKind::Field(base, field) => {
                let rec = self.infer(base);
                let ty = self.fresh();
                self.constrain(Constraint::Field { rec, field: field.clone(), ty: ty.clone(), span: e.span });
                ty
            }
        }
    }

    /// Like `infer`, but a lambda's parameters take their types from `expected`
    /// when it is already known (from a signature), so the body sees them.
    fn infer_against(&mut self, e: &Expr, expected: &Type) -> Type {
        let ExprKind::Lam(lam) = &e.kind else { return self.infer(e) };
        self.distinct_params(lam);
        let mut rest = expected.clone();
        let mut param_tys = Vec::new();
        for (p, span) in &lam.params {
            let t = match self.prune(&rest) {
                Type::Fun(a, r) => {
                    rest = *r;
                    *a
                }
                _ => self.fresh(),
            };
            self.note_type(*span, p, &t);
            self.locals.push((p.clone(), Scheme::mono(t.clone())));
            param_tys.push(t);
        }
        let body = self.infer(&lam.body);
        self.locals.truncate(self.locals.len() - lam.params.len());
        param_tys.into_iter().rev().fold(body, |acc, p| Type::fun(p, acc))
    }

    fn distinct_params(&mut self, lam: &Lambda) {
        for (i, (name, span)) in lam.params.iter().enumerate() {
            if lam.params[..i].iter().any(|(n, _)| n == name) {
                self.error(*span, format!("`{name}` appears twice in this pattern"));
            }
        }
    }

    fn literal(&mut self, cell: Option<LitType>, kind: LitKind, span: Span) -> Type {
        let t = self.fresh();
        if let Type::Var(v) = t {
            self.lit_kind.insert(v, kind);
        }
        self.literals.push((cell, t.clone(), kind, span));
        t
    }

    // ---- pattern matching ----------------------------------------------

    fn infer_match(&mut self, m: &Match) -> Type {
        let scrutinee_tys: Vec<Type> = m.scrutinees.iter().map(|s| self.infer(s)).collect();
        let result = self.fresh();
        for alt in &m.alts {
            let base = self.locals.len();
            let mut vars = Vec::new();
            alt.pats.iter().for_each(|p| p.vars(&mut vars));
            for (i, (name, span)) in vars.iter().enumerate() {
                if vars[..i].iter().any(|(n, _)| n == name) {
                    self.error(*span, format!("`{name}` appears twice in this pattern"));
                }
            }
            for (p, t) in alt.pats.iter().zip(&scrutinee_tys) {
                let pt = self.infer_pat(p);
                self.unify(t, &pt, p.span);
            }
            if let Some(w) = &alt.wheres {
                self.local_group(w);
            }
            match &alt.rhs {
                Rhs::Plain(e) => {
                    let te = self.infer(e);
                    self.unify(&result, &te, e.span);
                }
                Rhs::Guarded(guards) => {
                    for (g, e) in guards {
                        let tg = self.infer(g);
                        self.unify(&Type::con("Bool"), &tg, g.span);
                        let te = self.infer(e);
                        self.unify(&result, &te, e.span);
                    }
                }
            }
            self.locals.truncate(base);
        }
        self.check_coverage(m);
        result
    }

    /// The type a pattern matches; its variables are pushed as locals.
    fn infer_pat(&mut self, p: &Pat) -> Type {
        match &p.kind {
            PatKind::Wild => self.fresh(),
            PatKind::Var(name) => {
                let t = self.fresh();
                self.note_type(p.span, name, &t);
                self.locals.push((name.clone(), Scheme::mono(t.clone())));
                t
            }
            PatKind::Int(_, cell) => self.literal(Some(cell.clone()), LitKind::Int, p.span),
            PatKind::Float(_) => self.literal(None, LitKind::Float, p.span),
            PatKind::Str(_) => Type::con("String"),
            PatKind::Char(_) => Type::con("Char"),
            PatKind::Ctor(name, args) => {
                let Some(def) = self.ctors.get(name).cloned() else {
                    self.error(p.span, format!("unknown constructor `{name}`"));
                    args.iter().for_each(|a| {
                        self.infer_pat(a);
                    });
                    return self.fresh();
                };
                if args.len() != def.fields.len() {
                    self.error(
                        p.span,
                        format!("`{name}` has {} field(s), but the pattern gives {}", def.fields.len(), args.len()),
                    );
                }
                let map: HashMap<TVar, Type> = def.params.iter().map(|v| (*v, self.fresh())).collect();
                for (arg, (_, ft)) in args.iter().zip(&def.fields) {
                    let at = self.infer_pat(arg);
                    self.unify(&ft.substitute(&map), &at, arg.span);
                }
                for arg in args.iter().skip(def.fields.len()) {
                    self.infer_pat(arg);
                }
                Type::Con(def.type_name.clone(), def.params.iter().map(|v| map[v].clone()).collect())
            }
            PatKind::Record(name, fields) => {
                let Some(def) = self.ctors.get(name).cloned() else {
                    self.error(p.span, format!("unknown constructor `{name}`"));
                    return self.fresh();
                };
                let map: HashMap<TVar, Type> = def.params.iter().map(|v| (*v, self.fresh())).collect();
                for (fname, fspan, fp) in fields {
                    let at = self.infer_pat(fp);
                    match def.fields.iter().find(|(n, _)| n.as_deref() == Some(fname.as_str())) {
                        Some((_, ft)) => {
                            self.unify(&ft.substitute(&map), &at, fp.span);
                        }
                        None => self.error(*fspan, format!("`{name}` has no field `{fname}`")),
                    }
                }
                Type::Con(def.type_name.clone(), def.params.iter().map(|v| map[v].clone()).collect())
            }
            PatKind::List(items) => {
                let elem = self.fresh();
                for item in items {
                    let t = self.infer_pat(item);
                    self.unify(&elem, &t, item.span);
                }
                Type::list(elem)
            }
            PatKind::Cons(head, tail) => {
                let th = self.infer_pat(head);
                let tt = self.infer_pat(tail);
                let l = Type::list(th);
                self.unify(&l, &tt, tail.span);
                l
            }
        }
    }

    /// Patterns in the form the coverage check works on.
    fn lower_pat(&self, p: &Pat) -> P {
        match &p.kind {
            PatKind::Wild | PatKind::Var(_) => P::Wild,
            PatKind::Int(n, _) => P::Lit(n.to_string()),
            PatKind::Float(x) => P::Lit(format!("{x:?}")),
            PatKind::Str(s) => P::Lit(format!("{s:?}")),
            PatKind::Char(c) => P::Lit(format!("{c:?}")),
            PatKind::Ctor(name, args) => {
                let arity = self.ctors.get(name).map_or(args.len(), |d| d.fields.len());
                let mut sub: Vec<P> = args.iter().take(arity).map(|a| self.lower_pat(a)).collect();
                sub.resize(arity, P::Wild);
                P::Ctor(name.as_str().into(), sub)
            }
            PatKind::Record(name, fields) => {
                let Some(def) = self.ctors.get(name) else { return P::Wild };
                let sub = def
                    .fields
                    .iter()
                    .map(|(fname, _)| {
                        fields
                            .iter()
                            .find(|(n, _, _)| Some(n) == fname.as_ref())
                            .map_or(P::Wild, |(_, _, fp)| self.lower_pat(fp))
                    })
                    .collect();
                P::Ctor(name.as_str().into(), sub)
            }
            PatKind::List(items) => items
                .iter()
                .rev()
                .fold(P::Ctor("[]".into(), Vec::new()), |tail, item| P::Ctor(":".into(), vec![self.lower_pat(item), tail])),
            PatKind::Cons(h, t) => P::Ctor(":".into(), vec![self.lower_pat(h), self.lower_pat(t)]),
        }
    }

    fn universe(&self, ctor: &str) -> Option<Vec<(Rc<str>, usize)>> {
        if ctor == "[]" || ctor == ":" {
            return Some(vec![("[]".into(), 0), (":".into(), 2)]);
        }
        let def = self.ctors.get(ctor)?;
        let data = self.datas.get(&*def.type_name)?;
        Some(data.ctors.iter().map(|c| (Rc::from(c.as_str()), self.ctors[c].fields.len())).collect())
    }

    /// Warn about alternatives that can never match and values no alternative handles.
    fn check_coverage(&mut self, m: &Match) {
        let rows: Vec<Vec<P>> = m.alts.iter().map(|a| a.pats.iter().map(|p| self.lower_pat(p)).collect()).collect();
        let mut seen: Vec<Vec<P>> = Vec::new();
        let mut warnings = Vec::new();
        {
            let universe = |c: &str| self.universe(c);
            for (alt, row) in m.alts.iter().zip(&rows) {
                if !m.scrutinees.is_empty() && exhaust::useful(&seen, row, &universe).is_none() {
                    let what = if m.kind == MatchKind::Case { "alternative" } else { "equation" };
                    warnings.push((alt.span, format!("this {what} is never used: the ones above already match everything it does")));
                }
                // An alternative whose guards may all fail doesn't cover anything.
                let unconditional = match &alt.rhs {
                    Rhs::Plain(_) => true,
                    Rhs::Guarded(gs) => gs.iter().any(|(g, _)| is_trivially_true(g)),
                };
                if unconditional {
                    seen.push(row.clone());
                }
            }
            let wild = vec![P::Wild; m.scrutinees.len()];
            if let Some(w) = exhaust::useful(&seen, &wild, &universe) {
                let all_wild = w.iter().all(|p| matches!(p, P::Wild));
                let name = m.name.as_deref().unwrap_or("this definition");
                let msg = match m.kind {
                    _ if all_wild && m.alts.iter().any(|a| matches!(a.rhs, Rhs::Guarded(_))) => {
                        format!("the guards of `{name}` can all be false; add `| otherwise = ...`")
                    }
                    MatchKind::Case if all_wild => "this `case` doesn't handle every value; add a `_ -> ...` alternative".to_string(),
                    MatchKind::Case => format!("this `case` doesn't handle `{}`", exhaust::show(&w[0])),
                    MatchKind::Function => {
                        let args: Vec<String> = w.iter().map(exhaust::atomic).collect();
                        format!("`{name}` has no equation for `{name} {}`", args.join(" "))
                    }
                    MatchKind::Lambda => {
                        let args: Vec<String> = w.iter().map(exhaust::atomic).collect();
                        format!("this lambda doesn't match `{}`", args.join(" "))
                    }
                    MatchKind::Guards => format!("the guards of `{name}` can all be false; add `| otherwise = ...`"),
                };
                warnings.push((m.span, msg));
            }
        }
        for (span, msg) in warnings {
            self.warn(span, msg);
        }
    }

    fn record(&mut self, e: &Expr, cname: &str, inits: &[FieldInit]) -> Type {
        let Some(def) = self.ctors.get(cname).cloned() else {
            self.error(e.span, format!("unknown constructor `{cname}`"));
            inits.iter().for_each(|i| {
                self.infer(&i.value);
            });
            return self.fresh();
        };
        if def.fields.iter().any(|(n, _)| n.is_none()) {
            self.error(e.span, format!("`{cname}` has no named fields; write `{cname} arg1 arg2 ...` instead"));
            return self.fresh();
        }
        let map: HashMap<TVar, Type> = def.params.iter().map(|v| (*v, self.fresh())).collect();
        let result = Type::Con(def.type_name.clone(), def.params.iter().map(|v| map[v].clone()).collect());

        let mut seen: HashSet<&str> = HashSet::new();
        for init in inits {
            let tv = self.infer(&init.value);
            match def.fields.iter().find(|(n, _)| n.as_deref() == Some(init.name.as_str())) {
                Some((_, ft)) => {
                    if !seen.insert(&init.name) {
                        self.error(init.span, format!("the field `{}` is given twice", init.name));
                    }
                    let ft = ft.substitute(&map);
                    self.unify(&ft, &tv, init.value.span);
                }
                None => self.error(init.span, format!("`{cname}` has no field `{}`", init.name)),
            }
        }
        let missing: Vec<String> = def
            .fields
            .iter()
            .filter_map(|(n, _)| n.clone())
            .filter(|n| !seen.contains(n.as_str()))
            .map(|n| format!("`{n}`"))
            .collect();
        if !missing.is_empty() {
            self.error(e.span, format!("`{cname}` is missing {}", missing.join(", ")));
        }
        result
    }

    /// The field's type in `type_name args`, if the type has such a field.
    fn field_type(&self, type_name: &str, args: &[Type], field: &str) -> Option<Type> {
        let data = self.datas.get(type_name)?;
        for cname in &data.ctors {
            let def = &self.ctors[cname];
            if let Some((_, ft)) = def.fields.iter().find(|(n, _)| n.as_deref() == Some(field)) {
                let map: HashMap<TVar, Type> = def.params.iter().copied().zip(args.iter().cloned()).collect();
                return Some(ft.substitute(&map));
            }
        }
        None
    }

    /// Work out which record type `t` is, using `field` as a hint when `t` is
    /// still unknown. Reports an error and returns None if it can't.
    fn record_type_for(&mut self, t: &Type, field: &str, span: Span) -> Option<(String, Vec<Type>)> {
        match self.prune(t) {
            Type::Con(name, args) => Some((name.to_string(), args)),
            Type::Var(_) => {
                let owners = self.field_owners.get(field).cloned().unwrap_or_default();
                match owners.as_slice() {
                    [only] => {
                        let inst = self.fresh_instance(only);
                        self.unify(&inst, t, span);
                        match inst {
                            Type::Con(name, args) => Some((name.to_string(), args)),
                            _ => None,
                        }
                    }
                    [] => {
                        self.error(span, format!("no record type has a field named `{field}`"));
                        None
                    }
                    _ => {
                        self.error(span, format!("several record types have a field `{field}`; add a type signature"));
                        None
                    }
                }
            }
            other => {
                let shown = self.show(&other);
                self.error(span, format!("`{shown}` is not a record"));
                None
            }
        }
    }

    fn fresh_instance(&mut self, type_name: &str) -> Type {
        let arity = self.type_arity.get(type_name).copied().unwrap_or(0);
        let args = (0..arity).map(|_| self.fresh()).collect();
        Type::Con(type_name.into(), args)
    }

    // ---- deferred constraints ------------------------------------------

    fn constrain(&mut self, c: Constraint) {
        if let Progress::Pending = self.try_solve(&c) {
            self.pending.push(c);
        }
    }

    fn shape(&self, t: &Type) -> Shape {
        match self.prune(t) {
            Type::Var(v) => Shape::Var(v),
            Type::Con(n, args) if args.is_empty() => Shape::Named(n),
            _ => Shape::Other,
        }
    }

    fn try_solve(&mut self, c: &Constraint) -> Progress {
        match c {
            Constraint::Bin { op, a, b, r, span } => self.solve_bin(*op, a, b, r, *span),
            Constraint::Concat { a, span } => match self.prune(a) {
                Type::Var(_) => Progress::Pending,
                Type::Con(n, _) if &*n == "String" || &*n == "[]" => Progress::Done,
                other => {
                    let shown = self.show(&other);
                    self.error(*span, format!("`++` joins lists or strings, not `{shown}`"));
                    Progress::Done
                }
            },
            Constraint::Neg { a, span } => match self.shape(a) {
                Shape::Named(n) if matches!(&*n, "I32" | "F32" | "Vec2" | "Vec3" | "Vec4") => Progress::Done,
                Shape::Var(_) => Progress::Pending,
                _ => {
                    let shown = self.show(a);
                    self.error(*span, format!("can't negate a value of type `{shown}`"));
                    Progress::Done
                }
            },
            Constraint::Eq { a, span } => match self.prune(a) {
                Type::Var(_) => Progress::Pending,
                Type::Fun(..) => {
                    self.error(*span, "functions can't be compared with `==`");
                    Progress::Done
                }
                Type::Con(n, _) if matches!(&*n, "Mesh" | "DrawCall" | "Shader" | "Uniforms" | "Solid" | "Sketch") => {
                    self.error(*span, format!("values of type `{n}` can't be compared"));
                    Progress::Done
                }
                Type::Con(..) => Progress::Done,
            },
            Constraint::Ord { a, span } => match self.shape(a) {
                Shape::Named(n) if is_scalar(&n) || &*n == "String" || &*n == "Char" => Progress::Done,
                Shape::Var(_) => Progress::Pending,
                _ => {
                    let shown = self.show(a);
                    self.error(*span, format!("`<`, `<=`, `>` and `>=` work on numbers, characters and strings, not `{shown}`"));
                    Progress::Done
                }
            },
            Constraint::Field { rec, field, ty, span } => match self.prune(rec) {
                Type::Con(name, _) if is_vector(&name) => {
                    match swizzle_type(&name, field) {
                        Some(t) => {
                            self.unify(&Type::con(t), ty, *span);
                        }
                        None => self.error(*span, format!("`{name}` has no component `{field}`")),
                    }
                    Progress::Done
                }
                Type::Con(name, args) => {
                    match self.field_type(&name, &args, field) {
                        Some(ft) => {
                            self.unify(&ft, ty, *span);
                        }
                        None => self.error(*span, format!("`{name}` has no field `{field}`")),
                    }
                    Progress::Done
                }
                Type::Var(_) => {
                    let owners = self.field_owners.get(field).map_or(0, |o| o.len());
                    if owners == 1 {
                        self.record_type_for(rec, field, *span);
                        self.try_solve(c)
                    } else if owners == 0 && swizzle_type("Vec4", field).is_some() {
                        // `.x`, `.xyz`: a vector component, once we know which vector.
                        Progress::Pending
                    } else if owners == 0 {
                        self.error(*span, format!("no record type has a field named `{field}`"));
                        Progress::Done
                    } else {
                        Progress::Pending
                    }
                }
                other => {
                    let shown = self.show(&other);
                    self.error(*span, format!("`{shown}` is not a record, so it has no field `{field}`"));
                    Progress::Done
                }
            },
        }
    }

    fn solve_bin(&mut self, op: BinOp, a: &Type, b: &Type, r: &Type, span: Span) -> Progress {
        match (self.shape(a), self.shape(b)) {
            (Shape::Named(x), Shape::Named(y)) => {
                match bin_result(op, &x, &y) {
                    Some(res) => {
                        self.unify(r, &Type::con(res), span);
                    }
                    None => self.error(span, format!("can't use `{}` on `{x}` and `{y}`", op.symbol())),
                }
                Progress::Done
            }
            (Shape::Named(x), Shape::Var(v)) => self.solve_half(op, a, b, r, span, &x, v),
            (Shape::Var(v), Shape::Named(y)) => self.solve_half(op, a, b, r, span, &y, v),
            (Shape::Var(_), Shape::Var(_)) => match self.shape(r) {
                // Scalar results only come from two operands of that same type.
                Shape::Named(n) if is_scalar(&n) => {
                    self.unify(a, r, span);
                    self.unify(b, r, span);
                    self.solve_bin(op, a, b, r, span)
                }
                _ => Progress::Pending,
            },
            _ => {
                let (ta, tb) = (self.show(a), self.show(b));
                self.error(span, format!("can't use `{}` on `{ta}` and `{tb}`", op.symbol()));
                Progress::Done
            }
        }
    }

    /// One operand is known (`known`), the other is the variable `v`.
    fn solve_half(&mut self, op: BinOp, a: &Type, b: &Type, r: &Type, span: Span, known: &str, v: TVar) -> Progress {
        let var = Type::Var(v);
        if self.lit_kind.contains_key(&v) {
            // `vec * 2.0`, `0.5 * t`: a literal next to a vector or matrix is its scalar.
            let scalar = if is_scalar(known) { known.to_string() } else { "F32".to_string() };
            self.unify(&Type::con(&scalar), &var, span);
            return self.solve_bin(op, a, b, r, span);
        }
        // `x * s` and `s * x` with `s :: F32` may scale a vector, and so may
        // `x / s`: wait until `x` is known (it defaults to F32 otherwise).
        let var_is_a = matches!(self.prune(a), Type::Var(w) if w == v);
        let may_scale = known == "F32" && (op == BinOp::Mul || (op == BinOp::Div && var_is_a));
        let alike = matches!(op, BinOp::Add | BinOp::Sub) && (is_scalar(known) || is_vector(known));
        if (is_scalar(known) && !may_scale) || alike {
            // `x + 1.0`, `p + v` with unknown x, p: both sides must be alike.
            self.unify(&Type::con(known), &var, span);
            return self.solve_bin(op, a, b, r, span);
        }
        Progress::Pending
    }

    fn solve_pending(&mut self) {
        loop {
            let mut progress = false;
            for c in std::mem::take(&mut self.pending) {
                match self.try_solve(&c) {
                    Progress::Done => progress = true,
                    Progress::Pending => self.pending.push(c),
                }
            }
            if !progress {
                return;
            }
        }
    }

    fn open_vars(&self, ts: &[&Type]) -> Vec<TVar> {
        ts.iter()
            .filter_map(|t| match self.prune(t) {
                Type::Var(v) => Some(v),
                _ => None,
            })
            .collect()
    }

    /// Give defaults to constraints and literals involving `only` (or all, if None).
    fn apply_defaults(&mut self, only: Option<&HashSet<TVar>>) {
        let in_scope = |v: &TVar| only.is_none_or(|s| s.contains(v));
        loop {
            self.solve_pending();

            // `++` on something still unknown joins lists.
            let open_concat = self.pending.iter().find_map(|c| match c {
                // A number literal becomes a number first (and is then
                // reported as not joinable).
                Constraint::Concat { a, span } => match self.prune(a) {
                    Type::Var(v) if in_scope(&v) && !self.lit_kind.contains_key(&v) => Some((v, *span)),
                    _ => None,
                },
                _ => None,
            });
            if let Some((v, span)) = open_concat {
                let elem = self.fresh();
                self.unify(&Type::list(elem), &Type::Var(v), span);
                continue;
            }

            // Arithmetic on unknown types defaults to F32, unless it's all
            // whole-number literals (`2 + 3`), which become I32 below.
            let mut target = None;
            for c in &self.pending {
                // Whether it's whole-number arithmetic depends on the operands;
                // the result just follows them.
                let (vars, operands) = match c {
                    Constraint::Bin { a, b, r, .. } => (self.open_vars(&[a, b, r]), self.open_vars(&[a, b])),
                    Constraint::Neg { a, .. } | Constraint::Ord { a, .. } => (self.open_vars(&[a]), self.open_vars(&[a])),
                    Constraint::Field { .. } | Constraint::Eq { .. } | Constraint::Concat { .. } => continue,
                };
                if !vars.iter().any(in_scope) {
                    continue;
                }
                let all_int_literals = !operands.is_empty()
                    && operands.iter().all(|v| self.lit_kind.get(v) == Some(&LitKind::Int));
                if !all_int_literals {
                    target = Some(vars);
                    break;
                }
            }
            if let Some(vars) = target {
                let span = Span::new(FileId::User, 0, 0);
                for v in vars {
                    self.unify(&Type::con("F32"), &Type::Var(v), span);
                }
                continue;
            }

            let mut changed = false;
            for (_, t, kind, span) in self.literals.clone() {
                if let Type::Var(v) = self.prune(&t) {
                    if in_scope(&v) {
                        let default = if kind == LitKind::Int { "I32" } else { "F32" };
                        self.unify(&Type::con(default), &t, span);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // ---- final checks --------------------------------------------------

    fn write_literal_types(&mut self) {
        for (cell, t, kind, span) in self.literals.clone() {
            let ty = self.zonk(&t);
            let scalar = match (&ty, kind) {
                (Type::Con(n, a), _) if a.is_empty() && &**n == "F32" => Some(Scalar::F32),
                (Type::Con(n, a), LitKind::Int) if a.is_empty() && &**n == "I32" => Some(Scalar::I32),
                (Type::Con(n, a), LitKind::Int) if a.is_empty() && &**n == "U32" => Some(Scalar::U32),
                _ => None,
            };
            match scalar {
                Some(s) => {
                    if let Some(cell) = cell {
                        cell.set(s);
                    }
                }
                None if matches!(ty, Type::Var(_)) => {}
                None => {
                    let what = if kind == LitKind::Int { "a whole number" } else { "a decimal number" };
                    let shown = self.show(&ty);
                    self.error(span, format!("{what} can't have type `{shown}`"));
                }
            }
        }
    }

    /// Vertices (for `mesh`) and shader parameters (for `uniforms`) must be
    /// records whose fields the GPU understands.
    fn check_record_sites(&mut self) {
        let sites = std::mem::take(&mut self.mesh_sites)
            .into_iter()
            .map(|(t, s)| (t, s, 0))
            .chain(std::mem::take(&mut self.uniform_sites).into_iter().map(|(t, s)| (t, s, 1)))
            .chain(std::mem::take(&mut self.instance_sites).into_iter().map(|(t, s)| (t, s, 2)));
        for (t, span, kind) in sites.collect::<Vec<_>>() {
            let (func, what, example, allowed, place) = match kind {
                0 => ("mesh", "vertices", "data Vertex = Vertex { position :: Vec3 }", VERTEX_FIELD_TYPES, "a vertex buffer"),
                1 => ("uniforms", "a record", "data Light = Light { direction :: Vec3 }", UNIFORM_FIELD_TYPES, "a uniform buffer"),
                _ => ("instanced", "records", "data Instance = Instance { offset :: Vec3 }", UNIFORM_FIELD_TYPES, "an instance buffer"),
            };
            let t = self.zonk(&t);
            let Type::Con(name, _) = &t else {
                if !matches!(t, Type::Var(_)) {
                    let shown = self.show(&t);
                    self.error(span, format!("`{func}` needs {what} that are records (like `{example}`), found `{shown}`"));
                }
                continue;
            };
            let ctor = self.datas.get(&**name).and_then(|d| match d.ctors.as_slice() {
                [only] => self.ctors.get(only).cloned(),
                _ => None,
            });
            let Some(ctor) = ctor.filter(|c| c.fields.iter().all(|(n, _)| n.is_some()) && !c.fields.is_empty()) else {
                let shown = self.show(&t);
                self.error(span, format!("`{func}` needs {what} that are records (like `{example}`), found `{shown}`"));
                continue;
            };
            for (fname, ft) in &ctor.fields {
                let ok = matches!(self.zonk(ft), Type::Con(n, a) if a.is_empty() && allowed.contains(&&*n));
                if !ok {
                    let shown = self.show(ft);
                    self.error(
                        span,
                        format!(
                            "field `{}` of `{name}` has type `{shown}`, which can't go in {place} (allowed: {})",
                            fname.as_deref().unwrap_or("?"),
                            allowed.join(", ")
                        ),
                    );
                }
            }
        }
    }

    /// A program draws a `scene`, models a `part`, or both.
    fn check_scene(&mut self, bindings: &[(&Binding, bool)]) {
        let entries = [
            ("scene", Type::fun(Type::con("Frame"), Type::list(Type::con("DrawCall")))),
            ("part", Type::con("Solid")),
        ];
        let mut found = false;
        for (name, expected) in entries {
            if let Some((b, _)) = bindings.iter().find(|(b, is_user)| *is_user && b.name == name) {
                found = true;
                let s = self.globals[&b.name].clone();
                let t = self.instantiate(&s);
                self.unify(&expected, &t, b.span);
            }
        }
        if !found {
            self.error(
                Span::new(FileId::User, 0, 0),
                "define `scene :: Frame -> [DrawCall]` to draw something, or `part :: Solid` to model a part",
            );
        }
    }
}

fn is_scalar(n: &str) -> bool {
    matches!(n, "I32" | "U32" | "F32")
}

fn is_vector(n: &str) -> bool {
    matches!(n, "Vec2" | "Vec3" | "Vec4")
}

/// `v.x` is an F32, `v.xy` a Vec2, `v.zyx` a Vec3, ... (components must exist in `vec`).
pub fn swizzle_type(vec: &str, field: &str) -> Option<&'static str> {
    let size = match vec {
        "Vec2" => 2,
        "Vec3" => 3,
        "Vec4" => 4,
        _ => return None,
    };
    let ok = field.chars().all(|c| "xyzw"[..size].contains(c));
    match (ok, field.len()) {
        (true, 1) => Some("F32"),
        (true, 2) => Some("Vec2"),
        (true, 3) => Some("Vec3"),
        (true, 4) => Some("Vec4"),
        _ => None,
    }
}

/// The built-in operator table.
fn bin_result(op: BinOp, x: &str, y: &str) -> Option<&'static str> {
    let same = |n: &str| -> Option<&'static str> {
        ["I32", "U32", "F32", "Vec2", "Vec3", "Vec4"].into_iter().find(|s| *s == n)
    };
    match (x, y) {
        (a, b) if a == b && (is_scalar(a) || is_vector(a)) => same(a),
        (v, "F32") if is_vector(v) && matches!(op, BinOp::Mul | BinOp::Div) => same(v),
        ("F32", v) if is_vector(v) && op == BinOp::Mul => same(v),
        ("Mat4", "Mat4") if op == BinOp::Mul => Some("Mat4"),
        ("Mat4", "Vec4") if op == BinOp::Mul => Some("Vec4"),
        _ => None,
    }
}

/// `mesh :: Topology -> [v] -> [U32] -> Mesh v`: pull out `v`.
fn mesh_vertex_type(t: &Type) -> Option<Type> {
    let Type::Fun(_, rest) = t else { return None };
    let Type::Fun(list, _) = &**rest else { return None };
    match &**list {
        Type::Con(n, args) if &**n == "[]" => args.first().cloned(),
        _ => None,
    }
}

/// `otherwise` and `True` guards always hold.
fn is_trivially_true(e: &Expr) -> bool {
    matches!(&e.kind, ExprKind::Var(n, _) if n == "otherwise") || matches!(&e.kind, ExprKind::Ctor(n) if n == "True")
}

/// The names an expression refers to without binding them itself, and the
/// constructors it uses.
#[derive(Default)]
struct Refs {
    vars: HashSet<String>,
    ctors: HashSet<String>,
}

fn collect_refs(e: &Expr, bound: &mut Vec<String>, out: &mut Refs) {
    match &e.kind {
        ExprKind::Var(n, _) => {
            if !bound.contains(n) {
                out.vars.insert(n.clone());
            }
        }
        ExprKind::Ctor(c) => {
            out.ctors.insert(c.clone());
        }
        ExprKind::Int(..) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Char(_) => {}
        ExprKind::App(a, b) | ExprKind::Bin(_, a, b) => {
            collect_refs(a, bound, out);
            collect_refs(b, bound, out);
        }
        ExprKind::If(c, a, b) => {
            collect_refs(c, bound, out);
            collect_refs(a, bound, out);
            collect_refs(b, bound, out);
        }
        ExprKind::Lam(lam) => {
            let n = bound.len();
            bound.extend(lam.params.iter().map(|(p, _)| p.clone()));
            collect_refs(&lam.body, bound, out);
            bound.truncate(n);
        }
        ExprKind::Let(group, body) => {
            let n = bound.len();
            group_refs(group, bound, out);
            collect_refs(body, bound, out);
            bound.truncate(n);
        }
        ExprKind::Match(m) => {
            m.scrutinees.iter().for_each(|s| collect_refs(s, bound, out));
            for alt in &m.alts {
                let n = bound.len();
                for p in &alt.pats {
                    pat_refs(p, bound, out);
                }
                if let Some(w) = &alt.wheres {
                    group_refs(w, bound, out);
                }
                match &alt.rhs {
                    Rhs::Plain(e) => collect_refs(e, bound, out),
                    Rhs::Guarded(gs) => {
                        for (g, e) in gs {
                            collect_refs(g, bound, out);
                            collect_refs(e, bound, out);
                        }
                    }
                }
                bound.truncate(n);
            }
        }
        ExprKind::Neg(a) | ExprKind::Field(a, _) => collect_refs(a, bound, out),
        ExprKind::List(items) => items.iter().for_each(|i| collect_refs(i, bound, out)),
        ExprKind::Record(c, inits) => {
            out.ctors.insert(c.clone());
            inits.iter().for_each(|i| collect_refs(&i.value, bound, out));
        }
        ExprKind::Update(base, inits) => {
            collect_refs(base, bound, out);
            inits.iter().for_each(|i| collect_refs(&i.value, bound, out));
        }
    }
}

/// Bind a group's names (they're all in scope in each other), then visit them.
fn group_refs(group: &LetGroup, bound: &mut Vec<String>, out: &mut Refs) {
    bound.extend(group.bindings.iter().map(|b| b.name.clone()));
    for b in &group.bindings {
        collect_refs(&b.expr, bound, out);
    }
}

fn pat_refs(p: &Pat, bound: &mut Vec<String>, out: &mut Refs) {
    let mut vars = Vec::new();
    p.vars(&mut vars);
    bound.extend(vars.into_iter().map(|(n, _)| n.to_string()));
    fn ctors(p: &Pat, out: &mut Refs) {
        match &p.kind {
            PatKind::Ctor(c, args) => {
                out.ctors.insert(c.clone());
                args.iter().for_each(|a| ctors(a, out));
            }
            PatKind::Record(c, fields) => {
                out.ctors.insert(c.clone());
                fields.iter().for_each(|(_, _, fp)| ctors(fp, out));
            }
            PatKind::List(items) => items.iter().for_each(|i| ctors(i, out)),
            PatKind::Cons(a, b) => {
                ctors(a, out);
                ctors(b, out);
            }
            _ => {}
        }
    }
    ctors(p, out);
}

/// Tarjan's algorithm. Each group comes after the groups it depends on.
fn sccs(deps: &[Vec<usize>]) -> Vec<Vec<usize>> {
    struct State<'a> {
        deps: &'a [Vec<usize>],
        index: Vec<Option<usize>>,
        low: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        next: usize,
        out: Vec<Vec<usize>>,
    }
    fn visit(s: &mut State, v: usize) {
        s.index[v] = Some(s.next);
        s.low[v] = s.next;
        s.next += 1;
        s.stack.push(v);
        s.on_stack[v] = true;
        for &w in &s.deps[v] {
            match s.index[w] {
                None => {
                    visit(s, w);
                    s.low[v] = s.low[v].min(s.low[w]);
                }
                Some(iw) if s.on_stack[w] => s.low[v] = s.low[v].min(iw),
                _ => {}
            }
        }
        if Some(s.low[v]) == s.index[v] {
            let mut group = Vec::new();
            loop {
                let w = s.stack.pop().unwrap();
                s.on_stack[w] = false;
                group.push(w);
                if w == v {
                    break;
                }
            }
            group.sort();
            s.out.push(group);
        }
    }
    let n = deps.len();
    let mut s = State {
        deps,
        index: vec![None; n],
        low: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        next: 0,
        out: Vec::new(),
    };
    for v in 0..n {
        if s.index[v].is_none() {
            visit(&mut s, v);
        }
    }
    s.out
}
