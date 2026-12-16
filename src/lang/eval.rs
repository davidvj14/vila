//! A tree-walking evaluator.
//!
//! * Top-level definitions are evaluated lazily, once (so `cube`'s mesh is
//!   built once, not once per frame). Values whose definition didn't change
//!   are even kept across recompiles: see `Interp::new`.
//! * `let` and `where` bindings are lazy too, and may be recursive.
//! * `scene` is called with a fresh `Frame` every frame.
//!
//! Evaluation is strict otherwise. The Rust stack grows on demand (`stacker`),
//! and runaway recursion or very long evaluations stop with an error instead
//! of hanging or crashing the editor.

use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use glam::{Mat4, Vec2, Vec3, Vec4};

use super::ast::*;
use super::check::CtorShape;
use super::prims;
use super::span::Span;
use crate::cad;
use crate::scene::{DrawCall, ImageRef, MeshData, UniformData};

/// Nested evaluations allowed before we call it runaway recursion. In the
/// browser the stack is the JavaScript engine's, which can't grow and holds
/// far fewer frames (Chrome overflows a little past 4,000 of ours): about a
/// thousand levels of a simple recursive function. On the web, `apply`
/// counts too (see there).
#[cfg(not(target_arch = "wasm32"))]
const MAX_DEPTH: u32 = 200_000;
#[cfg(target_arch = "wasm32")]
const MAX_DEPTH: u32 = 3_000;
fn too_deep() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    return format!("recursion went more than {MAX_DEPTH} levels deep; is a base case missing?");
    #[cfg(target_arch = "wasm32")]
    return "recursion went deeper than the browser allows (several hundred calls, where the desktop app \
            allows many thousands); is a base case missing?"
        .to_string();
}

/// Evaluation steps allowed per frame before giving up.
pub const MAX_STEPS: u64 = 100_000_000;

#[derive(Clone, Debug)]
pub enum Value {
    I32(i32),
    U32(u32),
    F32(f32),
    Str(Rc<str>),
    Char(char),
    Vec2(Vec2),
    Vec3(Vec3),
    Vec4(Vec4),
    Mat4(Mat4),
    List(List),
    Data(Rc<DataValue>),
    Closure(Rc<Closure>),
    Partial(Rc<Partial>),
    /// An image, identified by its path. The renderer loads and caches it.
    Image(ImageRef),
    /// A WGSL shader file, identified by its path.
    Shader(Rc<str>),
    Uniforms(Rc<UniformData>),
    Mesh(Rc<MeshData>),
    DrawCall(Rc<DrawCall>),
    /// A CAD part: a construction tree, evaluated by the geometry kernel
    /// when something needs its shape.
    Solid(Arc<cad::Solid>),
    /// A 2D profile, for `extrude` and `revolve`.
    Sketch(Arc<cad::Sketch>),
    /// A class dictionary: an instance, with the dictionaries its context needs.
    Dict(Rc<DictValue>),
    /// A class method: applied to a dictionary, gives that instance's method.
    Method(Rc<str>, usize),
    /// A definition with class constraints, waiting for its dictionaries.
    DictFn(Rc<DictFn>),
}

#[derive(Debug)]
pub struct DictValue {
    inst: Rc<InstanceRt>,
    args: Vec<Value>,
    /// The superclasses' dictionaries, in the order the class lists them.
    supers: Vec<Value>,
}

#[derive(Debug)]
pub struct DictFn {
    params: Rc<[Rc<str>]>,
    body: Rc<Expr>,
    args: Vec<Value>,
}

/// A list is a view into shared storage, so `x : xs` patterns take the tail
/// without copying.
#[derive(Clone, Debug)]
pub struct List {
    items: Rc<Vec<Value>>,
    start: usize,
}

impl List {
    pub fn new(items: Vec<Value>) -> List {
        List { items: Rc::new(items), start: 0 }
    }

    pub fn as_slice(&self) -> &[Value] {
        &self.items[self.start..]
    }

    fn tail(&self) -> List {
        List { items: self.items.clone(), start: self.start + 1 }
    }
}

#[derive(Debug)]
pub struct DataValue {
    pub ctor: Rc<CtorShape>,
    pub fields: Vec<Value>,
}

impl DataValue {
    pub fn field(&self, name: &str) -> Option<&Value> {
        let i = self.ctor.fields.iter().position(|f| &**f == name)?;
        self.fields.get(i)
    }
}

#[derive(Debug)]
pub struct Closure {
    lam: Rc<Lambda>,
    env: Env,
    /// How many parameters have been applied so far (they live in `env`).
    bound: usize,
}

/// A primitive or constructor that is still waiting for arguments.
#[derive(Debug)]
pub struct Partial {
    callee: Callee,
    args: Vec<Value>,
}

#[derive(Clone, Debug)]
enum Callee {
    Prim(&'static str, usize),
    Ctor(Rc<CtorShape>),
}

impl Callee {
    fn arity(&self) -> usize {
        match self {
            Callee::Prim(_, n) => *n,
            Callee::Ctor(c) => c.arity,
        }
    }
}

type Env = Option<Rc<EnvNode>>;

#[derive(Debug)]
enum EnvNode {
    One { name: Rc<str>, value: Value, next: Env },
    /// The bindings of a `let`/`where`, evaluated on first use. Functions are
    /// turned into closures over this node each time they're looked up, so
    /// the node never holds a closure that points back at itself.
    Rec { group: Rc<LetGroup>, slots: RefCell<Vec<Slot>>, next: Env },
}

#[derive(Clone, Debug)]
enum Slot {
    Todo,
    Busy,
    Done(Value),
}

fn extend(env: &Env, name: &str, value: Value) -> Env {
    Some(Rc::new(EnvNode::One { name: name.into(), value, next: env.clone() }))
}

fn extend_rec(env: &Env, group: &Rc<LetGroup>) -> Env {
    let slots = RefCell::new(vec![Slot::Todo; group.bindings.len()]);
    Some(Rc::new(EnvNode::Rec { group: group.clone(), slots, next: env.clone() }))
}

#[derive(Debug)]
pub struct RtError {
    pub message: String,
    pub span: Option<Span>,
}

impl From<String> for RtError {
    fn from(message: String) -> Self {
        RtError { message, span: None }
    }
}

impl From<&str> for RtError {
    fn from(message: &str) -> Self {
        RtError { message: message.into(), span: None }
    }
}

type R<T> = Result<T, RtError>;

enum Global {
    /// Not evaluated yet. The key, if any, is how the value is remembered
    /// across recompiles.
    Todo(Rc<Expr>, Option<u64>),
    Busy,
    Done(Value),
}

pub struct Interp {
    globals: RefCell<HashMap<String, Global>>,
    pub ctors: HashMap<String, Rc<CtorShape>>,
    /// Values of keyed definitions evaluated so far; the next compile may reuse them.
    kept: RefCell<HashMap<u64, Value>>,
    /// How many definitions this compile took from the previous one.
    pub reused: usize,
    depth: Cell<u32>,
    steps: Cell<u64>,
    /// Messages from `trace` during the current frame.
    traces: RefCell<Vec<String>>,
    true_v: Value,
    false_v: Value,
}

impl Interp {
    /// `previous` holds values from the last compile, by key. A definition
    /// whose key is there starts out evaluated.
    /// Each binding is a name, its expression, its key, and its dictionary
    /// parameters (if it has class constraints). `methods` are the class
    /// methods, with their position in their class's dictionary.
    /// `shadowed` primitives are ones the program redefines: they're
    /// registered under their hidden prelude name (see `shadow`).
    pub fn new(
        bindings: Vec<(String, Rc<Expr>, Option<u64>, Vec<Rc<str>>)>,
        methods: &[(String, usize)],
        ctors: HashMap<String, Rc<CtorShape>>,
        previous: Option<&HashMap<u64, Value>>,
        shadowed: &std::collections::HashSet<String>,
    ) -> Result<Interp, String> {
        let mut kept = HashMap::new();
        let mut reused = 0;
        let mut globals: HashMap<String, Global> = HashMap::new();
        for (name, index) in methods {
            globals.insert(name.clone(), Global::Done(Value::Method(name.as_str().into(), *index)));
        }
        for (name, expr, key, params) in bindings {
            if !params.is_empty() {
                let f = DictFn { params: params.into(), body: expr, args: Vec::new() };
                globals.insert(name, Global::Done(Value::DictFn(Rc::new(f))));
                continue;
            }
            let old = key.and_then(|k| previous.and_then(|p| p.get(&k)).map(|v| (k, v.clone())));
            let g = match old {
                Some((k, v)) => {
                    kept.insert(k, v.clone());
                    reused += 1;
                    Global::Done(v)
                }
                None => Global::Todo(expr, key),
            };
            globals.insert(name, g);
        }
        for (name, shape) in &ctors {
            let v = if shape.arity == 0 {
                Value::Data(Rc::new(DataValue { ctor: shape.clone(), fields: Vec::new() }))
            } else {
                Value::Partial(Rc::new(Partial { callee: Callee::Ctor(shape.clone()), args: Vec::new() }))
            };
            globals.insert(name.clone(), Global::Done(v));
        }
        let nullary = |name: &str| -> Result<Value, String> {
            let shape = ctors.get(name).ok_or_else(|| format!("the prelude must define `{name}`"))?;
            Ok(Value::Data(Rc::new(DataValue { ctor: shape.clone(), fields: Vec::new() })))
        };
        let (true_v, false_v) = (nullary("True")?, nullary("False")?);
        let interp = Interp {
            globals: RefCell::new(HashMap::new()),
            ctors,
            kept: RefCell::new(kept),
            reused,
            depth: Cell::new(0),
            steps: Cell::new(0),
            traces: RefCell::new(Vec::new()),
            true_v,
            false_v,
        };
        for &(name, arity) in prims::PRIMS {
            let v = if arity == 0 {
                prims::call(&interp, name, &[])?
            } else {
                Value::Partial(Rc::new(Partial { callee: Callee::Prim(name, arity), args: Vec::new() }))
            };
            let key = if shadowed.contains(name) { format!("{}{name}", super::shadow::PREFIX) } else { name.to_string() };
            globals.insert(key, Global::Done(v));
        }
        *interp.globals.borrow_mut() = globals;
        Ok(interp)
    }

    /// The values worth keeping for the next compile.
    pub fn kept_values(&self) -> std::cell::Ref<'_, HashMap<u64, Value>> {
        self.kept.borrow()
    }

    /// Start a new frame's step budget.
    pub fn reset_budget(&self) {
        self.steps.set(0);
        self.depth.set(0);
        self.traces.borrow_mut().clear();
    }

    /// Record a `trace` message (at most 200 per frame).
    pub fn trace(&self, message: String) {
        let mut t = self.traces.borrow_mut();
        if t.len() < 200 {
            t.push(message);
        }
    }

    pub fn traces(&self) -> Vec<String> {
        self.traces.borrow().clone()
    }

    pub fn global(&self, name: &str) -> R<Value> {
        let (expr, key) = match self.globals.borrow().get(name) {
            Some(Global::Done(v)) => return Ok(v.clone()),
            Some(Global::Busy) => return Err(format!("`{name}` is defined in terms of itself").into()),
            Some(Global::Todo(e, k)) => (e.clone(), *k),
            None => return Err(format!("`{name}` is not defined").into()),
        };
        self.globals.borrow_mut().insert(name.to_string(), Global::Busy);
        match self.eval(&expr, &None) {
            Ok(v) => {
                if let Some(k) = key {
                    self.kept.borrow_mut().insert(k, v.clone());
                }
                self.globals.borrow_mut().insert(name.to_string(), Global::Done(v.clone()));
                Ok(v)
            }
            Err(e) => {
                self.globals.borrow_mut().insert(name.to_string(), Global::Todo(expr, key));
                Err(e)
            }
        }
    }

    pub fn bool(&self, b: bool) -> Value {
        if b { self.true_v.clone() } else { self.false_v.clone() }
    }

    pub fn truthy(&self, v: &Value) -> Result<bool, String> {
        match v {
            Value::Data(d) if &*d.ctor.name == "True" => Ok(true),
            Value::Data(d) if &*d.ctor.name == "False" => Ok(false),
            other => Err(format!("expected a Bool, got {}", show(other))),
        }
    }

    fn lookup(&self, env: &Env, name: &str) -> R<Option<Value>> {
        let mut cur = env;
        while let Some(node) = cur {
            match &**node {
                EnvNode::One { name: n, value, next } => {
                    if &**n == name {
                        return Ok(Some(value.clone()));
                    }
                    cur = next;
                }
                EnvNode::Rec { group, slots, next } => {
                    if let Some(i) = group.bindings.iter().position(|b| b.name == name) {
                        let here = Some(node.clone());
                        let b = &group.bindings[i];
                        if let ExprKind::Lam(lam) = &b.expr.kind {
                            return Ok(Some(Value::Closure(Rc::new(Closure { lam: lam.clone(), env: here, bound: 0 }))));
                        }
                        let slot = slots.borrow()[i].clone();
                        match slot {
                            Slot::Done(v) => return Ok(Some(v)),
                            Slot::Busy => return Err(format!("`{name}` is defined in terms of itself").into()),
                            Slot::Todo => {
                                slots.borrow_mut()[i] = Slot::Busy;
                                let r = self.eval(&b.expr, &here);
                                slots.borrow_mut()[i] = match &r {
                                    Ok(v) => Slot::Done(v.clone()),
                                    Err(_) => Slot::Todo,
                                };
                                return r.map(Some);
                            }
                        }
                    }
                    cur = next;
                }
            }
        }
        Ok(None)
    }

    pub fn apply(&self, f: &Value, arg: Value) -> R<Value> {
        // On the web, applications count towards the depth too: recursion
        // through a primitive (`foldl` calling back into the program) puts
        // several of them on the engine's stack per level.
        #[cfg(target_arch = "wasm32")]
        {
            let depth = self.depth.get();
            if depth >= MAX_DEPTH {
                return Err(RtError { message: too_deep(), span: None });
            }
            self.depth.set(depth + 1);
            let r = self.apply_inner(f, arg);
            self.depth.set(depth);
            r
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.apply_inner(f, arg)
    }

    fn apply_inner(&self, f: &Value, arg: Value) -> R<Value> {
        match f {
            Value::Closure(c) => {
                let (name, _) = &c.lam.params[c.bound];
                let env = extend(&c.env, name, arg);
                if c.bound + 1 == c.lam.params.len() {
                    self.eval(&c.lam.body, &env)
                } else {
                    Ok(Value::Closure(Rc::new(Closure { lam: c.lam.clone(), env, bound: c.bound + 1 })))
                }
            }
            Value::Partial(p) => {
                let mut args = p.args.clone();
                args.push(arg);
                if args.len() < p.callee.arity() {
                    return Ok(Value::Partial(Rc::new(Partial { callee: p.callee.clone(), args })));
                }
                match &p.callee {
                    Callee::Prim(name, _) => Ok(prims::call(self, name, &args)?),
                    Callee::Ctor(shape) => Ok(Value::Data(Rc::new(DataValue { ctor: shape.clone(), fields: args }))),
                }
            }
            Value::Method(name, i) => {
                let Value::Dict(d) = &arg else {
                    return Err(format!("the method `{name}` got {} instead of a dictionary", show(&arg)).into());
                };
                let (global, default) = &d.inst.methods[*i];
                let mut m = self.global(global)?;
                if *default {
                    m = self.apply(&m, arg.clone())?;
                } else {
                    for a in &d.args {
                        m = self.apply(&m, a.clone())?;
                    }
                }
                Ok(m)
            }
            Value::DictFn(f) => {
                let mut args = f.args.clone();
                args.push(arg);
                if args.len() < f.params.len() {
                    return Ok(Value::DictFn(Rc::new(DictFn { params: f.params.clone(), body: f.body.clone(), args })));
                }
                let mut env = None;
                for (p, a) in f.params.iter().zip(args) {
                    env = extend(&env, p, a);
                }
                self.eval(&f.body, &env)
            }
            other => Err(format!("tried to call a value that isn't a function: {}", show(other)).into()),
        }
    }

    /// The dictionary a `Var` node's slot describes.
    fn dict(&self, d: &Dict, env: &Env) -> R<Value> {
        match d {
            Dict::Param(name) => match self.lookup(env, name)? {
                Some(v) => Ok(v),
                None => Err(format!("internal error: the dictionary `{name}` isn't in scope").into()),
            },
            Dict::Inst(inst, args, supers) => {
                let args = args.iter().map(|a| self.dict(a, env)).collect::<R<Vec<_>>>()?;
                let supers = supers.iter().map(|a| self.dict(a, env)).collect::<R<Vec<_>>>()?;
                Ok(Value::Dict(Rc::new(DictValue { inst: inst.clone(), args, supers })))
            }
            Dict::Super(d, n) => match self.dict(d, env)? {
                Value::Dict(d) => d.supers.get(*n).cloned().ok_or_else(|| format!("internal error: `{}` has no superclass {n}", d.inst.name).into()),
                other => Err(format!("internal error: expected a dictionary, got {}", show(&other)).into()),
            },
        }
    }

    fn eval(&self, e: &Expr, env: &Env) -> R<Value> {
        let depth = self.depth.get();
        if depth >= MAX_DEPTH {
            return Err(RtError {
                message: too_deep(),
                span: Some(e.span),
            });
        }
        let steps = self.steps.get() + 1;
        self.steps.set(steps);
        if steps > MAX_STEPS {
            return Err(RtError {
                message: format!("stopped after {}M evaluation steps in one frame, to keep the editor responsive", MAX_STEPS / 1_000_000),
                span: Some(e.span),
            });
        }
        self.depth.set(depth + 1);
        // Grow the stack in 8 MiB pieces whenever less than 256 KiB is left.
        // (On the web the stack can't grow: there `MAX_DEPTH` is smaller.)
        #[cfg(not(target_arch = "wasm32"))]
        let r = stacker::maybe_grow(256 * 1024, 8 * 1024 * 1024, || self.eval_inner(e, env));
        #[cfg(target_arch = "wasm32")]
        let r = self.eval_inner(e, env);
        self.depth.set(depth);
        r.map_err(|mut err| {
            err.span.get_or_insert(e.span);
            err
        })
    }

    fn eval_inner(&self, e: &Expr, env: &Env) -> R<Value> {
        Ok(match &e.kind {
            ExprKind::Int(n, ty) => match ty.get() {
                Scalar::I32 => Value::I32(i32::try_from(*n).map_err(|_| format!("{n} is too large for I32"))?),
                Scalar::U32 => Value::U32(u32::try_from(*n).map_err(|_| format!("{n} is too large for U32"))?),
                Scalar::F32 => Value::F32(*n as f32),
            },
            ExprKind::Float(x) => Value::F32(*x as f32),
            ExprKind::Str(s) => Value::Str(s.clone()),
            ExprKind::Char(c) => Value::Char(*c),
            ExprKind::Var(name, dicts) => {
                let mut v = match self.lookup(env, name)? {
                    Some(v) => v,
                    None => self.global(name)?,
                };
                for d in dicts.borrow().iter() {
                    let d = self.dict(d, env)?;
                    v = self.apply(&v, d)?;
                }
                v
            }
            ExprKind::Ctor(name) => match self.lookup(env, name)? {
                Some(v) => v,
                None => self.global(name)?,
            },
            ExprKind::App(f, x) => {
                let f = self.eval(f, env)?;
                let x = self.eval(x, env)?;
                self.apply(&f, x)?
            }
            ExprKind::Lam(lam) => Value::Closure(Rc::new(Closure { lam: lam.clone(), env: env.clone(), bound: 0 })),
            ExprKind::Let(group, body) => self.eval(body, &extend_rec(env, group))?,
            ExprKind::If(c, a, b) => {
                let c = self.eval(c, env)?;
                if self.truthy(&c)? { self.eval(a, env)? } else { self.eval(b, env)? }
            }
            ExprKind::Match(m) => self.eval_match(m, env)?,
            ExprKind::Bin(BinOp::And, a, b) => {
                let a = self.eval(a, env)?;
                if self.truthy(&a)? { self.eval(b, env)? } else { a }
            }
            ExprKind::Bin(BinOp::Or, a, b) => {
                let a = self.eval(a, env)?;
                if self.truthy(&a)? { a } else { self.eval(b, env)? }
            }
            ExprKind::Bin(op, a, b) => {
                let a = self.eval(a, env)?;
                let b = self.eval(b, env)?;
                match op {
                    BinOp::Eq => self.bool(values_eq(&a, &b)?),
                    BinOp::Ne => self.bool(!values_eq(&a, &b)?),
                    BinOp::Lt => self.bool(values_cmp(&a, &b)? == Ordering::Less),
                    BinOp::Le => self.bool(values_cmp(&a, &b)? != Ordering::Greater),
                    BinOp::Gt => self.bool(values_cmp(&a, &b)? == Ordering::Greater),
                    BinOp::Ge => self.bool(values_cmp(&a, &b)? != Ordering::Less),
                    _ => arith(*op, a, b)?,
                }
            }
            ExprKind::Neg(a) => match self.eval(a, env)? {
                Value::I32(n) => Value::I32(n.wrapping_neg()),
                Value::F32(x) => Value::F32(-x),
                Value::Vec2(v) => Value::Vec2(-v),
                Value::Vec3(v) => Value::Vec3(-v),
                Value::Vec4(v) => Value::Vec4(-v),
                other => return Err(format!("can't negate {}", show(&other)).into()),
            },
            ExprKind::List(items) => {
                let vs = items.iter().map(|i| self.eval(i, env)).collect::<R<Vec<_>>>()?;
                Value::List(List::new(vs))
            }
            ExprKind::Record(cname, inits) => {
                let shape = self.ctors.get(cname).ok_or_else(|| format!("unknown constructor {cname}"))?.clone();
                let mut fields = Vec::with_capacity(shape.fields.len());
                for fname in &shape.fields {
                    let init = inits
                        .iter()
                        .find(|i| *i.name == **fname)
                        .ok_or_else(|| format!("missing field {fname}"))?;
                    fields.push(self.eval(&init.value, env)?);
                }
                Value::Data(Rc::new(DataValue { ctor: shape, fields }))
            }
            ExprKind::Update(base, inits) => {
                let Value::Data(d) = self.eval(base, env)? else {
                    return Err("record update on a value that isn't a record".into());
                };
                let mut fields = d.fields.clone();
                for init in inits {
                    let i = d
                        .ctor
                        .fields
                        .iter()
                        .position(|f| **f == *init.name)
                        .ok_or_else(|| format!("no field {}", init.name))?;
                    fields[i] = self.eval(&init.value, env)?;
                }
                Value::Data(Rc::new(DataValue { ctor: d.ctor.clone(), fields }))
            }
            ExprKind::Field(base, field) => match self.eval(base, env)? {
                Value::Data(d) => d.field(field).cloned().ok_or_else(|| format!("`{}` has no field `{field}`", d.ctor.name))?,
                Value::Vec2(v) => swizzle(&v.to_array(), field)?,
                Value::Vec3(v) => swizzle(&v.to_array(), field)?,
                Value::Vec4(v) => swizzle(&v.to_array(), field)?,
                other => return Err(format!("`.{field}` on {}, which isn't a record", show(&other)).into()),
            },
        })
    }

    fn eval_match(&self, m: &Match, env: &Env) -> R<Value> {
        let values = m.scrutinees.iter().map(|s| self.eval(s, env)).collect::<R<Vec<_>>>()?;
        'alts: for alt in &m.alts {
            let mut binds = Vec::new();
            for (p, v) in alt.pats.iter().zip(&values) {
                if !self.match_pat(p, v, &mut binds)? {
                    continue 'alts;
                }
            }
            let mut env = env.clone();
            for (name, v) in binds {
                env = extend(&env, name, v);
            }
            if let Some(w) = &alt.wheres {
                env = extend_rec(&env, w);
            }
            match &alt.rhs {
                Rhs::Plain(e) => return self.eval(e, &env),
                Rhs::Guarded(guards) => {
                    for (g, e) in guards {
                        let c = self.eval(g, &env)?;
                        if self.truthy(&c)? {
                            return self.eval(e, &env);
                        }
                    }
                }
            }
        }
        let shown: Vec<String> = values.iter().map(show).collect();
        let name = m.name.as_deref().unwrap_or("this definition");
        Err(match m.kind {
            MatchKind::Case => format!("no alternative of this `case` matches {}", shown[0]),
            MatchKind::Function => format!("`{name}` has no equation for `{name} {}`", shown.join(" ")),
            MatchKind::Lambda => format!("this lambda's pattern doesn't match {}", shown.join(" ")),
            MatchKind::Guards => format!("none of the guards of `{name}` holds"),
        }
        .into())
    }

    fn match_pat<'p>(&self, p: &'p Pat, v: &Value, binds: &mut Vec<(&'p str, Value)>) -> R<bool> {
        Ok(match (&p.kind, v) {
            (PatKind::Wild, _) => true,
            (PatKind::Var(n), _) => {
                binds.push((n, v.clone()));
                true
            }
            (PatKind::Int(n, _), Value::I32(x)) => *x as i64 == *n,
            (PatKind::Int(n, _), Value::U32(x)) => *x as i64 == *n,
            (PatKind::Int(n, _), Value::F32(x)) => *x == *n as f32,
            (PatKind::Float(f), Value::F32(x)) => *x == *f as f32,
            (PatKind::Str(s), Value::Str(x)) => s == x,
            (PatKind::Char(c), Value::Char(x)) => c == x,
            (PatKind::Ctor(name, args), Value::Data(d)) => {
                if *d.ctor.name != **name {
                    return Ok(false);
                }
                for (a, f) in args.iter().zip(&d.fields) {
                    if !self.match_pat(a, f, binds)? {
                        return Ok(false);
                    }
                }
                true
            }
            (PatKind::Record(name, fields), Value::Data(d)) => {
                if *d.ctor.name != **name {
                    return Ok(false);
                }
                for (fname, _, fp) in fields {
                    let f = d.field(fname).ok_or_else(|| format!("`{name}` has no field `{fname}`"))?;
                    if !self.match_pat(fp, f, binds)? {
                        return Ok(false);
                    }
                }
                true
            }
            (PatKind::List(items), Value::List(xs)) => {
                let xs = xs.as_slice();
                if xs.len() != items.len() {
                    return Ok(false);
                }
                for (item, x) in items.iter().zip(xs) {
                    if !self.match_pat(item, x, binds)? {
                        return Ok(false);
                    }
                }
                true
            }
            (PatKind::Cons(head, tail), Value::List(xs)) => {
                let Some(first) = xs.as_slice().first() else { return Ok(false) };
                self.match_pat(head, first, binds)? && self.match_pat(tail, &Value::List(xs.tail()), binds)?
            }
            (_, other) => return Err(format!("a pattern was matched against {}", show(other)).into()),
        })
    }

    /// Build a value of a record type defined in the prelude, by field name.
    pub fn record(&self, ctor: &str, fields: &[(&str, Value)]) -> Result<Value, String> {
        let shape = self.ctors.get(ctor).ok_or_else(|| format!("the prelude must define `{ctor}`"))?.clone();
        let values = shape
            .fields
            .iter()
            .map(|f| {
                fields
                    .iter()
                    .find(|(n, _)| *n == &**f)
                    .map(|(_, v)| v.clone())
                    .ok_or_else(|| format!("`{ctor}` has an unexpected field `{f}`"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Value::Data(Rc::new(DataValue { ctor: shape, fields: values })))
    }
}

fn swizzle(v: &[f32], field: &str) -> Result<Value, String> {
    let c: Vec<f32> = field
        .chars()
        .map(|ch| "xyzw".find(ch).and_then(|i| v.get(i).copied()).ok_or_else(|| format!("no component `{ch}`")))
        .collect::<Result<_, _>>()?;
    Ok(match c.as_slice() {
        [x] => Value::F32(*x),
        [x, y] => Value::Vec2(Vec2::new(*x, *y)),
        [x, y, z] => Value::Vec3(Vec3::new(*x, *y, *z)),
        [x, y, z, w] => Value::Vec4(Vec4::new(*x, *y, *z, *w)),
        _ => return Err(format!("no component `{field}`")),
    })
}

/// A short, readable rendering of a value, for error messages.
pub fn show(v: &Value) -> String {
    render(v, true)
}

/// The whole value, for `show`.
pub fn show_full(v: &Value) -> String {
    render(v, false)
}

fn render(v: &Value, short: bool) -> String {
    let mut out = String::new();
    go(v, 0, short, &mut out);
    out
}

fn go(v: &Value, depth: usize, short: bool, out: &mut String) {
    {
        if short && (depth > 3 || out.len() > 200) {
            out.push('…');
            return;
        }
        match v {
            Value::I32(x) => out.push_str(&x.to_string()),
            Value::U32(x) => out.push_str(&x.to_string()),
            Value::F32(x) => out.push_str(&format!("{x:?}")),
            Value::Str(s) => out.push_str(&format!("{s:?}")),
            Value::Char(c) => out.push_str(&format!("{c:?}")),
            Value::Vec2(v) => out.push_str(&format!("vec2 {} {}", v.x, v.y)),
            Value::Vec3(v) => out.push_str(&format!("vec3 {} {} {}", v.x, v.y, v.z)),
            Value::Vec4(v) => out.push_str(&format!("vec4 {} {} {} {}", v.x, v.y, v.z, v.w)),
            Value::Mat4(_) => out.push_str("<Mat4>"),
            Value::Dict(d) => out.push_str(&format!("<instance {}>", d.inst.name)),
            Value::Method(name, _) => out.push_str(&format!("<method {name}>")),
            Value::DictFn(_) => out.push_str("<function>"),
            Value::List(xs) => {
                out.push('[');
                for (i, x) in xs.as_slice().iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    if short && i == 8 {
                        out.push('…');
                        break;
                    }
                    go(x, depth + 1, short, out);
                }
                out.push(']');
            }
            Value::Data(d) if super::types::is_tuple(&d.ctor.name) => {
                out.push('(');
                for (i, f) in d.fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    go(f, 0, short, out);
                }
                out.push(')');
            }
            Value::Data(d) if !d.ctor.fields.is_empty() => {
                out.push_str(&d.ctor.name);
                out.push_str(" { ");
                for (i, (name, f)) in d.ctor.fields.iter().zip(&d.fields).enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&format!("{name} = "));
                    go(f, 0, short, out);
                }
                out.push_str(" }");
            }
            Value::Data(d) => {
                let parens = depth > 0 && !d.fields.is_empty();
                if parens {
                    out.push('(');
                }
                out.push_str(&d.ctor.name);
                for f in &d.fields {
                    out.push(' ');
                    go(f, depth + 1, short, out);
                }
                if parens {
                    out.push(')');
                }
            }
            Value::Closure(_) | Value::Partial(_) => out.push_str("<function>"),
            Value::Image(ImageRef::File(p)) => out.push_str(&format!("<image {p:?}>")),
            Value::Image(ImageRef::Rendered(r)) => out.push_str(&format!("<rendered image {}x{}>", r.size[0], r.size[1])),
            Value::Shader(p) => out.push_str(&format!("<shader {p:?}>")),
            Value::Uniforms(_) => out.push_str("<uniforms>"),
            Value::Mesh(_) => out.push_str("<mesh>"),
            Value::DrawCall(_) => out.push_str("<draw call>"),
            Value::Solid(_) => out.push_str("<solid>"),
            Value::Sketch(_) => out.push_str("<sketch>"),
        }
    }
}

pub fn values_eq(a: &Value, b: &Value) -> Result<bool, String> {
    use Value as V;
    Ok(match (a, b) {
        (V::I32(x), V::I32(y)) => x == y,
        (V::U32(x), V::U32(y)) => x == y,
        (V::F32(x), V::F32(y)) => x == y,
        (V::Str(x), V::Str(y)) | (V::Shader(x), V::Shader(y)) => x == y,
        (V::Char(x), V::Char(y)) => x == y,
        (V::Image(ImageRef::File(x)), V::Image(ImageRef::File(y))) => x == y,
        (V::Image(ImageRef::Rendered(x)), V::Image(ImageRef::Rendered(y))) => Rc::ptr_eq(x, y),
        (V::Image(_), V::Image(_)) => false,
        (V::Vec2(x), V::Vec2(y)) => x == y,
        (V::Vec3(x), V::Vec3(y)) => x == y,
        (V::Vec4(x), V::Vec4(y)) => x == y,
        (V::Mat4(x), V::Mat4(y)) => x == y,
        (V::List(x), V::List(y)) => {
            let (x, y) = (x.as_slice(), y.as_slice());
            if x.len() != y.len() {
                return Ok(false);
            }
            for (a, b) in x.iter().zip(y) {
                if !values_eq(a, b)? {
                    return Ok(false);
                }
            }
            true
        }
        (V::Data(x), V::Data(y)) => {
            if x.ctor.name != y.ctor.name {
                return Ok(false);
            }
            for (a, b) in x.fields.iter().zip(&y.fields) {
                if !values_eq(a, b)? {
                    return Ok(false);
                }
            }
            true
        }
        (V::Closure(_) | V::Partial(_), _) | (_, V::Closure(_) | V::Partial(_)) => {
            return Err("functions can't be compared".into());
        }
        (a, b) => return Err(format!("can't compare {} with {}", show(a), show(b))),
    })
}

fn values_cmp(a: &Value, b: &Value) -> Result<Ordering, String> {
    use Value as V;
    Ok(match (a, b) {
        (V::I32(x), V::I32(y)) => x.cmp(y),
        (V::U32(x), V::U32(y)) => x.cmp(y),
        // NaN compares as equal to everything rather than failing the frame.
        (V::F32(x), V::F32(y)) => x.partial_cmp(y).unwrap_or(Ordering::Equal),
        (V::Str(x), V::Str(y)) => x.cmp(y),
        (V::Char(x), V::Char(y)) => x.cmp(y),
        (a, b) => return Err(format!("can't order {} and {}", show(a), show(b))),
    })
}

fn arith(op: BinOp, a: Value, b: Value) -> Result<Value, String> {
    use BinOp::*;
    use Value as V;
    Ok(match (op, a, b) {
        (Concat, V::Str(x), V::Str(y)) => V::Str(format!("{x}{y}").into()),
        (Concat, V::List(x), V::List(y)) => {
            let mut out = x.as_slice().to_vec();
            out.extend(y.as_slice().iter().cloned());
            V::List(List::new(out))
        }
        (Cons, x, V::List(xs)) => {
            let mut out = Vec::with_capacity(xs.as_slice().len() + 1);
            out.push(x);
            out.extend(xs.as_slice().iter().cloned());
            V::List(List::new(out))
        }
        (Div, V::I32(_), V::I32(0)) | (Div, V::U32(_), V::U32(0)) => return Err("division by zero".into()),
        (op, V::I32(x), V::I32(y)) => V::I32(match op {
            Add => x.wrapping_add(y),
            Sub => x.wrapping_sub(y),
            Mul => x.wrapping_mul(y),
            _ => x.wrapping_div(y),
        }),
        (op, V::U32(x), V::U32(y)) => V::U32(match op {
            Add => x.wrapping_add(y),
            Sub => x.wrapping_sub(y),
            Mul => x.wrapping_mul(y),
            _ => x / y,
        }),
        (op, V::F32(x), V::F32(y)) => V::F32(match op {
            Add => x + y,
            Sub => x - y,
            Mul => x * y,
            _ => x / y,
        }),
        (op, V::Vec2(x), V::Vec2(y)) => V::Vec2(vec_op(op, x, y)),
        (op, V::Vec3(x), V::Vec3(y)) => V::Vec3(vec_op(op, x, y)),
        (op, V::Vec4(x), V::Vec4(y)) => V::Vec4(vec_op(op, x, y)),
        (Mul, V::Vec2(v), V::F32(s)) | (Mul, V::F32(s), V::Vec2(v)) => V::Vec2(v * s),
        (Mul, V::Vec3(v), V::F32(s)) | (Mul, V::F32(s), V::Vec3(v)) => V::Vec3(v * s),
        (Mul, V::Vec4(v), V::F32(s)) | (Mul, V::F32(s), V::Vec4(v)) => V::Vec4(v * s),
        (Div, V::Vec2(v), V::F32(s)) => V::Vec2(v / s),
        (Div, V::Vec3(v), V::F32(s)) => V::Vec3(v / s),
        (Div, V::Vec4(v), V::F32(s)) => V::Vec4(v / s),
        (Mul, V::Mat4(x), V::Mat4(y)) => V::Mat4(x * y),
        (Mul, V::Mat4(m), V::Vec4(v)) => V::Vec4(m * v),
        (op, a, b) => return Err(format!("can't use `{}` on {} and {}", op.symbol(), show(&a), show(&b))),
    })
}

fn vec_op<T>(op: BinOp, x: T, y: T) -> T
where
    T: std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T> + std::ops::Div<Output = T>,
{
    match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        _ => x / y,
    }
}
