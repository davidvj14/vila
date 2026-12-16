//! Types, type schemes and pretty-printing.

use std::collections::HashMap;
use std::rc::Rc;

pub type TVar = u32;

#[derive(Clone, Debug, PartialEq)]
pub enum Type {
    Var(TVar),
    /// A type constructor applied to arguments: `F32`, `Vec3`, `Mesh a`, `[a]` (named `[]`).
    Con(Rc<str>, Vec<Type>),
    Fun(Box<Type>, Box<Type>),
}

impl Type {
    pub fn con(name: &str) -> Type {
        Type::Con(name.into(), Vec::new())
    }

    pub fn list(elem: Type) -> Type {
        Type::Con("[]".into(), vec![elem])
    }

    pub fn fun(arg: Type, ret: Type) -> Type {
        Type::Fun(Box::new(arg), Box::new(ret))
    }

    /// Free type variables, in order of first appearance (deterministic output).
    pub fn ftv(&self, out: &mut Vec<TVar>) {
        match self {
            Type::Var(v) => {
                if !out.contains(v) {
                    out.push(*v);
                }
            }
            Type::Con(_, args) => args.iter().for_each(|a| a.ftv(out)),
            Type::Fun(a, b) => {
                a.ftv(out);
                b.ftv(out);
            }
        }
    }

    /// Replace variables according to `map` (used for instantiation).
    pub fn substitute(&self, map: &HashMap<TVar, Type>) -> Type {
        match self {
            Type::Var(v) => map.get(v).cloned().unwrap_or(Type::Var(*v)),
            Type::Con(n, args) => Type::Con(n.clone(), args.iter().map(|a| a.substitute(map)).collect()),
            Type::Fun(a, b) => Type::fun(a.substitute(map), b.substitute(map)),
        }
    }
}

/// `∀ vars. preds => ty`. Each predicate is a class constraint, `Show a`;
/// a value of the scheme takes one dictionary per predicate, in order.
#[derive(Clone, Debug)]
pub struct Scheme {
    pub vars: Vec<TVar>,
    pub preds: Vec<(Rc<str>, Type)>,
    pub ty: Type,
}

impl Scheme {
    pub fn mono(ty: Type) -> Scheme {
        Scheme { vars: Vec::new(), preds: Vec::new(), ty }
    }

    pub fn poly(vars: Vec<TVar>, ty: Type) -> Scheme {
        Scheme { vars, preds: Vec::new(), ty }
    }
}

/// Prints types with variables named `a`, `b`, ... in order of appearance.
/// One printer shared across a message keeps names consistent between types.
/// `(,)`, `(,,)`, ...: the tuple types.
pub fn is_tuple(name: &str) -> bool {
    name.len() >= 3 && name.starts_with('(') && name.ends_with(')') && name[1..name.len() - 1].bytes().all(|b| b == b',')
}

#[derive(Default)]
pub struct Printer {
    names: HashMap<TVar, String>,
}

impl Printer {
    /// `(Show a, Eq b) => a -> b`, naming variables in the order of the type.
    pub fn scheme(&mut self, preds: &[(Rc<str>, Type)], ty: &Type) -> String {
        let t = self.show(ty);
        match preds {
            [] => t,
            [(c, p)] => format!("{c} {} => {t}", self.arg(p)),
            _ => {
                let ps: Vec<String> = preds.iter().map(|(c, p)| format!("{c} {}", self.arg(p))).collect();
                format!("({}) => {t}", ps.join(", "))
            }
        }
    }

    /// A type as an argument: parenthesized unless it's atomic.
    pub fn arg(&mut self, t: &Type) -> String {
        let s = self.show(t);
        let atomic = match t {
            Type::Var(_) => true,
            Type::Con(n, args) => args.is_empty() || &**n == "[]" || is_tuple(n),
            Type::Fun(..) => false,
        };
        if atomic { s } else { format!("({s})") }
    }

    pub fn show(&mut self, t: &Type) -> String {
        match t {
            Type::Var(v) => {
                let n = self.names.len();
                self.names
                    .entry(*v)
                    .or_insert_with(|| {
                        let letter = (b'a' + (n % 26) as u8) as char;
                        if n < 26 { letter.to_string() } else { format!("{letter}{}", n / 26) }
                    })
                    .clone()
            }
            Type::Con(name, args) if &**name == "[]" && args.len() == 1 => {
                format!("[{}]", self.show(&args[0]))
            }
            Type::Con(name, args) if is_tuple(name) => {
                let parts: Vec<String> = args.iter().map(|a| self.show(a)).collect();
                format!("({})", parts.join(", "))
            }
            Type::Con(name, args) => {
                let mut s = name.to_string();
                for a in args {
                    s.push(' ');
                    let inner = self.show(a);
                    let needs_parens = matches!(a, Type::Fun(..))
                        || matches!(a, Type::Con(n, xs) if !xs.is_empty() && &**n != "[]" && !is_tuple(n));
                    if needs_parens {
                        s.push_str(&format!("({inner})"));
                    } else {
                        s.push_str(&inner);
                    }
                }
                s
            }
            Type::Fun(a, b) => {
                let lhs = self.show(a);
                let lhs = if matches!(**a, Type::Fun(..)) { format!("({lhs})") } else { lhs };
                format!("{lhs} -> {}", self.show(b))
            }
        }
    }
}
