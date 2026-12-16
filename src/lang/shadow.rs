//! Your definitions shadow the prelude's.
//!
//! A program that defines its own `cube` or `draw` gets its own: the
//! prelude's definition is renamed out of the way (to a hidden `%prelude.`
//! name) along with every use of it *inside the prelude*, so the prelude
//! keeps working with its own. New prelude functions never break programs
//! that already use the name.

use std::collections::HashSet;
use std::rc::Rc;

use super::ast::{Decl, Expr, ExprKind, LetGroup, Rhs};

pub const PREFIX: &str = "%prelude.";

/// Top-level names a set of declarations defines as values (functions,
/// constants, primitives), as opposed to types, constructors and classes.
fn value_names(decls: &[Decl]) -> HashSet<String> {
    let mut names = HashSet::new();
    for d in decls {
        match d {
            Decl::Bind(b) => {
                names.insert(b.name.clone());
            }
            Decl::Sig { name, .. } => {
                names.insert(name.clone());
            }
            _ => {}
        }
    }
    names
}

/// Rename the prelude's definitions that the user's program also defines.
/// Returns the renamed names (as they were).
pub fn shadow(prelude: &mut [Decl], user: &[Decl]) -> HashSet<String> {
    let user_names = value_names(user);
    let shadowed: HashSet<String> = value_names(prelude).intersection(&user_names).cloned().collect();
    if !shadowed.is_empty() {
        rename_all(prelude, &shadowed);
    }
    shadowed
}

fn rename_all(decls: &mut [Decl], names: &HashSet<String>) {
    let hidden = |n: &mut String| {
        if names.contains(n.as_str()) {
            *n = format!("{PREFIX}{n}");
        }
    };
    let mut bound = Vec::new();
    for d in decls {
        match d {
            Decl::Bind(b) => {
                hidden(&mut b.name);
                expr(unique(&mut b.expr), names, &mut bound);
            }
            Decl::Sig { name, .. } => hidden(name),
            Decl::Class(c) => {
                for (_, b) in &mut c.defaults {
                    expr(unique(&mut b.expr), names, &mut bound);
                }
            }
            Decl::Instance(i) => {
                for (_, b) in &mut i.methods {
                    expr(unique(&mut b.expr), names, &mut bound);
                }
            }
            Decl::Data(_) | Decl::Alias(_) => {}
        }
    }
}

/// The parser just built these nodes, so nothing else holds them yet.
fn unique<T>(rc: &mut Rc<T>) -> &mut T {
    Rc::get_mut(rc).expect("prelude syntax trees aren't shared before checking")
}

/// Rename free uses of `names` in `e`; `bound` holds the local variables in
/// scope (which shadow globals in turn).
fn expr(e: &mut Expr, names: &HashSet<String>, bound: &mut Vec<String>) {
    match &mut e.kind {
        ExprKind::Var(n, _) => {
            if names.contains(n.as_str()) && !bound.iter().any(|b| b == n) {
                *n = format!("{PREFIX}{n}");
            }
        }
        ExprKind::Int(..) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Char(_) | ExprKind::Ctor(_) => {}
        ExprKind::App(a, b) | ExprKind::Bin(_, a, b) => {
            expr(a, names, bound);
            expr(b, names, bound);
        }
        ExprKind::Neg(a) | ExprKind::Field(a, _) => expr(a, names, bound),
        ExprKind::List(xs) => xs.iter_mut().for_each(|x| expr(x, names, bound)),
        ExprKind::Record(_, fields) => fields.iter_mut().for_each(|f| expr(&mut f.value, names, bound)),
        ExprKind::Update(a, fields) => {
            expr(a, names, bound);
            fields.iter_mut().for_each(|f| expr(&mut f.value, names, bound));
        }
        ExprKind::If(c, t, f) => {
            expr(c, names, bound);
            expr(t, names, bound);
            expr(f, names, bound);
        }
        ExprKind::Lam(l) => {
            let l = unique(l);
            let mark = bound.len();
            bound.extend(l.params.iter().map(|(p, _)| p.clone()));
            expr(&mut l.body, names, bound);
            bound.truncate(mark);
        }
        ExprKind::Let(group, body) => {
            let mark = bound.len();
            let_group(unique(group), names, bound);
            expr(body, names, bound);
            bound.truncate(mark);
        }
        ExprKind::Match(m) => {
            let m = unique(m);
            m.scrutinees.iter_mut().for_each(|s| expr(s, names, bound));
            for alt in &mut m.alts {
                let mark = bound.len();
                let mut vars = Vec::new();
                alt.pats.iter().for_each(|p| p.vars(&mut vars));
                let vars: Vec<String> = vars.into_iter().map(|(v, _)| v.to_string()).collect();
                bound.extend(vars);
                if let Some(w) = &mut alt.wheres {
                    let_group(unique(w), names, bound);
                }
                match &mut alt.rhs {
                    Rhs::Plain(e) => expr(e, names, bound),
                    Rhs::Guarded(gs) => {
                        for (g, e) in gs {
                            expr(g, names, bound);
                            expr(e, names, bound);
                        }
                    }
                }
                bound.truncate(mark);
            }
        }
    }
}

/// Brings the group's names into scope (they're recursive), then renames
/// inside its bindings. The caller truncates `bound` afterwards.
fn let_group(g: &mut LetGroup, names: &HashSet<String>, bound: &mut Vec<String>) {
    bound.extend(g.bindings.iter().map(|b| b.name.clone()));
    for b in &mut g.bindings {
        expr(unique(&mut b.expr), names, bound);
    }
}
