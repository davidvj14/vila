//! Pattern-match coverage: does a `case` (or a function's equations) handle
//! every value, and can every alternative actually be reached?
//!
//! This is the "usefulness" algorithm from Luc Maranget, *Warnings for pattern
//! matching* (2007): a pattern vector is useful with respect to a matrix of
//! earlier rows if some value matches it and none of the rows. Then
//! * alternative i is redundant if its patterns aren't useful after rows 0..i;
//! * the match is exhaustive if `_ _ ...` isn't useful after all rows.
//!
//! The version here also returns a witness: an example value that isn't handled.

use std::rc::Rc;

#[derive(Clone, Debug)]
pub enum P {
    Wild,
    /// A constructor, with one sub-pattern per field. Lists use `[]` and `:`.
    Ctor(Rc<str>, Vec<P>),
    /// A literal (numbers, strings): there are always more than you listed.
    Lit(String),
}

/// All constructors of the type `ctor` belongs to, with their arities.
pub type Universe<'a> = dyn Fn(&str) -> Option<Vec<(Rc<str>, usize)>> + 'a;

pub fn useful(rows: &[Vec<P>], v: &[P], u: &Universe) -> Option<Vec<P>> {
    let Some((first, rest)) = v.split_first() else {
        return rows.is_empty().then(Vec::new);
    };
    match first {
        P::Ctor(c, args) => {
            let spec = specialize(rows, c, args.len());
            let mut v2 = args.clone();
            v2.extend_from_slice(rest);
            useful(&spec, &v2, u).map(|w| rebuild(c, args.len(), w))
        }
        P::Lit(l) => {
            let spec: Vec<Vec<P>> = rows
                .iter()
                .filter(|r| match &r[0] {
                    P::Lit(m) => m == l,
                    P::Wild => true,
                    P::Ctor(..) => false,
                })
                .map(|r| r[1..].to_vec())
                .collect();
            useful(&spec, rest, u).map(|w| std::iter::once(first.clone()).chain(w).collect())
        }
        P::Wild => {
            let heads: Vec<&Rc<str>> = rows
                .iter()
                .filter_map(|r| match &r[0] {
                    P::Ctor(c, _) => Some(c),
                    _ => None,
                })
                .collect();
            let all = heads.first().and_then(|c| u(c));
            if let Some(all) = &all {
                if all.iter().all(|(c, _)| heads.iter().any(|h| *h == c)) {
                    // Every constructor appears: the value must be one of them.
                    for (c, arity) in all {
                        let spec = specialize(rows, c, *arity);
                        let mut v2 = vec![P::Wild; *arity];
                        v2.extend_from_slice(rest);
                        if let Some(w) = useful(&spec, &v2, u) {
                            return Some(rebuild(c, *arity, w));
                        }
                    }
                    return None;
                }
            }
            // Some constructor is missing (or the type is open, like numbers):
            // only rows starting with a wildcard can catch it.
            let default: Vec<Vec<P>> =
                rows.iter().filter(|r| matches!(r[0], P::Wild)).map(|r| r[1..].to_vec()).collect();
            let w = useful(&default, rest, u)?;
            let head = all
                .and_then(|all| {
                    all.into_iter()
                        .find(|(c, _)| !heads.iter().any(|h| *h == c))
                        .map(|(c, arity)| P::Ctor(c, vec![P::Wild; arity]))
                })
                .unwrap_or(P::Wild);
            Some(std::iter::once(head).chain(w).collect())
        }
    }
}

fn specialize(rows: &[Vec<P>], c: &str, arity: usize) -> Vec<Vec<P>> {
    rows.iter()
        .filter_map(|r| match &r[0] {
            P::Ctor(d, args) if &**d == c => Some(args.iter().cloned().chain(r[1..].iter().cloned()).collect()),
            P::Wild => Some(std::iter::repeat_n(P::Wild, arity).chain(r[1..].iter().cloned()).collect()),
            _ => None,
        })
        .collect()
}

fn rebuild(c: &Rc<str>, arity: usize, mut w: Vec<P>) -> Vec<P> {
    let rest = w.split_off(arity);
    std::iter::once(P::Ctor(c.clone(), w)).chain(rest).collect()
}

/// Show a pattern the way it would be written.
pub fn show(p: &P) -> String {
    match p {
        P::Wild => "_".into(),
        P::Lit(s) => s.clone(),
        P::Ctor(c, args) if &**c == "[]" && args.is_empty() => "[]".into(),
        P::Ctor(c, args) if &**c == ":" && args.len() == 2 => format!("{} : {}", atomic(&args[0]), show(&args[1])),
        P::Ctor(c, args) if super::types::is_tuple(c) => {
            let args: Vec<String> = args.iter().map(show).collect();
            format!("({})", args.join(", "))
        }
        P::Ctor(c, args) if args.is_empty() => c.to_string(),
        P::Ctor(c, args) => {
            let args: Vec<String> = args.iter().map(atomic).collect();
            format!("{c} {}", args.join(" "))
        }
    }
}

/// Like `show`, with parentheses if needed to be an argument.
pub fn atomic(p: &P) -> String {
    match p {
        P::Ctor(c, args) if !args.is_empty() && &**c != "[]" && !super::types::is_tuple(c) => format!("({})", show(p)),
        _ => show(p),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn universe(c: &str) -> Option<Vec<(Rc<str>, usize)>> {
        match c {
            "Nothing" | "Just" => Some(vec![("Nothing".into(), 0), ("Just".into(), 1)]),
            "[]" | ":" => Some(vec![("[]".into(), 0), (":".into(), 2)]),
            _ => None,
        }
    }

    fn ctor(c: &str, args: Vec<P>) -> P {
        P::Ctor(c.into(), args)
    }

    #[test]
    fn missing_constructor_is_the_witness() {
        let rows = vec![vec![ctor("Just", vec![P::Wild])]];
        let w = useful(&rows, &[P::Wild], &universe).unwrap();
        assert_eq!(show(&w[0]), "Nothing");
    }

    #[test]
    fn nested_lists() {
        // f [] = ..; f [x] = ..  misses lists of two or more.
        let rows = vec![vec![ctor("[]", vec![])], vec![ctor(":", vec![P::Wild, ctor("[]", vec![])])]];
        let w = useful(&rows, &[P::Wild], &universe).unwrap();
        assert_eq!(show(&w[0]), "_ : _ : _");
    }

    #[test]
    fn complete_match_has_no_witness() {
        let rows = vec![vec![ctor("Nothing", vec![])], vec![ctor("Just", vec![P::Wild])]];
        assert!(useful(&rows, &[P::Wild], &universe).is_none());
    }

    #[test]
    fn literals_need_a_fallback() {
        let rows = vec![vec![P::Lit("0".into())]];
        assert!(useful(&rows, &[P::Wild], &universe).is_some());
        let rows = vec![vec![P::Lit("0".into())], vec![P::Wild]];
        assert!(useful(&rows, &[P::Wild], &universe).is_none());
    }
}
