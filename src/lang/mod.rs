//! The language: lex → parse → type-check → evaluate.

mod ast;
mod check;
mod eval;
mod exhaust;
pub mod highlight;
mod lexer;
mod parser;
mod prims;
mod shadow;
mod span;
mod types;

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::sync::Arc;

pub use span::RenderedDiagnostic;
use span::{FileId, Sources};

use crate::scene::DrawCall;
use eval::{Interp, Value};

pub const PRELUDE: &str = include_str!("prelude.vl");

/// A program that passed every check and is ready to run.
pub struct Program {
    interp: Interp,
    user_src: String,
    /// `name :: type` for each of the user's definitions.
    pub user_types: Vec<(String, String)>,
    /// Problems that don't stop the program, like a `case` missing a constructor.
    pub warnings: Vec<RenderedDiagnostic>,
}

/// Compile the user's source together with the prelude.
///
/// With `previous`, values of definitions that haven't changed are taken from
/// it instead of being computed again: a definition is unchanged if its
/// tokens, its type, the data types it uses and (recursively) everything it
/// refers to are the same. Editing one model doesn't rebuild the others' meshes.
pub fn compile(user_src: &str, previous: Option<&Program>) -> Result<Program, Vec<RenderedDiagnostic>> {
    compile_with_info(user_src, previous).0
}

/// `data (,) a b = (,) a b`, and so on: tuples are ordinary data types with
/// names the parser produces for `(a, b)`.
fn tuple_decls() -> Vec<ast::Decl> {
    let span = span::Span::new(FileId::Prelude, 0, 0);
    (2..=parser::MAX_TUPLE)
        .map(|n| {
            let params: Vec<String> = (0..n).map(|i| format!("t{i}")).collect();
            let fields = params.iter().map(|p| ast::TypeExpr::Var(p.clone(), span)).collect();
            ast::Decl::Data(ast::DataDecl {
                name: parser::tuple_name(n),
                span,
                params,
                ctors: vec![ast::CtorDecl { name: parser::tuple_name(n), span, fields: ast::CtorFields::Positional(fields) }],
                fingerprint: n as u64,
            })
        })
        .collect()
}

/// What the editor shows besides diagnostics. Available even when the program
/// has errors (as far as checking got).
#[derive(Default, Clone)]
pub struct EditorInfo {
    /// Byte range of a name in the user's program, and `name :: type`.
    pub hovers: Vec<(usize, usize, String)>,
    /// Names in scope at the top level, with their types, for completion.
    pub names: Vec<(String, String)>,
}

/// Everything up to (not including) building the interpreter.
struct Analysis {
    prelude: Vec<ast::Decl>,
    user: Vec<ast::Decl>,
    shadowed: std::collections::HashSet<String>,
    checked: check::CheckOutput,
    info: EditorInfo,
    /// Errors and warnings, in order.
    diagnostics: Vec<RenderedDiagnostic>,
}

fn analyse(user_src: &str) -> Analysis {
    let mut diags = Vec::new();

    let prelude_toks = lexer::lex(PRELUDE, FileId::Prelude, &mut diags);
    let mut prelude = parser::parse(prelude_toks, &mut diags);
    prelude.decls.splice(0..0, tuple_decls());
    let user_toks = lexer::lex(user_src, FileId::User, &mut diags);
    let user = parser::parse(user_toks, &mut diags);
    let shadowed = shadow::shadow(&mut prelude.decls, &user.decls);

    let mut checked = check::check(&prelude.decls, &user.decls, &user.broken, &mut diags);
    let info = EditorInfo { hovers: std::mem::take(&mut checked.hovers), names: std::mem::take(&mut checked.names) };

    let sources = Sources { prelude: PRELUDE, user: user_src };
    let mut rendered: Vec<RenderedDiagnostic> = diags.iter().map(|d| sources.render(d)).collect();
    rendered.sort_by_key(|d| (d.file == FileId::User, d.line, d.col));
    rendered.dedup_by(|a, b| a.line == b.line && a.col == b.col && a.message == b.message);
    Analysis { prelude: prelude.decls, user: user.decls, shadowed, checked, info, diagnostics: rendered }
}

/// Type-check without building anything to run: the diagnostics (errors and
/// warnings) and what the editor shows. For on-demand mode, where edits are
/// checked as you type but only run when asked.
pub fn check_only(user_src: &str) -> (Vec<RenderedDiagnostic>, EditorInfo) {
    let a = analyse(user_src);
    (a.diagnostics, a.info)
}

pub fn compile_with_info(user_src: &str, previous: Option<&Program>) -> (Result<Program, Vec<RenderedDiagnostic>>, EditorInfo) {
    let Analysis { prelude, user, shadowed, mut checked, info, diagnostics: rendered } = analyse(user_src);
    if rendered.iter().any(|d| !d.warning) {
        return (Err(rendered), info);
    }

    let decls: Vec<ast::Decl> = prelude.into_iter().chain(user).collect();
    let keys = definition_keys(&decls, &checked.globals);
    let mut dict_params = std::mem::take(&mut checked.dict_params);
    let mut bindings = Vec::new();
    for d in decls {
        let (own, synthesized) = match d {
            ast::Decl::Bind(b) => (Some(b), Vec::new()),
            ast::Decl::Class(c) => (None, c.defaults.into_iter().map(|(_, b)| b).collect()),
            ast::Decl::Instance(i) => (None, i.methods.into_iter().map(|(_, b)| b).collect()),
            _ => (None, Vec::new()),
        };
        for (b, is_own) in own.into_iter().map(|b| (b, true)).chain(synthesized.into_iter().map(|b| (b, false))) {
            let params = dict_params.remove(&b.name).unwrap_or_default();
            // Functions are cheap to rebuild (they're just closures), and so
            // are definitions that wait for dictionaries, so only values are
            // kept. Instance methods are rebuilt too.
            let key = match b.expr.kind {
                ast::ExprKind::Lam(_) => None,
                _ if !params.is_empty() || !is_own => None,
                _ => keys.get(&b.name).copied(),
            };
            bindings.push((b.name, b.expr, key, params));
        }
    }
    let kept = previous.map(|p| p.interp.kept_values());
    let interp = match Interp::new(bindings, &checked.methods, checked.ctors, kept.as_deref(), &shadowed) {
        Ok(i) => i,
        Err(message) => return (Err(vec![RenderedDiagnostic::unlocated(message, false)]), info),
    };
    drop(kept);
    (Ok(Program { interp, user_src: user_src.to_string(), user_types: checked.user_types, warnings: rendered }), info)
}

/// A key per top-level definition that changes whenever its value could.
fn definition_keys(decls: &[ast::Decl], globals: &[check::GlobalInfo]) -> HashMap<String, u64> {
    let mut fingerprints: HashMap<&str, u64> = HashMap::new();
    let mut data: HashMap<&str, u64> = HashMap::new();
    // A class's methods behave as its declaration and instances say.
    let mut classes: HashMap<&str, Vec<u64>> = HashMap::new();
    for d in decls {
        match d {
            ast::Decl::Bind(b) => {
                fingerprints.insert(&b.name, b.fingerprint);
            }
            ast::Decl::Data(dd) => {
                data.insert(&dd.name, dd.fingerprint);
            }
            ast::Decl::Class(c) => classes.entry(&c.name).or_default().push(c.fingerprint),
            ast::Decl::Instance(i) => classes.entry(&i.class).or_default().push(i.fingerprint),
            _ => {}
        }
    }
    let mut keys: HashMap<String, u64> = HashMap::new();
    let mut i = 0;
    while i < globals.len() {
        // Members of a recursive group share one key.
        let group = globals[i].group;
        let members: Vec<&check::GlobalInfo> = globals[i..].iter().take_while(|g| g.group == group).collect();
        let mut h = DefaultHasher::new();
        for m in &members {
            (&m.name, fingerprints.get(m.name.as_str()), &m.ty).hash(&mut h);
            for dep in &m.deps {
                if !members.iter().any(|o| &o.name == dep) {
                    keys.get(dep).hash(&mut h);
                }
            }
            for t in &m.data_types {
                (t, data.get(t.as_str())).hash(&mut h);
            }
            for c in &m.classes {
                (c, classes.get(c.as_str())).hash(&mut h);
            }
        }
        let group_key = h.finish();
        for m in &members {
            let mut h = DefaultHasher::new();
            (group_key, &m.name).hash(&mut h);
            keys.insert(m.name.clone(), h.finish());
        }
        i += members.len();
    }
    keys
}

impl Program {
    /// Evaluate `scene` for one frame.
    pub fn scene(&self, time: f32, aspect: f32) -> Result<Vec<Rc<DrawCall>>, RenderedDiagnostic> {
        self.interp.reset_budget();
        let unlocated = |m: String| RenderedDiagnostic::unlocated(m, true);
        let frame = self
            .interp
            .record("Frame", &[("time", Value::F32(time)), ("aspect", Value::F32(aspect))])
            .map_err(unlocated)?;
        let sources = Sources { prelude: PRELUDE, user: &self.user_src };
        let result = self
            .interp
            .global("scene")
            .and_then(|scene| self.interp.apply(&scene, frame))
            .map_err(|e| sources.render_runtime(e.span, e.message))?;
        let Value::List(items) = result else { return Err(unlocated("`scene` must return a list".into())) };
        items
            .as_slice()
            .iter()
            .map(|v| match v {
                Value::DrawCall(d) => Ok(d.clone()),
                other => Err(unlocated(format!("`scene` returned something that isn't a DrawCall: {}", eval::show(other)))),
            })
            .collect()
    }

    pub fn has_scene(&self) -> bool {
        self.user_types.iter().any(|(n, _)| n == "scene")
    }

    pub fn has_part(&self) -> bool {
        self.user_types.iter().any(|(n, _)| n == "part")
    }

    /// Evaluate `part` (just the construction tree: the geometry is built
    /// elsewhere), with what `trace` printed meanwhile.
    pub fn part(&self) -> Result<(Arc<crate::cad::Solid>, Vec<String>), RenderedDiagnostic> {
        self.interp.reset_budget();
        let sources = Sources { prelude: PRELUDE, user: &self.user_src };
        let v = self.interp.global("part").map_err(|e| sources.render_runtime(e.span, e.message))?;
        match v {
            Value::Solid(s) => Ok((s, self.interp.traces())),
            other => Err(RenderedDiagnostic::unlocated(format!("`part` must be a Solid, not {}", eval::show(&other)), true)),
        }
    }

    /// What `trace` printed during the last `scene` call.
    pub fn traces(&self) -> Vec<String> {
        self.interp.traces()
    }

    /// How many definitions were taken from the previous version.
    pub fn reused(&self) -> usize {
        self.interp.reused
    }

    #[cfg(test)]
    fn describe(&self, e: eval::RtError) -> String {
        let sources = Sources { prelude: PRELUDE, user: &self.user_src };
        sources.render_runtime(e.span, e.message).to_string()
    }

    /// Evaluate a top-level definition and show its value (for tests).
    #[cfg(test)]
    fn value_of(&self, name: &str) -> Result<String, String> {
        self.interp.reset_budget();
        self.interp.global(name).map(|v| eval::show(&v)).map_err(|e| self.describe(e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = include_str!("../example.vl");

    fn errors(src: &str) -> Vec<String> {
        match compile(src, None) {
            Ok(_) => Vec::new(),
            Err(ds) => ds.iter().filter(|d| !d.warning).map(|d| d.to_string()).collect(),
        }
    }

    fn warnings(src: &str) -> Vec<String> {
        match compile(src, None) {
            Ok(p) => p.warnings.iter().map(|d| d.to_string()).collect(),
            Err(ds) => panic!("unexpected errors: {:#?}", ds.iter().map(|d| d.to_string()).collect::<Vec<_>>()),
        }
    }

    fn program(src: &str) -> Program {
        match compile(src, None) {
            Ok(p) => p,
            Err(ds) => panic!("unexpected errors: {:#?}", ds.iter().map(|d| d.to_string()).collect::<Vec<_>>()),
        }
    }

    fn types_of(src: &str) -> Vec<(String, String)> {
        program(src).user_types
    }

    fn type_of(src: &str, name: &str) -> String {
        types_of(src).into_iter().find(|(n, _)| n == name).unwrap().1
    }

    /// Evaluate `name` in a program made of `defs` plus an empty scene.
    fn value(defs: &str, name: &str) -> String {
        let src = format!("{EMPTY_SCENE}\n{defs}\n");
        program(&src).value_of(name).unwrap_or_else(|e| panic!("{e}"))
    }

    const EMPTY_SCENE: &str = "\nscene frame = []\n";

    #[test]
    fn every_primitive_is_declared_and_implemented() {
        let declared: Vec<&str> = PRELUDE
            .lines()
            .filter_map(|l| l.strip_prefix("primitive "))
            .map(|l| l.split_whitespace().next().unwrap())
            .collect();
        let implemented: Vec<&str> = prims::PRIMS.iter().map(|(n, _)| *n).collect();
        for d in &declared {
            assert!(implemented.contains(d), "`{d}` is declared but not implemented");
        }
        for i in &implemented {
            assert!(declared.contains(i), "`{i}` is implemented but not declared");
        }
    }

    #[test]
    fn prelude_has_no_warnings() {
        assert_eq!(warnings(EMPTY_SCENE), Vec::<String>::new());
    }

    #[test]
    fn example_compiles_and_draws() {
        let program = program(EXAMPLE);
        assert!(program.warnings.is_empty(), "{:?}", program.warnings);
        let draws = program.scene(1.0, 1.5).unwrap();
        assert_eq!(draws.len(), 2);
        assert_eq!(draws[0].mesh.vertex_count(), 8);
        assert_eq!(draws[0].mesh.indices.len(), 24);
        assert_eq!(draws[0].mesh.stride(), 20); // Vec3 + Vec2
        assert_eq!(draws[1].mesh.stride(), 28); // Vec3 + Vec4
    }

    #[test]
    fn example_types_are_inferred() {
        let types = types_of(EXAMPLE);
        let get = |n: &str| types.iter().find(|(name, _)| name == n).unwrap().1.clone();
        assert_eq!(get("h"), "F32");
        assert_eq!(get("vertices"), "[Vertex]");
        assert_eq!(get("indices"), "[U32]");
        assert_eq!(get("cube"), "Model Vertex");
        assert_eq!(get("line"), "Vec3 -> Vec3 -> Vec4 -> [ColorVertex]");
        assert_eq!(get("scene"), "Frame -> [DrawCall]");
    }

    #[test]
    fn mesh_is_reused_across_frames() {
        let program = program(EXAMPLE);
        let a = program.scene(0.0, 1.0).unwrap();
        let b = program.scene(2.0, 1.0).unwrap();
        assert!(Rc::ptr_eq(&a[0].mesh, &b[0].mesh));
        assert_ne!(a[0].mvp, b[0].mvp);
    }

    #[test]
    fn polymorphism_and_defaults() {
        let src = format!(
            "{EMPTY_SCENE}
twice f x = f (f x)
n = twice (\\k -> k + 1) 1
v = twice (\\k -> k * 2.0) (vec3 1 2 3)
half x = x / 2
"
        );
        let types = types_of(&src);
        let get = |n: &str| types.iter().find(|(name, _)| name == n).unwrap().1.clone();
        assert_eq!(get("twice"), "(a -> a) -> a -> a");
        assert_eq!(get("n"), "I32");
        assert_eq!(get("v"), "Vec3");
        assert_eq!(get("half"), "F32 -> F32");
    }

    #[test]
    fn signature_too_general_is_rejected() {
        let src = format!("{EMPTY_SCENE}\nf :: a -> a\nf x = x + 1.0\n");
        let errs = errors(&src);
        assert!(errs.iter().any(|e| e.contains("more general")), "{errs:?}");
    }

    #[test]
    fn type_errors_point_at_the_problem() {
        let src = format!("{EMPTY_SCENE}\nbad = vec3 1 \"two\" 3\n");
        let errs = errors(&src);
        assert_eq!(errs.len(), 1, "{errs:?}");
        assert!(errs[0].contains("line 4:14") && errs[0].contains("expected `F32`, found `String`"), "{errs:?}");
    }

    #[test]
    fn float_literal_cannot_be_an_index() {
        let src = format!(
            "{EMPTY_SCENE}
data V = V {{ p :: Vec3 }}
m = mesh TriangleList [V (vec3 0 0 0)] [0, 1.5]
"
        );
        let errs = errors(&src);
        assert!(errs.iter().any(|e| e.contains("decimal number can't have type `U32`")), "{errs:?}");
    }

    #[test]
    fn vertex_fields_must_fit_in_a_vertex_buffer() {
        let src = format!(
            "{EMPTY_SCENE}
data V = V {{ p :: Vec3, name :: String }}
m = mesh TriangleList [V (vec3 0 0 0) \"a\"] [0]
"
        );
        let errs = errors(&src);
        assert!(errs.iter().any(|e| e.contains("field `name`") && e.contains("vertex buffer")), "{errs:?}");
    }

    #[test]
    fn one_broken_line_does_not_hide_the_rest() {
        let src = format!("{EMPTY_SCENE}\nbroken = vec3 (1\ngood = vec3 1 2 3\nalsoBad = good + 1.0\n");
        let errs = errors(&src);
        assert_eq!(errs.len(), 2, "{errs:?}");
        assert!(errs[0].contains("line 4"), "{errs:?}");
        assert!(errs[1].contains("line 6") && errs[1].contains("`+`"), "{errs:?}");
    }

    #[test]
    fn references_to_broken_definitions_are_not_reported() {
        let src = format!("{EMPTY_SCENE}\nbroken = (\nuser = broken\n");
        assert_eq!(errors(&src).len(), 1);
    }

    #[test]
    fn records_report_missing_fields() {
        let src = format!("{EMPTY_SCENE}\nc = Perspective {{ fovy = 1.0 }}\n");
        let errs = errors(&src);
        assert!(errs.iter().any(|e| e.contains("missing `zNear`, `zFar`")), "{errs:?}");
    }

    #[test]
    fn runtime_errors_have_locations() {
        let src = "data V = V { p :: Vec3, c :: Vec4 }\n\
                   m = mesh TriangleList [V (vec3 0 0 0) (vec4 1 1 1 1)] [0, 3]\n\
                   scene frame = [drawMesh VertexColor identity identity m]\n";
        let err = program(src).scene(0.0, 1.0).unwrap_err().to_string();
        assert!(err.contains("index 3 is out of range") && err.contains("line 2"), "{err}");
    }

    #[test]
    fn material_and_layout_must_match() {
        let src = "data V = V { p :: Vec3, c :: Vec4 }\n\
                   m = mesh TriangleList [V (vec3 0 0 0) (vec4 1 1 1 1)] [0]\n\
                   scene frame = [drawMesh (Textured (image \"x.png\")) identity identity m]\n";
        let err = program(src).scene(0.0, 1.0).unwrap_err().to_string();
        assert!(err.contains("Textured material expects"), "{err}");
    }

    // ---- conditionals and comparisons ------------------------------------

    #[test]
    fn if_and_comparisons() {
        let defs = "sign x = if x < 0 then -1 else if x == 0 then 0 else 1\n\
                    s = [sign (-5), sign 0, sign 7]\n\
                    both = 1 < 2 && not (3 >= 4) || False";
        let src = format!("{EMPTY_SCENE}\n{defs}\n");
        assert_eq!(type_of(&src, "sign"), "I32 -> I32");
        assert_eq!(value(defs, "s"), "[-1, 0, 1]");
        assert_eq!(value(defs, "both"), "True");
    }

    #[test]
    fn comparison_errors() {
        let errs = errors(&format!("{EMPTY_SCENE}\nbad = 1 < 2 < 3\n"));
        assert!(errs.iter().any(|e| e.contains("can't be chained")), "{errs:?}");
        let errs = errors(&format!("{EMPTY_SCENE}\nbad = vec3 1 2 3 < vec3 1 2 3\n"));
        assert!(errs.iter().any(|e| e.contains("not `Vec3`")), "{errs:?}");
        let errs = errors(&format!("{EMPTY_SCENE}\nbad = (\\x -> x) == (\\x -> x)\n"));
        assert!(errs.iter().any(|e| e.contains("functions can't be compared")), "{errs:?}");
        let errs = errors(&format!("{EMPTY_SCENE}\nbad = if 1 then 2 else 3\n"));
        assert!(errs.iter().any(|e| e.contains("can't have type `Bool`")), "{errs:?}");
        let errs = errors(&format!("{EMPTY_SCENE}\nbad = if \"yes\" then 2 else 3\n"));
        assert!(errs.iter().any(|e| e.contains("expected `Bool`, found `String`")), "{errs:?}");
    }

    // ---- pattern matching --------------------------------------------------

    const SHAPES: &str = "data Shape = Circle F32 | Square F32 | Empty\n";

    #[test]
    fn case_expressions() {
        let defs = format!(
            "{SHAPES}area s = case s of\n  Circle r -> pi * r * r\n  Square a -> a * a\n  Empty -> 0\n\
             areas = map area [Square 2, Empty]"
        );
        assert_eq!(value(&defs, "areas"), "[4.0, 0.0]");
    }

    #[test]
    fn equations_with_patterns() {
        let defs = "len [] = 0\nlen (_ : xs) = 1 + len xs\n\
                    firstTwo (a : b : _) = [a, b]\nfirstTwo xs = xs\n\
                    n = len [5, 6, 7]\nf = firstTwo [1, 2, 3]\ng = firstTwo [9]";
        let src = format!("{EMPTY_SCENE}\n{defs}\n");
        assert_eq!(type_of(&src, "len"), "[a] -> I32");
        assert_eq!(value(defs, "n"), "3");
        assert_eq!(value(defs, "f"), "[1, 2]");
        assert_eq!(value(defs, "g"), "[9]");
    }

    #[test]
    fn records_literals_and_nested_patterns() {
        let defs = "describe 0 = \"zero\"\ndescribe 1 = \"one\"\ndescribe _ = \"many\"\n\
                    eyeX (Camera { eye = e }) = dot e (vec3 1 0 0)\n\
                    c = Camera { eye = vec3 3 2 1, center = vec3 0 0 0, up = vec3 0 1 0, perspective = Perspective 1 0.1 10 }\n\
                    ds = map describe [0, 1, 2]\nx = eyeX c";
        assert_eq!(value(defs, "ds"), "[\"zero\", \"one\", \"many\"]");
        assert_eq!(value(defs, "x"), "3.0");
    }

    #[test]
    fn guards_and_where() {
        let defs = "classify n\n  | n < small = \"small\"\n  | n < big = \"medium\"\n  | otherwise = \"big\"\n  where\n    small = 10\n    big = small * 10\n\
                    cs = map classify [3, 30, 300]";
        assert_eq!(value(defs, "cs"), "[\"small\", \"medium\", \"big\"]");
    }

    #[test]
    fn lambda_patterns() {
        let defs = format!("{SHAPES}radii = map (\\(Circle r) -> r) [Circle 1, Circle 2]");
        assert_eq!(value(&defs, "radii"), "[1.0, 2.0]");
    }

    #[test]
    fn missing_cases_are_warnings() {
        let src = format!("{EMPTY_SCENE}{SHAPES}area s = case s of\n  Circle r -> r\n  Square a -> a\n");
        let ws = warnings(&src);
        assert!(ws.iter().any(|w| w.contains("doesn't handle `Empty`")), "{ws:?}");

        let src = format!("{EMPTY_SCENE}\nhead (x : _) = x\n");
        let ws = warnings(&src);
        assert!(ws.iter().any(|w| w.contains("`head` has no equation for `head []`")), "{ws:?}");

        let src = format!("{EMPTY_SCENE}\nf n | n > 0 = 1\n");
        let ws = warnings(&src);
        assert!(ws.iter().any(|w| w.contains("otherwise")), "{ws:?}");

        let src = format!("{EMPTY_SCENE}\ng _ = 1\ng 0 = 2\n");
        let ws = warnings(&src);
        assert!(ws.iter().any(|w| w.contains("never used")), "{ws:?}");
    }

    #[test]
    fn unmatched_values_are_runtime_errors() {
        let src = format!("{EMPTY_SCENE}\nhead (x : _) = x\nh = head []\n");
        let err = program(&src).value_of("h").unwrap_err();
        assert!(err.contains("`head` has no equation for `head []`"), "{err}");
    }

    #[test]
    fn pattern_type_errors() {
        let errs = errors(&format!("{EMPTY_SCENE}{SHAPES}f (Circle a b) = a\n"));
        assert!(errs.iter().any(|e| e.contains("`Circle` has 1 field(s)")), "{errs:?}");
        let errs = errors(&format!("{EMPTY_SCENE}{SHAPES}f (Circle r) = r\nf [] = 0\n"));
        assert!(errs.iter().any(|e| e.contains("type mismatch")), "{errs:?}");
        let errs = errors(&format!("{EMPTY_SCENE}\nf x x = x\n"));
        assert!(errs.iter().any(|e| e.contains("appears twice")), "{errs:?}");
        let errs = errors(&format!("{EMPTY_SCENE}\nf x = 1\nf x y = 2\n"));
        assert!(errs.iter().any(|e| e.contains("has 2 parameter(s)")), "{errs:?}");
    }

    // ---- let, where, sections, aliases -------------------------------------

    #[test]
    fn recursive_let() {
        let defs = "total = let go n = if n == 0 then 0 else n + go (n - 1) in go 10\n\
                    evens = let isEven n = if n == 0 then True else isOdd (n - 1)\n\
                    \x20           isOdd n = if n == 0 then False else isEven (n - 1)\n\
                    \x20       in filter isEven (range 0 7)";
        assert_eq!(value(defs, "total"), "55");
        assert_eq!(value(defs, "evens"), "[0, 2, 4, 6]");
    }

    #[test]
    fn local_signatures() {
        let defs = "f x = g x\n  where\n    g :: F32 -> F32\n    g y = y * 2\nr = f 4";
        assert_eq!(value(defs, "r"), "8.0");
    }

    #[test]
    fn operator_sections_and_infix() {
        let defs = "a = map (* 2) [1, 2, 3]\nb = map (10 -) [1, 2]\nc = foldl (+) 0 [1, 2, 3]\n\
                    d = 7 `mod` 3\ne = length $ [1, 2] ++ [3]\nf = (:) 1 [2]\ng = map (`mod` 2) [3, 4]";
        assert_eq!(value(defs, "a"), "[2, 4, 6]");
        assert_eq!(value(defs, "b"), "[9, 8]");
        assert_eq!(value(defs, "c"), "6");
        assert_eq!(value(defs, "d"), "1");
        assert_eq!(value(defs, "e"), "3");
        assert_eq!(value(defs, "f"), "[1, 2]");
        assert_eq!(value(defs, "g"), "[1, 0]");
    }

    #[test]
    fn type_aliases() {
        let src = format!("{EMPTY_SCENE}\ntype Color = Vec4\ntype Pair a = [a]\nred :: Color\nred = vec4 1 0 0 1\np :: Pair F32\np = [1, 2]\n");
        assert_eq!(type_of(&src, "red"), "Vec4");
        assert_eq!(type_of(&src, "p"), "[F32]");
        let errs = errors(&format!("{EMPTY_SCENE}\ntype Loop = [Loop]\nx :: Loop\nx = []\n"));
        assert!(errs.iter().any(|e| e.contains("refers to itself")), "{errs:?}");
    }

    #[test]
    fn prelude_list_functions() {
        let defs = "a = foldr (\\x acc -> x : acc) [] [1, 2]\nb = any (> 2) [1, 3]\nc = all (> 2) [1, 3]\n\
                    d = sum [1, 2.5]\ne = reverse (take 2 (drop 1 [1, 2, 3, 4]))\nf = null []";
        assert_eq!(value(defs, "a"), "[1, 2]");
        assert_eq!(value(defs, "b"), "True");
        assert_eq!(value(defs, "c"), "False");
        assert_eq!(value(defs, "d"), "3.5");
        assert_eq!(value(defs, "e"), "[3, 2]");
        assert_eq!(value(defs, "f"), "True");
    }

    // ---- recursion limits ------------------------------------------------

    #[test]
    fn deep_recursion_works() {
        let defs = "count n = if n == 0 then 0 else 1 + count (n - 1)\nc = count 30000";
        assert_eq!(value(defs, "c"), "30000");
    }

    #[test]
    fn runaway_recursion_is_an_error() {
        let src = format!("{EMPTY_SCENE}\nloop n = loop (n + 1)\nx = loop 0\n");
        let err = program(&src).value_of("x").unwrap_err();
        assert!(err.contains("base case"), "{err}");
    }

    // ---- incremental re-evaluation -----------------------------------------

    #[test]
    fn unchanged_definitions_keep_their_values() {
        let first = program(EXAMPLE);
        let a = first.scene(0.0, 1.0).unwrap();

        // Change only the axes' colour: the cube's mesh must be the same object.
        let edited = EXAMPLE.replace("(vec4 1 0.2 0.2 1)", "(vec4 1 1 0.2 1)");
        assert_ne!(edited, EXAMPLE);
        let second = compile(&edited, Some(&first)).unwrap_or_else(|_| panic!());
        assert!(second.reused() > 0);
        let b = second.scene(0.0, 1.0).unwrap();
        assert!(Rc::ptr_eq(&a[0].mesh, &b[0].mesh), "the cube was rebuilt");
        assert!(!Rc::ptr_eq(&a[1].mesh, &b[1].mesh), "the axes weren't rebuilt");

        // Comments and spacing don't count as changes.
        let spaced = EXAMPLE.replace("h = 0.5", "h   =   0.5   -- half");
        let third = compile(&spaced, Some(&first)).unwrap_or_else(|_| panic!());
        let c = third.scene(0.0, 1.0).unwrap();
        assert!(Rc::ptr_eq(&a[0].mesh, &c[0].mesh));

        // A dependency's change does count.
        let resized = EXAMPLE.replace("h = 0.5", "h = 0.75");
        let fourth = compile(&resized, Some(&first)).unwrap_or_else(|_| panic!());
        let d = fourth.scene(0.0, 1.0).unwrap();
        assert!(!Rc::ptr_eq(&a[0].mesh, &d[0].mesh));
    }

    #[test]
    fn vector_components() {
        let defs = "v = vec4 1 2 3 4\nx = v.x\nzyx = v.zyx\nlen3 :: Vec3 -> F32\nlen3 p = sqrt (p.x * p.x + p.y * p.y + p.z * p.z)\nl = len3 (vec3 3 4 0)";
        let src = format!("{EMPTY_SCENE}\n{defs}\n");
        assert_eq!(type_of(&src, "zyx"), "Vec3");
        assert_eq!(value(defs, "x"), "1.0");
        assert_eq!(value(defs, "zyx"), "vec3 3 2 1");
        assert_eq!(value(defs, "l"), "5.0");
        let errs = errors(&format!("{EMPTY_SCENE}\nbad = (vec2 1 2).z\n"));
        assert!(errs.iter().any(|e| e.contains("no component `z`")), "{errs:?}");
        let errs = errors(&format!("{EMPTY_SCENE}\nlen p = p.x\n"));
        assert!(errs.iter().any(|e| e.contains("which vector `.x`")), "{errs:?}");
    }

    // ---- tuples, strings, show, trace ---------------------------------------

    #[test]
    fn tuples() {
        let defs = "p = (1, \"one\")\nswap (a, b) = (b, a)\nq = swap p\n\
                    pairs = zip [1, 2] [vec2 0 0, vec2 1 1]\nfirsts = map fst pairs\n\
                    t = indexed [\"a\", \"b\"]\nmk = (,,) 1 2\nm = mk 3";
        let src = format!("{EMPTY_SCENE}\n{defs}\n");
        assert_eq!(type_of(&src, "p"), "(I32, String)");
        assert_eq!(type_of(&src, "swap"), "(a, b) -> (b, a)");
        assert_eq!(type_of(&src, "pairs"), "[(I32, Vec2)]");
        assert_eq!(value(defs, "q"), "(\"one\", 1)");
        assert_eq!(value(defs, "firsts"), "[1, 2]");
        assert_eq!(value(defs, "t"), "[(0, \"a\"), (1, \"b\")]");
        assert_eq!(value(defs, "m"), "(1, 2, 3)");

        let ann = format!("{EMPTY_SCENE}\nf :: (F32, [I32]) -> F32\nf (x, _) = x\n");
        assert!(errors(&ann).is_empty(), "{:?}", errors(&ann));
        let errs = errors(&format!("{EMPTY_SCENE}\nbig = (1, 2, 3, 4, 5)\n"));
        assert!(errs.iter().any(|e| e.contains("at most 4")), "{errs:?}");
        let w = warnings(&format!("{EMPTY_SCENE}\nf (0, y) = y\n"));
        assert!(w.iter().any(|e| e.contains("(_, _)")), "{w:?}");
    }

    #[test]
    fn strings_show_and_trace() {
        let defs = "greet n = \"hello \" ++ n\ng = greet \"you\"\nlate = map (\\s -> s ++ \"!\") [\"a\", \"b\"]\n\
                    j = join \", \" [\"x\", \"y\", \"z\"]\ns = show [1, 2]\nc = show (Perspective 1 0.1 10)\n\
                    app xs ys = xs ++ ys";
        let src = format!("{EMPTY_SCENE}\n{defs}\n");
        assert_eq!(type_of(&src, "greet"), "String -> String");
        assert_eq!(type_of(&src, "app"), "[a] -> [a] -> [a]");
        assert_eq!(value(defs, "g"), "\"hello you\"");
        assert_eq!(value(defs, "late"), "[\"a!\", \"b!\"]");
        assert_eq!(value(defs, "j"), "\"x, y, z\"");
        assert_eq!(value(defs, "s"), "\"[1, 2]\"");
        assert_eq!(value(defs, "c"), "\"Perspective { fovy = 1.0, zNear = 0.1, zFar = 10.0 }\"");
        let errs = errors(&format!("{EMPTY_SCENE}\nbad = 1.0 ++ 2.0\n"));
        assert!(errs.iter().any(|e| e.contains("`++` joins lists or strings")), "{errs:?}");

        let src = "scene frame = trace (\"t = \" ++ show frame.time) []\n";
        let p = program(src);
        p.scene(1.5, 1.0).unwrap();
        assert_eq!(p.traces(), vec!["t = 1.5".to_string()]);
        p.scene(2.0, 1.0).unwrap();
        assert_eq!(p.traces(), vec!["t = 2.0".to_string()], "traces are per frame");
    }

    #[test]
    fn instancing_and_blending() {
        let src = "data V = V { p :: Vec3 }\ndata I = I { m :: Mat4, c :: Vec4 }\n\
                   m = mesh TriangleList [V (vec3 0 0 0), V (vec3 1 0 0), V (vec3 0 1 0)] [0, 1, 2]\n\
                   mat = Custom (shader \"x.wgsl\") noUniforms []\n\
                   scene frame = [withBlend Additive (instanced [I identity (vec4 1 1 1 1), I (translate (vec3 1 0 0)) (vec4 1 0 0 1)] (drawMesh mat identity identity m))]\n";
        let draws = program(src).scene(0.0, 1.0).unwrap();
        let inst = draws[0].instances.as_ref().unwrap();
        assert_eq!(inst.count, 2);
        assert_eq!(inst.layout, [crate::scene::VertexFormat::Vec4; 5], "a Mat4 is four columns");
        assert_eq!(inst.bytes.len(), 2 * 5 * 16);
        assert_eq!(draws[0].blend, crate::scene::Blend::Additive);

        let errs = errors("data V = V { p :: Vec3 }\ndata I = I { name :: String }\n\
                           m = mesh TriangleList [V (vec3 0 0 0)] [0]\n\
                           scene frame = [instanced [I \"a\"] (drawMesh VertexColor identity identity m)]\n");
        assert!(errs.iter().any(|e| e.contains("can't go in an instance buffer")), "{errs:?}");
    }

    #[test]
    fn render_texture() {
        let src = "data V = V { p :: Vec3, uv :: Vec2 }\n\
                   m = mesh TriangleList [V (vec3 0 0 0) (vec2 0 0), V (vec3 1 0 0) (vec2 1 0), V (vec3 0 1 0) (vec2 0 1)] [0, 1, 2]\n\
                   inner = renderTexture 64 32 (vec4 1 0 0 1) [drawMesh (Textured (image \"a.png\")) identity identity m]\n\
                   scene frame = [drawMesh (Textured inner) identity identity m]\n";
        let draws = program(src).scene(0.0, 1.0).unwrap();
        let crate::scene::Material::Textured(crate::scene::ImageRef::Rendered(r)) = &draws[0].material else {
            panic!("expected a rendered texture, got {:?}", draws[0].material)
        };
        assert_eq!(r.size, [64, 32]);
        assert_eq!(r.draws.len(), 1);

        let src = "scene frame = let i = renderTexture 0 10 (vec4 0 0 0 1) [] in []\n";
        assert!(program(src).scene(0.0, 1.0).is_ok(), "unused, so never built");
        let src = "data V = V { p :: Vec3, uv :: Vec2 }\n\
                   m = mesh TriangleList [V (vec3 0 0 0) (vec2 0 0)] [0]\n\
                   scene frame = [drawMesh (Textured (renderTexture 0 10 (vec4 0 0 0 1) [])) identity identity m]\n";
        let err = program(src).scene(0.0, 1.0).unwrap_err().to_string();
        assert!(err.contains("1 to 4096 pixels"), "{err}");
    }

    // ---- type classes ----------------------------------------------------

    const CLASS_SHAPES: &str = "
data Circle = Circle F32
data Square = Square F32

class Shape a where
  area :: a -> F32
  name :: a -> String
  describe :: a -> String
  describe x = name x ++ \" of area \" ++ show (area x)

instance Shape Circle where
  area (Circle r) = 3 * r * r
  name _ = \"circle\"

instance Shape Square where
  area (Square s) = s * s
  name _ = \"square\"
  describe s = \"a square\"
";

    #[test]
    fn classes_dispatch_by_type() {
        let defs = format!("{CLASS_SHAPES}\nbig = area (Circle 2)\nsmall = area (Square 3)\n");
        assert_eq!(value(&defs, "big"), "12.0");
        assert_eq!(value(&defs, "small"), "9.0");
        // A default method, and an instance's own version of it.
        let defs = format!("{CLASS_SHAPES}\nd1 = describe (Circle 1)\nd2 = describe (Square 1)\n");
        assert_eq!(value(&defs, "d1"), "\"circle of area 3.0\"");
        assert_eq!(value(&defs, "d2"), "\"a square\"");
    }

    #[test]
    fn constrained_functions() {
        // Inferred: `total` takes the dictionary for `Shape a`.
        let src = format!("{EMPTY_SCENE}{CLASS_SHAPES}\ntotal xs = sum (map area xs)\n");
        assert_eq!(type_of(&src, "total"), "Shape a => [a] -> F32");
        let defs = format!("{CLASS_SHAPES}\ntotal xs = sum (map area xs)\nt = total [Circle 1, Circle 2] + total [Square 2]\n");
        assert_eq!(value(&defs, "t"), "19.0");

        // Written, and used inside a local function and a lambda.
        let defs = format!(
            "{CLASS_SHAPES}\nlabel :: Shape a => a -> String\nlabel x = go x\n  where go y = \"<\" ++ name y ++ \">\"\n\
             both :: (Shape a, Shape b) => a -> b -> [String]\nboth x y = map (\\f -> f) [label x, label y]\n\
             l = both (Circle 1) (Square 1)\n"
        );
        assert_eq!(value(&defs, "l"), "[\"<circle>\", \"<square>\"]");

        // Recursion passes the dictionary on.
        let defs = format!(
            "{CLASS_SHAPES}\ncountBig n xs = case xs of\n  [] -> n\n  x : rest -> if area x > 5 then countBig (n + 1) rest else countBig n rest\n\
             c = countBig 0 [Circle 1, Circle 2, Circle 3]\n"
        );
        assert_eq!(value(&defs, "c"), "2.0");
    }

    #[test]
    fn instances_with_contexts() {
        let defs = "
data Maybe a = Nothing | Just a

class Pretty a where
  pretty :: a -> String

instance Pretty F32 where
  pretty x = show x

instance Pretty a => Pretty [a] where
  pretty xs = \"[\" ++ join \"; \" (map pretty xs) ++ \"]\"

instance (Pretty a, Pretty b) => Pretty (a, b) where
  pretty (a, b) = \"<\" ++ pretty a ++ \" & \" ++ pretty b ++ \">\"

instance Pretty a => Pretty (Maybe a) where
  pretty Nothing = \"-\"
  pretty (Just x) = pretty x

p = pretty [(1.5, [Just 2.0, Nothing]), (3.0, [])]
";
        assert_eq!(value(defs, "p"), "\"[<1.5 & [2.0; -]>; <3.0 & []>]\"");
    }

    #[test]
    fn return_type_dispatch() {
        let defs = "
class Default a where
  def :: a

instance Default F32 where
  def = 0.5

instance Default Vec3 where
  def = vec3 1 2 3

x :: F32
x = def
v = scale3 def
scale3 :: Vec3 -> Vec3
scale3 x = x * 2
";
        assert_eq!(value(defs, "x"), "0.5");
        assert_eq!(value(defs, "v"), "vec3 2 4 6");
    }

    #[test]
    fn class_errors() {
        let has = |src: &str, needle: &str| {
            let src = format!("{EMPTY_SCENE}{CLASS_SHAPES}\n{src}\n");
            let errs = errors(&src);
            assert!(errs.iter().any(|e| e.contains(needle)), "expected {needle:?} in {errs:#?}");
        };
        has("x = area 3.0", "no `instance Shape F32`");
        has("f :: a -> F32\nf x = area x", "the signature doesn't say so");
        has("instance Shape Circle where\n  area _ = 1\n  name _ = \"\"", "already an `instance Shape Circle`");
        has("data T = T\ninstance Shape T where\n  area _ = 1", "doesn't define `name`");
        has("data T = T\ninstance Shape T where\n  area _ = 1\n  name _ = \"t\"\n  volume _ = 2", "`volume` isn't a method of `Shape`");
        has("data T = T\ninstance Shape T where\n  area _ = \"big\"\n  name _ = \"t\"", "type mismatch");
        has("instance Nope Circle where\n  x = 1", "unknown class `Nope`");
        has("class Def a where\n  def :: a\ninstance Def F32 where\n  def = 1\ninstance Def I32 where\n  def = 2\nz = show def", "can't tell which `Def` instance");
        has("class Bad a where\n  bad :: F32", "must mention `a`");
        has("f x = let g :: Shape a => a -> F32\n          g y = area y in g x", "local definitions can't have class constraints");
    }

    #[test]
    fn scaling_waits_for_the_vector() {
        // `c` is only known to be a Vec3 once `map` meets `corners`.
        let src = format!(
            "{EMPTY_SCENE}corners = [vec3 1 1 1]\nf centre side = map (\\c -> centre + c * (0.5 * side)) corners\ng x = x * 2.0\n"
        );
        assert_eq!(type_of(&src, "f"), "Vec3 -> F32 -> [Vec3]");
        assert_eq!(type_of(&src, "g"), "F32 -> F32");
    }

    #[test]
    fn class_corner_cases() {
        // Instances and uses before the class; mutual recursion between
        // constrained functions; constrained functions as values.
        let defs = "
instance Size [a] where
  size xs = length xs

instance Size F32 where
  size _ = 1

evens xs = case xs of
  [] -> 0
  x : rest -> size x + odds rest
odds xs = case xs of
  [] -> 0
  x : rest -> evens rest

class Size a where
  size :: a -> I32

sizes = map size [[1.0], [2.0, 3.0], []]
e = evens [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]
fs = map (\\f -> f [1.0, 2.0]) [size, evens]
";
        assert_eq!(value(defs, "sizes"), "[1, 2, 0]");
        assert_eq!(value(defs, "e"), "5");
        assert_eq!(value(defs, "fs"), "[2, 1]");

        // A constraint on a value whose type comes from a later use.
        let defs = "
class Zero a where
  zero :: a
instance Zero F32 where
  zero = 0
instance Zero Vec2 where
  zero = vec2 0 0
z = zero
w = z + 1.5
";
        assert_eq!(value(defs, "w"), "1.5");

        // Instance for functions.
        let defs = "
class Arity a where
  arity :: a -> I32
instance Arity (a -> b) where
  arity _ = 1
n = arity (\\x -> x + 1)
";
        assert_eq!(value(defs, "n"), "1");
    }

    #[test]
    fn class_hovers_and_kept_values() {
        let src = format!("{EMPTY_SCENE}{CLASS_SHAPES}\ntotal xs = sum (map area xs)\nbig = area (Circle 2)\n");
        let (result, info) = compile_with_info(&src, None);
        let p = result.unwrap_or_else(|e| panic!("{e:?}"));
        assert!(info.hovers.iter().any(|(_, _, h)| h == "total :: Shape a => [a] -> F32"), "{:?}", info.hovers);
        assert!(info.names.iter().any(|(n, t)| n == "area" && t == "Shape a => a -> F32"));
        assert!(!info.names.iter().any(|(n, _)| n.starts_with('%')));
        assert_eq!(p.value_of("big").unwrap(), "12.0");

        // Unchanged: `big` is kept. Changing the instance it uses: rebuilt.
        let again = compile(&src, Some(&p)).unwrap();
        assert_eq!(again.reused(), p.reused() + 1);
        let edited = src.replace("area (Circle r) = 3 * r * r", "area (Circle r) = 4 * r * r");
        let after = compile(&edited, Some(&again)).unwrap();
        assert_eq!(after.value_of("big").unwrap(), "16.0");
    }

    // ---- editor support --------------------------------------------------

    #[test]
    fn hover_types_and_names() {
        let src = format!("{EMPTY_SCENE}\ntwice f x = f (f x)\nw = twice normalize (vec3 1 2 3)\nbad = vec3 1 \"x\" 3\n");
        let (result, info) = compile_with_info(&src, None);
        assert!(result.is_err(), "the error must not stop hover info");
        let at = |needle: &str, nth: usize| src.match_indices(needle).nth(nth).unwrap().0;
        let hover = |byte: usize| {
            info.hovers.iter().filter(|(s, e, _)| *s <= byte && byte < *e).min_by_key(|(s, e, _)| e - s).map(|h| h.2.clone())
        };
        // The definition shows its general type; a use shows it as used.
        assert_eq!(hover(at("twice", 0)).as_deref(), Some("twice :: (a -> a) -> a -> a"), "{:?}", info.hovers);
        assert_eq!(hover(at("twice", 1)).as_deref(), Some("twice :: (Vec3 -> Vec3) -> Vec3 -> Vec3"));
        assert_eq!(hover(at("f (f", 0)).as_deref(), Some("f :: a -> a"));
        assert!(info.names.iter().any(|(n, t)| n == "normalize" && t == "Vec3 -> Vec3"));
        assert!(info.names.iter().any(|(n, _)| n == "twice"));
    }

    // ---- custom materials ------------------------------------------------

    #[test]
    fn uniforms_must_be_records_of_gpu_types() {
        let errs = errors(&format!("{EMPTY_SCENE}\nu = uniforms 3.0\n"));
        assert!(errs.iter().any(|e| e.contains("`uniforms` needs a record")), "{errs:?}");
        let errs = errors(&format!("{EMPTY_SCENE}\ndata P = P {{ name :: String }}\nu = uniforms (P \"x\")\n"));
        assert!(errs.iter().any(|e| e.contains("uniform buffer")), "{errs:?}");
        let ok = format!("{EMPTY_SCENE}\ndata P = P {{ tint :: Vec4, model :: Mat4 }}\nu = uniforms (P (vec4 1 1 1 1) identity)\n");
        assert_eq!(errors(&ok), Vec::<String>::new());
    }

    #[test]
    fn culling_wraps_a_draw_call() {
        let src = "data V = V { p :: Vec3, c :: Vec4 }\n\
                   m = mesh TriangleList [V (vec3 0 0 0) (vec4 1 1 1 1)] [0]\n\
                   scene frame = [withCulling CullBack (drawMesh VertexColor identity identity m)]\n";
        let draws = program(src).scene(0.0, 1.0).unwrap();
        assert_eq!(draws[0].cull, crate::scene::Cull::Back);
    }

    #[test]
    fn definitions_shadow_the_prelude() {
        // `cube` and `draw` are the prelude's, but this program has its own;
        // the prelude's `draw` must still work for the prelude's own users.
        let src = "cube :: I32\ncube = 3\n\
                   map :: I32 -> I32\nmap x = x + cube\n\
                   n :: I32\nn = map 1\n\
                   total :: F32\ntotal = sum [1.0, 2.0]\n\
                   scene frame = []\n";
        let p = program(src);
        assert_eq!(p.value_of("n").unwrap(), "4");
        // `sum` uses the prelude's `foldl`, untouched.
        assert_eq!(p.value_of("total").unwrap(), "3.0");
        // Completion shows the program's own `cube`, not the prelude's.
        let (_, info) = compile_with_info(src, None);
        let cubes: Vec<&(String, String)> = info.names.iter().filter(|(n, _)| n.contains("cube")).collect();
        assert_eq!(cubes, vec![&("cube".to_string(), "I32".to_string())]);
        // A shadowed primitive is still there for the prelude: `zip` uses
        // `zipWith`, which this program redefines.
        let src = "zipWith :: I32\nzipWith = 0\nps :: [(I32, I32)]\nps = zip [1, 2] [3, 4]\nscene frame = []\n";
        assert_eq!(program(src).value_of("ps").unwrap(), "[(1, 3), (2, 4)]");
    }

    const PLATE: &str = "plate :: Solid\n\
        plate = minus (cube (vec3 10 10 2)) [moved (vec3 2 0 0) (cylinder 1 5), cylinder 1 5]\n\
        part :: Solid\npart = plate\n";

    #[test]
    fn parts_are_construction_trees() {
        let p = program(PLATE);
        assert!(p.has_part() && !p.has_scene());
        let (solid, _) = p.part().unwrap();
        let mesh = crate::cad::build_part(&solid, None, crate::cad::Quality::Final).unwrap();
        let expected = 200.0 - 2.0 * std::f64::consts::PI * 2.0;
        // The holes are 16-gons, a little smaller than circles.
        assert!((mesh.volume - expected).abs() < 0.5, "volume {}", mesh.volume);
        // Recompiling an unchanged program gives the same tree, so the
        // worker has nothing to do.
        let again = compile(PLATE, Some(&p)).unwrap();
        assert_eq!(again.part().unwrap().0.hash, solid.hash);
        // An edit to a hole changes the tree.
        let edited = compile(&PLATE.replace("vec3 2 0 0", "vec3 3 0 0"), Some(&p)).unwrap();
        assert_ne!(edited.part().unwrap().0.hash, solid.hash);
    }

    #[test]
    fn cad_queries_and_sketches() {
        let src = "box :: Solid\nbox = cube (vec3 2 4 6)\n\
                   v :: F32\nv = volume box\n\
                   top :: F32\ntop = (bounds (moved (vec3 0 0 3) box)).upper.z\n\
                   ring :: Sketch\nring = difference (circle 5) (circle 4)\n\
                   tube :: F32\ntube = volume (withSegments 400 (extrude 10 ring))\n\
                   part = box\n";
        let p = program(src);
        assert_eq!(p.value_of("v").unwrap(), "48.0");
        assert_eq!(p.value_of("top").unwrap(), "6.0");
        let tube: f32 = p.value_of("tube").unwrap().parse().unwrap();
        let exact = std::f32::consts::PI * 9.0 * 10.0;
        assert!((tube - exact).abs() / exact < 0.001, "tube volume {tube}");
        assert_eq!(p.value_of("ring").unwrap(), "<sketch>");
        assert_eq!(types_of(src)[0], ("box".to_string(), "Solid".to_string()));
    }

    #[test]
    fn cad_errors() {
        let p = program("part :: Solid\npart = moved (vec3 0 0 1) (cube (vec3 1 (-2) 1))\n");
        let e = p.part().err().unwrap().to_string();
        assert!(e.contains("a cube's sides must be positive"), "{e}");
        assert!(e.contains("line 2:27"), "located: {e}");
        let e = program("part :: Solid\npart = extrude 5 (polygon [vec2 0 0, vec2 1 1])\n").part().err().unwrap().to_string();
        assert!(e.contains("at least 3 points"), "{e}");
        // Solids can't be compared, and `part` must be a Solid.
        assert!(errors("a = cube (vec3 1 1 1) == cube (vec3 1 1 1)\npart = cube (vec3 1 1 1)\n")[0].contains("can't be compared"));
        assert!(errors("part = circle 3\n")[0].contains("type mismatch"));
        assert!(errors("x = 1\n")[0].contains("`part :: Solid`"));
    }

    #[test]
    fn solids_in_scenes() {
        let src = "scene frame = [drawMesh Shaded identity identity (solidMesh (vec4 1 0 0 1) (sphere 1))]\n";
        let draws = program(src).scene(0.0, 1.0).unwrap();
        assert!(matches!(draws[0].material, crate::scene::Material::Shaded));
        assert_eq!(draws[0].mesh.layout.len(), 3);
        // The wrong vertices for `Shaded` are a runtime error, by name.
        let src = "scene frame = [drawMesh Shaded identity identity (mesh TriangleList [Vertex (vec3 0 0 0) (vec4 1 1 1 1)] [0])]\n\
                   data Vertex = Vertex { position :: Vec3, color :: Vec4 }\n";
        let e = program(src).scene(0.0, 1.0).err().unwrap().to_string();
        assert!(e.contains("the Shaded material expects"), "{e}");
    }

    #[test]
    fn checking_without_running() {
        let (diags, info) = check_only("part :: Solid\npart = cube 3\n");
        assert!(diags.iter().any(|d| !d.warning && d.message.contains("can't have type `Vec3`")));
        assert!(info.hovers.iter().any(|(_, _, t)| t.starts_with("cube ::")));
        let (diags, _) = check_only(PLATE);
        assert!(diags.is_empty());
    }

    #[test]
    fn characters() {
        assert_eq!(value("x = ['a', '\\n', '\\'', 'é']", "x"), r#"['a', '\n', '\'', 'é']"#);
        assert_eq!(value("x = fromChars (map toUpper (chars \"knob 2\"))", "x"), "\"KNOB 2\"");
        assert_eq!(value("x = (ord 'A', chr 98, 'a' < 'b', isDigit '7')", "x"), "(65, 'b', True, True)");
        assert_eq!(value("x = words \"  two   words \"", "x"), r#"["two", "words"]"#);
        assert_eq!(value("x = lines \"a\\n\\nb\"", "x"), r#"["a", "", "b"]"#);
        assert_eq!(value("x = readI32 \"-42\" + readI32 \"8\"", "x"), "-34");
        assert_eq!(value("x = showFixed 2 3.14159", "x"), "\"3.14\"");
        let defs = "kind :: Char -> String\nkind c = case c of\n  'x' -> \"ex\"\n  _ -> \"other\"\nx = map kind ['x', 'y']";
        assert_eq!(value(defs, "x"), r#"["ex", "other"]"#);
        // A quote inside a name is still part of the name.
        assert_eq!(value("x' = 'q'\nx = x'", "x"), "'q'");
    }

    #[test]
    fn character_errors() {
        let src = format!("{EMPTY_SCENE}\nx = 'ab'\n");
        let err = compile(&src, None).err().expect("an error");
        assert!(err.iter().any(|d| d.message.contains("one letter in single quotes")), "{:?}", err.iter().map(|d| &d.message).collect::<Vec<_>>());
        let src = format!("{EMPTY_SCENE}\nx = 'a' ++ \"b\"\n");
        assert!(compile(&src, None).is_err());
        assert!(program(&format!("{EMPTY_SCENE}\nx = chr (0 - 1)\n")).value_of("x").unwrap_err().contains("isn't a character code"));
    }

    const HIERARCHY: &str = "data Circle = Circle F32
data Square = Square F32
class Named a where
  name :: a -> String
class Named a => Shape a where
  area :: a -> F32
  describe :: a -> String
  describe x = name x ++ \" of area \" ++ show (area x)
class Shape a => Solid3 a where
  volume3 :: a -> F32 -> F32
instance Named Circle where
  name c = \"circle\"
instance Shape Circle where
  area c = case c of
    Circle r -> 3 * r * r
instance Solid3 Circle where
  volume3 c h = area c * h
instance Shape Square where
  area s = case s of
    Square a -> a * a
instance Named Square where
  name s = \"square\"
data Box a = Box a
instance Named a => Named (Box a) where
  name b = case b of
    Box x -> \"box of \" ++ name x
instance Shape a => Shape (Box a) where
  area b = case b of
    Box x -> area x
";

    #[test]
    fn superclasses() {
        let v = |defs: &str, name: &str| value(&format!("{HIERARCHY}{defs}"), name);
        // A given `Shape a` gives `Named a`: `label` only asks for Shape.
        assert_eq!(v("label :: Shape a => a -> String\nlabel x = name x ++ \": \" ++ show (area x)\nx = label (Square 2)", "x"), "\"square: 4.0\"");
        // Two steps up, from a default, and through an instance's context.
        assert_eq!(v("tag :: Solid3 a => a -> String\ntag x = name x\nx = tag (Circle 1)", "x"), "\"circle\"");
        assert_eq!(v("x = describe (Circle 1)", "x"), "\"circle of area 3.0\"");
        assert_eq!(v("x = describe (Box (Square 3))", "x"), "\"box of square of area 9.0\"");
        // Inferred, without a signature.
        assert_eq!(v("both x = (name x, area x)\nx = both (Box (Circle 2))", "x"), "(\"box of circle\", 12.0)");
    }

    #[test]
    fn superclass_errors() {
        let errors = |src: &str| -> Vec<String> {
            match compile(&format!("{EMPTY_SCENE}\n{src}"), None) {
                Ok(_) => Vec::new(),
                Err(d) => d.into_iter().filter(|d| !d.warning).map(|d| d.message).collect(),
            }
        };
        let e = errors("class A a where\n  f :: a -> I32\nclass A a => B a where\n  g :: a -> I32\ninstance B Bool where\n  g x = 1\n");
        assert!(e.iter().any(|m| m.contains("needs an `instance A Bool` too")), "{e:?}");
        let e = errors("class B a => A a where\n  f :: a -> I32\nclass A a => B a where\n  g :: a -> I32\n");
        assert!(e.iter().any(|m| m.contains("go round in a circle")), "{e:?}");
        let e = errors("class Nope a => A a where\n  f :: a -> I32\n");
        assert!(e.iter().any(|m| m.contains("unknown class `Nope`")), "{e:?}");
        let e = errors("class A a where\n  f :: a -> I32\nclass A b => B a where\n  g :: a -> I32\n");
        assert!(e.iter().any(|m| m.contains("own type variable")), "{e:?}");
        // Classes can come before their superclasses in the file.
        let e = errors("class A a => B a where\n  g :: a -> I32\nclass A a where\n  f :: a -> I32\ninstance A Bool where\n  f x = 0\ninstance B Bool where\n  g x = f x + 1\nx = g True\n");
        assert!(e.is_empty(), "{e:?}");
    }
}
