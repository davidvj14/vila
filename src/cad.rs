//! CAD: solids and sketches, evaluated by the Manifold kernel (the pure-Rust
//! port in the `manifold-rust` crate).
//!
//! In the language, `cube`, `union`, `extrude` and friends don't compute any
//! geometry. They build a *construction tree*: an immutable, hashed
//! description of the part. That keeps the interpreter fast (building a
//! tree is cheap however heavy the booleans it describes), lets the trees
//! cross threads (they're `Arc`s, unlike the interpreter's `Rc` values) and
//! gives every subtree an identity:
//!
//! * The booleans run on a [`Worker`] thread, so typing never waits on them.
//!   A newer edit cancels the evaluation of an older one.
//! * Results are cached by subtree hash, shared by the worker and the
//!   interpreter (`volume`, `bounds` and `solidMesh` evaluate right away). Editing
//!   one hole re-runs only the booleans on the path from that hole to the
//!   root; everything else comes from the cache.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use crate::platform::Instant;

use glam::{DMat3, DMat4, DVec2, DVec3, Vec4};
use manifold_rust::cancel::CancelToken;
use manifold_rust::cross_section::CrossSection;
use manifold_rust::linalg::{Mat3x4, Vec2 as MVec2, Vec3 as MVec3};
use manifold_rust::manifold::Manifold;
use manifold_rust::types::{Error as MError, OpType};

use crate::scene::{MeshData, Topology, VertexFormat};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    Union,
    /// The first operand minus all the others.
    Difference,
    Intersection,
}

/// A 3D part: a node of a construction tree.
#[derive(Debug)]
pub struct Solid {
    pub hash: u64,
    pub node: SolidNode,
}

#[derive(Debug)]
pub enum SolidNode {
    /// A box centred on the origin.
    Cube(DVec3),
    Sphere(f64),
    /// Centred on the origin, along Z.
    Cylinder { bottom: f64, top: f64, height: f64 },
    /// From z = 0 up.
    Extrude { sketch: Arc<Sketch>, height: f64, twist: f64 },
    /// The sketch's X is the radius and its Y becomes Z.
    Revolve { sketch: Arc<Sketch>, degrees: f64 },
    Hull(Vec<Arc<Solid>>),
    Boolean(Op, Vec<Arc<Solid>>),
    Transform(DMat4, Arc<Solid>),
    /// Curved surfaces inside use this many segments per full circle.
    Segments(u32, Arc<Solid>),
    /// Painted one colour (linear RGBA). The colour stays on these faces
    /// through booleans: the faces a hole cuts get the hole's colour.
    Color([f32; 4], Arc<Solid>),
    /// Every outside edge rounded with this radius: the solid eroded by a
    /// ball, then grown back by it (a morphological opening).
    Rounded(f64, Arc<Solid>),
    /// Every inside corner filled with a fillet of this radius: grown by a
    /// ball, then eroded back (a closing).
    Filleted(f64, Arc<Solid>),
}

/// A 2D profile for `extrude` and `revolve`.
#[derive(Debug)]
pub struct Sketch {
    pub hash: u64,
    pub node: SketchNode,
}

#[derive(Debug)]
pub enum SketchNode {
    Polygon(Vec<DVec2>),
    Circle(f64),
    /// Centred on the origin.
    Rect(DVec2),
    /// Grown (or shrunk) by a distance, with round corners.
    Offset(f64, Arc<Sketch>),
    Boolean(Op, Vec<Arc<Sketch>>),
    /// A 2D affine transform.
    Transform(DMat3, Arc<Sketch>),
}

fn hash_f64s(h: &mut DefaultHasher, xs: &[f64]) {
    for x in xs {
        // -0.0 and 0.0 build the same geometry.
        (if *x == 0.0 { 0 } else { x.to_bits() }).hash(h);
    }
}

impl Solid {
    pub fn new(node: SolidNode) -> Arc<Solid> {
        // Transforms of transforms fold into one, so `moved a (moved b s)`
        // and `moved (a + b) s` are the same tree (and share a cache entry).
        let node = match node {
            SolidNode::Transform(m, child) => match &child.node {
                SolidNode::Transform(inner, grandchild) => SolidNode::Transform(m * *inner, grandchild.clone()),
                _ if m == DMat4::IDENTITY => return child,
                _ => SolidNode::Transform(m, child),
            },
            other => other,
        };
        let mut h = DefaultHasher::new();
        std::mem::discriminant(&node).hash(&mut h);
        match &node {
            SolidNode::Cube(s) => hash_f64s(&mut h, &s.to_array()),
            SolidNode::Sphere(r) => hash_f64s(&mut h, &[*r]),
            SolidNode::Cylinder { bottom, top, height } => hash_f64s(&mut h, &[*bottom, *top, *height]),
            SolidNode::Extrude { sketch, height, twist } => {
                sketch.hash.hash(&mut h);
                hash_f64s(&mut h, &[*height, *twist]);
            }
            SolidNode::Revolve { sketch, degrees } => {
                sketch.hash.hash(&mut h);
                hash_f64s(&mut h, &[*degrees]);
            }
            SolidNode::Hull(xs) => xs.iter().for_each(|x| x.hash.hash(&mut h)),
            SolidNode::Boolean(op, xs) => {
                op.hash(&mut h);
                xs.iter().for_each(|x| x.hash.hash(&mut h));
            }
            SolidNode::Transform(m, child) => {
                hash_f64s(&mut h, &m.to_cols_array());
                child.hash.hash(&mut h);
            }
            SolidNode::Segments(n, child) => (n, child.hash).hash(&mut h),
            SolidNode::Color(c, child) => {
                c.iter().for_each(|x| x.to_bits().hash(&mut h));
                child.hash.hash(&mut h);
            }
            SolidNode::Rounded(r, child) | SolidNode::Filleted(r, child) => {
                hash_f64s(&mut h, &[*r]);
                child.hash.hash(&mut h);
            }
        }
        Arc::new(Solid { hash: h.finish(), node })
    }
}

impl Sketch {
    pub fn new(node: SketchNode) -> Arc<Sketch> {
        let node = match node {
            SketchNode::Transform(m, child) => match &child.node {
                SketchNode::Transform(inner, grandchild) => SketchNode::Transform(m * *inner, grandchild.clone()),
                _ if m == DMat3::IDENTITY => return child,
                _ => SketchNode::Transform(m, child),
            },
            other => other,
        };
        let mut h = DefaultHasher::new();
        ("sketch", std::mem::discriminant(&node)).hash(&mut h);
        match &node {
            SketchNode::Polygon(ps) => ps.iter().for_each(|p| hash_f64s(&mut h, &p.to_array())),
            SketchNode::Circle(r) => hash_f64s(&mut h, &[*r]),
            SketchNode::Rect(s) => hash_f64s(&mut h, &s.to_array()),
            SketchNode::Offset(d, child) => {
                hash_f64s(&mut h, &[*d]);
                child.hash.hash(&mut h);
            }
            SketchNode::Boolean(op, xs) => {
                op.hash(&mut h);
                xs.iter().for_each(|x| x.hash.hash(&mut h));
            }
            SketchNode::Transform(m, child) => {
                hash_f64s(&mut h, &m.to_cols_array());
                child.hash.hash(&mut h);
            }
        }
        Arc::new(Sketch { hash: h.finish(), node })
    }
}

/// Why an evaluation stopped.
#[derive(Debug, Clone, PartialEq)]
pub enum Failure {
    /// A newer edit replaced this one.
    Cancelled,
    Error(String),
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Failure::Cancelled => write!(f, "cancelled"),
            Failure::Error(e) => write!(f, "{e}"),
        }
    }
}

type Evaluated<T> = Result<T, Failure>;

/// How finely curves are cut into segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Quality {
    /// For while you type: about a third of the segments.
    Preview,
    Final,
}

/// The cache's key: a subtree, the segments in effect (0 for automatic) and
/// the quality.
type Key = (u64, u32, Quality);

/// Evaluated subtrees. Entries not used for a few evaluations are dropped.
struct Cache {
    solids: HashMap<Key, (Arc<Manifold>, u64)>,
    sketches: HashMap<Key, (Arc<CrossSection>, u64)>,
    /// The colour of each painted solid, by the kernel's id for it (which
    /// its triangles keep through booleans and transforms).
    colors: HashMap<u32, [f32; 4]>,
    /// Bumped by every evaluation the worker starts.
    generation: u64,
}

static CACHE: LazyLock<Mutex<Cache>> =
    LazyLock::new(|| {
    Mutex::new(Cache { solids: HashMap::new(), sketches: HashMap::new(), colors: HashMap::new(), generation: 0 })
});

/// How many worker evaluations an unused cache entry survives.
const CACHE_LIFETIME: u64 = 6;

fn cache() -> std::sync::MutexGuard<'static, Cache> {
    // A panic while holding the lock leaves nothing half-written.
    CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Segments per full circle for a curve of this radius, when the program
/// didn't say: at most 6° per segment and about 0.5 units per edge (15° and
/// 1.5 units for a preview), in multiples of 4 so that circles stay
/// symmetric across both axes.
pub fn auto_segments(radius: f64, quality: Quality) -> u32 {
    let (by_angle, edge): (f64, f64) = match quality {
        Quality::Final => (60.0, 0.5),
        Quality::Preview => (24.0, 1.5),
    };
    let by_length = (2.0 * std::f64::consts::PI * radius.abs() / edge).ceil();
    let n = by_angle.min(by_length).max(8.0) as u32;
    n.div_ceil(4) * 4
}

struct Evaluator<'a> {
    cancel: Option<&'a CancelToken>,
    quality: Quality,
}

fn mvec3(v: DVec3) -> MVec3 {
    MVec3::new(v.x, v.y, v.z)
}

fn mat3x4(m: &DMat4) -> Mat3x4 {
    let c = |v: glam::DVec4| MVec3::new(v.x, v.y, v.z);
    Mat3x4::from_cols(c(m.x_axis), c(m.y_axis), c(m.z_axis), c(m.w_axis))
}

fn status(m: Manifold, what: &str) -> Evaluated<Manifold> {
    match m.status() {
        MError::NoError => Ok(m),
        MError::Cancelled => Err(Failure::Cancelled),
        other => Err(Failure::Error(format!("the geometry kernel couldn't build {what}: {other:?}"))),
    }
}

impl Evaluator<'_> {
    fn check(&self) -> Evaluated<()> {
        if self.cancel.is_some_and(|t| t.is_cancelled()) { Err(Failure::Cancelled) } else { Ok(()) }
    }

    fn solid(&self, s: &Solid, segments: u32) -> Evaluated<Arc<Manifold>> {
        let key = (s.hash, segments, self.quality);
        {
            let mut c = cache();
            let generation = c.generation;
            if let Some((m, used)) = c.solids.get_mut(&key) {
                *used = generation;
                return Ok(m.clone());
            }
        }
        self.check()?;
        let seg = |r: f64| if segments > 0 { segments } else { auto_segments(r, self.quality) } as i32;
        let m = match &s.node {
            SolidNode::Cube(size) => Manifold::cube(mvec3(*size), true),
            SolidNode::Sphere(r) => Manifold::sphere(*r, seg(*r)),
            SolidNode::Cylinder { bottom, top, height } => {
                Manifold::cylinder_centered(*height, *bottom, *top, seg(bottom.max(*top)), true)
            }
            SolidNode::Extrude { sketch, height, twist } => {
                let cs = self.sketch(sketch, segments)?;
                if cs.is_empty() {
                    Manifold::empty()
                } else {
                    // A twist turns the top; enough layers to follow it smoothly.
                    let divisions = if *twist == 0.0 { 0 } else { (twist.abs() / 5.0).ceil() as i32 };
                    Manifold::extrude(&cs.to_polygons(), *height, divisions, *twist, MVec2::new(1.0, 1.0))
                }
            }
            SolidNode::Revolve { sketch, degrees } => {
                let cs = self.sketch(sketch, segments)?;
                if cs.is_empty() {
                    Manifold::empty()
                } else {
                    let radius = cs.bounds().max.x.max(-cs.bounds().min.x);
                    Manifold::revolve(&cs.to_polygons(), seg(radius), *degrees)
                }
            }
            SolidNode::Hull(xs) => {
                let parts = xs.iter().map(|x| self.solid(x, segments)).collect::<Evaluated<Vec<_>>>()?;
                let parts: Vec<Manifold> = parts.iter().map(|m| (**m).clone()).collect();
                Manifold::hull_manifolds(&parts)
            }
            SolidNode::Boolean(op, xs) => self.boolean(*op, xs, segments)?,
            SolidNode::Transform(m, child) => self.solid(child, segments)?.transform(&mat3x4(m)),
            SolidNode::Segments(n, child) => return self.solid(child, *n),
            SolidNode::Color(c, child) => {
                let painted = self.solid(child, segments)?.as_original();
                cache().colors.insert(painted.original_id().max(0) as u32, *c);
                painted
            }
            SolidNode::Rounded(r, child) | SolidNode::Filleted(r, child) => {
                let solid = self.solid(child, segments)?;
                // A coarse ball: its facets show up as the rounding's.
                let n = if segments > 0 {
                    segments
                } else {
                    match self.quality {
                        Quality::Final => auto_segments(*r, Quality::Final).clamp(12, 20),
                        Quality::Preview => 8,
                    }
                };
                let ball = Manifold::sphere(*r, n as i32);
                let rounded = matches!(s.node, SolidNode::Rounded(..));
                let (first, second) = if rounded { (Morph::Erode, Morph::Dilate) } else { (Morph::Dilate, Morph::Erode) };
                let step = self.morph(&solid, &ball, first)?;
                if step.is_empty() {
                    return Err(Failure::Error(format!(
                        "rounding by {r} leaves nothing: no part of the solid is thicker than {}",
                        2.0 * r
                    )));
                }
                self.morph(&step, &ball, second)?
            }
        };
        let m = Arc::new(status(m, describe(&s.node))?);
        let mut c = cache();
        let generation = c.generation;
        c.solids.insert(key, (m.clone(), generation));
        Ok(m)
    }

    /// Grow or shrink a solid by a convex tool (a Minkowski sum or
    /// difference), by the kernel's fast convex-tool path when it applies.
    fn morph(&self, s: &Manifold, tool: &Manifold, how: Morph) -> Evaluated<Manifold> {
        self.check()?;
        let m = match how {
            Morph::Dilate => s.try_dilate_by_convex(tool, self.cancel, None).unwrap_or_else(|| s.minkowski_sum(tool)),
            Morph::Erode => s.try_erode_by_convex(tool, self.cancel, None).unwrap_or_else(|| s.minkowski_difference(tool)),
        };
        status(m, "a rounding")
    }

    fn boolean(&self, op: Op, xs: &[Arc<Solid>], segments: u32) -> Evaluated<Manifold> {
        let parts = xs.iter().map(|x| self.solid(x, segments)).collect::<Evaluated<Vec<_>>>()?;
        let Some((first, rest)) = parts.split_first() else { return Ok(Manifold::empty()) };
        let combine = |a: &Manifold, b: &Manifold, op: OpType| status(a.boolean_with_token(b, op, self.cancel), "a boolean");
        match op {
            // Pairwise in a balanced tree: unioning n parts costs about
            // log n big booleans instead of n ever-growing ones.
            Op::Union => self.reduce(&parts, |a, b| combine(a, b, OpType::Add)),
            Op::Intersection => self.reduce(&parts, |a, b| combine(a, b, OpType::Intersect)),
            Op::Difference => {
                if rest.is_empty() {
                    return Ok((**first).clone());
                }
                let cutters = self.reduce(rest, |a, b| combine(a, b, OpType::Add))?;
                combine(first, &cutters, OpType::Subtract)
            }
        }
    }

    fn reduce(&self, parts: &[Arc<Manifold>], f: impl Fn(&Manifold, &Manifold) -> Evaluated<Manifold>) -> Evaluated<Manifold> {
        let mut level: Vec<Manifold> = parts.iter().map(|m| (**m).clone()).collect();
        while level.len() > 1 {
            self.check()?;
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut it = level.into_iter();
            while let Some(a) = it.next() {
                match it.next() {
                    Some(b) => next.push(f(&a, &b)?),
                    None => next.push(a),
                }
            }
            level = next;
        }
        Ok(level.pop().unwrap_or_default())
    }

    fn sketch(&self, s: &Sketch, segments: u32) -> Evaluated<Arc<CrossSection>> {
        let key = (s.hash, segments, self.quality);
        {
            let mut c = cache();
            let generation = c.generation;
            if let Some((cs, used)) = c.sketches.get_mut(&key) {
                *used = generation;
                return Ok(cs.clone());
            }
        }
        self.check()?;
        let cs = match &s.node {
            SketchNode::Polygon(points) => {
                // Either winding works: clockwise outlines are turned around.
                let mut pts: Vec<MVec2> = points.iter().map(|p| MVec2::new(p.x, p.y)).collect();
                let area: f64 = points.iter().zip(points.iter().cycle().skip(1)).map(|(a, b)| a.perp_dot(*b)).sum();
                if area < 0.0 {
                    pts.reverse();
                }
                CrossSection::new(vec![pts])
            }
            SketchNode::Circle(r) => {
                CrossSection::circle(*r, if segments > 0 { segments } else { auto_segments(*r, self.quality) } as i32)
            }
            SketchNode::Rect(size) => CrossSection::square_vec2(MVec2::new(size.x, size.y), true),
            SketchNode::Offset(d, child) => self.sketch(child, segments)?.offset(*d),
            SketchNode::Boolean(op, xs) => {
                let parts = xs.iter().map(|x| self.sketch(x, segments)).collect::<Evaluated<Vec<_>>>()?;
                match (op, parts.split_first()) {
                    (_, None) => CrossSection::default(),
                    (Op::Union, Some(_)) => {
                        parts.iter().skip(1).fold((*parts[0]).clone(), |acc, p| acc.union(p))
                    }
                    (Op::Intersection, Some(_)) => {
                        parts.iter().skip(1).fold((*parts[0]).clone(), |acc, p| acc.intersection(p))
                    }
                    (Op::Difference, Some((first, rest))) => {
                        rest.iter().fold((**first).clone(), |acc, p| acc.difference(p))
                    }
                }
            }
            SketchNode::Transform(m, child) => {
                let cs = self.sketch(child, segments)?;
                let m = *m;
                cs.warp(|p| {
                    let q = m.transform_point2(DVec2::new(p.x, p.y));
                    *p = MVec2::new(q.x, q.y);
                })
            }
        };
        let cs = Arc::new(cs);
        let mut c = cache();
        let generation = c.generation;
        c.sketches.insert(key, (cs.clone(), generation));
        Ok(cs)
    }
}

#[derive(Clone, Copy)]
enum Morph {
    Dilate,
    Erode,
}

fn describe(node: &SolidNode) -> &'static str {
    match node {
        SolidNode::Cube(_) => "a cube",
        SolidNode::Sphere(_) => "a sphere",
        SolidNode::Cylinder { .. } => "a cylinder",
        SolidNode::Extrude { .. } => "an extrusion",
        SolidNode::Revolve { .. } => "a revolution",
        SolidNode::Hull(_) => "a hull",
        SolidNode::Boolean(..) => "a boolean",
        SolidNode::Transform(..) => "a transformed solid",
        SolidNode::Segments(..) | SolidNode::Color(..) => "a solid",
        SolidNode::Rounded(..) | SolidNode::Filleted(..) => "a rounding",
    }
}

/// Evaluate a solid on this thread (for `volume`, `bounds` and `solidMesh`).
pub fn evaluate(s: &Solid) -> Result<Arc<Manifold>, String> {
    Evaluator { cancel: None, quality: Quality::Final }.solid(s, 0).map_err(|e| e.to_string())
}

/// Corners of the bounding box; both zero for an empty solid.
pub fn bounds(m: &Manifold) -> (DVec3, DVec3) {
    if m.is_empty() {
        return (DVec3::ZERO, DVec3::ZERO);
    }
    let b = m.bounding_box();
    (DVec3::new(b.min.x, b.min.y, b.min.z), DVec3::new(b.max.x, b.max.y, b.max.z))
}

/// Positions and triangles, as the kernel gives them (shared vertices),
/// with each triangle's colour if it was painted.
pub struct Triangles {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub colors: Vec<Option<[f32; 4]>>,
}

pub fn triangles(m: &Manifold) -> Triangles {
    let gl = m.get_mesh_gl(-1);
    let stride = gl.num_prop as usize;
    let positions = gl.vert_properties.chunks(stride).map(|p| [p[0], p[1], p[2]]).collect();
    // Triangles come in runs, one per original solid they're from.
    let mut colors = vec![None; gl.tri_verts.len() / 3];
    {
        let c = cache();
        for (run, id) in gl.run_original_id.iter().enumerate() {
            if let (Some(color), Some(w)) = (c.colors.get(id), gl.run_index.get(run..run + 2)) {
                colors[w[0] as usize / 3..w[1] as usize / 3].fill(Some(*color));
            }
        }
    }
    Triangles { positions, indices: gl.tri_verts, colors }
}

fn face_normal(t: &Triangles, tri: usize) -> glam::Vec3 {
    let p = |k: usize| glam::Vec3::from(t.positions[t.indices[tri * 3 + k] as usize]);
    (p(1) - p(0)).cross(p(2) - p(0)).normalize_or_zero()
}

/// Flat-shaded vertices `{ position, normal, color }` (one copy per
/// triangle corner), as the `Shaded` material wants them. Unpainted
/// triangles get `color`.
pub fn shaded_mesh(t: &Triangles, default: Vec4) -> MeshData {
    let mut bytes: Vec<u8> = Vec::with_capacity(t.indices.len() * 40);
    for tri in 0..t.indices.len() / 3 {
        let n = face_normal(t, tri);
        let color = t.colors.get(tri).copied().flatten().map_or(default, Vec4::from);
        for k in 0..3 {
            let p = t.positions[t.indices[tri * 3 + k] as usize];
            bytes.extend_from_slice(bytemuck::cast_slice(&p));
            bytes.extend_from_slice(bytemuck::cast_slice(&n.to_array()));
            bytes.extend_from_slice(bytemuck::cast_slice(&color.to_array()));
        }
    }
    let mut h = DefaultHasher::new();
    ("shaded", &bytes).hash(&mut h);
    MeshData {
        key: h.finish(),
        topology: Topology::TriangleList,
        layout: vec![VertexFormat::Vec3, VertexFormat::Vec3, VertexFormat::Vec4],
        indices: (0..(t.indices.len() as u32)).collect(),
        vertex_bytes: bytes,
    }
}

/// The creases: edges whose two faces meet at more than `degrees`. Drawn as
/// lines, they make a part's shape readable the way CAD programs show it.
pub fn feature_edges(t: &Triangles, degrees: f32, color: Vec4) -> MeshData {
    let cos_limit = degrees.to_radians().cos();
    let mut first: HashMap<(u32, u32), glam::Vec3> = HashMap::new();
    let mut lines: Vec<(u32, u32)> = Vec::new();
    for tri in 0..t.indices.len() / 3 {
        let n = face_normal(t, tri);
        for k in 0..3 {
            let (a, b) = (t.indices[tri * 3 + k], t.indices[tri * 3 + (k + 1) % 3]);
            let key = (a.min(b), a.max(b));
            match first.remove(&key) {
                Some(other) if other.dot(n) < cos_limit => lines.push(key),
                Some(_) => {}
                None => {
                    first.insert(key, n);
                }
            }
        }
    }
    // Edges seen once border a hole; show those too.
    lines.extend(first.keys().copied());
    lines.sort_unstable();
    let mut bytes = Vec::with_capacity(lines.len() * 56);
    for (a, b) in &lines {
        for v in [a, b] {
            bytes.extend_from_slice(bytemuck::cast_slice(&t.positions[*v as usize]));
            bytes.extend_from_slice(bytemuck::cast_slice(&color.to_array()));
        }
    }
    let mut h = DefaultHasher::new();
    ("edges", &bytes).hash(&mut h);
    MeshData {
        key: h.finish(),
        topology: Topology::LineList,
        layout: vec![VertexFormat::Vec3, VertexFormat::Vec4],
        indices: (0..(lines.len() as u32 * 2)).collect(),
        vertex_bytes: bytes,
    }
}

/// Binary STL: an 80-byte header, the triangle count, then per triangle its
/// normal, three corners and two unused bytes.
pub fn stl_bytes(t: &Triangles) -> Vec<u8> {
    let count = t.indices.len() / 3;
    let mut out = Vec::with_capacity(84 + count * 50);
    let mut header = [0u8; 80];
    let label = b"tesis v2 part";
    header[..label.len()].copy_from_slice(label);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(count as u32).to_le_bytes());
    for tri in 0..count {
        for x in face_normal(t, tri).to_array() {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for k in 0..3 {
            for x in t.positions[t.indices[tri * 3 + k] as usize] {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out.extend_from_slice(&[0, 0]);
    }
    out
}

/// A 3MF file (the 3D printing format that keeps colours): a zip with the
/// mesh as XML, its colours as base materials. Units are millimetres.
pub fn three_mf_bytes(t: &Triangles, default: Vec4) -> Vec<u8> {
    use std::fmt::Write;
    // The palette: the default colour, then each painted colour once.
    let mut palette: Vec<[f32; 4]> = vec![default.to_array()];
    let mut tri_color = Vec::with_capacity(t.colors.len());
    for c in &t.colors {
        let c = c.unwrap_or(default.to_array());
        let i = palette.iter().position(|p| *p == c).unwrap_or_else(|| {
            palette.push(c);
            palette.len() - 1
        });
        tri_color.push(i);
    }
    let srgb = |x: f32| {
        let x = x.clamp(0.0, 1.0);
        let s = if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0).round() as u8
    };
    let mut model = String::with_capacity(t.positions.len() * 60 + t.indices.len() * 30);
    model.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <model unit=\"millimeter\" xml:lang=\"en-US\" \
         xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\n<resources>\n<basematerials id=\"1\">\n",
    );
    for (i, c) in palette.iter().enumerate() {
        let alpha = (c[3].clamp(0.0, 1.0) * 255.0).round() as u8;
        let _ = writeln!(
            model,
            "<base name=\"colour {i}\" displaycolor=\"#{:02X}{:02X}{:02X}{alpha:02X}\"/>",
            srgb(c[0]),
            srgb(c[1]),
            srgb(c[2])
        );
    }
    model.push_str("</basematerials>\n<object id=\"2\" type=\"model\" pid=\"1\" pindex=\"0\">\n<mesh>\n<vertices>\n");
    for p in &t.positions {
        let _ = writeln!(model, "<vertex x=\"{}\" y=\"{}\" z=\"{}\"/>", p[0], p[1], p[2]);
    }
    model.push_str("</vertices>\n<triangles>\n");
    for (tri, v) in t.indices.chunks(3).enumerate() {
        let _ = writeln!(
            model,
            "<triangle v1=\"{}\" v2=\"{}\" v3=\"{}\" pid=\"1\" p1=\"{}\"/>",
            v[0], v[1], v[2], tri_color[tri]
        );
    }
    model.push_str("</triangles>\n</mesh>\n</object>\n</resources>\n<build><item objectid=\"2\"/></build>\n</model>\n");

    let content_types = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
        <Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\
        <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\
        <Default Extension=\"model\" ContentType=\"application/vnd.ms-package.3dmanufacturing-3dmodel+xml\"/></Types>\n";
    let rels = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
        <Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\
        <Relationship Target=\"/3D/3dmodel.model\" Id=\"rel0\" \
        Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/></Relationships>\n";
    zip_stored(&[
        ("[Content_Types].xml", content_types.as_bytes()),
        ("_rels/.rels", rels.as_bytes()),
        ("3D/3dmodel.model", model.as_bytes()),
    ])
}

/// A zip archive with its files stored as they are (no compression): local
/// headers, the data, then the central directory.
fn zip_stored(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in files {
        let crc = crc32(data);
        let offset = out.len() as u32;
        let header = |sig: u32, central: bool| {
            let mut h = Vec::new();
            h.extend_from_slice(&sig.to_le_bytes());
            if central {
                h.extend_from_slice(&20u16.to_le_bytes()); // made by
            }
            h.extend_from_slice(&20u16.to_le_bytes()); // version needed
            h.extend_from_slice(&0u16.to_le_bytes()); // flags
            h.extend_from_slice(&0u16.to_le_bytes()); // stored
            h.extend_from_slice(&0u16.to_le_bytes()); // time
            h.extend_from_slice(&0x21u16.to_le_bytes()); // date: 1980-01-01
            h.extend_from_slice(&crc.to_le_bytes());
            h.extend_from_slice(&(data.len() as u32).to_le_bytes());
            h.extend_from_slice(&(data.len() as u32).to_le_bytes());
            h.extend_from_slice(&(name.len() as u16).to_le_bytes());
            h.extend_from_slice(&0u16.to_le_bytes()); // extra
            if central {
                h.extend_from_slice(&[0; 6]); // comment length, disk, internal attributes
                h.extend_from_slice(&0u32.to_le_bytes()); // external attributes
                h.extend_from_slice(&offset.to_le_bytes());
            }
            h.extend_from_slice(name.as_bytes());
            h
        };
        out.extend(header(0x0403_4b50, false));
        out.extend_from_slice(data);
        central.extend(header(0x0201_4b50, true));
    }
    let central_offset = out.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&[0; 4]); // disk numbers
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&central_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment
    out
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

/// A part, evaluated and ready to show.
pub struct PartMesh {
    pub triangles: Triangles,
    pub faces: MeshData,
    pub edges: MeshData,
    pub volume: f64,
    pub bounds: (DVec3, DVec3),
    pub elapsed: Duration,
    pub quality: Quality,
}

pub const PART_COLOR: Vec4 = Vec4::new(0.55, 0.62, 0.72, 1.0);
pub const EDGE_COLOR: Vec4 = Vec4::new(0.02, 0.025, 0.035, 1.0);

/// Evaluate and mesh a part (on the worker, or headlessly).
pub fn build_part(solid: &Solid, cancel: Option<&CancelToken>, quality: Quality) -> Evaluated<PartMesh> {
    let start = Instant::now();
    let m = Evaluator { cancel, quality }.solid(solid, 0)?;
    let triangles = triangles(&m);
    Ok(PartMesh::new(triangles, m.volume(), bounds(&m), start.elapsed(), quality))
}

impl PartMesh {
    /// With the meshes the viewer draws.
    pub fn new(triangles: Triangles, volume: f64, bounds: (DVec3, DVec3), elapsed: Duration, quality: Quality) -> PartMesh {
        PartMesh {
            faces: shaded_mesh(&triangles, PART_COLOR),
            edges: feature_edges(&triangles, 25.0, EDGE_COLOR),
            triangles,
            volume,
            bounds,
            elapsed,
            quality,
        }
    }
}

struct Job {
    id: u64,
    solid: Arc<Solid>,
    quality: Quality,
    cancel: CancelToken,
}

pub struct Done {
    pub id: u64,
    pub result: Evaluated<PartMesh>,
}

/// Evaluates parts on a thread of its own. Only the latest submission
/// matters: submitting cancels the one before, and results of cancelled
/// jobs are never delivered.
///
/// The web demo has no threads: there a job runs inside `poll`, on the frame
/// after it was submitted (so "building…" shows first), and the page waits
/// for it.
pub struct Worker {
    #[cfg(not(target_arch = "wasm32"))]
    jobs: Sender<Job>,
    #[cfg(not(target_arch = "wasm32"))]
    done: Receiver<Done>,
    /// The job waiting for the next frame, and whether a frame has passed
    /// (when there's no `remote`).
    #[cfg(target_arch = "wasm32")]
    queued: Option<(Job, bool)>,
    /// The Web Worker that builds parts, if the browser could start it.
    #[cfg(target_arch = "wasm32")]
    remote: Option<remote::Remote>,
    #[cfg(target_arch = "wasm32")]
    on_done: Box<dyn Fn()>,
    current: Option<(u64, CancelToken)>,
    /// A preview still being built when the same tree went in at final
    /// quality: it's shown when it's ready, since the final one takes longer.
    preview: Option<(u64, CancelToken)>,
    next_id: u64,
    /// The last tree submitted, so resubmitting the same part (an edit
    /// somewhere else) does nothing.
    last: Option<(u64, Quality)>,
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
/// The web demo's CAD worker builds parts with this: one at a time, with
/// the cache kept between them.
pub fn run_alone(solid: &Arc<Solid>, quality: Quality) -> Evaluated<PartMesh> {
    run(&Job { id: 0, solid: solid.clone(), quality, cancel: CancelToken::new() })
}

/// Build a job's part, then drop cache entries no recent build used.
fn run(job: &Job) -> Evaluated<PartMesh> {
    let generation = {
        let mut c = cache();
        c.generation += 1;
        c.generation
    };
    let result = build_part(&job.solid, Some(&job.cancel), job.quality);
    let mut c = cache();
    let keep = |used: u64| used + CACHE_LIFETIME >= generation;
    c.solids.retain(|_, (_, used)| keep(*used));
    c.sketches.retain(|_, (_, used)| keep(*used));
    result
}

impl Worker {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(on_done: impl Fn() + Send + 'static) -> Worker {
        let (jobs, job_rx) = mpsc::channel::<Job>();
        let (done_tx, done) = mpsc::channel();
        std::thread::Builder::new()
            .name("cad".into())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    // Jobs a newer one replaced are cancelled: skipping them
                    // is skipping to the newest (except a preview kept for
                    // its final build, see `Worker::preview`).
                    if job.cancel.is_cancelled() {
                        continue;
                    }
                    let result = run(&job);
                    if !matches!(result, Err(Failure::Cancelled)) && done_tx.send(Done { id: job.id, result }).is_err() {
                        break;
                    }
                    on_done();
                }
            })
            .expect("couldn't start the CAD thread");
        Worker { jobs, done, current: None, preview: None, next_id: 0, last: None }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn new(on_done: impl Fn() + 'static) -> Worker {
        let on_done: std::rc::Rc<dyn Fn()> = std::rc::Rc::new(on_done);
        let remote = match remote::Remote::start(on_done.clone()) {
            Ok(r) => Some(r),
            Err(e) => {
                log::warn!("no CAD worker ({e}); parts are built on the page's thread");
                None
            }
        };
        let on_done = Box::new(move || on_done());
        Worker { queued: None, remote, on_done, current: None, preview: None, next_id: 0, last: None }
    }

    /// Evaluate `solid`, replacing whatever was being evaluated.
    pub fn submit(&mut self, solid: Arc<Solid>, quality: Quality) {
        // The same tree again does nothing, and a preview of a tree already
        // built at final quality isn't needed.
        if let Some((hash, last)) = self.last {
            if hash == solid.hash && (last == quality || quality == Quality::Preview) {
                return;
            }
        }
        let upgrade = quality == Quality::Final && self.last == Some((solid.hash, Quality::Preview));
        self.last = Some((solid.hash, quality));
        if let Some((_, token)) = self.preview.take() {
            token.cancel();
        }
        if let Some(current) = self.current.take() {
            if upgrade {
                self.preview = Some(current);
            } else {
                current.1.cancel();
            }
        }
        self.next_id += 1;
        let cancel = CancelToken::new();
        self.current = Some((self.next_id, cancel.clone()));
        let job = Job { id: self.next_id, solid, quality, cancel };
        #[cfg(not(target_arch = "wasm32"))]
        let _ = self.jobs.send(job);
        #[cfg(target_arch = "wasm32")]
        match &mut self.remote {
            Some(r) => r.submit(job),
            None => {
                self.queued = Some((job, false));
                (self.on_done)();
            }
        }
    }

    /// Forget the last part, so the same tree is evaluated again if submitted.
    pub fn forget(&mut self) {
        for (_, token) in self.current.take().into_iter().chain(self.preview.take()) {
            token.cancel();
        }
        self.last = None;
    }

    /// The result of the latest submission, once it's ready.
    #[cfg(target_arch = "wasm32")]
    pub fn poll(&mut self) -> Option<Done> {
        if let Some(r) = &mut self.remote {
            let mut latest = None;
            for done in r.poll() {
                if let Some(done) = self.accept(done) {
                    latest = Some(done);
                }
            }
            return latest;
        }
        match self.queued.take() {
            Some((job, false)) => {
                self.queued = Some((job, true));
                (self.on_done)();
                None
            }
            Some((job, true)) if self.current.as_ref().is_some_and(|(id, _)| *id == job.id) => {
                let result = run(&job);
                self.current = None;
                Some(Done { id: job.id, result })
            }
            _ => None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn poll(&mut self) -> Option<Done> {
        let mut latest = None;
        while let Ok(done) = self.done.try_recv() {
            if let Some(done) = self.accept(done) {
                latest = Some(done);
            }
        }
        latest
    }

    /// A result worth showing: the current job's, or the preview of the
    /// tree being finished.
    fn accept(&mut self, done: Done) -> Option<Done> {
        if self.current.as_ref().is_some_and(|(id, _)| *id == done.id) {
            self.current = None;
            self.preview = None;
            Some(done)
        } else if self.preview.as_ref().is_some_and(|(id, _)| *id == done.id) {
            self.preview = None;
            Some(done)
        } else {
            None
        }
    }

    pub fn busy(&self) -> bool {
        self.current.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(s: f64) -> Arc<Solid> {
        Solid::new(SolidNode::Cube(DVec3::splat(s)))
    }

    #[test]
    fn booleans_and_volumes() {
        let plate = cube(10.0);
        let hole = Solid::new(SolidNode::Cylinder { bottom: 2.0, top: 2.0, height: 20.0 });
        let part = Solid::new(SolidNode::Boolean(Op::Difference, vec![plate, hole]));
        let mesh = build_part(&part, None, Quality::Final).unwrap();
        let expected = 1000.0 - std::f64::consts::PI * 4.0 * 10.0;
        assert!((mesh.volume - expected).abs() < 3.0, "volume {}", mesh.volume);
        assert!(mesh.bounds.1.x > 4.99 && mesh.bounds.1.x < 5.01);
    }

    #[test]
    fn same_tree_same_hash() {
        let a = Solid::new(SolidNode::Transform(DMat4::from_translation(DVec3::X), cube(1.0)));
        let b = Solid::new(SolidNode::Transform(DMat4::from_translation(DVec3::X), cube(1.0)));
        assert_eq!(a.hash, b.hash);
        let c = Solid::new(SolidNode::Transform(DMat4::from_translation(DVec3::Y), cube(1.0)));
        assert_ne!(a.hash, c.hash);
        // Nested transforms fold.
        let d = Solid::new(SolidNode::Transform(
            DMat4::from_translation(DVec3::X * 0.5),
            Solid::new(SolidNode::Transform(DMat4::from_translation(DVec3::X * 0.5), cube(1.0))),
        ));
        assert_eq!(a.hash, d.hash);
    }

    #[test]
    fn extrude_and_revolve() {
        let square = Sketch::new(SketchNode::Rect(DVec2::new(2.0, 3.0)));
        let bar = Solid::new(SolidNode::Extrude { sketch: square, height: 4.0, twist: 0.0 });
        assert!((build_part(&bar, None, Quality::Final).unwrap().volume - 24.0).abs() < 1e-6);
        // A ring: a 1×1 square at radius 2..3 swept all the way round.
        let profile = Sketch::new(SketchNode::Polygon(vec![
            DVec2::new(2.0, 0.0),
            DVec2::new(3.0, 0.0),
            DVec2::new(3.0, 1.0),
            DVec2::new(2.0, 1.0),
        ]));
        let ring = Solid::new(SolidNode::Revolve { sketch: profile, degrees: 360.0 });
        let v = build_part(&ring, None, Quality::Final).unwrap().volume;
        let exact = std::f64::consts::PI * (9.0 - 4.0);
        assert!((v - exact).abs() / exact < 0.01, "ring volume {v}");
    }

    #[test]
    fn stl_has_every_triangle() {
        let m = build_part(&cube(1.0), None, Quality::Final).unwrap();
        let bytes = stl_bytes(&m.triangles);
        let count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
        assert_eq!(count, 12);
        assert_eq!(bytes.len(), 84 + 50 * count);
    }

    #[test]
    fn colours_survive_booleans() {
        let red = [1.0, 0.0, 0.0, 1.0];
        let hole = Solid::new(SolidNode::Color(red, Solid::new(SolidNode::Cylinder { bottom: 1.0, top: 1.0, height: 20.0 })));
        let part = Solid::new(SolidNode::Boolean(Op::Difference, vec![cube(10.0), hole]));
        let mesh = build_part(&part, None, Quality::Final).unwrap();
        let t = &mesh.triangles;
        let painted = t.colors.iter().filter(|c| **c == Some(red)).count();
        // The hole's walls are red, the rest of the cube isn't painted.
        assert!(painted > 0 && painted < t.colors.len(), "{painted} of {}", t.colors.len());
        let zip = three_mf_bytes(t, PART_COLOR);
        assert_eq!(&zip[..4], b"PK\x03\x04");
        assert!(String::from_utf8_lossy(&zip).contains("displaycolor=\"#FF0000FF\""));
    }

    #[test]
    fn zips_have_a_consistent_directory() {
        let zip = zip_stored(&[("a.txt", b"hello"), ("dir/b.txt", b"world!")]);
        // The end record says where the central directory starts and how
        // long it is, and it must end right where the end record begins.
        let end = zip.len() - 22;
        assert_eq!(&zip[end..end + 4], &0x0605_4b50u32.to_le_bytes());
        let size = u32::from_le_bytes(zip[end + 12..end + 16].try_into().unwrap()) as usize;
        let offset = u32::from_le_bytes(zip[end + 16..end + 20].try_into().unwrap()) as usize;
        assert_eq!(offset + size, end);
        assert_eq!(&zip[offset..offset + 4], &0x0201_4b50u32.to_le_bytes());
        // Each central entry is 46 bytes plus its name.
        assert_eq!(size, 46 * 2 + "a.txt".len() + "dir/b.txt".len());
    }

    #[test]
    fn crc_is_the_zip_one() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn rounding_removes_volume_from_edges() {
        let rounded = Solid::new(SolidNode::Rounded(1.0, cube(10.0)));
        let v = build_part(&rounded, None, Quality::Final).unwrap().volume;
        // A rounded cube: 1000 minus the edge and corner material.
        let exact = 1000.0 - (12.0 * 8.0 * (1.0 - std::f64::consts::PI / 4.0)) - 8.0 * (1.0 - std::f64::consts::PI / 6.0);
        // The ball is a polyhedron, so a little more is carved away.
        assert!(v < exact && (exact - v) / exact < 0.01, "rounded volume {v}, exactly {exact}");
        let gone = Solid::new(SolidNode::Rounded(6.0, cube(10.0)));
        assert!(matches!(build_part(&gone, None, Quality::Preview), Err(Failure::Error(_))));
    }

    #[test]
    fn previews_are_coarser() {
        assert!(auto_segments(10.0, Quality::Preview) < auto_segments(10.0, Quality::Final));
    }

    #[test]
    fn a_preview_shows_while_the_final_build_runs() {
        let mut worker = Worker::new(|| {});
        let part = Solid::new(SolidNode::Rounded(1.0, cube(10.0)));
        worker.submit(part.clone(), Quality::Preview);
        worker.submit(part, Quality::Final);
        let mut shown = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(60);
        while worker.busy() && Instant::now() < deadline {
            if let Some(done) = worker.poll() {
                shown.push(done.result.unwrap().quality);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(shown, [Quality::Preview, Quality::Final]);

        // A different tree still replaces the one before.
        let mut worker = Worker::new(|| {});
        worker.submit(Solid::new(SolidNode::Rounded(1.0, cube(12.0))), Quality::Preview);
        worker.submit(cube(3.0), Quality::Final);
        let mut shown = Vec::new();
        while worker.busy() && Instant::now() < deadline {
            if let Some(done) = worker.poll() {
                shown.push(done.result.unwrap().volume.round());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(shown, [27.0]);
    }

    #[test]
    fn cancelled_jobs_stop() {
        let token = CancelToken::new();
        token.cancel();
        let a = Solid::new(SolidNode::Sphere(1.234));
        let b = Solid::new(SolidNode::Transform(DMat4::from_translation(DVec3::X), a.clone()));
        let u = Solid::new(SolidNode::Boolean(Op::Union, vec![a, b]));
        assert_eq!(build_part(&u, Some(&token), Quality::Final).err(), Some(Failure::Cancelled));
    }
}


/// The web demo's CAD worker, seen from the page: jobs go to it as bytes
/// (`cad_wire`), one at a time; while one is being built, only the newest
/// waiting job is kept.
#[cfg(target_arch = "wasm32")]
mod remote {
    use std::cell::RefCell;
    use std::rc::Rc;

    use wasm_bindgen::JsCast;
    use wasm_bindgen::prelude::*;

    use super::{Done, Failure, Job, PartMesh};
    use crate::cad_wire;

    /// What the worker said: a result's bytes, or that it failed.
    enum Message {
        Bytes(Vec<u8>),
        Crashed(String),
    }

    pub struct Remote {
        worker: web_sys::Worker,
        inbox: Rc<RefCell<Vec<Message>>>,
        on_done: Rc<dyn Fn()>,
        _on_message: Closure<dyn FnMut(web_sys::MessageEvent)>,
        _on_error: Closure<dyn FnMut(web_sys::ErrorEvent)>,
        /// The job the worker has, and the newest one waiting.
        in_flight: Option<u64>,
        waiting: Option<Job>,
    }

    impl Remote {
        pub fn start(on_done: Rc<dyn Fn()>) -> Result<Remote, String> {
            let options = web_sys::WorkerOptions::new();
            options.set_type(web_sys::WorkerType::Module);
            let worker = web_sys::Worker::new_with_options("./cad-worker.js", &options).map_err(|e| format!("{e:?}"))?;
            let inbox: Rc<RefCell<Vec<Message>>> = Rc::default();
            let (sink, wake) = (inbox.clone(), on_done.clone());
            let on_message = Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |e: web_sys::MessageEvent| {
                let data = e.data();
                let message = match data.dyn_into::<web_sys::js_sys::Uint8Array>() {
                    Ok(bytes) => Message::Bytes(bytes.to_vec()),
                    Err(other) => Message::Crashed(other.as_string().unwrap_or_else(|| "the CAD worker failed".into())),
                };
                sink.borrow_mut().push(message);
                wake();
            });
            let (sink, wake) = (inbox.clone(), on_done.clone());
            let on_error = Closure::<dyn FnMut(web_sys::ErrorEvent)>::new(move |e: web_sys::ErrorEvent| {
                sink.borrow_mut().push(Message::Crashed(e.message()));
                wake();
            });
            worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
            worker.set_onerror(Some(on_error.as_ref().unchecked_ref()));
            Ok(Remote { worker, inbox, on_done, _on_message: on_message, _on_error: on_error, in_flight: None, waiting: None })
        }

        pub fn submit(&mut self, job: Job) {
            if self.in_flight.is_some() {
                self.waiting = Some(job);
            } else {
                self.send(job);
            }
        }

        fn send(&mut self, job: Job) {
            let bytes = cad_wire::encode_job(job.id, job.quality, &job.solid);
            let array = web_sys::js_sys::Uint8Array::from(bytes.as_slice());
            match self.worker.post_message(&array) {
                Ok(()) => self.in_flight = Some(job.id),
                Err(e) => log::warn!("couldn't send a part to the CAD worker: {e:?}"),
            }
        }

        /// Finished jobs, oldest first.
        pub fn poll(&mut self) -> Vec<Done> {
            let messages: Vec<Message> = self.inbox.borrow_mut().drain(..).collect();
            let mut done = Vec::new();
            for m in messages {
                let id = self.in_flight.take();
                match m {
                    Message::Bytes(bytes) => match cad_wire::decode_result(&bytes) {
                        Ok(built) => done.push(Done {
                            id: built.id,
                            result: built.result.map(|m| PartMesh::new(m.triangles, m.volume, m.bounds, m.elapsed, m.quality)),
                        }),
                        Err(e) => done.extend(id.map(|id| Done { id, result: Err(Failure::Error(format!("internal error: {e}"))) })),
                    },
                    Message::Crashed(e) => {
                        // Its wasm instance may be broken: start a fresh one.
                        done.extend(id.map(|id| Done { id, result: Err(Failure::Error(format!("the CAD worker failed: {e}"))) }));
                        if let Ok(fresh) = Remote::start(self.on_done.clone()) {
                            let waiting = self.waiting.take();
                            *self = fresh;
                            self.waiting = waiting;
                        }
                    }
                }
            }
            if self.in_flight.is_none() {
                if let Some(job) = self.waiting.take() {
                    self.send(job);
                }
            }
            done
        }
    }

    impl Drop for Remote {
        fn drop(&mut self) {
            self.worker.terminate();
        }
    }
}
