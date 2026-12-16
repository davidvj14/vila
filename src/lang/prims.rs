//! Primitives: functions implemented in Rust. Their types are declared with
//! `primitive name :: Type` in the prelude; this file is the implementation.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use glam::{Mat4, Vec3};

use super::eval::{Interp, List, Value, show};
use crate::scene::{Blend, Cull, DrawCall, ImageRef, InstanceData, Material, MeshData, RenderedImage, Topology, UniformData, UniformValue, VertexFormat};

/// Every primitive and its arity. Arity-0 primitives are constants.
pub const PRIMS: &[(&str, usize)] = &[
    ("vec2", 2),
    ("vec3", 3),
    ("vec4", 4),
    ("sin", 1),
    ("cos", 1),
    ("tan", 1),
    ("sqrt", 1),
    ("abs", 1),
    ("min", 2),
    ("max", 2),
    ("floor", 1),
    ("mod", 2),
    ("pi", 0),
    ("toF32", 1),
    ("toU32", 1),
    ("dot", 2),
    ("cross", 2),
    ("normalize", 1),
    ("identity", 0),
    ("translate", 1),
    ("scale", 1),
    ("rotateX", 1),
    ("rotateY", 1),
    ("rotateZ", 1),
    ("lookAt", 3),
    ("perspectiveMat", 4),
    ("map", 2),
    ("zipWith", 3),
    ("filter", 2),
    ("foldl", 3),
    ("foldr", 3),
    ("join", 2),
    ("concat", 1),
    ("reverse", 1),
    ("take", 2),
    ("drop", 2),
    ("range", 2),
    ("length", 1),
    ("show", 1),
    ("showFixed", 2),
    ("chars", 1),
    ("fromChars", 1),
    ("ord", 1),
    ("chr", 1),
    ("trace", 2),
    ("image", 1),
    ("shader", 1),
    ("uniforms", 1),
    ("noUniforms", 0),
    ("mesh", 3),
    ("drawMesh", 4),
    ("withCulling", 2),
    ("withBlend", 2),
    ("instanced", 2),
    ("renderTexture", 4),
    // CAD
    ("cube", 1),
    ("sphere", 1),
    ("cylinder", 2),
    ("cone", 3),
    ("extrude", 2),
    ("extrudeTwist", 3),
    ("revolve", 2),
    ("hull", 1),
    ("moved", 2),
    ("rotated", 2),
    ("scaled", 2),
    ("mirrored", 2),
    ("transformed", 2),
    ("withSegments", 2),
    ("colored", 2),
    ("rounded", 2),
    ("filleted", 2),
    ("solidUnion", 1),
    ("solidDifference", 2),
    ("solidIntersection", 1),
    ("volume", 1),
    ("bounds", 1),
    ("solidMesh", 2),
    ("polygon", 1),
    ("circle", 1),
    ("rect", 1),
    ("offset", 2),
    ("moved2", 2),
    ("rotated2", 2),
    ("sketchUnion", 1),
    ("sketchDifference", 2),
    ("sketchIntersection", 1),
];

type R = Result<Value, String>;

pub fn call(interp: &Interp, name: &str, a: &[Value]) -> R {
    let apply = |f: &Value, x: Value| interp.apply(f, x).map_err(|e| e.message);
    Ok(match name {
        "vec2" => Value::Vec2(glam::vec2(f(&a[0])?, f(&a[1])?)),
        "vec3" => Value::Vec3(glam::vec3(f(&a[0])?, f(&a[1])?, f(&a[2])?)),
        "vec4" => Value::Vec4(glam::vec4(f(&a[0])?, f(&a[1])?, f(&a[2])?, f(&a[3])?)),
        "sin" => Value::F32(f(&a[0])?.sin()),
        "cos" => Value::F32(f(&a[0])?.cos()),
        "tan" => Value::F32(f(&a[0])?.tan()),
        "sqrt" => Value::F32(f(&a[0])?.sqrt()),
        "abs" => Value::F32(f(&a[0])?.abs()),
        "min" => Value::F32(f(&a[0])?.min(f(&a[1])?)),
        "max" => Value::F32(f(&a[0])?.max(f(&a[1])?)),
        "floor" => Value::I32(f(&a[0])?.floor() as i32),
        "mod" => {
            let (x, m) = (i(&a[0])?, i(&a[1])?);
            if m == 0 {
                return Err("`mod` by zero".into());
            }
            Value::I32(x.rem_euclid(m))
        }
        "pi" => Value::F32(std::f32::consts::PI),
        "toF32" => Value::F32(i(&a[0])? as f32),
        "toU32" => {
            let n = i(&a[0])?;
            Value::U32(u32::try_from(n).map_err(|_| format!("toU32 of a negative number ({n})"))?)
        }
        "dot" => Value::F32(v3(&a[0])?.dot(v3(&a[1])?)),
        "cross" => Value::Vec3(v3(&a[0])?.cross(v3(&a[1])?)),
        "normalize" => Value::Vec3(v3(&a[0])?.normalize_or_zero()),
        "identity" => Value::Mat4(Mat4::IDENTITY),
        "translate" => Value::Mat4(Mat4::from_translation(v3(&a[0])?)),
        "scale" => Value::Mat4(Mat4::from_scale(v3(&a[0])?)),
        "rotateX" => Value::Mat4(Mat4::from_rotation_x(f(&a[0])?)),
        "rotateY" => Value::Mat4(Mat4::from_rotation_y(f(&a[0])?)),
        "rotateZ" => Value::Mat4(Mat4::from_rotation_z(f(&a[0])?)),
        "lookAt" => Value::Mat4(Mat4::look_at_rh(v3(&a[0])?, v3(&a[1])?, v3(&a[2])?)),
        // wgpu's clip space has depth 0..1, which is what `perspective_rh` produces.
        "perspectiveMat" => Value::Mat4(Mat4::perspective_rh(f(&a[0])?, f(&a[1])?, f(&a[2])?, f(&a[3])?)),
        "map" => {
            let out = list(&a[1])?.iter().map(|x| apply(&a[0], x.clone())).collect::<Result<Vec<_>, _>>()?;
            Value::List(List::new(out))
        }
        "zipWith" => {
            let (xs, ys) = (list(&a[1])?, list(&a[2])?);
            let mut out = Vec::with_capacity(xs.len().min(ys.len()));
            for (x, y) in xs.iter().zip(ys) {
                let g = apply(&a[0], x.clone())?;
                out.push(apply(&g, y.clone())?);
            }
            Value::List(List::new(out))
        }
        "filter" => {
            let mut out = Vec::new();
            for x in list(&a[1])? {
                if interp.truthy(&apply(&a[0], x.clone())?)? {
                    out.push(x.clone());
                }
            }
            Value::List(List::new(out))
        }
        "foldl" => {
            let mut acc = a[1].clone();
            for x in list(&a[2])? {
                let g = apply(&a[0], acc)?;
                acc = apply(&g, x.clone())?;
            }
            acc
        }
        // A loop, not recursion, so long lists don't go deep.
        "foldr" => {
            let mut acc = a[1].clone();
            for x in list(&a[2])?.iter().rev() {
                let g = apply(&a[0], x.clone())?;
                acc = apply(&g, acc)?;
            }
            acc
        }
        "join" => {
            let sep = string(&a[0])?;
            let parts = list(&a[1])?.iter().map(string).collect::<Result<Vec<_>, _>>()?;
            Value::Str(parts.iter().map(|p| &**p).collect::<Vec<&str>>().join(&sep).into())
        }
        "concat" => {
            let mut out = Vec::new();
            for xs in list(&a[0])? {
                out.extend(list(xs)?.iter().cloned());
            }
            Value::List(List::new(out))
        }
        "reverse" => Value::List(List::new(list(&a[0])?.iter().rev().cloned().collect())),
        "take" => {
            let n = i(&a[0])?.max(0) as usize;
            Value::List(List::new(list(&a[1])?.iter().take(n).cloned().collect()))
        }
        "drop" => {
            let n = i(&a[0])?.max(0) as usize;
            Value::List(List::new(list(&a[1])?.iter().skip(n).cloned().collect()))
        }
        "range" => Value::List(List::new((i(&a[0])?..i(&a[1])?).map(Value::I32).collect())),
        "length" => Value::I32(list(&a[0])?.len() as i32),
        "show" => Value::Str(super::eval::show_full(&a[0]).into()),
        "showFixed" => {
            let digits = i(&a[0])?.clamp(0, 20) as usize;
            Value::Str(format!("{:.*}", digits, f(&a[1])?).into())
        }
        "chars" => Value::List(List::new(string(&a[0])?.chars().map(Value::Char).collect())),
        "fromChars" => {
            let mut out = String::new();
            for c in list(&a[0])? {
                match c {
                    Value::Char(c) => out.push(*c),
                    other => return Err(format!("expected a Char, got {}", show(other))),
                }
            }
            Value::Str(out.into())
        }
        "ord" => match a[0] {
            Value::Char(c) => Value::I32(c as i32),
            ref other => return Err(format!("expected a Char, got {}", show(other))),
        },
        "chr" => {
            let n = i(&a[0])?;
            Value::Char(u32::try_from(n).ok().and_then(char::from_u32).ok_or_else(|| format!("{n} isn't a character code"))?)
        }
        "trace" => {
            interp.trace(string(&a[0])?.to_string());
            a[1].clone()
        }
        "image" => Value::Image(ImageRef::File(string(&a[0])?)),
        "renderTexture" => {
            let (w, h) = (i(&a[0])?, i(&a[1])?);
            if !(1..=4096).contains(&w) || !(1..=4096).contains(&h) {
                return Err(format!("a rendered texture must be 1 to 4096 pixels on each side, not {w}x{h}"));
            }
            let Value::Vec4(clear) = a[2] else { return Err("expected a Vec4 clear colour".into()) };
            let draws = list(&a[3])?
                .iter()
                .map(|d| match d {
                    Value::DrawCall(d) => Ok(d.clone()),
                    other => Err(format!("expected a DrawCall, got {}", show(other))),
                })
                .collect::<Result<Vec<_>, String>>()?;
            Value::Image(ImageRef::Rendered(Rc::new(RenderedImage { size: [w as u32, h as u32], clear, draws })))
        }
        "shader" => Value::Shader(string(&a[0])?),
        "uniforms" => Value::Uniforms(Rc::new(uniforms(&a[0])?)),
        "noUniforms" => Value::Uniforms(Rc::new(UniformData::default())),
        "mesh" => Value::Mesh(Rc::new(mesh(&a[0], &a[1], &a[2])?)),
        "drawMesh" => {
            let material = material(&a[0])?;
            let Value::Mat4(view_proj) = a[1] else { return Err("expected a Mat4".into()) };
            let Value::Mat4(model) = a[2] else { return Err("expected a Mat4".into()) };
            let Value::Mesh(mesh) = &a[3] else { return Err("expected a Mesh".into()) };
            if let Some(expected) = material.expected_layout() {
                if mesh.layout != expected {
                    let found: Vec<&str> = mesh.layout.iter().map(|f| f.name()).collect();
                    return Err(format!("{}, but this mesh's vertices are ({})", material.describe(), found.join(", ")));
                }
            }
            let mvp = view_proj * model;
            Value::DrawCall(Rc::new(DrawCall {
                material,
                mvp,
                model,
                mesh: mesh.clone(),
                cull: Cull::None,
                blend: Blend::Opaque,
                instances: None,
            }))
        }
        "withCulling" => {
            let cull = match ctor_name(&a[0])? {
                "CullNone" => Cull::None,
                "CullBack" => Cull::Back,
                "CullFront" => Cull::Front,
                other => return Err(format!("unknown culling mode {other}")),
            };
            let mut d = draw_call(&a[1])?;
            d.cull = cull;
            Value::DrawCall(Rc::new(d))
        }
        "withBlend" => {
            let blend = match ctor_name(&a[0])? {
                "Opaque" => Blend::Opaque,
                "AlphaBlend" => Blend::Alpha,
                "Additive" => Blend::Additive,
                other => return Err(format!("unknown blend mode {other}")),
            };
            let mut d = draw_call(&a[1])?;
            d.blend = blend;
            Value::DrawCall(Rc::new(d))
        }
        "instanced" => {
            let records = list(&a[0])?;
            let mut d = draw_call(&a[1])?;
            if records.is_empty() {
                // Nothing to draw: zero instances.
                d.instances = Some(Rc::new(InstanceData { key: 0, layout: Vec::new(), bytes: Vec::new(), count: 0 }));
            } else {
                let (layout, bytes) = pack_records(records, true, "instance")?;
                let mut h = DefaultHasher::new();
                (&layout, &bytes).hash(&mut h);
                let count = records.len() as u32;
                d.instances = Some(Rc::new(InstanceData { key: h.finish(), layout, bytes, count }));
            }
            Value::DrawCall(Rc::new(d))
        }
        _ => return cad_call(interp, name, a),
    })
}

/// The CAD primitives. They build construction trees (see `crate::cad`);
/// only `volume`, `bounds` and `solidMesh` run the geometry kernel.
fn cad_call(interp: &Interp, name: &str, a: &[Value]) -> R {
    use crate::cad::{Op, Sketch, SketchNode as K, Solid, SolidNode as S};
    use glam::{DMat3, DMat4, DVec2, DVec3, EulerRot};
    let positive = |what: &str, x: f32| {
        if x > 0.0 && x.is_finite() { Ok(x as f64) } else { Err(format!("{what} must be positive, not {x}")) }
    };
    let solid = |n| Value::Solid(Solid::new(n));
    let sketch = |n| Value::Sketch(Sketch::new(n));
    Ok(match name {
        "cube" => {
            let s = v3(&a[0])?;
            if s.min_element() <= 0.0 || !s.is_finite() {
                return Err(format!("a cube's sides must be positive, not {}", show(&a[0])));
            }
            solid(S::Cube(s.as_dvec3()))
        }
        "sphere" => solid(S::Sphere(positive("a sphere's radius", f(&a[0])?)?)),
        "cylinder" => {
            let r = positive("a cylinder's radius", f(&a[0])?)?;
            solid(S::Cylinder { bottom: r, top: r, height: positive("a cylinder's height", f(&a[1])?)? })
        }
        "cone" => {
            let (bottom, top) = (f(&a[0])?, f(&a[1])?);
            if bottom < 0.0 || top < 0.0 || bottom.max(top) <= 0.0 {
                return Err(format!("a cone's radii can't be negative, and one must be positive (got {bottom} and {top})"));
            }
            solid(S::Cylinder { bottom: bottom as f64, top: top as f64, height: positive("a cone's height", f(&a[2])?)? })
        }
        "extrude" => solid(S::Extrude { sketch: sk(&a[1])?, height: positive("the height", f(&a[0])?)?, twist: 0.0 }),
        "extrudeTwist" => solid(S::Extrude {
            sketch: sk(&a[2])?,
            height: positive("the height", f(&a[1])?)?,
            twist: f(&a[0])? as f64,
        }),
        "revolve" => {
            let degrees = f(&a[0])?;
            if !(degrees > 0.0 && degrees <= 360.0) {
                return Err(format!("revolve takes 0 to 360 degrees, not {degrees}"));
            }
            solid(S::Revolve { sketch: sk(&a[1])?, degrees: degrees as f64 })
        }
        "hull" => solid(S::Hull(solids(&a[0])?)),
        "moved" => solid(S::Transform(DMat4::from_translation(v3(&a[0])?.as_dvec3()), so(&a[1])?)),
        "rotated" => {
            // Degrees about X, then Y, then Z (as OpenSCAD and Manifold do).
            let d = v3(&a[0])?.as_dvec3();
            let m = DMat4::from_euler(EulerRot::ZYX, d.z.to_radians(), d.y.to_radians(), d.x.to_radians());
            solid(S::Transform(m, so(&a[1])?))
        }
        "scaled" => {
            let s = v3(&a[0])?;
            if s.x * s.y * s.z == 0.0 {
                return Err(format!("scaling by zero flattens the solid ({})", show(&a[0])));
            }
            solid(S::Transform(DMat4::from_scale(s.as_dvec3()), so(&a[1])?))
        }
        "mirrored" => {
            let n = v3(&a[0])?.as_dvec3().normalize_or_zero();
            if n == DVec3::ZERO {
                return Err("mirrored needs a non-zero normal".into());
            }
            let m = glam::DMat3::IDENTITY - 2.0 * DMat3::from_cols(n * n.x, n * n.y, n * n.z);
            solid(S::Transform(DMat4::from_mat3(m), so(&a[1])?))
        }
        "transformed" => {
            let Value::Mat4(m) = a[0] else { return Err("expected a Mat4".into()) };
            if m.determinant().abs() < 1e-12 {
                return Err("transformed needs an invertible matrix".into());
            }
            solid(S::Transform(m.as_dmat4(), so(&a[1])?))
        }
        "withSegments" => {
            let n = i(&a[0])?;
            if !(3..=10_000).contains(&n) {
                return Err(format!("withSegments takes 3 to 10000 segments, not {n}"));
            }
            solid(S::Segments(n as u32, so(&a[1])?))
        }
        "colored" => {
            let Value::Vec4(c) = a[0] else { return Err("expected a Vec4 colour".into()) };
            solid(S::Color(c.to_array(), so(&a[1])?))
        }
        "rounded" => solid(S::Rounded(positive("the rounding radius", f(&a[0])?)?, so(&a[1])?)),
        "filleted" => solid(S::Filleted(positive("the fillet radius", f(&a[0])?)?, so(&a[1])?)),
        "solidUnion" => solid(S::Boolean(Op::Union, solids(&a[0])?)),
        "solidDifference" => solid(S::Boolean(Op::Difference, vec![so(&a[0])?, so(&a[1])?])),
        "solidIntersection" => solid(S::Boolean(Op::Intersection, solids(&a[0])?)),
        "volume" => Value::F32(crate::cad::evaluate(&*so(&a[0])?)?.volume() as f32),
        "bounds" => {
            let (lo, hi) = crate::cad::bounds(&*crate::cad::evaluate(&*so(&a[0])?)?);
            interp.record("Bounds", &[("lower", Value::Vec3(lo.as_vec3())), ("upper", Value::Vec3(hi.as_vec3()))])?
        }
        "solidMesh" => {
            let Value::Vec4(color) = a[0] else { return Err("expected a Vec4 colour".into()) };
            let m = crate::cad::evaluate(&*so(&a[1])?)?;
            let t = crate::cad::triangles(&m);
            if t.indices.is_empty() {
                return Err("solidMesh of an empty solid".into());
            }
            Value::Mesh(Rc::new(crate::cad::shaded_mesh(&t, color)))
        }
        "polygon" => {
            let points = list(&a[0])?
                .iter()
                .map(|p| match p {
                    Value::Vec2(v) if v.is_finite() => Ok(v.as_dvec2()),
                    other => Err(format!("expected a Vec2 point, got {}", show(other))),
                })
                .collect::<Result<Vec<DVec2>, String>>()?;
            if points.len() < 3 {
                return Err(format!("a polygon needs at least 3 points, not {}", points.len()));
            }
            sketch(K::Polygon(points))
        }
        "circle" => sketch(K::Circle(positive("a circle's radius", f(&a[0])?)?)),
        "rect" => {
            let Value::Vec2(s) = a[0] else { return Err("expected a Vec2".into()) };
            if s.min_element() <= 0.0 || !s.is_finite() {
                return Err(format!("a rectangle's sides must be positive, not {}", show(&a[0])));
            }
            sketch(K::Rect(s.as_dvec2()))
        }
        "offset" => sketch(K::Offset(f(&a[0])? as f64, sk(&a[1])?)),
        "moved2" => {
            let Value::Vec2(v) = a[0] else { return Err("expected a Vec2".into()) };
            sketch(K::Transform(DMat3::from_translation(v.as_dvec2()), sk(&a[1])?))
        }
        "rotated2" => sketch(K::Transform(DMat3::from_angle((f(&a[0])? as f64).to_radians()), sk(&a[1])?)),
        "sketchUnion" => sketch(K::Boolean(Op::Union, sketches(&a[0])?)),
        "sketchDifference" => sketch(K::Boolean(Op::Difference, vec![sk(&a[0])?, sk(&a[1])?])),
        "sketchIntersection" => sketch(K::Boolean(Op::Intersection, sketches(&a[0])?)),
        _ => return Err(format!("primitive `{name}` is declared but has no implementation")),
    })
}

fn so(v: &Value) -> Result<std::sync::Arc<crate::cad::Solid>, String> {
    match v {
        Value::Solid(s) => Ok(s.clone()),
        other => Err(format!("expected a Solid, got {}", show(other))),
    }
}

fn sk(v: &Value) -> Result<std::sync::Arc<crate::cad::Sketch>, String> {
    match v {
        Value::Sketch(s) => Ok(s.clone()),
        other => Err(format!("expected a Sketch, got {}", show(other))),
    }
}

fn solids(v: &Value) -> Result<Vec<std::sync::Arc<crate::cad::Solid>>, String> {
    list(v)?.iter().map(so).collect()
}

fn sketches(v: &Value) -> Result<Vec<std::sync::Arc<crate::cad::Sketch>>, String> {
    list(v)?.iter().map(sk).collect()
}

fn f(v: &Value) -> Result<f32, String> {
    match v {
        Value::F32(x) => Ok(*x),
        other => Err(format!("expected F32, got {}", show(other))),
    }
}

fn i(v: &Value) -> Result<i32, String> {
    match v {
        Value::I32(x) => Ok(*x),
        other => Err(format!("expected I32, got {}", show(other))),
    }
}

fn v3(v: &Value) -> Result<Vec3, String> {
    match v {
        Value::Vec3(x) => Ok(*x),
        other => Err(format!("expected Vec3, got {}", show(other))),
    }
}

fn string(v: &Value) -> Result<Rc<str>, String> {
    match v {
        Value::Str(s) => Ok(s.clone()),
        other => Err(format!("expected a string, got {}", show(other))),
    }
}

fn list(v: &Value) -> Result<&[Value], String> {
    match v {
        Value::List(xs) => Ok(xs.as_slice()),
        other => Err(format!("expected a list, got {}", show(other))),
    }
}

fn ctor_name(v: &Value) -> Result<&str, String> {
    match v {
        Value::Data(d) => Ok(&d.ctor.name),
        other => Err(format!("expected a constructor, got {}", show(other))),
    }
}

fn material(v: &Value) -> Result<Material, String> {
    let Value::Data(d) = v else { return Err(format!("expected a Material, got {}", show(v))) };
    match (&*d.ctor.name, d.fields.as_slice()) {
        ("VertexColor", []) => Ok(Material::VertexColor),
        ("Shaded", []) => Ok(Material::Shaded),
        ("Textured", [Value::Image(img)]) => Ok(Material::Textured(img.clone())),
        ("Custom", [Value::Shader(shader), Value::Uniforms(u), images]) => {
            let images = list(images)?
                .iter()
                .map(|i| match i {
                    Value::Image(p) => Ok(p.clone()),
                    other => Err(format!("expected an Image, got {}", show(other))),
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Material::Custom { shader: shader.clone(), uniforms: u.clone(), images })
        }
        (other, _) => Err(format!("unknown material {other}")),
    }
}

/// A record's fields, for a shader's uniform buffer. The type checker has
/// already made sure every field has a GPU-compatible type.
fn uniforms(v: &Value) -> Result<UniformData, String> {
    let Value::Data(d) = v else { return Err(format!("`uniforms` needs a record, got {}", show(v))) };
    let mut fields = Vec::new();
    for (name, value) in d.ctor.fields.iter().zip(&d.fields) {
        let u = match value {
            Value::F32(x) => UniformValue::F32(*x),
            Value::I32(x) => UniformValue::I32(*x),
            Value::U32(x) => UniformValue::U32(*x),
            Value::Vec2(v) => UniformValue::Vec2(v.to_array()),
            Value::Vec3(v) => UniformValue::Vec3(v.to_array()),
            Value::Vec4(v) => UniformValue::Vec4(v.to_array()),
            Value::Mat4(m) => UniformValue::Mat4(m.to_cols_array()),
            other => return Err(format!("{} can't go in a uniform buffer", show(other))),
        };
        fields.push((name.clone(), u));
    }
    Ok(UniformData { fields })
}

/// Pack a list of vertex records into bytes. The type checker has already
/// made sure every field is a vertex-compatible type.
fn mesh(topology: &Value, vertices: &Value, indices: &Value) -> Result<MeshData, String> {
    let topology = match ctor_name(topology)? {
        "PointList" => Topology::PointList,
        "LineList" => Topology::LineList,
        "LineStrip" => Topology::LineStrip,
        "TriangleList" => Topology::TriangleList,
        "TriangleStrip" => Topology::TriangleStrip,
        other => return Err(format!("unknown topology {other}")),
    };
    let vertices = list(vertices)?;
    if vertices.is_empty() {
        return Err("a mesh needs at least one vertex".into());
    }
    let (layout, bytes) = pack_records(vertices, false, "vertex")?;

    let vertex_count = vertices.len() as u32;
    let mut idx = Vec::new();
    for v in list(indices)? {
        let Value::U32(n) = v else { return Err(format!("expected a U32 index, got {}", show(v))) };
        if *n >= vertex_count {
            return Err(format!("index {n} is out of range: the mesh has {vertex_count} vertices"));
        }
        idx.push(*n);
    }

    let mut h = DefaultHasher::new();
    (topology, &layout, &bytes, &idx).hash(&mut h);
    Ok(MeshData { key: h.finish(), topology, layout, vertex_bytes: bytes, indices: idx })
}

fn draw_call(v: &Value) -> Result<DrawCall, String> {
    match v {
        Value::DrawCall(d) => Ok((**d).clone()),
        other => Err(format!("expected a DrawCall, got {}", show(other))),
    }
}

/// Records to bytes, field after field, and the layout they share. A `Mat4`
/// (allowed for instances) becomes four `Vec4` columns.
fn pack_records(records: &[Value], allow_mat4: bool, what: &str) -> Result<(Vec<VertexFormat>, Vec<u8>), String> {
    let mut layout = Vec::new();
    let mut bytes: Vec<u8> = Vec::new();
    for (n, record) in records.iter().enumerate() {
        let Value::Data(d) = record else { return Err(format!("{what} {n} is not a record")) };
        let mut this_layout = Vec::with_capacity(d.fields.len());
        for field in &d.fields {
            if let (Value::Mat4(m), true) = (field, allow_mat4) {
                bytes.extend_from_slice(bytemuck::cast_slice(&m.to_cols_array()));
                this_layout.extend([VertexFormat::Vec4; 4]);
                continue;
            }
            let format = match field {
                Value::F32(x) => {
                    bytes.extend_from_slice(bytemuck::bytes_of(x));
                    VertexFormat::F32
                }
                Value::I32(x) => {
                    bytes.extend_from_slice(bytemuck::bytes_of(x));
                    VertexFormat::I32
                }
                Value::U32(x) => {
                    bytes.extend_from_slice(bytemuck::bytes_of(x));
                    VertexFormat::U32
                }
                Value::Vec2(v) => {
                    bytes.extend_from_slice(bytemuck::cast_slice(&v.to_array()));
                    VertexFormat::Vec2
                }
                Value::Vec3(v) => {
                    bytes.extend_from_slice(bytemuck::cast_slice(&v.to_array()));
                    VertexFormat::Vec3
                }
                Value::Vec4(v) => {
                    bytes.extend_from_slice(bytemuck::cast_slice(&v.to_array()));
                    VertexFormat::Vec4
                }
                other => return Err(format!("{} can't go in a vertex buffer", show(other))),
            };
            this_layout.push(format);
        }
        if n == 0 {
            layout = this_layout;
        } else if this_layout != layout {
            return Err(format!("{what} {n} has a different layout from {what} 0"));
        }
    }
    Ok((layout, bytes))
}
