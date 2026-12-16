//! The part viewer: an orbit camera around the part, a grid on the ground
//! plane (Z up, as in CAD programs), and the draw calls that show a part.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use glam::{DVec3, Mat4, Vec3, Vec4};

use crate::cad::PartMesh;
use crate::scene::{Blend, Cull, DrawCall, Material, MeshData, Topology, VertexFormat};

const FOV: f32 = 0.7;

pub struct OrbitCamera {
    pub target: Vec3,
    /// Around Z, from +X.
    pub yaw: f32,
    /// Above the ground plane.
    pub pitch: f32,
    pub distance: f32,
    /// The size of what's shown, for the clipping planes.
    pub radius: f32,
    pub ortho: bool,
    /// Width over height of the view, as last drawn (for framing).
    pub aspect: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        OrbitCamera {
            target: Vec3::ZERO,
            yaw: -60f32.to_radians(),
            pitch: 28f32.to_radians(),
            distance: 60.0,
            radius: 20.0,
            ortho: false,
            aspect: 1.5,
        }
    }
}

impl OrbitCamera {
    fn direction(&self) -> Vec3 {
        Vec3::new(self.pitch.cos() * self.yaw.cos(), self.pitch.cos() * self.yaw.sin(), self.pitch.sin())
    }

    pub fn eye(&self) -> Vec3 {
        self.target + self.distance * self.direction()
    }

    pub fn view(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye(), self.target, Vec3::Z)
    }

    pub fn projection(&self, aspect: f32) -> Mat4 {
        let reach = self.distance + 4.0 * self.radius;
        if self.ortho {
            // The same framing as the perspective view has at the target.
            let h = self.distance * (FOV / 2.0).tan();
            Mat4::orthographic_rh(-h * aspect, h * aspect, -h, h, -reach, reach)
        } else {
            Mat4::perspective_rh(FOV, aspect, (self.distance * 0.01).max(1e-4), reach)
        }
    }

    /// Look at the whole box from the current direction, fitting whichever
    /// of the view's width and height is narrower.
    pub fn fit(&mut self, bounds: (DVec3, DVec3)) {
        let (lo, hi) = (bounds.0.as_vec3(), bounds.1.as_vec3());
        self.target = (lo + hi) / 2.0;
        self.radius = ((hi - lo).length() / 2.0).max(1e-3);
        let half_height = FOV / 2.0;
        let half_width = ((FOV / 2.0).tan() * self.aspect).atan();
        self.distance = self.radius / half_height.min(half_width).sin() * 1.05;
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch + dy * 0.008).clamp(-1.55, 1.55);
    }

    /// Move the target with the pointer: `dx`, `dy` in pixels of a view
    /// `height` pixels tall.
    pub fn pan(&mut self, dx: f32, dy: f32, height: f32) {
        let per_pixel = 2.0 * self.distance * (FOV / 2.0).tan() / height.max(1.0);
        let forward = -self.direction();
        let right = forward.cross(Vec3::Z).normalize_or(Vec3::X);
        let up = right.cross(forward);
        self.target += (-right * dx + up * dy) * per_pixel;
    }

    pub fn zoom(&mut self, scroll: f32) {
        self.distance = (self.distance * (-scroll * 0.002).exp()).clamp(1e-3, 1e7);
    }
}

/// Lines on the ground plane around the part, every power of ten that
/// gives a handful of squares across it, with the X (red) and Y (green)
/// axes and a short Z (blue) axis.
pub fn grid(bounds: (DVec3, DVec3)) -> MeshData {
    let (lo, hi) = (bounds.0.as_vec3(), bounds.1.as_vec3());
    let size = (hi - lo).max_element().max(1e-3);
    let step = 10f32.powf((size / 4.0).log10().floor());
    let reach = [lo.x, lo.y, hi.x, hi.y].iter().fold(size * 0.75, |m, v| m.max(v.abs()));
    let n = (reach / step).ceil() as i32 + 1;
    let half = n as f32 * step;

    let line_color = Vec4::new(0.5, 0.55, 0.65, 0.18);
    let mut lines: Vec<(Vec3, Vec3, Vec4)> = Vec::new();
    for i in -n..=n {
        let t = i as f32 * step;
        let (cx, cy) = if i == 0 {
            (Vec4::new(0.8, 0.2, 0.2, 0.8), Vec4::new(0.25, 0.7, 0.25, 0.8))
        } else {
            (line_color, line_color)
        };
        // Parallel to X at y = t, and to Y at x = t.
        lines.push((Vec3::new(-half, t, 0.0), Vec3::new(half, t, 0.0), cx));
        lines.push((Vec3::new(t, -half, 0.0), Vec3::new(t, half, 0.0), cy));
    }
    lines.push((Vec3::ZERO, Vec3::new(0.0, 0.0, step * 2.0), Vec4::new(0.3, 0.45, 0.95, 0.8)));

    let mut bytes = Vec::with_capacity(lines.len() * 56);
    for (a, b, c) in &lines {
        for p in [a, b] {
            bytes.extend_from_slice(bytemuck::cast_slice(&p.to_array()));
            bytes.extend_from_slice(bytemuck::cast_slice(&c.to_array()));
        }
    }
    let mut h = DefaultHasher::new();
    ("grid", &bytes).hash(&mut h);
    MeshData {
        key: h.finish(),
        topology: Topology::LineList,
        layout: vec![VertexFormat::Vec3, VertexFormat::Vec4],
        indices: (0..lines.len() as u32 * 2).collect(),
        vertex_bytes: bytes,
    }
}

/// A part ready to draw: the worker's meshes, shared with the renderer.
pub struct PartView {
    pub mesh: PartMesh,
    faces: Rc<MeshData>,
    edges: Rc<MeshData>,
    grid: Rc<MeshData>,
}

impl PartView {
    pub fn new(mut mesh: PartMesh) -> PartView {
        let empty = || MeshData {
            key: 0,
            topology: Topology::TriangleList,
            layout: Vec::new(),
            vertex_bytes: Vec::new(),
            indices: Vec::new(),
        };
        let faces = Rc::new(std::mem::replace(&mut mesh.faces, empty()));
        let edges = Rc::new(std::mem::replace(&mut mesh.edges, empty()));
        let grid = Rc::new(grid(mesh.bounds));
        PartView { mesh, faces, edges, grid }
    }

    pub fn draws(&self, camera: &OrbitCamera, aspect: f32, edges: bool) -> Vec<Rc<DrawCall>> {
        let view = camera.view();
        let view_proj = camera.projection(aspect) * view;
        let draw = |mesh: &Rc<MeshData>, material, model, blend| {
            Rc::new(DrawCall {
                material,
                mvp: view_proj,
                model,
                mesh: mesh.clone(),
                cull: Cull::None,
                blend,
                instances: None,
            })
        };
        let mut out = Vec::new();
        if !self.faces.indices.is_empty() {
            // `model` is the view, so the light moves with the camera.
            out.push(draw(&self.faces, Material::Shaded, view, Blend::Opaque));
        }
        if edges && !self.edges.indices.is_empty() {
            out.push(draw(&self.edges, Material::VertexColor, Mat4::IDENTITY, Blend::Opaque));
        }
        out.push(draw(&self.grid, Material::VertexColor, Mat4::IDENTITY, Blend::Alpha));
        out
    }
}

impl PartView {
    /// The point of the part under the pointer, for measuring. `ndc` is the
    /// pointer in normalized device coordinates and `pixels` the view's size;
    /// a hit within `snap` pixels of a corner of its triangle snaps to the
    /// corner, so measuring between corners is exact. `None` if the ray misses.
    pub fn pick(&self, camera: &OrbitCamera, aspect: f32, ndc: glam::Vec2, pixels: glam::Vec2, snap: f32) -> Option<(Vec3, bool)> {
        let view_proj = camera.projection(aspect) * camera.view();
        let inverse = view_proj.inverse();
        let origin = inverse.project_point3(Vec3::new(ndc.x, ndc.y, 0.0));
        let dir = (inverse.project_point3(Vec3::new(ndc.x, ndc.y, 1.0)) - origin).normalize_or_zero();
        let t = &self.mesh.triangles;
        let corner = |tri: usize, k: usize| Vec3::from(t.positions[t.indices[tri * 3 + k] as usize]);
        let mut best: Option<(f32, usize)> = None;
        for tri in 0..t.indices.len() / 3 {
            if let Some(d) = ray_triangle(origin, dir, corner(tri, 0), corner(tri, 1), corner(tri, 2)) {
                if best.is_none_or(|(b, _)| d < b) {
                    best = Some((d, tri));
                }
            }
        }
        let (d, tri) = best?;
        let hit = origin + dir * d;
        let to_pixels = |p: Vec3| {
            let c = view_proj.project_point3(p);
            glam::Vec2::new(c.x, -c.y) * pixels / 2.0
        };
        let here = to_pixels(hit);
        let nearest = (0..3).map(|k| corner(tri, k)).min_by(|a, b| {
            to_pixels(*a).distance(here).total_cmp(&to_pixels(*b).distance(here))
        })?;
        if to_pixels(nearest).distance(here) <= snap { Some((nearest, true)) } else { Some((hit, false)) }
    }
}

/// Möller–Trumbore: how far along the ray it meets the triangle (both sides).
fn ray_triangle(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let (e1, e2) = (b - a, c - a);
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = origin - a;
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (t > 0.0).then_some(t)
}

/// `40 × 30 × 12` with sensible precision.
pub fn size_label(bounds: (DVec3, DVec3)) -> String {
    let s = bounds.1 - bounds.0;
    format!("{} × {} × {}", number(s.x), number(s.y), number(s.z))
}

pub fn point_label(p: Vec3) -> String {
    format!("({}, {}, {})", number(p.x as f64), number(p.y as f64), number(p.z as f64))
}

pub fn number(x: f64) -> String {
    let s = if x.abs() >= 100.0 { format!("{x:.0}") } else if x.abs() >= 1.0 { format!("{x:.2}") } else { format!("{x:.4}") };
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rays_hit_triangles() {
        let (a, b, c) = (Vec3::ZERO, Vec3::X, Vec3::Y);
        let d = ray_triangle(Vec3::new(0.2, 0.2, 5.0), -Vec3::Z, a, b, c);
        assert_eq!(d, Some(5.0));
        assert_eq!(ray_triangle(Vec3::new(2.0, 2.0, 5.0), -Vec3::Z, a, b, c), None);
        assert_eq!(ray_triangle(Vec3::new(0.2, 0.2, 5.0), Vec3::Z, a, b, c), None);
    }

    #[test]
    fn picking_snaps_to_corners() {
        let cube = crate::cad::Solid::new(crate::cad::SolidNode::Cube(DVec3::splat(10.0)));
        let part = PartView::new(crate::cad::build_part(&cube, None, crate::cad::Quality::Final).unwrap());
        let mut camera = OrbitCamera { aspect: 1.0, ..Default::default() };
        camera.fit(part.mesh.bounds);
        let pixels = glam::Vec2::new(800.0, 800.0);
        // The centre of the view is on the cube, not near a corner.
        let (p, snapped) = part.pick(&camera, 1.0, glam::Vec2::ZERO, pixels, 8.0).unwrap();
        assert!(!snapped && p.abs().max_element() <= 5.0 + 1e-3);
        // Aim at the top corner nearest the camera: it snaps there exactly.
        let view_proj = camera.projection(1.0) * camera.view();
        let corner = Vec3::new(5.0, -5.0, 5.0);
        let aim = view_proj.project_point3(corner) + Vec3::new(0.004, 0.0, 0.0);
        let (p, snapped) = part.pick(&camera, 1.0, aim.truncate(), pixels, 8.0).unwrap();
        assert!(snapped);
        assert_eq!(p, corner);
        // A miss.
        assert!(part.pick(&camera, 1.0, glam::Vec2::new(0.99, 0.99), pixels, 8.0).is_none());
    }
}
