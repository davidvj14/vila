//! Parts as bytes, for the web demo's CAD worker: the page sends a
//! construction tree to a Web Worker (the same wasm module, loaded again in a
//! thread of its own), which builds it and sends the mesh back. Without it,
//! the browser would wait for the kernel on every build.
//!
//! The encoding is plain little-endian. A subtree used twice is sent once and
//! then referred to by number (both sides number nodes in the order they
//! finish them).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use glam::{DMat3, DMat4, DVec2, DVec3};

use crate::cad::{Failure, Op, PartMesh, Quality, Sketch, SketchNode, Solid, SolidNode, Triangles};

/// A node sent before: the next u32 is its number.
const REPEAT: u8 = 255;

#[derive(Default)]
struct Writer {
    out: Vec<u8>,
    solids: HashMap<u64, u32>,
    sketches: HashMap<u64, u32>,
}

impl Writer {
    fn u8(&mut self, x: u8) {
        self.out.push(x);
    }
    fn u32(&mut self, x: u32) {
        self.out.extend_from_slice(&x.to_le_bytes());
    }
    fn u64(&mut self, x: u64) {
        self.out.extend_from_slice(&x.to_le_bytes());
    }
    fn f32(&mut self, x: f32) {
        self.out.extend_from_slice(&x.to_le_bytes());
    }
    fn f64(&mut self, x: f64) {
        self.out.extend_from_slice(&x.to_le_bytes());
    }
    fn f64s(&mut self, xs: &[f64]) {
        xs.iter().for_each(|x| self.f64(*x));
    }
    fn len(&mut self, n: usize) {
        self.u32(n as u32);
    }
    fn op(&mut self, op: Op) {
        self.u8(match op {
            Op::Union => 0,
            Op::Difference => 1,
            Op::Intersection => 2,
        });
    }
    fn quality(&mut self, q: Quality) {
        self.u8(match q {
            Quality::Preview => 0,
            Quality::Final => 1,
        });
    }

    fn solid(&mut self, s: &Solid) {
        if let Some(i) = self.solids.get(&s.hash) {
            let i = *i;
            self.u8(REPEAT);
            self.u32(i);
            return;
        }
        match &s.node {
            SolidNode::Cube(v) => {
                self.u8(0);
                self.f64s(&v.to_array());
            }
            SolidNode::Sphere(r) => {
                self.u8(1);
                self.f64(*r);
            }
            SolidNode::Cylinder { bottom, top, height } => {
                self.u8(2);
                self.f64s(&[*bottom, *top, *height]);
            }
            SolidNode::Extrude { sketch, height, twist } => {
                self.u8(3);
                self.sketch(sketch);
                self.f64s(&[*height, *twist]);
            }
            SolidNode::Revolve { sketch, degrees } => {
                self.u8(4);
                self.sketch(sketch);
                self.f64(*degrees);
            }
            SolidNode::Hull(parts) => {
                self.u8(5);
                self.len(parts.len());
                parts.iter().for_each(|p| self.solid(p));
            }
            SolidNode::Boolean(op, parts) => {
                self.u8(6);
                self.op(*op);
                self.len(parts.len());
                parts.iter().for_each(|p| self.solid(p));
            }
            SolidNode::Transform(m, child) => {
                self.u8(7);
                self.f64s(&m.to_cols_array());
                self.solid(child);
            }
            SolidNode::Segments(n, child) => {
                self.u8(8);
                self.u32(*n);
                self.solid(child);
            }
            SolidNode::Color(c, child) => {
                self.u8(9);
                c.iter().for_each(|x| self.f32(*x));
                self.solid(child);
            }
            SolidNode::Rounded(r, child) => {
                self.u8(10);
                self.f64(*r);
                self.solid(child);
            }
            SolidNode::Filleted(r, child) => {
                self.u8(11);
                self.f64(*r);
                self.solid(child);
            }
        }
        let n = self.solids.len() as u32;
        self.solids.insert(s.hash, n);
    }

    fn sketch(&mut self, s: &Sketch) {
        if let Some(i) = self.sketches.get(&s.hash) {
            let i = *i;
            self.u8(REPEAT);
            self.u32(i);
            return;
        }
        match &s.node {
            SketchNode::Polygon(ps) => {
                self.u8(0);
                self.len(ps.len());
                ps.iter().for_each(|p| self.f64s(&p.to_array()));
            }
            SketchNode::Circle(r) => {
                self.u8(1);
                self.f64(*r);
            }
            SketchNode::Rect(size) => {
                self.u8(2);
                self.f64s(&size.to_array());
            }
            SketchNode::Offset(d, child) => {
                self.u8(3);
                self.f64(*d);
                self.sketch(child);
            }
            SketchNode::Boolean(op, parts) => {
                self.u8(4);
                self.op(*op);
                self.len(parts.len());
                parts.iter().for_each(|p| self.sketch(p));
            }
            SketchNode::Transform(m, child) => {
                self.u8(5);
                self.f64s(&m.to_cols_array());
                self.sketch(child);
            }
        }
        let n = self.sketches.len() as u32;
        self.sketches.insert(s.hash, n);
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    solids: Vec<Arc<Solid>>,
    sketches: Vec<Arc<Sketch>>,
}

type R<T> = Result<T, String>;

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> R<[u8; N]> {
        let end = self.at + N;
        let b = self.bytes.get(self.at..end).ok_or("the message ended early")?;
        self.at = end;
        Ok(b.try_into().unwrap())
    }
    fn u8(&mut self) -> R<u8> {
        Ok(self.take::<1>()?[0])
    }
    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    fn f32(&mut self) -> R<f32> {
        Ok(f32::from_le_bytes(self.take()?))
    }
    fn f64(&mut self) -> R<f64> {
        Ok(f64::from_le_bytes(self.take()?))
    }
    fn f64s<const N: usize>(&mut self) -> R<[f64; N]> {
        let mut out = [0.0; N];
        for x in &mut out {
            *x = self.f64()?;
        }
        Ok(out)
    }
    /// A count, checked against what's left so a bad one can't allocate wildly.
    fn len(&mut self, item: usize) -> R<usize> {
        let n = self.u32()? as usize;
        if n.saturating_mul(item) > self.bytes.len() - self.at {
            return Err("a count is larger than the message".into());
        }
        Ok(n)
    }
    fn op(&mut self) -> R<Op> {
        Ok(match self.u8()? {
            0 => Op::Union,
            1 => Op::Difference,
            2 => Op::Intersection,
            t => return Err(format!("unknown boolean {t}")),
        })
    }
    fn quality(&mut self) -> R<Quality> {
        Ok(if self.u8()? == 0 { Quality::Preview } else { Quality::Final })
    }

    fn solid(&mut self) -> R<Arc<Solid>> {
        let tag = self.u8()?;
        if tag == REPEAT {
            let i = self.u32()? as usize;
            return self.solids.get(i).cloned().ok_or_else(|| format!("no solid {i}"));
        }
        let node = match tag {
            0 => SolidNode::Cube(DVec3::from_array(self.f64s()?)),
            1 => SolidNode::Sphere(self.f64()?),
            2 => {
                let [bottom, top, height] = self.f64s()?;
                SolidNode::Cylinder { bottom, top, height }
            }
            3 => {
                let sketch = self.sketch()?;
                let [height, twist] = self.f64s()?;
                SolidNode::Extrude { sketch, height, twist }
            }
            4 => {
                let sketch = self.sketch()?;
                SolidNode::Revolve { sketch, degrees: self.f64()? }
            }
            5 => {
                let n = self.len(1)?;
                SolidNode::Hull((0..n).map(|_| self.solid()).collect::<R<_>>()?)
            }
            6 => {
                let op = self.op()?;
                let n = self.len(1)?;
                SolidNode::Boolean(op, (0..n).map(|_| self.solid()).collect::<R<_>>()?)
            }
            7 => {
                let m = DMat4::from_cols_array(&self.f64s()?);
                SolidNode::Transform(m, self.solid()?)
            }
            8 => {
                let n = self.u32()?;
                SolidNode::Segments(n, self.solid()?)
            }
            9 => {
                let c = [self.f32()?, self.f32()?, self.f32()?, self.f32()?];
                SolidNode::Color(c, self.solid()?)
            }
            10 => {
                let r = self.f64()?;
                SolidNode::Rounded(r, self.solid()?)
            }
            11 => {
                let r = self.f64()?;
                SolidNode::Filleted(r, self.solid()?)
            }
            t => return Err(format!("unknown solid {t}")),
        };
        let s = Solid::new(node);
        self.solids.push(s.clone());
        Ok(s)
    }

    fn sketch(&mut self) -> R<Arc<Sketch>> {
        let tag = self.u8()?;
        if tag == REPEAT {
            let i = self.u32()? as usize;
            return self.sketches.get(i).cloned().ok_or_else(|| format!("no sketch {i}"));
        }
        let node = match tag {
            0 => {
                let n = self.len(16)?;
                SketchNode::Polygon((0..n).map(|_| self.f64s().map(DVec2::from_array)).collect::<R<_>>()?)
            }
            1 => SketchNode::Circle(self.f64()?),
            2 => SketchNode::Rect(DVec2::from_array(self.f64s()?)),
            3 => {
                let d = self.f64()?;
                SketchNode::Offset(d, self.sketch()?)
            }
            4 => {
                let op = self.op()?;
                let n = self.len(1)?;
                SketchNode::Boolean(op, (0..n).map(|_| self.sketch()).collect::<R<_>>()?)
            }
            5 => {
                let m = DMat3::from_cols_array(&self.f64s()?);
                SketchNode::Transform(m, self.sketch()?)
            }
            t => return Err(format!("unknown sketch {t}")),
        };
        let s = Sketch::new(node);
        self.sketches.push(s.clone());
        Ok(s)
    }
}

fn reader(bytes: &[u8]) -> Reader<'_> {
    Reader { bytes, at: 0, solids: Vec::new(), sketches: Vec::new() }
}

/// A job: its number, the quality, the tree.
pub fn encode_job(id: u64, quality: Quality, solid: &Solid) -> Vec<u8> {
    let mut w = Writer::default();
    w.u64(id);
    w.quality(quality);
    w.solid(solid);
    w.out
}

pub fn decode_job(bytes: &[u8]) -> R<(u64, Quality, Arc<Solid>)> {
    let mut r = reader(bytes);
    Ok((r.u64()?, r.quality()?, r.solid()?))
}

/// What a job gives back, without the meshes for drawing (the page makes
/// those from the triangles).
pub struct Built {
    pub id: u64,
    pub result: Result<Mesh, Failure>,
}

pub struct Mesh {
    pub triangles: Triangles,
    pub volume: f64,
    pub bounds: (DVec3, DVec3),
    pub elapsed: Duration,
    pub quality: Quality,
}

pub fn encode_result(id: u64, result: &Result<PartMesh, Failure>) -> Vec<u8> {
    let mut w = Writer::default();
    w.u64(id);
    match result {
        Ok(m) => {
            w.u8(0);
            w.quality(m.quality);
            w.f64(m.elapsed.as_secs_f64());
            w.f64(m.volume);
            w.f64s(&m.bounds.0.to_array());
            w.f64s(&m.bounds.1.to_array());
            let t = &m.triangles;
            w.len(t.positions.len());
            t.positions.iter().flatten().for_each(|x| w.f32(*x));
            w.len(t.indices.len());
            t.indices.iter().for_each(|i| w.u32(*i));
            w.len(t.colors.len());
            for c in &t.colors {
                match c {
                    Some(c) => {
                        w.u8(1);
                        c.iter().for_each(|x| w.f32(*x));
                    }
                    None => w.u8(0),
                }
            }
        }
        Err(Failure::Cancelled) => w.u8(1),
        Err(Failure::Error(e)) => {
            w.u8(2);
            w.len(e.len());
            w.out.extend_from_slice(e.as_bytes());
        }
    }
    w.out
}

pub fn decode_result(bytes: &[u8]) -> R<Built> {
    let mut r = reader(bytes);
    let id = r.u64()?;
    let result = match r.u8()? {
        0 => {
            let quality = r.quality()?;
            let elapsed = Duration::from_secs_f64(r.f64()?.max(0.0));
            let volume = r.f64()?;
            let bounds = (DVec3::from_array(r.f64s()?), DVec3::from_array(r.f64s()?));
            let n = r.len(12)?;
            let positions = (0..n).map(|_| Ok([r.f32()?, r.f32()?, r.f32()?])).collect::<R<_>>()?;
            let n = r.len(4)?;
            let indices = (0..n).map(|_| r.u32()).collect::<R<_>>()?;
            let n = r.len(1)?;
            let colors = (0..n)
                .map(|_| Ok(if r.u8()? == 1 { Some([r.f32()?, r.f32()?, r.f32()?, r.f32()?]) } else { None }))
                .collect::<R<_>>()?;
            Ok(Mesh { triangles: Triangles { positions, indices, colors }, volume, bounds, elapsed, quality })
        }
        1 => Err(Failure::Cancelled),
        _ => {
            let n = r.len(1)?;
            let text = r.bytes.get(r.at..r.at + n).ok_or("the message ended early")?;
            Err(Failure::Error(String::from_utf8_lossy(text).into_owned()))
        }
    };
    Ok(Built { id, result })
}

/// The worker's side: build a job and answer. Exported to JavaScript for
/// `web/cad-worker.js`.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn cad_worker(job: &[u8]) -> Vec<u8> {
    match decode_job(job) {
        Ok((id, quality, solid)) => encode_result(id, &crate::cad::run_alone(&solid, quality)),
        Err(e) => encode_result(u64::MAX, &Err(Failure::Error(format!("internal error: a bad job ({e})")))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cad::build_part;

    #[test]
    fn trees_survive_the_trip() {
        let profile = Sketch::new(SketchNode::Offset(1.0, Sketch::new(SketchNode::Rect(DVec2::new(8.0, 6.0)))));
        let hole = Solid::new(SolidNode::Color([1.0, 0.0, 0.0, 1.0], Solid::new(SolidNode::Cylinder { bottom: 1.0, top: 1.0, height: 9.0 })));
        let moved = |x: f64| Solid::new(SolidNode::Transform(DMat4::from_translation(DVec3::new(x, 0.0, 0.0)), hole.clone()));
        let part = Solid::new(SolidNode::Boolean(
            Op::Difference,
            vec![Solid::new(SolidNode::Extrude { sketch: profile, height: 3.0, twist: 0.0 }), moved(-2.0), moved(2.0), hole.clone()],
        ));
        let bytes = encode_job(7, Quality::Final, &part);
        let (id, quality, back) = decode_job(&bytes).unwrap();
        assert_eq!((id, quality), (7, Quality::Final));
        assert_eq!(back.hash, part.hash);
        // `hole` is in the tree three times but sent once: the same tree with
        // three different holes takes two holes' worth more.
        let unique = |r: f64| Solid::new(SolidNode::Color([1.0, 0.0, 0.0, 1.0], Solid::new(SolidNode::Cylinder { bottom: r, top: r, height: 9.0 })));
        let at = |x: f64, s: Arc<Solid>| Solid::new(SolidNode::Transform(DMat4::from_translation(DVec3::new(x, 0.0, 0.0)), s));
        let profile2 = Sketch::new(SketchNode::Offset(1.0, Sketch::new(SketchNode::Rect(DVec2::new(8.0, 6.0)))));
        let distinct = Solid::new(SolidNode::Boolean(
            Op::Difference,
            vec![Solid::new(SolidNode::Extrude { sketch: profile2, height: 3.0, twist: 0.0 }), at(-2.0, unique(1.1)), at(2.0, unique(1.2)), unique(1.3)],
        ));
        let hole_size = encode_job(0, Quality::Final, &hole).len() - 9;
        let reference = 5;
        assert_eq!(bytes.len() + 2 * (hole_size - reference), encode_job(0, Quality::Final, &distinct).len());

        let built = build_part(&back, None, Quality::Final);
        let answer = decode_result(&encode_result(id, &built)).unwrap();
        let (a, b) = (built.unwrap(), answer.result.ok().unwrap());
        assert_eq!(answer.id, 7);
        assert_eq!(a.triangles.indices, b.triangles.indices);
        assert_eq!(a.triangles.positions, b.triangles.positions);
        assert_eq!(a.triangles.colors, b.triangles.colors);
        assert_eq!((a.volume, a.bounds, a.quality), (b.volume, b.bounds, b.quality));

        let failed = decode_result(&encode_result(3, &Err(Failure::Error("nothing left".into())))).unwrap();
        assert!(matches!(failed.result, Err(Failure::Error(e)) if e == "nothing left"));
    }

    #[test]
    fn bad_messages_are_errors() {
        assert!(decode_job(&[1, 2, 3]).is_err());
        let mut bytes = encode_job(1, Quality::Preview, &Solid::new(SolidNode::Sphere(2.0)));
        bytes[9] = 99;
        assert!(decode_job(&bytes).is_err());
        // A huge count doesn't allocate.
        let mut bad = encode_result(1, &Err(Failure::Error("x".into())));
        bad[9..13].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_result(&bad).is_err());
    }
}
