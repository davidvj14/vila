//! What the language hands to the renderer: plain data describing what to
//! draw. The renderer decides how (buffers, pipelines, bind groups).

use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Topology {
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
}

/// One vertex attribute, derived from a field of the vertex record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexFormat {
    F32,
    I32,
    U32,
    Vec2,
    Vec3,
    Vec4,
}

impl VertexFormat {
    pub fn size(self) -> u32 {
        match self {
            VertexFormat::F32 | VertexFormat::I32 | VertexFormat::U32 => 4,
            VertexFormat::Vec2 => 8,
            VertexFormat::Vec3 => 12,
            VertexFormat::Vec4 => 16,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            VertexFormat::F32 => "F32",
            VertexFormat::I32 => "I32",
            VertexFormat::U32 => "U32",
            VertexFormat::Vec2 => "Vec2",
            VertexFormat::Vec3 => "Vec3",
            VertexFormat::Vec4 => "Vec4",
        }
    }
}

/// Vertex and index data, packed and ready to upload.
#[derive(Debug)]
pub struct MeshData {
    /// Hash of the contents: identical meshes share one GPU upload, and
    /// re-running unchanged code never re-uploads.
    pub key: u64,
    pub topology: Topology,
    pub layout: Vec<VertexFormat>,
    pub vertex_bytes: Vec<u8>,
    pub indices: Vec<u32>,
}

impl MeshData {
    pub fn stride(&self) -> u32 {
        self.layout.iter().map(|f| f.size()).sum()
    }

    #[cfg(test)]
    pub fn vertex_count(&self) -> usize {
        self.vertex_bytes.len() / self.stride() as usize
    }
}

/// One field of a shader's uniform record, ready to be packed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UniformValue {
    F32(f32),
    I32(i32),
    U32(u32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Mat4([f32; 16]),
}

impl UniformValue {
    pub fn type_name(self) -> &'static str {
        match self {
            UniformValue::F32(_) => "F32",
            UniformValue::I32(_) => "I32",
            UniformValue::U32(_) => "U32",
            UniformValue::Vec2(_) => "Vec2",
            UniformValue::Vec3(_) => "Vec3",
            UniformValue::Vec4(_) => "Vec4",
            UniformValue::Mat4(_) => "Mat4",
        }
    }

    pub fn bytes(&self) -> &[u8] {
        match self {
            UniformValue::F32(x) => bytemuck::bytes_of(x),
            UniformValue::I32(x) => bytemuck::bytes_of(x),
            UniformValue::U32(x) => bytemuck::bytes_of(x),
            UniformValue::Vec2(v) => bytemuck::cast_slice(v),
            UniformValue::Vec3(v) => bytemuck::cast_slice(v),
            UniformValue::Vec4(v) => bytemuck::cast_slice(v),
            UniformValue::Mat4(m) => bytemuck::cast_slice(m),
        }
    }
}

/// The record passed to `uniforms`, field by field. The renderer lays it out
/// at the offsets the shader's WGSL struct asks for.
#[derive(Debug, Default)]
pub struct UniformData {
    pub fields: Vec<(Rc<str>, UniformValue)>,
}

#[derive(Clone, Debug)]
pub enum Material {
    VertexColor,
    /// Lit, flat colours: a light over the viewer's right shoulder, in the
    /// space `model` maps to (world space for a model matrix; the part viewer
    /// passes the camera's view, so the light follows the camera).
    Shaded,
    /// Path of the image file.
    Textured(ImageRef),
    /// A WGSL file, its parameters and the images it samples.
    Custom { shader: Rc<str>, uniforms: Rc<UniformData>, images: Vec<ImageRef> },
}

impl Material {
    /// The vertex layout a built-in shader expects. Custom shaders are checked
    /// by the renderer, against what their WGSL declares.
    pub fn expected_layout(&self) -> Option<&'static [VertexFormat]> {
        match self {
            Material::VertexColor => Some(&[VertexFormat::Vec3, VertexFormat::Vec4]),
            Material::Shaded => Some(&[VertexFormat::Vec3, VertexFormat::Vec3, VertexFormat::Vec4]),
            Material::Textured(_) => Some(&[VertexFormat::Vec3, VertexFormat::Vec2]),
            Material::Custom { .. } => None,
        }
    }

    pub fn describe(&self) -> &'static str {
        match self {
            Material::VertexColor => "the VertexColor material expects vertices like { position :: Vec3, color :: Vec4 }",
            Material::Shaded => "the Shaded material expects vertices like { position :: Vec3, normal :: Vec3, color :: Vec4 }",
            Material::Textured(_) => "the Textured material expects vertices like { position :: Vec3, uv :: Vec2 }",
            Material::Custom { .. } => "",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cull {
    None,
    Back,
    Front,
}

/// What a material samples: an image file, or a picture the program
/// renders itself with `renderTexture`.
#[derive(Clone, Debug)]
pub enum ImageRef {
    File(Rc<str>),
    Rendered(Rc<RenderedImage>),
}

/// Draw calls rendered into a texture of their own, before the passes that
/// sample it.
#[derive(Debug)]
pub struct RenderedImage {
    pub size: [u32; 2],
    pub clear: glam::Vec4,
    pub draws: Vec<Rc<DrawCall>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Blend {
    /// Replaces what's there (and writes depth).
    Opaque,
    /// Mixes by the colour's alpha.
    Alpha,
    /// Adds to what's there (for glows and particles).
    Additive,
}

/// Per-instance data: one record per copy of the mesh, read by the shader at
/// the locations after the vertex fields. A `Mat4` field takes four
/// locations (one `vec4<f32>` column each).
#[derive(Debug)]
pub struct InstanceData {
    pub key: u64,
    pub layout: Vec<VertexFormat>,
    pub bytes: Vec<u8>,
    pub count: u32,
}

#[derive(Clone, Debug)]
pub struct DrawCall {
    pub material: Material,
    /// Model-view-projection matrix.
    pub mvp: glam::Mat4,
    /// Model matrix on its own (shaders need it for normals and lighting).
    pub model: glam::Mat4,
    pub mesh: Rc<MeshData>,
    pub cull: Cull,
    pub blend: Blend,
    pub instances: Option<Rc<InstanceData>>,
}
