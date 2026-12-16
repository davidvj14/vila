//! Turns the language's draw calls into wgpu commands.
//!
//! The scene is rendered offscreen (own colour + depth targets, 4× MSAA where
//! supported) and shown in egui as an image. Everything is created on demand
//! and cached:
//! * meshes by content hash (unchanged code never re-uploads),
//! * images and shaders by path, reloaded when the file changes on disk,
//! * pipelines by (material, vertex layout, topology, culling).
//!
//! Custom materials are WGSL files. naga parses them, and their declarations
//! are checked against what the program passes: vertex inputs against the
//! mesh's vertex record, the uniform struct against the `uniforms` record,
//! the textures against the image list. Mismatches are reported by name
//! instead of surfacing as wgpu validation panics.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::platform::{self, Instant, SystemTime};

use eframe::wgpu::{self, util::DeviceExt};

use crate::scene::{Blend, Cull, DrawCall, ImageRef, Material, RenderedImage, Topology, UniformData, VertexFormat};

/// We render through an sRGB view (so shaders work in linear colour) but give
/// egui a plain `Rgba8Unorm` view of the same texture, which is what it expects.
const RENDER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DISPLAY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Per-draw uniforms at @group(0) @binding(0): `mvp` then `model`.
const DRAW_UNIFORM_SIZE: u64 = 128;
/// Meshes unused for this many frames are freed.
const MESH_LIFETIME: u64 = 300;
/// Instance data usually changes every frame, so its buffers go sooner.
const INSTANCE_LIFETIME: u64 = 3;
/// How often files are checked for changes.
const RELOAD_CHECK: Duration = Duration::from_millis(400);

const DRAW_STRUCT: &str = "struct Draw { mvp: mat4x4<f32>, model: mat4x4<f32> };
@group(0) @binding(0) var<uniform> draw: Draw;";

const COLOR_SHADER: &str = r"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>, @location(1) color: vec4<f32>) -> VsOut {
    var out: VsOut;
    out.pos = draw.mvp * vec4<f32>(position, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
";

/// Flat lighting for solids: a key light from over the right shoulder, a
/// little fill from below, and back faces lit like front ones (cut solids
/// can show their inside).
const SHADED_SHADER: &str = r"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) color: vec4<f32>) -> VsOut {
    var out: VsOut;
    out.pos = draw.mvp * vec4<f32>(position, 1.0);
    out.normal = (draw.model * vec4<f32>(normal, 0.0)).xyz;
    out.color = color;
    return out;
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
    }
    let key = max(dot(n, normalize(vec3<f32>(0.35, 0.5, 1.0))), 0.0);
    let fill = max(dot(n, normalize(vec3<f32>(-0.4, -0.6, 0.3))), 0.0);
    let light = 0.18 + 0.72 * key + 0.15 * fill;
    return vec4<f32>(in.color.rgb * light, in.color.a);
}
";

const TEXTURED_SHADER: &str = r"
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>, @location(1) uv: vec2<f32>) -> VsOut {
    var out: VsOut;
    out.pos = draw.mvp * vec4<f32>(position, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, in.uv);
}
";

/// Copies the scene into a plain `Rgba8Unorm` texture for egui, encoding the
/// colours by hand, where a texture can't be viewed in another format
/// (WebGL).
const ENCODE_SHADER: &str = r"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn encode(c: f32) -> f32 {
    return select(1.055 * pow(c, 1.0 / 2.4) - 0.055, 12.92 * c, c <= 0.0031308);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(tex, vec2<i32>(pos.xy), 0);
    return vec4<f32>(encode(c.r), encode(c.g), encode(c.b), c.a);
}
";

pub struct Target {
    size: [u32; 2],
    texture: wgpu::Texture,
    render_view: wgpu::TextureView,
    /// What egui shows (the main target only).
    display: Option<Display>,
    /// Multisampled colour target, resolved into `texture`.
    msaa_view: Option<wgpu::TextureView>,
    depth_view: wgpu::TextureView,
}

struct Display {
    view: wgpu::TextureView,
    /// Where views can't change format: the separate texture `view` belongs
    /// to, filled from `render_view` by a pass with this bind group.
    encode: Option<wgpu::BindGroup>,
    #[cfg_attr(not(test), allow(dead_code))]
    plain: Option<wgpu::Texture>,
}

struct GpuMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    last_used: u64,
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum PipelineKind {
    VertexColor,
    Shaded,
    Textured,
    /// A custom shader, by path and load generation (bumped on reload).
    Custom(PathBuf, u64),
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PipelineKey {
    kind: PipelineKind,
    layout: Vec<VertexFormat>,
    /// Per-instance attributes, at the locations after `layout`.
    instance_layout: Vec<VertexFormat>,
    topology: Topology,
    cull: Cull,
    blend: Blend,
}

struct Buffers {
    buffer: wgpu::Buffer,
    capacity: u64,
}

struct ImageEntry {
    modified: Option<SystemTime>,
    result: Result<LoadedImage, String>,
}

struct LoadedImage {
    view: wgpu::TextureView,
    /// For the built-in `Textured` material.
    bind_group: wgpu::BindGroup,
}

/// What a custom shader declares, as far as we need to know.
struct CustomShader {
    module: wgpu::ShaderModule,
    vs_entry: String,
    fs_entry: String,
    /// Vertex inputs: `@location(n)` and the format it expects.
    inputs: Vec<(u32, VertexFormat)>,
    params: Option<ParamsLayout>,
    textures: Vec<u32>,
    samplers: Vec<u32>,
    group1: Option<wgpu::BindGroupLayout>,
    pipeline_layout: wgpu::PipelineLayout,
}

/// The `var<uniform>` struct at @group(1).
struct ParamsLayout {
    binding: u32,
    struct_name: String,
    size: u32,
    members: Vec<(String, u32, &'static str)>,
}

struct ShaderEntry {
    modified: Option<SystemTime>,
    generation: u64,
    result: Result<Rc<CustomShader>, String>,
}

/// Which texture a material samples: a file, or one of this frame's
/// `renderTexture` targets (by slot).
#[derive(Clone, PartialEq, Eq, Hash)]
enum ImageKey {
    File(PathBuf),
    Rendered(usize),
}

/// How a prepared draw binds group 1.
enum Group1 {
    None,
    Image(ImageKey),
    Custom { shader: PathBuf, images: Vec<ImageKey>, params_offset: Option<u32> },
}

struct Prepared<'a> {
    draw: &'a DrawCall,
    key: PipelineKey,
    group1: Group1,
}

/// An offscreen target for `renderTexture`, kept across frames by slot.
struct RenderedTarget {
    target: Target,
    /// For sampling it with the built-in `Textured` material.
    bind_group: wgpu::BindGroup,
    /// What it holds: the image drawn into it, if that went without errors.
    /// The same image (the same value: a top-level definition) next frame
    /// isn't drawn again.
    drawn: Option<Rc<RenderedImage>>,
}

/// One render pass of the frame: into a `renderTexture` slot, or the screen.
struct Pass<'a> {
    slot: Option<usize>,
    clear: wgpu::Color,
    draws: &'a [Rc<DrawCall>],
}

pub struct RenderOutcome {
    pub errors: Vec<String>,
    /// The offscreen texture was (re)created: egui's handle must be updated.
    pub target_recreated: bool,
}

pub struct Renderer {
    sample_count: u32,
    /// Set where a texture can't be viewed in another format (WebGL): the
    /// pipeline that copies the scene into egui's format instead.
    encode: Option<(wgpu::BindGroupLayout, wgpu::RenderPipeline)>,
    color_shader: wgpu::ShaderModule,
    shaded_shader: wgpu::ShaderModule,
    textured_shader: wgpu::ShaderModule,
    draw_layout: wgpu::BindGroupLayout,
    texture_layout: wgpu::BindGroupLayout,
    color_pipeline_layout: wgpu::PipelineLayout,
    textured_pipeline_layout: wgpu::PipelineLayout,
    sampler: wgpu::Sampler,
    /// Dynamic-offset stride; uniform offsets must be multiples of it.
    align: u64,
    draw_uniforms: Option<(Buffers, wgpu::BindGroup)>,
    /// Custom shaders' parameters for this frame, one slot per draw.
    params: Option<Buffers>,
    /// Bind groups for custom materials. They reference the params buffer,
    /// so they're dropped whenever it is reallocated or a file reloads.
    custom_bind_groups: HashMap<(PathBuf, u64, Vec<ImageKey>), wgpu::BindGroup>,
    /// `renderTexture` targets, by slot (the order they're met in a frame).
    rendered: Vec<RenderedTarget>,
    meshes: HashMap<u64, GpuMesh>,
    /// Instance buffers by content, with the frame they were last used.
    instance_buffers: HashMap<u64, (wgpu::Buffer, u64)>,
    images: HashMap<PathBuf, ImageEntry>,
    shaders: HashMap<PathBuf, ShaderEntry>,
    pipelines: HashMap<PipelineKey, Result<wgpu::RenderPipeline, String>>,
    target: Option<Target>,
    base_dir: Option<PathBuf>,
    last_reload_check: Instant,
    frame: u64,
    /// How many rendered textures the last frame drew (the rest were kept).
    redrawn: usize,
    /// GPU errors that came outside an error scope, or after it (the web):
    /// reported with the next frame instead of stopping the app.
    gpu_errors: Arc<Mutex<Vec<String>>>,
}

impl Renderer {
    pub fn new(device: &wgpu::Device, adapter: &wgpu::Adapter) -> Self {
        let gpu_errors: Arc<Mutex<Vec<String>>> = Arc::default();
        let sink = gpu_errors.clone();
        device.on_uncaptured_error(Arc::new(move |e| {
            // In the browser, also to the console: if egui's own drawing
            // is what failed, the log panel can't show it.
            #[cfg(target_arch = "wasm32")]
            log::error!("GPU error: {e}");
            let mut errors = sink.lock().unwrap();
            if errors.len() < 16 {
                errors.push(format!("GPU error: {e}"));
            }
        }));
        let msaa = |f| adapter.get_texture_format_features(f).flags.sample_count_supported(4);
        let sample_count = if msaa(RENDER_FORMAT) && msaa(DEPTH_FORMAT) { 4 } else { 1 };

        let shader = |label, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{DRAW_STRUCT}\n{src}").into()),
            })
        };
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("per-draw uniforms"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(DRAW_UNIFORM_SIZE),
                },
                count: None,
            }],
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture"),
            entries: &[texture_entry(0), sampler_entry(1)],
        });
        let color_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vertex colour"),
            bind_group_layouts: &[Some(&draw_layout)],
            immediate_size: 0,
        });
        let textured_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("textured"),
            bind_group_layouts: &[Some(&draw_layout), Some(&texture_layout)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("repeat linear"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let align = (device.limits().min_uniform_buffer_offset_alignment as u64).max(DRAW_UNIFORM_SIZE);
        let can_view_formats = adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::VIEW_FORMATS);
        let encode = (!can_view_formats).then(|| encode_pipeline(device));

        Renderer {
            sample_count,
            encode,
            color_shader: shader("vertex colour", COLOR_SHADER),
            shaded_shader: shader("shaded", SHADED_SHADER),
            textured_shader: shader("textured", TEXTURED_SHADER),
            draw_layout,
            texture_layout,
            color_pipeline_layout,
            textured_pipeline_layout,
            sampler,
            align,
            draw_uniforms: None,
            params: None,
            custom_bind_groups: HashMap::new(),
            rendered: Vec::new(),
            meshes: HashMap::new(),
            instance_buffers: HashMap::new(),
            images: HashMap::new(),
            shaders: HashMap::new(),
            pipelines: HashMap::new(),
            target: None,
            base_dir: None,
            last_reload_check: Instant::now(),
            frame: 0,
            redrawn: 0,
            gpu_errors,
        }
    }

    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    /// How many rendered textures the last frame drew.
    #[cfg(test)]
    pub fn redrawn(&self) -> usize {
        self.redrawn
    }

    /// Relative image and shader paths are looked up here first (the folder
    /// of the open program).
    pub fn set_base_dir(&mut self, dir: Option<PathBuf>) {
        if self.base_dir != dir {
            self.base_dir = dir;
            self.images.clear();
            self.shaders.clear();
            self.custom_bind_groups.clear();
            self.pipelines.retain(|k, _| !matches!(k.kind, PipelineKind::Custom(..)));
        }
    }

    /// The view egui should display.
    pub fn display_view(&self) -> Option<&wgpu::TextureView> {
        self.target.as_ref().and_then(|t| t.display.as_ref()).map(|d| &d.view)
    }

    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: [u32; 2],
        draws: &[Rc<DrawCall>],
    ) -> RenderOutcome {
        self.frame += 1;
        let reloaded = self.reload_changed_files();
        let size = [size[0].max(1), size[1].max(1)];
        let target_recreated = self.ensure_target(device, size);
        let mut errors = Vec::new();
        let mut report = |e: String| {
            if !errors.contains(&e) {
                errors.push(e);
            }
        };
        for e in std::mem::take(&mut *self.gpu_errors.lock().unwrap()) {
            report(e);
        }

        // 0. Images the program renders itself come first, each before the
        //    passes that sample it.
        let mut rendered: Vec<Rc<RenderedImage>> = Vec::new();
        collect_rendered(draws, &mut rendered);
        let slots: HashMap<*const RenderedImage, usize> =
            rendered.iter().enumerate().map(|(i, r)| (Rc::as_ptr(r), i)).collect();
        let mut recreated = false;
        for (i, r) in rendered.iter().enumerate() {
            recreated |= self.ensure_rendered_target(device, i, r.size);
        }
        self.rendered.truncate(rendered.len());
        // A texture still holding the same image is kept as it is, unless a
        // file it may use was reloaded or a target moved (which can change
        // what another texture samples).
        if reloaded || recreated {
            self.rendered.iter_mut().for_each(|r| r.drawn = None);
        }
        let unchanged: Vec<bool> = rendered
            .iter()
            .zip(&self.rendered)
            .map(|(r, t)| t.drawn.as_ref().is_some_and(|d| Rc::ptr_eq(d, r)))
            .collect();
        let color = |c: glam::Vec4| wgpu::Color { r: c.x as f64, g: c.y as f64, b: c.z as f64, a: c.w as f64 };
        let mut passes: Vec<Pass> = rendered
            .iter()
            .enumerate()
            .map(|(i, r)| Pass { slot: Some(i), clear: color(r.clear), draws: if unchanged[i] { &[] } else { &r.draws } })
            .collect();
        passes.push(Pass { slot: None, clear: wgpu::Color { r: 0.012, g: 0.013, b: 0.018, a: 1.0 }, draws });

        // 1. Make sure every resource exists. A draw whose resources fail is
        //    skipped and reported; the rest of the scene still renders.
        let mut params_bytes: Vec<u8> = Vec::new();
        let mut per_pass: Vec<Vec<Prepared>> = Vec::new();
        let mut pass_failed = vec![false; passes.len()];
        for (n, pass) in passes.iter().enumerate() {
            let mut ready: Vec<Prepared> = Vec::new();
            for d in pass.draws {
                match self.prepare(device, queue, d, &mut params_bytes, &slots) {
                    Ok(p) => ready.push(p),
                    Err(e) => {
                        pass_failed[n] = true;
                        report(e)
                    }
                }
            }
            ready.retain(|p| match self.pipeline(device, &p.key, p.draw.mesh.stride()) {
                Ok(_) => true,
                Err(e) => {
                    report(e.clone());
                    false
                }
            });
            // Opaque draws first, so blended ones mix with a finished scene
            // behind them (each group keeps its order from the program).
            ready.sort_by_key(|p| p.key.blend != Blend::Opaque);
            per_pass.push(ready);
        }

        // 2. Upload this frame's uniforms, one slot per draw across all
        //    passes (they're all written before any pass runs).
        let all: Vec<&Prepared> = per_pass.iter().flatten().collect();
        self.write_draw_uniforms(device, queue, &all);
        self.write_params(device, queue, &params_bytes);
        for p in &all {
            if let Group1::Custom { shader, images, .. } = &p.group1 {
                if let Err(e) = self.ensure_custom_bind_group(device, shader, images) {
                    report(e);
                }
            }
        }

        // 3. Record the passes.
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("scene") });
        let mut first_slot = 0;
        for (pass, ready) in passes.iter().zip(&per_pass) {
            let target = match pass.slot {
                Some(i) if unchanged[i] => continue,
                Some(i) => &self.rendered[i].target,
                None => self.target.as_ref().unwrap(),
            };
            self.record_pass(&mut encoder, target, pass.clear, ready, first_slot);
            first_slot += ready.len();
        }
        if let (Some((_, pipeline)), Some(Display { view, encode: Some(bind_group), .. })) =
            (&self.encode, self.target.as_ref().and_then(|t| t.display.as_ref()))
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("encode for egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
        for (i, r) in rendered.iter().enumerate() {
            let ok = !pass_failed[i] && per_pass[i].len() == r.draws.len();
            self.rendered[i].drawn = if unchanged[i] || ok { Some(r.clone()) } else { None };
        }
        self.redrawn = rendered.len() - unchanged.iter().filter(|u| **u).count();

        let frame = self.frame;
        self.meshes.retain(|_, m| frame - m.last_used < MESH_LIFETIME);
        self.instance_buffers.retain(|_, (_, used)| frame - *used < INSTANCE_LIFETIME);
        RenderOutcome { errors, target_recreated }
    }

    fn record_pass(&self, encoder: &mut wgpu::CommandEncoder, target: &Target, clear: wgpu::Color, ready: &[Prepared], first_slot: usize) {
        let (view, resolve_target, store) = match &target.msaa_view {
            Some(msaa) => (msaa, Some(&target.render_view), wgpu::StoreOp::Discard),
            None => (&target.render_view, None, wgpu::StoreOp::Store),
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &target.depth_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let (_, draw_bind_group) = self.draw_uniforms.as_ref().unwrap();
        for (i, p) in ready.iter().enumerate() {
            let group1 = match &p.group1 {
                Group1::None => Some((None, None)),
                Group1::Image(key) => self.image_bind_group(key).map(|bg| (Some(bg), None)),
                Group1::Custom { shader, images, params_offset } => match self.shaders.get(shader) {
                    Some(ShaderEntry { result: Ok(s), .. }) if s.group1.is_none() => Some((None, None)),
                    Some(entry) => self
                        .custom_bind_groups
                        .get(&(shader.clone(), entry.generation, images.clone()))
                        .map(|bg| (Some(bg), *params_offset)),
                    None => None,
                },
            };
            let Some((bind_group, offset)) = group1 else { continue };
            let (Some(mesh), Some(Ok(pipeline))) = (self.meshes.get(&p.draw.mesh.key), self.pipelines.get(&p.key)) else {
                continue;
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, draw_bind_group, &[((first_slot + i) as u64 * self.align) as u32]);
            if let Some(bg) = bind_group {
                let offsets: &[u32] = match &offset {
                    Some(o) => std::slice::from_ref(o),
                    None => &[],
                };
                pass.set_bind_group(1, bg, offsets);
            }
            let instances = match &p.draw.instances {
                None => 1,
                Some(inst) if inst.count == 0 => continue,
                Some(inst) => {
                    let Some((buffer, _)) = self.instance_buffers.get(&inst.key) else { continue };
                    pass.set_vertex_buffer(1, buffer.slice(..));
                    inst.count
                }
            };
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..instances);
        }
    }

    fn image_bind_group(&self, key: &ImageKey) -> Option<&wgpu::BindGroup> {
        match key {
            ImageKey::File(path) => match self.images.get(path).map(|e| &e.result) {
                Some(Ok(img)) => Some(&img.bind_group),
                _ => None,
            },
            ImageKey::Rendered(i) => self.rendered.get(*i).map(|r| &r.bind_group),
        }
    }

    fn image_view(&self, key: &ImageKey) -> Option<&wgpu::TextureView> {
        match key {
            ImageKey::File(path) => match self.images.get(path).map(|e| &e.result) {
                Some(Ok(img)) => Some(&img.view),
                _ => None,
            },
            ImageKey::Rendered(i) => self.rendered.get(*i).map(|r| &r.target.render_view),
        }
    }

    /// Returns whether the target was (re)created.
    fn ensure_rendered_target(&mut self, device: &wgpu::Device, slot: usize, size: [u32; 2]) -> bool {
        if self.rendered.get(slot).is_some_and(|r| r.target.size == size) {
            return false;
        }
        let target = make_target(device, size, self.sample_count, "rendered texture", None);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rendered texture"),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&target.render_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        let entry = RenderedTarget { target, bind_group, drawn: None };
        if slot < self.rendered.len() {
            self.rendered[slot] = entry;
        } else {
            self.rendered.push(entry);
        }
        // Custom bind groups may hold the old view.
        self.custom_bind_groups.clear();
        true
    }

    fn prepare<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        d: &'a DrawCall,
        params_bytes: &mut Vec<u8>,
        slots: &HashMap<*const RenderedImage, usize>,
    ) -> Result<Prepared<'a>, String> {
        let (kind, group1) = match &d.material {
            Material::VertexColor => (PipelineKind::VertexColor, Group1::None),
            Material::Shaded => (PipelineKind::Shaded, Group1::None),
            Material::Textured(img) => {
                let key = self.image(device, queue, img, slots)?;
                (PipelineKind::Textured, Group1::Image(key))
            }
            Material::Custom { shader, uniforms, images } => {
                let (path, generation, s) = self.shader(device, shader)?;
                let instance_layout = d.instances.as_ref().map_or(&[][..], |i| &i.layout[..]);
                check_vertex_inputs(shader, &s, &d.mesh.layout, instance_layout)?;
                if images.len() != s.textures.len() {
                    return Err(format!(
                        "{shader} declares {} texture(s), but the material gives {} image(s)",
                        s.textures.len(),
                        images.len()
                    ));
                }
                let mut image_keys = Vec::new();
                for img in images {
                    image_keys.push(self.image(device, queue, img, slots)?);
                }
                let params_offset = match &s.params {
                    Some(layout) => {
                        let bytes = pack_params(shader, layout, uniforms)?;
                        let at = params_bytes.len().next_multiple_of(self.align as usize);
                        params_bytes.resize(at, 0);
                        params_bytes.extend_from_slice(&bytes);
                        Some(at as u32)
                    }
                    None if !uniforms.fields.is_empty() => {
                        return Err(format!(
                            "{shader} has no `var<uniform>` at @group(1), but the material passes uniforms; use `noUniforms`"
                        ));
                    }
                    None => None,
                };
                (PipelineKind::Custom(path.clone(), generation), Group1::Custom { shader: path, images: image_keys, params_offset })
            }
        };
        self.ensure_mesh(device, d);
        if let Some(inst) = d.instances.as_ref().filter(|i| i.count > 0) {
            let frame = self.frame;
            self.instance_buffers
                .entry(inst.key)
                .or_insert_with(|| {
                    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("instances"),
                        contents: &inst.bytes,
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                    (buffer, frame)
                })
                .1 = frame;
        }
        let key = PipelineKey {
            kind,
            layout: d.mesh.layout.clone(),
            instance_layout: d.instances.as_ref().map(|i| i.layout.clone()).unwrap_or_default(),
            topology: d.mesh.topology,
            cull: d.cull,
            blend: d.blend,
        };
        Ok(Prepared { draw: d, key, group1 })
    }

    fn ensure_target(&mut self, device: &wgpu::Device, size: [u32; 2]) -> bool {
        if self.target.as_ref().is_some_and(|t| t.size == size) {
            return false;
        }
        let encode = Some(self.encode.as_ref().map(|(layout, _)| (layout, &self.sampler)));
        self.target = Some(make_target(device, size, self.sample_count, "scene", encode));
        true
    }

    fn ensure_mesh(&mut self, device: &wgpu::Device, d: &DrawCall) {
        let frame = self.frame;
        let mesh = &d.mesh;
        self.meshes
            .entry(mesh.key)
            .or_insert_with(|| GpuMesh {
                vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("vertices"),
                    contents: &mesh.vertex_bytes,
                    usage: wgpu::BufferUsages::VERTEX,
                }),
                indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("indices"),
                    contents: bytemuck::cast_slice(&mesh.indices),
                    usage: wgpu::BufferUsages::INDEX,
                }),
                index_count: mesh.indices.len() as u32,
                last_used: frame,
            })
            .last_used = frame;
    }

    fn pipeline(&mut self, device: &wgpu::Device, key: &PipelineKey, stride: u32) -> Result<(), String> {
        if !self.pipelines.contains_key(key) {
            let p = self.create_pipeline(device, key, stride);
            self.pipelines.insert(key.clone(), p);
        }
        self.pipelines[key].as_ref().map(|_| ()).map_err(Clone::clone)
    }

    fn create_pipeline(&self, device: &wgpu::Device, key: &PipelineKey, stride: u32) -> Result<wgpu::RenderPipeline, String> {
        // The vertex layout comes straight from the vertex record's fields:
        // field i is @location(i).
        let attributes_from = |layout: &[VertexFormat], first_location: usize| -> Vec<wgpu::VertexAttribute> {
            let mut offset = 0;
            layout
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let a = wgpu::VertexAttribute {
                        format: vertex_format(*f),
                        offset,
                        shader_location: (first_location + i) as u32,
                    };
                    offset += f.size() as u64;
                    a
                })
                .collect()
        };
        let attributes = attributes_from(&key.layout, 0);
        // Instance fields come after the vertex fields.
        let instance_attributes = attributes_from(&key.instance_layout, key.layout.len());
        let instance_stride: u64 = key.instance_layout.iter().map(|f| f.size() as u64).sum();
        let mut buffers = vec![Some(wgpu::VertexBufferLayout {
            array_stride: stride as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attributes,
        })];
        if !instance_attributes.is_empty() {
            buffers.push(Some(wgpu::VertexBufferLayout {
                array_stride: instance_stride,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &instance_attributes,
            }));
        }
        let blend = match key.blend {
            Blend::Opaque => None,
            Blend::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
            Blend::Additive => {
                let add = |src_factor| wgpu::BlendComponent {
                    src_factor,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                };
                Some(wgpu::BlendState { color: add(wgpu::BlendFactor::SrcAlpha), alpha: add(wgpu::BlendFactor::One) })
            }
        };
        let custom;
        let (module, layout, vs, fs) = match &key.kind {
            PipelineKind::VertexColor => (&self.color_shader, &self.color_pipeline_layout, "vs_main", "fs_main"),
            PipelineKind::Shaded => (&self.shaded_shader, &self.color_pipeline_layout, "vs_main", "fs_main"),
            PipelineKind::Textured => (&self.textured_shader, &self.textured_pipeline_layout, "vs_main", "fs_main"),
            PipelineKind::Custom(path, _) => {
                custom = match self.shaders.get(path).map(|s| &s.result) {
                    Some(Ok(s)) => s.clone(),
                    _ => return Err(format!("{} isn't loaded", path.display())),
                };
                (&custom.module, &custom.pipeline_layout, custom.vs_entry.as_str(), custom.fs_entry.as_str())
            }
        };
        let topology = match key.topology {
            Topology::PointList => wgpu::PrimitiveTopology::PointList,
            Topology::LineList => wgpu::PrimitiveTopology::LineList,
            Topology::LineStrip => wgpu::PrimitiveTopology::LineStrip,
            Topology::TriangleList => wgpu::PrimitiveTopology::TriangleList,
            Topology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
        };
        let strip = matches!(key.topology, Topology::LineStrip | Topology::TriangleStrip);
        let cull_mode = match key.cull {
            Cull::None => None,
            Cull::Back => Some(wgpu::Face::Back),
            Cull::Front => Some(wgpu::Face::Front),
        };
        // Our own checks should catch every mistake first; the error scope is
        // a backstop so that a slip shows up in the console instead of
        // panicking the app.
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scene pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some(vs),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology,
                strip_index_format: strip.then_some(wgpu::IndexFormat::Uint32),
                front_face: wgpu::FrontFace::Ccw,
                cull_mode,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                // Blended draws test depth but don't write it, so what's
                // behind them still shows through.
                depth_write_enabled: Some(key.blend == Blend::Opaque),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                // Shaded surfaces sit a hair behind their own outlines, so
                // edges drawn over them as lines don't flicker.
                bias: match (&key.kind, key.topology) {
                    (PipelineKind::Shaded, Topology::TriangleList | Topology::TriangleStrip) => {
                        wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 }
                    }
                    _ => Default::default(),
                },
            }),
            multisample: wgpu::MultisampleState { count: self.sample_count, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(fs),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: RENDER_FORMAT,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        match scope_error(scope.pop(), &self.gpu_errors, |e| format!("couldn't create the pipeline: {e}")) {
            None => Ok(pipeline),
            Some(e) => Err(e),
        }
    }

    /// Writing every draw's matrix to the *same* uniform slot wouldn't work:
    /// all writes land before the pass runs, so every draw would see the last
    /// one. Each draw gets its own slot instead, picked with a dynamic offset.
    fn write_draw_uniforms(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, ready: &[&Prepared]) {
        let needed = (ready.len().max(1) as u64) * self.align;
        if self.draw_uniforms.as_ref().is_none_or(|(b, _)| b.capacity < needed) {
            let capacity = needed.next_power_of_two();
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("per-draw uniforms"),
                size: capacity,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("per-draw uniforms"),
                layout: &self.draw_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(DRAW_UNIFORM_SIZE),
                    }),
                }],
            });
            self.draw_uniforms = Some((Buffers { buffer, capacity }, bind_group));
        }
        if ready.is_empty() {
            return;
        }
        let mut bytes = vec![0u8; ready.len() * self.align as usize];
        for (i, p) in ready.iter().enumerate() {
            let at = i * self.align as usize;
            bytes[at..at + 64].copy_from_slice(bytemuck::cast_slice(&p.draw.mvp.to_cols_array()));
            bytes[at + 64..at + 128].copy_from_slice(bytemuck::cast_slice(&p.draw.model.to_cols_array()));
        }
        queue.write_buffer(&self.draw_uniforms.as_ref().unwrap().0.buffer, 0, &bytes);
    }

    fn write_params(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) {
        // Some room past the last slot, since a binding reads a whole struct.
        let needed = (bytes.len() as u64 + self.align).max(256);
        if self.params.as_ref().is_none_or(|b| b.capacity < needed) {
            let capacity = needed.next_power_of_two();
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("shader parameters"),
                size: capacity,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.params = Some(Buffers { buffer, capacity });
            self.custom_bind_groups.clear();
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.params.as_ref().unwrap().buffer, 0, bytes);
        }
    }

    fn ensure_custom_bind_group(&mut self, device: &wgpu::Device, shader: &Path, images: &[ImageKey]) -> Result<(), String> {
        let Some(entry) = self.shaders.get(shader) else { return Ok(()) };
        let key = (shader.to_path_buf(), entry.generation, images.to_vec());
        if self.custom_bind_groups.contains_key(&key) {
            return Ok(());
        }
        let Ok(s) = &entry.result else { return Ok(()) };
        let Some(layout) = &s.group1 else { return Ok(()) };
        let params = self.params.as_ref().unwrap();
        let mut entries = Vec::new();
        if let Some(p) = &s.params {
            entries.push(wgpu::BindGroupEntry {
                binding: p.binding,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &params.buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(p.size as u64),
                }),
            });
        }
        for (binding, key) in s.textures.iter().zip(images) {
            let Some(view) = self.image_view(key) else {
                return Err("an image of this material isn't loaded".into());
            };
            entries.push(wgpu::BindGroupEntry { binding: *binding, resource: wgpu::BindingResource::TextureView(view) });
        }
        for binding in &s.samplers {
            entries.push(wgpu::BindGroupEntry { binding: *binding, resource: wgpu::BindingResource::Sampler(&self.sampler) });
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("custom material"), layout, entries: &entries });
        self.custom_bind_groups.insert(key, bg);
        Ok(())
    }

    // ---- files -----------------------------------------------------------

    /// Paths are tried relative to the open program's folder, then the
    /// working directory, then the project folder (so the examples work from
    /// anywhere).
    fn resolve(&self, path: &str) -> PathBuf {
        let p = Path::new(path);
        if p.is_absolute() {
            return p.to_path_buf();
        }
        let candidates = self
            .base_dir
            .iter()
            .map(|d| d.join(p))
            .chain([p.to_path_buf()]);
        // On the desktop, the crate's folder too, so examples find `assets/`
        // wherever the app runs from.
        #[cfg(not(target_arch = "wasm32"))]
        let candidates = candidates.chain([Path::new(env!("CARGO_MANIFEST_DIR")).join(p)]);
        let candidates: Vec<PathBuf> = candidates.collect();
        candidates.iter().find(|c| platform::exists(c)).cloned().unwrap_or_else(|| candidates[0].clone())
    }

    /// Whether anything was reloaded (then rendered textures are redrawn).
    fn reload_changed_files(&mut self) -> bool {
        if self.last_reload_check.elapsed() < RELOAD_CHECK {
            return false;
        }
        self.last_reload_check = Instant::now();
        let before = (self.images.len(), self.shaders.len());
        self.images.retain(|path, e| modified(path) == e.modified);
        self.shaders.retain(|path, e| modified(path) == e.modified);
        if before != (self.images.len(), self.shaders.len()) {
            // Something changed: bind groups may point at old textures.
            self.custom_bind_groups.clear();
            return true;
        }
        false
    }

    /// Load an image (once), returning how to find it again.
    fn image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        img: &ImageRef,
        slots: &HashMap<*const RenderedImage, usize>,
    ) -> Result<ImageKey, String> {
        let path = match img {
            ImageRef::File(path) => path,
            ImageRef::Rendered(r) => {
                return slots.get(&Rc::as_ptr(r)).map(|i| ImageKey::Rendered(*i)).ok_or_else(|| "a rendered image went missing".into());
            }
        };
        let resolved = self.resolve(path);
        if !self.images.contains_key(&resolved) {
            let result = load_image(device, queue, &resolved, path).map(|view| {
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("texture"),
                    layout: &self.texture_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    ],
                });
                LoadedImage { view, bind_group }
            });
            self.images.insert(resolved.clone(), ImageEntry { modified: modified(&resolved), result });
        }
        match &self.images[&resolved].result {
            Ok(_) => Ok(ImageKey::File(resolved)),
            Err(e) => Err(e.clone()),
        }
    }

    /// Load and check a shader (once per version of the file).
    fn shader(&mut self, device: &wgpu::Device, path: &str) -> Result<(PathBuf, u64, Rc<CustomShader>), String> {
        let resolved = self.resolve(path);
        if !self.shaders.contains_key(&resolved) {
            let generation = self.frame;
            let result = platform::read_to_string(&resolved)
                .map_err(|e| format!("couldn't read shader \"{path}\": {e}"))
                .and_then(|src| load_shader(device, &self.draw_layout, &src, path, &self.gpu_errors))
                .map(Rc::new);
            // Pipelines of the old version are no longer needed.
            self.pipelines.retain(|k, _| !matches!(&k.kind, PipelineKind::Custom(p, _) if *p == resolved));
            self.shaders.insert(resolved.clone(), ShaderEntry { modified: modified(&resolved), generation, result });
        }
        let entry = &self.shaders[&resolved];
        match &entry.result {
            Ok(s) => Ok((resolved.clone(), entry.generation, s.clone())),
            Err(e) => Err(e.clone()),
        }
    }

    /// Copy the last rendered frame back to the CPU (for `--snapshot`).
    pub fn read_pixels(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> image::RgbaImage {
        let target = self.target.as_ref().expect("render before reading pixels");
        read_texture(device, queue, &target.texture, target.size)
    }
}

/// The bytes of an RGBA8 texture (it needs `COPY_SRC`).
fn read_texture(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture, size: [u32; 2]) -> image::RgbaImage {
    {
        let [w, h] = size;
        let row = w * 4;
        let padded = row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map readback buffer"));
        device.poll(wgpu::PollType::wait_indefinitely()).expect("wait for the GPU");
        let data = slice.get_mapped_range().expect("read the mapped buffer");
        let mut pixels = Vec::with_capacity((row * h) as usize);
        for y in 0..h as usize {
            let start = y * padded as usize;
            pixels.extend_from_slice(&data[start..start + row as usize]);
        }
        image::RgbaImage::from_raw(w, h, pixels).unwrap()
    }
}

/// Colour (sRGB) and depth, multisampled if `sample_count` > 1. With
/// `display`, also a plain `Rgba8Unorm` view for egui: of the same texture, or
/// (given the encode pass's layout) of a second one.
fn make_target(
    device: &wgpu::Device,
    size: [u32; 2],
    sample_count: u32,
    label: &str,
    display: Option<Option<(&wgpu::BindGroupLayout, &wgpu::Sampler)>>,
) -> Target {
    let extent = wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: RENDER_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: if matches!(display, Some(None)) { &[DISPLAY_FORMAT] } else { &[] },
    });
    let msaa_view = (sample_count > 1).then(|| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: 1,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format: RENDER_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default())
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent,
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let render_view = texture.create_view(&Default::default());
    let display = display.map(|encode| match encode {
        None => Display {
            view: texture.create_view(&wgpu::TextureViewDescriptor { format: Some(DISPLAY_FORMAT), ..Default::default() }),
            encode: None,
            plain: None,
        },
        Some((layout, sampler)) => {
            let plain = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DISPLAY_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("encode for egui"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&render_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                ],
            });
            Display { view: plain.create_view(&Default::default()), encode: Some(bind_group), plain: Some(plain) }
        }
    });
    let depth_view = depth.create_view(&Default::default());
    Target { size, texture, render_view, display, msaa_view, depth_view }
}

fn encode_pipeline(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("encode for egui"),
        entries: &[texture_entry(0), sampler_entry(1)],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("encode for egui"),
        source: wgpu::ShaderSource::Wgsl(ENCODE_SHADER.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("encode for egui"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("encode for egui"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(DISPLAY_FORMAT.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    (layout, pipeline)
}

/// Every `renderTexture` image the draws sample, each after the ones its own
/// draws sample (so it can be rendered once they're ready). Shared images
/// appear once.
fn collect_rendered(draws: &[Rc<DrawCall>], out: &mut Vec<Rc<RenderedImage>>) {
    for d in draws {
        let images: Vec<&ImageRef> = match &d.material {
            Material::Textured(img) => vec![img],
            Material::Custom { images, .. } => images.iter().collect(),
            Material::VertexColor | Material::Shaded => Vec::new(),
        };
        for img in images {
            if let ImageRef::Rendered(r) = img {
                if !out.iter().any(|o| Rc::ptr_eq(o, r)) {
                    collect_rendered(&r.draws, out);
                    out.push(r.clone());
                }
            }
        }
    }
}

use platform::modified;

/// The error an error scope caught. On the desktop, waiting for it is
/// immediate. In the browser WebGPU answers later: if it hasn't yet, the
/// error arrives through `errors` (shown with the next frame's) and the
/// resource is used meanwhile, which only adds errors of the same kind.
fn scope_error(
    pop: impl std::future::Future<Output = Option<wgpu::Error>> + 'static,
    errors: &Arc<Mutex<Vec<String>>>,
    describe: impl Fn(&wgpu::Error) -> String + 'static,
) -> Option<String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = errors;
        pollster::block_on(pop).map(|e| describe(&e))
    }
    #[cfg(target_arch = "wasm32")]
    {
        use std::task::{Context, Poll, Waker};
        let mut pop = Box::pin(pop);
        match pop.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(e) => e.map(|e| describe(&e)),
            Poll::Pending => {
                let errors = errors.clone();
                wasm_bindgen_futures::spawn_local(async move {
                    if let Some(e) = pop.await {
                        errors.lock().unwrap().push(describe(&e));
                    }
                });
                None
            }
        }
    }
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn vertex_format(f: VertexFormat) -> wgpu::VertexFormat {
    match f {
        VertexFormat::F32 => wgpu::VertexFormat::Float32,
        VertexFormat::I32 => wgpu::VertexFormat::Sint32,
        VertexFormat::U32 => wgpu::VertexFormat::Uint32,
        VertexFormat::Vec2 => wgpu::VertexFormat::Float32x2,
        VertexFormat::Vec3 => wgpu::VertexFormat::Float32x3,
        VertexFormat::Vec4 => wgpu::VertexFormat::Float32x4,
    }
}

fn load_image(device: &wgpu::Device, queue: &wgpu::Queue, resolved: &Path, path: &str) -> Result<wgpu::TextureView, String> {
    let bytes = platform::read(resolved).map_err(|e| format!("couldn't load image \"{path}\": {e}"))?;
    let img = image::load_from_memory(&bytes).map_err(|e| format!("couldn't load image \"{path}\": {e}"))?.to_rgba8();
    let (w, h) = img.dimensions();
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some(path),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &img,
    );
    Ok(texture.create_view(&Default::default()))
}

// ---- custom shaders ------------------------------------------------------

/// The type of a scalar, vector or 4×4 matrix in our language's terms.
fn naga_type_name(module: &naga::Module, ty: naga::Handle<naga::Type>) -> Option<&'static str> {
    use naga::{ScalarKind as K, TypeInner as T, VectorSize as S};
    match &module.types[ty].inner {
        T::Scalar(s) if s.width == 4 => match s.kind {
            K::Float => Some("F32"),
            K::Sint => Some("I32"),
            K::Uint => Some("U32"),
            _ => None,
        },
        T::Vector { size, scalar } if scalar.kind == K::Float && scalar.width == 4 => Some(match size {
            S::Bi => "Vec2",
            S::Tri => "Vec3",
            S::Quad => "Vec4",
        }),
        T::Matrix { columns: S::Quad, rows: S::Quad, scalar } if scalar.kind == K::Float && scalar.width == 4 => Some("Mat4"),
        _ => None,
    }
}

fn wgsl_name(t: &str) -> &'static str {
    match t {
        "F32" => "f32",
        "I32" => "i32",
        "U32" => "u32",
        "Vec2" => "vec2<f32>",
        "Vec3" => "vec3<f32>",
        "Vec4" => "vec4<f32>",
        "Mat4" => "mat4x4<f32>",
        _ => "?",
    }
}

fn load_shader(
    device: &wgpu::Device,
    draw_layout: &wgpu::BindGroupLayout,
    src: &str,
    path: &str,
    errors: &Arc<Mutex<Vec<String>>>,
) -> Result<CustomShader, String> {
    let module = naga::front::wgsl::parse_str(src).map_err(|e| e.emit_to_string_with_path(src, path))?;
    let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default());
    validator.validate(&module).map_err(|e| e.emit_to_string_with_path(src, path))?;

    let entry = |stage| module.entry_points.iter().find(|e| e.stage == stage);
    let vs = entry(naga::ShaderStage::Vertex).ok_or_else(|| format!("{path} has no @vertex function"))?;
    let fs = entry(naga::ShaderStage::Fragment).ok_or_else(|| format!("{path} has no @fragment function"))?;

    // Vertex inputs, from arguments or from the members of a struct argument.
    let mut inputs = Vec::new();
    let mut add_input = |binding: &Option<naga::Binding>, ty, name: &Option<String>| -> Result<(), String> {
        if let Some(naga::Binding::Location { location, .. }) = binding {
            let format = naga_type_name(&module, ty)
                .and_then(vertex_format_named)
                .ok_or_else(|| format!("{path}: vertex input `{}` has a type meshes can't provide", name.as_deref().unwrap_or("?")))?;
            inputs.push((*location, format));
        }
        Ok(())
    };
    for arg in &vs.function.arguments {
        match (&arg.binding, &module.types[arg.ty].inner) {
            (None, naga::TypeInner::Struct { members, .. }) => {
                for m in members {
                    add_input(&m.binding, m.ty, &m.name)?;
                }
            }
            (binding, _) => add_input(binding, arg.ty, &arg.name)?,
        }
    }

    // Resources.
    let mut params = None;
    let mut textures = Vec::new();
    let mut samplers = Vec::new();
    let mut entries = Vec::new();
    for (_, var) in module.global_variables.iter() {
        let Some(rb) = &var.binding else { continue };
        let name = var.name.as_deref().unwrap_or("?");
        let inner = &module.types[var.ty].inner;
        match rb.group {
            0 => {
                // The per-draw uniforms: must look like ours (mvp, then optionally model).
                let ok = rb.binding == 0
                    && var.space == naga::AddressSpace::Uniform
                    && matches!(inner, naga::TypeInner::Struct { members, span }
                        if *span as u64 <= DRAW_UNIFORM_SIZE
                        && members.iter().all(|m| naga_type_name(&module, m.ty) == Some("Mat4")));
                if !ok {
                    return Err(format!(
                        "{path}: @group(0) is reserved for `struct Draw {{ mvp: mat4x4<f32>, model: mat4x4<f32> }}` at @binding(0); `{name}` doesn't fit"
                    ));
                }
            }
            1 => match (var.space, inner) {
                (naga::AddressSpace::Uniform, naga::TypeInner::Struct { members, span }) => {
                    if params.is_some() {
                        return Err(format!("{path}: only one `var<uniform>` is supported at @group(1)"));
                    }
                    let mut fields = Vec::new();
                    for m in members {
                        let mname = m.name.clone().unwrap_or_default();
                        let t = naga_type_name(&module, m.ty).ok_or_else(|| {
                            format!("{path}: uniform field `{mname}` must be f32, i32, u32, vec2/3/4<f32> or mat4x4<f32>")
                        })?;
                        fields.push((mname, m.offset, t));
                    }
                    let struct_name = module.types[var.ty].name.clone().unwrap_or_else(|| name.to_string());
                    params = Some(ParamsLayout { binding: rb.binding, struct_name, size: *span, members: fields });
                    entries.push(wgpu::BindGroupLayoutEntry {
                        binding: rb.binding,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: wgpu::BufferSize::new(*span as u64),
                        },
                        count: None,
                    });
                }
                (
                    naga::AddressSpace::Handle,
                    naga::TypeInner::Image {
                        dim: naga::ImageDimension::D2,
                        arrayed: false,
                        class: naga::ImageClass::Sampled { kind: naga::ScalarKind::Float, multi: false },
                    },
                ) => {
                    textures.push(rb.binding);
                    entries.push(texture_entry(rb.binding));
                }
                (naga::AddressSpace::Handle, naga::TypeInner::Sampler { comparison: false }) => {
                    samplers.push(rb.binding);
                    entries.push(sampler_entry(rb.binding));
                }
                _ => {
                    return Err(format!(
                        "{path}: `{name}` at @group(1) must be a `var<uniform>` struct, a `texture_2d<f32>` or a `sampler`"
                    ));
                }
            },
            g => return Err(format!("{path}: `{name}` uses @group({g}); only groups 0 and 1 are available")),
        }
    }
    if !textures.is_empty() && samplers.is_empty() {
        return Err(format!("{path} declares textures but no `sampler` to read them with"));
    }
    textures.sort();

    let group1 = (!entries.is_empty()).then(|| {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(path), entries: &entries })
    });
    let layouts: Vec<Option<&wgpu::BindGroupLayout>> = match &group1 {
        Some(g1) => vec![Some(draw_layout), Some(g1)],
        None => vec![Some(draw_layout)],
    };
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(path),
        bind_group_layouts: &layouts,
        immediate_size: 0,
    });
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module_gpu = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(path),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let shown = path.to_string();
    if let Some(e) = scope_error(scope.pop(), errors, move |e| format!("{shown}: {e}")) {
        return Err(e);
    }
    Ok(CustomShader {
        module: module_gpu,
        vs_entry: vs.name.clone(),
        fs_entry: fs.name.clone(),
        inputs,
        params,
        textures,
        samplers,
        group1,
        pipeline_layout,
    })
}

fn vertex_format_named(t: &str) -> Option<VertexFormat> {
    Some(match t {
        "F32" => VertexFormat::F32,
        "I32" => VertexFormat::I32,
        "U32" => VertexFormat::U32,
        "Vec2" => VertexFormat::Vec2,
        "Vec3" => VertexFormat::Vec3,
        "Vec4" => VertexFormat::Vec4,
        _ => return None,
    })
}

/// Field `i` of the vertex record is `@location(i)`, then the instance
/// record's fields follow (a `Mat4` taking four locations). Every input the
/// shader reads must exist and have the right type. Extra fields are fine.
fn check_vertex_inputs(path: &str, s: &CustomShader, layout: &[VertexFormat], instances: &[VertexFormat]) -> Result<(), String> {
    for (location, format) in &s.inputs {
        let at = *location as usize;
        let (found, what) = match layout.get(at) {
            Some(f) => (Some(*f), format!("field {} of the vertex record", at + 1)),
            None => match instances.get(at - layout.len()) {
                Some(f) => (Some(*f), format!("location {} of the instance record", at - layout.len())),
                None => (None, String::new()),
            },
        };
        match found {
            Some(f) if f == *format => {}
            Some(f) => {
                return Err(format!("{path} reads @location({location}) as {}, but {what} is {}", format.name(), f.name()));
            }
            None if instances.is_empty() => {
                return Err(format!(
                    "{path} reads @location({location}), but the vertex record only has {} field(s) (and the draw has no `instanced` data)",
                    layout.len()
                ));
            }
            None => {
                return Err(format!(
                    "{path} reads @location({location}), but the vertex and instance records only fill locations 0 to {}",
                    layout.len() + instances.len() - 1
                ));
            }
        }
    }
    Ok(())
}

/// Lay the record's fields out at the offsets the shader's struct uses.
fn pack_params(path: &str, layout: &ParamsLayout, data: &UniformData) -> Result<Vec<u8>, String> {
    let theirs: Vec<String> = layout.members.iter().map(|(n, _, t)| format!("{n}: {}", wgsl_name(t))).collect();
    let ours: Vec<String> = data.fields.iter().map(|(n, v)| format!("{n}: {}", wgsl_name(v.type_name()))).collect();
    let matches = layout.members.len() == data.fields.len()
        && layout.members.iter().zip(&data.fields).all(|((_, _, t), (_, v))| *t == v.type_name());
    if !matches {
        return Err(format!(
            "{path}: `{}` is {{ {} }}, but the record passed to `uniforms` is {{ {} }} (fields must match in order and type)",
            layout.struct_name,
            theirs.join(", "),
            ours.join(", ")
        ));
    }
    let mut bytes = vec![0u8; layout.size as usize];
    for ((_, offset, _), (_, v)) in layout.members.iter().zip(&data.fields) {
        let b = v.bytes();
        bytes[*offset as usize..*offset as usize + b.len()].copy_from_slice(b);
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu() -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
        Some((adapter, device, queue))
    }

    const SCREENS: &str = "data V = V { position :: Vec3, color :: Vec4 }\n\
        tri :: Mesh V\n\
        tri = mesh TriangleList [V (vec3 0 0 0) (vec4 1 0 0 1), V (vec3 1 0 0) (vec4 0 1 0 1), V (vec3 0 1 0) (vec4 0 0 1 1)] [0, 1, 2]\n\
        data T = T { position :: Vec3, uv :: Vec2 }\n\
        quad :: Mesh T\n\
        quad = mesh TriangleList [T (vec3 0 0 0) (vec2 0 0), T (vec3 1 0 0) (vec2 1 0), T (vec3 0 1 0) (vec2 0 1)] [0, 1, 2]\n\
        still :: Image\n\
        still = renderTexture 64 64 (vec4 0 0 0 1) [drawMesh VertexColor identity identity tri]\n\
        moving :: F32 -> Image\n\
        moving t = renderTexture 64 64 (vec4 0 0 0 1) [drawMesh VertexColor identity (rotateZ t) tri]\n\
        scene frame = [drawMesh (Textured still) identity identity quad, drawMesh (Textured (moving frame.time)) identity identity quad]\n";

    #[test]
    fn unchanged_rendered_textures_are_kept() {
        let Some((adapter, device, queue)) = gpu() else {
            eprintln!("no GPU here; skipped");
            return;
        };
        let program = crate::lang::compile(SCREENS, None).unwrap_or_else(|e| panic!("{:?}", e.iter().map(|d| d.to_string()).collect::<Vec<_>>()));
        let mut r = Renderer::new(&device, &adapter);
        let mut frame = |t: f32| {
            let draws = program.scene(t, 1.0).unwrap();
            let out = r.render(&device, &queue, [32, 32], &draws);
            assert!(out.errors.is_empty(), "{:?}", out.errors);
            r.redrawn()
        };
        // Both are drawn the first time; then only the one that moves.
        assert_eq!(frame(0.0), 2);
        assert_eq!(frame(0.1), 1);
        assert_eq!(frame(0.2), 1);
    }

    /// Where a texture can't be viewed as another format (WebGL), egui gets a
    /// copy of the scene with the same bytes, encoded by a pass of our own.
    #[test]
    fn egui_gets_the_same_picture_without_view_formats() {
        let Some((adapter, device, queue)) = gpu() else {
            eprintln!("no GPU here; skipped");
            return;
        };
        let program = crate::lang::compile(SCREENS, None).unwrap();
        let mut r = Renderer::new(&device, &adapter);
        r.encode = Some(encode_pipeline(&device));
        let out = r.render(&device, &queue, [32, 32], &program.scene(0.3, 1.0).unwrap());
        assert!(out.errors.is_empty(), "{:?}", out.errors);
        let target = r.target.as_ref().unwrap();
        let plain = target.display.as_ref().unwrap().plain.as_ref().expect("a separate texture for egui");
        let scene = r.read_pixels(&device, &queue);
        let shown = read_texture(&device, &queue, plain, [32, 32]);
        assert!(scene.pixels().any(|p| p.0[..3] != [0, 0, 0]), "the scene drew something");
        for (a, b) in scene.pixels().zip(shown.pixels()) {
            assert!(a.0.iter().zip(b.0).all(|(x, y)| x.abs_diff(y) <= 1), "{a:?} vs {b:?}");
        }
    }
}
