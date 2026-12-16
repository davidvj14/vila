// One cube mesh, drawn once per `Instance` record (examples/instances.vl).
// The vertex record fills @location(0) and (1); the instance record follows:
// its Mat4 takes locations 2 to 5 (one column each), its tint location 6.

struct Draw { mvp: mat4x4<f32>, model: mat4x4<f32> };
@group(0) @binding(0) var<uniform> draw: Draw;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) tint: vec4<f32>,
};

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) c0: vec4<f32>,
    @location(3) c1: vec4<f32>,
    @location(4) c2: vec4<f32>,
    @location(5) c3: vec4<f32>,
    @location(6) tint: vec4<f32>,
) -> VsOut {
    let instance = mat4x4<f32>(c0, c1, c2, c3);
    var out: VsOut;
    out.pos = draw.mvp * instance * vec4<f32>(position, 1.0);
    out.normal = (draw.model * instance * vec4<f32>(normal, 0.0)).xyz;
    out.tint = tint;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let light = max(dot(n, normalize(vec3<f32>(0.4, 1.0, 0.3))), 0.0);
    let shade = 0.25 + 0.75 * light;
    return vec4<f32>(in.tint.rgb * shade, 1.0);
}
