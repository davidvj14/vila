// A Lambert-lit material for examples/lit.vl.
//
// Group 0 is filled in by the runtime for every draw. Group 1 is yours: its
// uniform struct must match the record passed to `uniforms`, field by field.

struct Draw { mvp: mat4x4<f32>, model: mat4x4<f32> };
@group(0) @binding(0) var<uniform> draw: Draw;

struct Light {
    color: vec4<f32>,
    toLight: vec3<f32>,
    ambient: f32,
};
@group(1) @binding(0) var<uniform> light: Light;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>) -> VsOut {
    var out: VsOut;
    out.pos = draw.mvp * vec4<f32>(position, 1.0);
    // Fine for rotations and uniform scales; non-uniform scales would need
    // the inverse transpose.
    out.normal = (draw.model * vec4<f32>(normal, 0.0)).xyz;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let diffuse = max(dot(n, normalize(light.toLight)), 0.0);
    // A little light from the sky so the shadowed side isn't black.
    let sky = 0.5 + 0.5 * n.y;
    let shade = light.ambient * sky + diffuse;
    return vec4<f32>(light.color.rgb * shade, light.color.a);
}
