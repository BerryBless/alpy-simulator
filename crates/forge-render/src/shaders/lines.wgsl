struct LineUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> u: LineUniforms;

struct LineVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(v: LineVertIn) -> LineVertOut {
    var out: LineVertOut;
    out.clip_pos = u.view_proj * vec4<f32>(v.pos, 1.0);
    out.color = v.color;
    return out;
}

@fragment
fn fs_line(in: LineVertOut) -> @location(0) vec4<f32> {
    return in.color;
}
