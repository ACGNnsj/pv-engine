struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let t = u.time;
    var col = mix(vec3<f32>(0.02, 0.03, 0.10), vec3<f32>(0.10, 0.16, 0.30), uv.y);
    let band_y = 0.5 + 0.18 * sin(t * 0.7);
    let band = exp(-pow((uv.y - band_y) * 6.0, 2.0));
    col += vec3<f32>(0.9, 0.35, 0.45) * band * 0.8;
    let glow_c = vec2<f32>(0.5 + 0.2 * sin(t * 0.5), 0.45);
    let d = (uv - glow_c) * vec2<f32>(1.6, 1.0);
    let glow = exp(-pow(length(d) * 3.0, 2.0));
    col += vec3<f32>(1.2, 0.8, 0.5) * glow;
    return vec4<f32>(col, 1.0);
}
