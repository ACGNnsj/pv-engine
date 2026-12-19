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

fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = x * (x + 0.0245786) - 0.000090537;
    let b = x * (0.983729 * x + 0.4329510) + 0.238081;
    return clamp(a / b, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn lin2srgb(c: vec3<f32>) -> vec3<f32> {
    let hi = pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) * 1.055 - 0.055;
    let lo = c * 12.92;
    return mix(hi, lo, step(c, vec3<f32>(0.0031308)));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var c = textureSampleLevel(t_src, s_linear, in.uv, 0.0);
    if (u.transparent_out == 1u) {
        // 8-bit Alpha 量化后为 0 的像素不能再带反预乘的颜色，否则边缘残留亮色
        if (c.a < 0.5 / 255.0) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        c = vec4<f32>(c.rgb / c.a, c.a);
    }
    // Passthrough: sources are display-ready sRGB images; ACES darkened
    // the cream sky (254 -> ~204). Clamp only HDR post-fx overshoot.
    let rgb = lin2srgb(clamp(max(c.rgb, vec3<f32>(0.0)), vec3<f32>(0.0), vec3<f32>(1.0)));
    return vec4<f32>(rgb, c.a);
}
