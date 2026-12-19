struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut { let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u); var o: VsOut; o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2<f32>(x, y); return o; }
// params: p0 = contrast, p1 = saturation, p2 = warmth (-1..1), p3 = vignette strength. Operates in linear light, pivot 0.18.
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let c0 = textureSampleLevel(t_src, s_linear, in.uv, 0.0);
    let a = c0.a;
    if (a <= 1e-5) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let prm = lparams();
    let contrast = prm.x;
    let sat = prm.y;
    let warm = prm.z;
    let vig_amt = prm.w;

    var rgb = max(c0.rgb / a, vec3<f32>(0.0));
    rgb = (rgb - 0.18) * contrast + 0.18;
    rgb = max(rgb, vec3<f32>(0.0));
    let lum = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb = mix(vec3<f32>(lum), rgb, sat);
    rgb = vec3<f32>(rgb.r * (1.0 + warm), rgb.g * (1.0 + warm * 0.25), rgb.b * (1.0 - warm));
    let asp = res().x / max(res().y, 1.0);
    let d = length((in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(asp, 1.0));
    let vig = 1.0 - vig_amt * smoothstep(0.35, 0.95, d);
    rgb = max(rgb * vig, vec3<f32>(0.0));
    return vec4<f32>(rgb * a, a); }
