// Foreground dust veil, drawn after the characters.
// Reads as air between the camera and the subjects, which is the cue that the
// scene has depth at all. params: x = strength, y = speed, z = size, w = unused
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u);
    var o: VsOut; o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2<f32>(x, y);
    return o; }

fn h21(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453); }
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
    let a = h21(i); let b = h21(i + vec2<f32>(1.0, 0.0));
    let c = h21(i + vec2<f32>(0.0, 1.0)); let d = h21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y); }
fn fbm(p: vec2<f32>) -> f32 {
    var s = 0.0; var a = 0.5; var q = p;
    for (var i = 0u; i < 4u; i++) { s += a * vnoise(q); q = q * 2.02 + vec2<f32>(23.0, 11.0); a *= 0.5; }
    return s; }

@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let prm = lparams();
    let strength = prm.x; let speed = prm.y; let scale = max(prm.z, 0.1);
    let c0 = textureSampleLevel(t_src, s_linear, in.uv, 0.0);
    let asp = res().x / max(res().y, 1.0);
    let uv = in.uv;

    // Two sheets of large, soft, fast-moving dust. Stretched along x so they
    // read as wind streaks rather than fog.
    let a1 = fbm(vec2<f32>((uv.x * asp - u.time * speed * 0.33) * 0.9 * scale, uv.y * 5.0 * scale));
    let a2 = fbm(vec2<f32>((uv.x * asp - u.time * speed * 0.17) * 1.7 * scale, uv.y * 9.0 * scale)
                 + vec2<f32>(53.0, 9.0));
    // Keep the veil off the side corners so it reads as passing air, not a filter.
    let edge = smoothstep(0.0, 0.18, uv.x) * smoothstep(1.0, 0.82, uv.x);
    let low = smoothstep(0.25, 0.95, uv.y);
    var veil = smoothstep(0.52, 0.95, a1) * 0.65 + smoothstep(0.55, 0.97, a2) * 0.35;
    veil = veil * strength * edge * (0.35 + 0.65 * low);
    let k = clamp(veil, 0.0, 0.85);
    let dust = vec3<f32>(1.0, 0.965, 0.875);
    let out_rgb = dust * k + c0.rgb * (1.0 - k);
    let out_a = k + c0.a * (1.0 - k);
    return vec4<f32>(out_rgb, out_a); }