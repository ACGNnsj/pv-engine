struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u);
    var out: VsOut; out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); out.uv = vec2<f32>(x, y); return out; }
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let center = lparams().xy; let radius = max(lparams().z, 0.01);
    let power = lparams().w * (0.6 + 0.8 * u.beat_pulse);
    let aspect = res().x / max(res().y, 1.0);
    var d = in.uv - center; d.x *= aspect;
    let dist = length(d);
    var sample_uv = in.uv; var chroma = 0.0; var ring_glow = 0.0;
    if (dist < radius) {
        let k = 1.0 - dist / radius;
        let ripple = sin(dist * 45.0 - u.time * 8.0) * 0.008 * k * power;
        let dir = normalize(d + vec2<f32>(1e-5));
        sample_uv -= vec2<f32>(dir.x / aspect, dir.y) * ripple;
        chroma = 0.004 * k * power;
        let ring = exp(-pow((dist - radius * 0.45) * 28.0, 2.0));
        ring_glow = ring * (0.8 + 1.4 * u.audio_bass) * power; }
    let sr = textureSampleLevel(t_src, s_linear, sample_uv + vec2<f32>(chroma, 0.0), 0.0);
    let sg = textureSampleLevel(t_src, s_linear, sample_uv, 0.0);
    let sb = textureSampleLevel(t_src, s_linear, sample_uv - vec2<f32>(chroma, 0.0), 0.0);
    let a = max(sg.a, max(sr.a, sb.a));
    let eye_color = vec3<f32>(2.4, 0.25, 0.45) * ring_glow;
    let glow_a = clamp(max(eye_color.r, max(eye_color.g, eye_color.b)), 0.0, 1.0);
    let out_a = clamp(a + glow_a * (1.0 - a), 0.0, 1.0);
    return vec4<f32>(vec3<f32>(sr.r, sg.g, sb.b) + eye_color, out_a); }
