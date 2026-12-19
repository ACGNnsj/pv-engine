// Pendant glow: warm gold bloom on the bottle pendant she never lets go of. params=[cx, cy, radius, intensity]
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u);
    var o: VsOut; o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2<f32>(x, y); return o; }
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let prm = lparams();
    let c0 = textureSampleLevel(t_src, s_linear, in.uv, 0.0);
    let asp = res().x / max(res().y, 1.0);
    var d = in.uv - prm.xy;
    d.x *= asp;
    let dist = length(d);
    let radius = max(prm.z, 0.005);
    let core = exp(-pow(dist / max(radius * 0.24, 1e-3), 2.0));
    let halo = exp(-pow(dist / max(radius * 1.15, 1e-3), 2.0));
    let pulse = 0.75 + 0.55 * u.beat_pulse + 0.25 * u.audio_bass;
    let glow = (core * 1.15 + halo * 0.35) * prm.w * pulse;
    let col = vec3<f32>(1.0, 0.84, 0.48) * glow;
    let glow_a = clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0);
    let out_a = clamp(c0.a + glow_a * (1.0 - c0.a), 0.0, 1.0);
    return vec4<f32>(c0.rgb + col, out_a); }