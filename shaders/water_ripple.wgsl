struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u);
    var out: VsOut; out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); out.uv = vec2<f32>(x, y); return out; }
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let horizon = lparams().x; let amp = lparams().y; let freq = lparams().z; let speed = lparams().w;
    var uv = in.uv; var tint = vec3<f32>(1.0);
    if (in.uv.y > horizon) {
        let depth = (in.uv.y - horizon) / max(1.0 - horizon, 1e-4);
        let wave_x = sin(depth * freq * 3.0 - u.time * speed * 2.5 + sin(in.uv.x * 12.0)) * amp * depth;
        let wave_y = cos(in.uv.x * freq * 2.0 + u.time * speed * 1.8) * amp * 0.4 * depth;
        let mirrored_y = clamp(horizon - (in.uv.y - horizon) * 0.92 + wave_y, 0.0, 1.0);
        uv = vec2<f32>(clamp(in.uv.x + wave_x, 0.0, 1.0), mirrored_y);
        tint = mix(vec3<f32>(0.85, 0.92, 1.0), vec3<f32>(0.45, 0.58, 0.72), depth); }
    let col = textureSampleLevel(t_src, s_linear, uv, 0.0);
    return vec4<f32>(col.rgb * tint, col.a); }
