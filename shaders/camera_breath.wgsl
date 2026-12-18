// Handheld camera micro-motion.
// A perfectly linear push-in on a painted still reads as a slideshow. A few
// tenths of a percent of drift at two incommensurate frequencies makes the
// frame feel like it is being held by a camera operator.
// params: x = amplitude (uv), y = zoom amplitude, z = speed, w = unused
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u);
    var o: VsOut; o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2<f32>(x, y);
    return o; }

@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let prm = lparams();
    let amp = prm.x; let zoom_amp = prm.y; let sp = max(prm.z, 0.05);
    let t = u.time;
    let dx = sin(t * 0.83 * sp) * 0.6 + sin(t * 1.97 * sp + 1.3) * 0.4;
    let dy = sin(t * 0.61 * sp + 2.1) * 0.55 + sin(t * 2.41 * sp + 0.7) * 0.45;
    let z = 1.0 + zoom_amp * (sin(t * 0.47 * sp + 0.4) * 0.5 + sin(t * 1.13 * sp) * 0.5);
    var uv = (in.uv - 0.5) * z + 0.5 + vec2<f32>(dx, dy) * amp;
    uv = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
    return textureSampleLevel(t_src, s_linear, uv, 0.0); }