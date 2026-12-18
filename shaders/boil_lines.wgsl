// Boiling-line post effect: low-freq value-noise warp, stepped every N frames (hand-drawn boil).
// params=[amplitude_px, scale_cells, step_frames, strength] via lparams(). Gradient-masked: paper calm, ink boils.
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut { let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u); var o: VsOut; o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2<f32>(x, y); return o; }
fn hash12(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453); }
fn vnoise(p: vec2<f32>) -> f32 { let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f); let a = hash12(i); let b = hash12(i + vec2<f32>(1.0, 0.0)); let c = hash12(i + vec2<f32>(0.0, 1.0)); let d = hash12(i + vec2<f32>(1.0, 1.0)); return mix(mix(a, b, u.x), mix(c, d, u.x), u.y); }
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let prm = lparams(); let amp_px = max(prm.x, 0.0); let cells = max(prm.y, 2.0); let step = max(prm.z, 1.0); let strength = clamp(prm.w, 0.0, 1.0);
    let rv = res(); let aspect = rv.x / max(rv.y, 1.0);
    let stepped = floor(f32(u.frame) / step) * step;
    let seed = stepped * 0.37;
    let p = vec2<f32>(in.uv.x * aspect * cells, in.uv.y * cells);
    let n_x = vnoise(p + vec2<f32>(seed, seed * 1.7));
    let n_y = vnoise(p + vec2<f32>(seed * 2.3 + 19.0, seed + 7.0));
    let amp_uv = vec2<f32>(amp_px / max(rv.x, 1.0), amp_px / max(rv.y, 1.0)) * strength;
    let warp = vec2<f32>((n_x - 0.5) * 2.0, (n_y - 0.5) * 2.0) * amp_uv;
    let c0 = textureSampleLevel(t_src, s_linear, in.uv, 0.0);
    let cuv = clamp(in.uv + warp, vec2<f32>(0.0), vec2<f32>(1.0));
    let c1 = textureSampleLevel(t_src, s_linear, cuv, 0.0);
    let e = max(1.0 / max(rv.x, 1.0), 1.0 / max(rv.y, 1.0)) * 1.5;
    let gx = textureSampleLevel(t_src, s_linear, clamp(in.uv + vec2<f32>(e, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb - textureSampleLevel(t_src, s_linear, clamp(in.uv - vec2<f32>(e, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let gy = textureSampleLevel(t_src, s_linear, clamp(in.uv + vec2<f32>(0.0, e), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb - textureSampleLevel(t_src, s_linear, clamp(in.uv - vec2<f32>(0.0, e), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let grad = clamp(length(gx) + length(gy), 0.0, 1.0);
    let edge = smoothstep(0.02, 0.35, grad);
    let boiled = mix(c0.rgb, c1.rgb, clamp(edge * 1.6, 0.0, 1.0));
    return vec4<f32>(boiled, c0.a); }
