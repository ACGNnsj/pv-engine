// Background air: heat shimmer + wind-blown dust, applied to the background
// layers only so the effect sits behind the characters instead of on top.
// Same geometry as layer_blend.wgsl, so it drops into any layer slot.
// params: x = horizon uv y, y = dust strength, z = wind speed, w = shimmer
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var quad = array<vec2<f32>, 6>(vec2<f32>(-1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));
    var uvs = array<vec2<f32>, 6>(vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(1.0, 0.0));
    let canvas_aspect = res().x / max(res().y, 1.0);
    var p = quad[vid] * lscale();
    p.x *= layer.aspect / canvas_aspect;
    let c = cos(layer.rotation); let s = sin(layer.rotation);
    let px = p.x * canvas_aspect; let py = p.y;
    p = vec2<f32>((px * c - py * s) / canvas_aspect, px * s + py * c);
    let cam_shift = cam_off() * layer.parallax;
    let cam_scale = mix(1.0, u.camera_zoom, layer.parallax);
    p = (p + lpos() - cam_shift) * cam_scale;
    let crot = u.cam_rot * layer.parallax;
    if abs(crot) > 1e-5 {
        let cc = cos(crot); let cs = sin(crot);
        let cx = p.x * canvas_aspect; let cy = p.y;
        p = vec2<f32>((cx * cc - cy * cs) / canvas_aspect, cx * cs + cy * cc);
    }
    var out: VsOut; out.pos = vec4<f32>(p, 0.0, 1.0); out.uv = uvs[vid]; return out; }

fn h21(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453); }
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
    let a = h21(i); let b = h21(i + vec2<f32>(1.0, 0.0));
    let c = h21(i + vec2<f32>(0.0, 1.0)); let d = h21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y); }
fn fbm(p: vec2<f32>) -> f32 {
    var s = 0.0; var a = 0.5; var q = p;
    for (var i = 0u; i < 4u; i++) { s += a * vnoise(q); q = q * 2.03 + vec2<f32>(17.0, 31.0); a *= 0.5; }
    return s; }

@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let prm = lparams();
    let horizon = prm.x; let dust_s = prm.y; let speed = prm.z; let shimmer = prm.w;
    let scr = in.pos.xy / res();          // screen space: dust does not ride the layer
    let asp = res().x / max(res().y, 1.0);

    // Heat shimmer: distortion of the texture, strongest just above the ground.
    let band = smoothstep(horizon - 0.22, horizon + 0.03, in.uv.y)
             * (1.0 - smoothstep(0.88, 1.0, in.uv.y));
    let n1 = fbm(vec2<f32>(scr.x * asp * 6.0, scr.y * 4.0) + vec2<f32>(u.time * 0.5, -u.time * 0.3));
    let n2 = fbm(vec2<f32>(scr.x * asp * 13.0, scr.y * 9.0) + vec2<f32>(-u.time * 0.8, u.time * 0.4));
    let w = (n1 - 0.5) * 1.5 + (n2 - 0.5) * 0.6;
    let duv = vec2<f32>(w, w * 0.35) * 0.0035 * shimmer * band;
    let tex = textureSample(t_src, s_linear, in.uv + duv);

    // Wind streaks: strongly stretched across x, three speeds, near the ground.
    let g = smoothstep(horizon - 0.06, horizon + 0.18, scr.y);
    let k1 = fbm(vec2<f32>((scr.x * asp - u.time * speed * 0.16) * 2.6, scr.y * 26.0));
    let k2 = fbm(vec2<f32>((scr.x * asp - u.time * speed * 0.07) * 1.3, scr.y * 13.0) + vec2<f32>(31.0, 5.0));
    let k3 = fbm(vec2<f32>((scr.x * asp - u.time * speed * 0.30) * 5.5, scr.y * 44.0) + vec2<f32>(7.0, 19.0));
    let streak = smoothstep(0.56, 0.92, k1) * 0.5 + smoothstep(0.58, 0.94, k2) * 0.3
               + smoothstep(0.62, 0.96, k3) * 0.2;
    let amt = clamp(streak * dust_s * g, 0.0, 1.0);
    let sand = vec3<f32>(0.985, 0.905, 0.700);
    var rgb = mix(tex.rgb, sand, amt * 0.38);

    // Slow haze so the flat cream sky is not dead still.
    let haze = fbm(vec2<f32>(scr.x * asp * 1.3 - u.time * 0.05, scr.y * 1.0));
    rgb = rgb * (1.0 + (haze - 0.5) * 0.05 * (1.0 - g * 0.5));

    // Grain.
    rgb = rgb + (h21(scr * res() + vec2<f32>(u.time * 41.0)) - 0.5) * 0.010;

    let a = tex.a * layer.opacity;
    return vec4<f32>(rgb * a, a); }