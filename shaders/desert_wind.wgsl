// Ambient desert life for the background plane.
// params: x = horizon uv y, y = dust strength, z = wind speed, w = heat shimmer
// The source frame is a single flat bitmap, so nothing inside it moves on its
// own. This pass gives it continuous motion: heat shimmer rising off the
// ground, two layers of wind-blown dust, slow sky haze and a little grain.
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
    for (var i = 0u; i < 4u; i++) { s += a * vnoise(q); q = q * 2.03 + vec2<f32>(17.0, 31.0); a *= 0.5; }
    return s; }

@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let prm = lparams();
    let horizon = prm.x; let dust_s = prm.y; let speed = prm.z; let shimmer = prm.w;
    let asp = res().x / max(res().y, 1.0);
    let uv = in.uv;

    // Heat shimmer: strongest in a band above the ground line, gone at the
    // very bottom (that area is near-field sand, not hot air).
    let band = smoothstep(horizon - 0.26, horizon + 0.04, uv.y)
             * (1.0 - smoothstep(0.86, 1.0, uv.y));
    let n1 = fbm(vec2<f32>(uv.x * asp * 5.0, uv.y * 3.0) + vec2<f32>(u.time * 0.35, -u.time * 0.22));
    let n2 = fbm(vec2<f32>(uv.x * asp * 11.0, uv.y * 7.0) + vec2<f32>(-u.time * 0.55, u.time * 0.31));
    let warp = vec2<f32>((n1 - 0.5) * 1.6 + (n2 - 0.5) * 0.7, (n1 - 0.5) * 0.45)
             * 0.0042 * shimmer * band;
    var c = textureSampleLevel(t_src, s_linear, uv + warp, 0.0);

    // Two dust sheets at different speeds and scales, drifting downwind.
    // Streaky because the noise is stretched across x.
    let s1 = fbm(vec2<f32>((uv.x * asp - u.time * speed * 0.13) * 3.0, uv.y * 15.0));
    let s2 = fbm(vec2<f32>((uv.x * asp - u.time * speed * 0.055) * 1.6, uv.y * 7.0) + vec2<f32>(41.0, 7.0));
    let dust = smoothstep(0.46, 0.80, s1) * 0.6 + smoothstep(0.50, 0.86, s2) * 0.4;
    let ground = smoothstep(horizon - 0.04, horizon + 0.20, uv.y);
    let amt = clamp(dust * dust_s * ground, 0.0, 1.0);
    let k = amt * 0.80;
    let dust_col = vec3<f32>(0.965, 0.875, 0.665);
    c = vec4<f32>(dust_col * k + c.rgb * (1.0 - k), k + c.a * (1.0 - k));

    // Sky: very slow haze drift, just enough that the flat cream is not dead.
    let haze = fbm(vec2<f32>(uv.x * asp * 1.4 - u.time * 0.045, uv.y * 1.1));
    let haze_k = 1.0 + (haze - 0.5) * 0.045 * (1.0 - ground * 0.45);
    c = vec4<f32>(c.rgb * haze_k, c.a);

    // Fine grain keeps the bitmap from looking printed on.
    // (No swizzle compound assignment: naga rejects `c.rgb *= x` here.)
    let g = h21(uv * res() + vec2<f32>(u.time * 37.0)) - 0.5;
    c = vec4<f32>(max(c.rgb + g * 0.011 * c.a, vec3<f32>(0.0)), c.a);
    return c; }