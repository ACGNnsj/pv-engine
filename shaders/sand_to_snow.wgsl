// Sand->Snow: gold grains lifting off the desert floor and turning white as the lyric says 「砂漠を白く雪に染めるから」.
// params=[progress 0..1 (gold->white), density cells, rise speed, swirl]
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u);
    var o: VsOut; o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2<f32>(x, y); return o; }
fn hash12(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453); }
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let prm = lparams();
    let progress = clamp(prm.x, 0.0, 1.0);
    let cells = max(prm.y, 6.0);
    let rise = prm.z;
    let swirl = prm.w;
    let c0 = textureSampleLevel(t_src, s_linear, in.uv, 0.0);
    let asp = res().x / max(res().y, 1.0);
    var acc = 0.0;
    for (var li = 0u; li < 3u; li++) {
        let lf = f32(li);
        let cc = cells * (1.0 + lf * 0.70);
        let sp = rise * (0.50 + lf * 0.50);
        var g = in.uv * vec2<f32>(cc * asp, cc);
        g.y -= u.time * sp * cc * 0.16;
        g.x += sin(u.time * (0.50 + lf * 0.40) + lf * 1.7 + in.uv.y * 5.0) * swirl;
        let id = floor(g);
        let f = fract(g);
        let hx = hash12(id * (1.0 + lf * 1.3) + vec2<f32>(lf * 9.0));
        if (hx < 0.50) {
            let cen = vec2<f32>(0.2 + 0.6 * hash12(id + vec2<f32>(5.0 + lf)), 0.2 + 0.6 * hash12(id + vec2<f32>(17.0 + lf * 2.0)));
            let r = mix(0.08, 0.24, hash12(id + vec2<f32>(29.0 + lf * 3.0))) * (0.8 + lf * 0.3);
            let d = length(f - cen);
            let lift = smoothstep(0.58, 0.96, in.uv.y);
            acc += smoothstep(r, r * 0.25, d) * (0.50 + lf * 0.32) * lift; } }
    let grain = clamp(acc, 0.0, 1.0) * (0.55 + 0.45 * u.beat_pulse);
    let sand = vec3<f32>(0.80, 0.52, 0.16);
    let snow = vec3<f32>(0.58, 0.64, 0.76);
    let tint = mix(sand, snow, progress);
    let ga = clamp(grain * 0.85, 0.0, 1.0);
    let out_a = clamp(c0.a + ga * (1.0 - c0.a), 0.0, 1.0);
    return vec4<f32>(c0.rgb + tint * ga, out_a); }