struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut { let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u); var o: VsOut; o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2<f32>(x, y); return o; }
fn hash12(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453); }
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let prm = lparams(); let cells = max(prm.x, 6.0); let speed = prm.y; let strength = prm.z * (0.85 + 0.45 * u.beat_pulse);
    let c0 = textureSampleLevel(t_src, s_linear, in.uv, 0.0);
    let asp = res().x / max(res().y, 1.0);
    var acc = 0.0;
    for (var li = 0u; li < 3u; li++) {
        let lf = f32(li); let cc = cells * (1.0 + lf * 0.65); let sp = speed * (0.55 + lf * 0.4);
        var g = in.uv * vec2<f32>(cc * asp, cc);
        g.y += u.time * sp * cc * 0.14;
        g.x += sin(u.time * (0.6 + lf * 0.35) + lf * 2.1 + in.uv.y * 4.0) * 0.18;
        let id = floor(g); let f = fract(g);
        let hx = hash12(id * (1.0 + lf * 1.7) + vec2<f32>(lf * 11.0));
        if (hx < 0.44) {
            let cen = vec2<f32>(0.2 + 0.6 * hash12(id + vec2<f32>(7.0 + lf)), 0.2 + 0.6 * hash12(id + vec2<f32>(13.0 + lf * 3.0)));
            let r = mix(0.05, 0.17, hash12(id + vec2<f32>(21.0 + lf * 5.0))) * (0.8 + lf * 0.35);
            let d = length(f - cen);
            acc += smoothstep(r, r * 0.25, d) * (0.30 + lf * 0.22) * strength; } }
    let snow = clamp(acc, 0.0, 1.0);
    let straight = c0.rgb / max(c0.a, 1e-5);
    let lum = dot(straight, vec3<f32>(0.299, 0.587, 0.114)) * step(1e-5, c0.a);
    let flake = mix(vec3<f32>(1.28, 1.34, 1.46), vec3<f32>(0.55, 0.63, 0.80), smoothstep(0.70, 0.95, lum));
    let out_rgb = flake * snow + c0.rgb * (1.0 - snow);
    let out_a = snow + c0.a * (1.0 - snow);
    return vec4<f32>(out_rgb, out_a); }
