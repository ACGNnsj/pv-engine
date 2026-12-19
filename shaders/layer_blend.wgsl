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
@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_src, s_linear, in.uv);
    let a = tex.a * layer.opacity;
    return vec4<f32>(tex.rgb * a, a); }
