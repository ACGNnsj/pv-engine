// HDR 线性空间转场：t_prev 为上一镜头尾帧，t_cur 为当前镜头。
// layer.p0 = progress 0..1, p1 = mode, p2 = direction, p3 = intensity。
struct FrameUniforms { res_x: f32, res_y: f32, time: f32, shot_time: f32, dt: f32, frame: u32, audio_bass: f32, audio_mid: f32, audio_high: f32, beat_pulse: f32, cam_x: f32, cam_y: f32, camera_zoom: f32, transparent_out: u32, cam_rot: f32, cam_shake: f32, }
struct LayerUniforms { pos_x: f32, pos_y: f32, scale_x: f32, scale_y: f32, rotation: f32, opacity: f32, parallax: f32, aspect: f32, p0: f32, p1: f32, p2: f32, p3: f32, }

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(1) @binding(0) var t_prev: texture_2d<f32>;
@group(1) @binding(1) var t_cur: texture_2d<f32>;
@group(1) @binding(2) var s_linear: sampler;
@group(1) @binding(3) var<uniform> layer: LayerUniforms;

struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u); let y = f32(vid & 2u);
    var o: VsOut; o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0); o.uv = vec2<f32>(x, y); return o; }

fn sample_prev(uv: vec2<f32>) -> vec4<f32> { return textureSampleLevel(t_prev, s_linear, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0); }
fn sample_cur(uv: vec2<f32>) -> vec4<f32> { return textureSampleLevel(t_cur, s_linear, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0); }

@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let prog = clamp(layer.p0, 0.0, 1.0);
    let mode = i32(round(layer.p1));
    let prev = sample_prev(in.uv);
    let cur = sample_cur(in.uv);
    let pi = 3.14159265;

    if (mode == 1) { // cross dissolve
        return mix(prev, cur, prog);
    }
    if (mode == 2) { // wipe: 左侧先露出当前镜头（prog=0 全 prev，prog=1 全 cur）
        let soft = 0.08;
        let e = mix(-soft, 1.0 + soft, prog);
        let k = 1.0 - smoothstep(e - soft, e, in.uv.x);
        return mix(prev, cur, k);
    }
    if (mode == 3) { // slide: 上一镜头左移，当前镜头从右侧进入
        let puv = in.uv.x - prog;
        if (puv >= 0.0) { return sample_prev(vec2<f32>(puv, in.uv.y)); }
        return sample_cur(vec2<f32>(in.uv.x + 1.0 - prog, in.uv.y));
    }
    if (mode == 4) { // radial blur flash cut
        let center = vec2<f32>(0.5, 0.5);
        let d = in.uv - center;
        let flash = sin(prog * pi);
        var acc = vec4<f32>(0.0);
        var wsum = 0.0;
        for (var i = 0; i < 10; i++) {
            let k = f32(i) / 9.0;
            let sc = 1.0 - flash * 0.30 * k;
            let w = 1.0 - k * 0.65;
            acc += sample_prev(center + d * sc) * w;
            wsum += w;
        }
        let blurred = acc / wsum;
        let mixed = mix(blurred, cur, smoothstep(0.25, 0.85, prog));
        return mix(mixed, vec4<f32>(vec3<f32>(1.0) * mixed.a, mixed.a), flash * 0.65);
    }
    if (mode == 5) { // chromatic push
        let push = sin(prog * pi);
        let off = vec2<f32>(0.035 * push * max(layer.p2, -1.0), 0.0);
        let sr = sample_cur(in.uv + off);
        let sg = sample_cur(in.uv);
        let sb = sample_cur(in.uv - off);
        let curc = vec4<f32>(sr.r, sg.g, sb.b, max(sg.a, max(sr.a, sb.a)));
        let pv = sample_prev(in.uv - vec2<f32>(0.02 * (1.0 - prog), 0.0));
        return mix(pv, curc, smoothstep(0.0, 0.9, prog));
    }

    // mode 0: flash（默认）
    let a = mix(prev.a, cur.a, prog);
    if (prog < 0.5) {
        let k = prog * 2.0;
        return vec4<f32>(mix(prev.rgb, vec3<f32>(1.0) * a, k), mix(prev.a, a, k));
    }
    let k = (prog - 0.5) * 2.0;
    return vec4<f32>(mix(vec3<f32>(1.0) * a, cur.rgb, k), mix(a, cur.a, k));
}
