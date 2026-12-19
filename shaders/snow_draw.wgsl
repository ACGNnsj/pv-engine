struct FrameUniforms {
    res_x: f32, res_y: f32, time: f32, shot_time: f32,
    dt: f32, frame: u32, audio_bass: f32, audio_mid: f32,
    audio_high: f32, beat_pulse: f32,
    cam_x: f32, cam_y: f32, camera_zoom: f32, transparent_out: u32,
    cam_rot: f32, cam_shake: f32,
}

struct ParticleUniforms {
    wind_x: f32, wind_y: f32,
    size_min: f32, size_max: f32,
    tint_r: f32, tint_g: f32, tint_b: f32, tint_a: f32,
    sim_time: f32, count: u32, _pad0: u32, _pad1: u32,
}

struct Particle {
    pos: vec2<f32>,
    vel: vec2<f32>,
    size: f32,
    phase: f32,
    depth: f32,
    _pad: f32,
}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(1) @binding(0) var<storage, read> particles: array<Particle>;
@group(1) @binding(1) var<uniform> pu: ParticleUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) depth: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0,  1.0), vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
    );
    let p = particles[iid];
    let q = quad[vid];

    // 像素半径转 NDC 尺寸，保持正圆
    let px_radius = p.size * (0.9 + 0.35 * u.beat_pulse);
    let ndc_size = vec2<f32>(px_radius * 2.0 / max(u.res_x, 1.0), px_radius * 2.0 / max(u.res_y, 1.0));

    // 随相机视差偏移
    let cam_shift = vec2<f32>(u.cam_x, u.cam_y) * p.depth;
    let cam_scale = mix(1.0, u.camera_zoom, p.depth);
    let center = (p.pos - cam_shift) * cam_scale;

    var out: VsOut;
    out.pos = vec4<f32>(center + q * ndc_size, 0.0, 1.0);
    out.local = q;
    out.depth = p.depth;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r = length(in.local);
    if (r > 1.0) { discard; }
    let soft = 1.0 - smoothstep(0.25, 1.0, r);
    let alpha = soft * pu.tint_a * mix(0.35, 1.0, in.depth);
    let rgb = vec3<f32>(pu.tint_r, pu.tint_g, pu.tint_b) * (1.0 + 0.3 * u.beat_pulse);
    // 预乘 Alpha 输出到 HDR 缓冲
    return vec4<f32>(rgb * alpha, alpha);
}
