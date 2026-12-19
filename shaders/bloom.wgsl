struct FrameUniforms { res_x: f32, res_y: f32, time: f32, shot_time: f32, dt: f32, frame: u32, audio_bass: f32, audio_mid: f32, audio_high: f32, beat_pulse: f32, cam_x: f32, cam_y: f32, camera_zoom: f32, transparent_out: u32, cam_rot: f32, cam_shake: f32, }
struct LayerUniforms { pos_x: f32, pos_y: f32, scale_x: f32, scale_y: f32, rotation: f32, opacity: f32, parallax: f32, aspect: f32, p0: f32, p1: f32, p2: f32, p3: f32, }

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(1) @binding(0) var t_src: texture_2d<f32>;
@group(1) @binding(1) var s_linear: sampler;
@group(1) @binding(2) var<uniform> layer: LayerUniforms;

struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }

@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var uv  = array<vec2<f32>, 3>(vec2<f32>(0.0, 1.0), vec2<f32>(2.0, 1.0), vec2<f32>(0.0, -1.0));
    var out: VsOut;
    out.pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

// p0=threshold (默认1.0), p1=intensity (默认0.35), p2=spread (默认1.0), p3=soft_knee (默认0.5)
@fragment fn fs_prefilter(in: VsOut) -> @location(0) vec4<f32> {
    let thresh = select(layer.p0, 1.0, layer.p0 <= 0.0);
    let knee = max(select(layer.p3, 0.5, layer.p3 <= 0.0), 1e-4);
    let c = textureSample(t_src, s_linear, in.uv).rgb;
    let br = max(c.r, max(c.g, c.b));
    let soft = clamp(br - thresh + knee, 0.0, 2.0 * knee);
    let soft_contrib = (soft * soft) / (4.0 * knee + 1e-5);
    let contrib = max(soft_contrib, br - thresh) / max(br, 1e-5);
    return vec4<f32>(c * max(contrib, 0.0), 1.0);
}

@fragment fn fs_down(in: VsOut) -> @location(0) vec4<f32> {
    let spread = select(layer.p2, 1.0, layer.p2 <= 0.0);
    let hp = (0.5 * spread) / vec2<f32>(textureDimensions(t_src));
    var sum = textureSample(t_src, s_linear, in.uv).rgb * 4.0;
    sum += textureSample(t_src, s_linear, in.uv - hp).rgb;
    sum += textureSample(t_src, s_linear, in.uv + hp).rgb;
    sum += textureSample(t_src, s_linear, in.uv + vec2<f32>(hp.x, -hp.y)).rgb;
    sum += textureSample(t_src, s_linear, in.uv - vec2<f32>(hp.x, -hp.y)).rgb;
    return vec4<f32>(sum / 8.0, 1.0);
}

@fragment fn fs_up(in: VsOut) -> @location(0) vec4<f32> {
    let spread = select(layer.p2, 1.0, layer.p2 <= 0.0);
    let hp = (0.5 * spread) / vec2<f32>(textureDimensions(t_src));
    var sum = vec3<f32>(0.0);
    sum += textureSample(t_src, s_linear, in.uv + vec2<f32>(-hp.x * 2.0, 0.0)).rgb;
    sum += textureSample(t_src, s_linear, in.uv + vec2<f32>(-hp.x,  hp.y)).rgb * 2.0;
    sum += textureSample(t_src, s_linear, in.uv + vec2<f32>(0.0,  hp.y * 2.0)).rgb;
    sum += textureSample(t_src, s_linear, in.uv + vec2<f32>( hp.x,  hp.y)).rgb * 2.0;
    sum += textureSample(t_src, s_linear, in.uv + vec2<f32>( hp.x * 2.0, 0.0)).rgb;
    sum += textureSample(t_src, s_linear, in.uv + vec2<f32>( hp.x, -hp.y)).rgb * 2.0;
    sum += textureSample(t_src, s_linear, in.uv + vec2<f32>(0.0, -hp.y * 2.0)).rgb;
    sum += textureSample(t_src, s_linear, in.uv + vec2<f32>(-hp.x, -hp.y)).rgb * 2.0;
    return vec4<f32>(sum / 12.0, 1.0);
}
