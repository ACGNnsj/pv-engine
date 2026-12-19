struct FrameUniforms { res_x: f32, res_y: f32, time: f32, shot_time: f32, dt: f32, frame: u32, audio_bass: f32, audio_mid: f32, audio_high: f32, beat_pulse: f32, cam_x: f32, cam_y: f32, camera_zoom: f32, transparent_out: u32, cam_rot: f32, cam_shake: f32, }
struct LayerUniforms { pos_x: f32, pos_y: f32, scale_x: f32, scale_y: f32, rotation: f32, opacity: f32, parallax: f32, aspect: f32, p0: f32, p1: f32, p2: f32, p3: f32, }

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(1) @binding(0) var t_scene: texture_2d<f32>;
@group(1) @binding(1) var t_bloom: texture_2d<f32>;
@group(1) @binding(2) var s_linear: sampler;
@group(1) @binding(3) var<uniform> layer: LayerUniforms;

struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, }

@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var uv  = array<vec2<f32>, 3>(vec2<f32>(0.0, 1.0), vec2<f32>(2.0, 1.0), vec2<f32>(0.0, -1.0));
    var out: VsOut;
    out.pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let intensity = select(layer.p1, 0.35, layer.p1 <= 0.0);
    let src = textureSample(t_scene, s_linear, in.uv);
    let bloom = textureSample(t_bloom, s_linear, in.uv).rgb * intensity;
    let rgb = src.rgb + bloom;
    // 透明底输出时按辉光亮度补 alpha，避免 ProRes 4444 外发光被裁切
    let glow_a = max(bloom.r, max(bloom.g, bloom.b));
    let a = select(src.a, clamp(src.a + glow_a, 0.0, 1.0), u.transparent_out != 0u);
    return vec4<f32>(rgb, a);
}
