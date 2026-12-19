struct FrameUniforms { res_x: f32, res_y: f32, time: f32, shot_time: f32, dt: f32, frame: u32, audio_bass: f32, audio_mid: f32, audio_high: f32, beat_pulse: f32, cam_x: f32, cam_y: f32, camera_zoom: f32, transparent_out: u32, cam_rot: f32, cam_shake: f32, }
struct LayerUniforms { pos_x: f32, pos_y: f32, scale_x: f32, scale_y: f32, rotation: f32, opacity: f32, parallax: f32, aspect: f32, p0: f32, p1: f32, p2: f32, p3: f32, }
fn res() -> vec2<f32> { return vec2<f32>(u.res_x, u.res_y); }
fn cam_off() -> vec2<f32> { return vec2<f32>(u.cam_x, u.cam_y); }
fn lpos() -> vec2<f32> { return vec2<f32>(layer.pos_x, layer.pos_y); }
fn lscale() -> vec2<f32> { return vec2<f32>(layer.scale_x, layer.scale_y); }
fn lparams() -> vec4<f32> { return vec4<f32>(layer.p0, layer.p1, layer.p2, layer.p3); }
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(1) @binding(0) var t_src: texture_2d<f32>;
@group(1) @binding(1) var s_linear: sampler;
@group(1) @binding(2) var<uniform> layer: LayerUniforms;
