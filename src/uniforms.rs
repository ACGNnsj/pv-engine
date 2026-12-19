use encase::{ShaderType, UniformBuffer};
#[derive(ShaderType, Clone, Copy, Debug, Default)]
pub struct FrameUniforms {
    pub res_x: f32, pub res_y: f32, pub time: f32, pub shot_time: f32,
    pub dt: f32, pub frame: u32, pub audio_bass: f32, pub audio_mid: f32,
    pub audio_high: f32, pub beat_pulse: f32,
    pub cam_x: f32, pub cam_y: f32, pub camera_zoom: f32, pub transparent_out: u32,
    pub cam_rot: f32, pub cam_shake: f32,
}
#[derive(ShaderType, Clone, Copy, Debug, Default)]
pub struct LayerUniforms {
    pub pos_x: f32, pub pos_y: f32, pub scale_x: f32, pub scale_y: f32,
    pub rotation: f32, pub opacity: f32, pub parallax: f32, pub aspect: f32,
    pub p0: f32, pub p1: f32, pub p2: f32, pub p3: f32,
}
impl LayerUniforms {
    pub fn from_parts(pos: [f32;2], scale: [f32;2], rotation: f32, opacity: f32, parallax: f32, aspect: f32, params: [f32;4]) -> Self {
        Self { pos_x: pos[0], pos_y: pos[1], scale_x: scale[0], scale_y: scale[1], rotation, opacity, parallax, aspect, p0: params[0], p1: params[1], p2: params[2], p3: params[3] }
    }
}
pub fn frame_bytes(v: &FrameUniforms) -> [u8; 64] { let mut b = UniformBuffer::new([0u8; 64]); b.write(v).unwrap(); b.into_inner() }
pub fn layer_bytes(v: &LayerUniforms) -> [u8; 64] { let mut b = UniformBuffer::new([0u8; 64]); b.write(v).unwrap(); b.into_inner() }
