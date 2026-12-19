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
    sim_time: f32, count: u32, sim_frame: u32, _pad1: u32,
}

struct ParticleAudio {
    bass: f32,
    pulse: f32,
    _pad0: f32,
    _pad1: f32,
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
@group(1) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(1) @binding(1) var<uniform> pu: ParticleUniforms;
@group(1) @binding(2) var<storage, read> audio_features: array<ParticleAudio>;

@compute @workgroup_size(256)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= pu.count || idx >= arrayLength(&particles)) { return; }

    var p = particles[idx];
    let audio_count = arrayLength(&audio_features);
    let audio = audio_features[min(pu.sim_frame, audio_count - 1u)];
    // 相位随每步 dt 推进，而非读取绝对 sim_time：快进 N 步与顺序渲染 N 帧轨迹完全一致
    p.phase += u.dt * 1.7;
    let sway = sin(p.phase) * 0.08 * p.depth;
    let boost = 1.0 + audio.bass * 0.45 + audio.pulse * 0.35;
    p.pos.x += (p.vel.x + pu.wind_x * p.depth + sway) * u.dt * boost;
    p.pos.y += (p.vel.y + pu.wind_y * p.depth) * u.dt * boost;

    if (p.pos.y < -1.15) { p.pos.y += 2.30; }
    if (p.pos.y >  1.15) { p.pos.y -= 2.30; }
    if (p.pos.x < -1.15) { p.pos.x += 2.30; }
    if (p.pos.x >  1.15) { p.pos.x -= 2.30; }
    particles[idx] = p;
}
