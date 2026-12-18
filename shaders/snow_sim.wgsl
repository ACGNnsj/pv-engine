struct Particle { pos: vec2<f32>, vel: vec2<f32>, size: f32, phase: f32, depth: f32, _pad: f32, }
@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(2) @binding(0) var<storage, read_write> particles: array<Particle>;
@compute @workgroup_size(256) fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x; if (idx >= arrayLength(&particles)) { return; }
    var p = particles[idx];
    let sway = sin(u.time * 1.7 + p.phase) * 0.08 * p.depth;
    let boost = 1.0 + u.audio_bass * 0.45;
    p.pos.x += (p.vel.x + sway) * u.dt * boost;
    p.pos.y += p.vel.y * u.dt * boost;
    if (p.pos.y < -1.15) { p.pos.y = 1.15; }
    if (p.pos.x < -1.15) { p.pos.x = 1.15; }
    if (p.pos.x > 1.15) { p.pos.x = -1.15; }
    particles[idx] = p; }
