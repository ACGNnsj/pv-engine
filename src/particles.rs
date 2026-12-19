use anyhow::Context;
use encase::{ShaderType, StorageBuffer, UniformBuffer};
use std::collections::HashMap;
use std::num::NonZeroU64;
use crate::{gpu, spec};

#[derive(ShaderType, Clone, Copy, Debug)]
struct Particle {
    pos: [f32; 2],
    vel: [f32; 2],
    size: f32,
    phase: f32,
    depth: f32,
    _pad: f32,
}

#[derive(ShaderType, Clone, Copy, Debug, Default)]
struct ParticleAudio {
    bass: f32,
    pulse: f32,
    _pad0: f32,
    _pad1: f32,
}

#[derive(ShaderType, Clone, Copy, Debug, Default)]
struct ParticleUniforms {
    wind_x: f32, wind_y: f32,
    size_min: f32, size_max: f32,
    tint_r: f32, tint_g: f32, tint_b: f32, tint_a: f32,
    sim_time: f32, count: u32, sim_frame: u32, _pad1: u32,
}

struct Rng(u64);
impl Rng {
    fn from_seed(seed: u64) -> Self { Self(seed.max(1)) }
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * self.next_f32() }
}

fn hash_shot_id(id: &str) -> u64 {
    id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

fn audio_feature_bytes(feats: &[crate::audio::FrameFeat]) -> Vec<u8> {
    let list: Vec<ParticleAudio> = if feats.is_empty() {
        vec![ParticleAudio::default()]
    } else {
        feats
            .iter()
            .map(|f| ParticleAudio { bass: f.bass, pulse: f.pulse, ..Default::default() })
            .collect()
    };
    let mut raw = StorageBuffer::new(Vec::new());
    raw.write(&list).unwrap();
    raw.into_inner()
}

fn make_sim_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    storage_buf: &wgpu::Buffer,
    sim_uniform_buf: &wgpu::Buffer,
    audio_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pv-particle-sim-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: storage_buf.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: sim_uniform_buf,
                    offset: 0,
                    size: NonZeroU64::new(48),
                }),
            },
            wgpu::BindGroupEntry { binding: 2, resource: audio_buf.as_entire_binding() },
        ],
    })
}

pub struct ParticleSystem {
    sim_pl_layout: wgpu::PipelineLayout,
    draw_pl_layout: wgpu::PipelineLayout,
    shader_dir: String,
    sim_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    sim_cache: HashMap<String, wgpu::ComputePipeline>,
    draw_cache: HashMap<String, wgpu::RenderPipeline>,
    uniform_buf: wgpu::Buffer,
    sim_uniform_buf: wgpu::Buffer,
    sim_uniform_stride: u32,
    sim_uniform_capacity: u32,
    audio_buf: wgpu::Buffer,
    storage_buf: Option<wgpu::Buffer>,
    sim_bg: Option<wgpu::BindGroup>,
    draw_bg: Option<wgpu::BindGroup>,
    active_shot: String,
    active_shader: String,
    active_count: u32,
    sim_step: u32,
}

impl ParticleSystem {
    pub fn new(
        device: &wgpu::Device,
        frame_layout: &wgpu::BindGroupLayout,
        shader_dir: &str,
    ) -> anyhow::Result<Self> {
        let sim_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pv-particle-sim-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(48),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pv-particle-draw-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let sim_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pv-particle-sim-pl"),
            bind_group_layouts: &[Some(frame_layout), Some(&sim_layout)],
            immediate_size: 0,
        });
        let draw_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pv-particle-draw-pl"),
            bind_group_layouts: &[Some(frame_layout), Some(&draw_layout)],
            immediate_size: 0,
        });

        let mut this = Self {
            sim_pl_layout,
            draw_pl_layout,
            shader_dir: shader_dir.to_string(),
            sim_layout,
            draw_layout,
            sim_cache: HashMap::new(),
            draw_cache: HashMap::new(),
            uniform_buf: gpu::make_buffer(device, 256, true),
            sim_uniform_buf: gpu::make_buffer(device, 256, true),
            sim_uniform_stride: device.limits().min_uniform_buffer_offset_alignment.max(256),
            sim_uniform_capacity: 1,
            audio_buf: gpu::make_buffer(device, 16, false),
            storage_buf: None,
            sim_bg: None,
            draw_bg: None,
            active_shot: String::new(),
            active_shader: String::new(),
            active_count: 0,
            sim_step: 0,
        };
        // 预编译默认模板，保证 check-shaders 与旧场景兼容
        this.ensure_sim(device, "snow_sim.wgsl")?;
        this.ensure_draw(device, "snow_draw.wgsl")?;
        Ok(this)
    }

    pub fn set_audio_features(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        feats: &[crate::audio::FrameFeat],
    ) {
        let bytes = audio_feature_bytes(feats);
        let audio_buf = gpu::make_buffer(device, bytes.len() as u64, false);
        queue.write_buffer(&audio_buf, 0, &bytes);
        self.audio_buf = audio_buf;

        self.sim_uniform_capacity = feats.len().max(1) as u32;
        self.sim_uniform_buf = gpu::make_buffer(
            device,
            self.sim_uniform_stride as u64 * self.sim_uniform_capacity as u64,
            true,
        );
        if let Some(storage_buf) = self.storage_buf.as_ref() {
            self.sim_bg = Some(make_sim_bg(
                device,
                &self.sim_layout,
                storage_buf,
                &self.sim_uniform_buf,
                &self.audio_buf,
            ));
        }
        // 音频特征变了，旧轨迹作废：下次绘制重新播种并从第 0 步重放
        self.active_shot.clear();
        self.active_shader.clear();
        self.sim_step = 0;
    }

    fn ensure_sim(&mut self, device: &wgpu::Device, name: &str) -> anyhow::Result<()> {
        if self.sim_cache.contains_key(name) {
            return Ok(());
        }
        let src = std::fs::read_to_string(format!("{}/{}", self.shader_dir, name))
            .with_context(|| format!("read particle sim shader {name}"))?;
        let module = gpu::compile_shader_safe(device, name, &src).map_err(|e| anyhow::anyhow!(e))?;
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&self.sim_pl_layout),
            module: &module,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(err) = pollster::block_on(guard.pop()) {
            anyhow::bail!("particle sim pipeline error in {name}: {err}");
        }
        self.sim_cache.insert(name.to_string(), pipeline);
        Ok(())
    }

    fn ensure_draw(&mut self, device: &wgpu::Device, name: &str) -> anyhow::Result<()> {
        if self.draw_cache.contains_key(name) {
            return Ok(());
        }
        let src = std::fs::read_to_string(format!("{}/{}", self.shader_dir, name))
            .with_context(|| format!("read particle draw shader {name}"))?;
        let module = gpu::compile_shader_safe(device, name, &src).map_err(|e| anyhow::anyhow!(e))?;
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(name),
            layout: Some(&self.draw_pl_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
            multiview_mask: None,
            cache: None,
        });
        if let Some(err) = pollster::block_on(guard.pop()) {
            anyhow::bail!("particle draw pipeline error in {name}: {err}");
        }
        self.draw_cache.insert(name.to_string(), pipeline);
        Ok(())
    }

    fn resolve_particle_shaders(&self, cfg_shader: Option<&str>) -> (String, String) {
        let raw = cfg_shader.unwrap_or("snow").trim();
        if raw.is_empty() || raw == "snow" || raw == "snow_sim.wgsl" {
            return ("snow_sim.wgsl".into(), "snow_draw.wgsl".into());
        }
        let (sim, draw_cand) = if let Some(stem) = raw.strip_suffix("_sim.wgsl") {
            (raw.to_string(), format!("{stem}_draw.wgsl"))
        } else if raw.ends_with(".wgsl") {
            (raw.to_string(), "snow_draw.wgsl".to_string())
        } else {
            (format!("{raw}_sim.wgsl"), format!("{raw}_draw.wgsl"))
        };
        let draw = if std::path::Path::new(&format!("{}/{draw_cand}", self.shader_dir)).is_file() {
            draw_cand
        } else {
            "snow_draw.wgsl".to_string()
        };
        (sim, draw)
    }

    fn seed(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, shot_id: &str, cfg: &spec::Particles) {
        let count = cfg.count.max(1);
        let mut rng = Rng::from_seed(hash_shot_id(shot_id));
        let mut list = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let depth = rng.range(0.25, 1.0);
            list.push(Particle {
                pos: [rng.range(-1.15, 1.15), rng.range(-1.15, 1.15)],
                vel: [rng.range(-0.04, 0.04) * depth, -rng.range(0.12, 0.32) * depth],
                size: rng.range(cfg.size_range[0], cfg.size_range[1]) * (0.6 + 0.5 * depth),
                phase: rng.range(0.0, std::f32::consts::TAU),
                depth,
                _pad: 0.0,
            });
        }
        let mut raw = StorageBuffer::new(Vec::new());
        raw.write(&list).unwrap();
        let bytes = raw.into_inner();

        let buf = gpu::make_buffer(device, bytes.len() as u64, false);
        queue.write_buffer(&buf, 0, &bytes);

        let sim_bg = make_sim_bg(device, &self.sim_layout, &buf, &self.sim_uniform_buf, &self.audio_buf);
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pv-particle-draw-bg"),
            layout: &self.draw_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.uniform_buf.as_entire_binding() },
            ],
        });

        self.storage_buf = Some(buf);
        self.sim_bg = Some(sim_bg);
        self.draw_bg = Some(draw_bg);
        self.active_shot = shot_id.to_string();
        self.active_count = count;
        self.sim_step = 0;
    }

    pub fn step_and_draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        frame_bg: &wgpu::BindGroup,
        target_view: &wgpu::TextureView,
        shot_id: &str,
        cfg: &spec::Particles,
        shot_time: f32,
        dt: f32,
        frame: u32,
    ) {
        if !cfg.enabled || cfg.count == 0 { return; }
        let (sim_name, draw_name) = self.resolve_particle_shaders(cfg.shader.as_deref());
        if let Err(e) = self.ensure_sim(device, &sim_name).and_then(|_| self.ensure_draw(device, &draw_name)) {
            eprintln!("[pv-engine] particle shader error (skipping particles): {e:#}");
            return;
        }
        let target_step = (shot_time / dt.max(1e-4)).round().max(0.0) as u32;

        // 切换镜头、数量、模板变化或回跳抽帧时，重新确定性播种
        if self.active_shot != shot_id || self.active_count != cfg.count || self.active_shader != sim_name || target_step < self.sim_step {
            self.seed(device, queue, shot_id, cfg);
        }
        self.active_shader = sim_name.clone();

        let steps_to_run = target_step.saturating_sub(self.sim_step);
        let pu = ParticleUniforms {
            wind_x: cfg.wind[0],
            wind_y: cfg.wind[1],
            size_min: cfg.size_range[0],
            size_max: cfg.size_range[1],
            tint_r: cfg.tint[0],
            tint_g: cfg.tint[1],
            tint_b: cfg.tint[2],
            tint_a: cfg.tint[3],
            sim_time: shot_time,
            count: self.active_count,
            sim_frame: frame,
            _pad1: 0,
        };
        let mut ub = UniformBuffer::new([0u8; 48]);
        ub.write(&pu).unwrap();
        queue.write_buffer(&self.uniform_buf, 0, &ub.into_inner());

        if steps_to_run > self.sim_uniform_capacity {
            self.sim_uniform_capacity = steps_to_run.next_power_of_two();
            self.sim_uniform_buf = gpu::make_buffer(
                device,
                self.sim_uniform_stride as u64 * self.sim_uniform_capacity as u64,
                true,
            );
            let storage_buf = self.storage_buf.as_ref().unwrap();
            self.sim_bg = Some(make_sim_bg(
                device,
                &self.sim_layout,
                storage_buf,
                &self.sim_uniform_buf,
                &self.audio_buf,
            ));
        }

        if steps_to_run > 0 {
            let fps = 1.0 / dt.max(1e-4);
            let start_frame = frame as f32 - shot_time * fps;
            let stride = self.sim_uniform_stride as usize;
            let mut sim_bytes = vec![0u8; stride * steps_to_run as usize];
            for step in 0..steps_to_run {
                let mut step_pu = pu;
                // 绝对模拟步 → 该步首次被执行时的帧号，与连续逐帧渲染完全一致
                let abs_step = self.sim_step + step + 1;
                step_pu.sim_frame = (start_frame + abs_step as f32 - 0.5).ceil().max(0.0) as u32;
                let mut step_ub = UniformBuffer::new([0u8; 48]);
                step_ub.write(&step_pu).unwrap();
                let offset = stride * step as usize;
                sim_bytes[offset..offset + 48].copy_from_slice(&step_ub.into_inner());
            }
            queue.write_buffer(&self.sim_uniform_buf, 0, &sim_bytes);

            let sim_pipeline = self.sim_cache.get(&sim_name).unwrap();
            let sim_bg = self.sim_bg.as_ref().unwrap();
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pv-particles-sim"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(sim_pipeline);
            cpass.set_bind_group(0, frame_bg, &[]);
            let groups = self.active_count.div_ceil(256);
            for step in 0..steps_to_run {
                cpass.set_bind_group(1, sim_bg, &[self.sim_uniform_stride * step]);
                cpass.dispatch_workgroups(groups, 1, 1);
            }
            self.sim_step = target_step;
        }

        let draw_bg = self.draw_bg.as_ref().unwrap();
        let draw_pipeline = self.draw_cache.get(&draw_name).unwrap();
        let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("pv-particles-draw"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(draw_pipeline);
        rpass.set_bind_group(0, frame_bg, &[]);
        rpass.set_bind_group(1, draw_bg, &[]);
        rpass.draw(0..6, 0..self.active_count);
    }
}
